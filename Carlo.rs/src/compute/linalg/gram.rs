use super::super::dense::{DenseBackend, DenseMatrix, DenseShape};
use super::super::resident::{ResidentBackend, ResidentSession, Slot};
use super::super::{ComputeContext, ComputeError, MemoryReservation};

/// Borrowed real operator `Xᵀ X + diag(d)`, with scratch reused across
/// applications. No dense Gram matrix or transposed copy is formed.
#[derive(Debug)]
pub struct ShiftedGram<'a> {
    context: &'a ComputeContext,
    rows: &'a [Vec<f64>],
    diagonal: &'a [f64],
    projections: Vec<f64>,
    _scratch: MemoryReservation,
    device: Option<GramDevice>,
}

#[derive(Debug)]
enum GramDevice {
    Projection(Box<DenseMatrix>),
    Resident(Box<ResidentGram>),
}

#[derive(Debug)]
struct ResidentGram {
    session: ResidentSession,
    shape: DenseShape,
    matrix: Slot,
    diagonal: Slot,
    vector: Slot,
    projection: Slot,
    gram: Slot,
    shift: Slot,
}

fn pack_rows(rows: &[Vec<f64>], len: usize) -> Result<Vec<f64>, ComputeError> {
    let mut matrix = Vec::new();
    matrix
        .try_reserve_exact(len)
        .map_err(|e| ComputeError::Execution(e.to_string()))?;
    for row in rows {
        matrix.extend_from_slice(row);
    }
    Ok(matrix)
}

impl ResidentGram {
    fn new(
        context: &ComputeContext,
        shape: DenseShape,
        rows: &[Vec<f64>],
        diagonal: &[f64],
    ) -> Result<Self, ComputeError> {
        if rows.is_empty() {
            return Err(ComputeError::InvalidInput("empty dense dimension"));
        }
        let matrix_len = shape
            .rows
            .checked_mul(shape.inner)
            .ok_or(ComputeError::ShapeOverflow)?;
        // X, Xx and four vectors of length inner: d, x/result, Xᵀ(Xx), d .* x.
        let capacity = shape
            .inner
            .checked_mul(4)
            .and_then(|len| len.checked_add(shape.rows))
            .and_then(|len| len.checked_add(matrix_len))
            .ok_or(ComputeError::ShapeOverflow)?;
        let mut session = context.resident(ResidentBackend::CudaNative, capacity)?;
        let matrix_slot = session.allocate(matrix_len)?;
        let diagonal_slot = session.allocate(shape.inner)?;
        let vector = session.allocate(shape.inner)?;
        let projection = session.allocate(shape.rows)?;
        let gram = session.allocate(shape.inner)?;
        let shift = session.allocate(shape.inner)?;
        let _staging = context.reserve::<f64>(matrix_len)?;
        session.upload(matrix_slot, &pack_rows(rows, matrix_len)?)?;
        session.upload(diagonal_slot, diagonal)?;
        Ok(Self {
            session,
            shape,
            matrix: matrix_slot,
            diagonal: diagonal_slot,
            vector,
            projection,
            gram,
            shift,
        })
    }

    fn apply(&mut self, x: &[f64], out: &mut [f64]) -> Result<(), ComputeError> {
        let transpose = DenseShape {
            rows: self.shape.inner,
            inner: self.shape.rows,
            cols: 1,
        };
        self.session.upload(self.vector, x)?;
        self.session.gemm(
            self.projection,
            self.matrix,
            self.vector,
            self.shape,
            false,
            false,
        )?;
        self.session.gemm(
            self.gram,
            self.matrix,
            self.projection,
            transpose,
            true,
            false,
        )?;
        self.session
            .multiply(self.shift, self.diagonal, self.vector)?;
        // The input vector is dead now and is not an operand of the sum.
        self.session.axpy(self.vector, self.gram, self.shift, 1.0)?;
        out.copy_from_slice(&self.session.download(self.vector)?);
        Ok(())
    }
}

impl ComputeContext {
    /// Prepare a matrix-free operator on equal-length rows. Only parallel
    /// execution needs a temporary scalar for each row.
    pub fn shifted_gram<'a>(
        &'a self,
        rows: &'a [Vec<f64>],
        diagonal: &'a [f64],
    ) -> Result<ShiftedGram<'a>, ComputeError> {
        if diagonal.is_empty() || rows.iter().any(|row| row.len() != diagonal.len()) {
            return Err(ComputeError::InvalidInput("shifted Gram dimensions"));
        }
        let len = if self.threads() == 1 { 0 } else { rows.len() };
        let scratch = self.reserve::<f64>(len)?;
        Ok(ShiftedGram {
            context: self,
            rows,
            diagonal,
            projections: vec![0.0; len],
            _scratch: scratch,
            device: None,
        })
    }

    pub fn shifted_gram_with_backend<'a>(
        &'a self,
        backend: DenseBackend,
        rows: &'a [Vec<f64>],
        diagonal: &'a [f64],
    ) -> Result<ShiftedGram<'a>, ComputeError> {
        let mut gram = self.shifted_gram(rows, diagonal)?;
        if backend == DenseBackend::Cpu {
            return Ok(gram);
        }
        let shape = DenseShape {
            rows: rows.len(),
            inner: diagonal.len(),
            cols: 1,
        };
        gram.device = Some(if backend == DenseBackend::CudaNative {
            GramDevice::Resident(Box::new(ResidentGram::new(self, shape, rows, diagonal)?))
        } else {
            self.plan_dense(backend, shape)?;
            let len = shape.rows * shape.inner;
            let _staging = self.reserve::<f64>(len)?;
            let matrix = pack_rows(rows, len)?;
            GramDevice::Projection(Box::new(self.prepare_dense(backend, shape, &matrix)?))
        });
        Ok(gram)
    }
}

// Long inner products can exhaust the residual budget even at rank one.
fn projection(row: &[f64], x: &[f64]) -> f64 {
    let mut dot = 0.0;
    let mut compensation = 0.0;
    for (a, b) in row.iter().zip(x) {
        let term = a * b - compensation;
        let next = dot + term;
        compensation = (next - dot) - term;
        dot = next;
    }
    dot
}

impl ShiftedGram<'_> {
    /// Write `Xᵀ(X x) + d .* x`. CPU accumulation starts with the diagonal
    /// and visits rows in input order, even with parallel projections.
    /// Native CUDA evaluates both products and the shift in one session.
    pub fn apply(&mut self, x: &[f64], out: &mut [f64]) -> Result<(), ComputeError> {
        self.apply_inner(x, out, true)
    }

    /// Recompute a solver residual independently of device reduction order.
    pub fn apply_reference(&mut self, x: &[f64], out: &mut [f64]) -> Result<(), ComputeError> {
        self.apply_inner(x, out, false)
    }

    fn apply_inner(
        &mut self,
        x: &[f64],
        out: &mut [f64],
        use_device: bool,
    ) -> Result<(), ComputeError> {
        if x.len() != self.diagonal.len() || out.len() != x.len() {
            return Err(ComputeError::InvalidInput("shifted Gram vector dimensions"));
        }
        let projected = match self.device.as_mut().filter(|_| use_device) {
            Some(GramDevice::Resident(device)) => {
                let _readback = self.context.reserve::<f64>(out.len())?;
                return device.apply(x, out);
            }
            Some(GramDevice::Projection(device)) => Some(device.apply(x)?),
            None => None,
        };
        for ((y, d), value) in out.iter_mut().zip(self.diagonal).zip(x) {
            *y = d * value;
        }
        let mut accumulate = |row: &[f64], dot: f64| {
            for (y, a) in out.iter_mut().zip(row) {
                *y += dot * a;
            }
        };
        if let Some(values) = projected {
            for (row, dot) in self.rows.iter().zip(values) {
                accumulate(row, dot);
            }
        } else if self.context.threads() == 1 {
            for row in self.rows {
                accumulate(row, projection(row, x));
            }
        } else {
            self.context.for_each_mut(&mut self.projections, |i, dot| {
                *dot = projection(&self.rows[i], x);
            });
            for (row, &dot) in self.rows.iter().zip(&self.projections) {
                accumulate(row, dot);
            }
        }
        Ok(())
    }
}
