use super::super::dense::{DenseBackend, DenseMatrix, DenseShape};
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
    device: Option<Box<DenseMatrix>>,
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
        self.plan_dense(backend, shape)?;
        let _staging = self.reserve::<f64>(shape.rows * shape.inner)?;
        let mut matrix = Vec::with_capacity(shape.rows * shape.inner);
        for row in rows {
            matrix.extend_from_slice(row);
        }
        gram.device = Some(Box::new(self.prepare_dense(backend, shape, &matrix)?));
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
    /// Write `Xᵀ(X x) + d .* x`. The diagonal contribution comes first,
    /// then rows in input order, even when their projections run in parallel.
    /// IEEE non-finite values propagate to the caller's iterative diagnostics.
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
        let projected = self
            .device
            .as_mut()
            .filter(|_| use_device)
            .map(|device| device.apply(x))
            .transpose()?;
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
