//! Fixed-size real and complex factorizations and linear solves. Each batch
//! reuses one workspace sequentially; returned host matrices belong to the caller.

use std::marker::PhantomData;
use std::mem::size_of;

use nalgebra::{DMatrix, DVector};

use super::linalg::{LinalgError, LinalgScalar, QrFactors, SolveReport};
use super::resident::ResidentBackend;
use super::{Complex64, ComputeContext, ComputeError, MemoryReservation};
use ComputeError::{InvalidInput, ShapeOverflow};

#[cfg(feature = "cuda")]
mod cuda;

// Only construction needs to select a wire format. The public plans use
// linalg's scalar bound regardless of which backends were compiled in.
#[cfg(not(feature = "cuda"))]
use super::linalg::LinalgScalar as PlanScalar;
#[cfg(feature = "cuda")]
use cuda::PlanScalar;

/// Partial-pivot LU with `A[permutation, :] = L U` (zero-based row indices).
#[derive(Debug)]
pub struct LuFactors<T = f64> {
    pub l: DMatrix<T>,
    pub u: DMatrix<T>,
    pub permutation: Vec<usize>,
}

pub type ComplexLuFactors = LuFactors<Complex64>;

#[derive(Debug)]
enum Engine<T> {
    Cpu(ComputeContext, PhantomData<T>),
    #[cfg(feature = "cuda")]
    Cuda(cuda::Device<T>),
}

/// Thin QR for a fixed nonempty matrix shape, including wide matrices.
#[derive(Debug)]
pub struct QrPlan<T = f64> {
    rows: usize,
    cols: usize,
    engine: Engine<T>,
    host: MemoryReservation,
}

pub type ComplexQrPlan = QrPlan<Complex64>;

/// A plan for `n × n` matrices and `n × nrhs` right-hand sides.
#[derive(Debug)]
pub struct SolverPlan<T = f64> {
    qr: QrPlan<T>,
    nrhs: usize,
}

pub type ComplexSolverPlan = SolverPlan<Complex64>;

fn bytes<T>(rows: usize, cols: usize) -> Result<usize, ComputeError> {
    rows.checked_mul(cols)
        .and_then(|len| len.checked_mul(size_of::<T>()))
        .filter(|&len| len <= isize::MAX as usize)
        .ok_or(ShapeOverflow)
}

fn total(parts: &[usize]) -> Result<usize, ComputeError> {
    parts
        .iter()
        .copied()
        .try_fold(0usize, usize::checked_add)
        .ok_or(ShapeOverflow)
}

impl ComputeContext {
    /// Reserve the peak workspace once, independently of the batch length.
    pub fn prepare_solver(
        &self,
        backend: ResidentBackend,
        n: usize,
        nrhs: usize,
    ) -> Result<SolverPlan, ComputeError> {
        let qr = self.factor_plan(backend, n, n, Some(nrhs))?;
        Ok(SolverPlan { qr, nrhs })
    }

    /// Prepare a square solver for complex double-precision inputs.
    pub fn prepare_complex_solver(
        &self,
        backend: ResidentBackend,
        n: usize,
        nrhs: usize,
    ) -> Result<ComplexSolverPlan, ComputeError> {
        let qr = self.factor_plan(backend, n, n, Some(nrhs))?;
        Ok(SolverPlan { qr, nrhs })
    }

    /// Prepare real thin QR for `rows × cols` inputs.
    pub fn prepare_qr(
        &self,
        backend: ResidentBackend,
        rows: usize,
        cols: usize,
    ) -> Result<QrPlan, ComputeError> {
        self.factor_plan(backend, rows, cols, None)
    }

    /// Prepare complex thin QR for `rows × cols` inputs.
    pub fn prepare_complex_qr(
        &self,
        backend: ResidentBackend,
        rows: usize,
        cols: usize,
    ) -> Result<ComplexQrPlan, ComputeError> {
        self.factor_plan(backend, rows, cols, None)
    }

    // Only square solvers request RHS storage. The host reservation for QR
    // alone excludes LU, permutations and solves, even when rows == cols.
    fn factor_plan<T: PlanScalar>(
        &self,
        backend: ResidentBackend,
        rows: usize,
        cols: usize,
        nrhs: Option<usize>,
    ) -> Result<QrPlan<T>, ComputeError> {
        if rows == 0 || cols == 0 || nrhs == Some(0) {
            return Err(InvalidInput("empty solver dimension"));
        }
        let a = bytes::<T>(rows, cols)?;
        let b = nrhs.map(|rhs| bytes::<T>(rows, rhs)).transpose()?;
        let (engine, host) = match backend {
            ResidentBackend::Cpu => {
                // Match linalg's per-call reservations. LU::unpack reuses the
                // packed matrix for L; its swap sequence lives alongside U.
                let mut peak = total(&[a, a, a, a])?;
                if let Some(b) = b {
                    let pivots = bytes::<(usize, usize)>(rows, 1)?;
                    let permutation = bytes::<usize>(rows, 1)?;
                    let lu = total(&[a, a, pivots, permutation])?;
                    let solve = total(&[a, pivots, b, b])?;
                    peak = peak.max(lu).max(solve);
                }
                let host = self.reserve_bytes(peak)?;
                // Account linalg scratch against this reservation, not twice
                // against the preparing context.
                let context = ComputeContext::cpu(1, host.bytes())?;
                (Engine::Cpu(context, PhantomData), host)
            }
            #[cfg(feature = "cuda")]
            ResidentBackend::CudaNative => {
                let (device, host) = cuda::Device::<T>::prepare(self, rows, cols, nrhs)?;
                (Engine::Cuda(device), host)
            }
            #[cfg(not(feature = "cuda"))]
            ResidentBackend::CudaNative => {
                return Err(ComputeError::Unsupported("CUDA solver requires cuda"));
            }
        };
        Ok(QrPlan {
            rows,
            cols,
            engine,
            host,
        })
    }
}

fn compute_error(error: LinalgError) -> ComputeError {
    match error {
        LinalgError::Compute(error) => error,
        LinalgError::NotHermitian => InvalidInput("Cholesky requires a Hermitian matrix"),
        other => ComputeError::Execution(other.to_string()),
    }
}

impl<T: LinalgScalar> QrPlan<T> {
    pub fn name(&self) -> &str {
        match &self.engine {
            Engine::Cpu(..) => "carlo-cpu",
            #[cfg(feature = "cuda")]
            Engine::Cuda(device) => device.name(),
        }
    }

    /// Total bytes reserved on the preparing context until this plan drops.
    pub fn workspace_bytes(&self) -> usize {
        match &self.engine {
            Engine::Cpu(..) => self.host.bytes(),
            #[cfg(feature = "cuda")]
            Engine::Cuda(device) => self.host.bytes() + device.workspace_bytes(),
        }
    }

    fn check_matrix(&self, a: &DMatrix<T>) -> Result<(), ComputeError> {
        if a.shape() != (self.rows, self.cols) {
            return Err(InvalidInput("solver matrix dimensions"));
        }
        // As in CPU linalg, reject non-finite entries before symmetry checks.
        #[cfg(feature = "cuda")]
        if let Engine::Cuda(_) = &self.engine {
            cuda::finite(a.as_slice(), "solver matrix")?;
        }
        Ok(())
    }

    /// Return `Q(m, r)` and `R(r, n)` for `r = min(m, n)`, even at deficient rank.
    pub fn qr(&mut self, a: &DMatrix<T>) -> Result<QrFactors<T>, ComputeError> {
        self.check_matrix(a)?;
        match &mut self.engine {
            Engine::Cpu(context, _) => context.qr(a).map_err(compute_error),
            #[cfg(feature = "cuda")]
            Engine::Cuda(device) => device.qr(a),
        }
    }

    pub fn qr_batch(&mut self, inputs: &[DMatrix<T>]) -> Vec<Result<QrFactors<T>, ComputeError>> {
        inputs.iter().map(|a| self.qr(a)).collect()
    }
}

impl<T: LinalgScalar> SolverPlan<T> {
    pub fn name(&self) -> &str {
        self.qr.name()
    }

    /// Total bytes reserved on the preparing context until this plan drops.
    pub fn workspace_bytes(&self) -> usize {
        self.qr.workspace_bytes()
    }

    /// Factor a nonsingular matrix using partial pivoting.
    pub fn lu(&mut self, a: &DMatrix<T>) -> Result<LuFactors<T>, ComputeError> {
        self.qr.check_matrix(a)?;
        match &mut self.qr.engine {
            Engine::Cpu(context, _) => {
                let (p, l, u) = context.lu(a).map_err(compute_error)?.unpack();
                let mut rows = DVector::from_iterator(a.nrows(), 0..a.nrows());
                p.permute_rows(&mut rows);
                Ok(LuFactors {
                    l,
                    u,
                    permutation: rows.data.into(),
                })
            }
            #[cfg(feature = "cuda")]
            Engine::Cuda(device) => device.lu(a),
        }
    }

    /// QR decomposition, including rank-deficient matrices.
    pub fn qr(&mut self, a: &DMatrix<T>) -> Result<QrFactors<T>, ComputeError> {
        self.qr.qr(a)
    }

    /// Lower Cholesky factor of an exactly Hermitian positive-definite matrix.
    pub fn cholesky(&mut self, a: &DMatrix<T>) -> Result<DMatrix<T>, ComputeError> {
        self.qr.check_matrix(a)?;
        match &mut self.qr.engine {
            Engine::Cpu(context, _) => context.cholesky(a).map_err(compute_error),
            #[cfg(feature = "cuda")]
            Engine::Cuda(device) => device.cholesky(a),
        }
    }

    /// Solve `A X = B`, checking the residual on the CPU against the inputs.
    pub fn solve(
        &mut self,
        a: &DMatrix<T>,
        b: &DMatrix<T>,
    ) -> Result<SolveReport<T>, ComputeError> {
        self.qr.check_matrix(a)?;
        if b.shape() != (self.qr.rows, self.nrhs) {
            return Err(InvalidInput("solver right-hand side dimensions"));
        }
        match &mut self.qr.engine {
            Engine::Cpu(context, _) => context.solve(a, b).map_err(compute_error),
            #[cfg(feature = "cuda")]
            Engine::Cuda(device) => device.solve(a, b),
        }
    }

    pub fn lu_batch(&mut self, inputs: &[DMatrix<T>]) -> Vec<Result<LuFactors<T>, ComputeError>> {
        inputs.iter().map(|a| self.lu(a)).collect()
    }

    pub fn qr_batch(&mut self, inputs: &[DMatrix<T>]) -> Vec<Result<QrFactors<T>, ComputeError>> {
        self.qr.qr_batch(inputs)
    }

    pub fn cholesky_batch(
        &mut self,
        inputs: &[DMatrix<T>],
    ) -> Vec<Result<DMatrix<T>, ComputeError>> {
        inputs.iter().map(|a| self.cholesky(a)).collect()
    }

    pub fn solve_batch(
        &mut self,
        inputs: &[(DMatrix<T>, DMatrix<T>)],
    ) -> Vec<Result<SolveReport<T>, ComputeError>> {
        inputs.iter().map(|(a, b)| self.solve(a, b)).collect()
    }
}
