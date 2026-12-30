//! Fixed-size real factorizations and linear solves. Each batch reuses one
//! workspace sequentially; returned host matrices belong to the caller.

use std::mem::size_of;

use nalgebra::{DMatrix, DVector};

use super::linalg::{LinalgError, QrFactors, SolveReport};
use super::resident::ResidentBackend;
#[cfg(feature = "cuda")]
use super::{array::finite, cuda_dense::CudaDense};
use super::{ComputeContext, ComputeError, MemoryReservation};
use ComputeError::{InvalidInput, ShapeOverflow};

/// Partial-pivot LU with `A[permutation, :] = L U` (zero-based row indices).
#[derive(Debug)]
pub struct LuFactors {
    pub l: DMatrix<f64>,
    pub u: DMatrix<f64>,
    pub permutation: Vec<usize>,
}

#[derive(Debug)]
enum Engine {
    Cpu(ComputeContext),
    #[cfg(feature = "cuda")]
    Cuda {
        device: Box<CudaDense>,
        workspace: MemoryReservation,
    },
}

/// A plan for `n × n` matrices and `n × nrhs` right-hand sides.
#[derive(Debug)]
pub struct SolverPlan {
    n: usize,
    nrhs: usize,
    engine: Engine,
    host: MemoryReservation,
}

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
        if n == 0 || nrhs == 0 {
            return Err(InvalidInput("empty solver dimension"));
        }
        let a = bytes::<f64>(n, n)?;
        let b = bytes::<f64>(n, nrhs)?;
        let permutation = bytes::<usize>(n, 1)?;
        let (engine, host) = match backend {
            ResidentBackend::Cpu => {
                // Match linalg's per-call reservations. LU::unpack reuses the
                // packed matrix for L; its swap sequence lives alongside U.
                let pivots = bytes::<(usize, usize)>(n, 1)?;
                let lu = total(&[a, a, pivots, permutation])?;
                let qr = total(&[a, a, a, a])?;
                let solve = total(&[a, pivots, b, b])?;
                let host = self.reserve_bytes(lu.max(qr).max(solve))?;
                // Bound linalg's internal accounting to this reservation instead
                // of charging its scratch a second time to the parent context.
                let context = ComputeContext::cpu(1, host.bytes())?;
                (Engine::Cpu(context), host)
            }
            #[cfg(feature = "cuda")]
            ResidentBackend::CudaNative => {
                if i32::try_from(n).is_err() || i32::try_from(nrhs).is_err() {
                    return Err(ShapeOverflow);
                }
                // Inputs are borrowed. LU reuses the reply for U; QR splits
                // the reply into two matrices; solve also materializes A X.
                let lu = total(&[a, bytes::<f64>(n, 1)?, a, permutation])?;
                let qr = total(&[a, a, a])?;
                let solve = total(&[b, b])?;
                let host = self.reserve_bytes(lu.max(qr).max(solve))?;
                let limit = self.memory_limit_bytes() - self.reserved_bytes();
                let device = Box::new(CudaDense::solver(n, nrhs, limit)?);
                // The worker reports all explicit device allocations, including
                // operands and pivots, not just the library scratch buffer.
                let workspace = self.reserve_bytes(device.workspace_bytes())?;
                (Engine::Cuda { device, workspace }, host)
            }
            #[cfg(not(feature = "cuda"))]
            ResidentBackend::CudaNative => {
                return Err(ComputeError::Unsupported("CUDA solver requires cuda"));
            }
        };
        Ok(SolverPlan {
            n,
            nrhs,
            engine,
            host,
        })
    }
}

fn compute_error(error: LinalgError) -> ComputeError {
    match error {
        LinalgError::Compute(error) => error,
        LinalgError::NotHermitian => InvalidInput("Cholesky requires a symmetric matrix"),
        other => ComputeError::Execution(other.to_string()),
    }
}

impl SolverPlan {
    pub fn name(&self) -> &str {
        match &self.engine {
            Engine::Cpu(_) => "carlo-cpu",
            #[cfg(feature = "cuda")]
            Engine::Cuda { device, .. } => device.name(),
        }
    }

    /// Total bytes reserved on the preparing context until this plan drops.
    pub fn workspace_bytes(&self) -> usize {
        match &self.engine {
            Engine::Cpu(_) => self.host.bytes(),
            #[cfg(feature = "cuda")]
            Engine::Cuda { workspace, .. } => self.host.bytes() + workspace.bytes(),
        }
    }

    fn check_matrix(&self, a: &DMatrix<f64>) -> Result<(), ComputeError> {
        if a.shape() != (self.n, self.n) {
            return Err(InvalidInput("solver matrix dimensions"));
        }
        // CPU linalg already checks its inputs before factoring.
        #[cfg(feature = "cuda")]
        if let Engine::Cuda { .. } = &self.engine {
            finite(a.as_slice(), "solver matrix")?;
        }
        Ok(())
    }

    /// Factor a nonsingular matrix using partial pivoting.
    pub fn lu(&mut self, a: &DMatrix<f64>) -> Result<LuFactors, ComputeError> {
        self.check_matrix(a)?;
        let n = self.n;
        match &mut self.engine {
            Engine::Cpu(context) => {
                let (p, l, u) = context.lu(a).map_err(compute_error)?.unpack();
                let mut rows = DVector::from_iterator(n, 0..n);
                p.permute_rows(&mut rows);
                Ok(LuFactors {
                    l,
                    u,
                    permutation: rows.data.into(),
                })
            }
            #[cfg(feature = "cuda")]
            Engine::Cuda { device, .. } => {
                let mut packed = factor(device, b"LU!!", a, &[], a.len() + n)?;
                let mut permutation: Vec<_> = (0..n).collect();
                for (i, &pivot) in packed[a.len()..].iter().enumerate() {
                    if pivot.fract() != 0.0 || pivot < i as f64 || pivot >= n as f64 {
                        return Err(ComputeError::Execution("invalid CUDA LU pivot".into()));
                    }
                    permutation.swap(i, pivot as usize);
                }
                packed.truncate(a.len());
                let mut u = DMatrix::from_vec(n, n, packed);
                let mut l = DMatrix::identity(n, n);
                for j in 0..n {
                    if u[(j, j)] == 0.0 {
                        return Err(compute_error(LinalgError::Singular));
                    }
                    for i in j + 1..n {
                        l[(i, j)] = u[(i, j)];
                        u[(i, j)] = 0.0;
                    }
                }
                Ok(LuFactors { l, u, permutation })
            }
        }
    }

    /// QR decomposition, including rank-deficient matrices.
    pub fn qr(&mut self, a: &DMatrix<f64>) -> Result<QrFactors<f64>, ComputeError> {
        self.check_matrix(a)?;
        match &mut self.engine {
            Engine::Cpu(context) => context.qr(a).map_err(compute_error),
            #[cfg(feature = "cuda")]
            Engine::Cuda { device, .. } => {
                let mut q = factor(device, b"QR!!", a, &[], 2 * a.len())?;
                let r = q.split_off(a.len());
                q.shrink_to_fit();
                Ok(QrFactors {
                    q: DMatrix::from_vec(self.n, self.n, q),
                    r: DMatrix::from_vec(self.n, self.n, r),
                })
            }
        }
    }

    /// Lower Cholesky factor of an exactly symmetric positive-definite matrix.
    pub fn cholesky(&mut self, a: &DMatrix<f64>) -> Result<DMatrix<f64>, ComputeError> {
        self.check_matrix(a)?;
        match &mut self.engine {
            Engine::Cpu(context) => context.cholesky(a).map_err(compute_error),
            #[cfg(feature = "cuda")]
            Engine::Cuda { device, .. } => {
                for j in 0..self.n {
                    for i in j + 1..self.n {
                        if a[(i, j)] != a[(j, i)] {
                            return Err(compute_error(LinalgError::NotHermitian));
                        }
                    }
                }
                let values = factor(device, b"CHOL", a, &[], a.len())?;
                let mut l = DMatrix::from_vec(self.n, self.n, values);
                if (0..self.n).any(|i| l[(i, i)] <= 0.0) {
                    return Err(compute_error(LinalgError::NotPositiveDefinite));
                }
                l.fill_upper_triangle(0.0, 1);
                Ok(l)
            }
        }
    }

    /// Solve `A X = B`, checking the residual on the CPU against the inputs.
    pub fn solve(
        &mut self,
        a: &DMatrix<f64>,
        b: &DMatrix<f64>,
    ) -> Result<SolveReport<f64>, ComputeError> {
        self.check_matrix(a)?;
        if b.shape() != (self.n, self.nrhs) {
            return Err(InvalidInput("solver right-hand side dimensions"));
        }
        match &mut self.engine {
            Engine::Cpu(context) => context.solve(a, b).map_err(compute_error),
            #[cfg(feature = "cuda")]
            Engine::Cuda { device, .. } => {
                let values = factor(device, b"SOLV", a, b.as_slice(), b.len())?;
                let solution = DMatrix::from_vec(self.n, self.nrhs, values);
                let ax = a * &solution;
                let mut norm = 0.0_f64;
                let mut scale = 0.0_f64;
                for (&lhs, &rhs) in ax.iter().zip(b.iter()) {
                    norm = norm.hypot(lhs - rhs);
                    scale = scale.hypot(rhs);
                }
                let relative_residual = if scale == 0.0 { norm } else { norm / scale };
                if !scale.is_finite() || !relative_residual.is_finite() {
                    return Err(ComputeError::NonFinite("linear residual"));
                }
                Ok(SolveReport {
                    solution,
                    relative_residual,
                })
            }
        }
    }

    pub fn lu_batch(&mut self, inputs: &[DMatrix<f64>]) -> Vec<Result<LuFactors, ComputeError>> {
        inputs.iter().map(|a| self.lu(a)).collect()
    }

    pub fn qr_batch(
        &mut self,
        inputs: &[DMatrix<f64>],
    ) -> Vec<Result<QrFactors<f64>, ComputeError>> {
        inputs.iter().map(|a| self.qr(a)).collect()
    }

    pub fn cholesky_batch(
        &mut self,
        inputs: &[DMatrix<f64>],
    ) -> Vec<Result<DMatrix<f64>, ComputeError>> {
        inputs.iter().map(|a| self.cholesky(a)).collect()
    }

    pub fn solve_batch(
        &mut self,
        inputs: &[(DMatrix<f64>, DMatrix<f64>)],
    ) -> Vec<Result<SolveReport<f64>, ComputeError>> {
        inputs.iter().map(|(a, b)| self.solve(a, b)).collect()
    }
}

#[cfg(feature = "cuda")]
fn factor(
    device: &mut CudaDense,
    tag: &[u8; 4],
    a: &DMatrix<f64>,
    b: &[f64],
    output_len: usize,
) -> Result<Vec<f64>, ComputeError> {
    finite(b, "right-hand side")?;
    let values = device.factor(tag, a.as_slice(), b, output_len)?;
    if values.len() != output_len {
        return Err(ComputeError::Execution(
            "incorrect CUDA solver output length".into(),
        ));
    }
    finite(&values, "CUDA solver output")?;
    Ok(values)
}
