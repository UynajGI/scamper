//! CPU dense linear algebra. Matrices use nalgebra's logical row/column
//! indexing, including for strided views. Batches preserve input order and
//! report failures independently. Reservations cover per-call workspaces;
//! returned host matrices belong to the caller.

use nalgebra::{ComplexField, DMatrix, DVector, Dim, Dyn, Matrix, Storage, U1};

use super::{Complex64, ComputeContext, ComputeError};

mod factor;
mod gram;

type DynamicMatrix<T, S> = Matrix<T, Dyn, Dyn, S>;

pub use factor::{QrFactors, SolveReport, SvdFactors};
pub use gram::ShiftedGram;

/// Double-precision real or complex matrix elements.
pub trait LinalgScalar: ComplexField<RealField = f64> + Copy {}

impl LinalgScalar for f64 {}
impl LinalgScalar for Complex64 {}

/// Operation on a matrix before multiplication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixOp {
    Normal,
    Transpose,
    /// Conjugate transpose, not a plain transpose for complex inputs.
    Adjoint,
}

impl MatrixOp {
    fn shape(self, (rows, cols): (usize, usize)) -> (usize, usize) {
        match self {
            Self::Normal => (rows, cols),
            Self::Transpose | Self::Adjoint => (cols, rows),
        }
    }
}

/// Numerical failures are distinct from invalid data and resource errors.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum LinalgError {
    #[error(transparent)]
    Compute(#[from] ComputeError),
    #[error("singular matrix (zero LU pivot)")]
    Singular,
    #[error("Cholesky requires a Hermitian matrix")]
    NotHermitian,
    #[error("matrix is not positive definite")]
    NotPositiveDefinite,
    #[error("SVD failed to converge within {iterations} iterations")]
    NoConvergence { iterations: usize },
}

fn validate<T: LinalgScalar, C: Dim, S: Storage<T, Dyn, C>>(
    matrix: &Matrix<T, Dyn, C, S>,
    label: &'static str,
) -> Result<(), ComputeError> {
    if matrix.nrows() == 0 || matrix.ncols() == 0 {
        return Err(ComputeError::InvalidInput("empty matrix or vector"));
    }
    if matrix
        .iter()
        .any(|&x| !x.real().is_finite() || !x.imaginary().is_finite())
    {
        return Err(ComputeError::NonFinite(label));
    }
    Ok(())
}

impl ComputeContext {
    fn linalg_batch<T: Send>(
        &self,
        n: usize,
        operation: impl Fn(usize) -> Result<T, LinalgError> + Send + Sync,
    ) -> Vec<Result<T, LinalgError>> {
        let mut results = self.map_indexed(n, &operation);
        // An individual matrix may fit once competing workspaces drop.
        // Retry only allocation contention, never a numerical failure.
        if self.threads() > 1 {
            for (i, result) in results.iter_mut().enumerate() {
                if let Err(LinalgError::Compute(ComputeError::BudgetExceeded { .. })) = result {
                    *result = operation(i);
                }
            }
        }
        results
    }

    /// Compute `op(A) x` without materializing a transposed matrix.
    pub fn gemv<T: LinalgScalar>(
        &self,
        a: &DynamicMatrix<T, impl Storage<T, Dyn, Dyn>>,
        op: MatrixOp,
        x: &Matrix<T, Dyn, U1, impl Storage<T, Dyn, U1>>,
    ) -> Result<DVector<T>, LinalgError> {
        let (rows, cols) = op.shape(a.shape());
        if cols != x.len() {
            return Err(ComputeError::InvalidInput("gemv dimensions").into());
        }
        validate(a, "gemv matrix")?;
        validate(x, "gemv vector")?;
        let _output = self.reserve::<T>(rows)?;
        let y = match op {
            MatrixOp::Normal => a * x,
            MatrixOp::Transpose => a.tr_mul(x),
            MatrixOp::Adjoint => a.ad_mul(x),
        };
        validate(&y, "gemv result")?;
        Ok(y)
    }

    /// Compute `op(A) op(B)`. The two operations are independent.
    pub fn gemm<T: LinalgScalar>(
        &self,
        a: &DynamicMatrix<T, impl Storage<T, Dyn, Dyn>>,
        op_a: MatrixOp,
        b: &DynamicMatrix<T, impl Storage<T, Dyn, Dyn>>,
        op_b: MatrixOp,
    ) -> Result<DMatrix<T>, LinalgError> {
        let (rows, inner) = op_a.shape(a.shape());
        let (other, cols) = op_b.shape(b.shape());
        if inner != other {
            return Err(ComputeError::InvalidInput("gemm dimensions").into());
        }
        validate(a, "gemm left matrix")?;
        validate(b, "gemm right matrix")?;
        let len = rows.checked_mul(cols).ok_or(ComputeError::ShapeOverflow)?;
        let _output = self.reserve::<T>(len)?;
        let _scratch = self.reserve::<T>(if op_b == MatrixOp::Normal { 0 } else { b.len() })?;
        let product = match op_b {
            MatrixOp::Normal => multiply(a, op_a, b),
            MatrixOp::Transpose => multiply(a, op_a, &b.transpose()),
            MatrixOp::Adjoint => multiply(a, op_a, &b.adjoint()),
        };
        validate(&product, "gemm result")?;
        Ok(product)
    }

    /// Independent matrix-vector products with a common operation.
    pub fn gemv_batch<T: LinalgScalar>(
        &self,
        pairs: &[(DMatrix<T>, DVector<T>)],
        op: MatrixOp,
    ) -> Vec<Result<DVector<T>, LinalgError>> {
        self.linalg_batch(pairs.len(), |i| self.gemv(&pairs[i].0, op, &pairs[i].1))
    }

    /// Independent matrix products with common left and right operations.
    pub fn gemm_batch<T: LinalgScalar>(
        &self,
        pairs: &[(DMatrix<T>, DMatrix<T>)],
        op_a: MatrixOp,
        op_b: MatrixOp,
    ) -> Vec<Result<DMatrix<T>, LinalgError>> {
        self.linalg_batch(pairs.len(), |i| {
            self.gemm(&pairs[i].0, op_a, &pairs[i].1, op_b)
        })
    }
}

fn multiply<T: LinalgScalar>(
    a: &DynamicMatrix<T, impl Storage<T, Dyn, Dyn>>,
    op: MatrixOp,
    b: &DynamicMatrix<T, impl Storage<T, Dyn, Dyn>>,
) -> DMatrix<T> {
    match op {
        MatrixOp::Normal => a * b,
        MatrixOp::Transpose => a.tr_mul(b),
        MatrixOp::Adjoint => a.ad_mul(b),
    }
}
