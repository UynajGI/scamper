//! Typed dispatch for the legacy real solver and the CS02 solver/QR frames.

use super::super::cuda_dense::CudaDense;
use super::{
    bytes, compute_error, total, Complex64, ComputeContext, ComputeError, DMatrix, LinalgError,
    LinalgScalar, LuFactors, MemoryReservation, QrFactors, ShapeOverflow, SolveReport,
};

type Factor<T> = fn(&mut CudaDense, &[u8; 4], &[T], &[T], usize) -> Result<Vec<T>, ComputeError>;

pub(super) trait PlanScalar: LinalgScalar {
    const COMPLEX: bool;
    const FACTOR: Factor<Self>;
}

impl PlanScalar for f64 {
    const COMPLEX: bool = false;
    const FACTOR: Factor<Self> = CudaDense::factor;
}

impl PlanScalar for Complex64 {
    const COMPLEX: bool = true;
    const FACTOR: Factor<Self> = CudaDense::factor_complex;
}

#[derive(Debug)]
pub(super) struct Device<T> {
    worker: Box<CudaDense>,
    workspace: MemoryReservation,
    factor: Factor<T>,
}

impl<T: PlanScalar> Device<T> {
    pub(super) fn prepare(
        context: &ComputeContext,
        rows: usize,
        cols: usize,
        nrhs: Option<usize>,
    ) -> Result<(Device<T>, MemoryReservation), ComputeError> {
        for dim in [rows, cols, nrhs.unwrap_or(1)] {
            i32::try_from(dim).map_err(|_| ShapeOverflow)?;
        }
        // The response holds Q followed by R. Splitting it copies just R.
        let rank = rows.min(cols);
        let q = bytes::<T>(rows, rank)?;
        let r = bytes::<T>(rank, cols)?;
        let mut peak = total(&[q, r, r])?;
        if let Some(nrhs) = nrhs {
            // LU reuses the packed response for U. Solve materializes X and A X.
            let a = bytes::<T>(rows, cols)?;
            let b = bytes::<T>(rows, nrhs)?;
            let swaps = bytes::<T>(rows, 1)?;
            let permutation = bytes::<usize>(rows, 1)?;
            let lu = total(&[a, swaps, a, permutation])?;
            peak = peak.max(lu).max(total(&[b, b])?);
        }
        let host = context.reserve_bytes(peak)?;
        let limit = context.memory_limit_bytes() - context.reserved_bytes();
        let ordinal = context.cuda_ordinal();
        let worker = Box::new(match nrhs {
            Some(rhs) if !T::COMPLEX => CudaDense::solver(rows, rhs, limit, ordinal)?,
            _ => CudaDense::solver_v2(T::COMPLEX, rows, cols, nrhs.unwrap_or(1), limit, ordinal)?,
        });
        // The worker already counts operands, pivots and library scratch.
        let workspace = context.reserve_bytes(worker.workspace_bytes())?;
        let device = Device {
            worker,
            workspace,
            factor: T::FACTOR,
        };
        Ok((device, host))
    }
}

pub(super) fn finite<T: LinalgScalar>(
    values: &[T],
    label: &'static str,
) -> Result<(), ComputeError> {
    if values
        .iter()
        .any(|&v| !v.real().is_finite() || !v.imaginary().is_finite())
    {
        return Err(ComputeError::NonFinite(label));
    }
    Ok(())
}

impl<T: LinalgScalar> Device<T> {
    pub(super) fn name(&self) -> &str {
        self.worker.name()
    }

    pub(super) fn workspace_bytes(&self) -> usize {
        self.workspace.bytes()
    }

    fn factor(
        &mut self,
        tag: &[u8; 4],
        a: &DMatrix<T>,
        b: &[T],
        output_len: usize,
    ) -> Result<Vec<T>, ComputeError> {
        finite(b, "right-hand side")?;
        let values = (self.factor)(&mut self.worker, tag, a.as_slice(), b, output_len)?;
        if values.len() != output_len {
            return Err(ComputeError::Execution(
                "incorrect CUDA solver output length".into(),
            ));
        }
        finite(&values, "CUDA solver output")?;
        Ok(values)
    }

    pub(super) fn lu(&mut self, a: &DMatrix<T>) -> Result<LuFactors<T>, ComputeError> {
        let n = a.nrows();
        let mut packed = self.factor(b"LU!!", a, &[], a.len() + n)?;
        let mut permutation: Vec<_> = (0..n).collect();
        for (i, &value) in packed[a.len()..].iter().enumerate() {
            let pivot = value.real();
            if value.imaginary() != 0.0
                || pivot.fract() != 0.0
                || pivot < i as f64
                || pivot >= n as f64
            {
                return Err(ComputeError::Execution("invalid CUDA LU pivot".into()));
            }
            permutation.swap(i, pivot as usize);
        }
        packed.truncate(a.len());
        let mut u = DMatrix::from_vec(n, n, packed);
        let mut l = DMatrix::identity(n, n);
        for j in 0..n {
            if u[(j, j)] == T::zero() {
                return Err(compute_error(LinalgError::Singular));
            }
            for i in j + 1..n {
                l[(i, j)] = u[(i, j)];
                u[(i, j)] = T::zero();
            }
        }
        Ok(LuFactors { l, u, permutation })
    }

    pub(super) fn qr(&mut self, a: &DMatrix<T>) -> Result<QrFactors<T>, ComputeError> {
        let (rows, cols) = a.shape();
        let rank = rows.min(cols);
        // Both lengths and their sum were checked in bytes at preparation.
        let q_len = rows * rank;
        let mut q = self.factor(b"QR!!", a, &[], q_len + rank * cols)?;
        let r = q.split_off(q_len);
        q.shrink_to_fit();
        Ok(QrFactors {
            q: DMatrix::from_vec(rows, rank, q),
            r: DMatrix::from_vec(rank, cols, r),
        })
    }

    pub(super) fn cholesky(&mut self, a: &DMatrix<T>) -> Result<DMatrix<T>, ComputeError> {
        let n = a.nrows();
        for j in 0..n {
            for i in j..n {
                if a[(i, j)] != a[(j, i)].conjugate() {
                    return Err(compute_error(LinalgError::NotHermitian));
                }
            }
        }
        let values = self.factor(b"CHOL", a, &[], a.len())?;
        let mut l = DMatrix::from_vec(n, n, values);
        if (0..n).any(|i| l[(i, i)].real() <= 0.0 || l[(i, i)].imaginary() != 0.0) {
            return Err(compute_error(LinalgError::NotPositiveDefinite));
        }
        l.fill_upper_triangle(T::zero(), 1);
        Ok(l)
    }

    pub(super) fn solve(
        &mut self,
        a: &DMatrix<T>,
        b: &DMatrix<T>,
    ) -> Result<SolveReport<T>, ComputeError> {
        let values = self.factor(b"SOLV", a, b.as_slice(), b.len())?;
        let solution = DMatrix::from_vec(b.nrows(), b.ncols(), values);
        let ax = a * &solution;
        let mut norm = 0.0_f64;
        let mut scale = 0.0_f64;
        for (&lhs, &rhs) in ax.iter().zip(b.iter()) {
            norm = norm.hypot((lhs - rhs).modulus());
            scale = scale.hypot(rhs.modulus());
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
