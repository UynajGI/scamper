use nalgebra::{linalg::LU, DMatrix, DVector, Dim, Dyn, Matrix, Storage};

use super::{validate, ComputeContext, ComputeError, LinalgError, LinalgScalar};

/// Thin QR: `A = Q R`, with `min(rows, cols)` orthonormal columns in Q.
#[derive(Debug)]
pub struct QrFactors<T: LinalgScalar> {
    pub q: DMatrix<T>,
    pub r: DMatrix<T>,
}

/// Thin SVD: `A = U diag(singular_values) Vᴴ`.
#[derive(Debug)]
pub struct SvdFactors<T: LinalgScalar> {
    pub u: DMatrix<T>,
    pub singular_values: DVector<f64>,
    /// Conjugate transpose of the right singular vectors.
    pub v_t: DMatrix<T>,
    /// Number of singular values above `max(rows, cols) * eps * sigma_max`.
    pub rank: usize,
}

type LinearSystem<T, C, S> = (DMatrix<T>, Matrix<T, Dyn, C, S>);

/// Solution of `A X = B` with one or more right-hand sides.
#[derive(Debug)]
pub struct SolveReport<T: LinalgScalar> {
    pub solution: DMatrix<T>,
    /// Recomputed `||A X - B||_F / ||B||_F`; absolute norm for zero B.
    pub relative_residual: f64,
}

fn workspace(len: usize, copies: usize) -> Result<usize, ComputeError> {
    len.checked_mul(copies).ok_or(ComputeError::ShapeOverflow)
}

fn square<T: LinalgScalar>(
    a: &Matrix<T, Dyn, Dyn, impl Storage<T, Dyn, Dyn>>,
) -> Result<(), ComputeError> {
    if !a.is_square() {
        return Err(ComputeError::InvalidInput("expected a square matrix"));
    }
    validate(a, "coefficient matrix")
}

fn frobenius<T: LinalgScalar>(values: impl Iterator<Item = T>) -> f64 {
    values.fold(0.0_f64, |norm, v| norm.hypot(v.modulus()))
}

impl ComputeContext {
    /// Householder QR, including for rectangular and rank-deficient inputs.
    pub fn qr<T: LinalgScalar>(
        &self,
        a: &Matrix<T, Dyn, Dyn, impl Storage<T, Dyn, Dyn>>,
    ) -> Result<QrFactors<T>, LinalgError> {
        validate(a, "QR matrix")?;
        // Packed reflectors, diagonal, Q and R.
        let _work = self.reserve::<T>(workspace(a.len(), 4)?)?;
        let (q, r) = a.clone_owned().qr().unpack();
        validate(&q, "QR orthogonal factor")?;
        validate(&r, "QR triangular factor")?;
        Ok(QrFactors { q, r })
    }

    /// Partial-pivot LU of a nonsingular square matrix, `P A = L U`.
    pub fn lu<T: LinalgScalar>(
        &self,
        a: &Matrix<T, Dyn, Dyn, impl Storage<T, Dyn, Dyn>>,
    ) -> Result<LU<T, Dyn, Dyn>, LinalgError> {
        square(a)?;
        let _work = self.reserve::<T>(workspace(a.len(), 2)?)?;
        let _pivots = self.reserve::<(usize, usize)>(a.nrows())?;
        let lu = a.clone_owned().lu();
        if !lu.is_invertible() {
            return Err(LinalgError::Singular);
        }
        validate(&lu.l(), "LU lower factor")?;
        validate(&lu.u(), "LU upper factor")?;
        Ok(lu)
    }

    /// Return the lower factor `L` of `A = L Lᴴ`. Both triangles must be
    /// supplied and exactly Hermitian; neither is silently discarded.
    pub fn cholesky<T: LinalgScalar>(
        &self,
        a: &Matrix<T, Dyn, Dyn, impl Storage<T, Dyn, Dyn>>,
    ) -> Result<DMatrix<T>, LinalgError> {
        square(a)?;
        for i in 0..a.nrows() {
            for j in 0..=i {
                if a[(i, j)] != a[(j, i)].conjugate() {
                    return Err(LinalgError::NotHermitian);
                }
            }
        }
        let _work = self.reserve::<T>(a.len())?;
        let l = a
            .clone_owned()
            .cholesky()
            .ok_or(LinalgError::NotPositiveDefinite)?
            .unpack();
        validate(&l, "Cholesky factor")?;
        // Complex square roots also exist for negative pivots.
        if (0..l.nrows()).any(|i| l[(i, i)].real() <= 0.0 || l[(i, i)].imaginary() != 0.0) {
            return Err(LinalgError::NotPositiveDefinite);
        }
        Ok(l)
    }

    /// Bounded SVD. A deficient numerical rank is a result, not a failure.
    pub fn svd<T: LinalgScalar>(
        &self,
        a: &Matrix<T, Dyn, Dyn, impl Storage<T, Dyn, Dyn>>,
    ) -> Result<SvdFactors<T>, LinalgError> {
        validate(a, "SVD matrix")?;
        let dim = a.nrows().max(a.ncols());
        let iterations = workspace(dim, 100)?;
        // Bidiagonal reduction, thin factors, work vectors and sorting.
        let _work = self.reserve::<T>(workspace(a.len(), 8)?)?;
        let svd = a
            .clone_owned()
            .try_svd(true, true, f64::EPSILON, iterations)
            .ok_or(LinalgError::NoConvergence { iterations })?;
        let (Some(u), Some(v_t)) = (svd.u, svd.v_t) else {
            return Err(ComputeError::Execution("SVD omitted singular vectors".into()).into());
        };
        let singular_values = svd.singular_values;
        validate(&singular_values, "singular values")?;
        validate(&u, "left singular vectors")?;
        validate(&v_t, "right singular vectors")?;
        let cutoff = (dim as f64 * f64::EPSILON) * singular_values[0];
        let rank = singular_values.iter().filter(|&&s| s > cutoff).count();
        Ok(SvdFactors {
            u,
            singular_values,
            v_t,
            rank,
        })
    }

    /// Solve a square system by partial-pivot LU and check the solution
    /// against the original matrix, not the packed factorization. A vector
    /// right-hand side yields a single-column solution matrix.
    pub fn solve<T: LinalgScalar, C: Dim>(
        &self,
        a: &Matrix<T, Dyn, Dyn, impl Storage<T, Dyn, Dyn>>,
        b: &Matrix<T, Dyn, C, impl Storage<T, Dyn, C>>,
    ) -> Result<SolveReport<T>, LinalgError> {
        square(a)?;
        if a.nrows() != b.nrows() {
            return Err(ComputeError::InvalidInput("solve dimensions").into());
        }
        validate(b, "right-hand side")?;
        let _matrix = self.reserve::<T>(a.len())?;
        let _pivots = self.reserve::<(usize, usize)>(a.nrows())?;
        let _work = self.reserve::<T>(workspace(b.len(), 2)?)?;
        let mut solution = DMatrix::from_iterator(b.nrows(), b.ncols(), b.iter().copied());
        if !a.clone_owned().lu().solve_mut(&mut solution) {
            return Err(LinalgError::Singular);
        }
        validate(&solution, "linear solution")?;
        let ax = a * &solution;
        let norm = frobenius(ax.iter().zip(b.iter()).map(|(&lhs, &rhs)| lhs - rhs));
        let scale = frobenius(b.iter().copied());
        let relative_residual = if scale == 0.0 { norm } else { norm / scale };
        if !scale.is_finite() || !relative_residual.is_finite() {
            return Err(ComputeError::NonFinite("linear residual").into());
        }
        Ok(SolveReport {
            solution,
            relative_residual,
        })
    }

    /// Independent thin QR factorizations, in input order.
    pub fn qr_batch<T: LinalgScalar>(
        &self,
        matrices: &[DMatrix<T>],
    ) -> Vec<Result<QrFactors<T>, LinalgError>> {
        self.linalg_batch(matrices.len(), |i| self.qr(&matrices[i]))
    }

    /// Independent partial-pivot LU factorizations, in input order.
    pub fn lu_batch<T: LinalgScalar>(
        &self,
        matrices: &[DMatrix<T>],
    ) -> Vec<Result<LU<T, Dyn, Dyn>, LinalgError>> {
        self.linalg_batch(matrices.len(), |i| self.lu(&matrices[i]))
    }

    /// Independent Cholesky factorizations, in input order.
    pub fn cholesky_batch<T: LinalgScalar>(
        &self,
        matrices: &[DMatrix<T>],
    ) -> Vec<Result<DMatrix<T>, LinalgError>> {
        self.linalg_batch(matrices.len(), |i| self.cholesky(&matrices[i]))
    }

    /// Independent thin SVDs, in input order.
    pub fn svd_batch<T: LinalgScalar>(
        &self,
        matrices: &[DMatrix<T>],
    ) -> Vec<Result<SvdFactors<T>, LinalgError>> {
        self.linalg_batch(matrices.len(), |i| self.svd(&matrices[i]))
    }

    /// Solve independent `(A, B)` systems. Sizes may differ between items.
    pub fn solve_batch<T, C, S>(
        &self,
        systems: &[LinearSystem<T, C, S>],
    ) -> Vec<Result<SolveReport<T>, LinalgError>>
    where
        T: LinalgScalar,
        C: Dim + Sync,
        S: Storage<T, Dyn, C> + Sync,
    {
        self.linalg_batch(systems.len(), |i| self.solve(&systems[i].0, &systems[i].1))
    }
}
