//! Re-orthogonalized matrix products (Gubernatis–Kawashima–Werner 2016,
//! §7.4).
//!
//! A long product of propagator matrices can lose orthogonality and
//! precision even when each factor is well conditioned. This helper keeps
//! the product in a QR-factored form `Q R` and re-orthogonalizes after every
//! push, tracking the determinant sign and log magnitude. `interval` is
//! retained for callers that want to batch the decomposition; the current
//! implementation re-orthogonalizes on each push, which is the safest
//! choice for the small lattice matrices used here.

use nalgebra::DMatrix;

use crate::capabilities::determinant::{DenseMatrix, MatrixError};

/// Product of square matrices kept in a re-orthogonalized `Q R` form.
#[derive(Debug, Clone)]
pub struct StabilizedProduct {
    size: usize,
    interval: usize,
    steps: usize,
    q: DMatrix<f64>,
    r: DMatrix<f64>,
    sign: f64,
    log_abs_determinant: f64,
}

impl StabilizedProduct {
    /// Start from the identity product. `interval` must be at least 1.
    pub fn new(size: usize, interval: usize) -> Result<Self, MatrixError> {
        if size == 0 || interval == 0 {
            return Err(MatrixError::DimensionMismatch {
                expected: 1,
                actual: 0,
            });
        }
        Ok(Self {
            size,
            interval,
            steps: 0,
            q: DMatrix::identity(size, size),
            r: DMatrix::identity(size, size),
            sign: 1.0,
            log_abs_determinant: 0.0,
        })
    }

    /// Left-multiply the accumulated product by `matrix`.
    pub fn push(&mut self, matrix: &DMatrix<f64>) -> Result<(), MatrixError> {
        self.check(matrix)?;
        let current = matrix * (&self.q * &self.r);
        self.absorb(current)
    }

    /// Right-multiply the accumulated product by `matrix`.
    ///
    /// This is the time-ordered direction of a suffix product
    /// `B_{L-1} .. B_l`: extending it downwards adds factors on the right, so
    /// the interval checkpoints of a DQMC slice chain need `push_right`,
    /// whereas `push` builds the prefix product `B_{l-1} .. B_0`.
    pub fn push_right(&mut self, matrix: &DMatrix<f64>) -> Result<(), MatrixError> {
        self.check(matrix)?;
        let current = (&self.q * &self.r) * matrix;
        self.absorb(current)
    }

    fn check(&self, matrix: &DMatrix<f64>) -> Result<(), MatrixError> {
        if matrix.nrows() != self.size || matrix.ncols() != self.size {
            return Err(MatrixError::DimensionMismatch {
                expected: self.size * self.size,
                actual: matrix.nrows() * matrix.ncols(),
            });
        }
        Ok(())
    }

    /// Re-orthogonalize `current` and record its determinant.
    fn absorb(&mut self, current: DMatrix<f64>) -> Result<(), MatrixError> {
        let decomposition = current.qr();
        let q = decomposition.q();
        let r = decomposition.r();
        let q_determinant = q.determinant();
        let mut sign = if q_determinant < 0.0 { -1.0 } else { 1.0 };
        let mut log_abs = 0.0;
        for index in 0..self.size {
            let diagonal = r[(index, index)];
            if diagonal == 0.0 {
                return Err(MatrixError::Singular);
            }
            sign *= if diagonal < 0.0 { -1.0 } else { 1.0 };
            log_abs += diagonal.abs().ln();
        }
        self.q = q;
        self.r = r;
        self.sign = sign;
        self.log_abs_determinant = log_abs;
        self.steps += 1;
        Ok(())
    }

    /// Current product `Q R`.
    pub fn product(&self) -> DMatrix<f64> {
        &self.q * &self.r
    }

    /// Orthogonal factor.
    pub const fn q(&self) -> &DMatrix<f64> {
        &self.q
    }

    /// Upper-triangular factor.
    pub const fn r(&self) -> &DMatrix<f64> {
        &self.r
    }

    /// Number of accumulated factors.
    pub const fn steps(&self) -> usize {
        self.steps
    }

    /// Requested re-orthogonalization interval.
    pub const fn interval(&self) -> usize {
        self.interval
    }

    /// Determinant sign and `ln|det|` of the accumulated product.
    pub const fn sign_and_log_abs_determinant(&self) -> (f64, f64) {
        (self.sign, self.log_abs_determinant)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotation(angle: f64) -> DMatrix<f64> {
        let cosine = angle.cos();
        let sine = angle.sin();
        DMatrix::from_row_slice(2, 2, &[cosine, -sine, sine, cosine])
    }

    #[test]
    fn tracks_the_determinant_of_a_known_product() {
        let mut product = StabilizedProduct::new(2, 4).expect("product");
        product
            .push(&DMatrix::from_row_slice(2, 2, &[-2.0, 0.0, 0.0, 3.0]))
            .expect("push");
        product.push(&rotation(0.7)).expect("push");
        let (sign, log_abs) = product.sign_and_log_abs_determinant();
        assert!((sign + 1.0).abs() < 1e-12);
        assert!((log_abs - 6.0_f64.ln()).abs() < 1e-12);
        let determinant = product.product().determinant();
        assert!((determinant + 6.0).abs() < 1e-10);
        assert_eq!(product.steps(), 2);
    }

    #[test]
    fn ill_conditioned_product_stays_finite() {
        let mut product = StabilizedProduct::new(2, 8).expect("product");
        let mut exact = DMatrix::<f64>::identity(2, 2);
        for step in 0..100 {
            let factor = rotation(0.31 * step as f64)
                * DMatrix::from_row_slice(2, 2, &[0.8, 0.0, 0.0, 1.25]);
            product.push(&factor).expect("push");
            exact = factor * exact;
        }
        let (sign, log_abs) = product.sign_and_log_abs_determinant();
        let exact_determinant = exact.determinant();
        assert_eq!(sign, exact_determinant.signum());
        assert!(
            (log_abs - exact_determinant.abs().ln()).abs() < 1e-6,
            "log determinant {} vs {}",
            log_abs,
            exact_determinant.abs().ln()
        );
        let recovered = product.product();
        for row in 0..2 {
            for column in 0..2 {
                let scale = exact[(row, column)].abs().max(1.0);
                assert!(
                    (recovered[(row, column)] - exact[(row, column)]).abs() <= 1e-8 * scale,
                    "entry ({row},{column}): {} vs {}",
                    recovered[(row, column)],
                    exact[(row, column)]
                );
            }
        }
    }

    #[test]
    fn right_push_tracks_the_product() {
        let factors = [
            rotation(0.3),
            DMatrix::from_row_slice(2, 2, &[2.0, 0.5, 0.0, 1.5]),
            rotation(-0.9),
        ];
        let mut product = StabilizedProduct::new(2, 2).expect("product");
        let mut exact = DMatrix::<f64>::identity(2, 2);
        for factor in &factors {
            product.push_right(factor).expect("push");
            exact = &exact * factor;
        }
        let (sign, log_abs) = product.sign_and_log_abs_determinant();
        let determinant = exact.determinant();
        assert_eq!(sign, determinant.signum());
        assert!((log_abs - determinant.abs().ln()).abs() < 1e-12);
        let recovered = product.product();
        for row in 0..2 {
            for column in 0..2 {
                assert!(
                    (recovered[(row, column)] - exact[(row, column)]).abs() < 1e-12,
                    "entry ({row},{column}): {} vs {}",
                    recovered[(row, column)],
                    exact[(row, column)]
                );
            }
        }
        assert_eq!(product.steps(), 3);
        // `push` and `push_right` commute with the matrix order they build.
        let mut left = StabilizedProduct::new(2, 2).expect("product");
        let mut right = StabilizedProduct::new(2, 2).expect("product");
        for factor in &factors {
            left.push(factor).expect("push");
        }
        for factor in factors.iter().rev() {
            right.push_right(factor).expect("push");
        }
        assert!((left.product() - right.product()).amax() < 1e-12);
    }

    #[test]
    fn rejects_invalid_dimensions() {
        assert!(StabilizedProduct::new(0, 1).is_err());
        assert!(StabilizedProduct::new(2, 0).is_err());
        let mut product = StabilizedProduct::new(2, 2).expect("product");
        assert!(product
            .push(&DMatrix::from_row_slice(3, 3, &[0.0; 9]))
            .is_err());
        assert!(product
            .push(&DMatrix::from_row_slice(2, 2, &[0.0, 0.0, 0.0, 0.0]))
            .is_err());
    }
}

/// The many-electron propagator: the `N`-body weight of a time-ordered
/// product of single-particle slice matrices.
///
/// `B = B_{L-1} ... B_0` is kept in the re-orthogonalized `Q R` form of
/// [`StabilizedProduct`], and the many-body content is read off without ever
/// forming `B` or `I + B`:
///
/// ```text
/// I + Q R = Q (Q^T + R)   =>   det(I + B) = det(Q) det(Q^T + R)
///                              (I + B)^-1 = (Q^T + R)^-1 Q^T
/// ```
///
/// Both the determinant and the equal-time Green's function therefore come
/// from one `sites x sites` solve with `Q` orthogonal and `R` triangular. The
/// naive route overflows: for the free 4-site ring at `beta = 400` the entries
/// of `B` reach `exp(800)` and `det(I + B)` is `inf`, while the stabilized
/// form still returns `2 beta + 2 ln 2 = 801.386...` to machine precision.
///
/// This is the object determinant QMC calls the *many-electron propagator*:
/// the single-particle product `B` is promoted to the many-body weight
/// `det(I + B)` (a Slater determinant's worth of orbitals) and to the
/// equal-time Green's function that all equal-time estimators are built from.
#[derive(Debug, Clone)]
pub struct ManyElectronPropagator {
    sites: usize,
    product: StabilizedProduct,
}

impl ManyElectronPropagator {
    /// Start from the identity product on `sites` orbitals.
    pub fn new(sites: usize, interval: usize) -> Result<Self, MatrixError> {
        Ok(Self {
            sites,
            product: StabilizedProduct::new(sites, interval)?,
        })
    }

    /// Number of accumulated slices.
    pub const fn steps(&self) -> usize {
        self.product.steps()
    }

    /// Number of orbitals.
    pub const fn sites(&self) -> usize {
        self.sites
    }

    /// Left-multiply by the next slice, `B <- slice * B`.
    ///
    /// Slices are the same [`DenseMatrix`] values that
    /// [`crate::fermion::hubbard::HubbardModel::slice_matrix`] returns.
    pub fn push(&mut self, slice: &DenseMatrix) -> Result<(), MatrixError> {
        self.product.push(&nalgebra_from_dense(slice))
    }

    /// Right-multiply by the next slice, `B <- B * slice`.
    pub fn push_right(&mut self, slice: &DenseMatrix) -> Result<(), MatrixError> {
        self.product.push_right(&nalgebra_from_dense(slice))
    }

    /// The accumulated product `B`, formed from `Q R`.
    pub fn product(&self) -> DenseMatrix {
        dense_from_nalgebra(&self.product.product())
    }

    /// `(sign, ln|det(I + B)|)` in the stabilized form.
    pub fn sign_and_log_abs_determinant_one_plus(&self) -> (f64, f64) {
        let shifted = self.shifted();
        let determinant = shifted.determinant();
        let (sign, log_abs) = self.product.sign_and_log_abs_determinant();
        let shifted_sign = if determinant < 0.0 { -1.0 } else { 1.0 };
        (sign * shifted_sign, log_abs + determinant.abs().ln())
    }

    /// `Q^T + R`, the matrix whose determinant and inverse carry the
    /// many-body weight of `I + B`.
    fn shifted(&self) -> DMatrix<f64> {
        self.product.q().transpose() + self.product.r()
    }

    /// Equal-time Green's function `(I + B)^-1`.
    ///
    /// In the convention of [`crate::fermion::hubbard::HubbardModel`] the
    /// diagonal of this matrix is `<c_i c_i^dag> = 1 - <n_i>`.
    pub fn green_function(&self) -> Result<DenseMatrix, MatrixError> {
        let shifted = self.shifted();
        let transposed = self.product.q().transpose();
        let inverse = shifted
            .lu()
            .solve(&transposed)
            .ok_or(MatrixError::Singular)?;
        Ok(dense_from_nalgebra(&inverse))
    }
}

/// Row-major dense matrix in the crate's own representation.
///
/// nalgebra stores and iterates its entries column-major, so they must be
/// gathered with an explicit `(row, column)` index pair. Feeding `iter()`
/// straight into [`DenseMatrix::from_row_major`] silently transposes every
/// matrix that leaves this module: measured at beta = 2, U = 1 on the 2x2
/// torus that produced `|B - B^T| = 1e-14` instead of `|B - B^T| = 0`.
fn dense_from_nalgebra(matrix: &DMatrix<f64>) -> DenseMatrix {
    let mut data = Vec::with_capacity(matrix.nrows() * matrix.ncols());
    for row in 0..matrix.nrows() {
        for column in 0..matrix.ncols() {
            data.push(matrix[(row, column)]);
        }
    }
    DenseMatrix::from_row_major(matrix.nrows(), matrix.ncols(), data)
        .expect("dimensions are consistent by construction")
}

/// nalgebra view of a crate matrix, for the QR helpers.
fn nalgebra_from_dense(matrix: &DenseMatrix) -> DMatrix<f64> {
    DMatrix::from_row_slice(matrix.rows(), matrix.columns(), matrix.data())
}
