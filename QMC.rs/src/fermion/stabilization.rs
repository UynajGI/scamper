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

use crate::capabilities::determinant::MatrixError;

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
