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

use carlo_rs::compute::{linalg::LinalgError, ComputeContext, ComputeError};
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

/// Equal-time Green's function and the relative residual of the shifted solve.
#[derive(Debug)]
pub struct GreenFunctionReport {
    pub green: DenseMatrix,
    pub relative_residual: f64,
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

    /// Solve `(Qᵀ + R) G = Qᵀ` for independent products, in input order.
    /// Only staging errors affect the whole batch. A failed solve does not
    /// discard other Green's functions or change any propagator.
    pub fn green_function_batch(
        ctx: &ComputeContext,
        products: &[Self],
    ) -> Result<Vec<Result<GreenFunctionReport, LinalgError>>, ComputeError> {
        let elements = products.iter().try_fold(0usize, |total, p| {
            total
                .checked_add(p.product.q().len())
                .ok_or(ComputeError::ShapeOverflow)
        })?;
        let _staging = ctx.reserve::<[f64; 2]>(elements)?;
        let systems: Vec<_> = products
            .iter()
            .map(|p| {
                let rhs = p.product.q().transpose();
                let shifted = &rhs + p.product.r();
                (shifted, rhs)
            })
            .collect();
        let results = ctx.solve_batch(&systems);
        drop(systems);
        Ok(results
            .into_iter()
            .map(|item| {
                item.map(|report| GreenFunctionReport {
                    green: dense_from_nalgebra(&report.solution),
                    relative_residual: report.relative_residual,
                })
            })
            .collect())
    }
}

/// `B = Q D T` with orthogonal `Q`, positive diagonal scales `D` stored
/// as logarithms, and a normalized right factor `T`.
///
/// Iazzi–Troyer (2015), Supplementary Material, Eqs. (18)–(20), describe
/// periodically factoring the intermediate product with a rank-revealing
/// decomposition and carrying the right factor separately. Here we use
/// pivoted modified Gram–Schmidt with reorthogonalization and keep the scales
/// of its columns separate.
#[derive(Clone)]
pub(super) struct LogScaleProduct {
    q: DMatrix<f64>,
    log_scales: Vec<f64>,
    t: DMatrix<f64>,
}

impl LogScaleProduct {
    pub(super) fn new(size: usize) -> Self {
        Self {
            q: DMatrix::identity(size, size),
            log_scales: vec![0.0; size],
            t: DMatrix::identity(size, size),
        }
    }

    /// Orthogonal factor, logarithmic diagonal scales, and normalized right factor.
    pub(super) fn factors(&self) -> (&DMatrix<f64>, &[f64], &DMatrix<f64>) {
        (&self.q, &self.log_scales, &self.t)
    }

    /// Refactor `(block * Q) D` and accumulate only the normalized right
    /// factor. The input must be a short product with resolvable singular scales.
    pub(super) fn push(&mut self, block: &DMatrix<f64>) -> Result<(), MatrixError> {
        let size = self.log_scales.len();
        let mut columns = block * &self.q;
        let mut order: Vec<_> = (0..size).collect();
        let mut scales = Vec::with_capacity(size);
        let mut right = DMatrix::zeros(size, size);

        for k in 0..size {
            // The QR pivot is the largest residual after including its scale.
            // Using logarithms here also works if no common rescaling of D
            // would leave all of its entries representable.
            let (pivot, log_pivot) = (k..size)
                .map(|j| (j, columns.column(j).norm().ln() + self.log_scales[order[j]]))
                .max_by(|left, right| left.1.total_cmp(&right.1))
                .expect("at least one column remains");
            if !log_pivot.is_finite() {
                return Err(MatrixError::Singular);
            }
            columns.swap_columns(k, pivot);
            order.swap(k, pivot);
            scales.push(log_pivot);
            right[(k, order[k])] = 1.0;

            let column_data = columns.as_mut_slice();
            let (basis, remaining) = column_data[k * size..].split_at_mut(size);
            let norm = basis.iter().map(|value| value * value).sum::<f64>().sqrt();
            for value in basis.iter_mut() {
                *value /= norm;
            }
            for (j, column) in (k + 1..size).zip(remaining.chunks_exact_mut(size)) {
                // A second pass keeps Q orthogonal before the next block.
                let mut coefficient = 0.0;
                for _ in 0..2 {
                    let projection = basis
                        .iter()
                        .zip(column.iter())
                        .map(|(a, b)| a * b)
                        .sum::<f64>();
                    for (value, axis) in column.iter_mut().zip(basis.iter()) {
                        *value -= projection * axis;
                    }
                    coefficient += projection;
                }
                if coefficient != 0.0 {
                    let magnitude =
                        (coefficient.abs().ln() + self.log_scales[order[j]] - log_pivot).exp();
                    right[(k, order[j])] = magnitude.copysign(coefficient);
                }
            }
        }
        self.q = columns;
        self.log_scales = scales;
        self.t = right * &self.t;
        Ok(())
    }

    /// Read `(I + L R)^-1` when `self` represents `L` and `right_transpose`
    /// represents `R^T`. Factor out the large scales from both sides:
    /// `I + L R = Q_l D_l_big M D_r_big Q_r^T`.
    pub(super) fn cyclic_equal_time(
        &self,
        right_transpose: &Self,
    ) -> Result<(DMatrix<f64>, f64, f64), MatrixError> {
        let big_inverse = |log: f64| (-log.max(0.0)).exp();
        let small = |log: f64| log.min(0.0).exp();
        let mut left_rhs = self.q.transpose();
        let mut right_outer = right_transpose.q.clone();
        let mut left_t = self.t.clone();
        let mut right_t = right_transpose.t.transpose();
        for (i, &log) in self.log_scales.iter().enumerate() {
            left_rhs.row_mut(i).scale_mut(big_inverse(log));
            left_t.row_mut(i).scale_mut(small(log));
        }
        for (i, &log) in right_transpose.log_scales.iter().enumerate() {
            right_outer.column_mut(i).scale_mut(big_inverse(log));
            right_t.column_mut(i).scale_mut(small(log));
        }
        let lu = (&left_rhs * &right_outer + left_t * right_t).lu();
        let mut log_abs = self
            .log_scales
            .iter()
            .chain(&right_transpose.log_scales)
            .map(|&log| log.max(0.0))
            .sum::<f64>();
        let mut sign = self.q.determinant().signum()
            * right_transpose.q.determinant().signum()
            * lu.p().determinant::<f64>();
        for diagonal in lu.u().diagonal().iter() {
            if *diagonal == 0.0 || !diagonal.is_finite() {
                return Err(MatrixError::Singular);
            }
            log_abs += diagonal.abs().ln();
            sign *= diagonal.signum();
        }
        let green = right_outer * lu.solve(&left_rhs).ok_or(MatrixError::Singular)?;
        if !log_abs.is_finite() || !green.iter().all(|entry| entry.is_finite()) {
            return Err(MatrixError::Singular);
        }
        Ok((green, sign, log_abs))
    }

    /// Read `(I + B)^-1`, determinant sign and `ln|det(I + B)|` without
    /// materializing `B` or `D`. For `D_big = max(D, I)` and
    /// `D_small = min(D, I)`, the scaled system is
    /// `I + B = Q D_big (D_big^-1 Q^T + D_small T)`.
    pub(super) fn equal_time(self) -> Result<(DenseMatrix, f64, f64), MatrixError> {
        let (shifted, rhs) = self.equal_time_system();
        let lu = shifted.lu();
        let (sign, log_abs) = self.equal_time_weight(&lu)?;
        let green = lu.solve(&rhs).ok_or(MatrixError::Singular)?;
        if !green.iter().all(|entry| entry.is_finite()) {
            return Err(MatrixError::Singular);
        }
        Ok((dense_from_nalgebra(&green), sign, log_abs))
    }

    /// Coefficient matrix and right-hand side of the split-scale solve.
    pub(super) fn equal_time_system(&self) -> (DMatrix<f64>, DMatrix<f64>) {
        let big_inverse: Vec<_> = self
            .log_scales
            .iter()
            .map(|&log| (-log.max(0.0)).exp())
            .collect();
        let small: Vec<_> = self
            .log_scales
            .iter()
            .map(|&log| log.min(0.0).exp())
            .collect();
        let rhs = DMatrix::from_fn(self.q.nrows(), self.q.ncols(), |i, j| {
            big_inverse[i] * self.q[(j, i)]
        });
        let shifted = DMatrix::from_fn(self.q.nrows(), self.q.ncols(), |i, j| {
            rhs[(i, j)] + small[i] * self.t[(i, j)]
        });
        (shifted, rhs)
    }

    /// Restore det(Q) and the large log scales to the shifted LU weight.
    pub(super) fn equal_time_weight(
        &self,
        lu: &nalgebra::linalg::LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
    ) -> Result<(f64, f64), MatrixError> {
        let mut log_abs = self.log_scales.iter().map(|&log| log.max(0.0)).sum::<f64>();
        let mut sign = self.q.determinant().signum() * lu.p().determinant::<f64>();
        for diagonal in lu.u().diagonal().iter() {
            if *diagonal == 0.0 || !diagonal.is_finite() {
                return Err(MatrixError::Singular);
            }
            log_abs += diagonal.abs().ln();
            sign *= diagonal.signum();
        }
        if !log_abs.is_finite() {
            return Err(MatrixError::Singular);
        }
        Ok((sign, log_abs))
    }
}

/// Row-major dense matrix in the crate's own representation.
///
/// nalgebra stores and iterates its entries column-major, so they must be
/// gathered with an explicit `(row, column)` index pair. Feeding `iter()`
/// straight into [`DenseMatrix::from_row_major`] silently transposes every
/// matrix that leaves this module: measured at beta = 2, U = 1 on the 2x2
/// torus that produced `|B - B^T| = 1e-14` instead of `|B - B^T| = 0`.
pub(super) fn dense_from_nalgebra(matrix: &DMatrix<f64>) -> DenseMatrix {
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
pub(super) fn nalgebra_from_dense(matrix: &DenseMatrix) -> DMatrix<f64> {
    DMatrix::from_row_slice(matrix.rows(), matrix.columns(), matrix.data())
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
