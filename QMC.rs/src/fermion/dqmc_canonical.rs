//! Fixed-field canonical projection of the Hubbard slice product.

use std::f64::consts::TAU;

use nalgebra::{Complex, DMatrix};
use thiserror::Error;

use super::fft::{MomentumGrid, C64};
use super::hubbard::HubbardModel;
use super::stabilization::LogScaleProduct;
use crate::capabilities::determinant::MatrixError;

/// Failure to evaluate a fixed-field canonical sector.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum CanonicalProjectionError {
    /// The requested particle count exceeds the number of sites.
    #[error("cannot put {particles} fermions of one spin on {sites} sites")]
    InvalidFilling { particles: usize, sites: usize },
    /// The coefficient is too small compared with the contour samples to normalize reliably.
    #[error(
        "could not resolve the canonical coefficient for {particles} fermions on {sites} sites"
    )]
    UnresolvedSector { particles: usize, sites: usize },
    /// An underlying factorization or dimension check failed.
    #[error(transparent)]
    Matrix(#[from] MatrixError),
}

/// One projected spin sector at the potential origin.
#[derive(Debug, Clone)]
pub struct CanonicalSpin {
    /// Sign of the canonical determinant coefficient.
    pub sign: f64,
    /// Natural logarithm of the absolute canonical determinant coefficient.
    pub log_abs_weight: f64,
    /// `density[(i, j)] = <c_j^dagger c_i>` in the projected sector.
    pub density: DMatrix<f64>,
    /// Projected `<n_i n_j>`, including the contact value `<n_i>`.
    pub density_pairs: DMatrix<f64>,
}

impl CanonicalSpin {
    /// Projected momentum occupation in the FFT kernel's plane-wave convention.
    /// A nonsymmetric fixed-field propagator can give a complex occupation;
    /// occupations at opposite momenta are complex conjugates.
    pub fn momentum_occupations(&self, grid: &MomentumGrid) -> Result<Vec<C64>, MatrixError> {
        let mut values = averaged_displacements(grid, &self.density)?;
        grid.transform(&mut values);
        for value in &mut values {
            *value = value.conj();
        }
        Ok(values)
    }
}

/// Two independently projected spin sectors for one auxiliary-field configuration.
#[derive(Debug, Clone)]
pub struct CanonicalDqmcConfiguration {
    /// Spin `+1`.
    pub up: CanonicalSpin,
    /// Spin `-1`.
    pub down: CanonicalSpin,
}

impl CanonicalDqmcConfiguration {
    /// Sign and natural logarithm of the absolute two-spin weight.
    /// The field-independent Hirsch prefactor is omitted.
    pub fn sign_and_log_abs_weight(&self) -> (f64, f64) {
        (
            self.up.sign * self.down.sign,
            self.up.log_abs_weight + self.down.log_abs_weight,
        )
    }

    /// Site-resolved `<S_i^z S_j^z>`, with `S_i^z = (n_i^up - n_i^down)/2`.
    pub fn longitudinal_spin_correlations(&self) -> DMatrix<f64> {
        let sites = self.up.density.nrows();
        DMatrix::from_fn(sites, sites, |i, j| {
            (self.up.density_pairs[(i, j)] + self.down.density_pairs[(i, j)]
                - self.up.density[(i, i)] * self.down.density[(j, j)]
                - self.down.density[(i, i)] * self.up.density[(j, j)])
                * 0.25
        })
    }

    /// Longitudinal `S^zz(q) = sum_ij exp(i q (r_i-r_j)) <S_i^z S_j^z> / V`.
    pub fn longitudinal_structure_factor(
        &self,
        grid: &MomentumGrid,
    ) -> Result<Vec<f64>, MatrixError> {
        let mut values = averaged_displacements(grid, &self.longitudinal_spin_correlations())?;
        grid.transform(&mut values);
        Ok(values.into_iter().map(|value| value.re).collect())
    }
}

fn averaged_displacements(
    grid: &MomentumGrid,
    matrix: &DMatrix<f64>,
) -> Result<Vec<C64>, MatrixError> {
    let sites = grid.site_count();
    if sites != matrix.nrows() {
        return Err(MatrixError::DimensionMismatch {
            expected: matrix.nrows(),
            actual: sites,
        });
    }
    let mut values = vec![C64::default(); sites];
    for column in 0..sites {
        for row in 0..sites {
            values[grid.difference(row, column)].re += matrix[(row, column)] / sites as f64;
        }
    }
    Ok(values)
}

/// Project `particles = [N_up, N_down]` at fixed HS fields in slice-major order.
///
/// With `H = exp(-dt K/2)` and `P_l` the diagonal HS potential, the
/// insertion is immediately before `P_0`. The product is `H² P_(L-1) ... H² P_0`,
/// the similarity transform by `H` of the symmetric DQMC slice product.
/// Each spin is projected separately before multiplying cross-spin insertions.
///
/// # Errors
///
/// Returns an error on a dimension mismatch, invalid filling, failed factorization,
/// or a coefficient that the contour cannot distinguish reliably from cancellation.
pub fn canonical_configuration(
    model: &HubbardModel,
    fields: &[i8],
    particles: [usize; 2],
) -> Result<CanonicalDqmcConfiguration, CanonicalProjectionError> {
    if model.field_count() != fields.len() {
        return Err(MatrixError::DimensionMismatch {
            expected: model.field_count(),
            actual: fields.len(),
        }
        .into());
    }
    let sites = model.site_count();
    for count in particles {
        if count > sites {
            return Err(CanonicalProjectionError::InvalidFilling {
                particles: count,
                sites,
            });
        }
    }
    let half_hop = DMatrix::from_columns(
        &(0..sites)
            .map(|site| nalgebra::DVector::from_vec(model.half_hop_column(site)))
            .collect::<Vec<_>>(),
    );
    let hop = &half_hop * &half_hop;
    let evaluate = |spin: f64, count| {
        let product = factor_slices(
            sites,
            fields.chunks_exact(sites).map(|slice| {
                let potential: Vec<_> = slice
                    .iter()
                    .map(|&field| (spin * model.lambda() * f64::from(field)).exp())
                    .collect();
                DMatrix::from_fn(sites, sites, |i, j| hop[(i, j)] * potential[j])
            }),
        )?;
        project_spin(&product, count)
    };
    Ok(CanonicalDqmcConfiguration {
        up: evaluate(1.0, particles[0])?,
        down: evaluate(-1.0, particles[1])?,
    })
}

fn factor_slices(
    sites: usize,
    slices: impl IntoIterator<Item = DMatrix<f64>>,
) -> Result<LogScaleProduct, MatrixError> {
    const BLOCK_SLICES: usize = 4;
    let mut product = LogScaleProduct::new(sites);
    let mut slices = slices.into_iter();
    while let Some(mut block) = slices.next() {
        for slice in slices.by_ref().take(BLOCK_SLICES - 1) {
            block = slice * block;
        }
        product.push(&block)?;
    }
    Ok(product)
}

fn project_spin(
    product: &LogScaleProduct,
    particles: usize,
) -> Result<CanonicalSpin, CanonicalProjectionError> {
    let (q, logs, t) = product.factors();
    let sites = logs.len();
    if particles == 0 || particles == sites {
        let (sign, log_abs_weight) = if particles == 0 {
            (1.0, 0.0)
        } else {
            let (phase, log_det) = log_determinant(&t.clone().lu())?;
            (
                q.determinant().signum() * phase,
                log_det + logs.iter().sum::<f64>(),
            )
        };
        return Ok(CanonicalSpin {
            sign,
            log_abs_weight,
            density: DMatrix::identity(sites, sites) * f64::from(particles != 0),
            density_pairs: DMatrix::from_element(sites, sites, f64::from(particles != 0)),
        });
    }

    // The logarithmic QR scales are estimates of the log eigenvalue magnitudes.
    // Placing the radius between the two scales at the filling usually balances
    // the coefficient. A badly cancelled projection retries nearby radii and
    // rotates the nodes to avoid singular shifted matrices.
    let mut sorted = logs.to_vec();
    sorted.sort_unstable_by(|a, b| b.total_cmp(a));
    let center = -0.5 * sorted[particles - 1] - 0.5 * sorted[particles];
    let q_sign = q.determinant().signum();
    for (offset, shift) in [
        (0.0, 0.25),
        (0.0, 0.125),
        (-2.0, 0.25),
        (2.0, 0.25),
        (-4.0, 0.125),
        (4.0, 0.125),
    ] {
        if let Some(result) = project_contour(product, q_sign, particles, center + offset, shift) {
            return Ok(result);
        }
    }
    Err(CanonicalProjectionError::UnresolvedSector { particles, sites })
}

fn log_determinant<T: nalgebra::ComplexField<RealField = f64> + Copy>(
    lu: &nalgebra::linalg::LU<T, nalgebra::Dyn, nalgebra::Dyn>,
) -> Result<(T, f64), MatrixError> {
    let mut phase = lu.p().determinant::<T>();
    let mut log_abs = 0.0;
    for &diagonal in lu.u().diagonal().iter() {
        let magnitude = diagonal.modulus();
        if magnitude == 0.0 || !magnitude.is_finite() {
            return Err(MatrixError::Singular);
        }
        log_abs += magnitude.ln();
        phase *= diagonal.unscale(magnitude);
    }
    Ok((phase, log_abs))
}

fn project_contour(
    product: &LogScaleProduct,
    q_sign: f64,
    particles: usize,
    log_radius: f64,
    node_shift: f64,
) -> Option<CanonicalSpin> {
    let (q, logs, t) = product.factors();
    let sites = logs.len();
    let nodes = sites + 1;
    let exponents: Vec<_> = logs.iter().map(|log| log + log_radius).collect();
    let scale_log = exponents.iter().map(|&log| log.max(0.0)).sum::<f64>();
    let rhs = DMatrix::from_fn(sites, sites, |i, j| {
        Complex::new((-exponents[i].max(0.0)).exp() * q[(j, i)], 0.0)
    });
    let small = DMatrix::from_fn(sites, sites, |i, j| exponents[i].min(0.0).exp() * t[(i, j)]);

    // det(I+zB) = det(Q) det(D_big) det(M), where
    // M = D_big^-1 Q^T + exp(i theta) D_small T. Solve for the density
    // directly: Bz(I+zB)^-1 = M^-1 exp(i theta) D_small T.
    // This also avoids subtracting G from I in nearly empty directions.
    let mut max_log = f64::NEG_INFINITY;
    let mut denominator = CompensatedSum::default();
    let mut imaginary = CompensatedSum::default();
    let mut absolute_sum = 0.0;
    let mut density =
        DMatrix::<CompensatedSum>::from_element(sites, sites, CompensatedSum::default());
    let mut pairs = density.clone();
    for node in 0..nodes {
        let angle = TAU * (node as f64 + node_shift) / nodes as f64;
        let unit = Complex::from_polar(1.0, angle);
        let insertion_rhs = small.map(|entry| unit * entry);
        let lu = (&rhs + &insertion_rhs).lu();
        let (phase, log_abs) = log_determinant(&lu).ok()?;
        let occupation = lu.solve(&insertion_rhs)?;
        // Near a contour pole the Wick subtraction can lose precision even if
        // the determinant is finite. Retry with a rotated contour in that case.
        if occupation.iter().any(|entry| entry.norm_sqr() > 1e12) {
            return None;
        }
        if log_abs > max_log {
            let rescale = (max_log - log_abs).exp();
            denominator.rescale(rescale);
            imaginary.rescale(rescale);
            absolute_sum *= rescale;
            for sum in density.iter_mut().chain(pairs.iter_mut()) {
                sum.rescale(rescale);
            }
            max_log = log_abs;
        }
        let weight = phase
            * Complex::from_polar(q_sign, -angle * particles as f64)
            * (log_abs - max_log).exp();
        denominator.add(weight.re);
        imaginary.add(weight.im);
        absolute_sum += weight.norm();
        for j in 0..sites {
            for i in 0..sites {
                density[(i, j)].add((weight * occupation[(i, j)]).re);
                // Wick's two-body insertion is evaluated at each fugacity
                // before projecting, while cross-spin terms factor afterwards.
                let pair = if i == j {
                    occupation[(i, i)]
                } else {
                    occupation[(i, i)] * occupation[(j, j)]
                        - occupation[(i, j)] * occupation[(j, i)]
                };
                pairs[(i, j)].add((weight * pair).re);
            }
        }
    }
    let weight = denominator.sum;
    if !weight.is_finite()
        || weight.abs() <= absolute_sum * 1e-8
        || imaginary.sum.abs() > weight.abs() * 1e-7
    {
        return None;
    }
    let log_abs_weight =
        scale_log - particles as f64 * log_radius + max_log + (weight.abs() / nodes as f64).ln();
    let density = density.map(|value| value.sum / weight);
    let density_pairs = pairs.map(|value| value.sum / weight);
    (log_abs_weight.is_finite()
        && density
            .iter()
            .chain(density_pairs.iter())
            .all(|value| value.is_finite()))
    .then_some(CanonicalSpin {
        sign: weight.signum(),
        log_abs_weight,
        density,
        density_pairs,
    })
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct CompensatedSum {
    sum: f64,
    correction: f64,
}

impl CompensatedSum {
    fn rescale(&mut self, factor: f64) {
        self.sum *= factor;
        self.correction *= factor;
    }

    fn add(&mut self, term: f64) {
        let adjusted = term - self.correction;
        let total = self.sum + adjusted;
        self.correction = (total - self.sum) - adjusted;
        self.sum = total;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotates_the_contour_off_a_pole_and_keeps_the_sector_sign() {
        // One eigenvalue of this rotation places a pole on the first node
        // of the default contour. The one-particle coefficient is negative.
        let angle = std::f64::consts::PI - TAU * 0.25 / 3.0;
        let (sine, cosine) = angle.sin_cos();
        let block = DMatrix::from_row_slice(2, 2, &[cosine, -sine, sine, cosine]);
        let product = factor_slices(2, [block.clone()]).unwrap();
        let q_sign = product.factors().0.determinant().signum();
        assert!(project_contour(&product, q_sign, 1, 0.0, 0.25).is_none());
        let sector = project_spin(&product, 1).unwrap();
        assert_eq!(sector.sign, -1.0);
        assert!((sector.log_abs_weight - (-2.0 * cosine).ln()).abs() < 1e-12);
        assert!((sector.density - block / (2.0 * cosine)).amax() < 1e-12);
        assert!(sector.density_pairs[(0, 1)].abs() < 1e-12);
    }

    #[test]
    fn projects_noncentral_sectors_when_the_product_would_overflow() {
        let block = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(
            [10.0_f64, 2.0, -2.0, -10.0].map(f64::exp).to_vec(),
        ));
        let product = factor_slices(4, (0..100).map(|_| block.clone())).unwrap();
        let one = project_spin(&product, 1).unwrap();
        let three = project_spin(&product, 3).unwrap();
        for sector in [&one, &three] {
            assert_eq!(sector.sign, 1.0);
            assert!((sector.log_abs_weight - 1000.0).abs() < 1e-10);
        }
        assert!((one.density[(0, 0)] - 1.0).abs() < 1e-12);
        assert!(one.density[(1, 1)].abs() < 1e-12);
        assert!((three.density_pairs[(0, 2)] - 1.0).abs() < 1e-12);
        assert!(three.density_pairs[(0, 3)].abs() < 1e-12);
    }
}
