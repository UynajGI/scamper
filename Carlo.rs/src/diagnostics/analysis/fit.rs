//! Polynomial GLS. Whiten on retained covariance modes and solve by SVD.
//! Errors propagate the original covariance through the fitted linear map,
//! conditional on the supplied covariance and regularization.
use super::{invalid, labels_valid, CarloError};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use serde::{Deserialize, Serialize};
use serde_json::Value;

fn tolerance() -> f64 {
    1e-12
}
fn constant() -> Vec<usize> {
    vec![0]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitConfig {
    /// Abscissas in the order of the mean and both covariance axes.
    pub x: Vec<f64>,
    /// Polynomial degrees. First degree and first range define the reference.
    #[serde(default = "constant")]
    pub degrees: Vec<usize>,
    /// Half-open row ranges. Empty selects the full vector.
    #[serde(default)]
    pub ranges: Vec<[usize; 2]>,
    /// Evaluate all models at this x for the sensitivity comparison.
    #[serde(default)]
    pub at: f64,
    /// Relative eigenvalue and design singular value cutoff.
    #[serde(default = "tolerance")]
    pub rcond: f64,
    /// Absolute diagonal shift in covariance units. Zero selects truncated GLS.
    #[serde(default)]
    pub ridge: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitInput {
    pub labels: Vec<String>,
    pub mean: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
    pub fit: FitConfig,
}

#[derive(Debug, Serialize)]
pub struct FitResult {
    pub degree: usize,
    pub range: [usize; 2],
    pub effective_rank: usize,
    pub retained_rank: usize,
    pub singular: bool,
    pub cutoff: f64,
    pub eigenvalues: Vec<f64>,
    /// Monomial basis in ascending powers of x.
    pub coefficients: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
    pub stderr: Vec<f64>,
    pub chi_square: f64,
    pub dof: usize,
    pub prediction: f64,
    pub statistical_error: f64,
    /// Signed prediction minus the reference prediction.
    pub systematic_shift: f64,
}
#[derive(Debug, Serialize)]
pub struct FitReport {
    pub labels: Vec<String>,
    pub config: FitConfig,
    pub regularization: &'static str,
    pub fits: Vec<FitResult>,
    pub prediction: f64,
    pub statistical_error: f64,
    /// Largest absolute change over all requested degree/range pairs.
    pub systematic_error: f64,
}

/// Standalone JSON input `{labels,mean,covariance,fit}`.
pub fn fit_json(input: Value) -> Result<Value, CarloError> {
    Ok(serde_json::to_value(fit(&serde_json::from_value(input)?)?)?)
}

pub fn fit(input: &FitInput) -> Result<FitReport, CarloError> {
    solve(&input.labels, &input.mean, &input.covariance, &input.fit)
}

fn spectrum(matrix: DMatrix<f64>) -> Result<SymmetricEigen<f64, nalgebra::Dyn>, CarloError> {
    let eigen = SymmetricEigen::try_new(matrix, f64::EPSILON, 10000)
        .ok_or_else(|| invalid("covariance eigensolver did not converge"))?;
    let scale = eigen.eigenvalues.amax();
    let tol = 64. * f64::EPSILON * eigen.eigenvalues.len() as f64 * scale;
    if !eigen
        .eigenvalues
        .iter()
        .all(|v| v.is_finite() && *v >= -tol)
    {
        return Err(invalid("covariance must be finite positive semidefinite"));
    }
    Ok(eigen)
}

fn validate_input(
    labels: &[String],
    mean: &[f64],
    covariance: &[Vec<f64>],
    cfg: &FitConfig,
) -> Result<(), CarloError> {
    let n = mean.len();
    if !labels_valid(labels)
        || labels.len() != n
        || cfg.x.len() != n
        || covariance.len() != n
        || covariance.iter().any(|row| row.len() != n)
        || !mean
            .iter()
            .chain(&cfg.x)
            .chain(covariance.iter().flatten())
            .all(|v| v.is_finite())
    {
        return Err(invalid(
            "fit requires aligned unique labels, finite x, mean and square covariance",
        ));
    }
    if !cfg.at.is_finite()
        || !cfg.ridge.is_finite()
        || cfg.ridge < 0.
        || !(cfg.rcond > 0. && cfg.rcond < 1.)
        || cfg.degrees.is_empty()
    {
        return Err(invalid(
            "fit requires degrees, finite at, ridge >= 0 and 0 < rcond < 1",
        ));
    }
    Ok(())
}

fn fit_config(cfg: &FitConfig, n: usize) -> Result<FitConfig, CarloError> {
    let mut config = cfg.clone();
    if config.ranges.is_empty() {
        config.ranges.push([0, n]);
    }
    let mut seen = std::collections::HashSet::new();
    for &[start, end] in &config.ranges {
        if start >= end || end > n || !seen.insert([start, end]) {
            return Err(invalid("invalid or duplicate half-open fit range"));
        }
    }
    let mut degrees = std::collections::HashSet::new();
    if config.degrees.iter().any(|&d| !degrees.insert(d) || d >= n) {
        return Err(invalid("duplicate or excessive polynomial degree"));
    }
    Ok(config)
}

fn covariance_matrix(covariance: &[Vec<f64>]) -> Result<DMatrix<f64>, CarloError> {
    let n = covariance.len();
    for (i, row) in covariance.iter().enumerate() {
        if row[i] < 0. {
            return Err(invalid("negative covariance diagonal"));
        }
        for (j, &a) in row[..i].iter().enumerate() {
            let b = covariance[j][i];
            if (a - b).abs() > 1e-12 * a.abs().max(b.abs()) {
                return Err(invalid("asymmetric covariance"));
            }
        }
    }
    let matrix = DMatrix::from_fn(n, n, |i, j| {
        covariance[i][j] + 0.5 * (covariance[j][i] - covariance[i][j])
    });
    Ok(matrix)
}

fn design_inverse(
    design: &DMatrix<f64>,
    y: &DVector<f64>,
    rcond: f64,
    range: [usize; 2],
    degree: usize,
) -> Result<DMatrix<f64>, CarloError> {
    if !design.iter().chain(y.iter()).all(|v| v.is_finite()) {
        return Err(invalid("nonfinite whitened design or response"));
    }
    let svd = nalgebra::linalg::SVD::try_new(design.clone(), true, true, f64::EPSILON, 10000)
        .ok_or_else(|| invalid("fit SVD did not converge"))?;
    let threshold = rcond * svd.singular_values.amax();
    if svd
        .singular_values
        .iter()
        .any(|&s| !s.is_finite() || s <= threshold)
    {
        return Err(invalid(format!(
            "range {range:?}, degree {degree}: rank deficient whitened design"
        )));
    }
    svd.pseudo_inverse(threshold).map_err(invalid)
}

pub(super) fn solve(
    labels: &[String],
    mean: &[f64],
    covariance: &[Vec<f64>],
    cfg: &FitConfig,
) -> Result<FitReport, CarloError> {
    let n = mean.len();
    validate_input(labels, mean, covariance, cfg)?;
    let config = fit_config(cfg, n)?;
    let matrix = covariance_matrix(covariance)?;
    let full = spectrum(matrix.clone())?;
    let mut fits = Vec::new();
    let mut systematic_error = 0_f64;
    let mut reference = None;
    for &range in &config.ranges {
        let [start, end] = range;
        let size = end - start;
        let sub;
        let eigen = if size == n {
            &full
        } else {
            sub = spectrum(matrix.view((start, start), (size, size)).into_owned())?;
            &sub
        };
        let cutoff = cfg.rcond * eigen.eigenvalues.amax();
        let effective_rank = eigen.eigenvalues.iter().filter(|&&v| v > cutoff).count();
        let modes: Vec<_> = eigen
            .eigenvalues
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (cfg.ridge > 0. || v > cutoff).then_some(i))
            .collect();
        let rank = modes.len();
        let scales: Vec<_> = modes
            .iter()
            .map(|&i| (eigen.eigenvalues[i].max(0.) + cfg.ridge).sqrt())
            .collect();
        if !scales.iter().all(|s| s.is_finite() && *s > 0.) {
            return Err(invalid("invalid regularized covariance scale"));
        }
        let whiten = DMatrix::from_fn(rank, size, |i, j| {
            eigen.eigenvectors[(j, modes[i])] / scales[i]
        });
        let y = &whiten * DVector::from_column_slice(&mean[start..end]);
        for &degree in &config.degrees {
            let p = degree + 1;
            if rank < p {
                return Err(invalid(format!("range {range:?}, degree {degree}: effective rank {effective_rank}, retained {rank}; need {p} modes, adjust model or ridge")));
            }
            let design =
                &whiten * DMatrix::from_fn(size, p, |i, j| cfg.x[start + i].powi(j as i32));
            let mut inverse = design_inverse(&design, &y, cfg.rcond, range, degree)?;
            let beta = &inverse * &y;
            let chi_square = (&design * &beta - &y).norm_squared();
            // Propagate the sampling covariance, excluding artificial ridge noise.
            for (j, &mode) in modes.iter().enumerate() {
                inverse
                    .column_mut(j)
                    .scale_mut(eigen.eigenvalues[mode].max(0.).sqrt() / scales[j]);
            }
            let cov = &inverse * inverse.transpose();
            let basis = DVector::from_fn(p, |i, _| cfg.at.powi(i as i32));
            let prediction = basis.dot(&beta);
            let statistical_error = (inverse.transpose() * basis).norm();
            let systematic_shift = prediction - *reference.get_or_insert(prediction);
            if !beta.iter().chain(cov.iter()).all(|v| v.is_finite())
                || ![chi_square, prediction, statistical_error, systematic_shift]
                    .iter()
                    .all(|v| v.is_finite())
            {
                return Err(invalid("fit statistic overflow"));
            }
            systematic_error = systematic_error.max(systematic_shift.abs());
            fits.push(FitResult {
                degree,
                range,
                effective_rank,
                retained_rank: rank,
                singular: effective_rank < size,
                cutoff,
                eigenvalues: eigen.eigenvalues.as_slice().to_vec(),
                coefficients: beta.as_slice().to_vec(),
                covariance: cov
                    .row_iter()
                    .map(|row| row.iter().copied().collect())
                    .collect(),
                stderr: cov.diagonal().iter().map(|v| v.sqrt()).collect(),
                chi_square,
                dof: rank - p,
                prediction,
                statistical_error,
                systematic_shift,
            });
        }
    }
    Ok(FitReport {
        labels: labels.to_owned(),
        config,
        regularization: if cfg.ridge > 0. {
            "ridge"
        } else {
            "truncated_pseudoinverse"
        },
        prediction: fits[0].prediction,
        statistical_error: fits[0].statistical_error,
        systematic_error,
        fits,
    })
}
