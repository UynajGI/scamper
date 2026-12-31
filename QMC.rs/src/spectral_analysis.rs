//! Full-covariance continuation of one real, nonnegative spectral measure.
//!
//! Supply the weighted Q1 transform matrix verbatim. Preserve the
//! upstream time grid (including endpoint sides), signs, thermal factors and
//! frequency convention. A row may be a real or imaginary projection provided
//! it acts on the same measure. Never fold, sort or normalize observations here.
//! Quadrature is included: y_i = sum_j K_ij A_j. MaxEnt runs on masses
//! w_j A_j with unit spacing so entropy and its gradient use the same measure.
//! Neither MaxEnt method imposes an exact sum rule. Fixed-integral DEAC and
//! NNLS solve a different constrained problem and are not used as fallbacks.

use crate::analysis::continuation::bryan_rank;
use crate::analysis::{deac::whiten_covariance, maximum_entropy, maximum_entropy_svd, MaxEntInput};
use carlo_rs::Accumulator;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// Unique ordered labels for data, kernel rows and both covariance axes.
    pub components: Vec<String>,
    pub data: Data,
    /// Strictly increasing physical frequencies.
    pub omega: Vec<f64>,
    /// Energy widths: Q1 widths for angular frequency, 2*pi*widths for cycles.
    pub weights: Vec<f64>,
    /// Q1 Transform.matrix, including quadrature and the frequency Jacobian.
    pub kernel: Vec<Vec<f64>>,
    /// Positive default densities. First is primary, others probe sensitivity.
    pub priors: Vec<Vec<f64>>,
    pub alphas: Vec<f64>,
    /// Relative eigenvalue cutoffs for C and the whitened K^T K respectively.
    pub covariance_rcond: f64,
    pub kernel_rcond: f64,
}

impl Request {
    pub fn components(&self) -> Vec<String> {
        self.components.clone()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Data {
    /// Independent equal-weight blocks of linear observables, one vector each.
    Bins { bins: Vec<Vec<f64>> },
    /// Square covariance of the mean. Optional synchronized delete-one
    /// estimates must already include any upstream nonlinear transformation
    /// (in particular the paired ratio with its denominator checks).
    Summary {
        values: Vec<f64>,
        covariance: Vec<Vec<f64>>,
        delete_one: Option<Vec<Vec<f64>>>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub components: Vec<String>,
    pub values: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
    pub covariance_rank: usize,
    pub covariance_rcond: f64,
    /// Actual retained Bryan basis dimension, not the full-space parameter count.
    pub kernel_rank: usize,
    pub kernel_rcond: f64,
    pub omega: Vec<f64>,
    pub weights: Vec<f64>,
    pub alphas: Vec<f64>,
    /// Both methods in prior order. Failures are local to each fit.
    pub fits: Vec<Fit>,
    pub diagnostics: Vec<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    MaxEnt,
    Bryan,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fit {
    pub method: Method,
    pub prior_index: usize,
    pub prior: Vec<f64>,
    pub solution: Option<Solution>,
    pub failure: Option<String>,
    /// Pointwise changes relative to the first prior (same method) and to
    /// full MaxEnt (same prior). Neither is included in sampling errors.
    pub prior_shift: Option<Vec<f64>>,
    pub method_shift: Option<Vec<f64>>,
    /// Primary prior only. None when no replicates or no central fit exist.
    pub sampling: Option<Sampling>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Solution {
    pub alpha: f64,
    pub iterations: usize,
    pub entropy: f64,
    pub spectral: Vec<f64>,
    pub integral: f64,
    pub reconstructed: Vec<f64>,
    /// Model minus observation, including covariance modes excluded from chi².
    pub residual: Vec<f64>,
    pub whitened_residual: Vec<f64>,
    pub chi_squared: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sampling {
    /// Fixed full-sample whitening and prior, alpha reselected per deletion.
    pub alphas: Vec<Option<f64>>,
    pub failures: Vec<String>,
    /// No partial jackknife when any deletion fails. Both axes in omega order.
    pub spectral_covariance: Option<Vec<Vec<f64>>>,
    pub spectral_errors: Option<Vec<f64>>,
}

fn finite(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn positive(v: &[f64]) -> bool {
    !v.is_empty() && v.iter().all(|&x| x.is_finite() && x > 0.)
}

fn validate(r: &Request) -> Result<(), String> {
    let m = r.components.len();
    let n = r.omega.len();
    let mut labels = HashSet::new();
    if m == 0
        || r.components
            .iter()
            .any(|s| s.trim().is_empty() || !labels.insert(s))
    {
        return Err("components: expected distinct nonempty labels".into());
    }
    if n < 2
        || !finite(&r.omega)
        || r.omega.windows(2).any(|w| w[0] >= w[1])
        || r.weights.len() != n
        || !positive(&r.weights)
    {
        return Err("omega/weights: need at least two increasing finite frequencies and matching positive weights".into());
    }
    if r.kernel.len() != m || r.kernel.iter().any(|row| row.len() != n || !finite(row)) {
        return Err("kernel: expected finite components x omega row-major matrix".into());
    }
    if r.priors.is_empty()
        || r.priors
            .iter()
            .any(|p| p.len() != n || !positive(&product(p, &r.weights)))
        || !positive(&r.alphas)
    {
        return Err(
            "priors/alphas: need positive finite prior masses on omega and positive alpha grid"
                .into(),
        );
    }
    if [r.kernel_rcond, r.covariance_rcond]
        .iter()
        .any(|x| !(0.0..1.0).contains(x))
    {
        return Err("relative eigenvalue cutoffs must be in [0,1)".into());
    }
    Ok(())
}

fn product(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}

fn difference(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

fn check_rows(rows: &[Vec<f64>], width: usize) -> Result<(), String> {
    if rows.len() < 2 || rows.iter().any(|v| v.len() != width || !finite(v)) {
        return Err(
            "bins/delete_one: need at least two finite synchronized vectors in component order"
                .into(),
        );
    }
    Ok(())
}

// Carlo's last axis indexes bins. Center before accumulation to preserve exact
// zero scatter for identical rows, even with a large common offset.
fn covariance_of_mean(rows: &[Vec<f64>]) -> Result<Vec<f64>, String> {
    let origin = &rows[0];
    let mut acc = Accumulator::with_shape(1, &[origin.len()]);
    for row in rows {
        acc.try_add_array(&difference(row, origin))
            .map_err(|e| e.to_string())?;
    }
    let matrix = acc.bin_matrix().reversed_axes();
    let cov = carlo_rs::merge::cov_of_mean(&matrix);
    let result: Vec<_> = cov.iter().copied().collect();
    if !finite(&result) {
        return Err("nonfinite covariance of mean".into());
    }
    Ok(result)
}

struct Observations {
    values: Vec<f64>,
    covariance: Vec<Vec<f64>>,
    deletions: Vec<Vec<f64>>,
}

fn observations(r: &Request) -> Result<Observations, String> {
    let m = r.components.len();
    match &r.data {
        Data::Summary {
            values,
            covariance,
            delete_one,
        } => {
            if values.len() != m
                || !finite(values)
                || covariance.len() != m
                || covariance.iter().any(|row| row.len() != m || !finite(row))
            {
                return Err("summary: need values and full square covariance of the mean in component order".into());
            }
            if let Some(rows) = delete_one {
                check_rows(rows, m)?;
            }
            Ok(Observations {
                values: values.clone(),
                covariance: covariance.clone(),
                deletions: delete_one.clone().unwrap_or_default(),
            })
        }
        Data::Bins { bins } => {
            check_rows(bins, m)?;
            let count = bins.len() as f64;
            let origin = &bins[0];
            let mut sums = vec![0.; m];
            for row in bins {
                for ((sum, x), base) in sums.iter_mut().zip(row).zip(origin) {
                    *sum += x - base;
                }
            }
            let values = origin
                .iter()
                .zip(&sums)
                .map(|(x, s)| x + s / count)
                .collect();
            let deletions = bins
                .iter()
                .map(|row| {
                    origin
                        .iter()
                        .zip(&sums)
                        .zip(row)
                        .map(|((base, s), x)| base + (s - (x - base)) / (count - 1.))
                        .collect()
                })
                .collect();
            Ok(Observations {
                values,
                covariance: covariance_of_mean(bins)?
                    .chunks_exact(m)
                    .map(<[f64]>::to_vec)
                    .collect(),
                deletions,
            })
        }
    }
}

// Append delete-one vectors as temporary columns so a single covariance
// decomposition projects all observations and the kernel in exactly one basis.
fn whiten(
    r: &Request,
    obs: &Observations,
    cutoff: f64,
) -> Result<(MaxEntInput, Vec<Vec<f64>>), String> {
    let n = r.omega.len();
    let width = n + obs.deletions.len();
    let mut kernel = Vec::new();
    for (i, row) in r.kernel.iter().enumerate() {
        kernel.extend(row.iter().zip(&r.weights).map(|(k, w)| k / w));
        kernel.extend(obs.deletions.iter().map(|v| v[i]));
    }
    let augmented = MaxEntInput {
        omega: (0..width).map(|i| i as f64).collect(),
        kernel,
        values: obs.values.clone(),
        errors: Vec::new(),
        default: product(&r.priors[0], &r.weights),
        alphas: r.alphas.clone(),
    };
    let covariance: Vec<_> = obs.covariance.iter().flatten().copied().collect();
    let mut input =
        whiten_covariance(&augmented, &covariance, cutoff).map_err(|e| e.to_string())?;
    let mut projected = vec![Vec::new(); obs.deletions.len()];
    let mut physical = Vec::new();
    for row in input.kernel.chunks_exact(width) {
        physical.extend_from_slice(&row[..n]);
        for (sample, x) in projected.iter_mut().zip(&row[n..]) {
            sample.push(*x);
        }
    }
    input.kernel = physical;
    input.omega.truncate(n);
    Ok((input, projected))
}

fn forward(kernel: &[f64], masses: &[f64]) -> Vec<f64> {
    kernel
        .chunks_exact(masses.len())
        .map(|row| row.iter().zip(masses).map(|(k, x)| k * x).sum())
        .collect()
}

fn solve(
    r: &Request,
    input: &MaxEntInput,
    method: Method,
    cutoff: f64,
    values: &[f64],
) -> Result<Solution, String> {
    let fit = match method {
        Method::MaxEnt => maximum_entropy(input),
        Method::Bryan => maximum_entropy_svd(input, cutoff),
    }
    .map_err(|e| e.to_string())?;
    let masses = &fit.spectral;
    let spectral: Vec<_> = masses.iter().zip(&r.weights).map(|(x, w)| x / w).collect();
    let integral = masses.iter().sum::<f64>();
    let reconstructed: Vec<f64> = r
        .kernel
        .iter()
        .map(|row| row.iter().zip(&spectral).map(|(k, a)| k * a).sum())
        .collect();
    let residual = difference(&reconstructed, values);
    let whitened_residual = difference(&forward(&input.kernel, masses), &input.values);
    let chi_squared = whitened_residual.iter().map(|x| x * x).sum::<f64>();
    if !positive(&spectral)
        || !integral.is_finite()
        || !finite(&residual)
        || !chi_squared.is_finite()
        || !fit.entropy.is_finite()
    {
        return Err("nonfinite reconstruction or nonpositive MaxEnt density".into());
    }
    Ok(Solution {
        alpha: fit.alpha,
        iterations: fit.iterations,
        entropy: fit.entropy,
        spectral,
        integral,
        reconstructed,
        residual,
        whitened_residual,
        chi_squared,
    })
}

fn sampling(
    r: &Request,
    input: &MaxEntInput,
    method: Method,
    cutoff: f64,
    obs: &Observations,
    projected: &[Vec<f64>],
) -> Sampling {
    let mut sample = input.clone();
    let mut spectra = Vec::new();
    let mut result = Sampling {
        alphas: Vec::new(),
        failures: Vec::new(),
        spectral_covariance: None,
        spectral_errors: None,
    };
    for (i, (values, white)) in obs.deletions.iter().zip(projected).enumerate() {
        sample.values.clone_from(white);
        match solve(r, &sample, method, cutoff, values) {
            Ok(fit) => {
                result.alphas.push(Some(fit.alpha));
                spectra.push(fit.spectral);
            }
            Err(e) => {
                result.alphas.push(None);
                result.failures.push(format!("delete_one[{i}]: {e}"));
            }
        }
    }
    if result.failures.is_empty() {
        // Covariance of jackknife pseudovalues divided by B equals
        // (B-1)^2 times the covariance of the mean of the deletion fits.
        let scale = (spectra.len() as f64 - 1.).powi(2);
        match covariance_of_mean(&spectra) {
            Ok(mut cov) => {
                for x in &mut cov {
                    *x *= scale;
                }
                if finite(&cov) {
                    result.spectral_errors = Some(
                        cov.iter()
                            .step_by(r.omega.len() + 1)
                            .map(|x| x.sqrt())
                            .collect(),
                    );
                    result.spectral_covariance = Some(
                        cov.chunks_exact(r.omega.len())
                            .map(<[f64]>::to_vec)
                            .collect(),
                    );
                } else {
                    result.failures.push("jackknife covariance overflow".into());
                }
            }
            Err(e) => result.failures.push(e),
        }
    }
    result
}

/// Fit both MaxEnt variants with identical whitening and scan chi² against
/// the retained covariance dimension. Zero-rank data or kernels are errors.
/// For singular covariance the likelihood ignores discarded directions, even
/// if they encode exact constraints. Inspect original-space residuals as well.
pub fn run(request: &Request) -> Result<Report, String> {
    let r = request;
    validate(r)?;
    let obs = observations(r)?;
    let mut diagnostics = Vec::new();
    let floor = |size: usize| 32. * f64::EPSILON * size as f64;
    let covariance_rcond = r.covariance_rcond.max(floor(obs.values.len()));
    let kernel_rcond = r
        .kernel_rcond
        .max(floor(r.omega.len().max(obs.values.len())));
    if covariance_rcond > r.covariance_rcond || kernel_rcond > r.kernel_rcond {
        diagnostics.push("relative eigenvalue cutoff raised to numerical precision floor".into());
    }
    let (mut input, projected) = whiten(r, &obs, covariance_rcond)?;
    let covariance_rank = input.values.len();
    let kernel_rank = bryan_rank(&input, kernel_rcond).map_err(|e| e.to_string())?;
    if covariance_rank < obs.values.len() {
        diagnostics
            .push("discarded covariance modes are unconstrained; inspect raw residuals".into());
    }
    if kernel_rank < r.omega.len() {
        diagnostics.push(
            "Bryan truncates spectral directions; inferred structure can depend on the prior"
                .into(),
        );
    }
    if obs.deletions.is_empty() {
        diagnostics.push(
            "sampling uncertainty unavailable: supply bins or synchronized delete_one estimates"
                .into(),
        );
    }
    if r.priors.len() == 1 {
        diagnostics.push("prior sensitivity unavailable: supply additional priors".into());
    }
    let mut fits: Vec<Fit> = Vec::new();
    for (prior_index, prior) in r.priors.iter().enumerate() {
        input.default = product(prior, &r.weights);
        for (index, method) in [Method::MaxEnt, Method::Bryan].into_iter().enumerate() {
            let mut fit = Fit {
                method,
                prior_index,
                prior: prior.clone(),
                solution: None,
                failure: None,
                prior_shift: None,
                method_shift: None,
                sampling: None,
            };
            match solve(r, &input, method, kernel_rcond, &obs.values) {
                Ok(solution) => {
                    if prior_index == 0 && !projected.is_empty() {
                        fit.sampling =
                            Some(sampling(r, &input, method, kernel_rcond, &obs, &projected));
                    }
                    let shift = |base: &Fit| {
                        base.solution
                            .as_ref()
                            .map(|s| difference(&solution.spectral, &s.spectral))
                    };
                    if prior_index > 0 {
                        fit.prior_shift = shift(&fits[index]);
                    }
                    if matches!(method, Method::Bryan) {
                        fit.method_shift = fits.last().and_then(shift);
                    }
                    fit.solution = Some(solution);
                }
                Err(e) => fit.failure = Some(e),
            }
            fits.push(fit);
        }
    }
    if fits.iter().all(|f| f.solution.is_none()) {
        diagnostics.push("no converged continuation; see per-fit failures".into());
    }
    Ok(Report {
        components: r.components(),
        values: obs.values,
        covariance: obs.covariance,
        covariance_rank,
        covariance_rcond,
        kernel_rank,
        kernel_rcond,
        omega: r.omega.clone(),
        weights: r.weights.clone(),
        alphas: r.alphas.clone(),
        fits,
        diagnostics,
    })
}
