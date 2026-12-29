//! Correlated imaginary-time data, SSE order reweighting and Trotter limits.

use super::{maximum_entropy, AnalysisError, MaxEntInput, MaxEntSolution};
use nalgebra::{DMatrix, DVector, SymmetricEigen};

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

/// Measurements on one common imaginary-time grid.
#[derive(Debug, Clone)]
pub struct TauGrid {
    pub beta: f64,
    pub tau: Vec<f64>,
    pub mean: Vec<f64>,
    /// Row-major covariance of the mean over independent blocks.
    pub covariance: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct TauFit {
    pub solution: MaxEntSolution,
    /// Observed minus reconstructed correlator in the original tau basis.
    pub residuals: Vec<f64>,
}

impl TauGrid {
    /// Each row contains all tau measurements from the same block.
    pub fn from_blocks(beta: f64, tau: &[f64], blocks: &[Vec<f64>]) -> Result<Self, AnalysisError> {
        let n = tau.len();
        if !positive(beta)
            || n == 0
            || tau.iter().any(|t| !(0.0..=beta).contains(t))
            || tau.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(AnalysisError::invalid(
                "tau",
                "expected increasing times in [0, beta]",
            ));
        }
        if blocks.len() < 2
            || blocks
                .iter()
                .any(|b| b.len() != n || b.iter().any(|x| !x.is_finite()))
        {
            return Err(AnalysisError::invalid(
                "blocks",
                "need at least two complete finite rows",
            ));
        }
        let count = blocks.len() as f64;
        let mean: Vec<_> = (0..n)
            .map(|i| blocks.iter().map(|b| b[i]).sum::<f64>() / count)
            .collect();
        let mut covariance = vec![0.0; n * n];
        for row in blocks {
            for i in 0..n {
                for j in 0..n {
                    covariance[i * n + j] += (row[i] - mean[i]) * (row[j] - mean[j]);
                }
            }
        }
        for c in &mut covariance {
            *c /= count * (count - 1.0);
            if !c.is_finite() {
                return Err(AnalysisError::invalid("blocks", "covariance overflow"));
            }
        }
        Ok(Self {
            beta,
            tau: tau.to_vec(),
            mean,
            covariance,
        })
    }

    /// Whiten both data and row-major kernel with the same Cholesky factor.
    pub fn continue_spectrum(
        &self,
        omega: &[f64],
        kernel: &[f64],
        default: &[f64],
        alphas: &[f64],
    ) -> Result<TauFit, AnalysisError> {
        let n = self.tau.len();
        let m = omega.len();
        if n == 0
            || m == 0
            || self.mean.len() != n
            || self.covariance.len() != n * n
            || kernel.len() != n * m
            || kernel
                .iter()
                .chain(omega)
                .chain(&self.mean)
                .chain(&self.covariance)
                .any(|x| !x.is_finite())
        {
            return Err(AnalysisError::invalid(
                "grid",
                "invalid dimensions or nonfinite data",
            ));
        }
        let singular = || AnalysisError::invalid("covariance", "must be positive definite");
        let lower = DMatrix::from_row_slice(n, n, &self.covariance)
            .cholesky()
            .ok_or_else(singular)?
            .l();
        let values = DVector::from_column_slice(&self.mean);
        let matrix = DMatrix::from_row_slice(n, m, kernel);
        let white = lower.solve_lower_triangular(&matrix).ok_or_else(singular)?;
        let data = lower.solve_lower_triangular(&values).ok_or_else(singular)?;
        let solution = maximum_entropy(&MaxEntInput {
            omega: omega.to_vec(),
            kernel: white.transpose().as_slice().to_vec(),
            values: data.as_slice().to_vec(),
            errors: vec![1.0; n],
            default: default.to_vec(),
            alphas: alphas.to_vec(),
        })?;
        let residuals = values - matrix * DVector::from_column_slice(&solution.spectral);
        Ok(TauFit {
            solution,
            residuals: residuals.as_slice().to_vec(),
        })
    }
}

/// SSE statistics with effective sample size relative to the source ensemble.
#[derive(Debug, Clone, Copy)]
pub struct SseEstimate {
    pub mean_order: f64,
    pub energy: f64,
    pub ess_fraction: f64,
}

/// Bin n holds its source count or probability mass. The per-observation
/// weight is (target_beta / source_beta)^n, independent of the bin mass.
pub fn reweight_sse(
    histogram: &[f64],
    source_beta: f64,
    target_beta: f64,
    shift: f64,
    min_ess: f64,
) -> Result<SseEstimate, AnalysisError> {
    if !positive(source_beta)
        || !positive(target_beta)
        || !shift.is_finite()
        || !(0.0..=1.0).contains(&min_ess)
        || histogram.iter().any(|&h| !h.is_finite() || h < 0.0)
    {
        return Err(AnalysisError::invalid(
            "SSE",
            "invalid temperatures, shift, overlap or masses",
        ));
    }
    let log_ratio = target_beta.ln() - source_beta.ln();
    let occupied = histogram.iter().enumerate().filter(|&(_, &h)| h > 0.0);
    let pivot = occupied
        .clone()
        .map(|(n, _)| n as f64 * log_ratio)
        .fold(f64::NEG_INFINITY, f64::max);
    let (mut total, mut mass, mut squared, mut moment) = (0.0, 0.0, 0.0, 0.0);
    for (n, &h) in occupied {
        let weight = (n as f64 * log_ratio - pivot).exp();
        total += h;
        mass += h * weight;
        squared += h * weight * weight;
        moment += n as f64 * h * weight;
    }
    let ess_fraction = (mass / total) * (mass / squared);
    let mean_order = moment / mass;
    let energy = shift - mean_order / target_beta;
    if !positive(ess_fraction) || ess_fraction < min_ess || !energy.is_finite() {
        return Err(AnalysisError::invalid(
            "SSE",
            "empty or insufficient overlap",
        ));
    }
    Ok(SseEstimate {
        mean_order,
        energy,
        ess_fraction,
    })
}

/// Least squares fit to E(M) = intercept + slope (beta/M)^2.
#[derive(Debug, Clone)]
pub struct SliceFit {
    pub points: Vec<(usize, f64)>,
    pub intercept: f64,
    pub slope: f64,
}

pub fn fit_slices(beta: f64, points: &[(usize, f64)]) -> Result<SliceFit, AnalysisError> {
    if !positive(beta)
        || points.len() < 2
        || points.iter().any(|&(m, e)| m == 0 || !e.is_finite())
        || points.windows(2).any(|w| w[0].0 >= w[1].0)
    {
        return Err(AnalysisError::invalid(
            "slices",
            "need increasing positive counts and finite energies",
        ));
    }
    let x = |m: usize| (beta / m as f64).powi(2);
    let count = points.len() as f64;
    let mx = points.iter().map(|&(m, _)| x(m)).sum::<f64>() / count;
    let my = points.iter().map(|&(_, e)| e).sum::<f64>() / count;
    let mut xx = 0.0;
    let mut xy = 0.0;
    for &(m, e) in points {
        xx += (x(m) - mx).powi(2);
        xy += (x(m) - mx) * (e - my);
    }
    let slope = xy / xx;
    let intercept = my - slope * mx;
    if !slope.is_finite() || !intercept.is_finite() {
        return Err(AnalysisError::invalid("slices", "singular fit"));
    }
    Ok(SliceFit {
        points: points.to_vec(),
        intercept,
        slope,
    })
}

// Four Pauli spins with unit ferromagnetic coupling and periodic boundaries.
fn bonds(state: usize) -> f64 {
    let rotated = ((state << 1) & 15) | (state >> 3);
    4.0 - 2.0 * (state ^ rotated).count_ones() as f64
}

/// Differentiate the transfer trace analytically at fixed slice count.
pub fn trotter_energy(field: f64, beta: f64, slices: usize) -> Result<f64, AnalysisError> {
    if !positive(beta) || !field.is_finite() || field < 0.0 || slices == 0 {
        return Err(AnalysisError::invalid(
            "Trotter",
            "invalid field, beta or slice count",
        ));
    }
    let dt = beta / slices as f64;
    let c = (dt * field).cosh();
    let s = (dt * field).sinh();
    // T = exp(dt ZZ) exp(dt h X). A flip contributes sinh, a match cosh.
    let transfer = DMatrix::from_fn(16, 16, |i, j| {
        let flips = (i ^ j).count_ones() as i32;
        (dt * bonds(i)).exp() * s.powi(flips) * c.powi(4 - flips)
    });
    // T' = ZZ T + T h X. Cyclicity cancels M against d(dt)/d(beta).
    let exponent =
        u32::try_from(slices).map_err(|_| AnalysisError::invalid("slices", "too many slices"))?;
    let power = transfer.pow(exponent);
    let mut derivative = 0.0;
    for i in 0..16 {
        derivative += bonds(i) * power[(i, i)];
        for site in 0..4 {
            derivative += field * power[(i, i ^ (1 << site))];
        }
    }
    let energy = -derivative / power.trace();
    if !energy.is_finite() {
        return Err(AnalysisError::invalid(
            "Trotter",
            "nonfinite transfer trace",
        ));
    }
    Ok(energy)
}

#[derive(Debug, Clone)]
pub struct RingComparison {
    /// Physical partition function from exact diagonalization at target beta.
    pub partition: f64,
    pub ed: f64,
    pub reweighted: SseEstimate,
    pub direct: SseEstimate,
    pub fits: [SliceFit; 2],
}

// Trace the SSE series directly in the spin basis, without using eigenvalues.
// Bound the omitted tail using ||shift - H|| <= 2 shift. Include the second
// weight moment's effective beta when determining the source cutoff.
fn orders(operator: &DMatrix<f64>, beta: f64, bound: f64) -> Result<Vec<f64>, AnalysisError> {
    let mut term = DMatrix::<f64>::identity(16, 16);
    let mut masses = vec![16.0];
    let mut envelope = 16.0;
    for n in 1..=512 {
        term = &term * operator * (beta / n as f64);
        masses.push(term.trace());
        envelope *= bound / n as f64;
        if n as f64 > 2.0 * bound && envelope < 1e-18 {
            return Ok(masses);
        }
    }
    Err(AnalysisError::invalid(
        "SSE",
        "series exceeds reference cutoff",
    ))
}

/// Compare SSE from beta 0.5 (minimum ESS fraction 0.5), a fresh target
/// expansion, exact diagonalization and two overlapping Trotter fits.
pub fn ring_comparison(field: f64, beta: f64) -> Result<RingComparison, AnalysisError> {
    if !positive(beta) || !field.is_finite() || field < 0.0 {
        return Err(AnalysisError::invalid(
            "ring",
            "invalid beta or transverse field",
        ));
    }
    let source = 0.5_f64;
    let shift = 4.0 * (1.0 + field);
    let h = DMatrix::from_fn(16, 16, |i, j| match (i ^ j).count_ones() {
        0 => -bonds(i),
        1 => -field,
        _ => 0.0,
    });
    let operator = DMatrix::<f64>::identity(16, 16) * shift - &h;
    let bound = 2.0 * shift;
    let masses = orders(&operator, source, bound * source.max(beta * beta / source))?;
    let reweighted = reweight_sse(&masses, source, beta, shift, 0.5)?;
    let fresh = orders(&operator, beta, bound * beta)?;
    let direct = reweight_sse(&fresh, beta, beta, shift, 1.0)?;

    let levels = SymmetricEigen::new(h).eigenvalues;
    let partition = levels.iter().map(|&e| (-beta * e).exp()).sum::<f64>();
    let ed = levels.iter().map(|&e| e * (-beta * e).exp()).sum::<f64>() / partition;
    let points = [8, 16, 32, 64]
        .into_iter()
        .map(|m| Ok((m, trotter_energy(field, beta, m)?)))
        .collect::<Result<Vec<_>, AnalysisError>>()?;
    Ok(RingComparison {
        partition,
        ed,
        reweighted,
        direct,
        fits: [
            fit_slices(beta, &points[..3])?,
            fit_slices(beta, &points[1..])?,
        ],
    })
}
