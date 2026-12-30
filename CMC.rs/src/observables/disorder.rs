//! Nested estimates for one observable at one temperature and measurement budget.
//! A two-ladder run contributes one mean, including for replica overlap. Neither
//! the ladders nor successive sweeps are independent thermal repetitions.

use crate::lattice::spin_glass::{disorder_average, ThermalEstimate};
pub use crate::lattice::spin_glass::{EdwardsAnderson, TemperingConfig};
pub use crate::{Bond, BondType, CsrLattice};
use std::collections::{BTreeMap, BTreeSet};

/// One independent run at fixed disorder. Assign stable stream IDs before sampling.
#[derive(Debug, Clone, Copy)]
pub struct ThermalRepeat {
    pub realization: u64,
    /// Unique within this realization.
    pub repeat: u64,
    /// Globally unique ladder stream IDs, including across realizations.
    pub replicas: [u64; 2],
    /// Number of joint measurements after warmup, counted once per pair.
    pub measurements: usize,
    /// For example, `TemperatureResult::energy.mean` from a two-ladder run.
    pub mean: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Realization {
    pub id: u64,
    pub repeats: usize,
    pub replicas: usize,
    pub measurements: usize,
    pub mean: f64,
    /// Sample variance of run means. None with only one independent run.
    pub repeat_variance: Option<f64>,
    /// Square root of repeat variance divided by the number of runs under the root.
    pub thermal_stderr: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DisorderReport {
    /// Sorted by realization ID. Each entry receives equal weight.
    pub realizations: Vec<Realization>,
    pub repeats: usize,
    pub replicas: usize,
    pub measurements: usize,
    pub mean: f64,
    /// Sample variance of realization means, including thermal noise.
    pub between_variance: Option<f64>,
    /// Uncorrected SE across realizations. Like between_variance, needs at least two.
    pub total_stderr: Option<f64>,
    /// Conditional SE of the grand mean. Requires two runs in every realization.
    pub thermal_stderr: Option<f64>,
    /// Residual SE after thermal subtraction. Requires both SEs above.
    pub disorder_stderr: Option<f64>,
    /// True only if subtraction gave a negative variance before clipping.
    pub variance_clipped: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisorderError {
    Empty,
    EmptyRepeat,
    UnequalLengths,
    DuplicateRepeat,
    SharedReplica,
    NonFinite,
    CountOverflow,
    VarianceOverflow,
}

impl std::fmt::Display for DisorderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid disorder sample: {self:?}")
    }
}

impl std::error::Error for DisorderError {}

// Normalize before squaring so intermediate sums need not fit in physical units.
fn moments(values: &[f64]) -> Result<(f64, Option<f64>), DisorderError> {
    if values.len() == 1 {
        return Ok((values[0], None));
    }
    let scale = values.iter().copied().map(f64::abs).fold(0.0, f64::max);
    if scale == 0.0 {
        return Ok((0.0, Some(0.0)));
    }
    let n = values.len() as f64;
    let mean = values.iter().map(|x| x / scale).sum::<f64>() / n;
    let sum = values
        .iter()
        .map(|x| (x / scale - mean).powi(2))
        .sum::<f64>();
    let variance = (sum / (n - 1.0)) * scale * scale;
    if !variance.is_finite() {
        return Err(DisorderError::VarianceOverflow);
    }
    Ok((mean * scale, Some(variance)))
}

/// Average within each realization before averaging across disorder. Run counts
/// may differ, but unequal run lengths are rejected. IDs detect declared reuse,
/// not hidden correlations or inadequate thermalization. Zero variance is an
/// observed tie and does not certify precision. Missing variances remain `None`.
///
/// For D realizations and R_i repeats with sample variance s_i², the conditional
/// thermal variance of the grand mean is sum(s_i² / R_i) / D². As in the CMC
/// spin-glass estimator, subtract this from the observed variance of the mean.
pub fn analyze(rows: &[ThermalRepeat]) -> Result<DisorderReport, DisorderError> {
    let length = rows.first().ok_or(DisorderError::Empty)?.measurements;
    let mut groups = BTreeMap::<u64, BTreeMap<u64, f64>>::new();
    let mut streams = BTreeSet::new();
    for row in rows {
        if row.measurements == 0 {
            return Err(DisorderError::EmptyRepeat);
        }
        if row.measurements != length {
            return Err(DisorderError::UnequalLengths);
        }
        if !row.mean.is_finite() {
            return Err(DisorderError::NonFinite);
        }
        let group = groups.entry(row.realization).or_default();
        if group.insert(row.repeat, row.mean).is_some() {
            return Err(DisorderError::DuplicateRepeat);
        }
        for stream in row.replicas {
            if !streams.insert(stream) {
                return Err(DisorderError::SharedReplica);
            }
        }
    }
    let measurements = length
        .checked_mul(rows.len())
        .ok_or(DisorderError::CountOverflow)?;
    let mut realizations = Vec::with_capacity(groups.len());
    let mut means = Vec::with_capacity(groups.len());
    let mut estimates = Vec::with_capacity(groups.len());
    for (id, group) in groups {
        let repeats = group.len();
        let (mean, repeat_variance) = moments(&group.into_values().collect::<Vec<_>>())?;
        let thermal_stderr = repeat_variance.map(|v| (v / repeats as f64).sqrt());
        if let Some(stderr) = thermal_stderr {
            estimates.push(ThermalEstimate { mean, stderr });
        }
        means.push(mean);
        realizations.push(Realization {
            id,
            repeats,
            replicas: 2 * repeats,
            measurements: length * repeats,
            mean,
            repeat_variance,
            thermal_stderr,
        });
    }
    let (mean, between_variance) = moments(&means)?;
    let total_stderr = between_variance.map(|v| (v / means.len() as f64).sqrt());
    let (thermal_stderr, disorder_stderr) = if estimates.len() != means.len() {
        (None, None)
    } else if estimates.len() == 1 {
        (Some(estimates[0].stderr), None)
    } else {
        let joint = disorder_average(&estimates).map_err(|_| DisorderError::NonFinite)?;
        (Some(joint.thermal_stderr), Some(joint.disorder_stderr))
    };
    Ok(DisorderReport {
        realizations,
        repeats: rows.len(),
        replicas: streams.len(),
        measurements,
        mean,
        between_variance,
        total_stderr,
        thermal_stderr,
        disorder_stderr,
        variance_clipped: matches!((total_stderr, thermal_stderr), (Some(t), Some(h)) if h > t),
    })
}
