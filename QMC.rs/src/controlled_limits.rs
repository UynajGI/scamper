//! Single-axis QMC extrapolations with correlated polynomial fits.
//!
//! Each row is one estimate of the same scalar observable. Hold all other
//! controls fixed. Earlier limits are provenance supplied by the caller. To
//! compose stages, propagate the joint sampling covariance between series
//! before fitting the next axis. This module cannot infer that covariance,
//! establish commutativity of limits or validate an asymptotic regime.

use std::collections::{BTreeMap, HashSet};

use carlo_rs::diagnostics::analysis::{fit, FitConfig, FitInput};
use serde::{Deserialize, Serialize};

/// A step in chronological order, ending with the current fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Limit {
    ZeroTemperature,
    FiniteTemperature,
    ContinuousTime,
    Thermodynamic,
}

/// Raw coordinates must be positive and strictly monotone in input order.
/// Temperature uses k_B = 1. The caller specifies the leading power.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Axis {
    /// Polynomial in T^power, T = 1/beta, evaluated at zero.
    ZeroTemperature { beta: Vec<f64>, power: f64 },
    /// Polynomial in T^power at a positive T outside each fitted window.
    FiniteTemperature {
        temperature: Vec<f64>,
        target: f64,
        power: f64,
    },
    /// Even Trotter expansion in (beta/M)^2 as in `fit_slices`.
    ContinuousTime { beta: f64, slices: Vec<usize> },
    /// Polynomial in L^(-power) for linear extent L. Use power = 1 for
    /// the inverse-size expansion in lattice scaling.
    Thermodynamic { sizes: Vec<f64>, power: f64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub axis: Axis,
    /// Common controls, e.g. model, coupling and the fixed size or beta.
    pub fixed: BTreeMap<String, String>,
    pub limit_order: Vec<Limit>,
    /// Unique row labels in mean and covariance order.
    pub labels: Vec<String>,
    pub mean: Vec<f64>,
    /// Sampling covariance of means, including cross-row correlations.
    pub covariance: Vec<Vec<f64>>,
    /// Polynomial degrees in the transformed coordinate, reference first.
    pub degrees: Vec<usize>,
    /// Half-open row intervals, reference first. Empty uses all rows.
    #[serde(default)]
    pub ranges: Vec<[usize; 2]>,
    /// Relative covariance and design cutoff.
    #[serde(default = "default_rcond")]
    pub rcond: f64,
    /// Absolute covariance diagonal shift. Zero selects truncated GLS.
    #[serde(default)]
    pub ridge: f64,
}

fn default_rcond() -> f64 {
    1e-12
}

impl Request {
    pub fn components(&self) -> Vec<String> {
        self.labels.clone()
    }
}

/// One window and degree. Coefficients are in ascending powers of scaled x.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Estimate {
    pub range: [usize; 2],
    /// Minimum and maximum raw beta, T, slice count or L in the window.
    pub bounds: [f64; 2],
    pub degree: usize,
    pub coefficients: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
    pub chi_square: f64,
    pub dof: usize,
    pub effective_rank: usize,
    pub retained_rank: usize,
    pub cutoff: f64,
    pub prediction: f64,
    pub statistical_error: f64,
    /// Signed difference from the first window and first degree.
    pub systematic_shift: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub axis: Axis,
    pub fixed: BTreeMap<String, String>,
    pub limit_order: Vec<Limit>,
    pub labels: Vec<String>,
    /// Transformed coordinates divided by the maximum over all input rows.
    pub x: Vec<f64>,
    pub scale: f64,
    /// Target in the same scaled coordinate.
    pub at: f64,
    pub rcond: f64,
    pub ridge: f64,
    pub fits: Vec<Estimate>,
    pub prediction: f64,
    pub statistical_error: f64,
    /// Largest absolute shift, absent when no alternative was requested.
    /// This is a sensitivity diagnostic, not a confidence interval.
    pub systematic_error: Option<f64>,
}

struct Grid {
    limit: Limit,
    raw: Vec<f64>,
    x: Vec<f64>,
    scale: f64,
    at: f64,
}

fn positive(v: f64) -> bool {
    v.is_finite() && v > 0.0
}

fn monotone(values: &[f64]) -> bool {
    values.windows(2).all(|w| w[0] < w[1]) || values.windows(2).all(|w| w[0] > w[1])
}

impl Axis {
    fn grid(&self) -> Result<Grid, String> {
        let (limit, raw, power, target) = match self {
            Self::ZeroTemperature { beta, power } => {
                (Limit::ZeroTemperature, beta.clone(), *power, 0.0)
            }
            Self::FiniteTemperature {
                temperature,
                target,
                power,
            } => {
                if !positive(*target) {
                    return Err("target temperature must be positive and finite".into());
                }
                (
                    Limit::FiniteTemperature,
                    temperature.clone(),
                    *power,
                    *target,
                )
            }
            Self::ContinuousTime { beta, slices } => {
                if !positive(*beta) {
                    return Err("fixed beta must be positive and finite".into());
                }
                (
                    Limit::ContinuousTime,
                    slices.iter().map(|&m| m as f64).collect(),
                    2.0,
                    0.0,
                )
            }
            Self::Thermodynamic { sizes, power } => {
                (Limit::Thermodynamic, sizes.clone(), *power, 0.0)
            }
        };
        if !positive(power)
            || raw.len() < 2
            || !raw.iter().copied().all(positive)
            || !monotone(&raw)
        {
            return Err("need positive finite power and at least two strictly monotone positive finite coordinates".into());
        }
        let mut x: Vec<_> = raw
            .iter()
            .map(|&v| match self {
                Self::ContinuousTime { beta, .. } => (*beta / v).powi(2),
                Self::FiniteTemperature { .. } => v.powf(power),
                _ => v.powf(-power),
            })
            .collect();
        // Keep high powers of small time steps resolvable by the GLS design SVD.
        let scale = x.iter().copied().fold(0.0, f64::max);
        for v in &mut x {
            *v /= scale;
        }
        let at = target.powf(power) / scale;
        if !x.iter().copied().all(positive) || !monotone(&x) || (target > 0.0 && !positive(at)) {
            return Err(
                "transformed coordinates overflowed, underflowed or lost separation".into(),
            );
        }
        Ok(Grid {
            limit,
            raw,
            x,
            scale,
            at,
        })
    }
}

/// Fit every requested window/degree combination. Fail the request if any
/// model is unidentifiable or has no residual degrees of freedom.
pub fn run(request: &Request) -> Result<Report, String> {
    let grid = request.axis.grid()?;
    let mut seen = HashSet::new();
    if request.limit_order.last() != Some(&grid.limit)
        || request.limit_order.iter().any(|&step| !seen.insert(step))
    {
        return Err("limit_order must list distinct steps ending with the fitted axis".into());
    }
    if request.fixed.is_empty()
        || request
            .fixed
            .iter()
            .any(|(k, v)| k.trim().is_empty() || v.trim().is_empty())
    {
        return Err("declare fixed controls with nonempty names and values".into());
    }
    let input = FitInput {
        labels: request.components(),
        mean: request.mean.clone(),
        covariance: request.covariance.clone(),
        fit: FitConfig {
            x: grid.x,
            degrees: request.degrees.clone(),
            ranges: request.ranges.clone(),
            at: grid.at,
            rcond: request.rcond,
            ridge: request.ridge,
        },
    };
    let result = fit(&input).map_err(|e| format!("{:?} GLS: {e}", grid.limit))?;
    let mut fits = Vec::with_capacity(result.fits.len());
    for model in result.fits {
        let [start, end] = model.range;
        let first = grid.raw[start];
        let last = grid.raw[end - 1];
        let bounds = [first.min(last), first.max(last)];
        if let Axis::FiniteTemperature { target, .. } = &request.axis {
            if (bounds[0]..=bounds[1]).contains(target) {
                return Err(format!(
                    "target temperature must lie outside window {:?}",
                    model.range
                ));
            }
        }
        if model.dof == 0 {
            return Err(format!(
                "window {:?}, degree {}: no residual degrees of freedom",
                model.range, model.degree
            ));
        }
        fits.push(Estimate {
            range: model.range,
            bounds,
            degree: model.degree,
            coefficients: model.coefficients,
            covariance: model.covariance,
            chi_square: model.chi_square,
            dof: model.dof,
            effective_rank: model.effective_rank,
            retained_rank: model.retained_rank,
            cutoff: model.cutoff,
            prediction: model.prediction,
            statistical_error: model.statistical_error,
            systematic_shift: model.systematic_shift,
        });
    }
    Ok(Report {
        axis: request.axis.clone(),
        fixed: request.fixed.clone(),
        limit_order: request.limit_order.clone(),
        labels: result.labels,
        x: result.config.x,
        scale: grid.scale,
        at: grid.at,
        rcond: request.rcond,
        ridge: request.ridge,
        prediction: result.prediction,
        statistical_error: result.statistical_error,
        systematic_error: (fits.len() > 1).then_some(result.systematic_error),
        fits,
    })
}
