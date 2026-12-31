//! Finite-size diagnostics for a caller-selected physical hypothesis.
//! No method classifies a transition. All beta coordinates are inverse temperatures.

use crate::observables::scaling::{self, Point};
use serde::{Deserialize, Serialize};

mod batch;
mod fits;
pub use batch::{CrossingRequest, CrossingRow, CrossingStatus};
pub use fits::{Estimate, Fit, Grid, Noise, ScalingFit, WindowFit};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub observable: String,
    pub analysis: Analysis,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
pub enum Analysis {
    /// Independent pairs. Tolerance is absolute in observable units.
    BatchCrossings {
        requests: Vec<CrossingRequest>,
        #[serde(default = "batch::default_tolerance")]
        tolerance: f64,
    },
    /// Pair every size on a common beta grid. Optional independent standard errors
    /// are in curve-major order, then increasing beta.
    Crossings {
        curves: Vec<Curve>,
        stderr: Option<Vec<f64>>,
    },
    /// Local linear scaling, optionally with an additive irrelevant field.
    Scaling {
        curves: Vec<Curve>,
        noise: Noise,
        windows: Vec<[f64; 2]>,
        grid: Grid,
    },
    /// Equal-width histogram bin masses at one size and beta.
    Coexistence {
        size: usize,
        beta: f64,
        centers: Vec<f64>,
        counts: Vec<f64>,
    },
    /// Fit pseudo-critical inverse temperatures to beta_c + A/(ln L + shift)^2.
    Bkt {
        sizes: Vec<usize>,
        pseudo_beta: Vec<f64>,
        noise: Noise,
        shift: f64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Curve {
    pub size: usize,
    pub beta: Vec<f64>,
    pub values: Vec<f64>,
}

impl Request {
    /// Input order, also used by both covariance axes and fit indices.
    pub fn components(&self) -> Vec<String> {
        let name = &self.observable;
        match &self.analysis {
            Analysis::BatchCrossings { .. } => vec![self.observable.clone()],
            Analysis::Crossings { curves, .. } | Analysis::Scaling { curves, .. } => curves
                .iter()
                .flat_map(|c| {
                    c.beta
                        .iter()
                        .map(move |b| format!("{name}[L={},beta={b}]", c.size))
                })
                .collect(),
            Analysis::Coexistence {
                size,
                beta,
                centers,
                ..
            } => centers
                .iter()
                .map(|x| format!("{name}[L={size},beta={beta},bin={x}]"))
                .collect(),
            Analysis::Bkt { sizes, .. } => sizes.iter().map(|l| format!("{name}[L={l}]")).collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub components: Vec<String>,
    pub applicability: String,
    pub result: Outcome,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum Outcome {
    BatchCrossings {
        rows: Vec<CrossingRow>,
        tolerance: f64,
    },
    Crossings {
        pairs: Vec<Pair>,
    },
    Scaling {
        windows: Vec<WindowFit>,
        beta_c_range: Option<[f64; 2]>,
    },
    Coexistence {
        peaks: Vec<[usize; 2]>,
        double_peak: Option<DoublePeak>,
        reason: Option<String>,
    },
    Bkt {
        shift: f64,
        fit: Fit,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pair {
    pub sizes: [usize; 2],
    /// Empty if the piecewise-linear curves never meet on the measured grid.
    pub roots: Vec<Root>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Root {
    pub bracket: [f64; 2],
    /// Absent for a coincident interval.
    pub beta: Option<f64>,
    /// Linear propagation at a strict sign change only, conditional on the bracket.
    pub stderr: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoublePeak {
    pub centers: [f64; 2],
    pub separation: f64,
    pub valley_index: usize,
    /// Log geometric mean peak height relative to the valley, absent for zero counts.
    pub barrier_over_kt: Option<f64>,
}

fn increasing(x: &[f64]) -> bool {
    x.iter().all(|v| v.is_finite()) && x.windows(2).all(|w| w[0] < w[1])
}

fn points(curves: &[Curve]) -> Result<Vec<Point>, String> {
    if curves.len() < 2 || curves.windows(2).any(|w| w[0].size >= w[1].size) {
        return Err("need at least two strictly increasing sizes".into());
    }
    let mut data = Vec::new();
    for c in curves {
        if c.size == 0
            || c.beta.is_empty()
            || c.beta.len() != c.values.len()
            || !increasing(&c.beta)
            || c.values.iter().any(|v| !v.is_finite())
        {
            return Err(format!(
                "L={} requires positive size, increasing beta and matching finite values",
                c.size
            ));
        }
        data.extend(c.beta.iter().zip(&c.values).map(|(&beta, &value)| Point {
            l: c.size,
            beta,
            value,
        }));
    }
    Ok(data)
}

fn crossings(curves: &[Curve], stderr: Option<&[f64]>) -> Result<Outcome, String> {
    let data = points(curves)?;
    let n = curves[0].beta.len();
    if n < 2 || curves.iter().any(|c| c.beta != curves[0].beta) {
        return Err("crossings require a shared grid of at least two beta points".into());
    }
    if let Some(s) = stderr {
        fits::validate_errors(s, data.len())?;
    }
    let mut pairs = Vec::new();
    for (i, a) in data.chunks_exact(n).enumerate() {
        for (j, b) in data.chunks_exact(n).enumerate().skip(i + 1) {
            let mut roots = Vec::new();
            for root in scaling::crossings(a, b).map_err(|e| e.to_string())? {
                let [lo, hi] = root.bracket;
                let error = if let Some(s) = stderr.filter(|_| lo < hi && root.beta.is_some()) {
                    let k = a.partition_point(|p| p.beta < lo);
                    let sigma = |m: usize| s[i * n + m].hypot(s[j * n + m]);
                    let left = (a[k].value - b[k].value).abs();
                    let right = (a[k + 1].value - b[k + 1].value).abs();
                    let sum = left + right;
                    if !sum.is_finite() {
                        return Err("crossing slope overflow".into());
                    }
                    Some(
                        ((right / sum) * sigma(k)).hypot((left / sum) * sigma(k + 1))
                            * ((hi - lo) / sum),
                    )
                } else {
                    None
                };
                if error.is_some_and(|e| !e.is_finite())
                    || root.beta.is_some_and(|v| !v.is_finite())
                {
                    return Err("nonfinite interpolated crossing or uncertainty".into());
                }
                roots.push(Root {
                    bracket: root.bracket,
                    beta: root.beta,
                    stderr: error,
                });
            }
            pairs.push(Pair {
                sizes: [a[0].l, b[0].l],
                roots,
            });
        }
    }
    Ok(Outcome::Crossings { pairs })
}

fn interior_peaks(h: &[f64]) -> Vec<[usize; 2]> {
    let mut peaks = Vec::new();
    let mut i = 1;
    while i + 1 < h.len() {
        let start = i;
        while i + 1 < h.len() && h[i + 1] == h[start] {
            i += 1;
        }
        if i + 1 < h.len() && h[start] > h[start - 1] && h[i] > h[i + 1] {
            peaks.push([start, i]);
        }
        i += 1;
    }
    peaks
}

fn histogram(size: usize, beta: f64, x: &[f64], h: &[f64]) -> Result<Outcome, String> {
    if size == 0
        || !beta.is_finite()
        || x.len() < 3
        || x.len() != h.len()
        || !increasing(x)
        || h.iter().any(|v| !v.is_finite() || *v < 0.0)
        || h.iter().all(|v| *v == 0.0)
    {
        return Err("need size, finite beta and at least three increasing bins with nonnegative finite counts and positive mass".into());
    }
    let step = x[1] - x[0];
    if !(x[x.len() - 1] - x[0]).is_finite()
        || x.windows(2)
            .any(|w| ((w[1] - w[0]) - step).abs() > 1e-8 * step)
    {
        return Err("coexistence requires equally spaced bin centers".into());
    }
    let peaks = interior_peaks(h);
    let (double_peak, reason) = if let &[[a, b], [c, d]] = peaks.as_slice() {
        let centers = [x[a].midpoint(x[b]), x[c].midpoint(x[d])];
        let valley_index = (b + 1..c)
            .min_by(|&i, &j| h[i].total_cmp(&h[j]))
            .ok_or("missing interpeak valley")?;
        let valley = h[valley_index];
        let barrier_over_kt = (valley > 0.0).then(|| 0.5 * (h[a].ln() + h[c].ln()) - valley.ln());
        let reason = (valley == 0.0).then(|| "empty valley bin, barrier unresolved".into());
        (
            Some(DoublePeak {
                centers,
                separation: centers[1] - centers[0],
                valley_index,
                barrier_over_kt,
            }),
            reason,
        )
    } else {
        (
            None,
            Some(format!(
                "expected two interior peaks, found {}",
                peaks.len()
            )),
        )
    };
    Ok(Outcome::Coexistence {
        peaks,
        double_peak,
        reason,
    })
}

/// Validate observations and run only the explicitly requested diagnostic.
pub fn run(request: &Request) -> Result<Report, String> {
    if request.observable.trim().is_empty() {
        return Err("missing observable".into());
    }
    let (result, applicability) = match &request.analysis {
        Analysis::BatchCrossings { requests, tolerance } => (batch::analyze(requests, *tolerance)?, "Comparable dimensionless observables near a continuous transition. Piecewise linear on the closed common domain, without extrapolation. Absolute tolerance applies to differences at clipped grid knots. Finite-size roots can drift."),
        Analysis::Crossings { curves, stderr } => (crossings(curves,stderr.as_deref())?, "Comparable dimensionless observables near a continuous transition. Finite-size roots can drift. Independent errors propagate only inside fixed sign-changing brackets."),
        Analysis::Scaling { curves, noise, windows, grid } => (fits::scan(&points(curves)?,noise,windows,grid)?, "Local continuous scaling only. Grid profiles are conditional on the model and covariance. Compare windows for systematic drift. Coefficient errors hold grid parameters fixed."),
        Analysis::Coexistence { size,beta,centers,counts } => (histogram(*size,*beta,centers,counts)?, "First-order diagnostic for equilibrated histograms resolving both phases near equal weight. Check tunneling, binning and size dependence. Peak indices are inclusive. No sampling errors from counts alone."),
        Analysis::Bkt { sizes,pseudo_beta,noise,shift } => (fits::bkt(sizes,pseudo_beta,noise,*shift)?, "BKT pseudo-critical drift at large L for one fixed criterion. Leading inverse log squared only. Vary the fixed shift and minimum size to assess systematic error."),
    };
    Ok(Report {
        components: request.components(),
        applicability: applicability.into(),
        result,
    })
}
