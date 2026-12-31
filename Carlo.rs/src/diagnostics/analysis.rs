//! Joint block inference for post-warmup draws from one target.
//! `start` counts measurements (not updates). Supply one fragment per contiguous
//! interval. Equal coordinates must agree exactly, including weight and stride.
//! Blocks are pooled as exchangeable units after blocking within runs only.
//! Choose a block size longer than the correlation scale. Weights are positive
//! importance weights, resampled with the observations, never draw probabilities.

mod fit;
mod samples;
use crate::CarloError;
pub use fit::{fit, fit_json, FitConfig, FitInput, FitReport, FitResult};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
pub use samples::{Chain, ComponentDiagnostics, Interval, SeriesReport};
use serde::{Deserialize, Serialize};
use serde_json::Value;

fn invalid(reason: impl Into<String>) -> CarloError {
    CarloError::InvalidConfig {
        field: "analysis".into(),
        reason: reason.into(),
    }
}

fn labels_valid(labels: &[String]) -> bool {
    let mut seen = std::collections::HashSet::new();
    !labels.is_empty()
        && labels
            .iter()
            .all(|s| !s.trim().is_empty() && seen.insert(s))
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Sampling {
    IndependentChain,
    Correlated,
    FixedBatch,
    Summary,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    Bootstrap,
    Jackknife,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Remainder {
    #[default]
    Reject,
    Drop,
}

/// Appended to the raw means in declaration order. Indices address raw labels.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Derived {
    Linear {
        label: String,
        coefficients: Vec<f64>,
    },
    Ratio {
        label: String,
        numerator: usize,
        denominator: usize,
        #[serde(default)]
        floor: f64,
    },
    Product {
        label: String,
        left: usize,
        right: usize,
    },
}
impl Derived {
    fn label(&self) -> &str {
        match self {
            Self::Linear { label, .. }
            | Self::Ratio { label, .. }
            | Self::Product { label, .. } => label,
        }
    }
    fn evaluate(&self, x: &[f64]) -> Result<f64, CarloError> {
        let get = |i: usize| {
            x.get(i)
                .copied()
                .ok_or_else(|| invalid("derived index outside raw labels"))
        };
        match self {
            Self::Linear { coefficients, .. } if coefficients.len() == x.len() => {
                Ok(x.iter().zip(coefficients).map(|(a, b)| a * b).sum())
            }
            Self::Linear { .. } => Err(invalid("linear coefficients must match labels")),
            Self::Product { left, right, .. } => Ok(get(*left)? * get(*right)?),
            Self::Ratio {
                numerator,
                denominator,
                floor,
                ..
            } => {
                let d = get(*denominator)?;
                if !floor.is_finite() || *floor < 0. || d.abs() <= *floor {
                    return Err(invalid(format!(
                        "{}: invalid floor or unresolved denominator",
                        self.label()
                    )));
                }
                Ok(get(*numerator)? / d)
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    pub sampling: Sampling,
    pub chains: Vec<Chain>,
    pub labels: Vec<String>,
    pub block_size: usize,
    pub method: Method,
    /// Bootstrap draw count. Jackknife always deletes every block once.
    #[serde(default)]
    pub replicates: usize,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub remainder: Remainder,
    #[serde(default)]
    pub derived: Vec<Derived>,
    pub fit: Option<FitConfig>,
}

#[derive(Debug, Serialize)]
pub struct Config {
    pub version: &'static str,
    pub sampling: Sampling,
    pub labels: Vec<String>,
    pub block_size: usize,
    pub method: Method,
    pub replicates: usize,
    pub seed: u64,
    pub remainder: Remainder,
    pub derived: Vec<Derived>,
    pub estimator: String,
    pub normalization: &'static str,
    pub resampling: &'static str,
    pub diagnostics: &'static str,
    pub intervals: Vec<Interval>,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub config: Config,
    pub labels: Vec<String>,
    pub samples: usize,
    pub duplicates: usize,
    pub blocks: usize,
    pub weight_sum: f64,
    /// Full-sample plug-in estimate, without bias correction.
    pub mean: Vec<f64>,
    pub stderr: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
    /// Diagnostics refer to input components, including for custom estimators.
    pub diagnostics: Vec<ComponentDiagnostics>,
    pub fit: Option<FitReport>,
}

/// JSON entry point. Use `fit_json` for an already estimated covariance.
pub fn analyze(input: Value) -> Result<Value, CarloError> {
    if matches!(
        input.get("sampling").and_then(Value::as_str),
        Some("summary" | "fixed_batch")
    ) {
        check_sampling(serde_json::from_value(input["sampling"].clone())?)?;
    }
    Ok(serde_json::to_value(estimate(&serde_json::from_value(
        input,
    )?)?)?)
}
fn check_sampling(sampling: Sampling) -> Result<(), CarloError> {
    match sampling {
        Sampling::FixedBatch=>Err(invalid("fixed_batch has no declared independent sampling units; block inference and chain diagnostics unavailable")),
        Sampling::Summary=>Err(invalid("summary lacks raw samples for blocking, resampling and chain diagnostics")),
        _=>Ok(())
    }
}

/// Joint weighted means with optional transformations and correlated fit.
pub fn estimate(input: &Input) -> Result<Report, CarloError> {
    let mut labels = input.labels.clone();
    labels.extend(input.derived.iter().map(|d| d.label().to_owned()));
    run(input, labels, "weighted_mean", |x| {
        let mut y = x.to_vec();
        for d in &input.derived {
            y.push(d.evaluate(x)?);
        }
        Ok(y)
    })
}

/// Apply a deterministic vector estimator to the weighted means of arbitrary
/// sufficient statistics. Include the estimator version and parameters in `name`.
/// The same function runs on the full data and on every joint resample.
pub fn estimate_with(
    input: &Input,
    labels: Vec<String>,
    name: &str,
    estimator: impl Fn(&[f64]) -> Result<Vec<f64>, CarloError>,
) -> Result<Report, CarloError> {
    if !input.derived.is_empty() || name.trim().is_empty() {
        return Err(invalid(
            "provide a named custom estimator and leave derived empty",
        ));
    }
    run(input, labels, name, estimator)
}

#[derive(Clone)]
struct Block {
    weight: f64,
    sums: Vec<f64>,
}
impl Block {
    fn empty(n: usize) -> Self {
        Self {
            weight: 0.,
            sums: vec![0.; n],
        }
    }
    fn add(&mut self, weight: f64, row: &[f64]) {
        self.weight += weight;
        for (s, x) in self.sums.iter_mut().zip(row) {
            *s += weight * x;
        }
    }
    fn merge(&mut self, b: &Self, sign: f64) {
        self.weight += sign * b.weight;
        for (s, x) in self.sums.iter_mut().zip(&b.sums) {
            *s += sign * x;
        }
    }

    fn delete(&self, blocks: &[Self], k: usize) -> Self {
        let mut sample = self.clone();
        sample.merge(&blocks[k], -1.);
        // Avoid subtracting away the other rows when one block dominates.
        if sample.weight <= self.weight * f64::EPSILON.sqrt()
            || sample
                .sums
                .iter()
                .zip(&self.sums)
                .any(|(v, total)| *total != 0. && v.abs() <= total.abs() * f64::EPSILON.sqrt())
        {
            sample = Self::empty(self.sums.len());
            for (i, b) in blocks.iter().enumerate() {
                if i != k {
                    sample.merge(b, 1.);
                }
            }
        }
        sample
    }
}

fn evaluate_block(
    b: &Block,
    p: usize,
    estimator: &impl Fn(&[f64]) -> Result<Vec<f64>, CarloError>,
) -> Result<Vec<f64>, CarloError> {
    if !b.weight.is_finite() || b.weight <= 0. {
        return Err(invalid("unresolved resample weight"));
    }
    let x: Vec<_> = b.sums.iter().map(|v| v / b.weight).collect();
    if !x.iter().all(|v| v.is_finite()) {
        return Err(invalid("weighted mean overflow"));
    }
    let y = estimator(&x)?;
    if y.len() != p || !y.iter().all(|v| v.is_finite()) {
        return Err(invalid(
            "estimator returned wrong dimension or nonfinite value",
        ));
    }
    Ok(y)
}

fn resample_covariance(
    input: &Input,
    blocks: &[Block],
    total: &Block,
    mean: &[f64],
    evaluate: impl Fn(&Block) -> Result<Vec<f64>, CarloError>,
) -> Result<(usize, Vec<Vec<f64>>), CarloError> {
    let n = blocks.len();
    let width = input.labels.len();
    let p = mean.len();
    let (count, scale) = match input.method {
        Method::Bootstrap => (input.replicates, 1. / (input.replicates - 1) as f64),
        Method::Jackknife => (n, (n - 1) as f64 / n as f64),
    };
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(input.seed);
    let mut covariance = vec![vec![0.; p]; p];
    let mut center = vec![0.; p];
    for k in 0..count {
        let sample = match input.method {
            Method::Jackknife => total.delete(blocks, k),
            Method::Bootstrap => {
                let mut b = Block::empty(width);
                for _ in 0..n {
                    b.merge(&blocks[rng.random_range(0..n)], 1.);
                }
                b
            }
        };
        let mut delta = evaluate(&sample).map_err(|e| invalid(format!("replicate {k}: {e}")))?;
        // Center near the full estimate before the symmetric Welford update.
        let m = (k + 1) as f64;
        for ((d, c), u) in delta.iter_mut().zip(&mut center).zip(mean) {
            *d = (*d - u) - *c;
            *c += *d / m;
        }
        for (row, a) in covariance.iter_mut().zip(&delta) {
            for (v, b) in row.iter_mut().zip(&delta) {
                *v += (a * b) * (k as f64 / m);
            }
        }
    }
    for v in covariance.iter_mut().flatten() {
        *v *= scale;
        if !v.is_finite() {
            return Err(invalid("resampling covariance overflow"));
        }
    }
    Ok((count, covariance))
}

fn run(
    input: &Input,
    labels: Vec<String>,
    name: &str,
    estimator: impl Fn(&[f64]) -> Result<Vec<f64>, CarloError>,
) -> Result<Report, CarloError> {
    check_sampling(input.sampling)?;
    if !labels_valid(&input.labels) || !labels_valid(&labels) || input.block_size == 0 {
        return Err(invalid(
            "need unique nonblank labels and positive block_size",
        ));
    }
    if input.method == Method::Bootstrap && input.replicates < 2 {
        return Err(invalid("bootstrap requires at least two replicates"));
    }
    let data = samples::prepare(input)?;
    let blocks = &data.blocks;
    let n = blocks.len();
    let width = input.labels.len();
    let p = labels.len();
    let mut total = Block::empty(width);
    for block in blocks {
        total.merge(block, 1.);
    }
    let evaluate = |b: &Block| evaluate_block(b, p, &estimator);
    let mean = evaluate(&total)?;
    let (count, covariance) = resample_covariance(input, blocks, &total, &mean, evaluate)?;
    let stderr = covariance
        .iter()
        .enumerate()
        .map(|(i, r)| r[i].sqrt())
        .collect();
    let fitted = input
        .fit
        .as_ref()
        .map(|cfg| fit::solve(&labels, &mean, &covariance, cfg))
        .transpose()?;
    let resampling = match input.method {
        Method::Jackknife => "pooled delete-one-block, (N-1)/N multiplier",
        Method::Bootstrap => "pooled Xoshiro256++ uniform blocks with replacement, B-1 divisor",
    };
    let config = Config {
        version: concat!(env!("CARGO_PKG_VERSION"), "/analysis-1"),
        sampling: input.sampling,
        labels: input.labels.clone(),
        block_size: input.block_size,
        method: input.method,
        seed: input.seed,
        replicates: count,
        remainder: input.remainder,
        derived: input.derived.clone(),
        estimator: name.into(),
        intervals: data.intervals,
        normalization: "sum(w*x)/sum(w), post-warmup retained rows in id/start order",
        resampling,
        diagnostics: concat!(
            "unweighted retained raw draws; initial-positive pairs with Bartlett ",
            "fallback; rank diagnostics use common even prefix"
        ),
    };
    Ok(Report {
        labels,
        mean,
        covariance,
        stderr,
        fit: fitted,
        samples: n * input.block_size,
        blocks: n,
        duplicates: data.duplicates,
        weight_sum: total.weight,
        diagnostics: data.diagnostics,
        config,
    })
}
