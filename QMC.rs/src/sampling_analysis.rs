//! Signed block inference, imaginary-time forward kernels and instrumented sampling.
//! Each input row is [s O_0, ..., s O_p, s]. Complex coordinates occupy two
//! separately labelled real columns. Block within contiguous chains after warmup.

mod kernel;
mod live;
mod replay;
pub use replay::{Effective, Original, Recompute, ReplayState};

use carlo_rs::diagnostics::analysis::{self, Chain, Input, Method, Remainder, Sampling};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use kernel::{Convention, Frequency, Grid, Transform};
pub use live::{Algorithm, Record, Simulation};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub source: Source,
    pub block_size: usize,
    pub sign_floor: f64,
    #[serde(default)]
    pub bootstrap: Option<Bootstrap>,
    pub kernel: Option<Grid>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bootstrap {
    pub replicates: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Source {
    Signed {
        components: Vec<String>,
        sampling: Sampling,
        chains: Vec<Chain>,
    },
    Replay {
        state: ReplayState,
        #[serde(default)]
        events: Vec<Recompute>,
    },
    Live {
        simulation: Simulation,
    },
    /// Standalone forward calculation. No sampling inference is implied.
    Spectrum {},
}

impl Request {
    pub fn components(&self) -> Vec<String> {
        match &self.source {
            Source::Signed { components, .. } => components.clone(),
            Source::Replay { state, .. } => state.components.clone(),
            Source::Live { simulation } => simulation.algorithm.components(),
            Source::Spectrum {} => self.kernel.as_ref().map_or_else(Vec::new, Grid::components),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub components: Vec<String>,
    /// Joint ratio estimates in Carlo block order, excluding the full estimate.
    pub delete_one: Option<Vec<Vec<f64>>>,
    pub state: Option<ReplayState>,
    pub effective: Option<Vec<Effective>>,
    pub effective_count: Option<usize>,
    /// Per-component sum of observables before multiplying by the sign.
    pub effective_sum: Option<Vec<f64>>,
    pub event_count: Option<usize>,
    pub diagnostics: Option<Vec<String>>,
    pub estimate: Option<Vec<f64>>,
    pub stderr: Option<Vec<f64>>,
    pub covariance: Option<Vec<Vec<f64>>>,
    pub average_sign: Option<f64>,
    pub sign_stderr: Option<f64>,
    pub sign_floor: f64,
    /// Carlo's joint numerator/sign estimate, covariance, intervals and diagnostics.
    pub paired: Option<Value>,
    pub failure: Option<String>,
    pub kernel: Option<Transform>,
    pub scope: String,
    /// None for archives without instrumentation. One interval per attempted sweep.
    pub records: Option<Vec<Record>>,
    pub simulation: Option<Simulation>,
}

pub fn run(request: &Request) -> Result<Report, String> {
    if !(0.0..1.0).contains(&request.sign_floor) || request.block_size == 0 {
        return Err("require 0 <= sign_floor < 1 and block_size > 0".into());
    }
    let components = request.components();
    let kernel = request.kernel.as_ref().map(Grid::transform).transpose()?;
    let mut report = Report {
        components,
        delete_one: None,
        state: None,
        effective: None,
        effective_count: None,
        effective_sum: None,
        event_count: None,
        diagnostics: None,
        estimate: None,
        stderr: None,
        covariance: None,
        average_sign: None,
        sign_stderr: None,
        sign_floor: request.sign_floor,
        paired: None,
        failure: None,
        kernel,
        scope: "no sampler instrumentation collected".into(),
        records: None,
        simulation: None,
    };
    let (sampling, chains) = match &request.source {
        Source::Spectrum {} => {
            if report.kernel.is_none() {
                return Err("spectrum requires kernel".into());
            }
            return Ok(report);
        }
        Source::Signed {
            sampling, chains, ..
        } => {
            if matches!(sampling, Sampling::FixedBatch | Sampling::Summary) {
                return Err("need indexed post-warmup (sO,s) draws; fixed fields and summaries cannot supply chains".into());
            }
            if let Some(grid) = &request.kernel {
                if grid.tau.len() != report.components.len() {
                    return Err("one ordered real component required per kernel time".into());
                }
            }
            (*sampling, chains.clone())
        }
        Source::Live { simulation } => {
            if request.kernel.is_some() {
                return Err("live estimators are equal-time only".into());
            }
            report.scope = simulation.algorithm.scope().into();
            report.simulation = Some(simulation.clone());
            let records = simulation.collect()?;
            let state = ReplayState::from_records(report.components.clone(), &records)?;
            report.records = Some(records);
            replay::resolve(state, &[], &mut report)?
        }
        Source::Replay { state, events } => {
            if request
                .kernel
                .as_ref()
                .is_some_and(|g| state.live || g.tau.len() != report.components.len())
            {
                return Err("kernel requires one time per component and non-live data".into());
            }
            report.scope =
                "Measurement replay, original signs retained. No sampler steps repeated.".into();
            replay::resolve(state.clone(), events, &mut report)?
        }
    };
    if report.failure.is_some() {
        return Ok(report);
    }
    validate_chains(&report.components, &chains)?;
    estimate_signed(request, report, sampling, chains)
}

fn validate_chains(components: &[String], chains: &[Chain]) -> Result<(), String> {
    let width = components.len();
    let mut seen = std::collections::HashSet::new();
    if width == 0
        || components
            .iter()
            .any(|s| s.trim().is_empty() || !seen.insert(s))
    {
        return Err("need unique ordered component labels".into());
    }
    for chain in chains {
        if chain.weights.is_some()
            || chain.values.iter().any(|row| {
                row.len() != width + 1
                    || row[width].abs() > 1.0
                    || !row.iter().all(|v| v.is_finite())
            })
        {
            return Err(
                "expected finite [sO..., s] rows, |s| <= 1, without importance weights".into(),
            );
        }
    }
    Ok(())
}

fn estimate_signed(
    request: &Request,
    mut report: Report,
    sampling: Sampling,
    chains: Vec<Chain>,
) -> Result<Report, String> {
    let width = report.components.len();
    let mut labels: Vec<_> = report.components.iter().map(|s| format!("s*{s}")).collect();
    labels.push("sign".into());
    let (method, replicates, seed) = request
        .bootstrap
        .as_ref()
        .map_or((Method::Jackknife, 0, 0), |b| {
            (Method::Bootstrap, b.replicates, b.seed)
        });
    let input = Input {
        sampling,
        chains,
        labels,
        block_size: request.block_size,
        method,
        replicates,
        seed,
        remainder: Remainder::Reject,
        derived: vec![],
        fit: None,
    };
    let raw = match analysis::estimate(&input) {
        Ok(value) => value,
        Err(e) => {
            report.failure = Some(e.to_string());
            return Ok(report);
        }
    };
    let sign = raw.mean[width];
    let error = raw.stderr[width];
    report.average_sign = Some(sign);
    report.sign_stderr = Some(error);
    report.paired = Some(serde_json::to_value(raw).map_err(|e| e.to_string())?);
    // Reuse the same seed and block partition. Sign reversals across resamples
    // expose a pole even if neither sampled endpoint is close to zero.
    // Carlo calls the estimator on the full vector first, then once per block.
    let draws = (method == Method::Jackknife).then(|| std::cell::RefCell::new(Vec::new()));
    let ratio = analysis::estimate_with(&input, report.components.clone(), "signed_mean_v1", |x| {
        let d = x[width];
        if d.abs() <= request.sign_floor || d.signum() != sign.signum() {
            return Err(carlo_rs::CarloError::InvalidConfig {
                field: "sign".into(),
                reason: format!(
                    "unstable signed denominator {d}, full sign {sign}, floor {}",
                    request.sign_floor
                ),
            });
        }
        let values: Vec<_> = x[..width].iter().map(|v| v / d).collect();
        if let Some(rows) = &draws {
            rows.borrow_mut().push(values.clone());
        }
        Ok(values)
    });
    match ratio {
        Err(e) => report.failure = Some(e.to_string()),
        Ok(_) if sign.abs() <= error => {
            report.failure = Some("average sign unresolved within one standard error".into())
        }
        Ok(result) => {
            report.delete_one = draws.map(|rows| rows.into_inner().into_iter().skip(1).collect());
            report.estimate = Some(result.mean);
            report.stderr = Some(result.stderr);
            report.covariance = Some(result.covariance);
        }
    }
    Ok(report)
}
