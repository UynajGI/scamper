use super::{invalid, Block, CarloError, Input, Remainder, Sampling};
use crate::diagnostics::{chains, series};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

fn one() -> u64 {
    1
}

/// Contiguous post-warmup fragment. `stride` counts updates per measurement.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chain {
    pub id: String,
    pub start: u64,
    #[serde(default = "one")]
    pub stride: u64,
    pub values: Vec<Vec<f64>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "read_weights"
    )]
    pub weights: Option<Vec<f64>>,
}

// Omission means unit weights. Explicit null indicates missing data.
fn read_weights<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Vec<f64>>, D::Error> {
    Vec::<f64>::deserialize(d).map(Some)
}

/// Unique source interval [start,end). Dropped observations are at its end.
#[derive(Debug, Serialize)]
pub struct Interval {
    pub id: String,
    pub start: u64,
    pub end: u64,
    pub stride: u64,
    pub dropped: usize,
    pub blocks: usize,
    pub weighted: bool,
}

#[derive(Debug, Serialize)]
pub struct SeriesReport {
    pub interval: usize,
    pub n: usize,
    pub window: Option<usize>,
    pub rule: Option<String>,
    pub g: Option<f64>,
    pub tau_int: Option<f64>,
    pub ess: Option<f64>,
    pub stderr: Option<f64>,
    pub drift: Option<f64>,
    pub error: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ComponentDiagnostics {
    pub label: String,
    pub series: Vec<SeriesReport>,
    pub rhat: Option<f64>,
    pub split_rhat: Option<f64>,
    pub folded_rhat: Option<f64>,
    pub bulk_ess: Option<f64>,
    pub tail_ess: Option<f64>,
    pub tail_error: Option<String>,
    pub used_per_chain: Option<usize>,
    pub discarded: Vec<usize>,
    pub error: Option<String>,
}

pub(super) struct Data {
    pub(super) intervals: Vec<Interval>,
    pub(super) blocks: Vec<Block>,
    pub(super) duplicates: usize,
    pub(super) diagnostics: Vec<ComponentDiagnostics>,
}

#[derive(Clone, Copy, PartialEq)]
struct Draw<'a> {
    stride: u64,
    values: &'a [f64],
    weight: f64,
}
struct Run<'a> {
    id: &'a str,
    start: u64,
    rows: Vec<Draw<'a>>,
}

type Draws<'a> = BTreeMap<(&'a str, u64), Draw<'a>>;

fn collect_draws(input: &Input) -> Result<(Draws<'_>, usize), CarloError> {
    let mut unique = BTreeMap::new();
    let mut duplicates = 0;
    for c in &input.chains {
        let n = c.values.len();
        if c.id.trim().is_empty()
            || n == 0
            || c.stride == 0
            || c.start.checked_add(n as u64).is_none()
            || c.weights.as_ref().is_some_and(|w| w.len() != n)
        {
            return Err(invalid(format!(
                "chain {:?}: missing samples, invalid id, interval, stride or weight count",
                c.id
            )));
        }
        for (i, values) in c.values.iter().enumerate() {
            let index = c.start + i as u64;
            let weight = c.weights.as_ref().map_or(1., |w| w[i]);
            if values.len() != input.labels.len()
                || !values.iter().all(|x| x.is_finite())
                || !weight.is_finite()
                || weight <= 0.
            {
                return Err(invalid(format!(
                    "chain {} at {index}: expected finite labeled row and positive finite weight",
                    c.id
                )));
            }
            let row = Draw {
                stride: c.stride,
                weight,
                values,
            };
            if let Some(old) = unique.insert((c.id.as_str(), index), row) {
                if old != row {
                    return Err(invalid(format!(
                        "chain {}: conflicting overlap [{index},{})",
                        c.id,
                        index + 1
                    )));
                }
                duplicates += 1;
            }
        }
    }
    Ok((unique, duplicates))
}

fn contiguous_runs(unique: Draws<'_>) -> Vec<Run<'_>> {
    let mut runs: Vec<Run<'_>> = Vec::new();
    for ((id, index), row) in unique {
        if let Some(last) = runs.last_mut() {
            if id == last.id
                && index == last.start + last.rows.len() as u64
                && row.stride == last.rows[0].stride
            {
                last.rows.push(row);
                continue;
            }
        }
        runs.push(Run {
            id,
            start: index,
            rows: vec![row],
        });
    }
    runs
}

fn build_blocks(
    input: &Input,
    runs: &mut [Run<'_>],
) -> Result<(Vec<Interval>, Vec<Block>), CarloError> {
    let mut intervals = Vec::new();
    let mut blocks = Vec::new();
    for run in runs {
        let n = run.rows.len();
        let dropped = n % input.block_size;
        if dropped != 0 && input.remainder == Remainder::Reject {
            return Err(invalid(format!("chain {} from {}: {dropped} rows in incomplete block; explicitly request remainder=drop to discard",run.id,run.start)));
        }
        intervals.push(Interval {
            id: run.id.into(),
            start: run.start,
            end: run.start + n as u64,
            stride: run.rows[0].stride,
            dropped,
            blocks: n / input.block_size,
            weighted: run.rows.iter().any(|r| r.weight != 1.),
        });
        run.rows.truncate(n - dropped);
        for rows in run.rows.chunks_exact(input.block_size) {
            let mut block = Block::empty(input.labels.len());
            for r in rows {
                block.add(r.weight, r.values);
            }
            blocks.push(block);
        }
    }
    if blocks.len() < 2 {
        return Err(invalid(
            "missing raw samples or fewer than two complete blocks for uncertainty estimation",
        ));
    }
    Ok((intervals, blocks))
}

pub(super) fn prepare(input: &Input) -> Result<Data, CarloError> {
    let (unique, duplicates) = collect_draws(input)?;
    let mut runs = contiguous_runs(unique);
    let (intervals, blocks) = build_blocks(input, &mut runs)?;
    let unavailable = if input.sampling != Sampling::IndependentChain {
        Some("independent chains not declared")
    } else if runs.windows(2).any(|w| w[0].id == w[1].id) {
        Some("chain has gaps or stride changes; intervals are not independent chains")
    } else if intervals.iter().any(|r| r.stride != intervals[0].stride) {
        Some("chains have different measurement strides")
    } else {
        None
    };
    let diagnostics = input
        .labels
        .iter()
        .enumerate()
        .map(|(i, label)| {
            let columns: Vec<Vec<_>> = runs
                .iter()
                .map(|run| run.rows.iter().map(|r| r.values[i]).collect())
                .collect();
            let series = columns
                .iter()
                .enumerate()
                .map(|(interval, x)| series_report(interval, x))
                .collect();
            let result = match unavailable {
                Some(reason) => Err(reason.to_owned()),
                None => chains::diagnose(&columns).map_err(|e| e.to_string()),
            };
            let d = result.as_ref().ok();
            ComponentDiagnostics {
                label: label.clone(),
                series,
                rhat: d.map(|v| v.split_rhat.max(v.folded_rhat)),
                split_rhat: d.map(|v| v.split_rhat),
                folded_rhat: d.map(|v| v.folded_rhat),
                bulk_ess: d.map(|v| v.bulk_ess),
                tail_ess: d.and_then(|v| v.tail_ess),
                tail_error: d.and_then(|v| v.tail_error).map(|e| format!("{e:?}")),
                used_per_chain: d.map(|v| v.used_per_chain),
                discarded: d
                    .map(|v| v.trends.iter().map(|t| t.discarded).collect())
                    .unwrap_or_default(),
                error: result.err(),
            }
        })
        .collect();
    Ok(Data {
        intervals,
        blocks,
        duplicates,
        diagnostics,
    })
}

fn series_report(interval: usize, x: &[f64]) -> SeriesReport {
    let result = series::diagnose(x, None);
    let d = result.ok();
    SeriesReport {
        interval,
        n: x.len(),
        window: d.map(|v| v.window),
        rule: d.map(|v| format!("{:?}", v.rule)),
        g: d.map(|v| v.g),
        tau_int: d.map(|v| v.g / 2.),
        ess: d.map(|v| v.ess),
        stderr: d.map(|v| v.stderr),
        drift: d.map(|v| v.drift),
        error: result.err().map(|e| e.to_string()),
    }
}
