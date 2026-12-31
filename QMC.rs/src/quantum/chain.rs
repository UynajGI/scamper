use super::{archive, PimcConfig, Sampler, System};
use carlo_rs::diagnostics::series::diagnose;
use carlo_rs::job::scan::digest;
use carlo_rs::{RngPhase, RngStreamKey};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const KIND: &str = "closed-path";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Estimate {
    pub mean: f64,
    pub stderr: Option<f64>,
    pub ess: Option<f64>,
    pub tau_int: Option<f64>,
    pub diagnostic: Option<String>,
}

fn estimate(values: &[f64]) -> Result<Estimate, String> {
    let scale = values.iter().fold(0.0_f64, |s, x| s.max(x.abs()));
    let mean = if scale == 0.0 {
        0.0
    } else {
        (values.iter().map(|x| x / scale).sum::<f64>() / values.len() as f64) * scale
    };
    if !mean.is_finite() {
        return Err("non-finite expectation".into());
    }
    Ok(match diagnose(values, None) {
        Ok(stats) => Estimate {
            mean,
            stderr: Some(stats.stderr),
            ess: Some(stats.ess),
            tau_int: Some(0.5 * stats.g),
            diagnostic: None,
        },
        Err(e) => Estimate {
            mean,
            stderr: None,
            ess: None,
            tau_int: None,
            diagnostic: Some(e.to_string()),
        },
    })
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Chain {
    config: PimcConfig,
    metadata: Value,
    initial: Vec<f64>,
    names: Vec<String>,
    sampler: Sampler,
    rng: Xoshiro256PlusPlus,
    sweeps: usize,
    samples: Vec<Vec<f64>>,
}

fn provenance(
    system: &System,
    config: &PimcConfig,
    initial: &[f64],
) -> Result<(Value, RngStreamKey), String> {
    let (model, sampling) = system.identities(config)?;
    let point = digest(&json!([sampling, initial]));
    let task_id = u64::from_str_radix(&point[..16], 16).map_err(|e| e.to_string())?;
    let key = RngStreamKey::new(config.seed)
        .with_task(task_id)
        .with_chain(config.chain);
    Ok((
        json!({
            "model": model,
            "task_id": task_id,
            "sampling_id":point,
            "stream_policy":"physical target, updates, initial state, chain and phase without read-only measurements/v2",
            "rng": "Carlo RngStreamKey/v1 Xoshiro256PlusPlus",
            "warmup_seed":key.with_phase(RngPhase::Thermalization).seed(),
            "sampling_seed":key.with_phase(RngPhase::Measurement).seed(),
            "dt":config.beta / config.beads as f64,
            "estimator":"Carlo series::diagnose; tau_int in stored samples",
        }),
        key,
    ))
}

fn sweep_count(config: &PimcConfig, samples: usize) -> Result<usize, String> {
    samples
        .checked_mul(config.stride)
        .and_then(|n| n.checked_add(config.warmup))
        .ok_or_else(|| "sweep count overflow".into())
}

impl Chain {
    pub fn new(system: &System, config: PimcConfig, initial: &[f64]) -> Result<Self, String> {
        let mut sampler = Sampler::new(system, &config, initial)?;
        let (metadata, key) = provenance(system, &config, initial)?;
        let mut warmup: Xoshiro256PlusPlus = key.with_phase(RngPhase::Thermalization).seeded();
        for _ in 0..config.warmup {
            sampler.sweep(system, &config, &mut warmup)?;
        }
        Ok(Self {
            config,
            metadata,
            initial: initial.to_vec(),
            names: system.names(),
            sampler,
            rng: key.with_phase(RngPhase::Measurement).seeded(),
            sweeps: config.warmup,
            samples: Vec::new(),
        })
    }

    pub fn config(&self) -> PimcConfig {
        self.config
    }
    pub fn metadata(&self) -> &Value {
        &self.metadata
    }
    pub fn sampler(&self) -> &Sampler {
        &self.sampler
    }
    pub fn names(&self) -> &[String] {
        &self.names
    }
    pub fn samples(&self) -> &[Vec<f64>] {
        &self.samples
    }
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }
    pub fn initial(&self) -> &[f64] {
        &self.initial
    }

    fn compatible(&self, system: &System, config: &PimcConfig) -> Result<(), String> {
        let (current, _) = provenance(system, config, &self.initial)?;
        if self.metadata != current {
            archive::compare(&self.metadata["model"], &current["model"], "PIMC.model")?;
            archive::compare(&self.metadata, &current, "PIMC")?;
        }
        if self.config != *config || self.names != system.names() {
            return Err("inconsistent PIMC configuration or measurement names".into());
        }
        if self.sweeps != sweep_count(config, self.samples.len())? {
            return Err("inconsistent sweep count".into());
        }
        self.sampler.validate(system, config)
    }

    pub fn append(&mut self, system: &System, samples: usize) -> Result<(), String> {
        self.compatible(system, &self.config)?;
        let total = self
            .samples
            .len()
            .checked_add(samples)
            .ok_or("sample count overflow")?;
        let sweeps = sweep_count(&self.config, total)?;
        let mut sampler = self.sampler.clone();
        let mut rng = self.rng.clone();
        let mut rows = Vec::new();
        rows.try_reserve_exact(samples).map_err(|e| e.to_string())?;
        for _ in 0..samples {
            for _ in 0..self.config.stride {
                sampler.sweep(system, &self.config, &mut rng)?;
            }
            let row = sampler.measure(system, &self.config)?;
            if row.len() != self.names.len() || row.iter().any(|x| !x.is_finite()) {
                return Err("invalid PIMC measurement".into());
            }
            rows.push(row);
        }
        self.samples
            .try_reserve(samples)
            .map_err(|e| e.to_string())?;
        self.samples.append(&mut rows);
        self.sampler = sampler;
        self.rng = rng;
        self.sweeps = sweeps;
        Ok(())
    }

    pub fn report(&self) -> Result<BTreeMap<String, Estimate>, String> {
        if self.samples.is_empty() {
            return Err("no production samples".into());
        }
        self.names
            .iter()
            .enumerate()
            .map(|(column, name)| {
                let values: Vec<_> = self.samples.iter().map(|row| row[column]).collect();
                Ok((name.clone(), estimate(&values)?))
            })
            .collect()
    }

    /// The product column is the bead-averaged two-point function at the requested lag.
    /// Center each row with the full-chain means to retain their covariance in the error.
    pub fn connected(&self, left: &str, right: &str, product: &str) -> Result<Estimate, String> {
        if self.samples.is_empty() {
            return Err("no production samples".into());
        }
        let column = |name: &str| {
            self.names
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| format!("unknown measurement {name}"))
        };
        let (a, b, ab) = (column(left)?, column(right)?, column(product)?);
        let average = |index: usize| {
            self.samples
                .iter()
                .map(|r| r[index] / self.samples.len() as f64)
                .sum::<f64>()
        };
        let (x, y) = (average(a), average(b));
        let series: Vec<_> = self
            .samples
            .iter()
            .map(|r| r[ab] - x * r[b] - y * r[a] + x * y)
            .collect();
        if series.iter().any(|v| !v.is_finite()) {
            return Err("connected correlation overflow".into());
        }
        estimate(&series)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        archive::store(path.as_ref(), KIND, self, |old| {
            old.metadata == self.metadata
                && old.config == self.config
                && old.initial == self.initial
                && old.names == self.names
                && self.samples.starts_with(&old.samples)
        })
    }

    pub fn restore(
        system: &System,
        config: PimcConfig,
        path: impl AsRef<Path>,
    ) -> Result<Self, String> {
        let chain: Self = archive::load(path.as_ref(), KIND)?;
        chain.compatible(system, &config)?;
        if chain
            .samples
            .iter()
            .any(|row| row.len() != chain.names.len() || row.iter().any(|x| !x.is_finite()))
        {
            return Err("invalid archived measurement".into());
        }
        Ok(chain)
    }
}

pub struct ScanPoint<'a> {
    pub system: &'a System,
    pub config: PimcConfig,
    pub initial: &'a [f64],
}

impl ScanPoint<'_> {
    pub fn id(&self) -> Result<String, String> {
        Ok(self.plan()?.0)
    }

    fn plan(&self) -> Result<(String, RngStreamKey), String> {
        Sampler::new(self.system, &self.config, self.initial)?;
        let (metadata, key) = provenance(self.system, &self.config, self.initial)?;
        Ok((digest(&json!([metadata, self.initial])), key))
    }
}

fn preflight(points: &[ScanPoint<'_>], samples: usize) -> Result<Vec<String>, String> {
    let mut seen = BTreeSet::new();
    points
        .iter()
        .map(|point| {
            sweep_count(&point.config, samples)?;
            let (id, key) = point.plan()?;
            for phase in [RngPhase::Thermalization, RngPhase::Measurement] {
                if !seen.insert(key.with_phase(phase).seed()) {
                    return Err("duplicate PIMC scan point or random stream".into());
                }
            }
            Ok(id)
        })
        .collect()
}

pub fn scan(points: &[ScanPoint<'_>], samples: usize) -> Result<Vec<Chain>, String> {
    preflight(points, samples)?;
    points
        .iter()
        .map(|point| {
            let mut chain = Chain::new(point.system, point.config, point.initial)?;
            chain.append(point.system, samples)?;
            Ok(chain)
        })
        .collect()
}

/// Resume each physical point to a total sample count. Reordering or extending
/// the grid does not change any existing stream or repeat a completed point.
pub fn scan_to(
    points: &[ScanPoint<'_>],
    total: usize,
    root: impl AsRef<Path>,
) -> Result<Vec<Chain>, String> {
    let ids = preflight(points, total)?;
    points
        .iter()
        .zip(ids)
        .map(|(point, id)| {
            let path = root.as_ref().join(format!("{id}.json"));
            let exists = path.try_exists().map_err(|e| e.to_string())?;
            let mut chain = if exists {
                Chain::restore(point.system, point.config, &path)?
            } else {
                Chain::new(point.system, point.config, point.initial)?
            };
            if chain.initial != point.initial {
                return Err("scan starting path changed".into());
            }
            let remaining = total
                .checked_sub(chain.samples.len())
                .ok_or("scan target would discard samples")?;
            if remaining > 0 || !exists {
                chain.append(point.system, remaining)?;
                chain.save(&path)?;
            }
            Ok(chain)
        })
        .collect()
}
