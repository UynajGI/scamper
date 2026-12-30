//! Incremental experiments. A layer is a named TaskGrid, not part of RNG identity.
//! Keep the experiment lock alive from preflight through the last commit.
use super::grid::{GridTask, TaskGrid};
use super::resume::{recovery_plan, Recovery, RecoveryPolicy, Spec};
use crate::CarloError;
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

fn invalid(reason: impl Into<String>) -> CarloError {
    CarloError::InvalidConfig {
        field: "scan".into(),
        reason: reason.into(),
    }
}

pub fn digest(input: &Value) -> String {
    format!("{:x}", Sha256::digest(input.to_string().as_bytes()))
}

pub fn directory(root: &Path, experiment: &str) -> PathBuf {
    root.join(format!("scan-{}", digest(&Value::from(experiment))))
}

#[derive(Default)]
pub struct Scan {
    tasks: BTreeMap<(u64, u64, u64), GridTask>,
    layers: BTreeMap<u64, BTreeSet<String>>,
}

impl Scan {
    /// Union grids, including grids with derived parameters and filters. A shared
    /// coordinate must have identical solver, seed, parameters and budget.
    pub fn add_layer(&mut self, name: &str, grid: &TaskGrid) -> Result<(), CarloError> {
        if name.trim().is_empty() {
            return Err(invalid("empty layer name"));
        }
        let plan = grid.plan()?;
        for task in plan.iter() {
            if self
                .tasks
                .get(&(task.task_id, task.chain, task.replica))
                .is_some_and(|old| old != &task)
            {
                return Err(invalid(format!("conflicting point {}", task.task_id)));
            }
        }
        for task in plan.iter() {
            self.layers
                .entry(task.task_id)
                .or_default()
                .insert(name.into());
            self.tasks
                .entry((task.task_id, task.chain, task.replica))
                .or_insert(task);
        }
        Ok(())
    }

    pub fn layers(&self, point: u64) -> Option<&BTreeSet<String>> {
        self.layers.get(&point)
    }
    pub fn tasks(&self) -> impl ExactSizeIterator<Item = &GridTask> {
        self.tasks.values()
    }

    /// Raise the absolute measurement target and/or append independent chains
    /// for this point. All replicas are preserved. Repeating a request is a no-op.
    pub fn extend_point(
        &mut self,
        point: u64,
        target: u64,
        chains: usize,
    ) -> Result<(), CarloError> {
        let range = (point, 0, 0)..=(point, u64::MAX, u64::MAX);
        let mut templates = Vec::new();
        for (_, task) in self.tasks.range(range) {
            if task.chain >= chains as u64
                || task.budget.sweeps > target
                || task.budget.thermalization.checked_add(target).is_none()
            {
                return Err(invalid("cannot shrink a point or overflow its budget"));
            }
            if task.chain == 0 {
                templates.push(task.clone());
            }
        }
        if templates.is_empty() {
            return Err(invalid("unknown point"));
        }
        templates
            .len()
            .checked_mul(chains)
            .ok_or_else(|| invalid("stream count overflow"))?;
        for mut task in templates {
            task.budget.sweeps = target;
            for chain in 0..chains as u64 {
                task.chain = chain;
                self.tasks
                    .insert((point, chain, task.replica), task.clone());
            }
        }
        Ok(())
    }

    /// Bind third-party observables and model parameters to stable grid streams.
    pub fn specs(
        &self,
        mut build: impl FnMut(&GridTask) -> Result<Spec, CarloError>,
    ) -> Result<Vec<Spec>, CarloError> {
        self.tasks()
            .map(|task| {
                let spec = build(task)?;
                let s = spec.stream;
                if (
                    s.task_id,
                    s.chain,
                    s.replica,
                    s.base_seed,
                    spec.target,
                    spec.thermalization,
                ) != (
                    task.task_id,
                    task.chain,
                    task.replica,
                    task.base_seed,
                    task.budget.sweeps,
                    task.budget.thermalization,
                ) {
                    return Err(invalid("spec differs from grid stream or budget"));
                }
                Ok(spec)
            })
            .collect()
    }
}

/// Attach coordinates to D1 generation records returned by `resume::result_report`.
/// Raw rows, archive paths and checkpoint provenance are left intact.
pub fn annotate(
    state: &mut Value,
    experiment: &str,
    id: &str,
    params: &Value,
    units: &Value,
) -> Result<(), CarloError> {
    if let Some(chains) = state.get_mut("chains").and_then(Value::as_array_mut) {
        for chain in chains {
            annotate(chain, experiment, id, params, units)?;
        }
        return Ok(());
    }
    let rows = state
        .get_mut("generations")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| invalid("missing generations"))?;
    for row in rows {
        let record = &mut row["record"];
        if !record["id"].is_object() || record["format"] != super::record::FORMAT {
            return Err(invalid("missing D1 identity"));
        }
        record["id"]["experiment"] = experiment.into();
        record["id"]["point"] = id.into();
        record["parameters"] = params.clone();
        record["units"] = units.clone();
    }
    Ok(())
}

#[derive(Default, Debug, Serialize)]
pub struct Cost {
    pub streams: usize,
    pub pending: usize,
    pub blocked: usize,
    pub total_sweeps: u64,
    pub remaining_sweeps: u64,
}

impl Cost {
    pub fn require_ready(&self, limit: Option<u64>) -> Result<(), CarloError> {
        if self.blocked != 0 {
            return Err(invalid(format!("{} blocked streams", self.blocked)));
        }
        if limit.is_some_and(|n| self.remaining_sweeps > n) {
            return Err(invalid("remaining sweeps exceed budget"));
        }
        Ok(())
    }
}

/// Inspect every stream before any solver starts. Remaining cost excludes
/// already committed sweeps, replay overhead and blocked streams.
pub fn preflight(
    root: &Path,
    specs: &[Spec],
    policy: RecoveryPolicy,
    parent: Option<u64>,
) -> Result<(Vec<Recovery>, Cost), CarloError> {
    let mut dirs = BTreeSet::new();
    let mut seeds = BTreeSet::new();
    for spec in specs {
        if !dirs.insert(spec.directory(root)) || !seeds.insert(spec.seed()) {
            return Err(invalid("duplicate stream directory or RNG seed"));
        }
    }
    let mut recovery = recovery_plan(root, specs, parent);
    let mut cost = Cost {
        streams: specs.len(),
        ..Cost::default()
    };
    let overflow = || invalid("sweep budget overflow");
    for (spec, item) in specs.iter().zip(&mut recovery) {
        item.apply_policy(policy);
        let total = spec
            .target
            .checked_add(spec.thermalization)
            .ok_or_else(overflow)?;
        cost.total_sweeps = cost.total_sweeps.checked_add(total).ok_or_else(overflow)?;
        cost.blocked += usize::from(item.blocked);
        if item.action.is_some() {
            cost.pending += 1;
            let left = total
                .checked_sub(item.last.map_or(0, |b| b.sweeps))
                .ok_or_else(overflow)?;
            cost.remaining_sweeps = cost
                .remaining_sweeps
                .checked_add(left)
                .ok_or_else(overflow)?;
        }
    }
    Ok((recovery, cost))
}

/// OS locks are released on process death. Never unlink the lock file: a
/// replacement inode would permit two simultaneous owners. Array workers
/// share the experiment lock but exclusively own their individual stream.
pub struct Lease {
    _experiment: File,
    _stream: Option<File>,
}

impl Lease {
    pub fn acquire(root: &Path, worker: Option<&Spec>) -> io::Result<Self> {
        fs::create_dir_all(root)?;
        let open = |name: &str| {
            OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(root.join(name))
        };
        let experiment = open(".scan.lock")?;
        let stream = if let Some(spec) = worker {
            experiment.lock_shared()?;
            let s = spec.stream;
            let file = open(&format!(".{}-{}-{}.lock", s.task_id, s.chain, s.replica))?;
            file.try_lock()?;
            Some(file)
        } else {
            experiment.try_lock()?;
            None
        };
        Ok(Self {
            _experiment: experiment,
            _stream: stream,
        })
    }
}

/// Atomically publish a complete decision under the caller's exclusive lease.
/// Crashes before rename leave only an ignored staging file.
pub fn publish(path: &Path, value: &Value) -> io::Result<()> {
    let dir = path
        .parent()
        .ok_or_else(|| io::Error::other("missing parent"))?;
    let staging = dir.join(format!(".pending-scan-{}", std::process::id()));
    let mut file = File::create(&staging)?;
    file.write_all(&serde_json::to_vec(value)?)?;
    file.sync_all()?;
    drop(file);
    fs::rename(staging, path)?;
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    Ok(())
}
