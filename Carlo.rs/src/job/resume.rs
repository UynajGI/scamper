//! Serial, deterministic replay for named observables on a shared measurement sweep.
//! Each numbered directory is an atomic checkpoint and a B03 JSON archive
//! (empty during warmup). Unpublished staging directories are never inputs.
//! Reopening reconstructs the model and accumulators by running the committed
//! prefix again. Requires deterministic hooks, identical builds and a pure
//! observable. Timing measurements are excluded from the replay contract.

mod measurements;
use measurements::matches_samples;
pub use measurements::Measurements;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::compute::{ComputeContext, ExecutionPlan};
use crate::output::archive::{self, Format, Observable, Retention, Segment, Stream};
use crate::{
    CarloError, ContextCheckpoint, Estimate, FromParams, Params, Results, RngStreamKey, Run,
    RunConfig, RunId, TaskId,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Spec {
    pub stream: Stream,
    pub params: Params,
    /// Version the solver, observable, controller and build conventions together.
    pub schema: String,
    pub thermalization: u64,
    /// Total measurement sweeps, excluding warmup.
    pub target: u64,
    pub name: String,
    pub observable: Observable,
}

impl Spec {
    pub fn seed(&self) -> u64 {
        let s = self.stream;
        RngStreamKey::new(s.base_seed)
            .with_task(s.task_id)
            .with_chain(s.chain)
            .with_replica(s.replica)
            .seed()
    }

    pub fn directory(&self, root: &Path) -> PathBuf {
        let s = self.stream;
        root.join(format!("{}-{}-{}", s.task_id, s.chain, s.replica))
    }

    fn validate(&self) -> Result<(), CarloError> {
        if self.target == 0
            || self.thermalization.checked_add(self.target).is_none()
            || self.schema.trim().is_empty()
            || self.name.trim().is_empty()
            || self.observable.unit.trim().is_empty()
            || self.observable.normalization.trim().is_empty()
        {
            return Err(invalid("invalid budget, schema or observable"));
        }
        Ok(())
    }

    fn parameters(&self) -> BTreeMap<String, Value> {
        self.params
            .keys()
            .map(|k| (k.into(), Value::from(self.params.get::<String>(k))))
            .collect()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    /// First attempt or retry before any checkpoint was published.
    Retry,
    Resume,
    /// Increase the total target of a completed chain.
    Extend,
    /// Start a fresh stream with the same task and a different chain ID.
    AppendChain {
        parent: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Boundary {
    pub generation: u64,
    pub sweeps: u64,
    pub measurements: u64,
    pub target: u64,
}

#[derive(Debug)]
pub struct Failure {
    pub stream: Stream,
    pub last: Option<Boundary>,
    /// None means operator intervention is required.
    pub action: Option<Action>,
    pub reason: String,
}

#[derive(Serialize, Deserialize)]
struct Checkpoint {
    version: u32,
    carlo: String,
    model: String,
    spec: Spec,
    seed: u64,
    #[serde(default)]
    compute_execution_plan: Option<Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    observables: BTreeMap<String, Observable>,
    previous: Option<u64>,
    boundary: Boundary,
    start: u64,
    manifest: Option<u64>,
    context: ContextCheckpoint,
    rng: Xoshiro256PlusPlus,
    controller: Vec<u8>,
}

fn invalid(reason: impl ToString) -> CarloError {
    CarloError::InvalidConfig {
        field: "resume".into(),
        reason: reason.to_string(),
    }
}

fn io(path: &Path) -> impl FnOnce(std::io::Error) -> CarloError + '_ {
    move |source| CarloError::IoError {
        path: path.to_owned(),
        source,
    }
}

// Same accidental-corruption check as B03, over the exact bytes on disk.
pub(crate) fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
    })
}

fn read(path: &Path) -> Result<Vec<u8>, CarloError> {
    fs::read(path).map_err(io(path))
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), CarloError> {
    let mut file = fs::File::create_new(path).map_err(io(path))?;
    file.write_all(bytes).map_err(io(path))?;
    file.sync_all().map_err(io(path))
}

#[derive(Default, Clone, Copy, PartialEq)]
struct Head {
    last: Option<Boundary>,
    hash: Option<u64>,
}

impl Head {
    fn next(self) -> u64 {
        self.last.map_or(1, |b| b.generation + 1)
    }

    fn start(self, spec: &Spec) -> u64 {
        spec.thermalization + self.last.map_or(0, |b| b.measurements)
    }
}

fn load(
    dir: &Path,
    spec: &Spec,
    head: Head,
) -> Result<(Checkpoint, u64, Option<Segment>), CarloError> {
    let bytes = read(&dir.join("checkpoint.json"))?;
    let hash = checksum(&bytes);
    if read(&dir.join("checksum"))? != hash.to_le_bytes() {
        return Err(invalid("checkpoint checksum mismatch"));
    }
    let cp: Checkpoint = serde_json::from_slice(&bytes)?;
    validate_checkpoint(&cp, spec, head)?;
    let segment = load_segment(dir, spec, &cp)?;
    Ok((cp, hash, segment))
}

fn validate_checkpoint(cp: &Checkpoint, spec: &Spec, head: Head) -> Result<(), CarloError> {
    let b = cp.boundary;
    let mut expected = spec.clone();
    expected.target = b.target;
    expected.validate()?;
    if cp.version != 1
        || cp.carlo != env!("CARGO_PKG_VERSION")
        || cp.spec != expected
        || cp.seed != spec.seed()
        || cp.previous != head.hash
        || b.generation != head.next()
        || b.sweeps <= head.last.map_or(0, |old| old.sweeps)
        || b.measurements != b.sweeps.saturating_sub(spec.thermalization)
        || b.measurements > b.target
        || cp.context.sweep_count != b.sweeps
        || cp.context.thermalization_sweeps != spec.thermalization
        || cp.context.thermalized != (b.sweeps >= spec.thermalization)
        || cp.start != head.start(spec)
        || head.last.is_some_and(|old| {
            b.target < old.target || (b.target > old.target && old.measurements != old.target)
        })
    {
        return Err(invalid(
            "incompatible checkpoint, stream, parameters or range",
        ));
    }
    Ok(())
}

fn load_segment(dir: &Path, spec: &Spec, cp: &Checkpoint) -> Result<Option<Segment>, CarloError> {
    let mut segments = archive::read(dir)?;
    if cp.boundary.sweeps <= spec.thermalization {
        if !segments.is_empty() || cp.manifest.is_some() {
            return Err(invalid("unexpected warmup segment"));
        }
        return Ok(None);
    }
    let s = segments.pop().ok_or_else(|| invalid("missing segment"))?;
    if !segments.is_empty()
        || cp.manifest != Some(checksum(&read(&dir.join("0.manifest.json"))?))
        || segment_disagrees(&s, spec, cp)
    {
        return Err(invalid("checkpoint disagrees with archive"));
    }
    Ok(Some(s))
}

fn segment_disagrees(s: &Segment, spec: &Spec, cp: &Checkpoint) -> bool {
    s.stream != spec.stream
        || s.range != (cp.start..cp.boundary.sweeps)
        || s.thermalization_end != Some(spec.thermalization)
        || s.parameters != spec.parameters()
        || s.versions.get("solver") != Some(&spec.schema)
        || s.retention != Retention::Series
        || s.observables.get(&spec.name) != Some(&spec.observable)
        || !s.samples.keys().eq(s.observables.keys())
        || if cp.observables.is_empty() {
            s.samples.len() != 1
        } else {
            s.observables != cp.observables
        }
        || cp.compute_execution_plan.as_ref().is_some_and(|plan| {
            s.results.attribute("compute_execution_plan") != Some(plan)
                || s.results.attribute("derived_seed").and_then(Value::as_u64) != Some(cp.seed)
        })
}

fn samples<'a>(segment: Option<&'a Segment>, name: &str) -> &'a [f64] {
    segment.map_or(&[], |s| s.samples[name].as_slice())
}

fn scan(
    root: &Path,
    spec: &Spec,
    head: &mut Head,
    mut visit: impl FnMut(Checkpoint, Option<Segment>) -> Result<(), CarloError>,
) -> Result<(), CarloError> {
    spec.validate()?;
    let dir = spec.directory(root);
    if !dir.try_exists().map_err(io(&dir))? {
        return Ok(());
    }
    let mut names = Vec::new();
    for entry in fs::read_dir(&dir).map_err(io(&dir))? {
        let entry = entry.map_err(io(&dir))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with(".pending-") {
            names.push(name);
        }
    }
    names.sort();
    for name in names {
        if name != format!("{:020}", head.next()) {
            return Err(invalid(format!("missing or unexpected generation {name}")));
        }
        let path = dir.join(name);
        let (cp, hash, segment) =
            load(&path, spec, *head).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
        let boundary = cp.boundary;
        visit(cp, segment)?;
        head.last = Some(boundary);
        head.hash = Some(hash);
    }
    Ok(())
}

/// Verify storage without executing the model. Reports the stored target.
pub fn inspect(root: &Path, spec: &Spec) -> Result<Boundary, CarloError> {
    inspect_optional(root, spec)?.ok_or_else(|| invalid("no committed checkpoint"))
}

pub fn inspect_optional(root: &Path, spec: &Spec) -> Result<Option<Boundary>, CarloError> {
    let mut head = Head::default();
    scan(root, spec, &mut head, |_, _| Ok(()))?;
    Ok(head.last)
}

#[derive(Debug, Clone, Serialize)]
pub struct Recovery {
    pub stream: Stream,
    /// Last verified boundary, even if a later generation is corrupt.
    pub last: Option<Boundary>,
    pub last_compute: Option<Value>,
    pub stored_target: Option<u64>,
    pub requested_target: u64,
    pub action: Option<Action>,
    pub reason: String,
    pub complete: bool,
    pub blocked: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryPolicy {
    New,
    Automatic,
    RequireExisting,
}

impl Recovery {
    pub fn apply_policy(&mut self, policy: RecoveryPolicy) {
        if self.blocked {
            return;
        }
        let reason = match (policy, self.action) {
            (RecoveryPolicy::New, Some(Action::Retry)) => return,
            (RecoveryPolicy::New, _) => "a chain already exists; use resume",
            (RecoveryPolicy::RequireExisting, Some(Action::Retry)) => {
                "no committed checkpoint; use run or explicitly append a chain"
            }
            _ => return,
        };
        self.blocked = true;
        self.action = None;
        self.reason = reason.into();
    }
}

fn check_parent(root: &Path, spec: &Spec, parent: u64) -> Result<(), CarloError> {
    let mut source = spec.clone();
    source.stream.chain = parent;
    if source.seed() == spec.seed() || inspect(root, &source)?.target != spec.target {
        return Err(invalid("incompatible parent or duplicate stream"));
    }
    Ok(())
}

/// Plan in input order. An explicit parent applies only to missing streams.
pub fn recovery_plan(root: &Path, specs: &[Spec], parent: Option<u64>) -> Vec<Recovery> {
    specs
        .iter()
        .map(|spec| {
            let mut head = Head::default();
            let mut last_compute = None;
            let result = scan(root, spec, &mut head, |cp, segment| {
                last_compute = cp.compute_execution_plan.or_else(|| {
                    segment.and_then(|s| s.results.attribute("compute_execution_plan").cloned())
                });
                Ok(())
            });
            let complete = result.is_ok()
                && head
                    .last
                    .is_some_and(|b| b.target == spec.target && b.measurements == b.target);
            let (action, reason) = match (result, head.last) {
                (Err(e), _) => (None, e.to_string()),
                (_, None) => match parent {
                    None => (Some(Action::Retry), "no checkpoint".into()),
                    Some(parent) => match check_parent(root, spec, parent) {
                        Ok(()) => (Some(Action::AppendChain { parent }), "append chain".into()),
                        Err(e) => (None, format!("parent {parent}: {e}")),
                    },
                },
                _ if complete => (None, "complete".into()),
                (_, Some(b)) if b.target == spec.target => {
                    (Some(Action::Resume), "incomplete".into())
                }
                (_, Some(b)) if b.target < spec.target && b.measurements == b.target => {
                    (Some(Action::Extend), "extension requested".into())
                }
                _ => (None, "conflicting target".into()),
            };
            Recovery {
                stream: spec.stream,
                last: head.last,
                last_compute,
                stored_target: head.last.map(|b| b.target),
                requested_target: spec.target,
                action,
                reason,
                complete,
                blocked: action.is_none() && !complete,
            }
        })
        .collect()
}

/// One entry per unfinished or unreadable request, in caller order.
pub fn failures(root: &Path, specs: &[Spec]) -> Vec<Failure> {
    recovery_plan(root, specs, None)
        .into_iter()
        .filter(|r| !r.complete)
        .map(|r| Failure {
            stream: r.stream,
            last: r.last,
            action: r.action,
            reason: r.reason,
        })
        .collect()
}

/// Read verified generations without replay or a target equality requirement.
/// Warmup checkpoints have no archive or estimate. Counts are cumulative,
/// while samples and statistics cover only the indicated generation.
pub fn result_report(root: &Path, spec: &Spec) -> Result<Value, CarloError> {
    let mut head = Head::default();
    let mut archives = Vec::new();
    let mut generations = Vec::new();
    let directory = spec.directory(root);
    scan(root, spec, &mut head, |cp, segment| {
        let archive = segment
            .as_ref()
            .map(|_| directory.join(format!("{:020}", cp.boundary.generation)));
        if let Some(path) = &archive {
            archives.push(serde_json::to_value(path)?);
        }
        generations.push(generation_report(cp, segment.as_ref(), archive)?);
        Ok(())
    })?;
    let mut report = serde_json::json!({
        "last": head.last,
        "stored_target": head.last.map(|b| b.target),
        "requested_target": spec.target,
        "complete": head.last.is_some_and(|b| b.measurements == b.target && b.target == spec.target),
    });
    report["archives"] = Value::Array(archives);
    report["generations"] = Value::Array(generations);
    Ok(report)
}

fn generation_report(
    cp: Checkpoint,
    segment: Option<&Segment>,
    archive: Option<PathBuf>,
) -> Result<Value, CarloError> {
    let stored = &cp.spec;
    let b = cp.boundary;
    let plan = segment
        .and_then(|s| s.results.attribute("compute_execution_plan"))
        .or(cp.compute_execution_plan.as_ref());
    let mut row = serde_json::to_value(b)?;
    row["archive"] = serde_json::to_value(archive)?;
    row["compute_execution_plan"] = serde_json::to_value(plan)?;
    row["model"] = cp.model.into();
    row["stream"] = serde_json::to_value(stored.stream)?;
    row["base_seed"] = stored.stream.base_seed.into();
    row["derived_seed"] = cp.seed.into();
    row["thermalization"] = stored.thermalization.into();
    if let Some(s) = segment {
        row["parameters"] = serde_json::to_value(&s.parameters)?;
        row["versions"] = serde_json::to_value(&s.versions)?;
        row["versions"]["carlo-rs"] = serde_json::to_value(&cp.carlo)?;
    } else {
        row["parameters"] = serde_json::to_value(stored.parameters())?;
        row["versions"] = serde_json::json!({"carlo-rs": cp.carlo, "solver": stored.schema});
    }
    add_generation_samples(&mut row, stored, segment)?;
    let record =
        super::record::Record::from_generation(&row, super::record::Sampling::IndependentChain)?;
    row["record"] = serde_json::to_value(record)?;
    Ok(row)
}

fn add_generation_samples(
    row: &mut Value,
    stored: &Spec,
    segment: Option<&Segment>,
) -> Result<(), CarloError> {
    row["name"] = stored.name.clone().into();
    row["unit"] = stored.observable.unit.clone().into();
    row["normalization"] = stored.observable.normalization.clone().into();
    row["range"] = serde_json::to_value(segment.map(|s| &s.range))?;
    row["samples"] = serde_json::to_value(samples(segment, &stored.name))?;
    row["statistics"] = serde_json::to_value(segment.and_then(|s| s.results.get(&stored.name)))?;
    if let Some(segment) = segment {
        row["observables"] = serde_json::to_value(&segment.observables)?;
        row["series"] = serde_json::to_value(&segment.samples)?;
    }
    row["stride"] = 1.into();
    Ok(())
}

/// The pool is available to model operators, not to concurrent sweeps of this chain.
pub fn execution_metadata(plan: ExecutionPlan) -> Result<Value, CarloError> {
    let mut metadata = serde_json::to_value(plan)?;
    metadata["sweep_order"] = "sequential".into();
    metadata["thread_scope"] = "operator_budget".into();
    Ok(metadata)
}

/// Keeps uncommitted observations private until publication.
pub struct Session<M: FromParams<Rng = Xoshiro256PlusPlus>> {
    root: PathBuf,
    spec: Spec,
    run: Run<M, Xoshiro256PlusPlus>,
    measurements: Measurements<M>,
    head: Head,
    samples: BTreeMap<String, Vec<f64>>,
    poisoned: bool,
    /// Caller-owned state at the current boundary, persisted verbatim.
    pub controller: Vec<u8>,
}

impl<M: FromParams<Rng = Xoshiro256PlusPlus>> Session<M> {
    pub fn open(
        root: &Path,
        spec: &Spec,
        action: Action,
        observe: fn(&M) -> f64,
    ) -> Result<Self, CarloError> {
        Self::open_many(
            root,
            spec,
            action,
            Measurements::new(observe),
            ComputeContext::serial(),
        )
    }

    /// Bind execution resources before the first phase hook and any replay.
    /// Each invocation supplies its own budget, independent of the checkpoint.
    pub fn open_with_compute(
        root: &Path,
        spec: &Spec,
        action: Action,
        observe: fn(&M) -> f64,
        compute: ComputeContext,
    ) -> Result<Self, CarloError> {
        Self::open_many(root, spec, action, Measurements::new(observe), compute)
    }

    pub fn open_many(
        root: &Path,
        spec: &Spec,
        action: Action,
        mut measurements: Measurements<M>,
        compute: ComputeContext,
    ) -> Result<Self, CarloError> {
        spec.validate()?;
        measurements.bind(spec)?;
        M::validate_params(&spec.params)?;
        let config = RunConfig {
            thermalization_sweeps: spec.thermalization,
            measurement_sweeps: spec.target,
            base_seed: spec.stream.base_seed,
            binsize: 1,
            ..RunConfig::default()
        };
        let task = usize::try_from(spec.stream.task_id).map_err(invalid)?;
        let run = Run::new_with_compute(
            &spec.params,
            TaskId::new(task),
            RunId::new(spec.stream.chain),
            &config,
            spec.seed(),
            compute,
        )?;
        let mut session = Self {
            root: root.into(),
            spec: spec.clone(),
            run,
            measurements,
            head: Head::default(),
            samples: BTreeMap::new(),
            poisoned: false,
            controller: Vec::new(),
        };
        let mut head = Head::default();
        scan(root, spec, &mut head, |cp, segment| {
            session.replay(cp, segment.as_ref())
        })?;
        match (action, head.last) {
            (Action::Retry, None) => {}
            (Action::Resume, Some(b)) if b.target == spec.target && b.measurements < b.target => {}
            (Action::Extend, Some(b)) if b.target < spec.target && b.measurements == b.target => {}
            (Action::AppendChain { parent }, None) => check_parent(root, spec, parent)?,
            _ => return Err(invalid("action conflicts with checkpoint or target")),
        }
        session.head = head;
        Ok(session)
    }

    fn replay(&mut self, cp: Checkpoint, segment: Option<&Segment>) -> Result<(), CarloError> {
        if cp.model != std::any::type_name::<M>() {
            return Err(invalid("model type changed"));
        }
        self.measurements.verify(&cp.observables)?;
        while self.run.sweep_count() < cp.boundary.sweeps {
            self.step_inner(segment)?;
        }
        let ctx = self.run.context();
        if !matches_samples(segment, &self.samples)
            || ctx.rng != cp.rng
            || self.run.sweeps_done() != cp.boundary.measurements
            || serde_json::to_vec(&ctx.checkpoint_state())? != serde_json::to_vec(&cp.context)?
        {
            return Err(invalid("replay diverged in samples, counters or RNG"));
        }
        self.samples.clear();
        self.controller = cp.controller;
        Ok(())
    }

    pub fn run(&self) -> &Run<M, Xoshiro256PlusPlus> {
        &self.run
    }

    /// Returns the zero-based absolute sweep index and value after warmup.
    pub fn step(&mut self) -> Result<Option<(u64, f64)>, CarloError> {
        self.step_inner(None)
    }

    fn step_inner(
        &mut self,
        historical: Option<&Segment>,
    ) -> Result<Option<(u64, f64)>, CarloError> {
        if self.poisoned || self.run.is_complete() {
            return Err(invalid("failed or completed run"));
        }
        self.poisoned = true;
        let index = self.run.sweep_count();
        let row = if self.run.try_step()? == 1 {
            self.measurements
                .record(self.run.mc(), &mut self.samples, historical)?;
            let value = self
                .samples
                .get(&self.spec.name)
                .and_then(|values| values.last())
                .copied()
                .ok_or_else(|| invalid("missing primary observation"))?;
            Some((index, value))
        } else {
            None
        };
        self.poisoned = false;
        Ok(row)
    }

    pub fn commit(&mut self) -> Result<PathBuf, CarloError> {
        self.prepare()?.publish()
    }

    /// Write and verify both files before exposing either to readers.
    pub fn prepare(&mut self) -> Result<Pending<'_, M>, CarloError> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let spec = &self.spec;
        let boundary = Boundary {
            generation: self.head.next(),
            sweeps: self.run.sweep_count(),
            measurements: self.run.sweeps_done(),
            target: spec.target,
        };
        if self.poisoned || boundary.sweeps <= self.head.last.map_or(0, |b| b.sweeps) {
            return Err(invalid("failed run or no new sweeps"));
        }
        let parent = spec.directory(&self.root);
        fs::create_dir_all(&parent).map_err(io(&parent))?;
        let dir = loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(".pending-{}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => break path,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(io(&path)(e)),
            }
        };
        let start = self.head.start(spec);
        let plan = execution_metadata(self.run.context().compute_context().plan())?;
        let manifest = if self.samples.is_empty() {
            None
        } else {
            let estimates: HashMap<_, _> = self
                .samples
                .iter()
                .map(|(name, values)| (name.clone(), Estimate::from_bins(values)))
                .collect();
            let mut results = Results::from_measurements(&estimates);
            let mut metadata = results.metadata().clone();
            metadata.base_seed = spec.stream.base_seed;
            metadata.thermalization_sweeps = spec.thermalization;
            metadata.measurement_sweeps = boundary.sweeps - start;
            metadata.set_attribute("compute_execution_plan", plan.clone());
            metadata.set_attribute("derived_seed", spec.seed());
            // Session records one observation per post-warmup sweep. The
            // checkpoint interval is not the measurement stride.
            metadata.set_attribute("stride", 1_u64);
            metadata.set_attribute("sampling", "independent_chain");
            results.set_metadata(metadata);
            let mut s = Segment::new(spec.stream, start..boundary.sweeps, results);
            s.parameters = spec.parameters();
            s.versions.insert("solver".into(), spec.schema.clone());
            s.thermalization_end = Some(spec.thermalization);
            s.observables = self.measurements.definitions().clone();
            s.retention = Retention::Series;
            s.samples.clone_from(&self.samples);
            archive::append(&dir, Format::Json, &s)?;
            Some(checksum(&read(&dir.join("0.manifest.json"))?))
        };
        let cp = Checkpoint {
            version: 1,
            carlo: env!("CARGO_PKG_VERSION").into(),
            model: std::any::type_name::<M>().into(),
            spec: spec.clone(),
            seed: spec.seed(),
            compute_execution_plan: Some(plan),
            observables: self.measurements.definitions().clone(),
            previous: self.head.hash,
            boundary,
            start,
            manifest,
            context: self.run.context().checkpoint_state(),
            rng: self.run.context().rng.clone(),
            controller: self.controller.clone(),
        };
        let bytes = serde_json::to_vec(&cp)?;
        write(&dir.join("checkpoint.json"), &bytes)?;
        write(&dir.join("checksum"), &checksum(&bytes).to_le_bytes())?;
        let (_, hash, segment) = load(&dir, spec, self.head)?;
        if !matches_samples(segment.as_ref(), &self.samples) || hash != checksum(&bytes) {
            return Err(invalid("staging read-back mismatch"));
        }
        Ok(Pending {
            session: self,
            dir,
            boundary,
            hash,
        })
    }
}

/// A dropped or interrupted write remains private. Publication uses an atomic
/// same-filesystem directory rename. Existing generations are nonempty.
pub struct Pending<'a, M: FromParams<Rng = Xoshiro256PlusPlus>> {
    session: &'a mut Session<M>,
    dir: PathBuf,
    boundary: Boundary,
    hash: u64,
}

impl<M: FromParams<Rng = Xoshiro256PlusPlus>> Pending<'_, M> {
    pub fn publish(self) -> Result<PathBuf, CarloError> {
        let job = self.session;
        let mut current = Head::default();
        scan(&job.root, &job.spec, &mut current, |_, _| Ok(()))?;
        if current != job.head || load(&self.dir, &job.spec, current)?.1 != self.hash {
            return Err(invalid("stale writer or changed staging directory"));
        }
        let path = job
            .spec
            .directory(&job.root)
            .join(format!("{:020}", current.next()));
        fs::rename(&self.dir, &path).map_err(io(&path))?;
        job.head.last = Some(self.boundary);
        job.head.hash = Some(self.hash);
        job.samples.clear();
        Ok(path)
    }
}
