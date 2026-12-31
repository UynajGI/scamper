//! Run struct for simulation lifecycle management.
//!
//! [`Run`] encapsulates a single Monte Carlo simulation run,
//! providing checkpoint/restart capability and lifecycle tracking.
//!
//! # Usage
//!
//! ```text
//! let mut run = Run::new(params, task_id, run_id, &config, seed)?;
//! while !run.is_complete() {
//!     run.step();
//!     if should_checkpoint {
//!         run.write_checkpoint(&path)?;
//!     }
//! }
//! let results = run.finalize(base_seed);
//! ```

use rand_core::{Rng, SeedableRng};
use std::time::Instant;

#[cfg(feature = "mpi")]
use mpi::topology::SimpleCommunicator;
#[cfg(feature = "hdf5")]
use std::path::Path;

use crate::{
    CarloError, Context, FromParams, Metadata, MonteCarlo, Params, Results, RunConfig, RunPhase,
};

#[cfg(feature = "hdf5")]
use hdf5::File as Hdf5File;

/// Agree before the next collective and preserve the first failing rank's diagnostic.
#[cfg(feature = "mpi")]
pub(crate) fn agree_result<T>(
    comm: &SimpleCommunicator,
    local: Result<T, CarloError>,
) -> Result<T, CarloError> {
    use mpi::{collective::SystemOperation, traits::*};
    if comm.size() == 1 {
        return local;
    }
    let candidate = if local.is_err() {
        comm.rank()
    } else {
        comm.size()
    };
    let mut source = comm.size();
    comm.all_reduce_into(&candidate, &mut source, SystemOperation::min());
    if source == comm.size() {
        return local;
    }
    let root = comm.process_at_rank(source);
    let mut message = match &local {
        Err(CarloError::MpiError(crate::backend::MpiError::Worker(message))) => {
            message.as_bytes().to_vec()
        }
        Err(error) => format!("communicator rank {source}: {error}").into_bytes(),
        Ok(_) => Vec::new(),
    };
    let mut len = message.len() as u64;
    root.broadcast_into(&mut len);
    message.resize(len as usize, 0);
    root.broadcast_into(message.as_mut_slice());
    if comm.rank() == source {
        return local;
    }
    Err(crate::backend::MpiError::Worker(String::from_utf8_lossy(&message).into_owned()).into())
}

/// Internal timing observables (prefixed with `_ll_` matching Carlo.jl).
pub mod timing {
    /// Wall-clock time of one sweep, in seconds.
    pub const SWEEP_TIME: &str = "_ll_sweep_time";
    /// Wall-clock time of one measurement pass, in seconds.
    pub const MEASURE_TIME: &str = "_ll_measure_time";
    /// Wall-clock time to read a checkpoint, in seconds.
    pub const CHECKPOINT_READ_TIME: &str = "_ll_checkpoint_read_time";
    /// Wall-clock time to write a checkpoint, in seconds.
    pub const CHECKPOINT_WRITE_TIME: &str = "_ll_checkpoint_write_time";
}

/// Run ID for tracking multiple runs of the same task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunId(pub u64);

impl RunId {
    /// Create a new run ID.
    pub fn new(id: u64) -> Self {
        Self(id)
    }

    /// Underlying `u64` value.
    pub fn as_u64(&self) -> u64 {
        self.0
    }
}

/// Task ID for identifying parameter sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaskId(pub usize);

impl TaskId {
    /// Create a new task ID.
    pub fn new(id: usize) -> Self {
        Self(id)
    }

    /// Underlying `usize` value.
    pub fn as_usize(&self) -> usize {
        self.0
    }
}

/// Single Monte Carlo simulation run.
pub struct Run<MC: MonteCarlo, R: Rng + SeedableRng> {
    /// Runtime context (RNG, measurements, sweep counter).
    context: Context<R>,

    /// Monte Carlo implementation.
    mc: MC,

    /// Task ID (parameter set index).
    task_id: TaskId,

    /// Run ID (unique within task).
    run_id: RunId,

    /// Target sweeps for this run.
    target_sweeps: u64,

    /// Completed sweeps.
    sweeps_done: u64,

    /// Run configuration.
    config: RunConfig,
}

impl<MC: MonteCarlo<Rng = R>, R: Rng + SeedableRng + Send> Run<MC, R> {
    /// Create a new run.
    pub fn new(
        params: &Params,
        task_id: TaskId,
        run_id: RunId,
        config: &RunConfig,
        seed: u64,
    ) -> Result<Self, CarloError>
    where
        MC: FromParams<Rng = R>,
    {
        Self::new_with_compute(
            params,
            task_id,
            run_id,
            config,
            seed,
            crate::ComputeContext::serial(),
        )
    }

    /// Create a run with explicit transient compute resources.
    ///
    /// The compute handle is available from the sampling `Context` and is not
    /// persisted in checkpoints. Restoring a checkpoint starts with the serial
    /// context unless the caller installs a new handle.
    pub fn new_with_compute(
        params: &Params,
        task_id: TaskId,
        run_id: RunId,
        config: &RunConfig,
        seed: u64,
        compute: crate::ComputeContext,
    ) -> Result<Self, CarloError>
    where
        MC: FromParams<Rng = R>,
    {
        let rng = R::seed_from_u64(seed);
        let mut context =
            Context::new_with_compute(rng, config.thermalization_sweeps, config.binsize, compute);
        let mut mc = MC::from_params(params, &mut context.rng)?;
        let initial_phase = if config.thermalization_sweeps == 0 {
            RunPhase::Measurement
        } else {
            RunPhase::Thermalization
        };
        context.enter_phase(initial_phase);
        mc.on_phase_start(initial_phase, &mut context);
        Ok(Self {
            context,
            mc,
            task_id,
            run_id,
            target_sweeps: config.measurement_sweeps,
            sweeps_done: 0,
            config: config.clone(),
        })
    }

    /// Create a configured run from an already constructed Monte Carlo value.
    ///
    /// This avoids forcing models with closures, shared datasets or other
    /// non-`Params` construction paths to implement [`crate::FromParams`].
    pub fn from_parts(
        mut context: Context<R>,
        mut mc: MC,
        task_id: TaskId,
        run_id: RunId,
        config: RunConfig,
    ) -> Self {
        let initial_phase = if config.thermalization_sweeps == 0 {
            RunPhase::Measurement
        } else {
            RunPhase::Thermalization
        };
        context.enter_phase(initial_phase);
        mc.on_phase_start(initial_phase, &mut context);
        Self {
            context,
            mc,
            task_id,
            run_id,
            target_sweeps: config.measurement_sweeps,
            sweeps_done: 0,
            config,
        }
    }

    /// Create run from existing context and MC (backward compatibility).
    pub fn from_context(context: Context<R>, mc: MC) -> Self {
        Self {
            context,
            mc,
            task_id: TaskId::new(0),
            run_id: RunId::new(0),
            target_sweeps: 0,
            sweeps_done: 0,
            config: RunConfig::default(),
        }
    }

    /// Execute one Monte Carlo step (sweep + optional measurement).
    /// Returns number of measurement sweeps (1 if thermalized, 0 otherwise).
    ///
    /// Automatically records sweep_time and measure_time as observables
    /// (prefixed with `_ll_` matching Carlo.jl convention).
    /// Returns zero on failure. Use [Self::try_step] to distinguish warmup.
    pub fn step(&mut self) -> u64 {
        self.try_step().unwrap_or(0)
    }

    /// Commit only a successful step. On error restore a full checkpoint
    /// before resuming, as RNG draws and model updates may have occurred.
    pub fn try_step(&mut self) -> Result<u64, CarloError> {
        self.mc.check_runtime()?;
        self.checked_step(MC::sweep, MC::measure, MC::check_runtime)
    }

    fn checked_step(
        &mut self,
        sweep: impl FnOnce(&mut MC, &mut Context<R>),
        measure: impl FnOnce(&mut MC, &mut Context<R>),
        check: impl Fn(&MC) -> Result<(), CarloError>,
    ) -> Result<u64, CarloError> {
        let desired_phase = if self.context.sweep_count() < self.config.thermalization_sweeps {
            RunPhase::Thermalization
        } else {
            RunPhase::Measurement
        };
        if self.context.phase() != desired_phase {
            let previous = self.context.phase();
            self.mc.on_phase_end(previous, &mut self.context);
            self.context.enter_phase(desired_phase);
            self.mc.on_phase_start(desired_phase, &mut self.context);
        }

        let sweep_start = Instant::now();
        sweep(&mut self.mc, &mut self.context);
        let sweep_time = sweep_start.elapsed().as_secs_f64();
        if let Err(error) = check(&self.mc) {
            self.context
                .discard_failed_measurements(self.config.binsize);
            return Err(error);
        }
        let collect = self.context.phase().collects_measurements();
        self.context.advance_sweep();

        if collect {
            let measure_start = Instant::now();
            measure(&mut self.mc, &mut self.context);
            let measure_time = measure_start.elapsed().as_secs_f64();

            if let Err(error) = check(&self.mc) {
                self.context.cancel_measurement_sweep();
                self.context
                    .discard_failed_measurements(self.config.binsize);
                return Err(error);
            }

            // Record timing observables
            self.context.measure(timing::SWEEP_TIME, sweep_time);
            self.context.measure(timing::MEASURE_TIME, measure_time);

            self.sweeps_done += 1;
            Ok(1)
        } else {
            Ok(0)
        }
    }

    /// Collective equivalent of [Self::step].
    #[cfg(feature = "mpi")]
    pub fn step_with_comm(&mut self, comm: &SimpleCommunicator) -> u64 {
        self.try_step_with_comm(comm).unwrap_or(0)
    }

    /// Agree on failure before ranks enter another collective hook.
    #[cfg(feature = "mpi")]
    pub fn try_step_with_comm(&mut self, comm: &SimpleCommunicator) -> Result<u64, CarloError> {
        agree_result(comm, self.mc.check_runtime())?;
        self.checked_step(
            |mc, ctx| mc.sweep_with_comm(ctx, comm),
            |mc, ctx| mc.measure_with_comm(ctx, comm),
            |mc| agree_result(comm, mc.check_runtime()),
        )
    }

    /// Run until the first failure. Use [Self::try_run] for diagnostics.
    pub fn run(&mut self, sweeps: u64) {
        let _ = self.try_run(sweeps);
    }

    /// Run multiple sweeps, returning the first model error.
    pub fn try_run(&mut self, sweeps: u64) -> Result<(), CarloError> {
        for _ in 0..sweeps {
            self.try_step()?;
        }
        Ok(())
    }

    /// Check if thermalized.
    pub fn is_thermalized(&self) -> bool {
        self.context.is_thermalized()
    }

    /// Get sweeps completed.
    pub fn sweeps_done(&self) -> u64 {
        self.sweeps_done
    }

    /// Get total sweep count (including thermalization).
    pub fn sweep_count(&self) -> u64 {
        self.context.sweep_count()
    }

    /// Check if run is complete.
    pub fn is_complete(&self) -> bool {
        self.sweeps_done >= self.target_sweeps
    }

    /// Get configured measurement-sweep target.
    pub fn target_sweeps(&self) -> u64 {
        self.target_sweeps
    }

    /// Get remaining measurement sweeps.
    pub fn remaining_sweeps(&self) -> u64 {
        self.target_sweeps.saturating_sub(self.sweeps_done)
    }

    /// Get task ID.
    pub fn task_id(&self) -> TaskId {
        self.task_id
    }

    /// Get run ID.
    pub fn run_id(&self) -> RunId {
        self.run_id
    }

    /// Get context reference.
    pub fn context(&self) -> &Context<R> {
        &self.context
    }

    /// Get mutable context reference.
    pub fn context_mut(&mut self) -> &mut Context<R> {
        &mut self.context
    }

    /// Get MC implementation reference.
    pub fn mc(&self) -> &MC {
        &self.mc
    }

    /// Get mutable MC implementation reference.
    pub fn mc_mut(&mut self) -> &mut MC {
        &mut self.mc
    }

    /// Return the model error instead of publishing partial results.
    pub fn try_finalize(self, base_seed: u64) -> Result<Results, CarloError> {
        let (results, mc) = self.finalize_with_mc(base_seed);
        mc.check_runtime()?;
        Ok(results)
    }

    /// Return empty results on failure. Prefer [Self::try_finalize] for diagnostics.
    pub fn finalize(self, base_seed: u64) -> Results {
        self.finalize_with_mc(base_seed).0
    }

    /// Finalize a run while returning ownership of the Monte Carlo value.
    ///
    /// Statistical samplers use this to recover posterior traces that are
    /// intentionally not flattened into Carlo.rs scalar measurements.
    pub fn finalize_with_mc(mut self, base_seed: u64) -> (Results, MC) {
        if self.mc.check_runtime().is_err() {
            return (Results::new(), self.mc);
        }
        let previous = self.context.phase();
        self.mc.on_phase_end(previous, &mut self.context);
        self.context.enter_phase(RunPhase::Finished);
        self.mc
            .on_phase_start(RunPhase::Finished, &mut self.context);
        if self.mc.check_runtime().is_err() {
            return (Results::new(), self.mc);
        }
        let (estimates, arrays) = self.context.finalize_measurements_split();
        let mut results = Results::from_measurements_with_arrays(&estimates, &arrays);
        for (name, estimate) in self.context.finalize_complex_measurements() {
            results.add_complex(&name, estimate);
        }
        results.set_metadata(Metadata {
            version: env!("CARGO_PKG_VERSION").to_string(),
            timestamp: jiff::Timestamp::now(),
            base_seed,
            thermalization_sweeps: self.config.thermalization_sweeps,
            measurement_sweeps: self.sweeps_done,
            n_tasks: 1,
            attributes: std::collections::BTreeMap::new(),
        });
        if let Some(width) = self
            .context
            .measurements()
            .uniform_bin_capacity(self.sweeps_done)
        {
            results.set_attribute("binsize", width);
        }
        (results, self.mc)
    }
}

#[cfg(feature = "hdf5")]
fn checkpoint_scalar(group: &hdf5::Group, name: &str) -> Result<u64, CarloError> {
    let data = group.dataset(name)?.read_1d::<u64>()?;
    match data.as_slice() {
        Some([value]) => Ok(*value),
        _ => Err(CarloError::CheckpointCorrupted {
            detail: format!("expected one {name}"),
        }),
    }
}

#[cfg(feature = "hdf5")]
struct RunMetadata {
    task_id: u64,
    run_id: u64,
    sweeps_done: u64,
    target_sweeps: u64,
}

#[cfg(feature = "hdf5")]
impl RunMetadata {
    fn read(group: &hdf5::Group) -> Result<Self, CarloError> {
        Ok(Self {
            task_id: checkpoint_scalar(group, "task_id")?,
            run_id: checkpoint_scalar(group, "run_id")?,
            sweeps_done: checkpoint_scalar(group, "sweeps_done")?,
            target_sweeps: checkpoint_scalar(group, "target_sweeps")?,
        })
    }
}

#[cfg(feature = "hdf5")]
impl<MC: MonteCarlo<Rng = R>, R: Rng + SeedableRng + Send + crate::RngCheckpointHdf5> Run<MC, R>
where
    MC: crate::MonteCarloCheckpoint,
{
    /// Scope supported by the model's versioned state hooks.
    pub fn restorable_checkpoint_scope() -> crate::CheckpointScope {
        if MC::checkpoint_schema().is_some() {
            crate::CheckpointScope::ModelState
        } else {
            crate::CheckpointScope::ContextOnly
        }
    }

    /// Write checkpoint to HDF5 file.
    ///
    /// Automatically records checkpoint_write_time as observable, and stamps
    /// the scope of what was written into the file's `metadata` group.
    pub fn write_checkpoint(&mut self, path: &Path) -> Result<(), CarloError> {
        self.mc.check_runtime()?;
        if self.context.measurement_namespace().is_some() {
            return Err(CarloError::InvalidConfig {
                field: "measurement_namespace".into(),
                reason: "finish the namespaced measurement before checkpointing".into(),
            });
        }
        let checkpoint_start = Instant::now();

        // Never truncate the published generation. TempPath also unlinks on
        // early returns, after all HDF5 handles have gone out of scope.
        let io_error = |source| CarloError::IoError {
            path: path.to_owned(),
            source,
        };
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let staged = tempfile::NamedTempFile::new_in(parent)
            .map_err(io_error)?
            .into_temp_path();
        let file = Hdf5File::create(&staged).map_err(|e| CarloError::InvalidConfig {
            field: "checkpoint".into(),
            reason: format!("Cannot create checkpoint file {}: {}", path.display(), e),
        })?;

        // Write version info
        let version_group =
            file.create_group("version")
                .map_err(|e| CarloError::InvalidConfig {
                    field: "checkpoint".into(),
                    reason: format!("Cannot create version group: {}", e),
                })?;

        version_group
            .new_dataset_builder()
            .with_data(env!("CARGO_PKG_VERSION").as_bytes())
            .create("carlo_version")
            .map_err(|e| CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot write carlo_version: {}", e),
            })?;

        // Write context
        let context_group =
            file.create_group("context")
                .map_err(|e| CarloError::InvalidConfig {
                    field: "checkpoint".into(),
                    reason: format!("Cannot create context group: {}", e),
                })?;

        // Create rank-specific subgroup (for multi-rank runs)
        let mut rank_group = context_group
            .create_group(&format!("rank{:04}", 0))
            .map_err(|e| CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot create rank group: {}", e),
            })?;

        self.context.write_checkpoint_hdf5(&mut rank_group)?;

        // Write MC-specific state
        let mut mc_group =
            file.create_group("simulation")
                .map_err(|e| CarloError::InvalidConfig {
                    field: "checkpoint".into(),
                    reason: format!("Cannot create simulation group: {}", e),
                })?;

        self.mc.write_checkpoint(&mut mc_group)?;
        if let Some(tag) = self.mc.checkpoint_context_tag(&self.context)? {
            mc_group
                .new_dataset_builder()
                .with_data(&[self.context.measurement_tag(tag)])
                .create("context_tag")?;
        }
        let written_scope = crate::CheckpointScope::of_group(&mc_group);

        self.write_run_metadata(&file, written_scope)?;

        drop((mc_group, rank_group, context_group, version_group));
        file.flush()?;
        file.close()?;
        std::fs::File::open(&staged)
            .and_then(|f| f.sync_all())
            .map_err(io_error)?;
        staged.persist(path).map_err(|e| io_error(e.error))?;
        // Record checkpoint write time
        let checkpoint_time = checkpoint_start.elapsed().as_secs_f64();
        self.context
            .measure(timing::CHECKPOINT_WRITE_TIME, checkpoint_time);

        Ok(())
    }

    fn write_run_metadata(
        &self,
        file: &Hdf5File,
        written_scope: crate::CheckpointScope,
    ) -> Result<(), CarloError> {
        let meta_group = file
            .create_group("metadata")
            .map_err(|e| CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot create metadata group: {}", e),
            })?;

        meta_group
            .new_dataset_builder()
            .with_data(&[self.task_id.as_usize() as u64])
            .create("task_id")
            .map_err(|e| CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot write task_id: {}", e),
            })?;

        meta_group
            .new_dataset_builder()
            .with_data(&[self.run_id.as_u64()])
            .create("run_id")
            .map_err(|e| CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot write run_id: {}", e),
            })?;

        meta_group
            .new_dataset_builder()
            .with_data(&[self.sweeps_done])
            .create("sweeps_done")
            .map_err(|e| CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot write sweeps_done: {}", e),
            })?;

        meta_group
            .new_dataset_builder()
            .with_data(&[self.target_sweeps])
            .create("target_sweeps")
            .map_err(|e| CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot write target_sweeps: {}", e),
            })?;

        if written_scope != Self::restorable_checkpoint_scope() {
            return Err(CarloError::CheckpointCorrupted {
                detail: "model did not write its declared checkpoint scope".into(),
            });
        }
        meta_group
            .new_dataset_builder()
            .with_data(written_scope.as_str().as_bytes())
            .create("checkpoint_scope")
            .map_err(|e| CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot write checkpoint_scope: {}", e),
            })?;
        Ok(())
    }

    /// Compatibility loader. Context-only files reconstruct a fresh model and
    /// cannot establish trajectory equivalence. Use resume for continuation.
    ///
    /// Automatically records checkpoint_read_time as observable.
    pub fn read_checkpoint(
        path: &Path,
        params: &Params,
        config: &RunConfig,
        seed: u64,
    ) -> Result<Option<Self>, CarloError>
    where
        MC: FromParams<Rng = R>,
    {
        Self::load(path, config, false, || {
            MC::from_params(params, &mut R::seed_from_u64(seed))
        })
    }

    /// Continue only models with explicit state or a stream-only guarantee.
    pub fn resume(
        path: &Path,
        params: &Params,
        config: &RunConfig,
        seed: u64,
    ) -> Result<Option<Self>, CarloError>
    where
        MC: FromParams<Rng = R>,
    {
        Self::load(path, config, true, || {
            MC::from_params(params, &mut R::seed_from_u64(seed))
        })
    }

    /// Strict continuation for Run::from_parts callers with external objects.
    pub fn resume_from_parts(
        path: &Path,
        mc: MC,
        config: &RunConfig,
    ) -> Result<Option<Self>, CarloError> {
        Self::load(path, config, true, || Ok(mc))
    }

    fn validate_checkpoint_scope(
        path: &Path,
        meta_group: &hdf5::Group,
        mc_group: &hdf5::Group,
        strict: bool,
    ) -> Result<crate::CheckpointScope, CarloError> {
        // Reject a checkpoint written by a model that saved more (or less) than
        // this one restores: resuming a stateful run into a context-only model
        // would silently continue from the wrong state. Files written before
        // this dataset existed carry context only, which matches the default.
        let stored_scope = if meta_group.link_exists("checkpoint_scope") {
            let raw = meta_group.dataset("checkpoint_scope")?.read_1d::<u8>()?;
            String::from_utf8_lossy(&raw.to_vec())
                .parse::<crate::CheckpointScope>()
                .map_err(|e| CarloError::CheckpointCorrupted {
                    detail: e.to_string(),
                })?
        } else {
            crate::CheckpointScope::ContextOnly
        };
        let restorable = Self::restorable_checkpoint_scope();
        let actual = if mc_group.member_names()?.is_empty() {
            crate::CheckpointScope::ContextOnly
        } else {
            crate::CheckpointScope::ModelState
        };
        if stored_scope != restorable || stored_scope != actual {
            return Err(CarloError::CheckpointCorrupted {
                detail: format!(
                    "checkpoint_scope mismatch: file records `{}`, simulation contains `{}`, model restores \
                     `{}` (checkpoint at `{}`)",
                    stored_scope.as_str(),
                    actual.as_str(),
                    restorable.as_str(),
                    path.display()
                ),
            });
        }

        if strict
            && stored_scope == crate::CheckpointScope::ContextOnly
            && !MC::context_only_resume_safe()
        {
            return Err(CarloError::CheckpointCorrupted {
                detail: "context_only does not guarantee model continuation".into(),
            });
        }
        if !strict
            && stored_scope == crate::CheckpointScope::ContextOnly
            && !MC::context_only_resume_safe()
        {
            tracing::warn!("loading context_only checkpoint with a fresh model, trajectory continuity is not guaranteed");
        }
        Ok(stored_scope)
    }

    fn validate_run_context(
        metadata: &RunMetadata,
        config: &RunConfig,
        context: &mut Context<R>,
        rank_group: &hdf5::Group,
        report: &crate::CheckpointLoadReport,
        stored_scope: crate::CheckpointScope,
    ) -> Result<(), CarloError> {
        if report.defaulted_any() {
            tracing::warn!(missing = ?report.legacy_defaults, "checkpoint lacks algorithm clocks");
        }
        let warmup = config.thermalization_sweeps;
        if metadata.target_sweeps != config.measurement_sweeps
            || context.thermalization_sweeps() != warmup
            || context.sweep_count().saturating_sub(warmup) != metadata.sweeps_done
            || checkpoint_scalar(rank_group, "measurements/default_binsize")?
                != config.binsize as u64
            || (stored_scope == crate::CheckpointScope::ModelState && report.defaulted_any())
        {
            return Err(CarloError::CheckpointCorrupted {
                detail: "incompatible run config, clocks or sweep counters".into(),
            });
        }
        // Run switches phases at the beginning of the NEXT step.
        if warmup > 0 && context.sweep_count() == warmup {
            context.enter_phase(RunPhase::Thermalization);
        }
        Ok(())
    }

    fn restore_model(
        build: impl FnOnce() -> Result<MC, CarloError>,
        mc_group: &hdf5::Group,
        context: &Context<R>,
    ) -> Result<MC, CarloError> {
        let mut mc = build()?;
        mc.read_checkpoint(mc_group)?;
        if let Some(tag) = mc.checkpoint_context_tag(context)? {
            let schema = mc_group.dataset("schema")?.read_1d::<u8>()?;
            let current = MC::checkpoint_schema().map(str::as_bytes) == schema.as_slice();
            let tagged = mc_group.link_exists("context_tag");
            if (current && !tagged)
                || (tagged
                    && checkpoint_scalar(mc_group, "context_tag")? != context.measurement_tag(tag))
            {
                return Err(CarloError::CheckpointCorrupted {
                    detail: "model and context integrity check failed".into(),
                });
            }
        }
        Ok(mc)
    }

    fn load(
        path: &Path,
        config: &RunConfig,
        strict: bool,
        build: impl FnOnce() -> Result<MC, CarloError>,
    ) -> Result<Option<Self>, CarloError> {
        if !path
            .try_exists()
            .map_err(|e| CarloError::CheckpointCorrupted {
                detail: e.to_string(),
            })?
        {
            return Ok(None);
        }

        let checkpoint_start = Instant::now();

        let file = Hdf5File::open(path).map_err(|e| CarloError::InvalidConfig {
            field: "checkpoint".into(),
            reason: format!("Cannot open checkpoint file {}: {}", path.display(), e),
        })?;

        // Read metadata
        let meta_group = file
            .group("metadata")
            .map_err(|e| CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot open metadata group: {}", e),
            })?;

        let metadata = RunMetadata::read(&meta_group)?;

        // Read context
        let context_group = file
            .group("context")
            .map_err(|e| CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot open context group: {}", e),
            })?;

        let rank_group = context_group.group(&format!("rank{:04}", 0)).map_err(|e| {
            CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot open rank group: {}", e),
            }
        })?;

        let (mut context, report) =
            Context::<R>::read_checkpoint_hdf5_with_report(&rank_group, config.binsize)?;

        // Read MC state (if available)
        let mc_group = file
            .group("simulation")
            .map_err(|e| CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot open simulation group: {}", e),
            })?;

        let stored_scope = Self::validate_checkpoint_scope(path, &meta_group, &mc_group, strict)?;
        Self::validate_run_context(
            &metadata,
            config,
            &mut context,
            &rank_group,
            &report,
            stored_scope,
        )?;
        let mut mc = Self::restore_model(build, &mc_group, &context)?;
        if !strict && stored_scope == crate::CheckpointScope::ContextOnly {
            mc.on_phase_start(context.phase(), &mut context);
        }

        // Record checkpoint read time
        let checkpoint_time = checkpoint_start.elapsed().as_secs_f64();
        context.measure(timing::CHECKPOINT_READ_TIME, checkpoint_time);

        Ok(Some(Self {
            context,
            mc,
            task_id: TaskId::new(metadata.task_id as usize),
            run_id: RunId::new(metadata.run_id),
            target_sweeps: metadata.target_sweeps,
            sweeps_done: metadata.sweeps_done,
            config: config.clone(),
        }))
    }
}
