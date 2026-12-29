//! Monte Carlo scheduler for orchestrating simulation runs.
//!
//! The [`Scheduler`] coordinates the execution of Monte Carlo simulations,
//! managing thermalization and measurement phases, and collecting results.
//!
//! # Run Configuration
//!
//! [`RunConfig`] specifies simulation parameters:
//! - `thermalization_sweeps`: Number of sweeps before measurement
//! - `measurement_sweeps`: Number of sweeps for data collection
//! - `binsize`: Bin size for accumulating measurements
//! - `base_seed`: Base RNG seed (each task gets a derived seed)
//! - `progress_interval`: How often to report progress
//! - `checkpoint_interval`: Periodic-checkpoint interval, **honoured by the MPI
//!   backend only** (`0` = disabled). The scheduler paths below never write
//!   checkpoints; explicit checkpointing goes through [`crate::Run`].
//!
//! # Example
//!
//! ```rust
//! use carlo_rs::{Scheduler, RayonBackend, RunConfig};
//!
//! let backend = RayonBackend::new(4);
//! let config = RunConfig {
//!     thermalization_sweeps: 1000,
//!     measurement_sweeps: 10000,
//!     binsize: 100,
//!     base_seed: 42,
//!     progress_interval: 1000,
//!     checkpoint_interval: 0,
//! };
//! let scheduler = Scheduler::new(backend, config);
//!
//! // Run a single simulation
//! // let results = scheduler.run_one::<MyModel>(&params);
//!
//! // Run multiple parallel simulations
//! // let results = scheduler.run_parallel::<MyModel>(8, &params);
//! ```

use std::time::Instant;

use crate::{
    AdaptiveRunControl, Backend, CarloError, Context, FromParams, Metadata, Params, Results,
    RngPhase, RngStreamKey, RunDecision, RunPhase,
};

/// Configuration for a Monte Carlo run.
#[derive(Debug, Clone)]
pub struct RunConfig {
    /// Number of thermalization sweeps.
    pub thermalization_sweeps: u64,

    /// Number of measurement sweeps.
    pub measurement_sweeps: u64,

    /// Binsize for measurements.
    pub binsize: usize,

    /// Base RNG seed.
    pub base_seed: u64,

    /// Progress report interval (sweeps).
    pub progress_interval: u64,

    /// Checkpoint interval (sweeps). 0 = disabled.
    ///
    /// **Scope: MPI backend only.** This field is read by the distributed
    /// `MpiRunConfig`/`MpiBackend` driver. `Scheduler::run_one`,
    /// `Scheduler::run_parallel`, `Scheduler::run_controlled*` and the Rayon
    /// backend never write checkpoints, so setting it there has no effect; a
    /// non-zero value on those paths is reported through
    /// `Results::attribute("checkpoint_interval_ignored")` (see
    /// [`Self::wants_periodic_checkpoints`]). Use [`crate::Run`] with
    /// `write_checkpoint` for explicit, backend-independent checkpointing.
    pub checkpoint_interval: u64,
}

impl RunConfig {
    /// Whether the caller asked for periodic checkpoints.
    ///
    /// Used by the scheduler paths to make the "requested but unsupported
    /// here" case observable instead of silent.
    pub fn wants_periodic_checkpoints(&self) -> bool {
        self.checkpoint_interval > 0
    }
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            thermalization_sweeps: 1000,
            measurement_sweeps: 10000,
            binsize: 100,
            base_seed: 0,
            progress_interval: 1000,
            checkpoint_interval: 0, // disabled by default
        }
    }
}

/// Monte Carlo scheduler. Orchestrates simulation runs.
pub struct Scheduler<B: Backend> {
    backend: B,
    config: RunConfig,
}

impl<B: Backend> Scheduler<B> {
    /// Create a new scheduler with given backend and config.
    pub fn new(backend: B, config: RunConfig) -> Self {
        Self { backend, config }
    }

    /// Run a single simulation task.
    ///
    /// # Panics
    ///
    /// Panics on construction or runtime failure. [`Self::try_run_one`] is the same run
    /// with the error returned as [`CarloError`].
    pub fn run_one<MC: FromParams>(&self, params: &Params) -> Results {
        self.try_run_one::<MC>(params)
            .unwrap_or_else(|error| panic!("Failed to create model from params: {error}"))
    }

    /// Run a single simulation task, returning configuration or runtime errors.
    ///
    /// This is the fallible form of [`Self::run_one`]: every configuration
    /// rejection raised by `MC::validate_params` or `MC::from_params` comes
    /// back as [`CarloError::InvalidConfig`] instead of aborting the calling
    /// thread, so a driver can report a bad parameter set and continue with
    /// the next task.
    ///
    /// # Errors
    ///
    /// [`CarloError::InvalidConfig`] when the model rejects `params` or reports a runtime failure.
    pub fn try_run_one<MC: FromParams>(&self, params: &Params) -> Result<Results, CarloError> {
        let start = Instant::now();

        // Initialize RNG and context
        let rng: MC::Rng = RngStreamKey::new(self.config.base_seed)
            .with_phase(RngPhase::Initialization)
            .seeded();
        let mut ctx =
            Context::new_with_binsize(rng, self.config.thermalization_sweeps, self.config.binsize);

        // Create model from params
        let mut mc = MC::from_params(params, &mut ctx.rng)?;

        // Thermalization phase. Zero-warmup runs enter production directly.
        if self.config.thermalization_sweeps > 0 {
            ctx.enter_phase(RunPhase::Thermalization);
            mc.on_phase_start(RunPhase::Thermalization, &mut ctx);
            for _ in 0..self.config.thermalization_sweeps {
                mc.sweep(&mut ctx);
                mc.check_runtime()?;
                ctx.advance_sweep();
            }
            mc.on_phase_end(RunPhase::Thermalization, &mut ctx);
        }

        // Measurement phase. Entering it explicitly freezes adaptive kernels
        // before the first production sweep, including zero-warmup runs.
        ctx.enter_phase(RunPhase::Measurement);
        mc.on_phase_start(RunPhase::Measurement, &mut ctx);
        for sweep in 0..self.config.measurement_sweeps {
            mc.sweep(&mut ctx);
            mc.check_runtime()?;
            mc.measure(&mut ctx);
            mc.check_runtime()?;
            ctx.advance_sweep();

            // Progress reporting (placeholder)
            if self.config.progress_interval > 0 && sweep % self.config.progress_interval == 0 {
                // Could emit tracing event here
            }
        }
        mc.on_phase_end(RunPhase::Measurement, &mut ctx);
        ctx.enter_phase(RunPhase::Finished);
        mc.on_phase_start(RunPhase::Finished, &mut ctx);
        mc.check_runtime()?;

        // Finalize measurements
        let (estimates, arrays) = ctx.finalize_measurements_split();
        let mut results = Results::from_measurements_with_arrays(&estimates, &arrays);

        // Set metadata
        results.set_metadata(Metadata {
            version: env!("CARGO_PKG_VERSION").to_string(),
            timestamp: jiff::Timestamp::now(),
            base_seed: self.config.base_seed,
            thermalization_sweeps: self.config.thermalization_sweeps,
            measurement_sweeps: self.config.measurement_sweeps,
            n_tasks: 1,
            attributes: std::collections::BTreeMap::new(),
        });
        self.stamp_checkpoint_scope(&mut results);

        let _duration = start.elapsed();
        // Could log duration here

        Ok(results)
    }

    /// Record that a periodic-checkpoint request cannot be honoured here.
    ///
    /// `RunConfig::checkpoint_interval` is consumed by the MPI backend only;
    /// the scheduler-driven paths never write checkpoints. Stamping the
    /// request onto the results keeps that silent no-op visible to whoever
    /// reads the output later, instead of leaving a parameter that looked
    /// effective. Nothing is stamped when the field is left at its default
    /// (`0`), so default output is unchanged.
    fn stamp_checkpoint_scope(&self, results: &mut Results) {
        if !self.config.wants_periodic_checkpoints() {
            return;
        }
        tracing::warn!(
            checkpoint_interval = self.config.checkpoint_interval,
            "checkpoint_interval is ignored by the scheduler paths; only the MPI backend \
             (MpiRunConfig) writes periodic checkpoints"
        );
        results.set_attribute(
            "checkpoint_interval_ignored",
            self.config.checkpoint_interval,
        );
    }

    /// Run a single simulation whose phase transition and stopping point are
    /// decided by an algorithm-specific controller.
    ///
    /// The fixed-count [`Self::run_one`] path remains the default. This method
    /// is intended for adaptive workflows whose thermalization length is known
    /// only at runtime.
    pub fn run_controlled<MC, C>(
        &self,
        params: &Params,
        mut control: C,
    ) -> Result<Results, CarloError>
    where
        MC: FromParams,
        C: AdaptiveRunControl<MC>,
    {
        let rng: MC::Rng = RngStreamKey::new(self.config.base_seed)
            .with_phase(RngPhase::Initialization)
            .seeded();
        let mut ctx =
            Context::new_with_binsize(rng, self.config.thermalization_sweeps, self.config.binsize);
        let mut mc = MC::from_params(params, &mut ctx.rng)?;
        let initial_phase = control.initial_phase();
        if !matches!(
            initial_phase,
            RunPhase::Thermalization | RunPhase::Measurement
        ) {
            return Err(CarloError::InvalidConfig {
                field: "run_control.initial_phase".into(),
                reason: "expected Thermalization or Measurement".into(),
            });
        }

        ctx.enter_phase(initial_phase);
        mc.on_phase_start(initial_phase, &mut ctx);
        let mut thermalization_sweeps = 0_u64;
        let mut measurement_sweeps = 0_u64;

        loop {
            mc.sweep(&mut ctx);
            mc.check_runtime()?;
            match ctx.phase() {
                RunPhase::Thermalization => thermalization_sweeps += 1,
                RunPhase::Measurement => {
                    mc.measure(&mut ctx);
                    mc.check_runtime()?;
                    measurement_sweeps += 1;
                }
                RunPhase::Initialization | RunPhase::Finished => {
                    return Err(CarloError::InvalidConfig {
                        field: "run_control.phase".into(),
                        reason: "controller entered a non-runnable phase".into(),
                    });
                }
            }
            ctx.advance_sweep();

            match (ctx.phase(), control.after_sweep(&mc, &ctx)) {
                (RunPhase::Thermalization, RunDecision::ContinueAdaptation)
                | (RunPhase::Measurement, RunDecision::ContinueProduction) => {}
                (RunPhase::Thermalization, RunDecision::BeginProduction) => {
                    mc.on_phase_end(RunPhase::Thermalization, &mut ctx);
                    ctx.enter_phase(RunPhase::Measurement);
                    mc.on_phase_start(RunPhase::Measurement, &mut ctx);
                }
                (_, RunDecision::Stop) => break,
                (RunPhase::Thermalization, RunDecision::ContinueProduction)
                | (RunPhase::Measurement, RunDecision::ContinueAdaptation)
                | (RunPhase::Measurement, RunDecision::BeginProduction) => {
                    return Err(CarloError::InvalidConfig {
                        field: "run_control.decision".into(),
                        reason: "decision does not match the active phase".into(),
                    });
                }
                (RunPhase::Initialization | RunPhase::Finished, _) => unreachable!(),
            }
        }

        let previous = ctx.phase();
        mc.on_phase_end(previous, &mut ctx);
        ctx.enter_phase(RunPhase::Finished);
        mc.on_phase_start(RunPhase::Finished, &mut ctx);
        mc.check_runtime()?;

        let (estimates, arrays) = ctx.finalize_measurements_split();
        let mut results = Results::from_measurements_with_arrays(&estimates, &arrays);
        results.set_metadata(Metadata {
            version: env!("CARGO_PKG_VERSION").to_string(),
            timestamp: jiff::Timestamp::now(),
            base_seed: self.config.base_seed,
            thermalization_sweeps,
            measurement_sweeps,
            n_tasks: 1,
            attributes: std::collections::BTreeMap::new(),
        });
        self.stamp_checkpoint_scope(&mut results);
        Ok(results)
    }

    /// Run an adaptive simulation and return both the finalized model state and
    /// ordinary measurement results.
    ///
    /// Density-of-states estimators and other adaptive algorithms often keep
    /// their primary result in the Monte Carlo state rather than in scalar
    /// measurements. This variant preserves that state after scheduler
    /// finalization, including the terminal lifecycle hook.
    pub fn run_controlled_with_state<MC, C>(
        &self,
        params: &Params,
        mut control: C,
    ) -> Result<(MC, Results), CarloError>
    where
        MC: FromParams,
        C: AdaptiveRunControl<MC>,
    {
        let rng: MC::Rng = RngStreamKey::new(self.config.base_seed)
            .with_phase(RngPhase::Initialization)
            .seeded();
        let mut ctx =
            Context::new_with_binsize(rng, self.config.thermalization_sweeps, self.config.binsize);
        let mut mc = MC::from_params(params, &mut ctx.rng)?;
        let initial_phase = control.initial_phase();
        if !matches!(
            initial_phase,
            RunPhase::Thermalization | RunPhase::Measurement
        ) {
            return Err(CarloError::InvalidConfig {
                field: "run_control.initial_phase".into(),
                reason: "expected Thermalization or Measurement".into(),
            });
        }

        ctx.enter_phase(initial_phase);
        mc.on_phase_start(initial_phase, &mut ctx);
        let mut thermalization_sweeps = 0_u64;
        let mut measurement_sweeps = 0_u64;

        loop {
            mc.sweep(&mut ctx);
            mc.check_runtime()?;
            match ctx.phase() {
                RunPhase::Thermalization => thermalization_sweeps += 1,
                RunPhase::Measurement => {
                    mc.measure(&mut ctx);
                    mc.check_runtime()?;
                    measurement_sweeps += 1;
                }
                RunPhase::Initialization | RunPhase::Finished => {
                    return Err(CarloError::InvalidConfig {
                        field: "run_control.phase".into(),
                        reason: "controller entered a non-runnable phase".into(),
                    });
                }
            }
            ctx.advance_sweep();

            match (ctx.phase(), control.after_sweep(&mc, &ctx)) {
                (RunPhase::Thermalization, RunDecision::ContinueAdaptation)
                | (RunPhase::Measurement, RunDecision::ContinueProduction) => {}
                (RunPhase::Thermalization, RunDecision::BeginProduction) => {
                    mc.on_phase_end(RunPhase::Thermalization, &mut ctx);
                    ctx.enter_phase(RunPhase::Measurement);
                    mc.on_phase_start(RunPhase::Measurement, &mut ctx);
                }
                (_, RunDecision::Stop) => break,
                (RunPhase::Thermalization, RunDecision::ContinueProduction)
                | (RunPhase::Measurement, RunDecision::ContinueAdaptation)
                | (RunPhase::Measurement, RunDecision::BeginProduction) => {
                    return Err(CarloError::InvalidConfig {
                        field: "run_control.decision".into(),
                        reason: "decision does not match the active phase".into(),
                    });
                }
                (RunPhase::Initialization | RunPhase::Finished, _) => unreachable!(),
            }
        }

        let previous = ctx.phase();
        mc.on_phase_end(previous, &mut ctx);
        ctx.enter_phase(RunPhase::Finished);
        mc.on_phase_start(RunPhase::Finished, &mut ctx);
        mc.check_runtime()?;

        let (estimates, arrays) = ctx.finalize_measurements_split();
        let mut results = Results::from_measurements_with_arrays(&estimates, &arrays);
        results.set_metadata(Metadata {
            version: env!("CARGO_PKG_VERSION").to_string(),
            timestamp: jiff::Timestamp::now(),
            base_seed: self.config.base_seed,
            thermalization_sweeps,
            measurement_sweeps,
            n_tasks: 1,
            attributes: std::collections::BTreeMap::new(),
        });
        self.stamp_checkpoint_scope(&mut results);
        Ok((mc, results))
    }

    /// Run multiple parallel simulation tasks.
    ///
    /// # Panics
    ///
    /// Panics when the model rejects `params` or reports a runtime failure. Use [`Self::try_run_parallel`]
    /// for the fallible form.
    pub fn run_parallel<MC: FromParams>(&self, n_tasks: usize, params: &Params) -> Vec<Results> {
        self.try_run_parallel::<MC>(n_tasks, params)
            .unwrap_or_else(|error| panic!("Failed to create model from params: {error}"))
    }

    /// Run multiple parallel simulation tasks, returning configuration or runtime errors.
    ///
    /// Each task checks its own model. The first failure is returned and no partial result
    /// vector is produced.
    ///
    /// # Errors
    ///
    /// [`CarloError::InvalidConfig`] when the model rejects `params` or reports a runtime failure.
    pub fn try_run_parallel<MC: FromParams>(
        &self,
        n_tasks: usize,
        params: &Params,
    ) -> Result<Vec<Results>, CarloError> {
        use std::sync::Mutex;

        let results: Mutex<Vec<Results>> = Mutex::new(Vec::with_capacity(n_tasks));
        let failure: Mutex<Option<CarloError>> = Mutex::new(None);
        let record_failure = |error| {
            failure
                .lock()
                .expect("failure mutex poisoned")
                .get_or_insert(error);
        };
        let config = self.config.clone();

        self.backend
            .spawn_tasks(n_tasks, config.base_seed, |task_id, _backend_rng| {
                let task_seed = RngStreamKey::new(config.base_seed)
                    .with_task(task_id as u64)
                    .with_chain(task_id as u64)
                    .with_phase(RngPhase::Initialization);
                let mut ctx = Context::new_with_binsize(
                    task_seed.seeded::<MC::Rng>(),
                    config.thermalization_sweeps,
                    config.binsize,
                );

                let mut mc = match MC::from_params(params, &mut ctx.rng) {
                    Ok(mc) => mc,
                    Err(error) => {
                        record_failure(error);
                        return;
                    }
                };

                // Thermalization. Zero-warmup tasks enter production directly.
                if config.thermalization_sweeps > 0 {
                    ctx.enter_phase(RunPhase::Thermalization);
                    mc.on_phase_start(RunPhase::Thermalization, &mut ctx);
                    for _ in 0..config.thermalization_sweeps {
                        mc.sweep(&mut ctx);
                        if let Err(error) = mc.check_runtime() {
                            record_failure(error);
                            return;
                        }
                        ctx.advance_sweep();
                    }
                    mc.on_phase_end(RunPhase::Thermalization, &mut ctx);
                }

                // Measurement
                ctx.enter_phase(RunPhase::Measurement);
                mc.on_phase_start(RunPhase::Measurement, &mut ctx);
                for _ in 0..config.measurement_sweeps {
                    mc.sweep(&mut ctx);
                    if let Err(error) = mc.check_runtime() {
                        record_failure(error);
                        return;
                    }
                    mc.measure(&mut ctx);
                    if let Err(error) = mc.check_runtime() {
                        record_failure(error);
                        return;
                    }
                    ctx.advance_sweep();
                }
                mc.on_phase_end(RunPhase::Measurement, &mut ctx);
                ctx.enter_phase(RunPhase::Finished);
                mc.on_phase_start(RunPhase::Finished, &mut ctx);
                if let Err(error) = mc.check_runtime() {
                    record_failure(error);
                    return;
                }

                let (estimates, arrays) = ctx.finalize_measurements_split();
                let mut result = Results::from_measurements_with_arrays(&estimates, &arrays);
                result.set_metadata(Metadata {
                    version: env!("CARGO_PKG_VERSION").to_string(),
                    timestamp: jiff::Timestamp::now(),
                    base_seed: task_seed.seed(),
                    thermalization_sweeps: config.thermalization_sweeps,
                    measurement_sweeps: config.measurement_sweeps,
                    n_tasks,
                    attributes: std::collections::BTreeMap::new(),
                });
                self.stamp_checkpoint_scope(&mut result);

                results.lock().expect("results mutex poisoned").push(result);
            });

        self.backend.barrier();
        if let Some(error) = failure.into_inner().expect("failure mutex poisoned") {
            return Err(error);
        }
        Ok(results.into_inner().expect("results mutex poisoned"))
    }
}
