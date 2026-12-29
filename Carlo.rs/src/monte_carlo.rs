//! Core trait for Monte Carlo algorithms.
//!
//! The [`MonteCarlo`] trait is the central abstraction for implementing
//! Monte Carlo simulations in this framework. Users implement the `sweep()`
//! method to update configurations and optionally `measure()` for observables.
//!
//! # Required Methods
//!
//! - [`MonteCarlo::sweep()`]: Execute one Monte Carlo sweep (update configuration)
//! - [`MonteCarlo::Rng`]: Specify the RNG type (must implement `Rng + SeedableRng + Send`)
//!
//! # Optional Methods
//!
//! - [`MonteCarlo::measure()`]: Measure observables (called after thermalization)
//! - [`MonteCarlo::name()`]: Return algorithm name (for logging/metadata)
//! - [`MonteCarloCheckpoint`]: Save/load state to HDF5 (requires `hdf5` feature)

use rand_core::Rng;
use rand_core::SeedableRng;

#[cfg(feature = "mpi")]
use mpi::topology::SimpleCommunicator;

use crate::CarloError;
use crate::Context;
use crate::Params;
use crate::RunPhase;

/// Core trait for Monte Carlo algorithms.
/// Users implement `sweep()` and optionally override other methods.
pub trait MonteCarlo: Sized {
    /// Execute one sweep (update configuration).
    /// Users may call `ctx.measure()` inside sweep.
    fn sweep(&mut self, ctx: &mut Context<Self::Rng>);

    /// Report a terminal sweep or measurement error until a valid restore.
    /// The host checks this before committing progress or publishing results.
    /// Existing infallible models need no override.
    fn check_runtime(&self) -> Result<(), CarloError> {
        Ok(())
    }

    /// RNG type used by this model.
    type Rng: Rng + SeedableRng + Send;

    /// Optional: measure observables (default: empty).
    fn measure(&mut self, _ctx: &mut Context<Self::Rng>) {}

    /// Lifecycle hook called after the context enters a new run phase.
    ///
    /// Adaptive algorithms can use this to reset warmup statistics or freeze
    /// transition-kernel parameters at the start of production.
    fn on_phase_start(&mut self, _phase: RunPhase, _ctx: &mut Context<Self::Rng>) {}

    /// Lifecycle hook called immediately before leaving a run phase.
    fn on_phase_end(&mut self, _phase: RunPhase, _ctx: &mut Context<Self::Rng>) {}

    /// Optional: sweep with MPI communicator for multi-rank coordination.
    /// Default: delegate to [`sweep`](MonteCarlo::sweep).
    #[cfg(feature = "mpi")]
    fn sweep_with_comm(&mut self, ctx: &mut Context<Self::Rng>, _comm: &SimpleCommunicator) {
        self.sweep(ctx);
    }

    /// Optional: measure with MPI communicator for multi-rank coordination.
    /// Default: delegate to [`measure`](MonteCarlo::measure).
    #[cfg(feature = "mpi")]
    fn measure_with_comm(&mut self, ctx: &mut Context<Self::Rng>, _comm: &SimpleCommunicator) {
        self.measure(ctx);
    }

    /// Optional: save state to HDF5 (default: empty).
    #[cfg(feature = "hdf5")]
    fn save(&self, _out: &mut hdf5::Group) {}

    /// Optional: load state from HDF5 (default: empty).
    #[cfg(feature = "hdf5")]
    fn load(&mut self, _in: &hdf5::Group) {}

    /// Stable solver and format identifier, for example "ising/v1".
    /// Opting in requires both state hooks. Include physical configuration in
    /// the payload and reject incompatible inputs before installing state.
    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str>
    where
        Self: Sized,
    {
        None
    }

    /// Validate a schema and its payload discriminator before dispatching a
    /// versioned reader. By default only the current schema is accepted.
    #[cfg(feature = "hdf5")]
    fn accepts_checkpoint(schema: &[u8], _payload: &[u8]) -> bool
    where
        Self: Sized,
    {
        Self::checkpoint_schema().is_some_and(|s| s.as_bytes() == schema)
    }

    /// Optional integrity tag binding the current model format to a Run's
    /// context. Older schemas accepted for migration need no such tag.
    #[cfg(feature = "hdf5")]
    fn checkpoint_context_tag(
        &self,
        _context: &Context<Self::Rng>,
    ) -> Result<Option<u64>, CarloError> {
        Ok(None)
    }

    /// Opt in only when rebuilding from parameters loses no evolving state.
    #[cfg(feature = "hdf5")]
    fn context_only_resume_safe() -> bool
    where
        Self: Sized,
    {
        false
    }

    /// Serialize all mutable algorithm state, excluding the Carlo context.
    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        Err(CarloError::CheckpointCorrupted {
            detail: "missing model checkpoint writer".into(),
        })
    }

    /// Restore a validated snapshot without replaying phase hooks.
    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, _bytes: &[u8]) -> Result<(), CarloError> {
        Err(CarloError::CheckpointCorrupted {
            detail: "missing model checkpoint reader".into(),
        })
    }

    /// Optional: algorithm name (default: "UnnamedMC").
    fn name(&self) -> &'static str {
        "UnnamedMC"
    }
}

/// Trait for constructing models from parameters.
pub trait FromParams: MonteCarlo {
    /// Construct model from params.
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError>;

    /// Optional: validate parameters before construction.
    fn validate_params(_params: &Params) -> Result<(), CarloError> {
        Ok(())
    }
}

/// Extension trait for MonteCarlo with optional lifecycle methods.
pub trait MonteCarloExt: MonteCarlo {
    /// Initialize the simulation. Called once at start.
    fn init(&mut self, _ctx: &mut Context<Self::Rng>, _params: &Params) {}

    /// Register derived observables for post-processing.
    fn register_evaluables(
        _mc_type: std::marker::PhantomData<Self>,
        _evaluator: &mut crate::evaluable::Evaluator,
        _params: &Params,
    ) {
    }
}

// Blanket implementation for all MonteCarlo
impl<MC: MonteCarlo> MonteCarloExt for MC {}

/// How much of a simulation a checkpoint actually carries.
///
/// Models default to context-only snapshots. Stateful solvers opt in via
/// their versioned MonteCarlo hooks.
#[cfg(feature = "hdf5")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CheckpointScope {
    /// Only the run context (RNG, counters, measurements) is checkpointed.
    ///
    /// Resuming re-creates the model from `params`, so any state the model had
    /// accumulated is lost.
    #[default]
    ContextOnly,

    /// The model also writes and restores its own state.
    ///
    /// Includes a model-specific schema and a nonempty payload.
    ModelState,
}

#[cfg(feature = "hdf5")]
impl CheckpointScope {
    /// Scope actually present in a written `simulation` group.
    ///
    /// This classification alone does not validate the payload.
    pub fn of_group(group: &hdf5::Group) -> Self {
        match group.member_names() {
            Ok(names) if names.is_empty() => Self::ContextOnly,
            Ok(_) => Self::ModelState,
            // An unreadable group cannot be shown to hold state.
            Err(_) => Self::ContextOnly,
        }
    }

    /// Stable identifier written into checkpoint files.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ContextOnly => "context_only",
            Self::ModelState => "model_state",
        }
    }
}

/// The identifier in a checkpoint file is not a known [`CheckpointScope`].
#[cfg(feature = "hdf5")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("unknown checkpoint scope identifier; expected `context_only` or `model_state`")]
pub struct UnknownCheckpointScope;

#[cfg(feature = "hdf5")]
impl std::str::FromStr for CheckpointScope {
    type Err = UnknownCheckpointScope;

    /// Parse the identifier written by [`CheckpointScope::as_str`].
    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw {
            "context_only" => Ok(Self::ContextOnly),
            "model_state" => Ok(Self::ModelState),
            _ => Err(UnknownCheckpointScope),
        }
    }
}

/// Checkpoint support for MonteCarlo implementations.
#[cfg(feature = "hdf5")]
pub trait MonteCarloCheckpoint: MonteCarlo {
    /// Write simulation state to HDF5 group.
    fn write_checkpoint(&self, group: &mut hdf5::Group) -> Result<(), CarloError>
    where
        Self: Sized,
    {
        if let Some(schema) = Self::checkpoint_schema() {
            let bytes = self.checkpoint_bytes()?;
            if schema.is_empty() || bytes.is_empty() {
                return Err(CarloError::CheckpointCorrupted {
                    detail: "empty model schema or state".into(),
                });
            }
            group
                .new_dataset_builder()
                .with_data(schema.as_bytes())
                .create("schema")?;
            group
                .new_dataset_builder()
                .with_data(&bytes)
                .create("state")?;
        }
        Ok(())
    }

    /// Read simulation state from HDF5 group.
    fn read_checkpoint(&mut self, group: &hdf5::Group) -> Result<(), CarloError>
    where
        Self: Sized,
    {
        if let Some(schema) = Self::checkpoint_schema() {
            let saved = group.dataset("schema")?.read_1d::<u8>()?;
            let bytes = group.dataset("state")?.read_1d::<u8>()?;
            if schema.is_empty()
                || bytes.is_empty()
                || !Self::accepts_checkpoint(
                    saved.as_slice().unwrap_or_default(),
                    bytes.as_slice().unwrap_or_default(),
                )
            {
                return Err(CarloError::CheckpointCorrupted {
                    detail: format!("expected nonempty model state for {schema}"),
                });
            }
            self.restore_checkpoint_bytes(&bytes.to_vec())?;
        }
        Ok(())
    }
}

#[cfg(feature = "hdf5")]
impl<MC: MonteCarlo> MonteCarloCheckpoint for MC {}
