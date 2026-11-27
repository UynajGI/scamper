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
/// The blanket [`MonteCarloCheckpoint`] implementation saves nothing, so a
/// checkpoint file silently contains only the run [`Context`] (RNG stream,
/// sweep counters, measurements). That is enough for algorithms whose whole
/// state is a function of `params` and the RNG stream, and it is *not* enough
/// for adaptive kernels, cluster/determinant stores or anything else that
/// carries state across sweeps. Declaring the scope makes the difference
/// observable instead of a silent no-op.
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
    /// Implementors override [`MonteCarloCheckpoint::write_checkpoint`] and
    /// [`MonteCarloCheckpoint::read_checkpoint`]; resuming restores the
    /// accumulated state as well as the context.
    ModelState,
}

#[cfg(feature = "hdf5")]
impl CheckpointScope {
    /// Scope actually present in a written `simulation` group.
    ///
    /// Measured, not declared: the blanket `MonteCarloCheckpoint` impl saves
    /// nothing, so an empty group is [`Self::ContextOnly`] no matter what the
    /// model type claims. Any dataset in the group means model state landed,
    /// which is [`Self::ModelState`].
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
    fn write_checkpoint(&self, _group: &mut hdf5::Group) -> Result<(), CarloError> {
        // Default: no state to save
        Ok(())
    }

    /// Read simulation state from HDF5 group.
    fn read_checkpoint(&mut self, _group: &hdf5::Group) -> Result<(), CarloError> {
        // Default: no state to load
        Ok(())
    }
}

#[cfg(feature = "hdf5")]
impl<MC: MonteCarlo> MonteCarloCheckpoint for MC {}
