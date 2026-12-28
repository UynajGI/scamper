//! Runtime context for Monte Carlo simulations.
//!
//! [`Context`] holds the state during simulation execution:
//! - Random number generator
//! - Measurement accumulator
//! - Sweep counter and thermalization tracking
//!
//! # Usage
//!
//! The context is passed to [`MonteCarlo::sweep()`] and [`MonteCarlo::measure()`]
//! methods, providing access to RNG and measurement recording.
//!
//! # Checkpointing
//!
//! With the `hdf5` feature, context can be saved/loaded from HDF5 files
//! for simulation restart capability.

use rand_core::Rng;
use rand_core::SeedableRng;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::HashMap;

use crate::{ComplexEstimate, Estimate, Measurements, RunPhase, SimulationClock};

/// Checkpoint state for serialization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextCheckpoint {
    /// Sweeps completed at checkpoint time.
    pub sweep_count: u64,
    /// Configured thermalization sweep count.
    pub thermalization_sweeps: u64,
    /// Whether the warmup boundary has been crossed.
    pub thermalized: bool,
    /// Explicit lifecycle phase (defaults to `Initialization` for legacy checkpoints).
    #[serde(default)]
    pub phase: RunPhase,
    /// Algorithm-reported attempted elementary transitions.
    #[serde(default)]
    pub attempted_updates: u64,
    /// Algorithm-reported accepted or executed transitions.
    #[serde(default)]
    pub accepted_moves: u64,
    /// Physical/event time advanced by kinetic Monte Carlo kernels.
    #[serde(default)]
    pub event_time: f64,
}

/// Runtime context for Monte Carlo simulation.
pub struct Context<R: Rng + SeedableRng> {
    /// Random number generator (public access).
    pub rng: R,

    /// Measurement collector.
    measurements: Measurements,

    /// Optional namespace prepended to observable names. This is transient
    /// scheduler state used by algorithms such as parallel tempering.
    measurement_namespace: Option<String>,

    /// Current sweep count.
    sweep_count: u64,

    /// Thermalization sweeps threshold.
    thermalization_sweeps: u64,

    /// Whether the warmup boundary has been crossed.
    thermalized: bool,

    /// Explicit scheduler-owned lifecycle phase.
    phase: RunPhase,

    /// Algorithm-reported attempted elementary transitions.
    attempted_updates: u64,

    /// Algorithm-reported accepted or executed transitions.
    accepted_moves: u64,

    /// Physical/event time advanced by kinetic Monte Carlo kernels.
    event_time: f64,
}

impl<R: Rng + SeedableRng> Context<R> {
    /// Create new context.
    pub fn new(rng: R, thermalization_sweeps: u64) -> Self {
        Self {
            rng,
            measurements: Measurements::new(100), // default binsize
            measurement_namespace: None,
            sweep_count: 0,
            thermalization_sweeps,
            thermalized: false,
            phase: RunPhase::Initialization,
            attempted_updates: 0,
            accepted_moves: 0,
            event_time: 0.0,
        }
    }

    /// Create new context with custom binsize.
    pub fn new_with_binsize(rng: R, thermalization_sweeps: u64, binsize: usize) -> Self {
        Self {
            rng,
            measurements: Measurements::new(binsize),
            measurement_namespace: None,
            sweep_count: 0,
            thermalization_sweeps,
            thermalized: false,
            phase: RunPhase::Initialization,
            attempted_updates: 0,
            accepted_moves: 0,
            event_time: 0.0,
        }
    }

    /// Finalize measurements and return estimates.
    ///
    /// Array observables collapse to element-averaged scalars; prefer
    /// [`Context::finalize_measurements_split`] when per-element structure
    /// must survive.
    pub fn finalize_measurements(&self) -> HashMap<String, Estimate> {
        self.measurements.finalize()
    }

    /// Finalize measurements, separating scalar and array observables.
    ///
    /// Scalar semantics match [`Context::finalize_measurements`]; array
    /// observables are returned as element-preserving
    /// [`ArrayEstimate`](crate::ArrayEstimate) values with independent
    /// per-element statistics.
    pub fn finalize_measurements_split(
        &self,
    ) -> (
        HashMap<String, Estimate>,
        HashMap<String, crate::ArrayEstimate>,
    ) {
        self.measurements.finalize_split()
    }

    /// Finalize complex measurements and return estimates.
    pub fn finalize_complex_measurements(&self) -> HashMap<String, ComplexEstimate> {
        self.measurements.finalize_complex()
    }

    fn qualified_measurement_name<'a>(&self, name: &'a str) -> Cow<'a, str> {
        match &self.measurement_namespace {
            Some(namespace) if !namespace.is_empty() => Cow::Owned(format!("{namespace}/{name}")),
            _ => Cow::Borrowed(name),
        }
    }

    /// Set a transient namespace for subsequently recorded observables.
    ///
    /// Schedulers should clear the namespace after the scoped operation. It is
    /// deliberately not persisted in checkpoints.
    pub fn set_measurement_namespace(&mut self, namespace: Option<String>) {
        self.measurement_namespace = namespace;
    }

    /// Return the current transient measurement namespace.
    pub fn measurement_namespace(&self) -> Option<&str> {
        self.measurement_namespace.as_deref()
    }

    /// Record an observable sample (scalar).
    pub fn measure(&mut self, name: &str, value: f64) {
        let name = self.qualified_measurement_name(name);
        self.measurements.add_sample(name.as_ref(), value);
    }

    /// Record an array observable sample.
    ///
    /// # Panics
    /// Panics on an inconsistent array length. Use [`Self::try_measure_array`] to handle the error.
    pub fn measure_array(&mut self, name: &str, values: &[f64]) {
        self.try_measure_array(name, values)
            .expect("inconsistent observable shape");
    }

    /// Record an array observable sample.
    ///
    /// The shape is determined by the first call for each observable name.
    /// A later sample whose length disagrees returns
    /// [`CarloError::ShapeMismatch`](crate::CarloError::ShapeMismatch)
    /// naming the observable instead of silently truncating.
    pub fn try_measure_array(
        &mut self,
        name: &str,
        values: &[f64],
    ) -> Result<(), crate::CarloError> {
        let name = self.qualified_measurement_name(name);
        self.measurements
            .try_add_sample_array(name.as_ref(), values)
    }

    /// Record a complex observable sample.
    /// Real and imaginary parts are accumulated separately.
    pub fn measure_complex(&mut self, name: &str, re: f64, im: f64) {
        let name = self.qualified_measurement_name(name);
        self.measurements.add_sample_complex(name.as_ref(), re, im);
    }

    /// Register a scalar observable with custom binsize.
    pub fn register_observable(&mut self, name: &str, binsize: usize) {
        let name = self.qualified_measurement_name(name);
        self.measurements.register(name.as_ref(), binsize);
    }

    /// Register an array observable with custom binsize and shape.
    pub fn register_observable_with_shape(&mut self, name: &str, binsize: usize, shape: &[usize]) {
        let name = self.qualified_measurement_name(name);
        self.measurements
            .register_array(name.as_ref(), binsize, shape);
    }

    /// Check if thermalized.
    pub fn is_thermalized(&self) -> bool {
        match self.phase {
            RunPhase::Thermalization => false,
            RunPhase::Measurement | RunPhase::Finished => true,
            RunPhase::Initialization => self.thermalized,
        }
    }

    /// Current explicit run phase.
    #[inline]
    pub const fn phase(&self) -> RunPhase {
        self.phase
    }

    /// Enter a scheduler phase.
    ///
    /// This is public so custom schedulers and [`crate::Run`] can preserve the
    /// same lifecycle semantics as [`crate::Scheduler`].
    pub fn enter_phase(&mut self, phase: RunPhase) {
        self.phase = phase;
        if matches!(phase, RunPhase::Measurement | RunPhase::Finished) {
            self.thermalized = true;
        }
    }

    /// Get sweep count.
    pub fn sweep_count(&self) -> u64 {
        self.sweep_count
    }

    /// Advance sweep counter.
    pub fn advance_sweep(&mut self) {
        self.sweep_count += 1;
        if self.sweep_count >= self.thermalization_sweeps {
            self.thermalized = true;
        }
    }

    pub(crate) fn discard_failed_measurements(&mut self, binsize: usize) {
        self.measurements = Measurements::new(binsize);
    }

    // Run exposes the current one-based sweep to legacy measurement hooks.
    // Measurement phase is already thermalized before this provisional advance.
    pub(crate) fn cancel_measurement_sweep(&mut self) {
        self.sweep_count -= 1;
    }

    /// Add attempted elementary transitions to the explicit attempt clock.
    #[inline]
    pub fn record_attempts(&mut self, count: u64) {
        self.attempted_updates = self.attempted_updates.saturating_add(count);
    }

    /// Add accepted/executed transitions to the explicit accepted-move clock.
    #[inline]
    pub fn record_accepted_moves(&mut self, count: u64) {
        self.accepted_moves = self.accepted_moves.saturating_add(count);
    }

    /// Advance physical/event time.  The increment must be finite and non-negative.
    #[inline]
    pub fn advance_event_time(&mut self, delta: f64) {
        assert!(
            delta.is_finite() && delta >= 0.0,
            "event-time increment must be finite and non-negative"
        );
        self.event_time += delta;
        assert!(self.event_time.is_finite(), "event-time clock overflowed");
    }

    /// Total number of attempted elementary transitions.
    #[inline]
    pub const fn attempted_updates(&self) -> u64 {
        self.attempted_updates
    }

    /// Total number of accepted or executed transitions.
    #[inline]
    pub const fn accepted_moves(&self) -> u64 {
        self.accepted_moves
    }

    /// Accumulated physical/event time.
    #[inline]
    pub const fn event_time(&self) -> f64 {
        self.event_time
    }

    /// Return all clock readings without conflating their units.
    pub fn simulation_clocks(&self) -> [SimulationClock; 4] {
        [
            SimulationClock::Sweeps(self.sweep_count),
            SimulationClock::Attempts(self.attempted_updates),
            SimulationClock::AcceptedMoves(self.accepted_moves),
            SimulationClock::EventTime(self.event_time),
        ]
    }

    /// Snapshot the current context state for serialization.
    pub fn checkpoint_state(&self) -> ContextCheckpoint {
        ContextCheckpoint {
            sweep_count: self.sweep_count,
            thermalization_sweeps: self.thermalization_sweeps,
            thermalized: self.thermalized,
            phase: self.phase,
            attempted_updates: self.attempted_updates,
            accepted_moves: self.accepted_moves,
            event_time: self.event_time,
        }
    }

    /// Reconstruct a context from checkpoint state, inferring the lifecycle
    /// phase from counters when the checkpoint predates explicit phases.
    pub fn restore_from_checkpoint(checkpoint: ContextCheckpoint, rng: R, binsize: usize) -> Self {
        // Old serialized checkpoints do not contain `phase` and deserialize it
        // as `Initialization`. Infer the active phase from their counters while
        // preserving a genuine pre-run initialization checkpoint.
        let phase = if checkpoint.phase == RunPhase::Initialization {
            if checkpoint.thermalized || checkpoint.sweep_count >= checkpoint.thermalization_sweeps
            {
                RunPhase::Measurement
            } else if checkpoint.sweep_count > 0 {
                RunPhase::Thermalization
            } else {
                RunPhase::Initialization
            }
        } else {
            checkpoint.phase
        };
        Self {
            rng,
            measurements: Measurements::new(binsize),
            measurement_namespace: None,
            sweep_count: checkpoint.sweep_count,
            thermalization_sweeps: checkpoint.thermalization_sweeps,
            thermalized: checkpoint.thermalized
                || matches!(phase, RunPhase::Measurement | RunPhase::Finished),
            phase,
            attempted_updates: checkpoint.attempted_updates,
            accepted_moves: checkpoint.accepted_moves,
            event_time: checkpoint.event_time,
        }
    }

    /// Get thermalization sweeps setting.
    pub fn thermalization_sweeps(&self) -> u64 {
        self.thermalization_sweeps
    }
}

#[cfg(feature = "hdf5")]
use hdf5::Group;

#[cfg(feature = "hdf5")]
use crate::RngCheckpointHdf5;

/// Report of non-fatal fallbacks applied while loading an HDF5 checkpoint.
///
/// Produced by [`Context::read_checkpoint_hdf5_with_report`] so callers can
/// detect checkpoints written by older library versions and react instead of
/// silently restarting the affected clocks from zero.
#[cfg(feature = "hdf5")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointLoadReport {
    /// Dataset names that were missing and therefore defaulted to zero.
    pub legacy_defaults: Vec<String>,
}

#[cfg(feature = "hdf5")]
impl CheckpointLoadReport {
    /// Whether any dataset was missing and defaulted to zero.
    pub fn defaulted_any(&self) -> bool {
        !self.legacy_defaults.is_empty()
    }
}

#[cfg(feature = "hdf5")]
impl<R: Rng + SeedableRng + RngCheckpointHdf5> Context<R> {
    /// Write context state to HDF5 group (includes RNG state).
    pub fn write_checkpoint_hdf5(&self, group: &mut Group) -> Result<(), crate::CarloError> {
        // Write sweep state (stored as NE bytes)
        let sweep_bytes = self.sweep_count.to_ne_bytes();
        group
            .new_dataset_builder()
            .with_data(&sweep_bytes)
            .create("sweep_count")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot write sweep_count: {}", e),
            })?;
        let therm_bytes = self.thermalization_sweeps.to_ne_bytes();
        group
            .new_dataset_builder()
            .with_data(&therm_bytes)
            .create("thermalization_sweeps")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot write thermalization_sweeps: {}", e),
            })?;

        // Write RNG state
        let mut rng_group =
            group
                .create_group("rng")
                .map_err(|e| crate::CarloError::InvalidConfig {
                    field: "checkpoint".into(),
                    reason: format!("Cannot create rng group: {}", e),
                })?;
        self.rng.write_checkpoint(&mut rng_group)?;

        // Write measurements
        let mut meas_group =
            group
                .create_group("measurements")
                .map_err(|e| crate::CarloError::InvalidConfig {
                    field: "checkpoint".into(),
                    reason: format!("Cannot create measurements group: {}", e),
                })?;
        self.measurements.write_checkpoint_hdf5(&mut meas_group)?;

        // Write algorithm clocks
        let attempt_bytes = self.attempted_updates.to_ne_bytes();
        group
            .new_dataset_builder()
            .with_data(&attempt_bytes)
            .create("attempted_updates")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot write attempted_updates: {}", e),
            })?;
        let accepted_bytes = self.accepted_moves.to_ne_bytes();
        group
            .new_dataset_builder()
            .with_data(&accepted_bytes)
            .create("accepted_moves")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot write accepted_moves: {}", e),
            })?;
        let event_bytes = self.event_time.to_ne_bytes();
        group
            .new_dataset_builder()
            .with_data(&event_bytes)
            .create("event_time")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot write event_time: {}", e),
            })?;

        Ok(())
    }

    /// Read context from HDF5 group (includes RNG state).
    ///
    /// Delegates to [`Self::read_checkpoint_hdf5_with_report`] and emits a
    /// warning on stderr when the checkpoint is a legacy one (algorithm-clock
    /// datasets missing and defaulted to zero).
    pub fn read_checkpoint_hdf5_full(
        group: &Group,
        binsize: usize,
    ) -> Result<Self, crate::CarloError> {
        let (context, report) = Self::read_checkpoint_hdf5_with_report(group, binsize)?;
        if report.defaulted_any() {
            eprintln!(
                "carlo-rs: legacy HDF5 checkpoint — defaulting to 0: {}",
                report.legacy_defaults.join(", ")
            );
        }
        Ok(context)
    }

    /// Read context from HDF5 group, reporting legacy-format fallbacks.
    ///
    /// Returns the context together with a [`CheckpointLoadReport`] listing
    /// every algorithm-clock dataset that was missing and defaulted to zero
    /// (checkpoints written before these clocks existed). Everything else
    /// matches [`Self::read_checkpoint_hdf5_full`].
    pub fn read_checkpoint_hdf5_with_report(
        group: &Group,
        _binsize: usize,
    ) -> Result<(Self, CheckpointLoadReport), crate::CarloError> {
        let sweep_bytes: Vec<u8> = group
            .dataset("sweep_count")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot read sweep_count: {}", e),
            })?
            .read_1d::<u8>()
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot parse sweep_count: {}", e),
            })?
            .to_vec();
        let mut arr = [0u8; 8];
        let len = sweep_bytes.len().min(8);
        arr[..len].copy_from_slice(&sweep_bytes[..len]);
        let sweep_count = u64::from_ne_bytes(arr);

        let therm_bytes: Vec<u8> = group
            .dataset("thermalization_sweeps")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot read thermalization_sweeps: {}", e),
            })?
            .read_1d::<u8>()
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot parse thermalization_sweeps: {}", e),
            })?
            .to_vec();
        let mut arr = [0u8; 8];
        let len = therm_bytes.len().min(8);
        arr[..len].copy_from_slice(&therm_bytes[..len]);
        let thermalization_sweeps = u64::from_ne_bytes(arr);

        // Read RNG
        let rng_group = group
            .group("rng")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot open rng group: {}", e),
            })?;
        let rng = R::read_checkpoint(&rng_group)?;

        // Read measurements
        let meas_group =
            group
                .group("measurements")
                .map_err(|e| crate::CarloError::InvalidConfig {
                    field: "checkpoint".into(),
                    reason: format!("Cannot open measurements group: {}", e),
                })?;
        let measurements = crate::Measurements::read_checkpoint_hdf5(&meas_group)?;

        // Read algorithm clocks. Missing datasets mean the checkpoint predates
        // them: default to zero but record each fallback in the report so
        // callers are not left unaware.
        let mut legacy_defaults = Vec::new();
        let attempted_updates = read_u64_dataset(group, "attempted_updates").unwrap_or_else(|_| {
            legacy_defaults.push("attempted_updates".to_string());
            0
        });
        let accepted_moves = read_u64_dataset(group, "accepted_moves").unwrap_or_else(|_| {
            legacy_defaults.push("accepted_moves".to_string());
            0
        });
        let event_time = read_f64_dataset(group, "event_time").unwrap_or_else(|_| {
            legacy_defaults.push("event_time".to_string());
            0.0
        });

        Ok((
            Self {
                rng,
                measurements,
                measurement_namespace: None,
                sweep_count,
                thermalization_sweeps,
                thermalized: sweep_count >= thermalization_sweeps,
                phase: if sweep_count >= thermalization_sweeps {
                    RunPhase::Measurement
                } else {
                    RunPhase::Thermalization
                },
                attempted_updates,
                accepted_moves,
                event_time,
            },
            CheckpointLoadReport { legacy_defaults },
        ))
    }
}

/// Read a u64 stored as NE bytes from an HDF5 dataset.
#[cfg(feature = "hdf5")]
fn read_u64_dataset(group: &Group, name: &str) -> Result<u64, crate::CarloError> {
    let bytes: Vec<u8> = group
        .dataset(name)
        .map_err(|e| crate::CarloError::InvalidConfig {
            field: "checkpoint".into(),
            reason: format!("Cannot read {name}: {e}"),
        })?
        .read_1d::<u8>()
        .map_err(|e| crate::CarloError::InvalidConfig {
            field: "checkpoint".into(),
            reason: format!("Cannot parse {name}: {e}"),
        })?
        .to_vec();
    let mut arr = [0u8; 8];
    let len = bytes.len().min(8);
    arr[..len].copy_from_slice(&bytes[..len]);
    Ok(u64::from_ne_bytes(arr))
}

/// Read an f64 stored as NE bytes from an HDF5 dataset.
#[cfg(feature = "hdf5")]
fn read_f64_dataset(group: &Group, name: &str) -> Result<f64, crate::CarloError> {
    let bytes: Vec<u8> = group
        .dataset(name)
        .map_err(|e| crate::CarloError::InvalidConfig {
            field: "checkpoint".into(),
            reason: format!("Cannot read {name}: {e}"),
        })?
        .read_1d::<u8>()
        .map_err(|e| crate::CarloError::InvalidConfig {
            field: "checkpoint".into(),
            reason: format!("Cannot parse {name}: {e}"),
        })?
        .to_vec();
    let mut arr = [0u8; 8];
    let len = bytes.len().min(8);
    arr[..len].copy_from_slice(&bytes[..len]);
    Ok(f64::from_ne_bytes(arr))
}
