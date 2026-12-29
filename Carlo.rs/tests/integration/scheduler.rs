use carlo_rs::{
    CarloError, Context, FromParams, MonteCarlo, Params, RayonBackend, RunConfig, Scheduler,
};
use rand_xoshiro::Xoshiro256PlusPlus;

/// A simple counting MC for testing.
struct CountingMC {
    sweep_count: u64,
}

impl MonteCarlo for CountingMC {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sweep_count += 1;
        // Record energy = sweep_count (for testing)
        if ctx.is_thermalized() {
            ctx.measure("SweepCount", self.sweep_count as f64);
        }
    }
}

impl FromParams for CountingMC {
    fn from_params(_params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Ok(Self { sweep_count: 0 })
    }
}

#[test]
fn test_scheduler_single_task() {
    let config = RunConfig {
        thermalization_sweeps: 100,
        measurement_sweeps: 1000,
        binsize: 100,
        base_seed: 42,
        ..Default::default()
    };

    let backend = RayonBackend::default();
    let scheduler = Scheduler::new(backend, config);
    let params = Params::new();

    let results = scheduler.run_one::<CountingMC>(&params);

    // Should have SweepCount observable
    assert!(results.get("SweepCount").is_some());

    // Mean of sweep counts 101..=1100 = (101+1100)/2 = 600.5
    let est = results.get("SweepCount").unwrap();
    assert!(
        (est.mean - 600.5).abs() < 50.0,
        "expected mean ~600.5, got {}",
        est.mean
    );
}

#[test]
fn test_scheduler_parallel_tasks() {
    let config = RunConfig {
        thermalization_sweeps: 10,
        measurement_sweeps: 100,
        binsize: 10,
        base_seed: 12345,
        ..Default::default()
    };

    let backend = RayonBackend::new(2);
    let scheduler = Scheduler::new(backend, config);
    let params = Params::new();

    let results = scheduler.run_parallel::<CountingMC>(4, &params);

    assert_eq!(results.len(), 4);
    for r in &results {
        assert!(r.get("SweepCount").is_some());
    }

    // Mean of sweep counts 11..=110 = (11+110)/2 = 60.5
    let est = results[0].get("SweepCount").unwrap();
    assert!(
        (est.mean - 60.5).abs() < 20.0,
        "expected mean ~60.5, got {}",
        est.mean
    );
}

// ── Fallible entry points (axiomatic-design fix R1) ───────────────────────
//
// `Scheduler::run_one` used to `expect()` the model constructor, so every
// `InvalidConfig` produced by the 60+ `validate_params` implementations was
// converted into a panic on the main path. These tests pin the split:
// `try_run_one`/`try_run_parallel` return the error, `run_one`/`run_parallel`
// are thin panicking wrappers with unchanged behaviour.

/// A model whose configuration is always rejected.
struct RejectingMC;

impl MonteCarlo for RejectingMC {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, _ctx: &mut Context<Self::Rng>) {}
}

impl FromParams for RejectingMC {
    fn from_params(_params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Err(CarloError::InvalidConfig {
            field: "beta".to_string(),
            reason: "must be positive".to_string(),
        })
    }
}

fn tiny_config() -> RunConfig {
    RunConfig {
        thermalization_sweeps: 2,
        measurement_sweeps: 4,
        binsize: 2,
        base_seed: 7,
        ..Default::default()
    }
}

#[test]
fn failed_measurement_never_publishes_the_successful_prefix() {
    use carlo_rs::{AdaptiveRunControl, Run, RunDecision, RunId, RunPhase, TaskId};

    struct Probe(u64);
    impl MonteCarlo for Probe {
        fn on_phase_start(&mut self, phase: RunPhase, _: &mut Context<Self::Rng>) {
            if phase == RunPhase::Finished {
                self.0 = 3;
            }
        }

        type Rng = Xoshiro256PlusPlus;

        fn sweep(&mut self, _: &mut Context<Self::Rng>) {
            assert!(self.0 < 3, "continued after failure");
        }

        fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
            self.0 += 1;
            ctx.measure("probe", ctx.sweep_count() as f64);
        }

        fn check_runtime(&self) -> Result<(), CarloError> {
            if self.0 == 3 {
                return Err(CarloError::InvalidConfig {
                    field: "probe.runtime".into(),
                    reason: "third measurement failed".into(),
                });
            }
            Ok(())
        }
    }
    impl FromParams for Probe {
        fn from_params(_: &Params, _: &mut Self::Rng) -> Result<Self, CarloError> {
            Ok(Self(0))
        }
    }
    struct Control;
    impl AdaptiveRunControl<Probe> for Control {
        fn initial_phase(&self) -> RunPhase {
            RunPhase::Measurement
        }
        fn after_sweep(&mut self, mc: &Probe, _: &Context<Xoshiro256PlusPlus>) -> RunDecision {
            assert!(mc.0 < 3);
            RunDecision::ContinueProduction
        }
    }

    let p = Params::new();
    let cfg = tiny_config();
    let mut run = Run::<Probe, _>::new(&p, TaskId(0), RunId(0), &cfg, 7).unwrap();
    run.try_run(4).unwrap();
    assert_eq!(run.context().finalize_measurements()["probe"].mean, 3.5);
    assert!(run.try_run(2).is_err());
    assert_eq!((run.sweep_count(), run.sweeps_done()), (4, 2));
    assert!(run.context().finalize_measurements().is_empty());
    assert_eq!(run.step(), 0);
    assert!(run.finalize(7).get("probe").is_none());

    let short = Scheduler::new(
        RayonBackend::new(2),
        RunConfig {
            measurement_sweeps: 1,
            ..tiny_config()
        },
    );
    assert!(short.try_run_one::<Probe>(&p).is_err());
    assert!(short.try_run_parallel::<Probe>(2, &p).is_err());
    let scheduler = Scheduler::new(RayonBackend::new(2), cfg);
    assert!(scheduler.try_run_one::<Probe>(&p).is_err());
    assert!(scheduler.try_run_parallel::<Probe>(4, &p).is_err());
    assert!(scheduler.run_controlled::<Probe, _>(&p, Control).is_err());
    assert!(scheduler
        .run_controlled_with_state::<Probe, _>(&p, Control)
        .is_err());
}

#[test]
fn try_run_one_returns_invalid_config() {
    let scheduler = Scheduler::new(RayonBackend::new(1), tiny_config());
    let error = scheduler
        .try_run_one::<RejectingMC>(&Params::new())
        .expect_err("a rejecting model must surface its configuration error");

    match error {
        CarloError::InvalidConfig { field, reason } => {
            assert_eq!(field, "beta");
            assert!(reason.contains("positive"), "reason was {reason:?}");
        }
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
}

#[test]
fn try_run_parallel_returns_invalid_config() {
    let scheduler = Scheduler::new(RayonBackend::new(2), tiny_config());
    let error = scheduler
        .try_run_parallel::<RejectingMC>(4, &Params::new())
        .expect_err("a rejecting model must surface its configuration error");

    assert!(matches!(error, CarloError::InvalidConfig { .. }));
}

#[test]
#[should_panic(expected = "Failed to create model from params")]
fn run_one_still_panics_for_infallible_callers() {
    let scheduler = Scheduler::new(RayonBackend::new(1), tiny_config());
    let _ = scheduler.run_one::<RejectingMC>(&Params::new());
}

#[test]
fn try_run_one_matches_run_one_on_valid_params() {
    let scheduler = Scheduler::new(RayonBackend::new(1), tiny_config());
    let params = Params::new();

    let direct = scheduler.run_one::<CountingMC>(&params);
    let fallible = scheduler
        .try_run_one::<CountingMC>(&params)
        .expect("valid params must not fail");

    assert_eq!(
        direct.estimates().keys().collect::<Vec<_>>(),
        fallible.estimates().keys().collect::<Vec<_>>()
    );
    assert_eq!(
        direct.get("SweepCount").unwrap().mean,
        fallible.get("SweepCount").unwrap().mean
    );
}

// ── checkpoint_interval scope (axiomatic-design fix R3) ───────────────────
//
// The field is consumed by the MPI backend only. A caller who sets it on a
// Rayon run must be told it did nothing, rather than believing the run was
// checkpointed.

#[test]
fn run_config_documents_wants_periodic_checkpoints() {
    assert!(!RunConfig::default().wants_periodic_checkpoints());

    let config = RunConfig {
        checkpoint_interval: 25,
        ..Default::default()
    };
    assert!(config.wants_periodic_checkpoints());
}

#[test]
fn ignoring_checkpoint_interval_is_stamped_on_results() {
    let config = RunConfig {
        checkpoint_interval: 25,
        ..tiny_config()
    };
    let scheduler = Scheduler::new(RayonBackend::new(1), config);
    let results = scheduler.run_one::<CountingMC>(&Params::new());

    let stamped = results
        .attribute("checkpoint_interval_ignored")
        .expect("a scheduler run with checkpoint_interval set must record that it ignored it");
    assert_eq!(stamped, &serde_json::json!(25));
}

#[test]
fn default_run_config_stamps_nothing() {
    // Bit-identical default output: the attribute must be absent unless the
    // caller actually asked for periodic checkpoints.
    let scheduler = Scheduler::new(RayonBackend::new(1), tiny_config());
    let results = scheduler.run_one::<CountingMC>(&Params::new());
    assert!(results.attribute("checkpoint_interval_ignored").is_none());
}
