//! User-facing tests for the lattice observable plan: subset selection,
//! disabling measurement, custom observables, and plan validation.

use carlo_rs::{
    CarloError, Context, FromParams, MonteCarlo, Params, RayonBackend, Results, RunConfig,
    RunPhase, Scheduler,
};
use qmc_rs::algorithm::UpdateSchedule;
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::{
    BuiltinObservable, LatticeMeasureView, LatticeObservable, LatticeObservablePlan, LatticeQmc,
    LatticeQmcError, SpinLatticeModel,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn params(observables: Option<&str>) -> Params {
    let mut params = Params::new();
    params.set("beta", 2.0);
    params.set("model", "xxz");
    params.set("topology", "square");
    params.set("L", 3);
    params.set("pbc", true);
    params.set("two_s", 1);
    params.set("J_xy", -0.5);
    params.set("J_z", 0.2);
    params.set("adaptive_schedule", false);
    if let Some(observables) = observables {
        params.set("observables", observables);
    }
    params
}

fn run(params: &Params) -> Results {
    let config = RunConfig {
        thermalization_sweeps: 20,
        measurement_sweeps: 40,
        binsize: 4,
        base_seed: 2026,
        ..Default::default()
    };
    Scheduler::new(RayonBackend::new(1), config).run_one::<LatticeQmc>(params)
}

fn sorted_keys(results: &Results) -> Vec<&str> {
    let mut names: Vec<&str> = results.estimates().keys().map(String::as_str).collect();
    names.sort_unstable();
    names
}

#[test]
fn subset_emits_only_requested_columns() {
    let results = run(&params(Some("Energy,M2Z")));
    assert_eq!(sorted_keys(&results), ["Energy", "M2Z"]);
    assert!(results.array_estimates().is_empty());
}

#[test]
fn default_plan_names_are_in_emission_order() {
    let default_set = LatticeObservablePlan::<SpinLatticeModel>::default_set();
    let actual: Vec<&str> = default_set.names().collect();
    let expected: Vec<&str> = BuiltinObservable::ALL
        .iter()
        .map(|builtin| builtin.name())
        .collect();
    assert_eq!(
        actual, expected,
        "the default plan must emit the built-ins in BuiltinObservable::ALL order"
    );
}

#[test]
fn none_disables_measurement() {
    let results = run(&params(Some("none")));
    assert!(results.estimates().is_empty());
    assert!(results.array_estimates().is_empty());
}

#[test]
fn unknown_and_duplicate_names_are_rejected() {
    for raw in ["Energy,nope", "Energy,Energy", ""] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        let error = match LatticeQmc::from_params(&params(Some(raw)), &mut rng) {
            Ok(_) => panic!("invalid observable selection `{raw}` was accepted"),
            Err(error) => error,
        };
        match error {
            CarloError::InvalidConfig { field, reason } => {
                assert_eq!(field, "observables");
                if !raw.is_empty() {
                    assert!(
                        reason.contains("observable"),
                        "unexpected rejection reason for `{raw}`: {reason}"
                    );
                }
            }
            other => panic!("unexpected error for `{raw}`: {other:?}"),
        }
    }
}

struct TotalMagnetizationSquared;

impl LatticeObservable<SpinLatticeModel> for TotalMagnetizationSquared {
    fn name(&self) -> &'static str {
        "CustomTotalM2"
    }

    fn measure(
        &mut self,
        view: &mut LatticeMeasureView<'_, SpinLatticeModel>,
    ) -> Result<f64, LatticeQmcError> {
        let magnetization = view.uniform_magnetization()?;
        Ok(magnetization * magnetization)
    }
}

#[test]
fn custom_observable_runs_through_the_monte_carlo_contract() {
    let graph = CsrGraph::chain(4, true).expect("graph");
    let model = SpinLatticeModel::heisenberg(graph, 1, 1.0).expect("model");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(99);
    let simulation =
        LatticeQmc::new(model, 2.0, UpdateSchedule::new(8, 4, 64), &mut rng).expect("sim");
    let plan = LatticeObservablePlan::from_names(&["Energy", "M2Z"])
        .expect("plan")
        .with_custom(TotalMagnetizationSquared)
        .expect("custom observable");
    let mut simulation = simulation.with_observables(plan);

    let mut context = Context::new_with_binsize(rng, 0, 5);
    context.enter_phase(RunPhase::Measurement);
    for _ in 0..40 {
        simulation.sweep(&mut context);
        simulation.measure(&mut context);
    }
    let estimates = context.finalize_measurements();
    assert!(estimates.contains_key("Energy"));
    assert!(estimates.contains_key("M2Z"));
    assert!(estimates.contains_key("CustomTotalM2"));
    // The custom observable recomputes the same per-sample value as M2Z, so
    // the accumulated means must agree bit for bit.
    assert_eq!(
        estimates["M2Z"].mean.to_bits(),
        estimates["CustomTotalM2"].mean.to_bits()
    );
}

#[test]
fn custom_observable_names_are_validated() {
    struct Reserved;
    impl LatticeObservable<SpinLatticeModel> for Reserved {
        fn name(&self) -> &'static str {
            "_ll_reserved"
        }
        fn measure(
            &mut self,
            _view: &mut LatticeMeasureView<'_, SpinLatticeModel>,
        ) -> Result<f64, LatticeQmcError> {
            Ok(0.0)
        }
    }

    struct Duplicate;
    impl LatticeObservable<SpinLatticeModel> for Duplicate {
        fn name(&self) -> &'static str {
            "Energy"
        }
        fn measure(
            &mut self,
            _view: &mut LatticeMeasureView<'_, SpinLatticeModel>,
        ) -> Result<f64, LatticeQmcError> {
            Ok(0.0)
        }
    }

    let plan = LatticeObservablePlan::default_set();
    assert!(plan.with_custom(Reserved).is_err());

    let plan = LatticeObservablePlan::default_set();
    assert!(plan.with_custom(Duplicate).is_err());

    assert!(LatticeObservablePlan::<SpinLatticeModel>::from_names(&["Energy", "Energy"]).is_err());
    assert!(LatticeObservablePlan::<SpinLatticeModel>::from_names(&["nope"]).is_err());
}
