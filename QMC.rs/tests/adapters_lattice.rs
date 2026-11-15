//! Carlo.rs adapters for the three lattice solvers exposed in task-31:
//! `WormHeisenberg`, `SuNLoop` and `RotatedMeasurement`.
//!
//! The tests cover the parameter plumbing (`FromParams`), one `Scheduler`
//! end-to-end run per adapter, and the invalid-parameter surface.

use carlo_rs::{CarloError, FromParams, Params, RayonBackend, Results, RunConfig, Scheduler};
use qmc_rs::lattice::{RotatedMeasurement, SuNLoop, WormHeisenberg};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Four-site open chain with the given `beta` and `J = 1`.
fn chain_params(beta: f64) -> Params {
    let mut params = Params::new();
    params.set("topology", "chain");
    params.set("L", 4);
    params.set("pbc", false);
    params.set("beta", beta);
    params.set("J", 1.0);
    params
}

fn seeded_rng() -> Xoshiro256PlusPlus {
    Xoshiro256PlusPlus::seed_from_u64(11)
}

/// Assert that every named observable exists and has a finite mean.
fn assert_observables(results: &Results, names: &[&str]) {
    for name in names {
        let estimate = results
            .get(name)
            .unwrap_or_else(|| panic!("missing observable `{name}`"));
        assert!(
            estimate.mean.is_finite(),
            "observable `{name}` has non-finite mean {}",
            estimate.mean
        );
        assert!(
            estimate.n_bins >= 2,
            "observable `{name}` was binnered into only {} bin(s)",
            estimate.n_bins
        );
    }
}

/// Unwrap the error half of a `Result` without requiring `Debug` on the value.
fn expect_error<T>(result: Result<T, CarloError>, context: &str) -> CarloError {
    match result {
        Ok(_) => panic!("expected an error: {context}"),
        Err(error) => error,
    }
}

/// Assert an `InvalidConfig` error naming `expected_field`.
fn assert_invalid_config(error: CarloError, expected_field: &str) {
    match error {
        CarloError::InvalidConfig { field, reason } => {
            assert_eq!(field, expected_field, "unexpected field (reason: {reason})");
            assert!(!reason.is_empty(), "empty reason for `{field}`");
        }
        other => panic!("expected InvalidConfig for `{expected_field}`, got {other:?}"),
    }
}

#[test]
fn worm_heisenberg_params_round_trip() {
    let mut params = chain_params(1.5);
    params.set("correlation", "1,2");
    let mut rng = seeded_rng();
    let adapter = <WormHeisenberg as FromParams>::from_params(&params, &mut rng)
        .expect("worm Heisenberg adapter");
    assert_eq!(adapter.sampler().sites(), 4);
    assert_eq!(adapter.sampler().bonds(), 3);
    assert_eq!(adapter.correlation_pair(), (1, 2));
    assert!((adapter.sampler().coupling() - 1.0).abs() < 1e-15);
    assert!((adapter.sampler().beta() - 1.5).abs() < 1e-15);
}

#[test]
fn worm_heisenberg_defaults_correlation_to_first_bond() {
    let params = chain_params(1.0);
    let mut rng = seeded_rng();
    let adapter = <WormHeisenberg as FromParams>::from_params(&params, &mut rng)
        .expect("worm Heisenberg adapter");
    assert_eq!(adapter.correlation_pair(), (0, 1));
}

#[test]
fn su_n_loop_params_round_trip() {
    let mut params = chain_params(1.0);
    params.set("colors", 3);
    let mut rng = seeded_rng();
    let adapter =
        <SuNLoop as FromParams>::from_params(&params, &mut rng).expect("SU(N) loop adapter");
    assert_eq!(adapter.sampler().colors(), 3);
    assert_eq!(adapter.sampler().sites(), 4);
    assert_eq!(adapter.sampler().bonds(), 3);
    assert!((adapter.sampler().coupling() - 1.0).abs() < 1e-15);
    assert!((adapter.sampler().beta() - 1.0).abs() < 1e-15);
}

#[test]
fn su_n_loop_defaults_to_two_colors() {
    let params = chain_params(1.0);
    let mut rng = seeded_rng();
    let adapter =
        <SuNLoop as FromParams>::from_params(&params, &mut rng).expect("SU(N) loop adapter");
    assert_eq!(adapter.sampler().colors(), 2);
}

#[test]
fn rotated_measurement_params_round_trip() {
    let mut params = chain_params(0.5);
    params.set("slices", 32);
    params.set("measured", "0-1,2-3");
    params.set("bond_operator", "triplet");
    params.set("correlation", "0,2");
    let mut rng = seeded_rng();
    let adapter = <RotatedMeasurement as FromParams>::from_params(&params, &mut rng)
        .expect("rotated measurement adapter");
    assert_eq!(adapter.sampler().measured_bonds(), 2);
    assert_eq!(adapter.correlation_pair(), (0, 2));
    assert!((adapter.sampler().model().beta() - 0.5).abs() < 1e-15);
    assert_eq!(adapter.sampler().model().sites(), 4);
}

#[test]
fn rotated_measurement_accepts_explicit_diagonal_operator() {
    let mut params = chain_params(0.5);
    params.set("slices", 32);
    params.set("measured", "0-1");
    params.set("bond_operator", "diag:1,0.5,0.5,1,0.5");
    let mut rng = seeded_rng();
    let adapter = <RotatedMeasurement as FromParams>::from_params(&params, &mut rng)
        .expect("rotated measurement adapter");
    assert_eq!(adapter.sampler().measured_bonds(), 1);
    assert_eq!(adapter.correlation_pair(), (0, 1));
}

#[test]
fn scheduler_runs_every_new_adapter() {
    let config = RunConfig {
        thermalization_sweeps: 20,
        measurement_sweeps: 50,
        binsize: 5,
        base_seed: 7,
        ..Default::default()
    };

    let mut worm = chain_params(1.0);
    worm.set("correlation", "0,1");
    let worm_results: Results =
        Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<WormHeisenberg>(&worm);
    assert_observables(
        &worm_results,
        &[
            "HeisenbergWormEnergy",
            "HeisenbergWormCorrelation",
            "HeisenbergWormInsertionAcceptance",
            "HeisenbergWormMeanOrder",
        ],
    );

    let mut loop_params = chain_params(1.0);
    loop_params.set("colors", 2);
    let loop_results: Results =
        Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<SuNLoop>(&loop_params);
    assert_observables(
        &loop_results,
        &[
            "SuNLoopAverageSign",
            "SuNLoopMeanOrder",
            "SuNLoopEnergy",
            "SuNLoopEnergyFromPairs",
        ],
    );

    let mut rotated = chain_params(0.5);
    rotated.set("slices", 32);
    rotated.set("measured", "0-1");
    rotated.set("bond_operator", "triplet");
    rotated.set("correlation", "0,2");
    let rotated_results: Results =
        Scheduler::new(RayonBackend::new(1), config).run_one::<RotatedMeasurement>(&rotated);
    assert_observables(
        &rotated_results,
        &[
            "RotatedMeasurementEnergy",
            "RotatedMeasurementSign",
            "RotatedMeasurementWeight",
            "RotatedMeasurementSliceCorrelation",
        ],
    );
}

#[test]
fn worm_heisenberg_rejects_missing_beta() {
    let mut params = Params::new();
    params.set("topology", "chain");
    params.set("L", 4);
    let mut rng = seeded_rng();
    let error = expect_error(
        <WormHeisenberg as FromParams>::from_params(&params, &mut rng),
        "beta is required",
    );
    assert_invalid_config(error, "beta");
    let guarded = <WormHeisenberg as FromParams>::validate_params(&params).expect_err("guarded");
    assert_invalid_config(guarded, "beta");
}

#[test]
fn su_n_loop_rejects_one_color() {
    let mut params = chain_params(1.0);
    params.set("colors", 1);
    let mut rng = seeded_rng();
    let error = expect_error(
        <SuNLoop as FromParams>::from_params(&params, &mut rng),
        "N >= 2 is required",
    );
    assert_invalid_config(error, "colors");
}

#[test]
fn rotated_measurement_rejects_malformed_measured() {
    let mut params = chain_params(0.5);
    params.set("slices", 32);
    params.set("measured", "0-1-2");
    let mut rng = seeded_rng();
    let error = expect_error(
        <RotatedMeasurement as FromParams>::from_params(&params, &mut rng),
        "three field tokens are not a site pair",
    );
    assert_invalid_config(error, "measured");
}

#[test]
fn rotated_measurement_rejects_overlapping_measured() {
    let mut params = chain_params(0.5);
    params.set("slices", 32);
    params.set("measured", "0-1,1-2");
    let mut rng = seeded_rng();
    let error = expect_error(
        <RotatedMeasurement as FromParams>::from_params(&params, &mut rng),
        "the measured bonds share site 1",
    );
    assert_invalid_config(error, "measured");
}

#[test]
fn rotated_measurement_rejects_unknown_bond_operator() {
    let mut params = chain_params(0.5);
    params.set("slices", 32);
    params.set("measured", "0-1");
    params.set("bond_operator", "ferro");
    let mut rng = seeded_rng();
    let error = expect_error(
        <RotatedMeasurement as FromParams>::from_params(&params, &mut rng),
        "`ferro` is not a bond operator spec",
    );
    assert_invalid_config(error, "bond_operator");
}

#[test]
fn rotated_measurement_rejects_singlet_on_non_bipartite_graph() {
    let mut params = Params::new();
    params.set("topology", "edges");
    params.set("n_sites", 3);
    params.set("edges", "0:1,1:2,2:0");
    params.set("beta", 0.5);
    params.set("J", 1.0);
    params.set("slices", 32);
    params.set("measured", "0-1");
    params.set("bond_operator", "singlet");
    let mut rng = seeded_rng();
    let error = expect_error(
        <RotatedMeasurement as FromParams>::from_params(&params, &mut rng),
        "the rotated singlet expansion needs a bipartite graph",
    );
    match error {
        CarloError::InvalidConfig { field, reason } => {
            assert_eq!(field, "lattice_qmc");
            assert!(
                reason.contains("bipartite"),
                "reason must mention bipartiteness, got `{reason}`"
            );
        }
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
}
