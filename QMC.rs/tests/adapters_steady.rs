//! Adapter-level coverage for the two steady-state Carlo.rs adapters.
//!
//! `QMC.rs/tests/steady/` covers the solvers themselves. This file covers the
//! [`FromParams`] surface and the observables published by
//! [`KeldyshRealTime`] and [`LindbladTrajectory`], driven through the
//! [`Scheduler`] the way production runs reach them.
//!
//! The Keldysh fixture is the same star-bath model as
//! `QMC.rs/tests/steady/keldysh.rs` (`eps_0 = -0.3`, `V = 0.8`,
//! `eps = {-1, +1}`, `beta = 5`, `T = 4`), so the adapter density can be
//! checked against the very same exact-diagonalisation reference.

use carlo_rs::{
    CarloError, Context, FromParams, MonteCarlo, Params, RayonBackend, RunConfig, Scheduler,
};
use nalgebra::{Complex, DMatrix};
use qmc_rs::steady::keldysh::{exact_reference, BathLevel, KeldyshContour, KeldyshModel};
use qmc_rs::steady::mc::{KeldyshRealTime, LindbladTrajectory};
use qmc_rs::steady::LindbladModel;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Number of probe offsets in the Keldysh fixture.
const KELDYSH_OFFSETS: usize = 5;

/// Star bath of `QMC.rs/tests/steady/keldysh.rs`: two levels, opposite energies.
fn keldysh_bath(coupling: f64) -> Vec<BathLevel> {
    vec![
        BathLevel::new(-1.0, coupling),
        BathLevel::new(1.0, coupling),
    ]
}

/// Flat parameter set matching the `U = 0` anchor of the solver test.
fn keldysh_params() -> Params {
    let mut params = Params::new();
    params.set("energy", -0.3);
    params.set("coupling", 0.8);
    params.set("U", 0.0);
    params.set("beta", 5.0);
    params.set("max_time", 4.0);
    params.set("offsets", "0.0,0.5,1.0,1.5,2.0");
    params
}

/// Typed model of the same fixture, for the exact reference.
fn keldysh_model(interaction: f64) -> KeldyshModel {
    let contour = KeldyshContour::new(4.0, 5.0).expect("contour");
    KeldyshModel::new(-0.3, interaction, contour, &keldysh_bath(0.8)).expect("model")
}

/// Deterministic adapter seed.
fn adapter_rng() -> Xoshiro256PlusPlus {
    Xoshiro256PlusPlus::seed_from_u64(0x5EED_0034)
}

/// Scheduler configuration used by the end-to-end runs below.
fn run_config() -> RunConfig {
    RunConfig {
        thermalization_sweeps: 1,
        measurement_sweeps: 5,
        binsize: 1,
        base_seed: 0x5EED_0034,
        ..RunConfig::default()
    }
}

/// Asserts that `error` is `InvalidConfig` naming `expected_field`.
fn expect_invalid_config(error: CarloError, expected_field: &str) {
    match error {
        CarloError::InvalidConfig { field, reason } => {
            assert_eq!(
                field, expected_field,
                "unexpected field named for `{reason}`"
            );
        }
        other => panic!("expected InvalidConfig(`{expected_field}`), got {other:?}"),
    }
}

// ── Keldysh adapter ──────────────────────────────────────────────────────

#[test]
fn keldysh_params_build_from_flat_keys() {
    let params = keldysh_params();
    KeldyshRealTime::validate_params(&params).expect("valid parameter set");
    let mut rng = adapter_rng();
    let adapter = KeldyshRealTime::from_params(&params, &mut rng).expect("adapter");
    println!(
        "KeldyshRealTime: offsets = {}, origin = {}, budget = {:?}, name = {}",
        adapter.probe().offsets().len(),
        adapter.probe().origin(),
        adapter.config(),
        adapter.name()
    );
    assert_eq!(adapter.name(), "KeldyshRealTime");
    assert_eq!(adapter.probe().offsets().len(), KELDYSH_OFFSETS);
    assert!((adapter.probe().origin() - 0.8).abs() < 1e-12);
    assert_eq!(adapter.config().thermalization, 200);
    assert_eq!(adapter.config().measurements, 500);
    assert_eq!(adapter.config().bins, 10);
    assert_eq!(adapter.config().max_order, 64);
    assert!(
        adapter.result().is_none(),
        "nothing solved before the first sweep"
    );
}

#[test]
fn keldysh_u0_density_matches_exact_reference() {
    let params = keldysh_params();
    let results =
        Scheduler::new(RayonBackend::new(1), run_config()).run_one::<KeldyshRealTime>(&params);

    let density = results.get("KeldyshDensity").expect("KeldyshDensity");
    let phase = results
        .get("KeldyshAveragePhase")
        .expect("KeldyshAveragePhase");
    let order = results.get("KeldyshOrder").expect("KeldyshOrder");
    let lesser = results.get_array("KeldyshLesser").expect("KeldyshLesser");
    let lesser_imag = results
        .get_array("KeldyshLesserImag")
        .expect("KeldyshLesserImag");
    let reference =
        exact_reference(&keldysh_model(0.0), &[0.0, 0.5, 1.0, 1.5, 2.0]).expect("reference");

    println!(
        "Keldysh U=0: density = {:.9}, exact = {:.9}, phase = {:.9}, order = {:.3e}, stderr = {:.3e}",
        density.mean,
        reference.occupation(),
        phase.mean,
        order.mean,
        density.stderr
    );
    for (index, estimate) in lesser.elements().iter().enumerate() {
        let exact = reference.lesser()[index];
        println!(
            "  dt = {:.1}: G^< = ({:.9}, {:.9}), exact = ({:.9}, {:.9})",
            index as f64 * 0.5,
            estimate.mean,
            lesser_imag.elements()[index].mean,
            exact.re,
            exact.im
        );
    }

    assert!(
        (density.mean - reference.occupation()).abs() < 1e-6,
        "density {:.9} vs exact {:.9}",
        density.mean,
        reference.occupation()
    );
    assert!(
        phase.mean > 0.999_999,
        "U=0 phase must be ~1, got {}",
        phase.mean
    );
    assert!(order.mean < 1e-12, "U=0 must not generate vertices");
    // Solve-once: the five measurement sweeps republish one cached sample, so
    // the bin variance is exactly zero.
    assert!(
        density.stderr < 1e-12,
        "solve-once stderr should vanish, got {:.3e}",
        density.stderr
    );
    assert_eq!(lesser.n_elements(), KELDYSH_OFFSETS);
    assert_eq!(lesser_imag.n_elements(), KELDYSH_OFFSETS);
    for (index, estimate) in lesser.elements().iter().enumerate() {
        let exact = reference.lesser()[index];
        let measured = Complex::new(estimate.mean, lesser_imag.elements()[index].mean);
        assert!(
            (measured - exact).norm() < 1e-6,
            "G^< at offset {index}: {measured:.9} vs exact {exact:.9}"
        );
    }
}

#[test]
fn keldysh_adapter_solves_once() {
    let params = keldysh_params();
    let mut rng = adapter_rng();
    let mut adapter = KeldyshRealTime::from_params(&params, &mut rng).expect("adapter");
    let mut context = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(7), 0, 1);

    adapter.sweep(&mut context);
    let solved = adapter.result().expect("solved on the first sweep");
    let density = solved.occupation().mean().re;
    let order = solved.mean_order();
    let offsets = solved.lesser().len();
    println!("solve-once: density = {density:.12}, order = {order:.6}");

    adapter.sweep(&mut context);
    let cached = adapter.result().expect("cached result");
    assert_eq!(
        density.to_bits(),
        cached.occupation().mean().re.to_bits(),
        "a second sweep must not resample"
    );
    assert_eq!(order.to_bits(), cached.mean_order().to_bits());
    assert_eq!(offsets, cached.lesser().len());

    adapter.measure(&mut context);
    adapter.sweep(&mut context);
    adapter.measure(&mut context);
    let estimates = context.finalize_measurements();
    let published = estimates.get("KeldyshDensity").expect("KeldyshDensity");
    println!(
        "solve-once: published = {:.12}, stderr = {:.3e}",
        published.mean, published.stderr
    );
    assert!((published.mean - density).abs() < 1e-12);
    assert!(
        published.stderr < 1e-12,
        "identical cached samples must not produce spread, got {:.3e}",
        published.stderr
    );
}

#[test]
fn keldysh_rejects_negative_interaction() {
    let mut params = keldysh_params();
    params.set("U", -0.1);
    let error = KeldyshRealTime::validate_params(&params).expect_err("U < 0 must be rejected");
    expect_invalid_config(error, "U");
}

#[test]
fn keldysh_rejects_empty_contour() {
    let mut params = keldysh_params();
    params.set("max_time", 0.0);
    let error =
        KeldyshRealTime::validate_params(&params).expect_err("max_time = 0 must be rejected");
    expect_invalid_config(error, "max_time");
}

// ── Lindblad trajectory adapter ──────────────────────────────────────────

#[test]
fn lindblad_trajectory_builds_the_three_builtin_models() {
    for (model, dimension) in [("two_level", 2_usize), ("driven", 2), ("chain", 4)] {
        let mut params = Params::new();
        params.set("model", model);
        params.set("trajectories", 4);
        params.set("steps", 5);
        params.set("dt", 0.01);
        LindbladTrajectory::validate_params(&params)
            .unwrap_or_else(|error| panic!("{model}: {error:?}"));
        let mut rng = adapter_rng();
        let adapter = LindbladTrajectory::from_params(&params, &mut rng)
            .unwrap_or_else(|error| panic!("{model}: {error:?}"));
        println!(
            "{model}: dimension = {}, trajectories = {}, steps = {}",
            adapter.dimension(),
            adapter.trajectories(),
            adapter.steps()
        );
        assert_eq!(adapter.name(), "LindbladTrajectory");
        assert_eq!(adapter.dimension(), dimension, "{model}");
        assert_eq!(adapter.trajectories(), 4, "{model}");
        assert_eq!(adapter.steps(), 5, "{model}");
    }
}

#[test]
fn lindblad_typed_constructor_accepts_models_outside_the_builtins() {
    // `FromParams` covers three built-ins only; the typed constructor still
    // takes an arbitrary Lindblad model, here a decaying qutrit ladder.
    let mut hamiltonian = DMatrix::zeros(3, 3);
    for (index, energy) in [1.0_f64, -1.0, 0.5].iter().enumerate() {
        hamiltonian[(index, index)] = Complex::new(*energy, 0.0);
    }
    let mut jump = DMatrix::zeros(3, 3);
    jump[(0, 1)] = Complex::new(0.3, 0.0);
    jump[(1, 2)] = Complex::new(0.2, 0.0);
    let model = LindbladModel::new(hamiltonian, vec![jump], 0.01).expect("qutrit model");
    let adapter = LindbladTrajectory::new(model, 2, 3).expect("adapter");
    assert_eq!(adapter.dimension(), 3);
    assert_eq!(adapter.trajectories(), 2);
    assert_eq!(adapter.steps(), 3);
}

#[test]
fn trajectory_ensemble_entropy_reaches_ln2() {
    // Frozen model (omega = gamma = 0): no evolution, and the two stratified
    // initial states make the ensemble the maximally mixed state, S = ln 2.
    let mut params = Params::new();
    params.set("model", "two_level");
    params.set("omega", 0.0);
    params.set("gamma", 0.0);
    params.set("trajectories", 2);
    params.set("steps", 5);
    let results =
        Scheduler::new(RayonBackend::new(1), run_config()).run_one::<LindbladTrajectory>(&params);

    let entropy = results.get("TrajectoryEntropy").expect("TrajectoryEntropy");
    let norm = results.get("TrajectoryNorm").expect("TrajectoryNorm");
    let population0 = results
        .get("TrajectoryPopulation0")
        .expect("TrajectoryPopulation0");
    let population1 = results
        .get("TrajectoryPopulation1")
        .expect("TrajectoryPopulation1");
    let jumps = results
        .get("TrajectoryJumpRate")
        .expect("TrajectoryJumpRate");
    println!(
        "frozen ensemble: entropy = {:.12} (ln2 = {:.12}), norm = {:.12}, p0 = {:.12}, p1 = {:.12}, jumps = {:.3e}",
        entropy.mean,
        std::f64::consts::LN_2,
        norm.mean,
        population0.mean,
        population1.mean,
        jumps.mean
    );

    assert!(
        (entropy.mean - std::f64::consts::LN_2).abs() < 1e-6,
        "ensemble entropy {:.12} vs ln2",
        entropy.mean
    );
    assert!((norm.mean - 1.0).abs() < 1e-12, "norm {:.15}", norm.mean);
    assert!((population0.mean - 0.5).abs() < 1e-12);
    assert!((population1.mean - 0.5).abs() < 1e-12);
    assert!(
        jumps.mean.abs() < 1e-15,
        "no jumps expected, got {:.3e}",
        jumps.mean
    );
}

#[test]
fn trajectory_single_state_stays_normalized() {
    // A single trajectory is pure, so the ensemble entropy vanishes and the
    // norm stays one through coherent drive plus decay.
    let mut params = Params::new();
    params.set("model", "driven");
    params.set("omega", 1.0);
    params.set("drive", 0.5);
    params.set("gamma", 0.1);
    params.set("trajectories", 1);
    params.set("steps", 50);
    params.set("dt", 0.01);
    let results =
        Scheduler::new(RayonBackend::new(1), run_config()).run_one::<LindbladTrajectory>(&params);

    let norm = results.get("TrajectoryNorm").expect("TrajectoryNorm");
    let entropy = results.get("TrajectoryEntropy").expect("TrajectoryEntropy");
    println!(
        "single trajectory: norm = {:.15}, entropy = {:.3e}",
        norm.mean, entropy.mean
    );
    assert!((norm.mean - 1.0).abs() < 1e-12, "norm {:.15}", norm.mean);
    assert!(
        entropy.mean.abs() < 1e-9,
        "pure state entropy {:.3e}",
        entropy.mean
    );
}

#[test]
fn trajectory_rejects_oversized_step() {
    let mut params = Params::new();
    params.set("model", "two_level");
    params.set("dt", 100.0);
    let error =
        LindbladTrajectory::validate_params(&params).expect_err("dt * ||sum L^dag L|| > 0.5");
    expect_invalid_config(error, "dt");
}

#[test]
fn trajectory_rejects_unknown_model() {
    let mut params = Params::new();
    params.set("model", "ising");
    let error = LindbladTrajectory::validate_params(&params).expect_err("unknown model");
    expect_invalid_config(error, "model");
}
