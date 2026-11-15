//! Carlo-adapter tests for the two deterministic fermionic impurity solvers.
//!
//! `InchwormSiam` and `DmftBethe` (in `qmc_rs::impurity::fermionic::mc`) are
//! **solve-once** adapters: the first sweep runs the deterministic solver and
//! every later measurement republishes the same cached scalars. The tests
//! below drive them through the public `Scheduler` (the same path a user
//! takes), check the physics anchor each solver documents (`U = 0`), and check
//! that malformed parameters are rejected before a run starts.

use carlo_rs::{CarloError, FromParams, Params, RayonBackend, Results, RunConfig, Scheduler};
use qmc_rs::impurity::fermionic::mc::{DmftBethe, DmftSolverKind, InchwormSiam};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn test_rng() -> Xoshiro256PlusPlus {
    Xoshiro256PlusPlus::seed_from_u64(17)
}

/// Run one scheduler task with zero thermalization and one sample per bin, so a
/// solve-once adapter reports its cached number with a zero error bar.
fn run<MC: FromParams>(params: &Params, measurement_sweeps: u64) -> Results {
    let config = RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps,
        binsize: 1,
        base_seed: 23,
        ..Default::default()
    };
    Scheduler::new(RayonBackend::new(1), config).run_one::<MC>(params)
}

fn mean(results: &Results, name: &str) -> f64 {
    results
        .get(name)
        .unwrap_or_else(|| panic!("missing observable `{name}`"))
        .mean
}

fn expect_invalid<T: std::fmt::Debug>(result: Result<T, CarloError>, field: &str) {
    match result {
        Err(CarloError::InvalidConfig { field: actual, .. }) => assert_eq!(actual, field),
        Err(other) => panic!("expected an InvalidConfig error for `{field}`, got {other}"),
        Ok(value) => panic!("expected an InvalidConfig error for `{field}`, got Ok({value:?})"),
    }
}

// ---------------------------------------------------------------------------
// Inchworm: parameters and the U = 0 anchor
// ---------------------------------------------------------------------------

#[test]
fn inchworm_params_round_trip() {
    let mut params = Params::new();
    params.set("beta", 2.5);
    params.set("U", 1.2);
    params.set("eps_d", -0.4);
    // The typographic minus of the documented default must parse.
    params.set("bath", "\u{2212}1.0:0.5,1.0:0.5,0.0:0.2");
    params.set("slices", 64);
    params.set("max_rungs", 2);
    params.set("oca", true);

    InchwormSiam::validate_params(&params).expect("valid inchworm parameters");
    let mut rng = test_rng();
    let adapter = InchwormSiam::from_params(&params, &mut rng).expect("adapter");

    assert!((adapter.solver().beta() - 2.5).abs() < 1e-12);
    assert!((adapter.interaction() - 1.2).abs() < 1e-12);
    let model = adapter.solver().bath();
    assert!((model.impurity_energy() + 0.4).abs() < 1e-12);
    assert_eq!(model.bath().len(), 3);
    assert!((model.bath()[0].energy + 1.0).abs() < 1e-12);
    assert!((model.bath()[0].coupling - 0.5).abs() < 1e-12);
    assert!((model.bath()[1].energy - 1.0).abs() < 1e-12);
    assert!(model.bath()[2].energy.abs() < 1e-12);
    assert!((model.bath()[2].coupling - 0.2).abs() < 1e-12);

    let config = adapter.solver().config();
    assert_eq!(config.slices, 64);
    assert_eq!(config.max_rungs, 2);
    assert!(config.oca);
    assert!(adapter.solution().is_none(), "the adapter solved eagerly");
}

#[test]
fn inchworm_defaults_follow_the_documented_values() {
    let mut params = Params::new();
    params.set("beta", 2.0);
    params.set("U", 1.0);

    let mut rng = test_rng();
    let adapter = InchwormSiam::from_params(&params, &mut rng).expect("adapter");
    assert!((adapter.interaction() - 1.0).abs() < 1e-12);
    // eps_d defaults to -U/2 and the bath to the symmetric pair.
    assert!((adapter.solver().bath().impurity_energy() + 0.5).abs() < 1e-12);
    let bath = adapter.solver().bath().bath();
    assert_eq!(bath.len(), 2);
    assert!((bath[0].energy + 0.5).abs() < 1e-12);
    assert!((bath[1].energy - 0.5).abs() < 1e-12);
    assert!((bath[0].coupling - 0.6).abs() < 1e-12);
    let config = adapter.solver().config();
    assert_eq!(config.slices, 256);
    assert_eq!(config.max_rungs, 1);
    assert!(!config.oca);
}

#[test]
fn inchworm_zero_interaction_is_half_filled_through_the_scheduler() {
    let mut params = Params::new();
    params.set("beta", 2.0);
    params.set("U", 0.0);
    // eps_d -> 0 and the default bath is particle-hole symmetric, so the exact
    // density is 0.5 for every beta.
    let results = run::<InchwormSiam>(&params, 4);

    let density = mean(&results, "InchwormDensity");
    let double = mean(&results, "InchwormDoubleOccupancy");
    let hartree = mean(&results, "InchwormHartreeShift");
    let determined = mean(&results, "InchwormDeterminedFraction");
    eprintln!(
        "inchworm U=0: n = {density:.12}, D = {double:.12}, \
         hartree = {hartree:.3e}, determined = {determined:.6}"
    );

    assert!(
        (density - 0.5).abs() < 1e-6,
        "the U = 0 density is the exact non-interacting one up to the equal-time \
         extrapolation, got {density}"
    );
    assert!(
        (double - 0.25).abs() < 1e-6,
        "at U = 0 {double} must reduce to n^2 = 0.25"
    );
    assert!(
        hartree.abs() < 1e-12,
        "the Hartree shift at U = 0, got {hartree}"
    );
    assert!(
        (determined - 1.0).abs() < 1e-12,
        "the advance march covers the whole circle, got {determined}"
    );
    // Solve-once: every measurement bin repeats the same number.
    assert_eq!(results.get("InchwormDensity").expect("density").stderr, 0.0);
}

#[test]
fn inchworm_rejects_negative_interaction() {
    let mut params = Params::new();
    params.set("beta", 2.0);
    params.set("U", -0.5);
    expect_invalid(InchwormSiam::validate_params(&params), "U");
    let mut rng = test_rng();
    expect_invalid(
        InchwormSiam::from_params(&params, &mut rng).map(|_| ()),
        "U",
    );
}

#[test]
fn inchworm_rejects_malformed_bath() {
    for bad in ["0.5", "-0.5:0.6,0.5", "-0.5:abc", "-0.5:0.6:0.1"] {
        let mut params = Params::new();
        params.set("beta", 2.0);
        params.set("U", 1.0);
        params.set("bath", bad);
        expect_invalid(InchwormSiam::validate_params(&params), "bath");
    }
}

// ---------------------------------------------------------------------------
// DMFT: parameters, solver selection and the U = 0 anchor
// ---------------------------------------------------------------------------

#[test]
fn dmft_params_round_trip() {
    let mut params = Params::new();
    params.set("beta", 8.0);
    params.set("U", 1.0);
    params.set("half_bandwidth", 1.5);
    params.set("solver", "hubbard_atom");
    params.set("max_iter", 37);
    params.set("tol", 1e-7);
    params.set("mixing", 0.3);

    DmftBethe::validate_params(&params).expect("valid dmft parameters");
    let mut rng = test_rng();
    let adapter = DmftBethe::from_params(&params, &mut rng).expect("adapter");

    assert_eq!(adapter.solver_kind(), DmftSolverKind::HubbardAtom);
    let config = adapter.config();
    assert!((config.beta() - 8.0).abs() < 1e-12);
    assert!((config.interaction() - 1.0).abs() < 1e-12);
    // The adapter is fixed at half filling: mu = U / 2.
    assert!((config.chemical_potential() - 0.5).abs() < 1e-12);
    assert!((config.lattice().half_bandwidth() - 1.5).abs() < 1e-12);
    assert_eq!(config.max_iterations(), 37);
    assert!((config.tolerance() - 1e-7).abs() < 1e-13);
    assert!((config.mixing() - 0.3).abs() < 1e-12);
    assert_eq!(config.n_max(), 128);
    assert!(adapter.report().is_none(), "the adapter solved eagerly");
}

#[test]
fn dmft_solver_selection_accepts_the_documented_names() {
    // The default is `second_order`.
    let mut params = Params::new();
    params.set("beta", 4.0);
    params.set("U", 1.0);
    DmftBethe::validate_params(&params).expect("the default solver must be valid");
    let mut rng = test_rng();
    let adapter = DmftBethe::from_params(&params, &mut rng).expect("adapter");
    assert_eq!(adapter.solver_kind(), DmftSolverKind::SecondOrder);

    for (name, expected) in [
        ("second_order", DmftSolverKind::SecondOrder),
        ("hubbard_atom", DmftSolverKind::HubbardAtom),
        ("ctint", DmftSolverKind::Ctint),
    ] {
        let mut params = Params::new();
        params.set("beta", 4.0);
        params.set("U", 1.0);
        params.set("solver", name);
        DmftBethe::validate_params(&params)
            .unwrap_or_else(|error| panic!("`{name}` was rejected: {error}"));
        let mut rng = test_rng();
        let adapter = DmftBethe::from_params(&params, &mut rng).expect("adapter");
        assert_eq!(adapter.solver_kind(), expected);
        assert_eq!(adapter.solver_kind().as_str(), name);
    }
}

#[test]
fn dmft_zero_interaction_bethe_fixed_point_is_exact() {
    let mut params = Params::new();
    params.set("beta", 8.0);
    params.set("U", 0.0);
    params.set("half_bandwidth", 1.0);
    params.set("solver", "second_order");
    params.set("max_iter", 100);
    params.set("tol", 1e-10);
    params.set("mixing", 0.5);
    let results = run::<DmftBethe>(&params, 2);

    let density = mean(&results, "DmftDensity");
    let residual = mean(&results, "DmftResidual");
    let iterations = mean(&results, "DmftIterations");
    let sigma_iw0 = mean(&results, "DmftSigmaIw0");
    eprintln!(
        "dmft U=0: n = {density:.12}, residual = {residual:.3e}, \
         iterations = {iterations}, Re Sigma(i omega_0) = {sigma_iw0:.3e}"
    );

    assert!(
        residual < 1e-9,
        "the U = 0 Bethe fixed point is exact, residual = {residual:e}"
    );
    assert!(
        (density - 0.5).abs() < 1e-8,
        "half filling at mu = U/2 = 0, got {density}"
    );
    assert!(
        sigma_iw0.abs() < 1e-12,
        "the U = 0 self-energy vanishes, got {sigma_iw0:e}"
    );
    // The non-interacting start is already the fixed point: the first pass
    // records no residual and the second reproduces it.
    assert!(
        (2.0..=4.0).contains(&iterations),
        "expected 2..=4 DMFT passes from the non-interacting start, got {iterations}"
    );
    assert_eq!(results.get("DmftDensity").expect("density").stderr, 0.0);
}

#[test]
fn dmft_rejects_unknown_solver() {
    let mut params = Params::new();
    params.set("beta", 4.0);
    params.set("U", 1.0);
    params.set("solver", "nca");
    expect_invalid(DmftBethe::validate_params(&params), "solver");
    let mut rng = test_rng();
    expect_invalid(
        DmftBethe::from_params(&params, &mut rng).map(|_| ()),
        "solver",
    );
}

#[test]
fn dmft_rejects_non_positive_tolerance() {
    for tol in ["0", "-1e-3"] {
        let mut params = Params::new();
        params.set("beta", 4.0);
        params.set("U", 1.0);
        params.set("tol", tol);
        expect_invalid(DmftBethe::validate_params(&params), "tol");
    }
}
