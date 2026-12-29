//! Carlo.rs adapters for the diagrammatic family.
//!
//! Both adapters are driven through [`Scheduler::run_one`] instead of the
//! sampler API, so these tests cover the parameter plumbing and the observable
//! names as well as the physics. The anchors are the ones the solver tests
//! already use:
//!
//! * CDet: the `M = 4` ring polaron (`t_c = 0.5`, `t_d = 0.3`, `eps_d = 0.2`,
//!   `mu = 0`, `U = 0.4`, `beta = 2`), whose partition ratio
//!   `Z/Z_c = 0.708381491` comes from exact diagonalization of the
//!   `N_d = 0` and `N_d = 1` sectors (`tests/diagrammatic/cdet.rs`);
//! * CT-INT: the free-fermion limit of the six-site, two-flavour Holstein
//!   chain (`g = 0`, `t = 1`, `eps = -0.35`, `beta = 4`), whose density
//!   `1.131404` is the closed-form sum over the bare chain levels
//!   (`tests/diagrammatic/ep_ctint.rs`).
//!
//! The CDet adapter samples independent chunks, so the scheduler runs without
//! a thermalization phase; see the `diagrammatic::mc` module documentation.

use carlo_rs::{CarloError, FromParams, Params, RayonBackend, Results, RunConfig, Scheduler};
use qmc_rs::diagrammatic::cdet::CdetChannel;
use qmc_rs::diagrammatic::{CdetPolaron, EpCtintHolstein};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Exact `Z/Z_c` of the `M = 4` ring polaron anchor.
const CDET_RATIO_ED: f64 = 0.708_381_491;

/// Free-fermion density of the six-site, two-flavour chain at `beta = 4`.
const EP_FREE_DENSITY: f64 = 1.131_404_255_722_925;

/// Ring-polaron parameters of the CDet anchor.
fn cdet_params() -> Params {
    let mut params = Params::new();
    params.set("sites", 4);
    params.set("t_c", 0.5);
    params.set("t_d", 0.3);
    params.set("eps_d", 0.2);
    params.set("mu", 0.0);
    params.set("U", 0.4);
    params.set("beta", 2.0);
    params
}

/// Free-fermion parameters of the CT-INT anchor.
fn ep_params() -> Params {
    let mut params = Params::new();
    params.set("sites", 6);
    params.set("flavors", 2);
    params.set("t", 1.0);
    params.set("eps", -0.35);
    params.set("omega", 1.0);
    params.set("g", 0.0);
    params.set("beta", 4.0);
    params
}

/// One scheduler run with an explicit phase layout.
fn drive<MC: FromParams>(
    params: &Params,
    seed: u64,
    thermalization: u64,
    measurement: u64,
    binsize: usize,
) -> Results {
    let config = RunConfig {
        thermalization_sweeps: thermalization,
        measurement_sweeps: measurement,
        binsize,
        base_seed: seed,
        ..Default::default()
    };
    Scheduler::new(RayonBackend::new(1), config).run_one::<MC>(params)
}

/// Mean of a scalar observable; panics with the missing name.
fn mean(results: &Results, name: &str) -> f64 {
    results
        .get(name)
        .unwrap_or_else(|| panic!("missing observable `{name}`"))
        .mean
}

/// Standard error of a scalar observable.
fn stderr(results: &Results, name: &str) -> f64 {
    results
        .get(name)
        .unwrap_or_else(|| panic!("missing observable `{name}`"))
        .stderr
}

/// The `(field, reason)` of a rejected configuration.
fn rejection(result: Result<(), CarloError>) -> (String, String) {
    match result {
        Err(CarloError::InvalidConfig { field, reason }) => (field, reason),
        Err(other) => panic!("expected a configuration error, got {other:?}"),
        Ok(()) => panic!("expected a configuration error, got Ok"),
    }
}

// ── parameter plumbing ──────────────────────────────────────────────────

/// Every CDet key reaches the model, the channel and the chunk geometry.
#[test]
fn cdet_params_round_trip() {
    let mut params = cdet_params();
    params.set("max_order", 5);
    params.set("channel", "local-green");
    params.set("window", 1.25);
    params.set("green_tau", 0.75);
    params.set("warmup_per_measure", 8);
    params.set("sweeps_per_measure", 64);
    params.set("secondary_stride", 4);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
    let adapter = CdetPolaron::from_params(&params, &mut rng).expect("adapter");
    assert_eq!(adapter.model().sites(), 4);
    assert!((adapter.model().interaction() - 0.4).abs() < 1.0e-12);
    assert!((adapter.model().beta() - 2.0).abs() < 1.0e-12);
    assert_eq!(adapter.channel(), CdetChannel::LocalGreen);
    assert!((adapter.window() - 1.25).abs() < 1.0e-12);
    assert_eq!(adapter.max_order(), 5);
    assert!((adapter.green_tau() - 0.75).abs() < 1.0e-12);
    assert_eq!(adapter.warmup_per_measure(), 8);
    assert_eq!(adapter.sweeps_per_measure(), 64);
    assert_eq!(adapter.secondary_stride(), 4);

    // Defaults: partition channel over the full beta, order six, tau = beta/2.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(8);
    let defaults = CdetPolaron::from_params(&cdet_params(), &mut rng).expect("defaults");
    assert_eq!(defaults.channel(), CdetChannel::Partition);
    assert_eq!(defaults.max_order(), 6);
    assert!((defaults.window() - 2.0).abs() < 1.0e-12);
    assert!((defaults.green_tau() - 1.0).abs() < 1.0e-12);
    assert_eq!(defaults.sweeps_per_measure(), 400);
    assert_eq!(defaults.warmup_per_measure(), 200);
    assert_eq!(defaults.secondary_stride(), 8);
}

/// Every CT-INT key reaches the lattice and the sampler.
#[test]
fn ep_ctint_params_round_trip() {
    let mut params = ep_params();
    params.set("sweep_proposals", 24);
    params.set("measure_block", 5);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(9);
    let adapter = EpCtintHolstein::from_params(&params, &mut rng).expect("adapter");
    assert_eq!(adapter.model().sites(), 6);
    assert_eq!(adapter.model().flavors(), 2);
    assert!((adapter.model().hopping().expect("chain hopping") - 1.0).abs() < 1.0e-12);
    assert!((adapter.model().epsilon().expect("chain onsite") + 0.35).abs() < 1.0e-12);
    assert!((adapter.model().omega() - 1.0).abs() < 1.0e-12);
    assert!((adapter.model().coupling() - 0.0).abs() < 1.0e-12);
    assert!((adapter.model().beta() - 4.0).abs() < 1.0e-12);
    assert_eq!(adapter.sweep_proposals(), 24);
    assert_eq!(adapter.measure_block(), 5);
    assert_eq!(adapter.sampler().order(), 0);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(10);
    let defaults = EpCtintHolstein::from_params(&ep_params(), &mut rng).expect("defaults");
    assert_eq!(defaults.sweep_proposals(), 16);
    assert_eq!(defaults.measure_block(), 10);
}

// ── physics anchors ─────────────────────────────────────────────────────

/// The CDet adapter reproduces the `M = 4` partition ratio of the solver
/// tests through the scheduler.
#[test]
fn cdet_m4_partition_ratio_matches_exact_diagonalization() {
    let results = drive::<CdetPolaron>(&cdet_params(), 0x5eed_1234, 0, 200, 20);
    let ratio = mean(&results, "CdetPartitionRatio");
    let error = stderr(&results, "CdetPartitionRatio");
    let sign = mean(&results, "CdetAverageSign");
    let bath = mean(&results, "CdetBathNumber");
    let green = mean(&results, "CdetGreenAtTau");
    println!(
        "CDet M=4: Z/Z_c = {ratio:.6} +/- {error:.6} (ed {CDET_RATIO_ED:.9}), sign {sign:.4}, \
         bath {bath:.6}, G(beta/2) {green:.6}"
    );
    assert!(
        (ratio - CDET_RATIO_ED).abs() < 0.02,
        "partition ratio {ratio:.6} outside 0.02 of {CDET_RATIO_ED:.9}"
    );
    assert!(sign > 0.2 && sign < 0.8, "average sign {sign:.4}");
    assert!(bath.is_finite() && bath > 0.0, "bath number {bath:.6}");
    assert!(green.is_finite(), "local Green {green:.6}");
}

/// At `g = 0` the CT-INT chain stays in the empty configuration, so the
/// density is the exact free-fermion value.
#[test]
fn ep_ctint_free_fermion_density_matches_closed_form() {
    let results = drive::<EpCtintHolstein>(&ep_params(), 11, 20, 300, 20);
    let density = mean(&results, "EpCtintDensity");
    let error = stderr(&results, "EpCtintDensity");
    let sign = mean(&results, "EpCtintAverageSign");
    let occupation = mean(&results, "EpCtintBosonOccupation");
    let energy = mean(&results, "EpCtintEnergy");
    let bose = 1.0 / ((4.0f64).exp() - 1.0);
    println!(
        "CT-INT g=0: density {density:.9} +/- {error:.2e} (free {EP_FREE_DENSITY:.9}), sign \
         {sign:.6}, phonons {occupation:.9} (n_B {bose:.9}), energy {energy:.6}"
    );
    assert!(
        (density - EP_FREE_DENSITY).abs() < 1.0e-3,
        "density {density:.9} outside 1e-3 of {EP_FREE_DENSITY:.9}"
    );
    assert!((sign - 1.0).abs() < 1.0e-12, "average sign {sign:.6}");
    assert!(
        (occupation - bose).abs() < 1.0e-9,
        "phonon number {occupation:.9} outside 1e-9 of {bose:.9}"
    );
    assert!(energy.is_finite(), "energy {energy:.6}");
}

// ── rejected configurations ─────────────────────────────────────────────

/// `max_order = 0` is refused before the sampler is built.
#[test]
fn cdet_rejects_zero_max_order() {
    let mut params = cdet_params();
    params.set("max_order", 0);
    let (field, reason) = rejection(CdetPolaron::validate_params(&params));
    assert_eq!(field, "max_order");
    assert!(reason.contains("1..="), "reason `{reason}`");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    assert!(CdetPolaron::from_params(&params, &mut rng).is_err());
}

/// A partition window larger than `beta` is refused.
#[test]
fn cdet_rejects_window_beyond_beta() {
    let mut params = cdet_params();
    params.set("window", 2.5);
    let (field, reason) = rejection(CdetPolaron::validate_params(&params));
    assert_eq!(field, "window");
    assert!(reason.contains("beta"), "reason `{reason}`");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2);
    assert!(CdetPolaron::from_params(&params, &mut rng).is_err());
}

/// The electron-phonon coupling is a magnitude, so `g < 0` is refused.
#[test]
fn ep_ctint_rejects_negative_coupling() {
    let mut params = ep_params();
    params.set("g", -0.1);
    let (field, reason) = rejection(EpCtintHolstein::validate_params(&params));
    // The lattice rejects `coupling`, which is the field behind the `g` key.
    assert_eq!(field, "coupling");
    assert!(reason.contains("non-negative"), "reason `{reason}`");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
    assert!(EpCtintHolstein::from_params(&params, &mut rng).is_err());
}

/// An unknown CDet channel is refused instead of falling back to a default.
#[test]
fn cdet_rejects_unknown_channel() {
    let mut params = cdet_params();
    params.set("channel", "uniform");
    let (field, reason) = rejection(CdetPolaron::validate_params(&params));
    assert_eq!(field, "channel");
    assert!(reason.contains("uniform"), "reason `{reason}`");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(4);
    assert!(CdetPolaron::from_params(&params, &mut rng).is_err());
}
