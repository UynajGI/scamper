//! Quantum-jump steady-state validation against the Bloch-equation solution.

use carlo_rs::{Params, RayonBackend, Results, RunConfig, Scheduler};
use qmc_rs::steady::{QuantumJumpSampler, SteadyTwoLevel, TwoLevelModel};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn params(drive: f64, detuning: f64, decay: f64, dephasing: f64, time_step: f64) -> Params {
    let mut params = Params::new();
    params.set("drive", drive);
    params.set("detuning", detuning);
    params.set("decay", decay);
    params.set("dephasing", dephasing);
    params.set("time_step", time_step);
    params
}

fn run(params: &Params, seed: u64) -> Results {
    let config = RunConfig {
        thermalization_sweeps: 5_000,
        measurement_sweeps: 100_000,
        binsize: 100,
        base_seed: seed,
        ..Default::default()
    };
    Scheduler::new(RayonBackend::new(1), config).run_one::<SteadyTwoLevel>(params)
}

#[test]
fn driven_damped_trajectory_matches_lindblad() {
    let model = TwoLevelModel::new(1.0, 0.4, 0.8, 0.3, 0.05).expect("model");
    let (expected_x, expected_z) = model.lindblad_steady_state();
    let results = run(&params(1.0, 0.4, 0.8, 0.3, 0.05), 13);
    let x = results.get("SteadySigmaX").expect("sigma_x").mean;
    let z = results.get("SteadySigmaZ").expect("sigma_z").mean;
    let norm = results.get("SteadyNorm").expect("norm").mean;
    assert!(
        (norm - 1.0).abs() < 1e-10,
        "trajectory norm drifted to {norm}"
    );
    assert!(
        (x - expected_x).abs() < 0.05,
        "sigma_x {x} vs Lindblad {expected_x}"
    );
    assert!(
        (z - expected_z).abs() < 0.05,
        "sigma_z {z} vs Lindblad {expected_z}"
    );
    assert!(
        results.get("SteadyJumpRate").expect("rate").mean > 0.0,
        "a dissipative steady state must record jumps"
    );
}

#[test]
fn undriven_decay_relaxes_to_the_ground_state() {
    let model = TwoLevelModel::new(0.0, 0.0, 1.0, 0.0, 0.05).expect("model");
    let (expected_x, expected_z) = model.lindblad_steady_state();
    assert!(expected_x.abs() < 1e-12 && (expected_z - 1.0).abs() < 1e-12);

    let mut sampler = QuantumJumpSampler::new(model).expect("sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
    for _ in 0..10_000 {
        sampler.step(&mut rng);
    }
    assert!((sampler.sigma_z() - 1.0).abs() < 1e-12);
    assert!(sampler.sigma_x().abs() < 1e-12);
    assert_eq!(sampler.jumps(), 0, "the ground state cannot decay");
}

#[test]
fn same_seed_is_bitwise_reproducible() {
    let params = params(1.0, 0.4, 0.8, 0.3, 0.05);
    let first = run(&params, 21);
    let second = run(&params, 21);
    for name in ["SteadySigmaZ", "SteadySigmaX", "SteadyJumpRate"] {
        assert_eq!(
            first.get(name).expect(name).mean.to_bits(),
            second.get(name).expect(name).mean.to_bits(),
            "{name} must be bitwise reproducible"
        );
    }
}

#[test]
fn rejects_invalid_parameters() {
    assert!(TwoLevelModel::new(1.0, 0.0, 0.0, 0.0, 0.01).is_err());
    assert!(TwoLevelModel::new(1.0, 0.0, 1.0, 0.0, 0.5).is_err());
    assert!(TwoLevelModel::new(f64::NAN, 0.0, 1.0, 0.0, 0.01).is_err());
    assert!(TwoLevelModel::new(1.0, 0.0, -0.1, 0.0, 0.01).is_err());
    let model = TwoLevelModel::new(1.0, 0.0, 1.0, 0.0, 0.01).expect("valid model");
    assert!(SteadyTwoLevel::new(model).is_ok());
}
