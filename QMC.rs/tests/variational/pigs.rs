//! Path-integral ground-state (PIGS) validation on the 3D harmonic trap.

use qmc_rs::variational::{
    ContinuumHamiltonian, GaussianTrap, HarmonicTrap, PigsKernel, Positions, DIM,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

const OMEGA: f64 = 1.2;

fn hamiltonian() -> ContinuumHamiltonian {
    ContinuumHamiltonian::trap_only(HarmonicTrap::new(OMEGA, [0.0; DIM]).expect("trap"))
        .expect("hamiltonian")
}

#[test]
fn exact_trial_state_has_zero_variance_local_energy() {
    let wave_function = GaussianTrap::new(OMEGA / 2.0, [0.0; DIM]).expect("trial");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
    let mut kernel = PigsKernel::new(wave_function, hamiltonian(), 1, 33, 4.0, 0.8, 1.0, &mut rng)
        .expect("PIGS kernel");
    for _ in 0..500 {
        kernel.sweep(&mut rng);
    }
    for _ in 0..100 {
        let energy = kernel.measure_energy();
        assert!(
            (energy - 1.5 * OMEGA).abs() < 1e-9,
            "exact Gaussian trial must have E_L = 3 omega / 2, got {energy}"
        );
    }
}

#[test]
fn wrong_trial_state_projects_the_center_onto_the_ground_state() {
    let wave_function = GaussianTrap::new(0.3, [0.0; DIM]).expect("trial");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
    let mut kernel = PigsKernel::new(wave_function, hamiltonian(), 1, 65, 6.0, 0.8, 1.0, &mut rng)
        .expect("PIGS kernel");
    for _ in 0..10_000 {
        kernel.sweep(&mut rng);
    }
    let samples = 100_000;
    let mut sum = 0.0;
    let mut squared = 0.0;
    for _ in 0..samples {
        kernel.sweep(&mut rng);
        let x = kernel.center_bead().as_slice()[0];
        sum += x;
        squared += x * x;
    }
    let mean = sum / samples as f64;
    let variance = squared / samples as f64 - mean * mean;
    // The exact discretized path variance is 0.4162 (M = 64, tau = 6/64,
    // alpha = 0.3), within 0.1% of the ground-state 1/(2 omega) = 0.4167.
    let expected = 1.0 / (2.0 * OMEGA);
    assert!(
        (variance - expected).abs() < 0.06,
        "center variance {variance} vs ground state {expected}"
    );
    assert!(kernel.stats().accepted > 0, "PIGS must accept bead moves");
}

#[test]
fn rejects_invalid_path_parameters() {
    let wave_function = || GaussianTrap::new(0.5, [0.0; DIM]).expect("trial");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    assert!(PigsKernel::new(
        wave_function(),
        hamiltonian(),
        0,
        33,
        2.0,
        0.5,
        1.0,
        &mut rng
    )
    .is_err());
    assert!(PigsKernel::new(
        wave_function(),
        hamiltonian(),
        1,
        32,
        2.0,
        0.5,
        1.0,
        &mut rng
    )
    .is_err());
    assert!(PigsKernel::new(
        wave_function(),
        hamiltonian(),
        1,
        33,
        0.0,
        0.5,
        1.0,
        &mut rng
    )
    .is_err());
    assert!(PigsKernel::new(
        wave_function(),
        hamiltonian(),
        1,
        33,
        2.0,
        0.0,
        1.0,
        &mut rng
    )
    .is_err());
    let _ = Positions::from_flat(vec![0.0; DIM]).expect("position");
}
