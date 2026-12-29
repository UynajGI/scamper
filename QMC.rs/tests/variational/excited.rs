//! Symmetry-projected first excited state with fixed-node DMC.
//!
//! The odd trial `psi = x exp(-omega r^2 / 2)` is the exact first excited
//! state along x of the 3D harmonic trap (energy 5 omega / 2), so the
//! fixed-node DMC in this nodal pocket must reproduce it with zero variance.

use qmc_rs::variational::{
    ContinuumHamiltonian, DmcKernel, HarmonicTrap, OddHarmonicTrap, Positions, WaveFunction, DIM,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

const OMEGA: f64 = 1.0;
const EXACT_ENERGY: f64 = 2.5 * OMEGA;

#[test]
fn odd_trial_sign_matches_the_node() {
    let wave_function = OddHarmonicTrap::new(0.5 * OMEGA, [0.0; DIM]).expect("trial");
    let right = Positions::from_flat(vec![0.7, -0.3, 0.4]).expect("positions");
    let left = Positions::from_flat(vec![-0.7, -0.3, 0.4]).expect("positions");
    let node = Positions::from_flat(vec![0.0, -0.3, 0.4]).expect("positions");
    assert_eq!(wave_function.sign(&right), 1.0);
    assert_eq!(wave_function.sign(&left), -1.0);
    assert_eq!(wave_function.sign(&node), 0.0);
}

#[test]
fn fixed_node_dmc_reproduces_the_first_excited_trap_energy() {
    let wave_function = OddHarmonicTrap::new(0.5 * OMEGA, [0.0; DIM]).expect("trial");
    let hamiltonian =
        ContinuumHamiltonian::trap_only(HarmonicTrap::new(OMEGA, [0.0; DIM]).expect("trap"))
            .expect("hamiltonian");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x0DD);
    let mut kernel = DmcKernel::new(
        wave_function,
        hamiltonian,
        64,
        1,
        0.05,
        5,
        EXACT_ENERGY,
        1.0,
        &mut rng,
    )
    .expect("DMC kernel");
    for _ in 0..1_000 {
        kernel.step(&mut rng).expect("DMC step");
    }
    let energy = kernel.stats().mixed_energy();
    assert!(
        (energy - EXACT_ENERGY).abs() < 0.02,
        "fixed-node excited energy {energy} vs exact {EXACT_ENERGY}"
    );
    assert!(
        kernel.node_rejections() > 0,
        "expected node-crossing proposals to be rejected"
    );
}
