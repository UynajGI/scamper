//! Fixed-node DMC validation with a genuinely signed trial state.
//!
//! Two spinless fermions in an isotropic harmonic trap: the exact
//! non-interacting ground state is the determinant of the `1s` and one `2p`
//! orbital, with energy `3/2 omega + 5/2 omega = 4 omega`. The determinant
//! supplies a nodal surface; fixed-node DMC must keep every walker inside its
//! initial pocket and reproduce `4 omega`.

use qmc_rs::variational::harmonic_trap_orbitals;
use qmc_rs::variational::ContinuumHamiltonian;
use qmc_rs::variational::DmcKernel;
use qmc_rs::variational::HarmonicTrap;
use qmc_rs::variational::Positions;
use qmc_rs::variational::SlaterDeterminant;
use qmc_rs::variational::WaveFunction;
use qmc_rs::variational::DIM;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

const OMEGA: f64 = 1.0;
const EXACT_ENERGY: f64 = 4.0 * OMEGA;

fn two_fermion_state() -> SlaterDeterminant {
    let orbitals = harmonic_trap_orbitals(OMEGA, 2).expect("HO shells");
    assert!(orbitals.len() >= 2);
    // 1s and the first 2p component, both in the same spin block: the
    // determinant is the exact two-spinless-fermion ground state.
    SlaterDeterminant::new(orbitals[..2].to_vec(), Vec::new()).expect("Slater determinant")
}

#[test]
fn sign_flips_under_particle_exchange() {
    let wave_function = two_fermion_state();
    let mut left = vec![0.0; 2 * DIM];
    left[2] = 0.5; // particle 0, z
    left[5] = -0.5; // particle 1, z
    let mut right = left.clone();
    right[2] = -0.5;
    right[5] = 0.5;
    let left = Positions::from_flat(left).expect("positions");
    let right = Positions::from_flat(right).expect("positions");
    let sign_left = wave_function.sign(&left);
    let sign_right = wave_function.sign(&right);
    assert_eq!(sign_left.abs(), 1.0);
    assert_eq!(sign_left * sign_right, -1.0);
}

#[test]
fn fixed_node_dmc_reproduces_the_exact_two_fermion_trap_energy() {
    let wave_function = two_fermion_state();
    let hamiltonian =
        ContinuumHamiltonian::trap_only(HarmonicTrap::new(OMEGA, [0.0; DIM]).unwrap()).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xF1ED);
    let mut kernel = DmcKernel::new(
        wave_function,
        hamiltonian,
        64,
        2,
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
        "fixed-node DMC energy {energy} vs exact {EXACT_ENERGY}"
    );
    assert!(
        kernel.node_rejections() > 0,
        "expected node-crossing proposals to be rejected"
    );
}
