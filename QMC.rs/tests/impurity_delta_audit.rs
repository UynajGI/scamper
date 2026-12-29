//! task-38 audit: does the CT-HYB hybridisation kernel reproduce the exact
//! `U = 0` density of a single-impurity single-bath-level Anderson model?
//!
//! The kernel used by the segment sampler evaluates, for a time difference
//! reduced to `0 < t < beta`, the *hole* branch
//! `Delta(t) = sum_k V_k^2 (1 - n_F(eps_k)) exp(-eps_k (beta - t))`
//! (equivalently `sum_k V_k^2 n_F(eps_k) exp(+eps_k t)`) with the antiperiodic
//! extension `Delta(t + beta) = -Delta(t)`.  The time-reversed branch
//! `exp(-eps_k t)` was tried and rejected: at `eps_b = 0.3, beta = 6` it moves
//! the density by `-2 %` and the double occupancy by `+85 %` relative to exact
//! diagonalisation, whereas the branch above reproduces them to `1 %` or
//! better.  This file pins the *observable* consequence: the exact density of
//! the non-interacting model is a closed-form function of
//! `(eps_d, eps_b, V, beta)`, so any systematic offset in the sampler's density
//! at `U = 0` is a kernel (or operator-pairing) defect rather than Monte Carlo
//! noise.  (The audit only prints; the asserted anchors live in
//! `tests/impurity/cthyb.rs`.)

use carlo_rs::{Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};

/// Exact `(density, <n_up n_down>)` of the finite SIAM, from dense
/// diagonalisation of the `2 * (1 + bath.len())`-orbital Fock space.
fn exact_observables(
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
) -> (f64, f64) {
    let orbitals = 2 * (1 + bath.len());
    let dimension = 1 << orbitals;
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        let mut diagonal = impurity_energy * (occupied(basis, 0) + occupied(basis, 1)) as f64;
        for (index, (energy, _)) in bath.iter().enumerate() {
            let up = 2 + 2 * index;
            let down = up + 1;
            diagonal += energy * (occupied(basis, up) + occupied(basis, down)) as f64;
        }
        diagonal += interaction * (occupied(basis, 0) * occupied(basis, 1)) as f64;
        hamiltonian[(basis, basis)] = diagonal;
        for (index, (_, coupling)) in bath.iter().enumerate() {
            let bath_up = 2 + 2 * index;
            let bath_down = bath_up + 1;
            for (impurity, bath_orbital, lower) in [(0usize, bath_up, 1usize), (1, bath_down, 2)] {
                if occupied(basis, impurity) != occupied(basis, bath_orbital) {
                    let flipped = basis ^ (1 << impurity) ^ (1 << bath_orbital);
                    let between = (lower..bath_orbital)
                        .filter(|&orbital| occupied(basis, orbital) == 1)
                        .count();
                    let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                    hamiltonian[(basis, flipped)] += coupling * sign;
                }
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let mut partition = 0.0;
    let mut density = 0.0;
    let mut double = 0.0;
    for level in 0..dimension {
        let weight = (-beta * eigen.eigenvalues[level]).exp();
        partition += weight;
        let mut occupation = 0.0;
        let mut doubly_occupied = 0.0;
        for basis in 0..dimension {
            let probability = eigen.eigenvectors[(basis, level)].powi(2);
            occupation += probability * (occupied(basis, 0) + occupied(basis, 1)) as f64;
            doubly_occupied += probability * (occupied(basis, 0) * occupied(basis, 1)) as f64;
        }
        density += weight * occupation;
        double += weight * doubly_occupied;
    }
    (density / partition, double / partition)
}

fn run(
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
    seed: u64,
) -> Results {
    let mut params = Params::new();
    params.set("beta", beta);
    params.set("U", interaction);
    params.set("epsilon_d", impurity_energy);
    params.set("proposals_per_sweep", 16);
    let energies = bath
        .iter()
        .map(|(energy, _)| energy.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let couplings = bath
        .iter()
        .map(|(_, coupling)| coupling.to_string())
        .collect::<Vec<_>>()
        .join(",");
    params.set("bath_energies", energies);
    params.set("bath_couplings", couplings);
    let config = RunConfig {
        thermalization_sweeps: 4_000,
        measurement_sweeps: 60_000,
        binsize: 100,
        base_seed: seed,
        ..Default::default()
    };
    Scheduler::new(RayonBackend::new(1), config).run_one::<qmc_rs::impurity::CthybSiam>(&params)
}

fn density(results: &Results) -> (f64, f64) {
    let signed = results.get("CthybDensitySigned").expect("density").mean;
    let sign = results.get("CthybAverageSign").expect("sign").mean;
    let error = results.get("CthybDensitySigned").expect("density").stderr;
    (signed / sign, error / sign.abs())
}

#[test]
fn u0_density_tracks_the_exact_finite_bath_result() {
    let beta = 2.5;
    let impurity_energy = -0.4;
    let bath = [(0.35, 0.4)];
    println!(" U   V     ED density   CT-HYB      diff        z     order");
    for interaction in [1.0e-3, 2.0] {
        for coupling in [0.2, 0.4] {
            let bath = [(bath[0].0, coupling)];
            let (expected, _) = exact_observables(beta, interaction, impurity_energy, &bath);
            let results = run(beta, interaction, impurity_energy, &bath, 7);
            let (measured, error) = density(&results);
            let order = results.get("CthybExpansionOrder").expect("order").mean;
            println!(
                "{interaction:6.3} {coupling:4.2}  {expected:11.7}  {measured:11.7}  \
                 {:+.7}  {:+.2}  {order:5.2}",
                measured - expected,
                (measured - expected) / error.max(1e-12)
            );
        }
    }
}
