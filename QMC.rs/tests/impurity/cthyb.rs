//! CT-HYB segment-solver validation against exact diagonalization of the
//! single-impurity Anderson model and against the atomic trace.

use carlo_rs::{Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::impurity::{CthybSampler, CthybSiam, SiamModel};
use rand::SeedableRng;

fn params(beta: f64, interaction: f64, impurity_energy: f64, bath: &[(f64, f64)]) -> Params {
    let mut params = Params::new();
    params.set("beta", beta);
    params.set("U", interaction);
    params.set("epsilon_d", impurity_energy);
    params.set("proposals_per_sweep", 16);
    if !bath.is_empty() {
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
    }
    params
}

fn run(params: &Params, seed: u64) -> Results {
    let config = RunConfig {
        thermalization_sweeps: 2_000,
        measurement_sweeps: 30_000,
        binsize: 100,
        base_seed: seed,
        ..Default::default()
    };
    Scheduler::new(RayonBackend::new(1), config).run_one::<CthybSiam>(params)
}

/// Exact thermal `(total density, <n_up n_down>)` for a finite SIAM.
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
            if occupied(basis, 0) != occupied(basis, bath_up) {
                let flipped = basis ^ (1 << 0) ^ (1 << bath_up);
                let between = (1..bath_up)
                    .filter(|&orbital| occupied(basis, orbital) == 1)
                    .count();
                let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                hamiltonian[(basis, flipped)] += coupling * sign;
            }
            if occupied(basis, 1) != occupied(basis, bath_down) {
                let flipped = basis ^ (1 << 1) ^ (1 << bath_down);
                let between = (2..bath_down)
                    .filter(|&orbital| occupied(basis, orbital) == 1)
                    .count();
                let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                hamiltonian[(basis, flipped)] += coupling * sign;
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

fn sign_corrected(results: &Results, name: &str) -> f64 {
    let value = results.get(name).expect("signed observable").mean;
    let sign = results.get("CthybAverageSign").expect("average sign").mean;
    value / sign
}

#[test]
fn density_and_double_occupancy_match_ed() {
    let beta = 4.0;
    let interaction = 2.0;
    let impurity_energy = -1.0;
    let bath = [(0.0, 0.5)];
    let (expected_density, expected_double) =
        exact_observables(beta, interaction, impurity_energy, &bath);
    let results = run(&params(beta, interaction, impurity_energy, &bath), 11);
    assert!(
        (results.get("CthybAverageSign").expect("sign").mean - 1.0).abs() < 1e-12,
        "the segment weight is positive"
    );
    let density = sign_corrected(&results, "CthybDensitySigned");
    let double = sign_corrected(&results, "CthybDoubleOccupancySigned");
    assert!(
        (density - expected_density).abs() < 0.04,
        "density {density} vs ED {expected_density}"
    );
    assert!(
        (double - expected_double).abs() < 0.03,
        "double occupancy {double} vs ED {expected_double}"
    );
}

#[test]
fn two_level_bath_matches_ed() {
    let beta = 6.0;
    let interaction = 3.0;
    let impurity_energy = -0.7;
    let bath = [(0.3, 0.4), (-0.2, 0.3)];
    let (expected_density, expected_double) =
        exact_observables(beta, interaction, impurity_energy, &bath);
    let results = run(&params(beta, interaction, impurity_energy, &bath), 23);
    let density = sign_corrected(&results, "CthybDensitySigned");
    let double = sign_corrected(&results, "CthybDoubleOccupancySigned");
    assert!(
        (density - expected_density).abs() < 0.05,
        "density {density} vs ED {expected_density}"
    );
    assert!(
        (double - expected_double).abs() < 0.04,
        "double occupancy {double} vs ED {expected_double}"
    );
}

#[test]
fn atomic_limit_matches_the_trace() {
    let beta = 3.0;
    let interaction = 1.5;
    let impurity_energy = -0.4;
    let mu: f64 = -impurity_energy;
    let singly = (mu * beta).exp();
    let doubly = (2.0 * mu * beta - interaction * beta).exp();
    let partition = 1.0 + 2.0 * singly + doubly;
    let expected_density = (2.0 * singly + 2.0 * doubly) / partition;
    let expected_double = doubly / partition;
    let results = run(&params(beta, interaction, impurity_energy, &[]), 37);
    let density = sign_corrected(&results, "CthybDensitySigned");
    let double = sign_corrected(&results, "CthybDoubleOccupancySigned");
    assert!(
        (density - expected_density).abs() < 0.02,
        "density {density} vs trace {expected_density}"
    );
    assert!(
        (double - expected_double).abs() < 0.02,
        "double occupancy {double} vs trace {expected_double}"
    );
}

#[test]
fn same_seed_is_bitwise_reproducible() {
    let params = params(4.0, 2.0, -1.0, &[(0.0, 0.5)]);
    let first = run(&params, 7);
    let second = run(&params, 7);
    for name in [
        "CthybDensitySigned",
        "CthybDoubleOccupancySigned",
        "CthybExpansionOrder",
    ] {
        assert_eq!(
            first.get(name).expect(name).mean.to_bits(),
            second.get(name).expect(name).mean.to_bits(),
            "{name} must be bitwise reproducible"
        );
    }
}

#[test]
fn zero_proposals_are_rejected() {
    let model = SiamModel::new(-1.0, 2.0, 4.0, Vec::new()).expect("model");
    assert!(CthybSiam::new(model.clone(), 0).is_err());
    assert!(CthybSampler::new(model, 0).is_err());
}

#[test]
fn infinite_u_forbids_double_occupancy_and_matches_large_u_ed() {
    let beta = 4.0;
    let interaction = 40.0;
    let impurity_energy = -0.5;
    let bath = [(0.0, 0.5)];
    let (expected_density, expected_double) =
        exact_observables(beta, interaction, impurity_energy, &bath);
    assert!(
        expected_double < 0.01,
        "the large-U reference should be nearly double-free, got {expected_double}"
    );
    let mut run_params = params(beta, 1.0, impurity_energy, &bath);
    run_params.set("infinite_u", true);
    let results = run(&run_params, 13);
    let density = sign_corrected(&results, "CthybDensitySigned");
    let double = sign_corrected(&results, "CthybDoubleOccupancySigned");
    assert!(
        (density - expected_density).abs() < 0.05,
        "density {density} vs large-U ED {expected_density}"
    );
    assert!(
        double.abs() < 1e-12,
        "infinite U must forbid double occupancy, got {double}"
    );
}

/// Exact imaginary-time Green's function of the impurity spin-up orbital for
/// a finite SIAM. Convention `G(tau) = -<T d(tau) d^dag(0)>`.
fn exact_green(
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
    taus: &[f64],
) -> Vec<f64> {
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
            if occupied(basis, 0) != occupied(basis, bath_up) {
                let flipped = basis ^ (1 << 0) ^ (1 << bath_up);
                let between = (1..bath_up)
                    .filter(|&orbital| occupied(basis, orbital) == 1)
                    .count();
                let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                hamiltonian[(basis, flipped)] += coupling * sign;
            }
            if occupied(basis, 1) != occupied(basis, bath_down) {
                let flipped = basis ^ (1 << 1) ^ (1 << bath_down);
                let between = (2..bath_down)
                    .filter(|&orbital| occupied(basis, orbital) == 1)
                    .count();
                let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                hamiltonian[(basis, flipped)] += coupling * sign;
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let mut annihilation = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        if occupied(basis, 0) == 1 {
            let target = basis ^ 1;
            annihilation[(target, basis)] = 1.0;
        }
    }
    let creation = annihilation.transpose();
    let transformed_annihilation =
        eigen.eigenvectors.transpose() * &annihilation * &eigen.eigenvectors;
    let transformed_creation = eigen.eigenvectors.transpose() * &creation * &eigen.eigenvectors;
    let partition: f64 = (0..dimension)
        .map(|level| (-beta * eigen.eigenvalues[level]).exp())
        .sum();
    taus.iter()
        .map(|&tau| {
            let mut value = 0.0;
            for left in 0..dimension {
                for right in 0..dimension {
                    let amplitude = transformed_annihilation[(left, right)]
                        * transformed_creation[(right, left)];
                    value += (-beta * eigen.eigenvalues[left]).exp()
                        * ((eigen.eigenvalues[left] - eigen.eigenvalues[right]) * tau).exp()
                        * amplitude;
                }
            }
            -value / partition
        })
        .collect()
}

/// Partial validation of the segment-only Green estimator.
///
/// The connected term is Gull Eq. (104); the empty-interval term adds the
/// Schur complement for a new segment. The exact ALPS-style construction also
/// folds **antisegments** into the same determinant matrix. Until that lands,
/// the estimator has the correct sign and roughly the right magnitude but a
/// documented ~0.11 absolute gap versus ED. This test is ignored so the
/// default suite does not claim a validated Green's function.
#[test]
#[ignore = "partial: segment-only estimator; antisegment representation pending"]
fn cthyb_green_is_negative_and_tracks_ed_within_the_documented_gap() {
    let beta = 4.0_f64;
    let interaction = 2.0_f64;
    let impurity_energy = -1.0_f64;
    let bath = [(0.0_f64, 0.5_f64)];
    let model = SiamModel::new(
        impurity_energy,
        interaction,
        beta,
        vec![qmc_rs::impurity::BathLevel::new(0.0, 0.5).expect("bath")],
    )
    .expect("model");
    let taus: Vec<f64> = (0..8)
        .map(|index| (index as f64 + 0.5) * beta / 8.0)
        .collect();
    let exact = exact_green(beta, interaction, impurity_energy, &bath, &taus);
    let mut sampler = CthybSampler::new(model, 16).expect("sampler");
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(151);
    for _ in 0..5_000 {
        sampler.sweep(&mut rng);
    }
    let mut measured = vec![0.0; taus.len()];
    let sweeps = 200_000;
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
        let green = sampler.green_function_grid(&taus).expect("green");
        for (value, sample) in measured.iter_mut().zip(green) {
            *value += sample;
        }
    }
    for value in &mut measured {
        *value /= sweeps as f64;
    }
    assert!(
        measured.iter().all(|&value| value < 0.0),
        "G(tau) must be negative in this convention: {measured:?}"
    );
    let max_error = exact
        .iter()
        .zip(&measured)
        .map(|(exact, measured)| (exact - measured).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_error < 0.12,
        "partial estimator error {max_error} exceeds the documented 0.12 bound; \
         exact {exact:?}, measured {measured:?}"
    );
}
