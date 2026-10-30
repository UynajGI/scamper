//! CT-INT validation against exact diagonalization of the single-impurity
//! Anderson model.
//!
//! The estimator is sign-corrected in post-processing:
//! `<O> = <sign * O> / <sign>`, where `sign = (-1)^order`.

use carlo_rs::{FromParams, Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::impurity::CtiSiam;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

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
        measurement_sweeps: 50_000,
        binsize: 100,
        base_seed: seed,
        ..Default::default()
    };
    Scheduler::new(RayonBackend::new(1), config).run_one::<CtiSiam>(params)
}

/// Exact thermal `<n_d up n_d down>` for a finite SIAM.
fn exact_double_occupancy(
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
) -> f64 {
    let orbitals = 2 * (1 + bath.len());
    let dimension = 1 << orbitals;
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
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
            // d_up <-> bath_up
            if occupied(basis, 0) != occupied(basis, bath_up) {
                let flipped = basis ^ (1 << 0) ^ (1 << bath_up);
                let between = (1..bath_up)
                    .filter(|&orbital| occupied(basis, orbital) == 1)
                    .count();
                let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                hamiltonian[(basis, flipped)] += coupling * sign;
            }
            // d_down <-> bath_down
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
    let mut double = 0.0;
    for level in 0..dimension {
        let weight = (-beta * eigen.eigenvalues[level]).exp();
        partition += weight;
        let mut probability = 0.0;
        for basis in 0..dimension {
            if occupied(basis, 0) == 1 && occupied(basis, 1) == 1 {
                probability += eigen.eigenvectors[(basis, level)].powi(2);
            }
        }
        double += weight * probability;
    }
    double / partition
}

fn sign_corrected(results: &Results, name: &str) -> f64 {
    let value = results.get(name).expect("signed observable").mean;
    let sign = results.get("CtiAverageSign").expect("average sign").mean;
    value / sign
}

/// Exact impurity-up Green's function `-<T d(tau) d^dag(0)>`.
pub(crate) fn exact_green_function(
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
            annihilation[(basis ^ 1, basis)] = 1.0;
        }
    }
    let partition = (0..dimension)
        .map(|level| (-beta * eigen.eigenvalues[level]).exp())
        .sum::<f64>();
    let mut values = Vec::with_capacity(taus.len());
    for &tau in taus {
        let mut sum = 0.0;
        for level_m in 0..dimension {
            let weight = (-beta * eigen.eigenvalues[level_m]).exp();
            for level_n in 0..dimension {
                let mut element = 0.0;
                for row in 0..dimension {
                    let left = eigen.eigenvectors[(row, level_m)];
                    if left.abs() < 1e-14 {
                        continue;
                    }
                    for column in 0..dimension {
                        if annihilation[(row, column)] != 0.0 {
                            element += left
                                * annihilation[(row, column)]
                                * eigen.eigenvectors[(column, level_n)];
                        }
                    }
                }
                sum += weight
                    * element
                    * element
                    * (tau * (eigen.eigenvalues[level_m] - eigen.eigenvalues[level_n])).exp();
            }
        }
        values.push(-sum / partition);
    }
    values
}

#[test]
fn atomic_limit_double_occupancy_matches_exact_partition_function() {
    let (beta, interaction, impurity_energy) = (1.0, 0.5, -0.25);
    let exact = exact_double_occupancy(beta, interaction, impurity_energy, &[]);
    let results = run(&params(beta, interaction, impurity_energy, &[]), 2026);
    let measured = sign_corrected(&results, "CtiDoubleOccupancySigned");
    assert!(
        (measured - exact).abs() < 0.01,
        "measured {measured} vs exact {exact}"
    );
    let sign = results.get("CtiAverageSign").expect("sign").mean;
    assert!(sign > 0.5, "atomic-limit average sign {sign}");
}

#[test]
fn one_bath_level_double_occupancy_matches_ed() {
    let (beta, interaction, impurity_energy) = (1.0, 0.5, -0.25);
    let bath = [(0.0, 0.25)];
    let exact = exact_double_occupancy(beta, interaction, impurity_energy, &bath);
    let results = run(&params(beta, interaction, impurity_energy, &bath), 0xC71);
    let measured = sign_corrected(&results, "CtiDoubleOccupancySigned");
    assert!(
        (measured - exact).abs() < 0.02,
        "measured {measured} vs exact {exact}"
    );
    let sign = results.get("CtiAverageSign").expect("sign").mean;
    assert!(sign > 0.3, "bath average sign {sign}");
}

#[test]
fn green_function_matches_ed() {
    let (beta, interaction, impurity_energy) = (1.0, 0.5, -0.25);
    let bath = [(0.0, 0.25)];
    let points = 8;
    let taus: Vec<f64> = (0..points)
        .map(|index| (index as f64 + 0.5) * beta / points as f64)
        .collect();
    let exact = exact_green_function(beta, interaction, impurity_energy, &bath, &taus);
    let results = run(&params(beta, interaction, impurity_energy, &bath), 0x6EE);
    let array = results.get_array("CtiGreen").expect("CtiGreen");
    assert_eq!(array.elements.len(), points);
    let sign = results.get("CtiAverageSign").expect("sign").mean;
    for (index, &exact) in exact.iter().enumerate() {
        let measured = array.elements[index].mean / sign;
        assert!(
            (measured - exact).abs() < 0.02,
            "tau[{index}] measured {measured} vs exact {exact}"
        );
    }
}

#[test]
fn same_seed_is_bitwise_reproducible() {
    let params = params(2.0, 1.0, -0.5, &[(0.0, 0.5)]);
    let config = RunConfig {
        thermalization_sweeps: 100,
        measurement_sweeps: 500,
        binsize: 25,
        base_seed: 77,
        ..Default::default()
    };
    let first = Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<CtiSiam>(&params);
    let second = Scheduler::new(RayonBackend::new(1), config).run_one::<CtiSiam>(&params);
    for name in [
        "CtiAverageSign",
        "CtiExpansionOrder",
        "CtiSignedExpansionOrder",
        "CtiDoubleOccupancySigned",
    ] {
        let left = first.get(name).expect("first run");
        let right = second.get(name).expect("second run");
        assert_eq!(
            left.mean.to_bits(),
            right.mean.to_bits(),
            "{name}: mean is not bitwise reproducible"
        );
        assert_eq!(
            left.stderr.to_bits(),
            right.stderr.to_bits(),
            "{name}: stderr is not bitwise reproducible"
        );
    }
}

#[test]
fn invalid_parameters_are_rejected() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    let mut bad = params(2.0, 0.0, -0.5, &[]);
    assert!(CtiSiam::from_params(&bad, &mut rng).is_err());
    bad = params(-1.0, 1.0, -0.5, &[]);
    assert!(CtiSiam::from_params(&bad, &mut rng).is_err());
    bad = params(2.0, 1.0, -0.5, &[]);
    bad.set("bath_energies", "0.0");
    bad.set("bath_couplings", "0.1,0.2");
    assert!(CtiSiam::from_params(&bad, &mut rng).is_err());
}
