//! CT-AUX validation against exact diagonalization of the single-impurity
//! Anderson model.
//!
//! Eq. (86) of Gull et al. (2011) makes the expansion order a physical
//! estimator:
//!
//! `K - <k> = beta U <n_up n_down - (n_up+n_down)/2>`.

use carlo_rs::{FromParams, Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::impurity::CauxSiam;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::impurity_ctint::exact_green_function;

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

fn run(params: &Params, seed: u64, measurements: u64) -> Results {
    let config = RunConfig {
        thermalization_sweeps: 2_000,
        measurement_sweeps: measurements,
        binsize: 100,
        base_seed: seed,
        ..Default::default()
    };
    Scheduler::new(RayonBackend::new(1), config).run_one::<CauxSiam>(params)
}

fn signed(results: &Results, name: &str) -> f64 {
    results.get(name).expect("signed observable").mean
        / results.get("CauxAverageSign").expect("average sign").mean
}

/// Exact `<U (n_up n_down - (n_up+n_down)/2)>` on the impurity.
fn exact_interaction_energy(
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
) -> f64 {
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
    let mut energy = 0.0;
    for level in 0..dimension {
        let weight = (-beta * eigen.eigenvalues[level]).exp();
        partition += weight;
        let mut impurity_density = 0.0;
        let mut double = 0.0;
        for basis in 0..dimension {
            let probability = eigen.eigenvectors[(basis, level)].powi(2);
            impurity_density += probability * (occupied(basis, 0) + occupied(basis, 1)) as f64;
            double += probability * (occupied(basis, 0) * occupied(basis, 1)) as f64;
        }
        energy += weight * interaction * (double - 0.5 * impurity_density);
    }
    energy / partition
}

fn assert_matches(exact: f64, measured: f64, label: &str) {
    assert!(
        (measured - exact).abs() < 0.02,
        "{label}: measured {measured} vs exact {exact}"
    );
}

#[test]
fn atomic_limit_interaction_energy_matches_ed() {
    let (beta, interaction, impurity_energy) = (1.0, 0.5, -0.25);
    let exact = exact_interaction_energy(beta, interaction, impurity_energy, &[]);
    let results = run(
        &params(beta, interaction, impurity_energy, &[]),
        2026,
        50_000,
    );
    assert_matches(
        exact,
        signed(&results, "CauxInteractionEnergySigned"),
        "atomic limit",
    );
    let sign = results.get("CauxAverageSign").expect("sign").mean;
    assert!(sign > 0.5, "atomic-limit average sign {sign}");
}

#[test]
fn one_bath_level_interaction_energy_matches_ed() {
    let (beta, interaction, impurity_energy) = (1.0, 0.5, -0.25);
    let bath = [(0.0, 0.25)];
    let exact = exact_interaction_energy(beta, interaction, impurity_energy, &bath);
    let results = run(
        &params(beta, interaction, impurity_energy, &bath),
        0xCA0,
        50_000,
    );
    assert_matches(
        exact,
        signed(&results, "CauxInteractionEnergySigned"),
        "one bath level",
    );
    let sign = results.get("CauxAverageSign").expect("sign").mean;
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
    let results = run(
        &params(beta, interaction, impurity_energy, &bath),
        0x6EE,
        50_000,
    );
    let array = results.get_array("CauxGreen").expect("CauxGreen");
    assert_eq!(array.elements.len(), points);
    let sign = results.get("CauxAverageSign").expect("sign").mean;
    for (index, &exact) in exact.iter().enumerate() {
        let measured = array.elements[index].mean / sign;
        // CT-AUX uses the paper convention G(0^+) = 1 - <n>, the negative of
        // the ED convention -<T d d^dag>.
        assert!(
            (measured + exact).abs() < 0.02,
            "tau[{index}] measured {measured} vs -ED {exact}"
        );
    }
}

#[test]
fn same_seed_is_bitwise_reproducible() {
    let params = params(1.0, 0.5, -0.25, &[(0.0, 0.25)]);
    let config = RunConfig {
        thermalization_sweeps: 100,
        measurement_sweeps: 500,
        binsize: 25,
        base_seed: 77,
        ..Default::default()
    };
    let first = Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<CauxSiam>(&params);
    let second = Scheduler::new(RayonBackend::new(1), config).run_one::<CauxSiam>(&params);
    for name in [
        "CauxAverageSign",
        "CauxExpansionOrder",
        "CauxInteractionEnergySigned",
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
    let mut bad = params(1.0, 0.5, -0.25, &[]);
    bad.set("U", 0.0);
    assert!(CauxSiam::from_params(&bad, &mut rng).is_err());
    bad = params(1.0, 0.5, -0.25, &[]);
    bad.set("K", 0.0);
    assert!(CauxSiam::from_params(&bad, &mut rng).is_err());
    bad = params(-1.0, 0.5, -0.25, &[]);
    assert!(CauxSiam::from_params(&bad, &mut rng).is_err());
    bad = params(1.0, 0.5, -0.25, &[]);
    bad.set("bath_energies", "0.0");
    bad.set("bath_couplings", "0.1,0.2");
    assert!(CauxSiam::from_params(&bad, &mut rng).is_err());
}
