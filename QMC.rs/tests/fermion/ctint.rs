//! Lattice CT-INT validation against exact diagonalization of the Hubbard
//! chain at half filling.
//!
//! The estimator is the expansion order:
//! `<n> = beta U <sum_i n_i_up n_i_down>`, so the sign-corrected
//! `CtintExpansionOrder / (beta U sites)` is the double occupancy per site.

use carlo_rs::{FromParams, Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::fermion::CtintHubbard;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn params(sites: usize, beta: f64, interaction: f64) -> Params {
    let mut params = Params::new();
    params.set("beta", beta);
    params.set("U", interaction);
    params.set("t", 1.0);
    // Half filling for H = ... + U n n is mu = U/2.
    params.set("mu", 0.5 * interaction);
    params.set("proposals_per_sweep", 16);
    params.set("topology", "chain");
    params.set("L", sites);
    params.set("pbc", false);
    params
}

fn run(params: &Params, seed: u64, measurements: u64) -> Results {
    let config = RunConfig {
        thermalization_sweeps: 500,
        measurement_sweeps: measurements,
        binsize: 100,
        base_seed: seed,
        ..Default::default()
    };
    Scheduler::new(RayonBackend::new(1), config).run_one::<CtintHubbard>(params)
}

fn signed(results: &Results, name: &str) -> f64 {
    results.get(name).expect("signed observable").mean
        / results.get("CtintAverageSign").expect("average sign").mean
}

/// Exact total density per site and double occupancy per site for an open
/// Hubbard chain. `mu` is the bare chemical potential in `U n n`; the ED
/// shifts by `U/2` to match the CT-INT model at half filling.
pub(crate) fn exact_hubbard(
    sites: usize,
    beta: f64,
    hopping: f64,
    interaction: f64,
    mu: f64,
) -> (f64, f64) {
    let orbitals = 2 * sites;
    let dimension = 1 << orbitals;
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let effective_mu = mu + 0.5 * interaction;
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        let mut diagonal = -effective_mu
            * (0..orbitals)
                .map(|orbital| occupied(basis, orbital) as f64)
                .sum::<f64>();
        for site in 0..sites {
            diagonal +=
                interaction * (occupied(basis, 2 * site) * occupied(basis, 2 * site + 1)) as f64;
        }
        hamiltonian[(basis, basis)] = diagonal;
        for site in 0..sites.saturating_sub(1) {
            for spin in 0..2 {
                let left = 2 * site + spin;
                let right = 2 * (site + 1) + spin;
                if occupied(basis, left) != occupied(basis, right) {
                    let flipped = basis ^ (1 << left) ^ (1 << right);
                    let between = ((left + 1)..right)
                        .filter(|&orbital| occupied(basis, orbital) == 1)
                        .count();
                    let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                    hamiltonian[(basis, flipped)] += -hopping * sign;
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
        let mut state_density = 0.0;
        let mut state_double = 0.0;
        for basis in 0..dimension {
            let probability = eigen.eigenvectors[(basis, level)].powi(2);
            state_density += probability
                * (0..orbitals)
                    .map(|orbital| occupied(basis, orbital) as f64)
                    .sum::<f64>();
            state_double += probability
                * (0..sites)
                    .map(|site| (occupied(basis, 2 * site) * occupied(basis, 2 * site + 1)) as f64)
                    .sum::<f64>();
        }
        density += weight * state_density / sites as f64;
        double += weight * state_double / sites as f64;
    }
    (density / partition, double / partition)
}

#[test]
fn two_site_half_filled_chain_matches_ed() {
    let (sites, beta, interaction) = (2, 1.0, 0.5);
    let (_, exact_double) = exact_hubbard(sites, beta, 1.0, interaction, 0.0);
    let results = run(&params(sites, beta, interaction), 2026, 20_000);
    let measured = signed(&results, "CtintDoubleOccupancySigned");
    assert!(
        (measured - exact_double).abs() < 0.02,
        "double {measured} vs exact {exact_double}"
    );
    let sign = results.get("CtintAverageSign").expect("sign").mean;
    assert!(sign > 0.5, "average sign {sign}");
}

#[test]
fn four_site_half_filled_chain_matches_ed() {
    let (sites, beta, interaction) = (4, 1.0, 0.5);
    let (_, exact_double) = exact_hubbard(sites, beta, 1.0, interaction, 0.0);
    let results = run(&params(sites, beta, interaction), 0xC7, 20_000);
    let measured = signed(&results, "CtintDoubleOccupancySigned");
    assert!(
        (measured - exact_double).abs() < 0.04,
        "double {measured} vs exact {exact_double}"
    );
    let sign = results.get("CtintAverageSign").expect("sign").mean;
    assert!(sign > 0.1, "average sign {sign}");
}

#[test]
fn same_seed_is_bitwise_reproducible() {
    let params = params(2, 1.0, 0.5);
    let config = RunConfig {
        thermalization_sweeps: 100,
        measurement_sweeps: 500,
        binsize: 25,
        base_seed: 77,
        ..Default::default()
    };
    let first =
        Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<CtintHubbard>(&params);
    let second = Scheduler::new(RayonBackend::new(1), config).run_one::<CtintHubbard>(&params);
    for name in [
        "CtintAverageSign",
        "CtintExpansionOrder",
        "CtintDoubleOccupancySigned",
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
    let mut bad = params(2, 1.0, 0.0);
    assert!(CtintHubbard::from_params(&bad, &mut rng).is_err());
    bad = params(2, -1.0, 0.5);
    assert!(CtintHubbard::from_params(&bad, &mut rng).is_err());
    bad = params(2, 1.0, 0.5);
    bad.set("proposals_per_sweep", 0);
    assert!(CtintHubbard::from_params(&bad, &mut rng).is_err());
}
