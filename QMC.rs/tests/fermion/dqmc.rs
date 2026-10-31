//! DQMC validation against exact diagonalization of the two-site Hubbard
//! model at half filling.

use carlo_rs::{FromParams, Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::fermion::{DqmcHubbard, HubbardModel};
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn params(beta: f64, interaction: f64, slices: usize) -> Params {
    params_for_sites(2, beta, interaction, slices)
}

fn params_for_sites(sites: usize, beta: f64, interaction: f64, slices: usize) -> Params {
    let mut params = Params::new();
    params.set("beta", beta);
    params.set("U", interaction);
    params.set("t", 1.0);
    params.set("mu", 0.0);
    params.set("slices", slices);
    params.set("topology", "chain");
    params.set("L", sites);
    params.set("pbc", false);
    params
}

fn run(params: &Params, seed: u64, measurements: u64) -> Results {
    let config = RunConfig {
        thermalization_sweeps: 500,
        measurement_sweeps: measurements,
        binsize: 25,
        base_seed: seed,
        ..Default::default()
    };
    Scheduler::new(RayonBackend::new(1), config).run_one::<DqmcHubbard>(params)
}

fn signed(results: &Results, name: &str) -> f64 {
    results.get(name).expect("signed observable").mean
        / results.get("DqmcAverageSign").expect("average sign").mean
}

/// Exact density, double occupancy, and energy per site for an open Hubbard
/// chain in the shifted `U (n - 1/2)^2` convention used by the sampler.
fn exact_spectrum(
    sites: usize,
    hopping: f64,
    interaction: f64,
    mu: f64,
) -> (Vec<f64>, DMatrix<f64>) {
    let orbitals = 2 * sites;
    let dimension = 1 << orbitals;
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    // The DQMC model uses U (n - 1/2)(n - 1/2); in the U n n form this is an
    // effective chemical potential mu + U/2.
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
    (
        eigen.eigenvalues.iter().copied().collect(),
        eigen.eigenvectors,
    )
}

fn exact_hubbard(
    sites: usize,
    beta: f64,
    hopping: f64,
    interaction: f64,
    mu: f64,
) -> (f64, f64, f64) {
    let orbitals = 2 * sites;
    let dimension = 1 << orbitals;
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let (eigenvalues, eigenvectors) = exact_spectrum(sites, hopping, interaction, mu);
    let mut partition = 0.0;
    let mut density = 0.0;
    let mut double = 0.0;
    let mut energy = 0.0;
    for level in 0..dimension {
        let weight = (-beta * eigenvalues[level]).exp();
        partition += weight;
        // H_DQMC = H_ED + (U/4) sites.
        energy += weight * (eigenvalues[level] + 0.25 * interaction * sites as f64);
        let mut state_density = 0.0;
        let mut state_double = 0.0;
        for basis in 0..dimension {
            let probability = eigenvectors[(basis, level)].powi(2);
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
    (
        density / partition,
        double / partition,
        energy / partition / sites as f64,
    )
}

/// Exact equal-time `Re <c^dag_a c_b>` for one spin (`spin` is 0 or 1).
#[allow(clippy::too_many_arguments)]
fn exact_green(
    sites: usize,
    beta: f64,
    hopping: f64,
    interaction: f64,
    mu: f64,
    spin: usize,
    site_a: usize,
    site_b: usize,
) -> f64 {
    let dimension = 1 << (2 * sites);
    let (eigenvalues, eigenvectors) = exact_spectrum(sites, hopping, interaction, mu);
    let orbital_a = 2 * site_a + spin;
    let orbital_b = 2 * site_b + spin;
    let parity = |state: usize, orbital: usize| -> f64 {
        let below = state & ((1usize << orbital) - 1);
        if below.count_ones().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    };
    let mut partition = 0.0;
    let mut value = 0.0;
    for level in 0..dimension {
        let weight = (-beta * eigenvalues[level]).exp();
        partition += weight;
        let mut element = 0.0;
        for basis in 0..dimension {
            if (basis >> orbital_b) & 1 == 0 || (basis >> orbital_a) & 1 == 1 {
                continue;
            }
            let after_b = basis & !(1usize << orbital_b);
            let flipped = after_b | (1usize << orbital_a);
            let sign = parity(basis, orbital_b) * parity(after_b, orbital_a);
            element += sign * eigenvectors[(flipped, level)] * eigenvectors[(basis, level)];
        }
        value += weight * element;
    }
    value / partition
}

#[test]
fn noninteracting_energy_matches_analytic() {
    let beta = 2.0;
    let model = HubbardModel::new(
        CsrGraph::chain(2, false).expect("graph"),
        1.0,
        0.0,
        0.0,
        beta,
        8,
    )
    .expect("model");
    let fields = vec![1i8; model.field_count()];
    let observables = model.observables(&fields).expect("observables");
    // Dimer eigenvalues -/+1: per-spin kinetic is -tanh(beta/2), both spins
    // over two sites give -tanh(beta/2) per site.
    let expected = -(0.5 * beta).tanh();
    assert!(
        (observables.energy - expected).abs() < 1e-10,
        "energy {} vs analytic {expected}",
        observables.energy
    );
    assert!((observables.density - 1.0).abs() < 1e-10);
}

#[test]
fn low_temperature_dimer_matches_ed() {
    let (beta, interaction) = (8.0, 1.0);
    let (exact_density, exact_double, exact_energy) = exact_hubbard(2, beta, 1.0, interaction, 0.0);
    let mut run_params = params(beta, interaction, 32);
    run_params.set("stabilize", true);
    let results = run(&run_params, 0xBEE, 6_000);
    let density = signed(&results, "DqmcDensitySigned");
    let double = signed(&results, "DqmcDoubleOccupancySigned");
    let energy = signed(&results, "DqmcEnergySigned");
    assert!(
        (density - exact_density).abs() < 0.04,
        "density {density} vs exact {exact_density}"
    );
    assert!(
        (double - exact_double).abs() < 0.04,
        "double {double} vs exact {exact_double}"
    );
    assert!(
        (energy - exact_energy).abs() < 0.05,
        "energy {energy} vs exact {exact_energy}"
    );
    let sign = results.get("DqmcAverageSign").expect("sign").mean;
    assert!(sign.abs() > 0.4, "average sign {sign}");
}

#[test]
fn noninteracting_limit_matches_ed() {
    let (beta, interaction) = (2.0, 0.0);
    let (exact_density, exact_double, exact_energy) = exact_hubbard(2, beta, 1.0, interaction, 0.0);
    let results = run(&params(beta, interaction, 8), 2026, 2_000);
    let density = signed(&results, "DqmcDensitySigned");
    let double = signed(&results, "DqmcDoubleOccupancySigned");
    let energy = signed(&results, "DqmcEnergySigned");
    assert!(
        (density - exact_density).abs() < 0.02,
        "density {density} vs exact {exact_density}"
    );
    assert!(
        (double - exact_double).abs() < 0.02,
        "double {double} vs exact {exact_double}"
    );
    assert!(
        (energy - exact_energy).abs() < 0.02,
        "energy {energy} vs exact {exact_energy}"
    );
}

#[test]
fn interacting_half_filled_dimer_matches_ed() {
    let (beta, interaction) = (2.0, 1.0);
    let (exact_density, exact_double, exact_energy) = exact_hubbard(2, beta, 1.0, interaction, 0.0);
    let results = run(&params(beta, interaction, 16), 0xD0C, 4_000);
    let density = signed(&results, "DqmcDensitySigned");
    let double = signed(&results, "DqmcDoubleOccupancySigned");
    let energy = signed(&results, "DqmcEnergySigned");
    assert!(
        (density - exact_density).abs() < 0.03,
        "density {density} vs exact {exact_density}"
    );
    assert!(
        (double - exact_double).abs() < 0.03,
        "double {double} vs exact {exact_double}"
    );
    assert!(
        (energy - exact_energy).abs() < 0.03,
        "energy {energy} vs exact {exact_energy}"
    );
    let sign = results.get("DqmcAverageSign").expect("sign").mean;
    assert!(sign.abs() > 0.5, "average sign {sign}");
}

#[test]
fn equal_time_green_matches_ed() {
    let (beta, interaction) = (2.0, 1.0);
    let exact = exact_green(2, beta, 1.0, interaction, 0.0, 0, 0, 1);
    let mut run_params = params(beta, interaction, 16);
    run_params.set("green_a", 0usize);
    run_params.set("green_b", 1usize);
    run_params.set("green_spin", 1.0f64);
    let results = run(&run_params, 0x6EEE, 3_000);
    let green = signed(&results, "DqmcGreenCorrelationSigned");
    assert!(
        (green - exact).abs() < 0.04,
        "green {green} vs exact {exact}"
    );
}

#[test]
fn four_site_half_filled_chain_matches_ed() {
    let sites = 4;
    let (beta, interaction) = (2.0, 1.0);
    let (exact_density, exact_double, exact_energy) =
        exact_hubbard(sites, beta, 1.0, interaction, 0.0);
    let results = run(&params_for_sites(sites, beta, interaction, 16), 0x4517, 800);
    let density = signed(&results, "DqmcDensitySigned");
    let double = signed(&results, "DqmcDoubleOccupancySigned");
    let energy = signed(&results, "DqmcEnergySigned");
    assert!(
        (density - exact_density).abs() < 0.05,
        "density {density} vs exact {exact_density}"
    );
    assert!(
        (double - exact_double).abs() < 0.05,
        "double {double} vs exact {exact_double}"
    );
    assert!(
        (energy - exact_energy).abs() < 0.08,
        "energy {energy} vs exact {exact_energy}"
    );
    let sign = results.get("DqmcAverageSign").expect("sign").mean;
    assert!(sign.abs() > 0.5, "average sign {sign}");
}

#[test]
fn same_seed_is_bitwise_reproducible() {
    let params = params(2.0, 1.0, 8);
    let config = RunConfig {
        thermalization_sweeps: 100,
        measurement_sweeps: 300,
        binsize: 25,
        base_seed: 77,
        ..Default::default()
    };
    let first =
        Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<DqmcHubbard>(&params);
    let second = Scheduler::new(RayonBackend::new(1), config).run_one::<DqmcHubbard>(&params);
    for name in [
        "DqmcAverageSign",
        "DqmcDensitySigned",
        "DqmcDoubleOccupancySigned",
        "DqmcEnergySigned",
    ] {
        let left = first.get(name).expect("first");
        let right = second.get(name).expect("second");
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
    let mut bad = params(2.0, 1.0, 8);
    bad.set("U", -0.5);
    assert!(DqmcHubbard::from_params(&bad, &mut rng).is_err());
    bad = params(-1.0, 1.0, 8);
    assert!(DqmcHubbard::from_params(&bad, &mut rng).is_err());
    bad = params(2.0, 1.0, 1);
    assert!(DqmcHubbard::from_params(&bad, &mut rng).is_err());
}
