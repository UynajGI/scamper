//! Lattice CT-AUX validation against exact diagonalization of the Hubbard
//! chain and ring with centered Hubbard interaction.
//!
//! Eq. (86) gives the interaction energy per site:
//! `(K - <k>) / (beta N) = U <n_up n_down - (n_up+n_down)/2>`.

use carlo_rs::{FromParams, Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::fermion::ctaux::EqualTimeGreenError;
use qmc_rs::fermion::{CtauxHubbard, HubbardModel, LatticeAuxSampler};
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn params(sites: usize, beta: f64, interaction: f64) -> Params {
    let mut params = Params::new();
    params.set("beta", beta);
    params.set("U", interaction);
    params.set("t", 1.0);
    params.set("mu", 0.0);
    params.set("proposals_per_sweep", 16);
    params.set("topology", "chain");
    params.set("L", sites);
    params.set("pbc", false);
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
    Scheduler::new(RayonBackend::new(1), config).run_one::<CtauxHubbard>(params)
}

fn signed(results: &Results, name: &str) -> f64 {
    results.get(name).expect("signed observable").mean
        / results.get("CtauxAverageSign").expect("average sign").mean
}

fn exact_interaction_per_site(sites: usize, beta: f64, interaction: f64) -> f64 {
    let edges: Vec<_> = (1..sites).map(|i| (i - 1, i)).collect();
    exact_thermal(sites, &edges, beta, 1.0, interaction, 0.0).interaction_energy - interaction / 4.0
}

#[test]
fn adapter_preserves_centered_chemical_potential() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
    for mu in [0.0, -0.375] {
        let mut input = params(2, 1.0, 2.0);
        input.set("mu", mu);
        let adapter = CtauxHubbard::from_params(&input, &mut rng).unwrap();
        assert_eq!(adapter.sampler().model().chemical_potential(), mu);
    }
}

#[test]
fn nonempty_sweep_still_makes_one_proposal() {
    let model =
        HubbardModel::new(CsrGraph::chain(2, false).unwrap(), 1.0, 2.0, 0.0, 1.0, 2).unwrap();
    let mut sampler = LatticeAuxSampler::new(model, 2.0, 1).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
    for _ in 0..128 {
        if sampler.order() > 0 {
            break;
        }
        sampler.sweep(&mut rng);
    }
    assert_eq!(sampler.order(), 1);
    assert_eq!(sampler.sweep(&mut rng).proposed, 1);
}

#[test]
fn two_site_half_filled_chain_matches_ed() {
    let (sites, beta, interaction) = (2, 1.0, 0.5);
    let exact = exact_interaction_per_site(sites, beta, interaction);
    let results = run(&params(sites, beta, interaction), 2026, 20_000);
    let measured = signed(&results, "CtauxInteractionEnergySigned");
    assert!(
        (measured - exact).abs() < 0.02,
        "interaction {measured} vs exact {exact}"
    );
    let sign = results.get("CtauxAverageSign").expect("sign").mean;
    assert!(sign > 0.5, "average sign {sign}");
}

#[test]
fn four_site_half_filled_chain_matches_ed() {
    let (sites, beta, interaction) = (4, 1.0, 0.5);
    let exact = exact_interaction_per_site(sites, beta, interaction);
    let results = run(&params(sites, beta, interaction), 0xCA4, 20_000);
    let measured = signed(&results, "CtauxInteractionEnergySigned");
    assert!(
        (measured - exact).abs() < 0.04,
        "interaction {measured} vs exact {exact}"
    );
    let sign = results.get("CtauxAverageSign").expect("sign").mean;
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
        Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<CtauxHubbard>(&params);
    let second = Scheduler::new(RayonBackend::new(1), config).run_one::<CtauxHubbard>(&params);
    for name in [
        "CtauxAverageSign",
        "CtauxExpansionOrder",
        "CtauxInteractionEnergySigned",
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
fn equal_time_green_checks_spin_before_and_after_insertion() {
    let model =
        HubbardModel::new(CsrGraph::chain(2, false).unwrap(), 1.0, 2.0, 0.0, 1.0, 2).unwrap();
    let mut sampler = LatticeAuxSampler::new(model, 2.0, 1).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
    let check_spins = |sampler: &LatticeAuxSampler| {
        for spin in i8::MIN..=i8::MAX {
            match spin {
                -1 | 1 => assert!(sampler.equal_time_green(spin).is_ok()),
                _ => assert_eq!(
                    sampler.equal_time_green(spin).unwrap_err(),
                    EqualTimeGreenError::InvalidSpin(spin)
                ),
            }
        }
    };
    check_spins(&sampler);
    for _ in 0..128 {
        if sampler.sweep(&mut rng).order > 0 {
            break;
        }
    }
    assert_eq!(sampler.order(), 1);
    check_spins(&sampler);
}

#[test]
fn finite_positive_k_must_give_finite_auxiliary_factors() {
    // cosh(gamma) = 1 + 2/K. At the second K only exp(gamma) overflows.
    let sampler = |k| {
        let model =
            HubbardModel::new(CsrGraph::chain(2, false).unwrap(), 1.0, 2.0, 0.0, 1.0, 2).unwrap();
        LatticeAuxSampler::new(model, k, 1)
    };
    for k in [1e-308, 1.5e-308] {
        let error = sampler(k).unwrap_err();
        assert!(error.contains("gamma"), "{error}");
    }
    assert!(sampler(3e-308).is_ok());
}

#[test]
fn invalid_parameters_are_rejected() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    let mut bad = params(2, 1.0, 0.0);
    assert!(CtauxHubbard::from_params(&bad, &mut rng).is_err());
    bad = params(2, -1.0, 0.5);
    assert!(CtauxHubbard::from_params(&bad, &mut rng).is_err());
    bad = params(2, 1.0, 0.5);
    bad.set("K", 0.0);
    assert!(CtauxHubbard::from_params(&bad, &mut rng).is_err());
    bad = params(2, 1.0, 0.5);
    bad.set("proposals_per_sweep", 0);
    assert!(CtauxHubbard::from_params(&bad, &mut rng).is_err());
}

fn ring_edges(sites: usize) -> Vec<(usize, usize)> {
    (0..sites).map(|site| (site, (site + 1) % sites)).collect()
}

#[derive(Debug, Clone, Copy)]
struct ExactThermal {
    density: f64,
    double_occupancy: f64,
    kinetic_energy: f64,
    interaction_energy: f64,
    total_energy: f64,
}

/// Thermal expectation values in the full `2^(2N)` Fock space for
/// `H = -t sum_<ij>,s c^dag c - mu N + U sum_i (n_up - 1/2)(n_down - 1/2)`.
fn exact_thermal(
    sites: usize,
    edges: &[(usize, usize)],
    beta: f64,
    hopping: f64,
    interaction: f64,
    chemical_potential: f64,
) -> ExactThermal {
    let orbitals = 2 * sites;
    let dimension = 1 << orbitals;
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        let mut diagonal = -chemical_potential
            * (0..orbitals)
                .map(|orbital| occupied(basis, orbital) as f64)
                .sum::<f64>();
        for site in 0..sites {
            let up = occupied(basis, 2 * site) as f64;
            let down = occupied(basis, 2 * site + 1) as f64;
            diagonal += interaction * (up - 0.5) * (down - 0.5);
        }
        hamiltonian[(basis, basis)] = diagonal;
        for &(a, b) in edges {
            for spin in 0..2 {
                let left = 2 * a + spin;
                let right = 2 * b + spin;
                if occupied(basis, left) != occupied(basis, right) {
                    let (low, high) = if left < right {
                        (left, right)
                    } else {
                        (right, left)
                    };
                    let between = (low + 1..high)
                        .filter(|&orbital| occupied(basis, orbital) == 1)
                        .count();
                    let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                    let flipped = basis ^ (1 << left) ^ (1 << right);
                    hamiltonian[(basis, flipped)] += -hopping * sign;
                }
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let mut partition = 0.0;
    let mut density = 0.0;
    let mut double_occupancy = 0.0;
    let mut total_energy = 0.0;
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
        double_occupancy += weight * state_double / sites as f64;
        total_energy += weight * eigen.eigenvalues[level] / sites as f64;
    }
    let density = density / partition;
    let double_occupancy = double_occupancy / partition;
    let total_energy = total_energy / partition;
    let interaction_energy = interaction * (double_occupancy - 0.5 * density + 0.25);
    let kinetic_energy = total_energy + chemical_potential * density - interaction_energy;
    ExactThermal {
        density,
        double_occupancy,
        kinetic_energy,
        interaction_energy,
        total_energy,
    }
}

#[test]
fn atomic_green_and_thermal_trace_match_closed_forms() {
    let mu: f64 = 0.3;
    let one = (mu + 1.0).exp();
    let two = (2.0 * mu).exp();
    let z = 1.0 + 2.0 * one + two;
    let exact = exact_thermal(2, &[(0, 1)], 1.0, 0.0, 2.0, mu);
    assert!((exact.density - 2.0 * (one + two) / z).abs() < 1e-12);
    assert!((exact.double_occupancy - two / z).abs() < 1e-12);

    let model =
        HubbardModel::new(CsrGraph::chain(2, false).unwrap(), 0.0, 2.0, mu, 1.0, 2).unwrap();
    let mut sampler = LatticeAuxSampler::new(model, 2.0, 1).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
    let gamma = 2.0_f64.acosh();
    let mut max_order = 0;
    for _ in 0..64 {
        max_order = max_order.max(sampler.order());
        for spin in [-1, 1] {
            let g = sampler.equal_time_green(spin).unwrap();
            for i in 0..2 {
                let field: f64 = sampler
                    .vertices()
                    .iter()
                    .filter(|v| v.site == i)
                    .map(|v| f64::from(v.spin * spin))
                    .sum();
                let expected = 1.0 / (1.0 + (mu + gamma * field).exp());
                assert!((g[(i, i)] - expected).abs() < 1e-10);
                assert!(g[(i, 1 - i)].abs() < 1e-12);
            }
        }
        sampler.sweep(&mut rng);
    }
    assert!(max_order >= 2);
}

#[test]
fn interacting_dimer_ed_matches_known_spectrum() {
    // beta = t = 1, U = 2, mu = 0. The centered dimer has energies
    // ±U/2 (three each), ±t (four each) and ±sqrt((U/2)^2 + 4t^2).
    let exact = exact_thermal(2, &[(0, 1)], 1.0, 1.0, 2.0, 0.0);
    let levels = [(1.0_f64, 7.0), (5.0_f64.sqrt(), 1.0)];
    let z = levels.iter().map(|(e, g)| g * e.cosh()).sum::<f64>();
    let energy = -levels.iter().map(|(e, g)| g * e * e.sinh()).sum::<f64>() / (2.0 * z);
    assert!((exact.density - 1.0).abs() < 1e-12);
    assert!((exact.total_energy - energy).abs() < 1e-12);
}

#[test]
fn empty_configuration_matches_free_dimer_ed() {
    let model =
        HubbardModel::new(CsrGraph::chain(2, false).unwrap(), 1.0, 2.0, 0.3, 1.0, 2).unwrap();
    let obs = LatticeAuxSampler::new(model, 2.0, 1)
        .unwrap()
        .observables()
        .unwrap();
    let free = exact_thermal(2, &[(0, 1)], 1.0, 1.0, 0.0, 0.3);
    assert!((obs.density - free.density).abs() < 1e-12);
    assert!((obs.double_occupancy - free.double_occupancy).abs() < 1e-12);
    assert!((obs.kinetic_energy - free.kinetic_energy).abs() < 1e-12);
    let interaction = 2.0 * (free.double_occupancy - 0.5 * free.density + 0.25);
    assert!((obs.interaction_energy - interaction).abs() < 1e-12);
    assert!((obs.total_energy - free.total_energy - interaction).abs() < 1e-12);
}

// Estimate the error of a signed ratio from equal-sized block residuals.
fn compare_ed(sites: usize, beta: f64, t: f64, u: f64, mu: f64, k: f64, seed: u64) {
    let edges = if sites == 2 {
        vec![(0, 1)]
    } else {
        ring_edges(sites)
    };
    let ed = exact_thermal(sites, &edges, beta, t, u, mu);
    let model = HubbardModel::new(
        CsrGraph::chain(sites, sites > 2).unwrap(),
        t,
        u,
        mu,
        beta,
        2,
    )
    .unwrap();
    let mut sampler = LatticeAuxSampler::new(model, k, 8).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    for _ in 0..1000 {
        sampler.sweep(&mut rng);
    }
    let mut blocks = [[0.0; 8]; 40];
    for block in &mut blocks {
        for _ in 0..200 {
            let r = sampler.sweep(&mut rng);
            let o = sampler.observables().unwrap();
            for (sum, x) in block.iter_mut().zip([
                1.0,
                r.order as f64,
                o.density,
                o.double_occupancy,
                o.kinetic_energy,
                o.interaction_energy,
                o.total_energy,
                r.interaction_energy,
            ]) {
                *sum += r.sign * x;
            }
        }
    }
    let sign: f64 = blocks.iter().map(|b| b[0]).sum();
    assert!(sign > 0.0);
    if mu == 0.0 {
        assert_eq!(sign, 8000.0);
    }
    let gull = ed.interaction_energy - u / 4.0;
    let targets = [
        ("order", k - beta * sites as f64 * gull),
        ("density", ed.density),
        ("double", ed.double_occupancy),
        ("kinetic", ed.kinetic_energy),
        ("interaction", ed.interaction_energy),
        ("total", ed.total_energy),
        ("order interaction", gull),
    ];
    let n = blocks.len() as f64;
    for (i, (name, target)) in targets.into_iter().enumerate() {
        let mean = blocks.iter().map(|b| b[i + 1]).sum::<f64>() / sign;
        let variance = blocks
            .iter()
            .map(|b| (b[i + 1] - mean * b[0]).powi(2))
            .sum::<f64>()
            * n
            / (n - 1.0);
        let stderr = variance.sqrt() / sign;
        assert!(
            (mean - target).abs() <= 4.0 * stderr + 1e-9,
            "{name} U={u} beta={beta} mu={mu} sign={}: {mean} +/- {stderr} vs {target}",
            sign / 8000.0
        );
    }
}

#[test]
fn release_ctaux_ed_diagnostics() {
    if cfg!(debug_assertions) || std::env::var("QMC_CTAUX_ED").as_deref() != Ok("1") {
        return;
    }
    compare_ed(4, 2.0, 1.0, 1e-6, 0.0, 8.0, 3);
    compare_ed(2, 1.0, 0.0, 2.0, 0.3, 2.0, 11);
    for u in [1.0, 2.0, 4.0] {
        for beta in [2.0, 4.0] {
            compare_ed(
                4,
                beta,
                1.0,
                u,
                0.0,
                8.0,
                2026 + 10 * u as u64 + beta as u64,
            );
        }
    }
    compare_ed(4, 6.0, 1.0, 2.0, 1.0, 16.0, 32);
}
