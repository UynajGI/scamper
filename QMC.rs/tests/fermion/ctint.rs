//! Lattice CT-INT validation against exact diagonalization of the Hubbard
//! chain at half filling.
//!
//! The estimator is the expansion order:
//! `<n> = beta U <sum_i n_i_up n_i_down>`, so the sign-corrected
//! `CtintExpansionOrder / (beta U sites)` is the double occupancy per site.

use carlo_rs::{FromParams, Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::fermion::{CtintHubbard, CtintLatticeSampler, HubbardModel};
use qmc_rs::graph::{CsrGraph, EdgeSpec};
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

// ---------------------------------------------------------------------------
// Anchors for the lattice sampler: free limit, atomic limit, a four-site ring
// against exact diagonalization, and the average sign.
//
// The sampler expands the *bare* `U n_up n_down` interaction, so throughout
// this section `mu` is the chemical potential of
// `H = -t sum_<xy>,s (c^dag c + h.c.) - mu N + U sum_x n_x_up n_x_down`
// and half filling is `mu = U / 2`, not `mu = 0`. Physical expectation values
// are the sign reweighted ones `<sign O> / <sign>`.
// ---------------------------------------------------------------------------

/// Edges of a one-dimensional ring. Two sites share a single bond, longer
/// rings close the chain into a cycle.
fn ring_edges(sites: usize) -> Vec<(usize, usize)> {
    let mut edges: Vec<(usize, usize)> = (0..sites - 1).map(|site| (site, site + 1)).collect();
    if sites > 2 {
        edges.push((0, sites - 1));
    }
    edges
}

fn edge_string(edges: &[(usize, usize)]) -> String {
    edges
        .iter()
        .map(|(source, target)| format!("{source}-{target}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn ring_params(sites: usize, beta: f64, interaction: f64, mu: f64) -> Params {
    let mut params = Params::new();
    params.set("beta", beta);
    params.set("U", interaction);
    params.set("t", 1.0);
    params.set("mu", mu);
    params.set("proposals_per_sweep", 16);
    params.set("topology", "edges");
    params.set("n_sites", sites);
    params.set("edges", edge_string(&ring_edges(sites)));
    params
}

fn ring_model(sites: usize, hopping: f64, interaction: f64, mu: f64, beta: f64) -> HubbardModel {
    let specs = ring_edges(sites)
        .into_iter()
        .map(|(source, target)| EdgeSpec::new(source, target))
        .collect::<Vec<_>>();
    let graph = CsrGraph::from_edges(sites, specs).expect("ring graph");
    HubbardModel::new(graph, hopping, interaction, mu, beta, 16).expect("ring model")
}

fn run_configured(params: &Params, seed: u64, thermalization: u64, measurements: u64) -> Results {
    let config = RunConfig {
        thermalization_sweeps: thermalization,
        measurement_sweeps: measurements,
        binsize: 100,
        base_seed: seed,
        ..Default::default()
    };
    Scheduler::new(RayonBackend::new(1), config).run_one::<CtintHubbard>(params)
}

/// Sign-reweighted mean `X / S` with a propagated error bar. The bar ignores
/// the covariance between numerator and sign, so it is a lower bound; the
/// tests allow four of those bars.
fn signed_estimate(results: &Results, name: &str) -> (f64, f64) {
    let numerator = results.get(name).expect("numerator measurement");
    let sign = results.get("CtintAverageSign").expect("average sign");
    let mean = numerator.mean / sign.mean;
    let stderr = ((numerator.stderr / sign.mean).powi(2)
        + (numerator.mean * sign.stderr / sign.mean.powi(2)).powi(2))
    .sqrt();
    (mean, stderr)
}

fn z_score(measured: f64, stderr: f64, reference: f64) -> f64 {
    (measured - reference) / stderr
}

/// Block-averaged scalar estimate for the direct sampler runs.
struct BlockEstimate {
    binsize: usize,
    pending: f64,
    pending_count: usize,
    sum: f64,
    sum_squares: f64,
    bins: f64,
}

impl BlockEstimate {
    fn new(binsize: usize) -> Self {
        Self {
            binsize,
            pending: 0.0,
            pending_count: 0,
            sum: 0.0,
            sum_squares: 0.0,
            bins: 0.0,
        }
    }

    fn push(&mut self, value: f64) {
        self.pending += value;
        self.pending_count += 1;
        if self.pending_count == self.binsize {
            let mean = self.pending / self.binsize as f64;
            self.sum += mean;
            self.sum_squares += mean * mean;
            self.bins += 1.0;
            self.pending = 0.0;
            self.pending_count = 0;
        }
    }

    fn mean(&self) -> f64 {
        self.sum / self.bins
    }

    fn stderr(&self) -> f64 {
        if self.bins < 2.0 {
            return f64::INFINITY;
        }
        let variance =
            ((self.sum_squares - self.bins * self.mean().powi(2)) / (self.bins - 1.0)).max(0.0);
        (variance / self.bins).sqrt()
    }
}

/// Exact finite-temperature observables of
/// `H = -t sum_<xy>,s (c^dag c + h.c.) - mu N + U sum_x n_up n_down`,
/// total (not per site) and spin summed, from a full `2^(2 sites)` diagonalization.
pub(crate) struct ExactThermal {
    pub partition: f64,
    pub particle_number: f64,
    pub double_occupancy: f64,
    pub kinetic_energy: f64,
    pub energy: f64,
}

pub(crate) fn exact_thermal(
    sites: usize,
    edges: &[(usize, usize)],
    beta: f64,
    hopping: f64,
    interaction: f64,
    chemical_potential: f64,
) -> ExactThermal {
    let orbitals = 2 * sites;
    let dimension = 1usize << orbitals;
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        let occupation: usize = (0..orbitals).map(|orbital| occupied(basis, orbital)).sum();
        let mut diagonal = -chemical_potential * occupation as f64;
        for site in 0..sites {
            diagonal +=
                interaction * (occupied(basis, 2 * site) * occupied(basis, 2 * site + 1)) as f64;
        }
        hamiltonian[(basis, basis)] = diagonal;
        for &(source, target) in edges {
            for spin in 0..2 {
                let (left, right) = (2 * source + spin, 2 * target + spin);
                let (left, right) = if left < right {
                    (left, right)
                } else {
                    (right, left)
                };
                if occupied(basis, left) == occupied(basis, right) {
                    continue;
                }
                let flipped = basis ^ (1 << left) ^ (1 << right);
                let between = ((left + 1)..right)
                    .filter(|&orbital| occupied(basis, orbital) == 1)
                    .count();
                let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                hamiltonian[(basis, flipped)] += -hopping * sign;
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let weights: Vec<f64> = eigen
        .eigenvalues
        .iter()
        .map(|level| (-beta * level).exp())
        .collect();
    let partition: f64 = weights.iter().sum();
    let mut particle_number = 0.0;
    let mut double_occupancy = 0.0;
    let mut energy = 0.0;
    for (level, weight) in weights.iter().enumerate() {
        energy += weight * eigen.eigenvalues[level];
        let mut level_number = 0.0;
        let mut level_double = 0.0;
        for basis in 0..dimension {
            let probability = eigen.eigenvectors[(basis, level)].powi(2);
            level_number += probability
                * (0..orbitals)
                    .map(|orbital| occupied(basis, orbital))
                    .sum::<usize>() as f64;
            level_double += probability
                * (0..sites)
                    .map(|site| occupied(basis, 2 * site) * occupied(basis, 2 * site + 1))
                    .sum::<usize>() as f64;
        }
        particle_number += weight * level_number;
        double_occupancy += weight * level_double;
    }
    let energy = energy / partition;
    let particle_number = particle_number / partition;
    let double_occupancy = double_occupancy / partition;
    // `H` is the diagonal potential plus the hopping, so the kinetic energy
    // follows from the total energy without a second operator.
    let kinetic_energy =
        energy + chemical_potential * particle_number - interaction * double_occupancy;
    ExactThermal {
        partition,
        particle_number,
        double_occupancy,
        kinetic_energy,
        energy,
    }
}

/// `(N, K, E)` of the `U = 0` model, read off the free propagator.
fn free_observables(
    sites: usize,
    edges: &[(usize, usize)],
    beta: f64,
    hopping: f64,
    chemical_potential: f64,
) -> (f64, f64, f64) {
    let specs = edges
        .iter()
        .map(|&(source, target)| EdgeSpec::new(source, target))
        .collect::<Vec<_>>();
    let graph = CsrGraph::from_edges(sites, specs).expect("free graph");
    let model =
        HubbardModel::new(graph, hopping, 0.0, chemical_potential, beta, 16).expect("free model");
    let mut particle_number = 0.0;
    for site in 0..sites {
        particle_number += 2.0 * model.lattice_green_function(site, site, 0.0);
    }
    let mut kinetic_energy = 0.0;
    for edge in model.graph().edges() {
        kinetic_energy -=
            4.0 * hopping * model.lattice_green_function(edge.source, edge.target, 0.0);
    }
    let energy = kinetic_energy - chemical_potential * particle_number;
    (particle_number, kinetic_energy, energy)
}

/// Atomic-limit (`t = 0`) reference: closed-form one-site partition function
/// moments. Returns `(<order> under |weight|, P(order = 0), <N>, <D>, <E>,
/// <sign>)`, all total over `sites`, with `<sign> = (Z(U)/Z(-U))^sites`.
fn atomic_reference(
    sites: usize,
    beta: f64,
    interaction: f64,
    mu: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let one_site = |interaction: f64| -> f64 {
        1.0 + 2.0 * (beta * mu).exp() + (2.0 * beta * mu - beta * interaction).exp()
    };
    let partition = one_site(interaction);
    let negative = one_site(-interaction);
    let particle_number = sites as f64
        * (2.0 * (beta * mu).exp() + 2.0 * (2.0 * beta * mu - beta * interaction).exp())
        / partition;
    let double_occupancy = sites as f64 * (2.0 * beta * mu - beta * interaction).exp() / partition;
    let energy = -mu * particle_number + interaction * double_occupancy;
    let sign = (partition / negative).powi(sites as i32);
    // Under |weight| one site contributes `a_0 = 1` and `a_m = f^2` for
    // `m >= 1`, so `Z = (1 + f^2 (e^x - 1))^sites` with `x = beta U`.
    let occupation = 1.0 / (1.0 + (-beta * mu).exp());
    let couple = occupation * occupation;
    let exponential = (beta * interaction).exp();
    let generating = 1.0 + couple * (exponential - 1.0);
    let order = sites as f64 * beta * interaction * couple * exponential / generating;
    let empty = generating.powi(-(sites as i32));
    (
        order,
        empty,
        particle_number,
        double_occupancy,
        energy,
        sign,
    )
}

/// Free limit: for `U -> 0` the sampler never accepts a vertex, so the
/// per-configuration observables are exactly the free ones. This is a
/// zero-variance limit, so the assertion is an absolute tolerance and not a
/// z score.
#[test]
fn free_limit_reproduces_the_free_gas() {
    let sites = 4;
    let beta = 2.0;
    let (number, kinetic, energy) = free_observables(sites, &ring_edges(sites), beta, 1.0, 0.0);
    let model = ring_model(sites, 1.0, 1e-8, 0.0, beta);
    let mut sampler = CtintLatticeSampler::new(model, 16).expect("sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xF4EE);
    let samples = 20_000;
    let mut order = 0.0;
    let mut sign = 0.0;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        order += sampler.order() as f64;
        sign += sampler.sign();
    }
    let observables = sampler.observables().expect("regular configuration");
    println!(
        "free limit: N {:.8} (free {number:.8}) K {:.8} (free {kinetic:.8}) E {:.8} (free {energy:.8}) order {:.2e} sign {:.6}",
        observables.particle_number,
        observables.kinetic_energy,
        observables.energy,
        order / samples as f64,
        sign / samples as f64
    );
    assert!(
        order / (samples as f64) < 1e-2,
        "U -> 0 must not accept vertices, measured mean order {}",
        order / (samples as f64)
    );
    assert!((observables.particle_number - number).abs() < 1e-3);
    assert!((observables.kinetic_energy - kinetic).abs() < 1e-3);
    assert!((observables.energy - energy).abs() < 1e-3);
}

/// Atomic limit: `t = 0` turns the lattice into decoupled sites, whose order
/// distribution is Poisson-like with the closed-form generating function
/// `(1 + f^2 (e^{beta U} - 1))^sites`. This pins the `beta U N / (k + 1)`
/// measure factor, the equal-time branch, and the interaction estimator.
#[test]
fn atomic_limit_matches_the_closed_form() {
    let sites = 2;
    let beta = 1.0;
    let interaction = 1.0;
    let mu = 0.5 * interaction;
    let graph = CsrGraph::from_edges(sites, Vec::new()).expect("atomic graph");
    let model = HubbardModel::new(graph, 1.0, interaction, mu, beta, 16).expect("atomic model");
    let (expected_order, expected_empty, number, double, energy, expected_sign) =
        atomic_reference(sites, beta, interaction, mu);
    let mut sampler = CtintLatticeSampler::new(model, 16).expect("sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xA70);
    let mut sign = BlockEstimate::new(100);
    let mut order = BlockEstimate::new(100);
    let mut signed_number = BlockEstimate::new(100);
    let mut signed_order = BlockEstimate::new(100);
    let mut signed_energy = BlockEstimate::new(100);
    let samples = 400_000;
    let mut empty = 0.0;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        let configuration_sign = sampler.sign();
        let configuration_order = sampler.order() as f64;
        let observables = sampler.observables().expect("regular configuration");
        sign.push(configuration_sign);
        order.push(configuration_order);
        signed_number.push(configuration_sign * observables.particle_number);
        signed_order.push(configuration_sign * configuration_order);
        signed_energy.push(configuration_sign * observables.energy);
        if configuration_order == 0.0 {
            empty += 1.0;
        }
    }
    let measured_sign = sign.mean();
    let measured_number = signed_number.mean() / measured_sign;
    let measured_double = -signed_order.mean() / (beta * interaction * measured_sign);
    let double_error = ((signed_order.stderr() / (beta * interaction * measured_sign)).powi(2)
        + (signed_order.mean() * sign.stderr() / (beta * interaction * measured_sign.powi(2)))
            .powi(2))
    .sqrt();
    let measured_energy = signed_energy.mean() / measured_sign;
    println!(
        "atomic: order {:.5}+-{:.5} (exact {expected_order:.5}) sign {:.5}+-{:.5} (exact {expected_sign:.5}) empty {:.5} (exact {expected_empty:.5})",
        order.mean(),
        order.stderr(),
        measured_sign,
        sign.stderr(),
        empty / samples as f64
    );
    println!(
        "atomic: N {measured_number:.5}+-{:.5} (exact {number:.5}) D {measured_double:.5}+-{double_error:.5} (exact {double:.5}) E {measured_energy:.5}+-{:.5} (exact {energy:.5})",
        signed_number.stderr() / measured_sign,
        signed_energy.stderr() / measured_sign
    );
    assert!(
        z_score(order.mean(), order.stderr(), expected_order).abs() < 4.0,
        "order mean {} vs closed form {expected_order}",
        order.mean()
    );
    assert!(
        (empty / samples as f64 - expected_empty).abs() < 0.03 * expected_empty.max(0.05),
        "empty-configuration fraction {} vs closed form {expected_empty}",
        empty / samples as f64
    );
    assert!(z_score(measured_sign, sign.stderr(), expected_sign).abs() < 4.0);
    assert!(
        z_score(
            measured_number,
            signed_number.stderr() / measured_sign,
            number
        )
        .abs()
            < 4.0,
        "particle number {measured_number} vs exact {number}"
    );
    assert!(
        z_score(
            measured_energy,
            signed_energy.stderr() / measured_sign,
            energy
        )
        .abs()
            < 4.0,
        "energy {measured_energy} vs exact {energy}"
    );
    assert!(
        z_score(measured_double, double_error, double).abs() < 4.0,
        "double occupancy {measured_double} +- {double_error} vs closed form {double}"
    );
}

/// Four-site ring at half filling, sign reweighted, against full ED, at
/// `beta U = 0.5` and three temperatures. The bare CT-INT weights are positive
/// only at `U = 0` and the average sign falls off exponentially with
/// `beta U V`, so stronger coupling at half filling is unreachable with this
/// sampler: `U = 1, beta = 2` already has a sign of `1.9e-3` (see the ignored
/// canary below and the report).
#[test]
fn ring_matches_ed() {
    let points = [
        // (sites, beta, interaction, measurements)
        (4usize, 1.0f64, 0.5f64, 20_000u64),
        (4, 2.0, 0.25, 20_000),
        (4, 4.0, 0.125, 20_000),
    ];
    for &(sites, beta, interaction, measurements) in &points {
        let edges = ring_edges(sites);
        let mu = 0.5 * interaction;
        let exact = exact_thermal(sites, &edges, beta, 1.0, interaction, mu);
        let negative = exact_thermal(sites, &edges, beta, 1.0, -interaction, mu);
        let expected_sign = exact.partition / negative.partition;
        let results = run_configured(
            &ring_params(sites, beta, interaction, mu),
            2026 + 17 * sites as u64 + beta as u64,
            2000,
            measurements,
        );
        let sign = results.get("CtintAverageSign").expect("average sign");
        let (number, number_error) = signed_estimate(&results, "CtintParticleNumberSigned");
        let (double, double_error) = signed_estimate(&results, "CtintDoubleOccupancySigned");
        let (kinetic, kinetic_error) = signed_estimate(&results, "CtintKineticEnergySigned");
        let (energy, energy_error) = signed_estimate(&results, "CtintEnergySigned");
        println!(
            "ring {sites} sites beta {beta} U {interaction} mu {mu}: sign {:.5}+-{:.5} (exact {expected_sign:.5})",
            sign.mean, sign.stderr
        );
        println!(
            "  N {number:.5}+-{number_error:.5} (exact {:.5})  D/site {double:.5}+-{double_error:.5} (exact {:.5})  K {kinetic:.5}+-{kinetic_error:.5} (exact {:.5})  E {energy:.5}+-{energy_error:.5} (exact {:.5})",
            exact.particle_number,
            exact.double_occupancy / sites as f64,
            exact.kinetic_energy,
            exact.energy
        );
        assert!(
            sign.mean > 0.2,
            "the reweighted estimators need a sign above 0.2, measured {}",
            sign.mean
        );
        let z_sign = z_score(sign.mean, sign.stderr, expected_sign);
        let z_number = z_score(number, number_error, exact.particle_number);
        let z_double = z_score(double, double_error, exact.double_occupancy / sites as f64);
        let z_kinetic = z_score(kinetic, kinetic_error, exact.kinetic_energy);
        let z_energy = z_score(energy, energy_error, exact.energy);
        println!(
            "  z: sign {z_sign:.2} N {z_number:.2} D {z_double:.2} K {z_kinetic:.2} E {z_energy:.2}"
        );
        assert!(z_sign.abs() < 4.0, "average sign vs ED ratio: z = {z_sign}");
        assert!(
            z_number.abs() < 4.0,
            "particle number vs ED: z = {z_number}"
        );
        assert!(
            z_double.abs() < 4.0,
            "double occupancy vs ED: z = {z_double}"
        );
        assert!(
            z_kinetic.abs() < 4.0,
            "kinetic energy vs ED: z = {z_kinetic}"
        );
        assert!(z_energy.abs() < 4.0, "energy vs ED: z = {z_energy}");
        // Half filling is exact by particle-hole symmetry, so the density is
        // an independent check of the Dyson estimator.
        assert!(
            (number / sites as f64 - 1.0).abs() < 0.05,
            "half-filled density {number} / {sites} vs 1"
        );
    }
}

/// The average sign is the exact partition-function ratio
/// `Z(U, mu) / Z(-U, mu)`: it is one only for `U = 0`, and it already falls
/// to `0.13` at `beta = 1, U = 1` away from half filling.
#[test]
fn average_sign_matches_the_partition_function_ratio() {
    let sites = 4;
    let edges = ring_edges(sites);
    for &(beta, interaction, mu, seed, samples) in &[
        (1.0f64, 0.5f64, 0.25f64, 31u64, 200_000usize),
        (1.0, 1.0, 0.0, 32, 200_000),
    ] {
        let exact = exact_thermal(sites, &edges, beta, 1.0, interaction, mu);
        let negative = exact_thermal(sites, &edges, beta, 1.0, -interaction, mu);
        let expected = exact.partition / negative.partition;
        let model = ring_model(sites, 1.0, interaction, mu, beta);
        let mut sampler = CtintLatticeSampler::new(model, 16).expect("sampler");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut sign = BlockEstimate::new(100);
        for _ in 0..samples {
            sampler.sweep(&mut rng);
            sign.push(sampler.sign());
        }
        println!(
            "sign beta {beta} U {interaction} mu {mu}: {:.5}+-{:.5} (exact {expected:.5})",
            sign.mean(),
            sign.stderr()
        );
        assert!(
            z_score(sign.mean(), sign.stderr(), expected).abs() < 4.0,
            "average sign {} vs exact ratio {expected}",
            sign.mean()
        );
        if interaction >= 1.0 {
            assert!(
                sign.mean() < 0.5,
                "the bare (-U)^k weights are not positive: measured sign {}",
                sign.mean()
            );
        }
    }
}

/// Boundary: the half-filled repulsive ring beyond `beta U ~ 1` has an
/// average sign of `1.9e-3` at `beta = 2, U = 1` and `1e-6` at `beta = 4`.
/// The weight ratio itself is still reproduced, but the reweighted
/// observables are unmeasurable at any affordable sample count: the canary
/// below fails as soon as the sign becomes measurable, which is the signal to
/// promote this point into `four_site_ring_matches_ed`.
#[test]
#[ignore = "half-filled repulsive CT-INT has an exponential sign problem; canary only"]
fn half_filled_strong_coupling_sign_is_at_the_noise_floor() {
    let sites = 4;
    let edges = ring_edges(sites);
    let beta = 2.0;
    let interaction = 1.0;
    let mu = 0.5 * interaction;
    let exact = exact_thermal(sites, &edges, beta, 1.0, interaction, mu);
    let negative = exact_thermal(sites, &edges, beta, 1.0, -interaction, mu);
    let expected = exact.partition / negative.partition;
    let model = ring_model(sites, 1.0, interaction, mu, beta);
    let mut sampler = CtintLatticeSampler::new(model, 16).expect("sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(41);
    let mut sign = BlockEstimate::new(100);
    let mut signed_number = BlockEstimate::new(100);
    let mut signed_order = BlockEstimate::new(100);
    let samples = 400_000;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        let configuration_sign = sampler.sign();
        let configuration_order = sampler.order() as f64;
        let observables = sampler.observables().expect("regular configuration");
        sign.push(configuration_sign);
        signed_number.push(configuration_sign * observables.particle_number);
        signed_order.push(configuration_sign * configuration_order);
    }
    let measured_number = signed_number.mean() / sign.mean();
    let number_error = signed_number.stderr() / sign.mean();
    let measured_double = -signed_order.mean() / (beta * interaction * sign.mean());
    let double_error = signed_order.stderr() / (beta * interaction * sign.mean());
    println!(
        "half-filled beta {beta} U {interaction}: sign {:.2e}+-{:.2e} (exact {expected:.2e}, {:.1} sigma) order {:.2}",
        sign.mean(),
        sign.stderr(),
        sign.mean() / sign.stderr().max(f64::MIN_POSITIVE),
        signed_order.mean() / sign.mean()
    );
    println!(
        "  N {measured_number:.3}+-{number_error:.3} (exact {:.3}) D {measured_double:.3}+-{double_error:.3} (exact {:.3})",
        exact.particle_number,
        exact.double_occupancy / sites as f64
    );
    // Canary: while the reweighted error bars exceed the value, this point
    // stays unvalidatable. A failure here means the regime became measurable.
    assert!(
        number_error > measured_number.abs(),
        "the reweighted density became measurable ({measured_number} +- {number_error}); promote this point to the asserted grid"
    );
    assert!(
        double_error > measured_double.abs(),
        "the reweighted double occupancy became measurable ({measured_double} +- {double_error}); promote this point"
    );
}
