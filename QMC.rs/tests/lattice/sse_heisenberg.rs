//! SSE validation for the antiferromagnetic Heisenberg model.

use carlo_rs::{Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::graph::{CsrGraph, EdgeSpec};
use qmc_rs::lattice::sse_heisenberg::{BondOutcome, NonDiagonalPostMeasurementHeisenberg};
use qmc_rs::lattice::{
    FrozenPostMeasurementHeisenberg, PostMeasurementHeisenberg, SseHeisenberg, SseHeisenbergModel,
    SseHeisenbergSampler,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Exact thermal `(<H>, <S_i^z S_j^z>_NN, <S_a^z S_b^z>, C_v, chi)` for
/// `H = J sum_b S_i . S_j`.
fn exact(model: &SseHeisenbergModel) -> (f64, f64, DMatrix<f64>, f64, f64) {
    let sites = model.sites();
    let dimension = 1 << sites;
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        for edge in model.graph().edges() {
            let source = if (basis >> edge.source) & 1 == 1 {
                0.5
            } else {
                -0.5
            };
            let target = if (basis >> edge.target) & 1 == 1 {
                0.5
            } else {
                -0.5
            };
            hamiltonian[(basis, basis)] += model.coupling() * source * target;
            if source != target {
                let flipped = basis ^ (1 << edge.source) ^ (1 << edge.target);
                hamiltonian[(flipped, basis)] += model.coupling() * 0.5;
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let beta = model.beta();
    let mut partition = 0.0;
    let mut energy = 0.0;
    let mut energy_squared = 0.0;
    let mut magnetization_squared = 0.0;
    let mut correlation = 0.0;
    let mut correlations = DMatrix::<f64>::zeros(sites, sites);
    for level in 0..dimension {
        let weight = (-beta * eigen.eigenvalues[level]).exp();
        partition += weight;
        energy += weight * eigen.eigenvalues[level];
        energy_squared += weight * eigen.eigenvalues[level].powi(2);
        for basis in 0..dimension {
            let probability = eigen.eigenvectors[(basis, level)].powi(2);
            let total_z: f64 = (0..sites)
                .map(|site| if (basis >> site) & 1 == 1 { 0.5 } else { -0.5 })
                .sum();
            magnetization_squared += weight * probability * total_z * total_z;
            for edge in model.graph().edges() {
                let source = if (basis >> edge.source) & 1 == 1 {
                    0.5
                } else {
                    -0.5
                };
                let target = if (basis >> edge.target) & 1 == 1 {
                    0.5
                } else {
                    -0.5
                };
                correlation += weight * probability * source * target;
            }
            for site_a in 0..sites {
                let spin_a = if (basis >> site_a) & 1 == 1 {
                    0.5
                } else {
                    -0.5
                };
                for site_b in 0..sites {
                    let spin_b = if (basis >> site_b) & 1 == 1 {
                        0.5
                    } else {
                        -0.5
                    };
                    correlations[(site_a, site_b)] += weight * probability * spin_a * spin_b;
                }
            }
        }
    }
    for site_a in 0..sites {
        for site_b in 0..sites {
            correlations[(site_a, site_b)] /= partition;
        }
    }
    let mean_energy = energy / partition;
    let specific_heat =
        beta * beta / sites as f64 * (energy_squared / partition - mean_energy * mean_energy);
    let susceptibility = beta / sites as f64 * magnetization_squared / partition;
    (
        mean_energy,
        correlation / (partition * model.bonds() as f64),
        correlations,
        specific_heat,
        susceptibility,
    )
}

fn run_sampler(
    model: SseHeisenbergModel,
    seed: u64,
    burn_in: usize,
    samples: usize,
) -> (f64, f64, f64, f64, f64) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = SseHeisenbergSampler::new(model, &mut rng).expect("sampler");
    for _ in 0..burn_in {
        sampler.sweep(&mut rng);
    }
    let mut energy = 0.0;
    let mut correlation = 0.0;
    let mut diagonal_acceptance = 0.0;
    let mut loop_acceptance = 0.0;
    let mut flip_rate = 0.0;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        energy += sampler.energy();
        correlation += sampler.nearest_neighbor_z();
        diagonal_acceptance += sampler.acceptance();
        loop_acceptance += sampler.loop_acceptance();
        flip_rate += sampler.loop_flip_rate();
    }
    (
        energy / samples as f64,
        correlation / samples as f64,
        diagonal_acceptance / samples as f64,
        loop_acceptance / samples as f64,
        flip_rate / samples as f64,
    )
}

#[test]
fn two_site_dimer_matches_ed() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, 1.0, 4.0, 64).expect("model");
    let (expected_energy, expected_correlation, ..) = exact(&model);
    let (energy, correlation, diagonal, loop_update, flip_rate) =
        run_sampler(model, 17, 2_000, 20_000);
    assert!(
        (energy - expected_energy).abs() < 0.04,
        "energy {energy} vs ED {expected_energy} (diag {diagonal})"
    );
    assert!(
        (correlation - expected_correlation).abs() < 0.04,
        "NN {correlation} vs ED {expected_correlation}"
    );
    assert!(
        loop_update > 0.99,
        "loop updates must be valid, got {loop_update}"
    );
    assert!(
        (0.3..0.7).contains(&flip_rate),
        "loop flip rate should be near 1/2, got {flip_rate}"
    );
}

#[test]
fn four_site_chain_matches_ed() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, 1.0, 3.0, 128).expect("model");
    let (expected_energy, expected_correlation, ..) = exact(&model);
    let (energy, correlation, diagonal, loop_update, flip_rate) =
        run_sampler(model, 23, 5_000, 30_000);
    assert!(
        (energy - expected_energy).abs() < 0.06,
        "energy {energy} vs ED {expected_energy} (diag {diagonal})"
    );
    assert!(
        (correlation - expected_correlation).abs() < 0.06,
        "NN {correlation} vs ED {expected_correlation}"
    );
    assert!(
        loop_update > 0.99,
        "loop updates must be valid, got {loop_update}"
    );
    assert!(
        (0.3..0.7).contains(&flip_rate),
        "loop flip rate should be near 1/2, got {flip_rate}"
    );
}

fn measure_correlations(
    model: SseHeisenbergModel,
    seed: u64,
    burn_in: usize,
    samples: usize,
    probe: (usize, usize),
    wave_vectors: [f64; 2],
) -> (f64, [f64; 2]) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = SseHeisenbergSampler::new(model, &mut rng).expect("sampler");
    for _ in 0..burn_in {
        sampler.sweep(&mut rng);
    }
    let mut pair = 0.0;
    let mut structure = [0.0; 2];
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        pair += sampler.z_correlation(probe.0, probe.1);
        for (index, &wave_vector) in wave_vectors.iter().enumerate() {
            structure[index] += sampler.static_structure_factor_z(wave_vector);
        }
    }
    (
        pair / samples as f64,
        [structure[0] / samples as f64, structure[1] / samples as f64],
    )
}

#[test]
fn z_correlations_and_structure_factor_match_ed() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, 1.0, 3.0, 128).expect("model");
    let (_, _, correlations, ..) = exact(&model);
    let sites = model.sites();
    let exact_structure = |wave_vector: f64| -> f64 {
        let mut sum = 0.0;
        for site_a in 0..sites {
            for site_b in 0..sites {
                sum += (wave_vector * (site_a as f64 - site_b as f64)).cos()
                    * correlations[(site_a, site_b)];
            }
        }
        sum / sites as f64
    };
    let pi = std::f64::consts::PI;
    let half_pi = pi / 2.0;
    let (pair, [s_pi, s_half_pi]) =
        measure_correlations(model, 41, 5_000, 20_000, (0, 2), [pi, half_pi]);
    assert!(
        (pair - correlations[(0, 2)]).abs() < 0.05,
        "pair {pair} vs ED {}",
        correlations[(0, 2)]
    );
    assert!(
        (s_pi - exact_structure(pi)).abs() < 0.05,
        "S(pi) {s_pi} vs ED {}",
        exact_structure(pi)
    );
    assert!(
        (s_half_pi - exact_structure(half_pi)).abs() < 0.08,
        "S(pi/2) {s_half_pi} vs ED {}",
        exact_structure(half_pi)
    );
}

#[test]
fn specific_heat_and_susceptibility_match_ed() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, 1.0, 3.0, 128).expect("model");
    let (.., exact_specific_heat, exact_susceptibility) = exact(&model);
    let (beta, sites) = (model.beta(), model.sites());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(47);
    let mut sampler = SseHeisenbergSampler::new(model, &mut rng).expect("sampler");
    for _ in 0..5_000 {
        sampler.sweep(&mut rng);
    }
    let samples = 40_000;
    let mut order = 0.0;
    let mut order_squared = 0.0;
    let mut magnetization_squared = 0.0;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        let n = sampler.order() as f64;
        order += n;
        order_squared += n * n;
        magnetization_squared += sampler.magnetization_squared_z();
    }
    let mean_order = order / samples as f64;
    let specific_heat =
        (order_squared / samples as f64 - mean_order * mean_order - mean_order) / sites as f64;
    let susceptibility = beta * (magnetization_squared / samples as f64) / sites as f64;
    assert!(
        (specific_heat - exact_specific_heat).abs() < 0.08,
        "C_v {specific_heat} vs ED {exact_specific_heat}"
    );
    assert!(
        (susceptibility - exact_susceptibility).abs() < 0.04,
        "chi {susceptibility} vs ED {exact_susceptibility}"
    );
}

#[test]
fn non_bipartite_topology_is_rejected() {
    let graph = CsrGraph::from_edges(
        3,
        [
            EdgeSpec::new(0, 1),
            EdgeSpec::new(1, 2),
            EdgeSpec::new(2, 0),
        ],
    )
    .expect("triangle");
    assert!(SseHeisenbergModel::new(graph, 1.0, 2.0, 16).is_err());
}

#[test]
fn adapter_is_bitwise_reproducible() {
    let mut params = Params::new();
    params.set("beta", 3.0);
    params.set("J", 1.0);
    params.set("slices", 96);
    params.set("topology", "chain");
    params.set("L", 4);
    params.set("pbc", false);
    let config = RunConfig {
        thermalization_sweeps: 200,
        measurement_sweeps: 1_000,
        binsize: 20,
        base_seed: 31,
        ..Default::default()
    };
    let first: Results =
        Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<SseHeisenberg>(&params);
    let second: Results =
        Scheduler::new(RayonBackend::new(1), config).run_one::<SseHeisenberg>(&params);
    assert_eq!(
        first
            .get("SseHeisenbergEnergy")
            .expect("energy")
            .mean
            .to_bits(),
        second
            .get("SseHeisenbergEnergy")
            .expect("energy")
            .mean
            .to_bits()
    );
}

#[test]
fn rejects_invalid_parameters() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    assert!(SseHeisenbergModel::new(graph.clone(), 0.0, 2.0, 16).is_err());
    assert!(SseHeisenbergModel::new(graph.clone(), 1.0, 0.0, 16).is_err());
    assert!(SseHeisenbergModel::new(graph, 1.0, 2.0, 1).is_err());
}

fn spin_of(basis: usize, site: usize) -> i8 {
    if (basis >> site) & 1 == 1 {
        1
    } else {
        -1
    }
}

/// Exact `(<S_a^z S_b^z>, P(outcome))` of the post-measurement state at
/// inverse temperature beta.
fn exact_post_measurement(
    model: &SseHeisenbergModel,
    measured: &[(usize, i8)],
    site_a: usize,
    site_b: usize,
) -> (f64, f64) {
    let sites = model.sites();
    let dimension = 1 << sites;
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        for edge in model.graph().edges() {
            let source = spin_of(basis, edge.source) as f64 * 0.5;
            let target = spin_of(basis, edge.target) as f64 * 0.5;
            hamiltonian[(basis, basis)] += model.coupling() * source * target;
            if source != target {
                let flipped = basis ^ (1 << edge.source) ^ (1 << edge.target);
                hamiltonian[(flipped, basis)] += model.coupling() * 0.5;
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let beta = model.beta();
    let partition: f64 = (0..dimension)
        .map(|level| (-beta * eigen.eigenvalues[level]).exp())
        .sum();
    let mut probability = 0.0;
    let mut correlation = 0.0;
    for basis in 0..dimension {
        let weight: f64 = (0..dimension)
            .map(|level| {
                (-beta * eigen.eigenvalues[level]).exp()
                    * eigen.eigenvectors[(basis, level)].powi(2)
            })
            .sum::<f64>()
            / partition;
        if measured
            .iter()
            .all(|&(site, outcome)| spin_of(basis, site) == outcome)
        {
            probability += weight;
            correlation += weight * (spin_of(basis, site_a) * spin_of(basis, site_b)) as f64 / 4.0;
        }
    }
    (correlation / probability, probability)
}

#[test]
fn post_measurement_conditioning_matches_ed() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 128).expect("model");
    let measured = [(0, 1), (1, -1)];
    let (expected_correlation, expected_probability) =
        exact_post_measurement(&model, &measured, 2, 3);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(37);
    let mut post = PostMeasurementHeisenberg::new(model, 42, measured.to_vec(), &mut rng)
        .expect("post-measurement");
    let probability = post.outcome_probability(2_000, 20_000, &mut rng);
    let correlation = post
        .conditioned_correlation(2, 3, 100, 40_000, &mut rng)
        .expect("correlation")
        .expect("matching samples");
    assert!(
        (probability - expected_probability).abs() < 0.02,
        "outcome probability {probability} vs ED {expected_probability}"
    );
    assert!(
        (correlation - expected_correlation).abs() < 0.03,
        "conditional correlation {correlation} vs ED {expected_correlation}"
    );
}

#[test]
fn frozen_post_measurement_matches_ed_and_rejection() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 128).expect("model");
    let measured = [(0, 1), (1, -1)];
    let (expected_correlation, _) = exact_post_measurement(&model, &measured, 2, 3);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(53);
    let mut frozen =
        FrozenPostMeasurementHeisenberg::new(model.clone(), measured.to_vec(), &mut rng)
            .expect("frozen post-measurement");
    let correlation = frozen
        .conditioned_correlation(2, 3, 2_000, 40_000, &mut rng)
        .expect("correlation");
    assert!(
        (correlation - expected_correlation).abs() < 0.03,
        "frozen correlation {correlation} vs ED {expected_correlation}"
    );
    for &(site, outcome) in &measured {
        assert_eq!(
            frozen.sampler().spin_at(0, site),
            outcome,
            "frozen trace spin at site {site} moved"
        );
    }
    let mut rejection = PostMeasurementHeisenberg::new(model, 42, measured.to_vec(), &mut rng)
        .expect("rejection post-measurement");
    let rejection_correlation = rejection
        .conditioned_correlation(2, 3, 100, 40_000, &mut rng)
        .expect("rejection correlation")
        .expect("matching samples");
    assert!(
        (correlation - rejection_correlation).abs() < 0.04,
        "frozen {correlation} vs rejection {rejection_correlation}"
    );
}

#[test]
fn frozen_post_measurement_rejects_invalid_input() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 16).expect("model");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(59);
    assert!(FrozenPostMeasurementHeisenberg::new(model.clone(), vec![], &mut rng).is_err());
    assert!(FrozenPostMeasurementHeisenberg::new(model.clone(), vec![(9, 1)], &mut rng).is_err());
    assert!(
        FrozenPostMeasurementHeisenberg::new(model.clone(), vec![(0, 1), (0, -1)], &mut rng)
            .is_err()
    );
    assert!(FrozenPostMeasurementHeisenberg::new(model.clone(), vec![(0, 0)], &mut rng).is_err());
    let mut frozen = FrozenPostMeasurementHeisenberg::new(model, vec![(0, 1)], &mut rng)
        .expect("frozen post-measurement");
    assert!(frozen
        .conditioned_correlation(0, 1, 0, 1, &mut rng)
        .is_err());
    assert!(frozen.conditioned_magnetization(0, 0, 1, &mut rng).is_err());
}

#[test]
fn post_measurement_rejects_invalid_input() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = SseHeisenbergModel::new(graph.clone(), 1.0, 2.0, 16).expect("model");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    assert!(PostMeasurementHeisenberg::new(model.clone(), 99, vec![(0, 1)], &mut rng).is_err());
    assert!(PostMeasurementHeisenberg::new(model.clone(), 0, vec![], &mut rng).is_err());
    assert!(PostMeasurementHeisenberg::new(model.clone(), 0, vec![(0, 2)], &mut rng).is_err());
    assert!(
        PostMeasurementHeisenberg::new(model.clone(), 0, vec![(0, 1), (0, -1)], &mut rng).is_err()
    );
    let mut post =
        PostMeasurementHeisenberg::new(model, 0, vec![(0, 1)], &mut rng).expect("post-measurement");
    assert!(post.conditioned_correlation(0, 1, 1, 1, &mut rng).is_err());
    assert!(post.conditioned_correlation(1, 9, 1, 1, &mut rng).is_err());
}

#[test]
fn loop_off_diagonal_dimer_matches_ed() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, 1.0, 4.0, 64).expect("model");
    let (energy, z_correlation, ..) = exact(&model);
    let expected = energy / (model.coupling() * model.bonds() as f64) - z_correlation;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(41);
    let mut sampler = SseHeisenbergSampler::new(model, &mut rng).expect("sampler");
    for _ in 0..2_000 {
        sampler.sweep(&mut rng);
    }
    let samples = 20_000;
    let mut loop_correlation = 0.0;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        loop_correlation -= sampler.loop_off_diagonal_average();
    }
    let measured = loop_correlation / samples as f64;
    assert!(
        (measured - expected).abs() < 0.05,
        "loop off-diagonal {measured} vs ED {expected} (energy {energy}, z {z_correlation})"
    );
}

#[test]
fn loop_off_diagonal_chain_matches_ed() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, 1.0, 3.0, 128).expect("model");
    let (energy, z_correlation, ..) = exact(&model);
    let expected = energy / (model.coupling() * model.bonds() as f64) - z_correlation;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(43);
    let mut sampler = SseHeisenbergSampler::new(model, &mut rng).expect("sampler");
    for _ in 0..5_000 {
        sampler.sweep(&mut rng);
    }
    let samples = 30_000;
    let mut loop_correlation = 0.0;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        loop_correlation -= sampler.loop_off_diagonal_average();
    }
    let measured = loop_correlation / samples as f64;
    assert!(
        (measured - expected).abs() < 0.06,
        "loop off-diagonal {measured} vs ED {expected} (energy {energy}, z {z_correlation})"
    );
}

// ── Non-diagonal post-measurement SSE (Baweja, Luitz & Garratt 2025) ─────

/// Dense `S_a . S_b` for a spin-1/2 chain of `sites` sites.
fn spin_dot(sites: usize, site_a: usize, site_b: usize) -> DMatrix<f64> {
    let dimension = 1 << sites;
    let mut operator = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        let first = spin_of(basis, site_a) as f64 * 0.5;
        let second = spin_of(basis, site_b) as f64 * 0.5;
        operator[(basis, basis)] += first * second;
        if first != second {
            let flipped = basis ^ (1 << site_a) ^ (1 << site_b);
            operator[(flipped, basis)] += 0.5;
        }
    }
    operator
}

/// Dense `S_a^z S_b^z`.
fn spin_z_product(sites: usize, site_a: usize, site_b: usize) -> DMatrix<f64> {
    let dimension = 1 << sites;
    let mut operator = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        operator[(basis, basis)] =
            spin_of(basis, site_a) as f64 * spin_of(basis, site_b) as f64 / 4.0;
    }
    operator
}

/// Exact post-measurement densities for singlets on `bonds`:
/// `rho^0 ∝ P^0 e^{-beta H} P^0` with `P^0 = prod_bonds (1/4 - S_j . S_k)`
/// (Baweja Eqs. (7), (9), (18)).
///
/// Returns `(<S_a . S_b>^0, <S_a^z S_b^z>^0, Tr P^0 e^{-beta H} P^0)`.
fn exact_projected(
    model: &SseHeisenbergModel,
    bonds: &[(usize, usize)],
    site_a: usize,
    site_b: usize,
) -> (f64, f64, f64) {
    let sites = model.sites();
    let dimension = 1 << sites;
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        for edge in model.graph().edges() {
            let source = spin_of(basis, edge.source) as f64 * 0.5;
            let target = spin_of(basis, edge.target) as f64 * 0.5;
            hamiltonian[(basis, basis)] += model.coupling() * source * target;
            if source != target {
                let flipped = basis ^ (1 << edge.source) ^ (1 << edge.target);
                hamiltonian[(flipped, basis)] += model.coupling() * 0.5;
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let mut projector = DMatrix::<f64>::identity(dimension, dimension);
    for &(source, target) in bonds {
        let mut singlet = DMatrix::<f64>::identity(dimension, dimension) * 0.25;
        singlet -= spin_dot(sites, source, target);
        projector *= singlet;
    }
    // `P e^{-beta H} P = L L^T` with `L = P V exp(-beta E / 2)`.
    let mut root = projector * eigen.eigenvectors.clone();
    for column in 0..dimension {
        let factor = (-model.beta() * eigen.eigenvalues[column] / 2.0).exp();
        for row in 0..dimension {
            root[(row, column)] *= factor;
        }
    }
    let density = &root * root.transpose();
    let weight = density.trace();
    let dot = (&density * spin_dot(sites, site_a, site_b)).trace() / weight;
    let z_product = (&density * spin_z_product(sites, site_a, site_b)).trace() / weight;
    (dot, z_product, weight)
}

/// Exact probability that a measured triplet pair is parallel in the
/// measurement slice,
/// `Tr[P_par P^1 e^{-beta H} P^1] / Tr[P^1 e^{-beta H} P^1]`.
///
/// `P_par = 1/2 + 2 S_j^z S_k^z` and `P^1 = 3/4 + S_j . S_k` are both SU(2)
/// invariant, so `rho^1 ∝ P^1 e^{-beta H} P^1` keeps the weak SU(2) symmetry
/// of the thermal state and `<S_j . S_k>^1 = 3 <S_j^z S_k^z>^1`. On the
/// measured pair the projector enforces `<S_j . S_k>^1 = 1/4` (the triplet
/// eigenvalue), hence `<S_j^z S_k^z>^1 = 1/12` and the parallel fraction is
/// `1/2 + 2/12 = 2/3` for every `beta` and every graph. It is therefore an
/// exact reference value for the orientation-class sampling performed by the
/// identity (`O_0^1`) measurement vertices.
fn exact_triplet_parallel_fraction(model: &SseHeisenbergModel, bond: (usize, usize)) -> f64 {
    let sites = model.sites();
    let dimension = 1 << sites;
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        for edge in model.graph().edges() {
            let source = spin_of(basis, edge.source) as f64 * 0.5;
            let target = spin_of(basis, edge.target) as f64 * 0.5;
            hamiltonian[(basis, basis)] += model.coupling() * source * target;
            if source != target {
                let flipped = basis ^ (1 << edge.source) ^ (1 << edge.target);
                hamiltonian[(flipped, basis)] += model.coupling() * 0.5;
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let mut triplet = DMatrix::<f64>::identity(dimension, dimension) * 0.75;
    triplet += spin_dot(sites, bond.0, bond.1);
    // `P e^{-beta H} P = L L^T` with `L = P V exp(-beta E / 2)`.
    let mut root = triplet * eigen.eigenvectors.clone();
    for column in 0..dimension {
        let factor = (-model.beta() * eigen.eigenvalues[column] / 2.0).exp();
        for row in 0..dimension {
            root[(row, column)] *= factor;
        }
    }
    let density = &root * root.transpose();
    let mut total = 0.0;
    let mut parallel = 0.0;
    for basis in 0..dimension {
        let entry = density[(basis, basis)];
        total += entry;
        if spin_of(basis, bond.0) == spin_of(basis, bond.1) {
            parallel += entry;
        }
    }
    parallel / total
}

fn run_non_diagonal(
    model: SseHeisenbergModel,
    bonds: Vec<((usize, usize), BondOutcome)>,
    seed: u64,
    burn_in: usize,
    samples: usize,
    probe: (usize, usize),
) -> (f64, f64, f64, f64, f64) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler =
        NonDiagonalPostMeasurementHeisenberg::new(model, bonds, &mut rng).expect("sampler");
    let correlation = sampler
        .conditioned_correlation(probe.0, probe.1, burn_in, samples, &mut rng)
        .expect("correlation");
    let dot = 3.0 * correlation;
    (
        correlation,
        dot,
        sampler.average_sign(),
        sampler.loop_acceptance(),
        sampler.loop_flip_rate(),
    )
}

/// Exact post-measurement densities for a triplet on each measured bond:
/// `rho^1 ∝ P^1 e^{-beta H} P^1` with `P^1 = 3/4 + S_j . S_k`
/// (Baweja Eqs. (8), (9), (18)).
///
/// Returns `(<S_a . S_b>^1, <S_a^z S_b^z>^1, Tr P^1 e^{-beta H} P^1, <H>^1)`.
/// `<H>^1` is the second independent anchor of the operator-string weights:
/// the sampled expansion order obeys `<H> = -<n>/beta + J N_b/4`, so comparing
/// it with `<H>^1` tests the weight of the whole string, not only the
/// distribution of the trace state.
fn exact_projected_triplet(
    model: &SseHeisenbergModel,
    bonds: &[(usize, usize)],
    site_a: usize,
    site_b: usize,
) -> (f64, f64, f64, f64) {
    let sites = model.sites();
    let dimension = 1 << sites;
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        for edge in model.graph().edges() {
            let source = spin_of(basis, edge.source) as f64 * 0.5;
            let target = spin_of(basis, edge.target) as f64 * 0.5;
            hamiltonian[(basis, basis)] += model.coupling() * source * target;
            if source != target {
                let flipped = basis ^ (1 << edge.source) ^ (1 << edge.target);
                hamiltonian[(flipped, basis)] += model.coupling() * 0.5;
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian.clone());
    let mut projector = DMatrix::<f64>::identity(dimension, dimension);
    for &(source, target) in bonds {
        let mut triplet = DMatrix::<f64>::identity(dimension, dimension) * 0.75;
        triplet += spin_dot(sites, source, target);
        projector *= triplet;
    }
    // `P e^{-beta H} P = L L^T` with `L = P V exp(-beta E / 2)`.
    let mut root = projector * eigen.eigenvectors.clone();
    for column in 0..dimension {
        let factor = (-model.beta() * eigen.eigenvalues[column] / 2.0).exp();
        for row in 0..dimension {
            root[(row, column)] *= factor;
        }
    }
    let density = &root * root.transpose();
    let weight = density.trace();
    let dot = (&density * spin_dot(sites, site_a, site_b)).trace() / weight;
    let z_product = (&density * spin_z_product(sites, site_a, site_b)).trace() / weight;
    let energy = (&density * hamiltonian).trace() / weight;
    (dot, z_product, weight, energy)
}

/// Averages of one triplet post-measurement run.
#[derive(Debug)]
struct TripletRun {
    /// `<S_a^z S_b^z>` at the measurement slice for the probe pair.
    z_product: f64,
    /// `3 <S_a^z S_b^z>`, the weak-SU(2) estimate of `<S_a . S_b>`.
    dot: f64,
    /// `-<n>/beta + J N_b/4`, the SSE energy estimator.
    energy: f64,
    /// Fraction of sweeps in which the *measured* pair is parallel, which is
    /// the orientation class sampled by the identity `O_0^1` vertices.
    parallel_fraction: f64,
    sign: f64,
    loop_acceptance: f64,
    flip_rate: f64,
}

/// Run the triplet post-measurement sampler once and average every estimator
/// over the same sweeps.
fn run_triplet(
    model: SseHeisenbergModel,
    measured: (usize, usize),
    probe: (usize, usize),
    seed: u64,
    burn_in: usize,
    samples: usize,
) -> TripletRun {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = NonDiagonalPostMeasurementHeisenberg::new(
        model,
        vec![(measured, BondOutcome::Triplet)],
        &mut rng,
    )
    .expect("sampler");
    for _ in 0..burn_in {
        sampler.sweep(&mut rng);
    }
    let mut z_product = 0.0;
    let mut energy = 0.0;
    let mut parallel = 0usize;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        z_product += sampler.measurement_slice_correlation(probe.0, probe.1);
        energy += sampler.energy();
        if sampler.measurement_slice_spin(measured.0) == sampler.measurement_slice_spin(measured.1)
        {
            parallel += 1;
        }
    }
    let scale = samples as f64;
    TripletRun {
        z_product: z_product / scale,
        dot: 3.0 * z_product / scale,
        energy: energy / scale,
        parallel_fraction: parallel as f64 / scale,
        sign: sampler.average_sign(),
        loop_acceptance: sampler.loop_acceptance(),
        flip_rate: sampler.loop_flip_rate(),
    }
}

#[test]
fn non_diagonal_post_measurement_singlet_matches_ed() {
    // Baweja Sec. III C: a singlet outcome on a nearest-neighbour bond is
    // sign free; the operator string is P_c H P_b with P^0 = (O_1^0 + O_2^0)/2
    // in the sublattice-rotated basis.
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 128).expect("model");
    let bonds = [((0, 1), BondOutcome::Singlet)];
    let (expected_dot, expected_z, weight) = exact_projected(&model, &[(0, 1)], 2, 3);
    // The exact post-measurement state keeps the weak SU(2) symmetry, so the
    // ED values themselves must satisfy <S.S> = 3 <S^z S^z>.
    assert!(
        (expected_dot - 3.0 * expected_z).abs() < 1e-10,
        "ED violates SU(2): {expected_dot} vs 3 * {expected_z}"
    );
    let (z_product, dot, sign, loop_acceptance, flip_rate) =
        run_non_diagonal(model.clone(), bonds.to_vec(), 71, 2_000, 40_000, (2, 3));
    // Independent chain for the single-site magnetization, which vanishes by
    // the SU(2) symmetry of the post-measurement state and therefore probes
    // ergodicity over the global spin orientation.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(97);
    let mut sampler = NonDiagonalPostMeasurementHeisenberg::new(model, bonds.to_vec(), &mut rng)
        .expect("sampler");
    let magnetization = sampler
        .conditioned_magnetization(2, 2_000, 40_000, &mut rng)
        .expect("magnetization");
    println!(
        "4-site singlet: <Sz2 Sz3> = {z_product:.5} (ED {expected_z:.5}), \
         <S2.S3> = {dot:.5} (ED {expected_dot:.5}), <Sz2> = {magnetization:.5}, \
         weight {weight:.5}, sign {sign}, loop acceptance {loop_acceptance}, \
         flip rate {flip_rate}"
    );
    assert!(
        magnetization.abs() < 0.01,
        "conditional <Sz2> {magnetization} must vanish"
    );
    assert!(
        (z_product - expected_z).abs() < 0.01,
        "conditional <Sz2 Sz3> {z_product} vs ED {expected_z}"
    );
    assert!(
        (dot - expected_dot).abs() < 0.03,
        "conditional <S2.S3> {dot} vs ED {expected_dot}"
    );
    assert_eq!(
        sign, 1.0,
        "the nearest-neighbour singlet class is sign free"
    );
    assert!(
        loop_acceptance > 0.99,
        "loop updates must be valid, got {loop_acceptance}"
    );
    assert!(
        (0.3..0.7).contains(&flip_rate),
        "loop flip rate should be near 1/2, got {flip_rate}"
    );
}

#[test]
fn non_diagonal_post_measurement_creates_a_nonlocal_singlet() {
    // Fig. 5/6 of Baweja: singlets on every other bond of a chain leave two
    // spins that must form a nonlocal singlet, <S_a . S_b>^0 -> -3/4.
    let graph = CsrGraph::chain(6, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, 1.0, 8.0, 256).expect("model");
    let bonds = [
        ((0, 1), BondOutcome::Singlet),
        ((2, 3), BondOutcome::Singlet),
    ];
    let (expected_dot, expected_z, _) = exact_projected(&model, &[(0, 1), (2, 3)], 4, 5);
    let (z_product, dot, sign, loop_acceptance, _) =
        run_non_diagonal(model, bonds.to_vec(), 73, 4_000, 40_000, (4, 5));
    println!(
        "6-site singlets: <Sz4 Sz5> = {z_product:.5} (ED {expected_z:.5}), \
         <S4.S5> = {dot:.5} (ED {expected_dot:.5}), sign {sign}, \
         loop acceptance {loop_acceptance}"
    );
    assert!(
        (z_product - expected_z).abs() < 0.01,
        "conditional <Sz4 Sz5> {z_product} vs ED {expected_z}"
    );
    assert!(
        (dot - expected_dot).abs() < 0.04,
        "conditional <S4.S5> {dot} vs ED {expected_dot}"
    );
    assert!(
        dot < -0.6,
        "the unmeasured pair must approach a nonlocal singlet, got {dot}"
    );
    assert_eq!(
        sign, 1.0,
        "the nearest-neighbour singlet class is sign free"
    );
    assert!(
        loop_acceptance > 0.99,
        "loop updates must be valid, got {loop_acceptance}"
    );
}

#[test]
fn non_diagonal_post_measurement_triplet_matches_ed() {
    // Baweja Sec. III C item (b) and Fig. 4, lower row: a triplet outcome on a
    // next-nearest-neighbour bond is the second sign-free class. The benchmark
    // is a 4-site *periodic* ring with the triplet measured on the
    // non-overlapping next-nearest-neighbour pair (1, 3); both endpoints lie on
    // the same sublattice, so the `O_2^1 = S_j^+ S_k^- + S_j^- S_k^+` hop of
    // the measurement string stays inside one sublattice and does not change
    // the staggered magnetization. The parity constraint of Eq. (25) therefore
    // only acts on the Hamiltonian string and every weight of
    // `C_a^H C_b^1 C_c^1` is positive. The probe pair (0, 2) is the other
    // next-nearest-neighbour pair of the ring and is not measured.
    //
    // Tolerances: a seven-seed scatter study of exactly this run (seeds 91-97,
    // burn-in 4,000, 40,000 sweeps) gives
    //   beta = 2: <S^z_0 S^z_2> = 0.0706 +- 0.0011, <H> = -1.617 +- 0.016,
    //             parallel fraction 0.66746 +- 0.0025;
    //   beta = 4: <S^z_0 S^z_2> = 0.0828 +- 0.0023, <H> = -1.9450 +- 0.0067,
    //             parallel fraction 0.66576 +- 0.0044.
    // The windows below are at least four sigma on the larger of the two
    // scatters. Because the seeds are fixed the test itself is deterministic.
    for (beta, seed) in [(2.0, 91_u64), (4.0, 92_u64)] {
        let graph = CsrGraph::chain(4, true).expect("ring");
        let model = SseHeisenbergModel::new(graph, 1.0, beta, 128).expect("model");
        let (expected_dot, expected_z, weight, expected_energy) =
            exact_projected_triplet(&model, &[(1, 3)], 0, 2);
        // `P^1 = 3/4 + S_j . S_k` and `H` are SU(2) invariant, so the exact
        // post-measurement state keeps the weak SU(2) symmetry and the ED
        // values themselves must satisfy <S.S> = 3 <S^z S^z>.
        assert!(
            (expected_dot - 3.0 * expected_z).abs() < 1e-10,
            "ED violates SU(2) at beta {beta}: {expected_dot} vs 3 * {expected_z}"
        );
        let expected_parallel = exact_triplet_parallel_fraction(&model, (1, 3));
        // `<S_j . S_k>^1 = 1/4` on the measured pair plus weak SU(2) gives
        // `<S_j^z S_k^z>^1 = 1/12`, i.e. a parallel fraction of exactly 2/3
        // (see `exact_triplet_parallel_fraction`), so the orientation class of
        // the measured pair has an exact reference value.
        assert!(
            (expected_parallel - 2.0 / 3.0).abs() < 1e-8,
            "ED parallel fraction {expected_parallel} is not 2/3 at beta {beta}"
        );
        let run = run_triplet(model, (1, 3), (0, 2), seed, 4_000, 40_000);
        println!(
            "4-site ring triplet (1,3), beta {beta}, seed {seed}: \
             <Sz0 Sz2> = {:.5} (ED {expected_z:.5}), <S0.S2> = {:.5} \
             (ED {expected_dot:.5}), <H> = {:.5} (ED {expected_energy:.5}), \
             parallel fraction {:.5} (ED {expected_parallel:.5}), \
             weight {weight:.5}, sign {}, loop acceptance {:.4}, flip rate {:.4}",
            run.z_product,
            run.dot,
            run.energy,
            run.parallel_fraction,
            run.sign,
            run.loop_acceptance,
            run.flip_rate
        );
        assert!(
            (run.z_product - expected_z).abs() < 0.01,
            "conditional <Sz0 Sz2> {} vs ED {expected_z} at beta {beta}",
            run.z_product
        );
        assert!(
            (run.dot - expected_dot).abs() < 0.03,
            "conditional <S0.S2> {} vs ED {expected_dot} at beta {beta}",
            run.dot
        );
        assert!(
            (run.energy - expected_energy).abs() < 0.05,
            "post-measurement <H> {} vs ED {expected_energy} at beta {beta}",
            run.energy
        );
        assert!(
            (run.parallel_fraction - expected_parallel).abs() < 0.02,
            "parallel fraction {} vs ED {expected_parallel} at beta {beta}",
            run.parallel_fraction
        );
        assert_eq!(
            run.sign, 1.0,
            "the next-nearest-neighbour triplet class is sign free"
        );
        assert!(
            run.loop_acceptance > 0.99,
            "loop updates must be valid, got {}",
            run.loop_acceptance
        );
        assert!(
            (0.3..0.7).contains(&run.flip_rate),
            "loop flip rate should be near 1/2, got {}",
            run.flip_rate
        );
    }
}

#[test]
fn non_diagonal_triplet_post_measurement_is_reproducible() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 96).expect("model");
    let bonds = vec![((1, 3), BondOutcome::Triplet)];
    let (first, ..) = run_non_diagonal(model.clone(), bonds.clone(), 95, 500, 5_000, (0, 2));
    let (second, ..) = run_non_diagonal(model, bonds, 95, 500, 5_000, (0, 2));
    assert_eq!(
        first.to_bits(),
        second.to_bits(),
        "same seed must reproduce the triplet post-measurement correlation"
    );
}

#[test]
fn non_diagonal_post_measurement_keeps_singlet_pairs_antiparallel() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 64).expect("model");
    let bonds = [((0, 1), BondOutcome::Singlet)];
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(79);
    let mut sampler = NonDiagonalPostMeasurementHeisenberg::new(model, bonds.to_vec(), &mut rng)
        .expect("sampler");
    for _ in 0..500 {
        sampler.sweep(&mut rng);
        assert_ne!(
            sampler.measurement_slice_spin(0),
            sampler.measurement_slice_spin(1),
            "the singlet projector annihilates the parallel measured pair"
        );
    }
    assert_eq!(
        sampler.measured_bonds(),
        bonds.map(|(bond, _)| (bond, BondOutcome::Singlet))
    );
}

#[test]
fn non_diagonal_post_measurement_is_reproducible() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 96).expect("model");
    let bonds = vec![((0, 1), BondOutcome::Singlet)];
    let (first, ..) = run_non_diagonal(model.clone(), bonds.clone(), 83, 500, 5_000, (2, 3));
    let (second, ..) = run_non_diagonal(model, bonds, 83, 500, 5_000, (2, 3));
    assert_eq!(
        first.to_bits(),
        second.to_bits(),
        "same seed must reproduce the post-measurement correlation"
    );
}

#[test]
fn non_diagonal_post_measurement_rejects_invalid_input() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 32).expect("model");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(89);
    let build = |bonds: Vec<((usize, usize), BondOutcome)>, rng: &mut Xoshiro256PlusPlus| {
        NonDiagonalPostMeasurementHeisenberg::new(model.clone(), bonds, rng)
    };
    assert!(build(vec![], &mut rng).is_err());
    assert!(build(vec![((0, 9), BondOutcome::Singlet)], &mut rng).is_err());
    assert!(build(vec![((1, 1), BondOutcome::Singlet)], &mut rng).is_err());
    // (0, 2) is not a nearest-neighbour bond of the chain.
    assert!(build(vec![((0, 2), BondOutcome::Singlet)], &mut rng).is_err());
    // Overlapping measured bonds.
    assert!(build(
        vec![
            ((0, 1), BondOutcome::Singlet),
            ((1, 2), BondOutcome::Singlet)
        ],
        &mut rng
    )
    .is_err());
    assert!(build(
        vec![
            ((1, 3), BondOutcome::Triplet),
            ((3, 1), BondOutcome::Triplet)
        ],
        &mut rng
    )
    .is_err());
    // A triplet on a nearest-neighbour bond mixes sublattices and is sign
    // problematic (Baweja Sec. III C).
    assert!(build(vec![((0, 1), BondOutcome::Triplet)], &mut rng).is_err());
    // A triplet needs a bond whose endpoints share a sublattice. On the open
    // chain (0, 3) is neither a graph bond nor a same-sublattice pair, so it
    // exercises the color check rather than the nearest-neighbour check.
    assert!(build(vec![((0, 3), BondOutcome::Triplet)], &mut rng).is_err());
    // Triplets on next-nearest-neighbour (same-sublattice) bonds are the
    // second sign-free class and must be accepted.
    assert!(
        build(vec![((1, 3), BondOutcome::Triplet)], &mut rng).is_ok(),
        "a next-nearest-neighbour triplet must be accepted"
    );
    assert!(
        build(vec![((0, 2), BondOutcome::Triplet)], &mut rng).is_ok(),
        "a next-nearest-neighbour triplet must be accepted"
    );

    let mut sampler = build(vec![((0, 1), BondOutcome::Singlet)], &mut rng).expect("sampler");
    assert!(sampler
        .conditioned_correlation(0, 1, 1, 1, &mut rng)
        .is_err());
    assert!(sampler
        .conditioned_correlation(2, 9, 1, 1, &mut rng)
        .is_err());
    assert!(sampler
        .conditioned_correlation(2, 2, 1, 1, &mut rng)
        .is_err());
    assert!(sampler
        .conditioned_magnetization(0, 1, 1, &mut rng)
        .is_err());
}

#[test]
fn non_diagonal_post_measurement_is_consistent_across_seeds() {
    // Independent seeds must agree with ED inside the statistical error
    // (measured scatter over five 40_000-sample runs: stderr 5e-4 on
    // <S^z S^z>, i.e. 1.5e-3 on <S . S>, so 0.02 is a >10 sigma window).
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 128).expect("model");
    let bonds = vec![((0, 1), BondOutcome::Singlet)];
    let (expected_dot, expected_z, _) = exact_projected(&model, &[(0, 1)], 2, 3);
    for seed in [101u64, 103, 107] {
        let (z_product, dot, sign, ..) =
            run_non_diagonal(model.clone(), bonds.clone(), seed, 2_000, 20_000, (2, 3));
        assert!(
            (z_product - expected_z).abs() < 0.005,
            "seed {seed}: <Sz Sz> {z_product} vs ED {expected_z}"
        );
        assert!(
            (dot - expected_dot).abs() < 0.02,
            "seed {seed}: <S.S> {dot} vs ED {expected_dot}"
        );
        assert_eq!(sign, 1.0, "seed {seed}: sign must be +1");
    }
}
