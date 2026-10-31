//! SSE validation for the antiferromagnetic Heisenberg model.

use carlo_rs::{Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::graph::{CsrGraph, EdgeSpec};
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
