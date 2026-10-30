//! SSE validation for the antiferromagnetic transverse-field Ising model.

use carlo_rs::{Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::{SseTfim, SseTfimModel, SseTfimSampler};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Exact `(<H_A>, <sigma_z sigma_z>_NN)` for
/// `H_A = J sum_b sigma_z sigma_z + h sum_i sigma_x`.
fn exact(model: &SseTfimModel) -> (f64, f64) {
    let sites = model.sites();
    let dimension = 1 << sites;
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        let mut diagonal = 0.0;
        for edge in model.graph().edges() {
            let source = if (basis >> edge.source) & 1 == 1 {
                1.0
            } else {
                -1.0
            };
            let target = if (basis >> edge.target) & 1 == 1 {
                1.0
            } else {
                -1.0
            };
            diagonal += model.coupling() * source * target;
        }
        hamiltonian[(basis, basis)] += diagonal;
        for site in 0..sites {
            hamiltonian[(basis, basis ^ (1 << site))] += model.field();
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let beta = model.beta();
    let mut partition = 0.0;
    let mut energy = 0.0;
    let mut correlation = 0.0;
    for level in 0..dimension {
        let weight = (-beta * eigen.eigenvalues[level]).exp();
        partition += weight;
        energy += weight * eigen.eigenvalues[level];
        for basis in 0..dimension {
            let probability = eigen.eigenvectors[(basis, level)].powi(2);
            for edge in model.graph().edges() {
                let source = if (basis >> edge.source) & 1 == 1 {
                    1.0
                } else {
                    -1.0
                };
                let target = if (basis >> edge.target) & 1 == 1 {
                    1.0
                } else {
                    -1.0
                };
                correlation += weight * probability * source * target;
            }
        }
    }
    (
        energy / partition,
        correlation / (partition * model.bonds() as f64),
    )
}

fn run_sampler(
    model: SseTfimModel,
    seed: u64,
    burn_in: usize,
    samples: usize,
) -> (f64, f64, f64, f64) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = SseTfimSampler::new(model, &mut rng).expect("sampler");
    for _ in 0..burn_in {
        sampler.sweep(&mut rng);
    }
    let mut energy = 0.0;
    let mut correlation = 0.0;
    let mut diagonal_acceptance = 0.0;
    let mut cluster_acceptance = 0.0;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        energy += sampler.energy();
        correlation += sampler.nearest_neighbor_z();
        diagonal_acceptance += sampler.acceptance();
        cluster_acceptance += sampler.cluster_acceptance();
    }
    (
        energy / samples as f64,
        correlation / samples as f64,
        diagonal_acceptance / samples as f64,
        cluster_acceptance / samples as f64,
    )
}

#[test]
fn two_site_chain_matches_ed() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let model = SseTfimModel::new(graph, 1.0, 0.5, 2.0, 64).expect("model");
    let (expected_energy, expected_correlation) = exact(&model);
    let (energy, correlation, diagonal, cluster) = run_sampler(model, 17, 2_000, 20_000);
    assert!(
        (energy - expected_energy).abs() < 0.06,
        "energy {energy} vs ED {expected_energy} (diag {diagonal}, cluster {cluster})"
    );
    assert!(
        (correlation + expected_correlation).abs() < 0.06,
        "FM-basis NN {correlation} vs AFM ED {expected_correlation}"
    );
    assert!(cluster > 0.99, "cluster flips must be valid, got {cluster}");
}

#[test]
fn four_site_chain_matches_ed() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = SseTfimModel::new(graph, 1.0, 0.8, 2.0, 128).expect("model");
    let (expected_energy, expected_correlation) = exact(&model);
    let (energy, correlation, diagonal, cluster) = run_sampler(model, 23, 5_000, 30_000);
    assert!(
        (energy - expected_energy).abs() < 0.08,
        "energy {energy} vs ED {expected_energy} (diag {diagonal}, cluster {cluster})"
    );
    assert!(
        (correlation + expected_correlation).abs() < 0.08,
        "FM-basis NN {correlation} vs AFM ED {expected_correlation}"
    );
    assert!(cluster > 0.99, "cluster flips must be valid, got {cluster}");
}

#[test]
fn adapter_is_bitwise_reproducible() {
    let mut params = Params::new();
    params.set("beta", 2.0);
    params.set("J", 1.0);
    params.set("h", 0.5);
    params.set("slices", 64);
    params.set("topology", "chain");
    params.set("L", 4);
    params.set("pbc", false);
    let config = RunConfig {
        thermalization_sweeps: 200,
        measurement_sweeps: 1_000,
        binsize: 20,
        base_seed: 29,
        ..Default::default()
    };
    let first: Results =
        Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<SseTfim>(&params);
    let second: Results = Scheduler::new(RayonBackend::new(1), config).run_one::<SseTfim>(&params);
    assert_eq!(
        first.get("SseEnergy").expect("energy").mean.to_bits(),
        second.get("SseEnergy").expect("energy").mean.to_bits()
    );
}

#[test]
fn rejects_invalid_parameters() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    assert!(SseTfimModel::new(graph.clone(), -1.0, 0.5, 2.0, 16).is_err());
    assert!(SseTfimModel::new(graph.clone(), 0.0, 0.0, 2.0, 16).is_err());
    assert!(SseTfimModel::new(graph, 1.0, 0.5, 2.0, 1).is_err());
}
