//! Continuous-time worldline TFIM validation against exact diagonalization.

use carlo_rs::{Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::{CtTfim, CtTfimSampler};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Exact `(<H>, <sigma_z sigma_z>_NN)` for the ferromagnetic TFIM.
fn exact(graph: &CsrGraph, coupling: f64, field: f64, beta: f64) -> (f64, f64) {
    let sites = graph.site_count();
    let dimension = 1 << sites;
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        let mut diagonal = 0.0;
        for edge in graph.edges() {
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
            diagonal -= coupling * source * target;
        }
        hamiltonian[(basis, basis)] += diagonal;
        for site in 0..sites {
            hamiltonian[(basis, basis ^ (1 << site))] -= field;
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let mut partition = 0.0;
    let mut energy = 0.0;
    let mut correlation = 0.0;
    for level in 0..dimension {
        let weight = (-beta * eigen.eigenvalues[level]).exp();
        partition += weight;
        energy += weight * eigen.eigenvalues[level];
        for basis in 0..dimension {
            let probability = eigen.eigenvectors[(basis, level)].powi(2);
            for edge in graph.edges() {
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
        correlation / (partition * graph.edge_count() as f64),
    )
}

fn sample(
    graph: CsrGraph,
    coupling: f64,
    field: f64,
    beta: f64,
    seed: u64,
    burn_in: usize,
    samples: usize,
) -> (f64, f64, f64, f64) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = CtTfimSampler::new(graph, coupling, field, beta, &mut rng).expect("sampler");
    for _ in 0..burn_in {
        sampler.sweep(&mut rng);
    }
    let mut energy = 0.0;
    let mut correlation = 0.0;
    let mut order = 0.0;
    let mut acceptance = 0.0;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        energy += sampler.energy();
        correlation += sampler.nearest_neighbor_z();
        order += sampler.order() as f64;
        acceptance += sampler.acceptance();
    }
    (
        energy / samples as f64,
        correlation / samples as f64,
        order / samples as f64,
        acceptance / samples as f64,
    )
}

#[test]
fn two_site_chain_matches_ed() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let (expected_energy, expected_correlation) = exact(&graph, 1.0, 0.5, 2.0);
    let (energy, correlation, order, acceptance) = sample(graph, 1.0, 0.5, 2.0, 17, 2_000, 20_000);
    assert!(
        (energy - expected_energy).abs() < 0.06,
        "energy {energy} vs ED {expected_energy} (order {order}, acceptance {acceptance})"
    );
    assert!(
        (correlation - expected_correlation).abs() < 0.06,
        "NN {correlation} vs ED {expected_correlation}"
    );
    assert!(acceptance > 0.0);
}

#[test]
fn four_site_chain_matches_ed() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let (expected_energy, expected_correlation) = exact(&graph, 1.0, 0.8, 2.0);
    let (energy, correlation, order, acceptance) = sample(graph, 1.0, 0.8, 2.0, 23, 5_000, 30_000);
    assert!(
        (energy - expected_energy).abs() < 0.08,
        "energy {energy} vs ED {expected_energy} (order {order}, acceptance {acceptance})"
    );
    assert!(
        (correlation - expected_correlation).abs() < 0.08,
        "NN {correlation} vs ED {expected_correlation}"
    );
    assert!(acceptance > 0.0);
}

#[test]
fn adapter_is_bitwise_reproducible() {
    let mut params = Params::new();
    params.set("beta", 2.0);
    params.set("J", 1.0);
    params.set("h", 0.5);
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
        Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<CtTfim>(&params);
    let second: Results = Scheduler::new(RayonBackend::new(1), config).run_one::<CtTfim>(&params);
    assert_eq!(
        first.get("CtTfimEnergy").expect("energy").mean.to_bits(),
        second.get("CtTfimEnergy").expect("energy").mean.to_bits()
    );
}

#[test]
fn rejects_invalid_parameters() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    assert!(CtTfimSampler::new(graph.clone(), -1.0, 0.5, 2.0, &mut rng).is_err());
    assert!(CtTfimSampler::new(graph.clone(), 0.0, 0.0, 2.0, &mut rng).is_err());
    assert!(CtTfimSampler::new(graph, 1.0, 0.5, 0.0, &mut rng).is_err());
}
