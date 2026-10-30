//! Canonical Bose–Hubbard path-integral QMC against exact diagonalization.

use carlo_rs::{Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::{BoseHubbardModel, BosonPimc, BosonPimcSampler};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Exact `(<n_0>, <n_0 n_1>, <H>)` in the model's canonical sector.
fn exact(model: &BoseHubbardModel) -> (f64, f64, f64) {
    let dimension = model.dimension();
    let hamiltonian = DMatrix::from_row_slice(dimension, dimension, model.hamiltonian());
    let eigen = SymmetricEigen::new(hamiltonian);
    let beta = model.beta();
    let mut partition = 0.0;
    let mut density = 0.0;
    let mut pair = 0.0;
    let mut energy = 0.0;
    for level in 0..dimension {
        let weight = (-beta * eigen.eigenvalues[level]).exp();
        partition += weight;
        energy += weight * eigen.eigenvalues[level];
        for state in 0..dimension {
            let probability = eigen.eigenvectors[(state, level)].powi(2);
            let n0 = model.occupation(state, 0);
            let n1 = model.occupation(state, 1);
            density += weight * probability * n0;
            pair += weight * probability * n0 * n1;
        }
    }
    (density / partition, pair / partition, energy / partition)
}

fn sample(
    model: BoseHubbardModel,
    seed: u64,
    burn_in: usize,
    samples: usize,
) -> (f64, f64, f64, f64) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = BosonPimcSampler::new(model, &mut rng).expect("sampler");
    for _ in 0..burn_in {
        sampler.sweep(&mut rng);
    }
    let mut density = 0.0;
    let mut pair = 0.0;
    let mut energy = 0.0;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        density += sampler.density(0);
        pair += sampler.pair(0, 1);
        energy += sampler.energy();
    }
    (
        density / samples as f64,
        pair / samples as f64,
        energy / samples as f64,
        sampler.acceptance(),
    )
}

#[test]
fn two_site_canonical_matches_ed() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let model = BoseHubbardModel::new(graph, 1.0, 3.0, 0.5, 2, 2, 2.0, 32).expect("model");
    let (expected_density, expected_pair, expected_energy) = exact(&model);
    let (density, pair, energy, acceptance) = sample(model, 17, 2_000, 20_000);
    assert!((density - expected_density).abs() < 0.03);
    assert!((pair - expected_pair).abs() < 0.03);
    assert!(
        (energy - expected_energy).abs() < 0.05,
        "energy {energy} vs ED {expected_energy}"
    );
    assert!(acceptance > 0.0);
}

#[test]
fn hard_core_four_site_chain_matches_ed() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = BoseHubbardModel::new(graph, 1.0, 0.0, 0.0, 1, 2, 2.0, 4).expect("model");
    let (expected_density, expected_pair, expected_energy) = exact(&model);
    let (density, pair, energy, acceptance) = sample(model, 23, 5_000, 200_000);
    assert!((density - expected_density).abs() < 0.03);
    assert!((pair - expected_pair).abs() < 0.03);
    assert!(
        (energy - expected_energy).abs() < 0.05,
        "energy {energy} vs ED {expected_energy}"
    );
    assert!(acceptance > 0.0);
}

#[test]
fn adapter_is_bitwise_reproducible() {
    let mut params = Params::new();
    params.set("beta", 2.0);
    params.set("t", 1.0);
    params.set("U", 0.0);
    params.set("max_occupation", 1);
    params.set("particles", 2);
    params.set("slices", 32);
    params.set("topology", "chain");
    params.set("L", 4);
    params.set("pbc", false);
    let config = RunConfig {
        thermalization_sweeps: 500,
        measurement_sweeps: 4_000,
        binsize: 50,
        base_seed: 31,
        ..Default::default()
    };
    let first: Results =
        Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<BosonPimc>(&params);
    let second: Results =
        Scheduler::new(RayonBackend::new(1), config).run_one::<BosonPimc>(&params);
    assert_eq!(
        first.get("BosonEnergy").expect("energy").mean.to_bits(),
        second.get("BosonEnergy").expect("energy").mean.to_bits()
    );
}

#[test]
fn rejects_invalid_models() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    assert!(BoseHubbardModel::new(graph.clone(), -1.0, 1.0, 0.0, 1, 1, 2.0, 8).is_err());
    assert!(BoseHubbardModel::new(graph.clone(), 1.0, 1.0, 0.0, 0, 1, 2.0, 8).is_err());
    assert!(BoseHubbardModel::new(graph.clone(), 1.0, 1.0, 0.0, 1, 3, 2.0, 8).is_err());
    assert!(BoseHubbardModel::new(graph, 1.0, 1.0, 0.0, 1, 1, 2.0, 0).is_err());
}
