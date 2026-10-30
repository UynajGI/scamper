//! RBM neural-quantum-state validation against TFIM exact diagonalization.

use carlo_rs::{Params, RayonBackend, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::{RbmTfim, RbmTfimModel, RbmTfimSampler};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn exact_ground(model: &RbmTfimModel) -> f64 {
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
            diagonal -= model.coupling() * edge.weight * source * target;
        }
        hamiltonian[(basis, basis)] = diagonal;
        for site in 0..sites {
            hamiltonian[(basis, basis ^ (1 << site))] -= model.field();
        }
    }
    SymmetricEigen::new(hamiltonian)
        .eigenvalues
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min)
}

fn train(
    model: RbmTfimModel,
    seed: u64,
    steps: usize,
    samples: usize,
    learning_rate: f64,
    moves_per_sweep: usize,
) -> RbmTfimSampler {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = RbmTfimSampler::new(model, moves_per_sweep, &mut rng).expect("sampler");
    for _ in 0..steps {
        sampler
            .train_step(&mut rng, samples, learning_rate, 1e-3)
            .expect("training step");
    }
    sampler
}

#[test]
fn rbm_energy_is_variational() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = RbmTfimModel::new(graph, 1.0, 0.8, 8).expect("model");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(5);
    let sampler = RbmTfimSampler::new(model, 8, &mut rng).expect("sampler");
    let exact = exact_ground(sampler.model());
    let variational = sampler.exact_energy();
    assert!(
        variational >= exact - 1e-8,
        "variational energy {variational} is below ED {exact}"
    );
}

#[test]
fn two_site_rbm_reaches_ed() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let model = RbmTfimModel::new(graph, 1.0, 0.5, 4).expect("model");
    let exact = exact_ground(&model);
    let sampler = train(model, 17, 300, 500, 0.05, 4);
    let energy = sampler.exact_energy();
    assert!(
        (energy - exact).abs() < 0.052,
        "RBM energy {energy} vs ED {exact}"
    );
}

#[test]
fn four_site_chain_rbm_reaches_ed() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = RbmTfimModel::new(graph, 1.0, 0.8, 4).expect("model");
    let exact = exact_ground(&model);
    let sampler = train(model, 23, 250, 400, 0.05, 8);
    let energy = sampler.exact_energy();
    assert!(
        (energy - exact).abs() < 0.05,
        "RBM energy {energy} vs ED {exact}"
    );
}

#[test]
fn rejects_invalid_parameters() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    assert!(RbmTfimModel::new(graph.clone(), 0.0, 0.0, 8).is_err());
    assert!(RbmTfimModel::new(graph.clone(), 1.0, -1.0, 8).is_err());
    assert!(RbmTfimModel::new(graph, 1.0, 0.8, 0).is_err());
    let graph = CsrGraph::chain(2, false).expect("chain");
    let model = RbmTfimModel::new(graph, 1.0, 0.5, 4).expect("model");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    assert!(RbmTfimSampler::new(model, 0, &mut rng).is_err());
}

#[test]
fn adapter_measures_the_ground_energy() {
    let mut params = Params::new();
    params.set("J", 1.0);
    params.set("h", 0.8);
    params.set("hidden", 4);
    params.set("training_steps", 250);
    params.set("training_samples", 400);
    params.set("moves_per_sweep", 8);
    params.set("topology", "chain");
    params.set("L", 4);
    params.set("pbc", false);
    let config = RunConfig {
        thermalization_sweeps: 100,
        measurement_sweeps: 2_000,
        binsize: 50,
        base_seed: 31,
        ..Default::default()
    };
    let results = Scheduler::new(RayonBackend::new(1), config).run_one::<RbmTfim>(&params);
    let energy = results.get("RbmEnergy").expect("energy").mean;
    let model =
        RbmTfimModel::new(CsrGraph::chain(4, false).expect("chain"), 1.0, 0.8, 4).expect("model");
    let exact = exact_ground(&model);
    assert!(
        (energy - exact).abs() < 0.05,
        "measured energy {energy} vs ED {exact}"
    );
}
