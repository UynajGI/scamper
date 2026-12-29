//! RBM neural-quantum-state validation against TFIM exact diagonalization.

use carlo_rs::{Params, RayonBackend, RunConfig, Scheduler};
use nalgebra::{Complex, DMatrix, SymmetricEigen};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::{RbmTfim, RbmTfimModel, RbmTfimSampler, TvmcTfim, TvmcTfimSampler};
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

fn hamiltonian(model: &RbmTfimModel) -> DMatrix<f64> {
    let sites = model.sites();
    let dimension = 1 << sites;
    let mut matrix = DMatrix::<f64>::zeros(dimension, dimension);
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
        matrix[(basis, basis)] = diagonal;
        for site in 0..sites {
            matrix[(basis, basis ^ (1 << site))] -= model.field();
        }
    }
    matrix
}

fn exact_quench(
    initial: &RbmTfimModel,
    evolved: &RbmTfimModel,
    times: &[f64],
    site_a: usize,
    site_b: usize,
) -> Vec<f64> {
    let dimension = 1 << initial.sites();
    let eigen_initial = SymmetricEigen::new(hamiltonian(initial));
    let ground = (0..dimension)
        .min_by(|&left, &right| {
            eigen_initial.eigenvalues[left].total_cmp(&eigen_initial.eigenvalues[right])
        })
        .expect("levels");
    let state: Vec<f64> = (0..dimension)
        .map(|basis| eigen_initial.eigenvectors[(basis, ground)])
        .collect();
    let eigen_evolved = SymmetricEigen::new(hamiltonian(evolved));
    let coefficients: Vec<f64> = (0..dimension)
        .map(|level| {
            (0..dimension)
                .map(|basis| eigen_evolved.eigenvectors[(basis, level)] * state[basis])
                .sum()
        })
        .collect();
    times
        .iter()
        .map(|&time| {
            let mut wavefunction = vec![Complex::new(0.0, 0.0); dimension];
            for (level, &coefficient) in coefficients.iter().enumerate().take(dimension) {
                let phase = Complex::new(0.0, -eigen_evolved.eigenvalues[level] * time).exp();
                let amplitude = phase * coefficient;
                for (basis, value) in wavefunction.iter_mut().take(dimension).enumerate() {
                    *value += eigen_evolved.eigenvectors[(basis, level)] * amplitude;
                }
            }
            (0..dimension)
                .map(|basis| {
                    let first = if (basis >> site_a) & 1 == 1 {
                        1.0
                    } else {
                        -1.0
                    };
                    let second = if (basis >> site_b) & 1 == 1 {
                        1.0
                    } else {
                        -1.0
                    };
                    wavefunction[basis].norm_sqr() * first * second
                })
                .sum()
        })
        .collect()
}

#[test]
fn tvmc_tracks_a_two_site_quench() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let model_initial = RbmTfimModel::new(graph.clone(), 1.0, 0.5, 4).expect("initial");
    let model_evolved = RbmTfimModel::new(graph, 1.0, 1.0, 4).expect("evolved");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(41);
    let mut real = RbmTfimSampler::new(model_initial.clone(), 4, &mut rng).expect("real sampler");
    for _ in 0..300 {
        real.train_step(&mut rng, 400, 0.05, 1e-3)
            .expect("ground-state training");
    }
    let mut tvmc =
        TvmcTfimSampler::from_real(model_evolved, &real, 8, 0.01, &mut rng).expect("t-VMC");
    let targets = [0.1, 0.3, 0.5, 0.8];
    let expected = exact_quench(&model_initial, tvmc.model(), &targets, 0, 1);
    let mut time = 0.0;
    for (target, exact) in targets.iter().zip(expected) {
        while time < target - 1e-9 {
            tvmc.step(&mut rng, 400, 1e-3).expect("t-VMC step");
            time += 0.01;
        }
        let measured = tvmc.measure_correlation_z(0, 1, 1_000, &mut rng);
        assert!(
            (measured - exact).abs() < 0.05,
            "t={target}: measured <sz0 sz1> {measured} vs ED {exact}"
        );
    }
}

#[test]
fn tvmc_adapter_tracks_the_quench() {
    let mut params = Params::new();
    params.set("J", 1.0);
    params.set("h", 1.0);
    params.set("h_initial", 0.5);
    params.set("hidden", 4);
    params.set("training_steps", 300);
    params.set("training_samples", 400);
    params.set("time_step", 0.01);
    params.set("step_samples", 400);
    params.set("regularization", 1e-3);
    params.set("measure_samples", 1_000);
    params.set("moves_per_sweep", 8);
    params.set("topology", "chain");
    params.set("L", 2);
    params.set("pbc", false);
    let config = RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: 50,
        binsize: 10,
        base_seed: 59,
        ..Default::default()
    };
    let results = Scheduler::new(RayonBackend::new(1), config).run_one::<TvmcTfim>(&params);
    let correlation = results.get("TvmcCorrelation").expect("correlation").mean;
    let initial =
        RbmTfimModel::new(CsrGraph::chain(2, false).expect("chain"), 1.0, 0.5, 4).expect("initial");
    let evolved =
        RbmTfimModel::new(CsrGraph::chain(2, false).expect("chain"), 1.0, 1.0, 4).expect("evolved");
    // The adapter reports the trajectory average over the 50 measurement
    // times, not only the final time.
    let times: Vec<f64> = (1..=50).map(|step| step as f64 * 0.01).collect();
    let exact = exact_quench(&initial, &evolved, &times, 0, 1);
    let expected = exact.iter().sum::<f64>() / exact.len() as f64;
    assert!(
        (correlation - expected).abs() < 0.1,
        "t-VMC adapter {correlation} vs ED time average {expected}"
    );
}
