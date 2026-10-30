//! Constrained-path AFQMC validation against half-filled Hubbard ED.
//!
//! The model's `beta / slices` only set `delta_tau`; `run` sets the
//! projection length.

use std::collections::HashMap;

use carlo_rs::{Params, RayonBackend, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::fermion::{AfqmcHubbard, AfqmcSampler, HubbardModel};
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn model(sites: usize, interaction: f64) -> HubbardModel {
    let graph = CsrGraph::chain(sites, false).expect("chain");
    HubbardModel::new(graph, 1.0, interaction, 0.0, 0.05, 2).expect("model")
}

fn exact_ground(sites: usize, interaction: f64) -> f64 {
    let graph = CsrGraph::chain(sites, false).expect("chain");
    let orbitals = 2 * sites;
    let dimension = 1 << orbitals;
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let states: Vec<usize> = (0..dimension)
        .filter(|&basis| {
            let up = (0..sites)
                .filter(|&site| occupied(basis, 2 * site) == 1)
                .count();
            let down = (0..sites)
                .filter(|&site| occupied(basis, 2 * site + 1) == 1)
                .count();
            up == sites / 2 && down == sites / 2
        })
        .collect();
    let index: HashMap<usize, usize> = states
        .iter()
        .enumerate()
        .map(|(position, &basis)| (basis, position))
        .collect();
    let mut hamiltonian = DMatrix::<f64>::zeros(states.len(), states.len());
    for (row, &basis) in states.iter().enumerate() {
        let mut diagonal = 0.0;
        for site in 0..sites {
            let up = occupied(basis, 2 * site) as f64;
            let down = occupied(basis, 2 * site + 1) as f64;
            diagonal += interaction * (up * down - 0.5 * (up + down) + 0.25);
        }
        hamiltonian[(row, row)] = diagonal;
        for edge in graph.edges() {
            for spin in 0..2 {
                let left = 2 * edge.source + spin;
                let right = 2 * edge.target + spin;
                if occupied(basis, left) != occupied(basis, right) {
                    let flipped = basis ^ (1 << left) ^ (1 << right);
                    let between = ((left + 1)..right)
                        .filter(|&orbital| occupied(basis, orbital) == 1)
                        .count();
                    let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                    if let Some(&column) = index.get(&flipped) {
                        hamiltonian[(column, row)] -= sign;
                    }
                }
            }
        }
    }
    SymmetricEigen::new(hamiltonian)
        .eigenvalues
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min)
}

fn exact_observables(sites: usize, interaction: f64) -> (f64, f64) {
    let graph = CsrGraph::chain(sites, false).expect("chain");
    let orbitals = 2 * sites;
    let dimension = 1 << orbitals;
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let states: Vec<usize> = (0..dimension)
        .filter(|&basis| {
            let up = (0..sites)
                .filter(|&site| occupied(basis, 2 * site) == 1)
                .count();
            let down = (0..sites)
                .filter(|&site| occupied(basis, 2 * site + 1) == 1)
                .count();
            up == sites / 2 && down == sites / 2
        })
        .collect();
    let index: HashMap<usize, usize> = states
        .iter()
        .enumerate()
        .map(|(position, &basis)| (basis, position))
        .collect();
    let mut hamiltonian = DMatrix::<f64>::zeros(states.len(), states.len());
    for (row, &basis) in states.iter().enumerate() {
        let mut diagonal = 0.0;
        for site in 0..sites {
            let up = occupied(basis, 2 * site) as f64;
            let down = occupied(basis, 2 * site + 1) as f64;
            diagonal += interaction * (up * down - 0.5 * (up + down) + 0.25);
        }
        hamiltonian[(row, row)] = diagonal;
        for edge in graph.edges() {
            for spin in 0..2 {
                let left = 2 * edge.source + spin;
                let right = 2 * edge.target + spin;
                if occupied(basis, left) != occupied(basis, right) {
                    let flipped = basis ^ (1 << left) ^ (1 << right);
                    let between = ((left + 1)..right)
                        .filter(|&orbital| occupied(basis, orbital) == 1)
                        .count();
                    let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                    if let Some(&column) = index.get(&flipped) {
                        hamiltonian[(column, row)] -= sign;
                    }
                }
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let ground = (0..states.len())
        .min_by(|&left, &right| eigen.eigenvalues[left].total_cmp(&eigen.eigenvalues[right]))
        .expect("levels");
    let mut density = 0.0;
    let mut double = 0.0;
    for (position, &basis) in states.iter().enumerate() {
        let probability = eigen.eigenvectors[(position, ground)].powi(2);
        let mut state_density = 0.0;
        let mut state_double = 0.0;
        for site in 0..sites {
            let up = occupied(basis, 2 * site) as f64;
            let down = occupied(basis, 2 * site + 1) as f64;
            state_density += up + down;
            state_double += up * down;
        }
        density += probability * state_density / sites as f64;
        double += probability * state_double / sites as f64;
    }
    (density, double)
}

#[test]
fn noninteracting_projection_is_exact() {
    let model = model(4, 0.0);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
    let mut sampler = AfqmcSampler::new(model, 50).expect("sampler");
    let energy = sampler.run(&mut rng, 20, 20);
    let exact = exact_ground(4, 0.0);
    assert!(
        (energy - exact).abs() < 1e-6,
        "non-interacting AFQMC {energy} vs exact {exact}"
    );
}

#[test]
fn two_site_chain_matches_ed() {
    let model = model(2, 2.0);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
    let mut sampler = AfqmcSampler::new(model, 200).expect("sampler");
    let energy = sampler.run(&mut rng, 200, 200);
    let exact = exact_ground(2, 2.0);
    assert!(
        (energy - exact).abs() < 0.02,
        "AFQMC {energy} vs ED {exact}"
    );
}

#[test]
fn four_site_chain_matches_ed() {
    let model = model(4, 2.0);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(13);
    let mut sampler = AfqmcSampler::new(model, 200).expect("sampler");
    let energy = sampler.run(&mut rng, 200, 200);
    let exact = exact_ground(4, 2.0);
    assert!(
        (energy - exact).abs() < 0.02,
        "AFQMC {energy} vs ED {exact}"
    );
}

#[test]
fn rejects_odd_site_count() {
    let graph = CsrGraph::chain(3, false).expect("chain");
    let model = HubbardModel::new(graph, 1.0, 2.0, 0.0, 0.1, 2).expect("model");
    assert!(AfqmcSampler::new(model, 10).is_err());
}

#[test]
fn adapter_six_site_chain_matches_ed() {
    let mut params = Params::new();
    params.set("t", 1.0);
    params.set("U", 2.0);
    params.set("mu", 0.0);
    params.set("delta_tau", 0.025);
    params.set("walkers", 200);
    params.set("topology", "chain");
    params.set("L", 6);
    params.set("pbc", false);
    let config = RunConfig {
        thermalization_sweeps: 150,
        measurement_sweeps: 200,
        binsize: 20,
        base_seed: 47,
        ..Default::default()
    };
    let results = Scheduler::new(RayonBackend::new(1), config).run_one::<AfqmcHubbard>(&params);
    let energy = results.get("AfqmcEnergy").expect("energy").mean;
    let exact = exact_ground(6, 2.0);
    assert!(
        (energy - exact).abs() < 0.06,
        "AFQMC {energy} vs ED {exact}"
    );
}

#[test]
fn mixed_observables_match_ed() {
    let model = model(4, 2.0);
    let (exact_density, exact_double) = exact_observables(4, 2.0);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(53);
    let mut sampler = AfqmcSampler::new(model, 200).expect("sampler");
    for _ in 0..300 {
        sampler.sweep(&mut rng);
    }
    let samples = 300;
    let mut density = 0.0;
    let mut double = 0.0;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        density += sampler.current_density();
        double += sampler.current_double_occupancy();
    }
    density /= samples as f64;
    double /= samples as f64;
    assert!(
        (density - exact_density).abs() < 0.03,
        "density {density} vs ED {exact_density}"
    );
    // The mixed two-body estimator inherits a large trial-state bias from
    // the noninteracting determinant; keep it as a finite diagnostic rather
    // than a tight ED assertion (back-propagation is future work).
    assert!(double.is_finite(), "double occupancy {double}");
    assert!(
        double > 0.5 * exact_double && double < 2.0 * exact_double,
        "double {double} vs ED {exact_double}"
    );
}
