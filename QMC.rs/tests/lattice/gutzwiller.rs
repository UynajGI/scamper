//! Gutzwiller variational Monte Carlo validation against Hubbard ED.

use std::collections::HashMap;

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::{GutzwillerHubbardModel, GutzwillerHubbardSampler, LatticeQmcError};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Exact ground-state energy in the half-filled `(N_up, N_down)` sector.
fn exact_ground_energy(model: &GutzwillerHubbardModel) -> f64 {
    let sites = model.sites();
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
            up == model.n_up() && down == model.n_down()
        })
        .collect();
    let index: HashMap<usize, usize> = states
        .iter()
        .enumerate()
        .map(|(position, &basis)| (basis, position))
        .collect();
    let size = states.len();
    let mut hamiltonian = DMatrix::<f64>::zeros(size, size);
    for (row, &basis) in states.iter().enumerate() {
        let mut diagonal = 0.0;
        for site in 0..sites {
            diagonal += model.interaction()
                * (occupied(basis, 2 * site) * occupied(basis, 2 * site + 1)) as f64;
        }
        diagonal -= model.chemical_potential()
            * (0..orbitals)
                .map(|orbital| occupied(basis, orbital) as f64)
                .sum::<f64>();
        hamiltonian[(row, row)] = diagonal;
        for edge in model.graph().edges() {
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
                        hamiltonian[(column, row)] += -model.hopping() * edge.weight * sign;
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

fn variational_energy(model: GutzwillerHubbardModel, seed: u64) -> f64 {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = GutzwillerHubbardSampler::new(model, 8, &mut rng).expect("sampler");
    for _ in 0..2_000 {
        sampler.sweep(&mut rng);
    }
    let mut energy = 0.0;
    let samples = 5_000;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        energy += sampler.local_energy();
    }
    energy / samples as f64
}

#[test]
fn noninteracting_state_has_zero_variance() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let model = GutzwillerHubbardModel::new(graph, 1.0, 0.0, 0.0, 1.0).expect("model");
    let exact = model.kinetic_ground_energy();
    let energy = variational_energy(model, 11);
    assert!(
        (energy - exact).abs() < 1e-8,
        "non-interacting energy {energy} vs exact {exact}"
    );
}

#[test]
fn two_site_gutzwiller_matches_ed() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let reference =
        GutzwillerHubbardModel::new(graph.clone(), 1.0, 4.0, 0.0, 1.0).expect("reference");
    let exact = exact_ground_energy(&reference);
    let mut best = f64::INFINITY;
    let mut best_g = 0.0;
    for index in 0..=10 {
        let g = index as f64 / 10.0;
        let model = GutzwillerHubbardModel::new(graph.clone(), 1.0, 4.0, 0.0, g).expect("model");
        let energy = variational_energy(model, 100 + index as u64);
        if energy < best {
            best = energy;
            best_g = g;
        }
    }
    assert!(
        best >= exact - 0.02,
        "variational energy {best} (g={best_g}) is below ED {exact}"
    );
    assert!(
        best - exact < 0.05,
        "variational energy {best} (g={best_g}) vs ED {exact}"
    );
}

#[test]
fn four_site_chain_is_above_ed() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let reference =
        GutzwillerHubbardModel::new(graph.clone(), 1.0, 2.0, 0.0, 1.0).expect("reference");
    let exact = exact_ground_energy(&reference);
    let mut best = f64::INFINITY;
    for index in 0..=10 {
        let g = index as f64 / 10.0;
        let model = GutzwillerHubbardModel::new(graph.clone(), 1.0, 2.0, 0.0, g).expect("model");
        let energy = variational_energy(model, 200 + index as u64);
        best = best.min(energy);
    }
    assert!(
        best >= exact - 0.02,
        "variational energy {best} is below ED {exact}"
    );
    assert!(
        best - exact < 0.15,
        "variational energy {best} vs ED {exact}"
    );
}

#[test]
fn rejects_invalid_parameters() {
    let odd = CsrGraph::chain(3, false).expect("chain");
    assert!(GutzwillerHubbardModel::new(odd, 1.0, 2.0, 0.0, 1.0).is_err());
    let graph = CsrGraph::chain(2, false).expect("chain");
    assert!(GutzwillerHubbardModel::new(graph.clone(), 0.0, 2.0, 0.0, 1.0).is_err());
    assert!(GutzwillerHubbardModel::new(graph.clone(), 1.0, -1.0, 0.0, 1.0).is_err());
    assert!(GutzwillerHubbardModel::new(graph.clone(), 1.0, 2.0, 0.0, 1.5).is_err());
    let model = GutzwillerHubbardModel::new(graph, 1.0, 2.0, 0.0, 1.0).expect("model");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    assert!(matches!(
        GutzwillerHubbardSampler::new(model, 0, &mut rng),
        Err(LatticeQmcError::InvalidParameter { .. })
    ));
}
