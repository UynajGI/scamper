//! Wolff cluster update on the space-time Ising lattice.

use rand::{Rng, RngExt};

use super::model::PimcTfimModel;
use super::state::PimcState;

/// Summary of one cluster update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WolffReport {
    /// Number of space-time sites flipped.
    pub cluster_size: usize,
    /// Seed index.
    pub seed: usize,
}

/// Reusable Wolff cluster updater.
#[derive(Debug, Clone)]
pub struct WolffUpdater {
    visited: Vec<bool>,
    stack: Vec<usize>,
    cluster: Vec<usize>,
    site_count: usize,
    slices: usize,
    /// Wolff activation probability of every spatial bond, indexed by graph
    /// edge (`p_b = 1 - exp(-2 K_s,b)`).
    space_probabilities: Vec<f64>,
    time_probability: f64,
}

impl WolffUpdater {
    /// Allocate scratch buffers for a model.
    pub fn new(model: &PimcTfimModel) -> Self {
        let total = model.slices() * model.site_count();
        Self {
            visited: vec![false; total],
            stack: Vec::new(),
            cluster: Vec::new(),
            site_count: model.site_count(),
            slices: model.slices(),
            space_probabilities: (0..model.graph().edge_count())
                .map(|bond| model.space_probability_for(bond))
                .collect(),
            time_probability: model.time_probability(),
        }
    }

    /// Grow one cluster from a random seed and flip it.
    pub fn update(
        &mut self,
        model: &PimcTfimModel,
        state: &mut PimcState,
        rng: &mut impl Rng,
    ) -> WolffReport {
        self.visited.fill(false);
        self.stack.clear();
        self.cluster.clear();

        let seed = rng.random_range(0..state.len());
        let seed_spin = state.spins()[seed];
        self.visited[seed] = true;
        self.stack.push(seed);
        self.cluster.push(seed);

        while let Some(index) = self.stack.pop() {
            let slice = index / self.site_count;
            let site = index % self.site_count;

            for neighbor in model.graph().neighbors(site) {
                let neighbor_index = slice * self.site_count + neighbor.site;
                if !self.visited[neighbor_index]
                    && state.spins()[neighbor_index] == seed_spin
                    && rng.random::<f64>() < self.space_probabilities[neighbor.edge]
                {
                    self.visited[neighbor_index] = true;
                    self.stack.push(neighbor_index);
                    self.cluster.push(neighbor_index);
                }
            }

            let previous = (slice + self.slices - 1) % self.slices;
            let next = (slice + 1) % self.slices;
            for neighbor_slice in [previous, next] {
                let neighbor_index = neighbor_slice * self.site_count + site;
                if !self.visited[neighbor_index]
                    && state.spins()[neighbor_index] == seed_spin
                    && rng.random::<f64>() < self.time_probability
                {
                    self.visited[neighbor_index] = true;
                    self.stack.push(neighbor_index);
                    self.cluster.push(neighbor_index);
                }
            }
        }

        state.flip_cluster(&self.cluster);
        WolffReport {
            cluster_size: self.cluster.len(),
            seed,
        }
    }

    /// Last cluster size (flat-site count).
    pub fn cluster_size(&self) -> usize {
        self.cluster.len()
    }
}
