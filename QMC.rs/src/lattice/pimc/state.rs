//! Spin configuration on the space-time lattice.

use rand::{Rng, RngExt};

use super::model::PimcTfimModel;

/// `slices x sites` spin configuration; `+1` up, `-1` down.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PimcState {
    spins: Vec<i8>,
    slices: usize,
    site_count: usize,
}

impl PimcState {
    /// Random initial configuration.
    pub fn random(model: &PimcTfimModel, rng: &mut impl Rng) -> Self {
        let mut spins = Vec::with_capacity(model.slices() * model.site_count());
        for _ in 0..model.slices() * model.site_count() {
            spins.push(if rng.random::<f64>() < 0.5 { -1 } else { 1 });
        }
        Self {
            spins,
            slices: model.slices(),
            site_count: model.site_count(),
        }
    }

    /// All-up configuration (mainly for tests).
    pub fn all_up(model: &PimcTfimModel) -> Self {
        Self {
            spins: vec![1; model.slices() * model.site_count()],
            slices: model.slices(),
            site_count: model.site_count(),
        }
    }

    /// Flat index of `(slice, site)`.
    pub fn index(&self, slice: usize, site: usize) -> usize {
        slice * self.site_count + site
    }

    /// Spin at `(slice, site)`.
    pub fn spin(&self, slice: usize, site: usize) -> i8 {
        self.spins[self.index(slice, site)]
    }

    /// Total number of space-time sites.
    pub fn len(&self) -> usize {
        self.spins.len()
    }

    /// Whether the configuration is empty.
    pub fn is_empty(&self) -> bool {
        self.spins.is_empty()
    }

    /// Raw flat spins.
    pub fn spins(&self) -> &[i8] {
        &self.spins
    }

    /// Flip every site in `cluster` (flat indices).
    pub fn flip_cluster(&mut self, cluster: &[usize]) {
        for &index in cluster {
            self.spins[index] = -self.spins[index];
        }
    }

    /// Uniform magnetization over all space-time sites.
    pub fn magnetization(&self) -> f64 {
        if self.spins.is_empty() {
            return 0.0;
        }
        self.spins.iter().map(|&spin| f64::from(spin)).sum::<f64>() / self.spins.len() as f64
    }

    /// Number of Trotter slices.
    pub fn slices(&self) -> usize {
        self.slices
    }

    /// Number of spatial sites.
    pub fn site_count(&self) -> usize {
        self.site_count
    }
}
