//! Metropolis path sampler for the exact Bose–Hubbard kernel.

use rand::{Rng, RngExt};

use crate::lattice::error::LatticeQmcError;

use super::model::BoseHubbardModel;

/// Path sampler over `Tr K^M` in the fixed-particle sector.
#[derive(Debug, Clone)]
pub struct BosonPimcSampler {
    model: BoseHubbardModel,
    path: Vec<usize>,
    attempted: u64,
    accepted: u64,
}

impl BosonPimcSampler {
    /// Initialize all time slices in a random sector state with nonzero
    /// self-kernel.
    pub fn new(model: BoseHubbardModel, rng: &mut impl Rng) -> Result<Self, LatticeQmcError> {
        let dimension = model.dimension();
        let candidates = (0..dimension)
            .filter(|&state| model.kernel(state, state) > 0.0)
            .collect::<Vec<_>>();
        if candidates.is_empty() {
            return Err(LatticeQmcError::parameter(
                "kernel",
                "no sector state has a positive self-kernel",
            ));
        }
        let state = candidates[rng.random_range(0..candidates.len())];
        Ok(Self {
            path: vec![state; model.slices()],
            model,
            attempted: 0,
            accepted: 0,
        })
    }

    /// Model parameters.
    pub const fn model(&self) -> &BoseHubbardModel {
        &self.model
    }

    /// Current time-slice basis indices.
    pub fn path(&self) -> &[usize] {
        &self.path
    }

    /// Acceptance rate.
    pub fn acceptance(&self) -> f64 {
        if self.attempted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.attempted as f64
        }
    }

    /// One sweep: `slices` exact conditional (heat-bath) resamplings.
    ///
    /// The kernel is dense but its off-diagonal entries are small for a fine
    /// time step, so a single-site Metropolis proposal would freeze; drawing
    /// the slice from `K[prev, s] K[s, next]` keeps the update exact and
    /// mixes regardless of `Delta tau`.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        let slices = self.path.len();
        let dimension = self.model.dimension();
        let mut weights = Vec::with_capacity(dimension);
        for _ in 0..slices {
            let slice = rng.random_range(0..slices);
            let previous = self.path[(slice + slices - 1) % slices];
            let next = self.path[(slice + 1) % slices];
            weights.clear();
            let mut total = 0.0;
            for candidate in 0..dimension {
                let weight =
                    self.model.kernel(previous, candidate) * self.model.kernel(candidate, next);
                weights.push(weight);
                total += weight;
            }
            self.attempted += 1;
            if total <= 0.0 {
                continue;
            }
            let mut pick = rng.random::<f64>() * total;
            let mut chosen = dimension - 1;
            for (candidate, &weight) in weights.iter().enumerate() {
                pick -= weight;
                if pick <= 0.0 {
                    chosen = candidate;
                    break;
                }
            }
            self.path[slice] = chosen;
            self.accepted += 1;
        }
    }

    /// Time-slice-averaged occupation of one site.
    pub fn density(&self, site: usize) -> f64 {
        let sum: f64 = self
            .path
            .iter()
            .map(|&state| self.model.occupation(state, site))
            .sum();
        sum / self.path.len() as f64
    }

    /// Time-slice-averaged density–density correlation `n_a n_b`.
    pub fn pair(&self, first: usize, second: usize) -> f64 {
        let sum: f64 = self
            .path
            .iter()
            .map(|&state| {
                self.model.occupation(state, first) * self.model.occupation(state, second)
            })
            .sum();
        sum / self.path.len() as f64
    }

    /// Time-slice-averaged on-site pair occupancy `n (n - 1) / 2`.
    pub fn double_occupancy(&self, site: usize) -> f64 {
        let sum: f64 = self
            .path
            .iter()
            .map(|&state| {
                let n = self.model.occupation(state, site);
                0.5 * n * (n - 1.0)
            })
            .sum();
        sum / self.path.len() as f64
    }

    /// Average link energy estimator `(H K) / K` over the periodic path.
    pub fn energy(&self) -> f64 {
        let slices = self.path.len();
        let mut sum = 0.0;
        let mut count = 0;
        for slice in 0..slices {
            let a = self.path[slice];
            let b = self.path[(slice + 1) % slices];
            if let Some(value) = self.model.link_energy(a, b) {
                sum += value;
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            sum / count as f64
        }
    }
}
