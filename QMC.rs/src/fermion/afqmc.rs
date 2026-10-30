//! Constrained-path auxiliary-field QMC for the half-filled Hubbard model.
//!
//! Walkers are Slater determinants propagated by the Hirsch-Hubbard-
//! Stratonovich slice matrices of [`HubbardModel`]. The weight of a walker is
//! the overlap with a non-interacting trial determinant; a move that changes
//! the sign of that overlap is rejected (the constrained-path approximation),
//! and a systematic-resampling step keeps the population fixed. The mixed
//! estimator `Re <psi_T|H|phi>/<psi_T|phi>` uses the mixed one-body density
//! matrix `G = O (T^T O)^-1 T^T`.

use nalgebra::{DMatrix, SymmetricEigen};
use rand::{Rng, RngExt};

use crate::fermion::hubbard::HubbardModel;

#[derive(Debug, Clone)]
struct Walker {
    up: DMatrix<f64>,
    down: DMatrix<f64>,
    weight: f64,
}

/// Constrained-path AFQMC sampler.
#[derive(Debug, Clone)]
pub struct AfqmcSampler {
    model: HubbardModel,
    trial_up: DMatrix<f64>,
    trial_down: DMatrix<f64>,
    kinetic: DMatrix<f64>,
    walkers: Vec<Walker>,
}

impl AfqmcSampler {
    /// Build a sampler with `walkers` copies of the non-interacting trial
    /// determinant. Only the model's `delta_tau` is used for projection.
    pub fn new(model: HubbardModel, walkers: usize) -> Result<Self, String> {
        let sites = model.site_count();
        if sites < 2 || !sites.is_multiple_of(2) {
            return Err("constrained-path AFQMC needs an even number of sites".into());
        }
        if walkers == 0 {
            return Err("the walker population must be positive".into());
        }
        let mut kinetic = DMatrix::<f64>::zeros(sites, sites);
        for edge in model.graph().edges() {
            kinetic[(edge.source, edge.target)] = -model.hopping();
            kinetic[(edge.target, edge.source)] = -model.hopping();
        }
        for site in 0..sites {
            kinetic[(site, site)] = -model.chemical_potential();
        }
        let eigen = SymmetricEigen::new(kinetic.clone());
        let mut order: Vec<usize> = (0..sites).collect();
        order.sort_by(|&left, &right| eigen.eigenvalues[left].total_cmp(&eigen.eigenvalues[right]));
        let occupied = sites / 2;
        let trial = DMatrix::from_fn(sites, occupied, |site, column| {
            eigen.eigenvectors[(site, order[column])]
        });
        let template = Walker {
            up: trial.clone(),
            down: trial.clone(),
            weight: 1.0,
        };
        Ok(Self {
            model,
            trial_up: trial.clone(),
            trial_down: trial,
            kinetic,
            walkers: vec![template; walkers],
        })
    }

    /// Model parameters.
    pub const fn model(&self) -> &HubbardModel {
        &self.model
    }

    /// Number of walkers.
    pub fn population(&self) -> usize {
        self.walkers.len()
    }

    /// Current weighted mixed ground energy.
    pub fn current_energy(&self) -> f64 {
        self.weighted_average(Self::mixed_energy)
    }

    /// Current weighted mixed total density per site.
    pub fn current_density(&self) -> f64 {
        self.weighted_average(Self::mixed_density)
    }

    /// Current weighted mixed double occupancy per site.
    pub fn current_double_occupancy(&self) -> f64 {
        self.weighted_average(Self::mixed_double_occupancy)
    }

    fn weighted_average(&self, evaluate: impl Fn(&Self, &Walker) -> Option<f64>) -> f64 {
        let mut weighted = 0.0;
        let mut norm = 0.0;
        for walker in &self.walkers {
            let weight = walker.weight.max(0.0);
            if weight == 0.0 {
                continue;
            }
            if let Some(value) = evaluate(self, walker) {
                weighted += weight * value;
                norm += weight;
            }
        }
        if norm > 0.0 {
            weighted / norm
        } else {
            f64::NAN
        }
    }

    fn mixed_density(&self, walker: &Walker) -> Option<f64> {
        let up = mixed_green(&self.trial_up, &walker.up)?;
        let down = mixed_green(&self.trial_down, &walker.down)?;
        let sites = self.model.site_count();
        let mut density = 0.0;
        for site in 0..sites {
            density += up[(site, site)] + down[(site, site)];
        }
        Some(density / sites as f64)
    }

    fn mixed_double_occupancy(&self, walker: &Walker) -> Option<f64> {
        let up = mixed_green(&self.trial_up, &walker.up)?;
        let down = mixed_green(&self.trial_down, &walker.down)?;
        let sites = self.model.site_count();
        let mut double = 0.0;
        for site in 0..sites {
            double += up[(site, site)] * down[(site, site)];
        }
        Some(double / sites as f64)
    }

    /// One projection step: sample HS fields, constrain, and resample.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        let sites = self.model.site_count();
        for walker in &mut self.walkers {
            let fields: Vec<i8> = (0..sites)
                .map(|_| if rng.random::<bool>() { 1 } else { -1 })
                .collect();
            let up_slice = slice_matrix(&self.model, 1.0, &fields);
            let down_slice = slice_matrix(&self.model, -1.0, &fields);
            let new_up = &up_slice * &walker.up;
            let new_down = &down_slice * &walker.down;
            let old_overlap =
                overlap(&self.trial_up, &walker.up) * overlap(&self.trial_down, &walker.down);
            let new_overlap =
                overlap(&self.trial_up, &new_up) * overlap(&self.trial_down, &new_down);
            // Constrained path: a sign-changing move has zero weight.
            let product = new_overlap * old_overlap;
            if !product.is_finite() || product <= 0.0 {
                continue;
            }
            walker.weight *= new_overlap / old_overlap;
            walker.up = new_up;
            walker.down = new_down;
        }
        self.resample(rng);
    }

    /// Run equilibration and measurement; return the mixed ground energy.
    pub fn run(&mut self, rng: &mut impl Rng, equilibration: usize, measurements: usize) -> f64 {
        for _ in 0..equilibration {
            self.sweep(rng);
        }
        let mut sum = 0.0;
        let mut count = 0;
        for _ in 0..measurements {
            self.sweep(rng);
            let mut weighted = 0.0;
            let mut norm = 0.0;
            for walker in &self.walkers {
                let weight = walker.weight.max(0.0);
                if weight == 0.0 {
                    continue;
                }
                if let Some(energy) = self.mixed_energy(walker) {
                    weighted += weight * energy;
                    norm += weight;
                }
            }
            if norm > 0.0 {
                sum += weighted / norm;
                count += 1;
            }
        }
        if count == 0 {
            f64::NAN
        } else {
            sum / count as f64
        }
    }

    fn mixed_energy(&self, walker: &Walker) -> Option<f64> {
        let up = mixed_green(&self.trial_up, &walker.up)?;
        let down = mixed_green(&self.trial_down, &walker.down)?;
        let sites = self.model.site_count();
        let mut energy = 0.0;
        for row in 0..sites {
            for column in 0..sites {
                energy += self.kinetic[(row, column)] * (up[(column, row)] + down[(column, row)]);
            }
        }
        let interaction = self.model.interaction();
        for site in 0..sites {
            let density_up = up[(site, site)];
            let density_down = down[(site, site)];
            energy += interaction
                * (density_up * density_down - 0.5 * (density_up + density_down) + 0.25);
        }
        Some(energy)
    }

    fn resample(&mut self, rng: &mut impl Rng) {
        let count = self.walkers.len();
        let weights: Vec<f64> = self
            .walkers
            .iter()
            .map(|walker| walker.weight.max(0.0))
            .collect();
        let total: f64 = weights.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            let template = Walker {
                up: self.trial_up.clone(),
                down: self.trial_down.clone(),
                weight: 1.0,
            };
            self.walkers = vec![template; count];
            return;
        }
        let mut cumulative = Vec::with_capacity(count);
        let mut running = 0.0;
        for weight in &weights {
            running += weight / total;
            cumulative.push(running);
        }
        let shift = rng.random::<f64>() / count as f64;
        let mut next = Vec::with_capacity(count);
        let mut index = 0;
        for position in 0..count {
            let target = shift + position as f64 / count as f64;
            while index + 1 < count && cumulative[index] < target {
                index += 1;
            }
            let mut clone = self.walkers[index].clone();
            clone.weight = 1.0;
            next.push(clone);
        }
        self.walkers = next;
    }
}

fn slice_matrix(model: &HubbardModel, spin: f64, fields: &[i8]) -> DMatrix<f64> {
    let sites = model.site_count();
    let slice = model.slice_matrix(spin, 0, fields);
    DMatrix::from_row_slice(sites, sites, slice.data())
}

fn overlap(trial: &DMatrix<f64>, walker: &DMatrix<f64>) -> f64 {
    (trial.transpose() * walker).determinant()
}

fn mixed_green(trial: &DMatrix<f64>, walker: &DMatrix<f64>) -> Option<DMatrix<f64>> {
    let overlap = trial.transpose() * walker;
    let inverse = overlap.try_inverse()?;
    Some(walker * inverse * trial.transpose())
}
