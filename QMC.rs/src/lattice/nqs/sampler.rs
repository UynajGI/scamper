//! Restricted Boltzmann machine wavefunction and stochastic-reconfiguration
//! training for the ferromagnetic TFIM.
//!
//! `psi(s) = exp(sum_i a_i s_i) prod_j 2 cosh(b_j + sum_i W_ji s_i)`.
//! Configurations are sampled from `|psi|^2` by single-spin Metropolis
//! flips; the energy gradient and the quantum geometric metric are estimated
//! on the same samples, and the parameters follow the natural-gradient step
//! `theta <- theta - eta (S + lambda I)^-1 g`.

use nalgebra::{DMatrix, DVector};
use rand::{Rng, RngExt};

use crate::lattice::error::LatticeQmcError;

use super::model::RbmTfimModel;

/// RBM wavefunction sampler and trainer.
#[derive(Debug, Clone)]
pub struct RbmTfimSampler {
    model: RbmTfimModel,
    spins: Vec<i8>,
    a: Vec<f64>,
    b: Vec<f64>,
    w: Vec<f64>,
    moves_per_sweep: usize,
    proposed: u64,
    accepted: u64,
}

impl RbmTfimSampler {
    /// Initialize the visible spins and the RBM parameters.
    pub fn new(
        model: RbmTfimModel,
        moves_per_sweep: usize,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        if moves_per_sweep == 0 {
            return Err(LatticeQmcError::parameter(
                "moves_per_sweep",
                "must be at least 1",
            ));
        }
        let sites = model.sites();
        let hidden = model.hidden();
        let spins = (0..sites)
            .map(|_| if rng.random::<bool>() { 1 } else { -1 })
            .collect();
        let a = vec![0.0; sites];
        let b = (0..hidden)
            .map(|_| 0.1 * (2.0 * rng.random::<f64>() - 1.0))
            .collect();
        let w = (0..hidden * sites)
            .map(|_| 0.01 * (2.0 * rng.random::<f64>() - 1.0))
            .collect();
        Ok(Self {
            model,
            spins,
            a,
            b,
            w,
            moves_per_sweep,
            proposed: 0,
            accepted: 0,
        })
    }

    /// Model parameters.
    pub const fn model(&self) -> &RbmTfimModel {
        &self.model
    }

    /// Current spin configuration.
    pub fn spins(&self) -> &[i8] {
        &self.spins
    }

    /// Visible biases.
    pub fn visible_biases(&self) -> &[f64] {
        &self.a
    }

    /// Hidden biases.
    pub fn hidden_biases(&self) -> &[f64] {
        &self.b
    }

    /// Hidden-visible weights, row-major `hidden x sites`.
    pub fn weights(&self) -> &[f64] {
        &self.w
    }

    /// Metropolis acceptance rate.
    pub fn acceptance(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    /// One Metropolis sweep of single-spin flips.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        let sites = self.model.sites();
        for _ in 0..self.moves_per_sweep {
            let site = rng.random_range(0..sites);
            self.proposed += 1;
            if self.flip(site, rng) {
                self.accepted += 1;
            }
        }
    }

    /// Local energy of the current configuration.
    pub fn local_energy(&self) -> f64 {
        self.local_energy_for(&self.spins)
    }

    /// Slice-averaged nearest-neighbor `sigma_z sigma_z` (current sample).
    pub fn nearest_neighbor_z(&self) -> f64 {
        let sum: f64 = self
            .model
            .graph()
            .edges()
            .iter()
            .map(|edge| (self.spins[edge.source] * self.spins[edge.target]) as f64 * edge.weight)
            .sum();
        sum / self.model.bonds() as f64
    }

    /// Absolute uniform magnetization of the current sample.
    pub fn abs_magnetization_z(&self) -> f64 {
        let total: i32 = self.spins.iter().map(|&spin| spin as i32).sum();
        (total as f64 / self.model.sites() as f64).abs()
    }

    /// One stochastic-reconfiguration step; returns the sampled mean energy.
    pub fn train_step(
        &mut self,
        rng: &mut impl Rng,
        samples: usize,
        learning_rate: f64,
        regularization: f64,
    ) -> Result<f64, LatticeQmcError> {
        if samples == 0
            || !learning_rate.is_finite()
            || learning_rate <= 0.0
            || !regularization.is_finite()
            || regularization < 0.0
        {
            return Err(LatticeQmcError::parameter(
                "training",
                "samples and learning rate must be positive, regularization non-negative",
            ));
        }
        let parameters = self.parameter_count();
        let mut mean_energy = 0.0;
        let mut mean_derivative = DVector::<f64>::zeros(parameters);
        let mut second_moment = DMatrix::<f64>::zeros(parameters, parameters);
        let mut mean_energy_derivative = DVector::<f64>::zeros(parameters);
        for _ in 0..samples {
            self.sweep(rng);
            let energy = self.local_energy();
            let derivative = self.log_derivatives();
            mean_energy += energy;
            for row in 0..parameters {
                mean_derivative[row] += derivative[row];
                mean_energy_derivative[row] += energy * derivative[row];
                for column in 0..parameters {
                    second_moment[(row, column)] += derivative[row] * derivative[column];
                }
            }
        }
        let count = samples as f64;
        mean_energy /= count;
        mean_derivative /= count;
        mean_energy_derivative /= count;
        second_moment /= count;
        let mut gradient = DVector::<f64>::zeros(parameters);
        let mut metric = DMatrix::<f64>::zeros(parameters, parameters);
        for row in 0..parameters {
            gradient[row] =
                2.0 * (mean_energy_derivative[row] - mean_energy * mean_derivative[row]);
            for column in 0..parameters {
                metric[(row, column)] =
                    second_moment[(row, column)] - mean_derivative[row] * mean_derivative[column];
            }
        }
        for index in 0..parameters {
            metric[(index, index)] += regularization;
        }
        let Some(mut step) = metric.lu().solve(&gradient) else {
            return Err(LatticeQmcError::InvalidConfiguration(
                "RBM stochastic-reconfiguration metric is singular".into(),
            ));
        };
        for value in step.iter_mut() {
            *value = value.clamp(-1.0, 1.0);
        }
        let scale = -learning_rate;
        let visible = self.model.sites();
        let hidden = self.model.hidden();
        for site in 0..visible {
            self.a[site] += scale * step[site];
        }
        for unit in 0..hidden {
            self.b[unit] += scale * step[visible + unit];
        }
        for unit in 0..hidden {
            for site in 0..visible {
                self.w[unit * visible + site] +=
                    scale * step[visible + hidden + unit * visible + site];
            }
        }
        Ok(mean_energy)
    }

    /// Exact variational energy by enumerating the visible Hilbert space.
    pub fn exact_energy(&self) -> f64 {
        let sites = self.model.sites();
        let dimension = 1usize << sites;
        let mut log_amplitudes = vec![0.0; dimension];
        let mut maximum = f64::NEG_INFINITY;
        for (basis, log_amplitude) in log_amplitudes.iter_mut().enumerate() {
            let spins = basis_spins(basis, sites);
            *log_amplitude = self.log_amplitude(&spins);
            maximum = maximum.max(*log_amplitude);
        }
        let mut normalization = 0.0;
        let mut energy = 0.0;
        for (basis, &log_amplitude) in log_amplitudes.iter().enumerate() {
            let weight = (log_amplitude - maximum).exp();
            let spins = basis_spins(basis, sites);
            normalization += weight;
            energy += weight * self.local_energy_for(&spins);
        }
        energy / normalization
    }

    fn parameter_count(&self) -> usize {
        self.model.sites() + self.model.hidden() + self.model.sites() * self.model.hidden()
    }

    fn log_derivatives(&self) -> DVector<f64> {
        let sites = self.model.sites();
        let hidden = self.model.hidden();
        let mut derivative = DVector::<f64>::zeros(sites + hidden + sites * hidden);
        for site in 0..sites {
            derivative[site] = self.spins[site] as f64;
        }
        for unit in 0..hidden {
            let activation = self.theta(unit).tanh();
            derivative[sites + unit] = activation;
            for site in 0..sites {
                derivative[sites + hidden + unit * sites + site] =
                    self.spins[site] as f64 * activation;
            }
        }
        derivative
    }

    fn flip(&mut self, site: usize, rng: &mut impl Rng) -> bool {
        let ratio = self.ratio_flip_for(&self.spins, site);
        let probability = ratio * ratio;
        if probability >= 1.0 || rng.random::<f64>() < probability {
            self.spins[site] = -self.spins[site];
            true
        } else {
            false
        }
    }

    fn theta(&self, unit: usize) -> f64 {
        self.theta_for(&self.spins, unit)
    }

    fn theta_for(&self, spins: &[i8], unit: usize) -> f64 {
        let sites = self.model.sites();
        self.b[unit]
            + (0..sites)
                .map(|site| self.w[unit * sites + site] * spins[site] as f64)
                .sum::<f64>()
    }

    fn log_amplitude(&self, spins: &[i8]) -> f64 {
        let sites = self.model.sites();
        let hidden = self.model.hidden();
        let mut value: f64 = (0..sites)
            .map(|site| self.a[site] * spins[site] as f64)
            .sum();
        for unit in 0..hidden {
            value += (2.0 * self.theta_for(spins, unit).cosh()).ln();
        }
        value
    }

    fn ratio_flip_for(&self, spins: &[i8], site: usize) -> f64 {
        let sites = self.model.sites();
        let hidden = self.model.hidden();
        let spin = spins[site] as f64;
        let mut log_ratio = -2.0 * self.a[site] * spin;
        for unit in 0..hidden {
            let theta = self.theta_for(spins, unit);
            let shifted = theta - 2.0 * self.w[unit * sites + site] * spin;
            log_ratio += shifted.cosh().ln() - theta.cosh().ln();
        }
        log_ratio.exp()
    }

    fn local_energy_for(&self, spins: &[i8]) -> f64 {
        let mut energy: f64 = -self
            .model
            .graph()
            .edges()
            .iter()
            .map(|edge| {
                self.model.coupling()
                    * edge.weight
                    * (spins[edge.source] * spins[edge.target]) as f64
            })
            .sum::<f64>();
        for site in 0..self.model.sites() {
            energy -= self.model.field() * self.ratio_flip_for(spins, site);
        }
        energy
    }
}

fn basis_spins(basis: usize, sites: usize) -> Vec<i8> {
    (0..sites)
        .map(|site| if (basis >> site) & 1 == 1 { 1 } else { -1 })
        .collect()
}
