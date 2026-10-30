//! Time-dependent variational Monte Carlo with a complex RBM.
//!
//! The Dirac-Frenkel variational principle for the holomorphic RBM
//! parameters gives
//!
//! `i S dtheta/dt = g`,  `S_ij = <O_i^* O_j> - <O_i^*><O_j>`,
//! `g_i = <O_i^* E_L> - <O_i^*><E_L>`,
//!
//! with `O_i = d ln psi / d theta_i`. Each step samples `|psi|^2`, estimates
//! `S` and `g`, solves `(S + lambda I) step = g`, and advances
//! `theta <- theta - i dt step`. The initial state can be copied from a
//! trained real RBM.

use nalgebra::{Complex, DMatrix, DVector};
use rand::{Rng, RngExt};

use crate::lattice::error::LatticeQmcError;

use super::model::RbmTfimModel;
use super::sampler::RbmTfimSampler;

type C = Complex<f64>;

/// Complex RBM evolved by t-VMC.
#[derive(Debug, Clone)]
pub struct TvmcTfimSampler {
    model: RbmTfimModel,
    spins: Vec<i8>,
    a: Vec<C>,
    b: Vec<C>,
    w: Vec<C>,
    moves_per_sweep: usize,
    time_step: f64,
    proposed: u64,
    accepted: u64,
}

impl TvmcTfimSampler {
    /// Copy the parameters of a trained real RBM into a complex sampler.
    pub fn from_real(
        model: RbmTfimModel,
        real: &RbmTfimSampler,
        moves_per_sweep: usize,
        time_step: f64,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        if model.sites() != real.model().sites() || model.hidden() != real.model().hidden() {
            return Err(LatticeQmcError::parameter(
                "model",
                "the real and complex RBMs must have the same geometry and width",
            ));
        }
        if moves_per_sweep == 0 {
            return Err(LatticeQmcError::parameter(
                "moves_per_sweep",
                "must be at least 1",
            ));
        }
        if !time_step.is_finite() || time_step <= 0.0 {
            return Err(LatticeQmcError::parameter(
                "time_step",
                "must be finite and positive",
            ));
        }
        let sites = model.sites();
        let spins = (0..sites)
            .map(|_| if rng.random::<bool>() { 1 } else { -1 })
            .collect();
        Ok(Self {
            model,
            spins,
            a: real
                .visible_biases()
                .iter()
                .map(|&value| C::new(value, 0.0))
                .collect(),
            b: real
                .hidden_biases()
                .iter()
                .map(|&value| C::new(value, 0.0))
                .collect(),
            w: real
                .weights()
                .iter()
                .map(|&value| C::new(value, 0.0))
                .collect(),
            moves_per_sweep,
            time_step,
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

    /// Complex visible biases.
    pub fn visible_biases(&self) -> &[C] {
        &self.a
    }

    /// Complex hidden biases.
    pub fn hidden_biases(&self) -> &[C] {
        &self.b
    }

    /// Complex weights, row-major `hidden x sites`.
    pub fn weights(&self) -> &[C] {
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

    /// One Metropolis sweep of single-spin flips against `|psi|^2`.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        let sites = self.model.sites();
        for _ in 0..self.moves_per_sweep {
            let site = rng.random_range(0..sites);
            self.proposed += 1;
            let ratio = self.ratio_flip_for(&self.spins, site);
            let probability = ratio.norm_sqr();
            if probability >= 1.0 || rng.random::<f64>() < probability {
                self.spins[site] = -self.spins[site];
                self.accepted += 1;
            }
        }
    }

    /// Complex local energy of the current configuration.
    pub fn local_energy(&self) -> C {
        let mut energy = C::new(0.0, 0.0);
        for edge in self.model.graph().edges() {
            let product = (self.spins[edge.source] * self.spins[edge.target]) as f64;
            energy -= C::new(self.model.coupling() * edge.weight * product, 0.0);
        }
        for site in 0..self.model.sites() {
            energy -= C::new(self.model.field(), 0.0) * self.ratio_flip_for(&self.spins, site);
        }
        energy
    }

    /// One t-VMC step: estimate the metric and gradient, then advance.
    pub fn step(
        &mut self,
        rng: &mut impl Rng,
        samples: usize,
        regularization: f64,
    ) -> Result<(), LatticeQmcError> {
        if samples == 0 || !regularization.is_finite() || regularization < 0.0 {
            return Err(LatticeQmcError::parameter(
                "tvmc",
                "samples must be positive and regularization non-negative",
            ));
        }
        let parameters = self.parameter_count();
        let mut mean_energy = C::new(0.0, 0.0);
        let mut mean_derivative = DVector::<C>::zeros(parameters);
        let mut second_moment = DMatrix::<C>::zeros(parameters, parameters);
        let mut mean_energy_derivative = DVector::<C>::zeros(parameters);
        for _ in 0..samples {
            self.sweep(rng);
            let energy = self.local_energy();
            let derivative = self.log_derivatives();
            mean_energy += energy;
            for row in 0..parameters {
                mean_derivative[row] += derivative[row];
                mean_energy_derivative[row] += derivative[row].conj() * energy;
                for column in 0..parameters {
                    second_moment[(row, column)] += derivative[row].conj() * derivative[column];
                }
            }
        }
        let count = samples as f64;
        mean_energy /= C::new(count, 0.0);
        mean_derivative /= C::new(count, 0.0);
        mean_energy_derivative /= C::new(count, 0.0);
        second_moment /= C::new(count, 0.0);
        let mut metric = DMatrix::<C>::zeros(parameters, parameters);
        let mut gradient = DVector::<C>::zeros(parameters);
        for row in 0..parameters {
            gradient[row] = mean_energy_derivative[row] - mean_derivative[row].conj() * mean_energy;
            for column in 0..parameters {
                metric[(row, column)] = second_moment[(row, column)]
                    - mean_derivative[row].conj() * mean_derivative[column];
            }
            metric[(row, row)] += regularization;
        }
        let Some(mut solution) = metric.lu().solve(&gradient) else {
            return Err(LatticeQmcError::InvalidConfiguration(
                "t-VMC metric is singular".into(),
            ));
        };
        let largest = solution
            .iter()
            .fold(0.0_f64, |largest, value| largest.max(value.norm()));
        if largest > 1.0 {
            solution /= C::new(largest, 0.0);
        }
        let phase = C::new(0.0, -self.time_step);
        let visible = self.model.sites();
        let hidden = self.model.hidden();
        for site in 0..visible {
            self.a[site] += phase * solution[site];
        }
        for unit in 0..hidden {
            self.b[unit] += phase * solution[visible + unit];
        }
        for unit in 0..hidden {
            for site in 0..visible {
                self.w[unit * visible + site] +=
                    phase * solution[visible + hidden + unit * visible + site];
            }
        }
        Ok(())
    }

    /// Sample `sigma_z` on one site against `|psi|^2`.
    pub fn measure_sigma_z(&mut self, site: usize, samples: usize, rng: &mut impl Rng) -> f64 {
        let mut sum = 0.0;
        for _ in 0..samples {
            self.sweep(rng);
            sum += self.spins[site] as f64;
        }
        sum / samples as f64
    }

    /// Sample `sigma_z(site_a) sigma_z(site_b)` against `|psi|^2`.
    pub fn measure_correlation_z(
        &mut self,
        site_a: usize,
        site_b: usize,
        samples: usize,
        rng: &mut impl Rng,
    ) -> f64 {
        let mut sum = 0.0;
        for _ in 0..samples {
            self.sweep(rng);
            sum += (self.spins[site_a] * self.spins[site_b]) as f64;
        }
        sum / samples as f64
    }

    fn parameter_count(&self) -> usize {
        self.model.sites() + self.model.hidden() + self.model.sites() * self.model.hidden()
    }

    fn log_derivatives(&self) -> DVector<C> {
        let sites = self.model.sites();
        let hidden = self.model.hidden();
        let mut derivative = DVector::<C>::zeros(sites + hidden + sites * hidden);
        for site in 0..sites {
            derivative[site] = C::new(self.spins[site] as f64, 0.0);
        }
        for unit in 0..hidden {
            let activation = self.theta(unit).tanh();
            derivative[sites + unit] = activation;
            for site in 0..sites {
                derivative[sites + hidden + unit * sites + site] =
                    C::new(self.spins[site] as f64, 0.0) * activation;
            }
        }
        derivative
    }

    fn theta(&self, unit: usize) -> C {
        self.theta_for(&self.spins, unit)
    }

    fn theta_for(&self, spins: &[i8], unit: usize) -> C {
        let sites = self.model.sites();
        let mut value = self.b[unit];
        for (site, &spin) in spins.iter().take(sites).enumerate() {
            value += self.w[unit * sites + site] * spin as f64;
        }
        value
    }

    fn ratio_flip_for(&self, spins: &[i8], site: usize) -> C {
        let sites = self.model.sites();
        let hidden = self.model.hidden();
        let spin = spins[site] as f64;
        let mut log_ratio = C::new(-2.0 * self.a[site].re * spin, -2.0 * self.a[site].im * spin);
        for unit in 0..hidden {
            let theta = self.theta_for(spins, unit);
            let shifted = theta - 2.0 * self.w[unit * sites + site] * spin;
            log_ratio += (shifted.cosh() / theta.cosh()).ln();
        }
        log_ratio.exp()
    }
}
