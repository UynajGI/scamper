//! CT-INT sampler for the single-impurity Anderson model.
//!
//! The interaction expansion is
//!
//! `Z = Z0 sum_n (-U)^n / n! int prod_i dtau_i det[G0(tau_i - tau_j)]^2`.
//!
//! The determinant is recomputed from scratch for each proposal. This is the
//! reference implementation; a production version would carry the inverse and
//! use Schur-complement / Sherman-Morrison updates.

use rand::{Rng, RngExt};

use crate::capabilities::determinant::{DenseMatrix, InverseMatrix, MatrixError};
use crate::impurity::ImpurityError;

use super::siam::SiamModel;

/// One sweep report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CtiSweepReport {
    /// Expansion order after the sweep.
    pub order: usize,
    /// Sign of the configuration, `(-1)^order`.
    pub sign: f64,
    /// Accepted proposals in this sweep.
    pub accepted: u64,
    /// Proposed moves in this sweep.
    pub proposed: u64,
}

/// CT-INT configuration and Metropolis sampler.
#[derive(Debug, Clone)]
pub struct CtiSampler {
    model: SiamModel,
    times: Vec<f64>,
    proposals_per_sweep: usize,
    proposed: u64,
    accepted: u64,
}

impl CtiSampler {
    /// Construct an empty sampler.
    pub fn new(model: SiamModel, proposals_per_sweep: usize) -> Result<Self, ImpurityError> {
        if proposals_per_sweep == 0 {
            return Err(ImpurityError::parameter(
                "proposals_per_sweep",
                "must be at least 1",
            ));
        }
        Ok(Self {
            model,
            times: Vec::new(),
            proposals_per_sweep,
            proposed: 0,
            accepted: 0,
        })
    }

    /// Model parameters.
    pub fn model(&self) -> &SiamModel {
        &self.model
    }

    /// Current vertex times, sorted.
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// Expansion order.
    pub fn order(&self) -> usize {
        self.times.len()
    }

    /// Configuration sign `(-1)^order` for `U > 0`.
    pub fn sign(&self) -> f64 {
        if self.times.len().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    }

    /// Double occupancy implied by the expansion order for one sample.
    pub fn double_occupancy(&self) -> f64 {
        self.times.len() as f64 / (self.model.beta() * self.model.interaction())
    }

    /// Overall acceptance rate.
    pub fn acceptance(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    /// One sweep of insert/remove/move proposals.
    pub fn sweep(&mut self, rng: &mut impl Rng) -> CtiSweepReport {
        let proposals = self.proposals_per_sweep.max(self.times.len() + 1);
        let accepted_before = self.accepted;
        for _ in 0..proposals {
            self.proposed += 1;
            // Insert/remove/move are equiprobable at every order. Keeping the
            // probabilities symmetric at n = 0 is required for detailed
            // balance; remove/move are simply rejected on an empty set.
            let accepted = match rng.random::<f64>() {
                x if x < 1.0 / 3.0 => self.insert(rng),
                x if x < 2.0 / 3.0 => self.remove(rng),
                _ => self.move_vertex(rng),
            };
            if accepted {
                self.accepted += 1;
            }
        }
        CtiSweepReport {
            order: self.times.len(),
            sign: self.sign(),
            accepted: self.accepted - accepted_before,
            proposed: proposals as u64,
        }
    }

    fn insert(&mut self, rng: &mut impl Rng) -> bool {
        let n = self.times.len();
        let tau = rng.random::<f64>() * self.model.beta();
        let old_det = self.determinant(&self.times);
        if old_det.abs() < f64::MIN_POSITIVE {
            return false;
        }
        let mut candidate = self.times.clone();
        candidate.push(tau);
        candidate.sort_by(f64::total_cmp);
        let new_det = self.determinant(&candidate);
        let ratio = (new_det / old_det).powi(2) * self.model.interaction() * self.model.beta()
            / (n + 1) as f64;
        if rng.random::<f64>() < ratio.min(1.0) {
            self.times = candidate;
            true
        } else {
            false
        }
    }

    fn remove(&mut self, rng: &mut impl Rng) -> bool {
        let n = self.times.len();
        if n == 0 {
            return false;
        }
        let index = rng.random_range(0..n);
        let old_det = self.determinant(&self.times);
        if old_det.abs() < f64::MIN_POSITIVE {
            return false;
        }
        let mut candidate = self.times.clone();
        candidate.remove(index);
        let new_det = self.determinant(&candidate);
        let ratio =
            (new_det / old_det).powi(2) * n as f64 / (self.model.interaction() * self.model.beta());
        if rng.random::<f64>() < ratio.min(1.0) {
            self.times = candidate;
            true
        } else {
            false
        }
    }

    fn move_vertex(&mut self, rng: &mut impl Rng) -> bool {
        let n = self.times.len();
        if n == 0 {
            return false;
        }
        let index = rng.random_range(0..n);
        let tau = rng.random::<f64>() * self.model.beta();
        let old_det = self.determinant(&self.times);
        if old_det.abs() < f64::MIN_POSITIVE {
            return false;
        }
        let mut candidate = self.times.clone();
        candidate[index] = tau;
        candidate.sort_by(f64::total_cmp);
        let new_det = self.determinant(&candidate);
        let ratio = (new_det / old_det).powi(2);
        if rng.random::<f64>() < ratio.min(1.0) {
            self.times = candidate;
            true
        } else {
            false
        }
    }

    fn determinant(&self, times: &[f64]) -> f64 {
        let n = times.len();
        if n == 0 {
            return 1.0;
        }
        let mut matrix = DenseMatrix::zeros(n, n);
        for row in 0..n {
            for column in 0..n {
                matrix[(row, column)] = self.model.green_function(times[row] - times[column]);
            }
        }
        matrix.determinant().unwrap_or(0.0)
    }

    /// Interacting impurity Green's function on a `tau` grid.
    ///
    /// Dyson form in the vertex representation:
    /// `G(tau) = G0(tau) - sum_ij G0(tau - tau_i) M^-1_ij G0(tau_j)`.
    pub fn green_function_grid(&self, taus: &[f64]) -> Result<Vec<f64>, MatrixError> {
        let order = self.times.len();
        if order == 0 {
            return Ok(taus
                .iter()
                .map(|&tau| self.model.green_function(tau))
                .collect());
        }
        let mut matrix = DenseMatrix::zeros(order, order);
        for row in 0..order {
            for column in 0..order {
                matrix[(row, column)] = self
                    .model
                    .green_function(self.times[row] - self.times[column]);
            }
        }
        let inverse = InverseMatrix::new(&matrix)?;
        let mut values = Vec::with_capacity(taus.len());
        for &tau in taus {
            let mut correction = 0.0;
            for row in 0..order {
                let left = self.model.green_function(tau - self.times[row]);
                for column in 0..order {
                    correction += left
                        * inverse.inverse()[(row, column)]
                        * self.model.green_function(self.times[column]);
                }
            }
            values.push(self.model.green_function(tau) - correction);
        }
        Ok(values)
    }
}
