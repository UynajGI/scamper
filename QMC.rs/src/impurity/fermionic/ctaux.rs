//! CT-AUX sampler for the single-impurity Anderson model.
//!
//! The interaction vertex is decomposed with an auxiliary Ising spin:
//!
//! `exp(-dt U (n_up-1/2)(n_down-1/2))`
//! `  -> 1/2 sum_s exp(gamma s (n_up - n_down))`,
//! `cosh(gamma) = 1 + U beta / (2 K)`.
//!
//! With `N^-1 = e^V - G0 (e^V - 1)` and the paper convention
//! `G0(0^+) = 1 - <n>`, the configuration weight is
//! `det N_up^-1 det N_down^-1`. The auxiliary expansion order is the
//! physical estimator `K - beta U <n_up n_down - (n_up+n_down)/2>`
//! (Gull et al. 2011, Eq. 86).

use rand::{Rng, RngExt};

use crate::capabilities::determinant::{DenseMatrix, InverseMatrix, MatrixError};
use crate::impurity::ImpurityError;

use super::siam::SiamModel;

/// One auxiliary vertex.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CauxVertex {
    /// Imaginary time in `[0, beta)`.
    pub time: f64,
    /// Auxiliary Ising spin, `+-1`.
    pub spin: i8,
}

/// One sweep report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CauxSweepReport {
    /// Expansion order after the sweep.
    pub order: usize,
    /// Sign of the configuration weight.
    pub sign: f64,
    /// Interaction-energy estimator `(K - order)/beta`.
    pub interaction_energy: f64,
    /// Accepted proposals in this sweep.
    pub accepted: u64,
    /// Proposed moves in this sweep.
    pub proposed: u64,
}

/// CT-AUX configuration and Metropolis sampler.
#[derive(Debug, Clone)]
pub struct CauxSampler {
    /// Shifted non-interacting model: `epsilon_d + U/2`.
    model: SiamModel,
    beta: f64,
    k_parameter: f64,
    gamma: f64,
    vertices: Vec<CauxVertex>,
    proposals_per_sweep: usize,
    proposed: u64,
    accepted: u64,
}

impl CauxSampler {
    /// Construct a sampler from the original SIAM parameters.
    pub fn new(
        original: &SiamModel,
        k_parameter: f64,
        proposals_per_sweep: usize,
    ) -> Result<Self, ImpurityError> {
        if !k_parameter.is_finite() || k_parameter <= 0.0 {
            return Err(ImpurityError::parameter(
                "K",
                format!("must be finite and positive, got {k_parameter}"),
            ));
        }
        if proposals_per_sweep == 0 {
            return Err(ImpurityError::parameter(
                "proposals_per_sweep",
                "must be at least 1",
            ));
        }
        let interaction = original.interaction();
        let beta = original.beta();
        let shifted = SiamModel::new(
            original.impurity_energy() + 0.5 * interaction,
            interaction,
            beta,
            original.bath().to_vec(),
        )?;
        let gamma = (1.0 + 0.5 * interaction * beta / k_parameter).acosh();
        Ok(Self {
            model: shifted,
            beta,
            k_parameter,
            gamma,
            vertices: Vec::new(),
            proposals_per_sweep,
            proposed: 0,
            accepted: 0,
        })
    }

    /// Shifted non-interacting model used for `G0`.
    pub fn model(&self) -> &SiamModel {
        &self.model
    }

    /// Auxiliary-field parameter `K`.
    pub fn k_parameter(&self) -> f64 {
        self.k_parameter
    }

    /// Current vertices, time-ordered.
    pub fn vertices(&self) -> &[CauxVertex] {
        &self.vertices
    }

    /// Expansion order.
    pub fn order(&self) -> usize {
        self.vertices.len()
    }

    /// Configuration sign.
    pub fn sign(&self) -> f64 {
        self.weight().1
    }

    /// Physical interaction-energy estimator `(K - order)/beta`.
    pub fn interaction_energy(&self) -> f64 {
        (self.k_parameter - self.vertices.len() as f64) / self.beta
    }

    /// Overall acceptance rate.
    pub fn acceptance(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    /// One sweep of insert/remove/move/spin-flip proposals.
    pub fn sweep(&mut self, rng: &mut impl Rng) -> CauxSweepReport {
        let proposals = self.proposals_per_sweep.max(self.vertices.len() + 1);
        let accepted_before = self.accepted;
        for _ in 0..proposals {
            self.proposed += 1;
            let accepted = match rng.random::<f64>() {
                x if x < 0.25 => self.insert(rng),
                x if x < 0.5 => self.remove(rng),
                x if x < 0.75 => self.move_vertex(rng),
                _ => self.flip_spin(rng),
            };
            if accepted {
                self.accepted += 1;
            }
        }
        CauxSweepReport {
            order: self.vertices.len(),
            sign: self.sign(),
            interaction_energy: self.interaction_energy(),
            accepted: self.accepted - accepted_before,
            proposed: proposals as u64,
        }
    }

    fn insert(&mut self, rng: &mut impl Rng) -> bool {
        let order = self.vertices.len();
        let (old_weight, _) = self.weight();
        if old_weight <= f64::MIN_POSITIVE {
            return false;
        }
        let vertex = CauxVertex {
            time: rng.random::<f64>() * self.beta,
            spin: if rng.random::<bool>() { 1 } else { -1 },
        };
        let mut candidate = self.vertices.clone();
        candidate.push(vertex);
        candidate.sort_by(|left, right| left.time.total_cmp(&right.time));
        let (new_weight, _) = self.weight_of(&candidate);
        let ratio = new_weight / old_weight * self.k_parameter / (order + 1) as f64;
        if rng.random::<f64>() < ratio.min(1.0) {
            self.vertices = candidate;
            true
        } else {
            false
        }
    }

    fn remove(&mut self, rng: &mut impl Rng) -> bool {
        let order = self.vertices.len();
        if order == 0 {
            return false;
        }
        let (old_weight, _) = self.weight();
        if old_weight <= f64::MIN_POSITIVE {
            return false;
        }
        let index = rng.random_range(0..order);
        let mut candidate = self.vertices.clone();
        candidate.remove(index);
        let (new_weight, _) = self.weight_of(&candidate);
        let ratio = new_weight / old_weight * order as f64 / self.k_parameter;
        if rng.random::<f64>() < ratio.min(1.0) {
            self.vertices = candidate;
            true
        } else {
            false
        }
    }

    fn move_vertex(&mut self, rng: &mut impl Rng) -> bool {
        let order = self.vertices.len();
        if order == 0 {
            return false;
        }
        let (old_weight, _) = self.weight();
        if old_weight <= f64::MIN_POSITIVE {
            return false;
        }
        let index = rng.random_range(0..order);
        let mut candidate = self.vertices.clone();
        candidate[index].time = rng.random::<f64>() * self.beta;
        candidate.sort_by(|left, right| left.time.total_cmp(&right.time));
        let (new_weight, _) = self.weight_of(&candidate);
        let ratio = new_weight / old_weight;
        if rng.random::<f64>() < ratio.min(1.0) {
            self.vertices = candidate;
            true
        } else {
            false
        }
    }

    fn flip_spin(&mut self, rng: &mut impl Rng) -> bool {
        let order = self.vertices.len();
        if order == 0 {
            return false;
        }
        let (old_weight, _) = self.weight();
        if old_weight <= f64::MIN_POSITIVE {
            return false;
        }
        let index = rng.random_range(0..order);
        let mut candidate = self.vertices.clone();
        candidate[index].spin = -candidate[index].spin;
        let (new_weight, _) = self.weight_of(&candidate);
        let ratio = new_weight / old_weight;
        if rng.random::<f64>() < ratio.min(1.0) {
            self.vertices = candidate;
            true
        } else {
            false
        }
    }

    fn weight(&self) -> (f64, f64) {
        self.weight_of(&self.vertices)
    }

    fn weight_of(&self, vertices: &[CauxVertex]) -> (f64, f64) {
        let up = self.determinant(1, vertices);
        let down = self.determinant(-1, vertices);
        let product = up * down;
        (product.abs(), product.signum())
    }

    fn determinant(&self, spin: i8, vertices: &[CauxVertex]) -> f64 {
        self.determinant_matrix(spin, vertices)
            .determinant()
            .unwrap_or(0.0)
    }

    fn determinant_matrix(&self, spin: i8, vertices: &[CauxVertex]) -> DenseMatrix {
        let order = vertices.len();
        let mut green0 = DenseMatrix::zeros(order, order);
        let diagonal = 1.0 - self.model.equal_time_less();
        for row in 0..order {
            for column in 0..order {
                green0[(row, column)] = if row == column {
                    diagonal
                } else {
                    -self
                        .model
                        .green_function(vertices[row].time - vertices[column].time)
                };
            }
        }
        let mut exponent = vec![0.0; order];
        for (index, vertex) in vertices.iter().enumerate() {
            exponent[index] = (self.gamma * f64::from(spin) * f64::from(vertex.spin)).exp();
        }
        let mut matrix = DenseMatrix::zeros(order, order);
        for row in 0..order {
            for column in 0..order {
                matrix[(row, column)] = -green0[(row, column)] * (exponent[column] - 1.0);
                if row == column {
                    matrix[(row, column)] += exponent[row];
                }
            }
        }
        matrix
    }

    /// Paper-convention non-interacting Green's function
    /// (`G(0^+) = 1 - <n>`, off-diagonal `-G_ours`).
    fn paper_green0(&self, tau: f64) -> f64 {
        if tau.abs() < 1e-12 {
            1.0 - self.model.equal_time_less()
        } else {
            -self.model.green_function(tau)
        }
    }

    /// Interacting impurity Green's function on a `tau` grid.
    ///
    /// `G(tau) = G0(tau) + sum_lm G0(tau-tau_l) [(e^V-1) N]_lm G0(tau_m)`
    /// (Gull et al. 2011, Eq. 83), with `N` the inverse of the determinant
    /// matrix. The result is in the paper convention
    /// `G(0^+) = 1 - <n>`; negate to compare with `-<T d d^dag>`.
    pub fn green_function_grid(&self, taus: &[f64]) -> Result<Vec<f64>, MatrixError> {
        let order = self.vertices.len();
        if order == 0 {
            return Ok(taus.iter().map(|&tau| self.paper_green0(tau)).collect());
        }
        let matrix = self.determinant_matrix(1, &self.vertices);
        let inverse = InverseMatrix::new(&matrix)?;
        let exponent: Vec<f64> = self
            .vertices
            .iter()
            .map(|vertex| (self.gamma * f64::from(vertex.spin)).exp())
            .collect();
        let mut values = Vec::with_capacity(taus.len());
        for &tau in taus {
            let mut correction = 0.0;
            for (row, (vertex_row, &exponent_row)) in
                self.vertices.iter().zip(&exponent).enumerate()
            {
                let left = self.paper_green0(tau - vertex_row.time);
                let factor = exponent_row - 1.0;
                for (column, vertex_column) in self.vertices.iter().enumerate() {
                    correction += left
                        * factor
                        * inverse.inverse()[(row, column)]
                        * self.paper_green0(vertex_column.time);
                }
            }
            values.push(self.paper_green0(tau) + correction);
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::impurity::fermionic::siam::BathLevel;

    #[test]
    fn zero_order_weight_is_one() {
        let model = SiamModel::new(-0.5, 1.0, 2.0, Vec::new()).expect("model");
        let sampler = CauxSampler::new(&model, 1.0, 16).expect("sampler");
        assert_eq!(sampler.weight(), (1.0, 1.0));
        assert_eq!(sampler.determinant(1, &[]), 1.0);
    }

    #[test]
    fn single_vertex_determinant_matches_the_formula() {
        let model = SiamModel::new(
            -0.5,
            1.0,
            2.0,
            vec![BathLevel::new(0.0, 0.5).expect("bath")],
        )
        .expect("model");
        let sampler = CauxSampler::new(&model, 1.0, 16).expect("sampler");
        let vertex = CauxVertex { time: 0.3, spin: 1 };
        let g0 = 1.0 - sampler.model.equal_time_less();
        let exponent = sampler.gamma.exp();
        let expected = exponent - g0 * (exponent - 1.0);
        assert!((sampler.determinant(1, &[vertex]) - expected).abs() < 1e-12);
        let exponent_down = (-sampler.gamma).exp();
        let expected_down = exponent_down - g0 * (exponent_down - 1.0);
        assert!((sampler.determinant(-1, &[vertex]) - expected_down).abs() < 1e-12);
    }
}
