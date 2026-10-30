//! CT-AUX for the Hubbard model on a graph.
//!
//! Vertices carry `(site, tau, auxiliary spin)`. With the shifted
//! non-interacting model `mu_0 = mu + U/2`,
//!
//! `N^-1 = e^V - G0 (e^V - 1)`, `cosh(gamma) = 1 + U beta N / (2K)`,
//!
//! and the weight is `det N_up^-1 det N_down^-1`. The expansion order is the
//! interaction-energy estimator
//! `(K - <k>) / beta = U <sum_i [n_i_up n_i_down - (n_i_up+n_i_down)/2]>`.

use rand::{Rng, RngExt};

use crate::capabilities::determinant::DenseMatrix;

use super::hubbard::HubbardModel;

/// One auxiliary vertex.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatticeAuxVertex {
    /// Spatial site.
    pub site: usize,
    /// Imaginary time in `[0, beta)`.
    pub time: f64,
    /// Auxiliary Ising spin, `+-1`.
    pub spin: i8,
}

/// One sweep report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatticeAuxSweepReport {
    /// Expansion order after the sweep.
    pub order: usize,
    /// Sign of the configuration weight.
    pub sign: f64,
    /// Interaction energy per site, `(K - order)/(beta N)`.
    pub interaction_energy: f64,
    /// Accepted proposals in this sweep.
    pub accepted: u64,
    /// Proposed moves in this sweep.
    pub proposed: u64,
}

/// Lattice CT-AUX configuration and sampler.
#[derive(Debug, Clone)]
pub struct LatticeAuxSampler {
    /// Shifted non-interacting model (`mu + U/2`) used for `G0`.
    model: HubbardModel,
    beta: f64,
    k_parameter: f64,
    gamma: f64,
    vertices: Vec<LatticeAuxVertex>,
    proposals_per_sweep: usize,
    proposed: u64,
    accepted: u64,
}

impl LatticeAuxSampler {
    /// Construct from the shifted non-interacting model.
    pub fn new(
        model: HubbardModel,
        k_parameter: f64,
        proposals_per_sweep: usize,
    ) -> Result<Self, String> {
        if model.interaction() <= 0.0 {
            return Err("CT-AUX requires a positive Hubbard interaction".into());
        }
        if !k_parameter.is_finite() || k_parameter <= 0.0 {
            return Err("K must be finite and positive".into());
        }
        if proposals_per_sweep == 0 {
            return Err("proposals_per_sweep must be at least 1".into());
        }
        let interaction = model.interaction();
        let beta = model.beta();
        let sites = model.site_count() as f64;
        let gamma = (1.0 + 0.5 * interaction * beta * sites / k_parameter).acosh();
        Ok(Self {
            model,
            beta,
            k_parameter,
            gamma,
            vertices: Vec::new(),
            proposals_per_sweep,
            proposed: 0,
            accepted: 0,
        })
    }

    /// Shifted non-interacting model.
    pub fn model(&self) -> &HubbardModel {
        &self.model
    }

    /// Auxiliary-field parameter.
    pub fn k_parameter(&self) -> f64 {
        self.k_parameter
    }

    /// Current vertices, time-ordered.
    pub fn vertices(&self) -> &[LatticeAuxVertex] {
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

    /// Interaction energy per site, `(K - order)/(beta N)`.
    pub fn interaction_energy(&self) -> f64 {
        (self.k_parameter - self.vertices.len() as f64)
            / (self.beta * self.model.site_count() as f64)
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
    pub fn sweep(&mut self, rng: &mut impl Rng) -> LatticeAuxSweepReport {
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
        LatticeAuxSweepReport {
            order: self.vertices.len(),
            sign: self.sign(),
            interaction_energy: self.interaction_energy(),
            accepted: self.accepted - accepted_before,
            proposed: proposals as u64,
        }
    }

    fn insert(&mut self, rng: &mut impl Rng) -> bool {
        let order = self.vertices.len();
        let old_weight = self.weight().0;
        if old_weight <= f64::MIN_POSITIVE {
            return false;
        }
        let vertex = LatticeAuxVertex {
            site: rng.random_range(0..self.model.site_count()),
            time: rng.random::<f64>() * self.beta,
            spin: if rng.random::<bool>() { 1 } else { -1 },
        };
        let mut candidate = self.vertices.clone();
        candidate.push(vertex);
        candidate.sort_by(|left, right| left.time.total_cmp(&right.time));
        let new_weight = self.weight_of(&candidate).0;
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
        let old_weight = self.weight().0;
        if old_weight <= f64::MIN_POSITIVE {
            return false;
        }
        let index = rng.random_range(0..order);
        let mut candidate = self.vertices.clone();
        candidate.remove(index);
        let new_weight = self.weight_of(&candidate).0;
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
        let old_weight = self.weight().0;
        if old_weight <= f64::MIN_POSITIVE {
            return false;
        }
        let index = rng.random_range(0..order);
        let mut candidate = self.vertices.clone();
        candidate[index].site = rng.random_range(0..self.model.site_count());
        candidate[index].time = rng.random::<f64>() * self.beta;
        candidate.sort_by(|left, right| left.time.total_cmp(&right.time));
        let new_weight = self.weight_of(&candidate).0;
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
        let old_weight = self.weight().0;
        if old_weight <= f64::MIN_POSITIVE {
            return false;
        }
        let index = rng.random_range(0..order);
        let mut candidate = self.vertices.clone();
        candidate[index].spin = -candidate[index].spin;
        let new_weight = self.weight_of(&candidate).0;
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

    fn weight_of(&self, vertices: &[LatticeAuxVertex]) -> (f64, f64) {
        let up = self.determinant(1, vertices);
        let down = self.determinant(-1, vertices);
        let product = up * down;
        (product.abs(), product.signum())
    }

    fn determinant(&self, spin: i8, vertices: &[LatticeAuxVertex]) -> f64 {
        let order = vertices.len();
        if order == 0 {
            return 1.0;
        }
        let mut green0 = DenseMatrix::zeros(order, order);
        for row in 0..order {
            for column in 0..order {
                green0[(row, column)] = self.green0(
                    vertices[row].site,
                    vertices[row].time,
                    vertices[column].site,
                    vertices[column].time,
                );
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
        matrix.determinant().unwrap_or(0.0)
    }

    /// Paper-convention `G0` with `G(0^+)` on the diagonal.
    fn green0(&self, site_i: usize, time_i: f64, site_j: usize, time_j: f64) -> f64 {
        let delta = time_i - time_j;
        if delta.abs() < 1e-12 {
            if site_i == site_j {
                1.0 - self.model.lattice_green_function(site_i, site_j, 0.0)
            } else {
                -self.model.lattice_green_function(site_i, site_j, 0.0)
            }
        } else {
            -self.model.lattice_green_function(site_i, site_j, delta)
        }
    }
}
