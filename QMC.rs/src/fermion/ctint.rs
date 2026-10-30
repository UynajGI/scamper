//! CT-INT for the Hubbard model on a graph.
//!
//! Expanding in `U` gives vertices `(site, tau)` and the configuration weight
//! `(-U)^n det[G0(site_i, tau_i; site_j, tau_j)]^2`. The sign is `(-1)^n`.
//! The expansion order is the interaction-energy estimator
//! `<n> = beta U <sum_i n_i_up n_i_down>`, so the double occupancy per site is
//! `order / (beta U sites)` after sign correction.

use rand::{Rng, RngExt};

use crate::capabilities::determinant::DenseMatrix;

use super::hubbard::HubbardModel;

/// One interaction vertex.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CtintLatticeVertex {
    /// Spatial site.
    pub site: usize,
    /// Imaginary time in `[0, beta)`.
    pub time: f64,
}

/// One sweep report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CtintLatticeSweepReport {
    /// Expansion order after the sweep.
    pub order: usize,
    /// Sign `(-1)^order`.
    pub sign: f64,
    /// Accepted proposals in this sweep.
    pub accepted: u64,
    /// Proposed moves in this sweep.
    pub proposed: u64,
}

/// Lattice CT-INT configuration and sampler.
#[derive(Debug, Clone)]
pub struct CtintLatticeSampler {
    model: HubbardModel,
    vertices: Vec<CtintLatticeVertex>,
    proposals_per_sweep: usize,
    proposed: u64,
    accepted: u64,
}

impl CtintLatticeSampler {
    /// Construct an empty sampler. CT-INT requires `U > 0`.
    pub fn new(model: HubbardModel, proposals_per_sweep: usize) -> Result<Self, String> {
        if model.interaction() <= 0.0 {
            return Err("CT-INT requires a positive Hubbard interaction".into());
        }
        if proposals_per_sweep == 0 {
            return Err("proposals_per_sweep must be at least 1".into());
        }
        Ok(Self {
            model,
            vertices: Vec::new(),
            proposals_per_sweep,
            proposed: 0,
            accepted: 0,
        })
    }

    /// Model parameters.
    pub fn model(&self) -> &HubbardModel {
        &self.model
    }

    /// Current vertices, time-ordered.
    pub fn vertices(&self) -> &[CtintLatticeVertex] {
        &self.vertices
    }

    /// Expansion order.
    pub fn order(&self) -> usize {
        self.vertices.len()
    }

    /// Configuration sign `(-1)^order`.
    pub fn sign(&self) -> f64 {
        if self.vertices.len().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    }

    /// Double occupancy per site implied by the expansion order.
    pub fn double_occupancy(&self) -> f64 {
        self.vertices.len() as f64
            / (self.model.beta() * self.model.interaction() * self.model.site_count() as f64)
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
    pub fn sweep(&mut self, rng: &mut impl Rng) -> CtintLatticeSweepReport {
        let proposals = self.proposals_per_sweep.max(self.vertices.len() + 1);
        let accepted_before = self.accepted;
        for _ in 0..proposals {
            self.proposed += 1;
            let accepted = match rng.random::<f64>() {
                x if x < 1.0 / 3.0 => self.insert(rng),
                x if x < 2.0 / 3.0 => self.remove(rng),
                _ => self.move_vertex(rng),
            };
            if accepted {
                self.accepted += 1;
            }
        }
        CtintLatticeSweepReport {
            order: self.vertices.len(),
            sign: self.sign(),
            accepted: self.accepted - accepted_before,
            proposed: proposals as u64,
        }
    }

    fn insert(&mut self, rng: &mut impl Rng) -> bool {
        let order = self.vertices.len();
        let old_det = self.determinant(&self.vertices);
        if old_det.abs() < f64::MIN_POSITIVE {
            return false;
        }
        let vertex = CtintLatticeVertex {
            site: rng.random_range(0..self.model.site_count()),
            time: rng.random::<f64>() * self.model.beta(),
        };
        let mut candidate = self.vertices.clone();
        candidate.push(vertex);
        candidate.sort_by(|left, right| left.time.total_cmp(&right.time));
        let new_det = self.determinant(&candidate);
        // The expansion measure is `U sum_i int dtau`; the proposal picks
        // one of N sites uniformly, so the site sum leaves the explicit N.
        let ratio = (new_det / old_det).powi(2)
            * self.model.interaction()
            * self.model.beta()
            * self.model.site_count() as f64
            / (order + 1) as f64;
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
        let old_det = self.determinant(&self.vertices);
        if old_det.abs() < f64::MIN_POSITIVE {
            return false;
        }
        let index = rng.random_range(0..order);
        let mut candidate = self.vertices.clone();
        candidate.remove(index);
        let new_det = self.determinant(&candidate);
        let ratio = (new_det / old_det).powi(2) * order as f64
            / (self.model.interaction() * self.model.beta() * self.model.site_count() as f64);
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
        let old_det = self.determinant(&self.vertices);
        if old_det.abs() < f64::MIN_POSITIVE {
            return false;
        }
        let index = rng.random_range(0..order);
        let mut candidate = self.vertices.clone();
        candidate[index].site = rng.random_range(0..self.model.site_count());
        candidate[index].time = rng.random::<f64>() * self.model.beta();
        candidate.sort_by(|left, right| left.time.total_cmp(&right.time));
        let new_det = self.determinant(&candidate);
        let ratio = (new_det / old_det).powi(2);
        if rng.random::<f64>() < ratio.min(1.0) {
            self.vertices = candidate;
            true
        } else {
            false
        }
    }

    fn determinant(&self, vertices: &[CtintLatticeVertex]) -> f64 {
        let order = vertices.len();
        if order == 0 {
            return 1.0;
        }
        let mut matrix = DenseMatrix::zeros(order, order);
        for row in 0..order {
            for column in 0..order {
                matrix[(row, column)] = self.model.lattice_green_function(
                    vertices[row].site,
                    vertices[column].site,
                    vertices[row].time - vertices[column].time,
                );
            }
        }
        matrix.determinant().unwrap_or(0.0)
    }
}
