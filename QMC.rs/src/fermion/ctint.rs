//! CT-INT for the Hubbard model on a graph.
//!
//! Expanding in `U` gives vertices `(site, tau)` and the configuration weight
//! `(-U)^n det[G0(site_i, tau_i; site_j, tau_j)]^2`. The sign is `(-1)^n`.
//! The expansion order is the interaction-energy estimator
//! `<n>_signed = -beta U <sum_i n_i_up n_i_down>`, so the double occupancy per site is
//! `-<order>_signed / (beta U sites)` after sign correction.
//!
//! `det[G0]^2` (rather than `det[G0^up] det[G0^dn]`) is exact because the
//! [`HubbardModel`] API exposes a single `t` and `mu`, so both spin sectors
//! share one propagator; the reported sign `(-1)^n` is therefore the entire
//! sign of the configuration weight, and every physical value is the
//! sign-weighted average `sum(sign*O) / sum(sign)`. A spin-imbalanced model
//! (spin-dependent hopping or chemical potential) would break the square and
//! is not representable through this API; such a model needs one determinant
//! per spin sector and a signed ratio rather than a squared one.
//!
//! Equal-time observables come from the Dyson equation in
//! [`CtintLatticeSampler::equal_time_green_function`].

use rand::{Rng, RngExt};

use crate::capabilities::determinant::DenseMatrix;

use super::hubbard::{HubbardKernel, HubbardModel};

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

/// Per-configuration equal-time observables, total (not per site) and spin
/// summed, in the convention `H = -t sum_<xy>,s (c^dag c + h.c.) - mu N
/// + U sum_x n_up n_down`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CtintLatticeObservables {
    /// Total particle number `<N>`.
    pub particle_number: f64,
    /// Total kinetic energy `<-t sum_<xy>,s (c^dag_x c_y + h.c.)>`.
    pub kinetic_energy: f64,
    /// Total energy `K - mu <N> + U <D>` with the CT-INT interaction
    /// estimator `U <D> = -order / beta` for the current configuration.
    pub energy: f64,
}

/// Lattice CT-INT configuration and sampler.
#[derive(Debug, Clone)]
pub struct CtintLatticeSampler<M = HubbardModel> {
    model: M,
    vertices: Vec<CtintLatticeVertex>,
    proposals_per_sweep: usize,
    proposed: u64,
    accepted: u64,
}

impl<M: std::ops::Deref<Target = HubbardKernel>> CtintLatticeSampler<M> {
    /// Construct an empty sampler. CT-INT requires `U > 0`.
    pub fn new(model: M, proposals_per_sweep: usize) -> Result<Self, String> {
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
    pub fn model(&self) -> &M {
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

    /// Unsigned order estimator. Multiply by minus the configuration sign for the numerator.
    pub fn double_occupancy(&self) -> f64 {
        self.vertices.len() as f64
            / (self.model.beta() * self.model.interaction() * self.model.site_count() as f64)
    }

    /// Equal-time Green function `G_xy = <c^dag_{y sigma} c_{x sigma}>` of one
    /// spin species for the current configuration, row-major `sites x sites`.
    ///
    /// The estimator is the lattice Dyson equation `G = G0 - G0 M^-1 G0` with
    /// the vertex matrix `M_ij = G0(x_i, tau_i; x_j, tau_j)` and the equal-time
    /// `<c^dag c>` branch on its diagonal (Gull, Millis, Lichtenstein, Troyer
    /// and Werner, Rev. Mod. Phys. 83, 349 (2011), Eqs. (58)-(60)). The two
    /// spin sectors coincide, so one matrix covers both.
    ///
    /// Returns `None` when the vertex matrix is numerically singular. A
    /// singular vertex matrix has zero weight, so Metropolis never accepts one
    /// from a regular configuration; only determinant underflow can produce it.
    ///
    /// Cost is `O(sites^2 order^2 + order^3)` per configuration, so this is a
    /// measurement-time estimator, not a per-proposal one.
    pub fn equal_time_green_function(&self) -> Option<Vec<f64>> {
        let sites = self.model.site_count();
        let order = self.vertices.len();
        let mut green = Vec::with_capacity(sites * sites);
        for row in 0..sites {
            for column in 0..sites {
                green.push(self.model.lattice_green_function(row, column, 0.0));
            }
        }
        if order == 0 {
            return Some(green);
        }
        let inverse = self.vertex_matrix().inverse().ok()?;
        // `head[left * sites + row] = G0(row, x_left, -tau_left)` and
        // `tail[right * sites + column] = G0(x_right, column, tau_right)`.
        let mut head = vec![0.0; order * sites];
        let mut tail = vec![0.0; order * sites];
        for (index, vertex) in self.vertices.iter().enumerate() {
            for site in 0..sites {
                head[index * sites + site] = self.kernel(site, vertex.site, -vertex.time);
                tail[index * sites + site] = self.kernel(vertex.site, site, vertex.time);
            }
        }
        for row in 0..sites {
            for column in 0..sites {
                let mut correction = 0.0;
                for left in 0..order {
                    for right in 0..order {
                        correction += head[left * sites + row]
                            * inverse[(left, right)]
                            * tail[right * sites + column];
                    }
                }
                green[row * sites + column] -= correction;
            }
        }
        Some(green)
    }

    /// Per-configuration equal-time observables, see
    /// [`CtintLatticeObservables`]. `None` mirrors
    /// [`Self::equal_time_green_function`].
    pub fn observables(&self) -> Option<CtintLatticeObservables> {
        let sites = self.model.site_count();
        let green = self.equal_time_green_function()?;
        let mut particle_number = 0.0;
        for site in 0..sites {
            particle_number += 2.0 * green[site * sites + site];
        }
        // `G` is real and symmetric, so `<c^dag_x c_y> = <c^dag_y c_x> = G_xy`
        // and each undirected edge carries both hopping directions. The graph
        // stores one entry per undirected edge with `source < target`.
        let mut kinetic_energy = 0.0;
        for edge in self.model.graph().edges() {
            // One hop term per undirected edge, summed over both directions
            // and both spin species: `-2 t (G_xy + G_yx) = -4 t G_xy`.
            kinetic_energy -= 4.0 * self.model.hopping() * green[edge.source * sites + edge.target];
        }
        let energy = kinetic_energy
            - self.model.chemical_potential() * particle_number
            - self.vertices.len() as f64 / self.model.beta();
        Some(CtintLatticeObservables {
            particle_number,
            kinetic_energy,
            energy,
        })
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
        self.sweep_observed(rng, |_, _, _| {})
    }

    pub(crate) fn sweep_observed(
        &mut self,
        rng: &mut impl Rng,
        mut observe: impl FnMut(usize, &'static str, f64),
    ) -> CtintLatticeSweepReport {
        let proposals = self.proposals_per_sweep;
        let accepted_before = self.accepted;
        for proposal in 0..proposals {
            self.proposed += 1;
            let mut record = |stage, value| observe(proposal, stage, value);
            let accepted = match rng.random::<f64>() {
                x if x < 1.0 / 3.0 => self.insert(rng, &mut record),
                x if x < 2.0 / 3.0 => self.remove(rng, &mut record),
                _ => self.move_vertex(rng, &mut record),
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

    fn insert(&mut self, rng: &mut impl Rng, record: &mut impl FnMut(&'static str, f64)) -> bool {
        let order = self.vertices.len();
        let old_det = self.determinant(&self.vertices);
        record("current_determinant", old_det);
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
        record("candidate_determinant", new_det);
        record("ratio", ratio);
        if rng.random::<f64>() < ratio.min(1.0) {
            self.vertices = candidate;
            true
        } else {
            false
        }
    }

    fn remove(&mut self, rng: &mut impl Rng, record: &mut impl FnMut(&'static str, f64)) -> bool {
        let order = self.vertices.len();
        if order == 0 {
            return false;
        }
        let old_det = self.determinant(&self.vertices);
        record("current_determinant", old_det);
        if old_det.abs() < f64::MIN_POSITIVE {
            return false;
        }
        let index = rng.random_range(0..order);
        let mut candidate = self.vertices.clone();
        candidate.remove(index);
        let new_det = self.determinant(&candidate);
        let ratio = (new_det / old_det).powi(2) * order as f64
            / (self.model.interaction() * self.model.beta() * self.model.site_count() as f64);
        record("candidate_determinant", new_det);
        record("ratio", ratio);
        if rng.random::<f64>() < ratio.min(1.0) {
            self.vertices = candidate;
            true
        } else {
            false
        }
    }

    fn move_vertex(
        &mut self,
        rng: &mut impl Rng,
        record: &mut impl FnMut(&'static str, f64),
    ) -> bool {
        let order = self.vertices.len();
        if order == 0 {
            return false;
        }
        let old_det = self.determinant(&self.vertices);
        record("current_determinant", old_det);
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
        record("candidate_determinant", new_det);
        record("ratio", ratio);
        if rng.random::<f64>() < ratio.min(1.0) {
            self.vertices = candidate;
            true
        } else {
            false
        }
    }

    /// Vertex matrix `M_ij = G0(x_i, tau_i; x_j, tau_j)` in the equal-time
    /// convention used by the sampler.
    fn vertex_matrix(&self) -> DenseMatrix {
        let order = self.vertices.len();
        let mut matrix = DenseMatrix::zeros(order, order);
        for row in 0..order {
            for column in 0..order {
                matrix[(row, column)] = self.kernel(
                    self.vertices[row].site,
                    self.vertices[column].site,
                    self.vertices[row].time - self.vertices[column].time,
                );
            }
        }
        matrix
    }

    /// `G0` with the equal-time branch pinned at `tau = 0`. The raw
    /// [`HubbardModel::lattice_green_function`] resolves a tiny negative `tau`
    /// through `rem_euclid`, which lands on the `tau -> beta` branch; the
    /// vertex matrix and the Dyson sum need one unambiguous `0^-` entry.
    fn kernel(&self, site_i: usize, site_j: usize, tau: f64) -> f64 {
        if tau.abs() < 1e-12 {
            self.model.lattice_green_function(site_i, site_j, 0.0)
        } else {
            self.model.lattice_green_function(site_i, site_j, tau)
        }
    }

    fn determinant(&self, vertices: &[CtintLatticeVertex]) -> f64 {
        if vertices.is_empty() {
            return 1.0;
        }
        let mut matrix = DenseMatrix::zeros(vertices.len(), vertices.len());
        for row in 0..vertices.len() {
            for column in 0..vertices.len() {
                matrix[(row, column)] = self.kernel(
                    vertices[row].site,
                    vertices[column].site,
                    vertices[row].time - vertices[column].time,
                );
            }
        }
        matrix.determinant().unwrap_or(0.0)
    }
}
