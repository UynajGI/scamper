//! CT-AUX for the Hubbard model on a graph.
//!
//! Vertices carry `(site, tau, auxiliary spin)`. The sampler expands the
//! interaction of [`HubbardModel`],
//!
//! `U sum_i (n_i_up - 1/2)(n_i_down - 1/2)`
//! `  = U sum_i [n_i_up n_i_down - (n_i_up+n_i_down)/2] + U N / 4`,
//!
//! around its non-interacting part `H0 = -t sum c^dag c - mu sum n`, so the
//! model passed to [`LatticeAuxSampler::new`] carries the physical `mu`
//! (Gull et al. 2011, Sec. IV). The `mu + U/2` shift belongs to the unshifted
//! `U sum n_up n_down` splitting of CT-INT, not to this expansion.
//!
//! The auxiliary-field identity (Gull et al. 2011, Eqs. 69-70)
//!
//! `1 - (beta U / K) sum_i [n_i_up n_i_down - (n_i_up+n_i_down)/2]`
//! `  = (1 / (2 N)) sum_{i, s=+-1} exp(gamma s (n_i_up - n_i_down))`,
//! `cosh(gamma) = 1 + U beta N / (2K)`,
//!
//! gives `N^-1 = e^V - G0 (e^V - 1)` and the weight
//! `det N_up^-1 det N_down^-1` (Gull et al. 2011, Eqs. 73-75). The expansion
//! order obeys `(K - <k>) / beta = U sum_i <n_i_up n_i_down - (n_i_up+n_i_down)/2>`
//! (Eq. 86), so [`LatticeAuxSampler::interaction_energy`] returns that per
//! site; the physical interaction energy of [`HubbardModel`] is `U/4` larger.

use rand::{Rng, RngExt};

use crate::capabilities::determinant::{DenseMatrix, MatrixError};

use super::hubbard::{HubbardKernel, HubbardModel};

/// Failure to evaluate a spin-resolved equal-time Green function.
#[derive(Debug, thiserror::Error, Clone, PartialEq)]
pub enum EqualTimeGreenError {
    /// The requested spin is outside the two physical sectors.
    #[error("invalid CT-AUX spin {0}, expected -1 or +1")]
    InvalidSpin(i8),
    /// A matrix operation failed while evaluating the Green function.
    #[error(transparent)]
    Matrix(#[from] MatrixError),
}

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

/// Per-configuration observables from the equal-time Green function.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatticeAuxObservables {
    /// Total density per site, `(1/N) sum_i (<n_i_up> + <n_i_down>)`.
    pub density: f64,
    /// Double occupancy per site, `(1/N) sum_i <n_i_up n_i_down>`.
    pub double_occupancy: f64,
    /// Kinetic energy per site,
    /// `(t/N) sum_<ij>,sigma (G_ij,sigma + G_ji,sigma)`.
    pub kinetic_energy: f64,
    /// Physical interaction energy per site,
    /// `(U/N) sum_i <(n_i_up - 1/2)(n_i_down - 1/2)>`.
    pub interaction_energy: f64,
    /// Total energy per site, including the chemical potential term `-mu * density`.
    pub total_energy: f64,
}

/// Lattice CT-AUX configuration and sampler.
#[derive(Debug, Clone)]
pub struct LatticeAuxSampler<M = HubbardModel> {
    /// Non-interacting part (`-t sum c^dag c - mu sum n`) used for `G0`.
    model: M,
    beta: f64,
    k_parameter: f64,
    gamma: f64,
    vertices: Vec<LatticeAuxVertex>,
    proposals_per_sweep: usize,
    proposed: u64,
    accepted: u64,
}

impl<M: std::ops::Deref<Target = HubbardKernel>> LatticeAuxSampler<M> {
    /// Construct from the non-interacting part of the Hubbard model.
    pub fn new(model: M, k_parameter: f64, proposals_per_sweep: usize) -> Result<Self, String> {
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
        // For Ising spins the largest possible exponential is exp(gamma).
        if !gamma.is_finite() || !gamma.exp().is_finite() {
            return Err(format!(
                "CT-AUX requires finite gamma and exp(gamma) for K={k_parameter:e}"
            ));
        }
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

    /// Non-interacting part of the Hubbard model.
    pub fn model(&self) -> &M {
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

    /// Interaction energy per site in the Gull splitting,
    /// `(K - order)/(beta N) = U <n_up n_down - (n_up+n_down)/2>`.
    ///
    /// The physical interaction energy of [`HubbardModel`] is `U/4` larger
    /// per site.
    pub fn interaction_energy(&self) -> f64 {
        (self.k_parameter - self.vertices.len() as f64)
            / (self.beta * self.model.site_count() as f64)
    }

    /// Equal-time Green function `G_sigma(i, j) = <c_i c_j^dag>` for one spin
    /// sector in the current configuration.
    ///
    /// Gull et al. (2011), Eq. (83) with the auxiliary matrix
    /// `M = (e^V - 1) N` of Eq. (84); the diagonal carries `G(0^+)`.
    ///
    /// Returns [`EqualTimeGreenError::InvalidSpin`] unless `spin` is -1 or +1,
    /// including when the configuration is empty.
    pub fn equal_time_green(&self, spin: i8) -> Result<DenseMatrix, EqualTimeGreenError> {
        if !matches!(spin, -1 | 1) {
            return Err(EqualTimeGreenError::InvalidSpin(spin));
        }
        Ok(self.equal_time_green_for_sector(spin)?)
    }

    fn equal_time_green_for_sector(&self, spin: i8) -> Result<DenseMatrix, MatrixError> {
        let sites = self.model.site_count();
        let mut green = DenseMatrix::zeros(sites, sites);
        for row in 0..sites {
            for column in 0..sites {
                green[(row, column)] = self.green0(row, 0.0, column, 0.0);
            }
        }
        let order = self.vertices.len();
        if order == 0 {
            return Ok(green);
        }
        let propagator = self.inverse_propagator(spin, &self.vertices).inverse()?;
        let mut coupling = DenseMatrix::zeros(order, order);
        for row in 0..order {
            let shift =
                (self.gamma * f64::from(spin) * f64::from(self.vertices[row].spin)).exp() - 1.0;
            for column in 0..order {
                coupling[(row, column)] = shift * propagator[(row, column)];
            }
        }
        let mut left = DenseMatrix::zeros(sites, order);
        for row in 0..sites {
            for vertex in 0..order {
                left[(row, vertex)] = self.green0(
                    row,
                    0.0,
                    self.vertices[vertex].site,
                    self.vertices[vertex].time,
                );
            }
        }
        let mut right = DenseMatrix::zeros(order, sites);
        for vertex in 0..order {
            for column in 0..sites {
                right[(vertex, column)] = self.green0(
                    self.vertices[vertex].site,
                    self.vertices[vertex].time,
                    column,
                    0.0,
                );
            }
        }
        let correction = left.multiply(&coupling)?.multiply(&right)?;
        for row in 0..sites {
            for column in 0..sites {
                green[(row, column)] += correction[(row, column)];
            }
        }
        Ok(green)
    }

    /// Per-configuration observables from the equal-time Green functions.
    pub fn observables(&self) -> Result<LatticeAuxObservables, MatrixError> {
        let sites = self.model.site_count();
        let up = self.equal_time_green_for_sector(1)?;
        let down = self.equal_time_green_for_sector(-1)?;
        let mut density = 0.0;
        let mut double_occupancy = 0.0;
        for site in 0..sites {
            let occupation_up = 1.0 - up[(site, site)];
            let occupation_down = 1.0 - down[(site, site)];
            density += occupation_up + occupation_down;
            double_occupancy += occupation_up * occupation_down;
        }
        density /= sites as f64;
        double_occupancy /= sites as f64;
        let mut kinetic = 0.0;
        for edge in self.model.graph().edges() {
            for green in [&up, &down] {
                kinetic += green[(edge.source, edge.target)] + green[(edge.target, edge.source)];
            }
        }
        let kinetic_energy = self.model.hopping() * kinetic / sites as f64;
        let interaction_energy =
            self.model.interaction() * (double_occupancy - 0.5 * density + 0.25);
        let total_energy =
            kinetic_energy - self.model.chemical_potential() * density + interaction_energy;
        Ok(LatticeAuxObservables {
            density,
            double_occupancy,
            kinetic_energy,
            interaction_energy,
            total_energy,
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

    /// One sweep of insert/remove/move/spin-flip proposals.
    ///
    /// A fixed power of the proposal kernel preserves its stationary law.
    /// Choosing the power from the starting order biases sweep measurements.
    pub fn sweep(&mut self, rng: &mut impl Rng) -> LatticeAuxSweepReport {
        let proposals = self.proposals_per_sweep;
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
        if vertices.is_empty() {
            return 1.0;
        }
        self.inverse_propagator(spin, vertices)
            .determinant()
            .unwrap_or(0.0)
    }

    /// `N^-1 = e^V - G0 (e^V - 1)` (Gull et al. 2011, Eq. 74).
    fn inverse_propagator(&self, spin: i8, vertices: &[LatticeAuxVertex]) -> DenseMatrix {
        let order = vertices.len();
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
        matrix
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
