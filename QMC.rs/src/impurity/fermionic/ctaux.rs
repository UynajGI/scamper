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
//!
//! # Determinant updates
//!
//! The default [`DeterminantPath::Cached`] path keeps `D_sigma = N_sigma^-1`
//! only through its inverse (plus `ln|det D_sigma|` and `sign(det D_sigma)`)
//! and updates it locally, so no proposal factorizes a matrix:
//!
//! - auxiliary-spin flip of vertex `j` changes column `j` of `D_sigma`, a
//!   rank-one change `D -> D + u e_j^T`. The acceptance ratio is
//!   `1 + (D^-1 u)_j` (Sherman-Morrison; Gull et al. 2011, Eqs. 179-182);
//! - vertex insertion appends one row and one column at the sorted position.
//!   The ratio is the Schur complement `s - c^T D^-1 b` (Eqs. 176-177);
//! - vertex removal deletes one row and one column. The ratio is the deleted
//!   diagonal element `(D^-1)_{jj}`, computed in `O(1)` (Sec. X A);
//! - imaginary-time move replaces row/column `j`; the ratio factors into the
//!   removal ratio `(D^-1)_{jj}` and the insertion Schur complement on the
//!   reduced configuration, which is exactly the ratio of the two
//!   determinants.
//!
//! Accepted updates are applied as rank-one or bordered (`O(k^2)`) inverse
//! updates. Because roundoff accumulates in the inverse, it is re-factorized
//! from the vertex list every [`DEFAULT_STABILIZATION_INTERVAL`] accepted
//! updates. [`DeterminantPath::Recompute`] restores the reference
//! implementation, which factorizes `D_sigma` from scratch for every
//! proposal; the two paths are algebraically identical and are compared in
//! the integration tests.

use rand::{Rng, RngExt};

use crate::capabilities::determinant::{DenseMatrix, DeterminantPath, InverseMatrix, MatrixError};
use crate::impurity::ImpurityError;

use super::sign_stabilization::{StabCounters, StabPolicy, StabilizedInverse};

use super::siam::SiamModel;

/// Accepted determinant updates between full re-factorizations of the cached
/// inverse.
///
/// The inverse drifts by roundoff as updates accumulate; the drift is a
/// random walk in the matrix entries, so re-factorizing every few hundred
/// updates keeps it far below the Monte Carlo error while costing
/// `O(k^3 / interval)` per update.
pub const DEFAULT_STABILIZATION_INTERVAL: u64 = 128;

/// One auxiliary vertex.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CauxVertex {
    /// Imaginary time in `[0, beta)`.
    pub time: f64,
    /// Auxiliary Ising spin, `+-1`.
    pub spin: i8,
}

/// Accepted-update and linear-algebra counters.
///
/// `bordered_updates` and `rank_one_updates` are `O(k^2)`; `factorizations`
/// counts `O(k^3)` inverse builds, including the periodic stabilization. A
/// fast run therefore has `factorizations << updates`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CauxUpdateStats {
    /// Accepted vertex insertions.
    pub insertions: u64,
    /// Accepted vertex removals.
    pub removals: u64,
    /// Accepted imaginary-time moves.
    pub moves: u64,
    /// Accepted auxiliary-spin flips.
    pub spin_flips: u64,
    /// Applied bordered (append/remove) inverse updates.
    pub bordered_updates: u64,
    /// Applied Sherman-Morrison rank-one inverse updates.
    pub rank_one_updates: u64,
    /// `O(k^3)` inverse factorizations, including periodic stabilization.
    pub factorizations: u64,
    /// Full re-factorizations triggered by the stabilization interval.
    pub stabilization_rebuilds: u64,
    /// Local moves rejected because an inverse update hit a singular pivot.
    pub numeric_rejections: u64,
    /// Times the cached path fell back to the reference path.
    pub reference_fallbacks: u64,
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

/// Reusable scratch for the bordered determinant entries of one proposal.
#[derive(Debug, Clone, Default)]
struct BorderScratch {
    /// New column, indexed by the retained vertices.
    column: Vec<f64>,
    /// New row, indexed by the retained vertices.
    row: Vec<f64>,
    /// New diagonal element.
    corner: f64,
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
    path: DeterminantPath,
    /// Stabilized cached inverse of `N_up^-1` (F2-W6).
    up: StabilizedInverse,
    /// Stabilized cached inverse of `N_down^-1` (F2-W6).
    down: StabilizedInverse,
    /// Bordered entries, one set per spin sector (`0` up, `1` down).
    borders: [BorderScratch; 2],
    /// Rank-one column changes, one set per spin sector.
    flip_updates: [Vec<f64>; 2],
    /// Unit vector `e_j` for the rank-one update.
    unit_vector: Vec<f64>,
    stats: CauxUpdateStats,
}

impl CauxSampler {
    /// Construct a sampler from the original SIAM parameters.
    pub fn new(
        original: &SiamModel,
        k_parameter: f64,
        proposals_per_sweep: usize,
    ) -> Result<Self, ImpurityError> {
        Self::with_determinant_path(
            original,
            k_parameter,
            proposals_per_sweep,
            DeterminantPath::Cached,
        )
    }

    /// Construct a sampler that selects the determinant path explicitly.
    ///
    /// [`DeterminantPath::Recompute`] is the reference implementation and is
    /// meant for validation, not production.
    pub fn with_determinant_path(
        original: &SiamModel,
        k_parameter: f64,
        proposals_per_sweep: usize,
        path: DeterminantPath,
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
            path,
            up: StabilizedInverse::default(),
            down: StabilizedInverse::default(),
            borders: [BorderScratch::default(), BorderScratch::default()],
            flip_updates: [Vec::new(), Vec::new()],
            unit_vector: Vec::new(),
            stats: CauxUpdateStats::default(),
        })
    }

    /// Override the number of accepted updates between re-factorizations.
    pub fn with_stabilization_interval(mut self, interval: u64) -> Result<Self, ImpurityError> {
        if interval == 0 {
            return Err(ImpurityError::parameter(
                "stabilization_interval",
                "must be at least 1",
            ));
        }
        self.up = StabilizedInverse::with_policy(StabPolicy::fixed(interval));
        self.down = StabilizedInverse::with_policy(StabPolicy::fixed(interval));
        Ok(self)
    }

    /// Override the drift tolerance of the adaptive stabilization schedule.
    ///
    /// Both spin sectors follow the same schedule: the interval halves when a
    /// refresh measures `||I - D^-1 D||_max` above the tolerance and doubles
    /// while it stays eight times below it.
    pub fn with_stabilization_tolerance(mut self, tolerance: f64) -> Result<Self, ImpurityError> {
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(ImpurityError::parameter(
                "stabilization_tolerance",
                "must be finite and positive",
            ));
        }
        self.up = StabilizedInverse::with_policy(StabPolicy::adaptive(tolerance));
        self.down = StabilizedInverse::with_policy(StabPolicy::adaptive(tolerance));
        Ok(self)
    }

    /// Stabilization counters of the cached determinant path.
    pub fn stabilization_counters(&self) -> StabCounters {
        self.up.counters()
    }

    /// Worst drift measured at a refresh, over both spin sectors.
    pub fn stabilization_drift(&self) -> f64 {
        self.up.worst_drift().max(self.down.worst_drift())
    }

    /// Current refresh interval of the stabilization policy.
    pub fn stabilization_interval(&self) -> u64 {
        self.up.policy().interval
    }

    /// Shifted non-interacting model used for `G0`.
    pub fn model(&self) -> &SiamModel {
        &self.model
    }

    /// Auxiliary-field parameter `K`.
    pub fn k_parameter(&self) -> f64 {
        self.k_parameter
    }

    /// Selected determinant path.
    pub fn determinant_path(&self) -> DeterminantPath {
        self.path
    }

    /// Update and linear-algebra counters.
    pub fn update_stats(&self) -> CauxUpdateStats {
        self.stats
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
        if self.path.is_cached() {
            self.up.sign() * self.down.sign()
        } else {
            self.weight().1
        }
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
        // A state-dependent number of transitions biases sweep-boundary measurements.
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
        CauxSweepReport {
            order: self.vertices.len(),
            sign: self.sign(),
            interaction_energy: self.interaction_energy(),
            accepted: self.accepted - accepted_before,
            proposed: proposals as u64,
        }
    }

    /// Rebuild the cached inverses from the current vertex list.
    ///
    /// Returns `false` when the determinant matrix itself is singular, in
    /// which case the sampler falls back to the reference path.
    fn stabilize(&mut self) -> bool {
        let up = self.determinant_matrix(1, &self.vertices);
        let down = self.determinant_matrix(-1, &self.vertices);
        self.stats.factorizations += 2;
        let up_report = self.up.refresh(&up);
        let down_report = self.down.refresh(&down);
        if up_report.rebuilt && down_report.rebuilt {
            self.stats.stabilization_rebuilds += 1;
            return true;
        }
        if self.path.is_cached() {
            self.path = DeterminantPath::Recompute;
            self.stats.reference_fallbacks += 1;
        }
        false
    }

    /// Count one accepted determinant update and re-factorize when due.
    fn note_update(&mut self) {
        if self.up.note_update() {
            self.down.note_update();
            self.stabilize();
        }
    }

    /// Spin-sector slot: `0` for up, `1` for down.
    const fn slot(spin: i8) -> usize {
        if spin > 0 {
            0
        } else {
            1
        }
    }

    /// `exp(gamma s sigma)` for one vertex in one spin sector.
    fn vertex_exponent(&self, spin: i8, vertex: CauxVertex) -> f64 {
        (self.gamma * f64::from(spin) * f64::from(vertex.spin)).exp()
    }

    /// Paper-convention `G0(tau_row - tau_column)` of the determinant matrix
    /// (Gull et al. 2011, Eq. 74: `(G0)_{ij} = G0(tau_i - tau_j)` for
    /// `i != j` and `G0(0^+) = 1 - <n>` on the diagonal).
    fn green0_entry(&self, vertices: &[CauxVertex], row: usize, column: usize) -> f64 {
        if row == column {
            1.0 - self.model.equal_time_less()
        } else {
            -self
                .model
                .green_function(vertices[row].time - vertices[column].time)
        }
    }

    /// One entry of `N_sigma^-1` (Gull et al. 2011, Eq. 74).
    fn matrix_entry(&self, spin: i8, vertices: &[CauxVertex], row: usize, column: usize) -> f64 {
        let exponent = self.vertex_exponent(spin, vertices[column]);
        let mut value = -self.green0_entry(vertices, row, column) * (exponent - 1.0);
        if row == column {
            value += exponent;
        }
        value
    }

    /// Fill the bordered entries of a candidate vertex placed at the position
    /// of vertex `skip` (or appended when `skip` is `None`).
    fn fill_border(&mut self, spin: i8, candidate: CauxVertex, skip: Option<usize>) {
        let slot = Self::slot(spin);
        let diagonal = 1.0 - self.model.equal_time_less();
        let new_exponent = self.vertex_exponent(spin, candidate);
        let mut column = std::mem::take(&mut self.borders[slot].column);
        let mut row = std::mem::take(&mut self.borders[slot].row);
        column.clear();
        row.clear();
        for (index, vertex) in self.vertices.iter().enumerate() {
            if skip == Some(index) {
                continue;
            }
            // Column: `-G0(tau_i - tau_new) (e^V_new - 1)`.
            column.push(
                self.model.green_function(vertex.time - candidate.time) * (new_exponent - 1.0),
            );
            // Row: `-G0(tau_new - tau_i) (e^V_i - 1)`.
            let exponent = self.vertex_exponent(spin, *vertex);
            row.push(self.model.green_function(candidate.time - vertex.time) * (exponent - 1.0));
        }
        let border = &mut self.borders[slot];
        border.column = column;
        border.row = row;
        // Corner: `-G0(0^+) (e^V_new - 1) + e^V_new`.
        border.corner = -diagonal * (new_exponent - 1.0) + new_exponent;
    }

    fn insert(&mut self, rng: &mut impl Rng) -> bool {
        if !self.path.is_cached() {
            return self.insert_reference(rng);
        }
        let order = self.vertices.len();
        let vertex = CauxVertex {
            time: rng.random::<f64>() * self.beta,
            spin: if rng.random::<bool>() { 1 } else { -1 },
        };
        let position = self
            .vertices
            .partition_point(|existing| existing.time <= vertex.time);
        let ratio = match self.bordered_append_ratio(vertex, position) {
            Ok(ratio) => ratio.abs() * self.k_parameter / (order + 1) as f64,
            Err(_) => {
                self.stabilize();
                self.stats.numeric_rejections += 1;
                return false;
            }
        };
        if rng.random::<f64>() >= ratio.min(1.0) {
            return false;
        }
        let up = self.up.inverse_mut().bordered_append(
            position,
            &self.borders[0].column,
            &self.borders[0].row,
            self.borders[0].corner,
        );
        let down = self.down.inverse_mut().bordered_append(
            position,
            &self.borders[1].column,
            &self.borders[1].row,
            self.borders[1].corner,
        );
        self.vertices.insert(position, vertex);
        if up.is_err() || down.is_err() {
            self.stats.numeric_rejections += 1;
            self.stabilize();
        } else {
            self.stats.bordered_updates += 2;
        }
        self.stats.insertions += 1;
        self.note_update();
        true
    }

    fn remove(&mut self, rng: &mut impl Rng) -> bool {
        let order = self.vertices.len();
        if order == 0 {
            return false;
        }
        if !self.path.is_cached() {
            return self.remove_reference(rng);
        }
        let index = rng.random_range(0..order);
        let ratio = (self.up.inverse().inverse()[(index, index)]
            * self.down.inverse().inverse()[(index, index)])
            .abs()
            * order as f64
            / self.k_parameter;
        if rng.random::<f64>() >= ratio.min(1.0) {
            return false;
        }
        self.vertices.remove(index);
        let up = self.up.inverse_mut().bordered_remove(index);
        let down = self.down.inverse_mut().bordered_remove(index);
        if up.is_err() || down.is_err() {
            self.stats.numeric_rejections += 1;
            self.stabilize();
        } else {
            self.stats.bordered_updates += 2;
        }
        self.stats.removals += 1;
        self.note_update();
        true
    }

    fn move_vertex(&mut self, rng: &mut impl Rng) -> bool {
        let order = self.vertices.len();
        if order == 0 {
            return false;
        }
        if !self.path.is_cached() {
            return self.move_vertex_reference(rng);
        }
        let index = rng.random_range(0..order);
        let time = rng.random::<f64>() * self.beta;
        let vertex = self.vertices[index];
        let candidate = CauxVertex {
            time,
            spin: vertex.spin,
        };
        let position = self
            .vertices
            .iter()
            .enumerate()
            .filter(|&(slot, existing)| slot != index && existing.time <= time)
            .count();
        self.fill_border(1, candidate, Some(index));
        let up = self.up.inverse_mut().bordered_replace_ratio(
            index,
            &self.borders[0].column,
            &self.borders[0].row,
            self.borders[0].corner,
        );
        self.fill_border(-1, candidate, Some(index));
        let down = self.down.inverse_mut().bordered_replace_ratio(
            index,
            &self.borders[1].column,
            &self.borders[1].row,
            self.borders[1].corner,
        );
        let ratio = match (up, down) {
            (Ok(up), Ok(down)) => (up * down).abs(),
            _ => {
                self.stabilize();
                self.stats.numeric_rejections += 1;
                return false;
            }
        };
        if rng.random::<f64>() >= ratio.min(1.0) {
            return false;
        }
        // The ratio was computed as "delete vertex `index`, insert the moved
        // vertex"; replay exactly that pair of bordered updates so the cached
        // inverse follows the new ordering.
        let up_removed = self.up.inverse_mut().bordered_remove(index);
        let down_removed = self.down.inverse_mut().bordered_remove(index);
        self.vertices.remove(index);
        let up_inserted = self.up.inverse_mut().bordered_append(
            position,
            &self.borders[0].column,
            &self.borders[0].row,
            self.borders[0].corner,
        );
        let down_inserted = self.down.inverse_mut().bordered_append(
            position,
            &self.borders[1].column,
            &self.borders[1].row,
            self.borders[1].corner,
        );
        self.vertices.insert(position, candidate);
        if up_removed.is_err()
            || down_removed.is_err()
            || up_inserted.is_err()
            || down_inserted.is_err()
        {
            self.stats.numeric_rejections += 1;
            self.stabilize();
        } else {
            self.stats.bordered_updates += 4;
        }
        self.stats.moves += 1;
        self.note_update();
        true
    }

    fn flip_spin(&mut self, rng: &mut impl Rng) -> bool {
        let order = self.vertices.len();
        if order == 0 {
            return false;
        }
        if !self.path.is_cached() {
            return self.flip_spin_reference(rng);
        }
        let index = rng.random_range(0..order);
        let ratio = match (self.flip_ratio(1, index), self.flip_ratio(-1, index)) {
            (Ok(up), Ok(down)) => (up * down).abs(),
            _ => {
                self.stabilize();
                self.stats.numeric_rejections += 1;
                return false;
            }
        };
        if rng.random::<f64>() >= ratio.min(1.0) {
            return false;
        }
        let up = self
            .up
            .inverse_mut()
            .rank_one_update(&self.flip_updates[0], &self.unit_vector);
        let down = self
            .down
            .inverse_mut()
            .rank_one_update(&self.flip_updates[1], &self.unit_vector);
        self.vertices[index].spin = -self.vertices[index].spin;
        if up.is_err() || down.is_err() {
            self.stats.numeric_rejections += 1;
            self.stabilize();
        } else {
            self.stats.rank_one_updates += 2;
        }
        self.stats.spin_flips += 1;
        self.note_update();
        true
    }

    /// Bordered entries of appending `vertex` to the full configuration, with
    /// the Schur-complement ratio of both spin sectors.
    fn bordered_append_ratio(
        &mut self,
        vertex: CauxVertex,
        position: usize,
    ) -> Result<f64, MatrixError> {
        self.fill_border(1, vertex, None);
        let up = self.up.inverse_mut().bordered_append_ratio(
            position,
            &self.borders[0].column,
            &self.borders[0].row,
            self.borders[0].corner,
        )?;
        self.fill_border(-1, vertex, None);
        let down = self.down.inverse_mut().bordered_append_ratio(
            position,
            &self.borders[1].column,
            &self.borders[1].row,
            self.borders[1].corner,
        )?;
        Ok(up * down)
    }

    /// Determinant ratio of flipping vertex `index` in spin sector `spin`.
    ///
    /// Only column `index` of `D` changes, so the change is rank one:
    /// `D -> D + u e_index^T` with
    /// `u_i = (e^V' - e^V)(delta_ij - (G0)_{ij})`. The acceptance ratio is
    /// `1 + (D^-1 u)_index` (Gull et al. 2011, Eqs. 179-182 in the `N G0`
    /// representation).
    fn flip_ratio(&mut self, spin: i8, index: usize) -> Result<f64, MatrixError> {
        let slot = Self::slot(spin);
        let vertex = self.vertices[index];
        let flipped = CauxVertex {
            time: vertex.time,
            spin: -vertex.spin,
        };
        let delta = self.vertex_exponent(spin, flipped) - self.vertex_exponent(spin, vertex);
        let diagonal = 1.0 - self.model.equal_time_less();
        let order = self.vertices.len();
        let mut update = std::mem::take(&mut self.flip_updates[slot]);
        update.clear();
        update.resize(order, 0.0);
        for (row, value) in update.iter_mut().enumerate() {
            *value = if row == index {
                delta * (1.0 - diagonal)
            } else {
                -self.green0_entry(&self.vertices, row, index) * delta
            };
        }
        self.unit_vector.clear();
        self.unit_vector.resize(order, 0.0);
        self.unit_vector[index] = 1.0;
        self.flip_updates[slot] = update;
        let inverse = match spin {
            1 => self.up.inverse_mut(),
            _ => self.down.inverse_mut(),
        };
        inverse.rank_one_ratio(&self.flip_updates[slot], &self.unit_vector)
    }

    fn insert_reference(&mut self, rng: &mut impl Rng) -> bool {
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

    fn remove_reference(&mut self, rng: &mut impl Rng) -> bool {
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

    fn move_vertex_reference(&mut self, rng: &mut impl Rng) -> bool {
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

    fn flip_spin_reference(&mut self, rng: &mut impl Rng) -> bool {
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
        if self.path.is_cached() {
            let log_abs = self.up.log_abs_det() + self.down.log_abs_det();
            let sign = self.up.sign() * self.down.sign();
            (log_abs.exp(), sign)
        } else {
            self.weight_of(&self.vertices)
        }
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
        let mut matrix = DenseMatrix::zeros(order, order);
        for row in 0..order {
            for column in 0..order {
                matrix[(row, column)] = self.matrix_entry(spin, vertices, row, column);
            }
        }
        matrix
    }

    /// Largest absolute deviation between the cached inverse and a fresh
    /// factorization of the current determinant matrices.
    ///
    /// This is the drift diagnostic for the cached path: it is zero after a
    /// stabilization and grows only by roundoff in between. The reference path
    /// keeps no cache, so it reports `0`.
    pub fn inverse_deviation(&self) -> Result<f64, MatrixError> {
        if !self.path.is_cached() {
            return Ok(0.0);
        }
        let up = InverseMatrix::new(&self.determinant_matrix(1, &self.vertices))?;
        let down = InverseMatrix::new(&self.determinant_matrix(-1, &self.vertices))?;
        Ok(max_abs_difference(self.up.inverse(), &up)
            .max(max_abs_difference(self.down.inverse(), &down)))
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
    /// matrix — that is, the cached inverse in the fast path. The result is in
    /// the paper convention `G(0^+) = 1 - <n>`; negate to compare with
    /// `-<T d d^dag>`.
    pub fn green_function_grid(&self, taus: &[f64]) -> Result<Vec<f64>, MatrixError> {
        self.sector_green(taus, 1)
    }

    pub(crate) fn density(&self) -> Result<f64, MatrixError> {
        Ok(2.0 - self.sector_green(&[0.0], 1)?[0] - self.sector_green(&[0.0], -1)?[0])
    }

    fn sector_green(&self, taus: &[f64], spin: i8) -> Result<Vec<f64>, MatrixError> {
        let order = self.vertices.len();
        if order == 0 {
            return Ok(taus.iter().map(|&tau| self.paper_green0(tau)).collect());
        }
        let rebuilt;
        let inverse = if self.path.is_cached() {
            if spin == 1 {
                self.up.inverse()
            } else {
                self.down.inverse()
            }
        } else {
            rebuilt = InverseMatrix::new(&self.determinant_matrix(spin, &self.vertices))?;
            &rebuilt
        };
        let exponent: Vec<f64> = self
            .vertices
            .iter()
            .map(|vertex| (self.gamma * f64::from(spin) * f64::from(vertex.spin)).exp())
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

/// Largest absolute entrywise difference of two same-shaped matrices.
fn max_abs_difference(left: &InverseMatrix, right: &InverseMatrix) -> f64 {
    debug_assert_eq!(left.size(), right.size());
    left.inverse()
        .data()
        .iter()
        .zip(right.inverse().data())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f64::max)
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

    #[test]
    fn bordered_entries_match_the_determinant_matrix() {
        let model = SiamModel::new(
            -0.4,
            1.2,
            1.7,
            vec![
                BathLevel::new(0.2, 0.4).expect("bath"),
                BathLevel::new(-0.6, 0.25).expect("bath"),
            ],
        )
        .expect("model");
        let mut sampler = CauxSampler::new(&model, 1.0, 8).expect("sampler");
        sampler.vertices = vec![
            CauxVertex { time: 0.1, spin: 1 },
            CauxVertex {
                time: 0.55,
                spin: -1,
            },
        ];
        let candidate = CauxVertex {
            time: 0.33,
            spin: 1,
        };
        let position = 1;
        for spin in [1_i8, -1] {
            sampler.fill_border(spin, candidate, None);
            let border = &sampler.borders[CauxSampler::slot(spin)];
            let mut enlarged = sampler.vertices.clone();
            enlarged.insert(position, candidate);
            let matrix = sampler.determinant_matrix(spin, &enlarged);
            for old in 0..2 {
                let mapped = if old < position { old } else { old + 1 };
                assert!((border.column[old] - matrix[(mapped, position)]).abs() < 1e-12);
                assert!((border.row[old] - matrix[(position, mapped)]).abs() < 1e-12);
            }
            assert!((border.corner - matrix[(position, position)]).abs() < 1e-12);
        }
    }
}
