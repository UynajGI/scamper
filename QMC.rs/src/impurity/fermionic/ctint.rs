//! CT-INT sampler for the single-impurity Anderson model.
//!
//! The interaction expansion is
//!
//! `Z = Z0 sum_n (-U)^n / n! int prod_i dtau_i det[G0(tau_i - tau_j)]^2`.
//!
//! # Determinant updates
//!
//! The default [`DeterminantPath::Cached`] path keeps the inverse of the
//! `k x k` matrix `D_ij = G0(tau_i - tau_j)` (Gull et al. 2011, Eq. 50) plus
//! `ln|det D|` and `sign(det D)`, and never factorizes for a proposal:
//!
//! - vertex insertion appends one row and one column at the sorted position.
//!   The determinant ratio is the Schur complement
//!   `sigma = s - c^T D^-1 b`, so the weight ratio is `sigma^2`
//!   (Gull et al. 2011, Eqs. 173-177, used for the ratio of Eq. 57);
//! - vertex removal deletes one row and one column. The ratio is the deleted
//!   diagonal element `(D^-1)_{jj}` and the weight ratio is its square; the
//!   ratio itself costs `O(1)` (Sec. X A);
//! - imaginary-time move replaces row/column `j`. The ratio is
//!   `(D^-1)_{jj}` times the insertion Schur complement on the reduced
//!   configuration, i.e. exactly `det D'/det D`.
//!
//! Accepted updates are applied as bordered (`O(k^2)`) inverse updates. The
//! inverse drifts by roundoff, so it is re-factorized from the vertex list
//! every [`DEFAULT_STABILIZATION_INTERVAL`] accepted updates.
//! [`DeterminantPath::Recompute`] restores the reference implementation,
//! which factorizes `D` from scratch for every proposal.

use rand::{Rng, RngExt};

use crate::capabilities::determinant::{DenseMatrix, DeterminantPath, InverseMatrix, MatrixError};
use crate::impurity::ImpurityError;

use super::siam::SiamModel;
use super::sign_stabilization::{StabCounters, StabPolicy, StabilizedInverse};

/// Accepted determinant updates between full re-factorizations of the cached
/// inverse.
///
/// The inverse drifts by roundoff as updates accumulate; the drift is a
/// random walk in the matrix entries, so re-factorizing every few hundred
/// updates keeps it far below the Monte Carlo error while costing
/// `O(k^3 / interval)` per update.
pub const DEFAULT_STABILIZATION_INTERVAL: u64 = 128;

/// Accepted-update and linear-algebra counters.
///
/// `bordered_updates` are `O(k^2)`; `factorizations` counts `O(k^3)` inverse
/// builds, including the periodic stabilization. A fast run therefore has
/// `factorizations << updates`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CtiUpdateStats {
    /// Accepted vertex insertions.
    pub insertions: u64,
    /// Accepted vertex removals.
    pub removals: u64,
    /// Accepted imaginary-time moves.
    pub moves: u64,
    /// Applied bordered (append/remove) inverse updates.
    pub bordered_updates: u64,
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

/// CT-INT configuration and Metropolis sampler.
#[derive(Debug, Clone)]
pub struct CtiSampler {
    model: SiamModel,
    times: Vec<f64>,
    proposals_per_sweep: usize,
    proposed: u64,
    accepted: u64,
    path: DeterminantPath,
    /// Cached inverse of the `G0` determinant matrix, wrapped in the shared
    /// stabilization path (F2-W6).
    stabilized: StabilizedInverse,
    border: BorderScratch,
    stats: CtiUpdateStats,
}

#[cfg(feature = "hdf5")]
mod checkpoint {
    use super::*;
    use crate::capabilities::snapshot::fields;
    use crate::capabilities::snapshot::State;
    fields!(BorderScratch, column, row, corner);
    fields!(
        CtiUpdateStats,
        insertions,
        removals,
        moves,
        bordered_updates,
        factorizations,
        stabilization_rebuilds,
        numeric_rejections,
        reference_fallbacks
    );
    impl State for CtiSampler {
        fn put(&self, out: &mut Vec<u8>) {
            self.times.put(out);
            self.proposed.put(out);
            self.accepted.put(out);
            self.path.is_cached().put(out);
            self.stabilized.put(out);
            self.border.put(out);
            self.stats.put(out);
        }
        fn read_state(&mut self, input: &mut &[u8]) -> Option<()> {
            self.times.read_state(input)?;
            self.proposed.read_state(input)?;
            self.accepted.read_state(input)?;
            let mut cached = false;
            cached.read_state(input)?;
            self.path = if cached {
                DeterminantPath::Cached
            } else {
                DeterminantPath::Recompute
            };
            self.stabilized.read_state(input)?;
            self.border.read_state(input)?;
            self.stats.read_state(input)?;
            let s = &self.stats;
            (self.accepted <= self.proposed
                && s.insertions.checked_sub(s.removals)? == self.times.len() as u64
                && s.insertions.checked_add(s.removals)?.checked_add(s.moves)? == self.accepted
                && self
                    .times
                    .iter()
                    .all(|t| (0.0..self.model.beta()).contains(t))
                && self.border.column.len() == self.border.row.len()
                && cached == (s.reference_fallbacks == 0)
                && (!cached || self.stabilized.size() == self.times.len()))
            .then_some(())
        }
    }
    impl CtiSampler {
        pub(in crate::impurity::fermionic) fn valid_clock(&self, steps: u64) -> bool {
            steps
                .checked_mul(self.proposals_per_sweep as u64)
                .is_some_and(|n| n <= self.proposed)
                && (steps == 0) == (self.proposed == 0)
        }
    }
}

impl CtiSampler {
    /// Construct an empty sampler.
    pub fn new(model: SiamModel, proposals_per_sweep: usize) -> Result<Self, ImpurityError> {
        Self::with_determinant_path(model, proposals_per_sweep, DeterminantPath::Cached)
    }

    /// Construct an empty sampler with an explicit determinant path.
    ///
    /// [`DeterminantPath::Recompute`] is the reference implementation and is
    /// meant for validation, not production.
    pub fn with_determinant_path(
        model: SiamModel,
        proposals_per_sweep: usize,
        path: DeterminantPath,
    ) -> Result<Self, ImpurityError> {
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
            path,
            stabilized: StabilizedInverse::with_policy(StabPolicy::default()),
            border: BorderScratch::default(),
            stats: CtiUpdateStats::default(),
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
        self.stabilized = StabilizedInverse::with_policy(StabPolicy::fixed(interval));
        Ok(self)
    }

    /// Override the drift tolerance of the adaptive stabilization schedule.
    ///
    /// The refresh interval then adapts to the measured drift
    /// `||I - D^-1 D||_max`: it halves when the drift at a refresh exceeds the
    /// tolerance and doubles while it stays eight times below it, so the
    /// schedule settles on the loosest interval that still honours the
    /// requested accuracy.
    pub fn with_stabilization_tolerance(mut self, tolerance: f64) -> Result<Self, ImpurityError> {
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(ImpurityError::parameter(
                "stabilization_tolerance",
                "must be finite and positive",
            ));
        }
        self.stabilized = StabilizedInverse::with_policy(StabPolicy::adaptive(tolerance));
        Ok(self)
    }

    /// Stabilization counters of the cached determinant path.
    pub fn stabilization_counters(&self) -> StabCounters {
        self.stabilized.counters()
    }

    /// Worst drift `||I - D^-1 D||_max` measured at a refresh.
    pub fn stabilization_drift(&self) -> f64 {
        self.stabilized.worst_drift()
    }

    /// Current refresh interval of the stabilization policy.
    pub fn stabilization_interval(&self) -> u64 {
        self.stabilized.policy().interval
    }

    /// Model parameters.
    pub fn model(&self) -> &SiamModel {
        &self.model
    }

    /// Selected determinant path.
    pub fn determinant_path(&self) -> DeterminantPath {
        self.path
    }

    /// Update and linear-algebra counters.
    pub fn update_stats(&self) -> CtiUpdateStats {
        self.stats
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
        // A state-dependent number of transitions biases sweep-boundary measurements.
        let proposals = self.proposals_per_sweep;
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

    /// Rebuild the cached inverse from the current vertex times.
    ///
    /// Returns `false` when the determinant matrix is singular, in which case
    /// the sampler falls back to the reference path.
    fn stabilize(&mut self) -> bool {
        let matrix = self.determinant_matrix(&self.times);
        self.stats.factorizations += 1;
        let report = self.stabilized.refresh(&matrix);
        if report.rebuilt {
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
        if self.stabilized.note_update() {
            self.stabilize();
        }
    }

    /// Fill the bordered entries of a vertex at `time` placed at the position
    /// of vertex `skip` (or appended when `skip` is `None`).
    ///
    /// For the CT-INT matrix `D_ij = G0(tau_i - tau_j)` the column is
    /// `G0(tau_i - tau)` and the row is `G0(tau - tau_i)`; the diagonal is
    /// `G0(0^-) = <n>`.
    fn fill_border(&mut self, time: f64, skip: Option<usize>) {
        let mut column = std::mem::take(&mut self.border.column);
        let mut row = std::mem::take(&mut self.border.row);
        column.clear();
        row.clear();
        for (index, &vertex_time) in self.times.iter().enumerate() {
            if skip == Some(index) {
                continue;
            }
            column.push(self.model.green_function(vertex_time - time));
            row.push(self.model.green_function(time - vertex_time));
        }
        self.border.column = column;
        self.border.row = row;
        self.border.corner = self.model.green_function(0.0);
    }

    fn insert(&mut self, rng: &mut impl Rng) -> bool {
        if !self.path.is_cached() {
            return self.insert_reference(rng);
        }
        let order = self.times.len();
        let tau = rng.random::<f64>() * self.model.beta();
        let position = self.times.partition_point(|&existing| existing <= tau);
        self.fill_border(tau, None);
        let sigma = match self.stabilized.inverse_mut().bordered_append_ratio(
            position,
            &self.border.column,
            &self.border.row,
            self.border.corner,
        ) {
            Ok(sigma) => sigma,
            Err(_) => {
                self.stabilize();
                self.stats.numeric_rejections += 1;
                return false;
            }
        };
        let ratio =
            sigma * sigma * self.model.interaction() * self.model.beta() / (order + 1) as f64;
        if rng.random::<f64>() >= ratio.min(1.0) {
            return false;
        }
        let applied = self.stabilized.inverse_mut().bordered_append(
            position,
            &self.border.column,
            &self.border.row,
            self.border.corner,
        );
        self.times.insert(position, tau);
        if applied.is_err() {
            self.stats.numeric_rejections += 1;
            self.stabilize();
        } else {
            self.stats.bordered_updates += 1;
        }
        self.stats.insertions += 1;
        self.note_update();
        true
    }

    fn remove(&mut self, rng: &mut impl Rng) -> bool {
        let order = self.times.len();
        if order == 0 {
            return false;
        }
        if !self.path.is_cached() {
            return self.remove_reference(rng);
        }
        let index = rng.random_range(0..order);
        let pivot = self.stabilized.inverse().inverse()[(index, index)];
        let ratio = pivot * pivot * order as f64 / (self.model.interaction() * self.model.beta());
        if rng.random::<f64>() >= ratio.min(1.0) {
            return false;
        }
        let applied = self.stabilized.inverse_mut().bordered_remove(index);
        self.times.remove(index);
        if applied.is_err() {
            self.stats.numeric_rejections += 1;
            self.stabilize();
        } else {
            self.stats.bordered_updates += 1;
        }
        self.stats.removals += 1;
        self.note_update();
        true
    }

    fn move_vertex(&mut self, rng: &mut impl Rng) -> bool {
        let order = self.times.len();
        if order == 0 {
            return false;
        }
        if !self.path.is_cached() {
            return self.move_vertex_reference(rng);
        }
        let index = rng.random_range(0..order);
        let tau = rng.random::<f64>() * self.model.beta();
        let position = self
            .times
            .iter()
            .enumerate()
            .filter(|&(slot, &existing)| slot != index && existing <= tau)
            .count();
        self.fill_border(tau, Some(index));
        let ratio = match self.stabilized.inverse_mut().bordered_replace_ratio(
            index,
            &self.border.column,
            &self.border.row,
            self.border.corner,
        ) {
            Ok(ratio) => ratio * ratio,
            Err(_) => {
                self.stabilize();
                self.stats.numeric_rejections += 1;
                return false;
            }
        };
        if rng.random::<f64>() >= ratio.min(1.0) {
            return false;
        }
        // Replay the move as "delete vertex `index`, insert the new time" so
        // the cached inverse follows the new ordering. The bordered entries
        // were already computed for the reduced configuration.
        let removed = self.stabilized.inverse_mut().bordered_remove(index);
        self.times.remove(index);
        let inserted = self.stabilized.inverse_mut().bordered_append(
            position,
            &self.border.column,
            &self.border.row,
            self.border.corner,
        );
        self.times.insert(position, tau);
        if removed.is_err() || inserted.is_err() {
            self.stats.numeric_rejections += 1;
            self.stabilize();
        } else {
            self.stats.bordered_updates += 2;
        }
        self.stats.moves += 1;
        self.note_update();
        true
    }

    fn insert_reference(&mut self, rng: &mut impl Rng) -> bool {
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

    fn remove_reference(&mut self, rng: &mut impl Rng) -> bool {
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

    fn move_vertex_reference(&mut self, rng: &mut impl Rng) -> bool {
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
        self.determinant_matrix(times).determinant().unwrap_or(0.0)
    }

    fn determinant_matrix(&self, times: &[f64]) -> DenseMatrix {
        let n = times.len();
        let mut matrix = DenseMatrix::zeros(n, n);
        for row in 0..n {
            for column in 0..n {
                matrix[(row, column)] = self.model.green_function(times[row] - times[column]);
            }
        }
        matrix
    }

    /// Largest absolute deviation between the cached inverse and a fresh
    /// factorization of the current determinant matrix.
    ///
    /// This is the drift diagnostic for the cached path: it is zero after a
    /// stabilization and grows only by roundoff in between. The reference path
    /// keeps no cache, so it reports `0`.
    pub fn inverse_deviation(&self) -> Result<f64, MatrixError> {
        if !self.path.is_cached() {
            return Ok(0.0);
        }
        let reference = InverseMatrix::new(&self.determinant_matrix(&self.times))?;
        debug_assert_eq!(reference.size(), self.stabilized.size());
        Ok(self
            .stabilized
            .inverse()
            .inverse()
            .data()
            .iter()
            .zip(reference.inverse().data())
            .map(|(cached, fresh)| (cached - fresh).abs())
            .fold(0.0, f64::max))
    }

    /// Interacting impurity Green's function on a `tau` grid.
    ///
    /// Dyson form in the vertex representation:
    /// `G(tau) = G0(tau) - sum_ij G0(tau - tau_i) M^-1_ij G0(tau_j)`.
    /// The fast path uses the cached inverse instead of re-factorizing.
    pub fn green_function_grid(&self, taus: &[f64]) -> Result<Vec<f64>, MatrixError> {
        let order = self.times.len();
        if order == 0 {
            return Ok(taus
                .iter()
                .map(|&tau| self.model.green_function(tau))
                .collect());
        }
        let rebuilt;
        let inverse = if self.path.is_cached() {
            self.stabilized.inverse()
        } else {
            rebuilt = InverseMatrix::new(&self.determinant_matrix(&self.times))?;
            &rebuilt
        };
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::impurity::fermionic::siam::BathLevel;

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
        let mut sampler = CtiSampler::new(model, 8).expect("sampler");
        sampler.times = vec![0.1, 0.55];
        let tau = 0.33;
        let position = 1;
        sampler.fill_border(tau, None);
        let mut enlarged = sampler.times.clone();
        enlarged.insert(position, tau);
        let matrix = sampler.determinant_matrix(&enlarged);
        for old in 0..2 {
            let mapped = if old < position { old } else { old + 1 };
            assert!((sampler.border.column[old] - matrix[(mapped, position)]).abs() < 1e-12);
            assert!((sampler.border.row[old] - matrix[(position, mapped)]).abs() < 1e-12);
        }
        assert!((sampler.border.corner - matrix[(position, position)]).abs() < 1e-12);
    }

    #[test]
    fn empty_sampler_has_unit_determinant() {
        let model = SiamModel::new(-0.5, 1.0, 2.0, Vec::new()).expect("model");
        let sampler = CtiSampler::new(model, 8).expect("sampler");
        assert_eq!(sampler.order(), 0);
        assert_eq!(sampler.stabilized.size(), 0);
        assert_eq!(sampler.sign(), 1.0);
    }
}
