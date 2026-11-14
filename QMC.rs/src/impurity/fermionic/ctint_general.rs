//! General CT-INT solver parameterised by a [`Hybridization`].
//!
//! [`CtiSampler`](super::ctint::CtiSampler) is the finite-bath CT-INT solver:
//! it owns a [`SiamModel`] and takes `G0(tau)` from its eigen-decomposition.
//! [`CtiGeneral`] is the same interaction expansion with the bath factored out
//! behind [`Hybridization`], so it accepts a bath that is only known through
//! its Green's function — the form a DMFT self-consistency loop produces.
//!
//! The expansion, update set, and estimators are those of
//! [`CtiSampler`](super::ctint::CtiSampler) (see that module's documentation
//! for the derivation):
//!
//! ```text
//! Z / Z0 = sum_k (-U)^k / k! int prod_i dtau_i  (det D_k)^2 ,
//! (D_k)_ij = G0(tau_i - tau_j) ,  G0(0^-) = <n_d>_0 ,
//! ```
//!
//! (Gull et al. 2011, Eqs. 49-51.)  The weight for one spin species appears
//! squared because up and down determinants are identical; the sampled sign
//! is therefore `(-1)^k`, and `CtiGeneral::sign` reports it so an adapter can
//! record an `AverageSign` observable.  The estimator `k / (beta U)` is the
//! double occupancy (Gull et al. 2011, Eq. 61), and
//!
//! ```text
//! G(tau) = G0(tau) - sum_ij G0(tau - tau_i) M^-1_ij G0(tau_j)
//! ```
//!
//! with `M_ij = G0(tau_i - tau_j)` is the interacting Green's function of one
//! spin (Gull et al. 2011, Eqs. 58-60).
//!
//! # Dispatch and cost
//!
//! The bath is a generic parameter, so every `G0` evaluation in a proposal is
//! a static call: no `dyn`, no trait objects, and no allocation per sweep.
//! Determinant ratios use the shared bordered/rank-one updates of
//! [`crate::capabilities::determinant`]: insertion and removal are `O(k^2)`
//! and `O(1)` respectively, and the cached inverse is re-factorized from the
//! vertex list every [`DEFAULT_STABILIZATION_INTERVAL`] accepted updates.
//! [`DeterminantPath::Recompute`] restores the reference path that factorizes
//! the determinant matrix for every proposal; it exists so the fast path can
//! be checked against it and is not meant for production.
//!
//! # Scope
//!
//! This module is opt-in and additive: [`CtiSampler`](super::ctint::CtiSampler),
//! [`CtiSiam`](super::mc::CtiSiam), [`CauxSiam`](super::mc::CauxSiam), and
//! [`CthybSiam`](super::mc::CthybSiam) are untouched, and no Carlo.rs adapter
//! is registered for `CtiGeneral` yet (the hosting contract needs a
//! `FromParams` encoding of an arbitrary bath, which is the DMFT layer's
//! concern).

use rand::{Rng, RngExt};

use crate::capabilities::determinant::{DenseMatrix, DeterminantPath, InverseMatrix, MatrixError};
use crate::impurity::ImpurityError;

use super::ctint::{CtiSweepReport, CtiUpdateStats, DEFAULT_STABILIZATION_INTERVAL};
use super::hybridization::Hybridization;
use super::siam::SiamModel;

/// CT-INT configuration and Metropolis sampler for an arbitrary bath.
///
/// See the module documentation for the expansion and the estimator
/// conventions.
#[derive(Debug, Clone)]
pub struct CtiGeneral<H: Hybridization> {
    bath: H,
    interaction: f64,
    times: Vec<f64>,
    proposals_per_sweep: usize,
    proposed: u64,
    accepted: u64,
    path: DeterminantPath,
    /// Cached inverse of the `G0` determinant matrix.
    inverse: InverseMatrix,
    /// Accepted updates between full re-factorizations.
    stabilization_interval: u64,
    updates_since_stabilization: u64,
    /// Bordered column of the candidate vertex, reused across proposals.
    border_column: Vec<f64>,
    /// Bordered row of the candidate vertex, reused across proposals.
    border_row: Vec<f64>,
    /// Bordered diagonal element of the candidate vertex.
    border_corner: f64,
    stats: CtiUpdateStats,
}

impl<H: Hybridization> CtiGeneral<H> {
    /// Construct an empty sampler from a bath and the Hubbard interaction.
    pub fn new(
        bath: H,
        interaction: f64,
        proposals_per_sweep: usize,
    ) -> Result<Self, ImpurityError> {
        Self::with_determinant_path(
            bath,
            interaction,
            proposals_per_sweep,
            DeterminantPath::Cached,
        )
    }

    /// Construct an empty sampler with an explicit determinant path.
    ///
    /// [`DeterminantPath::Recompute`] is the reference implementation and is
    /// meant for validation, not production.
    pub fn with_determinant_path(
        bath: H,
        interaction: f64,
        proposals_per_sweep: usize,
        path: DeterminantPath,
    ) -> Result<Self, ImpurityError> {
        if !interaction.is_finite() || interaction <= 0.0 {
            return Err(ImpurityError::parameter(
                "U",
                format!("must be finite and positive, got {interaction}"),
            ));
        }
        if proposals_per_sweep == 0 {
            return Err(ImpurityError::parameter(
                "proposals_per_sweep",
                "must be at least 1",
            ));
        }
        Self::validate_bath(&bath)?;
        Ok(Self {
            bath,
            interaction,
            times: Vec::new(),
            proposals_per_sweep,
            proposed: 0,
            accepted: 0,
            path,
            inverse: InverseMatrix::empty(),
            stabilization_interval: DEFAULT_STABILIZATION_INTERVAL,
            updates_since_stabilization: 0,
            border_column: Vec::new(),
            border_row: Vec::new(),
            border_corner: 0.0,
            stats: CtiUpdateStats::default(),
        })
    }

    /// Reject a bath that cannot define a CT-INT weight.
    ///
    /// [`Hybridization`] is a public extension point, so the solver checks the
    /// contract it relies on instead of trusting the implementor: positive
    /// inverse temperature, at least one slice, and finite `G0` at a few
    /// sample times.
    fn validate_bath(bath: &H) -> Result<(), ImpurityError> {
        let beta = bath.beta();
        if !beta.is_finite() || beta <= 0.0 {
            return Err(ImpurityError::parameter(
                "beta",
                format!("must be finite and positive, got {beta}"),
            ));
        }
        if bath.slices() == 0 {
            return Err(ImpurityError::parameter("slices", "must be at least 1"));
        }
        for fraction in [0.0, 0.25, 0.5, 0.75] {
            let tau = fraction * beta;
            let value = bath.green_function(tau);
            if !value.is_finite() {
                return Err(ImpurityError::parameter(
                    "green_function",
                    format!("G0({tau}) is not finite ({value})"),
                ));
            }
        }
        Ok(())
    }

    /// Override the number of accepted updates between re-factorizations.
    pub fn with_stabilization_interval(mut self, interval: u64) -> Result<Self, ImpurityError> {
        if interval == 0 {
            return Err(ImpurityError::parameter(
                "stabilization_interval",
                "must be at least 1",
            ));
        }
        self.stabilization_interval = interval;
        Ok(self)
    }

    /// The bath.
    pub fn bath(&self) -> &H {
        &self.bath
    }

    /// Hubbard interaction `U`.
    pub fn interaction(&self) -> f64 {
        self.interaction
    }

    /// Inverse temperature, taken from the bath.
    pub fn beta(&self) -> f64 {
        self.bath.beta()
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

    /// Double occupancy implied by the expansion order for one sample,
    /// `k / (beta U)` (Gull et al. 2011, Eq. 61).
    pub fn double_occupancy(&self) -> f64 {
        self.times.len() as f64 / (self.bath.beta() * self.interaction)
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

    /// Rebuild the cached inverse from the current vertex times.
    ///
    /// Returns `false` when the determinant matrix is singular, in which case
    /// the sampler falls back to the reference path.
    fn stabilize(&mut self) -> bool {
        let matrix = self.determinant_matrix(&self.times);
        self.stats.factorizations += 1;
        self.updates_since_stabilization = 0;
        match InverseMatrix::new(&matrix) {
            Ok(inverse) => {
                self.inverse = inverse;
                self.stats.stabilization_rebuilds += 1;
                true
            }
            Err(_) => {
                if self.path.is_cached() {
                    self.path = DeterminantPath::Recompute;
                    self.stats.reference_fallbacks += 1;
                }
                false
            }
        }
    }

    /// Count one accepted determinant update and re-factorize when due.
    fn note_update(&mut self) {
        self.updates_since_stabilization += 1;
        if self.updates_since_stabilization >= self.stabilization_interval {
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
        let mut column = std::mem::take(&mut self.border_column);
        let mut row = std::mem::take(&mut self.border_row);
        column.clear();
        row.clear();
        for (index, &vertex_time) in self.times.iter().enumerate() {
            if skip == Some(index) {
                continue;
            }
            column.push(self.bath.green_function(vertex_time - time));
            row.push(self.bath.green_function(time - vertex_time));
        }
        self.border_column = column;
        self.border_row = row;
        self.border_corner = self.bath.green_function(0.0);
    }

    fn insert(&mut self, rng: &mut impl Rng) -> bool {
        if !self.path.is_cached() {
            return self.insert_reference(rng);
        }
        let order = self.times.len();
        let beta = self.bath.beta();
        let tau = rng.random::<f64>() * beta;
        let position = self.times.partition_point(|&existing| existing <= tau);
        self.fill_border(tau, None);
        let sigma = match self.inverse.bordered_append_ratio(
            position,
            &self.border_column,
            &self.border_row,
            self.border_corner,
        ) {
            Ok(sigma) => sigma,
            Err(_) => {
                self.stabilize();
                self.stats.numeric_rejections += 1;
                return false;
            }
        };
        let ratio = sigma * sigma * self.interaction * beta / (order + 1) as f64;
        if rng.random::<f64>() >= ratio.min(1.0) {
            return false;
        }
        let applied = self.inverse.bordered_append(
            position,
            &self.border_column,
            &self.border_row,
            self.border_corner,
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
        let beta = self.bath.beta();
        let pivot = self.inverse.inverse()[(index, index)];
        let ratio = pivot * pivot * order as f64 / (self.interaction * beta);
        if rng.random::<f64>() >= ratio.min(1.0) {
            return false;
        }
        let applied = self.inverse.bordered_remove(index);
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
        let tau = rng.random::<f64>() * self.bath.beta();
        let position = self
            .times
            .iter()
            .enumerate()
            .filter(|&(slot, &existing)| slot != index && existing <= tau)
            .count();
        self.fill_border(tau, Some(index));
        let ratio = match self.inverse.bordered_replace_ratio(
            index,
            &self.border_column,
            &self.border_row,
            self.border_corner,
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
        let removed = self.inverse.bordered_remove(index);
        self.times.remove(index);
        let inserted = self.inverse.bordered_append(
            position,
            &self.border_column,
            &self.border_row,
            self.border_corner,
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
        let beta = self.bath.beta();
        let tau = rng.random::<f64>() * beta;
        let old_det = self.determinant(&self.times);
        if old_det.abs() < f64::MIN_POSITIVE {
            return false;
        }
        let mut candidate = self.times.clone();
        candidate.push(tau);
        candidate.sort_by(f64::total_cmp);
        let new_det = self.determinant(&candidate);
        let ratio = (new_det / old_det).powi(2) * self.interaction * beta / (n + 1) as f64;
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
        let beta = self.bath.beta();
        let index = rng.random_range(0..n);
        let old_det = self.determinant(&self.times);
        if old_det.abs() < f64::MIN_POSITIVE {
            return false;
        }
        let mut candidate = self.times.clone();
        candidate.remove(index);
        let new_det = self.determinant(&candidate);
        let ratio = (new_det / old_det).powi(2) * n as f64 / (self.interaction * beta);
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
        let tau = rng.random::<f64>() * self.bath.beta();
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
                matrix[(row, column)] = self.bath.green_function(times[row] - times[column]);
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
        debug_assert_eq!(reference.size(), self.inverse.size());
        Ok(self
            .inverse
            .inverse()
            .data()
            .iter()
            .zip(reference.inverse().data())
            .map(|(cached, fresh)| (cached - fresh).abs())
            .fold(0.0, f64::max))
    }

    /// Interacting impurity Green's function `G(tau)` for one spin.
    ///
    /// Dyson form in the vertex representation,
    /// `G(tau) = G0(tau) - sum_ij G0(tau - tau_i) M^-1_ij G0(tau_j)`
    /// (Gull et al. 2011, Eqs. 58-60), with the cached inverse on the fast
    /// path. The result is the raw (sign-weighted) estimator; divide by
    /// [`CtiGeneral::sign`] averaged over samples to obtain the physical
    /// `G(tau)`.
    pub fn green_function_grid(&self, taus: &[f64]) -> Result<Vec<f64>, MatrixError> {
        let order = self.times.len();
        if order == 0 {
            return Ok(taus
                .iter()
                .map(|&tau| self.bath.green_function(tau))
                .collect());
        }
        let rebuilt;
        let inverse = if self.path.is_cached() {
            &self.inverse
        } else {
            rebuilt = InverseMatrix::new(&self.determinant_matrix(&self.times))?;
            &rebuilt
        };
        let mut values = Vec::with_capacity(taus.len());
        for &tau in taus {
            values.push(self.green_at(tau, inverse));
        }
        Ok(values)
    }

    /// Impurity density `<n_d>` for one spin, `G(0^-)`, as the raw
    /// (sign-weighted) estimator.
    ///
    /// Computed from the same Dyson sum as
    /// [`CtiGeneral::green_function_grid`] at `tau = 0`, so no measurement
    /// grid is needed and nothing is allocated beyond the return value.
    pub fn density(&self) -> Result<f64, MatrixError> {
        if self.times.is_empty() {
            return Ok(self.bath.equal_time_less());
        }
        let rebuilt;
        let inverse = if self.path.is_cached() {
            &self.inverse
        } else {
            rebuilt = InverseMatrix::new(&self.determinant_matrix(&self.times))?;
            &rebuilt
        };
        Ok(self.green_at(0.0, inverse))
    }

    /// `G(tau)` from the cached (or freshly built) inverse.
    fn green_at(&self, tau: f64, inverse: &InverseMatrix) -> f64 {
        let order = self.times.len();
        let mut correction = 0.0;
        for row in 0..order {
            let left = self.bath.green_function(tau - self.times[row]);
            for column in 0..order {
                correction += left
                    * inverse.inverse()[(row, column)]
                    * self.bath.green_function(self.times[column]);
            }
        }
        self.bath.green_function(tau) - correction
    }
}

impl CtiGeneral<SiamModel> {
    /// Construct a general sampler for the finite bath of a [`SiamModel`],
    /// taking `U` from the model.
    ///
    /// This is the bridge used to cross-check [`CtiGeneral`] against
    /// [`CtiSampler`](super::ctint::CtiSampler): with the same seed and
    /// proposal count the two must follow the same Markov chain, because the
    /// trait method delegates to `SiamModel::green_function`.
    pub fn from_siam(model: SiamModel, proposals_per_sweep: usize) -> Result<Self, ImpurityError> {
        let interaction = model.interaction();
        Self::new(model, interaction, proposals_per_sweep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::impurity::fermionic::hybridization::ClosureBath;
    use crate::impurity::fermionic::siam::BathLevel;
    use rand::SeedableRng;

    fn model() -> SiamModel {
        SiamModel::new(
            -0.4,
            1.2,
            1.7,
            vec![
                BathLevel::new(0.2, 0.4).expect("bath"),
                BathLevel::new(-0.6, 0.25).expect("bath"),
            ],
        )
        .expect("model")
    }

    #[test]
    fn bordered_entries_match_the_determinant_matrix() {
        let mut sampler = CtiGeneral::from_siam(model(), 8).expect("sampler");
        sampler.times = vec![0.1, 0.55];
        let tau = 0.33;
        let position = 1;
        sampler.fill_border(tau, None);
        let mut enlarged = sampler.times.clone();
        enlarged.insert(position, tau);
        let matrix = sampler.determinant_matrix(&enlarged);
        for old in 0..2 {
            let mapped = if old < position { old } else { old + 1 };
            assert!((sampler.border_column[old] - matrix[(mapped, position)]).abs() < 1e-12);
            assert!((sampler.border_row[old] - matrix[(position, mapped)]).abs() < 1e-12);
        }
        assert!((sampler.border_corner - matrix[(position, position)]).abs() < 1e-12);
    }

    #[test]
    fn empty_sampler_has_unit_determinant() {
        let sampler = CtiGeneral::from_siam(model(), 8).expect("sampler");
        assert_eq!(sampler.order(), 0);
        assert_eq!(sampler.inverse.size(), 0);
        assert_eq!(sampler.sign(), 1.0);
        assert_eq!(
            sampler.density().expect("density"),
            sampler.bath().equal_time_less()
        );
    }

    #[test]
    fn invalid_parameters_are_rejected() {
        assert!(CtiGeneral::new(model(), 0.0, 8).is_err());
        assert!(CtiGeneral::new(model(), -1.0, 8).is_err());
        assert!(CtiGeneral::new(model(), f64::NAN, 8).is_err());
        assert!(CtiGeneral::new(model(), 1.0, 0).is_err());
        let bath = ClosureBath::new(1.0, 8, |tau| -0.25 * tau).expect("bath");
        assert!(CtiGeneral::new(bath, 1.0, 8).is_ok());
        // A bath whose G0 is not finite cannot define a weight.
        struct NotFinite;
        impl Hybridization for NotFinite {
            fn beta(&self) -> f64 {
                1.0
            }
            fn slices(&self) -> usize {
                8
            }
            fn green_function(&self, tau: f64) -> f64 {
                if tau > 0.1 {
                    f64::NAN
                } else {
                    0.0
                }
            }
        }
        assert!(CtiGeneral::new(NotFinite, 1.0, 8).is_err());
        struct NoSlices;
        impl Hybridization for NoSlices {
            fn beta(&self) -> f64 {
                1.0
            }
            fn slices(&self) -> usize {
                0
            }
            fn green_function(&self, _tau: f64) -> f64 {
                0.0
            }
        }
        assert!(CtiGeneral::new(NoSlices, 1.0, 8).is_err());
        struct BadBeta;
        impl Hybridization for BadBeta {
            fn beta(&self) -> f64 {
                0.0
            }
            fn slices(&self) -> usize {
                8
            }
            fn green_function(&self, _tau: f64) -> f64 {
                0.0
            }
        }
        assert!(CtiGeneral::new(BadBeta, 1.0, 8).is_err());
    }

    /// The cached path and the reference path draw the same random numbers in
    /// the same order and use algebraically identical ratios, so with an
    /// unchanged proposal order the two must make the same decisions.
    #[test]
    fn cached_and_reference_paths_make_the_same_decisions() {
        let reference_model = model();
        let bath = ClosureBath::new(1.7, 32, move |tau| reference_model.green_function(tau))
            .expect("bath");
        let drive = |path: DeterminantPath| {
            let mut sampler =
                CtiGeneral::with_determinant_path(bath.clone(), 1.2, 16, path).expect("sampler");
            let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0xCAFE);
            for _ in 0..200 {
                sampler.sweep(&mut rng);
            }
            sampler
        };
        let fast = drive(DeterminantPath::Cached);
        let full = drive(DeterminantPath::Recompute);
        assert!(
            fast.order() > 3,
            "sampler did not build a configuration (order {})",
            fast.order()
        );
        assert_eq!(fast.order(), full.order(), "expansion order diverged");
        for (index, (left, right)) in fast.times().iter().zip(full.times()).enumerate() {
            assert_eq!(
                left.to_bits(),
                right.to_bits(),
                "vertex {index} time diverged"
            );
        }
        assert_eq!(fast.sign(), full.sign());
        let taus: Vec<f64> = (0..8)
            .map(|index| (index as f64 + 0.5) * 1.7 / 8.0)
            .collect();
        let cached = fast.green_function_grid(&taus).expect("cached green");
        let reference = full.green_function_grid(&taus).expect("reference green");
        for (index, (cached, reference)) in cached.iter().zip(&reference).enumerate() {
            assert!(
                (cached - reference).abs() < 1e-10,
                "tau[{index}]: cached {cached} vs reference {reference}"
            );
        }
        assert_eq!(
            fast.density().expect("cached density").to_bits(),
            full.density().expect("reference density").to_bits()
        );
    }

    #[test]
    fn fast_path_uses_local_updates_instead_of_factorizations() {
        let reference_model = model();
        let bath = ClosureBath::new(1.7, 32, move |tau| reference_model.green_function(tau))
            .expect("bath");
        let mut sampler = CtiGeneral::new(bath, 1.2, 16)
            .expect("sampler")
            .with_stabilization_interval(32)
            .expect("interval");
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0x5EED);
        for _ in 0..300 {
            sampler.sweep(&mut rng);
        }
        let stats = sampler.update_stats();
        let updates = stats.insertions + stats.removals + stats.moves;
        assert!(updates > 500, "too few accepted updates: {updates}");
        assert!(
            stats.factorizations * 4 <= updates,
            "{} factorizations for {updates} accepted updates",
            stats.factorizations
        );
        assert_eq!(stats.reference_fallbacks, 0);
        assert!(stats.insertions > 0 && stats.removals > 0 && stats.moves > 0);
        assert!(sampler.inverse_deviation().expect("deviation") < 1e-10);
    }
}
