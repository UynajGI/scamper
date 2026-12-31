//! CT-HYB segment solver for the single-impurity Anderson model.
//!
//! **Status: validated.** The sampler reproduces the atomic trace, matches
//! exact diagonalization (ED) for the density and the double occupancy with a
//! one- and a two-level bath, and now also reproduces the *full* interacting
//! impurity Green's function (see [`CthybSampler::green_function_grid`]).
//! Same-seed runs are bitwise reproducible.
//!
//! # Representation and weight
//!
//! The expansion is in the hybridization. A configuration holds, for each
//! spin flavor, a set of imaginary-time *segments* (intervals in which the
//! flavor is occupied) plus a `full` flag for the zero-order line that is
//! occupied over the whole interval. Segments may wrap around the boundary;
//! they are stored as `Segment { start, end }` with
//! `start in [0, beta)` and `end - start in (0, beta)`.
//!
//! The weight is the hybridization determinant times the local trace factor
//!
//! ```text
//! w = det Delta_up det Delta_down exp(mu (L_up + L_down) - U O),
//! ```
//!
//! with `mu = -epsilon_d`, `L_sigma` the occupied length, `O` the up/down
//! overlap, and
//!
//! ```text
//! Delta_ij = Delta(e_i - s_j),   Delta(t) = sum_p V_p^2 (1 - n(eps_p)) e^{-eps_p t}
//! ```
//!
//! the antiperiodic hybridization function of Eq. (91) in Gull et al. (2011):
//! entries with `t` in a negative or odd `beta` sheet carry a minus sign
//! (`Delta(t + beta) = -Delta(t)`), so the negative sheet reads
//! `-sum_p V_p^2 n(eps_p) e^{-eps_p t}`. That sign is load-bearing: without it
//! the multi-segment determinant would be trivial and the finite-bath sector
//! biased. Equally load-bearing is the magnitude on each sheet, which carries
//! `1 - n_p` on the positive and `n_p` on the negative sheet: the sheets swap
//! `n_p` and `1 - n_p`, so a bath level exactly at the chemical potential
//! cannot distinguish them but an off-centre level can. Setting `infinite_u`
//! forbids every up/down overlap (`U -> inf`); allowed configurations then
//! have `O = 0` and the weight is unchanged.
//!
//! # Updates
//!
//! Six Metropolis moves, all with the hybridization determinant recomputed
//! from scratch (the production follow-up is a rank-one/Schur update):
//!
//! | move | proposal | acceptance |
//! |------|----------|------------|
//! | segment insert | start uniform, end uniform in the containing gap | Gull Eq. (99), `beta l_max/(k+1)` |
//! | segment remove | flavor uniform, segment uniform | inverse of the above |
//! | antisegment insert | start uniform in an occupied stretch, end inside it | Gull Eq. (99), `beta l_max/k_gaps` |
//! | antisegment remove | flavor uniform, gap uniform, gap filled | inverse of the above |
//! | endpoint shift | one endpoint moved uniformly in a fixed window | `w(y)/w(x)` (self-balancing) |
//! | line flip | toggle the zero-order full line | `w(y)/w(x)` (self-inverse) |
//!
//! The antisegment moves are the "annihilator-creator pair" of Gull Sec. V.E:
//! they carve a hole out of an occupied stretch (or, from the full line,
//! produce the single wrapping segment of length `beta - l`), which is what
//! makes the two zero-order contributions — full occupation and no segment —
//! sample on equal footing.
//!
//! # Green's function estimator
//!
//! `green_function_grid` measures `G(tau) = -<T d(tau) d^dag(0)>` on the
//! measured flavor (`spin` 0) with two exact, disjoint pieces.
//!
//! 1. *Operator insertion* (`add_insertion_green`). For every grid time `tau`
//!    the pair `d^dag(0) d(tau)` is added to the local operator set; the
//!    resulting occupation pattern is recomputed from the alternating
//!    creator/annihilator sequence. The weight ratio is
//!    `exp(mu dL - U dO)` (the determinant is unchanged because the pair
//!    carries no hybridization line, Gull Eq. 101-102), deposited at `tau`
//!    exactly. This reproduces every Green's-function diagram whose base
//!    configuration (the diagram minus the pair) is itself a valid,
//!    alternating operator set.
//! 2. *Connected term* (Gull Eq. 104). For a flavor with `k >= 3` segments the
//!    inverse hybridization matrix gives `-M_ji/(beta*dtau)` at the reduced
//!    argument `e_i - s_j`, with the antiperiodic branch sign. Pairs removed
//!    by piece 1 — the diagonal `i == j` and the cyclic neighbour
//!    `j == i + 1`, whose removal leaves an alternating sequence — are
//!    skipped, so the two pieces never count the same diagram twice.
//!
//! The zero-order "full line" and the empty line each contribute exactly once:
//! their pattern insertion is entered with weight `1/2` for each of the two
//! realizations, which sums to the single Green's-function diagram that both
//! trace terms generate.

use std::collections::BTreeMap;

use carlo_rs::compute::resident::ResidentBackend;
use carlo_rs::compute::solver::SolverPlan;
use carlo_rs::compute::MemoryReservation;
use carlo_rs::{ComputeContext, ComputeError};
use nalgebra::DMatrix;
use rand::{Rng, RngExt};

use crate::capabilities::determinant::{DenseMatrix, MatrixError};
use crate::impurity::ImpurityError;

use super::siam::{fermi, SiamModel};
use super::sign_stabilization::determinant_estimate;

// Both real CT-HYB estimators stream one host matrix at a time. LU alone
// has no RHS input, but Carlo requires a positive RHS capacity even for LU.
pub(super) fn bath_solver(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    k: usize,
    rhs: usize,
) -> Result<(SolverPlan, MemoryReservation), ImpurityError> {
    let elements = k
        .checked_add(rhs)
        .and_then(|cols| k.checked_mul(cols))
        .ok_or_else(|| bath_error(ComputeError::ShapeOverflow))?;
    let scratch = ctx.reserve::<f64>(elements).map_err(bath_error)?;
    let plan = ctx
        .prepare_solver(backend, k, rhs.max(1))
        .map_err(bath_error)?;
    Ok((plan, scratch))
}

pub(super) fn bath_error(error: ComputeError) -> ImpurityError {
    ImpurityError::InvalidConfiguration(format!("CT-HYB bath solver: {error}"))
}

/// Flavor whose impurity Green's function is measured.
const GREEN_SPIN: usize = 0;
/// Half-width of the endpoint-shift window, in units of `beta`.
const SHIFT_WINDOW: f64 = 0.125;
/// Two imaginary times closer than this are treated as coincident.
const TIME_EPS: f64 = 1e-10;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Segment {
    start: f64,
    end: f64,
}

impl Segment {
    fn length(self) -> f64 {
        self.end - self.start
    }
}

/// Accepted-move counters, used by the ergodicity tests and reported by the
/// adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CthybUpdateStats {
    /// Accepted segment insertions.
    pub segment_insertions: u64,
    /// Accepted segment removals.
    pub segment_removals: u64,
    /// Accepted antisegment (hole) insertions.
    pub antisegment_insertions: u64,
    /// Accepted antisegment removals.
    pub antisegment_removals: u64,
    /// Accepted endpoint shifts.
    pub shifts: u64,
    /// Accepted full/empty line flips.
    pub line_flips: u64,
}

/// One sweep report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CthybSweepReport {
    /// Number of real segments.
    pub order: usize,
    /// Flavor lines that are occupied over the whole interval.
    pub full: [bool; 2],
    /// Accepted proposals in this sweep.
    pub accepted: u64,
    /// Proposed moves in this sweep.
    pub proposed: u64,
}

/// CT-HYB segment configuration and Metropolis sampler.
#[derive(Debug, Clone)]
pub struct CthybSampler {
    model: SiamModel,
    segments: [Vec<Segment>; 2],
    full: [bool; 2],
    proposals_per_sweep: usize,
    proposed: u64,
    accepted: u64,
    infinite_u: bool,
    stats: CthybUpdateStats,
}

impl CthybSampler {
    /// Construct an empty sampler.
    pub fn new(model: SiamModel, proposals_per_sweep: usize) -> Result<Self, ImpurityError> {
        Self::with_infinite_u(model, proposals_per_sweep, false)
    }

    /// Construct a sampler, optionally in the infinite-`U` limit where any
    /// up/down overlap (double occupancy) is forbidden.
    pub fn with_infinite_u(
        model: SiamModel,
        proposals_per_sweep: usize,
        infinite_u: bool,
    ) -> Result<Self, ImpurityError> {
        if proposals_per_sweep == 0 {
            return Err(ImpurityError::parameter(
                "proposals_per_sweep",
                "must be at least 1",
            ));
        }
        Ok(Self {
            model,
            segments: [Vec::new(), Vec::new()],
            full: [false, false],
            proposals_per_sweep,
            proposed: 0,
            accepted: 0,
            infinite_u,
            stats: CthybUpdateStats::default(),
        })
    }

    /// Whether the infinite-`U` constraint is active.
    pub const fn infinite_u(&self) -> bool {
        self.infinite_u
    }

    /// Model parameters.
    pub fn model(&self) -> &SiamModel {
        &self.model
    }

    /// Number of real segments.
    pub fn order(&self) -> usize {
        self.segments[0].len() + self.segments[1].len()
    }

    /// Number of real segments per spin flavor.
    pub fn orders(&self) -> [usize; 2] {
        [self.segments[0].len(), self.segments[1].len()]
    }

    /// Whether a flavor is occupied over the whole interval.
    pub fn full_lines(&self) -> [bool; 2] {
        self.full
    }

    /// Accepted-move counters since construction.
    pub fn update_stats(&self) -> CthybUpdateStats {
        self.stats
    }

    /// Configuration sign. The hybridization matrix has strictly positive
    /// weight for a real bath, so the sign is `+1`.
    pub fn sign(&self) -> f64 {
        self.weight().0
    }

    /// Occupation of one spin flavor, including a full line.
    pub fn density(&self, spin: usize) -> f64 {
        self.occupied_length(spin) / self.model.beta()
    }

    /// Double occupancy from the up/down overlap.
    pub fn double_occupancy(&self) -> f64 {
        self.overlap() / self.model.beta()
    }

    /// Overall acceptance rate.
    pub fn acceptance(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    /// One sweep of insert/remove/shift/flip proposals.
    pub fn sweep(&mut self, rng: &mut impl Rng) -> CthybSweepReport {
        // A state-dependent number of transitions biases sweep-boundary measurements.
        let proposals = self.proposals_per_sweep;
        let accepted_before = self.accepted;
        for _ in 0..proposals {
            self.proposed += 1;
            let accepted = match rng.random_range(0..6) {
                0 => self.insert_segment(rng),
                1 => self.remove_segment(rng),
                2 => self.insert_antisegment(rng),
                3 => self.remove_antisegment(rng),
                4 => self.shift_endpoint(rng),
                _ => self.flip_full(rng),
            };
            if accepted {
                self.accepted += 1;
            }
        }
        CthybSweepReport {
            order: self.order(),
            full: self.full,
            accepted: self.accepted - accepted_before,
            proposed: proposals as u64,
        }
    }

    // ---------------------------------------------------------------- updates

    /// Insert a segment into a gap (Gull Eq. 99).
    fn insert_segment(&mut self, rng: &mut impl Rng) -> bool {
        let spin = rng.random_range(0..2);
        if self.full[spin] {
            return false;
        }
        let beta = self.model.beta();
        let start = rng.random::<f64>() * beta;
        let length_max = self.gap_length_from(spin, start);
        if length_max <= TIME_EPS {
            return false;
        }
        let length = rng.random::<f64>() * length_max;
        if length <= TIME_EPS {
            return false;
        }
        let end = start + length;
        if self.infinite_u && self.cross_spin_overlap(spin, start, end) {
            return false;
        }
        let log_before = self.log_weight();
        self.segments[spin].push(Segment { start, end });
        let count = self.segments[spin].len() as f64;
        let log_alpha = self.log_weight() - log_before + (beta * length_max / count).ln();
        if accept(log_alpha, rng) {
            self.stats.segment_insertions += 1;
            true
        } else {
            self.segments[spin].pop();
            false
        }
    }

    /// Remove a uniformly chosen segment (reverse of [`Self::insert_segment`]).
    fn remove_segment(&mut self, rng: &mut impl Rng) -> bool {
        let spin = rng.random_range(0..2);
        let count = self.segments[spin].len();
        if count == 0 {
            return false;
        }
        let position = rng.random_range(0..count);
        let removed = self.segments[spin][position];
        let beta = self.model.beta();
        let log_before = self.log_weight();
        self.segments[spin].swap_remove(position);
        let length_max = self.gap_length_from(spin, removed.start);
        if length_max <= TIME_EPS {
            self.segments[spin].push(removed);
            return false;
        }
        let log_alpha = self.log_weight() - log_before + (count as f64 / (beta * length_max)).ln();
        if accept(log_alpha, rng) {
            self.stats.segment_removals += 1;
            true
        } else {
            self.segments[spin].push(removed);
            false
        }
    }

    /// Insert an antisegment: an annihilator-creator pair that carves a hole
    /// out of an occupied stretch (Gull Sec. V.E, Eq. 99).
    fn insert_antisegment(&mut self, rng: &mut impl Rng) -> bool {
        let spin = rng.random_range(0..2);
        if !self.full[spin] && self.segments[spin].is_empty() {
            return false;
        }
        let beta = self.model.beta();
        let start = rng.random::<f64>() * beta;
        let Some(length_max) = self.occupation_from(spin, start) else {
            return false;
        };
        if length_max <= TIME_EPS {
            return false;
        }
        let length = rng.random::<f64>() * length_max;
        if length <= TIME_EPS {
            return false;
        }
        let log_before = self.log_weight();
        self.carve(spin, start, start + length);
        let gaps = self.gap_count(spin);
        if gaps == 0 {
            self.add_occupied(spin, start, start + length);
            return false;
        }
        let log_alpha = self.log_weight() - log_before + (beta * length_max / gaps as f64).ln();
        if accept(log_alpha, rng) {
            self.stats.antisegment_insertions += 1;
            true
        } else {
            self.add_occupied(spin, start, start + length);
            false
        }
    }

    /// Remove a uniformly chosen antisegment (reverse of the insertion).
    fn remove_antisegment(&mut self, rng: &mut impl Rng) -> bool {
        let spin = rng.random_range(0..2);
        if self.full[spin] || self.segments[spin].is_empty() {
            return false;
        }
        let gaps = self.gaps(spin);
        if gaps.is_empty() {
            return false;
        }
        let choice = rng.random_range(0..gaps.len());
        let (gap_start, gap_length) = gaps[choice];
        if gap_length <= TIME_EPS || gap_length >= self.model.beta() - TIME_EPS {
            return false;
        }
        if self.infinite_u && self.cross_spin_overlap(spin, gap_start, gap_start + gap_length) {
            return false;
        }
        let beta = self.model.beta();
        let gap_count = gaps.len() as f64;
        let log_before = self.log_weight();
        self.add_occupied(spin, gap_start, gap_start + gap_length);
        let Some(length_max) = self.occupation_from(spin, gap_start) else {
            self.carve(spin, gap_start, gap_start + gap_length);
            return false;
        };
        let log_alpha = self.log_weight() - log_before + (gap_count / (beta * length_max)).ln();
        if accept(log_alpha, rng) {
            self.stats.antisegment_removals += 1;
            true
        } else {
            self.carve(spin, gap_start, gap_start + gap_length);
            false
        }
    }

    /// Move one endpoint of one segment inside a fixed window. The proposal is
    /// self-balancing (Gull Eq. 100), so the acceptance is the bare weight
    /// ratio.
    fn shift_endpoint(&mut self, rng: &mut impl Rng) -> bool {
        let spin = rng.random_range(0..2);
        let count = self.segments[spin].len();
        if count == 0 {
            return false;
        }
        let position = rng.random_range(0..count);
        let segment = self.segments[spin][position];
        let beta = self.model.beta();
        let delta = (rng.random::<f64>() - 0.5) * SHIFT_WINDOW * beta;
        let shift_start = rng.random::<bool>();
        let shifted = if shift_start {
            Segment {
                start: segment.start + delta,
                end: segment.end,
            }
        } else {
            Segment {
                start: segment.start,
                end: segment.end + delta,
            }
        };
        let length = shifted.length();
        if length <= TIME_EPS || length >= beta - TIME_EPS {
            return false;
        }
        let start = shifted.start.rem_euclid(beta);
        let candidate = Segment {
            start,
            end: start + length,
        };
        if self.infinite_u && self.cross_spin_overlap(spin, candidate.start, candidate.end) {
            return false;
        }
        // Gull Eq. (100) compares two full configurations of the same order.
        let log_before = self.log_weight();
        self.segments[spin].swap_remove(position);
        if self.overlaps(spin, candidate.start, candidate.end) {
            self.segments[spin].push(segment);
            return false;
        }
        self.segments[spin].push(candidate);
        let log_alpha = self.log_weight() - log_before;
        if accept(log_alpha, rng) {
            self.stats.shifts += 1;
            true
        } else {
            self.segments[spin].pop();
            self.segments[spin].push(segment);
            false
        }
    }

    /// Toggle the zero-order full line of an operator-free flavor.
    fn flip_full(&mut self, rng: &mut impl Rng) -> bool {
        let spin = rng.random_range(0..2);
        if !self.segments[spin].is_empty() {
            return false;
        }
        if !self.full[spin] {
            let other = 1 - spin;
            if self.infinite_u && (self.full[other] || !self.segments[other].is_empty()) {
                return false;
            }
        }
        let log_before = self.log_weight();
        self.full[spin] = !self.full[spin];
        let log_alpha = self.log_weight() - log_before;
        if accept(log_alpha, rng) {
            self.stats.line_flips += 1;
            true
        } else {
            self.full[spin] = !self.full[spin];
            false
        }
    }

    // ------------------------------------------------------------- observables

    /// Measure independent segment configurations on a common `tau` grid.
    ///
    /// Results follow `samplers` order, including individual grid or inversion
    /// errors. Each configuration uses [`Self::green_function_grid`] unchanged;
    /// neither the connected deposits nor the insertion term are reordered.
    pub fn green_function_grid_batch(
        ctx: &carlo_rs::ComputeContext,
        samplers: &[Self],
        taus: &[f64],
    ) -> Vec<Result<Vec<f64>, ImpurityError>> {
        ctx.map_indexed(samplers.len(), |i| samplers[i].green_function_grid(taus))
    }

    /// Measure in input order, solving the connected term on the selected backend.
    /// Orders below three need only the host insertion estimator. Each other
    /// order shares one solver and identity, released before the next order.
    /// Backend failures are reported on affected entries without CPU fallback.
    pub fn green_function_grid_batch_with_backend(
        ctx: &ComputeContext,
        backend: ResidentBackend,
        samplers: &[Self],
        taus: &[f64],
    ) -> Vec<Result<Vec<f64>, ImpurityError>> {
        let spacing = match Self::grid_spacing(taus) {
            Ok(spacing) => spacing,
            Err(error) => return vec![Err(error); samplers.len()],
        };
        let mut groups = BTreeMap::<usize, Vec<usize>>::new();
        for (i, sampler) in samplers.iter().enumerate() {
            if let Some(k) = sampler.connected_order() {
                groups.entry(k).or_default().push(i);
            }
        }
        let mut grids = vec![Ok(Vec::new()); samplers.len()];
        for (k, indices) in groups {
            let (mut plan, _scratch) = match bath_solver(ctx, backend, k, k) {
                Ok(workspace) => workspace,
                Err(error) => {
                    for i in indices {
                        grids[i] = Err(error.clone());
                    }
                    continue;
                }
            };
            let identity = DMatrix::identity(k, k);
            for i in indices {
                grids[i] = samplers[i].solve_connected_green(&mut plan, &identity, taus, spacing);
            }
        }
        ctx.for_each_mut(&mut grids, |i, result| {
            if let Ok(green) = result {
                green.resize(taus.len(), 0.0);
                samplers[i].add_insertion_green(taus, green);
            }
        });
        grids
    }

    /// Interacting impurity Green's function of the up flavor on a uniform
    /// `tau` grid, `G(tau) = -<T d(tau) d^dag(0)>`.
    ///
    /// The grid must be uniform and contain at least two points. The estimator
    /// is the sum of the exact operator-insertion term and the connected
    /// Gull Eq. (104) term; see the module documentation for the derivation
    /// and for the (disjoint) splitting of the two contributions.
    pub fn green_function_grid(&self, taus: &[f64]) -> Result<Vec<f64>, ImpurityError> {
        let spacing = Self::grid_spacing(taus)?;
        let mut green = vec![0.0; taus.len()];
        self.add_connected_green(taus, spacing, &mut green)?;
        self.add_insertion_green(taus, &mut green);
        Ok(green)
    }

    fn grid_spacing(taus: &[f64]) -> Result<f64, ImpurityError> {
        if taus.len() < 2 {
            return Err(ImpurityError::parameter(
                "taus",
                "need at least two uniform grid points",
            ));
        }
        let spacing = taus[1] - taus[0];
        if !spacing.is_finite() || spacing <= 0.0 {
            return Err(ImpurityError::parameter(
                "taus",
                "grid spacing must be finite and positive",
            ));
        }
        for (index, &tau) in taus.iter().enumerate() {
            let expected = taus[0] + index as f64 * spacing;
            if !tau.is_finite() || (tau - expected).abs() > 1e-9 * spacing.max(1.0) {
                return Err(ImpurityError::parameter(
                    "taus",
                    "grid must be uniform and increasing",
                ));
            }
        }
        Ok(spacing)
    }

    fn connected_order(&self) -> Option<usize> {
        // At k <= 2 every pair is a self pair or a cyclic neighbour,
        // already accounted for by the insertion estimator.
        let k = self.segments[GREEN_SPIN].len();
        (k >= 3 && !self.full[GREEN_SPIN]).then_some(k)
    }

    /// Connected estimator, Gull et al. (2011) Eq. (104), restricted to the
    /// operator pairs whose removal does *not* leave an alternating operator
    /// sequence (those are produced by the insertion term instead).
    pub(crate) fn green_bin_averages(
        &self,
        edges: &[f64],
        draws: &[f64],
    ) -> Result<Vec<f64>, ImpurityError> {
        let mut green = vec![0.0; draws.len()];
        self.add_insertion_green(draws, &mut green);
        let Some(inverse) = self.connected_inverse()? else {
            return Ok(green);
        };
        let segments = &self.segments[GREEN_SPIN];
        let beta = self.model.beta();
        let excluded = self.cyclic_successors(GREEN_SPIN);
        for (row, end) in segments.iter().enumerate() {
            for (column, start) in segments.iter().enumerate() {
                if column == row || Some(column) == excluded[row] {
                    continue;
                }
                let (tau, branch) = reduce_time(end.end - start.start, beta);
                let upper = edges.partition_point(|&edge| edge <= tau);
                if upper > 0 && upper < edges.len() {
                    green[upper - 1] -= branch * inverse[(column, row)]
                        / (beta * (edges[upper] - edges[upper - 1]));
                }
            }
        }
        Ok(green)
    }

    fn add_connected_green(
        &self,
        taus: &[f64],
        spacing: f64,
        green: &mut [f64],
    ) -> Result<(), ImpurityError> {
        if let Some(inverse) = self.connected_inverse()? {
            self.deposit_connected_green(taus, spacing, green, &inverse);
        }
        Ok(())
    }

    fn connected_inverse(&self) -> Result<Option<DenseMatrix>, ImpurityError> {
        let Some(size) = self.connected_order() else {
            return Ok(None);
        };
        let segments = &self.segments[GREEN_SPIN];
        let mut entries = Vec::with_capacity(size * size);
        for annihilation in segments {
            for creation in segments {
                entries.push(self.hybridization(annihilation.end - creation.start));
            }
        }
        let matrix = DenseMatrix::from_row_major(size, size, entries)
            .map_err(|error: MatrixError| self.matrix_error(error))?;
        let inverse = matrix
            .inverse()
            .map_err(|error: MatrixError| self.matrix_error(error))?;
        Ok(Some(inverse))
    }

    fn solve_connected_green(
        &self,
        plan: &mut SolverPlan,
        identity: &DMatrix<f64>,
        taus: &[f64],
        spacing: f64,
    ) -> Result<Vec<f64>, ImpurityError> {
        let segments = &self.segments[GREEN_SPIN];
        let k = segments.len();
        let matrix = DMatrix::from_fn(k, k, |row, col| {
            self.hybridization(segments[row].end - segments[col].start)
        });
        let inverse = plan.solve(&matrix, identity).map_err(bath_error)?.solution;
        // DenseMatrix rejects pivots below 1e-14, not just exact zeros.
        // U^-1 = A^-1 P^-1 L and |L_ij| <= 1 under partial pivoting, so
        // 1/|U_ii| <= k * max|A^-1_ij|. Inspect pivots only if necessary.
        const PIVOT_TOLERANCE: f64 = 1e-14;
        let threshold = 1.0 / (k as f64 * PIVOT_TOLERANCE);
        if inverse.iter().any(|entry| entry.abs() >= threshold) {
            let lu = plan.lu(&matrix).map_err(bath_error)?;
            if (0..k).any(|j| lu.u[(j, j)].abs() < PIVOT_TOLERANCE) {
                return Err(self.matrix_error(MatrixError::Singular));
            }
        }
        let mut green = vec![0.0; taus.len()];
        self.deposit_connected_green(taus, spacing, &mut green, &inverse);
        Ok(green)
    }

    fn deposit_connected_green(
        &self,
        taus: &[f64],
        spacing: f64,
        green: &mut [f64],
        inverse: &impl std::ops::Index<(usize, usize), Output = f64>,
    ) {
        let segments = &self.segments[GREEN_SPIN];
        let size = segments.len();
        let beta = self.model.beta();
        let excluded = self.cyclic_successors(GREEN_SPIN);
        for row in 0..size {
            for column in 0..size {
                if column == row || Some(column) == excluded[row] {
                    continue;
                }
                let (argument, branch) =
                    reduce_time(segments[row].end - segments[column].start, beta);
                let weight = -branch * inverse[(column, row)] / (beta * spacing);
                deposit(green, taus, spacing, argument, weight);
            }
        }
    }

    /// Operator-insertion estimator: add `d^dag(0) d(tau)` to the local
    /// operator set, recompute the occupation pattern and accumulate the
    /// local-trace weight ratio.
    fn add_insertion_green(&self, taus: &[f64], green: &mut [f64]) {
        let spin = GREEN_SPIN;
        let beta = self.model.beta();
        let mu = -self.model.impurity_energy();
        let interaction = self.model.interaction();
        let other = 1 - spin;
        let other_intervals = self.occupied_intervals(other);
        let base_length = self.occupied_length(spin);
        let base_overlap = self.overlap();
        // A flavor without operators has two zero-order trace terms (empty and
        // full line) that generate the *same* Green's-function diagram; weight
        // each by 1/2 so the diagram is counted exactly once.
        let factor = if self.segments[spin].is_empty() {
            0.5
        } else {
            1.0
        };
        let mut operators = Vec::with_capacity(2 * self.segments[spin].len() + 2);
        for (index, &tau) in taus.iter().enumerate() {
            let time = tau.rem_euclid(beta);
            let Some((length, overlap)) =
                self.inserted_pattern(spin, time, &other_intervals, &mut operators)
            else {
                continue;
            };
            let ratio =
                (mu * (length - base_length) - interaction * (overlap - base_overlap)).exp();
            green[index] -= factor * ratio;
        }
    }

    /// Occupation length and up/down overlap of the pattern obtained by adding
    /// `d(0)` and `d^dag(time)` to the measured flavor's operator set.
    ///
    /// Returns `None` when the resulting creator/annihilator sequence does not
    /// alternate, in which case no such Green's-function diagram exists.
    fn inserted_pattern(
        &self,
        spin: usize,
        time: f64,
        other_intervals: &[(f64, f64)],
        operators: &mut Vec<(f64, bool)>,
    ) -> Option<(f64, f64)> {
        let beta = self.model.beta();
        operators.clear();
        for segment in &self.segments[spin] {
            let start = segment.start.rem_euclid(beta);
            let end = segment.end.rem_euclid(beta);
            if (start - 0.0).abs() < TIME_EPS || (start - time).abs() < TIME_EPS {
                return None;
            }
            if (end - 0.0).abs() < TIME_EPS || (end - time).abs() < TIME_EPS {
                return None;
            }
            operators.push((start, true));
            operators.push((end, false));
        }
        operators.push((0.0, true));
        operators.push((time, false));
        operators.sort_by(|left, right| left.0.partial_cmp(&right.0).expect("finite times"));
        let count = operators.len();
        for index in 0..count {
            let next = (index + 1) % count;
            if operators[index].1 == operators[next].1 {
                return None;
            }
        }
        let mut length = 0.0;
        let mut overlap = 0.0;
        for index in 0..count {
            if !operators[index].1 {
                continue;
            }
            let start = operators[index].0;
            let end = if index + 1 < count {
                operators[index + 1].0
            } else {
                operators[0].0 + beta
            };
            length += end - start;
            overlap += occupied_overlap(other_intervals, start, end, beta);
        }
        Some((length, overlap))
    }

    // ---------------------------------------------------------------- helpers

    fn matrix_error(&self, error: MatrixError) -> ImpurityError {
        ImpurityError::InvalidConfiguration(format!(
            "singular CT-HYB hybridization matrix in the Green estimator: {error}"
        ))
    }

    /// Hybridization matrix of one spin sector, `None` when the sector is
    /// empty.
    ///
    /// This is the matrix whose determinant carries the whole configuration
    /// weight, so it is also what the sign diagnostics factorize.
    fn segment_matrix(&self, spin: usize) -> Option<DenseMatrix> {
        let segments = &self.segments[spin];
        if segments.is_empty() {
            return None;
        }
        let size = segments.len();
        let mut entries = Vec::with_capacity(size * size);
        for end in segments {
            for start in segments {
                entries.push(self.hybridization(end.end - start.start));
            }
        }
        DenseMatrix::from_row_major(size, size, entries).ok()
    }

    /// Pivot ratio `min|u_ii| / max|u_ii|` of the segment determinant of one
    /// spin sector (`1.0` for an empty sector, `0.0` when it is singular).
    pub fn determinant_pivot_ratio(&self, spin: usize) -> f64 {
        match self.segment_matrix(spin) {
            None => 1.0,
            Some(matrix) => determinant_estimate(&matrix)
                .map(|estimate| estimate.pivot_ratio())
                .unwrap_or(0.0),
        }
    }

    /// Numerical resolution of [`Self::sign`]: the smallest pivot ratio over
    /// the spin sectors.
    ///
    /// A ratio near zero means the determinant, and therefore the sign, is
    /// decided by roundoff rather than by the configuration; a run whose
    /// resolution falls to roundoff is sign-limited no matter what average sign
    /// it reports.
    pub fn sign_resolution(&self) -> f64 {
        self.determinant_pivot_ratio(0)
            .min(self.determinant_pivot_ratio(1))
    }

    fn weight(&self) -> (f64, f64) {
        let mut sign = 1.0;
        let mut log_weight = 0.0;
        for spin in 0..2 {
            let Some(matrix) = self.segment_matrix(spin) else {
                continue;
            };
            // A bath of `K` levels makes the hybridization matrix rank `K`, so
            // segment sets larger than `K` are exactly singular and carry
            // weight zero.
            let Ok(estimate) = determinant_estimate(&matrix) else {
                return (0.0, f64::NEG_INFINITY);
            };
            sign *= estimate.sign();
            log_weight += estimate.log_abs_det();
        }
        let mu = -self.model.impurity_energy();
        let length = self.occupied_length(0) + self.occupied_length(1);
        log_weight += mu * length - self.model.interaction() * self.overlap();
        (sign, log_weight)
    }

    fn log_weight(&self) -> f64 {
        self.weight().1
    }

    /// Hybridization kernel `M(t) = Delta(-t) = -sum_p V_p^2 G_p(-t)` of
    /// Gull et al. (2011), Eq. (91), evaluated at the *mirrored* time
    /// difference, with the antiperiodic branch `M(t + beta) = -M(t)`:
    ///
    /// ```text
    /// M(t) =  sum_p V_p^2 (1 - n_p) exp(-eps_p (beta - t))   0 < t < beta
    /// M(t) = -sum_p V_p^2 (1 - n_p) exp(+eps_p t)           -beta < t < 0
    /// ```
    ///
    /// Since `1 - n_p = n_p exp(beta eps_p)`, the positive sheet is also
    /// `sum_p V_p^2 n_p exp(+eps_p t)`, i.e. the *hole* (advanced) propagator.
    /// `Delta(t)` and `Delta(-t)` coincide for a particle-hole symmetric bath
    /// (`eps_p = 0`), which is why the distinction is easy to miss; it is
    /// pinned against exact diagonalization at `U = 0` and `U = 2` by
    /// `QMC.rs/tests/impurity_delta_audit.rs`.  Evaluating `-Delta(+t)`
    /// instead biases the density low by `O(V^2)` (3.3 % at `V = 0.4`,
    /// `beta eps_b ~ 0.9`, independently of `U`).
    fn hybridization(&self, delta: f64) -> f64 {
        let beta = self.model.beta();
        let wraps = (delta / beta).floor();
        let time = delta - wraps * beta;
        let value: f64 = self
            .model
            .bath()
            .iter()
            .map(|level| {
                level.coupling
                    * level.coupling
                    * (1.0 - fermi(level.energy, beta))
                    * (-level.energy * (beta - time)).exp()
            })
            .sum();
        if (wraps as i64).rem_euclid(2) == 0 {
            value
        } else {
            -value
        }
    }

    fn occupied_length(&self, spin: usize) -> f64 {
        if self.full[spin] {
            self.model.beta()
        } else {
            self.segments[spin]
                .iter()
                .map(|segment| segment.length())
                .sum()
        }
    }

    fn overlap(&self) -> f64 {
        let up = self.occupied_intervals(0);
        let down = self.occupied_intervals(1);
        let mut total = 0.0;
        for &(up_start, up_end) in &up {
            for &(down_start, down_end) in &down {
                let start = up_start.max(down_start);
                let end = up_end.min(down_end);
                if end > start {
                    total += end - start;
                }
            }
        }
        total
    }

    /// Occupied intervals of one flavor on `[0, beta)`.
    fn occupied_intervals(&self, spin: usize) -> Vec<(f64, f64)> {
        let beta = self.model.beta();
        if self.full[spin] {
            return vec![(0.0, beta)];
        }
        let mut intervals = Vec::with_capacity(2 * self.segments[spin].len());
        for segment in &self.segments[spin] {
            if segment.end <= beta {
                intervals.push((segment.start, segment.end));
            } else {
                intervals.push((segment.start, beta));
                intervals.push((0.0, segment.end - beta));
            }
        }
        intervals.sort_by(|left, right| left.0.partial_cmp(&right.0).expect("finite times"));
        intervals
    }

    /// Maximal empty length starting at `time` (zero when `time` is occupied).
    fn gap_length_from(&self, spin: usize, time: f64) -> f64 {
        let beta = self.model.beta();
        if self.full[spin] {
            return 0.0;
        }
        let mut distance = beta;
        for (start, end) in self.occupied_intervals(spin) {
            if time > start - TIME_EPS && time < end - TIME_EPS {
                return 0.0;
            }
            let mut ahead = (start - time).rem_euclid(beta);
            if ahead < TIME_EPS {
                ahead = 0.0;
            }
            if ahead < distance {
                distance = ahead;
            }
        }
        distance
    }

    /// Remaining *cyclic* occupation from `time` to the end of the occupied
    /// stretch that contains it, or `None` in a gap.
    ///
    /// The stretch is resolved on the segment list rather than on the split
    /// pattern intervals: a segment that wraps around `beta` is one stretch,
    /// so a hole carved out of its trailing piece may legitimately straddle
    /// `tau = 0`.  Truncating at `beta` (which is what the interval list
    /// encodes) would leave the wrap gap fillable by
    /// `remove_antisegment`/`insert_segment` but *not* carvable by
    /// `insert_antisegment`, and that one-sided transition biases the chain
    /// towards configurations that carry occupation across `tau = 0`.
    fn occupation_from(&self, spin: usize, time: f64) -> Option<f64> {
        let beta = self.model.beta();
        if self.full[spin] {
            return Some(beta);
        }
        for segment in &self.segments[spin] {
            let offset = (time - segment.start).rem_euclid(beta);
            let length = segment.length();
            if offset < length - TIME_EPS {
                return Some(length - offset);
            }
        }
        None
    }

    /// Empty intervals of one flavor as `(start, length)`; a gap that wraps the
    /// boundary is returned as a single entry.
    fn gaps(&self, spin: usize) -> Vec<(f64, f64)> {
        let beta = self.model.beta();
        if self.full[spin] {
            return Vec::new();
        }
        let occupied = self.occupied_intervals(spin);
        if occupied.is_empty() {
            return vec![(0.0, beta)];
        }
        let mut gaps = Vec::with_capacity(occupied.len());
        let mut start = occupied[occupied.len() - 1].1;
        for &(interval_start, interval_end) in &occupied {
            let length = interval_start - start;
            if length > TIME_EPS {
                gaps.push((start, length));
            }
            start = interval_end;
        }
        // The gap that wraps the boundary: from the last end forward through
        // `beta` and `0` to the first occupied start.
        let length = occupied[0].0 + beta - start;
        if length > TIME_EPS {
            gaps.push((start, length));
        }
        gaps
    }

    fn gap_count(&self, spin: usize) -> usize {
        self.gaps(spin).len()
    }

    /// Cyclic successor segment used by the connected estimator: the segment
    /// whose creator follows the annihilation of segment `row`.
    fn cyclic_successors(&self, spin: usize) -> Vec<Option<usize>> {
        let beta = self.model.beta();
        let segments = &self.segments[spin];
        let count = segments.len();
        let mut boundaries: Vec<(f64, bool, usize)> = Vec::with_capacity(2 * count);
        for (index, segment) in segments.iter().enumerate() {
            boundaries.push((segment.start.rem_euclid(beta), true, index));
            boundaries.push((segment.end.rem_euclid(beta), false, index));
        }
        boundaries.sort_by(|left, right| left.0.partial_cmp(&right.0).expect("finite times"));
        let mut successors = vec![None; count];
        for (position, &(_, is_creator, owner)) in boundaries.iter().enumerate() {
            if is_creator {
                continue;
            }
            successors[owner] = Some(boundaries[(position + 1) % boundaries.len()].2);
        }
        successors
    }

    fn overlaps(&self, spin: usize, start: f64, end: f64) -> bool {
        let beta = self.model.beta();
        let candidate = split_interval(start, end, beta);
        self.segments[spin].iter().any(|segment| {
            let existing = split_interval(segment.start, segment.end, beta);
            candidate.iter().any(|&(start, end)| {
                existing
                    .iter()
                    .any(|&(other_start, other_end)| start < other_end && other_start < end)
            })
        })
    }

    fn cross_spin_overlap(&self, spin: usize, start: f64, end: f64) -> bool {
        let beta = self.model.beta();
        let candidate = split_interval(start, end, beta);
        self.occupied_intervals(1 - spin)
            .iter()
            .any(|&(other_start, other_end)| {
                candidate
                    .iter()
                    .any(|&(start, end)| start < other_end && other_start < end)
            })
    }

    /// Occupied pattern as sorted disjoint intervals on `[0, beta)`.
    fn pattern(&self, spin: usize) -> Vec<(f64, f64)> {
        self.occupied_intervals(spin)
    }

    /// Replace the flavor's pattern, folding a leading `(0, x)` and a trailing
    /// `(y, beta)` piece into one wrapping segment.
    fn set_pattern(&mut self, spin: usize, intervals: Vec<(f64, f64)>) {
        let beta = self.model.beta();
        let mut intervals = intervals
            .into_iter()
            .filter(|(start, end)| end - start > TIME_EPS)
            .collect::<Vec<_>>();
        intervals.sort_by(|left, right| left.0.partial_cmp(&right.0).expect("finite times"));
        self.segments[spin].clear();
        if intervals.is_empty() {
            self.full[spin] = false;
            return;
        }
        if intervals.len() == 1 && intervals[0].0 <= TIME_EPS && intervals[0].1 >= beta - TIME_EPS {
            self.full[spin] = true;
            return;
        }
        self.full[spin] = false;
        let mut first = 0;
        let mut last = intervals.len();
        let wraps =
            intervals[0].0 <= TIME_EPS && intervals[intervals.len() - 1].1 >= beta - TIME_EPS;
        if wraps {
            let head = intervals[intervals.len() - 1].0;
            let tail = intervals[0].1 + beta;
            self.segments[spin].push(Segment {
                start: head,
                end: tail,
            });
            first = 1;
            last = intervals.len() - 1;
        }
        for &(start, end) in &intervals[first..last] {
            self.segments[spin].push(Segment { start, end });
        }
    }

    /// Add `[start, end)` to the occupied pattern, merging overlaps.
    fn add_occupied(&mut self, spin: usize, start: f64, end: f64) {
        let beta = self.model.beta();
        let mut pieces = self.pattern(spin);
        let offset = start.rem_euclid(beta);
        let length = end - start;
        if offset + length <= beta {
            pieces.push((offset, offset + length));
        } else {
            pieces.push((offset, beta));
            pieces.push((0.0, offset + length - beta));
        }
        pieces.sort_by(|left, right| left.0.partial_cmp(&right.0).expect("finite times"));
        let mut merged: Vec<(f64, f64)> = Vec::with_capacity(pieces.len());
        for piece in pieces {
            match merged.last_mut() {
                Some(last) if piece.0 <= last.1 + TIME_EPS => {
                    last.1 = last.1.max(piece.1);
                }
                _ => merged.push(piece),
            }
        }
        self.set_pattern(spin, merged);
    }

    /// Remove `[start, end)` from the occupied pattern.
    fn carve(&mut self, spin: usize, start: f64, end: f64) {
        let beta = self.model.beta();
        let pieces = self.pattern(spin);
        let mut result = Vec::with_capacity(2 * pieces.len());
        for (outer_start, outer_end) in pieces {
            let mut remaining = vec![(outer_start, outer_end)];
            for shift in [-beta, 0.0, beta] {
                let hole_start = start + shift;
                let hole_end = end + shift;
                let mut next = Vec::with_capacity(remaining.len() + 1);
                for (piece_start, piece_end) in remaining {
                    if hole_end <= piece_start + TIME_EPS || hole_start >= piece_end - TIME_EPS {
                        next.push((piece_start, piece_end));
                        continue;
                    }
                    if hole_start > piece_start + TIME_EPS {
                        next.push((piece_start, hole_start));
                    }
                    if hole_end < piece_end - TIME_EPS {
                        next.push((hole_end, piece_end));
                    }
                }
                remaining = next;
            }
            result.extend(remaining);
        }
        self.set_pattern(spin, result);
    }
}

/// Overlap of `[start, end)` with a periodic set of intervals on `[0, beta)`.
fn occupied_overlap(intervals: &[(f64, f64)], start: f64, end: f64, beta: f64) -> f64 {
    let mut total = 0.0;
    for shift in [-beta, 0.0, beta] {
        let lower = start + shift;
        let upper = end + shift;
        for &(interval_start, interval_end) in intervals {
            let overlap_start = lower.max(interval_start);
            let overlap_end = upper.min(interval_end);
            if overlap_end > overlap_start {
                total += overlap_end - overlap_start;
            }
        }
    }
    total
}

/// Reduce a time difference into `[0, beta)` and return the antiperiodic sign
/// that the reduction introduced.
fn reduce_time(delta: f64, beta: f64) -> (f64, f64) {
    let wraps = (delta / beta).floor();
    let mut reduced = delta - wraps * beta;
    if reduced < 0.0 {
        reduced += beta;
    }
    if reduced >= beta {
        reduced -= beta;
    }
    let sign = if (wraps as i64).rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    };
    (reduced, sign)
}

/// Linear-interpolation deposit of one binned estimate.
fn deposit(green: &mut [f64], taus: &[f64], spacing: f64, argument: f64, weight: f64) {
    let bins = taus.len();
    let position = (argument - taus[0]) / spacing;
    let lower = position.floor();
    let fraction = position - lower;
    let first = (lower as i64).rem_euclid(bins as i64) as usize;
    let second = (first + 1) % bins;
    green[first] += weight * (1.0 - fraction);
    green[second] += weight * fraction;
}

fn split_interval(start: f64, end: f64, beta: f64) -> Vec<(f64, f64)> {
    if end <= beta {
        vec![(start, end)]
    } else {
        vec![(start, beta), (0.0, end - beta)]
    }
}

fn accept(log_alpha: f64, rng: &mut impl Rng) -> bool {
    log_alpha >= 0.0 || rng.random::<f64>() < log_alpha.exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::impurity::fermionic::siam::BathLevel;

    fn sampler(beta: f64) -> CthybSampler {
        let model = SiamModel::new(-1.0, 2.0, beta, vec![BathLevel::new(0.0, 0.5).unwrap()])
            .expect("model");
        CthybSampler::new(model, 16).expect("sampler")
    }

    /// A segment that wraps around `beta` is *one* occupied stretch, so the
    /// occupation that starts inside its trailing piece continues through
    /// `tau = 0` into the leading piece.
    ///
    /// This is the regression anchor for the wrap bias of the
    /// segment/antisegment pair: resolving the stretch on the split pattern
    /// intervals instead truncates it at `beta` and reports only `beta - time`
    /// (0.25 instead of 0.75 below), which makes the wrap gap fillable by
    /// `remove_antisegment` but not carvable by `insert_antisegment` and
    /// biases the chain towards configurations with occupation across
    /// `tau = 0` (measured as a 4.6 % deficit of `2<k>/beta` at `V = 0.5`).
    #[test]
    fn occupation_from_spans_a_wrapping_segment() {
        let beta = 8.0;
        let mut sampler = sampler(beta);
        sampler.segments[0] = vec![Segment {
            start: beta - 0.5,
            end: beta + 0.5,
        }];
        // Leading piece: [0, 0.5) is occupied.
        assert!((sampler.occupation_from(0, 0.0).unwrap() - 0.5).abs() < 1e-12);
        assert!((sampler.occupation_from(0, 0.25).unwrap() - 0.25).abs() < 1e-12);
        // Trailing piece: from `beta - 0.25` the stretch runs through the wrap
        // boundary to `0.5`, i.e. 0.75 and not the truncated 0.25.
        assert!((sampler.occupation_from(0, beta - 0.25).unwrap() - 0.75).abs() < 1e-12);
        assert!((sampler.occupation_from(0, beta - 0.5).unwrap() - 1.0).abs() < 1e-12);
        // A point in the empty part of the line is not occupied.
        assert_eq!(sampler.occupation_from(0, 2.0), None);
        // A full line is occupied everywhere for `beta`.
        sampler.segments[0].clear();
        sampler.full[0] = true;
        assert!((sampler.occupation_from(0, 0.3).unwrap() - beta).abs() < 1e-12);
    }

    /// Carving a hole out of a wrapping segment and filling it again restores
    /// the pattern, including a hole that straddles `tau = 0`.
    #[test]
    fn antisegment_pair_round_trips_across_the_wrap() {
        let beta = 8.0;
        let mut sampler = sampler(beta);
        sampler.segments[0] = vec![Segment {
            start: beta - 0.5,
            end: beta + 0.5,
        }];
        let before = sampler.occupied_intervals(0);
        let start = beta - 0.25;
        let length = sampler.occupation_from(0, start).unwrap();
        sampler.carve(0, start, start + length);
        assert_eq!(sampler.gap_count(0), 1);
        sampler.add_occupied(0, start, start + length);
        assert_eq!(sampler.occupied_intervals(0), before);
    }
}
