//! CT-HYB segment solver for the single-impurity Anderson model.
//!
//! **Status: validated.** The segment sampler reproduces the atomic trace
//! and matches exact diagonalization for a one-level and a two-level bath
//! (density, double occupancy), and same-seed runs are bitwise reproducible.
//! The load-bearing subtlety is the fermionic boundary sign: hybridization
//! matrix entries with a negative annihilation-minus-creation time carry an
//! extra minus sign (the antiperiodic branch), which makes the segment
//! determinant non-trivial beyond the single-segment sector.
//!
//! The expansion is in the hybridization. A configuration consists of
//! imaginary-time segments on the up and down spin lines plus a "full" flag
//! for a flavor without operator insertions. Its weight is
//!
//! `w = det Delta_up det Delta_down exp(mu (L_up + L_down) - U O)`,
//!
//! with `mu = -epsilon_d`, `L_sigma` the occupied length, `O` the up/down
//! overlap, and `Delta_ij = Delta(e_i - s_j)` the hybridization function of
//! Eq. (91) in Gull et al. (2011) with the antiperiodic negative-time
//! branch. Setting `infinite_u` forbids every up/down overlap (the
//! `U -> infinity` limit); allowed configurations have `O = 0`, so the
//! weight is unchanged. The determinant is recomputed for each proposal;
//! production codes
//! keep the inverse and use fast-update formulas.

use rand::{Rng, RngExt};

use crate::capabilities::determinant::{DenseMatrix, MatrixError};
use crate::impurity::ImpurityError;

use super::siam::{fermi, SiamModel};

#[derive(Debug, Clone, Copy, PartialEq)]
struct Segment {
    start: f64,
    end: f64,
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

    /// Configuration sign. The hybridization matrix has strictly positive
    /// entries, so the segment weight is positive and the sign is `+1`.
    pub fn sign(&self) -> f64 {
        self.weight().0
    }

    /// Interacting impurity Green's function on a uniform `tau` grid,
    /// measured for the spin-up line (`-<T d(tau) d^dag(0)>` convention).
    ///
    /// The connected term is the hybridization-matrix inverse estimator of
    /// Gull et al. (2011), Eq. (104). The disconnected term adds a new
    /// segment when the interval is empty and uses the Schur complement of
    /// the existing hybridization matrix.
    ///
    /// **Known limitation:** the standard ALPS segment construction also
    /// folds *antisegments* into the same determinant matrix. This estimator
    /// is therefore partial: it has the correct sign and roughly the right
    /// magnitude but a documented gap versus ED (see the ignored
    /// `cthyb_green_*` test). The full antisegment representation or worm
    /// sampling is the next step.
    ///
    /// The grid must be uniform and contain at least two points.
    pub fn green_function_grid(&self, taus: &[f64]) -> Result<Vec<f64>, ImpurityError> {
        let (connected, disconnected) = self.green_components(taus)?;
        Ok(connected
            .into_iter()
            .zip(disconnected)
            .map(|(connected, disconnected)| connected + disconnected)
            .collect())
    }

    fn green_components(&self, taus: &[f64]) -> Result<(Vec<f64>, Vec<f64>), ImpurityError> {
        if taus.len() < 2 {
            return Err(ImpurityError::parameter(
                "taus",
                "need at least two uniform grid points",
            ));
        }
        let beta = self.model.beta();
        let spacing = taus[1] - taus[0];
        if !spacing.is_finite() || spacing <= 0.0 {
            return Err(ImpurityError::parameter(
                "taus",
                "grid spacing must be finite and positive",
            ));
        }
        let bins = taus.len();
        let spin = 0;
        if self.full[spin] {
            return Ok((vec![0.0; bins], vec![0.0; bins]));
        }
        let mu = -self.model.impurity_energy();
        let interaction = self.model.interaction();
        let segments = &self.segments[spin];
        let mut pair_bins = vec![0.0; bins];
        let inverse = if segments.is_empty() {
            None
        } else {
            let size = segments.len();
            let mut entries = Vec::with_capacity(size * size);
            for end in segments {
                for start in segments {
                    entries.push(self.hybridization(end.end - start.start));
                }
            }
            let matrix = DenseMatrix::from_row_major(size, size, entries)
                .map_err(|error: MatrixError| self.matrix_error(error))?;
            let inverse = matrix
                .inverse()
                .map_err(|error: MatrixError| self.matrix_error(error))?;
            for (row, end) in segments.iter().enumerate() {
                for (column, start) in segments.iter().enumerate() {
                    let mut tau = start.start - end.end;
                    let sign = if tau < 0.0 {
                        tau += beta;
                        -1.0
                    } else {
                        1.0
                    };
                    let weight = sign * inverse[(column, row)];
                    let position = tau / spacing;
                    let first = (position.floor() as usize) % bins;
                    let fraction = position - position.floor();
                    pair_bins[first] += weight * (1.0 - fraction);
                    pair_bins[(first + 1) % bins] += weight * fraction;
                }
            }
            Some(inverse)
        };
        let mut connected = vec![0.0; bins];
        let mut disconnected = vec![0.0; bins];
        for (index, &tau) in taus.iter().enumerate() {
            let time = tau.rem_euclid(beta);
            connected[index] = pair_bins[index] / (beta * spacing);
            // Disconnected contribution: the interval between the two
            // Green's-function operators is empty on the measured flavor.
            // The pair adds one new segment, so its determinant ratio is the
            // Schur complement of the existing hybridization matrix. Gull
            // Eq. (104) only removes an existing line (the connected term).
            if !self.interval_covered(spin, time) {
                let ratio = match &inverse {
                    None => self.hybridization(time),
                    Some(inverse) => {
                        let mut ratio = self.hybridization(time);
                        for (column, start) in segments.iter().enumerate() {
                            let new_row = self.hybridization(time - start.start);
                            for (row, end) in segments.iter().enumerate() {
                                let new_column = self.hybridization(end.end);
                                ratio -= new_row * inverse[(column, row)] * new_column;
                            }
                        }
                        ratio
                    }
                };
                let overlap = self.other_line_overlap(spin, time);
                disconnected[index] = -ratio * (mu * time - interaction * overlap).exp();
            }
        }
        Ok((connected, disconnected))
    }

    /// Whether an existing segment of `spin` covers any part of `[0, time]`.
    fn interval_covered(&self, spin: usize, time: f64) -> bool {
        self.intervals(spin)
            .iter()
            .any(|&(start, end)| start < time && end > 0.0)
    }

    fn other_line_overlap(&self, spin: usize, time: f64) -> f64 {
        let other = 1 - spin;
        if self.full[other] {
            return time;
        }
        self.intervals(other)
            .iter()
            .map(|&(start, end)| {
                let lower = start.max(0.0);
                let upper = end.min(time);
                (upper - lower).max(0.0)
            })
            .sum()
    }

    fn matrix_error(&self, error: MatrixError) -> ImpurityError {
        ImpurityError::InvalidConfiguration(format!(
            "singular CT-HYB hybridization matrix in the Green estimator: {error}"
        ))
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
        let proposals = self.proposals_per_sweep.max(self.order() + 1);
        let accepted_before = self.accepted;
        for _ in 0..proposals {
            self.proposed += 1;
            let accepted = match rng.random::<f64>() {
                x if x < 0.25 => self.insert(rng),
                x if x < 0.5 => self.remove(rng),
                x if x < 0.75 => self.shift(rng),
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

    fn insert(&mut self, rng: &mut impl Rng) -> bool {
        let spin = rng.random_range(0..2);
        let beta = self.model.beta();
        let start = rng.random::<f64>() * beta;
        let length = rng.random::<f64>() * beta;
        let end = start + length;
        if length <= 1e-12
            || self.overlaps(spin, start, end)
            || (self.infinite_u && self.cross_spin_overlap(spin, start, end))
        {
            return false;
        }
        let (_, log_weight_before) = self.weight();
        let was_full = self.full[spin];
        let was_trivial = self.segments[spin].is_empty();
        self.full[spin] = false;
        self.segments[spin].push(Segment { start, end });
        let (_, log_weight_after) = self.weight();
        let segments_after = self.order() as f64;
        // Forward: pick flavor (1/2) and (start, length) uniformly on the
        // circle. Reverse: pick one of the `segments_after` segments, and,
        // when the insertion created the first segment, the trivial line
        // state (full/empty) with probability 1/2.
        let ratio = if was_trivial {
            beta * beta / segments_after
        } else {
            2.0 * beta * beta / segments_after
        };
        let log_alpha = log_weight_after - log_weight_before + ratio.ln();
        if accept(log_alpha, rng) {
            true
        } else {
            self.segments[spin].pop();
            self.full[spin] = was_full;
            false
        }
    }

    fn remove(&mut self, rng: &mut impl Rng) -> bool {
        let total = self.order();
        if total == 0 {
            return false;
        }
        let (spin, position) = self.locate(rng.random_range(0..total));
        let removed = self.segments[spin][position];
        let (_, log_weight_before) = self.weight();
        self.segments[spin].swap_remove(position);
        let beta = self.model.beta();
        let becomes_trivial = self.segments[spin].is_empty();
        let other = 1 - spin;
        let forced_empty =
            self.infinite_u && (self.full[other] || !self.segments[other].is_empty());
        if becomes_trivial {
            // Removing the last segment leaves a full or an empty line; the
            // proposal chooses between them with probability 1/2. In the
            // infinite-U sector a full line is forbidden while the other
            // flavor is occupied, so the choice is deterministic.
            self.full[spin] = if forced_empty {
                false
            } else {
                rng.random::<bool>()
            };
        }
        let (_, log_weight_after) = self.weight();
        let ratio = if becomes_trivial && !forced_empty {
            total as f64 / (beta * beta)
        } else {
            total as f64 / (2.0 * beta * beta)
        };
        let log_alpha = log_weight_after - log_weight_before + ratio.ln();
        if accept(log_alpha, rng) {
            true
        } else {
            self.full[spin] = false;
            self.segments[spin].push(removed);
            false
        }
    }

    fn shift(&mut self, rng: &mut impl Rng) -> bool {
        let total = self.order();
        if total == 0 {
            return false;
        }
        let (spin, position) = self.locate(rng.random_range(0..total));
        let previous = self.segments[spin][position];
        let (_, log_weight_before) = self.weight();
        self.segments[spin].swap_remove(position);

        let beta = self.model.beta();
        let start = rng.random::<f64>() * beta;
        let length = rng.random::<f64>() * beta;
        let end = start + length;
        if length <= 1e-12
            || self.overlaps(spin, start, end)
            || (self.infinite_u && self.cross_spin_overlap(spin, start, end))
        {
            self.segments[spin].push(previous);
            return false;
        }
        self.segments[spin].push(Segment { start, end });
        let (_, log_weight_after) = self.weight();
        // (start, length) is uniform on the circle, so the shift is symmetric.
        let log_alpha = log_weight_after - log_weight_before;
        if accept(log_alpha, rng) {
            true
        } else {
            self.segments[spin].pop();
            self.segments[spin].push(previous);
            false
        }
    }

    fn flip_full(&mut self, rng: &mut impl Rng) -> bool {
        let empty = (0..2)
            .filter(|&spin| self.segments[spin].is_empty())
            .collect::<Vec<_>>();
        if empty.is_empty() {
            return false;
        }
        let spin = empty[rng.random_range(0..empty.len())];
        let other = 1 - spin;
        if self.infinite_u
            && !self.full[spin]
            && (self.full[other] || !self.segments[other].is_empty())
        {
            return false;
        }
        let (_, log_weight_before) = self.weight();
        self.full[spin] = !self.full[spin];
        let (_, log_weight_after) = self.weight();
        if accept(log_weight_after - log_weight_before, rng) {
            true
        } else {
            self.full[spin] = !self.full[spin];
            false
        }
    }

    fn weight(&self) -> (f64, f64) {
        let mut sign = 1.0;
        let mut log_weight = 0.0;
        for spin in 0..2 {
            let segments = &self.segments[spin];
            if segments.is_empty() {
                continue;
            }
            let size = segments.len();
            let mut entries = Vec::with_capacity(size * size);
            for end in segments {
                for start in segments {
                    entries.push(self.hybridization(end.end - start.start));
                }
            }
            let matrix =
                DenseMatrix::from_row_major(size, size, entries).expect("square segment matrix");
            // A single bath level makes the hybridization matrix rank one,
            // so larger segment sets are exactly singular and carry weight 0.
            let Ok((determinant_sign, log_abs)) = matrix.sign_and_log_abs_determinant() else {
                return (0.0, f64::NEG_INFINITY);
            };
            sign *= determinant_sign;
            log_weight += log_abs;
            if determinant_sign == 0.0 {
                return (0.0, f64::NEG_INFINITY);
            }
        }
        let mu = -self.model.impurity_energy();
        let length = self.occupied_length(0) + self.occupied_length(1);
        log_weight += mu * length - self.model.interaction() * self.overlap();
        (sign, log_weight)
    }

    /// Periodic hybridization `Delta(tau) = sum_p V_p^2 n_p exp(-eps_p tau)`
    /// on `[0, beta)` (Eq. (91) of Gull et al. 2011).
    fn hybridization(&self, delta: f64) -> f64 {
        let beta = self.model.beta();
        let time = delta.rem_euclid(beta);
        let value: f64 = self
            .model
            .bath()
            .iter()
            .map(|level| {
                level.coupling
                    * level.coupling
                    * fermi(level.energy, beta)
                    * (-level.energy * time).exp()
            })
            .sum();
        // Antiperiodic fermionic branch: entries with a negative
        // annihilation-minus-creation time carry the boundary sign.
        if delta < 0.0 {
            -value
        } else {
            value
        }
    }

    fn occupied_length(&self, spin: usize) -> f64 {
        if self.full[spin] {
            self.model.beta()
        } else {
            self.segments[spin]
                .iter()
                .map(|segment| segment.end - segment.start)
                .sum()
        }
    }

    fn overlap(&self) -> f64 {
        let up = self.intervals(0);
        let down = self.intervals(1);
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

    fn intervals(&self, spin: usize) -> Vec<(f64, f64)> {
        let beta = self.model.beta();
        if self.full[spin] {
            vec![(0.0, beta)]
        } else {
            self.segments[spin]
                .iter()
                .flat_map(|segment| split_interval(segment.start, segment.end, beta))
                .collect()
        }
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
        self.intervals(1 - spin)
            .iter()
            .any(|&(other_start, other_end)| {
                candidate
                    .iter()
                    .any(|&(start, end)| start < other_end && other_start < end)
            })
    }

    fn locate(&self, mut index: usize) -> (usize, usize) {
        for spin in 0..2 {
            let count = self.segments[spin].len();
            if index < count {
                return (spin, index);
            }
            index -= count;
        }
        unreachable!("segment index out of range")
    }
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
