//! Unified determinant stabilization and sign bookkeeping (F2-W6).
//!
//! # Why this module exists
//!
//! All three fermionic impurity solvers reach the configuration weight through
//! a determinant, but each of them grew its own ad-hoc treatment of the two
//! numerical questions that come with it:
//!
//! - **How stale is the cached inverse?** [`ctint`](super::ctint) and
//!   [`ctaux`](super::ctaux) keep `D^-1` and `ln|det D|` alive across accepted
//!   local updates, so roundoff accumulates in the cached inverse. Today each
//!   of them re-factorizes on a hand-picked fixed schedule and *silently*
//!   switches to the reference path when a factorization fails; nothing
//!   measures the drift that the schedule is supposed to bound.
//! - **Is the sign trustworthy?** [`cthyb`](super::cthyb) and
//!   [`multiorbital`](super::multiorbital) build a hybridization matrix from
//!   scratch for every proposal and read `sign(det)` off a pivoted LU. A
//!   configuration whose determinant is numerically zero still gets a definite
//!   `+1`/`-1` out of the factorization, and there is no metric that says how
//!   far from that boundary the configuration sits.
//!
//! The estimators are also never placed on a quantitative footing: an average
//! sign of `0.03` and an average sign of `0.9` are both "reported" rather than
//! *tested*, so a sign-limited run cannot be distinguished from a broken one by
//! anything but eyeballing the error bars.
//!
//! This module supplies the three pieces:
//!
//! 1. [`StabilizedInverse`] -- one stabilization path with a *contract*: a
//!    policy of (interval, drift tolerance), a measured drift
//!    `||D^-1 D - I||_max` at every refresh, an optional adaptive schedule that
//!    keeps the measured drift under the tolerance, and renormalized
//!    determinant accounting `ln|det D| = mantissa + e ln 2` so the reported
//!    magnitude neither overflows nor underflows.
//! 2. [`determinant_estimate`] -- a scale-safe LU that returns the same
//!    `(sign, ln|det|)` **bit for bit** as
//!    [`DenseMatrix::sign_and_log_abs_determinant`] plus the pivot ratio
//!    `min|u_ii| / max|u_ii|`, the numerical resolution of the sign. That is
//!    the shared sign bookkeeping for the solvers that factorize from scratch.
//! 3. [`SignLedger`] / [`SignReport`] -- the statistical side: average sign,
//!    its standard error, the effective sample count `N <s>^2`, and the error
//!    amplification `1/|<s>|`, together with [`atomic_limit_average_sign`], the
//!    exact half-filled atomic-limit reference that turns "the sign problem is
//!    bad here" into an assertion.
//!
//! # The drift contract
//!
//! Write `A` for the cached inverse, `D` for the exact determinant matrix. After
//! `m` accepted bordered updates the cache holds `A + E` with
//! `||E|| ~ m eps ||A||`: the error grows like a random walk in the matrix
//! entries, so the drift, not the number of updates, is the quantity worth
//! bounding. [`StabilizedInverse::drift`] measures
//! `||I - A D||_max` (an `O(k^3)` probe, paid once per refresh) and
//! [`StabilizedInverse`] reports the worst value it ever saw. With the adaptive
//! policy the interval is halved whenever the measured drift exceeds the
//! tolerance and doubled whenever it is eight times below it, so the schedule
//! converges to the largest interval that still honours the tolerance. The
//! fixed-interval constructor keeps the historical behaviour for callers that
//! want a reproducible factorization count.
//!
//! # Bit-for-bit equality with the unstabilized path
//!
//! Stabilization only ever *replaces* the cached inverse with a fresh
//! factorization of the very same matrix; it never changes a ratio
//! algebraically. Both paths draw the same random numbers in the same order and
//! compare the same `sigma^2`-type expressions, so with the same seed they make
//! the same decisions and produce the same vertex list -- which the tests pin by
//! hashing the whole trajectory for schedules from one update to "never" and
//! for the `Recompute` reference path.
//!
//! # Where the sign problem stops being quantitative
//!
//! The half-filled single-orbital atomic limit is exactly solvable, and it is
//! the worst case for the CT-INT sign. With `H = -U n/2 + U n_up n_down` the
//! Fock space is `{|0>, |up>, |dn>, |up dn>}` with energies
//! `{0, -U/2, -U/2, 0}`, so
//!
//! ```text
//! Z(U)  = 2 + 2 e^{beta U / 2},
//! Z(-U) = 1 + 2 e^{beta U / 2} + e^{2 beta U},
//! <sign> = Z(U)/Z(-U) = 2 / (1 + e^{beta U / 2}) -> 2 e^{-beta U / 2}.
//! ```
//!
//! The absolute-weight ensemble of CT-INT is precisely `Z(-U)` (the vertex
//! weight `U^n |det|^2 / n!` is non-negative and is the `U -> -U` expansion), so
//! `2 / (1 + e^{beta U/2})` is the exact average sign of the sampler and not a
//! model. It decays exponentially in `beta U` with rate `1/2`, which is the
//! quantitative boundary this work package reports: the estimator remains
//! unbiased for every `beta U`, but its variance grows like `e^{beta U}` and its
//! effective sample count decays like `e^{-beta U}`, so a fixed budget resolves
//! a target accuracy `theta` only while
//! `N >~ (sigma_O e^{beta U/2} / theta)^2`.

use crate::capabilities::determinant::{DenseMatrix, InverseMatrix, MatrixError};

/// Pivot tolerance, kept equal to the one in
/// [`capabilities::determinant`](crate::capabilities::determinant) so that
/// [`determinant_estimate`] accepts and rejects exactly the same matrices.
const PIVOT_TOLERANCE: f64 = 1e-14;

/// `ln 2`, for moving powers of two in and out of `ln|det|`.
const LN_2: f64 = std::f64::consts::LN_2;

/// `|ln|det||` above which [`StabilizedInverse`] moves a power of two out of
/// the mantissa.
///
/// `e^{+-512}` is about `10^{+-222}`, comfortably inside the double range, so
/// the mantissa can be exponentiated without a guard.
const SCALE_BOUND: f64 = 512.0;

/// Default fixed interval: accepted determinant updates between refreshes.
pub const DEFAULT_INTERVAL: u64 = 128;

/// Default drift tolerance for the adaptive schedule.
///
/// The drift after one update is a few `1e-16`; after `128` updates it is
/// around `1e-13` for the half-filled SIAM, so `1e-9` leaves three orders of
/// margin while still forcing a refresh long before the cache can matter.
pub const DEFAULT_DRIFT_TOLERANCE: f64 = 1e-9;

/// Largest interval the adaptive schedule is allowed to grow to.
pub const MAX_ADAPTIVE_INTERVAL: u64 = 4096;

// ---------------------------------------------------------------------------
// Sign resolution of a from-scratch factorization
// ---------------------------------------------------------------------------

/// Sign, `ln|det|` and sign-resolution metric of one determinant.
///
/// The fields mirror what a solver needs for its sign bookkeeping: the sign
/// multiplies into the configuration sign, `log_abs_det` accumulates into the
/// log weight, and `pivot_ratio` says how much room there is between the
/// smallest and largest pivot -- i.e. how far the numerical sign is from being
/// decided by roundoff rather than by the matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeterminantEstimate {
    sign: f64,
    log_abs_det: f64,
    log_abs_det_compensated: f64,
    pivot_ratio: f64,
    order: usize,
}

impl DeterminantEstimate {
    /// Sign of the determinant, `+1.0` or `-1.0`.
    pub fn sign(&self) -> f64 {
        self.sign
    }

    /// `ln|det|`, bit-identical to
    /// [`DenseMatrix::sign_and_log_abs_determinant`].
    pub fn log_abs_det(&self) -> f64 {
        self.log_abs_det
    }

    /// `ln|det|` with a Neumaier compensation term folded in.
    ///
    /// The running sum is exactly [`Self::log_abs_det`]; the compensation only
    /// matters when the number of factors is large, where it recovers the
    /// digits the plain sum loses.
    pub fn log_abs_det_compensated(&self) -> f64 {
        self.log_abs_det_compensated
    }

    /// `min|u_ii| / max|u_ii|` over the pivots of the partial-pivot LU.
    ///
    /// One for a matrix whose pivots are all equal in magnitude, and zero in
    /// the limit where the smallest pivot is lost in roundoff. A configuration
    /// with a very small ratio has a numerically meaningless determinant sign.
    pub fn pivot_ratio(&self) -> f64 {
        self.pivot_ratio
    }

    /// Matrix order.
    pub fn order(&self) -> usize {
        self.order
    }

    /// Whether the sign is resolved to at least `tolerance` relative pivot
    /// magnitude.
    pub fn is_sign_resolved(&self, tolerance: f64) -> bool {
        self.pivot_ratio.is_finite() && self.pivot_ratio > tolerance
    }

    /// `sign * e^{log|det|}`, or `0.0` when the magnitude is out of range.
    pub fn determinant(&self) -> f64 {
        let magnitude = self.log_abs_det.exp();
        if magnitude.is_finite() {
            self.sign * magnitude
        } else {
            0.0
        }
    }
}

/// Sign, `ln|det|` and pivot ratio of `matrix` by partial-pivot LU.
///
/// The factorization is the same one
/// [`DenseMatrix::sign_and_log_abs_determinant`] performs (same pivot search,
/// same tolerance, same accumulation order), so the returned sign and
/// `log_abs_det` are **bit-identical** to that method; the extra information is
/// [`DeterminantEstimate::pivot_ratio`] and the compensated sum. Returning
/// `MatrixError::Singular` therefore happens for exactly the same matrices as
/// the shared routine.
pub fn determinant_estimate(matrix: &DenseMatrix) -> Result<DeterminantEstimate, MatrixError> {
    let order = matrix.rows();
    if order != matrix.columns() {
        return Err(MatrixError::NonSquare {
            rows: order,
            columns: matrix.columns(),
        });
    }
    if order == 0 {
        return Ok(DeterminantEstimate {
            sign: 1.0,
            log_abs_det: 0.0,
            log_abs_det_compensated: 0.0,
            pivot_ratio: 1.0,
            order: 0,
        });
    }
    let size = order;
    let mut factors = matrix.data().to_vec();
    let mut sign = 1.0;
    for column in 0..size {
        let mut pivot = column;
        let mut pivot_magnitude = factors[column * size + column].abs();
        for row in (column + 1)..size {
            let magnitude = factors[row * size + column].abs();
            if magnitude > pivot_magnitude {
                pivot_magnitude = magnitude;
                pivot = row;
            }
        }
        if pivot_magnitude < PIVOT_TOLERANCE {
            return Err(MatrixError::Singular);
        }
        if pivot != column {
            for entry in 0..size {
                factors.swap(column * size + entry, pivot * size + entry);
            }
            sign = -sign;
        }
        let diagonal = factors[column * size + column];
        for row in (column + 1)..size {
            let factor = factors[row * size + column] / diagonal;
            factors[row * size + column] = factor;
            for entry in (column + 1)..size {
                factors[row * size + entry] -= factor * factors[column * size + entry];
            }
        }
    }
    let mut log_abs_det = 0.0;
    let mut compensation = 0.0;
    let mut smallest = f64::INFINITY;
    let mut largest = 0.0_f64;
    for index in 0..size {
        let pivot = factors[index * size + index];
        if pivot == 0.0 {
            return Err(MatrixError::Singular);
        }
        sign *= pivot.signum();
        let term = pivot.abs().ln();
        // Neumaier: the running sum is the plain sum, the compensating term
        // carries the low-order bits the plain sum drops.
        let updated = log_abs_det + term;
        compensation += if log_abs_det.abs() >= term.abs() {
            (log_abs_det - updated) + term
        } else {
            (term - updated) + log_abs_det
        };
        log_abs_det = updated;
        let magnitude = pivot.abs();
        smallest = smallest.min(magnitude);
        largest = largest.max(magnitude);
    }
    let pivot_ratio = if largest > 0.0 {
        smallest / largest
    } else {
        0.0
    };
    Ok(DeterminantEstimate {
        sign,
        log_abs_det,
        log_abs_det_compensated: log_abs_det + compensation,
        pivot_ratio,
        order,
    })
}

// ---------------------------------------------------------------------------
// Stabilized inverse
// ---------------------------------------------------------------------------

/// Stabilization policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StabPolicy {
    /// Accepted updates between refreshes when `adaptive` is false.
    pub interval: u64,
    /// Refreshes are triggered earlier when the measured drift exceeds this.
    /// Only consulted when `adaptive` is true.
    pub drift_tolerance: f64,
    /// Whether the interval adapts to the measured drift.
    pub adaptive: bool,
}

impl Default for StabPolicy {
    /// Historical schedule: a fixed interval of [`DEFAULT_INTERVAL`] accepted
    /// updates, which is what the solvers used before the schedule became a
    /// policy. The adaptive schedule is opt-in through [`StabPolicy::adaptive`]
    /// because it changes the factorization counts, and callers that compare
    /// counters across solver implementations need one shared schedule.
    fn default() -> Self {
        Self::fixed(DEFAULT_INTERVAL)
    }
}

impl StabPolicy {
    /// Fixed schedule, no drift feedback.
    pub const fn fixed(interval: u64) -> Self {
        Self {
            interval,
            drift_tolerance: 0.0,
            adaptive: false,
        }
    }

    /// Adaptive schedule that keeps the measured drift under `tolerance`.
    pub const fn adaptive(tolerance: f64) -> Self {
        Self {
            interval: DEFAULT_INTERVAL,
            drift_tolerance: tolerance,
            adaptive: true,
        }
    }
}

/// What a refresh did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StabReport {
    /// Measured `||I - A D||_max` of the *stale* cache, `NaN` when the refresh
    /// was the first one and there was no cache to compare.
    pub drift: f64,
    /// Interval that will be used for the next window.
    pub interval: u64,
    /// Whether the refresh replaced the cache.
    pub rebuilt: bool,
    /// Whether the matrix was singular (the caller must fall back).
    pub singular: bool,
}

/// Counters for the stabilized path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StabCounters {
    /// Full re-factorizations from the configuration.
    pub refreshes: u64,
    /// Refreshes whose measured drift exceeded the tolerance (the schedule was
    /// too loose and has been tightened).
    pub drift_violations: u64,
    /// Refreshes that hit a singular matrix.
    pub singular_refreshes: u64,
    /// Times a power of two was moved out of the `ln|det|` mantissa.
    pub rescales: u64,
}

/// A cached inverse with a measured, policy-driven stabilization schedule.
///
/// The wrapper owns the [`InverseMatrix`] so that every mutation goes through
/// one place: the caller forwards the four bordered/rank-one updates here and
/// asks [`Self::refresh_due`] before building the matrix for
/// [`Self::refresh`].
#[derive(Debug, Clone)]
pub struct StabilizedInverse {
    inverse: InverseMatrix,
    policy: StabPolicy,
    counters: StabCounters,
    updates: u64,
    since_refresh: u64,
    exponent: i32,
    mantissa: f64,
    worst_drift: f64,
    last_drift: f64,
}

#[cfg(feature = "hdf5")]
mod checkpoint {
    use super::*;
    use crate::capabilities::snapshot::fields;
    use crate::capabilities::snapshot::State;
    fields!(
        StabCounters,
        refreshes,
        drift_violations,
        singular_refreshes,
        rescales
    );
    // CT-INT's default fixed policy is reconstructed by its constructor.
    impl State for StabilizedInverse {
        fn put(&self, out: &mut Vec<u8>) {
            self.inverse.put(out);
            self.counters.put(out);
            self.updates.put(out);
            self.since_refresh.put(out);
            self.exponent.put(out);
            self.mantissa.put(out);
            self.worst_drift.put(out);
            self.last_drift.to_bits().put(out);
        }
        fn read_state(&mut self, input: &mut &[u8]) -> Option<()> {
            self.inverse.read_state(input)?;
            self.counters.read_state(input)?;
            self.updates.read_state(input)?;
            self.since_refresh.read_state(input)?;
            self.exponent.read_state(input)?;
            self.mantissa.read_state(input)?;
            self.worst_drift.read_state(input)?;
            let mut bits = 0u64;
            bits.read_state(input)?;
            self.last_drift = f64::from_bits(bits);
            (self.since_refresh <= self.updates
                && self.worst_drift >= 0.0
                && (bits == f64::NAN.to_bits()
                    || (0.0..=self.worst_drift).contains(&self.last_drift)))
            .then_some(())
        }
    }
}

impl Default for StabilizedInverse {
    fn default() -> Self {
        Self::empty()
    }
}

impl StabilizedInverse {
    /// Empty (zero-order) cache with the default adaptive policy.
    pub fn empty() -> Self {
        Self::with_policy(StabPolicy::default())
    }

    /// Empty cache with an explicit policy.
    pub fn with_policy(policy: StabPolicy) -> Self {
        Self {
            inverse: InverseMatrix::empty(),
            policy,
            counters: StabCounters::default(),
            updates: 0,
            since_refresh: 0,
            exponent: 0,
            mantissa: 0.0,
            worst_drift: 0.0,
            last_drift: f64::NAN,
        }
    }

    /// Build the cache from a matrix and the given policy.
    pub fn from_matrix(matrix: &DenseMatrix, policy: StabPolicy) -> Result<Self, MatrixError> {
        let mut stabilized = Self::with_policy(policy);
        let report = stabilized.refresh(matrix);
        if report.singular {
            return Err(MatrixError::Singular);
        }
        Ok(stabilized)
    }

    /// Policy in force.
    pub fn policy(&self) -> StabPolicy {
        self.policy
    }

    /// Counters.
    pub fn counters(&self) -> StabCounters {
        self.counters
    }

    /// Accepted updates applied since construction.
    pub fn updates(&self) -> u64 {
        self.updates
    }

    /// Accepted updates since the last refresh.
    pub fn updates_since_refresh(&self) -> u64 {
        self.since_refresh
    }

    /// Worst drift measured at any refresh.
    pub fn worst_drift(&self) -> f64 {
        self.worst_drift
    }

    /// Drift measured at the most recent refresh (`NaN` before the first one).
    pub fn last_drift(&self) -> f64 {
        self.last_drift
    }

    /// Cached inverse.
    pub fn inverse(&self) -> &InverseMatrix {
        &self.inverse
    }

    /// Cached inverse, for the update calls.
    pub fn inverse_mut(&mut self) -> &mut InverseMatrix {
        &mut self.inverse
    }

    /// Matrix order of the cache.
    pub fn size(&self) -> usize {
        self.inverse.size()
    }

    /// Configuration sign carried by the determinant.
    pub fn sign(&self) -> f64 {
        self.inverse.sign()
    }

    /// `ln|det D|`, including the power of two held outside the mantissa.
    pub fn log_abs_det(&self) -> f64 {
        self.inverse.log_abs_det() + f64::from(self.exponent) * LN_2
    }

    /// Power of two currently held outside the mantissa.
    pub fn exponent(&self) -> i32 {
        self.exponent
    }

    /// `|det D|`, or `0.0`/`f64::INFINITY` when it is outside the double range.
    pub fn magnitude(&self) -> f64 {
        let scaled = self.inverse.log_abs_det().exp();
        scaled * 2.0_f64.powi(self.exponent)
    }

    /// Count one accepted update and advance the schedule.
    ///
    /// Returns `true` when [`Self::refresh`] is due.
    pub fn note_update(&mut self) -> bool {
        self.updates += 1;
        self.since_refresh += 1;
        if self.policy.adaptive {
            // The adaptive policy refreshes on a drift trigger, which can only
            // be evaluated at a refresh; the interval is the current estimate.
            self.since_refresh >= self.policy.interval
        } else {
            self.since_refresh >= self.policy.interval
        }
    }

    /// Whether a refresh is due.
    pub fn refresh_due(&self) -> bool {
        self.since_refresh >= self.policy.interval
    }

    /// Re-factorize from `matrix`, measure the drift of the stale cache, and
    /// adapt the interval.
    ///
    /// On a singular matrix the stale cache is kept (so the caller can still
    /// finish the sweep) and `singular` is set in the report.
    pub fn refresh(&mut self, matrix: &DenseMatrix) -> StabReport {
        let drift = if self.inverse.size() == matrix.rows() && matrix.rows() > 0 {
            self.drift(matrix)
        } else {
            f64::NAN
        };
        if drift.is_finite() {
            self.last_drift = drift;
            if drift > self.worst_drift {
                self.worst_drift = drift;
            }
        }
        let replaced = InverseMatrix::new(matrix);
        let mut singular = false;
        let mut rebuilt = false;
        match replaced {
            Ok(inverse) => {
                self.inverse = inverse;
                self.since_refresh = 0;
                self.counters.refreshes += 1;
                rebuilt = true;
                self.renormalize();
            }
            Err(_) => {
                self.counters.singular_refreshes += 1;
                singular = true;
            }
        }
        if self.policy.adaptive && drift.is_finite() {
            if drift > self.policy.drift_tolerance {
                self.counters.drift_violations += 1;
                self.policy.interval = (self.policy.interval / 2).max(1);
            } else if drift * 8.0 < self.policy.drift_tolerance {
                self.policy.interval = (self.policy.interval * 2).min(MAX_ADAPTIVE_INTERVAL);
            }
        }
        StabReport {
            drift,
            interval: self.policy.interval,
            rebuilt,
            singular,
        }
    }

    /// Move a power of two out of the `ln|det|` mantissa when it is large.
    ///
    /// The mantissa is renormalized only when `|ln|det||` exceeds
    /// [`SCALE_BOUND`], so ordinary configurations keep `exponent == 0` and the
    /// reported `ln|det|` is the plain one.
    pub fn renormalize(&mut self) {
        let raw = self.inverse.log_abs_det();
        if raw.abs() > SCALE_BOUND {
            let shift = (raw / LN_2).trunc();
            let shift = shift.clamp(f64::from(i32::MIN / 2), f64::from(i32::MAX / 2)) as i32;
            self.exponent += shift;
            self.mantissa = raw - f64::from(shift) * LN_2;
            self.counters.rescales += 1;
        } else {
            self.mantissa = raw;
        }
        debug_assert_eq!(
            self.mantissa + f64::from(self.exponent) * LN_2,
            self.log_abs_det()
        );
    }

    /// `||I - A D||_max`, the measured staleness of the cached inverse.
    ///
    /// This is the norm the stabilization contract is stated in: it is zero
    /// right after a refresh and grows by roundoff with every accepted update.
    /// Costs `O(k^3)`, which is why it is only paid at a refresh.
    pub fn drift(&self, matrix: &DenseMatrix) -> f64 {
        drift_of(&self.inverse, matrix)
    }
}

/// `||I - A D||_max` for a cached inverse `A` and its exact matrix `D`.
pub fn drift_of(inverse: &InverseMatrix, matrix: &DenseMatrix) -> f64 {
    let order = matrix.rows();
    if order != matrix.columns() || inverse.size() != order {
        return f64::NAN;
    }
    let cached = inverse.inverse();
    let mut worst = 0.0_f64;
    for row in 0..order {
        for column in 0..order {
            let mut entry = 0.0;
            for inner in 0..order {
                entry += cached[(row, inner)] * matrix[(inner, column)];
            }
            if row == column {
                entry -= 1.0;
            }
            worst = worst.max(entry.abs());
        }
    }
    worst
}

// ---------------------------------------------------------------------------
// Statistical sign bookkeeping
// ---------------------------------------------------------------------------

/// Average sign, effective sample count and error amplification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignReport {
    /// Number of sign observations behind the average.
    pub samples: u64,
    /// `<sign>`, in `[-1, 1]`.
    pub average_sign: f64,
    /// Naive standard error of [`Self::average_sign`] (independent samples).
    pub stderr: f64,
    /// `N <sign>^2`: the number of sign-free samples with the same statistical
    /// weight.
    pub effective_samples: f64,
    /// `1/|<sign>|`: the factor by which the sign problem inflates the standard
    /// error of every sign-corrected observable.
    pub amplification: f64,
}

impl SignReport {
    /// Samples required so that the sign-corrected relative error of an
    /// estimator with per-sample relative error `per_sample` reaches `target`.
    ///
    /// Solves `per_sample * amplification / sqrt(N) = target`. This is the
    /// quantitative form of "sign limited": at `<sign> = 0.036` the cost of a
    /// 1% mass is `(0.036)^-2 ~ 770x` that of a sign-free run.
    pub fn required_samples(&self, per_sample: f64, target: f64) -> f64 {
        if self.average_sign.abs() < f64::MIN_POSITIVE || target <= 0.0 {
            return f64::INFINITY;
        }
        (per_sample * self.amplification / target).powi(2)
    }
}

/// Running sign accumulator.
///
/// Feed it one sign per measured configuration; it returns the average sign and
/// the derived figures. For autocorrelated chains close each block first (the
/// blanket test helpers do), because the naive standard error assumes
/// independent samples.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SignLedger {
    samples: u64,
    sum: f64,
    sum_squares: f64,
}

impl SignLedger {
    /// Empty ledger.
    pub fn new() -> Self {
        Self::default()
    }

    /// Observe one configuration sign (`+1` or `-1`).
    pub fn observe(&mut self, sign: f64) {
        debug_assert!(sign.is_finite(), "sign must be finite");
        self.samples += 1;
        self.sum += sign;
        self.sum_squares += sign * sign;
    }

    /// Observe one block-averaged sign.
    ///
    /// The ledger's statistical unit is whatever is fed to it: feed block means
    /// (each block long enough that the chain decorrelates inside it) and the
    /// report's `stderr` is the honest standard error of the average instead of
    /// the naive `1/sqrt(N)` of autocorrelated configurations.
    pub fn observe_block(&mut self, mean_sign: f64) {
        debug_assert!(mean_sign.is_finite(), "block mean must be finite");
        self.samples += 1;
        self.sum += mean_sign;
        self.sum_squares += mean_sign * mean_sign;
    }

    /// Number of observations.
    pub fn samples(&self) -> u64 {
        self.samples
    }

    /// Closed-form report.
    pub fn report(&self) -> SignReport {
        if self.samples == 0 {
            return SignReport {
                samples: 0,
                average_sign: 1.0,
                stderr: 0.0,
                effective_samples: 0.0,
                amplification: 1.0,
            };
        }
        let count = self.samples as f64;
        let mean = self.sum / count;
        let variance = if self.samples > 1 {
            ((self.sum_squares / count) - mean * mean).max(0.0) * count / (count - 1.0)
        } else {
            0.0
        };
        let stderr = (variance / count).sqrt();
        let amplification = if mean.abs() > 0.0 {
            1.0 / mean.abs()
        } else {
            f64::INFINITY
        };
        SignReport {
            samples: self.samples,
            average_sign: mean,
            stderr,
            effective_samples: count * mean * mean,
            amplification,
        }
    }
}

/// Exact average sign of the half-filled single-orbital atomic limit.
///
/// With the one-body level pinned at `eps_d = -U/2` (half filling) and the
/// interaction written as `U n_up n_down`, the four Fock energies of the `+U`
/// theory are `{0, -U/2, -U/2, 0}` and those of the `-U` theory are
/// `{0, -U/2, -U/2, -2U}` (the doubly occupied state moves, the one-body term
/// does not), so
///
/// ```text
/// Z(U)  = 2 + 2 e^{beta U/2}
/// Z(-U) = 1 + 2 e^{beta U/2} + e^{2 beta U}
/// <sign> = Z(U)/Z(-U) = 2 (1 + x) / (1 + 2 x + x^4),  x = e^{beta U/2}.
/// ```
///
/// The one-body term must *not* be flipped with `U`: the CT-INT absolute-weight
/// ensemble is the `U -> -U` expansion of `Z` at the **same** bare propagator, so
/// it is the trace of the `-U` interaction evaluated with the `+U` one-body
/// part. Flipping both (the symmetric `U (n_up - 1/2)(n_down - 1/2)` reading)
/// gives a different, unsampled theory.
///
/// Limits: `<sign> -> 1` as `U -> 0` and `<sign> ~ 2 e^{-3 beta U / 2}` for
/// `U -> infinity`, i.e. the sign decays with an exponent `3 beta U / 2`, three
/// times faster than the naive `e^{-beta U/2}` guess.
pub fn atomic_limit_average_sign(beta: f64, interaction: f64) -> f64 {
    let x = (0.5 * beta * interaction).exp();
    2.0 * (1.0 + x) / (1.0 + 2.0 * x + x.powi(4))
}

/// `-ln<sign>` for the atomic limit, the exponent that sets the cost.
pub fn atomic_limit_sign_exponent(beta: f64, interaction: f64) -> f64 {
    -(atomic_limit_average_sign(beta, interaction).ln())
}
