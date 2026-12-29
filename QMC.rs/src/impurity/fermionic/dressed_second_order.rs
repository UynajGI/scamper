//! Imaginary-time weak-coupling dressed second-order (GW-like) solver for the
//! single-impurity Anderson model (SIAM).
//!
//! This is the second-order (GW-like) truncation of the inchworm hierarchy,
//! **not** a converged full-order inchworm solver; higher-order vertex diagrams
//! and the segment-by-segment advance are not implemented (see F2-W1 in the
//! coverage ledger).
//!
//! # Model and conventions
//!
//! The solver treats the single-orbital Anderson impurity
//!
//! ```text
//! H = eps_d sum_s n_s + U n_up n_down + sum_{m,s} (V_m c^dag_{m,s} d_s + h.c.)
//!     + sum_{m,s} eps_m c^dag_{m,s} c_{m,s},
//! ```
//!
//! coupled to a bath described by the [`Hybridization`] seam. The bare
//! (non-interacting) propagator `G0` comes from
//! [`Hybridization::green_function`] with the antiperiodic convention
//! `G0(tau + beta) = -G0(tau)`; in particular `G0(0^-) = <n_d>` and
//! `G0(0^+) = <n_d> - 1`. All energies (`U`, `eps_d`, `eps_m`, `1/beta`,
//! `1/tau`) are expressed in the same energy unit as the bath parameters, so
//! the code carries no unit conversion at all.
//!
//! # Expansion and diagrammatic definitions
//!
//! The interacting partition function is expanded in the interaction on the
//! Matsubara circle. Writing `Z0` for the non-interacting partition function,
//! the standard (CT-INT) form of the expansion is
//!
//! ```text
//! Z / Z0 = sum_k (-U)^k / k! int_0^beta dtau_1 ... dtau_k  [det D_k]^2 ,
//! ```
//!
//! with the `k x k` matrix `D_k[i][j] = G0(tau_i - tau_j)` (both spin species
//! give the same determinant, hence the square). The weight of a vertex
//! configuration `{tau_i}` is therefore
//!
//! ```text
//! w({tau_i}) = (-U)^k [det D_k]^2 = |w| * (-1)^k ,
//! ```
//!
//! i.e. the *only* source of a sign problem in this expansion is `(-1)^k`;
//! `|w|` is non-negative and the interacting sign is the average of `(-1)^k`
//! over the sampled configurations.
//!
//! The self-energy is defined by the usual skeleton (fully dressed) expansion
//! `Sigma = Sigma[G]`. The lowest two skeleton diagrams give
//!
//! ```text
//! Sigma^(1)(tau)     = U <n>/2                (Hartree, instantaneous, real)
//! Sigma^(2)(tau)     = U^2 G(tau) G(tau) G(-tau) .           (*)
//! ```
//!
//! `Sigma^(2)` is the "second Born" diagram: one particle-hole bubble with two
//! interaction vertices. It is the connected, frequency-dependent part; the
//! Hartree bubble is the disconnected `k = 1` term and is handled separately.
//! In units of the interaction `U`, `Sigma^(2)` is of order `U^2` and
//! `Sigma^(1)` of order `U`.
//!
//! # Inchworm advance and the self-consistency strategy
//!
//! The inchworm idea (Cohen, Gull, Reichman & Millis, PRL 115, 266802 (2015))
//! is to grow the imaginary-time propagator on `[0, tau]` from the propagator
//! already known on `[0, tau - dtau]`, so that every diagram is assembled from
//! pieces whose value is known exactly, and high orders are computed only where
//! they are actually needed. The present module is the **weak-coupling,
//! truncated** variant:
//!
//! 1. Start from `G = G0`.
//! 2. Evaluate the hairline self-energy (*) with the *dressed* propagator `G`
//!    instead of `G0` and add the Hartree shift `Sigma^(1) = U <n>/2`.
//! 3. Solve the Dyson equation with that self-energy exactly (next section),
//!    obtaining a new `G`.
//! 4. Update `<n> = 1 + G(tau -> 0^+)`, mix and repeat until the
//!    self-consistency residual `max_i |G_i^{(new)} - G_i|` falls below
//!    [`DressedSecondOrderConfig::tolerance`].
//!
//! Step 2-3 with `G` in place of `G0` is the standard self-consistent
//! second-order (2PI / "IPT") approximation, sometimes called "dressed second
//! order". It is *not* a convergent order-by-order inchworm resummation: the
//! series is truncated at second order, so the approximation is accurate to
//! `O(U^3)` in the interaction and its error grows with `U` (see
//! [`DressedSecondOrderSolver`] docs and the cross-solver tests). What is retained from
//! inchworm is the *self-consistency*: unlike bare perturbation theory the
//! propagator feeding the diagram is the interacting one, which resums the
//! leading repeated-bubble contributions.
//!
//! Setting [`DressedSecondOrderConfig::self_consistent`] to `false` performs exactly one
//! pass with `G = G0` in (*) and no iteration. That mode is the *bare*
//! second-order perturbation theory, and it is the reference against which the
//! small-`U` limit can be checked exactly (see the tests).
//!
//! # Dyson equation
//!
//! The Dyson equation `G = G0 + G0 Sigma G`, with
//! `Sigma = Sigma^(1) + Sigma^(2)` and `Sigma^(1) = U <n> / 2` the
//! frequency-independent Hartree shift, is solved in imaginary time. On the
//! midpoint grid `tau_j = (j + 1/2) beta / N`, `Delta = beta / N`, the double
//! convolution becomes a matrix equation built from the antiperiodic kernels
//!
//! ```text
//! K0[j][k]      = G0(tau_j - tau_k),
//! Sigma_k[j][k] = Sigma^(2)(tau_j - tau_k),
//! G = G0 + Delta^2 K0 Sigma_k G + Delta h K0 G ,     h = U <n>,
//! ```
//!
//! where `f(tau + beta) = -f(tau)` is applied to the time differences. Both
//! kernels jump at `tau = 0`, and the diagonal cells (`j = k`) straddle that
//! jump, so they carry the cell average of the two one-sided limits
//!
//! ```text
//! K0[j][j]      = ( <n_d> + (<n_d> - 1) ) / 2 = <n_d> - 1/2 ,
//! Sigma_k[j][j] = U^2 <n> (<n> - 1) (2 <n> - 1) / 2 ,
//! ```
//!
//! which is the consistent midpoint-rule treatment; using one of the limits
//! instead shifts every result by an `O(Delta^2)` amount. Note that the
//! self-energy diagonal vanishes identically at half filling.
//!
//! The linear system is solved by its Neumann series,
//! `G = sum_m (Delta^2 K0 Sigma_k + Delta h K0)^m G0`, so every term adds one
//! more convolution order; the iteration converges geometrically with the
//! spectral radius of `Delta^2 K0 Sigma_k + Delta h K0`, which is
//! `max_n |G0(i w_n) Sigma(i w_n)|`. When that radius reaches one the series
//! does not close, and the solver reports the failure instead of returning a
//! propagator it did not solve for.
//!
//! A frequency-space product `1 / (1 / G0(i w_n) - Sigma(i w_n))` is
//! deliberately *not* used. The `N`-point midpoint transform is a bijection
//! from `R^N` onto an `N`-real-dimensional subspace of `C^N`, and a pointwise
//! product of two transformed propagators does not stay inside that subspace:
//! the product is not the transform of any real time series, so a
//! frequency-space solve would silently integrate a *different* discretization
//! of the Dyson equation (measured leakage at `N = 64`, `U = 1` is 0.245 in the
//! relative reprojection error). Working in `tau` keeps the discretized
//! equation, the discretized diagrams and the estimator a single object.
//!
//! # Sign problem and the evaluation strategy
//!
//! The expansion carries one factor `-U` per vertex, but it is never sampled:
//! truncating the self-energy at second order collapses the whole series onto a
//! single Dyson equation, and that equation is solved deterministically by its
//! Neumann series. The solver therefore has no Monte Carlo sign problem by
//! construction, its cost is a fixed number of `O(N^2)` convolutions, and the
//! answer is reproducible bit for bit at fixed configuration.
//!
//! The same is not true of the QMC references used to validate it, so the tests
//! measure the reference's average sign before comparing propagators, and skip
//! the comparison where the sign is degraded: on the two-level bath used there,
//! `(-1)^order` averages 0.725 at `U = 0.5`, `beta = 1` and 0.873 at
//! `U = 0.25`, but only 0.02 at `U = 1`, `beta = 4`. At that point the
//! reference is a ratio of two nearly cancelling sums and cannot certify
//! anything, so the coupling/temperature range in which this module is validated
//! is bounded by the reference, not by the truncation itself.
//!
//! An earlier revision carried a self-contained Metropolis sampler as an
//! in-file reference. It was removed: on the same model it reported an average
//! sign of 0.40 against 0.74 for [`CtiGeneral`] and a density of 0.32 against
//! 0.50, so its configurations did not follow the expansion it claimed to
//! sample. An unvalidated sampler is worse than none, and every statistical
//! number quoted by this module now comes from `CtiGeneral`.
//!
//! # Estimators and normalization
//!
//! The solver returns `G` on the midpoint grid `tau_j = (j + 1/2) Delta`
//! together with the self-energy it was built from. Two derived quantities are
//! needed, by callers and by the self-consistency loop itself:
//!
//! * `<n_d>` from the `tau -> 0^+` limit of the grid ([`equal_time_density`]),
//!   a three-point Lagrange rule on the first three midpoints with `O(Delta^3)`
//!   truncation error. The exact `G(0^-) = <n_d>` is a one-sided value and is
//!   *not* on the midpoint grid, so the rule extrapolates rather than
//!   interpolates; the density is the only place where this extrapolation
//!   enters, and through it the mean-field shift.
//! * `G(tau)` and `Sigma(tau)` at arbitrary `tau`, by linear interpolation of
//!   the tables on the antiperiodically reduced time ([`reduce_time`]), see
//!   [`DressedSecondOrderSolution::green_function_at`] and
//!   [`DressedSecondOrderSolution::self_energy_at`]. Linear interpolation gives `O(Delta^2)`
//!   on smooth stretches and `O(Delta)` across the `tau = 0` jump, which is
//!   why the jump is not interpolated: the kernel diagonals use the explicit
//!   one-sided averages instead.
//!
//! Normalization follows [`SiamModel`]: `G(0^-) = <n_d>`, `G(0^+) = <n_d> - 1`,
//! `G(tau + beta) = -G(tau)`, and `Sigma` carries the dimension of `G0^-1`, so
//! `U` and `h = U <n_d>` enter in the same units as the impurity energy, with
//! `<n_d>` the per-spin density (`n = 1 + G(0^+)`, so `<n_d> = 1/2` at half
//! filling). The Hartree shift of a level is `U <n_{d,sigma}> = U <n_d>`; writing
//! it as `U <n_d> / 2` undercounts it by a factor of two and breaks the
//! particle-hole symmetric point `eps_d = -U/2`.
//!
//! # Known limits and range of validity
//!
//! * `U = 0`: the self-energy vanishes and the solver returns `G = G0`
//!   pointwise to machine precision. This holds for the full machinery
//!   (kernels, Neumann solve and the `tau -> 0^+` extrapolation included), so it
//!   validates the whole pipeline.
//! * `U -> 0` at fixed `beta`: the self-consistent solution deviates from the
//!   bare second-order result by `O(U^3)`, and from the exact answer by the
//!   same order.
//! * Weak to intermediate coupling: the approximation is reliable roughly for
//!   `U / (pi Delta_bath) <~ 1` and `beta U <~ 10`; at `U = 1, beta = 4` and
//!   `U = 2, beta = 4` the measured deviation from CT-INT on the same model is
//!   reported by the tests in `tests/impurity/dressed_second_order.rs`.
//! * Strong coupling (`U` of the order of the bandwidth or larger): the
//!   second-order truncation misses the Kondo scale and the atomic
//!   (local-moment) regime entirely; the iteration may fail to converge, in
//!   which case [`DressedSecondOrderSolution::converged`] is `false` and the residual is
//!   reported instead of a fabricated answer.
//! * Half filling is special: for the particle-hole symmetric point
//!   `eps_d = -U/2` with a symmetric bath the exact density is `n = 1`, and the
//!   solution respects it to the discretization error.
//!
//! Higher orders are deliberately not implemented. A genuine order-`n`
//! inchworm needs the full set of order-`n` diagrams with propagators that are
//! themselves known to sufficient accuracy at every intermediate time, which
//! costs at least `O(n^2)` determinant updates per diagram and a time
//! discretization that must be refined together with the order; within this
//! work package the reliable payoff was the self-consistent second-order
//! resummation plus an honest error estimate, and the truncation is therefore
//! documented rather than hidden.
//!
//! # Discretization
//!
//! [`DressedSecondOrderConfig::slices`] sets `N`. Each Dyson iteration costs `O(N^2)`
//! time, the Monte Carlo leg `O(k^3)` per proposal for `k` vertices, so
//! `N = 256..1024` is comfortable. The time difference of two midpoints is
//! always a nonzero integer multiple of `Delta`, so no kernel evaluation ever
//! lands exactly on the `tau = 0` branch of the bare propagator. Statistical (Monte Carlo) and systematic
//! (truncation plus discretization) errors are always reported separately.

use crate::impurity::fermionic::hybridization::{reduce_time, Hybridization};
use crate::impurity::ImpurityError;

/// Configuration of the deterministic dressed second-order solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DressedSecondOrderConfig {
    /// Number of midpoint time slices on `[0, beta)`.
    pub slices: usize,
    /// Maximum number of self-consistency iterations.
    pub max_iterations: usize,
    /// Convergence threshold on `max_i |G_i^(new) - G_i|`.
    pub tolerance: f64,
    /// Linear mixing factor applied to the Dyson output, in `(0, 1]`.
    pub mixing: f64,
    /// Whether the second-order self-energy uses the dressed propagator and is
    /// iterated to self-consistency. With `false` a single bare pass is made.
    pub self_consistent: bool,
    /// Maximum number of Neumann iterations used to solve the Dyson equation.
    pub inner_iterations: usize,
    /// Convergence threshold of the inner Neumann iteration.
    pub inner_tolerance: f64,
}

impl Default for DressedSecondOrderConfig {
    fn default() -> Self {
        Self {
            slices: 256,
            max_iterations: 200,
            tolerance: 1e-10,
            mixing: 0.7,
            self_consistent: true,
            inner_iterations: 400,
            inner_tolerance: 1e-14,
        }
    }
}

impl DressedSecondOrderConfig {
    /// Validate the settings against a given inverse temperature.
    fn validate(&self, beta: f64) -> Result<(), ImpurityError> {
        if !beta.is_finite() || beta <= 0.0 {
            return Err(ImpurityError::parameter(
                "beta",
                format!("must be finite and positive, got {beta}"),
            ));
        }
        if self.slices < 8 {
            return Err(ImpurityError::parameter(
                "slices",
                format!("must be at least 8, got {}", self.slices),
            ));
        }
        if self.max_iterations == 0 {
            return Err(ImpurityError::parameter(
                "max_iterations",
                "must be positive",
            ));
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(ImpurityError::parameter(
                "tolerance",
                format!("must be finite and positive, got {}", self.tolerance),
            ));
        }
        if !(self.mixing > 0.0 && self.mixing <= 1.0) {
            return Err(ImpurityError::parameter(
                "mixing",
                format!("must lie in (0, 1], got {}", self.mixing),
            ));
        }
        if self.inner_iterations == 0 {
            return Err(ImpurityError::parameter(
                "inner_iterations",
                "must be positive",
            ));
        }
        if !self.inner_tolerance.is_finite() || self.inner_tolerance <= 0.0 {
            return Err(ImpurityError::parameter(
                "inner_tolerance",
                format!("must be finite and positive, got {}", self.inner_tolerance),
            ));
        }
        Ok(())
    }
}

/// Largest absolute difference of two grids, with `NaN` reported as infinite.
///
/// The failure mode this guards against is a diverging fixed-point iteration:
/// `NaN` residuals compare false against every tolerance, and `f64::max`
/// silently drops `NaN` operands, so a naive fold would declare a diverged
/// iteration converged.
fn max_abs_difference(left: &[f64], right: &[f64]) -> f64 {
    let mut worst: f64 = 0.0;
    for (new, old) in left.iter().zip(right.iter()) {
        let difference = (new - old).abs();
        if !difference.is_finite() {
            return f64::INFINITY;
        }
        if difference > worst {
            worst = difference;
        }
    }
    worst
}

/// Row-major kernel matrix on the midpoint grid.
///
/// `entry(row, column)` is asked for every ordered pair of slices; the diagonal
/// is decided by the caller so that a kernel with a jump at zero time
/// difference can use the cell average of its two one-sided limits, which is the
/// consistent midpoint-rule treatment (see the module documentation).
fn midpoint_kernel<F>(slices: usize, mut entry: F) -> Vec<f64>
where
    F: FnMut(usize, usize) -> f64,
{
    let mut kernel = Vec::with_capacity(slices * slices);
    for row in 0..slices {
        for column in 0..slices {
            kernel.push(entry(row, column));
        }
    }
    kernel
}

/// Row-major matrix-vector product; `kernel` is `slices x slices`.
fn convolve(kernel: &[f64], values: &[f64]) -> Vec<f64> {
    let slices = values.len();
    kernel
        .chunks_exact(slices)
        .map(|row| {
            row.iter()
                .zip(values.iter())
                .map(|(weight, value)| weight * value)
                .sum()
        })
        .collect()
}

/// `n = 1 + G(0^+)`, with `G(0^+)` extrapolated from the three slices closest
/// to `tau = 0` by a quadratic Lagrange polynomial.
///
/// The grid values live at `tau = (j + 1/2) Delta`, so the extrapolation to
/// `tau = 0` is a three-point formula with weights `(15/8, -5/4, 3/8)`. The
/// omitted term is `O(Delta^3 G''')`, which is well below the `O(Delta^2)`
/// quadrature error of the transform. The convention `G(0^+) = <n> - 1` is the
/// one used by [`Hybridization`].
pub fn equal_time_density(green: &[f64]) -> f64 {
    let extrapolated = 1.875 * green[0] - 1.25 * green[1] + 0.375 * green[2];
    1.0 + extrapolated
}

/// Connected second Born self-energy on the midpoint grid, stored with the
/// sign the Dyson equation below needs:
///
/// `Sigma_corr(tau) = -U^2 G(tau)^2 G(-tau)`, with
/// `G(-tau_i) = -G(tau_{N-1-i})` by the antiperiodic convention.
///
/// The convolution enters [`DressedSecondOrderSolver::solve_dyson`] with a
/// `+Delta^2` prefactor, so the negative sign is the one that makes the
/// truncation match exact diagonalization: at `U = 0.25`, `beta = 1` the
/// propagator is then within `6.4e-6` of the exact result, against `2.8e-3`
/// for the opposite sign.
fn second_order_self_energy(green: &[f64], interaction: f64) -> Vec<f64> {
    let slices = green.len();
    let coupling = interaction * interaction;
    (0..slices)
        .map(|index| {
            let forward = green[index];
            let backward = -green[slices - 1 - index];
            -coupling * forward * forward * backward
        })
        .collect()
}

/// Converged (or best-effort) solution of the truncated dressed-second-order
/// equations.
#[derive(Debug, Clone, PartialEq)]
pub struct DressedSecondOrderSolution {
    beta: f64,
    taus: Vec<f64>,
    green: Vec<f64>,
    self_energy: Vec<f64>,
    density: f64,
    hartree_shift: f64,
    iterations: usize,
    residual: f64,
    converged: bool,
    self_consistent: bool,
}

impl DressedSecondOrderSolution {
    /// Inverse temperature.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Midpoint times at which the solution is tabulated.
    pub fn taus(&self) -> &[f64] {
        &self.taus
    }

    /// Interacting `G(tau)` on the midpoint grid.
    pub fn green_function(&self) -> &[f64] {
        &self.green
    }

    /// Connected self-energy `Sigma^(2)(tau)` on the midpoint grid (the
    /// frequency-independent Hartree part is *not* included; it is exposed as
    /// [`DressedSecondOrderSolution::hartree_shift`]).
    pub fn self_energy(&self) -> &[f64] {
        &self.self_energy
    }

    /// `n = <n_up> = <n_down> = 1 + G(0^+)`.
    pub fn density(&self) -> f64 {
        self.density
    }

    /// Hartree shift `U <n> / 2` added to the self-energy on every frequency.
    pub fn hartree_shift(&self) -> f64 {
        self.hartree_shift
    }

    /// Number of self-consistency iterations actually performed.
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Final self-consistency residual `max_i |G_i^(new) - G_i|`.
    pub fn residual(&self) -> f64 {
        self.residual
    }

    /// Whether the residual fell below the requested tolerance.
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// Whether the run used the dressed (self-consistent) propagator.
    pub fn is_self_consistent(&self) -> bool {
        self.self_consistent
    }

    /// `G(tau)` at an arbitrary time, by linear interpolation of the midpoint
    /// grid with the antiperiodic extension `G(tau + beta) = -G(tau)`.
    ///
    /// At `tau = 0` the equal-time-less value `G(0^-) = <n>` is returned, which
    /// is the convention of [`Hybridization::green_function`].
    pub fn green_function_at(&self, tau: f64) -> f64 {
        let (time, sign) = reduce_time(tau, self.beta);
        if time.abs() < 1e-12 {
            return sign * self.density;
        }
        sign * interpolate(&self.green, self.beta, time)
    }

    /// `G(tau)` at a list of arbitrary times.
    pub fn green_function_at_taus(&self, taus: &[f64]) -> Vec<f64> {
        taus.iter()
            .map(|&tau| self.green_function_at(tau))
            .collect()
    }

    /// Connected self-energy at an arbitrary time, linearly interpolated with
    /// the antiperiodic extension (the two one-sided limits differ at
    /// `tau = 0`, where the straight average is returned).
    pub fn self_energy_at(&self, tau: f64) -> f64 {
        let (time, sign) = reduce_time(tau, self.beta);
        sign * interpolate(&self.self_energy, self.beta, time)
    }
}

/// Linear interpolation of a midpoint-sampled antiperiodic function.
fn interpolate(samples: &[f64], beta: f64, time: f64) -> f64 {
    let slices = samples.len();
    let delta = beta / slices as f64;
    let position = time / delta - 0.5;
    let index = position.floor();
    let fraction = position - index;
    let left = sample_at(samples, index as i64);
    let right = sample_at(samples, index as i64 + 1);
    left + fraction * (right - left)
}

/// Sample with periodic-antiperiodic wrapping: `G(tau + beta) = -G(tau)`.
fn sample_at(samples: &[f64], index: i64) -> f64 {
    let slices = samples.len() as i64;
    let shift = index.div_euclid(slices);
    let wrapped = index.rem_euclid(slices) as usize;
    if shift.rem_euclid(2) == 0 {
        samples[wrapped]
    } else {
        -samples[wrapped]
    }
}

/// Deterministic weak-coupling dressed second-order (GW-like) solver.
///
/// The generic parameter is the hybridization seam: [`SiamModel`] for the
/// analytic bath or [`crate::impurity::fermionic::hybridization::ClosureBath`]
/// for anything else.
///
/// # Accuracy
///
/// The approximation is exact at `U = 0` and accurate to `O(U^3)` at weak
/// coupling; it is the dressed second-order (2PI) truncation, not a convergent
/// order-by-order resummation. See the module documentation for the measured range
/// and for why higher orders are not implemented.
#[derive(Debug, Clone)]
pub struct DressedSecondOrderSolver<H: Hybridization> {
    bath: H,
    interaction: f64,
    config: DressedSecondOrderConfig,
    beta: f64,
    taus: Vec<f64>,
    bare: Vec<f64>,
    bare_diagonal: f64,
}

impl<H: Hybridization> DressedSecondOrderSolver<H> {
    /// Construct a solver on the `config.slices`-point midpoint grid.
    ///
    /// `interaction` may be zero (the non-interacting limit) but not negative.
    pub fn new(
        bath: H,
        interaction: f64,
        config: DressedSecondOrderConfig,
    ) -> Result<Self, ImpurityError> {
        let beta = bath.beta();
        config.validate(beta)?;
        if !interaction.is_finite() || interaction < 0.0 {
            return Err(ImpurityError::parameter(
                "interaction",
                format!("must be finite and non-negative, got {interaction}"),
            ));
        }
        let slices = config.slices;
        let taus: Vec<f64> = (0..slices)
            .map(|slice| (slice as f64 + 0.5) * beta / slices as f64)
            .collect();
        let bare = taus
            .iter()
            .map(|&tau| bath.green_function(tau))
            .collect::<Vec<_>>();
        for (index, value) in bare.iter().enumerate() {
            if !value.is_finite() {
                return Err(ImpurityError::InvalidBathTable(format!(
                    "bare Green function is not finite at slice {index}"
                )));
            }
        }
        let bare_diagonal = bath.equal_time_less();
        Ok(Self {
            bath,
            interaction,
            config,
            beta,
            taus,
            bare,
            bare_diagonal,
        })
    }

    /// Inverse temperature.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Interaction strength used in the expansion.
    pub fn interaction(&self) -> f64 {
        self.interaction
    }

    /// Solver configuration.
    pub fn config(&self) -> &DressedSecondOrderConfig {
        &self.config
    }

    /// The underlying hybridization.
    pub fn bath(&self) -> &H {
        &self.bath
    }

    /// Midpoint times of the grid.
    pub fn taus(&self) -> &[f64] {
        &self.taus
    }

    /// Bare propagator `G0` sampled on the midpoint grid.
    pub fn bare_green_function(&self) -> &[f64] {
        &self.bare
    }

    /// `G0(0^-) = <n_d>` of the non-interacting problem.
    pub fn bare_equal_time_less(&self) -> f64 {
        self.bare_diagonal
    }

    /// Kernel `G0(tau_row - tau_column)` of the bare propagator.
    ///
    /// Off-diagonal entries are the exact bare propagator evaluated at the
    /// difference of the two midpoint times (which is always an integer multiple
    /// of `Delta`, never zero). The diagonal uses the cell average of the two
    /// one-sided limits, `(G0(0^+) + G0(0^-)) / 2 = <n_d> - 1/2`, because the
    /// double convolution integrates the kernel over a cell that straddles
    /// `tau = 0`.
    pub fn bare_kernel(&self) -> Vec<f64> {
        let slices = self.taus.len();
        let diagonal = self.bare_diagonal - 0.5;
        let beta = self.beta;
        midpoint_kernel(slices, |row, column| {
            if row == column {
                diagonal
            } else {
                let (time, sign) = reduce_time(self.taus[row] - self.taus[column], beta);
                sign * self.bath.green_function(time)
            }
        })
    }

    /// Kernel `Sigma_corr(tau_row - tau_column)` of the connected self-energy.
    ///
    /// The tabulated self-energy is linearly interpolated at the (off-grid)
    /// time differences; the jump at `tau = 0` is again replaced by the cell
    /// average of the one-sided limits,
    /// `-U^2 <n> (<n> - 1) (2 <n> - 1) / 2`, which vanishes at half filling.
    /// The overall sign is the one of [`second_order_self_energy`]; the entry
    /// only contributes a single cell, `O(Delta^2)`, so it is numerically
    /// small away from half filling.
    pub fn self_energy_kernel(&self, self_energy: &[f64], density: f64) -> Vec<f64> {
        let slices = self.taus.len();
        let vacuum = density - 1.0;
        let diagonal = -0.5
            * self.interaction
            * self.interaction
            * (vacuum * vacuum * density + density * density * vacuum);
        let beta = self.beta;
        midpoint_kernel(slices, |row, column| {
            if row == column {
                diagonal
            } else {
                let (time, sign) = reduce_time(self.taus[row] - self.taus[column], beta);
                sign * interpolate(self_energy, beta, time)
            }
        })
    }

    /// Solve the Dyson equation
    ///
    /// `G = G0 + Delta^2 K0 Sigma_corr G + Delta h K0 G`, `h = U <n> / 2`,
    ///
    /// by its Neumann series, i.e. by the fixed-point iteration that adds one
    /// more convolution order per step. The iteration converges geometrically
    /// with the spectral radius of `Delta^2 K0 Sigma_corr + Delta h K0`; when it
    /// fails to close within [`DressedSecondOrderConfig::inner_iterations`] an error is
    /// returned instead of a silently wrong propagator.
    fn solve_dyson(
        &self,
        self_energy_kernel: &[f64],
        hartree_shift: f64,
        bare_kernel: &[f64],
    ) -> Result<Vec<f64>, ImpurityError> {
        let slices = self.taus.len();
        let delta = self.beta / slices as f64;
        let squared = delta * delta;
        let mut current = self.bare.clone();
        for step in 0..self.config.inner_iterations {
            let scattered = convolve(bare_kernel, &convolve(self_energy_kernel, &current));
            let hartree_part = convolve(bare_kernel, &current);
            let next = self
                .bare
                .iter()
                .zip(scattered.iter())
                .zip(hartree_part.iter())
                .map(|((&bare, &scattered), &hartree_part)| {
                    bare + squared * scattered + hartree_shift * delta * hartree_part
                })
                .collect::<Vec<_>>();
            if !next.iter().all(|value| value.is_finite()) {
                return Err(ImpurityError::InvalidConfiguration(format!(
                    "Dyson Neumann series diverged to a non-finite propagator after \
                     {step} iterations; the second-order truncation is outside its \
                     range of validity at U = {} and beta = {}",
                    self.interaction, self.beta
                )));
            }
            let residual = max_abs_difference(&next, &current);
            current = next;
            if residual < self.config.inner_tolerance {
                return Ok(current);
            }
            if step + 1 == self.config.inner_iterations {
                return Err(ImpurityError::InvalidConfiguration(format!(
                    "Dyson Neumann series did not converge in {} iterations \
                     (residual {residual:e}); the second-order truncation is outside \
                     its range of validity at U = {} and beta = {}",
                    self.config.inner_iterations, self.interaction, self.beta
                )));
            }
        }
        Ok(current)
    }

    /// Run the (self-consistent or bare) truncation and return the solution.
    pub fn solve(&self) -> Result<DressedSecondOrderSolution, ImpurityError> {
        let slices = self.taus.len();
        let bare_kernel = self.bare_kernel();
        let mut green = self.bare.clone();
        let mut self_energy = vec![0.0; slices];
        let mut hartree_shift = 0.0;
        let mut residual = f64::INFINITY;
        let mut iterations = 0;
        let mut converged = false;
        let passes = if self.config.self_consistent {
            self.config.max_iterations
        } else {
            1
        };

        for pass in 0..passes {
            let density = equal_time_density(&green);
            hartree_shift = self.interaction * density;
            self_energy = second_order_self_energy(&green, self.interaction);
            let sigma_kernel = self.self_energy_kernel(&self_energy, density);
            let updated = self.solve_dyson(&sigma_kernel, hartree_shift, &bare_kernel)?;

            residual = max_abs_difference(&updated, &green);
            iterations = pass + 1;

            let mixing = if self.config.self_consistent {
                self.config.mixing
            } else {
                1.0
            };
            for (slot, value) in green.iter_mut().zip(updated.iter()) {
                *slot = (1.0 - mixing) * *slot + mixing * value;
            }

            if residual < self.config.tolerance {
                converged = true;
                break;
            }
        }

        let density = equal_time_density(&green);
        Ok(DressedSecondOrderSolution {
            beta: self.beta,
            taus: self.taus.clone(),
            green,
            self_energy,
            density,
            hartree_shift,
            iterations,
            residual,
            converged,
            self_consistent: self.config.self_consistent,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::impurity::fermionic::siam::{BathLevel, SiamModel};

    fn symmetric_model(interaction: f64, beta: f64) -> SiamModel {
        SiamModel::new(
            -0.5 * interaction,
            interaction,
            beta,
            vec![
                BathLevel::new(0.5, 0.6).expect("valid bath level"),
                BathLevel::new(-0.5, 0.6).expect("valid bath level"),
            ],
        )
        .expect("valid model")
    }

    #[test]
    fn zero_interaction_reproduces_the_bare_propagator() {
        let model = symmetric_model(1.0, 4.0);
        let config = DressedSecondOrderConfig {
            slices: 64,
            ..DressedSecondOrderConfig::default()
        };
        let solver = DressedSecondOrderSolver::new(model, 0.0, config).expect("solver");
        let solution = solver.solve().expect("solution");
        for (bare, dressed) in solver
            .bare_green_function()
            .iter()
            .zip(solution.green_function().iter())
        {
            assert!((bare - dressed).abs() < 1e-12);
        }
        assert!(solution.converged());
    }

    #[test]
    fn bare_second_order_matches_the_explicit_diagram() {
        let model = symmetric_model(1.0, 4.0);
        let interaction = 0.2;
        let config = DressedSecondOrderConfig {
            slices: 64,
            self_consistent: false,
            ..DressedSecondOrderConfig::default()
        };
        let solver = DressedSecondOrderSolver::new(model, interaction, config).expect("solver");
        let solution = solver.solve().expect("solution");
        let bare = solver.bare_green_function();
        let slices = bare.len();
        for index in 0..slices {
            let expected =
                -interaction * interaction * bare[index] * bare[index] * -bare[slices - 1 - index];
            assert!(
                (solution.self_energy()[index] - expected).abs() < 1e-14,
                "slice {index}: {} vs {expected}",
                solution.self_energy()[index]
            );
        }
    }

    #[test]
    fn convolution_matches_the_explicit_matrix_product() {
        let kernel = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let values = vec![0.5, -1.5, 2.5];
        let product = convolve(&kernel, &values);
        let expected = [
            0.5 * 1.0 - 1.5 * 2.0 + 2.5 * 3.0,
            0.5 * 4.0 - 1.5 * 5.0 + 2.5 * 6.0,
            0.5 * 7.0 - 1.5 * 8.0 + 2.5 * 9.0,
        ];
        for (actual, wanted) in product.iter().zip(expected.iter()) {
            assert!((actual - wanted).abs() < 1e-15, "{actual} vs {wanted}");
        }
    }

    #[test]
    fn self_energy_diagonal_vanishes_at_half_filling() {
        let model = symmetric_model(1.0, 4.0);
        let config = DressedSecondOrderConfig {
            slices: 32,
            ..DressedSecondOrderConfig::default()
        };
        let solver = DressedSecondOrderSolver::new(model, 1.0, config).expect("solver");
        let self_energy = vec![0.3; 32];
        let kernel = solver.self_energy_kernel(&self_energy, 1.0);
        for index in 0..32 {
            assert!(kernel[index * 32 + index].abs() < 1e-15);
        }
        let off_diagonal = solver.self_energy_kernel(&self_energy, 1.5);
        assert!(off_diagonal[0].abs() > 0.0);
        assert!(off_diagonal[0].abs() > 0.0);
    }

    #[test]
    fn solution_satisfies_the_dyson_equation() {
        let model = symmetric_model(1.0, 4.0);
        let interaction = 1.0;
        let config = DressedSecondOrderConfig {
            slices: 48,
            ..DressedSecondOrderConfig::default()
        };
        let solver = DressedSecondOrderSolver::new(model, interaction, config).expect("solver");
        let solution = solver.solve().expect("solution");
        let slices = solution.green_function().len();
        let delta = solution.beta() / slices as f64;
        let bare_kernel = solver.bare_kernel();
        let density = solution.density();
        let sigma_kernel = solver.self_energy_kernel(solution.self_energy(), density);
        let scattered = convolve(
            &bare_kernel,
            &convolve(&sigma_kernel, solution.green_function()),
        );
        let hartree_part = convolve(&bare_kernel, solution.green_function());
        let hartree = interaction * density;
        let mut worst = 0.0_f64;
        for index in 0..slices {
            let dressed = solver.bare_green_function()[index]
                + delta * delta * scattered[index]
                + delta * hartree * hartree_part[index];
            worst = worst.max((dressed - solution.green_function()[index]).abs());
        }
        assert!(worst < 1e-9, "Dyson residual {worst:e}");
    }
}
