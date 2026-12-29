//! Dynamical mean-field theory on the semi-elliptic (Bethe) lattice.
//!
//! This module closes the DMFT self-consistency loop around an impurity
//! solver and validates the result against exact and perturbative references.
//! It supplies the lattice side of the problem (the semi-elliptic Hilbert
//! transform), the Matsubara machinery shared by every solver, three concrete
//! solvers, and the loop itself.
//!
//! # Conventions
//!
//! Fermionic Matsubara frequencies `omega_n = (2n + 1) pi / beta` with `n >= 0`,
//! and the standard pair
//!
//! ```text
//! G(tau)     = (1/beta) sum_n G(i omega_n) exp(-i omega_n tau),
//! G(i omega_n) = int_0^beta dtau exp(i omega_n tau) G(tau).
//! ```
//!
//! `G(tau)` is antiperiodic, `G(tau + beta) = -G(tau)`, and its two one-sided
//! limits at `tau = 0` differ by the canonical anticommutator:
//!
//! ```text
//! G(0^-) = <n>,   G(0^+) = <n> - 1,   G(beta^-) = -<n>.
//! ```
//!
//! [`TabulatedGreen`] stores the *smooth* branch: `values[0] = G(0^+)` and
//! `values[n_tau] = G(beta^-)`, with the equal-time value `G(0^-)` recovered
//! from the sum rule above. That choice makes the time-to-frequency transform
//! a plain trapezoid over the closed interval — see [`green_to_matsubara`].
//!
//! # Single-site DMFT
//!
//! The lattice is replaced by one correlated site coupled to a self-consistent
//! bath. With `Delta(i omega_n)` the hybridization function, `mu` the chemical
//! potential and `Sigma(i omega_n)` the impurity self-energy,
//!
//! ```text
//! G_loc^-1 = i omega_n + mu - Delta - Sigma,       (Dyson, impurity)
//! G0^-1    = i omega_n + mu - Delta,               (cavity Green's function)
//! Sigma    = solver[G0],                           (impurity problem)
//! ```
//!
//! and the lattice closes the loop. For the Bethe lattice with nearest-neighbour
//! hopping `t` and half-bandwidth `t` (bandwidth `W = 2t`), whose density of
//! states is the semi-ellipse
//!
//! ```text
//! rho(eps) = (2 / (pi W)) sqrt(1 - (eps / W)^2),   |eps| <= W,
//! ```
//!
//! the lattice local Green's function is the Hilbert transform
//!
//! ```text
//! g(z) = int deps rho(eps) / (z - eps) = 2 / (z + sqrt(z^2 - W^2)),
//! ```
//!
//! and the self-consistency is the single algebraic relation
//!
//! ```text
//! Delta(i omega_n) = t^2 G_loc(i omega_n).
//! ```
//!
//! [`solve`] iterates this loop with linear mixing of the self-energy,
//! `Sigma <- (1 - alpha) Sigma + alpha solver[G0]`, and stops when the largest
//! change of any Matsubara component drops below a tolerance.
//!
//! # Validation strategy
//!
//! The loop is exercised at three levels, in increasing order of physical
//! content and decreasing order of rigour:
//!
//! * `U = 0`: the exact solution is the non-interacting lattice, so
//!   `Sigma = 0`, `Delta = t^2 g_bethe`, and `G_loc = g_bethe` — an exact
//!   fixed point that any correct loop must reproduce to machine precision.
//! * atomic limit (`t -> 0`): `Delta = 0`, `G0 = 1/(i omega_n + mu)` is
//!   independent of `Sigma`, so the loop reproduces the exact Hubbard-atom
//!   self-energy in one iteration ([`HubbardAtomSolver`]).
//! * small `U`: the self-consistent second-order solver
//!   ([`SecondOrderSolver`]) should match the closed-form second-order
//!   expansion `Sigma^(2)(i omega_n) = U^2 int dtau exp(i omega_n tau) G0(tau)^3`
//!   built from its *own* converged `G0`, up to the `n_tau` quadrature error
//!   of the solver.
//!
//! # Custom models
//!
//! The band structure is a plug-in point, not a hard-wired Bethe lattice.
//! [`LatticeModel`] asks for `half_bandwidth`, `density_of_states`,
//! `hilbert_transform` and the two hybridisation maps, with defaults that
//! encode the generic mean-field relations; [`DmftConfig::from_lattice`] and
//! [`solve`] are generic over it, and [`BoxLattice`] (constant density of
//! states on `[-W, W]`) is the second implementation. [`DmftConfig::new`] and
//! the default type parameter keep the Bethe-lattice call sites unchanged.
//!
//! Supported:
//!
//! * any single band whose `D(eps)` is a normalised density on `[-W, W]` with
//!   a Hilbert transform that carries the `1 / z` tail;
//! * a band-specific closure through the `hybridization` defaults or an
//!   override (`BetheLattice` keeps `Delta = t^2 G_loc`);
//! * any [`ImpuritySolver`] — the band and the impurity solver are independent
//!   axes.
//!
//! Deliberately not supported:
//!
//! * multi-orbital or cluster DMFT: the solver interface is one `G0 -> Sigma`
//!   map on one Matsubara grid, i.e. a single-site, single-band
//!   approximation by construction;
//! * magnetic order and superconductivity: no spin-resolved or anomalous
//!   components are propagated and the configuration has no symmetry-broken
//!   seed;
//! * a momentum-dependent self-energy, or a band that needs the full
//!   dispersion inside the loop: the interface reduces the lattice to
//!   `D(eps)` / `H(z)` (a numerical Hilbert transform is fine, a
//!   `k`-resolved self-consistency is not).
//!
//! # Units
//!
//! Energies are measured in the same units as `beta`'s inverse; the caller
//! picks them (the tests use `t = 1`). Nothing here assumes a specific scale.
//!
//! # Limitations
//!
//! * Only single-band, paramagnetic DMFT: the interaction is a local
//!   `U n_up n_dn` on one orbital, with no magnetic order and no
//!   superconducting (anomalous) channel. The band itself is arbitrary —
//!   see "Custom models" above, where a DOS table is one more
//!   [`LatticeModel`].
//! * [`SecondOrderSolver`] truncates the self-energy at second order in `U`
//!   and is a validation tool, not a production solver: it is quantitatively
//!   meaningful only for small `U` (roughly `U / t <~ 1` at half filling) and
//!   gets the high-frequency tail right to the same order.
//! * The QMC path ([`CtiDmftSolver`]) measures `G_loc(tau)` on a grid and
//!   therefore has a controlled but nonzero statistical error, and its
//!   high-frequency self-energy tail beyond the measured window is replaced by
//!   the Hartree shift `U <n>` (`<n>` per spin).

use nalgebra::Complex;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::impurity::ImpurityError;

use super::ctint_general::CtiGeneral;
use super::hybridization::{reduce_time, Hybridization};

/// `i * omega` as a complex number, the common `z` argument.
fn imaginary(omega: f64) -> Complex<f64> {
    Complex::new(0.0, omega)
}

/// A truncated, uniformly spaced Matsubara frequency window `n = 0..n_max`.
///
/// The grid carries `beta` and the number of positive fermionic frequencies;
/// all solvers and transforms in this module take it as the description of the
/// frequency axis, so they agree on the set `omega_n = (2n + 1) pi / beta`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatsubaraGrid {
    beta: f64,
    n_max: usize,
}

impl MatsubaraGrid {
    /// Build a grid with `n_max` positive fermionic Matsubara frequencies.
    ///
    /// # Errors
    ///
    /// `beta` must be positive and finite, and `n_max` at least one.
    pub fn new(beta: f64, n_max: usize) -> Result<Self, ImpurityError> {
        if !beta.is_finite() || beta <= 0.0 {
            return Err(ImpurityError::parameter(
                "beta",
                "inverse temperature must be positive and finite",
            ));
        }
        if n_max == 0 {
            return Err(ImpurityError::parameter(
                "n_max",
                "need at least one Matsubara frequency",
            ));
        }
        Ok(Self { beta, n_max })
    }

    /// Inverse temperature.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Number of positive Matsubara frequencies kept.
    pub fn n_max(&self) -> usize {
        self.n_max
    }

    /// The `n`-th fermionic Matsubara frequency, `(2n + 1) pi / beta`.
    pub fn omega(&self, n: usize) -> f64 {
        (2.0 * n as f64 + 1.0) * std::f64::consts::PI / self.beta
    }

    /// All `n_max` frequencies of the window.
    pub fn omegas(&self) -> Vec<f64> {
        (0..self.n_max).map(|n| self.omega(n)).collect()
    }

    /// Largest frequency in the window, `omega_{n_max - 1}`.
    pub fn cutoff(&self) -> f64 {
        self.omega(self.n_max - 1)
    }
}

/// The lattice a single-band DMFT calculation is built on.
///
/// [`solve`] needs the band structure only through the Hilbert transform
/// `H(z) = int d(eps) D(eps) / (z - eps)`: the `U = 0` start is
/// `Delta = z - 1 / H(z)`, and the self-consistency closes with
/// `Delta = Z - 1 / H(Z)` at `Z = z - Sigma`. Implementing this trait is the
/// supported way to run the loop on a band that is not [`BetheLattice`];
/// [`BoxLattice`] is the second implementation shipped here, and the tests
/// exercise a third (the atomic limit `D(eps) = delta(eps)`).
///
/// # Contract
///
/// * `density_of_states` is a normalised band density on `[-W, W]`,
///   `W = bandwidth()`, and zero outside.
/// * `hilbert_transform` is that density's Hilbert transform on the principal
///   branch (`Im z >= 0`), including the `1 / z` high-frequency tail; it is the
///   local Green's function of the non-interacting lattice.
/// * the two hybridisation methods are the DMFT mean-field relations. Their
///   defaults are the generic forms; override them when the lattice has a
///   closed algebraic relation (`BetheLattice` keeps `Delta = t^2 G_loc`).
///
/// The trait is not object safe by design: [`solve`] is generic over `L`, so
/// the report carries the concrete lattice instead of a `dyn` handle.
pub trait LatticeModel: Clone + std::fmt::Debug + PartialEq {
    /// Characteristic energy scale of the band.
    ///
    /// The scale is lattice-specific — the Bethe hopping `t` for
    /// [`BetheLattice`], the band edge `W` for [`BoxLattice`] — because the
    /// two historical conventions differ by a factor of two. What the loop
    /// consumes is [`LatticeModel::density_of_states`] and
    /// [`LatticeModel::hilbert_transform`], so the `(half_bandwidth,
    /// bandwidth)` pair is a description of the model, not a normalisation
    /// contract.
    fn half_bandwidth(&self) -> f64;

    /// Twice [`LatticeModel::half_bandwidth`], by default.
    fn bandwidth(&self) -> f64 {
        2.0 * self.half_bandwidth()
    }

    /// Density of states `D(eps)`, zero outside the band.
    fn density_of_states(&self, eps: f64) -> f64;

    /// Hilbert transform `H(z) = int d(eps) D(eps) / (z - eps)`.
    fn hilbert_transform(&self, z: Complex<f64>) -> Complex<f64>;

    /// `U = 0` hybridisation `Delta(i omega_n) = z - 1 / H(z)` at
    /// `z = i omega_n + mu`.
    ///
    /// This is the exact non-interacting fixed point of the loop for any band,
    /// because there `G_loc = H` and `Delta = z - G_loc^-1`.
    fn noninteracting_hybridization(&self, grid: &MatsubaraGrid, mu: f64) -> Vec<Complex<f64>> {
        (0..grid.n_max())
            .map(|n| {
                let z = Complex::new(mu, grid.omega(n));
                z - Complex::new(1.0, 0.0) / self.hilbert_transform(z)
            })
            .collect()
    }

    /// Hybridisation that closes one iteration, `Delta = Z - 1 / H(Z)` at
    /// `Z = z - Sigma`.
    ///
    /// `_local` is the local Green's function `G_loc = 1 / (Z - Delta)` the
    /// closure produced; the generic form does not need it, but an
    /// implementation with a closed relation does (`BetheLattice` returns
    /// `t^2 G_loc`, which has the same fixed point and keeps its historical
    /// trajectory).
    fn hybridization_from_local(
        &self,
        z: Complex<f64>,
        self_energy: Complex<f64>,
        _local: Complex<f64>,
    ) -> Complex<f64> {
        let zeta = z - self_energy;
        zeta - Complex::new(1.0, 0.0) / self.hilbert_transform(zeta)
    }
}

/// Semi-elliptic nearest-neighbour Bethe lattice.
///
/// `half_bandwidth` is the nearest-neighbour hopping `t` and, at the same time,
/// the half-bandwidth `W / 2`; the band edges are `+/- W = +/- 2t`. Only the
/// hopping enters the DMFT equations, through `Delta = t^2 G_loc`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BetheLattice {
    half_bandwidth: f64,
}

impl BetheLattice {
    /// Build a Bethe lattice with hopping (half-bandwidth) `t`.
    ///
    /// # Errors
    ///
    /// `t` must be positive and finite.
    pub fn new(half_bandwidth: f64) -> Result<Self, ImpurityError> {
        if !half_bandwidth.is_finite() || half_bandwidth <= 0.0 {
            return Err(ImpurityError::parameter(
                "half_bandwidth",
                "Bethe hopping must be positive and finite",
            ));
        }
        Ok(Self { half_bandwidth })
    }

    /// Nearest-neighbour hopping `t`, equal to the half-bandwidth.
    pub fn half_bandwidth(&self) -> f64 {
        self.half_bandwidth
    }

    /// Full bandwidth `W = 2t`.
    pub fn bandwidth(&self) -> f64 {
        2.0 * self.half_bandwidth
    }

    /// Semi-elliptic density of states at energy `eps` (zero outside the band).
    pub fn density_of_states(&self, eps: f64) -> f64 {
        let w = self.bandwidth();
        let ratio = eps / w;
        if ratio.abs() >= 1.0 {
            0.0
        } else {
            2.0 / (std::f64::consts::PI * w) * (1.0 - ratio * ratio).sqrt()
        }
    }

    /// Hilbert transform `g(z) = 2 / (z + sqrt(z^2 - W^2))`.
    ///
    /// The square root is written as `z * sqrt(1 - W^2 / z^2)` so that the
    /// principal branch is continuous across the imaginary axis and only cut
    /// on the real segment `[-W, W]`; the two forms are algebraically
    /// identical but the factored one does not cancel the leading `1 / z`.
    pub fn hilbert_transform(&self, z: Complex<f64>) -> Complex<f64> {
        let w = self.bandwidth();
        let root = z * (Complex::new(1.0, 0.0) - Complex::new(w * w, 0.0) / (z * z)).sqrt();
        Complex::new(2.0, 0.0) / (z + root)
    }

    /// Non-interacting local Green's function `g(i omega_n + mu)` on `grid`.
    ///
    /// This is the exact `U = 0` fixed point of the DMFT loop and the
    /// reference for the `U = 0` validation.
    pub fn noninteracting_green(&self, grid: &MatsubaraGrid, mu: f64) -> Vec<Complex<f64>> {
        (0..grid.n_max())
            .map(|n| self.hilbert_transform(Complex::new(mu, grid.omega(n))))
            .collect()
    }

    /// Hybridization of the `U = 0` fixed point, `Delta = t^2 g_bethe`.
    pub fn noninteracting_hybridization(&self, grid: &MatsubaraGrid, mu: f64) -> Vec<Complex<f64>> {
        let hopping_squared = self.half_bandwidth * self.half_bandwidth;
        self.noninteracting_green(grid, mu)
            .into_iter()
            .map(|value| value * hopping_squared)
            .collect()
    }
}

impl LatticeModel for BetheLattice {
    fn half_bandwidth(&self) -> f64 {
        BetheLattice::half_bandwidth(self)
    }

    fn density_of_states(&self, eps: f64) -> f64 {
        BetheLattice::density_of_states(self, eps)
    }

    fn hilbert_transform(&self, z: Complex<f64>) -> Complex<f64> {
        BetheLattice::hilbert_transform(self, z)
    }

    fn noninteracting_hybridization(&self, grid: &MatsubaraGrid, mu: f64) -> Vec<Complex<f64>> {
        BetheLattice::noninteracting_hybridization(self, grid, mu)
    }

    fn hybridization_from_local(
        &self,
        _z: Complex<f64>,
        _self_energy: Complex<f64>,
        local: Complex<f64>,
    ) -> Complex<f64> {
        // The Bethe lattice closes algebraically, `Delta = t^2 G_loc`, and this
        // is the relation the historical loop used; keeping it here makes the
        // trajectory bit-for-bit the same as before the trait existed.
        let hopping = BetheLattice::half_bandwidth(self);
        local * (hopping * hopping)
    }
}

/// Uniform ("box") band: a constant density of states on `[-W, W]`.
///
/// `D(eps) = 1 / (2 W)` for `|eps| <= W` and zero outside, whose Hilbert
/// transform is
///
/// ```text
/// H(z) = [ln(z + W) - ln(z - W)] / (2 W)
///      = artanh(W / z) / W
///      = 1 / z + W^2 / (3 z^3) + O(z^-5).
/// ```
///
/// Unlike the Bethe lattice the box has no closed `Delta = t^2 G_loc` relation,
/// so it runs on the trait's default mean-field closures: it is the second,
/// independent consumer of [`LatticeModel`].
///
/// A note on conventions, because the two are easy to mix up: the box occupies
/// `[-W, W]`, hence its variance is `W^2 / 3`, and the transform above is the
/// one that density implies. A square-root form such as
/// `(2 / W^2) (z - sqrt(z^2 - W^2))` is the semi-elliptic (Bethe) transform
/// instead: its `1 / z + W^2 / (4 z^3)` expansion has variance `W^2 / 4` and it
/// is *not* the Hilbert transform of a flat band.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoxLattice {
    half_bandwidth: f64,
}

impl BoxLattice {
    /// Build a box band with half bandwidth `W` (band edges `+/- W`).
    ///
    /// # Errors
    ///
    /// `W` must be positive and finite.
    pub fn new(half_bandwidth: f64) -> Result<Self, ImpurityError> {
        if !half_bandwidth.is_finite() || half_bandwidth <= 0.0 {
            return Err(ImpurityError::parameter(
                "half_bandwidth",
                "the box half bandwidth must be positive and finite",
            ));
        }
        Ok(Self { half_bandwidth })
    }

    /// Half bandwidth `W`.
    pub fn half_bandwidth(&self) -> f64 {
        self.half_bandwidth
    }

    /// Full bandwidth `2 W`.
    pub fn bandwidth(&self) -> f64 {
        2.0 * self.half_bandwidth
    }

    /// Constant density of states `1 / (2 W)` on the closed band `[-W, W]`,
    /// zero outside it.
    pub fn density_of_states(&self, eps: f64) -> f64 {
        if eps.abs() > self.half_bandwidth {
            0.0
        } else {
            0.5 / self.half_bandwidth
        }
    }

    /// Hilbert transform `H(z) = [ln(z + W) - ln(z - W)] / (2 W)`.
    ///
    /// Both logarithms live on the principal branch, so for `Im z > 0` the
    /// difference is analytic there and real on the real axis outside the band,
    /// where the two branch jumps cancel.
    pub fn hilbert_transform(&self, z: Complex<f64>) -> Complex<f64> {
        let w = self.half_bandwidth;
        let upper = z + Complex::new(w, 0.0);
        let lower = z - Complex::new(w, 0.0);
        (upper.ln() - lower.ln()) / Complex::new(2.0 * w, 0.0)
    }

    /// Non-interacting local Green's function `g(i omega_n + mu) = H(i omega_n + mu)`.
    pub fn noninteracting_green(&self, grid: &MatsubaraGrid, mu: f64) -> Vec<Complex<f64>> {
        (0..grid.n_max())
            .map(|n| self.hilbert_transform(Complex::new(mu, grid.omega(n))))
            .collect()
    }

    /// `U = 0` hybridisation `z - 1 / H(z)`.
    pub fn noninteracting_hybridization(&self, grid: &MatsubaraGrid, mu: f64) -> Vec<Complex<f64>> {
        (0..grid.n_max())
            .map(|n| {
                let z = Complex::new(mu, grid.omega(n));
                z - Complex::new(1.0, 0.0) / self.hilbert_transform(z)
            })
            .collect()
    }
}

impl LatticeModel for BoxLattice {
    fn half_bandwidth(&self) -> f64 {
        BoxLattice::half_bandwidth(self)
    }

    fn density_of_states(&self, eps: f64) -> f64 {
        BoxLattice::density_of_states(self, eps)
    }

    fn hilbert_transform(&self, z: Complex<f64>) -> Complex<f64> {
        BoxLattice::hilbert_transform(self, z)
    }

    fn noninteracting_hybridization(&self, grid: &MatsubaraGrid, mu: f64) -> Vec<Complex<f64>> {
        BoxLattice::noninteracting_hybridization(self, grid, mu)
    }
}

/// `G(tau)` on `(0, beta)` from its truncated Matsubara series.
///
/// Uses the leading-tail subtraction that makes the series converge in the
/// time domain,
///
/// ```text
/// G(tau) = -1/2 + (2/beta) Re sum_{n>=0} [G(i omega_n) - 1/(i omega_n)]
///                                     exp(-i omega_n tau),
/// ```
///
/// which is valid on `(0, beta)` and whose continuation to the endpoints gives
/// the smooth branch there (`G(0^+)` and `G(beta^-)`, not `G(0^-)`).
pub fn green_at_tau(grid: &MatsubaraGrid, green: &[Complex<f64>], tau: f64) -> f64 {
    let mut acc = 0.0;
    for (n, &value) in green.iter().enumerate().take(grid.n_max()) {
        let omega = grid.omega(n);
        let residual = value - Complex::new(0.0, -1.0 / omega);
        let (sin, cos) = (-omega * tau).sin_cos();
        acc += (residual * Complex::new(cos, sin)).re;
    }
    -0.5 + 2.0 * acc / grid.beta()
}

/// Sample `G(tau)` on the uniform grid `tau_j = j beta / n_tau`, `j = 0..=n_tau`.
///
/// The result holds the smooth branch: `values[0] = G(0^+)`,
/// `values[n_tau] = G(beta^-)`, ready for [`TabulatedGreen`] and
/// [`green_to_matsubara`].
///
/// # Errors
///
/// `n_tau` must be positive and `green` must have one entry per grid frequency.
pub fn green_on_time_grid(
    grid: &MatsubaraGrid,
    green: &[Complex<f64>],
    n_tau: usize,
) -> Result<Vec<f64>, ImpurityError> {
    if n_tau == 0 {
        return Err(ImpurityError::parameter(
            "n_tau",
            "need at least one imaginary-time interval",
        ));
    }
    if green.len() != grid.n_max() {
        return Err(ImpurityError::parameter(
            "green",
            format!(
                "expected {} Matsubara values, got {}",
                grid.n_max(),
                green.len()
            ),
        ));
    }
    let h = grid.beta() / n_tau as f64;
    Ok((0..=n_tau)
        .map(|j| green_at_tau(grid, green, j as f64 * h))
        .collect())
}

/// Sample `G(tau)` at the `n_tau` midpoints `tau_j = (j + 1/2) beta / n_tau`.
///
/// Midpoints avoid the `tau = 0` discontinuity, which is what the second-order
/// solver needs when it integrates `G0(tau)^3`.
///
/// # Errors
///
/// `n_tau` must be positive and `green` must have one entry per grid frequency.
pub fn green_on_midpoints(
    grid: &MatsubaraGrid,
    green: &[Complex<f64>],
    n_tau: usize,
) -> Result<Vec<f64>, ImpurityError> {
    if n_tau == 0 {
        return Err(ImpurityError::parameter(
            "n_tau",
            "need at least one imaginary-time interval",
        ));
    }
    if green.len() != grid.n_max() {
        return Err(ImpurityError::parameter(
            "green",
            format!(
                "expected {} Matsubara values, got {}",
                grid.n_max(),
                green.len()
            ),
        ));
    }
    let h = grid.beta() / n_tau as f64;
    Ok((0..n_tau)
        .map(|j| green_at_tau(grid, green, (j as f64 + 0.5) * h))
        .collect())
}

/// Transform uniformly sampled `G(tau_j)` to `G(i omega_n)`.
///
/// `values` holds the smooth branch on the closed interval,
/// `values[j] = G(tau_j)` for `tau_j = j beta / n_tau` and `j = 0..=n_tau`,
/// with `values[0] = G(0^+)` and `values[n_tau] = G(beta^-)`. The integral is
/// the trapezoid rule on the whole closed interval; because the endpoint
/// values sit on the smooth branch (not on `G(0^-)`), it converges as
/// `O(h^2)` instead of `O(h)`.
///
/// # Errors
///
/// At least two samples are required.
pub fn green_to_matsubara(
    grid: &MatsubaraGrid,
    values: &[f64],
) -> Result<Vec<Complex<f64>>, ImpurityError> {
    let n_tau = values.len().checked_sub(1).ok_or_else(|| {
        ImpurityError::parameter("values", "need at least two imaginary-time samples")
    })?;
    if n_tau == 0 {
        return Err(ImpurityError::parameter(
            "values",
            "need at least two imaginary-time samples",
        ));
    }
    let h = grid.beta() / n_tau as f64;
    let mut out = Vec::with_capacity(grid.n_max());
    for n in 0..grid.n_max() {
        let omega = grid.omega(n);
        let mut total = Complex::new(0.0, 0.0);
        for (j, &value) in values.iter().enumerate() {
            let weight = if j == 0 || j == n_tau { 0.5 * h } else { h };
            let (sin, cos) = (omega * j as f64 * h).sin_cos();
            total += Complex::new(cos, sin) * (weight * value);
        }
        out.push(total);
    }
    Ok(out)
}

/// Impurity occupancy `<n>` per spin from `G(i omega_n)`.
///
/// Derived from the same tail-subtracted sum as [`green_at_tau`]:
///
/// ```text
/// <n> = 1/2 + (2/beta) sum_{n>=0} Re [G(i omega_n) - 1/(i omega_n)].
/// ```
///
/// At particle-hole symmetry `Re G = 0` identically, so the result is `1/2`
/// to machine precision independent of the frequency truncation; away from it
/// the neglected tail beyond `grid.n_max()` enters at `O(1 / (beta omega_max))`.
pub fn occupancy(grid: &MatsubaraGrid, green: &[Complex<f64>]) -> f64 {
    let mut acc = 0.0;
    for (n, &value) in green.iter().enumerate().take(grid.n_max()) {
        let omega = grid.omega(n);
        acc += (value - Complex::new(0.0, -1.0 / omega)).re;
    }
    0.5 + 2.0 * acc / grid.beta()
}

/// Imaginary-time Green's function tabulated on a uniform grid.
///
/// Stores `n_tau + 1` values on `tau_j = j beta / n_tau`, holding the smooth
/// branch (`values[0] = G(0^+)`, `values[n_tau] = G(beta^-)`). It implements
/// [`Hybridization`], which is the seam the CT-INT solver consumes, so a
/// converged DMFT bath can be fed straight into [`CtiGeneral`].
#[derive(Debug, Clone, PartialEq)]
pub struct TabulatedGreen {
    beta: f64,
    values: Vec<f64>,
}

impl TabulatedGreen {
    /// Tabulate an existing set of values.
    ///
    /// # Errors
    ///
    /// At least two samples are needed and every sample must be finite.
    pub fn new(beta: f64, values: Vec<f64>) -> Result<Self, ImpurityError> {
        if !beta.is_finite() || beta <= 0.0 {
            return Err(ImpurityError::parameter(
                "beta",
                "inverse temperature must be positive and finite",
            ));
        }
        if values.len() < 2 {
            return Err(ImpurityError::parameter(
                "values",
                "need at least two imaginary-time samples",
            ));
        }
        if let Some(bad) = values.iter().position(|value| !value.is_finite()) {
            return Err(ImpurityError::parameter(
                "values",
                format!("sample {bad} is not finite"),
            ));
        }
        Ok(Self { beta, values })
    }

    /// Tabulate `G(tau)` from its Matsubara representation (see
    /// [`green_on_time_grid`]).
    ///
    /// # Errors
    ///
    /// Propagates the validation of [`green_on_time_grid`] and
    /// [`TabulatedGreen::new`].
    pub fn from_matsubara(
        grid: &MatsubaraGrid,
        green: &[Complex<f64>],
        n_tau: usize,
    ) -> Result<Self, ImpurityError> {
        let values = green_on_time_grid(grid, green, n_tau)?;
        Self::new(grid.beta(), values)
    }

    /// Inverse temperature.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Number of imaginary-time intervals `n_tau`.
    pub fn n_tau(&self) -> usize {
        self.values.len() - 1
    }

    /// The stored smooth-branch samples, `values[0] = G(0^+)`.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Sample times `tau_j = j beta / n_tau`, `j = 0..=n_tau`.
    pub fn tau_points(&self) -> Vec<f64> {
        let h = self.beta / self.n_tau() as f64;
        (0..self.values.len()).map(|j| j as f64 * h).collect()
    }

    /// Equality value `G(0^-) = <n>`, from the sum rule `G(0^-) = G(0^+) + 1`.
    pub fn equal_time_less(&self) -> f64 {
        self.values[0] + 1.0
    }

    /// Piecewise-linear interpolation of the smooth branch on `(0, beta)`.
    fn interpolate(&self, time: f64) -> f64 {
        let n_tau = self.n_tau();
        let h = self.beta / n_tau as f64;
        let position = (time / h).clamp(0.0, n_tau as f64);
        let index = (position.floor() as usize).min(n_tau - 1);
        let weight = position - index as f64;
        self.values[index] * (1.0 - weight) + self.values[index + 1] * weight
    }

    /// Occupancy from the stored samples.
    ///
    /// The first sample is the equal-time boundary value of the smooth branch,
    /// `G(0^+) = <n> - 1` (`G(tau) = -<T c(tau) c^dag(0)>` for `tau > 0`, and
    /// the anticommutator is one), so this is exact rather than a quadrature:
    /// it is only as accurate as the samples themselves. Note that the plain
    /// average `(1/beta) int dtau G(tau)` is *not* the occupancy.
    pub fn occupancy(&self) -> f64 {
        self.values[0] + 1.0
    }
}

impl Hybridization for TabulatedGreen {
    fn beta(&self) -> f64 {
        self.beta
    }

    fn slices(&self) -> usize {
        self.n_tau()
    }

    /// Antiperiodic continuation of the tabulated values.
    ///
    /// `tau = 0` returns `G(0^-) = <n>` (the CT-INT convention), any other time
    /// is reduced into `(0, beta)` and interpolated linearly.
    fn green_function(&self, tau: f64) -> f64 {
        let (time, sign) = reduce_time(tau, self.beta);
        if time == 0.0 {
            sign * self.equal_time_less()
        } else {
            sign * self.interpolate(time)
        }
    }

    /// `Delta(tau) = t^2 G(tau)` is not what this object stores: it tabulates
    /// `G0` itself, so no hybridization function is exposed.
    fn delta(&self, _tau: f64) -> Option<f64> {
        None
    }
}

/// An impurity solver: the map `G0 -> Sigma` at fixed `U`.
///
/// Implementations own whatever state they need (quadrature resolution, an RNG,
/// a warm start); the DMFT loop only calls them once per iteration.
pub trait ImpuritySolver {
    /// Impurity self-energy from the cavity Green's function.
    ///
    /// `bath_green` is `G0(i omega_n)` on `grid`; the returned vector has one
    /// entry per grid frequency.
    ///
    /// # Errors
    ///
    /// Implementations reject inconsistent slice lengths, non-positive
    /// interaction strengths they cannot handle, and internal numerical
    /// failures (a vanishing average sign, a singular Dyson equation, ...).
    fn self_energy(
        &mut self,
        grid: &MatsubaraGrid,
        interaction: f64,
        chemical_potential: f64,
        bath_green: &[Complex<f64>],
    ) -> Result<Vec<Complex<f64>>, ImpurityError>;

    /// Double occupancy measured directly by the solver, when it can be.
    ///
    /// `None` means the solver exposes no two-particle estimator; the DMFT
    /// report then carries `double_occupancy = None`.
    fn double_occupancy(&self) -> Option<f64> {
        None
    }
}

/// Self-consistent second-order (truncated) impurity solver.
///
/// Keeps the Hartree shift and the second-order contribution
///
/// ```text
/// Sigma(i omega_n) = U <n>_0
///                  + U^2 int_0^beta dtau exp(i omega_n tau) G0(tau)^3,
/// ```
///
/// evaluated on `n_tau` midpoint samples. The frequency integral is the
/// second-order term of the interaction expansion (the same diagram the CT-INT
/// weight resums), and `G0^3` is the lowest-order vertex with one interaction
/// line and one external pair.
///
/// The result is a deterministic, noise-free map `G0 -> Sigma`, which is what
/// makes it useful for testing the loop itself: every property of the
/// converged solution that is not physical (`U = 0` exactness, the atomic-limit
/// fixed point, the frequency grid, the mixing and stopping logic) can be
/// checked without Monte Carlo noise.
#[derive(Debug, Clone, PartialEq)]
pub struct SecondOrderSolver {
    n_tau: usize,
    hartree: bool,
}

impl SecondOrderSolver {
    /// Build a solver that integrates on `n_tau` midpoints.
    ///
    /// A few hundred intervals put the quadrature well inside `1e-4` for
    /// `beta / t` of order ten; `1024` is a safe default.
    ///
    /// # Errors
    ///
    /// `n_tau` must be positive.
    pub fn new(n_tau: usize) -> Result<Self, ImpurityError> {
        if n_tau == 0 {
            return Err(ImpurityError::parameter(
                "n_tau",
                "need at least one imaginary-time interval",
            ));
        }
        Ok(Self {
            n_tau,
            hartree: true,
        })
    }

    /// Keep or drop the Hartree shift `U <n>_0`.
    ///
    /// Without it the map reproduces only the `O(U^2)` part of the
    /// self-energy, so the constant part of the fixed-point equation is
    /// missing; it exists as an option because that isolates the
    /// second-order term in tests.
    pub fn with_hartree(mut self, hartree: bool) -> Self {
        self.hartree = hartree;
        self
    }

    /// Number of imaginary-time intervals used by the quadrature.
    pub fn n_tau(&self) -> usize {
        self.n_tau
    }
}

impl ImpuritySolver for SecondOrderSolver {
    fn self_energy(
        &mut self,
        grid: &MatsubaraGrid,
        interaction: f64,
        _chemical_potential: f64,
        bath_green: &[Complex<f64>],
    ) -> Result<Vec<Complex<f64>>, ImpurityError> {
        if !interaction.is_finite() || interaction < 0.0 {
            return Err(ImpurityError::parameter(
                "interaction",
                "the second-order solver needs U >= 0",
            ));
        }
        if bath_green.len() != grid.n_max() {
            return Err(ImpurityError::parameter(
                "bath_green",
                format!(
                    "expected {} Matsubara values, got {}",
                    grid.n_max(),
                    bath_green.len()
                ),
            ));
        }
        let mut diagram = vec![Complex::new(0.0, 0.0); grid.n_max()];
        if interaction > 0.0 {
            let h = grid.beta() / self.n_tau as f64;
            let cubed = green_on_midpoints(grid, bath_green, self.n_tau)?;
            for (n, target) in diagram.iter_mut().enumerate() {
                let omega = grid.omega(n);
                let mut acc = Complex::new(0.0, 0.0);
                for (j, &value) in cubed.iter().enumerate() {
                    let (sin, cos) = (omega * (j as f64 + 0.5) * h).sin_cos();
                    acc += Complex::new(cos, sin) * (h * value * value * value);
                }
                *target = acc * (interaction * interaction);
            }
        }
        // The Hartree shift of the spin-sigma self-energy is
        // `U <n_{-sigma}> = U <n>`, with `<n>` the per-spin occupancy of the
        // *interacting* impurity. That occupancy is itself a functional of
        // `Sigma`, through the Dyson equation, so it is resolved here by a
        // damped scalar fixed-point iteration; the cavity occupancy is only
        // the starting guess. Using the cavity value instead would drive the
        // shift to zero in the atomic limit, where the cavity density vanishes
        // while the local density is one half per spin.
        let mut shift = if self.hartree {
            interaction * occupancy(grid, bath_green)
        } else {
            0.0
        };
        if self.hartree && interaction > 0.0 {
            for _ in 0..32 {
                let local: Vec<Complex<f64>> = bath_green
                    .iter()
                    .zip(diagram.iter())
                    .map(|(&cavity, &value)| {
                        let inverse =
                            Complex::new(1.0, 0.0) / cavity - (value + Complex::new(shift, 0.0));
                        Complex::new(1.0, 0.0) / inverse
                    })
                    .collect();
                let target = interaction * occupancy(grid, &local);
                if (target - shift).abs() < 1e-14 {
                    shift = target;
                    break;
                }
                shift = 0.5 * (shift + target);
            }
        }
        Ok(diagram
            .into_iter()
            .map(|value| value + Complex::new(shift, 0.0))
            .collect())
    }
}

/// Exact Hubbard-atom solver: the `t -> 0` limit of the impurity problem.
///
/// With `Delta = 0` the cavity Green's function is `1/(i omega_n + mu)`
/// whatever `Sigma` is, so the loop that uses this solver is the atomic limit
/// and its converged self-energy is the exact one. The atom has the four
/// states `|0>`, `|sigma>`, `|up down>` with energies `0`, `-mu`, `U - 2 mu`;
/// summing the two Lehmann pairs gives
///
/// ```text
/// G_at(i omega_n) = (w0 + w1)/(i omega_n + mu) + (w1 + w2)/(i omega_n + mu - U)
/// ```
///
/// with the Boltzmann weights `w0 = 1/Z`, `w1 = exp(beta mu)/Z`,
/// `w2 = exp(-beta (U - 2 mu))/Z` and `Z = 1 + 2 exp(beta mu) + exp(-beta (U - 2 mu))`.
/// The self-energy follows from `Sigma = i omega_n + mu - 1/G_at`, and the
/// exact observables are `<n> = w1 + w2` and `<n_up n_down> = w2`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HubbardAtomSolver {
    last_double_occupancy: Option<f64>,
}

impl HubbardAtomSolver {
    /// Build a stateless-before-use solver.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Exact Matsubara Green's function of the atom.
    ///
    /// # Errors
    ///
    /// Rejects a combination of `beta`, `mu` and `U` whose Boltzmann weights
    /// overflow a double (`beta * max(|mu|, |U - 2 mu|) > 700`).
    pub fn green_function(
        grid: &MatsubaraGrid,
        interaction: f64,
        mu: f64,
    ) -> Result<Vec<Complex<f64>>, ImpurityError> {
        let (w0, w1, w2) = Self::weights(grid.beta(), interaction, mu)?;
        Ok((0..grid.n_max())
            .map(|n| {
                let z = Complex::new(mu, grid.omega(n));
                Complex::new(w0 + w1, 0.0) / z
                    + Complex::new(w1 + w2, 0.0) / (z - Complex::new(interaction, 0.0))
            })
            .collect())
    }

    /// Exact occupancy `<n>` per spin.
    ///
    /// # Errors
    ///
    /// Same domain as [`HubbardAtomSolver::green_function`].
    pub fn occupancy(beta: f64, interaction: f64, mu: f64) -> Result<f64, ImpurityError> {
        let (_, w1, w2) = Self::weights(beta, interaction, mu)?;
        Ok(w1 + w2)
    }

    /// Exact double occupancy `<n_up n_down> = w2`.
    ///
    /// # Errors
    ///
    /// Same domain as [`HubbardAtomSolver::green_function`].
    pub fn double_occupancy(beta: f64, interaction: f64, mu: f64) -> Result<f64, ImpurityError> {
        let (_, _, w2) = Self::weights(beta, interaction, mu)?;
        Ok(w2)
    }

    /// Boltzmann weights `(w0, w1, w2)`, scaled by the largest one.
    fn weights(beta: f64, interaction: f64, mu: f64) -> Result<(f64, f64, f64), ImpurityError> {
        let single = beta * mu;
        let double = -beta * (interaction - 2.0 * mu);
        if !single.is_finite()
            || !double.is_finite()
            || single.abs() > 700.0
            || double.abs() > 700.0
        {
            return Err(ImpurityError::parameter(
                "mu",
                "Boltzmann weights overflow for this (beta, U, mu) combination",
            ));
        }
        let a = single.exp();
        let b = double.exp();
        let z = 1.0 + 2.0 * a + b;
        if !z.is_finite() || z <= 0.0 {
            return Err(ImpurityError::parameter(
                "mu",
                "atomic partition function is not finite",
            ));
        }
        Ok((1.0 / z, a / z, b / z))
    }
}

impl ImpuritySolver for HubbardAtomSolver {
    fn self_energy(
        &mut self,
        grid: &MatsubaraGrid,
        interaction: f64,
        chemical_potential: f64,
        bath_green: &[Complex<f64>],
    ) -> Result<Vec<Complex<f64>>, ImpurityError> {
        if bath_green.len() != grid.n_max() {
            return Err(ImpurityError::parameter(
                "bath_green",
                format!(
                    "expected {} Matsubara values, got {}",
                    grid.n_max(),
                    bath_green.len()
                ),
            ));
        }
        let atom = Self::green_function(grid, interaction, chemical_potential)?;
        self.last_double_occupancy =
            Some(Self::weights(grid.beta(), interaction, chemical_potential)?.2);
        let mut self_energy = Vec::with_capacity(grid.n_max());
        for (n, &g) in atom.iter().enumerate() {
            let z = Complex::new(chemical_potential, grid.omega(n));
            self_energy.push(z - Complex::new(1.0, 0.0) / g);
        }
        Ok(self_energy)
    }

    fn double_occupancy(&self) -> Option<f64> {
        self.last_double_occupancy
    }
}

/// CT-INT impurity solver (`CtiGeneral`) wired into the DMFT loop.
///
/// Each call to [`ImpuritySolver::self_energy`] tabulates `G0(tau)` from the
/// cavity Green's function, hands it to a fresh [`CtiGeneral`], thermalises,
/// measures `G_loc(tau)` on the same time grid, transforms back to Matsubara
/// frequencies, and inverts the Dyson equation
///
/// ```text
/// Sigma(i omega_n) = G0(i omega_n)^-1 - G_loc(i omega_n)^-1.
/// ```
///
/// Two numerical caveats are handled explicitly:
///
/// * The CT-INT estimator at `tau = 0` returns `G(0^-) = <n>`; the sample is
///   shifted by `-1` onto the smooth branch before the Fourier transform.
/// * The Monte Carlo `G_loc(tau)` is smooth but noisy, and `G_loc^-1` in the
///   Dyson equation amplifies the high-frequency noise. Above
///   `n_max / 2` the self-energy is therefore continued as
///   `Sigma(i omega_n) = U <n> + c / (i omega_n)`: a constant Hartree part
///   plus the leading `1/(i omega_n)` term. Only the amplitude `c` is taken
///   from the data, at the last measured point, so the continuation cannot
///   extrapolate noise. The measure is still the full Matsubara window, so
///   `Tr[Sigma G]` remains well defined.
///
/// The solver owns its RNG, so two loops with the same seed and the same
/// parameters produce identical results.
pub struct CtiDmftSolver {
    n_tau: usize,
    proposals_per_sweep: usize,
    thermalization_sweeps: usize,
    measurement_sweeps: usize,
    rng: Xoshiro256PlusPlus,
    last_double_occupancy: Option<f64>,
    last_sign: f64,
}

impl std::fmt::Debug for CtiDmftSolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CtiDmftSolver")
            .field("n_tau", &self.n_tau)
            .field("proposals_per_sweep", &self.proposals_per_sweep)
            .field("thermalization_sweeps", &self.thermalization_sweeps)
            .field("measurement_sweeps", &self.measurement_sweeps)
            .field("last_sign", &self.last_sign)
            .finish_non_exhaustive()
    }
}

impl CtiDmftSolver {
    /// Build a solver.
    ///
    /// * `seed` — RNG seed; two solvers with the same seed and parameters
    ///   reproduce each other exactly.
    /// * `n_tau` — imaginary-time intervals used both for `G0(tau)` and for the
    ///   measurement of `G_loc(tau)`.
    /// * `proposals_per_sweep` — CT-INT update attempts per sweep (the
    ///   interaction-expansion order sets the cost per sweep, not this count).
    /// * `thermalization_sweeps` — discarded sweeps before measuring.
    /// * `measurement_sweeps` — measured sweeps, one `G_loc(tau)` per sweep.
    ///
    /// # Errors
    ///
    /// `n_tau`, `proposals_per_sweep` and `measurement_sweeps` must be positive.
    pub fn new(
        seed: u64,
        n_tau: usize,
        proposals_per_sweep: usize,
        thermalization_sweeps: usize,
        measurement_sweeps: usize,
    ) -> Result<Self, ImpurityError> {
        if n_tau == 0 {
            return Err(ImpurityError::parameter(
                "n_tau",
                "need at least one imaginary-time interval",
            ));
        }
        if proposals_per_sweep == 0 {
            return Err(ImpurityError::parameter(
                "proposals_per_sweep",
                "need at least one update proposal per sweep",
            ));
        }
        if measurement_sweeps == 0 {
            return Err(ImpurityError::parameter(
                "measurement_sweeps",
                "need at least one measurement sweep",
            ));
        }
        Ok(Self {
            n_tau,
            proposals_per_sweep,
            thermalization_sweeps,
            measurement_sweeps,
            rng: Xoshiro256PlusPlus::seed_from_u64(seed),
            last_double_occupancy: None,
            last_sign: 1.0,
        })
    }

    /// Set the number of discarded thermalisation sweeps.
    #[must_use]
    pub fn with_thermalization(mut self, sweeps: usize) -> Self {
        self.thermalization_sweeps = sweeps;
        self
    }

    /// Average CT-INT sign of the most recent measurement.
    pub fn last_sign(&self) -> f64 {
        self.last_sign
    }

    /// Measured double occupancy of the most recent call, if any.
    pub fn measured_double_occupancy(&self) -> Option<f64> {
        self.last_double_occupancy
    }
}

impl ImpuritySolver for CtiDmftSolver {
    fn self_energy(
        &mut self,
        grid: &MatsubaraGrid,
        interaction: f64,
        _chemical_potential: f64,
        bath_green: &[Complex<f64>],
    ) -> Result<Vec<Complex<f64>>, ImpurityError> {
        if !interaction.is_finite() || interaction <= 0.0 {
            return Err(ImpurityError::parameter(
                "interaction",
                "CT-INT needs U > 0",
            ));
        }
        if bath_green.len() != grid.n_max() {
            return Err(ImpurityError::parameter(
                "bath_green",
                format!(
                    "expected {} Matsubara values, got {}",
                    grid.n_max(),
                    bath_green.len()
                ),
            ));
        }
        let bath = TabulatedGreen::from_matsubara(grid, bath_green, self.n_tau)?;
        let taus = bath.tau_points();
        let mut sampler = CtiGeneral::new(bath, interaction, self.proposals_per_sweep)?;
        for _ in 0..self.thermalization_sweeps {
            sampler.sweep(&mut self.rng);
        }
        let mut green = vec![0.0; taus.len()];
        let mut sign_total = 0.0;
        let mut occupancy_total = 0.0;
        for _ in 0..self.measurement_sweeps {
            sampler.sweep(&mut self.rng);
            let sign = sampler.sign();
            let sample = sampler.green_function_grid(&taus).map_err(|error| {
                ImpurityError::InvalidConfiguration(format!(
                    "CT-INT Green's function estimator failed: {error}"
                ))
            })?;
            for (accumulated, value) in green.iter_mut().zip(sample) {
                *accumulated += sign * value;
            }
            sign_total += sign;
            // The expansion order is the derivative `-U d ln Z / d U`, so the
            // sign-weighted series of `k / (beta U)` carries the opposite
            // sign; this is the `CtiDoubleOccupancySigned` convention of
            // `mc.rs`, which the CT-INT reference tests follow as well.
            occupancy_total += -sign * sampler.double_occupancy();
        }
        if sign_total.abs() < 1e-6 {
            return Err(ImpurityError::InvalidConfiguration(format!(
                "CT-INT average sign vanished ({sign_total} over {} sweeps)",
                self.measurement_sweeps
            )));
        }
        for value in &mut green {
            *value /= sign_total;
        }
        self.last_sign = sign_total / self.measurement_sweeps as f64;
        self.last_double_occupancy = Some(occupancy_total / sign_total);
        // The tau = 0 estimator is G(0^-) = <n>; move it onto the smooth branch.
        green[0] -= 1.0;
        let measured = green_to_matsubara(grid, &green)?;
        let measured_occupancy = occupancy(grid, &measured);
        let hartree = interaction * measured_occupancy;
        let n_use = (grid.n_max() / 2).max(1);
        let mut self_energy = Vec::with_capacity(grid.n_max());
        for (n, &bath_value) in bath_green.iter().enumerate().take(n_use) {
            if bath_value.norm() < 1e-14 || measured[n].norm() < 1e-14 {
                return Err(ImpurityError::InvalidConfiguration(format!(
                    "Dyson equation is singular at frequency {n}"
                )));
            }
            self_energy
                .push(Complex::new(1.0, 0.0) / bath_value - Complex::new(1.0, 0.0) / measured[n]);
        }
        // High-frequency tail: the exact Sigma has a constant Hartree part plus
        // a 1/(i omega_n) term; fix the coefficient at the last measured point.
        let tail = (self_energy[n_use - 1] - Complex::new(hartree, 0.0))
            * imaginary(grid.omega(n_use - 1));
        for n in n_use..grid.n_max() {
            self_energy.push(Complex::new(hartree, 0.0) + tail / imaginary(grid.omega(n)));
        }
        Ok(self_energy)
    }

    fn double_occupancy(&self) -> Option<f64> {
        self.last_double_occupancy
    }
}

/// Everything the DMFT loop needs except the impurity solver.
///
/// Built with [`DmftConfig::new`] for the [`BetheLattice`] or with
/// [`DmftConfig::from_lattice`] for any other [`LatticeModel`], then refined
/// with the chained setters; the defaults (`n_max = 128`, mixing `0.5`,
/// tolerance `1e-10`, at most `500` iterations) are chosen for the Bethe
/// lattice at `beta / t` of order ten with the deterministic solvers in this
/// module.
#[derive(Debug, Clone, PartialEq)]
pub struct DmftConfig<L: LatticeModel = BetheLattice> {
    lattice: L,
    beta: f64,
    interaction: f64,
    chemical_potential: f64,
    mixing: f64,
    tolerance: f64,
    max_iterations: usize,
    n_max: usize,
    initial_hybridization: Option<Vec<Complex<f64>>>,
}

impl DmftConfig<BetheLattice> {
    /// Build a configuration for the Bethe lattice.
    ///
    /// # Errors
    ///
    /// `beta` and `half_bandwidth` must be positive and finite, and
    /// `interaction` must be non-negative and finite.
    pub fn new(
        beta: f64,
        half_bandwidth: f64,
        interaction: f64,
        chemical_potential: f64,
    ) -> Result<Self, ImpurityError> {
        let lattice = BetheLattice::new(half_bandwidth)?;
        Self::from_lattice(lattice, beta, interaction, chemical_potential)
    }
}

impl<L: LatticeModel> DmftConfig<L> {
    /// Build a configuration for an arbitrary [`LatticeModel`].
    ///
    /// # Errors
    ///
    /// `beta` must be positive and finite, `interaction` must be non-negative
    /// and finite, and `chemical_potential` must be finite.
    pub fn from_lattice(
        lattice: L,
        beta: f64,
        interaction: f64,
        chemical_potential: f64,
    ) -> Result<Self, ImpurityError> {
        if !chemical_potential.is_finite() {
            return Err(ImpurityError::parameter(
                "chemical_potential",
                "must be finite",
            ));
        }
        if !interaction.is_finite() || interaction < 0.0 {
            return Err(ImpurityError::parameter(
                "interaction",
                "must be non-negative and finite",
            ));
        }
        Ok(Self {
            lattice,
            beta: MatsubaraGrid::new(beta, 1)?.beta(),
            interaction,
            chemical_potential,
            mixing: 0.5,
            tolerance: 1e-10,
            max_iterations: 500,
            n_max: 128,
            initial_hybridization: None,
        })
    }

    /// Half filling: `mu = U / 2` at particle-hole symmetry.
    #[must_use]
    pub fn half_filling(mut self) -> Self {
        self.chemical_potential = 0.5 * self.interaction;
        self
    }

    /// Number of Matsubara frequencies kept.
    #[must_use]
    pub fn with_grid(mut self, n_max: usize) -> Self {
        self.n_max = n_max.max(1);
        self
    }

    /// Linear mixing parameter `alpha` in
    /// `Sigma <- (1 - alpha) Sigma + alpha solver[G0]`, in `(0, 1]`.
    ///
    /// # Errors
    ///
    /// Rejects values outside `(0, 1]`.
    pub fn with_mixing(mut self, mixing: f64) -> Result<Self, ImpurityError> {
        if !mixing.is_finite() || mixing <= 0.0 || mixing > 1.0 {
            return Err(ImpurityError::parameter(
                "mixing",
                "linear mixing must lie in (0, 1]",
            ));
        }
        self.mixing = mixing;
        Ok(self)
    }

    /// Convergence threshold on `max_n |Delta Sigma(i omega_n)|`.
    ///
    /// # Errors
    ///
    /// Rejects non-positive or non-finite thresholds.
    pub fn with_tolerance(mut self, tolerance: f64) -> Result<Self, ImpurityError> {
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(ImpurityError::parameter(
                "tolerance",
                "convergence threshold must be positive and finite",
            ));
        }
        self.tolerance = tolerance;
        Ok(self)
    }

    /// Hard iteration cap.
    #[must_use]
    pub fn with_max_iterations(mut self, iterations: usize) -> Self {
        self.max_iterations = iterations.max(1);
        self
    }

    /// Start the loop from a given hybridization instead of the `U = 0` fixed
    /// point (`Delta = z - 1 / H(z)`).
    ///
    /// Passing the zero vector is the "atomic" start: no bath at all, which is
    /// the conventional warm start and makes the first iterations visible in
    /// the residual history.
    ///
    /// # Errors
    ///
    /// `hybridization` must have `n_max` entries and all of them must be
    /// finite; the length is checked here, so call [`DmftConfig::with_grid`]
    /// before this setter.
    pub fn with_initial_hybridization(
        mut self,
        hybridization: Vec<Complex<f64>>,
    ) -> Result<Self, ImpurityError> {
        if hybridization.len() != self.n_max {
            return Err(ImpurityError::parameter(
                "initial_hybridization",
                format!(
                    "expected {} entries, got {}",
                    self.n_max,
                    hybridization.len()
                ),
            ));
        }
        if hybridization
            .iter()
            .any(|value| !value.re.is_finite() || !value.im.is_finite())
        {
            return Err(ImpurityError::parameter(
                "initial_hybridization",
                "every entry must be finite",
            ));
        }
        self.initial_hybridization = Some(hybridization);
        Ok(self)
    }

    /// Lattice definition.
    pub fn lattice(&self) -> &L {
        &self.lattice
    }

    /// Inverse temperature.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Interaction strength `U`.
    pub fn interaction(&self) -> f64 {
        self.interaction
    }

    /// Chemical potential `mu`.
    pub fn chemical_potential(&self) -> f64 {
        self.chemical_potential
    }

    /// Linear mixing parameter.
    pub fn mixing(&self) -> f64 {
        self.mixing
    }

    /// Convergence threshold.
    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// Iteration cap.
    pub fn max_iterations(&self) -> usize {
        self.max_iterations
    }

    /// Number of Matsubara frequencies.
    pub fn n_max(&self) -> usize {
        self.n_max
    }

    /// Matsubara grid implied by `beta` and `n_max`.
    ///
    /// # Errors
    ///
    /// Only if the configuration was corrupted after construction.
    pub fn grid(&self) -> Result<MatsubaraGrid, ImpurityError> {
        MatsubaraGrid::new(self.beta, self.n_max)
    }
}

/// Converged (or capped) DMFT solution and its iteration history.
#[derive(Debug, Clone, PartialEq)]
pub struct DmftReport<L: LatticeModel = BetheLattice> {
    /// Frequency grid the solution lives on.
    pub grid: MatsubaraGrid,
    /// Lattice definition.
    pub lattice: L,
    /// Interaction strength.
    pub interaction: f64,
    /// Chemical potential.
    pub chemical_potential: f64,
    /// Type name of the solver that produced the last `Sigma`.
    pub solver: &'static str,
    /// Impurity self-energy `Sigma(i omega_n)`.
    pub self_energy: Vec<Complex<f64>>,
    /// Hybridization function `Delta(i omega_n)` (for the Bethe lattice
    /// `t^2 G_loc`; in general `Z - 1 / H(Z)`).
    pub hybridization: Vec<Complex<f64>>,
    /// `max_n |G_loc(i omega_n) - G_loc^previous(i omega_n)|` after each
    /// iteration. The first pass has no predecessor, so this holds
    /// `iterations - 1` entries.
    pub residuals: Vec<f64>,
    /// Number of loop passes performed.
    pub iterations: usize,
    /// Whether the last iteration met the tolerance.
    pub converged: bool,
    /// Self-consistent occupancy `<n>` per spin, from `G_loc`.
    pub occupancy: f64,
    /// Self-consistent double occupancy `<n_up n_down>`.
    ///
    /// `Some` when the solver exposes a two-particle estimator
    /// ([`CtiDmftSolver`] measures `order / (beta U)`, which is exact for the
    /// CT-INT configuration being sampled, and [`HubbardAtomSolver`] evaluates
    /// the atomic Boltzmann weight) and at `U = 0`, where the factorization
    /// `<n_up n_down> = <n>^2` is exact (`<n>` per spin). `None` for a solver that supplies
    /// no two-particle observable, such as [`SecondOrderSolver`]: a truncated
    /// one-particle self-energy does not determine it.
    pub double_occupancy: Option<f64>,
}

impl<L: LatticeModel> DmftReport<L> {
    /// Number of loop passes performed (one more than `residuals.len()`).
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Residual of the last iteration (the loop's stopping measure).
    pub fn final_residual(&self) -> f64 {
        self.residuals.last().copied().unwrap_or(f64::INFINITY)
    }

    /// Cavity Green's function `G0 = 1/(i omega_n + mu - Delta)`.
    pub fn bath_green_function(&self) -> Vec<Complex<f64>> {
        (0..self.grid.n_max())
            .map(|n| {
                let z = Complex::new(self.chemical_potential, self.grid.omega(n));
                Complex::new(1.0, 0.0) / (z - self.hybridization[n])
            })
            .collect()
    }

    /// Local Green's function `G_loc = 1/(i omega_n + mu - Delta - Sigma)`.
    pub fn local_green_function(&self) -> Vec<Complex<f64>> {
        (0..self.grid.n_max())
            .map(|n| {
                let z = Complex::new(self.chemical_potential, self.grid.omega(n));
                Complex::new(1.0, 0.0) / (z - self.hybridization[n] - self.self_energy[n])
            })
            .collect()
    }
}

/// Run the DMFT self-consistency loop.
///
/// The starting point is the non-interacting fixed point (`Sigma = 0`,
/// `Delta = z - 1 / H(z)`; for the Bethe lattice `t^2 g_bethe`), or whatever
/// [`DmftConfig::with_initial_hybridization`] supplies. Each iteration then
///
/// 1. forms the cavity Green's function `G0 = 1/(i omega_n + mu - Delta)`,
/// 2. calls the solver for a new self-energy,
/// 3. mixes it linearly into the running `Sigma`,
/// 4. updates `G_loc = 1/(i omega_n + mu - Delta - Sigma)` and closes the loop
///    with [`LatticeModel::hybridization_from_local`] (`Delta = t^2 G_loc` for
///    the Bethe lattice, `Delta = Z - 1 / H(Z)` by default),
/// 5. records `max_n |Delta Sigma(i omega_n)|` and stops below the tolerance.
///
/// # Errors
///
/// Propagates solver failures, and rejects a grid that a solver reports as
/// inconsistent. A loop that exhausts `max_iterations` is *not* an error: the
/// report carries `converged = false` and the residual history so the caller
/// can judge it.
pub fn solve<S: ImpuritySolver, L: LatticeModel>(
    config: &DmftConfig<L>,
    solver: &mut S,
) -> Result<DmftReport<L>, ImpurityError> {
    let grid = config.grid()?;
    let n_max = grid.n_max();
    let mu = config.chemical_potential;
    let interaction = config.interaction;
    let mut hybridization = match &config.initial_hybridization {
        Some(initial) => initial.clone(),
        None => config.lattice.noninteracting_hybridization(&grid, mu),
    };
    let mut self_energy = vec![Complex::new(0.0, 0.0); n_max];
    let mut previous_local: Option<Vec<Complex<f64>>> = None;
    let mut residuals = Vec::with_capacity(config.max_iterations);
    let mut iterations = 0usize;
    let mut converged = false;
    for _ in 0..config.max_iterations {
        let bath: Vec<Complex<f64>> = (0..n_max)
            .map(|n| {
                let z = Complex::new(mu, grid.omega(n));
                Complex::new(1.0, 0.0) / (z - hybridization[n])
            })
            .collect();
        let candidate = solver.self_energy(&grid, interaction, mu, &bath)?;
        if candidate.len() != n_max {
            return Err(ImpurityError::InvalidConfiguration(format!(
                "solver returned {} self-energy values for a grid of {n_max}",
                candidate.len()
            )));
        }
        for (current, &new) in self_energy.iter_mut().zip(candidate.iter()) {
            *current = *current * (1.0 - config.mixing) + new * config.mixing;
        }
        let local: Vec<Complex<f64>> = (0..n_max)
            .map(|n| {
                let z = Complex::new(mu, grid.omega(n));
                Complex::new(1.0, 0.0) / (z - hybridization[n] - self_energy[n])
            })
            .collect();
        for (n, slot) in hybridization.iter_mut().enumerate() {
            let z = Complex::new(mu, grid.omega(n));
            *slot = config
                .lattice
                .hybridization_from_local(z, self_energy[n], local[n]);
        }
        iterations += 1;
        // The residual is the distance between two images of the
        // fixed-point map, so the first pass cannot produce one.
        if let Some(previous) = &previous_local {
            let residual = previous
                .iter()
                .zip(local.iter())
                .map(|(old, new)| (new - old).norm())
                .fold(0.0_f64, f64::max);
            residuals.push(residual);
            if residual < config.tolerance {
                converged = true;
                break;
            }
        }
        previous_local = Some(local);
    }
    let report = DmftReport {
        grid,
        lattice: config.lattice.clone(),
        interaction,
        chemical_potential: mu,
        solver: std::any::type_name::<S>(),
        self_energy,
        hybridization,
        residuals,
        iterations,
        converged,
        occupancy: 0.0,
        double_occupancy: None,
    };
    let local = report.local_green_function();
    let density = occupancy(&grid, &local);
    let double = solver
        .double_occupancy()
        .or_else(|| (interaction == 0.0).then_some(density * density));
    Ok(DmftReport {
        occupancy: density,
        double_occupancy: double,
        ..report
    })
}
