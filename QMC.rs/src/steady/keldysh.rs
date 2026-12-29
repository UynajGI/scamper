//! Keldysh real-time weak-coupling CT-QMC for the single-orbital Anderson model.
//!
//! This module implements a continuous-time interaction-expansion (CT-INT)
//! Monte Carlo solver whose expansion is carried out *on the closed Keldysh
//! contour*, so that the sampled object is a genuine real-time, non-equilibrium
//! Green function rather than a Matsubara correlator. It complements
//! [`super::inchworm`], which is a deterministic skeleton for the same model:
//! here the vertex sum is sampled stochastically, and the anchor used to
//! validate it is an independent exact diagonalisation of the same truncated
//! Hamiltonian (see [`exact_reference`]).
//!
//! # 1. Contour and sign conventions
//!
//! The contour is the closed Schwinger-Keldysh contour with a Matsubara tail,
//! parametrised by `s in [0, L]` with `L = 2 T_max + beta`:
//!
//! ```text
//! s in [0, T_max]        z(s) = s            forward branch   (dz/ds = +1)
//! s in (T_max, 2 T_max]  z(s) = 2 T_max - s   backward branch  (dz/ds = -1)
//! s in (2 T_max, L]      z(s) = -i (s - 2 T_max)  Matsubara tail (dz/ds = -i)
//! ```
//!
//! Contour order is *increasing `s`*: the operator with the larger `s` stands
//! further to the left in the `T_C` product. Ties are resolved in favour of the
//! later point (`z_i` is infinitesimally later than `z_j` when `s_i == s_j`),
//! which produces the `0^-` (equal-time) limit `G(0^-) = n` of the equilibrium
//! Green function. Because the contour is *closed*, the forward and backward
//! branches cancel in the partition function, `Z_K = Tr e^{-beta H}` exactly
//! (not merely to some order in `U`); that identity is what makes the
//! non-perturbative exact anchor below meaningful.
//!
//! The contour-ordered ("causal") Green function is, following Erpenbeck, Gull
//! and Cohen, "Quantum Monte Carlo Method in the Steady State",
//! [local copy](../../../../docs/ref/md/monte-carlo/Erpenbeck%20Gull%20Cohen%20-%202023%20-%20Quantum%20monte%20carlo%20method%20in%20the%20steady%20state.md)
//! line 53,
//!
//! ```text
//! G^r(dt) = -i theta(dt) <{ d(dt), d^dag(0) }>,   A(eps) = -Im G^r(eps),
//! ```
//!
//! with the two real-time components
//!
//! ```text
//! G^<(t) =  i <d^dag(0) d(t)>,        G^>(t) = -i <d(t) d^dag(0)>,
//! G^r(t) = theta(t) [G^>(t) - G^<(t)].
//! ```
//!
//! The single object this module samples is the contour Green function
//! counted *without* the `-i`, i.e.
//!
//! ```text
//! G_C(z, z') = -<T_C d(z) d^dag(z')>_0 .
//! ```
//!
//! This kernel directly continues the conventional Matsubara function
//! `G(tau) = -<T_tau d(tau) d^dag(0)>_0` (its restriction to the Matsubara tail
//! reproduces `G^0(tau_i - tau_j)`). This choice is forced: the `-i` prefactor
//! is *not* uniform across the branches, so it must live in the estimators, not
//! in the determinant kernel. With `G_C` as the kernel the `k = 1` weight on a
//! purely imaginary contour is `(-U) det D`, matching the textbook CT-INT
//! series exactly.
//!
//! For the truncated model used here the single-particle spectrum is discrete,
//! so all correlators are quasi-periodic rather than decaying. "Steady state"
//! therefore means the exact thermal correlator of the truncated
//! impurity-plus-bath model, i.e. the `t -> infinity` limit of the coupled
//! system at fixed finite bath, and *not* a damped long-time limit.
//!
//! # 2. Expansion, order and vertex weight
//!
//! The interaction is expanded in `U` on the contour,
//! `exp(-i int_C dz U n_up(z) n_dn(z))`, in the standard CT-INT manner
//! (Gull, Millis, Lichtenstein, Troyer, "Continuous-time Monte Carlo methods
//! for quantum impurity models",
//! [local copy](../../../../docs/ref/md/monte-carlo/Gull%20%E7%AD%89%20-%202011%20-%20Continuous-time%20monte%20carlo%20methods%20for%20quantum%20impurity%20models.md)
//! Sec. III.A, Eqs. (46)-(51)). The derivation carried out here is the direct
//! contour continuation of Eqs. (48)-(51); the corpus contains no published
//! Keldysh-contour version of the weight, so it is derived here and anchored
//! numerically.
//!
//! For a configuration of `k` vertices at contour parameters
//! `s_1, ..., s_k` the weight is
//!
//! ```text
//! w(C) = (1/k!) prod_j [ -i U J(s_j) ]  det D_up det D_dn ,
//! D_sigma[i][j] = G_C(z(s_i), z(s_j)) ,
//! J(s) = dz/ds in { +1, -1, -i } .
//! ```
//!
//! Two structural facts are worth spelling out:
//!
//! * The vertex factor is `-i U J(s)` where `J(s)` is the Jacobian of the
//!   contour parametrisation. On the Matsubara tail `J = -i`, so the factor is
//!   `-U` and the series collapses to `sum_k (-U)^k / k! int prod det D`, i.e.
//!   Eq. (51) of the review, verbatim. On the forward/backward branches
//!   `J = +-1`, so those vertices are *imaginary*: this is the structural
//!   origin of the dynamical sign problem discussed in Sec. 7.
//! * For a spin-degenerate model with real hybridisation, `D_up = D_dn`
//!   identically, so the product is `(det D)^2` and only one `k x k` matrix is
//!   built per configuration.
//!
//! The kernel itself is obtained in closed form. Diagonalising the
//! `(L + 1) x (L + 1)` single-particle problem (impurity plus `L` bath levels)
//! gives eigenvalues `Lambda_k` with impurity amplitudes `u_k` (`sum_k
//! |u_k|^2 = 1`) and Fermi factors `f_k = 1/(1 + e^{beta Lambda_k})`, whence
//!
//! ```text
//! G_C(z, z') = sum_k |u_k|^2 e^{-i Lambda_k (z - z')} x
//!              [ +f_k      if s < s'   (z earlier on the contour)
//!                -(1 - f_k) if s > s' ] .
//! ```
//!
//! Every contraction reduces to a physical expectation value (`s < s'` gives
//! `+<d^dag(z')d(z)>`, `s > s'` gives `-<d(z)d^dag(z')>`), and the restriction
//! to the Matsubara tail is antiperiodic, `G_C(tau + beta) = -G_C(tau)`, as it
//! must be. No quadrature or frequency transform is involved.
//!
//! # 3. Determinants and updates
//!
//! The sampler works in the ordered-set representation: the `1/k!` in the
//! weight is cancelled by the `k!` orderings of an unordered vertex set, so a
//! configuration is a list of contour parameters in *arbitrary* order and the
//! weight carries no `1/k!`. Three Metropolis moves are used, all of them
//! evaluated by rebuilding the weight from scratch (`k` is small):
//!
//! ```text
//! insert: pick s uniform in [0, L];      accept = |w_new/w_old| L/(k+1)
//! remove: pick a stored vertex uniformly; accept = |w_new/w_old| (k+1)/L... see below
//! shift:  pick a stored vertex, draw a fresh s;  accept = |w_new/w_old|
//! ```
//!
//! (The removal probability is `|w_{k-1}/w_k| k/L` from detailed balance with
//! the insertion above.) Sampling is performed on `|w|`, and the complex phase
//! is carried through the estimators as a reweighting factor (Sec. 5).
//!
//! # 4. Green-function estimators
//!
//! Inserting `d(z)` and `d^dag(z')` into the trace and using Wick's theorem
//! gives the extended-determinant ratio
//!
//! ```text
//! F(z,z') = G_C(z,z') - sum_ij G_C(z,z_i) M_ij G_C(z_j,z')
//! ```
//!
//! Here M is the inverse vertex matrix. Both external operators are appended
//! in the same determinant slot (Gull et al., Eq. 60). Contour ordering is
//! already encoded by each contraction. Crossing a density moves an operator
//! past two fermions and produces no additional sign.
//!
//! With a forward origin s_0 and its return point s_b = 2 T_max - s_0,
//! the phase-weighted observables use the following per-configuration values.
//!
//! ```text
//! G^<(dt) = i F(s_0 + dt, s_b)     (dt > 0),   G^<(0) = i n,
//! G^>(dt) = i F(s_0 + dt, s_0)     (dt > 0),
//! G^>(0)  = i (n - 1) = -i (1 - n)   (the 0^- side of the jump),
//! n       = F(s_0, s_0) .
//! ```
//!
//! `G^<` and `G^>` are *not* conjugates of one another: `G^>` inserts `d^dag`
//! first, so it carries the complementary statistical weight `1 - f`. The
//! internal consistency check that needs no exact reference is the equal-time
//! anticommutator `{d, d^dag} = 1`, i.e. `G^<(0) + G^>(0) = i (2 n - 1)` and
//! `G^<(0) - G^>(0) = i`.
//!
//! # 5. Sampling and phase bookkeeping
//!
//! With `sign(w) = w/|w|`, the estimator of an observable `O` in the `|w|`
//! ensemble is
//!
//! ```text
//! <O> = sum_samples sign(w) O / sum_samples sign(w),
//! ```
//!
//! and the mean phase `|sum sign(w)| / N` is reported as a quality diagnostic.
//! When it drops towards zero the reweighting becomes unusable: the error bars
//! then underestimate the true uncertainty, and the honest statement is that
//! the parameter range is out of reach (see Sec. 7).
//!
//! # 6. Error estimation
//!
//! When a real-time vertex is present, flipping the latest one preserves
//! the vertex matrix and reverses the phase. For configurations C and C'
//! related by this flip, the numerator is `phase(C) * (F(C) - F(C')) / 2`
//! and the paired denominator is zero. Pure Matsubara configurations use
//! `phase(C) * F(C)` and `phase(C)`. The raw phase remains a diagnostic.
//!
//! Divide the total numerator by the total paired denominator to obtain R.
//! For each component of `d_b = (N_b - R P_b) / sum(P_b)`, the linearised
//! variance is `N/(B-1) * sum(d_b^2 / n_b)` for B bins of lengths n_b
//! totalling N measurements. This assumes a common variance per sample. Bins
//! should exceed the autocorrelation time. At least two nonempty bins
//! are required to estimate the error.
//!
//! # 7. Known limitations
//!
//! * **Dynamical sign problem.** Real-branch vertices carry `+-i U`, so the
//!   weight is complex and the average phase decays with `U`, with `T_max`, and
//!   with the number of real-branch vertices. This is intrinsic to a direct
//!   real-time expansion and is *not* mitigated here (no inchworm
//!   resummation, no "bold" sampling). The reachable window is small `U` and
//!   modest `T_max`; the reported mean phase makes the boundary visible.
//! * **Trivial sign problem.** As in Eq. (51), `(-U)^k` is not
//!   sign-problem-free for repulsive `U` on the Matsubara tail; it is absorbed
//!   into the same phase diagnostic.
//! * **Truncated bath.** The bath is a finite set of orbitals with an
//!   arbitrary one-body matrix, so the correlators are quasi-periodic; there is
//!   no decaying steady state and no continuum spectral function. This is
//!   deliberate: it makes an exact diagonalisation
//!   possible, which is the only reason the non-perturbative check exists.
//! * **Measured accuracy against the exact reference.** The `U = 0` sector is
//!   exact: `G^<`, `G^>` and `n` agree with the diagonalisation to `1e-9` and
//!   the mean vertex order is zero, because every vertex carries a factor `U`.
//!   The vertex sector is validated against the same diagonalisation on the
//!   two-level bath of `tests/steady/keldysh.rs` (`V = 0.8`,
//!   `epsilon_0 = -0.3`, `beta = 5`, `T_max = 2`): `n = 0.61941` against the
//!   exact `0.61880` at `U = 0.05` (`|d| = 6.1e-4`, below the `1.5e-3`
//!   statistical error, mean phase `0.76`, mean order `0.188`) and
//!   `n = 0.58599` against `0.58203` at `U = 0.20` (`|d| = 4.0e-3`, mean phase
//!   `0.31`, mean order `0.902`), so the equal-time kernel and the occupation
//!   are reproduced within sampling uncertainty. The historical unequal-time
//!   bias and the independent-chain checks are recorded in r4c-time.md.
//! * **Phase window.** On that bath the mean phase is `0.75` at `U = 0.05` and
//!   `0.31` at `U = 0.2`; at `U >= 0.5` it falls below `0.02` and the estimate
//!   is noise. Only `U <= 0.2` sits comfortably inside the window. The phase
//!   also falls when the contour is lengthened (`0.294` at `T_max = 2` against
//!   `0.203` at `T_max = 4` at `U = 0.2`), which is the dynamical sign problem
//!   the deterministic solver avoids.
//! * **Contour insensitivity** is verified at `U = 0.05`: extending `T_max`
//!   from `2` to `4` moves `n` by `3.4e-4` and every `G^<` point by at most
//!   `1.6e-3`, i.e. within the statistical error.

//! * **Cost.** Every update rebuilds the weight, `O(k^3)`, and every measurement
//!   inverts the `k x k` matrix. This is adequate for `k` of order ten and not
//!   for the Kondo regime.
//! * **Spin degeneracy assumed.** The kernel is spin independent, so the two
//!   determinants coincide; a spin-dependent field would need the second
//!   determinant.
//! * **No self-energy, no `G^r` by continuation.** Only `G^<`, `G^>` and `n`
//!   are measured. `G^r` follows algebraically from `G^<` and `G^>`, but the
//!   analytic continuation needed for `A(eps)` is not attempted.

//!
//! # 8. Custom models
//!
//! The bath is *not* restricted to a star of independent levels.
//! [`KeldyshModel::from_matrices`] accepts any real symmetric bath one-body
//! matrix `h` (so bath orbitals may hop among themselves) together with one
//! hybridisation per bath orbital, and diagonalises the resulting
//! `(L + 1) x (L + 1)` non-interacting problem exactly; the kernel, the
//! determinants and the estimators only ever see that diagonalisation.
//! [`BathLevel`] and [`KeldyshModel::new`] remain the ergonomic star-shaped
//! shorthand and are a strict special case of the matrix path.
//!
//! Supported:
//!
//! * one interacting impurity orbital with a local `U n_up n_dn`;
//! * an arbitrary non-interacting, spin-degenerate bath: any real symmetric
//!   `h` and any `V_k`, including bath-bath hopping;
//! * any contour the sampler accepts, and [`exact_reference`] for up to five
//!   bath orbitals (`orbitals() <= 6`), which is the anchor for custom baths.
//!
//! Deliberately **not** supported, and not reachable by passing a bigger
//! matrix:
//!
//! * several interacting impurities or a cluster/non-local interaction: the
//!   determinant structure of Sec. 3 is single-impurity, so a second
//!   interacting orbital needs a different kernel, not a wider bath;
//! * spin-dependent bath one-body terms, a magnetic field or a spin-dependent
//!   impurity level (the kernel is spin independent, so `D_up = D_dn`);
//! * interactions inside the bath (it is free by construction), and
//!   particle-non-conserving or superconducting terms.

mod resummed;

use nalgebra::{Complex, DMatrix};
use rand::RngExt;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use super::SteadyError;

/// Complex scalar used throughout this module.
type C = Complex<f64>;

/// Complex constructor.
fn c(re: f64, im: f64) -> C {
    C::new(re, im)
}

/// Complex exponential `exp(z)`, written out to avoid trait-import churn.
fn cexp(value: C) -> C {
    let magnitude = value.re.exp();
    c(magnitude * value.im.cos(), magnitude * value.im.sin())
}

/// Complex division `numerator / denominator`.
fn cdiv(numerator: C, denominator: C) -> C {
    let scale = denominator.re * denominator.re + denominator.im * denominator.im;
    c(
        (numerator.re * denominator.re + numerator.im * denominator.im) / scale,
        (numerator.im * denominator.re - numerator.re * denominator.im) / scale,
    )
}

/// Squared modulus.
fn csq(value: C) -> f64 {
    value.re * value.re + value.im * value.im
}

/// A single non-interacting bath level.
///
/// The bath is a set of discrete levels `a = 1..L` with energy `eps_a` coupled
/// to the impurity through `V_a (d^dag d_a + h.c.)`. A finite bath is what makes
/// the exact-diagonalisation anchor possible; see the module documentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BathLevel {
    energy: f64,
    coupling: f64,
}

impl BathLevel {
    /// Creates a bath level.
    #[must_use]
    pub fn new(energy: f64, coupling: f64) -> Self {
        Self { energy, coupling }
    }

    /// Level energy `eps_a`.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.energy
    }

    /// Hybridisation amplitude `V_a`.
    #[must_use]
    pub fn coupling(&self) -> f64 {
        self.coupling
    }
}

/// Which piece of the closed Keldysh contour a parameter `s` belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContourBranch {
    /// Forward branch `0 -> T_max`, `s = t`, `dz/ds = +1`.
    Forward,
    /// Backward branch `T_max -> 0`, `s = 2 T_max - t`, `dz/ds = -1`.
    Backward,
    /// Matsubara tail `0 -> -i beta`, `s = 2 T_max + tau`, `dz/ds = -i`.
    Matsubara,
}

/// The closed Keldysh contour `0 -> T_max -> 0 -> -i beta`.
///
/// The contour is the object that ties the real-time expansion together: its
/// closure is what makes `Z_K = Tr e^{-beta H}` exact. See the module
/// documentation for the parametrisation and the ordering convention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeldyshContour {
    max_time: f64,
    beta: f64,
}

impl KeldyshContour {
    /// Builds a contour with `T_max > 0` and `beta > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] for non-finite or
    /// non-positive `max_time`/`beta`.
    pub fn new(max_time: f64, beta: f64) -> Result<Self, SteadyError> {
        if !max_time.is_finite() || max_time <= 0.0 {
            return Err(SteadyError::parameter(
                "max_time",
                "the maximum real time must be finite and positive",
            ));
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(SteadyError::parameter(
                "beta",
                "the inverse temperature must be finite and positive",
            ));
        }
        Ok(Self { max_time, beta })
    }

    /// Maximum real time `T_max`.
    #[must_use]
    pub fn max_time(&self) -> f64 {
        self.max_time
    }

    /// Inverse temperature `beta`.
    #[must_use]
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Total contour length `L = 2 T_max + beta`.
    #[must_use]
    pub fn length(&self) -> f64 {
        2.0 * self.max_time + self.beta
    }

    /// Branch of the parameter `s`.
    #[must_use]
    pub fn branch(&self, s: f64) -> ContourBranch {
        if s <= self.max_time {
            ContourBranch::Forward
        } else if s <= 2.0 * self.max_time {
            ContourBranch::Backward
        } else {
            ContourBranch::Matsubara
        }
    }

    /// Complex time `z(s) = t - i tau`.
    #[must_use]
    pub fn point(&self, s: f64) -> C {
        let max_time = self.max_time;
        if s <= max_time {
            c(s, 0.0)
        } else if s <= 2.0 * max_time {
            c(2.0 * max_time - s, 0.0)
        } else {
            c(0.0, -(s - 2.0 * max_time))
        }
    }

    /// Contour Jacobian `J(s) = dz/ds`, in `{+1, -1, -i}`.
    #[must_use]
    pub fn jacobian(&self, s: f64) -> C {
        match self.branch(s) {
            ContourBranch::Forward => c(1.0, 0.0),
            ContourBranch::Backward => c(-1.0, 0.0),
            ContourBranch::Matsubara => c(0.0, -1.0),
        }
    }
}

/// One eigenmode of the non-interacting single-particle problem.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectralLevel {
    energy: f64,
    weight: f64,
    amplitude: f64,
}

impl SpectralLevel {
    /// Mode energy `Lambda_k`.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.energy
    }

    /// Impurity weight `|u_k|^2`, with `sum_k |u_k|^2 = 1`.
    #[must_use]
    pub fn weight(&self) -> f64 {
        self.weight
    }

    /// Signed impurity amplitude `u_k` (needed by the exact reference).
    #[must_use]
    pub fn amplitude(&self) -> f64 {
        self.amplitude
    }
}

/// The single-orbital Anderson model on a closed Keldysh contour.
///
/// `H = eps_0 n + U n_up n_dn + sum_{a,b,sigma} h_ab c^dag_{a sigma} c_{b sigma}
///      + sum_{a,sigma} V_a (d^dag_sigma c_{a sigma} + h.c.)`
///
/// with a spin-degenerate, *non-interacting* bath of arbitrary one-body
/// structure `h`: the bath orbitals may hop among themselves. The
/// non-interacting part is diagonalised once at construction, which yields the
/// closed-form contour kernel used by the sampler.
///
/// Only the impurity carries the interaction. See the "Custom models" section
/// of the module documentation for what that deliberately excludes.
#[derive(Debug, Clone, PartialEq)]
pub struct KeldyshModel {
    epsilon_0: f64,
    interaction: f64,
    contour: KeldyshContour,
    bath_one_body: DMatrix<f64>,
    couplings: Vec<f64>,
    levels: Vec<SpectralLevel>,
}

impl KeldyshModel {
    /// Builds a star-shaped model from a list of bath levels.
    ///
    /// The bath one-body matrix is `diag(eps_1, ..., eps_L)` and the couplings
    /// are `V_1, ..., V_L`, so this is [`KeldyshModel::from_matrices`] in the
    /// special case of a bath whose orbitals neither hop nor hybridise with
    /// each other. The result is numerically identical to passing that diagonal
    /// matrix and those couplings to [`KeldyshModel::from_matrices`].
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] for a non-finite
    /// `epsilon_0`/`interaction`, an empty bath, or a non-finite level.
    pub fn new(
        epsilon_0: f64,
        interaction: f64,
        contour: KeldyshContour,
        bath: &[BathLevel],
    ) -> Result<Self, SteadyError> {
        if bath.is_empty() {
            return Err(SteadyError::parameter(
                "bath",
                "at least one bath level is required",
            ));
        }
        let mut bath_one_body = DMatrix::zeros(bath.len(), bath.len());
        let mut couplings = Vec::with_capacity(bath.len());
        for (index, level) in bath.iter().enumerate() {
            bath_one_body[(index, index)] = level.energy();
            couplings.push(level.coupling());
        }
        Self::from_matrices(bath_one_body, couplings, epsilon_0, interaction, contour)
    }

    /// Builds the model from an arbitrary real symmetric bath one-body matrix.
    ///
    /// `bath_one_body` is the `L x L` one-body matrix `h` of the `L` bath
    /// orbitals *in the bath's own single-particle basis*, so it may contain
    /// arbitrary bath-bath hopping; `couplings[k]` is the hybridisation `V_k`
    /// between the impurity and bath orbital `k`; `epsilon_0` and `interaction`
    /// are the impurity level and the Hubbard `U`. In full,
    ///
    /// ```text
    /// H = eps_0 n + U n_up n_dn + sum_{ab sigma} h_ab c^dag_{a sigma} c_{b sigma}
    ///     + sum_{k sigma} V_k (d^dag_sigma c_{k sigma} + h.c.),
    /// ```
    ///
    /// so the bath is a genuine non-interacting lattice rather than a set of
    /// independent levels. The matrix must be symmetric (it is real, so
    /// symmetric and Hermitian coincide); the upper triangle is authoritative
    /// and is mirrored onto the lower one.
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] when `epsilon_0` or
    /// `interaction` is not finite, when `bath_one_body` is not square, empty or
    /// not finite, when it is not symmetric to a relative `1e-12`, or when
    /// `couplings` does not hold exactly one finite entry per bath orbital.
    #[allow(clippy::needless_range_loop)]
    pub fn from_matrices(
        bath_one_body: DMatrix<f64>,
        couplings: Vec<f64>,
        epsilon_0: f64,
        interaction: f64,
        contour: KeldyshContour,
    ) -> Result<Self, SteadyError> {
        if !epsilon_0.is_finite() {
            return Err(SteadyError::parameter(
                "epsilon_0",
                "the impurity level must be finite",
            ));
        }
        if !interaction.is_finite() {
            return Err(SteadyError::parameter(
                "interaction",
                "the interaction must be finite",
            ));
        }
        let size = bath_one_body.nrows();
        if bath_one_body.ncols() != size {
            return Err(SteadyError::parameter(
                "bath_one_body",
                format!(
                    "the bath one-body matrix must be square, got {} x {}",
                    size,
                    bath_one_body.ncols()
                ),
            ));
        }
        if size == 0 {
            return Err(SteadyError::parameter(
                "bath",
                "at least one bath orbital is required",
            ));
        }
        for row in 0..size {
            for column in 0..size {
                if !bath_one_body[(row, column)].is_finite() {
                    return Err(SteadyError::parameter(
                        "bath_one_body",
                        format!("entry ({row}, {column}) is not finite"),
                    ));
                }
            }
        }
        for row in 0..size {
            for column in (row + 1)..size {
                let upper = bath_one_body[(row, column)];
                let lower = bath_one_body[(column, row)];
                let scale = upper.abs().max(lower.abs()).max(1.0);
                if (upper - lower).abs() > 1e-12 * scale {
                    return Err(SteadyError::parameter(
                        "bath_one_body",
                        format!(
                            "the bath one-body matrix must be symmetric: entries \
                             ({row}, {column}) = {upper} and \
                             ({column}, {row}) = {lower} differ"
                        ),
                    ));
                }
            }
        }
        if couplings.len() != size {
            return Err(SteadyError::parameter(
                "couplings",
                format!(
                    "expected {size} couplings, one per bath orbital, got {}",
                    couplings.len()
                ),
            ));
        }
        if let Some(index) = couplings.iter().position(|value| !value.is_finite()) {
            return Err(SteadyError::parameter(
                "couplings",
                format!("coupling {index} is not finite"),
            ));
        }
        let orbitals = size + 1;
        let mut single_particle = vec![0.0; orbitals * orbitals];
        single_particle[0] = epsilon_0;
        for row in 0..size {
            for column in row..size {
                let value = bath_one_body[(row, column)];
                single_particle[(row + 1) * orbitals + (column + 1)] = value;
                single_particle[(column + 1) * orbitals + (row + 1)] = value;
            }
            single_particle[row + 1] = couplings[row];
            single_particle[(row + 1) * orbitals] = couplings[row];
        }
        let (energies, vectors) = symmetric_eigen(&single_particle, orbitals);
        let levels = (0..orbitals)
            .map(|mode| {
                let amplitude = vectors[mode];
                SpectralLevel {
                    energy: energies[mode],
                    weight: amplitude * amplitude,
                    amplitude,
                }
            })
            .collect();
        Ok(Self {
            epsilon_0,
            interaction,
            contour,
            bath_one_body,
            couplings,
            levels,
        })
    }

    /// Impurity level `eps_0`.
    #[must_use]
    pub fn epsilon_0(&self) -> f64 {
        self.epsilon_0
    }

    /// Interaction `U`.
    #[must_use]
    pub fn interaction(&self) -> f64 {
        self.interaction
    }

    /// The contour.
    #[must_use]
    pub fn contour(&self) -> KeldyshContour {
        self.contour
    }

    /// The bath one-body matrix `h`, `L x L`, in the bath's own basis.
    #[must_use]
    pub fn bath_one_body(&self) -> &DMatrix<f64> {
        &self.bath_one_body
    }

    /// Impurity-bath hybridisation `V_k` for bath orbital `k`.
    #[must_use]
    pub fn couplings(&self) -> &[f64] {
        &self.couplings
    }

    /// Number of single-particle orbitals, `1 + L`.
    #[must_use]
    pub fn orbitals(&self) -> usize {
        self.couplings.len() + 1
    }

    /// Eigenmodes of the non-interacting problem.
    #[must_use]
    pub fn levels(&self) -> &[SpectralLevel] {
        &self.levels
    }
}

/// Cyclic Jacobi eigen-decomposition of a real symmetric matrix.
///
/// Returns `(eigenvalues, vectors)` with `vectors[i * n + j]` the `i`-th
/// component of eigenvector `j`. Written out here rather than pulled from
/// `nalgebra` so that the module does not depend on an optional linear-algebra
/// feature; the dimension is small (at most a handful of orbitals).
#[allow(clippy::needless_range_loop)]
fn symmetric_eigen(matrix: &[f64], dimension: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = matrix.to_vec();
    let mut vectors = vec![0.0; dimension * dimension];
    for index in 0..dimension {
        vectors[index * dimension + index] = 1.0;
    }
    for _ in 0..64 {
        let mut off_diagonal = 0.0;
        for p in 0..dimension {
            for q in (p + 1)..dimension {
                off_diagonal += a[p * dimension + q] * a[p * dimension + q];
            }
        }
        if off_diagonal < 1e-26 {
            break;
        }
        for p in 0..dimension {
            for q in (p + 1)..dimension {
                let apq = a[p * dimension + q];
                if apq.abs() < 1e-18 {
                    continue;
                }
                let app = a[p * dimension + p];
                let aqq = a[q * dimension + q];
                let theta = (aqq - app) / (2.0 * apq);
                let magnitude = (1.0 + theta * theta).sqrt();
                let t = if theta >= 0.0 {
                    1.0 / (theta + magnitude)
                } else {
                    -1.0 / (-theta + magnitude)
                };
                let cosine = 1.0 / (1.0 + t * t).sqrt();
                let sine = t * cosine;
                for k in 0..dimension {
                    let left = a[k * dimension + p];
                    let right = a[k * dimension + q];
                    a[k * dimension + p] = cosine * left - sine * right;
                    a[k * dimension + q] = sine * left + cosine * right;
                }
                for k in 0..dimension {
                    let top = a[p * dimension + k];
                    let bottom = a[q * dimension + k];
                    a[p * dimension + k] = cosine * top - sine * bottom;
                    a[q * dimension + k] = sine * top + cosine * bottom;
                }
                a[p * dimension + q] = 0.0;
                a[q * dimension + p] = 0.0;
                for k in 0..dimension {
                    let top = vectors[k * dimension + p];
                    let bottom = vectors[k * dimension + q];
                    vectors[k * dimension + p] = cosine * top - sine * bottom;
                    vectors[k * dimension + q] = sine * top + cosine * bottom;
                }
            }
        }
    }
    let eigenvalues = (0..dimension)
        .map(|index| a[index * dimension + index])
        .collect();
    (eigenvalues, vectors)
}

/// Closed-form contour propagator of the non-interacting model.
///
/// `G_C(z,z') = sum_k |u_k|^2 e^{-i Lambda_k (z-z')} [ +f_k if s<s', else -(1-f_k) ]`
///
/// where the ordering is by contour parameter (not by real time), so that the
/// forward/backward mixed components come out in the standard
/// `G_{+-} = -G^<`, `G_{-+} = -G^>` arrangement automatically.
#[derive(Debug, Clone, PartialEq)]
pub struct ContourPropagator {
    contour: KeldyshContour,
    energies: Vec<f64>,
    weights: Vec<f64>,
    occupations: Vec<f64>,
}

impl ContourPropagator {
    /// Builds the propagator from the diagonalised model.
    #[must_use]
    pub fn new(model: &KeldyshModel) -> Self {
        let energies: Vec<f64> = model.levels.iter().map(|level| level.energy).collect();
        let weights: Vec<f64> = model.levels.iter().map(|level| level.weight).collect();
        let occupations = energies
            .iter()
            .map(|&energy| 1.0 / (1.0 + (model.contour.beta() * energy).exp()))
            .collect();
        Self {
            contour: model.contour,
            energies,
            weights,
            occupations,
        }
    }

    /// The contour.
    #[must_use]
    pub fn contour(&self) -> KeldyshContour {
        self.contour
    }

    /// Free impurity occupation `n_0 = sum_k |u_k|^2 f_k`.
    #[must_use]
    pub fn occupation(&self) -> f64 {
        self.weights
            .iter()
            .zip(&self.occupations)
            .map(|(weight, occupation)| weight * occupation)
            .sum()
    }

    /// Evaluates `G_C` at two contour parameters.
    #[must_use]
    pub fn kernel(&self, first: f64, second: f64) -> C {
        let earlier = first <= second;
        let difference = self.contour.point(first) - self.contour.point(second);
        let mut total = c(0.0, 0.0);
        for (index, &energy) in self.energies.iter().enumerate() {
            let occupation = self.occupations[index];
            let statistical = if earlier {
                occupation
            } else {
                -(1.0 - occupation)
            };
            let phase = cexp(c(energy * difference.im, -energy * difference.re));
            total += phase * (self.weights[index] * statistical);
        }
        total
    }
}

/// Determinant of a row-major complex matrix by LU decomposition with partial
/// pivoting. The empty matrix has determinant one.
#[allow(clippy::needless_range_loop)]
fn determinant(matrix: &[C], order: usize) -> C {
    if order == 0 {
        return c(1.0, 0.0);
    }
    let mut work = matrix.to_vec();
    let mut result = c(1.0, 0.0);
    for column in 0..order {
        let mut pivot = column;
        let mut best = csq(work[column * order + column]);
        for row in (column + 1)..order {
            let candidate = csq(work[row * order + column]);
            if candidate > best {
                best = candidate;
                pivot = row;
            }
        }
        if best == 0.0 {
            return c(0.0, 0.0);
        }
        if pivot != column {
            for k in column..order {
                work.swap(column * order + k, pivot * order + k);
            }
            result = -result;
        }
        let diagonal = work[column * order + column];
        result *= diagonal;
        let inverse = cdiv(c(1.0, 0.0), diagonal);
        for row in (column + 1)..order {
            let factor = work[row * order + column] * inverse;
            if factor.re == 0.0 && factor.im == 0.0 {
                continue;
            }
            for k in column..order {
                let update = work[column * order + k] * factor;
                work[row * order + k] -= update;
            }
        }
    }
    result
}

/// Inverse of a row-major complex matrix by Gauss-Jordan elimination.
/// Returns `None` for a singular matrix.
#[allow(clippy::needless_range_loop)]
fn inverse(matrix: &[C], order: usize) -> Option<Vec<C>> {
    if order == 0 {
        return Some(Vec::new());
    }
    let width = 2 * order;
    let mut work = vec![c(0.0, 0.0); order * width];
    for row in 0..order {
        for column in 0..order {
            work[row * width + column] = matrix[row * order + column];
        }
        work[row * width + order + row] = c(1.0, 0.0);
    }
    for column in 0..order {
        let mut pivot = column;
        let mut best = csq(work[column * width + column]);
        for row in (column + 1)..order {
            let candidate = csq(work[row * width + column]);
            if candidate > best {
                best = candidate;
                pivot = row;
            }
        }
        if best == 0.0 {
            return None;
        }
        if pivot != column {
            for k in 0..width {
                work.swap(column * width + k, pivot * width + k);
            }
        }
        let diagonal = work[column * width + column];
        let scale = cdiv(c(1.0, 0.0), diagonal);
        for k in 0..width {
            work[column * width + k] *= scale;
        }
        for row in 0..order {
            if row == column {
                continue;
            }
            let factor = work[row * width + column];
            if factor.re == 0.0 && factor.im == 0.0 {
                continue;
            }
            for k in 0..width {
                let update = work[column * width + k] * factor;
                work[row * width + k] -= update;
            }
        }
    }
    let mut result = vec![c(0.0, 0.0); order * order];
    for row in 0..order {
        for column in 0..order {
            result[row * order + column] = work[row * width + order + column];
        }
    }
    Some(result)
}

/// A Monte Carlo estimate of a complex observable with a binned error bar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeldyshEstimate {
    mean: C,
    error: C,
    bins: usize,
}

impl KeldyshEstimate {
    /// Best estimate.
    #[must_use]
    pub fn mean(&self) -> C {
        self.mean
    }

    /// Standard error of the mean (bin scatter divided by `sqrt(bins)`).
    #[must_use]
    pub fn error(&self) -> C {
        self.error
    }

    /// Number of bins entering the error estimate.
    #[must_use]
    pub fn bins(&self) -> usize {
        self.bins
    }
}

/// One bin of a reweighted ratio estimate.
#[derive(Debug, Clone, PartialEq)]
struct BinTotal {
    numerator: Vec<C>,
    denominator: C,
}

/// Binned accumulation of `sum sign(w) O / sum sign(w)` for several observables.
#[derive(Debug, Clone, PartialEq)]
struct RatioAccumulator {
    numerator: Vec<C>,
    denominator: C,
    pending: usize,
    per_bin: usize,
    extra: usize,
    bins: Vec<BinTotal>,
}

impl RatioAccumulator {
    fn new(count: usize, config: &KeldyshConfig) -> Self {
        Self {
            numerator: vec![c(0.0, 0.0); count],
            denominator: c(0.0, 0.0),
            pending: 0,
            per_bin: config.measurements / config.bins,
            extra: config.measurements % config.bins,
            bins: Vec::new(),
        }
    }

    fn record(&mut self, values: &[C], phase: C, paired_phase: C) {
        for (slot, &value) in self.numerator.iter_mut().zip(values) {
            *slot += phase * value;
        }
        self.denominator += paired_phase;
        self.pending += 1;
        // Distribute the remainder across the first bins, keeping all samples.
        if self.pending == self.bin_length(self.bins.len()) {
            self.flush();
        }
    }

    fn bin_length(&self, index: usize) -> usize {
        self.per_bin + usize::from(index < self.extra)
    }

    fn flush(&mut self) {
        if self.pending == 0 {
            return;
        }
        let width = self.numerator.len();
        let numerator = std::mem::replace(&mut self.numerator, vec![c(0.0, 0.0); width]);
        self.bins.push(BinTotal {
            numerator,
            denominator: self.denominator,
        });
        self.denominator = c(0.0, 0.0);
        self.pending = 0;
    }

    fn estimates(&self) -> Result<Vec<KeldyshEstimate>, SteadyError> {
        debug_assert_eq!(self.pending, 0);
        let count = self.numerator.len();
        let bins = self.bins.len();
        let denominator: C = self.bins.iter().map(|bin| bin.denominator).sum();
        if !denominator.is_finite() || csq(denominator) == 0.0 {
            return Err(SteadyError::parameter(
                "phase",
                "zero or non-finite CT-INT phase sum",
            ));
        }
        let mut result = Vec::with_capacity(count);
        for index in 0..count {
            let numerator = self.bins.iter().map(|bin| bin.numerator[index]).sum();
            let mean = cdiv(numerator, denominator);
            // Linearised ratio residuals include bins with zero phase sum.
            let mut variance = c(0.0, 0.0);
            for (b, bin) in self.bins.iter().enumerate() {
                let delta = cdiv(bin.numerator[index] - mean * bin.denominator, denominator);
                // Under independent blocking the variance of a residual sum
                // scales with block length. Standardise before pooling.
                let length = self.bin_length(b) as f64;
                variance += c(delta.re.powi(2), delta.im.powi(2)) / length;
            }
            let samples = self.per_bin * bins + self.extra;
            let scale = samples as f64 / (bins - 1) as f64;
            let error = c((variance.re * scale).sqrt(), (variance.im * scale).sqrt());
            if !mean.is_finite() || !error.is_finite() {
                return Err(SteadyError::parameter(
                    "measurements",
                    "non-finite CT-INT estimate",
                ));
            }
            result.push(KeldyshEstimate { mean, error, bins });
        }
        Ok(result)
    }
}

#[test]
fn keldysh_unequal_bins_keep_zero_phase_residuals() {
    let mut sums = RatioAccumulator::new(
        1,
        &KeldyshConfig {
            measurements: 3,
            bins: 2,
            ..Default::default()
        },
    );
    let one = c(1., 0.);
    let i = c(0., 1.);
    sums.record(&[c(3., 4.)], one, one);
    sums.record(&[one], -one, -one);
    sums.record(&[-i], i, i);
    let estimate = sums.estimates().unwrap()[0];
    assert_eq!(estimate.mean(), c(4., -3.));
    // Residuals divided by total phase are ±(4 - 2i). The two block
    // means have sample weights 2/3 and 1/3 respectively.
    let expected = c(4., 2.) * (1.5_f64 + 3.).sqrt();
    assert!((estimate.error() - expected).norm() < 1e-12, "{estimate:?}");
}

/// Where the Green-function probes sit on the forward branch.
///
/// `origin` is the contour parameter of the first operator and `offsets` are the
/// real-time differences `dt >= 0` at which `G^<(dt)` and `G^>(dt)` are measured.
/// `origin + max(offsets) <= T_max` is enforced so that both operators stay on
/// the forward branch (otherwise the measured object is a mixed component, not
/// `G^<(dt)`).
#[derive(Debug, Clone, PartialEq)]
pub struct KeldyshProbe {
    origin: f64,
    offsets: Vec<f64>,
}

impl KeldyshProbe {
    /// Builds a probe set.
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] for a non-finite or negative
    /// origin/offset, or an empty offset list.
    pub fn new(origin: f64, offsets: Vec<f64>) -> Result<Self, SteadyError> {
        if !origin.is_finite() || origin < 0.0 {
            return Err(SteadyError::parameter(
                "origin",
                "the probe origin must be finite and non-negative",
            ));
        }
        if offsets.is_empty() {
            return Err(SteadyError::parameter(
                "offsets",
                "at least one time difference is required",
            ));
        }
        for &offset in &offsets {
            if !offset.is_finite() || offset < 0.0 {
                return Err(SteadyError::parameter(
                    "offsets",
                    "time differences must be finite and non-negative",
                ));
            }
        }
        Ok(Self { origin, offsets })
    }

    /// Probe origin on the forward branch.
    #[must_use]
    pub fn origin(&self) -> f64 {
        self.origin
    }

    /// Time differences.
    #[must_use]
    pub fn offsets(&self) -> &[f64] {
        &self.offsets
    }
}

/// Sampler control parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeldyshConfig {
    /// Sweeps discarded before measurement.
    pub thermalization: usize,
    /// Sweeps retained for measurement.
    pub measurements: usize,
    /// Number of nonempty bins, from 2 through `measurements` inclusive.
    pub bins: usize,
    /// Largest admissible expansion order; a proposal that would exceed it is
    /// rejected outright.
    pub max_order: usize,
}

impl KeldyshConfig {
    pub(super) fn validate_budget(&self) -> Result<(), SteadyError> {
        if self.measurements == 0 {
            return Err(SteadyError::parameter(
                "measurements",
                "at least one measurement sweep is required",
            ));
        }
        if !(2..=self.measurements).contains(&self.bins) {
            return Err(SteadyError::parameter(
                "bins",
                "CT-INT requires at least two bins and one measurement per bin",
            ));
        }
        if self.max_order == 0 {
            return Err(SteadyError::parameter(
                "max_order",
                "at least one expansion order is required",
            ));
        }
        Ok(())
    }
}

impl Default for KeldyshConfig {
    fn default() -> Self {
        Self {
            thermalization: 2_000,
            measurements: 20_000,
            bins: 50,
            max_order: 64,
        }
    }
}

/// Outcome of a sampler run.
#[derive(Debug, Clone, PartialEq)]
pub struct KeldyshResult {
    offsets: Vec<f64>,
    lesser: Vec<KeldyshEstimate>,
    greater: Vec<KeldyshEstimate>,
    retarded: Vec<KeldyshEstimate>,
    occupation: KeldyshEstimate,
    mean_phase: f64,
    raw_phase: C,
    paired_phase: C,
    peak_order: usize,
    mean_order: f64,
    acceptance: f64,
}

impl KeldyshResult {
    /// Time differences, in the order handed to [`KeldyshProbe`].
    #[must_use]
    pub fn offsets(&self) -> &[f64] {
        &self.offsets
    }

    /// `G^<(dt)` for each offset.
    #[must_use]
    pub fn lesser(&self) -> &[KeldyshEstimate] {
        &self.lesser
    }

    /// `G^>(dt)` for each offset.
    #[must_use]
    pub fn greater(&self) -> &[KeldyshEstimate] {
        &self.greater
    }

    /// Impurity occupation `n = -i G^<(0)`.
    #[must_use]
    pub fn occupation(&self) -> KeldyshEstimate {
        self.occupation
    }

    /// Mean phase `|sum w/|w|| / N`; `1` is a positive real weight, `0` is a
    /// dead sign problem.
    #[must_use]
    pub fn mean_phase(&self) -> f64 {
        self.mean_phase
    }

    /// Complex phase average before latest-vertex pairing.
    #[must_use]
    pub fn raw_phase(&self) -> C {
        self.raw_phase
    }

    /// Complex ratio denominator per measurement, including zero contributions.
    #[must_use]
    pub fn paired_phase(&self) -> C {
        self.paired_phase
    }

    /// Largest order at a production measurement.
    #[must_use]
    pub fn peak_order(&self) -> usize {
        self.peak_order
    }

    /// Mean expansion order.
    #[must_use]
    pub fn mean_order(&self) -> f64 {
        self.mean_order
    }

    /// Overall Metropolis acceptance rate.
    #[must_use]
    pub fn acceptance(&self) -> f64 {
        self.acceptance
    }

    /// Retarded Green function `G^r(dt) = theta(dt) (G^> - G^<)`.
    #[must_use]
    pub fn retarded(&self) -> Vec<KeldyshEstimate> {
        self.retarded.clone()
    }
}

/// Metropolis sampler for the Keldysh CT-INT expansion.
///
/// See the module documentation for the weight, the estimators and the phase
/// bookkeeping. The sampler owns its RNG so that a run is reproducible from the
/// seed alone.
#[derive(Debug, Clone)]
pub struct KeldyshSampler {
    propagator: ContourPropagator,
    interaction: f64,
    centered: bool,
    parameters: Vec<f64>,
    weight: C,
    rng: Xoshiro256PlusPlus,
    accepted: usize,
    attempted: usize,
}

impl KeldyshSampler {
    /// Builds a sampler for `model`, seeded with `seed`.
    #[must_use]
    pub fn new(model: &KeldyshModel, seed: u64) -> Self {
        Self {
            propagator: ContourPropagator::new(model),
            interaction: model.interaction,
            centered: false,
            parameters: Vec::new(),
            weight: c(1.0, 0.0),
            rng: Xoshiro256PlusPlus::seed_from_u64(seed),
            accepted: 0,
            attempted: 0,
        }
    }

    /// Samples the same equilibrium model with centered density vertices.
    ///
    /// `U n_up n_dn = U (n_up - 1/2)(n_dn - 1/2) + U (n_up + n_dn)/2 - U/4`.
    /// Absorb the linear term into the free impurity energy. The constant
    /// cancels in normalized observables. Wick expansion subtracts 1/2 only
    /// on internal diagonals, so external legs and latest-vertex pairing keep
    /// their usual form. Near half filling the one-vertex modulus changes
    /// from `|U| n_free^2` to `|U| (n_shifted - 1/2)^2`.
    ///
    /// In the untruncated finite bath the vertex operator has norm 1/4.
    /// Trace Hölder bounds its k-point function by `4^-k`: real evolution
    /// is unitary and imaginary segments of length `tau` have Schatten
    /// `beta/tau` norm `Z_free^(tau/beta)`. Thus `Z_abs <= exp(|U| L/4)`
    /// for contour length L. The thermal partition ratio is at least
    /// `exp(-beta |U|/4)` by the energy shift bound. Hence the population
    /// paired phase is at least `exp(-|U| (L + beta)/4)`. This does not
    /// bound a single chain's denominator or the variance of its numerator.
    ///
    /// This changes the finite-order truncation and the random trajectory.
    /// Check order convergence and both complex phase means across chains.
    /// There is no guarantee of variance reduction far from half filling or
    /// of resolving the phase at large `|U| * max_time`.
    ///
    /// # Errors
    ///
    /// Returns an error if the shifted free model cannot be constructed.
    pub fn new_centered(model: &KeldyshModel, seed: u64) -> Result<Self, SteadyError> {
        let shifted = KeldyshModel::from_matrices(
            model.bath_one_body.clone(),
            model.couplings.clone(),
            model.epsilon_0 + 0.5 * model.interaction,
            model.interaction,
            model.contour,
        )?;
        let mut sampler = Self::new(&shifted, seed);
        sampler.centered = true;
        Ok(sampler)
    }

    /// Contour used by this sampler.
    #[must_use]
    pub fn contour(&self) -> KeldyshContour {
        self.propagator.contour()
    }

    /// Current expansion order.
    #[must_use]
    pub fn order(&self) -> usize {
        self.parameters.len()
    }

    /// The `k x k` determinant matrix `D_sigma[i][j] = G_C(z_i, z_j)`.
    fn matrix(&self) -> Vec<C> {
        let order = self.parameters.len();
        let mut matrix = vec![c(0.0, 0.0); order * order];
        for row in 0..order {
            for column in 0..order {
                matrix[row * order + column] = self
                    .propagator
                    .kernel(self.parameters[row], self.parameters[column]);
            }
            if self.centered {
                matrix[row * order + row].re -= 0.5;
            }
        }
        matrix
    }

    /// `w(C) = prod_j (-i U J(s_j)) (det D)^2`.
    fn configuration_weight(&self) -> C {
        let mut weight = c(1.0, 0.0);
        let vertex = c(0.0, -self.interaction);
        for &position in &self.parameters {
            weight *= vertex * self.propagator.contour().jacobian(position);
        }
        let order = self.parameters.len();
        let determinant = determinant(&self.matrix(), order);
        weight * determinant * determinant
    }

    fn accept(&mut self, ratio: f64) -> bool {
        self.attempted += 1;
        let accepted = ratio >= 1.0 || self.rng.random::<f64>() < ratio;
        if accepted {
            self.accepted += 1;
        }
        accepted
    }

    /// Uniform `[0, 1)` and `[0, order)` helpers.
    fn uniform(&mut self) -> f64 {
        self.rng.random::<f64>()
    }

    fn uniform_index(&mut self, order: usize) -> usize {
        let draw = (self.uniform() * order as f64) as usize;
        draw.min(order - 1)
    }

    fn modulus_ratio(&self, new_weight: C) -> f64 {
        if csq(self.weight) == 0.0 {
            return 0.0;
        }
        (csq(new_weight) / csq(self.weight)).sqrt()
    }

    fn insert_vertex(&mut self, max_order: usize) {
        if self.parameters.len() >= max_order {
            return;
        }
        let length = self.propagator.contour().length();
        let position = self.uniform() * length;
        self.parameters.push(position);
        let new_weight = self.configuration_weight();
        let order = self.parameters.len() as f64;
        let ratio = self.modulus_ratio(new_weight) * length / order;
        if self.accept(ratio) {
            self.weight = new_weight;
        } else {
            self.parameters.pop();
        }
    }

    fn remove_vertex(&mut self) {
        let order = self.parameters.len();
        if order == 0 {
            return;
        }
        let length = self.propagator.contour().length();
        let index = self.uniform_index(order);
        let removed = self.parameters.swap_remove(index);
        let new_weight = self.configuration_weight();
        let ratio = self.modulus_ratio(new_weight) * order as f64 / length;
        if self.accept(ratio) {
            self.weight = new_weight;
        } else {
            self.parameters.push(removed);
        }
    }

    fn shift_vertex(&mut self) {
        let order = self.parameters.len();
        if order == 0 {
            return;
        }
        let length = self.propagator.contour().length();
        let index = self.uniform_index(order);
        let previous = self.parameters[index];
        self.parameters[index] = self.uniform() * length;
        let new_weight = self.configuration_weight();
        let ratio = self.modulus_ratio(new_weight);
        if self.accept(ratio) {
            self.weight = new_weight;
        } else {
            self.parameters[index] = previous;
        }
    }

    // At particle-hole symmetry centered odd orders vanish. A single
    // insertion then cannot leave the vacuum. Draw two positions iid or
    // remove two distinct vertices uniformly without replacement. The two
    // possible orderings cancel in the forward/reverse proposal ratio.
    fn update_pair(&mut self, insert: bool, max_order: usize) {
        let k = self.order();
        let length = self.contour().length();
        if insert {
            if max_order.saturating_sub(k) < 2 {
                return;
            }
            for _ in 0..2 {
                let position = self.uniform() * length;
                self.parameters.push(position);
            }
            let weight = self.configuration_weight();
            let ratio =
                self.modulus_ratio(weight) * (length / (k + 1) as f64) * (length / (k + 2) as f64);
            if self.accept(ratio) {
                self.weight = weight;
            } else {
                self.parameters.truncate(k);
            }
        } else if k >= 2 {
            let first = self.uniform_index(k);
            let a = self.parameters.swap_remove(first);
            let second = self.uniform_index(k - 1);
            let b = self.parameters.swap_remove(second);
            let weight = self.configuration_weight();
            let ratio =
                self.modulus_ratio(weight) * (k as f64 / length) * ((k - 1) as f64 / length);
            if self.accept(ratio) {
                self.weight = weight;
            } else {
                self.parameters.push(b);
                self.parameters.swap(second, k - 2);
                self.parameters.push(a);
                self.parameters.swap(first, k - 1);
            }
        }
    }

    /// One Metropolis sweep draws four moves uniformly from insertion,
    /// removal and shift, plus pair insertion and removal for centered runs.
    ///
    /// The move type is randomised rather than cycled on purpose. A fixed
    /// `insert, insert, remove, shift` pattern makes every sweep end on a
    /// removal, so the state sampled at the end of a sweep is phase locked to
    /// the post-removal sector and the low orders are systematically
    /// under-sampled. Randomising the type makes the composed kernel a
    /// mixture of reversible kernels with a self-loop and removes that bias.
    pub fn sweep(&mut self, max_order: usize) {
        let moves = if self.centered { 5 } else { 3 };
        for _ in 0..4 {
            match self.uniform_index(moves) {
                0 => self.insert_vertex(max_order),
                1 => self.remove_vertex(),
                2 => self.shift_vertex(),
                3 => self.update_pair(true, max_order),
                _ => self.update_pair(false, max_order),
            }
        }
    }

    /// Extended-determinant estimator for `G_C(first, second)`.
    fn dressed(&self, first: f64, second: f64, vertices: &[f64], matrix_inverse: &[C]) -> C {
        let order = vertices.len();
        let mut value = self.propagator.kernel(first, second);
        if order > 0 {
            let left: Vec<C> = vertices
                .iter()
                .map(|&position| self.propagator.kernel(first, position))
                .collect();
            let right: Vec<C> = vertices
                .iter()
                .map(|&position| self.propagator.kernel(position, second))
                .collect();
            let mut correction = c(0.0, 0.0);
            for row in 0..order {
                if csq(left[row]) == 0.0 {
                    continue;
                }
                let mut inner = c(0.0, 0.0);
                for column in 0..order {
                    if csq(right[column]) == 0.0 {
                        continue;
                    }
                    inner += matrix_inverse[row * order + column] * right[column];
                }
                correction += left[row] * inner;
            }
            value -= correction;
        }
        value
    }

    /// Fills `buffer` with `[n, G^<(dt_0..), G^>(dt_0..), G^r(dt_0..)]`.
    fn measure(&self, probe: &KeldyshProbe, buffer: &mut [C]) -> Result<bool, SteadyError> {
        let order = self.parameters.len();
        let matrix = self.matrix();
        let matrix_inverse = inverse(&matrix, order).ok_or_else(|| {
            SteadyError::parameter("matrix", "singular CT-INT measurement matrix")
        })?;
        let origin = probe.origin();
        // The latest real vertex can switch branches without changing D.
        // The phases are opposite. Average the numerator and partition weight
        // over the same branch pair before forming the ratio.
        let contour = self.contour();
        let latest = self
            .parameters
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s <= 2.0 * contour.max_time())
            .map(|(index, &s)| (index, contour.point(s).re))
            .max_by(|a, b| a.1.total_cmp(&b.1));
        let partner = latest.map(|(index, time)| {
            let mut vertices = self.parameters.clone();
            vertices[index] = 2.0 * contour.max_time() - vertices[index];
            (time, vertices)
        });
        let causal = |first, second| {
            let evaluate =
                |vertices: &[f64]| self.dressed(first, second, vertices, &matrix_inverse);
            let Some((time, vertices)) = &partner else {
                return evaluate(&self.parameters);
            };
            if *time > first {
                c(0., 0.)
            } else {
                (evaluate(&self.parameters) - evaluate(vertices)) * 0.5
            }
        };
        let occupation = causal(origin, origin);
        buffer[0] = occupation;
        let count = probe.offsets().len();
        for (index, &offset) in probe.offsets().iter().enumerate() {
            // The creator on the return branch follows all forward vertices.
            let returning = 2.0 * self.contour().max_time() - origin;
            let lesser = if offset == 0.0 {
                occupation
            } else {
                causal(origin + offset, returning)
            };
            let backward = causal(origin + offset, origin);
            buffer[1 + index] = c(0.0, 1.0) * lesser;
            buffer[1 + count + index] = if offset == 0.0 {
                // 0^- side of the discontinuity: G^>(0) = -i (1 - n).
                c(0.0, 1.0) * occupation - c(0.0, f64::from(partner.is_none()))
            } else {
                c(0.0, 1.0) * backward
            };
            // Pair before phase reweighting to retain the covariance of both components.
            buffer[1 + 2 * count + index] = buffer[1 + count + index] - buffer[1 + index];
        }
        Ok(partner.is_some())
    }

    /// Runs a full contour chain. For centered runs with up to two bath levels,
    /// sum real branches in the numerator by equilibrium time evolution. Only
    /// purely thermal paths contribute, exactly as for the paired denominator.
    /// `max_order` still limits the sampled contour, not the matrix exponential.
    /// Use [`Self::run_vertex_estimator`] to reproduce the original numerator.
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] when a probe falls off the
    /// forward branch, the bin count is invalid, a measurement matrix
    /// is singular, the total phase vanishes or a result is non-finite.
    pub fn run(
        &mut self,
        config: &KeldyshConfig,
        probe: &KeldyshProbe,
    ) -> Result<KeldyshResult, SteadyError> {
        self.run_contour(
            config,
            probe,
            self.centered && self.propagator.energies.len() <= 3,
        )
    }

    /// Sample the same chain with the latest-vertex pairing estimator.
    ///
    /// # Errors
    /// As in [`Self::run`], also rejecting a singular measurement matrix.
    pub fn run_vertex_estimator(
        &mut self,
        config: &KeldyshConfig,
        probe: &KeldyshProbe,
    ) -> Result<KeldyshResult, SteadyError> {
        self.run_contour(config, probe, false)
    }

    fn run_contour(
        &mut self,
        config: &KeldyshConfig,
        probe: &KeldyshProbe,
        sum_branches: bool,
    ) -> Result<KeldyshResult, SteadyError> {
        let contour = self.propagator.contour();
        let longest = probe
            .offsets()
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if probe.origin() + longest > contour.max_time() {
            return Err(SteadyError::parameter(
                "offsets",
                "origin plus the longest time difference must not exceed max_time",
            ));
        }
        config.validate_budget()?;
        let mut trace = sum_branches
            .then(|| resummed::ContourEstimator::new(self, probe.offsets(), config.max_order))
            .transpose()?;
        self.parameters.clear();
        self.weight = c(1.0, 0.0);
        self.accepted = 0;
        self.attempted = 0;
        let count = 3 * probe.offsets().len() + 1;
        let mut accumulator = RatioAccumulator::new(count, config);
        let mut buffer = vec![c(0.0, 0.0); count];
        for _ in 0..config.thermalization {
            self.sweep(config.max_order);
        }
        self.accepted = 0;
        self.attempted = 0;
        let mut phase_sum = c(0.0, 0.0);
        let mut order_sum = 0.0;
        let mut peak_order = 0;
        let mut samples = 0_usize;
        for _ in 0..config.measurements {
            self.sweep(config.max_order);
            let paired = match &mut trace {
                Some(t) => t.on_contour(self, config.max_order, &mut buffer),
                None => self.measure(probe, &mut buffer)?,
            };
            let magnitude = csq(self.weight).sqrt();
            if magnitude == 0.0 || !magnitude.is_finite() {
                return Err(SteadyError::parameter("weight", "invalid CT-INT weight"));
            }
            let phase = self.weight * (1.0 / magnitude);
            let paired_phase = if paired { c(0., 0.) } else { phase };
            accumulator.record(&buffer, phase, paired_phase);
            phase_sum += phase;
            peak_order = peak_order.max(self.order());
            order_sum += self.parameters.len() as f64;
            samples += 1;
        }
        let mut estimates = accumulator.estimates()?;
        let offsets = probe.offsets().to_vec();
        let occupation = estimates[0];
        let retarded = estimates.split_off(1 + 2 * offsets.len());
        let greater = estimates.split_off(1 + offsets.len());
        let lesser = estimates.split_off(1);
        let mean_phase = if samples > 0 {
            csq(phase_sum).sqrt() / samples as f64
        } else {
            0.0
        };
        let acceptance = if self.attempted > 0 {
            self.accepted as f64 / self.attempted as f64
        } else {
            0.0
        };
        Ok(KeldyshResult {
            offsets,
            lesser,
            greater,
            retarded,
            occupation,
            mean_phase,
            raw_phase: phase_sum / samples as f64,
            paired_phase: accumulator.bins.iter().map(|b| b.denominator).sum::<C>()
                / samples as f64,
            peak_order,
            mean_order: if samples > 0 {
                order_sum / samples as f64
            } else {
                0.0
            },
            acceptance,
        })
    }
}

/// Exact reference for the truncated model, by full diagonalisation.
///
/// The many-body space is spanned by the `2 (L + 1)` spin orbitals in the
/// *original* basis (impurity plus bath levels), where the interaction is the
/// diagonal `U n_up n_dn`; the dimension is `2^(2(L+1))`, i.e. 256 for a
/// three-level bath. This is a genuinely independent code path: no contour, no
/// determinants, no sampling.
#[derive(Debug, Clone, PartialEq)]
pub struct ExactReference {
    occupation: f64,
    partition_ratio: f64,
    lesser: Vec<C>,
    greater: Vec<C>,
}

impl ExactReference {
    /// Impurity occupation per spin `n = <d^dag_up d_up>`.
    #[must_use]
    pub fn occupation(&self) -> f64 {
        self.occupation
    }

    /// `Z_K / Z_0 = Tr e^{-beta H} / Tr e^{-beta H_0}`; a non-perturbative
    /// check of the expansion weights that does not involve the Green function.
    #[must_use]
    pub fn partition_ratio(&self) -> f64 {
        self.partition_ratio
    }

    /// `G^<(t)` at the requested times.
    #[must_use]
    pub fn lesser(&self) -> &[C] {
        &self.lesser
    }

    /// `G^>(t)` at the requested times.
    #[must_use]
    pub fn greater(&self) -> &[C] {
        &self.greater
    }
}

/// Bit index of `(orbital, spin)` in the many-body basis.
fn orbital_bit(orbital: usize, spin: usize) -> usize {
    2 * orbital + spin
}

/// Annihilates the given bit; returns the new state and the fermionic sign.
fn annihilate_bit(state: usize, bit: usize) -> Option<(usize, f64)> {
    if (state >> bit) & 1 == 0 {
        return None;
    }
    let parity = (state & ((1 << bit) - 1)).count_ones() % 2;
    let sign = if parity == 0 { 1.0 } else { -1.0 };
    Some((state ^ (1 << bit), sign))
}

/// Creates the given bit; returns the new state and the fermionic sign.
fn create_bit(state: usize, bit: usize) -> Option<(usize, f64)> {
    if (state >> bit) & 1 == 1 {
        return None;
    }
    let parity = (state & ((1 << bit) - 1)).count_ones() % 2;
    let sign = if parity == 0 { 1.0 } else { -1.0 };
    Some((state | (1 << bit), sign))
}

/// Applies `c^dag_target c_source`.
fn hop(source: usize, target: usize, origin: usize) -> Option<(usize, f64)> {
    let (intermediate, first) = annihilate_bit(source, origin)?;
    let (final_state, second) = create_bit(intermediate, target)?;
    Some((final_state, first * second))
}

/// Dense many-body Hamiltonian in the original orbital basis.
///
/// Built from `model.bath_one_body()` and `model.couplings()` alone, i.e.
/// independently of the diagonalisation the sampler uses, so it anchors the
/// custom-bath path as well as the star-shaped one. The summation order of the
/// diagonal and of the impurity-bath terms is the historical one, which keeps
/// the star-shaped result bit-for-bit what it always was.
#[allow(clippy::needless_range_loop)]
fn reference_hamiltonian(model: &KeldyshModel, interaction: f64) -> Vec<f64> {
    let orbitals = model.orbitals();
    let dimension = 1_usize << (2 * orbitals);
    let mut matrix = vec![0.0; dimension * dimension];
    let one_body = model.bath_one_body();
    let bath = one_body.nrows();
    for state in 0..dimension {
        let mut diagonal = 0.0;
        if (state >> orbital_bit(0, 0)) & 1 == 1 {
            diagonal += model.epsilon_0();
        }
        if (state >> orbital_bit(0, 1)) & 1 == 1 {
            diagonal += model.epsilon_0();
        }
        for index in 0..bath {
            let energy = one_body[(index, index)];
            for spin in 0..2 {
                if (state >> orbital_bit(index + 1, spin)) & 1 == 1 {
                    diagonal += energy;
                }
            }
        }
        let both = (1 << orbital_bit(0, 0)) | (1 << orbital_bit(0, 1));
        if state & both == both {
            diagonal += interaction;
        }
        matrix[state * dimension + state] += diagonal;
        for index in 0..bath {
            let coupling = model.couplings()[index];
            for spin in 0..2 {
                let impurity = orbital_bit(0, spin);
                let bath_bit = orbital_bit(index + 1, spin);
                for (target, origin) in [(impurity, bath_bit), (bath_bit, impurity)] {
                    if let Some((final_state, sign)) = hop(state, target, origin) {
                        matrix[final_state * dimension + state] += coupling * sign;
                    }
                }
            }
        }
        for origin_orbital in 0..bath {
            for target_orbital in 0..bath {
                if origin_orbital == target_orbital {
                    continue;
                }
                let amplitude = one_body[(target_orbital, origin_orbital)];
                if amplitude == 0.0 {
                    continue;
                }
                for spin in 0..2 {
                    let origin = orbital_bit(origin_orbital + 1, spin);
                    let target = orbital_bit(target_orbital + 1, spin);
                    if let Some((final_state, sign)) = hop(state, target, origin) {
                        matrix[final_state * dimension + state] += amplitude * sign;
                    }
                }
            }
        }
    }
    matrix
}

/// Exact diagonalisation reference for the same truncated model.
///
/// # Errors
///
/// Returns [`SteadyError::InvalidParameter`] when the many-body space would be
/// larger than `2^12` states (a six-orbital bath is the practical limit).
pub fn exact_reference(model: &KeldyshModel, times: &[f64]) -> Result<ExactReference, SteadyError> {
    let orbitals = model.orbitals();
    if orbitals > 6 {
        return Err(SteadyError::parameter(
            "bath",
            "the exact reference supports at most five bath levels",
        ));
    }
    let beta = model.contour().beta();
    let dimension = 1_usize << (2 * orbitals);
    let interacting = reference_hamiltonian(model, model.interaction());
    let (energies, vectors) = symmetric_eigen(&interacting, dimension);
    let free = reference_hamiltonian(model, 0.0);
    let (free_energies, _) = symmetric_eigen(&free, dimension);
    let ground = energies.iter().copied().fold(f64::INFINITY, f64::min);
    let mut partition = 0.0;
    let mut probabilities = vec![0.0; dimension];
    for index in 0..dimension {
        let weight = (-(beta * (energies[index] - ground))).exp();
        probabilities[index] = weight;
        partition += weight;
    }
    let free_partition: f64 = free_energies
        .iter()
        .map(|&energy| (-(beta * (energy - ground))).exp())
        .sum();
    let mut elements = vec![0.0; dimension * dimension];
    let mut occupation = 0.0;
    let mut annihilated = vec![0.0; dimension];
    for column in 0..dimension {
        // d_up |column> in the many-body basis.
        annihilated.fill(0.0);
        for state in 0..dimension {
            let amplitude = vectors[state * dimension + column];
            if amplitude == 0.0 {
                continue;
            }
            if let Some((final_state, sign)) = annihilate_bit(state, orbital_bit(0, 0)) {
                annihilated[final_state] += sign * amplitude;
            }
        }
        let probability = probabilities[column] / partition;
        for row in 0..dimension {
            // <row| d_up |column>, i.e. the full overlap, not a single component.
            let mut value = 0.0;
            for state in 0..dimension {
                value += vectors[state * dimension + row] * annihilated[state];
            }
            let amplitude = value * value;
            elements[row * dimension + column] = amplitude;
            occupation += probability * amplitude;
        }
    }
    let mut lesser = vec![c(0.0, 0.0); times.len()];
    let mut greater = vec![c(0.0, 0.0); times.len()];
    for column in 0..dimension {
        let probability = probabilities[column] / partition;
        if probability == 0.0 {
            continue;
        }
        for row in 0..dimension {
            let forward = elements[row * dimension + column];
            let backward = elements[column * dimension + row];
            if forward == 0.0 && backward == 0.0 {
                continue;
            }
            let delta = energies[row] - energies[column];
            for (index, &time) in times.iter().enumerate() {
                if forward != 0.0 {
                    lesser[index] += cexp(c(0.0, delta * time)) * (probability * forward);
                }
                if backward != 0.0 {
                    greater[index] += cexp(c(0.0, -delta * time)) * (probability * backward);
                }
            }
        }
    }
    let lesser = lesser
        .into_iter()
        .map(|value| c(0.0, 1.0) * value)
        .collect();
    let greater = greater
        .into_iter()
        .map(|value| c(0.0, -1.0) * value)
        .collect();
    Ok(ExactReference {
        occupation,
        partition_ratio: partition / free_partition,
        lesser,
        greater,
    })
}
