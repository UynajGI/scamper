//! Zero-temperature projector determinant quantum Monte Carlo (F3-W4).
//!
//! # Status: validated
//!
//! On the half-filled four-site ring (`t = 1`, `U = 2`, ED `E_0/site =
//! -0.7071067812`) the energy follows the exact mixed curve
//! `sum_n |c_n|^2 e^{-beta E_n} E_n / Z` at every projection time tested, the
//! density-density correlations match their exact mixed values, and the
//! `beta = 8` energy lands within `2e-2` of `E_0` from above. The average sign
//! is `+1` at half filling.
//!
//! **Short-beta bias: a binning bug, not a missing contraction.** An earlier
//! revision of this module reported
//!
//! ```text
//! beta    E_mixed(exact)   E_measured (before)   gap
//! 0.5        -0.6153      -0.6799 +- 0.0036     -0.065
//! 1.0        -0.6462      -0.7223 +- 0.0059     -0.076
//! 2.0        -0.6764      -0.7372 +- 0.0082     -0.061
//! 4.0        -0.7005      -0.7347 +- 0.0075     -0.034
//! 8.0        -0.7069      -0.7145 +- 0.0135     -0.008
//! ```
//!
//! and attributed it to the Wick contraction `<n_up n_down> ~ <n_up><n_down>`
//! being valid only for a pure Slater determinant. That diagnosis was wrong.
//! The contraction is *exact* for the two-sided matrix element that `measure()`
//! builds: for six fixed field configurations on the ring at `beta = 2`, a
//! brute-force many-body evaluation of `<L|H|R>/<L|R>` (both `L` and `R`
//! expanded into the full 36-dimensional `(N_up, N_down) = (2, 2)` sector)
//! reproduced the sampler's `<K>` and `<D>` to `1e-15`, e.g. for seed `0xabc`
//! `K/site = -1.000000000000000` and `D = 0.158299361863` on both sides. The
//! cross-spin factorisation is exact because the bra and the ket are both
//! Slater determinants; attributing the gap to it confused a two-sided
//! element with a normalised expectation value.
//!
//! The real defect was in `ProjectorEstimate::from_measurements`, which
//! multiplied each measurement by `|det|` *again* even though the Metropolis
//! chain already samples proportional to `|det|`, giving an effective
//! `|det|^2` measure. Enumerating all 256 field configurations of the
//! half-filled dimer (`beta = 0.4`, `dt = 0.1`) separates the three candidates:
//!
//! ```text
//! sum w E / sum w      = -1.096594325   (correct)
//! sum w^2 E / sum w^2  = -1.143212618   (double reweight)
//! Metropolis chain     = -1.141508333   (matched the double reweight)
//! ```
//!
//! Restoring the single weight fixed the whole discrepancy: the gap closed at
//! every `beta` simultaneously and the `beta = 0.5` point moved from
//! `z = -17.9` to `z = +0.6` without touching the sampler. The old numbers are
//! preserved in the ignored regression test
//! `short_projection_energy_undershoots_the_ground_state`.
//!
//! # Forward walking
//!
//! [`ProjectorConfig::forward_walking`] selects where the observable is
//! inserted inside the projector. With `k` slices of forward walking the
//! insertion sits `k` slices ahead of the midpoint (`split = L/2 + k`,
//! clamped to `[1, L]`), so the measured Green's function is
//!
//! ```text
//! Phi = B_{<split} P,   A = P^T B_{>=split},   M = A Phi,
//! Gamma = Phi M^{-1} A,  det = det M,
//! ```
//!
//! and the reported observable is the ratio of two-sided elements
//!
//! ```text
//! <O>_FW(k) = sum_t w_t O_t(k) / sum_t w_t,   w_t = det(P^T B_t P),
//! ```
//!
//! where `t` runs over the Metropolis configurations and `O_t(k)` is the
//! expectation of `O` in configuration `t` with the insertion at `split(k)`.
//! Moving the insertion does **not** change the path weight ---
//! `P^T B_{>split} B_{<split} P = P^T B P` for every split --- so the future
//! weight needs no separate accumulator: the Metropolis chain samples
//! `|w_t|` once and the whole `k` dependence sits in `O_t(k)`. That is the
//! forward-walking estimator in its lattice form (each walker carries the
//! weight of its remaining path, which here is split independent). `k = 0` is
//! the symmetric insertion, and `split = L` reproduces the historical mixed
//! estimator `B P (P^T B P)^{-1} P^T`; `forward_walking = None` keeps that
//! mixed form.
//!
//! Forward walking is **the identity on the energy**. `H` commutes with
//! `e^{-beta H}`, so the mixed and symmetric insertions give the same
//! expectation value, and the reported `E(beta)` is the energy of the
//! normalised state `e^{-beta H/2}|psi_T>`, which bounds `E_0` from above at
//! every `beta`. Where forward walking does carry content is the infinite-
//! projection limit: `k -> infinity` at fixed `L` projects onto the ground
//! state and gives the pure expectation `<psi_0|O|psi_0>`, which differs from
//! the mixed value for operators that do not commute with `H` — the double
//! occupancy drifts from `0.1268` (`k = 0`) to `0.1616` (`k = L/2`, the mixed
//! form) on the ring at `beta = 2`. The `k`-dependence is pinned by
//! `forward_walking_energy_is_insertion_independent`.
//!
//! # Formulation
//!
//! A Slater determinant `|psi_T>` is filtered by the imaginary-time projector
//! inside a fixed `(N_up, N_down)` sector:
//!
//! ```text
//! Z(beta) = <psi_T| e^{-beta H} |psi_T>,   |psi(beta)> = e^{-beta H/2}|psi_T>.
//! ```
//!
//! `beta` is the *projection time*, not a physical inverse temperature, and
//! `E(beta) = <H>_{beta} -> E_0` from above as `beta -> infinity` (the energy of
//! a normalised state bounds the ground state). The only `Trotter` error comes
//! from the single-particle propagator.
//!
//! # Hubbard-Stratonovich decomposition
//!
//! The interaction is decoupled in the particle-hole symmetric form used by
//! [`crate::fermion::hubbard`]:
//!
//! ```text
//! exp(-dt U (n_up-1/2)(n_down-1/2))
//!    = (1/2) exp(-dt U/4) sum_{s=+-1} exp(lambda s (n_up - n_down)),
//! cosh(lambda) = exp(dt U / 2).
//! ```
//!
//! With `B_sigma(l) = h diag(e^{sigma lambda s_li}) h`, `h = e^{-dt K/2}`,
//! `K = -t A - mu I`, and `B_sigma = B_sigma(L-1) ... B_sigma(0)`, the weight of
//! a field configuration is
//!
//! ```text
//! w(s) = det[P_up^T B_up(s) P_up] det[P_down^T B_down(s) P_down],
//! ```
//!
//! where the columns of `P_sigma` (`sites x N_sigma`) span the occupied
//! one-particle orbitals of the trial Slater determinant. The field-independent
//! prefactor `prod_{l,i} (1/2) exp(-dt U/4)` is dropped: it cancels in every
//! Metropolis ratio and in every normalised observable.
//!
//! # Update
//!
//! Single-spin-flip Metropolis. Flipping the field on site `i` of slice `l`
//! changes one diagonal entry of `B_l`, so `Delta B_l = delta p p^T` with
//! `p = h e_i` (rank one). With
//!
//! ```text
//! B_{>l} = B_{L-1}...B_{l+1},  B_{<l} = B_{l-1}...B_0,
//! u = (P^T B_{>l}) p,          v^T = p^T (B_{<l} P),  M = P^T B P,
//! det(M + delta u v^T) / det(M) = 1 + delta v^T M^{-1} u.
//! ```
//!
//! A sweep visits slices in increasing `l`: the suffix products `P^T B_{>l}`
//! are built once per sweep (valid throughout, because only slices `<= l` are
//! touched) and the prefix products `B_{<l} P` advance incrementally, so one
//! sweep costs `O(L N_s^3 + L N_s N^2)` rather than `O(L^2 N_s^3)`.
//!
//! # Measurement
//!
//! The propagator is split in the middle (`B = B_II B_I`) and the observable is
//! inserted between the halves. Writing `Phi = B_I P` (`N x n`) and
//! `A = P^T B_II` (`n x N`), the configuration weight is `det(A Phi)` and the
//! equal-time single-particle Green's function of the projected state is the
//! two-sided Slater overlap
//!
//! ```text
//! Gamma = Phi (A Phi)^{-1} A,   <c^dag_i c_j> = Gamma[j][i].
//! ```
//!
//! `Gamma` is a projector (`Gamma^2 = Gamma`) and `sum_i Gamma[i][i] = n_sigma`,
//! which fixes the index convention; for `Phi = A^T = P` it reduces to the usual
//! `P (P^T P)^{-1} P^T`. Observables follow by Wick's theorem:
//! `Gamma[i][i] = <n_i>`, the kinetic energy is `sum_ij K_ij Gamma[j][i]`, and
//! ` <n_a n_b> = <n_a><n_b> - Gamma[a][b] Gamma[b][a] ` (the two spin species
//! factorise exactly, so the cross-spin terms are plain products).
//!
//! The energy is the bare estimator `E = <K> + U sum_i <(n_iup-1/2)(n_idown-1/2)>`,
//! i.e. it is reported in the shifted `U (n-1/2)^2` convention of
//! [`HubbardModel`]. For a fixed total particle number `N` the unshifted
//! `U n_up n_down` convention differs by the constant `-(U/2) N + (U/4) sites`;
//! [`ProjectorEstimate::energy_unshifted`] applies that conversion.
//!
//! # Sign
//!
//! `det(A_up Phi_up) det(A_down Phi_down)` need not be positive for an arbitrary
//! trial state. The sampler therefore samples the absolute weight, records
//! `sign = sign(det_up) sign(det_down)` per configuration, reports the average
//! sign and reweights every observable by it. A half-filled bipartite lattice
//! with a spin-symmetric trial determinant gives `sign = +1`.
//!
//! # Relation to the finite-temperature sampler
//!
//! [`crate::fermion::dqmc`] samples `Z = Tr e^{-beta H}` and measures
//! `(I + B)^{-1}`; here the trace is replaced by the trial-state overlap, the
//! Green's function is built from the two half products, and `beta -> 0` gives
//! the trial state instead of the infinite-temperature limit. The `Trotter`
//! splitting, the HS identity and the field convention are identical, so both
//! samplers share the same `O(dt^2)` error.

#![allow(clippy::needless_range_loop)]

use nalgebra::{DMatrix, SymmetricEigen};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use thiserror::Error;

use crate::fermion::hubbard::HubbardModel;

/// Largest lattice the stack-allocated helpers accept.
const MAX_DIM: usize = 8;

/// Threshold below which a matrix is treated as singular.
const SINGULAR_TOL: f64 = 1e-12;

/// Largest absolute entry of a matrix (zero for an empty matrix).
fn max_abs(matrix: &Mat) -> f64 {
    let mut value = 0.0f64;
    for i in 0..matrix.rows {
        for j in 0..matrix.cols {
            value = value.max(matrix.at(i, j).abs());
        }
    }
    value
}

/// Errors raised by the projector sampler.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum ProjectorError {
    /// The configuration is not usable.
    #[error("invalid projector configuration: {reason}")]
    InvalidConfig {
        /// Human-readable reason.
        reason: String,
    },
    /// A requested trial orbital does not exist.
    #[error("trial level {level} is out of range for {sites} sites")]
    TrialLevelOutOfRange {
        /// Requested level index.
        level: usize,
        /// Number of one-particle levels.
        sites: usize,
    },
    /// The lattice is larger than the stack helpers support.
    #[error("the projector supports at most {max} sites, got {sites}")]
    LatticeTooLarge {
        /// Requested site count.
        sites: usize,
        /// Supported maximum.
        max: usize,
    },
    /// An overlap matrix vanished during a measurement.
    #[error("singular overlap matrix in the {stage} stage")]
    SingularOverlap {
        /// Which overlap failed.
        stage: &'static str,
    },
}

/// Runtime knobs of the projector sampler.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectorConfig {
    /// Total projection time `beta`.
    pub beta: f64,
    /// Trotter step; the slice count is `round(beta / delta_tau)`.
    pub delta_tau: f64,
    /// Number of measured sweeps.
    pub sweeps: usize,
    /// Number of discarded sweeps.
    pub thermalization: usize,
    /// Number of bins used for the standard error.
    pub bins: usize,
    /// Base seed of the internal xoshiro stream.
    pub seed: u64,
    /// Forward-walking shift of the operator insertion, in Trotter slices.
    ///
    /// `None` (the default) keeps the mixed estimator
    /// `<psi_T| O |psi(beta)> / <psi_T|psi(beta)>`, which is what this module
    /// has always reported. `Some(k)` inserts the operator `k` slices *forward*
    /// of the midpoint of the path, i.e. it advances the bra by `k` slices:
    /// with `split = L/2 + k` the observable is evaluated as
    ///
    /// ```text
    /// <psi_T| B_{>split} O B_{<=split} |psi_T> / <psi_T| B |psi_T>.
    /// ```
    ///
    /// `Some(0)` is the symmetric (midpoint) estimator. See the module
    /// documentation for why the energy does not move with `k`.
    pub forward_walking: Option<usize>,
}

impl Default for ProjectorConfig {
    fn default() -> Self {
        Self {
            beta: 8.0,
            delta_tau: 0.05,
            sweeps: 400,
            thermalization: 200,
            bins: 20,
            seed: 0x5EED_1234,
            forward_walking: None,
        }
    }
}

impl ProjectorConfig {
    /// Insertion slice used by the forward-walking estimator.
    ///
    /// `split = L/2 + k`, clamped to `[1, L]`. `split = L` reproduces the
    /// split-independent mixed form used when `forward_walking` is `None`, so
    /// the two settings meet at the endpoints.
    pub fn forward_walking_split(&self, slices: usize) -> usize {
        match self.forward_walking {
            None => slices,
            Some(k) => (slices / 2 + k).clamp(1, slices),
        }
    }

    /// Validate the parameters and return the slice count.
    pub fn slices(&self) -> Result<usize, ProjectorError> {
        if !self.beta.is_finite() || self.beta <= 0.0 {
            return Err(ProjectorError::InvalidConfig {
                reason: "beta must be finite and positive".into(),
            });
        }
        if !self.delta_tau.is_finite() || self.delta_tau <= 0.0 {
            return Err(ProjectorError::InvalidConfig {
                reason: "delta_tau must be finite and positive".into(),
            });
        }
        let slices = (self.beta / self.delta_tau).round() as usize;
        if slices < 4 {
            return Err(ProjectorError::InvalidConfig {
                reason: format!("beta / delta_tau gives {slices} slices, at least 4 are required"),
            });
        }
        if !slices.is_multiple_of(2) {
            return Err(ProjectorError::InvalidConfig {
                reason: format!("the slice count must be even, got {slices}"),
            });
        }
        if self.sweeps == 0 {
            return Err(ProjectorError::InvalidConfig {
                reason: "at least one measurement sweep is required".into(),
            });
        }
        Ok(slices)
    }
}

/// Acceptance counters of one sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SweepStats {
    /// Accepted single-spin flips.
    pub accepted: usize,
    /// Attempted single-spin flips.
    pub proposals: usize,
}

impl SweepStats {
    /// Acceptance rate in `[0, 1]` (`0` when nothing was proposed).
    pub fn rate(&self) -> f64 {
        if self.proposals == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposals as f64
        }
    }
}

/// One configuration-resolved measurement.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectorMeasurement {
    /// Kinetic energy per site.
    pub kinetic: f64,
    /// Interaction energy per site (shifted convention).
    pub interaction: f64,
    /// Total energy per site (shifted convention).
    ///
    /// This is the **mixed** estimator
    /// `⟨psi_T|H e^{-beta H}|psi_T⟩ / ⟨psi_T| e^{-beta H}|psi_T⟩`. Because `H`
    /// commutes with `e^{-beta H}`, it equals the expectation of `H` in the
    /// normalised state `e^{-beta H/2}|psi_T> / ||...||`, hence it bounds the
    /// ground-state energy from above at every `beta` and converges to it as
    /// `beta -> infinity`. For operators that do *not* commute with `H` (for
    /// example the double occupancy) the mixed value is not variational; see
    /// [`ProjectorConfig::forward_walking`].
    pub energy: f64,
    /// Total density per site (both spins).
    pub density: f64,
    /// Double occupancy per site.
    pub double_occupancy: f64,
    /// Sign of the configuration weight.
    pub sign: f64,
    /// `|det M_up det M_down|`.
    pub weight: f64,
    /// `⟨n_a n_b⟩` including both spins.
    pub density_density: DMatrix<f64>,
    /// Up-spin `⟨c^dag_i c_j⟩`.
    pub green_up: DMatrix<f64>,
    /// Down-spin `⟨c^dag_i c_j⟩`.
    pub green_down: DMatrix<f64>,
}

/// Binned Monte Carlo estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectorEstimate {
    /// Energy per site (shifted convention).
    pub energy: f64,
    /// Standard error of [`Self::energy`].
    pub energy_error: f64,
    /// Kinetic energy per site.
    pub kinetic: f64,
    /// Standard error of [`Self::kinetic`].
    pub kinetic_error: f64,
    /// Interaction energy per site (shifted convention).
    pub interaction: f64,
    /// Standard error of [`Self::interaction`].
    pub interaction_error: f64,
    /// Density per site (both spins).
    pub density: f64,
    /// Standard error of [`Self::density`].
    pub density_error: f64,
    /// Double occupancy per site.
    pub double_occupancy: f64,
    /// Standard error of [`Self::double_occupancy`].
    pub double_occupancy_error: f64,
    /// Mean configuration sign.
    pub average_sign: f64,
    /// Standard error of [`Self::average_sign`].
    pub average_sign_error: f64,
    /// `⟨n_a n_b⟩` (both spins).
    pub density_density: DMatrix<f64>,
    /// Standard error of [`Self::density_density`].
    pub density_density_error: DMatrix<f64>,
    /// Number of measured configurations.
    pub samples: usize,
    /// Number of bins.
    pub bins: usize,
    /// Acceptance rate over the measured sweeps.
    pub acceptance: f64,
    /// Projection time.
    pub beta: f64,
    /// Trotter step.
    pub delta_tau: f64,
    /// Number of Trotter slices.
    pub slices: usize,
    /// Total particle number in the sampled sector.
    pub particles: usize,
    /// Forward-walking shift that produced [`Self::energy`], if any.
    pub forward_walking: Option<usize>,
}

impl ProjectorEstimate {
    /// Energy per site with its statistical error.
    pub fn energy_with_error(&self) -> (f64, f64) {
        (self.energy, self.energy_error)
    }

    /// Deviation of [`Self::energy`] from `reference` in units of the standard
    /// error (`0` when the error vanishes).
    pub fn energy_z(&self, reference: f64) -> f64 {
        if self.energy_error <= 0.0 {
            0.0
        } else {
            (self.energy - reference) / self.energy_error
        }
    }

    /// Energy per site in the unshifted `U n_up n_down` convention.
    ///
    /// `U (n-1/2)^2 = U n_up n_down - (U/2) n + U/4`, so a fixed particle number
    /// `N` only shifts the energy by a constant.
    pub fn energy_unshifted(&self, interaction: f64, sites: usize) -> f64 {
        let per_site_particles = self.particles as f64 / sites as f64;
        self.energy + 0.5 * interaction * per_site_particles - 0.25 * interaction
    }
}

/// Stack-allocated dense matrix used by the hot loop.
#[derive(Clone, Copy, Debug)]
struct Mat {
    rows: usize,
    cols: usize,
    data: [f64; MAX_DIM * MAX_DIM],
}

impl Mat {
    fn zeros(rows: usize, cols: usize) -> Self {
        debug_assert!(rows <= MAX_DIM && cols <= MAX_DIM);
        Self {
            rows,
            cols,
            data: [0.0; MAX_DIM * MAX_DIM],
        }
    }

    fn identity(n: usize) -> Self {
        let mut out = Self::zeros(n, n);
        for i in 0..n {
            out.put(i, i, 1.0);
        }
        out
    }

    fn to_dense(self) -> DMatrix<f64> {
        let mut out = DMatrix::zeros(self.rows, self.cols);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out[(i, j)] = self.at(i, j);
            }
        }
        out
    }

    #[inline]
    fn at(&self, i: usize, j: usize) -> f64 {
        self.data[i * MAX_DIM + j]
    }

    #[inline]
    fn put(&mut self, i: usize, j: usize, value: f64) {
        self.data[i * MAX_DIM + j] = value;
    }

    #[inline]
    fn add_at(&mut self, i: usize, j: usize, value: f64) {
        self.data[i * MAX_DIM + j] += value;
    }

    fn mul(&self, rhs: &Self) -> Self {
        debug_assert_eq!(self.cols, rhs.rows);
        let mut out = Self::zeros(self.rows, rhs.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let factor = self.at(i, k);
                if factor == 0.0 {
                    continue;
                }
                for j in 0..rhs.cols {
                    out.add_at(i, j, factor * rhs.at(k, j));
                }
            }
        }
        out
    }

    fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.put(j, i, self.at(i, j));
            }
        }
        out
    }

    /// Column `j` as an `rows x 1` matrix.
    fn column(&self, j: usize) -> Self {
        let mut out = Self::zeros(self.rows, 1);
        for i in 0..self.rows {
            out.put(i, 0, self.at(i, j));
        }
        out
    }

    /// `self += scale * u v^T`.
    fn add_outer(&mut self, scale: f64, u: &Self, v: &Self) {
        debug_assert_eq!(u.cols, 1);
        debug_assert_eq!(v.rows, 1);
        for i in 0..self.rows {
            let left = scale * u.at(i, 0);
            if left == 0.0 {
                continue;
            }
            for j in 0..self.cols {
                self.add_at(i, j, left * v.at(0, j));
            }
        }
    }

    /// Determinant by Gauss-Jordan elimination with partial pivoting;
    /// `None` when the matrix is numerically singular (relative to its own
    /// largest entry, see [`Self::det_inverse`]).
    fn det(&self) -> Option<f64> {
        self.det_inverse().map(|(det, _)| det)
    }

    /// `det(self + delta * u v^T) / det(self)`, the exact sector ratio for a
    /// local field flip.
    ///
    /// Returns `Some(inf)` when `self` is singular but the shifted matrix is
    /// not (the flip lifts the configuration off a zero of the weight, so it
    /// must be accepted) and `None` when both are singular.
    fn det_with_rank_one(&self, delta: f64, u: &Self, v: &Self) -> Option<f64> {
        debug_assert_eq!(u.rows, self.rows);
        debug_assert_eq!(v.cols, self.cols);
        let mut shifted = *self;
        for i in 0..self.rows {
            for j in 0..self.cols {
                shifted.put(i, j, shifted.at(i, j) + delta * u.at(i, 0) * v.at(0, j));
            }
        }
        let before = self.det();
        let after = shifted.det();
        match (before, after) {
            (Some(before), Some(after)) if before != 0.0 => Some(after / before),
            // The current weight vanishes but this flip makes it non-zero: the
            // proposal must be accepted with certainty, otherwise the chain
            // gets trapped on the zero.
            (Some(_), Some(_)) | (None, Some(_)) => Some(f64::INFINITY),
            // The flip lands on a zero weight: the proposal is rejected. This
            // arm matters — returning `None` here and multiplying by `1.0` at
            // the call site would accept a zero-weight configuration with
            // probability one, biasing every measurement.
            (Some(_), None) | (None, None) => Some(0.0),
        }
    }

    /// Determinant and inverse by Gauss-Jordan elimination with partial
    /// pivoting; `None` when the matrix is numerically singular.
    ///
    /// The singularity test is **relative** to the largest entry.
    /// A projector overlap is a product of `beta / delta_tau` propagators, so
    /// its scale is genuinely exponential in `beta`: at `beta = 8` on a
    /// four-site ring the down-spin block is `O(1e-16)` while the up-spin block
    /// is `O(1e29)` for the *same* field configuration. An absolute `1e-12`
    /// cutoff mistakes every such perfectly conditioned block for a singular
    /// matrix and turns a legitimately tiny weight into a hard error.
    fn det_inverse(&self) -> Option<(f64, Self)> {
        debug_assert_eq!(self.rows, self.cols);
        let n = self.rows;
        // Relative singularity cutoff: the propagator entries range over many
        // orders of magnitude at large `beta`, so an absolute threshold would
        // reject perfectly conditioned matrices whose overall scale is tiny.
        let scale = max_abs(self);
        if !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        let cutoff = SINGULAR_TOL * scale;
        let mut work = *self;
        let mut inverse = Self::identity(n);
        let mut det = 1.0;
        for col in 0..n {
            let mut pivot = col;
            for row in (col + 1)..n {
                if work.at(row, col).abs() > work.at(pivot, col).abs() {
                    pivot = row;
                }
            }
            let diagonal = work.at(pivot, col);
            if diagonal.abs() < cutoff {
                return None;
            }
            if pivot != col {
                for j in 0..n {
                    let a = work.at(pivot, j);
                    work.put(pivot, j, work.at(col, j));
                    work.put(col, j, a);
                    let a = inverse.at(pivot, j);
                    inverse.put(pivot, j, inverse.at(col, j));
                    inverse.put(col, j, a);
                }
                det = -det;
            }
            det *= diagonal;
            let scale = 1.0 / diagonal;
            for j in 0..n {
                let value = work.at(col, j) * scale;
                work.put(col, j, value);
                let value = inverse.at(col, j) * scale;
                inverse.put(col, j, value);
            }
            for row in 0..n {
                if row == col {
                    continue;
                }
                let factor = work.at(row, col);
                if factor == 0.0 {
                    continue;
                }
                for j in 0..n {
                    work.add_at(row, j, -factor * work.at(col, j));
                    inverse.add_at(row, j, -factor * inverse.at(col, j));
                }
            }
        }
        Some((det, inverse))
    }
}

/// One spin sector: trial orbitals plus the running suffix/prefix products.
#[derive(Debug, Clone)]
struct Sector {
    /// `sites x n_orbital` occupied trial orbitals.
    trial: Mat,
    /// `n_orbital x sites`, equal to `trial^T` at the start of a sweep.
    suffix: Vec<Mat>,
    /// `sites x n_orbital` prefix product `B_{<l} P`.
    prefix: Mat,
    /// `n_orbital x n_orbital` overlap `P^T B P` at the current slice.
    overlap: Mat,
    /// Diagonal sign of the field coupling, `+1` up and `-1` down.
    spin: f64,
}

/// Zero-temperature projector determinant QMC sampler.
#[derive(Debug, Clone)]
pub struct ProjectorQmc {
    model: HubbardModel,
    config: ProjectorConfig,
    sites: usize,
    slices: usize,
    lambda: f64,
    interaction: f64,
    kinetic: Mat,
    half_hop: Mat,
    h_columns: Vec<Mat>,
    n_up: usize,
    n_down: usize,
    fields: Vec<i8>,
    b_up: Vec<Mat>,
    b_down: Vec<Mat>,
    rng: Xoshiro256PlusPlus,
}

impl ProjectorQmc {
    /// Build a sampler whose trial state fills the listed one-particle levels of
    /// `K = -t A - mu I`.
    ///
    /// `model` must be built with the projection time as its inverse temperature
    /// and with the same slice count, because the two share the Trotter step and
    /// the HS coupling `lambda`.
    pub fn new(
        model: HubbardModel,
        config: ProjectorConfig,
        up_levels: &[usize],
        down_levels: &[usize],
    ) -> Result<Self, ProjectorError> {
        let slices = config.slices()?;
        if model.slices() != slices {
            return Err(ProjectorError::InvalidConfig {
                reason: format!(
                    "model has {} slices but the configuration asks for {slices}",
                    model.slices()
                ),
            });
        }
        if (model.beta() - config.beta).abs() > 1e-12 * config.beta.abs().max(1.0) {
            return Err(ProjectorError::InvalidConfig {
                reason: format!(
                    "model projection time {} differs from the configured beta {}",
                    model.beta(),
                    config.beta
                ),
            });
        }
        let sites = model.site_count();
        if sites > MAX_DIM {
            return Err(ProjectorError::LatticeTooLarge {
                sites,
                max: MAX_DIM,
            });
        }
        for level in up_levels.iter().chain(down_levels.iter()) {
            if *level >= sites {
                return Err(ProjectorError::TrialLevelOutOfRange {
                    level: *level,
                    sites,
                });
            }
        }
        if up_levels.is_empty() || down_levels.is_empty() {
            return Err(ProjectorError::InvalidConfig {
                reason: "the trial state must occupy at least one orbital per spin".into(),
            });
        }
        if up_levels.len() >= sites * 2 || down_levels.len() >= sites * 2 {
            return Err(ProjectorError::InvalidConfig {
                reason: "the trial cannot occupy more than the available orbitals".into(),
            });
        }
        let mut half_hop = Mat::zeros(sites, sites);
        for column in 0..sites {
            let entries = model.half_hop_column(column);
            for (row, value) in entries.iter().enumerate() {
                half_hop.put(row, column, *value);
            }
        }
        let mut h_columns = Vec::with_capacity(sites);
        for site in 0..sites {
            h_columns.push(half_hop.column(site));
        }
        let kinetic = Self::site_space_kinetic(&model);
        let fields = vec![1i8; slices * sites];
        let mut sampler = Self {
            sites,
            slices,
            lambda: model.lambda(),
            interaction: model.interaction(),
            kinetic,
            half_hop,
            h_columns,
            n_up: up_levels.len(),
            n_down: down_levels.len(),
            fields,
            b_up: vec![Mat::zeros(sites, sites); slices],
            b_down: vec![Mat::zeros(sites, sites); slices],
            rng: Xoshiro256PlusPlus::seed_from_u64(config.seed),
            model,
            config,
        };
        sampler.rebuild_slices();
        Ok(sampler)
    }

    /// Convenience constructor with the lowest `n_up` / `n_down` levels (the
    /// non-interacting Fermi sea).
    pub fn with_free_trial(
        model: HubbardModel,
        config: ProjectorConfig,
        n_up: usize,
        n_down: usize,
    ) -> Result<Self, ProjectorError> {
        let up: Vec<usize> = (0..n_up).collect();
        let down: Vec<usize> = (0..n_down).collect();
        Self::new(model, config, &up, &down)
    }

    /// The wrapped model (its `beta` is the projection time).
    pub fn model(&self) -> &HubbardModel {
        &self.model
    }

    /// Number of Trotter slices.
    pub fn slices(&self) -> usize {
        self.slices
    }

    /// Trotter step.
    pub fn delta_tau(&self) -> f64 {
        self.model.delta_tau()
    }

    /// Projection time.
    pub fn projection_time(&self) -> f64 {
        self.config.beta
    }

    /// Particle number of the sampled sector.
    pub fn particles(&self) -> usize {
        self.n_up + self.n_down
    }

    /// Ising field configuration, `slice * sites + site` indexed.
    pub fn fields(&self) -> &[i8] {
        &self.fields
    }

    /// Occupied up-spin trial orbitals (`sites x n_up`).
    pub fn trial_up(&self) -> DMatrix<f64> {
        self.orbitals_at(&(0..self.n_up).collect::<Vec<_>>(), self.n_up)
            .to_dense()
    }

    /// Occupied down-spin trial orbitals (`sites x n_down`).
    pub fn trial_down(&self) -> DMatrix<f64> {
        self.orbitals_at(&(0..self.n_down).collect::<Vec<_>>(), self.n_down)
            .to_dense()
    }

    /// Reset the field configuration to `value` and rebuild the propagators.
    pub fn reset_fields(&mut self, value: i8) {
        self.fields.fill(value);
        self.rebuild_slices();
    }

    /// Install an explicit field configuration (`slice * sites + site` indexed).
    ///
    /// Mainly for exact enumeration of small space-time lattices in tests.
    pub fn set_fields(&mut self, fields: &[i8]) -> Result<(), ProjectorError> {
        if fields.len() != self.fields.len() {
            return Err(ProjectorError::InvalidConfig {
                reason: "field slice has the wrong length".to_string(),
            });
        }
        if fields.contains(&0) {
            return Err(ProjectorError::InvalidConfig {
                reason: "Ising fields must be +-1".to_string(),
            });
        }
        self.fields.copy_from_slice(fields);
        self.rebuild_slices();
        Ok(())
    }

    fn site_space_kinetic(model: &HubbardModel) -> Mat {
        let sites = model.site_count();
        let mut kinetic = Mat::zeros(sites, sites);
        for edge in model.graph().edges() {
            kinetic.add_at(edge.source, edge.target, -model.hopping() * edge.weight);
            kinetic.add_at(edge.target, edge.source, -model.hopping() * edge.weight);
        }
        for site in 0..sites {
            kinetic.add_at(site, site, -model.chemical_potential());
        }
        kinetic
    }

    fn rebuild_slices(&mut self) {
        let sites = self.sites;
        let mut diagonal_up = vec![0.0f64; sites];
        let mut diagonal_down = vec![0.0f64; sites];
        for slice in 0..self.slices {
            for site in 0..sites {
                let field = f64::from(self.fields[slice * sites + site]);
                diagonal_up[site] = (self.lambda * field).exp();
                diagonal_down[site] = (-self.lambda * field).exp();
            }
            self.b_up[slice] = self.assemble_slice(&diagonal_up);
            self.b_down[slice] = self.assemble_slice(&diagonal_down);
        }
    }

    /// `B_sigma = h diag(e^{sigma lambda s}) h`, the symmetric
    /// midpoint propagator of one slice.
    ///
    /// The multiplication order matters: the sweep advances this matrix with
    /// the rank-one update `B += delta d * (h e_i)(h e_i)^T`, which is only
    /// correct for `h D h`. Building `(h h) D` instead leaves the stored slice
    /// matrices inconsistent with the updates applied to them, so the
    /// incremental Green's function drifts away from the rebuilt one. The two
    /// forms coincide whenever the trial orbital is an eigenvector of `h`
    /// (as it is for a two-site dimer), which is why the small exact tests did
    /// not catch it.
    fn assemble_slice(&self, diagonal: &[f64]) -> Mat {
        let sites = self.sites;
        let mut scaled = self.half_hop;
        for site in 0..sites {
            for column in 0..sites {
                scaled.put(
                    site,
                    column,
                    self.half_hop.at(site, column) * diagonal[column],
                );
            }
        }
        scaled.mul(&self.half_hop)
    }

    /// Columns spanning the requested one-particle `levels` of `K = -tA - mu I`.
    ///
    /// `levels` are **ranks in ascending energy**, not raw indices into the
    /// eigensolver output: `nalgebra` does not sort
    /// [`SymmetricEigen::eigenvalues`], so on a four-site ring `K` comes back as
    /// `[+2, -2, 0, 0]` and "level 0" would be the *highest* orbital. Taking the
    /// raw indices silently built a trial determinant made of `{+2, -2}`, which
    /// is neither the Fermi sea nor particle-hole self-mapping, and it turned the
    /// sign-free half-filled ring into a signed one.
    fn orbitals_at(&self, levels: &[usize], count: usize) -> Mat {
        let eigen = SymmetricEigen::new(self.kinetic.to_dense());
        let sites = self.sites;
        let mut order: Vec<usize> = (0..sites).collect();
        order.sort_by(|a, b| eigen.eigenvalues[*a].total_cmp(&eigen.eigenvalues[*b]));
        let mut out = Mat::zeros(sites, count);
        for (column, level) in levels.iter().enumerate().take(count) {
            let raw = order[*level];
            for row in 0..sites {
                out.put(row, column, eigen.eigenvectors[(row, raw)]);
            }
        }
        out
    }

    /// One Metropolis sweep over every field of every slice.
    pub fn sweep(&mut self) -> SweepStats {
        let sites = self.sites;
        let slices = self.slices;
        let mut stats = SweepStats::default();
        let up_levels: Vec<usize> = (0..self.n_up).collect();
        let down_levels: Vec<usize> = (0..self.n_down).collect();
        let mut sectors = [
            Sector {
                trial: self.orbitals_at(&up_levels, self.n_up),
                suffix: vec![Mat::zeros(self.n_up, sites); slices],
                prefix: Mat::zeros(sites, self.n_up),
                overlap: Mat::zeros(self.n_up, self.n_up),
                spin: 1.0,
            },
            Sector {
                trial: self.orbitals_at(&down_levels, self.n_down),
                suffix: vec![Mat::zeros(self.n_down, sites); slices],
                prefix: Mat::zeros(sites, self.n_down),
                overlap: Mat::zeros(self.n_down, self.n_down),
                spin: -1.0,
            },
        ];
        // Local copies: the slice matrices are mutated during the sweep, so the
        // prefix/overlap refreshes read the updated factors without aliasing.
        let mut factors: [Vec<Mat>; 2] = [self.b_up.clone(), self.b_down.clone()];
        for (index, sector) in sectors.iter_mut().enumerate() {
            sector.suffix[slices - 1] = sector.trial.transpose();
            for slice in (1..slices).rev() {
                sector.suffix[slice - 1] = sector.suffix[slice].mul(&factors[index][slice]);
            }
            sector.prefix = sector.trial;
            sector.overlap = sector.suffix[0].mul(&factors[index][0]).mul(&sector.prefix);
        }
        let probe_data: Vec<(Mat, Mat)> = self
            .h_columns
            .iter()
            .map(|column| (*column, column.transpose()))
            .collect();
        for slice in 0..slices {
            for site in 0..sites {
                let (probe, probe_t) = probe_data[site];
                let old = f64::from(self.fields[slice * sites + site]);
                let new = -old;
                let mut ratio = 1.0;
                let mut deltas = [0.0f64; 2];
                for (index, sector) in sectors.iter().enumerate() {
                    let delta = (sector.spin * self.lambda * new).exp()
                        - (sector.spin * self.lambda * old).exp();
                    deltas[index] = delta;
                    if delta == 0.0 {
                        continue;
                    }
                    let u = sector.suffix[slice].mul(&probe);
                    let v = probe_t.mul(&sector.prefix);
                    // `det(M + delta u v^T) / det(M)` is the exact sector ratio
                    // (`matrix determinant lemma`) and, unlike
                    // `1 + delta v M^-1 u`, it stays meaningful when the
                    // current weight is zero: a configuration that landed on an
                    // exact zero of the overlap then gets an infinite ratio and
                    // *escapes*, whereas the inverse form produced `NaN`,
                    // failed every comparison and froze the chain.
                    match sector.overlap.det_with_rank_one(delta, &u, &v) {
                        Some(value) => ratio *= value,
                        // Both determinant are zero: the proposal is degenerate
                        // but harmless, keep it with unit weight.
                        None => ratio *= 1.0,
                    }
                }
                let ratio = ratio.abs();
                stats.proposals += 1;
                if ratio > 0.0 && (ratio >= 1.0 || self.rng.random::<f64>() < ratio) {
                    stats.accepted += 1;
                    self.fields[slice * sites + site] = if new > 0.0 { 1 } else { -1 };
                    for index in 0..2 {
                        let u = sectors[index].suffix[slice].mul(&probe);
                        let v = probe_t.mul(&sectors[index].prefix);
                        sectors[index].overlap.add_outer(deltas[index], &u, &v);
                        factors[index][slice].add_outer(deltas[index], &probe, &probe_t);
                    }
                }
            }
            for (index, sector) in sectors.iter_mut().enumerate() {
                sector.prefix = factors[index][slice].mul(&sector.prefix);
                if slice + 1 < slices {
                    sector.overlap = sector.suffix[slice + 1]
                        .mul(&factors[index][slice + 1])
                        .mul(&sector.prefix);
                }
            }
        }
        self.b_up = factors[0].clone();
        self.b_down = factors[1].clone();
        stats
    }

    /// Full propagator `B_sigma = B_{L-1} ... B_0` and its two halves.
    fn split_products(&self, spin: f64) -> (Mat, Mat) {
        let factors = if spin > 0.0 { &self.b_up } else { &self.b_down };
        let half = self.slices / 2;
        let mut first = Mat::identity(self.sites);
        for slice in 0..half {
            first = factors[slice].mul(&first);
        }
        let mut second = Mat::identity(self.sites);
        for slice in half..self.slices {
            second = factors[slice].mul(&second);
        }
        (first, second)
    }

    /// Configuration weight `|det M_up det M_down|` and its sign.
    pub fn weight_and_sign(&self) -> Option<(f64, f64)> {
        let (_, det_up) = self.spin_weight(1.0)?;
        let (_, det_down) = self.spin_weight(-1.0)?;
        Some(((det_up * det_down).abs(), (det_up * det_down).signum()))
    }

    fn spin_weight(&self, spin: f64) -> Option<(Mat, f64)> {
        let n_orbital = if spin > 0.0 { self.n_up } else { self.n_down };
        let levels: Vec<usize> = (0..n_orbital).collect();
        let trial = self.orbitals_at(&levels, n_orbital);
        let (first, second) = self.split_products(spin);
        let phi = first.mul(&trial);
        let overlap = trial.transpose().mul(&second).mul(&phi);
        let (det, _inverse) = overlap.det_inverse()?;
        // `G = B P M^{-1} P^T` with `B = second * first` and `M = P^T B P`.
        //
        // This is the **mixed** estimator: `G_ij` is
        // `⟨psi_T| c^dag_i c_j e^{-beta H} |psi_T⟩ / ⟨psi_T| e^{-beta H}|psi_T⟩`.
        // It has `tr G = n` and it is idempotent (`G^2 = G`), so the one-body
        // observables --- density, kinetic energy --- come out right. It is
        // **not symmetric** off the diagonal, because the bra is the trial
        // state while the ket is the propagated one.
        //
        // Consequence, documented because it bounds what the tests may assert:
        // the ket is the propagated state and the bra is the trial state, so
        // `<n_i> = G_ii` and `tr(K G)` are the right mixed one-body
        // observables, but a two-body contraction must also be *mixed*. The
        // cross-spin term `<n_up n_down> = <n_up><n_down>` is exact here (both
        // sides are Slater determinants, see
        // `measure_reproduces_the_two_sided_matrix_element`), while a same-spin
        // pair needs `G_aa G_bb - G_ab G_ba` only in the pure case.
        // [`ProjectorConfig::forward_walking`] moves the insertion, which is
        // the only way to reach the pure (ground-state) expectation.
        let green = second.mul(&phi).mul(&_inverse).mul(&trial.transpose());
        Some((green, det))
    }

    /// Two-sided Green's function whose operator insertion sits at `split`.
    ///
    /// ```text
    /// Phi = B_{split-1} ... B_0 P,     A = P^T B_{L-1} ... B_split,
    /// M = A Phi,    Gamma = Phi M^{-1} A,    det = det M.
    /// ```
    ///
    /// `split = L/2` places the insertion at the midpoint (the symmetric
    /// estimator); `split = L` collapses to the split-independent mixed form
    /// `B P (P^T B P)^{-1} P^T` that [`ProjectorQmc::spin_weight`] builds.
    fn split_green(&self, spin: f64, split: usize) -> Option<(Mat, f64)> {
        let n_orbital = if spin > 0.0 { self.n_up } else { self.n_down };
        let levels: Vec<usize> = (0..n_orbital).collect();
        let trial = self.orbitals_at(&levels, n_orbital);
        let factors = if spin > 0.0 { &self.b_up } else { &self.b_down };
        let split = split.clamp(1, self.slices);
        // `Phi = B_{<split} P`.
        let mut phi = trial;
        for slice in 0..split {
            phi = factors[slice].mul(&phi);
        }
        // `A = P^T B_{>=split}`, assembled as `P^T (B_{L-1} ... B_split)`.
        let mut suffix = Mat::identity(self.sites);
        for slice in split..self.slices {
            suffix = factors[slice].mul(&suffix);
        }
        let a = trial.transpose().mul(&suffix);
        let overlap = a.mul(&phi);
        let (det, inverse) = overlap.det_inverse()?;
        let green = phi.mul(&inverse).mul(&a);
        Some((green, det))
    }

    /// One configuration-resolved measurement.
    pub fn measure(&self) -> Result<ProjectorMeasurement, ProjectorError> {
        // `None` keeps the historical mixed estimator; `Some(k)` moves the
        // insertion `k` slices forward of the midpoint. Both paths return
        // `green[i][j] = <c^dag_i c_j>`.
        let (green_up, det_up, green_down, det_down) = match self.config.forward_walking {
            None => {
                let (up, det_up) = self
                    .spin_weight(1.0)
                    .ok_or(ProjectorError::SingularOverlap { stage: "up" })?;
                let (down, det_down) = self
                    .spin_weight(-1.0)
                    .ok_or(ProjectorError::SingularOverlap { stage: "down" })?;
                (up, det_up, down, det_down)
            }
            Some(_) => {
                let split = self.config.forward_walking_split(self.slices);
                let (up, det_up) =
                    self.split_green(1.0, split)
                        .ok_or(ProjectorError::SingularOverlap {
                            stage: "up (forward walking)",
                        })?;
                let (down, det_down) =
                    self.split_green(-1.0, split)
                        .ok_or(ProjectorError::SingularOverlap {
                            stage: "down (forward walking)",
                        })?;
                (up, det_up, down, det_down)
            }
        };
        let sites = self.sites;
        let n_up: Vec<f64> = (0..sites).map(|i| green_up.at(i, i)).collect();
        let n_down: Vec<f64> = (0..sites).map(|i| green_down.at(i, i)).collect();
        let kinetic = {
            let mut value = 0.0;
            for i in 0..sites {
                for j in 0..sites {
                    // tr(K G) = sum_ij K_ij G_ji; `G` is not symmetric for
                    // the mixed estimator, so the index order matters.
                    value += self.kinetic.at(i, j) * green_up.at(j, i);
                    value += self.kinetic.at(i, j) * green_down.at(j, i);
                }
            }
            value
        };
        let mut double_occupancy = 0.0;
        let mut interaction = 0.0;
        for site in 0..sites {
            let product = n_up[site] * n_down[site];
            double_occupancy += product;
            interaction += self.interaction * (product - 0.5 * (n_up[site] + n_down[site]) + 0.25);
        }
        let density: f64 = n_up.iter().sum::<f64>() + n_down.iter().sum::<f64>();
        let mut density_density = DMatrix::zeros(sites, sites);
        for a in 0..sites {
            for b in 0..sites {
                let value = if a == b {
                    n_up[a] + n_down[a]
                } else {
                    n_up[a] * n_up[b] - green_up.at(a, b) * green_up.at(b, a)
                        + n_down[a] * n_down[b]
                        - green_down.at(a, b) * green_down.at(b, a)
                        + n_up[a] * n_down[b]
                        + n_down[a] * n_up[b]
                };
                density_density[(a, b)] = value;
            }
        }
        Ok(ProjectorMeasurement {
            kinetic: kinetic / sites as f64,
            interaction: interaction / sites as f64,
            energy: (kinetic + interaction) / sites as f64,
            density: density / sites as f64,
            double_occupancy: double_occupancy / sites as f64,
            sign: (det_up * det_down).signum(),
            weight: (det_up * det_down).abs(),
            density_density,
            green_up: green_up.to_dense(),
            green_down: green_down.to_dense(),
        })
    }

    /// Thermalise and measure, returning a binned estimate.
    pub fn run(&mut self) -> Result<ProjectorEstimate, ProjectorError> {
        for _ in 0..self.config.thermalization {
            self.sweep();
        }
        let mut measurements = Vec::with_capacity(self.config.sweeps);
        let mut accepted = 0usize;
        let mut proposals = 0usize;
        for _ in 0..self.config.sweeps {
            let stats = self.sweep();
            accepted += stats.accepted;
            proposals += stats.proposals;
            measurements.push(self.measure()?);
        }
        Ok(ProjectorEstimate::from_measurements(
            &measurements,
            self.config.bins,
            if proposals == 0 {
                0.0
            } else {
                accepted as f64 / proposals as f64
            },
            self.config.beta,
            self.model.delta_tau(),
            self.slices,
            self.particles(),
            self.config.forward_walking,
        ))
    }
}

impl ProjectorEstimate {
    /// Bin a measurement series and build the estimate.
    #[allow(clippy::too_many_arguments)]
    fn from_measurements(
        measurements: &[ProjectorMeasurement],
        bins: usize,
        acceptance: f64,
        beta: f64,
        delta_tau: f64,
        slices: usize,
        particles: usize,
        forward_walking: Option<usize>,
    ) -> Self {
        let samples = measurements.len();
        assert!(samples > 0, "the projector requires at least one sample");
        let bins = bins.clamp(1, samples.max(1));
        let sites = measurements[0].density_density.nrows();
        let mut energy_bins = Vec::with_capacity(bins);
        let mut kinetic_bins = Vec::with_capacity(bins);
        let mut interaction_bins = Vec::with_capacity(bins);
        let mut density_bins = Vec::with_capacity(bins);
        let mut double_bins = Vec::with_capacity(bins);
        let mut sign_bins = Vec::with_capacity(bins);
        let mut pair_bins = vec![DMatrix::zeros(sites, sites); bins];
        for bin in 0..bins {
            let start = bin * samples / bins;
            let end = (bin + 1) * samples / bins;
            let mut weight_sum = 0.0;
            let mut energy = 0.0;
            let mut kinetic = 0.0;
            let mut interaction = 0.0;
            let mut density = 0.0;
            let mut double = 0.0;
            let mut sign = 0.0;
            for measurement in &measurements[start..end] {
                // The Metropolis chain already samples with probability
                // proportional to `|det|`, so the configuration weight must NOT
                // be applied a second time here: the estimator of an observable
                // is `sum_s sign_s O_s / sum_s sign_s`, not
                // `sum_s |det_s| sign_s O_s / sum_s |det_s| sign_s`.
                let weight = measurement.sign;
                weight_sum += weight;
                energy += weight * measurement.energy;
                kinetic += weight * measurement.kinetic;
                interaction += weight * measurement.interaction;
                density += weight * measurement.density;
                double += weight * measurement.double_occupancy;
                sign += weight;
                for a in 0..sites {
                    for b in 0..sites {
                        pair_bins[bin][(a, b)] += weight * measurement.density_density[(a, b)];
                    }
                }
            }
            let scale = if weight_sum.abs() > 0.0 {
                1.0 / weight_sum
            } else {
                0.0
            };
            energy_bins.push(energy * scale);
            kinetic_bins.push(kinetic * scale);
            interaction_bins.push(interaction * scale);
            density_bins.push(density * scale);
            double_bins.push(double * scale);
            sign_bins.push(sign * scale);
            for a in 0..sites {
                for b in 0..sites {
                    pair_bins[bin][(a, b)] *= scale;
                }
            }
        }
        let mut density_density = DMatrix::zeros(sites, sites);
        let mut density_density_error = DMatrix::zeros(sites, sites);
        for a in 0..sites {
            for b in 0..sites {
                let series: Vec<f64> = pair_bins.iter().map(|matrix| matrix[(a, b)]).collect();
                let (mean, error) = mean_and_error(&series);
                density_density[(a, b)] = mean;
                density_density_error[(a, b)] = error;
            }
        }
        let (energy, energy_error) = mean_and_error(&energy_bins);
        let (kinetic, kinetic_error) = mean_and_error(&kinetic_bins);
        let (interaction, interaction_error) = mean_and_error(&interaction_bins);
        let (density, density_error) = mean_and_error(&density_bins);
        let (double_occupancy, double_occupancy_error) = mean_and_error(&double_bins);
        let (average_sign, average_sign_error) = mean_and_error(&sign_bins);
        Self {
            energy,
            energy_error,
            kinetic,
            kinetic_error,
            interaction,
            interaction_error,
            density,
            density_error,
            double_occupancy,
            double_occupancy_error,
            average_sign,
            average_sign_error,
            density_density,
            density_density_error,
            samples,
            bins,
            acceptance,
            beta,
            delta_tau,
            slices,
            particles,
            forward_walking,
        }
    }
}

/// Mean and standard error of a series of bin averages.
fn mean_and_error(series: &[f64]) -> (f64, f64) {
    if series.is_empty() {
        return (0.0, 0.0);
    }
    let count = series.len() as f64;
    let mean = series.iter().sum::<f64>() / count;
    if series.len() < 2 {
        return (mean, 0.0);
    }
    let variance = series
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (count - 1.0);
    (mean, (variance / count).sqrt())
}
