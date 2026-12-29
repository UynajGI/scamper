//! Matrix product state (MPS) trial states on a finite spin chain.
//!
//! # The state
//!
//! An MPS writes the amplitudes of a spin-1/2 chain as a product of matrices,
//!
//! ```text
//! ⟨σ|ψ⟩ = A^{σ_0}_0 A^{σ_1}_1 … A^{σ_{N−1}}_{N−1} ,
//! ```
//!
//! where `σ_i ∈ {↓, ↑}` and `A^{σ_i}_i` is a `d_i × d_{i+1}` matrix. The
//! `d_i` are the *bond dimensions*: `d_0 = d_N = 1` (open boundary
//! conditions) and `d_i ≤ min(D, 2^i, 2^{N−i})` for a maximum bond dimension
//! `D`. Cutting the chain at bond `i` and doing an SVD of the amplitude
//! tensor puts the state in Schmidt form
//!
//! ```text
//! |ψ> = Σ_{a=1}^{r_i} λ_a |u_a>_A ⊗ |v_a>_B ,   r_i ≤ min(D, 2^i, 2^{N−i}) ,
//! ```
//!
//! so `D` is exactly the largest Schmidt rank the ansatz can carry across any
//! cut. That is the whole variational claim: a gapped one-dimensional ground
//! state obeys an entanglement area law, its Schmidt coefficients decay, and
//! `D` can be kept small (the DMRG/MPS review of Schollwöck, ref. [1]).
//!
//! The tensors are stored flattened, row-major, as `(d_i, 2, d_{i+1})`:
//! element `[l, σ, r]` sits at `(l * 2 + σ) * d_{i+1} + r` with `σ = 0` for
//! down and `σ = 1` for up. All tensors of one state live in a single flat
//! parameter vector, so [`WaveFunction::update_params`] is a slice add and the
//! gradient layout is fixed ([`MpsWavefunction::n_params`] `= Σ_i 2 d_i d_{i+1}`).
//!
//! # Site and basis conventions
//!
//! Sites are ordered `0 … N−1` **left to right**, so site `0` is the leftmost
//! tensor. Amplitudes handed to and returned by the enumeration helpers are
//! indexed by a bit mask with **bit `i` = spin at site `i` set to up**, the
//! same convention as [`SpinConfig`], [`HeisenbergGraph`] and
//! [`SpinConfig::to_up_downs`]. The internal SVD construction works in the
//! big-endian layout (site `0` is the most significant bit); the two are
//! related by a bit reversal, which [`MpsWavefunction::from_amplitudes`]
//! applies once at the boundary.
//!
//! # Where the state comes from
//!
//! Three constructors, all with a fixed maximum bond dimension:
//!
//! - [`MpsWavefunction::from_amplitudes`] — successive-SVD compilation of an
//!   arbitrary amplitude vector. Rank-revealing (singular values below
//!   `1e-15 λ_max` are dropped) and **exact** whenever the required Schmidt
//!   rank fits under `D`. This is how the exactness anchors are built: feed
//!   it the dense-ED ground-state vector and the MPS reproduces it.
//! - [`MpsWavefunction::random`] — `O(1)` pseudo-random tensors from a seed,
//!   the starting point for variational Monte Carlo.
//! - [`WaveFunctionParams::try_set_params`] — load a flat parameter vector
//!   (checkpoint round-trip, continuation, hand-built states).
//!
//! Nothing here optimises the tensors variationally: this module is the
//! *sampled* ansatz, and the parameter adaptation is the family's existing
//! [stochastic reconfiguration](crate::variational::optimizer::StochasticReconfiguration)
//! driven by [`MpsSampler::measure_block`], exactly as
//! [`RvbWavefunction`](super::RvbWavefunction) does.
//!
//! # Amplitudes, local energy, gradients
//!
//! One amplitude is `O(N D²)` (left-to-right matrix-vector products). The
//! local energy of a configuration is
//!
//! ```text
//! E_L(σ) = Σ_{(i,j) ∈ bonds} J [ s_i s_j / 4 + ψ(σ^{ij}) / (2 ψ(σ)) ] ,
//! ```
//!
//! with `σ^{ij}` the configuration with both spins of an **antiparallel** bond
//! flipped — the same convention as
//! [`RvbWavefunction::local_energy`](super::RvbWavefunction), so energies from
//! the two ansätze are directly comparable. It costs `O(N · #bonds · N D²)`:
//! each flipped amplitude is a fresh contraction, which is the honest price of
//! not caching per-bond environments (a `N ≤ 16` ansatz does not earn that
//! complexity).
//!
//! The gradient is closed-form. With left environments `L_i` and right
//! environments `R_i` (contractions of a prefix and a suffix of tensors at the
//! configuration's spins),
//!
//! ```text
//! ∂ψ/∂A_i[l, σ, r] = δ(σ, σ_i) L_i[l] R_{i+1}[r] ,
//! ∂ ln|ψ| / ∂A_i[l, σ, r] = δ(σ, σ_i) L_i[l] R_{i+1}[r] / ψ ,
//! ```
//!
//! because an MPS is multilinear in its tensors: exactly one factor of each
//! tensor appears in every amplitude. Cost `O(N D² + n_params)` — no
//! finite differences, no backpropagation.
//!
//! # Exact sampling: no Metropolis
//!
//! The ansatz is a *positive* (possibly signed) real vector over `2^N`
//! configurations, and — unlike a Jastrow or a determinantal state — `|ψ|²` is
//! itself a tractable tensor network, so independent configurations can be
//! drawn directly. Right Gram matrices
//!
//! ```text
//! G_i[a, c] = Σ_σ Σ_{b,d} A_i[a, σ, b] A_i[c, σ, d] G_{i+1}[b, d] ,  G_N = [1]
//! ```
//!
//! give the exact weight of any suffix, `‖ψ‖² = G_0[0, 0]`, and the
//! conditional weight of `σ_i` given the prefix is `y_σ^T G_{i+1} y_σ` with
//! `y_σ = (left vector) · A^{σ}_i`. Sampling site by site therefore produces
//! **i.i.d. draws from `|ψ|²/‖ψ‖²`** in `O(N D² + N D⁴)` per draw (the `D⁴`
//! being the one-off Gram build). There is no Metropolis accept/reject, no
//! autocorrelation time, and no thermalisation in the statistical sense —
//! [`MpsSampler::sweep`] simply redraws every walker.
//!
//! # Exact diagnostics
//!
//! For validation the module also exposes deterministic, enumeration-based
//! quantities: [`MpsWavefunction::norm_squared`],
//! [`MpsWavefunction::probabilities`] (the exact `|ψ|²` distribution),
//! [`MpsWavefunction::exact_energy`] and
//! [`MpsWavefunction::exact_energy_and_variance`]. They sum over all `2^N`
//! configurations at `O(2^N N D²)` — a validation instrument for small
//! chains, never a production estimator.
//!
//! # Cost
//!
//! | operation | cost |
//! | --- | --- |
//! | amplitude `ψ(σ)` | `O(N D²)` |
//! | local energy `E_L(σ)` | `O(N · #bonds · D²)` |
//! | parameter gradient | `O(N D² + n_params)` |
//! | Gram build (per parameter update) | `O(N D⁴)` |
//! | one exact draw | `O(N D²)` |
//! | exact enumeration diagnostics | `O(2^N N D²)` |
//! | `from_amplitudes` | `O(N 2^N D²)` plus the SVDs |
//!
//! `n_params = Σ_i 2 d_i d_{i+1} ≤ 2 D² (N − 1) + 4 D`.
//!
//! # Limitations
//!
//! - **Open boundary conditions only.** A periodic chain would need a
//!   trace or an MPO, neither of which is here; the ring *Hamiltonian* is
//!   still allowed (bonds are arbitrary), it is the *ansatz* that is
//!   open-boundary. For a four-site ring that is not a restriction — every
//!   cut is a valid cut of the state.
//! - **No symmetry.** The tensors carry no `S^z` or `SU(2)` selection rules,
//!   so a bond carries the full `2^cut` states and `D` has no symmetry factor
//!   to divide by. A `U(1)`-symmetric implementation would shrink the same
//!   state by roughly the central-binomial factor at the middle cut.
//! - **Real amplitudes.** `f64`, no phases; the Heisenberg ground states used
//!   here are real, but a moving/flux state would need complex tensors.
//! - **No gauge fixing.** After MCSR updates the state is a general (not
//!   canonical) MPS. Amplitudes, energies and gradients are gauge invariant,
//!   so sampling is unaffected, but the singular values of a *fitted* state
//!   are not the Schmidt coefficients — only `from_amplitudes` output is
//!   canonical.
//! - **No DMRG sweeps.** Tensors are optimised by sampled SR only; a
//!   two-site DMRG sweep would converge a static chain faster, and is the
//!   natural next layer.
//! - **`N ≤ MAX_SITES` (16)** with `D ≤ MAX_BOND_DIM` (64). The bond vector
//!   and spin buffers are fixed-size stack arrays, which is what keeps
//!   [`WaveFunction::delta_log`] allocation-free.
//!
//! # References
//!
//! - [1] U. Schollwöck, *The density-matrix renormalization group in the age
//!   of matrix product states*, Ann. Phys. **326**, 96 (2011) — canonical
//!   forms, Schmidt decomposition, the area law quoted above (bibliographic
//!   entry as listed in `docs/ref/md/monte-carlo/Lu Giudice Cirac - 2025`).
//! - [2] S. R. White, *Density matrix formulation for quantum renormalization
//!   groups*, Phys. Rev. Lett. **69**, 2863 (1992) — the DMRG truncation this
//!   module's SVD constructor performs exactly (Eckart–Young).
//! - [3] S. Sorella, *Green function Monte Carlo with stochastic
//!   reconfiguration*, Phys. Rev. Lett. **80**, 4558 (1998) —
//!   `docs/ref/md/vmc/sorella-1998-sr.md`, the `O_θ = ∂_θ ln|ψ|` estimator and
//!   the SR equation the sampler feeds.
//! - [4] G. Carleo & M. Troyer, *Solving the quantum many-body problem with
//!   artificial neural networks*, Science **355**, 602 (2017) —
//!   `docs/ref/md/vmc/carleo-troyer-2017-nqs.md`, the same
//!   sampled-energy/gradient pipeline for a different ansatz family.
//! - [5] G. Vidal, *Efficient classical simulation of slightly entangled
//!   quantum computations*, Phys. Rev. Lett. **91**, 147902 (2003) — the
//!   sequential-SVD construction behind [`MpsWavefunction::from_amplitudes`].

use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;

use carlo_rs::{RngPhase, RngStreamKey};

use nalgebra::DMatrix;

use crate::variational::error::VariationalError;
use crate::variational::optimizer::BlockStats;

use super::valence_bond::{HeisenbergGraph, SpinConfig, MAX_SITES};
use super::{DeltaLog, GradBuffer, ParamGradBuffer, Point, WaveFunction, WaveFunctionParams};

/// Largest bond dimension this ansatz accepts.
///
/// Bond vectors and the contraction scratch space are fixed-size stack arrays
/// of this length, which is what keeps [`WaveFunction::delta_log`] and
/// [`WaveFunction::log_grad`] allocation-free.
pub const MAX_BOND_DIM: usize = 64;

/// Relative singular-value cutoff used by [`MpsWavefunction::from_amplitudes`].
///
/// Singular values below `RANK_CUTOFF · λ_max` are treated as exact zeros, so
/// the compiled MPS carries the numerically true Schmidt rank rather than the
/// bond dimension of the target `D`. At `1e-15` this only removes round-off,
/// never physics: it is the same threshold as a double-precision rank test.
pub const RANK_CUTOFF: f64 = 1e-15;

/// Largest magnitude a single tensor entry may take after an update.
///
/// An amplitude is a product of `N` entries, so an unbounded SR step can
/// overflow or underflow the contraction to a NaN. Clamping keeps a diverging
/// step from poisoning the state; `1e6` is far outside the range any physical
/// state needs (`O(1)` entries).
pub const PARAM_LIMIT: f64 = 1e6;

/// `ln|a|`, with the trait's node convention `ln 0 = −∞`.
#[inline]
fn log_abs(amplitude: f64) -> f64 {
    if amplitude == 0.0 {
        f64::NEG_INFINITY
    } else {
        amplitude.abs().ln()
    }
}

/// Validate the `(n_sites, max_bond)` pair every constructor takes.
fn validate_shape(n_sites: usize, max_bond: usize) -> Result<(), VariationalError> {
    if !(2..=MAX_SITES).contains(&n_sites) {
        return Err(VariationalError::invalid(
            "n_sites",
            format!("must be in 2..={MAX_SITES}, got {n_sites}"),
        ));
    }
    if max_bond == 0 || max_bond > MAX_BOND_DIM {
        return Err(VariationalError::invalid(
            "max_bond",
            format!("must be in 1..={MAX_BOND_DIM}, got {max_bond}"),
        ));
    }
    Ok(())
}

/// Bond dimensions of an open chain: `d_0 = d_N = 1`, interior cuts capped by
/// `max_bond` and by the number of states the cut can carry at all.
fn bond_dims(n_sites: usize, max_bond: usize) -> Vec<usize> {
    (0..=n_sites)
        .map(|cut| {
            if cut == 0 || cut == n_sites {
                1
            } else {
                max_bond.min(1usize << cut).min(1usize << (n_sites - cut))
            }
        })
        .collect()
}

/// Reverse the low `width` bits of `value`.
///
/// Maps the crate's little-endian site masks (bit `i` = site `i`) onto the
/// big-endian layout of the sequential-SVD construction (site `0` most
/// significant). The map is its own inverse.
fn reverse_low_bits(value: usize, width: usize) -> usize {
    let mut reversed = 0usize;
    for bit in 0..width {
        if value >> bit & 1 == 1 {
            reversed |= 1 << (width - 1 - bit);
        }
    }
    reversed
}

/// Spin at `site`, with an optional list of `(site, value)` overrides.
#[inline]
fn effective_spin(spins: &[f64], flips: &[(usize, f64)], site: usize) -> f64 {
    for &(index, value) in flips {
        if index == site {
            return value;
        }
    }
    spins[site]
}

/// An open-boundary matrix product state over `N` spin-1/2 sites.
///
/// See the [module documentation](self) for the state, the conventions, the
/// gradient, and the exact-sampling construction.
#[derive(Clone, Debug)]
pub struct MpsWavefunction {
    n_sites: usize,
    /// Bond dimensions, `dims[0] = dims[N] = 1`.
    dims: Vec<usize>,
    /// Start of site `i`'s tensor in `params`; `offsets[N] = n_params`.
    offsets: Vec<usize>,
    /// Every tensor, flattened row-major as `(d_i, 2, d_{i+1})`.
    params: Vec<f64>,
}

impl MpsWavefunction {
    /// Number of sites.
    pub fn n_sites(&self) -> usize {
        self.n_sites
    }

    /// Bond dimensions, length `N + 1` (`dims[0] = dims[N] = 1`).
    pub fn bond_dimensions(&self) -> &[usize] {
        &self.dims
    }

    /// Largest bond dimension of this state.
    pub fn max_bond(&self) -> usize {
        self.dims.iter().copied().max().unwrap_or(1)
    }

    /// Site `i`'s tensor, flattened as `(d_i, 2, d_{i+1})` row-major.
    pub fn tensor(&self, site: usize) -> &[f64] {
        &self.params[self.offsets[site]..self.offsets[site + 1]]
    }

    /// Every tensor as one flat slice (the parameter vector).
    pub fn parameters(&self) -> &[f64] {
        &self.params
    }

    /// Wrap a validated shape and parameter vector.
    fn assemble(
        n_sites: usize,
        dims: Vec<usize>,
        params: Vec<f64>,
    ) -> Result<Self, VariationalError> {
        let mut offsets = Vec::with_capacity(n_sites + 1);
        let mut total = 0usize;
        for site in 0..n_sites {
            offsets.push(total);
            total += dims[site] * 2 * dims[site + 1];
        }
        offsets.push(total);
        if params.len() != total {
            return Err(VariationalError::invalid(
                "params",
                format!("expected {total} tensor entries, got {}", params.len()),
            ));
        }
        Ok(Self {
            n_sites,
            dims,
            offsets,
            params,
        })
    }

    /// A state with `O(1)` pseudo-random tensor entries in `[-1, 1)`.
    ///
    /// Deterministic in `seed`: the same `(n_sites, max_bond, seed)` always
    /// produces the same state, which is what makes SR runs reproducible.
    pub fn random(n_sites: usize, max_bond: usize, seed: u64) -> Result<Self, VariationalError> {
        validate_shape(n_sites, max_bond)?;
        let dims = bond_dims(n_sites, max_bond);
        let mut stream: Xoshiro256PlusPlus = RngStreamKey::new(seed)
            .with_substream(0)
            .with_phase(RngPhase::Thermalization)
            .seeded();
        let mut params = Vec::new();
        for site in 0..n_sites {
            let size = dims[site] * 2 * dims[site + 1];
            for _ in 0..size {
                params.push(2.0 * stream.random::<f64>() - 1.0);
            }
        }
        Self::assemble(n_sites, dims, params)
    }

    /// Compile an arbitrary amplitude vector into an MPS by sequential SVD.
    ///
    /// `amplitudes` is indexed by a bit mask with bit `i` = spin up at site
    /// `i` (the [`SpinConfig`] convention), so it has length `2^n_sites`.
    /// Each step reshapes the remainder into a matrix, takes a thin SVD, keeps
    /// the leading `min(D, rank)` singular triplets (Eckart–Young: the best
    /// rank-`k` approximation in Frobenius norm) and folds `λ V^T` into the
    /// next tensor, leaving the result in left-canonical form.
    ///
    /// The result reproduces `amplitudes` exactly whenever every cut's Schmidt
    /// rank fits under `max_bond`; otherwise it is the truncated state, and
    /// its energy is a genuine variational upper bound (checked against dense
    /// ED in `tests/mps_variational.rs`).
    pub fn from_amplitudes(
        n_sites: usize,
        max_bond: usize,
        amplitudes: &[f64],
    ) -> Result<Self, VariationalError> {
        validate_shape(n_sites, max_bond)?;
        let count = 1usize << n_sites;
        if amplitudes.len() != count {
            return Err(VariationalError::invalid(
                "amplitudes",
                format!(
                    "expected {count} amplitudes for {n_sites} sites, got {}",
                    amplitudes.len()
                ),
            ));
        }
        if let Some(bad) = amplitudes.iter().find(|amplitude| !amplitude.is_finite()) {
            return Err(VariationalError::invalid(
                "amplitudes",
                format!("every amplitude must be finite, got {bad}"),
            ));
        }
        if amplitudes.iter().all(|amplitude| *amplitude == 0.0) {
            return Err(VariationalError::invalid(
                "amplitudes",
                "the amplitude vector is identically zero",
            ));
        }
        let caps = bond_dims(n_sites, max_bond);
        let mut dims = Vec::with_capacity(n_sites + 1);
        dims.push(1);
        let mut params = Vec::new();
        // Rows: left bond index, columns: big-endian suffix index.
        let mut current = DMatrix::from_fn(1, count, |_, column| {
            amplitudes[reverse_low_bits(column, n_sites)]
        });
        let mut left_dim = 1usize;
        for site in 0..n_sites {
            let columns = 1usize << (n_sites - site - 1);
            let rows = left_dim * 2;
            let reshaped = DMatrix::from_fn(rows, columns, |row, column| {
                current[(row / 2, (row % 2) * columns + column)]
            });
            let svd = reshaped.svd(true, true);
            let singular = &svd.singular_values;
            let wanted = caps[site + 1].min(rows).min(columns);
            let largest = singular
                .iter()
                .take(wanted)
                .fold(0.0f64, |acc, value| acc.max(*value));
            let mut kept = 0usize;
            while kept < wanted && singular[kept] > RANK_CUTOFF * largest {
                kept += 1;
            }
            let kept = kept.max(1);
            let left = svd.u.as_ref().ok_or_else(|| {
                VariationalError::invalid("amplitudes", "the SVD returned no left singular vectors")
            })?;
            for l in 0..left_dim {
                for physical in 0..2 {
                    for r in 0..kept {
                        params.push(left[(l * 2 + physical, r)]);
                    }
                }
            }
            let right = svd.v_t.as_ref().ok_or_else(|| {
                VariationalError::invalid(
                    "amplitudes",
                    "the SVD returned no right singular vectors",
                )
            })?;
            current = DMatrix::from_fn(kept, columns, |r, column| singular[r] * right[(r, column)]);
            left_dim = kept;
            dims.push(kept);
        }
        Self::assemble(n_sites, dims, params)
    }

    /// Contract the state with one configuration, with optional spin flips.
    ///
    /// `flips` lists `(site, spin)` overrides applied before the contraction.
    /// Allocation-free: the bond vectors live in stack buffers of
    /// [`MAX_BOND_DIM`], which is what lets [`WaveFunction::delta_log`] run on
    /// the proposal path.
    fn contract(&self, spins: &[f64], flips: &[(usize, f64)]) -> f64 {
        let mut current = [0.0f64; MAX_BOND_DIM];
        let mut next = [0.0f64; MAX_BOND_DIM];
        current[0] = 1.0;
        for site in 0..self.n_sites {
            let physical = usize::from(effective_spin(spins, flips, site) > 0.0);
            let right = self.dims[site + 1];
            let tensor = self.tensor(site);
            for slot in next.iter_mut().take(right) {
                *slot = 0.0;
            }
            for (left, amplitude) in current.iter().take(self.dims[site]).enumerate() {
                let amplitude = *amplitude;
                if amplitude == 0.0 {
                    continue;
                }
                let base = (left * 2 + physical) * right;
                let row = &tensor[base..base + right];
                for (slot, value) in next.iter_mut().take(right).zip(row) {
                    *slot += amplitude * value;
                }
            }
            current[..right].copy_from_slice(&next[..right]);
        }
        current[0]
    }

    /// The amplitude `⟨σ|ψ⟩` of a spin configuration.
    pub fn amplitude(&self, config: &SpinConfig) -> Result<f64, VariationalError> {
        if config.n_sites() != self.n_sites {
            return Err(VariationalError::invalid(
                "config",
                format!(
                    "site count mismatch: ansatz {}, configuration {}",
                    self.n_sites,
                    config.n_sites()
                ),
            ));
        }
        Ok(self.contract(config.spins(), &[]))
    }

    /// Local energy `⟨σ|H|ψ⟩/⟨σ|ψ⟩` of one configuration on `graph`.
    ///
    /// The bond convention is the family's
    /// [`RvbWavefunction::local_energy`](super::RvbWavefunction) one:
    /// `J [s_i s_j / 4 + ψ(σ^{ij}) / (2 ψ(σ))]` with both spins of an
    /// antiparallel bond flipped in `σ^{ij}`.
    ///
    /// Errors at an amplitude node: the local energy is `0/0` there.
    pub fn local_energy(
        &self,
        config: &SpinConfig,
        graph: &HeisenbergGraph,
    ) -> Result<f64, VariationalError> {
        self.require_sizes(config, graph)?;
        let amplitude = self.amplitude(config)?;
        if amplitude == 0.0 {
            return Err(VariationalError::invalid(
                "config",
                "the trial state has zero amplitude on this configuration, so its local energy is undefined",
            ));
        }
        let spins = config.spins();
        let mut total = 0.0;
        for &(left, right) in graph.bonds() {
            let left_spin = spins[left];
            let right_spin = spins[right];
            let mut term = 0.25 * left_spin * right_spin;
            if (left_spin > 0.0) != (right_spin > 0.0) {
                let flipped = self.contract(spins, &[(left, -left_spin), (right, -right_spin)]);
                term += 0.5 * flipped / amplitude;
            }
            total += graph.coupling() * term;
        }
        Ok(total)
    }

    /// Validate that `config` and `graph` agree with this ansatz's site count.
    fn require_sizes(
        &self,
        config: &SpinConfig,
        graph: &HeisenbergGraph,
    ) -> Result<(), VariationalError> {
        if config.n_sites() != self.n_sites || graph.n_sites() != self.n_sites {
            return Err(VariationalError::invalid(
                "config",
                format!(
                    "site count mismatch: ansatz {}, configuration {}, graph {}",
                    self.n_sites,
                    config.n_sites(),
                    graph.n_sites()
                ),
            ));
        }
        Ok(())
    }

    /// `⟨ψ|ψ⟩ = Σ_σ |⟨σ|ψ⟩|²` summed over all `2^N` configurations.
    ///
    /// Enumeration-based: `O(2^N N D²)`, a validation instrument for small
    /// chains (see [Exact diagnostics](self#exact-diagnostics)).
    pub fn norm_squared(&self) -> f64 {
        let mut total = 0.0;
        self.for_each_configuration(|_, amplitude| {
            total += amplitude * amplitude;
        });
        total
    }

    /// Exact `|⟨σ|ψ⟩|²/⟨ψ|ψ⟩` for every configuration, indexed by bit mask
    /// with bit `i` = spin up at site `i`.
    pub fn probabilities(&self) -> Result<Vec<f64>, VariationalError> {
        let norm = self.norm_squared();
        if !norm.is_finite() || norm <= 0.0 {
            return Err(VariationalError::invalid(
                "state",
                "the trial state is identically zero, so it has no probability distribution",
            ));
        }
        let mut probabilities = vec![0.0; 1usize << self.n_sites];
        self.for_each_configuration(|mask, amplitude| {
            probabilities[mask as usize] = amplitude * amplitude / norm;
        });
        Ok(probabilities)
    }

    /// Exact variational energy `⟨ψ|H|ψ⟩/⟨ψ|ψ⟩` on `graph`.
    ///
    /// Deterministic (no Monte Carlo noise): sums `|ψ|² E_L` over every one of
    /// the `2^N` configurations. Cost `O(2^N N · #bonds · D²)`.
    pub fn exact_energy(&self, graph: &HeisenbergGraph) -> Result<f64, VariationalError> {
        let (numerator, denominator) = self.energy_sums(graph)?;
        Ok(numerator / denominator)
    }

    /// Exact energy and energy variance `⟨H²⟩ − ⟨H⟩²` of the trial state.
    ///
    /// The variance is the sharper exactness certificate: it vanishes if and
    /// only if `|ψ>` is an eigenstate of `H`, so an exact MPS shows `~1e-30`
    /// while a truncated one does not.
    pub fn exact_energy_and_variance(
        &self,
        graph: &HeisenbergGraph,
    ) -> Result<(f64, f64), VariationalError> {
        self.require_graph(graph)?;
        let spins_sites = self.n_sites;
        let mut numerator = 0.0;
        let mut squared = 0.0;
        let mut denominator = 0.0;
        let mut spins = vec![-1.0; spins_sites];
        for bits in 0u64..(1u64 << spins_sites) {
            for (site, spin) in spins.iter_mut().enumerate() {
                *spin = if bits >> site & 1 == 1 { 1.0 } else { -1.0 };
            }
            let amplitude = self.contract(&spins, &[]);
            if amplitude == 0.0 {
                continue;
            }
            let weight = amplitude * amplitude;
            let energy = self.local_energy_spins(&spins, amplitude, graph);
            numerator += weight * energy;
            squared += weight * energy * energy;
            denominator += weight;
        }
        if !denominator.is_finite() || denominator <= 0.0 {
            return Err(VariationalError::invalid(
                "state",
                "the trial state has no amplitude on any configuration",
            ));
        }
        let energy = numerator / denominator;
        Ok((energy, squared / denominator - energy * energy))
    }

    /// `⟨Hψ|ψ⟩`-style weighted sums over every configuration.
    fn energy_sums(&self, graph: &HeisenbergGraph) -> Result<(f64, f64), VariationalError> {
        self.require_graph(graph)?;
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        let mut spins = vec![-1.0; self.n_sites];
        for bits in 0u64..(1u64 << self.n_sites) {
            for (site, spin) in spins.iter_mut().enumerate() {
                *spin = if bits >> site & 1 == 1 { 1.0 } else { -1.0 };
            }
            let amplitude = self.contract(&spins, &[]);
            if amplitude == 0.0 {
                continue;
            }
            let weight = amplitude * amplitude;
            numerator += weight * self.local_energy_spins(&spins, amplitude, graph);
            denominator += weight;
        }
        if !denominator.is_finite() || denominator <= 0.0 {
            return Err(VariationalError::invalid(
                "state",
                "the trial state has no amplitude on any configuration",
            ));
        }
        Ok((numerator, denominator))
    }

    /// Local energy of a raw spin slice whose amplitude is already known.
    fn local_energy_spins(&self, spins: &[f64], amplitude: f64, graph: &HeisenbergGraph) -> f64 {
        let mut total = 0.0;
        for &(left, right) in graph.bonds() {
            let left_spin = spins[left];
            let right_spin = spins[right];
            let mut term = 0.25 * left_spin * right_spin;
            if (left_spin > 0.0) != (right_spin > 0.0) {
                let flipped = self.contract(spins, &[(left, -left_spin), (right, -right_spin)]);
                term += 0.5 * flipped / amplitude;
            }
            total += graph.coupling() * term;
        }
        total
    }

    /// Validate a graph against this ansatz's site count.
    fn require_graph(&self, graph: &HeisenbergGraph) -> Result<(), VariationalError> {
        if graph.n_sites() != self.n_sites {
            return Err(VariationalError::invalid(
                "graph",
                format!(
                    "the graph has {} sites, the ansatz has {}",
                    graph.n_sites(),
                    self.n_sites
                ),
            ));
        }
        Ok(())
    }

    /// Visit every configuration with its exact amplitude.
    ///
    /// The bit mask enumerates in the [`SpinConfig`] convention: bit `i` set
    /// means site `i` is up, so mask `0` is the all-down configuration.
    pub fn for_each_configuration(&self, mut visit: impl FnMut(u64, f64)) {
        let mut spins = vec![-1.0; self.n_sites];
        for bits in 0u64..(1u64 << self.n_sites) {
            for (site, spin) in spins.iter_mut().enumerate() {
                *spin = if bits >> site & 1 == 1 { 1.0 } else { -1.0 };
            }
            visit(bits, self.contract(&spins, &[]));
        }
    }
}

/// Start of each cut's environment vector in the flat environment buffer,
/// and the length of that buffer.
fn environment_offsets(dims: &[usize]) -> (Vec<usize>, usize) {
    let mut offsets = Vec::with_capacity(dims.len());
    let mut total = 0usize;
    for &dim in dims {
        offsets.push(total);
        total += dim;
    }
    (offsets, total)
}

impl MpsWavefunction {
    /// Fill the left and right environments at `spins`; return the amplitude.
    ///
    /// `left[i]` is the contraction of sites `0 … i−1`, `right[i]` of sites
    /// `i … N−1`, both at the configuration's spins, so `left[i]ᵀ right[i] = ψ`
    /// for every `i` and `ψ = left[N][0] = right[0][0]`.
    fn fill_environments(
        &self,
        spins: &[f64],
        left: &mut [f64],
        right: &mut [f64],
        offsets: &[usize],
    ) -> f64 {
        let end = offsets[self.n_sites];
        left[offsets[0]] = 1.0;
        for site in 0..self.n_sites {
            let physical = usize::from(spins[site] > 0.0);
            let left_dim = self.dims[site];
            let right_dim = self.dims[site + 1];
            let tensor = self.tensor(site);
            let (tail, head) = (offsets[site], offsets[site + 1]);
            for l in 0..left_dim {
                let value = left[tail + l];
                if value == 0.0 {
                    continue;
                }
                let base = (l * 2 + physical) * right_dim;
                for r in 0..right_dim {
                    left[head + r] += value * tensor[base + r];
                }
            }
        }
        right[end] = 1.0;
        for site in (0..self.n_sites).rev() {
            let physical = usize::from(spins[site] > 0.0);
            let left_dim = self.dims[site];
            let right_dim = self.dims[site + 1];
            let tensor = self.tensor(site);
            let (tail, head) = (offsets[site], offsets[site + 1]);
            for l in 0..left_dim {
                let mut total = 0.0;
                let base = (l * 2 + physical) * right_dim;
                for r in 0..right_dim {
                    total += tensor[base + r] * right[head + r];
                }
                right[tail + l] = total;
            }
        }
        right[offsets[0]]
    }
}

impl WaveFunction for MpsWavefunction {
    type Config = SpinConfig;

    fn log_psi(&self, config: &Self::Config) -> f64 {
        log_abs(self.contract(config.spins(), &[]))
    }

    fn sign(&self, config: &Self::Config) -> f64 {
        let amplitude = self.contract(config.spins(), &[]);
        if amplitude == 0.0 {
            0.0
        } else {
            amplitude.signum()
        }
    }

    /// The amplitudes are not differentiable in the spins, so this ansatz
    /// carries no drift: there is nothing to accumulate.
    fn log_grad(&self, _config: &Self::Config, _out: &mut GradBuffer) {}

    /// The spin dynamics is discrete, so the continuum Laplacian is
    /// identically zero.
    fn log_laplacian(&self, _config: &Self::Config) -> f64 {
        0.0
    }

    fn n_params(&self) -> usize {
        self.params.len()
    }

    /// Accumulate `∂ ln|ψ| / ∂A_i[l, σ, r] = δ(σ, σ_i) L_i[l] R_{i+1}[r] / ψ`.
    ///
    /// Skips (contributes nothing) at an amplitude node, where the log
    /// gradient does not exist. Allocates the environment buffers, so this is
    /// a measurement-path method, not a proposal-path one.
    fn log_grad_params(&self, config: &Self::Config, out: &mut ParamGradBuffer) {
        let n_sites = config.n_sites();
        if n_sites != self.n_sites {
            return;
        }
        let (offsets, total) = environment_offsets(&self.dims);
        let mut left = vec![0.0; total];
        let mut right = vec![0.0; total];
        let amplitude = self.fill_environments(config.spins(), &mut left, &mut right, &offsets);
        if amplitude == 0.0 {
            return;
        }
        let scale = 1.0 / amplitude;
        let slots = out.as_mut_slice();
        for site in 0..self.n_sites {
            let physical = usize::from(config.spins()[site] > 0.0);
            let left_dim = self.dims[site];
            let right_dim = self.dims[site + 1];
            let (tail, head) = (offsets[site], offsets[site + 1]);
            let base = self.offsets[site];
            for l in 0..left_dim {
                let prefix = left[tail + l] * scale;
                if prefix == 0.0 {
                    continue;
                }
                for r in 0..right_dim {
                    let slot = base + (l * 2 + physical) * right_dim + r;
                    if let Some(entry) = slots.get_mut(slot) {
                        *entry += prefix * right[head + r];
                    }
                }
            }
        }
    }

    /// Add `delta` element-wise, skipping non-finite steps and clamping to
    /// `±`[`PARAM_LIMIT`].
    fn update_params(&mut self, delta: &[f64]) {
        for (slot, step) in self.params.iter_mut().zip(delta.iter()) {
            if step.is_finite() {
                *slot = (*slot + step).clamp(-PARAM_LIMIT, PARAM_LIMIT);
            }
        }
    }

    /// `ln|ψ(σ with site `particle` moved to `new_pos[0]`)/ψ(σ)|`.
    ///
    /// Single-site spin moves change the magnetization, which this ansatz does
    /// support (nothing restricts it to `S^z = 0`). A move onto an equal spin
    /// is a no-op (`0`), an invalid spin value leaves the support (`−∞`), and
    /// amplitude nodes follow the usual conventions (`−∞` when either side
    /// vanishes, `+∞` when leaving a node). Allocation-free.
    fn delta_log(&self, config: &Self::Config, particle: usize, new_pos: &Point) -> DeltaLog {
        let Some(current) = config.spins().get(particle).copied() else {
            return DeltaLog {
                log_ratio: f64::NEG_INFINITY,
            };
        };
        let proposed = new_pos[0];
        if proposed == current {
            return DeltaLog { log_ratio: 0.0 };
        }
        if proposed != 1.0 && proposed != -1.0 {
            return DeltaLog {
                log_ratio: f64::NEG_INFINITY,
            };
        }
        let before = self.contract(config.spins(), &[]);
        let after = self.contract(config.spins(), &[(particle, proposed)]);
        let log_ratio = match (before == 0.0, after == 0.0) {
            (false, false) => (after.abs() / before.abs()).ln(),
            (true, false) => f64::INFINITY,
            _ => f64::NEG_INFINITY,
        };
        DeltaLog { log_ratio }
    }

    fn commit_move(&mut self, config: &mut Self::Config, particle: usize, new_pos: &Point) {
        if let Some(spin) = AsMut::<[f64]>::as_mut(config).get_mut(particle) {
            *spin = new_pos[0];
        }
    }

    /// Nothing is cached on the ansatz side, so a rebuild is a no-op.
    fn rebuild(&mut self, _config: &Self::Config) {}
}

impl WaveFunctionParams for MpsWavefunction {
    fn param_values(&self) -> Vec<f64> {
        self.params.clone()
    }

    fn try_set_params(&mut self, values: &[f64]) -> Result<(), VariationalError> {
        if values.len() != self.params.len() {
            return Err(VariationalError::invalid(
                "params",
                format!(
                    "expected {} tensor entries, got {}",
                    self.params.len(),
                    values.len()
                ),
            ));
        }
        if let Some(bad) = values.iter().find(|value| !value.is_finite()) {
            return Err(VariationalError::invalid(
                "params",
                format!("every tensor entry must be finite, got {bad}"),
            ));
        }
        self.params.copy_from_slice(values);
        Ok(())
    }
}

/// Right Gram matrices `G_i[a, c] = Σ_σ Σ_{b,d} A_i[a,σ,b] A_i[c,σ,d] G_{i+1}[b,d]`.
///
/// `G_i` is the `d_i × d_i` matrix of squared norms of the suffix starting at
/// bond `i`, so `G_0[0,0] = ⟨ψ|ψ⟩` and `y^T G_{i+1} y` is the exact weight of
/// a suffix once `y` is the prefix-contraction state. Cost `O(N D⁴)`, paid
/// once per parameter update.
fn build_gram(state: &MpsWavefunction) -> Vec<Vec<f64>> {
    let n_sites = state.n_sites();
    let mut gram: Vec<Vec<f64>> = (0..=n_sites)
        .map(|cut| vec![0.0; state.dims[cut] * state.dims[cut]])
        .collect();
    gram[n_sites][0] = 1.0;
    for site in (0..n_sites).rev() {
        let left_dim = state.dims[site];
        let right_dim = state.dims[site + 1];
        let tensor = state.tensor(site);
        let suffix = &gram[site + 1];
        let mut block = vec![0.0f64; left_dim * left_dim];
        for a in 0..left_dim {
            for c in 0..left_dim {
                let mut total = 0.0;
                for physical in 0..2 {
                    let left_base = (a * 2 + physical) * right_dim;
                    let right_base = (c * 2 + physical) * right_dim;
                    for b in 0..right_dim {
                        let value = tensor[left_base + b];
                        if value == 0.0 {
                            continue;
                        }
                        let row = &suffix[b * right_dim..(b + 1) * right_dim];
                        let mut partial = 0.0;
                        for (d, weight) in row.iter().enumerate() {
                            partial += *weight * tensor[right_base + d];
                        }
                        total += value * partial;
                    }
                }
                block[a * left_dim + c] = total;
            }
        }
        gram[site] = block;
    }
    gram
}

/// `y^T G y` for a flattened row-major `width × width` matrix `gram`.
fn quadratic_form(vector: &[f64], gram: &[f64], width: usize) -> f64 {
    let mut total = 0.0;
    for a in 0..width {
        let value = vector[a];
        if value == 0.0 {
            continue;
        }
        let row = &gram[a * width..(a + 1) * width];
        let mut partial = 0.0;
        for (b, weight) in row.iter().enumerate() {
            partial += *weight * vector[b];
        }
        total += value * partial;
    }
    total
}

/// Draw one configuration from `|ψ|²/⟨ψ|ψ⟩` site by site.
///
/// At site `i` the two physical branches weight `y_σ^T G_{i+1} y_σ`, which is
/// the exact squared norm of every completion of the chosen prefix; dividing
/// by their sum gives the exact conditional probability of `σ_i`. The
/// returned amplitude is the full contraction of the drawn configuration.
/// Allocation-free apart from the returned [`SpinConfig`].
fn draw_configuration(
    state: &MpsWavefunction,
    gram: &[Vec<f64>],
    stream: &mut Xoshiro256PlusPlus,
) -> (SpinConfig, f64) {
    let mut vector = [0.0f64; MAX_BOND_DIM];
    let mut down = [0.0f64; MAX_BOND_DIM];
    let mut up = [0.0f64; MAX_BOND_DIM];
    let mut flags = [false; MAX_SITES];
    vector[0] = 1.0;
    for site in 0..state.n_sites {
        let left_dim = state.dims[site];
        let right_dim = state.dims[site + 1];
        let tensor = state.tensor(site);
        for slot in down.iter_mut().take(right_dim) {
            *slot = 0.0;
        }
        for slot in up.iter_mut().take(right_dim) {
            *slot = 0.0;
        }
        for (left, amplitude) in vector.iter().take(left_dim).enumerate() {
            let amplitude = *amplitude;
            if amplitude == 0.0 {
                continue;
            }
            let base = left * 2 * right_dim;
            for (slot, value) in down
                .iter_mut()
                .take(right_dim)
                .zip(&tensor[base..base + right_dim])
            {
                *slot += amplitude * value;
            }
            let base_up = base + right_dim;
            for (slot, value) in up
                .iter_mut()
                .take(right_dim)
                .zip(&tensor[base_up..base_up + right_dim])
            {
                *slot += amplitude * value;
            }
        }
        let suffix = &gram[site + 1];
        let weight_down = quadratic_form(&down[..right_dim], suffix, right_dim).max(0.0);
        let weight_up = quadratic_form(&up[..right_dim], suffix, right_dim).max(0.0);
        let weight = weight_down + weight_up;
        let is_up = if weight > 0.0 {
            stream.random::<f64>() * weight >= weight_down
        } else {
            false
        };
        flags[site] = is_up;
        let branch: &[f64] = if is_up {
            &up[..right_dim]
        } else {
            &down[..right_dim]
        };
        vector[..right_dim].copy_from_slice(branch);
    }
    (
        SpinConfig::from_up_downs(&flags[..state.n_sites]),
        vector[0],
    )
}

/// One walker: its configuration and cached log-amplitude.
#[derive(Clone, Debug)]
pub struct MpsWalker {
    config: SpinConfig,
    log_psi: f64,
}

impl MpsWalker {
    /// The walker's current configuration.
    pub fn config(&self) -> &SpinConfig {
        &self.config
    }

    /// Cached `ln|⟨σ|ψ⟩|`.
    pub fn log_psi(&self) -> f64 {
        self.log_psi
    }
}

/// Exact i.i.d. sampler for an [`MpsWavefunction`].
///
/// # No Metropolis
///
/// `|ψ|²` is a contractible tensor network, so configurations are drawn
/// directly and independently (see [`draw_configuration`]). A sweep redraws
/// every walker; there is no acceptance ratio and no autocorrelation time, and
/// "thermalisation" is only the name of the stream the sweeps draw from.
///
/// # Reproducibility
///
/// Randomness is derived, never stored: a sweep's master stream is
/// [`RngStreamKey`]`(seed).with_substream(sweep).with_phase(phase)` and each
/// walker's stream is seeded from a salt drawn from that master stream and
/// keyed by the walker index — the same discipline as
/// [`RvbSampler`](super::RvbSampler). The initial walker draw uses the
/// reserved substream `u64::MAX`, so the sweep sequence starts at `0`.
///
/// # Cost
///
/// One sweep is `O(n_walkers · N D²)`; the Gram matrices behind the
/// conditional weights cost `O(N D⁴)` and are rebuilt only by
/// [`MpsSampler::update_params`].
#[derive(Clone, Debug)]
pub struct MpsSampler {
    state: MpsWavefunction,
    gram: Vec<Vec<f64>>,
    walkers: Vec<MpsWalker>,
    seed: u64,
    sweeps: u64,
    draws: u64,
}

impl MpsSampler {
    /// Build a sampler and draw the walkers' first configurations.
    ///
    /// At least two walkers are required (the error bar needs a spread), and
    /// the state must have a non-zero norm.
    pub fn new(
        state: MpsWavefunction,
        n_walkers: usize,
        seed: u64,
    ) -> Result<Self, VariationalError> {
        if n_walkers < 2 {
            return Err(VariationalError::invalid(
                "n_walkers",
                format!("need at least 2 walkers for an error bar, got {n_walkers}"),
            ));
        }
        let gram = build_gram(&state);
        if !gram[0][0].is_finite() || gram[0][0] <= 0.0 {
            return Err(VariationalError::invalid(
                "state",
                "the trial state is identically zero, so it cannot be sampled",
            ));
        }
        let mut master: Xoshiro256PlusPlus = RngStreamKey::new(seed)
            .with_substream(u64::MAX)
            .with_phase(RngPhase::Thermalization)
            .seeded();
        let mut walkers = Vec::with_capacity(n_walkers);
        for index in 0..n_walkers {
            let salt = master.random::<u64>();
            let mut stream: Xoshiro256PlusPlus = RngStreamKey::new(salt)
                .with_replica(index as u64)
                .with_phase(RngPhase::Thermalization)
                .seeded();
            let (config, amplitude) = draw_configuration(&state, &gram, &mut stream);
            walkers.push(MpsWalker {
                config,
                log_psi: log_abs(amplitude),
            });
        }
        Ok(Self {
            state,
            gram,
            walkers,
            seed,
            sweeps: 0,
            draws: 0,
        })
    }

    /// The ansatz being sampled.
    pub fn state(&self) -> &MpsWavefunction {
        &self.state
    }

    /// The walkers, with their configurations and cached log-amplitudes.
    pub fn walkers(&self) -> &[MpsWalker] {
        &self.walkers
    }

    /// Number of walkers.
    pub fn n_walkers(&self) -> usize {
        self.walkers.len()
    }

    /// The seed this sampler was created with.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Number of sweeps performed so far.
    pub fn sweeps(&self) -> u64 {
        self.sweeps
    }

    /// Number of configurations drawn so far.
    pub fn draws(&self) -> u64 {
        self.draws
    }

    /// `⟨ψ|ψ⟩ = G_0[0,0]` from the cached Gram matrices.
    ///
    /// Agrees with [`MpsWavefunction::norm_squared`] (enumeration) to round-off
    /// and costs nothing; the pair is the module's self-consistency check.
    pub fn norm_squared(&self) -> f64 {
        self.gram[0][0]
    }

    /// Redraw every walker's configuration from `|ψ|²/⟨ψ|ψ⟩`.
    ///
    /// `phase` selects the `RngPhase` stream of the sweep, so thermalisation
    /// and measurement draws never overlap.
    pub fn sweep(&mut self, phase: RngPhase) {
        let Self {
            state,
            gram,
            walkers,
            seed,
            sweeps,
            draws,
        } = self;
        let mut master: Xoshiro256PlusPlus = RngStreamKey::new(*seed)
            .with_substream(*sweeps)
            .with_phase(phase)
            .seeded();
        for (index, walker) in walkers.iter_mut().enumerate() {
            let salt = master.random::<u64>();
            let mut stream: Xoshiro256PlusPlus = RngStreamKey::new(salt)
                .with_replica(index as u64)
                .with_phase(phase)
                .seeded();
            let (config, amplitude) = draw_configuration(state, gram, &mut stream);
            walker.config = config;
            walker.log_psi = log_abs(amplitude);
            *draws += 1;
        }
        *sweeps += 1;
    }

    /// `sweeps` draws on the `Thermalization` stream.
    ///
    /// The draws are already independent, so this only advances the stream —
    /// it exists so a driver can keep the RVB and MPS samplers' call sequences
    /// identical.
    pub fn thermalize(&mut self, sweeps: usize) {
        for _ in 0..sweeps {
            self.sweep(RngPhase::Thermalization);
        }
    }

    /// One draw on the `Measurement` stream.
    pub fn measurement_sweep(&mut self) {
        self.sweep(RngPhase::Measurement);
    }

    /// The walkers' local energies `E_L(σ)` on `graph`.
    pub fn local_energies(&self, graph: &HeisenbergGraph) -> Result<Vec<f64>, VariationalError> {
        self.walkers
            .iter()
            .map(|walker| self.state.local_energy(&walker.config, graph))
            .collect()
    }

    /// Push one local-energy / operator sample per walker into `stats`.
    ///
    /// The operator is `O_θ(σ) = ∂_θ ln|⟨σ|ψ⟩|`; together with
    /// [`Self::sweep`] this feeds the existing [`BlockStats`] →
    /// [`StochasticReconfiguration`] pipeline.
    ///
    /// [`StochasticReconfiguration`]: crate::variational::optimizer::StochasticReconfiguration
    pub fn measure_block(
        &self,
        graph: &HeisenbergGraph,
        stats: &mut BlockStats,
    ) -> Result<(), VariationalError> {
        if stats.n_params() != self.state.n_params() {
            return Err(VariationalError::invalid(
                "stats",
                format!(
                    "block statistics expect {} parameters, the ansatz has {}",
                    stats.n_params(),
                    self.state.n_params()
                ),
            ));
        }
        let mut buffer = ParamGradBuffer::new(self.state.n_params());
        for walker in &self.walkers {
            let energy = self.state.local_energy(&walker.config, graph)?;
            buffer.clear();
            self.state.log_grad_params(&walker.config, &mut buffer);
            stats.push(energy, buffer.as_slice());
        }
        Ok(())
    }

    /// Mean and standard error of the walkers' local energies.
    ///
    /// `stderr = sd/√W` across walkers; `∞` for a single walker.
    pub fn energy_and_stderr(
        &self,
        graph: &HeisenbergGraph,
    ) -> Result<(f64, f64), VariationalError> {
        let energies = self.local_energies(graph)?;
        let count = energies.len();
        let mean = energies.iter().sum::<f64>() / count as f64;
        if count < 2 {
            return Ok((mean, f64::INFINITY));
        }
        let variance = energies
            .iter()
            .map(|energy| (energy - mean) * (energy - mean))
            .sum::<f64>()
            / (count - 1) as f64;
        Ok((mean, (variance / count as f64).sqrt()))
    }

    /// Shift the ansatz parameters, rebuild the Gram matrices and refresh the
    /// walkers' cached log-amplitudes.
    pub fn update_params(&mut self, delta: &[f64]) {
        self.state.update_params(delta);
        self.gram = build_gram(&self.state);
        for walker in &mut self.walkers {
            walker.log_psi = log_abs(self.state.contract(walker.config.spins(), &[]));
        }
    }
}
