//! Resonating-valence-bond (RVB) trial states on a finite spin lattice.
//!
//! # The state
//!
//! A **dimer covering** `C` of the lattice is a perfect matching of its
//! sites: every site belongs to exactly one dimer. Its state is the product
//! of singlets on those dimers,
//!
//! ```text
//! |C> = Π_{(a,b) ∈ C} (|↑_a ↓_b> − |↓_a ↑_b>) / √2 ,
//! ```
//!
//! where `(a, b)` is the *oriented* dimer and `(b, a)` would flip the sign of
//! the whole covering (see [Sign convention](#sign-convention)).
//!
//! and the RVB trial state is the coherent sum over coverings
//!
//! ```text
//! |ψ(θ)> = Σ_C f_C |C>,        f_C = exp(θ · L(C)) ,
//! ```
//!
//! where `L(C)` is the number of *long* dimers of `C` — dimers that are not
//! nearest-neighbour bonds of the model graph. `θ` is the single variational
//! parameter of the weighted family ([`WaveFunction::n_params`]` == 1`); the
//! unweighted nearest-neighbour RVB state (`f_C = 1`, `n_params() == 0`) is
//! [`RvbWavefunction::ring`].
//!
//! # Sign convention
//!
//! A dimer's singlet is defined up to one overall sign, fixed by the order in
//! which its two sites are written. Only the *relative* sign of two coverings
//! is physical, but it is load-bearing: under a global `i < j` order the
//! equal-weight 4-site ring superposition is the `E = 0` excited combination,
//! not the ground state. This module therefore orients every dimer **from its
//! even site to its odd site** when the two sites have opposite parity — on a
//! bipartite ring that is exactly the `A → B` orientation of the
//! Marshall-sign theorem, in which overlapping coverings have positive
//! overlap (Sutherland) — and falls back to `i < j` for same-parity dimers.
//! Dimers are still *stored* with `i < j`; the orientation is a pure sign
//! convention applied while summing amplitudes.
//!
//! With that gauge the amplitude of a spin configuration `s ∈ {↑,↓}^N` is
//!
//! ```text
//! <s|ψ> = 2^{-N/4} Σ_{C compatible with s} f_C (−1)^{k_C(s)} ,
//! ```
//!
//! where "compatible" means every dimer of `C` is antiparallel in `s`, and
//! `k_C(s)` counts the dimers whose *head* (the orientation's first site) is
//! down. Each compatible covering contributes one product of singlets, so no
//! sublattice rotation is applied to the amplitudes themselves. The prefactor
//! is `2^{-N/4}` — `N/2` dimers, one `1/√2` each. Configurations with
//! `N_↑ ≠ N/2` have amplitude exactly zero (every dimer holds one up and one
//! down spin), so the state lives in the `S^z = 0` sector only.
//!
//! # Coverings and amplitudes
//!
//! Coverings are enumerated **exactly** at construction time by depth-first
//! matching: repeatedly match the lowest unmatched site with each of its
//! still-unmatched neighbours. Nothing is sampled or truncated, so the ansatz
//! is a well-defined variational state for any finite graph whose perfect
//! matchings fit under [`MAX_COVERINGS`]. Costs:
//!
//! - number of coverings: `(N−1)!!` for the complete graph (`N = 14`:
//!   135 135; `N = 16`: 2 027 025, rejected by the cap), and `2` for a ring
//!   of any even `N` when only nearest-neighbour bonds are allowed;
//! - one amplitude: `O(#coverings · N/2)` — **exponential in `N`**, with no
//!   blocking, caching or lattice-symmetry reduction.
//!
//! That is deliberate: the exact covering sum is what makes the small-system
//! validation anchors (2, 4, 6 sites) machine-precision quantities, and the
//! state is only claimed for `N ≤ 16` sites. A production RVB solver would
//! need matrix-free amplitudes, symmetry-reduced coverings and a
//! fixed-node/Green's-function projector; all three are out of scope here
//! (see "Limitations").
//!
//! # Gradients
//!
//! The parameter derivative of the log-amplitude is the weighted covering
//! average of `L(C)` over the compatible coverings:
//!
//! ```text
//! ∂_θ ln|<s|ψ>| = Σ_C f_C (−1)^{k_C(s)} (L(C) − L_max)
//!               / Σ_C f_C (−1)^{k_C(s)}
//!               = ⟨L − L_max⟩_s ,
//! ```
//!
//! evaluated analytically in [`RvbWavefunction::dlog_dtheta`] (never by
//! finite differences on the hot path). The constant `L_max` is a global
//! (configuration-independent) weight normalisation, see
//! [`RvbWavefunction::weight_normalisation`]; it shifts `O_θ` by a constant,
//! which the centred SR statistics are invariant under. The coordinate
//! gradient ([`WaveFunction::log_grad`]) and the Laplacian are identically
//! zero: this ansatz lives on discrete spin configurations, not continuum
//! positions.
//!
//! # VMC integration
//!
//! [`RvbWavefunction::Config`] is [`SpinConfig`] (a spin assignment), not
//! [`Positions`](super::Positions), so the continuum
//! [`VmcKernel`](crate::variational::kernel::VmcKernel) does not apply — the
//! escape hatch its module docs describe ("an ansatz with an exotic `Config`
//! type would carry its own kernel"). [`RvbSampler`] is that kernel: a
//! pair-flip Metropolis sampler for `|ψ(s)|²` inside the `S^z = 0` sector
//! that reports the local energy of `H = J Σ_<ij> S_i·S_j` per walker and
//! fills the shared [`BlockStats`] accumulator with `(E_L, O_θ)` pairs, so
//! the L2 optimizers (e.g.
//! [`StochasticReconfiguration`](crate::variational::StochasticReconfiguration))
//! drive `θ` with no RVB-specific optimizer code.
//!
//! # Limitations
//!
//! - **Exponential cost.** Amplitudes sum over all perfect matchings, and the
//!   exact diagnostics ([`RvbWavefunction::exact_energy`],
//!   [`RvbWavefunction::exact_norm_squared`],
//!   [`RvbWavefunction::exact_bond_correlation`]) additionally sum over all
//!   `2^N` configurations with `N_↑ = N/2`. Practical up to `N ≈ 10–12`,
//!   hard-capped at `N = 16`. No large-system claim is made.
//! - **The RVB state is not the exact ground state** except where the
//!   variational subspace contains it: the 2-site singlet, and the 4-site
//!   ring, where the equal-weight nearest-neighbour RVB state is exactly the
//!   `S^z = 0` ground state. On the 6-site ring it sits above the exact
//!   ground state; the tests report that gap instead of hiding it.
//! - **Unfrustrated graphs only in practice.** The dimer gauge is the
//!   bipartite `A → B` (even → odd) one and the amplitudes are real, so
//!   frustrated graphs — where no such colouring exists — are not expected to
//!   be well described.
//! - **`S^z = 0` sector only.** The ansatz has exactly `N/2` up spins: no
//!   magnetization sectors, and a single spin flip leaves the support, so
//!   pair flips are the only meaningful proposals.
//! - **Variational Monte Carlo only.** No DMC/GFMC projection (the usual way
//!   to go below the variational bound), no checkpoint serialisation.
//! - **Hamiltonian placement.** [`HeisenbergGraph`] lives here because
//!   `variational::hamiltonian` is continuum-only (harmonic trap, pair
//!   potentials) and is outside this change's write scope; it should move
//!   there once a lattice Hamiltonian layer exists.
//!
//! # References
//!
//! - P. W. Anderson, *Resonating valence bonds: a new kind of insulator?*,
//!   Mater. Res. Bull. **8**, 153 (1973).
//! - B. Sutherland, *Ground-state properties of a resonating valence-bond
//!   state*, Phys. Rev. B **37**, 3786 (1988) — the covering-overlap
//!   (`<C|C'>`) algebra the normalisation test cross-checks.
//! - S. Liang, B. Douçot & P. W. Anderson, *Some new variational
//!   resonating-valence-bond wavefunctions*, Phys. Rev. Lett. **61**, 365
//!   (1988) — the short/long-bond weighted family behind `θ`.
//! - `research/vmc/DESIGN.md` and `docs/ref/md/vmc/sorella-1998-sr.md` for
//!   the estimator and SR conventions this module plugs into.

use std::f64::consts::FRAC_1_SQRT_2;

use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;

use carlo_rs::{RngPhase, RngStreamKey};

use crate::variational::error::VariationalError;
use crate::variational::optimizer::BlockStats;

use super::{DeltaLog, GradBuffer, ParamGradBuffer, Point, WaveFunction, WaveFunctionParams};

/// Largest site count this ansatz accepts.
pub const MAX_SITES: usize = 16;

/// Largest number of dimer coverings enumerated at construction time.
///
/// Guards the exact covering sum against accidental exponential blow-up: the
/// complete graph has `(N−1)!!` coverings, so `N = 14` (135 135) is accepted
/// and `N = 16` (2 027 025) is rejected.
pub const MAX_COVERINGS: usize = 200_000;

/// Admissible magnitude of the long-bond weight parameter `θ`.
///
/// Amplitude weights are `exp(θ (L(C) − L_max))` with `L ≤ N/2 ≤ 8`, so
/// `|θ| ≤ 20` bounds every exponent by `160`: no overflow, and the family is
/// already saturated (weight ratio `e^{-40}`) long before the limit.
pub const THETA_LIMIT: f64 = 20.0;

/// `ln|a|`, with the trait's node convention `ln 0 = −∞`.
#[inline]
fn log_abs(amplitude: f64) -> f64 {
    if amplitude == 0.0 {
        f64::NEG_INFINITY
    } else {
        amplitude.abs().ln()
    }
}

/// Whether the singlet of the dimer `(left, right)`, `left < right`, is
/// written with `left` first.
///
/// The gauge is documented in [Sign convention](self#sign-convention): even
/// sites head their dimers when the two parities differ (the `A → B`
/// orientation on a bipartite lattice), otherwise the lower index does.
#[inline]
fn head_is_left(left: usize, right: usize) -> bool {
    debug_assert!(left < right, "dimers are stored with left < right");
    if (left ^ right) & 1 == 1 {
        left.is_multiple_of(2)
    } else {
        true
    }
}

/// Validate a long-bond weight parameter.
fn validate_theta(theta: f64) -> Result<(), VariationalError> {
    if !theta.is_finite() || theta.abs() > THETA_LIMIT {
        return Err(VariationalError::invalid(
            "theta",
            format!("must be finite with |theta| <= {THETA_LIMIT}, got {theta}"),
        ));
    }
    Ok(())
}

/// A spin-1/2 configuration: one `±1` per site (`+1` = up, `−1` = down).
///
/// `s^z_i = ±1/2`, hence `s^z_i s^z_j = s_i s_j / 4`. This is the
/// [`WaveFunction::Config`] of [`RvbWavefunction`]: a discrete spin
/// assignment instead of continuum [`Positions`](super::Positions).
#[derive(Clone, Debug, PartialEq)]
pub struct SpinConfig {
    spins: Vec<f64>,
}

impl SpinConfig {
    /// Validate a raw spin vector: non-empty, every component exactly `±1`.
    pub fn new(spins: Vec<f64>) -> Result<Self, VariationalError> {
        if spins.is_empty() {
            return Err(VariationalError::invalid("spins", "must not be empty"));
        }
        if let Some(bad) = spins.iter().find(|spin| **spin != 1.0 && **spin != -1.0) {
            return Err(VariationalError::invalid(
                "spins",
                format!("every component must be +1 (up) or -1 (down), got {bad}"),
            ));
        }
        Ok(Self { spins })
    }

    /// Build from up/down flags (`true` = up).
    pub fn from_up_downs(up: &[bool]) -> Self {
        Self {
            spins: up
                .iter()
                .map(|&is_up| if is_up { 1.0 } else { -1.0 })
                .collect(),
        }
    }

    /// Number of sites.
    pub fn n_sites(&self) -> usize {
        self.spins.len()
    }

    /// Raw `±1` spins.
    pub fn spins(&self) -> &[f64] {
        &self.spins
    }

    /// Whether `site` is up (`false` when out of range).
    pub fn is_up(&self, site: usize) -> bool {
        matches!(self.spins.get(site), Some(spin) if *spin > 0.0)
    }

    /// Number of up spins.
    pub fn up_count(&self) -> usize {
        self.spins.iter().filter(|spin| **spin > 0.0).count()
    }

    /// Flip the pair `left`/`right` in place (out-of-range indices are
    /// ignored).
    pub fn flip_pair(&mut self, left: usize, right: usize) {
        if let Some(slot) = self.spins.get_mut(left) {
            *slot = -*slot;
        }
        if let Some(slot) = self.spins.get_mut(right) {
            *slot = -*slot;
        }
    }

    /// Up/down flags (`true` = up).
    pub fn to_up_downs(&self) -> Vec<bool> {
        self.spins.iter().map(|spin| *spin > 0.0).collect()
    }
}

impl AsRef<[f64]> for SpinConfig {
    fn as_ref(&self) -> &[f64] {
        &self.spins
    }
}

impl AsMut<[f64]> for SpinConfig {
    fn as_mut(&mut self) -> &mut [f64] {
        &mut self.spins
    }
}

/// Up to two site overrides applied while evaluating an amplitude.
///
/// The proposal path (a single flip in [`WaveFunction::delta_log`], a pair
/// flip in [`RvbSampler`]) must not allocate, so "what would the amplitude be
/// if these sites held other spins" is expressed as a read-time override
/// instead of a cloned configuration buffer.
#[derive(Clone, Copy, Debug)]
struct Overrides {
    sites: [usize; 2],
    values: [f64; 2],
    len: usize,
}

impl Overrides {
    /// No override: read the configuration as it is.
    const NONE: Self = Self {
        sites: [0; 2],
        values: [0.0; 2],
        len: 0,
    };

    /// Replace the spin of one site.
    fn single(site: usize, value: f64) -> Self {
        Self {
            sites: [site, 0],
            values: [value, 0.0],
            len: 1,
        }
    }

    /// Replace the spins of two sites.
    fn pair(left: usize, right: usize, left_value: f64, right_value: f64) -> Self {
        Self {
            sites: [left, right],
            values: [left_value, right_value],
            len: 2,
        }
    }

    /// Spin at `site`, with overrides taking precedence.
    #[inline]
    fn get(&self, spins: &[f64], site: usize) -> f64 {
        if self.len > 0 && self.sites[0] == site {
            return self.values[0];
        }
        if self.len > 1 && self.sites[1] == site {
            return self.values[1];
        }
        spins[site]
    }
}

/// Heisenberg model `H = J Σ_{(i,j)∈bonds} S_i·S_j` on a finite graph.
///
/// The model the RVB state is measured against. It lives in this module
/// because the variational family's Hamiltonian layer
/// (`variational::hamiltonian`) is continuum-only (kinetic term, harmonic
/// trap, pair potentials) and is outside this change's write scope; it
/// belongs there once a lattice Hamiltonian layer exists.
#[derive(Clone, Debug)]
pub struct HeisenbergGraph {
    n_sites: usize,
    bonds: Vec<(usize, usize)>,
    coupling: f64,
}

impl HeisenbergGraph {
    /// Validate and build a graph from an explicit bond list.
    ///
    /// Bonds are canonicalised to `i < j`, sorted, and must be distinct;
    /// `coupling` is `J` and must be finite.
    pub fn new(
        n_sites: usize,
        bonds: Vec<(usize, usize)>,
        coupling: f64,
    ) -> Result<Self, VariationalError> {
        if !(2..=MAX_SITES).contains(&n_sites) {
            return Err(VariationalError::invalid(
                "n_sites",
                format!("must be in 2..={MAX_SITES}, got {n_sites}"),
            ));
        }
        if !coupling.is_finite() {
            return Err(VariationalError::invalid(
                "coupling",
                format!("must be finite, got {coupling}"),
            ));
        }
        let bonds = normalize_bonds(n_sites, &bonds)?;
        Ok(Self {
            n_sites,
            bonds,
            coupling,
        })
    }

    /// Ring `0–1–2–…–(N−1)–0` with coupling `J`.
    ///
    /// A two-site ring is the single bond `(0, 1)`.
    pub fn ring(n_sites: usize, coupling: f64) -> Result<Self, VariationalError> {
        let bonds = ring_bonds(n_sites)?;
        Self::new(n_sites, bonds, coupling)
    }

    /// Number of sites.
    pub fn n_sites(&self) -> usize {
        self.n_sites
    }

    /// Bonds, canonicalised to `i < j` and sorted.
    pub fn bonds(&self) -> &[(usize, usize)] {
        &self.bonds
    }

    /// Exchange coupling `J`.
    pub fn coupling(&self) -> f64 {
        self.coupling
    }
}

/// Canonicalise, validate and sort a bond list.
fn normalize_bonds(
    n_sites: usize,
    bonds: &[(usize, usize)],
) -> Result<Vec<(usize, usize)>, VariationalError> {
    let mut normalized = Vec::with_capacity(bonds.len());
    for &(left, right) in bonds {
        if left == right {
            return Err(VariationalError::invalid(
                "bonds",
                format!("a bond joins two distinct sites, got ({left}, {right})"),
            ));
        }
        if left >= n_sites || right >= n_sites {
            return Err(VariationalError::invalid(
                "bonds",
                format!("bond ({left}, {right}) is out of range for {n_sites} sites"),
            ));
        }
        normalized.push(if left < right {
            (left, right)
        } else {
            (right, left)
        });
    }
    if normalized.is_empty() {
        return Err(VariationalError::invalid(
            "bonds",
            "at least one bond is required",
        ));
    }
    normalized.sort_unstable();
    if let Some(duplicate) = normalized.windows(2).find(|window| window[0] == window[1]) {
        return Err(VariationalError::invalid(
            "bonds",
            format!("duplicate bond ({}, {})", duplicate[0].0, duplicate[0].1),
        ));
    }
    Ok(normalized)
}

/// Nearest-neighbour bonds of the ring `0–1–2–…–(N−1)–0`, canonicalised.
fn ring_bonds(n_sites: usize) -> Result<Vec<(usize, usize)>, VariationalError> {
    if !(2..=MAX_SITES).contains(&n_sites) {
        return Err(VariationalError::invalid(
            "n_sites",
            format!("must be in 2..={MAX_SITES}, got {n_sites}"),
        ));
    }
    let mut bonds: Vec<(usize, usize)> = (0..n_sites)
        .map(|site| {
            let next = (site + 1) % n_sites;
            if site < next {
                (site, next)
            } else {
                (next, site)
            }
        })
        .collect();
    bonds.sort_unstable();
    bonds.dedup();
    Ok(bonds)
}

/// One perfect matching: its dimers (`i < j`) and how many are long bonds.
#[derive(Clone, Debug)]
struct Covering {
    dimers: Vec<(usize, usize)>,
    long_bonds: usize,
}

/// Recursively enumerate every perfect matching of `neighbours`.
///
/// Matches the lowest unmatched site with each still-unmatched neighbour, so
/// each covering is produced with its dimers in increasing first-site order —
/// the enumeration order is deterministic.
fn enumerate_matchings(
    neighbours: &[Vec<usize>],
) -> Result<Vec<Vec<(usize, usize)>>, VariationalError> {
    let mut matched = vec![false; neighbours.len()];
    let mut current = Vec::with_capacity(neighbours.len() / 2);
    let mut coverings = Vec::new();
    collect_matchings(neighbours, &mut matched, &mut current, &mut coverings)?;
    Ok(coverings)
}

/// Depth-first worker of [`enumerate_matchings`].
fn collect_matchings(
    neighbours: &[Vec<usize>],
    matched: &mut [bool],
    current: &mut Vec<(usize, usize)>,
    coverings: &mut Vec<Vec<(usize, usize)>>,
) -> Result<(), VariationalError> {
    let Some(site) = matched.iter().position(|matched| !matched) else {
        if coverings.len() >= MAX_COVERINGS {
            return Err(VariationalError::invalid(
                "coverings",
                format!("more than {MAX_COVERINGS} perfect matchings; the exact covering sum is not tractable"),
            ));
        }
        coverings.push(current.clone());
        return Ok(());
    };
    matched[site] = true;
    for &other in &neighbours[site] {
        if matched[other] {
            continue;
        }
        matched[other] = true;
        current.push((site, other));
        collect_matchings(neighbours, matched, current, coverings)?;
        current.pop();
        matched[other] = false;
    }
    matched[site] = false;
    Ok(())
}

/// RVB trial wave function `|ψ(θ)> = Σ_C f_C |C>` on a finite spin lattice.
///
/// See the module documentation for the state, the sign convention, the
/// covering/amplitude algorithm, the gradient and the (exponential) cost.
#[derive(Clone, Debug)]
pub struct RvbWavefunction {
    n_sites: usize,
    short_bonds: Vec<(usize, usize)>,
    coverings: Vec<Covering>,
    long_max: usize,
    theta: f64,
    n_params: usize,
    singlet_factor: f64,
}

impl RvbWavefunction {
    /// Unweighted nearest-neighbour RVB state on a ring.
    ///
    /// Coverings are the perfect matchings of the ring graph (`2` for every
    /// even `N`), every `f_C = 1`, and `n_params() == 0`.
    pub fn ring(n_sites: usize) -> Result<Self, VariationalError> {
        let bonds = ring_bonds(n_sites)?;
        Self::build(n_sites, bonds, false, 0.0)
    }

    /// RVB state on a ring whose coverings may also use *long* bonds.
    ///
    /// The matching graph is complete (every pair is a dimer candidate);
    /// `bonds` of the ring are short, every other pair is long, and a
    /// covering's weight is `f_C = exp(θ L(C))` with `L(C)` its number of
    /// long dimers. This is the one-parameter Liang–Douçot–Anderson family
    /// (`n_params() == 1`), except for `N = 2` where no covering has a long
    /// dimer and the parameter is dropped (`n_params() == 0`).
    pub fn ring_with_long_bonds(n_sites: usize, theta: f64) -> Result<Self, VariationalError> {
        let bonds = ring_bonds(n_sites)?;
        validate_theta(theta)?;
        Self::build(n_sites, bonds, true, theta)
    }

    /// Unweighted RVB state whose coverings are the perfect matchings of
    /// `bonds` (every bond counts as short, so `n_params() == 0`).
    pub fn from_bonds(n_sites: usize, bonds: &[(usize, usize)]) -> Result<Self, VariationalError> {
        let bonds = normalize_bonds(n_sites, bonds)?;
        Self::build(n_sites, bonds, false, 0.0)
    }

    /// Shared constructor: enumerate coverings, count long dimers, set `θ`.
    fn build(
        n_sites: usize,
        short_bonds: Vec<(usize, usize)>,
        long_bonds_allowed: bool,
        theta: f64,
    ) -> Result<Self, VariationalError> {
        if !(2..=MAX_SITES).contains(&n_sites) {
            return Err(VariationalError::invalid(
                "n_sites",
                format!("must be in 2..={MAX_SITES}, got {n_sites}"),
            ));
        }
        if !n_sites.is_multiple_of(2) {
            return Err(VariationalError::invalid(
                "n_sites",
                format!("a dimer covering needs an even site count, got {n_sites}"),
            ));
        }
        if n_sites >= u64::BITS as usize {
            return Err(VariationalError::invalid(
                "n_sites",
                format!(
                    "exhaustive configuration sums need N < {}, got {n_sites}",
                    u64::BITS
                ),
            ));
        }
        let short_bonds = normalize_bonds(n_sites, &short_bonds)?;
        let mut is_short = vec![false; n_sites * n_sites];
        for &(left, right) in &short_bonds {
            is_short[left * n_sites + right] = true;
            is_short[right * n_sites + left] = true;
        }
        let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); n_sites];
        if long_bonds_allowed {
            for left in 0..n_sites {
                for right in (left + 1)..n_sites {
                    neighbours[left].push(right);
                    neighbours[right].push(left);
                }
            }
        } else {
            for &(left, right) in &short_bonds {
                neighbours[left].push(right);
                neighbours[right].push(left);
            }
        }
        for list in &mut neighbours {
            list.sort_unstable();
        }
        let matchings = enumerate_matchings(&neighbours)?;
        if matchings.is_empty() {
            return Err(VariationalError::invalid(
                "bonds",
                "the bond graph admits no perfect matching, so no dimer covering exists",
            ));
        }
        let coverings: Vec<Covering> = matchings
            .into_iter()
            .map(|dimers| {
                let long_bonds = dimers
                    .iter()
                    .filter(|(left, right)| !is_short[left * n_sites + right])
                    .count();
                Covering { dimers, long_bonds }
            })
            .collect();
        let long_max = coverings
            .iter()
            .map(|covering| covering.long_bonds)
            .max()
            .unwrap_or(0);
        let n_params = usize::from(long_bonds_allowed && long_max > 0);
        let theta = if n_params == 1 { theta } else { 0.0 };
        Ok(Self {
            n_sites,
            short_bonds,
            coverings,
            long_max,
            theta,
            n_params,
            singlet_factor: FRAC_1_SQRT_2.powi(n_sites as i32 / 2),
        })
    }

    /// Number of sites.
    pub fn n_sites(&self) -> usize {
        self.n_sites
    }

    /// Short (nearest-neighbour) bonds of the model graph.
    pub fn short_bonds(&self) -> &[(usize, usize)] {
        &self.short_bonds
    }

    /// The long-bond weight parameter `θ` (`0` for the unweighted family).
    pub fn theta(&self) -> f64 {
        self.theta
    }

    /// Number of dimer coverings summed exactly.
    pub fn n_coverings(&self) -> usize {
        self.coverings.len()
    }

    /// The dimers of covering `index` (`i < j`, increasing first site).
    pub fn covering(&self, index: usize) -> Option<&[(usize, usize)]> {
        self.coverings
            .get(index)
            .map(|covering| covering.dimers.as_slice())
    }

    /// How many dimers of covering `index` are long bonds.
    pub fn covering_long_bonds(&self, index: usize) -> Option<usize> {
        self.coverings
            .get(index)
            .map(|covering| covering.long_bonds)
    }

    /// Largest number of long dimers over all coverings (`L_max`).
    ///
    /// This is the global weight normalisation: amplitudes use
    /// `f_C = exp(θ (L(C) − L_max))` so that `0 < f_C ≤ 1` and no exponent
    /// can overflow for `|θ| ≤ THETA_LIMIT`. The dropped factor
    /// `exp(−θ L_max)` is configuration-independent, so it cancels in every
    /// ratio (Metropolis, log-derivatives) and in every normalised
    /// expectation value; it shifts `∂_θ ln|ψ|` by a constant, which the
    /// centred SR statistics are invariant under.
    pub fn weight_normalisation(&self) -> usize {
        self.long_max
    }

    /// Product of the per-dimer singlet factors, `(1/√2)^{N/2} = 2^{-N/4}`.
    pub fn singlet_factor(&self) -> f64 {
        self.singlet_factor
    }

    /// Weight `f_C` of covering `index` (see [`Self::weight_normalisation`]).
    pub fn covering_weight(&self, index: usize) -> Option<f64> {
        self.coverings
            .get(index)
            .map(|covering| self.weight(covering))
    }

    /// `f_C = exp(θ (L(C) − L_max))`.
    #[inline]
    fn weight(&self, covering: &Covering) -> f64 {
        if self.n_params == 0 {
            1.0
        } else {
            let excess = covering.long_bonds as f64 - self.long_max as f64;
            (self.theta * excess).exp()
        }
    }

    /// Exact amplitude `⟨s|ψ⟩` (sign convention in the module docs).
    ///
    /// Errors when `config` was built for a different site count; a
    /// configuration outside the `S^z = 0` sector is *not* an error — its
    /// amplitude is exactly `0`.
    pub fn amplitude(&self, config: &SpinConfig) -> Result<f64, VariationalError> {
        if config.n_sites() != self.n_sites {
            return Err(VariationalError::invalid(
                "config",
                format!("expected {} sites, got {}", self.n_sites, config.n_sites()),
            ));
        }
        Ok(self.amplitude_over(config.spins(), Overrides::NONE))
    }

    /// Amplitude of a raw spin slice with optional read-time overrides.
    ///
    /// Total and allocation-free: a slice of the wrong length yields `0`.
    fn amplitude_over(&self, spins: &[f64], overrides: Overrides) -> f64 {
        if spins.len() != self.n_sites {
            return 0.0;
        }
        let mut sum = 0.0;
        for covering in &self.coverings {
            let mut sign = 1.0;
            let mut compatible = true;
            for &(left, right) in &covering.dimers {
                let (head, tail) = if head_is_left(left, right) {
                    (left, right)
                } else {
                    (right, left)
                };
                let head_spin = overrides.get(spins, head);
                let tail_spin = overrides.get(spins, tail);
                if (head_spin > 0.0) == (tail_spin > 0.0) {
                    compatible = false;
                    break;
                }
                if head_spin <= 0.0 {
                    sign = -sign;
                }
            }
            if compatible {
                sum += self.weight(covering) * sign;
            }
        }
        self.singlet_factor * sum
    }

    /// Amplitude and `∂_θ ln|amplitude|` in a single covering pass.
    ///
    /// Returns `(0.0, 0.0)` at an amplitude node, where the logarithmic
    /// derivative is undefined and the trait convention is to contribute
    /// nothing.
    pub fn amplitude_and_dlog(&self, config: &SpinConfig) -> Result<(f64, f64), VariationalError> {
        if config.n_sites() != self.n_sites {
            return Err(VariationalError::invalid(
                "config",
                format!("expected {} sites, got {}", self.n_sites, config.n_sites()),
            ));
        }
        Ok(self.amplitude_and_dlog_over(config.spins(), Overrides::NONE))
    }

    /// [`Self::amplitude_and_dlog`] on a raw slice (total, allocation-free).
    fn amplitude_and_dlog_over(&self, spins: &[f64], overrides: Overrides) -> (f64, f64) {
        if spins.len() != self.n_sites {
            return (0.0, 0.0);
        }
        let mut sum = 0.0;
        let mut derivative = 0.0;
        for covering in &self.coverings {
            let mut sign = 1.0;
            let mut compatible = true;
            for &(left, right) in &covering.dimers {
                let (head, tail) = if head_is_left(left, right) {
                    (left, right)
                } else {
                    (right, left)
                };
                let head_spin = overrides.get(spins, head);
                let tail_spin = overrides.get(spins, tail);
                if (head_spin > 0.0) == (tail_spin > 0.0) {
                    compatible = false;
                    break;
                }
                if head_spin <= 0.0 {
                    sign = -sign;
                }
            }
            if compatible {
                let weight = self.weight(covering);
                let signed = weight * sign;
                sum += signed;
                derivative += signed * (covering.long_bonds as f64 - self.long_max as f64);
            }
        }
        let amplitude = self.singlet_factor * sum;
        let dlog = if sum == 0.0 { 0.0 } else { derivative / sum };
        (amplitude, dlog)
    }

    /// `∂_θ ln|⟨s|ψ⟩|`, the SR operator `O_θ` (`0` without a parameter).
    pub fn dlog_dtheta(&self, config: &SpinConfig) -> Result<f64, VariationalError> {
        if self.n_params == 0 {
            return Ok(0.0);
        }
        Ok(self.amplitude_and_dlog(config)?.1)
    }

    /// Local energy `E_L(s) = Σ_bonds J [s^z_i s^z_j + ½ ψ(s^{ij})/ψ(s)]`.
    ///
    /// `s^{ij}` is `s` with both spins flipped; the exchange term contributes
    /// only for an antiparallel pair, where `½` is the matrix element of
    /// `S_i·S_j` in the `S^z` basis. Errors at an amplitude node, where the
    /// local energy is undefined.
    pub fn local_energy(
        &self,
        config: &SpinConfig,
        graph: &HeisenbergGraph,
    ) -> Result<f64, VariationalError> {
        self.require_matching_sizes(config, graph.n_sites())?;
        let amplitude = self.require_amplitude(config)?;
        let spins = config.spins();
        let mut total = 0.0;
        for &(left, right) in graph.bonds() {
            total += graph.coupling() * self.bond_term(spins, amplitude, left, right);
        }
        Ok(total)
    }

    /// `⟨s|S_i·S_j|ψ⟩ / ⟨s|ψ⟩` — the local bond correlation, **without** `J`.
    ///
    /// Errors at an amplitude node and for invalid site indices.
    pub fn bond_correlation(
        &self,
        config: &SpinConfig,
        left: usize,
        right: usize,
    ) -> Result<f64, VariationalError> {
        self.require_matching_sizes(config, self.n_sites)?;
        self.require_sites(left, right)?;
        let amplitude = self.require_amplitude(config)?;
        Ok(self.bond_term(config.spins(), amplitude, left, right))
    }

    /// One bond's local value `s^z_i s^z_j + ½ ψ(s^{ij})/ψ(s)` (no `J`).
    fn bond_term(&self, spins: &[f64], amplitude: f64, left: usize, right: usize) -> f64 {
        let left_spin = spins[left];
        let right_spin = spins[right];
        let mut term = 0.25 * left_spin * right_spin;
        if (left_spin > 0.0) != (right_spin > 0.0) {
            let flipped =
                self.amplitude_over(spins, Overrides::pair(left, right, -left_spin, -right_spin));
            term += 0.5 * flipped / amplitude;
        }
        term
    }

    /// Exact `⟨ψ|ψ⟩ = Σ_s |⟨s|ψ⟩|²` over the `S^z = 0` sector.
    pub fn exact_norm_squared(&self) -> f64 {
        let mut total = 0.0;
        self.for_each_balanced_configuration(|_spins, amplitude| {
            total += amplitude * amplitude;
        });
        total
    }

    /// Exact variational energy `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩` on `graph`.
    ///
    /// Deterministic (no Monte Carlo noise): sums the local energy over every
    /// `S^z = 0` configuration weighted by `|ψ|²`. Cost `O(2^N · #coverings)`.
    pub fn exact_energy(&self, graph: &HeisenbergGraph) -> Result<f64, VariationalError> {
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
        let bonds = graph.bonds();
        let coupling = graph.coupling();
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        self.for_each_balanced_configuration(|spins, amplitude| {
            if amplitude == 0.0 {
                return;
            }
            let weight = amplitude * amplitude;
            let mut energy = 0.0;
            for &(left, right) in bonds {
                energy += coupling * self.bond_term(spins, amplitude, left, right);
            }
            numerator += weight * energy;
            denominator += weight;
        });
        if denominator == 0.0 {
            return Err(VariationalError::invalid(
                "state",
                "the trial state has no amplitude on any S^z = 0 configuration",
            ));
        }
        Ok(numerator / denominator)
    }

    /// Exact `⟨S_i·S_j⟩` in the trial state (deterministic, `J` factored out).
    pub fn exact_bond_correlation(
        &self,
        left: usize,
        right: usize,
    ) -> Result<f64, VariationalError> {
        self.require_sites(left, right)?;
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        self.for_each_balanced_configuration(|spins, amplitude| {
            if amplitude == 0.0 {
                return;
            }
            let weight = amplitude * amplitude;
            numerator += weight * self.bond_term(spins, amplitude, left, right);
            denominator += weight;
        });
        if denominator == 0.0 {
            return Err(VariationalError::invalid(
                "state",
                "the trial state has no amplitude on any S^z = 0 configuration",
            ));
        }
        Ok(numerator / denominator)
    }

    /// Visit every `S^z = 0` configuration with its exact amplitude.
    ///
    /// Configurations with `N_↑ ≠ N/2` are skipped: their amplitude is
    /// exactly zero, so they contribute nothing to any weighted sum.
    fn for_each_balanced_configuration(&self, mut visit: impl FnMut(&[f64], f64)) {
        let half = self.n_sites / 2;
        let mut spins = vec![-1.0; self.n_sites];
        for bits in 0u64..(1u64 << self.n_sites) {
            if bits.count_ones() as usize != half {
                continue;
            }
            for (site, spin) in spins.iter_mut().enumerate() {
                *spin = if bits >> site & 1 == 1 { 1.0 } else { -1.0 };
            }
            let amplitude = self.amplitude_over(&spins, Overrides::NONE);
            visit(&spins, amplitude);
        }
    }

    /// Validate that `config` and `n_sites` describe this ansatz.
    fn require_matching_sizes(
        &self,
        config: &SpinConfig,
        n_sites: usize,
    ) -> Result<(), VariationalError> {
        if config.n_sites() != self.n_sites || n_sites != self.n_sites {
            return Err(VariationalError::invalid(
                "config",
                format!(
                    "site count mismatch: ansatz {}, configuration {}, other object {}",
                    self.n_sites,
                    config.n_sites(),
                    n_sites
                ),
            ));
        }
        Ok(())
    }

    /// Validate a bond's site indices.
    fn require_sites(&self, left: usize, right: usize) -> Result<(), VariationalError> {
        if left == right || left >= self.n_sites || right >= self.n_sites {
            return Err(VariationalError::invalid(
                "sites",
                format!(
                    "a bond needs two distinct sites below {}, got ({left}, {right})",
                    self.n_sites
                ),
            ));
        }
        Ok(())
    }

    /// The configuration's amplitude, rejecting amplitude nodes.
    fn require_amplitude(&self, config: &SpinConfig) -> Result<f64, VariationalError> {
        let amplitude = self.amplitude_over(config.spins(), Overrides::NONE);
        if amplitude == 0.0 {
            return Err(VariationalError::invalid(
                "config",
                "the trial amplitude vanishes here, so local quantities are undefined at this node",
            ));
        }
        Ok(amplitude)
    }
}

/// One Metropolis walker: a spin configuration and its cached `ln|ψ|`.
#[derive(Clone, Debug)]
pub struct RvbWalker {
    config: SpinConfig,
    log_psi: f64,
}

impl RvbWalker {
    /// The walker's current spin configuration.
    pub fn config(&self) -> &SpinConfig {
        &self.config
    }

    /// The walker's cached `ln|⟨s|ψ⟩|`.
    pub fn log_psi(&self) -> f64 {
        self.log_psi
    }
}

/// Metropolis sampler for the pair-flip dynamics of an [`RvbWavefunction`].
///
/// # Moves
///
/// A proposal picks an unordered pair `(i, j)` uniformly and tries to flip
/// both spins. A dimer is a singlet, so flipping a pair whose spins are
/// parallel leaves the amplitude identically zero: those proposals are
/// rejected without evaluating the ansatz and without consuming a uniform
/// variate beyond the pair draw. Every other proposal is accepted with
/// probability `min(1, |ψ(s^{ij})/ψ(s)|²)`, the usual real-amplitude
/// Metropolis rule.
///
/// # Reproducibility
///
/// Randomness is derived, never stored: a sweep's master stream is
/// [`RngStreamKey`]`(seed).with_substream(sweep).with_phase(phase)` and each
/// walker's stream is seeded from a salt drawn from that master stream and
/// keyed by the walker index. The same seed, walker count and call sequence
/// therefore reproduce every configuration bit for bit.
///
/// # Cost
///
/// `O(N · #coverings)` amplitude evaluations per sweep.
#[derive(Clone, Debug)]
pub struct RvbSampler {
    state: RvbWavefunction,
    walkers: Vec<RvbWalker>,
    seed: u64,
    sweeps: u64,
    attempted: u64,
    accepted: u64,
}

impl RvbSampler {
    /// Start `n_walkers` walkers from the first `S^z = 0` configuration with
    /// a non-zero amplitude.
    ///
    /// A deterministic start keeps runs reproducible; the subsequent
    /// thermalisation sweeps decorrelate the walkers.
    pub fn new(
        state: RvbWavefunction,
        n_walkers: usize,
        seed: u64,
    ) -> Result<Self, VariationalError> {
        if n_walkers < 2 {
            return Err(VariationalError::invalid(
                "n_walkers",
                format!("need at least 2 walkers for an error bar, got {n_walkers}"),
            ));
        }
        let start = start_configuration(&state)?;
        let log_psi = log_abs(state.amplitude_over(start.spins(), Overrides::NONE));
        let walkers = (0..n_walkers)
            .map(|_| RvbWalker {
                config: start.clone(),
                log_psi,
            })
            .collect();
        Ok(Self {
            state,
            walkers,
            seed,
            sweeps: 0,
            attempted: 0,
            accepted: 0,
        })
    }

    /// The ansatz being sampled.
    pub fn state(&self) -> &RvbWavefunction {
        &self.state
    }

    /// The walkers, with their configurations and cached log-amplitudes.
    pub fn walkers(&self) -> &[RvbWalker] {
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

    /// Number of pair-flip proposals made so far.
    pub fn attempted(&self) -> u64 {
        self.attempted
    }

    /// Number of accepted proposals so far.
    pub fn accepted(&self) -> u64 {
        self.accepted
    }

    /// Fraction of accepted proposals (`0` before the first sweep).
    pub fn acceptance_ratio(&self) -> f64 {
        if self.attempted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.attempted as f64
        }
    }

    /// One sweep: `N` pair-flip proposals for every walker.
    ///
    /// `phase` selects the `RngPhase` stream of the sweep, so thermalisation
    /// and measurement draws never overlap.
    pub fn sweep(&mut self, phase: RngPhase) {
        let Self {
            state,
            walkers,
            seed,
            sweeps,
            attempted,
            accepted,
        } = self;
        let n_sites = state.n_sites();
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
            for _ in 0..n_sites {
                *attempted += 1;
                let first = stream.random_range(0..n_sites);
                let mut second = stream.random_range(0..n_sites - 1);
                if second >= first {
                    second += 1;
                }
                let first_spin = walker.config.spins()[first];
                let second_spin = walker.config.spins()[second];
                if (first_spin > 0.0) == (second_spin > 0.0) {
                    continue;
                }
                let flipped = state.amplitude_over(
                    walker.config.spins(),
                    Overrides::pair(first, second, -first_spin, -second_spin),
                );
                if flipped == 0.0 {
                    continue;
                }
                let log_ratio = 2.0 * (log_abs(flipped) - walker.log_psi);
                if stream.random::<f64>().ln() < log_ratio {
                    walker.config.flip_pair(first, second);
                    walker.log_psi = log_abs(flipped);
                    *accepted += 1;
                }
            }
        }
        *sweeps += 1;
    }

    /// `sweeps` thermalisation sweeps on the `Thermalization` stream.
    pub fn thermalize(&mut self, sweeps: usize) {
        for _ in 0..sweeps {
            self.sweep(RngPhase::Thermalization);
        }
    }

    /// One sweep on the `Measurement` stream.
    pub fn measurement_sweep(&mut self) {
        self.sweep(RngPhase::Measurement);
    }

    /// The walkers' local energies `E_L(s)` on `graph`.
    pub fn local_energies(&self, graph: &HeisenbergGraph) -> Result<Vec<f64>, VariationalError> {
        self.walkers
            .iter()
            .map(|walker| self.state.local_energy(&walker.config, graph))
            .collect()
    }

    /// Push one local-energy / operator sample per walker into `stats`.
    ///
    /// The operator is `O_θ(s) = ∂_θ ln|⟨s|ψ⟩|`, absent for the
    /// parameter-free family. Together with [`Self::sweep`] this feeds the
    /// existing [`BlockStats`] → [`StochasticReconfiguration`] pipeline.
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
        for walker in &self.walkers {
            let energy = self.state.local_energy(&walker.config, graph)?;
            let operator = if self.state.n_params() == 1 {
                vec![self.state.dlog_dtheta(&walker.config)?]
            } else {
                Vec::new()
            };
            stats.push(energy, &operator);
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

    /// Shift the ansatz parameters and refresh every cached log-amplitude.
    pub fn update_params(&mut self, delta: &[f64]) {
        self.state.update_params(delta);
        for walker in &mut self.walkers {
            walker.log_psi = log_abs(
                self.state
                    .amplitude_over(walker.config.spins(), Overrides::NONE),
            );
        }
    }
}

/// The first `S^z = 0` configuration whose amplitude does not vanish.
fn start_configuration(state: &RvbWavefunction) -> Result<SpinConfig, VariationalError> {
    let n_sites = state.n_sites();
    let half = n_sites / 2;
    let mut spins = vec![-1.0; n_sites];
    for bits in 0u64..(1u64 << n_sites) {
        if bits.count_ones() as usize != half {
            continue;
        }
        for (site, spin) in spins.iter_mut().enumerate() {
            *spin = if bits >> site & 1 == 1 { 1.0 } else { -1.0 };
        }
        if state.amplitude_over(&spins, Overrides::NONE) != 0.0 {
            return SpinConfig::new(spins);
        }
    }
    Err(VariationalError::invalid(
        "state",
        "the trial state has no amplitude on any S^z = 0 configuration, so it cannot be sampled",
    ))
}

impl WaveFunction for RvbWavefunction {
    type Config = SpinConfig;

    fn log_psi(&self, config: &Self::Config) -> f64 {
        log_abs(self.amplitude_over(config.spins(), Overrides::NONE))
    }

    fn sign(&self, config: &Self::Config) -> f64 {
        let amplitude = self.amplitude_over(config.spins(), Overrides::NONE);
        if amplitude == 0.0 {
            0.0
        } else {
            amplitude.signum()
        }
    }

    /// The amplitudes are not differentiable in the spins, so this ansatz
    /// carries no drift: there is nothing to accumulate.
    fn log_grad(&self, _config: &Self::Config, _out: &mut GradBuffer) {}

    /// The pair-flip dynamics is discrete, so the continuum Laplacian is
    /// identically zero.
    fn log_laplacian(&self, _config: &Self::Config) -> f64 {
        0.0
    }

    fn n_params(&self) -> usize {
        self.n_params
    }

    /// Accumulate `∂_θ ln|ψ|` (see [`RvbWavefunction::dlog_dtheta`]).
    fn log_grad_params(&self, config: &Self::Config, out: &mut ParamGradBuffer) {
        if self.n_params == 0 {
            return;
        }
        let (_, dlog) = self.amplitude_and_dlog_over(config.spins(), Overrides::NONE);
        if let Some(slot) = out.as_mut_slice().first_mut() {
            *slot += dlog;
        }
    }

    /// Shift `θ` by `delta[0]`, clamping to `±THETA_LIMIT`.
    fn update_params(&mut self, delta: &[f64]) {
        if self.n_params == 0 {
            return;
        }
        let Some(step) = delta.first().copied() else {
            return;
        };
        if !step.is_finite() {
            return;
        }
        self.theta = (self.theta + step).clamp(-THETA_LIMIT, THETA_LIMIT);
    }

    /// `ln|ψ(s with site `particle` moved to `new_pos[0]`)/ψ(s)|`.
    ///
    /// The spin stays within `{±1}`; a move onto an equal spin is a no-op
    /// (`0`), an invalid spin value leaves the support
    /// (`−∞`), and an amplitude node is handled with the usual conventions
    /// (`−∞` when either side vanishes, `+∞` when leaving a node).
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
        let before = self.amplitude_over(config.spins(), Overrides::NONE);
        let after = self.amplitude_over(config.spins(), Overrides::single(particle, proposed));
        let log_ratio = match (before == 0.0, after == 0.0) {
            (false, false) => (after.abs() / before.abs()).ln(),
            (true, false) => f64::INFINITY,
            _ => f64::NEG_INFINITY,
        };
        DeltaLog { log_ratio }
    }

    fn commit_move(&mut self, config: &mut Self::Config, particle: usize, new_pos: &Point) {
        if let Some(spin) = config.spins.get_mut(particle) {
            *spin = new_pos[0];
        }
    }

    /// Nothing is cached on the ansatz side, so a rebuild is a no-op.
    fn rebuild(&mut self, _config: &Self::Config) {}
}

impl WaveFunctionParams for RvbWavefunction {
    fn param_values(&self) -> Vec<f64> {
        if self.n_params == 1 {
            vec![self.theta]
        } else {
            Vec::new()
        }
    }

    fn try_set_params(&mut self, values: &[f64]) -> Result<(), VariationalError> {
        if self.n_params == 0 {
            return if values.is_empty() {
                Ok(())
            } else {
                Err(VariationalError::invalid(
                    "params",
                    format!(
                        "this ansatz has no variational parameters, got {}",
                        values.len()
                    ),
                ))
            };
        }
        if values.len() != 1 {
            return Err(VariationalError::invalid(
                "params",
                format!("expected 1 parameter, got {}", values.len()),
            ));
        }
        validate_theta(values[0])?;
        self.theta = values[0];
        Ok(())
    }
}
