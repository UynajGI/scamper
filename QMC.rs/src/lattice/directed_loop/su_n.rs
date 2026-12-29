//! SU(N) Heisenberg antiferromagnet: continuous-time loop sampler.
//!
//! # Model and units
//!
//! The sampler works for the SU(N) Heisenberg antiferromagnet on a graph,
//!
//! ```text
//! H = J sum_<ij> P_ij ,      P_ij = sum_{a,b=0}^{N-1} |a_i b_j><b_i a_j| ,
//! ```
//!
//! where `P_ij` is the *permutation* (colour-swap) operator acting on the
//! `N`-dimensional local Hilbert space of every site, `a, b = 0..N-1` are the
//! local colour labels ("spin" states), and `J > 0` is the antiferromagnetic
//! coupling. `beta` is measured in units of `1/J` and every reported energy is
//! in units of `J`.
//!
//! Normalisation: part of the literature writes the SU(N) Heisenberg model
//! with an explicit factor `1/N`, i.e. `H = (J/N) sum_b P_b`, so that the
//! classical energy scale is `J` for every `N`. This module implements the
//! *unnormalised* form above. The two conventions differ by the overall factor
//! `1/N` on `H`: reported energies scale with it, while the pair correlator
//! `<P_ij>` (and every ratio of energies) is convention independent. The
//! validation anchors in `tests/lattice/loop_su_n.rs` compare against dense
//! exact diagonalisation of the unnormalised `H`.
//!
//! Two limits are useful cross-checks and are tested:
//!
//! * `N = 2`: `P_ij = 2 S_i.S_j + 1/2`, so this is the spin-1/2 Heisenberg
//!   antiferromagnet with `H = 2J sum S_i.S_j + const`; the sampler is then
//!   validated against [`crate::lattice::worm::WormHeisenbergSampler`].
//! * `J -> 0+` (or `beta -> 0`): all `P_ij` average to `1/N`, so
//!   `E -> J N_b / N` and `<P_ij> -> 1/N`.
//!
//! # Representation: continuous-time operator list
//!
//! A configuration is
//!
//! * an ordered list of bond operators `terms[0..n]` (each one is a bond index
//!   plus a diagonal/exchange flag), and
//! * the trace state `sigma` (one colour per site) at imaginary time `tau = 0`.
//!
//! Operators are applied in time order, `sigma -> terms[0] -> ... -> terms[n-1]`,
//! and the configuration is *closed* when the propagation returns to `sigma`.
//! The ordered time integrals of `exp(-beta H)` produce the weight
//!
//! ```text
//! |W(n)| = (beta J)^n / n!
//! ```
//!
//! in the **permutation expansion** (every operator contributes exactly `J`,
//! and every matrix element is `0` or `1` in the colour basis). The length `n`
//! of the operator list fluctuates: this is the exact continuous-time limit,
//! with no Trotter error and no truncation of the expansion order.
//!
//! The trace over `sigma` closes whenever `sigma` is constant on every cycle of
//! the *site permutation* induced by the operator list, so a bond list with
//! `c` cycles carries `N^c` closed trace states. The sampler therefore moves
//! `sigma` with a cluster (loop) move that is exactly weight neutral, and moves
//! `terms` with Metropolis insert/delete moves.
//!
//! # Two expansions
//!
//! **Permutation expansion (`N >= 3`).** Because `Tr[P_b^n] = N^2` for even
//! `n` and `N` for odd `n`, the operator list carries the sign `(-1)^n`:
//!
//! ```text
//! Z = sum_{bond lists} (-1)^n (beta J)^n / n! N^{c(list)} .
//! ```
//!
//! The sampler samples `|W|` and reweights every measurement by `(-1)^n`, and
//! reports the average sign as [`SuNLoopSampler::average_sign`]. This is exact
//! but degrades as `beta J N_b` grows (see "Signs and limitations").
//!
//! **Rotated expansion (`N = 2` only).** For two colours the model is the
//! spin-1/2 Heisenberg antiferromagnet and the sublattice rotation about `z`
//! turns the stochastic series into a strictly positive one. With
//! `S^z = (1/2) sigma^z`, `S^+ = sigma^+` and `H = J sum_b P_b`, the rotated
//! decomposition used here is
//!
//! ```text
//! P_ij = 2 S_i.S_j + 1/2 = 2 [ S^z_i S^z_j + (1/2)(S^+_i S^-_j + S^-_i S^+_j) ] + 1/2 ,
//! ```
//!
//! (the `S = 1/2` recipe of Evertz Sec. 2.8), so, after the pi rotation on one
//! sublattice,
//! `H = -2J sum_b (H_1b + H_2b) + J N_b` with
//! `H_1b = 1/4 - S^z_i S^z_j` and `H_2b = (1/2)(S^+_i S^-_j + S^-_i S^+_j)`.
//! `H_1` (diagonal) and `H_2` (exchange) act only on antiparallel bond states
//! and both are positive there, so `-H + J N_b` is a non-negative matrix and the
//! rotated expansion has no sign problem. Because `P = 2 S.S + 1/2` doubles the
//! Heisenberg vertex weight, each of the two channels carries the full bond
//! weight `J`; every configuration weight `(beta J)^n / n!` is positive. The
//! sampler uses this expansion automatically for `N = 2` and then reports
//! `average_sign() == 1`.
//!
//! # Updates
//!
//! The continuous-time expansion is the operator-list form of
//! `Z = sum_n sum_alpha (beta^n / n!) <alpha| (-H)^n |alpha>` (Alet, Wessel &
//! Troyer 2005, `docs/ref/md/monte-carlo/Alet Wessel Troyer - 2005 - Generalized
//! directed loop method for quantum monte carlo simulations (2).md`, Eq. (s1)
//! and Eq. (s3); Evertz 2003, `docs/ref/md/monte-carlo/Evertz - 2003 - The loop
//! algorithm.md`, Sec. 3.4), and the loop construction follows Evertz Sec.
//! 2.7-2.8, whose detailed-balance condition for the breakup weights is
//! Eq. (2.32), `sum_j w^{ij} = W(j)`, with the explicit choice Eq. (2.33). In
//! this module the breakup is solved in the simplest deterministic way: the
//! loop move relabels an entire cycle of the induced site permutation, which is
//! weight neutral, and additional weight is generated by Metropolis
//! insert/delete moves on the operator list. One [`SuNLoopSampler::sweep`]
//! performs `8 * <n> + 16` proposals drawn from:
//!
//! * `try_insert`: add a bond operator at a random gap and bond. With the
//!   weight `W(n) = (beta J)^n / n!` (rotated: times the `N_b` bond choices and
//!   the channel degeneracy) detailed balance between the `n`- and `(n+1)`-
//!   operator configurations gives the ratio `beta J N_b / (n + 1)`; this is
//!   the same `W(n+1)/W(n)` detailed balance as Evertz Eq. (2.32), applied to
//!   two configurations that differ by a single operator. The proposal is
//!   reverted unless the configuration closes again, which enforces the vertex
//!   condition for free: in the permutation expansion an insertion is accepted
//!   only when the two bond colours are equal, and in the rotated expansion
//!   only when they are different (antiparallel).
//! * `try_delete`: the inverse move, ratio `n / (beta J N_b)`.
//! * `try_insert_pair` / `try_delete_pair`: insert/delete two identical
//!   adjacent operators, which is what makes configurations whose operators
//!   sit on unequal (permutation) or equal (rotated) bond colours reachable;
//!   ratios `(beta J)^2 N_b / (n + 2)^2` and `n^2 / ((beta J)^2 N_b)` times
//!   the mode-dependent type degeneracy.
//! * the **loop move**: `loop_update` for `N >= 3` (shift the colour of every
//!   site of one cycle of the induced permutation by `+1 mod N`; every loop
//!   colour assignment has the same weight, so this is the `w^{ij} = W` limit
//!   of the Evertz breakup Eq. (2.33) and is always accepted), and `try_flip` /
//!   `try_toggle` / `try_toggle_set` / `try_flip_and_retoggle` for `N = 2`
//!   (flip trace colours and relabel diagonal/exchange vertices, all verified
//!   by re-propagation). These are the cluster moves; they move many
//!   worldline segments at once.
//!
//! All Metropolis ratios use the *absolute* weight `|W|`, which is what makes
//! the sign-reweighted permutation expansion correct.
//!
//! # Observables
//!
//! * [`SuNLoopSampler::energy`]: from the expansion order. Rotated `N = 2`:
//!   `E = J N_b - <n>/beta` (from `d ln Z / d beta`); permutation `N >= 3`:
//!   `E = -<n>/beta` in the sign-reweighted average.
//! * [`SuNLoopSampler::energy_from_pairs`]:
//!   `E = J sum_b [(N + 1) p_b - 1]`, where `p_b` is the probability that the
//!   two colours of bond `b` are equal at `tau = 0`. The relation follows from
//!   SU(N) invariance: for a two-site state with `A = <P>`, `A + B = 1` and
//!   `A = a N (N+1)/2`, `p = a N`, hence `<P> = (N+1) p - 1` (SU(2) checks:
//!   singlet `p = 0 -> <P> = -1`; isotropic triplet `p = 2/3 -> <P> = +1`).
//! * [`SuNLoopSampler::pair_correlator`] / [`SuNLoopSampler::bond_correlator`]:
//!   `<P_ij>` in `[-1, 1]`. The projective weight of the symmetric channel is
//!   `(1 + <P_ij>) / 2` in `[0, 1]`. The diagonal is exact:
//!   `P_ii = sum_a |a_i><a_i| = 1`, so `pair_correlator(i, i) = 1`.
//! * [`SuNLoopSampler::average_sign`], [`SuNLoopSampler::mean_order`],
//!   [`SuNLoopSampler::mean_order_absolute`],
//!   [`SuNLoopSampler::bond_correlator_absolute`]: diagnostics for the
//!   `|W|` (i.e. ferromagnetic, `J -> -J`) ensemble. They satisfy the exact
//!   identities `average_sign() = Z_AFM(beta) / Z_FM(beta)` and
//!   `mean_order_absolute() = beta J sum_b <P_b>_FM`, both of which are used
//!   as independent anchors in the tests.
//!
//! Per-configuration reduction: for every configuration the equal-colour
//! indicator of each bond is averaged over the `n + 1` time gaps *before* the
//! configuration is accumulated (same convention as
//! [`crate::lattice::worm::WormHeisenbergSampler`]); averaging over all gaps of
//! all configurations instead biases the correlator towards the `tau = 0`
//! state.
//!
//! # Signs and limitations
//!
//! * **Sign problem.** The permutation expansion is not sign free. This is not
//!   an artefact of the algorithm: in any product basis `|psi_k> x |phi_l>` the
//!   swap matrix element is `M_kn M_lm` with `M_kl = <psi_k|phi_l>` unitary, so
//!   requiring all off-diagonal elements of `-H` to be non-negative needs
//!   `M_kk M_ll <= 0` for all `k != l`, which is impossible for `N >= 3`. For
//!   `N = 2` the one non-trivial pair `(0, 1)` can satisfy it (the sublattice
//!   rotation), which is why the rotated expansion exists. Consequently the
//!   `N >= 3` sampler reweights by `(-1)^n` and its cost grows exponentially in
//!   `beta J N_b`; `average_sign()` measures the degradation directly and the
//!   module reports it honestly instead of hiding it.
//! * Frustrated graphs are *not* supported by the rotated (`N = 2`) expansion:
//!   the pi-rotation construction needs a bipartite graph. The constructor
//!   rejects `N = 2` on non-bipartite graphs with
//!   [`LatticeQmcError::InvalidModel`]. The `N >= 3` permutation expansion has
//!   no such restriction (it is sign-problematic rather than wrong on
//!   frustrated graphs).
//! * `N` is limited only by the colour type (`u8`, so `N <= 255` in practice)
//!   and by memory; the physics does not single out small `N`. Nothing is
//!   truncated in `N`.
//! * Complexity: one sweep costs `O((8 <n> + 16) <n>)` for the proposal
//!   re-propagation plus `O(<n> N_b)` for the measurement, i.e. linear in the
//!   bond count and quadratic in the typical expansion order. `N` enters only
//!   as a modulus and never as a matrix dimension: the algorithm is classical
//!   in cost, `O(N^0)`.
//! * Not implemented: external fields / chemical potentials, general spin `S`
//!   (only the fundamental `N`-dimensional representation), non-uniform or
//!   bond-dependent couplings (`J` is a single scalar; `Edge::weight` is
//!   ignored), the open (worm) sector, improved estimators, and generic
//!   off-diagonal observables. Only equal-time bond correlators of `P_ij` and
//!   the energy are measured.

use rand::{Rng, RngExt};

use crate::graph::CsrGraph;
use crate::lattice::error::LatticeQmcError;

/// One bond operator of the continuous-time configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Term {
    /// Bond index into [`CsrGraph::edges`].
    bond: u32,
    /// `true` for the exchange (swap) channel, `false` for the diagonal channel.
    ///
    /// The permutation expansion has a single channel (the swap), stored as
    /// `exchange = true`; the rotated `N = 2` expansion has both channels.
    exchange: bool,
}

/// Which positive decomposition of the Hamiltonian the sampler runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Expansion {
    /// `H = J sum_b P_b` sampled with `|W|` and reweighted by `(-1)^n`.
    Permutation,
    /// Sublattice-rotated, strictly positive spin-1/2 expansion (`N = 2` only).
    RotatedTwo,
}

/// Continuous-time loop sampler for the SU(N) Heisenberg antiferromagnet.
///
/// See the [module documentation](self) for the model, the representation, the
/// update scheme, the exact identities used by the tests and the limitations.
pub struct SuNLoopSampler {
    graph: CsrGraph,
    colors: usize,
    coupling: f64,
    beta: f64,
    expansion: Expansion,
    /// Matrix element of one vertex channel: always `J`.
    vertex_weight: f64,
    /// Number of vertex channels: `1` (permutation) or `2` (rotated).
    channel_count: f64,
    terms: Vec<Term>,
    sigma: Vec<u8>,
    scratch: Vec<u8>,
    origin: Vec<usize>,
    toggled: Vec<usize>,
    config_equal: Vec<f64>,
    samples: u64,
    weight_sum: f64,
    order_sum: f64,
    order_absolute: f64,
    pair_sum: Vec<f64>,
    pair_absolute: Vec<f64>,
    closed_moves: usize,
    insert_tried: u64,
    insert_ok: u64,
    delete_tried: u64,
    delete_ok: u64,
    pair_insert_tried: u64,
    pair_insert_ok: u64,
    pair_delete_tried: u64,
    pair_delete_ok: u64,
    toggle_tried: u64,
    toggle_ok: u64,
    toggle_set_tried: u64,
    toggle_set_ok: u64,
    flip_tried: u64,
    flip_ok: u64,
    flip_retoggle_tried: u64,
    flip_retoggle_ok: u64,
    loop_tried: u64,
    loop_ok: u64,
}

impl SuNLoopSampler {
    /// Build a sampler for `H = J sum_b P_b` with `colors = N` local states.
    ///
    /// `N = 2` selects the strictly positive rotated expansion (bipartite graphs
    /// only, because the construction uses a sublattice rotation); `N >= 3`
    /// selects the sign-reweighted permutation expansion (any graph).
    ///
    /// # Errors
    ///
    /// Returns [`LatticeQmcError::InvalidParameter`] for a non-finite or
    /// non-positive `J`/`beta`, for `N < 2`, or for a graph without bonds, and
    /// [`LatticeQmcError::InvalidModel`] for `N = 2` on a non-bipartite graph.
    pub fn new(
        graph: CsrGraph,
        colors: usize,
        coupling: f64,
        beta: f64,
    ) -> Result<Self, LatticeQmcError> {
        if colors < 2 {
            return Err(LatticeQmcError::parameter(
                "colors",
                "the SU(N) Heisenberg model needs at least two colours (N >= 2)",
            ));
        }
        if colors > u8::MAX as usize {
            return Err(LatticeQmcError::parameter(
                "colors",
                "colour labels are stored as u8, so N must not exceed 255",
            ));
        }
        if !coupling.is_finite() || coupling <= 0.0 {
            return Err(LatticeQmcError::parameter(
                "coupling",
                "the antiferromagnetic permutation weight needs a finite J > 0",
            ));
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(LatticeQmcError::parameter(
                "beta",
                "inverse temperature must be finite and positive",
            ));
        }
        if graph.edge_count() == 0 {
            return Err(LatticeQmcError::parameter(
                "graph",
                "the Heisenberg model needs at least one bond",
            ));
        }
        let sites = graph.site_count();
        let expansion = if colors == 2 {
            if bipartite_colors(&graph).is_none() {
                return Err(LatticeQmcError::InvalidModel(format!(
                    "the rotated N = 2 expansion needs a bipartite graph, but this graph has an odd cycle ({} sites, {} bonds)",
                    sites,
                    graph.edge_count()
                )));
            }
            Expansion::RotatedTwo
        } else {
            Expansion::Permutation
        };
        // Matrix element of one vertex channel. In the permutation expansion a
        // bond operator is the permutation itself (matrix element 1); in the
        // rotated N = 2 expansion `P = 2 S.S + 1/2` doubles the Heisenberg
        // vertex weight, so each of the two channels carries the full `J`.
        let vertex_weight = coupling;
        let channel_count = match expansion {
            Expansion::Permutation => 1.0,
            Expansion::RotatedTwo => 2.0,
        };
        // Start from an empty operator list: every trace state is closed then.
        // For N = 2 the alternating state keeps every bond antiparallel, which
        // makes the first insertions accessible; for N >= 3 the uniform state
        // keeps every bond equal, which does the same for the permutation mode.
        let sigma: Vec<u8> = if colors == 2 {
            (0..sites).map(|site| (site % 2) as u8).collect()
        } else {
            vec![0; sites]
        };
        let expected_order = match expansion {
            Expansion::Permutation => 1.0 + beta * coupling * graph.edge_count() as f64,
            Expansion::RotatedTwo => 1.0 + 2.0 * beta * coupling * graph.edge_count() as f64,
        };
        let closed_moves = (8.0 * expected_order).ceil().max(16.0) as usize;
        let bonds = graph.edge_count();
        Ok(Self {
            graph,
            colors,
            coupling,
            beta,
            expansion,
            vertex_weight,
            channel_count,
            terms: Vec::new(),
            sigma,
            scratch: vec![0; sites],
            origin: (0..sites).collect(),
            toggled: Vec::new(),
            config_equal: vec![0.0; bonds],
            samples: 0,
            weight_sum: 0.0,
            order_sum: 0.0,
            order_absolute: 0.0,
            pair_sum: vec![0.0; bonds],
            pair_absolute: vec![0.0; bonds],
            closed_moves,
            insert_tried: 0,
            insert_ok: 0,
            delete_tried: 0,
            delete_ok: 0,
            pair_insert_tried: 0,
            pair_insert_ok: 0,
            pair_delete_tried: 0,
            pair_delete_ok: 0,
            toggle_tried: 0,
            toggle_ok: 0,
            toggle_set_tried: 0,
            toggle_set_ok: 0,
            flip_tried: 0,
            flip_ok: 0,
            flip_retoggle_tried: 0,
            flip_retoggle_ok: 0,
            loop_tried: 0,
            loop_ok: 0,
        })
    }

    // ----------------------------------------------------------------------
    // Basic accessors
    // ----------------------------------------------------------------------

    /// Number of local colours `N`.
    pub const fn colors(&self) -> usize {
        self.colors
    }

    /// Inverse temperature in units of `1/J`.
    pub const fn beta(&self) -> f64 {
        self.beta
    }

    /// Coupling `J > 0` in units of energy.
    pub const fn coupling(&self) -> f64 {
        self.coupling
    }

    /// The lattice graph.
    pub const fn graph(&self) -> &CsrGraph {
        &self.graph
    }

    /// Number of sites.
    pub fn sites(&self) -> usize {
        self.graph.site_count()
    }

    /// Number of bonds.
    pub fn bonds(&self) -> usize {
        self.graph.edge_count()
    }

    /// Current number `n` of bond operators (the expansion order).
    pub fn order(&self) -> usize {
        self.terms.len()
    }

    /// Current trace state at `tau = 0` (one colour per site).
    pub fn trace_state(&self) -> &[u8] {
        &self.sigma
    }

    /// `true` when the operator list closes on the stored trace state.
    ///
    /// This re-propagates the whole configuration, so it is a debugging aid
    /// (the sampler keeps the invariant internally).
    pub fn is_consistent(&self) -> bool {
        let mut state = self.sigma.clone();
        for term in &self.terms {
            let edge = self.graph.edge(term.bond as usize);
            if self.expansion == Expansion::RotatedTwo && state[edge.source] == state[edge.target] {
                return false;
            }
            if term.exchange {
                state.swap(edge.source, edge.target);
            }
        }
        state == self.sigma
    }

    /// Number of measured configurations.
    pub const fn samples(&self) -> u64 {
        self.samples
    }

    /// Average sign `sum_C W_C / sum_C |W_C|` over the sampled configurations.
    ///
    /// In the rotated `N = 2` expansion every weight is positive and this is
    /// exactly `1`. In the permutation expansion (`N >= 3`) it equals the exact
    /// ratio `Z_AFM(beta) / Z_FM(beta)` of the antiferromagnetic and
    /// ferromagnetic partition functions, so it is both a diagnostic of the
    /// sign problem and an independent validation anchor.
    pub fn average_sign(&self) -> f64 {
        if self.samples == 0 {
            return f64::NAN;
        }
        self.weight_sum / self.samples as f64
    }

    /// Sign-reweighted mean expansion order `<n>`.
    pub fn mean_order(&self) -> f64 {
        if self.weight_sum == 0.0 {
            return f64::NAN;
        }
        self.order_sum / self.weight_sum
    }

    /// Mean expansion order in the `|W|` ensemble (the `J -> -J` model).
    ///
    /// Satisfies `mean_order_absolute() = beta J sum_b <P_b>_FM` exactly, which
    /// the tests use as an anchor that does not involve the sign.
    pub fn mean_order_absolute(&self) -> f64 {
        if self.samples == 0 {
            return f64::NAN;
        }
        self.order_absolute / self.samples as f64
    }

    /// Energy `E = <H>` in units of `J`.
    ///
    /// Rotated `N = 2` expansion: `E = J N_b - <n>/beta`; permutation
    /// expansion: `E = -<n>/beta` (sign reweighted). Both follow from
    /// `-d ln Z / d beta` and the weight `|W| = (beta J)^n / n!`.
    pub fn energy(&self) -> f64 {
        match self.expansion {
            Expansion::Permutation => -self.mean_order() / self.beta,
            Expansion::RotatedTwo => {
                self.coupling * self.graph.edge_count() as f64 - self.mean_order() / self.beta
            }
        }
    }

    /// Energy from the equal-colour estimator, `E = J sum_b [(N + 1) p_b - 1]`.
    ///
    /// Independent of [`Self::energy`]: it uses only the trace-state colours, not
    /// the expansion order, so agreement between the two is the sum rule.
    pub fn energy_from_pairs(&self) -> f64 {
        let mut total = 0.0;
        for bond in 0..self.graph.edge_count() {
            total += (self.colors as f64 + 1.0) * self.bond_equal_probability(bond) - 1.0;
        }
        self.coupling * total
    }

    /// `<P_ij>` for bond index `bond`.
    ///
    /// # Panics
    ///
    /// Panics when `bond` is not a valid bond index.
    pub fn bond_correlator(&self, bond: usize) -> f64 {
        assert!(
            bond < self.graph.edge_count(),
            "bond index {bond} out of range ({} bonds)",
            self.graph.edge_count()
        );
        (self.colors as f64 + 1.0) * self.bond_equal_probability(bond) - 1.0
    }

    /// `<P_ij>` of bond `bond` in the `|W|` (ferromagnetic) ensemble.
    pub fn bond_correlator_absolute(&self, bond: usize) -> f64 {
        assert!(
            bond < self.graph.edge_count(),
            "bond index {bond} out of range ({} bonds)",
            self.graph.edge_count()
        );
        if self.samples == 0 {
            return f64::NAN;
        }
        let equal = self.pair_absolute[bond] / self.samples as f64;
        (self.colors as f64 + 1.0) * equal - 1.0
    }

    /// `<P_ij>` for a pair of sites.
    ///
    /// The diagonal is exact: `P_ii = sum_a |a_i><a_i| = 1`, so this returns
    /// `1.0` for `site_a == site_b`. For a pair that is not a bond the
    /// correlator is not defined by the sampler and `NaN` is returned.
    pub fn pair_correlator(&self, site_a: usize, site_b: usize) -> f64 {
        if site_a == site_b {
            return 1.0;
        }
        match self.bond_index(site_a, site_b) {
            Some(bond) => self.bond_correlator(bond),
            None => f64::NAN,
        }
    }

    /// `<P_ij>` of a pair in the `|W|` (ferromagnetic) ensemble.
    pub fn pair_correlator_absolute(&self, site_a: usize, site_b: usize) -> f64 {
        if site_a == site_b {
            return 1.0;
        }
        match self.bond_index(site_a, site_b) {
            Some(bond) => self.bond_correlator_absolute(bond),
            None => f64::NAN,
        }
    }

    /// `<P_ij>` of every bond, in bond order.
    pub fn bond_correlators(&self) -> Vec<f64> {
        (0..self.graph.edge_count())
            .map(|bond| self.bond_correlator(bond))
            .collect()
    }

    /// Reset the measurement accumulators (the configuration is kept).
    pub fn reset_measurements(&mut self) {
        self.samples = 0;
        self.weight_sum = 0.0;
        self.order_sum = 0.0;
        self.order_absolute = 0.0;
        self.pair_sum.fill(0.0);
        self.pair_absolute.fill(0.0);
    }

    fn bond_index(&self, site_a: usize, site_b: usize) -> Option<usize> {
        self.graph.edges().iter().position(|edge| {
            (edge.source == site_a && edge.target == site_b)
                || (edge.source == site_b && edge.target == site_a)
        })
    }

    fn bond_equal_probability(&self, bond: usize) -> f64 {
        if self.weight_sum == 0.0 {
            return f64::NAN;
        }
        self.pair_sum[bond] / self.weight_sum
    }

    // ----------------------------------------------------------------------
    // Measurement
    // ----------------------------------------------------------------------

    /// Accumulate one configuration into all observables.
    fn measure(&mut self) {
        let order = self.terms.len();
        let sign = if self.expansion == Expansion::Permutation && order % 2 == 1 {
            -1.0
        } else {
            1.0
        };
        self.samples += 1;
        self.weight_sum += sign;
        self.order_sum += sign * order as f64;
        self.order_absolute += order as f64;

        let mut state = std::mem::take(&mut self.scratch);
        state.clear();
        state.extend_from_slice(&self.sigma);
        self.config_equal.fill(0.0);
        accumulate_equal(&self.graph, &state, &mut self.config_equal);
        let mut gaps = 1.0;
        for term in &self.terms {
            if term.exchange {
                let edge = self.graph.edge(term.bond as usize);
                state.swap(edge.source, edge.target);
            }
            accumulate_equal(&self.graph, &state, &mut self.config_equal);
            gaps += 1.0;
        }
        self.scratch = state;
        let signed_weight = sign / gaps;
        for (sum, count) in self.pair_sum.iter_mut().zip(&self.config_equal) {
            *sum += signed_weight * count;
        }
        for (sum, count) in self.pair_absolute.iter_mut().zip(&self.config_equal) {
            *sum += count / gaps;
        }
    }

    // ----------------------------------------------------------------------
    // Proposals
    // ----------------------------------------------------------------------

    /// Re-propagate the configuration through the scratch buffer and test the
    /// closure (plus the rotated-mode vertex condition) without allocating.
    fn closed_consistent(&mut self) -> bool {
        self.scratch.copy_from_slice(&self.sigma);
        for term in &self.terms {
            let edge = self.graph.edge(term.bond as usize);
            if self.expansion == Expansion::RotatedTwo
                && self.scratch[edge.source] == self.scratch[edge.target]
            {
                return false;
            }
            if term.exchange {
                self.scratch.swap(edge.source, edge.target);
            }
        }
        self.scratch == self.sigma
    }

    /// Draw the vertex channel of a new operator: the permutation expansion has
    /// a single channel, the rotated expansion has a diagonal and an exchange
    /// one, both with matrix element `J` (`P = 2 S.S + 1/2` doubles the
    /// Heisenberg vertex weight).
    fn random_channel(&self, rng: &mut impl Rng) -> bool {
        match self.expansion {
            Expansion::Permutation => true,
            Expansion::RotatedTwo => rng.random::<bool>(),
        }
    }

    /// Metropolis insertion of one bond operator (Evertz 2003, Sec. 2.8;
    /// Alet et al. 2005, Sec. III.C insertion/removal).
    fn try_insert(&mut self, rng: &mut impl Rng) {
        self.insert_tried += 1;
        let order = self.terms.len();
        let bonds = self.graph.edge_count();
        let gap = rng.random_range(0..=order);
        let bond = rng.random_range(0..bonds);
        let ratio =
            self.beta * self.vertex_weight * self.channel_count * bonds as f64 / (order + 1) as f64;
        if rng.random::<f64>() >= ratio.min(1.0) {
            return;
        }
        let exchange = self.random_channel(rng);
        self.terms.insert(
            gap,
            Term {
                bond: bond as u32,
                exchange,
            },
        );
        if !self.closed_consistent() {
            self.terms.remove(gap);
            return;
        }
        self.insert_ok += 1;
    }

    /// Metropolis deletion of one bond operator: the inverse of [`Self::try_insert`].
    fn try_delete(&mut self, rng: &mut impl Rng) {
        self.delete_tried += 1;
        let order = self.terms.len();
        if order == 0 {
            return;
        }
        let index = rng.random_range(0..order);
        let ratio = order as f64
            / (self.beta
                * self.vertex_weight
                * self.channel_count
                * self.graph.edge_count() as f64);
        if rng.random::<f64>() >= ratio.min(1.0) {
            return;
        }
        let term = self.terms.remove(index);
        if !self.closed_consistent() {
            self.terms.insert(index, term);
            return;
        }
        self.delete_ok += 1;
    }

    /// Insert two identical adjacent operators.
    ///
    /// A single insertion is only legal on a bond whose two colours are equal
    /// (permutation expansion) or different (rotated expansion); the pair move
    /// reaches the complementary configurations, where an odd number of swaps
    /// with unequal bond colours still closes.
    fn try_insert_pair(&mut self, rng: &mut impl Rng) {
        self.pair_insert_tried += 1;
        let order = self.terms.len();
        let bonds = self.graph.edge_count();
        let gap = rng.random_range(0..=order);
        let bond = rng.random_range(0..bonds);
        let scale = self.beta * self.vertex_weight;
        let ratio = scale * scale * bonds as f64 * self.channel_count
            / ((order + 1) as f64 * (order + 2) as f64);
        if rng.random::<f64>() >= ratio.min(1.0) {
            return;
        }
        let exchange = self.random_channel(rng);
        let term = Term {
            bond: bond as u32,
            exchange,
        };
        self.terms.insert(gap, term);
        self.terms.insert(gap, term);
        if !self.closed_consistent() {
            self.terms.drain(gap..gap + 2);
            return;
        }
        self.pair_insert_ok += 1;
    }

    /// Delete two identical adjacent operators: the inverse of
    /// [`Self::try_insert_pair`].
    fn try_delete_pair(&mut self, rng: &mut impl Rng) {
        self.pair_delete_tried += 1;
        let order = self.terms.len();
        if order < 2 {
            return;
        }
        let index = rng.random_range(0..order - 1);
        if self.terms[index] != self.terms[index + 1] {
            return;
        }
        let scale = self.beta * self.vertex_weight;
        let ratio = (order * (order - 1)) as f64
            / (scale * scale * self.graph.edge_count() as f64 * self.channel_count);
        if rng.random::<f64>() >= ratio.min(1.0) {
            return;
        }
        let first = self.terms.remove(index);
        self.terms.remove(index);
        if !self.closed_consistent() {
            self.terms.insert(index, first);
            self.terms.insert(index, first);
            return;
        }
        self.pair_delete_ok += 1;
    }

    /// Relabel one vertex (diagonal <-> exchange). Rotated expansion only.
    fn try_toggle(&mut self, rng: &mut impl Rng) {
        self.toggle_tried += 1;
        let order = self.terms.len();
        if order == 0 {
            return;
        }
        let index = rng.random_range(0..order);
        self.terms[index].exchange = !self.terms[index].exchange;
        if !self.closed_consistent() {
            self.terms[index].exchange = !self.terms[index].exchange;
            return;
        }
        self.toggle_ok += 1;
    }

    /// Relabel a random subset of the vertices at once. Symmetric proposal, so
    /// the acceptance test is pure consistency. Rotated expansion only.
    fn try_toggle_set(&mut self, rng: &mut impl Rng) {
        self.toggle_set_tried += 1;
        if !self.toggle_subset(rng) {
            return;
        }
        if !self.closed_consistent() {
            self.revert_subset();
            return;
        }
        self.toggle_set_ok += 1;
    }

    /// Flip one trace colour. Rotated expansion only (`N = 2`).
    fn try_flip(&mut self, rng: &mut impl Rng) {
        self.flip_tried += 1;
        let site = rng.random_range(0..self.sigma.len());
        self.sigma[site] ^= 1;
        if !self.closed_consistent() {
            self.sigma[site] ^= 1;
            return;
        }
        self.flip_ok += 1;
    }

    /// Flip one trace colour and relabel a random vertex subset. Rotated
    /// expansion only; the combined move is the one that keeps long worldlines
    /// consistent after the flip (same construction as the closed-sector flip
    /// of [`crate::lattice::worm::WormHeisenbergSampler`]).
    fn try_flip_and_retoggle(&mut self, rng: &mut impl Rng) {
        self.flip_retoggle_tried += 1;
        let site = rng.random_range(0..self.sigma.len());
        self.sigma[site] ^= 1;
        if !self.toggle_subset(rng) {
            self.sigma[site] ^= 1;
            return;
        }
        if !self.closed_consistent() {
            self.revert_subset();
            self.sigma[site] ^= 1;
            return;
        }
        self.flip_retoggle_ok += 1;
    }

    /// Toggle a random subset of the vertex channels; remembers the indices in
    /// `toggled` so that [`Self::revert_subset`] can undo the move.
    fn toggle_subset(&mut self, rng: &mut impl Rng) -> bool {
        self.toggled.clear();
        for index in 0..self.terms.len() {
            if rng.random::<bool>() {
                self.terms[index].exchange = !self.terms[index].exchange;
                self.toggled.push(index);
            }
        }
        !self.toggled.is_empty()
    }

    /// Undo the last [`Self::toggle_subset`].
    fn revert_subset(&mut self) {
        for index in &self.toggled {
            self.terms[*index].exchange = !self.terms[*index].exchange;
        }
        self.toggled.clear();
    }

    /// Cluster (loop) move of the permutation expansion: shift the colours of
    /// every site of one cycle of the induced site permutation by a random
    /// non-zero amount modulo `N`.
    ///
    /// The shift is exactly weight neutral: the weight `|W|` does not depend on
    /// the trace colours, and a uniform shift on a cycle of the permutation
    /// maps closed configurations to closed configurations. It is the
    /// cluster move that makes this a loop algorithm (Evertz 2003, Sec. 2.8).
    fn loop_update(&mut self, rng: &mut impl Rng) {
        self.loop_tried += 1;
        let sites = self.sigma.len();
        for (slot, value) in self.origin.iter_mut().enumerate() {
            *value = slot;
        }
        for term in &self.terms {
            let edge = self.graph.edge(term.bond as usize);
            self.origin.swap(edge.source, edge.target);
        }
        let delta = rng.random_range(1..self.colors) as u8;
        let start = rng.random_range(0..sites);
        let mut site = start;
        let mut steps = 0;
        loop {
            self.sigma[site] = (self.sigma[site] + delta) % self.colors as u8;
            site = self.origin[site];
            steps += 1;
            if site == start || steps > sites {
                break;
            }
        }
        if !self.closed_consistent() {
            let mut site = start;
            let mut steps = 0;
            loop {
                self.sigma[site] =
                    (self.sigma[site] + self.colors as u8 - delta) % self.colors as u8;
                site = self.origin[site];
                steps += 1;
                if site == start || steps > sites {
                    break;
                }
            }
            return;
        }
        self.loop_ok += 1;
    }

    // ----------------------------------------------------------------------
    // Sweep
    // ----------------------------------------------------------------------

    /// One sweep: `8 <n> + 16` proposals from the mode's move set, then one
    /// measurement of every observable.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        let moves = self.closed_moves;
        for _ in 0..moves {
            match self.expansion {
                Expansion::Permutation => match rng.random_range(0..5_u8) {
                    0 => self.try_insert(rng),
                    1 => self.try_delete(rng),
                    2 => self.try_insert_pair(rng),
                    3 => self.try_delete_pair(rng),
                    _ => self.loop_update(rng),
                },
                Expansion::RotatedTwo => match rng.random_range(0..8_u8) {
                    0 => self.try_insert(rng),
                    1 => self.try_delete(rng),
                    2 => self.try_toggle(rng),
                    3 => self.try_flip(rng),
                    4 => self.try_toggle_set(rng),
                    5 => self.try_flip_and_retoggle(rng),
                    6 => self.try_insert_pair(rng),
                    _ => self.try_delete_pair(rng),
                },
            }
        }
        self.measure();
    }

    // ----------------------------------------------------------------------
    // Acceptance diagnostics
    // ----------------------------------------------------------------------

    /// Acceptance fraction of single insertions.
    pub fn insertion_acceptance(&self) -> f64 {
        rate(self.insert_ok, self.insert_tried)
    }

    /// Acceptance fraction of single deletions.
    pub fn deletion_acceptance(&self) -> f64 {
        rate(self.delete_ok, self.delete_tried)
    }

    /// Acceptance fraction of pair insertions.
    pub fn pair_insertion_acceptance(&self) -> f64 {
        rate(self.pair_insert_ok, self.pair_insert_tried)
    }

    /// Acceptance fraction of pair deletions.
    pub fn pair_deletion_acceptance(&self) -> f64 {
        rate(self.pair_delete_ok, self.pair_delete_tried)
    }

    /// Acceptance fraction of vertex relabellings.
    pub fn toggle_acceptance(&self) -> f64 {
        rate(self.toggle_ok, self.toggle_tried)
    }

    /// Acceptance fraction of subset relabellings.
    pub fn toggle_set_acceptance(&self) -> f64 {
        rate(self.toggle_set_ok, self.toggle_set_tried)
    }

    /// Acceptance fraction of trace-colour flips.
    pub fn flip_acceptance(&self) -> f64 {
        rate(self.flip_ok, self.flip_tried)
    }

    /// Acceptance fraction of flip-and-retoggle moves.
    pub fn flip_and_retoggle_acceptance(&self) -> f64 {
        rate(self.flip_retoggle_ok, self.flip_retoggle_tried)
    }

    /// Acceptance fraction of the cluster (loop) move.
    pub fn loop_acceptance(&self) -> f64 {
        rate(self.loop_ok, self.loop_tried)
    }
}

/// Accumulate the equal-colour indicator of every bond of one time slice.
fn accumulate_equal(graph: &CsrGraph, state: &[u8], counts: &mut [f64]) {
    for (index, edge) in graph.edges().iter().enumerate() {
        if state[edge.source] == state[edge.target] {
            counts[index] += 1.0;
        }
    }
}

/// Ratio of accepted to tried proposals (`NaN` without proposals).
fn rate(accepted: u64, tried: u64) -> f64 {
    if tried == 0 {
        return f64::NAN;
    }
    accepted as f64 / tried as f64
}

/// Two-colour the graph with a BFS, or return `None` when it has an odd cycle.
///
/// The rotated `N = 2` expansion needs a bipartite graph: the sublattice
/// rotation that makes the exchange weight positive is defined by a two-colour
/// assignment of the sites.
fn bipartite_colors(graph: &CsrGraph) -> Option<Vec<bool>> {
    let sites = graph.site_count();
    let edges = graph.edges();
    let mut color: Vec<Option<bool>> = vec![None; sites];
    let mut start = 0;
    while start < sites {
        if color[start].is_some() {
            start += 1;
            continue;
        }
        color[start] = Some(false);
        let mut queue = std::collections::VecDeque::from([start]);
        while let Some(site) = queue.pop_front() {
            let current = color[site]?;
            for edge in edges {
                let other = if edge.source == site {
                    edge.target
                } else if edge.target == site {
                    edge.source
                } else {
                    continue;
                };
                match color[other] {
                    None => {
                        color[other] = Some(!current);
                        queue.push_back(other);
                    }
                    Some(value) if value == current => return None,
                    Some(_) => {}
                }
            }
        }
        start += 1;
    }
    Some(
        color
            .into_iter()
            .map(|value| value.unwrap_or(false))
            .collect(),
    )
}
