//! Worm sampler for the spin-1/2 Heisenberg model with per-bond couplings.
//!
//! # Model and weight
//!
//! `H = sum_b J_b S_i . S_j` on the bonds of an arbitrary [`CsrGraph`], with
//! one coupling `J_b >= 0` per bond (aligned with [`CsrGraph::edges`]). A
//! uniform model is the special case `J_b = J`, and next-nearest-neighbour,
//! diagonal and power-law-decaying bonds `J_ij = 1/|i-j|^alpha` are all the
//! same model on a different bond table; the graph's `weight` field is
//! **not** used, the couplings are the only source of the bond strength.
//!
//! In the `S^z` basis,
//!
//! ```text
//! H_b = J_b S_i^z S_j^z + (J_b/2) (S_i^+ S_j^- + S_i^- S_j^+) .
//! ```
//!
//! A gauge colouring `c_i in {0,1}` (see [`WormHeisenbergSampler::color`])
//! rotates the spins of one colour by pi about `z`. On a bond whose endpoints
//! carry different colours the exchange term flips sign, so for those bonds
//! `H_sim = -H + sum_b J_b/4` has the non-negative matrix elements
//!
//! * diagonal `J_b (1/4 - S_i^z S_j^z)` -> `+J_b/2` when the two spins are
//!   antiparallel, `0` when they are parallel, no state change;
//! * exchange `(J_b/2)(S_i^+ S_j^- + S_i^- S_j^+)` -> `+J_b/2`, antiparallel,
//!   swaps the two spins.
//!
//! A bond whose endpoints share a colour (necessarily present when the graph is
//! not bipartite, i.e. when the model is frustrated) cannot be rotated away:
//! its exchange matrix element keeps the opposite sign to its diagonal one, so
//! the expansion stops being a sum of positive terms. Such a bond table is
//! **rejected at construction** with a `topology` parameter error instead of
//! being sampled with a silently wrong measure (see *Known limitations*).
//! [`WormHeisenbergSampler::average_sign`] is therefore identically `1`, and
//! the sampler is sign-free, as the uniform constructor was before per-bond
//! couplings existed.
//!
//! A configuration is an **operator list** `terms[0..n]` (a bond index plus a
//! diagonal/exchange flag) together with the trace state `sigma` at imaginary
//! time `tau = 0`. Operators are applied in order, `sigma -> terms[0] -> ...
//! -> terms[n-1]`, and the configuration is *closed* when the propagation
//! returns to `sigma` and every bond is antiparallel where its operator acts.
//! With `n_b` operators on bond `b` the weight is
//!
//! ```text
//! W(sigma, terms) = (beta^n / n!) * prod_b (J_b/2)^(n_b) ,
//! ```
//!
//! because the ordered time integrals of `exp(-beta H)` give `beta^n / n!` and
//! each bond operator on bond `b` contributes `J_b/2`. The operator list has a
//! fluctuating length (no fixed number of slots), so this representation is the
//! exact continuous-time limit: there is no Trotter error and no truncation.
//! The weight does not depend on the diagonal/exchange labels (both carry the
//! same `J_b/2`), which is what makes the type moves weight-neutral.
//!
//! # The worm: fixed tail, moving head, open sector
//!
//! The worm inserts a *pair of ladder operators* at `tau = 0`:
//!
//! * the **tail** is the fixed source `S_j^+` acting on the trace state at
//!   site `j`, at `tau = 0`;
//! * the **head** is the sink `S_i^-` acting at site `i`, at the worm time
//!   `tau_h` (the position `hg` in the operator list, `hg = 0..n`).
//!
//! Written out, the open configuration propagates
//!
//! ```text
//! sigma --S_j^+--> ops[0..hg] --S_i^--> ops[hg..n] --> must return to sigma
//! ```
//!
//! Both `S^+` and `S^-` have unit matrix element in the spin-1/2 basis
//! (`S^+|down> = |up>`, `S^-|up> = |down>`), so each open configuration has the
//! *same* weight `|W(n)|` as the closed one: the pair costs a factor one. The
//! open sector is therefore the set of closed operator strings dressed with one
//! valid ladder pair, and
//!
//! ```text
//! Z_open(j, i; hg) / Z_closed = Tr[ S_i^-(tau_h) S_j^+(0) exp(-beta H) ] / Z
//!                             = < S_i^-(tau_h) S_j^+(0) > .
//! ```
//!
//! This is the standard worm identity (Prokof'ev & Svistunov 2001,
//! `docs/ref/md/monte-carlo/Prokof'ev Svistunov - 2001 - Worm algorithms for
//! classical statistical models.md`; Alet, Wessel & Troyer 2005, Sec. III C 2
//! and III C 4, `docs/ref/md/monte-carlo/Alet Wessel Troyer - 2005 - ...
//! .md`, where the worm ends are physical operators with matrix-element
//! weights, here both equal to one).
//!
//! # The estimator and the origin of the factor 3
//!
//! The correlators reported by [`WormHeisenbergSampler::correlation`] come from
//! the **closed sector only**, through the diagonal estimator
//!
//! ```text
//! < S_i^z S_j^z > = (1/4) < sigma_i sigma_j > ,
//! < S_i . S_j >   = 3 < S_i^z S_j^z > = (3/4) < sigma_i sigma_j > .
//! ```
//!
//! `sigma` is the trace state of the worldlines at `tau = 0`, and
//! `S_i . S_j = 3 S_i^z S_j^z` holds *exactly* in the thermal state because the
//! model is SU(2) invariant (`H` is a sum of isotropic exchange terms), so the
//! density matrix is isotropic: the factor `3` is the singlet/triplet ratio of
//! an isotropic state, not a fit parameter and not a symmetry-breaking
//! artefact. On site the same identity gives `<S_i . S_i> = S(S+1) = 3/4` for
//! `S = 1/2`, which the estimator reproduces by construction.
//!
//! [`WormHeisenbergSampler::correlation_z`] is the equal-time estimator
//! `(1/4) <sigma_i sigma_j>`, reduced **once per configuration**: the `n + 1`
//! operator gaps of a configuration are averaged first, and only that
//! per-configuration mean enters the running average over configurations.
//! The order matters. Averaging over gaps instead weights every configuration by
//! its operator count `n + 1`, and since the long strings are always fully
//! Neel-ordered while only `n = 0` configurations can carry parallel spins, that
//! weights the correlator towards Neel order: on the two-site dimer it moves
//! `-0.4612 -> -0.6347` (`beta = 2`), a 37% error, while the `<n>`-based energy
//! stays correct because the `n` histogram itself is exact. Note also that
//! `sum_gaps length_gap = beta`, so a per-gap average is not the `tau` average
//! either; the per-configuration reduction is the correct one because the
//! `n + 1` gaps of one configuration sample the `n + 1` equal-weight
//! time-slices of that configuration. [`WormHeisenbergSampler::correlation`]
//! returns `3` times it.
//!
//! # The worm's open sector (and why it is not the estimator here)
//!
//! In principle the open/closed ratio at `tau = 0` is the worm Green's function
//! `G(j, i) = <S_i^- S_j^+> = 2 <S_i^z S_j^z>`, and
//! [`WormHeisenbergSampler::green_open`] does measure exactly that insertion
//! ratio (see Alet, Wessel & Troyer 2005, Sec. III C 2-III C 4, and
//! Prokof'ev & Svistunov 2001). The identity requires the open-sector sum to
//! run over *all* strings that close with the ladder pair inserted, and those
//! strings are **not** a subset of the strings that close on their own:
//! inserting `S_j^+ S_i^-` changes the states propagating through the string, so
//! a string consistent with the pair need not be a valid closed configuration
//! and vice versa. Measured on the two-site dimer the probe gives
//! `G_open(0, 1) = 0` although `<S_1^- S_0^+> = 1/2`, i.e. its support is only
//! part of the open sector. [`WormHeisenbergSampler::green_open`] and
//! [`WormHeisenbergSampler::head_visits`] are therefore exposed as open-sector
//! diagnostics (a well defined ratio of the sampled ensembles), **not** as the
//! correlator used in the validation.
//!
//! # Moves (closed sector)
//!
//! All Metropolis ratios are written for the weight `W` above. There is no
//! sign to track: [`WormHeisenbergSampler::with_couplings`] refuses a bond table
//! whose positive-weight expansion does not exist (a frustrated bond), so every
//! accepted model samples `W` itself.
//!
//! * **insert** an operator at a uniformly chosen gap `0..=n`, bond uniform
//!   over the `N_b` bonds and type uniform: `q_f = 1/((n+1) N_b 2)`, reverse is
//!   a deletion with `q_r = 1/(n+1)`, so the ratio is
//!   `(beta J_b/2) (n+1) N_b 2 / (n+1) = beta J_b N_b / (n+1)`, with `J_b` the
//!   coupling of the **drawn** bond (a zero-coupling bond is simply never
//!   inserted);
//! * **delete** a uniformly chosen operator: `q_f = 1/n`,
//!   `q_r = 1/(n N_b 2)`, ratio `n / (beta J_b N_b)` with `J_b` the coupling of
//!   that operator's bond;
//! * **loop-segment type flip** (replaces the single-operator toggle): build the
//!   link decomposition of the `n` operator gaps — gap `n` is gap `0`, the trace
//!   closure — as a union-find over segments of unchanged sites. Each operator
//!   merges its two endpoints inside its input gap and inside its output gap and
//!   forwards every other site unchanged. The components are the loops of the
//!   deterministic-loop sampler, and a single loop is negated (Swendsen-Wang:
//!   every loop independently with probability `1/2`, so any subset is drawn).
//!   An operator flips its type exactly when its input and output endpoints sit
//!   in loops flipped in different directions. Negating a whole loop negates
//!   *both* endpoints of every bond inside a gap, so every bond stays
//!   antiparallel where its operator acts and the string closes by construction;
//!   the move is weight-neutral (the loop partition depends on the bond indices
//!   only, never on the type labels, and `W` does not depend on them either), so
//!   the proposal is symmetric and `alpha = 1`. A single operator cannot be
//!   toggled on its own: on any bond table with more than one bond the state
//!   change has no partner to absorb it, which is why the previous
//!   single-operator toggle accepted nothing on a torus. The same structure makes
//!   the move ergodic in the type sector: single-loop flips generate every type
//!   assignment that closes on a fixed bond list, so the split of `Z` into bond
//!   lists is sampled without the label-sector bias the old toggle left behind;
//! * **trace-spin flip** on a uniformly chosen site: weight-neutral (the
//!   operator count is unchanged and both types carry the same `J_b/2`), and
//!   accepted whenever the resulting string still closes with every bond matrix
//!   element allowed;
//! * **subset toggle**: flip the diagonal/exchange flag of every operator with
//!   probability `1/2` and accept iff the string still closes. The proposal
//!   density is `2^-n` in both directions, so the move is symmetric and
//!   weight-neutral;
//! * **flip and re-toggle**: flip one trace spin `sigma_i` *and* apply a
//!   subset toggle, accepted iff the result closes. This move changes `sigma`
//!   and the operator types together, complementing the loop flip;
//! * **exchange-pair insert / delete**: two adjacent exchange operators on the
//!   same bond, inserted at a uniformly chosen gap with a uniform bond
//!   (`q_f = 1/((n+1) N_b)`, reverse `q_r = 1/(n+2)`),
//!   `(W(n+2)/W(n)) (q_r/q_f) = (beta J_b)^2 N_b / (4 (n+2)^2)`; deletion is the
//!   reverse with `4 n^2 / ((beta J_b)^2 N_b)`. One isolated exchange can never
//!   close a string (`S^+S^-` changes the state and no partner absorbs it), so
//!   this pair move is what allows the exchange sector to be populated at all.
//!
//! All moves are validated by re-propagating the string, so the sampled
//! distribution is exactly `|W| x [string consistent]`: detailed balance holds
//! by the Metropolis rule with the proposal ratios written above, and the
//! energy
//!
//! ```text
//! E = -<n> / beta + (1/4) sum_b J_b
//! ```
//!
//! is the same shift used by [`crate::lattice::sse_heisenberg`], generalised
//! from `J N_b/4` to one `J_b/4` per bond.
//!
//! # Signs, units and the gauge colouring
//!
//! `J_b >= 0` is required: a ferromagnetic `J_b < 0` would need the unrotated
//! identity and is rejected with a `couplings` parameter error rather than
//! silently taken in absolute value. `J_b = 0` is allowed and simply removes
//! the bond from the model, which is how "only next-nearest neighbours" is
//! expressed on a ring topology.
//!
//! The colouring is a BFS parity colouring of the bonds with `J_b > 0`. It
//! exists iff every bond joins the two colours, i.e. iff the bond table is
//! bipartite; a bond whose endpoints share a colour is *frustrated* and the
//! construction is refused with a `topology` error that names those bonds.
//!
//! `S^z = +-1/2`, `S^+- = S^x +- i S^y` with unit matrix elements, `beta` in
//! units of `1/J`, energy in units of `J`.
//!
//! # Validated anchors
//!
//! The two-site dimer (analytic `-3J/4` and finite-`beta` ED), the four-site
//! ring with only next-nearest couplings (`J1 = 0`, `J2 = 1`; two decoupled
//! dimers, an analytic check with the full `4 x 4` correlation matrix), a
//! six-site ring with alternating couplings, and a bipartite long-range graph
//! `K_{3,3}` whose couplings decay like `J_ij = 1/|i-j|^alpha` (`alpha = 1, 2`:
//! every bond joins the two sublattices, so the table stays sign-free while the
//! couplings span a factor of sixteen). Every case is compared with a dense
//! `2^N` ED thermal trace in the test file, together with the finite-`beta`
//! identity `-<n>/beta + sum_b J_b/4 = <H> = sum_b J_b <S_i.S_j>`, bitwise
//! reproducibility, the delegation `new == with_couplings(uniform)` bit for
//! bit, the rejection of malformed couplings and the rejection of a frustrated
//! bond table. See `tests/worm_long_range.rs`; the uniform anchors live in
//! `tests/lattice/worm_heisenberg.rs` and are unchanged.
//!
//! # Known limitations
//!
//! * the model is the bond table given at construction (arbitrary topology and
//!   range, but single-bond two-spin terms only: no multi-spin or
//!   ring-exchange terms);
//! * `J_b >= 0` only, and the bond table must be **bipartite**: a frustrated
//!   bond (both endpoints in the same gauge colour) is refused with a
//!   `topology` error. Its exchange matrix element keeps the opposite sign to
//!   the diagonal one, and a reweighting is not enough here: the closed-string
//!   ensemble this move set samples departs from the exact `|W|` ensemble as
//!   soon as one bond is frustrated. Measured on the triangle at
//!   `beta = 1, J = 1`: the sampler gives `<n> = 1.318 +- 0.004` against
//!   `1.404` from an exact enumeration of the same operator strings, while the
//!   bipartite three-site chain agrees (`0.931 +- 0.003` against `0.928`). A
//!   sign-tracked estimator would therefore be built on the wrong measure, so
//!   frustrated tables wait for a work package that fixes the move set first;
//! * **the Hamiltonian is the one whose `J_b` are given, independently of the
//!   graph's `weight` field** — a caller that encodes couplings in
//!   `EdgeSpec::weight` must pass them to `with_couplings` as well;
//! * **autocorrelation is the effective error budget.** The single-chain bound
//!   `sqrt(3 / (16 N_samples))` is about five times smaller than the seed
//!   scatter on the ring at `beta = 4`, so the validation quotes the standard
//!   error over independent chains. A production user should do the same (or
//!   measure `tau_int`); the per-chain bound is a lower bound only;
//! * the `sigma` sector is moved by flip-type moves whose acceptance is limited
//!   by string consistency, so the autocorrelation time grows with `beta`
//!   (it is not a bias: the four-chain means agree with ED, but the single-chain
//!   numbers wander by a few percent at `beta = 4`);
//! * closed-sector proposals still cost up to `O(n + N)` for propagation
//!   plus nearly linear union-find work on `n + N` nodes for a loop flip;
//! * the `tau != 0` open-sector histogram
//!   ([`WormHeisenbergSampler::head_visits`]) is exposed but is not part of the
//!   validated anchor (only `tau = 0` is checked).

use rand::{Rng, RngExt};

use crate::graph::CsrGraph;
use crate::lattice::error::LatticeQmcError;

/// One bond operator: the bond index and the diagonal/exchange flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Term {
    bond: u32,
    exchange: bool,
}

#[cfg(feature = "hdf5")]
mod checkpoint {
    use super::*;
    use crate::capabilities::snapshot::fields;
    fields!(Term, bond, exchange);
    // The adapter checkpoints between sweeps, where the worm has closed.
    fields!(
        WormHeisenbergSampler,
        terms,
        sigma,
        config_diagonal,
        scratch,
        loop_parent,
        loop_decided,
        loop_flipped,
        tail,
        open_hits,
        open_tries,
        visits,
        diagonal,
        diagonal_samples,
        order_sum,
        order_samples,
        closes,
        closed_samples,
        insert_tried,
        insert_ok,
        delete_tried,
        delete_ok,
        toggle_tried,
        toggle_ok,
        flip_tried,
        flip_ok,
        pair_tried,
        pair_ok,
        pair_delete_tried,
        pair_delete_ok
    );
    impl WormHeisenbergSampler {
        fn valid_sample_counts(&self, steps: u64) -> bool {
            self.diagonal_samples == steps
                && self.closed_samples == steps
                && self.order_samples == steps
                && self.closes <= steps
                && self.order_sum >= 0.0
                && self.insert_ok <= self.insert_tried
                && self.delete_ok <= self.delete_tried
                && self.toggle_ok <= self.toggle_tried
                && self.flip_ok <= self.flip_tried
                && self.pair_ok <= self.pair_tried
                && self.pair_delete_ok <= self.pair_delete_tried
        }

        pub(in crate::lattice::worm) fn valid_clock(&self, steps: u64, original: &Self) -> bool {
            let n = self.graph.site_count();
            let nodes = self.loop_parent.len();
            self.head.is_none()
                && self.tail < n
                && self.sigma.len() == n
                && self.scratch.len() == n
                && self.sigma.iter().all(|&s| matches!(s, -1 | 1))
                && self
                    .terms
                    .iter()
                    .all(|t| (t.bond as usize) < self.couplings.len())
                && nodes.is_multiple_of(n)
                && self.visits.len() == original.visits.len()
                && self.loop_decided.len() == nodes
                && self.loop_flipped.len() == nodes
                && self.loop_parent.iter().all(|&p| p < nodes)
                && [
                    self.diagonal.len(),
                    self.config_diagonal.len(),
                    self.open_hits.len(),
                    self.open_tries.len(),
                ]
                .iter()
                .all(|&len| len == n * n)
                && self
                    .open_hits
                    .iter()
                    .zip(&self.open_tries)
                    .all(|(hits, tries)| hits <= tries && *tries <= steps)
                && self.valid_sample_counts(steps)
                && propagates(
                    &self.graph,
                    self.tail,
                    &self.terms,
                    None,
                    &self.sigma,
                    &mut vec![0; n],
                )
        }
    }
}

/// Fixed-tail worm sampler for the spin-1/2 Heisenberg model.
#[derive(Debug, Clone)]
pub struct WormHeisenbergSampler {
    graph: CsrGraph,
    /// Per-bond coupling `J_b`, aligned with [`CsrGraph::edges`].
    couplings: Vec<f64>,
    /// The common coupling when every bond carries the same `J_b` (the
    /// [`Self::new`] path), `None` for a genuinely per-edge sampler.
    uniform_coupling: Option<f64>,
    beta: f64,
    /// Gauge colour of every site (the rotation used by the expansion).
    colors: Vec<bool>,
    /// Constant energy shift `(1/4) sum_b J_b`.
    energy_shift: f64,
    /// Current operator string.
    terms: Vec<Term>,
    /// Trace state at `tau = 0` (`+-1` spins, i.e. `2 S^z`).
    sigma: Vec<i8>,
    /// Per-configuration `sigma_i sigma_j` buffer, reduced into `diagonal`.
    config_diagonal: Vec<f64>,
    /// Scratch buffer for re-propagation.
    scratch: Vec<i8>,
    /// Random subset proposal, fully overwritten before use and never checkpointed.
    proposed_terms: Vec<Term>,
    /// Union-find parents followed by current segments and operator inputs.
    loop_parent: Vec<usize>,
    /// One `decided` flag per loop root (same length as [`Self::loop_parent`]).
    loop_decided: Vec<bool>,
    /// One flip flag per union-find node (same length as [`Self::loop_parent`]).
    loop_flipped: Vec<bool>,
    /// Current worm head: `(operator gap, site)`, `None` when closed.
    head: Option<(usize, usize)>,
    /// Fixed worm tail site (the `S_j^+` source at `tau = 0`).
    tail: usize,
    /// Successful / attempted pair insertions per `(tail, head)`.
    open_hits: Vec<u64>,
    open_tries: Vec<u64>,
    /// Worm-head visits per `(gap, site)` (open sector exploration).
    visits: Vec<u64>,
    /// Closed-sector diagonal accumulators: per-configuration means of
    /// `sigma_i sigma_j`, summed over configurations, plus the number of
    /// accumulated configurations.
    diagonal: Vec<f64>,
    diagonal_samples: u64,
    /// Sum and count of the closed-sector expansion order (one sample per
    /// configuration, the same sample as `diagonal_samples`).
    order_sum: f64,
    order_samples: u64,
    /// Number of worm closures and closed-sector measurements.
    closes: u64,
    closed_samples: u64,
    /// Diagnostics.
    insert_tried: u64,
    insert_ok: u64,
    delete_tried: u64,
    delete_ok: u64,
    toggle_tried: u64,
    toggle_ok: u64,
    flip_tried: u64,
    flip_ok: u64,
    pair_tried: u64,
    pair_ok: u64,
    pair_delete_tried: u64,
    pair_delete_ok: u64,
    /// Update counts per sweep.
    closed_moves: usize,
    walk_steps: usize,
}

impl WormHeisenbergSampler {
    /// Build a sampler with one uniform coupling `J` on every bond.
    ///
    /// `coupling` is `J > 0`; the graph must have at least one bond. This is
    /// exactly `with_couplings(graph, vec![J; bonds], beta)` — the delegation is
    /// bitwise (same draws, same arithmetic), so every previous result is
    /// reproduced unchanged.
    pub fn new(graph: CsrGraph, coupling: f64, beta: f64) -> Result<Self, LatticeQmcError> {
        if !coupling.is_finite() || coupling <= 0.0 {
            return Err(LatticeQmcError::parameter(
                "J",
                "must be finite and positive (the rotated expansion is built for J > 0)",
            ));
        }
        let bonds = graph.edge_count();
        Self::with_couplings(graph, vec![coupling; bonds], beta)
    }

    /// Build a sampler with one coupling `J_b >= 0` per bond.
    ///
    /// `couplings` is aligned with [`CsrGraph::edges`] (the graph's own edge
    /// order, which is sorted by `(source, target, kind)`), so a power-law
    /// `J_ij = 1/|i-j|^alpha` is
    /// `graph.edges().iter().map(|e| 1.0 / (e.target - e.source) as f64 .powf(alpha))`.
    /// A zero coupling removes the bond from the model, which is how "only
    /// next-nearest neighbours on a ring" is expressed without changing the
    /// topology. Negative couplings are rejected (they need the unrotated
    /// identity, not the rotated one) rather than silently taken in absolute
    /// value. A bond table with a *frustrated* bond (both endpoints in the same
    /// gauge colour, so whose positive-weight expansion does not exist) is
    /// refused with a `topology` error that names the offending bonds.
    pub fn with_couplings(
        graph: CsrGraph,
        couplings: Vec<f64>,
        beta: f64,
    ) -> Result<Self, LatticeQmcError> {
        if !beta.is_finite() || beta <= 0.0 {
            return Err(LatticeQmcError::parameter(
                "beta",
                "must be finite and positive",
            ));
        }
        let bonds = graph.edge_count();
        if bonds == 0 {
            return Err(LatticeQmcError::parameter(
                "topology",
                "the Heisenberg model needs at least one bond",
            ));
        }
        if couplings.len() != bonds {
            return Err(LatticeQmcError::parameter(
                "couplings",
                format!(
                    "must have one entry per bond: expected {bonds}, got {}",
                    couplings.len()
                ),
            ));
        }
        for (bond, &coupling) in couplings.iter().enumerate() {
            if !coupling.is_finite() || coupling < 0.0 {
                return Err(LatticeQmcError::parameter(
                    "couplings",
                    format!(
                        "bond {bond} has coupling {coupling}: the rotated expansion needs \
                         finite non-negative couplings (a ferromagnetic J < 0 would need the \
                         unrotated identity and is rejected, not taken in absolute value)"
                    ),
                ));
            }
        }
        let sites = graph.site_count();
        let colors = bipartite_colors(&graph, &couplings)?;
        let sigma: Vec<i8> = colors.iter().map(|&c| if c { 1 } else { -1 }).collect();
        let total_coupling: f64 = couplings.iter().sum();
        let uniform_coupling = if couplings.windows(2).all(|pair| pair[0] == pair[1]) {
            Some(couplings[0])
        } else {
            None
        };
        let energy_shift = 0.25 * total_coupling;
        let expected_order = 1.0 + beta * total_coupling;
        let closed_moves = (8.0 * expected_order).ceil().max(16.0) as usize;
        let walk_steps = (2.0 * expected_order).ceil().max(8.0) as usize;
        Ok(Self {
            scratch: vec![0; sites],
            proposed_terms: Vec::new(),
            loop_parent: Vec::new(),
            loop_decided: Vec::new(),
            loop_flipped: Vec::new(),
            config_diagonal: vec![0.0; sites * sites],
            terms: Vec::with_capacity(4 * expected_order as usize + 8),
            sigma,
            head: None,
            tail: 0,
            open_hits: vec![0; sites * sites],
            open_tries: vec![0; sites * sites],
            visits: vec![0; (expected_order as usize + 2) * sites],
            diagonal: vec![0.0; sites * sites],
            diagonal_samples: 0,
            order_sum: 0.0,
            order_samples: 0,
            closes: 0,
            closed_samples: 0,
            graph,
            couplings,
            uniform_coupling,
            beta,
            colors,
            energy_shift,
            insert_tried: 0,
            insert_ok: 0,
            delete_tried: 0,
            delete_ok: 0,
            toggle_tried: 0,
            toggle_ok: 0,
            flip_tried: 0,
            flip_ok: 0,
            pair_tried: 0,
            pair_ok: 0,
            pair_delete_tried: 0,
            pair_delete_ok: 0,
            closed_moves,
            walk_steps,
        })
    }

    /// Trace state at `tau = 0` (`+-1`, i.e. `2 S^z`).
    pub fn trace_state(&self) -> &[i8] {
        &self.sigma
    }

    /// Underlying lattice geometry.
    pub const fn graph(&self) -> &CsrGraph {
        &self.graph
    }

    /// Uniform coupling `J` when every bond carries the same value (the
    /// [`Self::new`] path), `NaN` for a genuinely per-edge sampler.
    ///
    /// Use [`Self::couplings`] or [`Self::coupling_for`] for the per-bond
    /// values.
    pub fn coupling(&self) -> f64 {
        self.uniform_coupling.unwrap_or(f64::NAN)
    }

    /// Per-bond couplings `J_b`, aligned with [`CsrGraph::edges`].
    pub fn couplings(&self) -> &[f64] {
        &self.couplings
    }

    /// Coupling of one bond.
    pub fn coupling_for(&self, bond: usize) -> f64 {
        self.couplings[bond]
    }

    /// Constant energy shift `(1/4) sum_b J_b`.
    pub const fn energy_shift(&self) -> f64 {
        self.energy_shift
    }

    /// Inverse temperature.
    pub const fn beta(&self) -> f64 {
        self.beta
    }

    /// Number of sites.
    pub fn sites(&self) -> usize {
        self.sigma.len()
    }

    /// Number of bonds.
    pub fn bonds(&self) -> usize {
        self.graph.edge_count()
    }

    /// Current expansion order `n` (number of bond operators).
    pub fn order(&self) -> usize {
        self.terms.len()
    }

    /// Sublattice colour of a site.
    pub fn color(&self, site: usize) -> bool {
        self.colors[site]
    }

    /// Physical energy `-<n>/beta + (1/4) sum_b J_b` of the *current*
    /// configuration.
    pub fn energy(&self) -> f64 {
        self.energy_from_order(self.order())
    }

    /// Physical energy from a measured mean order, the sweep-average estimator
    /// `-<n>/beta + (1/4) sum_b J_b`.
    pub fn energy_from_mean_order(&self, mean_order: f64) -> f64 {
        -mean_order / self.beta + self.energy_shift
    }

    /// Sweep-average energy `-<n>/beta + (1/4) sum_b J_b`.
    pub fn mean_energy(&self) -> f64 {
        self.energy_from_mean_order(self.mean_order())
    }

    /// Energy of an arbitrary expansion order (used by the sweep average).
    fn energy_from_order(&self, order: usize) -> f64 {
        -(order as f64) / self.beta + self.energy_shift
    }

    /// Is the current configuration a consistent closed string?
    pub fn is_consistent(&self) -> bool {
        let mut scratch = vec![0; self.sigma.len()];
        propagates(
            &self.graph,
            self.tail,
            &self.terms,
            None,
            &self.sigma,
            &mut scratch,
        )
    }

    /// Re-propagate the current string with an optional worm pair and report
    /// whether it stays consistent.
    fn check(&mut self, head: Option<(usize, usize)>) -> bool {
        let mut scratch = std::mem::take(&mut self.scratch);
        let ok = propagates(
            &self.graph,
            self.tail,
            &self.terms,
            head,
            &self.sigma,
            &mut scratch,
        );
        self.scratch = scratch;
        ok
    }
}

/// Propagate `sigma` through `terms`, optionally with a worm pair inserted, and
/// report whether every bond matrix element is allowed and the trace closes.
/// `head = Some((gap, site))` inserts `S_tail^+` at the bottom and `S_site^-`
/// at `gap`.
fn propagates(
    graph: &CsrGraph,
    tail: usize,
    terms: &[Term],
    head: Option<(usize, usize)>,
    tail_sigma: &[i8],
    state: &mut [i8],
) -> bool {
    state.copy_from_slice(tail_sigma);
    let n = terms.len();
    let (gap, head_site) = match head {
        Some((gap, site)) => {
            if gap > n || site >= state.len() {
                return false;
            }
            // S^+ on the tail site: only allowed on a down spin.
            if state[tail] != -1 {
                return false;
            }
            state[tail] = 1;
            (Some(gap), site)
        }
        None => (None, 0),
    };
    for (index, term) in terms.iter().enumerate() {
        if gap == Some(index) {
            // S^- on the head site: only allowed on an up spin.
            if state[head_site] != 1 {
                return false;
            }
            state[head_site] = -1;
        }
        let edge = graph.edge(term.bond as usize);
        if state[edge.source] == state[edge.target] {
            return false;
        }
        if term.exchange {
            state.swap(edge.source, edge.target);
        }
    }
    if gap == Some(n) {
        if state[head_site] != 1 {
            return false;
        }
        state[head_site] = -1;
    }
    state == tail_sigma
}

impl WormHeisenbergSampler {
    /// Try to insert an operator at a random gap.
    fn try_insert(&mut self, rng: &mut impl Rng) {
        self.insert_tried += 1;
        let n = self.terms.len();
        let gap = rng.random_range(0..=n);
        let bonds = self.graph.edge_count();
        let bond = rng.random_range(0..bonds);
        let exchange = rng.random::<bool>();
        let ratio = self.beta * self.couplings[bond] * bonds as f64 / (n + 1) as f64;
        if rng.random::<f64>() >= ratio.min(1.0) {
            return;
        }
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

    /// Try to delete a random operator.
    fn try_delete(&mut self, rng: &mut impl Rng) {
        self.delete_tried += 1;
        let n = self.terms.len();
        if n == 0 {
            return;
        }
        let index = rng.random_range(0..n);
        let coupling = self.couplings[self.terms[index].bond as usize];
        let ratio = n as f64 / (self.beta * coupling * self.graph.edge_count() as f64);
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

    // Pre-8800a5d replay fingerprints include the entire dense workspace,
    // including unused rows left by earlier, longer operator strings.
    #[cfg(feature = "hdf5")]
    fn replay_dense_toggle(&mut self, rng: &mut impl Rng) {
        self.toggle_tried += 1;
        let n = self.terms.len();
        let sites = self.sigma.len();
        if n == 0 {
            return;
        }
        let nodes = n * sites;
        if self.loop_parent.len() < nodes {
            self.loop_parent.resize(nodes, 0);
            self.loop_decided.resize(nodes, false);
            self.loop_flipped.resize(nodes, false);
        }
        let parent = &mut self.loop_parent[..nodes];
        for (node, slot) in parent.iter_mut().enumerate() {
            *slot = node;
        }
        for (slot, term) in self.terms.iter().enumerate() {
            let input = slot * sites;
            let output = (slot + 1) % n * sites;
            let edge = self.graph.edge(term.bond as usize);
            loop_union(parent, input + edge.source, input + edge.target);
            loop_union(parent, output + edge.source, output + edge.target);
            for site in 0..sites {
                if site != edge.source && site != edge.target {
                    loop_union(parent, input + site, output + site);
                }
            }
        }
        let decided = &mut self.loop_decided[..nodes];
        let flipped = &mut self.loop_flipped[..nodes];
        decided.fill(false);
        for node in 0..nodes {
            let root = loop_find(parent, node);
            if !decided[root] {
                decided[root] = true;
                flipped[root] = rng.random::<bool>();
            }
        }
        for node in 0..nodes {
            let root = loop_find(parent, node);
            flipped[node] = flipped[root];
        }
        if !flipped.iter().any(|&flip| flip) {
            return;
        }
        let apply = |terms: &mut [Term], sigma: &mut [i8]| {
            for (slot, term) in terms.iter_mut().enumerate() {
                let site = self.graph.edge(term.bond as usize).source;
                term.exchange ^=
                    flipped[slot * sites + site] != flipped[(slot + 1) % n * sites + site];
            }
            for (spin, &flip) in sigma.iter_mut().zip(flipped.iter()) {
                if flip {
                    *spin = -*spin;
                }
            }
        };
        apply(&mut self.terms, &mut self.sigma);
        if !propagates(
            &self.graph,
            self.tail,
            &self.terms,
            None,
            &self.sigma,
            &mut self.scratch,
        ) {
            apply(&mut self.terms, &mut self.sigma);
            return;
        }
        self.toggle_ok += 1;
    }

    /// Loop-segment flip of the operator types (weight neutral, `alpha = 1`).
    ///
    /// The `n` operator gaps of the closed string are the time slices of the
    /// link decomposition that the deterministic-loop sampler uses
    /// ([`crate::lattice::sse_heisenberg`]): gap `n` *is* gap `0`, which is
    /// exactly the trace closure. Every operator merges its two sites inside its
    /// input gap and inside its output gap and forwards every other site
    /// unchanged, so the connected components ("loops") of the resulting
    /// union-find are the same objects the SSE loop update flips.
    ///
    /// Negating the state on a whole loop negates *both* endpoints of every bond
    /// inside a gap, so no antiparallel constraint is violated; toggling an
    /// operator's type exactly when its input and output endpoints sit in loops
    /// flipped in different directions then makes the propagation agree with the
    /// negated states. A single operator cannot be toggled on its own for the
    /// same reason: on any bond table with more than one bond the state change
    /// has no partner to absorb it, which is why the old single-operator toggle
    /// had acceptance `0.0000` on every torus.
    ///
    /// Weight neutrality holds because `W` depends on `n` and on the bond
    /// multiplicities only, never on the type labels; the loop partition depends
    /// on the bond indices only, never on the labels either, so the proposal
    /// (draw every loop independently with probability `1/2`, Swendsen-Wang) is
    /// symmetric and draws the same partition again from the new configuration.
    /// Hence `alpha = 1` whenever the string still closes, which it does by
    /// construction; the re-propagation below is a guard against a bug, not a
    /// filter on the measure. Ergodicity of the type sector follows from the
    /// same structure: single-loop flips generate every type assignment that
    /// closes on a fixed bond list, so the split of `Z` into bond lists, and
    /// with it the expansion-order histogram and `E = -<n>/beta + sum_b J_b/4`,
    /// is sampled without the label-sector bias the single-operator toggle left
    /// behind.
    fn try_toggle(&mut self, rng: &mut impl Rng) {
        self.toggle_tried += 1;
        let n = self.terms.len();
        let sites = self.sigma.len();
        if n == 0 {
            return;
        }
        // Contract identity links on untouched sites. Each operator joins
        // two current segments and starts one shared output segment.
        let nodes = sites + n;
        // Keep checkpoint arrays equally sized in whole rows of sites.
        // The workspace also contains only valid node indices.
        let size = (nodes + sites + n).next_multiple_of(sites);
        if self.loop_parent.len() < size {
            self.loop_parent.resize(size, 0);
            self.loop_decided.resize(size, false);
            self.loop_flipped.resize(size, false);
        }
        let (parent, work) = self.loop_parent.split_at_mut(nodes);
        let (current, inputs) = work.split_at_mut(sites);
        let inputs = &mut inputs[..n];
        for (node, slot) in parent.iter_mut().enumerate() {
            *slot = node;
        }
        current.copy_from_slice(&parent[..sites]);
        for (slot, term) in self.terms.iter().enumerate() {
            let edge = self.graph.edge(term.bond as usize);
            inputs[slot] = current[edge.source];
            loop_union(parent, inputs[slot], current[edge.target]);
            current[edge.source] = sites + slot;
            current[edge.target] = sites + slot;
        }
        for (site, &last) in current.iter().enumerate() {
            loop_union(parent, site, last);
        }

        // Preserve the dense (gap, site) draw order. After gap zero only
        // the preceding output can introduce a new loop. The last output
        // is already joined to gap zero by trace closure.
        let decided = &mut self.loop_decided[..nodes];
        let flipped = &mut self.loop_flipped[..nodes];
        decided.fill(false);
        for node in 0..nodes {
            let root = loop_find(parent, node);
            if !decided[root] {
                decided[root] = true;
                flipped[root] = rng.random::<bool>();
            }
            flipped[node] = flipped[root];
        }
        if !flipped.iter().any(|&flip| flip) {
            return;
        }
        let apply = |terms: &mut [Term], sigma: &mut [i8]| {
            for (slot, term) in terms.iter_mut().enumerate() {
                term.exchange ^= flipped[inputs[slot]] != flipped[sites + slot];
            }
            for (spin, &flip) in sigma.iter_mut().zip(flipped.iter()) {
                if flip {
                    *spin = -*spin;
                }
            }
        };
        apply(&mut self.terms, &mut self.sigma);
        if !propagates(
            &self.graph,
            self.tail,
            &self.terms,
            None,
            &self.sigma,
            &mut self.scratch,
        ) {
            apply(&mut self.terms, &mut self.sigma);
            return;
        }
        self.toggle_ok += 1;
    }

    /// Flip one trace spin (weight neutral, samples the trace sum).
    fn try_flip(&mut self, rng: &mut impl Rng) {
        self.flip_tried += 1;
        let site = rng.random_range(0..self.sigma.len());
        self.sigma[site] = -self.sigma[site];
        if !self.closed_consistent() {
            self.sigma[site] = -self.sigma[site];
            return;
        }
        self.flip_ok += 1;
    }

    /// Insert an adjacent pair of exchange operators on the same bond.
    ///
    /// Two exchanges on the same bond compose to the identity on the trace
    /// state, so a lone exchange (which cannot close) becomes reachable only
    /// through such a pair. The pair costs a factor `(beta J/2)^2` for two new
    /// operators, `n!/(n+2)!` for their time ordering, and the proposal ratio
    /// `(n+1) N_b / (n+2)`, giving `alpha = (beta J)^2 N_b / (4 (n+2)^2)`.
    fn try_insert_pair(&mut self, rng: &mut impl Rng) {
        self.pair_tried += 1;
        let n = self.terms.len();
        let gap = rng.random_range(0..=n);
        let bonds = self.graph.edge_count();
        let bond = rng.random_range(0..bonds);
        let coupling = self.couplings[bond];
        let alpha = self.beta * self.beta * coupling * coupling * bonds as f64
            / (4.0 * ((n + 2) as f64).powi(2));
        if rng.random::<f64>() >= alpha.min(1.0) {
            return;
        }
        let term = Term {
            bond: bond as u32,
            exchange: true,
        };
        self.terms.insert(gap, term);
        self.terms.insert(gap, term);
        if !self.closed_consistent() {
            self.terms.remove(gap);
            self.terms.remove(gap);
            return;
        }
        self.pair_ok += 1;
    }

    /// Remove a random adjacent pair of exchange operators (same bond).
    fn try_delete_pair(&mut self, rng: &mut impl Rng) {
        self.pair_delete_tried += 1;
        let n = self.terms.len();
        if n < 2 {
            return;
        }
        let index = rng.random_range(0..n);
        let next = (index + 1) % n;
        let first = self.terms[index];
        let second = self.terms[next];
        if !first.exchange || !second.exchange || first.bond != second.bond || index + 1 >= n {
            return;
        }
        let coupling = self.couplings[first.bond as usize];
        let alpha = 4.0 * (n as f64).powi(2)
            / (self.beta * self.beta * coupling * coupling * self.graph.edge_count() as f64);
        if rng.random::<f64>() >= alpha.min(1.0) {
            return;
        }
        self.terms.remove(index + 1);
        self.terms.remove(index);
        if !self.closed_consistent() {
            let term = Term {
                bond: first.bond,
                exchange: true,
            };
            self.terms.insert(index, term);
            self.terms.insert(index, term);
            return;
        }
        self.pair_delete_ok += 1;
    }

    /// Toggle a uniformly random *subset* of operator types.
    ///
    /// The proposal is symmetric (the subset is drawn independently of the
    /// current types) and weight-neutral (every operator carries its own
    /// `J_b/2`, independent of the type), so
    /// `alpha = 1` whenever the resulting string still closes. This is the only
    /// move that can convert several diagonal operators into exchange
    /// operators at once, which the closure condition of a multi-bond lattice
    /// generally requires.
    fn try_toggle_set(&mut self, rng: &mut impl Rng) {
        if self.retoggle(rng, None) {
            self.toggle_ok += 1;
            self.toggle_tried += 1;
        }
    }

    /// Change the trace state *and* the operator types together.
    ///
    /// A lone trace-spin flip changes the state at the bottom of the string and
    /// is inconsistent with every operator above it unless the string happens
    /// to be short. Flipping a spin and re-drawing a random subset of types
    /// keeps the proposal symmetric and weight-neutral (the Boltzmann weight of
    /// a consistent string depends only on `n` and on the bond table, not on
    /// the type labels), so `alpha = 1` whenever the string still closes.
    fn try_flip_and_retoggle(&mut self, rng: &mut impl Rng) {
        let site = rng.random_range(0..self.sigma.len());
        if self.retoggle(rng, Some(site)) {
            self.flip_ok += 1;
            self.flip_tried += 1;
        }
    }

    // Draw one bool per term even when the proposal will fail early. Build
    // the candidate separately so rejection needs no index list or rollback.
    fn retoggle(&mut self, rng: &mut impl Rng, site: Option<usize>) -> bool {
        self.proposed_terms.clone_from(&self.terms);
        let mut changed = false;
        for term in &mut self.proposed_terms {
            let flip = rng.random::<bool>();
            term.exchange ^= flip;
            changed |= flip;
        }
        if let Some(site) = site {
            self.sigma[site] = -self.sigma[site];
        } else if !changed {
            return false;
        }
        if propagates(
            &self.graph,
            self.tail,
            &self.proposed_terms,
            None,
            &self.sigma,
            &mut self.scratch,
        ) {
            self.terms.copy_from_slice(&self.proposed_terms);
            true
        } else {
            if let Some(site) = site {
                self.sigma[site] = -self.sigma[site];
            }
            false
        }
    }

    fn closed_consistent(&mut self) -> bool {
        self.check(None)
    }

    /// One sweep: one closed-sector measurement, the closed-sector Metropolis
    /// updates, and one worm walk with its open-sector insertion probe.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        self.sweep_with_toggle(rng, Self::try_toggle);
    }

    #[cfg(feature = "hdf5")]
    pub(super) fn replay_dense_sweep(&mut self, rng: &mut impl Rng) {
        self.sweep_with_toggle(rng, Self::replay_dense_toggle);
    }

    #[cfg(feature = "hdf5")]
    pub(super) fn dense_replay_debug(&mut self) -> String {
        // Only this disposable verifier predates the proposal buffer.
        self.proposed_terms.clear();
        format!("{self:?}").replacen(", proposed_terms: []", "", 1)
    }

    fn sweep_with_toggle<R: Rng>(&mut self, rng: &mut R, toggle: impl Fn(&mut Self, &mut R)) {
        let moves = self.closed_moves;
        for _ in 0..moves {
            match rng.random_range(0..8u8) {
                0 => self.try_insert(rng),
                1 => self.try_delete(rng),
                2 => toggle(self, rng),
                3 => self.try_flip(rng),
                4 => self.try_toggle_set(rng),
                5 => self.try_flip_and_retoggle(rng),
                _ => {
                    if rng.random::<bool>() {
                        self.try_insert_pair(rng);
                    } else {
                        self.try_delete_pair(rng);
                    }
                }
            }
        }
        self.measure_diagonal();
        self.worm(rng);
        self.measure_open(rng);
    }

    /// One worm: insert the ladder pair at the tail, walk the head through the
    /// open sector, then remove the pair (the head closing back onto the tail).
    ///
    /// The walk is weight neutral (every open configuration has the same
    /// weight), so moves are accepted whenever the resulting open string has
    /// allowed bond matrix elements and closes.
    pub fn worm(&mut self, rng: &mut impl Rng) {
        let sites = self.sigma.len();
        let tail = rng.random_range(0..sites);
        let head_site = rng.random_range(0..sites);
        self.tail = tail;
        let mut gap = 0usize;
        if !self.open_consistent(gap, head_site) {
            self.head = None;
            return;
        }
        self.head = Some((gap, head_site));
        let mut site = head_site;
        self.record_visit(gap, site);
        for _ in 0..self.walk_steps {
            let n = self.terms.len();
            let proceed = if rng.random::<bool>() {
                // move the head in imaginary time, cyclically over the gaps
                let next = if gap + 1 > n { 0 } else { gap + 1 };
                (next, site)
            } else {
                // move the head in space
                (gap, rng.random_range(0..sites))
            };
            if self.open_consistent(proceed.0, proceed.1) {
                gap = proceed.0;
                site = proceed.1;
                self.record_visit(gap, site);
            }
        }
        self.head = None;
        self.closes += 1;
    }

    fn record_visit(&mut self, gap: usize, site: usize) {
        let stride = self.sigma.len();
        let index = gap * stride + site;
        if index < self.visits.len() {
            self.visits[index] += 1;
        }
    }

    fn open_consistent(&mut self, gap: usize, head_site: usize) -> bool {
        self.check(Some((gap, head_site)))
    }

    /// Accumulate `sigma_i sigma_j` over every operator gap of the current
    /// closed configuration.
    ///
    /// The trace state and the states between consecutive operators are all
    /// valid equal-time slices, so averaging `S^z_i S^z_j` over them is the
    /// usual time-averaged SSE estimator (and it uses the exact
    /// time-translation invariance of the thermal state).
    fn measure_diagonal(&mut self) {
        let sites = self.sigma.len();
        let mut state = self.sigma.clone();
        self.config_diagonal.fill(0.0);
        accumulate(&state, sites, &mut self.config_diagonal);
        let mut gaps = 1.0;
        for term in &self.terms {
            let edge = self.graph.edge(term.bond as usize);
            if state[edge.source] == state[edge.target] {
                break;
            }
            if term.exchange {
                state.swap(edge.source, edge.target);
            }
            accumulate(&state, sites, &mut self.config_diagonal);
            gaps += 1.0;
        }
        // One configuration is one sample: average over its `n + 1` gaps first
        // and only then average over configurations. Accumulating one sample per
        // gap instead would weight a configuration by its operator count, which
        // biases the thermal average towards the (always Neel) long strings.
        let weight = 1.0 / gaps;
        for (total, value) in self.diagonal.iter_mut().zip(self.config_diagonal.iter()) {
            *total += value * weight;
        }
        self.diagonal_samples += 1;
        self.order_sum += self.terms.len() as f64;
        self.order_samples += 1;
    }

    /// Probe the open sector: can the pair `S_tail^+ S_head^-` be inserted at
    /// `tau = 0`? Accumulates the acceptance ratio per `(tail, head)`.
    fn measure_open(&mut self, rng: &mut impl Rng) {
        let sites = self.sigma.len();
        let tail = rng.random_range(0..sites);
        self.tail = tail;
        for head in 0..sites {
            let index = tail * sites + head;
            self.open_tries[index] += 1;
            if self.open_consistent(0, head) {
                self.open_hits[index] += 1;
            }
        }
        self.closed_samples += 1;
    }

    /// `G_open(j, i) = Z_open(j, i; tau = 0) / Z_closed`, the measured
    /// insertion acceptance (the open/closed partition-function ratio).
    ///
    /// Diagnostic only: as explained in the module documentation the open
    /// strings are not a subset of the closed strings, so this ratio is **not**
    /// the correlator. Returns `NaN` before the first measurement.
    pub fn green_open(&self, tail: usize, head: usize) -> f64 {
        let index = tail * self.sigma.len() + head;
        match self.open_tries.get(index) {
            Some(&0) | None => f64::NAN,
            Some(&tries) => self.open_hits[index] as f64 / tries as f64,
        }
    }

    /// Number of insertion probes for a `(tail, head)` pair.
    pub fn green_samples(&self, tail: usize, head: usize) -> u64 {
        self.open_tries[tail * self.sigma.len() + head]
    }

    /// Equal-time `S_i . S_j = 3 S_i^z S_j^z` from the closed-sector diagonal
    /// estimator, `(3/4) <sigma_i sigma_j>`, reduced once per configuration.
    ///
    /// `i == j` returns the exact `3/4`. The statistical error must come from
    /// independent chains (or a measured `tau_int`), not from the naive
    /// per-sample bound, which is about five times too small on a ring at
    /// `beta = 4`; see the module documentation.
    pub fn correlation(&self, site_a: usize, site_b: usize) -> f64 {
        3.0 * self.correlation_z(site_a, site_b)
    }

    /// `S_i^z S_j^z` from the closed-sector diagonal estimator,
    ///
    /// `<S^z_i S^z_j> = (1/4) <sigma_i sigma_j>`,
    ///
    /// averaged over the `n + 1` operator gaps of each sampled closed
    /// configuration, then over configurations (one sample per configuration).
    pub fn correlation_z(&self, site_a: usize, site_b: usize) -> f64 {
        if self.diagonal_samples == 0 {
            return f64::NAN;
        }
        let sites = self.sigma.len();
        let index = site_a * sites + site_b;
        0.25 * self.diagonal[index] / self.diagonal_samples as f64
    }

    /// Number of accumulated equal-time slices for [`Self::correlation_z`].
    pub fn diagonal_samples(&self) -> u64 {
        self.diagonal_samples
    }

    /// Mean expansion order `<n>` over the sampled closed configurations.
    ///
    /// Accumulated alongside [`Self::correlation_z`] (one sample per
    /// configuration), so it is the average the energy uses:
    /// `E = -<n>/beta + J N_b/4`. Returns `NaN` before the first measurement.
    pub fn mean_order(&self) -> f64 {
        if self.order_samples == 0 {
            return f64::NAN;
        }
        self.order_sum / self.order_samples as f64
    }

    /// Average configuration sign `<s>`.
    ///
    /// Identically `1`: [`Self::with_couplings`] refuses bond tables with a
    /// frustrated bond, so every accepted model is sign-free. The accessor is
    /// kept so a caller can assert that on its own bond table, and returns
    /// `NaN` before the first measurement like the other estimators.
    pub fn average_sign(&self) -> f64 {
        if self.diagonal_samples == 0 {
            return f64::NAN;
        }
        1.0
    }

    /// Full symmetric correlation matrix `M[i][j] = <S_i . S_j>`.
    pub fn correlation_matrix(&self) -> Vec<Vec<f64>> {
        let sites = self.sigma.len();
        (0..sites)
            .map(|i| (0..sites).map(|j| self.correlation(i, j)).collect())
            .collect()
    }

    /// `tau`-resolved `G_open(j, i; gap)` from the worm-head visit histogram.
    ///
    /// The head visits are counted per `(gap, site)`; normalising by
    /// [`Self::worm_closes`] gives the open-sector distribution up to the
    /// per-worm normalisation, so this is the *shape* of the Green's function
    /// (equal-time values from [`Self::green_open`] are the calibrated ones).
    pub fn head_visits(&self, gap: usize, site: usize) -> u64 {
        self.visits
            .get(gap * self.sigma.len() + site)
            .copied()
            .unwrap_or(0)
    }

    /// Number of closed worms (head re-absorbed by the tail).
    pub fn worm_closes(&self) -> u64 {
        self.closes
    }

    /// Clear the measurement accumulators (configuration is untouched).
    pub fn reset_measurements(&mut self) {
        self.open_hits.fill(0);
        self.open_tries.fill(0);
        self.visits.fill(0);
        self.diagonal.fill(0.0);
        self.diagonal_samples = 0;
        self.order_sum = 0.0;
        self.order_samples = 0;
        self.closes = 0;
        self.closed_samples = 0;
        self.insert_tried = 0;
        self.insert_ok = 0;
        self.delete_tried = 0;
        self.delete_ok = 0;
        self.toggle_tried = 0;
        self.toggle_ok = 0;
        self.flip_tried = 0;
        self.flip_ok = 0;
        self.pair_tried = 0;
        self.pair_ok = 0;
        self.pair_delete_tried = 0;
        self.pair_delete_ok = 0;
    }

    /// Fraction of accepted insertion proposals.
    pub fn insertion_acceptance(&self) -> f64 {
        rate(self.insert_ok, self.insert_tried)
    }

    /// Fraction of accepted deletion proposals.
    pub fn deletion_acceptance(&self) -> f64 {
        rate(self.delete_ok, self.delete_tried)
    }

    /// Fraction of accepted type toggles.
    pub fn toggle_acceptance(&self) -> f64 {
        rate(self.toggle_ok, self.toggle_tried)
    }

    /// Fraction of accepted trace-spin flips.
    pub fn flip_acceptance(&self) -> f64 {
        rate(self.flip_ok, self.flip_tried)
    }

    /// Fraction of accepted exchange-pair insertions.
    pub fn pair_acceptance(&self) -> f64 {
        rate(self.pair_ok, self.pair_tried)
    }

    /// Fraction of accepted exchange-pair deletions.
    pub fn pair_deletion_acceptance(&self) -> f64 {
        rate(self.pair_delete_ok, self.pair_delete_tried)
    }
}

/// Path-halving root of a union-find node (the loop-flip move's own copy, so
/// the closed-sector update does not depend on the SSE module).
fn loop_find(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

/// Merge the components of two union-find nodes.
fn loop_union(parent: &mut [usize], first: usize, second: usize) {
    let first_root = loop_find(parent, first);
    let second_root = loop_find(parent, second);
    if first_root != second_root {
        parent[second_root] = first_root;
    }
}

fn accumulate(state: &[i8], sites: usize, diagonal: &mut [f64]) {
    for i in 0..sites {
        for j in 0..sites {
            diagonal[i * sites + j] += (state[i] * state[j]) as f64;
        }
    }
}

fn rate(ok: u64, tried: u64) -> f64 {
    if tried == 0 {
        0.0
    } else {
        ok as f64 / tried as f64
    }
}

/// BFS parity colouring of the bonds with a positive coupling.
///
/// Returns the site colour of the sublattice rotation described in the module
/// documentation. Bonds with `J_b = 0` never carry an operator and are ignored,
/// so a zero coupling removes a bond from the model instead of constraining the
/// colouring.
///
/// # Errors
///
/// `topology` when a bond with `J_b > 0` joins two sites of the same colour:
/// such a bond is frustrated, its exchange matrix element keeps the opposite
/// sign to its diagonal one, and no positive-weight expansion exists for that
/// bond table. The message names the offending bonds.
fn bipartite_colors(graph: &CsrGraph, couplings: &[f64]) -> Result<Vec<bool>, LatticeQmcError> {
    use std::collections::VecDeque;

    let sites = graph.site_count();
    let mut colors = vec![false; sites];
    let mut seen = vec![false; sites];
    for start in 0..sites {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut queue = VecDeque::from([start]);
        while let Some(site) = queue.pop_front() {
            let next = !colors[site];
            for neighbor in graph.neighbors(site) {
                if couplings[neighbor.edge] <= 0.0 || seen[neighbor.site] {
                    continue;
                }
                colors[neighbor.site] = next;
                seen[neighbor.site] = true;
                queue.push_back(neighbor.site);
            }
        }
    }
    let frustrated: Vec<usize> = graph
        .edges()
        .iter()
        .enumerate()
        .filter(|(bond, edge)| couplings[*bond] > 0.0 && colors[edge.source] == colors[edge.target])
        .map(|(bond, _)| bond)
        .collect();
    if frustrated.is_empty() {
        return Ok(colors);
    }
    Err(LatticeQmcError::parameter(
        "topology",
        format!(
            "the positive-weight Heisenberg expansion needs a bipartite bond table, but bonds \
             {frustrated:?} join two sites of the same gauge colour (frustrated): the exchange \
             matrix element of such a bond keeps the opposite sign to its diagonal one, and the \
             closed-string move set of this sampler does not sample the exact |W| ensemble once a \
             bond is frustrated, so the table is refused instead of being mis-sampled"
        ),
    ))
}
