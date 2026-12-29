//! Generalized directed-loop scattering of the Heisenberg bond vertex.
//!
//! [Alet, Wessel and Troyer][awt] turn the directed-loop update into a local
//! scattering problem on the four legs of a bond vertex (Sec. IV) and give the
//! detailed-balance conditions that the scattering matrix must satisfy
//! (Eqs. 12-14). This module transcribes that algebra for the vertex sampled
//! by [`SseHeisenbergModel`](super::model::SseHeisenbergModel), records where
//! the sampled model lies in AWT's algorithmic phase diagram, and exposes the
//! table that the deterministic loop update of [`super::sampler`] realizes.
//!
//! # Vertex and weight
//!
//! AWT Fig. 1 numbers the legs of a bond operator `b = (i, j)` so that legs 1,
//! 2 carry the basis states of sites `i, j` at propagation level `p - 1` and
//! legs 3, 4 the states at level `p`; the vertex state is Eq. (7),
//! `Sigma = |sigma_1> (x) |sigma_2> (x) |sigma_3> (x) |sigma_4>`, and Eq. (8)
//! gives its weight as the matrix element `W(b, Sigma)` of the bond
//! Hamiltonian. The sampler expands `-H + J N_b/4` in the sublattice-rotated
//! basis, where every bond matrix element equals `J/2` on the four vertices
//! with antiparallel spins on both levels and vanishes on the twelve parallel
//! ones (see [`vertex_weight`]).
//!
//! # Scattering matrix
//!
//! `P_{kl} = P(Sigma, l -> k)` is the probability of leaving through leg `k`
//! after entering through leg `l` (AWT Sec. IV). The construction below is the
//! deterministic turn of the Syljuasen-Sandvik solution that AWT Sec. V A
//! identifies at this parameter point: the head always leaves through the
//! other leg of the same propagation level (AWT legs 1 <-> 2 and 3 <-> 4),
//! which keeps both levels antiparallel and is therefore always allowed on a
//! vertex of non-zero weight. The table is a permutation matrix, so it
//! satisfies the bounds of Eq. (26), the column normalization of Eq. (27), the
//! equal-probability rule of Eq. (28) and the bounce-trace objective of
//! Eq. (29) with zero trace, and it is reversible in the sense of Eq. (12).
//!
//! # Detailed balance
//!
//! AWT Eq. (12) balances an entrance transition against the reverse one on the
//! flipped vertex, `W(Sigma) P(Sigma, l -> k) = W(Sigma_bar) P(Sigma_bar,
//! k -> l)`, and Eq. (14) adds the worm weights `f`. At `S = 1/2` Eq. (24)
//! makes every allowed ladder step carry weight one, so `f = 1` and Eq. (14)
//! reduces to Eq. (12); [`ScatteringMatrix::max_detailed_balance_error`]
//! measures that residual.
//!
//! # Worm sector
//!
//! AWT Sec. II B inserts a worm pair `A_0 A_0^dagger` and propagates the head
//! until it returns to the tail (Sec. III C 3); Eq. (22) makes the insertion
//! certain at `S = 1/2` (see [`INSERTION_PROBABILITY_SPIN_HALF`]). The loop
//! update of [`super::sampler`] runs the closed-loop limit of that update --
//! insertion and closure are the identity when the loop is closed from the
//! start -- which is why the Green-function estimator of Sec. III C 4 has no
//! counterpart here.
//!
//! # Where the model sits
//!
//! The sampled Hamiltonian is the isotropic (`Delta = J`), field-free
//! (`h = 0`) spin-1/2 Heisenberg antiferromagnet with the minimal diagonal
//! shift `C_0 = J/4`, i.e. `epsilon = 0`. AWT Sec. V A puts the bounce-free
//! region at `|Delta| + h/(2 d S) <= J` and notes that `Delta = +/- J` stays
//! bounce-free even at `epsilon = 0`, so the model sits exactly on that
//! boundary: each entrance leg has one non-bounce exit -- its turn partner
//! (see [`ScatteringMatrix::loop_pairs`]) -- and the loop segments used by the
//! sampler are precisely the turn connections of AWT Fig. 15.
//!
//! [awt]: https://doi.org/10.1103/PhysRevE.71.036706

/// Number of legs of a bond vertex (AWT Fig. 1).
pub const LEGS: usize = 4;

/// Legs that carry the basis states before the bond operator, level `p - 1`
/// (AWT legs 1, 2; stored zero-based here).
pub const BEFORE_LEGS: [usize; 2] = [0, 1];

/// Legs that carry the basis states after the bond operator, level `p`
/// (AWT legs 3, 4; stored zero-based here).
pub const AFTER_LEGS: [usize; 2] = [2, 3];

/// Local basis state of a leg, `2 S^z = +-1`.
pub type LegSpin = i8;

/// Vertex state of AWT Eq. (7),
/// `Sigma = |sigma_1> (x) |sigma_2> (x) |sigma_3> (x) |sigma_4>`.
pub type VertexState = [LegSpin; LEGS];

/// Insertion probability of AWT Eq. (22) at `S = 1/2`:
/// `P_insert(S^+-, m) = delta_{m, -+ 1/2} = 1`, so an insertion is always
/// accepted.
///
/// The deterministic loop update of [`super::sampler`] is the closed-loop
/// limit of the worm update of AWT Sec. II B, so it inserts no worm; the
/// constant records the clause and the test suite pins it.
pub const INSERTION_PROBABILITY_SPIN_HALF: f64 = 1.0;

/// Path classes of AWT Sec. VII A and Fig. 15.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopPath {
    /// The head leaves through the entrance leg, `P_{ll}`.
    Bounce,
    /// Opposite site, same propagation direction: AWT `P14, P41, P23, P32`.
    Jump,
    /// Same site, same propagation direction: AWT `P13, P31, P24, P42`.
    Straight,
    /// Same-level partner, reversed propagation direction:
    /// AWT `P12, P21, P34, P43`.
    Turn,
}

impl LoopPath {
    /// Classify the scattering `entrance -> exit`.
    ///
    /// Leg indices are zero-based: `0, 1` are AWT legs 1, 2 and `2, 3` are
    /// AWT legs 3, 4.
    ///
    /// # Panics
    ///
    /// Panics when a leg index is not smaller than [`LEGS`].
    pub fn classify(entrance: usize, exit: usize) -> Self {
        assert!(entrance < LEGS && exit < LEGS, "a vertex has four legs");
        match (entrance, exit) {
            (leg, exit) if leg == exit => Self::Bounce,
            (0, 2) | (2, 0) | (1, 3) | (3, 1) => Self::Straight,
            (0, 3) | (3, 0) | (1, 2) | (2, 1) => Self::Jump,
            _ => Self::Turn,
        }
    }

    /// Whether this path backtracks into the entrance leg.
    pub const fn is_bounce(self) -> bool {
        matches!(self, Self::Bounce)
    }
}

/// Bond weight `W(b, Sigma)` of AWT Eq. (8) for the sampled bond Hamiltonian,
/// i.e. for `-H + J N_b/4` in the sublattice-rotated basis.
///
/// The weight is `J/2` on the four vertices with antiparallel spins on both
/// propagation levels and zero on the twelve parallel ones: the diagonal
/// shift `C_0 = J/4` leaves no `S^z S^z` matrix element for parallel spins
/// and the exchange matrix element is `J/2` (AWT Sec. V A).
pub fn vertex_weight(coupling: f64, vertex: VertexState) -> f64 {
    if vertex[0] != vertex[1] && vertex[2] != vertex[3] {
        0.5 * coupling
    } else {
        0.0
    }
}

/// Matrix element `f(S^+-, m) = <m +- 1| S^+ |m> = sqrt(S(S+1) - m(m +- 1))`
/// of AWT Eq. (24) at `S = 1/2`, with `m = 2 S^z` in `{-1, +1}`.
///
/// `raising` selects `S^+`. Allowed ladder steps carry weight one and
/// forbidden ones vanish, so the worm weight `f` of AWT Eq. (14) is one and
/// Eq. (14) coincides with the detailed-balance condition of Eq. (12).
pub fn ladder_matrix_element(raising: bool, m: LegSpin) -> f64 {
    let spin = 0.5_f64;
    let mz = 0.5 * f64::from(m);
    let shifted = if raising { mz + 1.0 } else { mz - 1.0 };
    (spin * (spin + 1.0) - mz * shifted).max(0.0).sqrt()
}

/// The vertex with the spins on the entrance and exit legs flipped, i.e.
/// `Sigma_bar` of AWT Eq. (12).
fn flipped_vertex(vertex: VertexState, entrance: usize, exit: usize) -> VertexState {
    let mut flipped = vertex;
    flipped[entrance] = -flipped[entrance];
    if exit != entrance {
        flipped[exit] = -flipped[exit];
    }
    flipped
}

/// Scattering matrix `P_{kl} = P(Sigma, l -> k)` of AWT Sec. IV for one vertex.
///
/// `probability(entrance, exit)` is the conditional probability of leaving
/// through `exit` after entering through `entrance`. On a vertex of non-zero
/// weight (Eq. 8) the table is the deterministic turn: the entrance leg `l`
/// leaves with probability one through its partner `l ^ 1`, the other leg of
/// the same propagation level. That is the unique bounce-free scattering of
/// AWT Sec. V A at `Delta = +-J`, `epsilon = 0`, it is reversible (Eq. 12),
/// and its two surviving leg pairs are the turn pairs of Fig. 15.
///
/// The twelve zero-weight vertices never occur in the operator string; for
/// them the table is only a normalized extension (Eq. 27). Solving the linear
/// program of Eqs. (26)-(29) for parameters that do have competing exits
/// (`|Delta| < J` or a field) is outside this module.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScatteringMatrix {
    coupling: f64,
    vertex: VertexState,
    probabilities: [[f64; LEGS]; LEGS],
}

impl ScatteringMatrix {
    /// Build the scattering matrix of `vertex` for a bond of strength
    /// `coupling`.
    pub fn build(coupling: f64, vertex: VertexState) -> Self {
        let mut probabilities = [[0.0_f64; LEGS]; LEGS];
        for (entrance, row) in probabilities.iter_mut().enumerate() {
            // The turn partner, other leg of the same propagation level: legs
            // 1 <-> 2 and 3 <-> 4 of AWT Fig. 1. Flipping both keeps each
            // level antiparallel, so on a vertex of non-zero weight the turn
            // is always allowed and is the bounce-free scattering of Sec. V A.
            let turn = entrance ^ 1;
            if vertex_weight(coupling, flipped_vertex(vertex, entrance, turn)) > 0.0 {
                row[turn] = 1.0;
                continue;
            }
            // Zero-weight vertices are outside the state space; keep the
            // column normalized on whatever support is left (Eq. 27).
            let allowed =
                |exit: usize| vertex_weight(coupling, flipped_vertex(vertex, entrance, exit)) > 0.0;
            let mut exits: Vec<usize> = (0..LEGS)
                .filter(|&exit| exit != entrance && allowed(exit))
                .collect();
            if exits.is_empty() {
                exits = (0..LEGS).filter(|&exit| allowed(exit)).collect();
            }
            if exits.is_empty() {
                // No scattering at all: bounce, the only move that leaves the
                // (already impossible) vertex in place.
                row[entrance] = 1.0;
            } else {
                let share = 1.0 / exits.len() as f64;
                for exit in exits {
                    row[exit] = share;
                }
            }
        }
        Self {
            coupling,
            vertex,
            probabilities,
        }
    }

    /// Bond strength the table was built for.
    pub const fn coupling(&self) -> f64 {
        self.coupling
    }

    /// Vertex state the table was built for.
    pub const fn vertex(&self) -> VertexState {
        self.vertex
    }

    /// Vertex weight `W(b, Sigma)` of AWT Eq. (8).
    pub fn weight(&self) -> f64 {
        vertex_weight(self.coupling, self.vertex)
    }

    /// Scattering probability `P_{kl}` of AWT Sec. IV.
    pub fn probability(&self, entrance: usize, exit: usize) -> f64 {
        self.probabilities[entrance][exit]
    }

    /// The unique exit of `entrance` when the table scatters deterministically.
    pub fn deterministic_exit(&self, entrance: usize) -> Option<usize> {
        let mut found = None;
        for (exit, &probability) in self.probabilities[entrance].iter().enumerate() {
            if probability <= 0.0 {
                continue;
            }
            if found.is_some() || (probability - 1.0).abs() > 1e-15 {
                return None;
            }
            found = Some(exit);
        }
        found
    }

    /// Bounce trace `sum_l P_{ll}`, the objective of AWT Eq. (29).
    pub fn bounce_probability(&self) -> f64 {
        (0..LEGS).map(|leg| self.probabilities[leg][leg]).sum()
    }

    /// Whether the bounce trace vanishes, i.e. the vertex is in the
    /// bounce-free region of AWT Sec. V A.
    pub fn bounce_free(&self) -> bool {
        self.bounce_probability().abs() < 1e-15
    }

    /// Worst violation of `0 <= P_{kl} <= 1`, AWT Eq. (26).
    pub fn max_range_error(&self) -> f64 {
        self.probabilities
            .iter()
            .flatten()
            .map(|&probability| (-probability).max(probability - 1.0).max(0.0))
            .fold(0.0_f64, f64::max)
    }

    /// Worst deviation of a column sum from one, AWT Eq. (27).
    pub fn max_column_sum_error(&self) -> f64 {
        self.probabilities
            .iter()
            .map(|row| (row.iter().sum::<f64>() - 1.0).abs())
            .fold(0.0_f64, f64::max)
    }

    /// Worst violation of the local detailed balance of AWT Eq. (12),
    /// `W(Sigma) P(Sigma, l -> k) = W(Sigma_bar) P(Sigma_bar, k -> l)`, with
    /// `Sigma_bar` the vertex after the scattering.
    ///
    /// At `S = 1/2` the worm weight `f` of Eq. (14) is one, so this is the
    /// relevant residual. The balance is only defined for vertices that occur
    /// in the operator string, i.e. for `W != 0`; the zero-weight table is a
    /// normalized extension with no state to balance against, and it reports
    /// zero.
    pub fn max_detailed_balance_error(&self) -> f64 {
        if self.weight() <= 0.0 {
            return 0.0;
        }
        let mut worst = 0.0_f64;
        for entrance in 0..LEGS {
            for exit in 0..LEGS {
                let forward = self.probabilities[entrance][exit];
                if forward <= 0.0 {
                    continue;
                }
                let landing = flipped_vertex(self.vertex, entrance, exit);
                let reverse = Self::build(self.coupling, landing);
                let residue = (forward - reverse.probability(exit, entrance)).abs();
                worst = worst.max(residue);
            }
        }
        worst
    }

    /// The two leg pairs that carry the loops through the vertex, sorted
    /// within each pair and listed in ascending order.
    ///
    /// For the weight-carrying vertices of the sampled model these are the
    /// turn pairs `(1, 2)` and `(3, 4)` in AWT's one-based numbering, i.e.
    /// `(0, 1)` and `(2, 3)` here, which are exactly the bond-in and bond-out
    /// segments of the loop decomposition in [`super::sampler`].
    ///
    /// # Panics
    ///
    /// Panics in debug builds when the vertex has zero weight, i.e. when there
    /// is no scattering to decompose.
    pub fn loop_pairs(&self) -> [(usize, usize); 2] {
        debug_assert!(
            self.weight() > 0.0,
            "the loop decomposition needs a vertex of non-zero weight"
        );
        let mut paired = [false; LEGS];
        let mut pairs = [(0, 1); 2];
        let mut next = 0;
        for entrance in 0..LEGS {
            if paired[entrance] {
                continue;
            }
            let exit = (0..LEGS)
                .filter(|&exit| exit != entrance && self.probabilities[entrance][exit] > 0.0)
                .min()
                .expect("a non-zero vertex has a non-bounce exit");
            pairs[next] = (entrance.min(exit), entrance.max(exit));
            next += 1;
            paired[entrance] = true;
            paired[exit] = true;
        }
        debug_assert_eq!(next, 2, "the scattering pairs all four legs");
        pairs
    }
}

/// Leg pairs that carry the loops through `vertex`, the support statement of
/// [`ScatteringMatrix::loop_pairs`] at unit coupling.
pub fn loop_pairs(vertex: VertexState) -> [(usize, usize); 2] {
    ScatteringMatrix::build(1.0, vertex).loop_pairs()
}
