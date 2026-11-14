//! Post-measurement conditioning for the Heisenberg SSE.
//!
//! For measurements diagonal in the `S^z` basis, the post-measurement
//! density matrix is `P_m rho P_m / Tr(P_m rho)` with `P_m` the product of
//! local projectors. The thermal SSE samples `rho`, so conditioning the spin
//! state at a fixed time slice on the outcomes gives exact post-measurement
//! expectations of diagonal observables ([`PostMeasurementHeisenberg`],
//! [`FrozenPostMeasurementHeisenberg`]).
//!
//! Non-diagonal measurements of the total spin on a bond,
//! `S_(jk)^2 = (S_j + S_k)^2`, need the generalized post-measurement SSE of
//! Baweja, Luitz & Garratt 2025 (PRX/DOI 10.1103/2tx2-7z18), Sec. III A
//! Eqs. (18)-(26). [`NonDiagonalPostMeasurementHeisenberg`] implements both
//! sign-free classes of Sec. III C: singlet outcomes on non-overlapping
//! nearest-neighbour bonds (item (a)) and triplet outcomes on non-overlapping
//! next-nearest-neighbour bonds (item (b)); see its documentation for the
//! operator string, the update kernels and the sign rule.
//!
//! The operator-string representation (propagation classes, measurement
//! vertices, their loop connections and the union-find building blocks) is
//! shared with [`super::weak_measurement`] and therefore `pub(super)`. The
//! finite-strength (weak) measurement sampler extends the projective vertex
//! catalog of Eqs. (20)-(22) by the `d = 0` coefficients of Eq. (31); it does
//! not change any projective weight or update.
//!
//! # Energy estimator
//!
//! [`NonDiagonalPostMeasurementHeisenberg::energy`] estimates the
//! post-measurement expectation value of Eq. (18) with `A = H`,
//! `Tr[P^s e^(-beta H) P^s H] / Z^s`, from the `S^z S^z` correlations of the
//! trace state. The measurement operators and `H` are SU(2) symmetric, so
//! `rho^s` keeps the weak SU(2) symmetry of the thermal state and
//! `<S_j . S_k>^s = 3 <S_j^z S_k^z>^s` (Baweja Sec. III A), hence
//!
//! `E^s = 3 J sum_b <S_i^z S_j^z>^s`,
//!
//! with every correlator evaluated at the `tau = 0` trace state as prescribed
//! by Eq. (26). The expansion-order value `-<n>/beta + J N_b/4` does *not*
//! estimate `E^s`; it estimates `-d ln Z^s / d beta`, and the two differ by
//! the position of the second projector relative to `H`. See
//! [`NonDiagonalPostMeasurementHeisenberg::beta_derivative_energy`].

use rand::{Rng, RngExt};

use crate::lattice::error::LatticeQmcError;

use super::model::SseHeisenbergModel;
use super::sampler::SseHeisenbergSampler;

/// Conditional (post-measurement) estimator on top of the thermal SSE.
#[derive(Debug, Clone)]
pub struct PostMeasurementHeisenberg {
    sampler: SseHeisenbergSampler,
    slice: usize,
    measured: Vec<(usize, i8)>,
}

impl PostMeasurementHeisenberg {
    /// Condition the spin state at `slice` on the given `(site, outcome)`
    /// pairs (`outcome` is `+1` or `-1`, i.e. `S^z = ±1/2`).
    pub fn new(
        model: SseHeisenbergModel,
        slice: usize,
        measured: Vec<(usize, i8)>,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        if slice >= model.slices() {
            return Err(LatticeQmcError::parameter(
                "slice",
                "must be below the number of operator slots",
            ));
        }
        if measured.is_empty() {
            return Err(LatticeQmcError::parameter(
                "measured",
                "at least one site must be measured",
            ));
        }
        let sites = model.sites();
        let mut seen = vec![false; sites];
        for &(site, outcome) in &measured {
            if site >= sites {
                return Err(LatticeQmcError::parameter(
                    "measured",
                    "site is outside the lattice",
                ));
            }
            if seen[site] {
                return Err(LatticeQmcError::parameter(
                    "measured",
                    "a site is measured more than once",
                ));
            }
            if outcome != 1 && outcome != -1 {
                return Err(LatticeQmcError::parameter("outcome", "must be +1 or -1"));
            }
            seen[site] = true;
        }
        let sampler = SseHeisenbergSampler::new(model, rng)?;
        Ok(Self {
            sampler,
            slice,
            measured,
        })
    }

    /// Underlying thermal sampler.
    pub const fn sampler(&self) -> &SseHeisenbergSampler {
        &self.sampler
    }

    /// Thermal probability of the conditioned measurement outcome.
    pub fn outcome_probability(
        &mut self,
        burn_in: usize,
        samples: usize,
        rng: &mut impl Rng,
    ) -> f64 {
        for _ in 0..burn_in {
            self.sampler.sweep(rng);
        }
        let mut matches = 0;
        for _ in 0..samples {
            self.sampler.sweep(rng);
            if self.matches() {
                matches += 1;
            }
        }
        matches as f64 / samples as f64
    }

    /// Conditional `S_a^z S_b^z` at the measurement slice for two unmeasured
    /// sites. Returns `None` if no sampled configuration matched the outcome.
    pub fn conditioned_correlation(
        &mut self,
        site_a: usize,
        site_b: usize,
        burn_in: usize,
        samples: usize,
        rng: &mut impl Rng,
    ) -> Result<Option<f64>, LatticeQmcError> {
        let sites = self.sampler.model().sites();
        if site_a >= sites || site_b >= sites {
            return Err(LatticeQmcError::parameter(
                "sites",
                "correlation sites are outside the lattice",
            ));
        }
        if self
            .measured
            .iter()
            .any(|&(site, _)| site == site_a || site == site_b)
        {
            return Err(LatticeQmcError::parameter(
                "sites",
                "correlation sites must not be measured",
            ));
        }
        for _ in 0..burn_in {
            self.sampler.sweep(rng);
        }
        let mut sum = 0.0;
        let mut count = 0;
        for _ in 0..samples {
            self.sampler.sweep(rng);
            if !self.matches() {
                continue;
            }
            let first = self.sampler.spin_at(self.slice, site_a) as f64;
            let second = self.sampler.spin_at(self.slice, site_b) as f64;
            sum += first * second;
            count += 1;
        }
        if count == 0 {
            Ok(None)
        } else {
            Ok(Some(sum / (4.0 * count as f64)))
        }
    }

    fn matches(&self) -> bool {
        self.measured
            .iter()
            .all(|&(site, outcome)| self.sampler.spin_at(self.slice, site) == outcome)
    }
}

/// Directly sampled diagonal post-measurement ensemble.
///
/// Instead of filtering thermal configurations, the measured trace spins are
/// frozen and the deterministic-loop update rejects flips that would change
/// them (Baweja, Luitz & Garratt 2025, Fig. 15). The measurement slice is the
/// `tau = 0` trace slice; imaginary-time translation invariance makes this
/// equivalent to measuring at any other slice.
#[derive(Debug, Clone)]
pub struct FrozenPostMeasurementHeisenberg {
    sampler: SseHeisenbergSampler,
    measured: Vec<(usize, i8)>,
}

impl FrozenPostMeasurementHeisenberg {
    /// Freeze the measured `S^z` outcomes at the trace slice.
    pub fn new(
        model: SseHeisenbergModel,
        measured: Vec<(usize, i8)>,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        if measured.is_empty() {
            return Err(LatticeQmcError::parameter(
                "measured",
                "at least one site must be measured",
            ));
        }
        let sampler = SseHeisenbergSampler::with_frozen(model, measured.clone(), rng)?;
        Ok(Self { sampler, measured })
    }

    /// Underlying frozen-loop sampler.
    pub const fn sampler(&self) -> &SseHeisenbergSampler {
        &self.sampler
    }

    /// Measured sites and frozen outcomes.
    pub fn measured(&self) -> &[(usize, i8)] {
        &self.measured
    }

    /// Conditional `S_a^z S_b^z` at the measurement slice.
    pub fn conditioned_correlation(
        &mut self,
        site_a: usize,
        site_b: usize,
        burn_in: usize,
        samples: usize,
        rng: &mut impl Rng,
    ) -> Result<f64, LatticeQmcError> {
        let sites = self.sampler.model().sites();
        if site_a >= sites || site_b >= sites {
            return Err(LatticeQmcError::parameter(
                "sites",
                "correlation sites are outside the lattice",
            ));
        }
        if self
            .measured
            .iter()
            .any(|&(site, _)| site == site_a || site == site_b)
        {
            return Err(LatticeQmcError::parameter(
                "sites",
                "correlation sites must not be measured",
            ));
        }
        for _ in 0..burn_in {
            self.sampler.sweep(rng);
        }
        let mut sum = 0.0;
        for _ in 0..samples {
            self.sampler.sweep(rng);
            sum +=
                f64::from(self.sampler.spin_at(0, site_a) * self.sampler.spin_at(0, site_b)) / 4.0;
        }
        Ok(sum / samples as f64)
    }

    /// Conditional `S_a^z` at the measurement slice.
    pub fn conditioned_magnetization(
        &mut self,
        site: usize,
        burn_in: usize,
        samples: usize,
        rng: &mut impl Rng,
    ) -> Result<f64, LatticeQmcError> {
        let sites = self.sampler.model().sites();
        if site >= sites {
            return Err(LatticeQmcError::parameter(
                "site",
                "site is outside the lattice",
            ));
        }
        if self.measured.iter().any(|&(measured, _)| measured == site) {
            return Err(LatticeQmcError::parameter(
                "site",
                "the magnetization site must not be measured",
            ));
        }
        for _ in 0..burn_in {
            self.sampler.sweep(rng);
        }
        let mut sum = 0.0;
        for _ in 0..samples {
            self.sampler.sweep(rng);
            sum += f64::from(self.sampler.spin_at(0, site)) / 2.0;
        }
        Ok(sum / samples as f64)
    }
}

/// Outcome `s_(jk)` of a projective measurement of the total spin on a bond.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BondOutcome {
    /// Singlet outcome, `s = 0`, `P^0 = 1/4 - S_j . S_k` (Baweja Eq. 7).
    ///
    /// Sign free on nearest-neighbour bonds of a bipartite graph, the class
    /// (a) of Baweja Sec. III C.
    Singlet,
    /// Triplet outcome, `s = 1`, `P^1 = 3/4 + S_j . S_k` (Baweja Eq. 8).
    ///
    /// Sign free on next-nearest-neighbour bonds, i.e. bonds whose endpoints
    /// lie on the same sublattice, the class (b) of Baweja Sec. III C. On such
    /// a bond the exchange hop of `O_2^1` does not change the staggered
    /// magnetization, so the parity constraint only forces the number of
    /// Hamiltonian exchange operators to be even and every weight of
    /// `C_a^H C_b^1 C_c^1` is positive.
    Triplet,
}

/// One operator type `O_d^s` of the decomposition of a bond projector,
/// Baweja Eqs. (20)-(22).
///
/// * [`Self::Identity`] is `O_0^1 = 1` (triplet outcomes only). It acts on
///   either spin orientation and does not touch the propagated state, so in the
///   deterministic-loop decomposition its legs pass straight through
///   (`in_j--out_j`, `in_k--out_k`, Fig. 4 lower row).
/// * [`Self::Diagonal`] is `O_1^s = 1/2 + 2 S_j^z S_k^z` on a triplet outcome
///   and `O_1^0 = 1/2 - 2 S_j^z S_k^z` on a singlet outcome. It annihilates an
///   antiparallel pair for a triplet and a parallel pair for a singlet, and it
///   does not change the pair.
/// * [`Self::Swap`] is `O_2^s = S_j^+ S_k^- + S_j^- S_k^+`. It annihilates a
///   parallel pair and exchanges an antiparallel one.
///
/// The two non-identity types are the operators that the loop update toggles,
/// so they share the same connection; it is equal-time for a singlet outcome
/// and crossed for a triplet outcome, see [`Connection`] for why.
///
/// Every coefficient in Eq. (20) is `1/2` in the rotated basis used by the
/// sampler, so for a fixed Hamiltonian string all assignments of types to the
/// measurement vertices have the same weight. The `d = 1 <-> d = 2` moves are
/// the off-diagonal loop update of [`NonDiagonalPostMeasurementHeisenberg`];
/// the `d = 0 <-> d = 1` moves are its local diagonal update of the
/// measurement strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Propagation {
    Identity,
    Diagonal,
    Swap,
}

pub(super) const fn toggled(propagation: Propagation) -> Propagation {
    match propagation {
        Propagation::Identity => Propagation::Identity,
        Propagation::Diagonal => Propagation::Swap,
        Propagation::Swap => Propagation::Diagonal,
    }
}

/// How a measurement vertex is connected in the deterministic-loop
/// decomposition of `P_b H P_c` (Baweja Appendix A and Fig. 4).
///
/// The four legs of a vertex are the two states entering it (`in_j`, `in_k`)
/// and the two states leaving it (`out_j`, `out_k`). A vertex that does not
/// change the pair (`O_0^1`, `O_1^s`) keeps `out == in`; a swap vertex has
/// `out == swap(in)`, i.e. `out_j = in_k` and `out_k = in_j`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Connection {
    /// `in_j -- in_k` and `out_j -- out_k`: the legs are joined at equal
    /// imaginary time. Used by the singlet operators `O_1^0`, `O_2^0`, whose
    /// both operator types act on an antiparallel pair, so flipping one of the
    /// two pairs only toggles `O_1 <-> O_2`.
    Horizontal,
    /// `in_j -- out_j` and `in_k -- out_k`: each site propagates straight
    /// through, the reading of the identity `O_0^1` (Fig. 4, lower row). The
    /// operator type is unchanged, but the orientation class of the measured
    /// pair flips when exactly one of the two site loops is flipped, which is
    /// what samples the two-fold spin orientation of a triplet.
    Vertical,
    /// `in_j -- out_k` and `in_k -- out_j`: the loop follows the action of the
    /// operator. Used by the triplet operators `O_1^1`, `O_2^1`: since `O_1^1`
    /// acts on a parallel pair and `O_2^1` on an antiparallel one, flipping one
    /// of the two pairs changes the orientation class *and* the operator type,
    /// so `O_1 <-> O_2` is an allowed move (with an equal-time connection it
    /// never is).
    Crossed,
}

/// Connection of a measurement vertex, determined by its operator type.
pub(super) const fn connection(outcome: BondOutcome, propagation: Propagation) -> Connection {
    match propagation {
        Propagation::Identity => Connection::Vertical,
        Propagation::Diagonal | Propagation::Swap => match outcome {
            BondOutcome::Singlet => Connection::Horizontal,
            BondOutcome::Triplet => Connection::Crossed,
        },
    }
}

/// Whether a measurement vertex of this type is connected at equal imaginary
/// time (`O_1`, `O_2`) and therefore toggles its operator type under a loop
/// flip; the identity `O_0^1` passes straight through and never toggles.
pub(super) const fn toggles(connection: Connection) -> bool {
    !matches!(connection, Connection::Vertical)
}

/// Starting operator type of the two measurement strings (Baweja Sec. III C):
/// `O_1` for singlet outcomes, `O_0` (identity) for triplet outcomes.
const fn initial_propagation(outcome: BondOutcome) -> Propagation {
    match outcome {
        BondOutcome::Singlet => Propagation::Diagonal,
        BondOutcome::Triplet => Propagation::Identity,
    }
}

/// One measured bond together with the propagation class carried by each of
/// the two measurement strings (`P_c` and `P_b` of Baweja Eq. (25)).
#[derive(Debug, Clone, Copy)]
pub(super) struct MeasuredBond {
    pub(super) source: usize,
    pub(super) target: usize,
    pub(super) outcome: BondOutcome,
    /// Propagation class in the right (`P_c`) string, applied to the trace
    /// state.
    pub(super) right: Propagation,
    /// Propagation class in the left (`P_b`) string, which must restore the
    /// trace state.
    pub(super) left: Propagation,
}

impl MeasuredBond {
    pub(super) const fn propagation(self, side: MeasurementSide) -> Propagation {
        match side {
            MeasurementSide::Right => self.right,
            MeasurementSide::Left => self.left,
        }
    }

    pub(super) fn set_propagation(&mut self, side: MeasurementSide, propagation: Propagation) {
        match side {
            MeasurementSide::Right => self.right = propagation,
            MeasurementSide::Left => self.left = propagation,
        }
    }
}

/// Which of the two measurement strings a bond operator belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MeasurementSide {
    /// `P_c`: acts on the trace state and produces the first propagated state.
    Right,
    /// `P_b`: acts after the Hamiltonian string and must restore the trace.
    Left,
}

/// One slot of the Hamiltonian operator string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HamiltonianOperator {
    Null,
    Diagonal { bond: usize },
    Exchange { bond: usize },
}

impl HamiltonianOperator {
    pub(super) const fn bond(self) -> Option<usize> {
        match self {
            Self::Null => None,
            Self::Diagonal { bond } | Self::Exchange { bond } => Some(bond),
        }
    }

    pub(super) const fn toggled(self) -> Self {
        match self {
            Self::Null => Self::Null,
            Self::Diagonal { bond } => Self::Exchange { bond },
            Self::Exchange { bond } => Self::Diagonal { bond },
        }
    }
}

/// Sign-free post-measurement SSE for total-spin measurements on bonds.
///
/// The sampled partition function is
///
/// `Z^s = Tr[P^s e^{-beta H} P^s]`,
/// `P^s = prod_((jk) in B) P_(jk)^(s_(jk))`,
///
/// (Baweja, Luitz & Garratt 2025, Eqs. (18)-(19)) with each projector expanded
/// in the local operators of Eqs. (20)-(22). The operator string is
///
/// `alpha -> P_c -> H string -> P_b -> alpha`,
///
/// i.e. the two copies of the measurement string sit at the `tau = 0`
/// measurement slice and the Hamiltonian string (fixed length `slices`)
/// propagates between them (Fig. 3; Eq. (25)). Diagonal observables are
/// evaluated in the trace state `|alpha>`, which is the `p = 0` slice of
/// Eq. (26).
///
/// # Supported classes
///
/// The two sign-free classes of Sec. III C are implemented.
///
/// * *Class (a)*, singlet outcomes on non-overlapping nearest-neighbour bonds:
///   the total number of type-2 operators in `P_b H P_c` is even for every
///   allowed configuration, because each type-2 operator of the measurement
///   strings and of the (bipartite) Hamiltonian string moves an up spin
///   between sublattices. Hence every weight of `C_a^H C_b^s C_c^s`
///   (Eqs. 15, 23) is positive.
/// * *Class (b)*, triplet outcomes on non-overlapping next-nearest-neighbour
///   bonds, i.e. bonds whose endpoints share a sublattice: the `O_2^1` hops of
///   the measurement strings connect sites of the same sublattice and
///   therefore do not change the staggered magnetization, while the `O_2^1`
///   coefficient of Eq. (23) carries no sign. The parity condition of
///   Eq. (25)'s matrix element therefore only forces the number of
///   Hamiltonian type-2 operators to be even, and again every weight is
///   positive. [`Self::average_sign`] records the parity
///   `(-1)^(L_2^H + L_2^b + L_2^c)` of the singlet strings as a diagnostic;
///   it is exactly `+1` for both classes.
///
/// Triplet outcomes on nearest-neighbour bonds and singlet outcomes on
/// next-nearest-neighbour bonds are sign problematic and are rejected at
/// construction.
///
/// # Update
///
/// The Hamiltonian string is sampled by the diagonal update of Eq. (15). The
/// two measurement strings carry one operator `O_d^s` per measured bond
/// (Eq. 24) and are sampled by the two updates of Sec. III C:
///
/// * a local *diagonal* update of the measurement strings, which exchanges
///   `O_0^1 <-> O_1^1` on a parallel triplet pair. Both operators act as the
///   identity there and have coefficient `1/2` in Eq. (20), so the move is a
///   Gibbs resampling of the vertex type and is always accepted. This is the
///   `d = 0 <-> d = 1` update of Baweja Sec. III C item (b); it is the only
///   move that changes the operator type of one measurement string
///   independently of the other, which is what makes the two strings
///   independent; and
/// * a deterministic-loop *off-diagonal* update of the whole
///   `P_b H P_c` string (Baweja Appendix A, Fig. 4), which toggles
///   `O_1 <-> O_2` at the non-identity measurement vertices and
///   `Diagonal <-> Exchange` at the Hamiltonian vertices. The connection is
///   chosen per vertex from its operator type ([`Connection`]): the identity
///   `O_0^1` passes straight through, the singlet operators connect at equal
///   imaginary time, and the triplet operators connect input to output
///   (`in_j--out_k`, `in_k--out_j`). The last rule matters: because `O_1^1`
///   acts on a parallel pair while `O_2^1` acts on an antiparallel one, only a
///   connection that follows the action of the operator makes
///   `O_1 <-> O_2` an allowed move, and the singlet loop update of class (a)
///   is unchanged.
///
/// All coefficients of the two measurement strings are `1/2` in the rotated
/// basis, so every allowed type assignment of a fixed Hamiltonian string has
/// the same weight and the loop update accepts every allowed flip. The
/// equality of the diagonal and off-diagonal weights is also what makes the
/// loop update satisfy detailed balance (Baweja Sec. III C).
#[derive(Debug, Clone)]
pub struct NonDiagonalPostMeasurementHeisenberg {
    model: SseHeisenbergModel,
    measured: Vec<MeasuredBond>,
    hamiltonian: Vec<HamiltonianOperator>,
    /// Propagated spin states. Row `0` is the trace state, i.e. the
    /// `tau = 0` measurement slice; row `k + 1` is the state entering
    /// Hamiltonian slot `k` and row `slices + 1` is the state entering `P_b`.
    spins: Vec<Vec<i8>>,
    /// Whether at least one measured bond has a triplet outcome, i.e. whether
    /// the vertical kernel is required.
    has_triplet: bool,
    diagonal_proposed: u64,
    diagonal_accepted: u64,
    loop_proposed: u64,
    loop_accepted: u64,
    loops_visited: u64,
    loops_flipped: u64,
    sign_sum: f64,
    sign_samples: u64,
    // Reused scratch buffers: a sweep performs no heap allocation.
    parent: Vec<usize>,
    root: Vec<usize>,
    flip: Vec<bool>,
    decided: Vec<bool>,
    mask: Vec<bool>,
    row_buffer: Vec<i8>,
    check: Vec<Vec<i8>>,
}

impl NonDiagonalPostMeasurementHeisenberg {
    /// Build the sampler for a fixed set of measured bonds and outcomes.
    ///
    /// `measured` lists `((j, k), outcome)` pairs; the pairs must not share a
    /// site. Singlet outcomes require `(j, k)` to be a nearest-neighbour bond
    /// of the model graph, triplet outcomes require the two endpoints to lie
    /// on the same sublattice, i.e. to be next-nearest neighbours. The initial
    /// configuration is a random spin state with every singlet pair forced
    /// into an antiparallel pair. Both measurement strings start from the
    /// operator type of Baweja Sec. III C: `O_1` for singlets and `O_0`
    /// (identity) for triplets.
    pub fn new(
        model: SseHeisenbergModel,
        measured: Vec<((usize, usize), BondOutcome)>,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        if measured.is_empty() {
            return Err(LatticeQmcError::parameter(
                "measured",
                "at least one bond must be measured",
            ));
        }
        let sites = model.sites();
        let mut used = vec![false; sites];
        let mut bonds = Vec::with_capacity(measured.len());
        let mut has_triplet = false;
        for &((source, target), outcome) in &measured {
            if source >= sites || target >= sites {
                return Err(LatticeQmcError::parameter(
                    "measured",
                    "bond endpoint is outside the lattice",
                ));
            }
            if source == target {
                return Err(LatticeQmcError::parameter(
                    "measured",
                    "a measured bond needs two distinct sites",
                ));
            }
            if used[source] || used[target] {
                return Err(LatticeQmcError::parameter(
                    "measured",
                    "measured bonds must not overlap",
                ));
            }
            match outcome {
                BondOutcome::Singlet => {
                    if !is_nearest_neighbor(&model, source, target) {
                        return Err(LatticeQmcError::parameter(
                            "measured",
                            "singlet outcomes are only sign-free on nearest-neighbour \
                             bonds of the model graph",
                        ));
                    }
                }
                BondOutcome::Triplet => {
                    if is_nearest_neighbor(&model, source, target) {
                        return Err(LatticeQmcError::parameter(
                            "outcome",
                            "a triplet outcome is only sign-free on next-nearest-neighbour \
                             bonds; a nearest-neighbour triplet mixes sublattices and \
                             generates a sign problem (Baweja, Luitz & Garratt 2025, \
                             Sec. III C)",
                        ));
                    }
                    if model.color(source) != model.color(target) {
                        return Err(LatticeQmcError::parameter(
                            "measured",
                            "triplet outcomes need a bond whose endpoints share a \
                             sublattice, so that an O_2 hop does not change the staggered \
                             magnetization",
                        ));
                    }
                    has_triplet = true;
                }
            }
            used[source] = true;
            used[target] = true;
            bonds.push(MeasuredBond {
                source,
                target,
                outcome,
                // Baweja Sec. III C: the singlet strings start from `O_1`
                // operators, the triplet strings from `O_0` identities.
                right: initial_propagation(outcome),
                left: initial_propagation(outcome),
            });
        }

        let slices = model.slices();
        let rows = slices + 2;
        let mut trace: Vec<i8> = (0..sites)
            .map(|_| if rng.random::<bool>() { 1 } else { -1 })
            .collect();
        for bond in &bonds {
            // A singlet projector annihilates the parallel pair, so the
            // measurement slice only carries antiparallel singlet pairs. The
            // triplet operators all accept either orientation.
            if bond.outcome == BondOutcome::Singlet {
                trace[bond.target] = -trace[bond.source];
            }
        }
        Ok(Self {
            measured: bonds,
            hamiltonian: vec![HamiltonianOperator::Null; slices],
            spins: vec![trace; rows],
            has_triplet,
            model,
            diagonal_proposed: 0,
            diagonal_accepted: 0,
            loop_proposed: 0,
            loop_accepted: 0,
            loops_visited: 0,
            loops_flipped: 0,
            sign_sum: 0.0,
            sign_samples: 0,
            parent: vec![0; rows * sites],
            root: vec![0; rows * sites],
            flip: vec![false; rows * sites],
            decided: vec![false; rows * sites],
            mask: vec![false; sites],
            row_buffer: vec![0; sites],
            check: vec![vec![0; sites]; rows],
        })
    }

    /// Underlying model.
    pub const fn model(&self) -> &SseHeisenbergModel {
        &self.model
    }

    /// Measured bonds and outcomes.
    pub fn measured_bonds(&self) -> Vec<((usize, usize), BondOutcome)> {
        self.measured
            .iter()
            .map(|bond| ((bond.source, bond.target), bond.outcome))
            .collect()
    }

    /// Expansion order `n` of the Hamiltonian string.
    pub fn order(&self) -> usize {
        self.hamiltonian
            .iter()
            .filter(|operator| !matches!(operator, HamiltonianOperator::Null))
            .count()
    }

    /// Post-measurement energy `Tr[P^s e^(-beta H) P^s H] / Z^s`, i.e.
    /// Eq. (18) with `A = H`.
    ///
    /// The measurement operators and `H` are SU(2) symmetric, so `rho^s`
    /// inherits the weak SU(2) symmetry of the thermal state and
    /// `<S_j . S_k>^s = 3 <S_j^z S_k^z>^s` (Baweja Sec. III A). The estimator
    /// is therefore
    ///
    /// `3 J sum_b <S_i^z S_j^z>^s`,
    ///
    /// with every `S^z S^z` correlator taken from the trace state `|alpha>`,
    /// the `tau = 0` measurement slice at which Eq. (26) places diagonal
    /// observables. Measured bonds contribute exactly their projector
    /// eigenvalue at that slice (`-3 J/4` for a singlet, `J/4` per bond for a
    /// triplet), because the singlet pair is always antiparallel and the
    /// triplet pair is parallel with probability `2/3`.
    ///
    /// This is *not* the same quantity as
    /// [`Self::beta_derivative_energy`]: the two differ whenever the measured
    /// projectors do not commute with the placement of the energy insertion,
    /// and only the correlation estimator reproduces Eq. (18).
    pub fn energy(&self) -> f64 {
        trace_state_energy(&self.model, &self.spins[0])
    }

    /// `-d ln Z^s / d beta = -<n>/beta + J N_b/4`, the energy conjugate to the
    /// inverse temperature of the sampled partition function
    /// `Z^s = Tr[P^s e^(-beta H) P^s]`.
    ///
    /// The standard SSE identity `-<n>/beta + J N_b/4 = <H>` holds for the
    /// *thermal* state because the energy insertion and the density matrix
    /// share the same trace. For a post-measurement ensemble the derivative of
    /// the partition function inserts `H` between the two measurement strings,
    ///
    /// ```text
    /// -d ln Z^s / d beta = Tr[P^s H e^(-beta H)] / Z^s,
    /// <H>^s (Eq. 18)     = Tr[P^s e^(-beta H) P^s H] / Z^s
    ///                    = Tr[P^s H P^s e^(-beta H)] / Z^s,
    /// ```
    ///
    /// so the two agree only when `P^s` commutes with `H` on the contributing
    /// subspace. For a single measured bond they differ by an `O(1)` amount:
    /// on the middle bond of the open four-site chain `P^0 H P^0 = -3J/4 P^0`
    /// gives `<H>^0 = -3J/4` for every `beta`, while the derivative is
    /// `-1.2078` at `beta = 2` (exact ED).
    ///
    /// The estimator is nevertheless exact for its own quantity, which makes
    /// it a sharp check of the operator-string weights: the sampled value can
    /// be compared with a finite difference of the exact partition function
    /// `Tr[P^s e^(-beta H) P^s]`.
    pub fn beta_derivative_energy(&self) -> f64 {
        -(self.order() as f64) / self.model.beta() + self.model.energy_shift()
    }

    /// Acceptance rate of the Hamiltonian diagonal update.
    pub fn acceptance(&self) -> f64 {
        if self.diagonal_proposed == 0 {
            0.0
        } else {
            self.diagonal_accepted as f64 / self.diagonal_proposed as f64
        }
    }

    /// Fraction of loop updates that produced a valid configuration.
    pub fn loop_acceptance(&self) -> f64 {
        if self.loop_proposed == 0 {
            0.0
        } else {
            self.loop_accepted as f64 / self.loop_proposed as f64
        }
    }

    /// Fraction of constructed loops that were flipped (should be `1/2`).
    pub fn loop_flip_rate(&self) -> f64 {
        if self.loops_visited == 0 {
            0.0
        } else {
            self.loops_flipped as f64 / self.loops_visited as f64
        }
    }

    /// Mean sign `(-1)^(L_2^H + L_2^b + L_2^c)` of the sampled configurations.
    ///
    /// Both supported classes are sign free, so this is `+1` for every
    /// configuration and the estimate is exactly `1.0`; a value below one
    /// would indicate a sign problem (or a bug in the operator string). The
    /// `O_2^1` hops of a triplet measurement string connect sites of the same
    /// sublattice and carry no coefficient sign, so they are excluded from the
    /// parity.
    pub fn average_sign(&self) -> f64 {
        if self.sign_samples == 0 {
            1.0
        } else {
            self.sign_sum / self.sign_samples as f64
        }
    }

    /// Number of configurations contributing to [`Self::average_sign`].
    pub fn sign_samples(&self) -> u64 {
        self.sign_samples
    }

    /// Sign `(-1)^(L_2^H + L_2^b + L_2^c)` of the current configuration.
    pub fn configuration_sign(&self) -> f64 {
        let mut parity = 0usize;
        for operator in &self.hamiltonian {
            if matches!(operator, HamiltonianOperator::Exchange { .. }) {
                parity += 1;
            }
        }
        for bond in &self.measured {
            if bond.outcome != BondOutcome::Singlet {
                continue;
            }
            if bond.right == Propagation::Swap {
                parity += 1;
            }
            if bond.left == Propagation::Swap {
                parity += 1;
            }
        }
        if parity.is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    }

    /// Spin at one propagated state row and site (`+1` or `-1`, i.e.
    /// `S^z = ±1/2`). Row `0` is the measurement slice.
    pub fn spin_at(&self, row: usize, site: usize) -> i8 {
        self.spins[row][site]
    }

    /// Spin at the measurement (`tau = 0`) slice.
    pub fn measurement_slice_spin(&self, site: usize) -> i8 {
        self.spins[0][site]
    }

    /// Equal-time `S_a^z S_b^z` in the measurement slice (units of `1/4`).
    pub fn measurement_slice_correlation(&self, site_a: usize, site_b: usize) -> f64 {
        f64::from(self.spins[0][site_a] * self.spins[0][site_b]) / 4.0
    }

    /// One sweep: Hamiltonian diagonal update, the local diagonal update of the
    /// measurement strings (triplet outcomes only) and the deterministic-loop
    /// off-diagonal update of the full measurement/Hamiltonian string.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        self.diagonal_update(rng);
        if self.has_triplet {
            self.measurement_diagonal_update(rng);
        }
        self.loop_update(rng);
        self.sign_sum += self.configuration_sign();
        self.sign_samples += 1;
    }

    /// Post-measurement `S_a^z S_b^z` at the measurement slice for two
    /// unmeasured sites (Baweja Eq. (26)).
    ///
    /// The estimator is evaluated in the trace state `|alpha>` between the two
    /// measurement strings, which is the only imaginary-time slice that is
    /// unaffected by the explicit breaking of time-translation symmetry.
    pub fn conditioned_correlation(
        &mut self,
        site_a: usize,
        site_b: usize,
        burn_in: usize,
        samples: usize,
        rng: &mut impl Rng,
    ) -> Result<f64, LatticeQmcError> {
        self.check_correlation_sites(site_a, site_b)?;
        for _ in 0..burn_in {
            self.sweep(rng);
        }
        let mut sum = 0.0;
        for _ in 0..samples {
            self.sweep(rng);
            sum += self.measurement_slice_correlation(site_a, site_b);
        }
        Ok(sum / samples as f64)
    }

    /// Post-measurement `S_a . S_b` for two unmeasured sites.
    ///
    /// The measurement operators are SU(2) symmetric and so is `H`, hence
    /// `rho^s` keeps the weak SU(2) symmetry of the thermal state and
    /// `S_a . S_b = 3 S_a^z S_b^z` (Baweja Sec. III A). The estimator is
    /// therefore three times [`Self::conditioned_correlation`].
    pub fn conditioned_spin_correlation(
        &mut self,
        site_a: usize,
        site_b: usize,
        burn_in: usize,
        samples: usize,
        rng: &mut impl Rng,
    ) -> Result<f64, LatticeQmcError> {
        Ok(3.0 * self.conditioned_correlation(site_a, site_b, burn_in, samples, rng)?)
    }

    /// Post-measurement `S_a^z` at the measurement slice for an unmeasured
    /// site.
    pub fn conditioned_magnetization(
        &mut self,
        site: usize,
        burn_in: usize,
        samples: usize,
        rng: &mut impl Rng,
    ) -> Result<f64, LatticeQmcError> {
        let sites = self.model.sites();
        if site >= sites {
            return Err(LatticeQmcError::parameter(
                "site",
                "site is outside the lattice",
            ));
        }
        if self
            .measured
            .iter()
            .any(|bond| bond.source == site || bond.target == site)
        {
            return Err(LatticeQmcError::parameter(
                "site",
                "the magnetization site must not be measured",
            ));
        }
        for _ in 0..burn_in {
            self.sweep(rng);
        }
        let mut sum = 0.0;
        for _ in 0..samples {
            self.sweep(rng);
            sum += f64::from(self.spins[0][site]) / 2.0;
        }
        Ok(sum / samples as f64)
    }

    fn check_correlation_sites(&self, site_a: usize, site_b: usize) -> Result<(), LatticeQmcError> {
        let sites = self.model.sites();
        if site_a >= sites || site_b >= sites {
            return Err(LatticeQmcError::parameter(
                "sites",
                "correlation sites are outside the lattice",
            ));
        }
        if site_a == site_b {
            return Err(LatticeQmcError::parameter(
                "sites",
                "correlation sites must be distinct",
            ));
        }
        if self
            .measured
            .iter()
            .any(|bond| bond.source == site_a || bond.target == site_a)
            || self
                .measured
                .iter()
                .any(|bond| bond.source == site_b || bond.target == site_b)
        {
            return Err(LatticeQmcError::parameter(
                "sites",
                "correlation sites must not be measured",
            ));
        }
        Ok(())
    }

    fn diagonal_update(&mut self, rng: &mut impl Rng) {
        let slices = self.model.slices();
        let bonds = self.model.bonds();
        let beta = self.model.beta();
        let weight_sum = self.model.diagonal_weight_sum();
        let mut order = self.order();
        for slot in 0..slices {
            // Hamiltonian slot `slot` acts between rows `slot + 1` and
            // `slot + 2`, so the state entering it is `spins[slot + 1]`.
            let row = slot + 1;
            match self.hamiltonian[slot] {
                HamiltonianOperator::Null => {
                    self.diagonal_proposed += 1;
                    let insertion = (beta * weight_sum / (slices - order) as f64).min(1.0);
                    if rng.random::<f64>() >= insertion {
                        continue;
                    }
                    let bond = rng.random_range(0..bonds);
                    let edge = self.model.graph().edge(bond);
                    if self.spins[row][edge.source] != self.spins[row][edge.target] {
                        self.hamiltonian[slot] = HamiltonianOperator::Diagonal { bond };
                        order += 1;
                        self.diagonal_accepted += 1;
                    }
                }
                HamiltonianOperator::Diagonal { .. } => {
                    self.diagonal_proposed += 1;
                    let removal = ((slices - order + 1) as f64 / (beta * weight_sum)).min(1.0);
                    if rng.random::<f64>() < removal {
                        self.hamiltonian[slot] = HamiltonianOperator::Null;
                        order -= 1;
                        self.diagonal_accepted += 1;
                    }
                }
                HamiltonianOperator::Exchange { .. } => {}
            }
        }
    }

    /// Local diagonal update of the two measurement strings: the
    /// `d = 0 <-> d = 1` update of Baweja Sec. III C item (b).
    ///
    /// On a parallel pair the triplet operators `O_0^1 = 1` and
    /// `O_1^1 = 1/2 + 2 S_j^z S_k^z` both have matrix element one and
    /// coefficient `1/2` (Eqs. 20, 22), so resampling the vertex type
    /// uniformly is a Gibbs update of the operator string. On an
    /// antiparallel pair `O_1^1` annihilates the configuration and the vertex
    /// is `O_0^1` or `O_2^1`; that choice is made by the off-diagonal loop
    /// update. Singlet outcomes have no type-0 operator and are skipped, so
    /// the class (a) algorithm is unchanged.
    fn measurement_diagonal_update(&mut self, rng: &mut impl Rng) {
        let last = self.spins.len() - 1;
        for index in 0..self.measured.len() {
            if self.measured[index].outcome != BondOutcome::Triplet {
                continue;
            }
            let source = self.measured[index].source;
            let target = self.measured[index].target;
            for (side, row) in [(MeasurementSide::Right, 0), (MeasurementSide::Left, last)] {
                if self.spins[row][source] != self.spins[row][target] {
                    continue;
                }
                let next = if rng.random::<bool>() {
                    Propagation::Diagonal
                } else {
                    Propagation::Identity
                };
                self.measured[index].set_propagation(side, next);
            }
        }
    }

    /// Deterministic-loop decomposition of `P_b H P_c` (Baweja Appendix A).
    ///
    /// The connection rules of the Hamiltonian vertices are the ones of
    /// [`SseHeisenbergSampler`]: a non-identity operator pairs its two input
    /// legs and its two output legs, and every other site propagates straight
    /// through. Each measurement vertex is connected according to its own
    /// operator type ([`connection`]): the identity `O_0^1` passes straight
    /// through and `O_1^s`, `O_2^s` connect at equal imaginary time
    /// (Fig. 4). Because the `O_1 <-> O_2` toggle keeps the connection type,
    /// the partition of the nodes into loops does not depend on the operator
    /// types that the loop update changes.
    fn build_loops(&mut self) {
        let rows = self.spins.len();
        let sites = self.model.sites();
        let nodes = rows * sites;
        debug_assert_eq!(self.parent.len(), nodes);
        for (node, slot) in self.parent.iter_mut().enumerate() {
            *slot = node;
        }
        for row in 0..rows {
            let next = (row + 1) % rows;
            if row == 0 {
                union_measurement_string(
                    &mut self.parent,
                    &self.measured,
                    &mut self.mask,
                    row,
                    next,
                    MeasurementSide::Right,
                );
            } else if row == rows - 1 {
                union_measurement_string(
                    &mut self.parent,
                    &self.measured,
                    &mut self.mask,
                    row,
                    next,
                    MeasurementSide::Left,
                );
            } else {
                match self.hamiltonian[row - 1] {
                    HamiltonianOperator::Null => {
                        for site in 0..sites {
                            union(&mut self.parent, row * sites + site, next * sites + site);
                        }
                    }
                    HamiltonianOperator::Diagonal { bond }
                    | HamiltonianOperator::Exchange { bond } => {
                        let edge = self.model.graph().edge(bond);
                        for site in 0..sites {
                            if site != edge.source && site != edge.target {
                                union(&mut self.parent, row * sites + site, next * sites + site);
                            }
                        }
                        union(
                            &mut self.parent,
                            row * sites + edge.source,
                            row * sites + edge.target,
                        );
                        union(
                            &mut self.parent,
                            next * sites + edge.source,
                            next * sites + edge.target,
                        );
                    }
                }
            }
        }
        for (node, slot) in self.root.iter_mut().enumerate() {
            *slot = find(&mut self.parent, node);
        }
    }

    fn loop_update(&mut self, rng: &mut impl Rng) {
        self.build_loops();
        let rows = self.spins.len();
        let sites = self.model.sites();
        let nodes = rows * sites;
        self.decided.fill(false);
        for node in 0..nodes {
            let root = self.root[node];
            if !self.decided[root] {
                self.decided[root] = true;
                let flip = rng.random::<bool>();
                self.flip[root] = flip;
                self.loops_visited += 1;
                if flip {
                    self.loops_flipped += 1;
                }
            }
        }
        self.apply_flips();
        // All weights of `C_a^H C_b^s C_c^s` with a fixed Hamiltonian string
        // are equal (Baweja Sec. III C), so a symmetric loop flip is accepted
        // exactly when every vertex stays allowed.
        let accepted = self.recompute() && self.check == self.spins;
        self.loop_proposed += 1;
        if accepted {
            self.loop_accepted += 1;
        } else {
            // The flip pattern is an involution, so re-applying it restores the
            // previous configuration exactly.
            self.apply_flips();
        }
    }

    /// Flip every loop that was selected, toggling the operator types of the
    /// Hamiltonian vertices and of the non-identity measurement vertices whose
    /// input and output legs end up in differently flipped loops.
    ///
    /// The flip pattern is an involution, so calling this twice restores the
    /// previous configuration (including the operator types).
    fn apply_flips(&mut self) {
        let rows = self.spins.len();
        let sites = self.model.sites();
        for row in 0..rows {
            for site in 0..sites {
                if self.flip[self.root[row * sites + site]] {
                    self.spins[row][site] = -self.spins[row][site];
                }
            }
        }
        for slot in 0..self.model.slices() {
            let Some(bond) = self.hamiltonian[slot].bond() else {
                continue;
            };
            let edge = self.model.graph().edge(bond);
            let input = slot + 1;
            let output = slot + 2;
            if self.flip[self.root[input * sites + edge.source]]
                ^ self.flip[self.root[output * sites + edge.source]]
            {
                self.hamiltonian[slot] = self.hamiltonian[slot].toggled();
            }
        }
        let last = rows - 1;
        for index in 0..self.measured.len() {
            let source = self.measured[index].source;
            // `P_c` acts from row 0 to row 1, `P_b` from row `last` back to
            // row 0. Only the non-identity vertices (`O_1`, `O_2`) toggle their
            // operator type; the identity `O_0` connects straight through and
            // is left alone.
            let right = self.measured[index].propagation(MeasurementSide::Right);
            if toggles(connection(self.measured[index].outcome, right))
                && self.flip[self.root[source]] ^ self.flip[self.root[sites + source]]
            {
                self.measured[index].set_propagation(MeasurementSide::Right, toggled(right));
            }
            let left = self.measured[index].propagation(MeasurementSide::Left);
            if toggles(connection(self.measured[index].outcome, left))
                && self.flip[self.root[last * sites + source]] ^ self.flip[self.root[source]]
            {
                self.measured[index].set_propagation(MeasurementSide::Left, toggled(left));
            }
        }
    }

    /// Propagate the trace state through `P_c`, the Hamiltonian string and
    /// `P_b` into [`Self::check`], returning whether the string closes back
    /// onto the trace state.
    fn recompute(&mut self) -> bool {
        let rows = self.spins.len();
        self.check[0].copy_from_slice(&self.spins[0]);
        self.row_buffer.copy_from_slice(&self.check[0]);
        if !apply_measurement_string(
            &self.measured,
            MeasurementSide::Right,
            &self.row_buffer,
            &mut self.check[1],
        ) {
            return false;
        }
        for slot in 0..self.model.slices() {
            let input = slot + 1;
            let output = slot + 2;
            let (head, tail) = self.check.split_at_mut(output);
            tail[0].copy_from_slice(&head[input]);
            match self.hamiltonian[slot] {
                HamiltonianOperator::Null => {}
                HamiltonianOperator::Diagonal { bond } | HamiltonianOperator::Exchange { bond } => {
                    let edge = self.model.graph().edge(bond);
                    if self.check[input][edge.source] == self.check[input][edge.target] {
                        return false;
                    }
                    if matches!(self.hamiltonian[slot], HamiltonianOperator::Exchange { .. }) {
                        self.check[output].swap(edge.source, edge.target);
                    }
                }
            }
        }
        self.row_buffer.copy_from_slice(&self.check[rows - 1]);
        if !apply_measurement_string(
            &self.measured,
            MeasurementSide::Left,
            &self.row_buffer,
            &mut self.check[0],
        ) {
            return false;
        }
        self.check[0] == self.spins[0]
    }
}

pub(super) fn is_nearest_neighbor(
    model: &SseHeisenbergModel,
    source: usize,
    target: usize,
) -> bool {
    model
        .graph()
        .neighbors(source)
        .iter()
        .any(|neighbor| neighbor.site == target)
}

/// `3 J sum_b S_i^z S_j^z` of one propagated state row, the weak-SU(2) form of
/// the post-measurement energy `Tr[rho^s H]` (Baweja Sec. III A and Eq. (26)).
///
/// `row[site]` is twice `S^z`, i.e. `+-1`, so the product `row_i row_j / 4` is
/// the instantaneous `S_i^z S_j^z` of that state. Both post-measurement
/// families evaluate this in the `tau = 0` trace state `|alpha>`, which is the
/// only slice at which Eq. (26) places diagonal observables. No allocation and
/// one pass over the bonds; `3/4` is factored out of the loop.
pub(super) fn trace_state_energy(model: &SseHeisenbergModel, row: &[i8]) -> f64 {
    debug_assert_eq!(row.len(), model.sites());
    let mut sum = 0.0;
    for edge in model.graph().edges() {
        sum += f64::from(row[edge.source] * row[edge.target]);
    }
    0.75 * model.coupling() * sum
}

pub(super) fn union_measurement_string(
    parent: &mut [usize],
    bonds: &[MeasuredBond],
    mask: &mut [bool],
    row: usize,
    next: usize,
    side: MeasurementSide,
) {
    let sites = mask.len();
    mask.fill(false);
    for bond in bonds {
        mask[bond.source] = true;
        mask[bond.target] = true;
        let (source, target) = (bond.source, bond.target);
        match connection(bond.outcome, bond.propagation(side)) {
            // Same-time pairs: the vertex shared with the Hamiltonian bonds
            // (`O_1^0`, `O_2^0`, Baweja Fig. 4, upper row).
            Connection::Horizontal => {
                union(parent, row * sites + source, row * sites + target);
                union(parent, next * sites + source, next * sites + target);
            }
            // Straight-through pairs: the reading of the identity `O_0^1`
            // (Baweja Fig. 4, lower row).
            Connection::Vertical => {
                union(parent, row * sites + source, next * sites + source);
                union(parent, row * sites + target, next * sites + target);
            }
            // Crossed pairs: the loop follows the action of `O_1^1`, `O_2^1`,
            // so that `O_1 <-> O_2` changes the orientation class as well.
            Connection::Crossed => {
                union(parent, row * sites + source, next * sites + target);
                union(parent, row * sites + target, next * sites + source);
            }
        }
    }
    for (site, measured) in mask.iter().enumerate() {
        if !measured {
            union(parent, row * sites + site, next * sites + site);
        }
    }
}

/// Apply one measurement string to `input`, writing the propagated state into
/// `output`. Returns `false` when an operator annihilates the configuration.
pub(super) fn apply_measurement_string(
    bonds: &[MeasuredBond],
    side: MeasurementSide,
    input: &[i8],
    output: &mut [i8],
) -> bool {
    output.copy_from_slice(input);
    for bond in bonds {
        let parallel = input[bond.source] == input[bond.target];
        match bond.propagation(side) {
            // `O_0^1 = 1` accepts either orientation and does not change it.
            Propagation::Identity => {}
            // `O_1^1 = 1/2 + 2 S_j^z S_k^z` needs a parallel pair, while the
            // singlet operator `O_1^0 = 1/2 - 2 S_j^z S_k^z` needs an
            // antiparallel one (Baweja Eqs. 21, 22 and Fig. 4).
            Propagation::Diagonal => {
                let allowed = match bond.outcome {
                    BondOutcome::Singlet => !parallel,
                    BondOutcome::Triplet => parallel,
                };
                if !allowed {
                    return false;
                }
            }
            // `O_2^s = S_j^+ S_k^- + S_j^- S_k^+` needs an antiparallel pair.
            Propagation::Swap => {
                if parallel {
                    return false;
                }
                output.swap(bond.source, bond.target);
            }
        }
    }
    true
}

pub(super) fn find(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

pub(super) fn union(parent: &mut [usize], first: usize, second: usize) {
    let first_root = find(parent, first);
    let second_root = find(parent, second);
    if first_root != second_root {
        parent[second_root] = first_root;
    }
}
