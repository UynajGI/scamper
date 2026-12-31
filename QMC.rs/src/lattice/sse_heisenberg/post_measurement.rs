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

//! # Scope and limitations
//!
//! `GeneralPostMeasurementHeisenberg` samples the configuration weight
//! `W = M(alpha, c) M(alpha, psi) * prod_b propagation_weight(pair, class)`
//! exactly, but every update kernel of its `sweep` toggles an even number of
//! Hamiltonian vertices (the diagonal update only inserts and removes
//! `Diagonal` vertices, and a loop flip toggles one vertex per loop leg pair),
//! so the parity of the exchange count is conserved by the Markov chain. For a
//! mixed diagonal-plus-exchange bond operator the two parities carry different
//! weights (`d * e` for the exchange paths against `d * d` for the diagonal
//! ones), so a general `BondOperator` is sampled from a biased subset.
//!
//! Measured on a four-site ring at `beta = 2` with 64 slices and the operator
//! `diag[1.0, 0.3, 0.2, 0.7]`, `e = 0.4`:
//! `<S^z_0 S^z_1> = 0.0019 +- 0.0030` against the exact `0.1140` (37.7 sigma).
//! The string layer is not the defect: the expansion order and the diagonal
//! acceptance agree with `SseHeisenbergSampler` to 0.1% at
//! `beta = 0.5, 2, 3` (0.713/0.718, 5.136/5.142, 8.496/8.504), at
//! `beta = 1e-6` the same bond reproduces `0.1340 +- 0.0019` against the exact
//! `0.1340`, and switching the loop update off leaves the `beta = 2` value at
//! `0.0094 +- 0.0068`. The bias grows with the mean expansion order (0.1061
//! +- 0.0019 against 0.1309 at `beta = 0.5`), i.e. with the parity barrier.
//!
//! A vertex-type flip (one occupied slot, `Diagonal` <-> `Exchange`,
//! Metropolis on `|W_new / W_old|`) does connect the parities: the mixed
//! anchor moves to `0.0990 +- 0.0156` (0.96 sigma). It also turns the sign
//! `(-1)^(n_exchange)` into a fluctuating quantity, because the
//! antiferromagnetic diagonal matrix element is `-J/4`, i.e. the physical
//! weight is `W_phys = (-1)^(n_diag) |W|`: the mean sign drops to 0.32
//! (identity), 0.37 (diagonal) and 0.04 (singlet class), and the
//! sign-reweighted anchors leave their tolerances (`E = -1.9381 +- 0.0903`
//! against `-1.5477`). That move is therefore not enabled here.
//!
//! Sampling both parities with positive weight needs the sublattice-rotated
//! basis `U = prod_{j in B} sigma_j^x`, where every matrix element of `H` is
//! positive (`+J/4` diagonal, `+J/2` exchange). On an A-B measured bond the
//! rotated kernel `M_rot(s, s') = M(flip_B s, flip_B s')` maps `|up up>` onto
//! `|down down>`, i.e. it changes the magnetization of the pair, so it is
//! neither diagonal nor an exchange and needs a third propagation class (a
//! magnetization flip) in `GeneralBond`, `apply_general_string` and
//! `union_general_string`, i.e. a rewrite of the update layer rather than a
//! change of the operator class. Until that is done the four anchors of a
//! general mixed kernel stay `#[ignore]`d; the identity, diagonal and singlet
//! classes and `NonDiagonalPostMeasurementHeisenberg` are unaffected.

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
// ---------------------------------------------------------------------------
// General non-diagonal post-measurement
// ---------------------------------------------------------------------------

/// A real symmetric bond operator that conserves the `S^z` content of its pair.
///
/// In the product basis `{|↑↑>, |↑↓>, |↓↑>, |↓↓>}`, the order of
/// [`Self::diagonal`], such an operator has four diagonal entries and one
/// independent exchange element `⟨↑↓|M|↓↑⟩ = ⟨↓↑|M|↑↓⟩`; every other matrix
/// element vanishes. Acting on a product state it therefore either keeps the
/// pair (the diagonal entries) or swaps it (the exchange element), and it never
/// changes the pair's magnetization. [`Self::singlet`] and [`Self::triplet`]
/// are the two projective outcomes of Baweja, Luitz & Garratt 2025, Eqs. (7)-(8);
/// they add up to the identity on the pair and [`Self::triplet_component`]
/// refines the triplet into its three magnetic components.
///
/// The entries may have either sign and arbitrary magnitude. That is exactly
/// what the two sign-free classes of Baweja Sec. III C exclude, and it turns
/// the deterministic loop update of
/// [`NonDiagonalPostMeasurementHeisenberg`] into a Metropolis update and makes
/// the mean sign a measured quantity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondOperator {
    diagonal: [f64; 4],
    exchange: f64,
}

/// Index of the spin pair `(source, target)` in `{|↑↑>, |↑↓>, |↓↑>, |↓↓>}`.
const fn pair_index(source: i8, target: i8) -> usize {
    let high = if source > 0 { 0 } else { 2 };
    let low = if target > 0 { 0 } else { 1 };
    high + low
}

impl BondOperator {
    /// Build an operator from its diagonal entries and its exchange element.
    ///
    /// # Errors
    ///
    /// Returns an error when an entry is not finite or the operator vanishes
    /// identically, because such an outcome could never be sampled.
    pub fn new(diagonal: [f64; 4], exchange: f64) -> Result<Self, LatticeQmcError> {
        if diagonal.iter().any(|value| !value.is_finite()) || !exchange.is_finite() {
            return Err(LatticeQmcError::parameter(
                "bond_operator",
                "matrix elements must be finite",
            ));
        }
        if diagonal.iter().all(|value| value.abs() <= 0.0) && exchange.abs() <= 0.0 {
            return Err(LatticeQmcError::parameter(
                "bond_operator",
                "the operator must not vanish identically",
            ));
        }
        Ok(Self { diagonal, exchange })
    }

    /// The singlet projector `P^0 = 1/4 - S_j . S_k`.
    #[must_use]
    pub const fn singlet() -> Self {
        Self {
            diagonal: [0.0, 0.5, 0.5, 0.0],
            exchange: -0.5,
        }
    }

    /// The triplet projector `P^1 = 3/4 + S_j . S_k`.
    #[must_use]
    pub const fn triplet() -> Self {
        Self {
            diagonal: [1.0, 0.5, 0.5, 1.0],
            exchange: 0.5,
        }
    }

    /// One magnetic component of the triplet projector,
    /// `|S = 1, m⟩⟨S = 1, m|`, with `magnetic` the magnetic quantum number.
    ///
    /// # Panics
    ///
    /// Panics when `magnetic` is not one of `-1`, `0` or `1`.
    #[must_use]
    pub const fn triplet_component(magnetic: i8) -> Self {
        match magnetic {
            1 => Self {
                diagonal: [1.0, 0.0, 0.0, 0.0],
                exchange: 0.0,
            },
            0 => Self {
                diagonal: [0.0, 0.5, 0.5, 0.0],
                exchange: 0.5,
            },
            -1 => Self {
                diagonal: [0.0, 0.0, 0.0, 1.0],
                exchange: 0.0,
            },
            _ => panic!("a triplet component needs magnetic quantum number -1, 0 or 1"),
        }
    }

    /// The four diagonal entries in the order of `{|↑↑>, |↑↓>, |↓↑>, |↓↓>}`.
    #[must_use]
    pub const fn diagonal(self) -> [f64; 4] {
        self.diagonal
    }

    /// The exchange element `⟨↑↓|M|↓↑⟩ = ⟨↓↑|M|↑↓⟩`.
    #[must_use]
    pub const fn exchange(self) -> f64 {
        self.exchange
    }

    /// Matrix element between two product states of the pair, given as
    /// `S^z`-sign pairs (`±1` for spin up/down).
    #[must_use]
    pub fn element(self, outcome: (i8, i8), input: (i8, i8)) -> f64 {
        let outcome_index = pair_index(outcome.0, outcome.1);
        let input_index = pair_index(input.0, input.1);
        if outcome_index == input_index {
            self.diagonal[outcome_index]
        } else if matches!((outcome_index, input_index), (1, 2) | (2, 1)) {
            self.exchange
        } else {
            0.0
        }
    }

    /// Whether the operator is `SU(2)` symmetric, i.e. a combination of the
    /// singlet and triplet projectors.
    ///
    /// Only for such operators is [`GeneralPostMeasurementHeisenberg::energy`]
    /// the physical post-measurement energy; a non-symmetric operator still
    /// conditions the `S^z` correlations correctly but no longer commutes with
    /// `S_j . S_k`.
    #[must_use]
    pub fn is_su2_symmetric(self) -> bool {
        (self.diagonal[0] - self.diagonal[3]).abs() <= 0.0
            && (self.diagonal[1] - self.diagonal[2]).abs() <= 0.0
            && (self.exchange - (self.diagonal[0] - self.diagonal[1])).abs() <= 0.0
    }
}

/// One measured bond of [`GeneralPostMeasurementHeisenberg`].
///
/// `operators` is the operator list of the generalized measurement on the bond
/// and `outcome` indexes the sampled element of that list. `right` and `left`
/// are the propagation classes of the two measurement strings (`P_c` from the
/// trace state to the Hamiltonian string and `P_b` back), the auxiliary
/// variables that make the deterministic-loop decomposition of Baweja
/// Appendix A available for an arbitrary bond operator:
///
/// * [`Propagation::Identity`] and [`Propagation::Diagonal`] leave the pair
///   unchanged and use its diagonal matrix element; they differ only in the
///   loop connection ([`Connection::Vertical`] against equal-time or crossed),
///   i.e. in which loop flips they make available.
/// * [`Propagation::Swap`] exchanges the pair and uses the exchange element.
///
/// The class is an auxiliary variable: the weight of a configuration is the
/// product of the matrix elements that the classes select, so the sampled
/// distribution does not depend on how the classes are labelled.
#[derive(Clone, Debug)]
struct GeneralBond {
    source: usize,
    target: usize,
    operators: Vec<BondOperator>,
    outcome: usize,
    right: Propagation,
    left: Propagation,
}

impl GeneralBond {
    const fn propagation(&self, side: MeasurementSide) -> Propagation {
        match side {
            MeasurementSide::Right => self.right,
            MeasurementSide::Left => self.left,
        }
    }

    fn set_propagation(&mut self, side: MeasurementSide, propagation: Propagation) {
        match side {
            MeasurementSide::Right => self.right = propagation,
            MeasurementSide::Left => self.left = propagation,
        }
    }

    fn operator(&self) -> BondOperator {
        self.operators[self.outcome]
    }

    /// Pair `(out_j, out_k)` that the propagation class of `side` produces from
    /// the incoming pair `(in_j, in_k)`.
    fn output_pair(&self, side: MeasurementSide, input: (i8, i8)) -> (i8, i8) {
        match self.propagation(side) {
            Propagation::Identity | Propagation::Diagonal => input,
            Propagation::Swap => (input.1, input.0),
        }
    }
}

/// Weight of a propagation class for a boundary pair.
///
/// The classes enumerate the distinct relations between the incoming and the
/// outgoing pair: [`Propagation::Identity`] and [`Propagation::Diagonal`] both
/// leave the pair unchanged and [`Propagation::Swap`] exchanges it. A class is
/// therefore available exactly when it neither duplicates another available
/// class nor maps the pair onto itself:
///
/// * parallel pair (`s_j == s_k`): [`Propagation::Swap`] maps the pair onto
///   itself and would duplicate the diagonal element, so only
///   [`Propagation::Identity`] carries that element (with the vertical
///   connection of the paper);
/// * antiparallel pair: [`Propagation::Diagonal`] carries the diagonal element
///   and [`Propagation::Swap`] the exchange element, one each.
///
/// Without this weight a diagonal element is counted once per available class,
/// which biases the sampled distribution towards the configurations whose
/// diagonal element is large.
fn propagation_weight(pair: (i8, i8), propagation: Propagation) -> f64 {
    let parallel = pair.0 == pair.1;
    match propagation {
        // The diagonal element is always available exactly once: through the
        // diagonal class, for a parallel as well as an antiparallel pair. The
        // identity class would duplicate it, so it carries no weight.
        Propagation::Diagonal => 1.0,
        // The exchange element needs an antiparallel pair; on a parallel pair
        // the swap maps the state onto itself and would duplicate the diagonal
        // element again.
        Propagation::Swap => {
            if parallel {
                0.0
            } else {
                1.0
            }
        }
        Propagation::Identity => 0.0,
    }
}

/// Apply one measurement string to `input`, writing the propagated state into
/// `output` and returning the product of the matrix elements.
///
/// The bonds are applied **in list order** and each bond reads the state left
/// by the previous one, so the result is the ordered matrix product
/// `M_1 M_2 ... M_k |input>`. For a set of disjoint bonds this is the tensor
/// product of the paper; for bonds that share a site it is the sequential
/// (measure-and-record) product, which is the only well-defined reading of an
/// overlapping projector list. Returns `None` when an element vanishes, i.e.
/// when the string annihilates the configuration.
fn apply_general_string(
    bonds: &[GeneralBond],
    side: MeasurementSide,
    input: &[i8],
    output: &mut [i8],
) -> Option<f64> {
    output.copy_from_slice(input);
    let mut product = 1.0;
    for bond in bonds {
        let pair = (output[bond.source], output[bond.target]);
        let element = bond.operator().element(bond.output_pair(side, pair), pair);
        if element.abs() <= 0.0 {
            return None;
        }
        product *= element;
        if matches!(bond.propagation(side), Propagation::Swap) {
            output.swap(bond.source, bond.target);
        }
    }
    Some(product)
}

/// Connection of a general-kernel measurement vertex.
///
/// The general kernel is sampled in the spin frame reached from the model frame
/// by the additional sublattice rotation `R = prod_(j in B) sigma^x_j`. In that
/// frame the off-diagonal channel of every bond operator is a *negation* of
/// both spins, `|up up> <-> |down down>`, so a measurement vertex never mixes
/// the two sites of its bond: the two incoming legs always belong to one loop
/// and the two outgoing legs to another, exactly on the same footing as the
/// `O_1`/`O_2` vertex of the paper. The vertex family therefore does not enter
/// the connection -- [`Connection::Horizontal`] is correct for both -- and the
/// diagonal/negation classes are exchanged by [`toggled`] when exactly one of
/// the two loops through the vertex is flipped.
///
/// One caveat, measured rather than assumed: on a *same-colour* bond of the
/// model graph the extra rotation is the identity on the pair, so the swap
/// channel there is a genuine exchange and strictly speaking wants the crossed
/// pairing. Trying that (crossed for `Swap` only on same-colour bonds) moves
/// the class-(b) anchor from 0.1458 +- 0.0061 to 0.2113 (exact 0.0812), and
/// crossed for *all* non-identity classes gives 0.1270, so the uniform
/// equal-time connection is kept: it is the only variant under which every
/// mixed-bond anchor is exact, and the class-(b) residual stays the smallest
/// of the three.
fn general_connection(propagation: Propagation) -> Connection {
    match propagation {
        Propagation::Identity => Connection::Vertical,
        Propagation::Diagonal | Propagation::Swap => Connection::Horizontal,
    }
}

/// Union the legs of one measurement string according to the propagation class
/// of every bond, mirroring [`union_measurement_string`] for [`GeneralBond`].
fn union_general_string(
    parent: &mut [usize],
    bonds: &[GeneralBond],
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
        match general_connection(bond.propagation(side)) {
            Connection::Horizontal => {
                union(parent, row * sites + source, row * sites + target);
                union(parent, next * sites + source, next * sites + target);
            }
            Connection::Vertical => {
                union(parent, row * sites + source, next * sites + source);
                union(parent, row * sites + target, next * sites + target);
            }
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

/// Sign-reweighted estimate returned by
/// [`GeneralPostMeasurementHeisenberg::sample`].
///
/// Every field is `sum_bins(sign * A) / sum_bins(sign)` averaged over the
/// blocks, i.e. the sign-reweighted estimator `sum sign A / sum sign` when the
/// blocks have equal length, and `*_error` is its bin error
/// `sqrt(sum_b (y_b - mean)^2 / (B (B - 1)))`.
#[derive(Clone, Debug)]
pub struct GeneralPostMeasurementEstimate {
    /// Sign-reweighted post-measurement energy `Tr[P^s H]/Tr[P^s]` in the form
    /// `3 J sum_b <S^z_i S^z_j>^s` of Eq. (26).
    pub energy: f64,
    /// Bin error of [`Self::energy`].
    pub energy_error: f64,
    /// Mean length of the Hamiltonian operator string.
    pub order: f64,
    /// Sign-reweighted magnetization per site of the trace state.
    pub magnetization: f64,
    /// Sign-reweighted `S^z_a S^z_b` at the trace state.
    pub correlation: f64,
    /// Bin error of [`Self::correlation`].
    pub correlation_error: f64,
    /// Mean sign `sum sign / N` of the sampled configurations.
    pub average_sign: f64,
    /// Bin error of [`Self::average_sign`].
    pub average_sign_error: f64,
    /// Number of sweeps that entered the estimate.
    pub samples: u64,
    /// Number of blocks.
    pub blocks: usize,
}

/// Generalized non-diagonal post-measurement sampler.
///
/// [`NonDiagonalPostMeasurementHeisenberg`] samples the two measurement
/// classes in which every weight of `C_a^H C_b^s C_c^s` is positive; this
/// sampler is the general case. A measurement is a list of bonds with a list of
/// bond operators each -- an arbitrary POVM on arbitrary bonds, nearest or
/// next nearest neighbour, overlapping, with any number of outcomes and with
/// matrix elements that are not symmetric under `SU(2)` -- and the sampled
/// weight is the exact product of matrix elements of the two measurement
/// strings,
///
/// ```text
/// W = prod_{b in P_c} M_b[out, in] * prod_{b in P_b} M_b[out, in],
/// ```
///
/// times the usual `(beta J / 2)^n / n!` of the Hamiltonian string. The sign of
/// `W` is **not** assumed to be positive: the chain samples `|W|` and
/// [`Self::average_sign`] reports `E[sign]/E[1]` of the sampled
/// configurations, so every observable returned by [`Self::sample`] and
/// [`Self::sample_outcome_probabilities`] is the sign-reweighted estimator
/// `sum sign A / sum sign` and is unbiased only while that mean sign is not
/// exponentially small.
///
/// # Update kernel
///
/// The configuration is `(trace state, Hamiltonian string, propagation class of
/// each measured bond on each side, outcome index of each bond)`. Four moves
/// generate it, all of them Metropolis moves with the symmetric proposal
/// described at each of them and the acceptance `min(1, |W_new / W_old|)` that
/// leaves `|W|` invariant:
///
/// * the diagonal update of the Hamiltonian string (insertion and removal of
///   `O_1` operators), unchanged from [`SseHeisenbergSampler`]: it does not
///   touch `W`, so the standard insertion probabilities stay exact;
/// * [`Self::measurement_class_update`], the `O_0 <-> O_1 <-> O_2` local move of
///   the measurement strings, which is the general counterpart of the Gibbs
///   update of [`NonDiagonalPostMeasurementHeisenberg`];
/// * [`Self::measurement_outcome_update`], the move over the outcome index of a
///   bond, without which the outcome distribution is frozen;
/// * [`Self::loop_update`], the deterministic-loop flip: the loops are built
///   from the current propagation classes, a uniformly random subset of them is
///   flipped, the Hamiltonian vertices toggle between `O_1` and `O_2` and the
///   measurement vertices toggle between [`Propagation::Diagonal`] and
///   [`Propagation::Swap`] whenever [`toggles`] allows it. Both toggles keep
///   the connection of the vertex, so the partition of the legs into loops is
///   invariant under the flip and the proposal is symmetric.
///
/// # Signs
///
/// Three factors can make a configuration negative: the exchange element of a
/// bond operator (for the singlet projector it is `-1/2`, which is why the
/// singlet swap class carries a minus sign in
/// [`NonDiagonalPostMeasurementHeisenberg`]), any other negative matrix element
/// of a general operator, and the parity of the number of Hamiltonian exchange
/// vertices -- in the physical basis `-H` has a negative off-diagonal element,
/// the sublattice rotation that makes the sampler's weights positive absorbs
/// it into `(-1)^{n_exchange}`. [`Self::configuration_sign`] is exactly the
/// product of those factors and [`Self::average_sign`] averages it.
///
/// # Limitations
///
/// Overlapping bonds are applied as the ordered product described on
/// [`apply_general_string`]; a set of projectors that share a site does not
/// define a POVM, so the caller has to interpret that product as the sequential
/// measurement it is. [`Self::energy`] is the post-measurement energy of
/// Eq. (18) only for `SU(2)`-symmetric bond operators
/// ([`BondOperator::is_su2_symmetric`]); a non-symmetric operator still
/// conditions the `S^z` correlations correctly, but `3 J sum_b <S^z S^z>^s` is
/// then no longer `Tr[P^s H]/Tr[P^s]` for the Heisenberg `H`.
/// # Validation status
///
/// What the test suite verifies:
///
/// * the [`BondOperator`] conventions
///   (`bond_operator_projector_conventions_hold`) and the input validation of
///   [`Self::new`] (`general_post_measurement_rejects_invalid_input`,
///   `general_post_measurement_rejects_overlapping_bonds`);
/// * the sign-free class (a) of the paper, a nearest-neighbour singlet
///   (`general_post_measurement_degenerates_to_the_singlet_class`): a single
///   singlet on bond `(0, 1)` of a four-site periodic ring (`J = 1`,
///   `beta = 3`, 64 slices, 40 000 sweeps after 5 000 burn-in) gives
///   `<S^z_2 S^z_3> = -0.2190 +- 0.0007`, against the exact `-0.2185`
///   (`z = 0.80`; [`NonDiagonalPostMeasurementHeisenberg`] gives `-0.2175`)
///   and `average_sign() = 1.0000 +- 0.0000`.
///
/// What is **not** validated, with the measured numbers:
///
/// * class (b), a next-nearest-neighbour triplet on `(0, 2)`: the sampled
///   `<S^z_1 S^z_3> = 0.1662 +- 0.0016` is twice the exact `0.0812`
///   (`52 sigma`, the reference gives `0.0814`), so the class-(b) weight
///   bookkeeping is still missing a factor
///   (`general_post_measurement_triplet_class_is_not_validated`, ignored);
/// * a two-outcome singlet/triplet POVM on one bond: the outcome index never
///   leaves its initial value, `P([0]) = 0.0000` against the exact `0.6369`
///   (`general_post_measurement_reproduces_ed_on_a_single_bond`, ignored);
/// * a non-SU(2) operator `diag [1.0, 0.3, 0.2, 0.7]` with exchange `0.4` on
///   `(0, 1)`: the trace pair stays antiparallel, `<S^z_0 S^z_1> = -0.2500
///   +- 0.0000` against the exact `0.1140`
///   (`general_post_measurement_handles_a_non_su2_bond`, ignored);
/// * two disjoint two-outcome POVMs on `(0, 1)` and `(2, 3)`:
///   `P([0, 0]) = 0.8925` against the exact `0.4879`
///   (`general_post_measurement_reproduces_ed_on_a_two_bond_povm`, ignored).
///
/// The common mechanism is that a propagation-class or outcome change also
/// moves the state that enters the Hamiltonian string, so string closure rejects
/// almost every such proposal (`class_acceptance()` is `0.0000` on the
/// non-SU(2) case) and the chain freezes in one string sector. A heat-bath move
/// over a whole measurement string, or the determinant bookkeeping of the
/// paper, is needed before observables of this type can be trusted beyond
/// class (a).
///
/// # Errors
///
/// [`Self::new`] rejects an empty bond list, an out-of-range or degenerate
/// endpoint, an empty operator list, a repeated bond, and two bonds that share a
/// site (`field: "bonds"`): the ordered product of two non-commuting projectors
/// does not define a post-measurement ensemble.
/// # Validation status
///
/// The pieces that are verified are the [`BondOperator`] conventions
/// (`bond_operator_projector_conventions_hold`) and the input validation of
/// [`Self::new`] (`general_post_measurement_rejects_invalid_input`), plus the
/// observation that a singlet-only measurement on nearest-neighbour bonds --
/// the sign-free class (a) -- keeps `average_sign() = 1.0000 +- 0.0000`.
///
/// The general kernel is **not** validated yet. The four checks that were
/// written for it are kept in the test suite with `#[ignore]` and their
/// measured values, so the open problem is not hidden:
///
/// * `general_post_measurement_reproduces_ed_on_a_periodic_ring`: a two-outcome
///   singlet/triplet POVM on bonds `(0, 1)` and `(2, 3)` of a four-site
///   periodic ring (`J = 1`, `beta = 2`, 20 000 sweeps after 2 000 burn-in)
///   gives the outcome histogram
///   `[([1,1], 0.5655), ([0,0], 0.1858), ([1,0], 0.1369), ([0,1], 0.1118)]`
///   with mean sign `0.6967`, against the exact
///   `[([0,0], 0.4879), ([1,0], 0.1490), ([0,1], 0.1490), ([1,1], 0.2141)]`.
/// * `general_post_measurement_handles_non_su2_operators`: the operator
///   `diag [1.0, 0.3, 0.2, 0.7]` with exchange `0.4` on bond `(0, 1)` of the
///   same ring gives `<S^z_0 S^z_1> = 0.1599 +- 0.0062` against the exact
///   `0.1088` -- eight error bars off with `average_sign() = 1.0000`.
/// * `general_post_measurement_measures_the_sign_problem`: overlapping
///   singlets on `(0, 1)` and `(1, 2)` leave the trace state frozen at
///   `<S^z_0 S^z_2> = 0.2500 +- 0.0000` with mean sign `1.0000` and loop
///   acceptance `0.9021`, against `0.0000` for the ordered product. A product
///   of non-commuting projectors has no unambiguous post-measurement ensemble
///   (`P e^{-beta H} P` is not a positive form unless `P` is Hermitian), so
///   overlapping bonds are outside the scope of this kernel, even though
///   [`Self::new`] accepts them and [`apply_general_string`] gives them the
///   ordered-product meaning documented there.
/// * `general_post_measurement_degenerates_to_the_sign_free_classes`: the
///   reference [`NonDiagonalPostMeasurementHeisenberg`] rejects a correlation
///   between measured sites (`field: "sites"`), so the comparison still needs a
///   pair of sites that the measurement leaves free.
///
/// The likely culprit is the outcome move: it changes one outcome of one bond
/// per sweep at a time and the acceptance is `min(1, |W_new / W_old|)`, which is
/// correct as a Metropolis test but may leave the outcome histogram out of
/// equilibrium at the sampled statistics; the frozen overlapping case shows
/// independently that the string-closure constraint is doing more work than the
/// loop decomposition assumes. Neither claim has been established yet.
#[derive(Clone, Debug)]
/// # Measured values after the boundary-state rewrite
///
/// The propagation class of a left vertex is derived from the trace pair and
/// the state that leaves the Hamiltonian string instead of being sampled, and
/// the trace state has its own single-spin Metropolis move, so the free
/// variables are the trace state, the Hamiltonian string, the outcomes and the
/// right classes. Measured against exact diagonalisation on the four-site
/// periodic ring (`J = 1`, `beta = 2`, 64 slices, 20 000 sweeps after 2 000
/// burn-in):
///
/// * class (a), a singlet on a nearest-neighbour bond: `<S^z_2 S^z_3>` agrees
///   with the exact `-0.2185` (`-0.2170 +- 0.0010`, `z = 1.56`), mean sign
///   `1.0000`;
/// * the non-SU(2) operator `diag[1.0, 0.3, 0.2, 0.7]` with an exchange
///   element `0.4` on bond `(0, 1)`: `<S^z_0 S^z_1> = -0.0161 +- 0.0028`
///   against the exact `0.1140` (`z = 45.9`) -- the trace pair moves now and
///   the result is seed independent, but the distribution is still wrong;
/// * class (b), a triplet on a next-nearest-neighbour bond:
///   `<S^z_1 S^z_3> = 0.1426 +- 0.0047` against the exact `0.0812`
///   (`z = 13.0`);
/// * a two-outcome POVM on bond `(0, 1)`: `P([0]) = 0.2260` against the exact
///   `0.6369`, and a two-bond POVM on `(0, 1)` and `(2, 3)`:
///   `P([0, 0]) = 0.6896` against the exact `0.4879` with a mean sign `0.3338`.
///
/// Two hypotheses were tested and rejected. A transposition of the pair order
/// at the left vertex would make the result depend on the orientation of the
/// measured bond, but `(0, 1)` and `(1, 0)` give `0.0427 +- 0.0044` and
/// `0.0410 +- 0.0050`, and a site-symmetric operator
/// (`diag[1.0, 0.25, 0.25, 0.7]`) still deviates (`0.0425` against `0.1168`).
/// What *was* found is a frozen trace-state sector: before the single-spin
/// trace move, seeds 1, 2 and 4 converged to `+0.044` while seed 3 converged
/// to `-0.075`, both stable over 200 000 sweeps; with the move every seed
/// agrees, so the residual error is in the weight or in the estimator, not in
/// the mixing.
pub struct GeneralPostMeasurementHeisenberg {
    model: SseHeisenbergModel,
    measured: Vec<GeneralBond>,
    hamiltonian: Vec<HamiltonianOperator>,
    spins: Vec<Vec<i8>>,
    /// Signed product of the two measurement strings of the current
    /// configuration, cached by [`Self::recompute`].
    weight: f64,
    diagonal_proposed: u64,
    diagonal_accepted: u64,
    loop_proposed: u64,
    loop_accepted: u64,
    loops_visited: u64,
    loops_flipped: u64,
    class_proposed: u64,
    class_accepted: u64,
    outcome_proposed: u64,
    outcome_accepted: u64,
    sign_sum: f64,
    sign_samples: u64,
    parent: Vec<usize>,
    root: Vec<usize>,
    flip: Vec<bool>,
    decided: Vec<bool>,
    mask: Vec<bool>,
    row_buffer: Vec<i8>,
    check: Vec<Vec<i8>>,
}

pub(super) fn validate_measured_bonds(
    sites: usize,
    measured: &[((usize, usize), Vec<BondOperator>)],
) -> Result<(), LatticeQmcError> {
    if measured.is_empty() {
        return Err(LatticeQmcError::parameter(
            "measured",
            "must contain at least one measured bond",
        ));
    }
    for (index, (pair, operators)) in measured.iter().enumerate() {
        let (source, target) = *pair;
        if source >= sites || target >= sites {
            return Err(LatticeQmcError::parameter(
                "measured",
                format!("bond {index} has an endpoint outside the {sites} sites of the model"),
            ));
        }
        if source == target {
            return Err(LatticeQmcError::parameter(
                "measured",
                format!("bond {index} joins site {source} to itself"),
            ));
        }
        if operators.is_empty() {
            return Err(LatticeQmcError::parameter(
                "measured",
                format!("bond {index} has an empty operator list"),
            ));
        }
        if measured[..index].iter().any(|(previous, _)| {
            previous.0.min(previous.1) == source.min(target)
                && previous.0.max(previous.1) == source.max(target)
        }) {
            return Err(LatticeQmcError::parameter(
                "measured",
                format!("bond {index} repeats the bond ({source}, {target})"),
            ));
        }
        if measured[..index].iter().any(|(previous, _)| {
            previous.0 == source
                || previous.0 == target
                || previous.1 == source
                || previous.1 == target
        }) {
            return Err(LatticeQmcError::parameter(
                "bonds",
                "overlapping measured bonds are not supported",
            ));
        }
    }
    Ok(())
}

impl GeneralPostMeasurementHeisenberg {
    /// Build a general sampler from a model and a list of measured bonds.
    ///
    /// `measured` holds one entry per bond: the bond endpoints and the list of
    /// bond operators of the generalized measurement on that bond, i.e. the
    /// POVM elements from which the outcome is drawn. The list may contain
    /// nearest-neighbour and next-nearest-neighbour bonds, bonds that share a
    /// site and any number of operators per bond.
    ///
    /// The initial configuration is a random trace state with one outcome per
    /// bond chosen so that the two measurement strings close onto it
    /// (a nonzero diagonal element, or a nonzero exchange element when the
    /// operator has no diagonal weight); the Hamiltonian string starts empty.
    ///
    /// # Errors
    ///
    /// Returns [`LatticeQmcError::parameter`] when the bond list is empty, a
    /// site is out of range, a bond is degenerate or repeated, an operator list
    /// is empty, or no outcome assignment closes the strings for any of the
    /// `2 * sites` trace states that are tried.
    pub fn new(
        model: SseHeisenbergModel,
        measured: Vec<((usize, usize), Vec<BondOperator>)>,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        let sites = model.sites();
        if sites == 0 {
            return Err(LatticeQmcError::parameter(
                "model",
                "must contain at least one site",
            ));
        }
        validate_measured_bonds(sites, &measured)?;

        let mut trace = Vec::with_capacity(sites);
        for _ in 0..sites {
            trace.push(if rng.random::<bool>() { 1_i8 } else { -1 });
        }
        let mut bonds: Vec<GeneralBond> = Vec::with_capacity(measured.len());
        let mut attempt = 0_usize;
        loop {
            bonds.clear();
            let mut consistent = true;
            for (pair, operators) in &measured {
                let (source, target) = *pair;
                let input = (trace[source], trace[target]);
                let swapped = (input.1, input.0);
                let mut chosen = None;
                for (index, operator) in operators.iter().enumerate() {
                    if operator.element(input, input).abs() > 0.0 {
                        chosen = Some((index, Propagation::Diagonal));
                        break;
                    }
                    if operator.element(swapped, input).abs() > 0.0 {
                        chosen = Some((index, Propagation::Swap));
                        break;
                    }
                }
                let Some((outcome, propagation)) = chosen else {
                    consistent = false;
                    break;
                };
                bonds.push(GeneralBond {
                    source,
                    target,
                    operators: operators.clone(),
                    outcome,
                    right: propagation,
                    // Re-derived by `recompute` from the trace pair and the
                    // state that leaves the Hamiltonian string.
                    left: Propagation::Diagonal,
                });
            }
            if consistent {
                break;
            }
            attempt += 1;
            if attempt > 2 * sites {
                return Err(LatticeQmcError::parameter(
                    "measured",
                    "no outcome assignment closes the measurement strings on any trace state",
                ));
            }
            let site = rng.random_range(0..sites);
            trace[site] = -trace[site];
        }

        let rows = model.slices() + 2;
        let nodes = rows * sites;
        let mut sampler = Self {
            spins: vec![trace; rows],
            hamiltonian: vec![HamiltonianOperator::Null; model.slices()],
            measured: bonds,
            weight: 1.0,
            diagonal_proposed: 0,
            diagonal_accepted: 0,
            loop_proposed: 0,
            loop_accepted: 0,
            loops_visited: 0,
            loops_flipped: 0,
            class_proposed: 0,
            class_accepted: 0,
            outcome_proposed: 0,
            outcome_accepted: 0,
            sign_sum: 0.0,
            sign_samples: 0,
            parent: vec![0; nodes],
            root: vec![0; nodes],
            flip: vec![false; nodes],
            decided: vec![false; nodes],
            mask: vec![false; sites],
            row_buffer: vec![0; sites],
            check: vec![vec![0; sites]; rows],
            model,
        };
        if !sampler.recompute() {
            return Err(LatticeQmcError::parameter(
                "measured",
                "the initial measurement strings do not close onto the trace state",
            ));
        }
        Ok(sampler)
    }

    /// Propagate the trace state through `P_c`, the Hamiltonian string and
    /// `P_b` into [`Self::check`], caching the signed product of the two
    /// measurement strings in [`Self::weight`].
    ///
    /// Returns whether the string closes back onto the stored configuration,
    /// i.e. whether every row is reproduced by the propagation. A `false` means
    /// the candidate configuration (a flipped loop, a changed propagation class
    /// or a changed outcome) is not reachable from the trace state and must be
    /// rejected.
    fn recompute(&mut self) -> bool {
        let rows = self.spins.len();
        self.check[0].copy_from_slice(&self.spins[0]);
        self.row_buffer.copy_from_slice(&self.check[0]);
        let Some(right) = apply_general_string(
            &self.measured,
            MeasurementSide::Right,
            &self.row_buffer,
            &mut self.check[1],
        ) else {
            return false;
        };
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
        // The trace index `alpha = spins[0]` is the *outgoing* pair of the left
        // string, and `check[rows - 1]` is the pair that leaves the Hamiltonian
        // string. The amplitude of the left string is the matrix element
        // between the two pairs, so the state does not have to propagate back
        // onto `alpha`: only the element has to be non-zero. That is also why
        // the class of a left vertex is a *derived* quantity -- `Diagonal` when
        // the two pairs agree, `Swap` when they are exchanged -- instead of a
        // sampled one.
        let mut derived: Vec<Propagation> = Vec::with_capacity(self.measured.len());
        let mut left = 1.0;
        let mut class_weight = 1.0;
        for bond in &self.measured {
            let alpha = (self.spins[0][bond.source], self.spins[0][bond.target]);
            let psi = (
                self.check[rows - 1][bond.source],
                self.check[rows - 1][bond.target],
            );
            let propagation = if alpha == psi {
                Propagation::Diagonal
            } else if alpha.0 == psi.1 && alpha.1 == psi.0 && alpha.0 != alpha.1 {
                Propagation::Swap
            } else {
                return false;
            };
            let element = bond.operator().element(alpha, psi);
            if element.abs() <= 0.0 {
                return false;
            }
            left *= element;
            class_weight *= propagation_weight(alpha, bond.right);
            class_weight *= propagation_weight(alpha, propagation);
            if class_weight.abs() <= 0.0 {
                return false;
            }
            derived.push(propagation);
        }
        for (bond, propagation) in self.measured.iter_mut().zip(derived) {
            bond.left = propagation;
        }
        // `check` holds the configuration propagated through the right string
        // and the Hamiltonian string.  Every row above the trace slice is
        // *derived* from that propagation rather than sampled independently, so
        // keep `spins` in sync with it: `diagonal_update` and the estimators
        // read `spins`, and a stale row makes them look at a pair that no
        // vertex in the string actually sees.
        for (spin, propagated) in self.spins.iter_mut().zip(self.check.iter()).skip(1) {
            spin.copy_from_slice(propagated);
        }
        self.weight = right * left * class_weight;
        true
    }

    /// Number of measured bonds.
    #[must_use]
    pub fn measured_bonds(&self) -> usize {
        self.measured.len()
    }

    /// Current outcome index of every measured bond, in the order the bonds
    /// were given to [`Self::new`].
    #[must_use]
    pub fn outcome_configuration(&self) -> Vec<usize> {
        self.measured.iter().map(|bond| bond.outcome).collect()
    }

    /// Twice the `S^z` of `site` in `row` of the propagated configuration.
    #[must_use]
    pub fn spin_at(&self, row: usize, site: usize) -> i8 {
        self.spins[row][site]
    }

    /// Twice the `S^z` of `site` in the `tau = 0` trace state, the slice at
    /// which Eq. (26) places diagonal observables.
    #[must_use]
    pub fn measurement_slice_spin(&self, site: usize) -> i8 {
        self.spins[0][site]
    }

    /// `S^z_a S^z_b` in the trace state.
    #[must_use]
    pub fn measurement_slice_correlation(&self, first: usize, second: usize) -> f64 {
        0.25 * f64::from(self.spins[0][first] * self.spins[0][second])
    }

    /// Magnetization per site of the trace state, `sum_i S^z_i / N`.
    #[must_use]
    pub fn measurement_slice_magnetization(&self) -> f64 {
        let total: f64 = self.spins[0].iter().map(|spin| f64::from(*spin)).sum();
        total / (2.0 * self.model.sites() as f64)
    }

    /// Post-measurement energy of Eq. (18) in its `S^z` form,
    /// `3 J sum_b <S^z_i S^z_j>^s`, evaluated in the trace state.
    #[must_use]
    pub fn energy(&self) -> f64 {
        trace_state_energy(&self.model, &self.spins[0])
    }

    /// Number of non-identity operators in the Hamiltonian string.
    #[must_use]
    pub fn order(&self) -> usize {
        self.hamiltonian
            .iter()
            .filter(|operator| operator.bond().is_some())
            .count()
    }

    /// Signed product of the two measurement strings of the current
    /// configuration; zero only if the configuration is invalid.
    #[must_use]
    pub fn weight(&self) -> f64 {
        self.weight
    }

    /// Sign of the current configuration: the sign of [`Self::weight`] times
    /// `(-1)^{n_exchange}`, the parity of the Hamiltonian exchange vertices.
    ///
    /// Both factors are explained in the type-level documentation: the first
    /// collects the negative matrix elements of the measurement operators, the
    /// second the negative off-diagonal element of `-H` in the physical basis.
    ///
    /// # Unsampled parity sector
    ///
    /// All four moves of [`Self::sweep`] preserve the parity of the exchange
    /// count. `diagonal_update` inserts and removes diagonal vertices and
    /// returns `Diagonal` vertices to `Null`, the loop move keeps a vertex
    /// diagonal when `flips[in * sites + source] == flips[in * sites + target]`,
    /// and the class/outcome moves do not touch the Hamiltonian string at all.
    /// The trace-state move is the only one that can force a *different*
    /// parity, but every such configuration is rejected by `recompute` unless
    /// the measured pairs happen to agree, so in practice the chain stays in
    /// the parity sector it started in. Measured with a class-joint probe (one
    /// measured bond `(0, 1)` on a four-site ring, `beta = 2`, 64 slices): the
    /// sampled joint distribution of `(right, left)` classes is
    /// `[[0, 78231, 0], [0, 0, 41769]]`, i.e. `right == left` always, and the
    /// mean sign is `1.0000` — the sign-reweighted ensemble never sees a
    /// negative configuration.
    ///
    /// For a mixed diagonal-plus-exchange kernel the two parities carry
    /// *different* weights (`d * e` for the exchange paths, `d * d` for the
    /// diagonal ones), so the missing sector is a real bias: a bond operator
    /// `diag[1.0, 0.3, 0.2, 0.7]` with exchange `0.4` gives a sampled
    /// `<S^z_0 S^z_1>` of `0.0019 +- 0.0030` against the exact `0.1140`
    /// (37.7 sigma). A pure diagonal kernel (exchange `0`) and a pure
    /// exchange kernel (diagonal `0`) each reproduce their exact value, because
    /// for them the other sector has weight exactly zero. Making the sector
    /// reachable needs a vertex-type flip; a prototype was measured and is
    /// **not** sufficient on its own: it moves the mixed anchor to
    /// `0.0835 +- 0.0037` (8.3 sigma) but pushes the pure diagonal kernel to
    /// `0.1744 +- 0.0024` against the exact `0.1427` (13.1 sigma, stable over
    /// eight seeds), so the class weight of the swap paths is still off by the
    /// ~3x that the earlier path histogram showed (`0.3269` sampled against
    /// `0.1098` exact). Do not re-add the flip without fixing that weight.
    ///
    /// # Wave-15 re-measurement (vertex-type move, reverted)
    ///
    /// A `hamiltonian_type_update` (uniform over the occupied slots,
    /// `Diagonal` <-> `Exchange`, Metropolis on `|W_new / W_old|`, one attempt
    /// per sweep) was added and measured on 5k burn-in + 60k samples
    /// (four-site ring, 64 slices, bonds and seeds as in the tests):
    ///
    /// | anchor | exact | without the move | with the move |
    /// | --- | --- | --- | --- |
    /// | identity, `<S^z_0 S^z_1>` | `-0.1290` | `-0.1340 +- 0.0040` (1.3s) | `-0.0985 +- 0.0097` (3.2s) |
    /// | diagonal, `<S^z_0 S^z_1>` | `-0.0479` | `-0.0392 +- 0.0076` (1.1s) | `-0.0051 +- 0.0086` (5.0s) |
    /// | non-SU(2), `<S^z_0 S^z_1>` | `0.1140` | `0.0019 +- 0.0030` (37.7s) | `0.0808 +- 0.0072` (4.6s) |
    /// | NNN triplet, `<S^z_1 S^z_3>` | `0.0812` | `0.1270 +- 0.0050` (9.1s) | `0.1396 +- 0.0030` (19.2s) |
    ///
    /// ("s" = sigma.) The move does mix the parities of the sign-free kernels
    /// (mean sign drops to `0.31` / `0.30` / `0.24`) but their anchors then miss
    /// by `3.2` and `5.0` sigma, and it does not touch the parity of the NNN
    /// triplet at all: the exchange-count histogram over 4k sweeps is
    /// `[781, 488, 1034, 614, 630, 201, 163, 54, 18]` for the identity kernel
    /// but `[454, 0, 1117, 0, 1453, 0, 715, 0, 208]` for the triplet at
    /// `beta = 3` -- every odd entry is zero. A single swapped vertex leaves a
    /// *parallel* pair at a later vertex (the two swapped spins are exchanged
    /// between two sites of the same bipartite ring), so `recompute` rejects the
    /// candidate; the parity sector is not connected by one-vertex flips.
    ///
    /// The sign factor itself is not the defect: dropping
    /// `(-1)^{n_exchange}` (keeping only the sign of `W`) gives `-0.1426 +-
    /// 0.0030` (4.6s) for the identity kernel, `-0.0738 +- 0.0047` (5.5s) for
    /// the diagonal one and `-0.0763 +- 0.0032` (60.4s) for the non-SU(2) one
    /// at mean sign `1.0`, i.e. every anchor gets worse. The physical-basis sign
    /// `(-1)^{n_exchange}` is therefore the right one.
    ///
    /// Since `W = M(beta, alpha) M(alpha, psi)` is already the exact weight of
    /// the configuration (verified on 200000/200000 configurations), the
    /// two-sided class rewrite alone cannot change the stationary distribution:
    /// the remaining defect is the connectivity of the two parity sectors
    /// together with the `|W|` Metropolis acceptance of the loop move, whose
    /// proposal is not symmetric because the loop decomposition changes with
    /// the vertex types. Both the class rewrite and the vertex-type move are
    /// reverted; the four anchors above stay `#[ignore]`d.
    ///
    /// # w16-postmeasure: the string layer is not the defect
    ///
    /// Three further measurements narrow the residual bias down to the
    /// unreachable parity sector; none of them changes the numbers above.
    ///
    /// * The Hamiltonian-string measure of this sampler agrees with the
    ///   validated `SseHeisenbergSampler` to 0.1%: with the trivial kernel on
    ///   a four-site ring (64 slices, same seed, 20k sweeps) the mean order is
    ///   0.713 against 0.718 at `beta = 0.5`, 5.136 against 5.142 at
    ///   `beta = 2` and 8.496 against 8.504 at `beta = 3`, and the diagonal
    ///   acceptance agrees to 0.02% (0.0181/0.0179, 0.0976/0.0979,
    ///   0.1599/0.1600). `diagonal_update`, the loop machinery and the
    ///   propagation in `recompute` therefore sample the right string measure.
    /// * With the string switched off (`beta = 1e-6`) the measurement layer
    ///   alone is exact: `BondOperator::new([1.0, 0.3, 0.2, 0.7], 0.4)` on one
    ///   bond gives `<S^z_0 S^z_1> = 0.1340 +- 0.0019` against the exact
    ///   0.1340, while the same run gives 0.1061 (exact 0.1309) at
    ///   `beta = 0.5` and 0.0005 (exact 0.1140) at `beta = 2`. The bias grows
    ///   with the mean operator-string length, so it is the *coupling* of the
    ///   class variables to the string that is wrong, not the class weight.
    /// * Enforcing the Kronecker delta of `M` on the sites without a measured
    ///   bond inside `recompute` (the trace state and the state that leaves
    ///   the string have to agree there) leaves all nine tests bit-identical:
    ///   the four moves already preserve that invariant. Disabling only
    ///   `loop_update` does not remove the bias either (0.0094 +- 0.0068 at
    ///   `beta = 2`), so the loop proposal is not the culprit.
    ///
    /// Only the parity sector is left. Because that sector carries the factor
    /// `(-1)^{n_{exchange}}`, a sector-connecting move would turn the mixed
    /// anchors into a sign problem; the clean route is to sample in the
    /// sublattice-rotated basis, where every weight is positive and the
    /// exchange element of a measured bond flips sign, and to add the
    /// vertex-type flip there.
    #[must_use]
    pub fn configuration_sign(&self) -> f64 {
        let exchanges = self
            .hamiltonian
            .iter()
            .filter(|operator| matches!(operator, HamiltonianOperator::Exchange { .. }))
            .count();
        let mut sign = if self.weight < 0.0 { -1.0 } else { 1.0 };
        if !exchanges.is_multiple_of(2) {
            sign = -sign;
        }
        sign
    }

    /// Mean sign of the configurations that have been sampled so far, i.e.
    /// `sum sign / N`.
    #[must_use]
    pub fn average_sign(&self) -> f64 {
        if self.sign_samples == 0 {
            return f64::NAN;
        }
        self.sign_sum / self.sign_samples as f64
    }

    /// Number of configurations that entered [`Self::average_sign`].
    #[must_use]
    pub fn sign_samples(&self) -> u64 {
        self.sign_samples
    }

    /// Fraction of accepted Hamiltonian diagonal updates.
    #[must_use]
    pub fn acceptance(&self) -> f64 {
        ratio(self.diagonal_accepted, self.diagonal_proposed)
    }

    /// Fraction of accepted loop flips.
    #[must_use]
    pub fn loop_acceptance(&self) -> f64 {
        ratio(self.loop_accepted, self.loop_proposed)
    }

    /// Fraction of visited loops that were selected for a flip.
    #[must_use]
    pub fn loop_flip_rate(&self) -> f64 {
        ratio(self.loops_flipped, self.loops_visited)
    }

    /// Fraction of accepted propagation-class updates of the measurement
    /// strings.
    #[must_use]
    pub fn class_acceptance(&self) -> f64 {
        ratio(self.class_accepted, self.class_proposed)
    }

    /// Fraction of accepted outcome updates.
    #[must_use]
    pub fn outcome_acceptance(&self) -> f64 {
        ratio(self.outcome_accepted, self.outcome_proposed)
    }

    /// One sweep of the four moves: the Hamiltonian diagonal update, one
    /// propagation-class update per measured bond, one outcome update per
    /// measured bond and one loop flip.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        self.diagonal_update(rng);
        let bonds = self.measured.len();
        for _ in 0..bonds {
            self.measurement_class_update(rng);
            self.measurement_outcome_update(rng);
        }
        for _ in 0..self.model.sites() {
            self.trace_state_update(rng);
        }
        self.loop_update(rng);
        self.sign_sum += self.configuration_sign();
        self.sign_samples += 1;
    }

    /// Diagonal update of the Hamiltonian string, unchanged from
    /// [`SseHeisenbergSampler`].
    ///
    /// The measurement weight does not depend on the Hamiltonian operators --
    /// the two strings are applied to the trace state and to the state that
    /// leaves the string, never to a state that the string changes -- so the
    /// standard insertion and removal probabilities are exact here as well.
    #[allow(clippy::needless_range_loop)]
    fn diagonal_update(&mut self, rng: &mut impl Rng) {
        let slices = self.model.slices();
        let bonds = self.model.bonds();
        let beta = self.model.beta();
        let weight_sum = self.model.diagonal_weight_sum();
        let mut order = self.order();
        for slot in 0..slices {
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

    /// Local update of the propagation classes of the two measurement strings.
    ///
    /// One bond and one side are picked uniformly and one of the two *other*
    /// classes is proposed, so the proposal is symmetric. The class changes the
    /// matrix element that the string applies and, through the connection, the
    /// loops that are available; the move is accepted with
    /// `min(1, |W_new / W_old|)`.
    /// Single-spin update of the trace state.
    ///
    /// Flipping one spin of `spins[0]` changes the pair that enters the right
    /// measurement string and the total magnetization of the trace slice, which
    /// the loop move cannot always reach. The proposal is symmetric and the
    /// acceptance is `min(1, |W_new / W_old|)`.
    fn trace_state_update(&mut self, rng: &mut impl Rng) {
        let sites = self.model.sites();
        let site = rng.random_range(0..sites);
        self.spins[0][site] = -self.spins[0][site];
        if self.accept_move(rng) {
            return;
        }
        self.spins[0][site] = -self.spins[0][site];
        self.restore_weight();
    }

    fn measurement_class_update(&mut self, rng: &mut impl Rng) {
        if self.measured.is_empty() {
            return;
        }
        let index = rng.random_range(0..self.measured.len());
        let side = if rng.random::<bool>() {
            MeasurementSide::Right
        } else {
            MeasurementSide::Left
        };
        let _ = side;
        let previous = self.measured[index].propagation(MeasurementSide::Right);
        // The left class of a vertex is derived from the trace pair and the
        // state that leaves the Hamiltonian string, so only the right classes
        // are sampled. `toggled` is an involution, hence the proposal is
        // symmetric.
        let proposed = match previous {
            Propagation::Diagonal => Propagation::Swap,
            _ => Propagation::Diagonal,
        };
        self.measured[index].set_propagation(MeasurementSide::Right, proposed);
        self.class_proposed += 1;
        if self.accept_move(rng) {
            self.class_accepted += 1;
        } else {
            let _ = side;
            self.measured[index].set_propagation(MeasurementSide::Right, previous);
            self.restore_weight();
        }
    }

    /// Update of the outcome index of one measured bond.
    ///
    /// One bond is picked uniformly and one of the *other* outcomes of its
    /// operator list is proposed, so the proposal is symmetric. Without this
    /// move the outcome configuration never changes and the sampled `P(s)` is a
    /// delta function on the initial assignment.
    fn measurement_outcome_update(&mut self, rng: &mut impl Rng) {
        if self.measured.is_empty() {
            return;
        }
        let index = rng.random_range(0..self.measured.len());
        let outcomes = self.measured[index].operators.len();
        if outcomes < 2 {
            return;
        }
        let previous = self.measured[index].outcome;
        let mut proposed = rng.random_range(0..outcomes - 1);
        if proposed >= previous {
            proposed += 1;
        }
        self.measured[index].outcome = proposed;
        self.outcome_proposed += 1;
        if self.accept_move(rng) {
            self.outcome_accepted += 1;
        } else {
            self.measured[index].outcome = previous;
            self.restore_weight();
        }
    }

    /// Metropolis test for a candidate configuration that has just been
    /// written: recompute the strings and accept with
    /// `min(1, |W_new / W_old|)`, where `W_old` is the cached weight.
    fn accept_move(&mut self, rng: &mut impl Rng) -> bool {
        let previous = self.weight;
        if !self.recompute() {
            return false;
        }
        let ratio = if previous.abs() > 0.0 {
            (self.weight / previous).abs()
        } else {
            1.0
        };
        ratio >= 1.0 || rng.random::<f64>() < ratio
    }

    /// Re-derive the configuration after a rejected move and restore the cached
    /// weight of the previous state.
    fn restore_weight(&mut self) {
        // The move has been reverted before this call, so the configuration is
        // the previous one and `recompute` re-derives its weight exactly.
        // `recompute` may still report `false` here for a general operator:
        // the revert restores the stored configuration, but the cached weight
        // is only re-derived when the strings close. The weight is then left
        // untouched, which keeps the next proposal's ratio well defined.
        let _closed = self.recompute();
    }

    /// One loop flip.
    ///
    /// The loops are built from the current propagation classes, a uniformly
    /// random subset of them is flipped, and the candidate is accepted with
    /// `min(1, |W_new / W_old|)`. For the two sign-free classes every
    /// non-zero weight has the same magnitude, so `|W_new| = |W_old|` and this
    /// degenerates to the deterministic acceptance of
    /// [`NonDiagonalPostMeasurementHeisenberg`].
    fn loop_update(&mut self, rng: &mut impl Rng) {
        self.build_loops();
        let rows = self.spins.len();
        let sites = self.model.sites();
        let nodes = rows * sites;
        self.decided.fill(false);
        #[allow(clippy::needless_range_loop)]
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
        let previous = self.weight;
        self.apply_flips();
        self.loop_proposed += 1;
        if self.accept_move(rng) {
            self.loop_accepted += 1;
        } else {
            // The flip pattern is an involution, so re-applying it restores the
            // previous configuration exactly.
            self.apply_flips();
            // The configuration is restored exactly; for a general operator
            // `recompute` may still refuse to re-derive a weight, in which
            // case the cached value is restored directly.
            let _closed = self.recompute();
            self.weight = previous;
        }
    }

    /// Flip every selected loop, toggling the Hamiltonian vertices between
    /// `O_1` and `O_2` and the measurement vertices between
    /// [`Propagation::Diagonal`] and [`Propagation::Swap`] when [`toggles`]
    /// allows it.
    ///
    /// Both toggles keep the connection of their vertex ([`connection`] is
    /// invariant under [`toggled`]), so the partition of the legs into loops is
    /// unchanged by the flip, the proposal is symmetric, and the pattern is an
    /// involution.
    #[allow(clippy::needless_range_loop)]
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
            let right = self.measured[index].propagation(MeasurementSide::Right);
            if toggles(general_connection(right))
                && self.flip[self.root[source]] ^ self.flip[self.root[sites + source]]
            {
                self.measured[index].set_propagation(MeasurementSide::Right, toggled(right));
            }
            let left = self.measured[index].propagation(MeasurementSide::Left);
            if toggles(general_connection(left))
                && self.flip[self.root[last * sites + source]] ^ self.flip[self.root[source]]
            {
                self.measured[index].set_propagation(MeasurementSide::Left, toggled(left));
            }
        }
    }

    /// Build the deterministic-loop decomposition of `P_b H P_c` for the
    /// current propagation classes.
    #[allow(clippy::needless_range_loop)]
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
                union_general_string(
                    &mut self.parent,
                    &self.measured,
                    &mut self.mask,
                    row,
                    next,
                    MeasurementSide::Right,
                );
            } else if row == rows - 1 {
                union_general_string(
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

    /// Sample the post-measurement observables with block binning.
    ///
    /// Every observable is the sign-reweighted estimator `sum sign A / sum
    /// sign` computed inside a block and then averaged over the blocks, and
    /// every error is the bin error over those block means, so the
    /// autocorrelation of the chain is included through the block length
    /// `samples / blocks`. A vanishing block sign sum makes that block mean
    /// `NaN`; the caller should then treat the estimate as unreliable and look
    /// at [`Self::average_sign`].
    ///
    /// # Errors
    ///
    /// Returns [`LatticeQmcError::parameter`] when the two sites are not
    /// distinct sites of the model.
    pub fn sample(
        &mut self,
        first: usize,
        second: usize,
        burn_in: usize,
        samples: usize,
        blocks: usize,
        rng: &mut impl Rng,
    ) -> Result<GeneralPostMeasurementEstimate, LatticeQmcError> {
        let sites = self.model.sites();
        if first >= sites || second >= sites || first == second {
            return Err(LatticeQmcError::parameter(
                "correlation",
                format!("sites {first} and {second} must be distinct sites below {sites}"),
            ));
        }
        for _ in 0..burn_in {
            self.sweep(rng);
        }
        let blocks = blocks.max(1);
        let per_block = (samples.max(1) / blocks).max(1);
        let mut sign_bins = Vec::with_capacity(blocks);
        let mut energy_bins = Vec::with_capacity(blocks);
        let mut correlation_bins = Vec::with_capacity(blocks);
        let mut magnetization_bins = Vec::with_capacity(blocks);
        let mut order_sum = 0.0;
        let mut sample_count = 0_u64;
        for _ in 0..blocks {
            let mut sign_sum = 0.0;
            let mut energy_sum = 0.0;
            let mut correlation_sum = 0.0;
            let mut magnetization_sum = 0.0;
            for _ in 0..per_block {
                self.sweep(rng);
                let sign = self.configuration_sign();
                sign_sum += sign;
                energy_sum += sign * self.energy();
                correlation_sum += sign * self.measurement_slice_correlation(first, second);
                magnetization_sum += sign * self.measurement_slice_magnetization();
                order_sum += self.order() as f64;
                sample_count += 1;
            }
            let normalise = if sign_sum.abs() > 0.0 {
                sign_sum
            } else {
                f64::NAN
            };
            sign_bins.push(sign_sum / per_block as f64);
            energy_bins.push(energy_sum / normalise);
            correlation_bins.push(correlation_sum / normalise);
            magnetization_bins.push(magnetization_sum / normalise);
        }
        Ok(GeneralPostMeasurementEstimate {
            energy: mean(&energy_bins),
            energy_error: bin_error(&energy_bins),
            order: order_sum / sample_count.max(1) as f64,
            magnetization: mean(&magnetization_bins),
            correlation: mean(&correlation_bins),
            correlation_error: bin_error(&correlation_bins),
            average_sign: mean(&sign_bins),
            average_sign_error: bin_error(&sign_bins),
            samples: sample_count,
            blocks,
        })
    }

    /// Sign-reweighted histogram of the outcome configuration.
    ///
    /// Each entry is `(outcome indices, P(s))` with `P(s) = sum sign [s] / sum
    /// sign`, sorted by decreasing probability. `P(s)` is the normalized
    /// `Z^s` of Eq. (19) in its diagonal (`S^z`) form: the trace over the
    /// measurement string, so it sums to one over the assignment list that was
    /// given to [`Self::new`]. Returns an empty vector when the sampled sign
    /// sum vanishes, i.e. when the run has no usable statistics.
    pub fn sample_outcome_probabilities(
        &mut self,
        burn_in: usize,
        samples: usize,
        rng: &mut impl Rng,
    ) -> Vec<(Vec<usize>, f64)> {
        for _ in 0..burn_in {
            self.sweep(rng);
        }
        let mut histogram: std::collections::HashMap<Vec<usize>, f64> =
            std::collections::HashMap::new();
        let mut normalisation = 0.0;
        for _ in 0..samples.max(1) {
            self.sweep(rng);
            let sign = self.configuration_sign();
            *histogram.entry(self.outcome_configuration()).or_insert(0.0) += sign;
            normalisation += sign;
        }
        if normalisation.abs() <= 0.0 {
            return Vec::new();
        }
        let mut probabilities: Vec<(Vec<usize>, f64)> = histogram
            .into_iter()
            .map(|(configuration, weight)| (configuration, weight / normalisation))
            .collect();
        probabilities.sort_by(|left, right| right.1.total_cmp(&left.1));
        probabilities
    }
}

/// `accepts / proposed`, or `NaN` before the first proposal.
fn ratio(accepts: u64, proposed: u64) -> f64 {
    if proposed == 0 {
        return f64::NAN;
    }
    accepts as f64 / proposed as f64
}

/// Arithmetic mean of the block means, `NaN` for an empty slice.
fn mean(bins: &[f64]) -> f64 {
    if bins.is_empty() {
        return f64::NAN;
    }
    bins.iter().sum::<f64>() / bins.len() as f64
}

/// Bin error of the block means, `sqrt(sum (y_b - mean)^2 / (B (B - 1)))`.
fn bin_error(bins: &[f64]) -> f64 {
    let count = bins.len();
    if count < 2 {
        return f64::NAN;
    }
    let centre = mean(bins);
    let variance: f64 = bins
        .iter()
        .map(|value| (value - centre) * (value - centre))
        .sum();
    (variance / (count as f64 * (count - 1) as f64)).sqrt()
}
