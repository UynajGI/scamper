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
//! Eqs. (18)-(26). [`NonDiagonalPostMeasurementHeisenberg`] implements the
//! sign-free nearest-neighbour singlet class of that algorithm (Sec. III C,
//! item (a)); see its documentation for the operator string and the sign
//! rule.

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
    Singlet,
    /// Triplet outcome, `s = 1`, `P^1 = 3/4 + S_j . S_k` (Baweja Eq. 8).
    ///
    /// Accepted by the public API but rejected at construction: only the
    /// nearest-neighbour singlet class is sampled (see the type-level docs of
    /// [`NonDiagonalPostMeasurementHeisenberg`]).
    Triplet,
}

/// One non-identity term of the decomposition of a bond projector into the
/// local operators `O_d` of Baweja Eqs. (20)-(22).
///
/// The singlet projector `P^0 = (O_1^0 - O_2^0)/2` (Eq. (20), rotated into the
/// sublattice basis used here) contains only `d = 1` and `d = 2` operators,
/// which is why the singlet measurement string has no identity vertex and no
/// diagonal (type 0 <-> type 1) moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MeasurementOperator {
    /// `d = 1`, diagonal in the `S^z` basis: `O_1^0 = 1/2 - 2 S_j^z S_k^z`.
    /// Non-zero only on an antiparallel pair.
    Diagonal,
    /// `d = 2`, the exchange operator `S_j^+ S_k^- + S_j^- S_k^+`.
    /// Non-zero only on an antiparallel pair.
    Exchange,
}

/// One measured bond together with the operator type carried by each of the
/// two measurement strings (`P_c` and `P_b` of Baweja Eq. (25)).
#[derive(Debug, Clone, Copy)]
struct MeasuredBond {
    source: usize,
    target: usize,
    outcome: BondOutcome,
    /// Operator type in the right (`P_c`) string, applied to the trace state.
    right: MeasurementOperator,
    /// Operator type in the left (`P_b`) string, which must restore the trace
    /// state.
    left: MeasurementOperator,
}

impl MeasuredBond {
    const fn operator(self, side: MeasurementSide) -> MeasurementOperator {
        match side {
            MeasurementSide::Right => self.right,
            MeasurementSide::Left => self.left,
        }
    }

    fn set_operator(&mut self, side: MeasurementSide, operator: MeasurementOperator) {
        match side {
            MeasurementSide::Right => self.right = operator,
            MeasurementSide::Left => self.left = operator,
        }
    }
}

/// Which of the two measurement strings a bond operator belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MeasurementSide {
    /// `P_c`: acts on the trace state and produces the first propagated state.
    Right,
    /// `P_b`: acts after the Hamiltonian string and must restore the trace.
    Left,
}

/// One slot of the Hamiltonian operator string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HamiltonianOperator {
    Null,
    Diagonal { bond: usize },
    Exchange { bond: usize },
}

impl HamiltonianOperator {
    const fn bond(self) -> Option<usize> {
        match self {
            Self::Null => None,
            Self::Diagonal { bond } | Self::Exchange { bond } => Some(bond),
        }
    }

    const fn toggled(self) -> Self {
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
/// # Supported class
///
/// Only the sign-free class of Sec. III C item (a) is implemented: singlet
/// outcomes on non-overlapping nearest-neighbour bonds of the (bipartite)
/// graph. For this class the total number of type-2 (`Exchange`) operators in
/// `P_b H P_c` is even for every allowed configuration, because each type-2
/// operator acts on a nearest-neighbour bond and therefore changes the
/// staggered magnetization by `±2`. Hence every weight of
/// `C_a^H C_b^s C_c^s` (Eqs. 15, 23) is positive and the average sign is
/// `+1`; [`Self::average_sign`] records the parity
/// `(-1)^(L_2^H + L_2^b + L_2^c)` explicitly as a diagnostic.
///
/// In the sublattice-rotated basis used by [`SseHeisenbergModel`] the same
/// statement is manifest: the rotated singlet projector is
/// `P~^0 = (O_1^0 + O_2^0)/2`, so both operator types carry the positive
/// weight `1/2` and a boolean matrix element, exactly like the positive
/// decomposition of `-H`.
///
/// Triplet outcomes on next-nearest-neighbour bonds are the second sign-free
/// class of Sec. III C item (b); they are *not* implemented (see
/// [`BondOutcome::Triplet`]) because their measurement string also needs
/// type-0 operators and the associated diagonal updates, plus a loop
/// decomposition that distinguishes the `O_1^1` (parallel-spin) vertices of
/// Fig. 4. Generic outcomes are sign-problematic in any site-local basis.
#[derive(Debug, Clone)]
pub struct NonDiagonalPostMeasurementHeisenberg {
    model: SseHeisenbergModel,
    measured: Vec<MeasuredBond>,
    hamiltonian: Vec<HamiltonianOperator>,
    /// Propagated spin states. Row `0` is the trace state, i.e. the
    /// `tau = 0` measurement slice; row `k + 1` is the state entering
    /// Hamiltonian slot `k` and row `slices + 1` is the state entering `P_b`.
    spins: Vec<Vec<i8>>,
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
    /// of the model graph. The initial configuration is a random spin state
    /// with every measured pair forced into an antiparallel (singlet) pair.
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
                            "singlet outcomes are only sign-free on nearest-neighbour bonds \
                             of the model graph",
                        ));
                    }
                }
                BondOutcome::Triplet => {
                    return Err(LatticeQmcError::parameter(
                        "outcome",
                        "triplet outcomes are not implemented; only the sign-free \
                         nearest-neighbour singlet class is available",
                    ));
                }
            }
            used[source] = true;
            used[target] = true;
            bonds.push(MeasuredBond {
                source,
                target,
                outcome,
                right: MeasurementOperator::Diagonal,
                left: MeasurementOperator::Diagonal,
            });
        }

        let slices = model.slices();
        let rows = slices + 2;
        let mut trace: Vec<i8> = (0..sites)
            .map(|_| if rng.random::<bool>() { 1 } else { -1 })
            .collect();
        for bond in &bonds {
            // A singlet projector annihilates the parallel pair, so the
            // measurement slice only carries antiparallel measured pairs.
            trace[bond.target] = -trace[bond.source];
        }
        Ok(Self {
            measured: bonds,
            hamiltonian: vec![HamiltonianOperator::Null; slices],
            spins: vec![trace; rows],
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

    /// Physical Heisenberg energy `-<n>/beta + J N_b/4`.
    pub fn energy(&self) -> f64 {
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
    /// The nearest-neighbour singlet class is sign-free, so this is `+1` for
    /// every configuration and the estimate is exactly `1.0`; a value below
    /// one would indicate a sign problem (or a bug in the operator string).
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
            if bond.right == MeasurementOperator::Exchange {
                parity += 1;
            }
            if bond.left == MeasurementOperator::Exchange {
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

    /// One sweep: Hamiltonian diagonal update, then the deterministic loop
    /// update of the full measurement/Hamiltonian string.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        self.diagonal_update(rng);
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

    /// Deterministic-loop decomposition of `P_b H P_c` (Baweja Appendix A).
    ///
    /// The connection rules are the ones of
    /// [`SseHeisenbergSampler`]: a non-identity operator pairs its two input
    /// legs and its two output legs, and every other site propagates straight
    /// through. For a singlet measurement operator the same rule applies,
    /// because both `O_1^0` and `O_2^0` act only on the antiparallel pair, so
    /// flipping the pair keeps the vertex allowed while toggling the operator
    /// type (Baweja Fig. 4, upper row).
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
            if row == 0 || row == rows - 1 {
                union_measurement_string(
                    &mut self.parent,
                    &self.measured,
                    &mut self.mask,
                    row,
                    next,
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
        self.loop_proposed += 1;
        if self.recompute() && self.check == self.spins {
            self.loop_accepted += 1;
        } else {
            // The flip pattern is an involution, so re-applying it restores the
            // previous configuration exactly.
            self.apply_flips();
        }
    }

    /// Flip every loop that was selected, toggling the operator types of the
    /// bonds whose input and output legs end up in differently flipped loops.
    ///
    /// The flip pattern is an involution, so calling this twice restores the
    /// previous configuration (including the operator types).
    fn apply_flips(&mut self) {
        let rows = self.spins.len();
        let sites = self.model.sites();
        for row in 0..rows {
            for site in 0..sites {
                if self.flip[self.root[row * sites + site]] {
                    let flipped = -self.spins[row][site];
                    self.spins[row][site] = flipped;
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
            // row 0.
            if self.flip[self.root[source]] ^ self.flip[self.root[sites + source]] {
                let operator = self.measured[index].operator(MeasurementSide::Right);
                self.measured[index].set_operator(MeasurementSide::Right, toggled(operator));
            }
            if self.flip[self.root[last * sites + source]] ^ self.flip[self.root[source]] {
                let operator = self.measured[index].operator(MeasurementSide::Left);
                self.measured[index].set_operator(MeasurementSide::Left, toggled(operator));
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

fn toggled(operator: MeasurementOperator) -> MeasurementOperator {
    match operator {
        MeasurementOperator::Diagonal => MeasurementOperator::Exchange,
        MeasurementOperator::Exchange => MeasurementOperator::Diagonal,
    }
}

fn is_nearest_neighbor(model: &SseHeisenbergModel, source: usize, target: usize) -> bool {
    model
        .graph()
        .neighbors(source)
        .iter()
        .any(|neighbor| neighbor.site == target)
}

fn union_measurement_string(
    parent: &mut [usize],
    bonds: &[MeasuredBond],
    mask: &mut [bool],
    row: usize,
    next: usize,
) {
    let sites = mask.len();
    mask.fill(false);
    for bond in bonds {
        mask[bond.source] = true;
        mask[bond.target] = true;
        // Both `O_1^0` and `O_2^0` act only on the antiparallel pair, so the
        // same-time connection of the deterministic-loop update applies
        // (Baweja Fig. 4, upper row).
        union(parent, row * sites + bond.source, row * sites + bond.target);
        union(
            parent,
            next * sites + bond.source,
            next * sites + bond.target,
        );
    }
    for (site, measured) in mask.iter().enumerate() {
        if !measured {
            union(parent, row * sites + site, next * sites + site);
        }
    }
}

/// Apply one measurement string to `input`, writing the propagated state into
/// `output`. Returns `false` when an operator annihilates the configuration
/// (Baweja Fig. 4: `O_1^0` and `O_2^0` both require an antiparallel pair).
fn apply_measurement_string(
    bonds: &[MeasuredBond],
    side: MeasurementSide,
    input: &[i8],
    output: &mut [i8],
) -> bool {
    output.copy_from_slice(input);
    for bond in bonds {
        debug_assert_eq!(
            bond.outcome,
            BondOutcome::Singlet,
            "only singlet outcomes are constructed"
        );
        let parallel = input[bond.source] == input[bond.target];
        match bond.operator(side) {
            MeasurementOperator::Diagonal => {
                if parallel {
                    return false;
                }
            }
            MeasurementOperator::Exchange => {
                if parallel {
                    return false;
                }
                output.swap(bond.source, bond.target);
            }
        }
    }
    true
}

fn find(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

fn union(parent: &mut [usize], first: usize, second: usize) {
    let first_root = find(parent, first);
    let second_root = find(parent, second);
    if first_root != second_root {
        parent[second_root] = first_root;
    }
}
