//! Finite-strength (weak) measurements in the Heisenberg post-measurement SSE.
//!
//! Baweja, Luitz & Garratt 2025 (DOI 10.1103/2tx2-7z18), Sec. III B, replace the
//! projectors of Eqs. (7)-(9) by the Kraus operators of Eq. (27),
//!
//! `W_(jk)^s = w_s exp[(s - 1/2) mu S_j . S_k]`, `s = 0, 1`,
//!
//! with `mu` the measurement strength and the real constants `w_s >= 0` fixed
//! by `sum_s (W_(jk)^s)^2 = 1`. The post-measurement ensemble for a set `B` of
//! non-overlapping bonds and outcomes `s` is
//!
//! `rho_mu^s ∝ W^s e^{-beta H} W^s`, `W^s = prod_((jk) in B) W_(jk)^(s_(jk))`,
//!
//! so that its partition function is `Z_mu^s = Tr[W^s e^{-beta H} W^s]`
//! (Eqs. 28-29). `mu = 0` gives the unmeasured thermal state and
//! `mu -> infinity` the projective measurement of Sec. III A.
//!
//! # Operator-string weights
//!
//! `S_j . S_k` has eigenvalue `-3/4` on the singlet and `+1/4` on the triplet
//! subspace, so on the projectors of Eqs. (7)-(8)
//!
//! `W^0 = N (P^0 + e^{-mu/2} P^1)`, `W^1 = N (e^{-mu/2} P^0 + P^1)`,
//! `N = 1 / sqrt(1 + e^{-mu})`,
//!
//! and `(W^0)^2 + (W^1)^2 = 1` identically. Expanding the projectors in the
//! local operators of Eqs. (20)-(22) gives the per-bond coefficients of
//! Eq. (31). Writing `y = e^{-mu/2}` and normalizing each bond by the
//! `d = 1, 2` coefficient (a shared constant that drops out of every
//! expectation value), the **magnitudes** of the vertex weights are
//!
//! | outcome `s` | `O_0` | `O_1` | `O_2` |
//! |---|---|---|---|
//! | singlet, `s = 0` | `y` | `(1 - y)/2` | `(1 - y)/2` |
//! | triplet, `s = 1` | `(1 + y)/2` | `(1 - y)/2` | `(1 - y)/2` |
//!
//! The `O_2` coefficient carries the sign `(-1)^(1-s)` of Eq. (32), which is
//! tracked by [`WeakMeasurementHeisenberg::configuration_sign`]. In the
//! normalized form above, `C_(d,mu)^s = 2^(L_0) [e^(mu/2) - 1]^(-L_0)
//! (-1)^(L_2)` of Eq. (32) is the ratio `w(O_0)/w(O_1)`:
//! `2 y/(1 - y) = 2 [e^(mu/2) - 1]^(-1)` for singlets and
//! `(1 + y)/(1 - y) = coth(mu/4) = [tanh(mu/4)]^(-1)` for triplets, matching
//! Eqs. (31)-(32).
//!
//! Because each bond contributes exactly one operator to each of the two
//! measurement strings, the expansion of `W^s` is **finite and exact** at any
//! `mu`, unlike the fixed-length truncation of the inhomogeneous imaginary-time
//! scheme of Appendix B: `W^s` appears once on either side of `e^{-beta H}`, so
//! the operator string is the projective one of Eq. (25),
//!
//! `alpha -> W_c^s -> H string -> W_b^s -> alpha`,
//!
//! with only the vertex weights changed. In particular `mu` does not enter as
//! an extra imaginary-time direction and the observable is evaluated in the
//! trace state `|alpha>` between the two strings, i.e. between the two Kraus
//! operators, exactly as in Eq. (26) for the projective case.
//!
//! # Limits
//!
//! * `mu = 0` (`y = 1`): `W^0 = W^1 = 1/sqrt(2)`, so both measurement strings
//!   are pure identity, `Z_0^s = Tr e^{-beta H}` and every post-measurement
//!   expectation value reduces to its thermal value.
//! * `mu -> infinity` (`y -> 0`): `W^0 -> P^0`, `W^1 -> P^1`, and the vertex
//!   weights `(0, 1/2, 1/2)` are exactly the projective coefficients of
//!   Eq. (20). Singlet outcomes then never use `O_0^0`, so the algorithm
//!   reproduces [`super::post_measurement::NonDiagonalPostMeasurementHeisenberg`].
//!
//! # Update
//!
//! The Hamiltonian string keeps the diagonal update of the thermal SSE. The two
//! measurement strings are sampled by
//!
//! * a local, *state-preserving* resampling of one vertex. `O_0^s` and `O_1^s`
//!   leave the measured pair unchanged while `O_2^s` exchanges it, so only
//!   `O_0 <-> O_1` can be changed locally without touching the rest of the
//!   string: on an antiparallel pair a singlet vertex is resampled between
//!   `(O_0^0, O_1^0)` with probabilities `(2y, 1 - y)/(1 + y)`, and on a
//!   parallel pair a triplet vertex between `(O_0^1, O_1^1)` with probabilities
//!   `((1 + y)/2, (1 - y)/2)`. A singlet on a parallel pair and a triplet
//!   `O_1^1` on an antiparallel pair are annihilated, so a singlet vertex on a
//!   parallel pair is frozen to `O_0^0`; and
//! * the deterministic-loop update of Baweja Appendix A / Fig. 4 over the whole
//!   `W_b H W_c` string, which toggles `O_1 <-> O_2` at the non-identity
//!   measurement vertices. Both weights are `(1 - y)/2`, so the flip is
//!   weight neutral exactly as in the projective case and every allowed flip is
//!   accepted.
//!
//! `O_2^s` states are therefore reached through the loop update (which flips
//! the pair together with the operator type), never through the local update:
//! the same division of labour as in the projective triplet algorithm.
//!
//! # Sign
//!
//! The two sign-free classes of Baweja Sec. III C survive at finite `mu`. A
//! singlet on a nearest-neighbour bond of a bipartite graph has `O_2`
//! coefficient `-(1 - y)/2` in each string, and the closure condition
//! `langle alpha | W_b H_a W_c | alpha rangle = 1` forces the total number of
//! `O_2` operators in `W_b H_a W_c` to be even, so
//! `(-1)^(L_2^H + L_2^b + L_2^c) = +1` for every allowed configuration. A
//! triplet on a bond whose endpoints share a sublattice has a positive `O_2`
//! coefficient and its hops do not change the staggered magnetization, so only
//! `L_2^H` has to be even and again every weight is positive.
//! [`WeakMeasurementHeisenberg::average_sign`] records the parity as a
//! diagnostic; it is exactly `+1` for both classes at every `mu`.
//!
//! # What is implemented and what is missing
//!
//! Implemented and validated (see `tests/lattice/sse_heisenberg.rs`):
//!
//! * one weak measurement (or any non-overlapping set) with a uniform `mu`,
//!   finite or projective, for the two sign-free outcome classes;
//! * the `mu = 0` thermal limit, which is reproduced exactly (the vertex
//!   weights collapse to pure identity and the sampler becomes the thermal
//!   SSE);
//! * the `mu -> infinity` limit, which reproduces the projective
//!   nearest-neighbour singlet ensemble;
//! * the measured-pair orientation statistics and the unmeasured probe
//!   correlations against an explicit Kraus-operator ED on a four-site chain;
//! * the post-measurement energy `Tr[W^s e^(-beta H) W^s H] / Z_mu^s` against
//!   the same Kraus ED, from the measured-slice correlations.
//!
//! Not implemented:
//!
//! * the *inhomogeneous imaginary-time* scheme of Baweja Appendix B, where `mu`
//!   enters as an extra imaginary-time direction with a *variable* length
//!   measurement string (Eqs. B1-B7) and observables are estimated with the
//!   compressed-time average of Eq. (C2). [`Self`] does not need it: the
//!   three-term expansion of `W^s` is finite, so a fixed-length measurement
//!   string with one operator per bond is exact at any `mu`. The two schemes
//!   differ in cost and in how `mu` scales with system size, not in the
//!   ensemble they sample;
//! * weak measurements with *bond-dependent* strengths, with continuous
//!   outcomes, or of quantities other than `S_j . S_k`;
//! * a Carlo.rs adapter.
//!
//! # Energy estimator
//!
//! [`Self::energy`] estimates the post-measurement energy from the measured
//! `S^z S^z` correlations of the trace state, using the weak SU(2) symmetry of
//! `rho_mu^s`: `sum_b J <S_i . S_j> = 3 J sum_b <S_i^z S_j^z>`. The
//! expansion-order value `-<n>/beta + J N_b/4` is kept as
//! [`Self::beta_derivative_energy`], which estimates `-d ln Z_mu^s / d beta`
//! rather than the post-measurement `<H>`; see that method for why the two
//! differ and for its diagnostic use as a check of the vertex weights.

use rand::{Rng, RngExt};

use crate::lattice::error::LatticeQmcError;

use super::model::SseHeisenbergModel;
use super::post_measurement::{
    apply_measurement_string, connection, find, is_nearest_neighbor, toggled, toggles,
    trace_state_energy, union, union_measurement_string, BondOutcome, HamiltonianOperator,
    MeasuredBond, MeasurementSide, Propagation,
};

/// Post-measurement SSE for finite-strength (weak) measurements of
/// `S_(jk)^2` on non-overlapping bonds.
///
/// Samples the ensemble `rho_mu^s ∝ W^s e^{-beta H} W^s` of Baweja, Luitz &
/// Garratt 2025, Eqs. (27)-(29), by importance sampling the operator string
/// `alpha -> W_c^s -> H string -> W_b^s -> alpha` with the finite-`mu` vertex
/// weights of Eqs. (31)-(32). See the [module documentation](self) for the
/// weights, the two limits and the sign rule.
///
/// The supported outcomes and their sign-freedom conditions are the ones of
/// [`super::post_measurement::NonDiagonalPostMeasurementHeisenberg`]: singlet
/// outcomes on nearest-neighbour bonds of the bipartite graph, triplet
/// outcomes on bonds whose endpoints share a sublattice, and any mixture of
/// the two.
#[derive(Debug, Clone)]
pub struct WeakMeasurementHeisenberg {
    model: SseHeisenbergModel,
    measured: Vec<MeasuredBond>,
    hamiltonian: Vec<HamiltonianOperator>,
    /// Propagated spin states. Row `0` is the trace state, i.e. the `tau = 0`
    /// measurement slice; row `k + 1` is the state entering Hamiltonian slot
    /// `k` and row `slices + 1` is the state entering the left (`W_b`) string.
    spins: Vec<Vec<i8>>,
    /// Measurement strength `mu`. `mu = 0` is the unmeasured limit.
    mu: f64,
    /// `y = exp(-mu/2)`, the single number that carries the `mu` dependence of
    /// the vertex weights: `0 < y <= 1`.
    decay: f64,
    diagonal_proposed: u64,
    diagonal_accepted: u64,
    vertex_updates: u64,
    vertex_changes: u64,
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

impl WeakMeasurementHeisenberg {
    /// Build the sampler for a fixed set of measured bonds, outcomes and
    /// measurement strength `mu >= 0`.
    ///
    /// `measured` lists `((j, k), outcome)` pairs; the pairs must not share a
    /// site. Singlet outcomes require `(j, k)` to be a nearest-neighbour bond
    /// of the model graph, triplet outcomes require the two endpoints to lie
    /// on the same sublattice. `mu = 0` builds the unmeasured (thermal)
    /// ensemble; large `mu` approaches the projective limit. Both measurement
    /// strings start from identity vertices, which the local vertex update
    /// relaxes in the first sweep.
    pub fn new(
        model: SseHeisenbergModel,
        measured: Vec<((usize, usize), BondOutcome)>,
        mu: f64,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        if !mu.is_finite() || mu < 0.0 {
            return Err(LatticeQmcError::parameter(
                "mu",
                "the measurement strength must be finite and non-negative",
            ));
        }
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
                }
            }
            used[source] = true;
            used[target] = true;
            bonds.push(MeasuredBond {
                source,
                target,
                outcome,
                // Both strings start from identity: `O_0^0` has weight
                // `y > 0` for singlets at finite mu, and `O_0^1 = 1` is the
                // projective triplet start of Sec. III C.
                right: Propagation::Identity,
                left: Propagation::Identity,
            });
        }

        let slices = model.slices();
        let rows = slices + 2;
        let trace: Vec<i8> = (0..sites)
            .map(|_| if rng.random::<bool>() { 1 } else { -1 })
            .collect();
        Ok(Self {
            measured: bonds,
            hamiltonian: vec![HamiltonianOperator::Null; slices],
            spins: vec![trace; rows],
            mu,
            decay: (-0.5 * mu).exp(),
            model,
            diagonal_proposed: 0,
            diagonal_accepted: 0,
            vertex_updates: 0,
            vertex_changes: 0,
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

    /// Measurement strength `mu`.
    pub const fn measurement_strength(&self) -> f64 {
        self.mu
    }

    /// `exp(-mu/2)`, the `mu`-dependent factor of every vertex weight.
    pub const fn decay(&self) -> f64 {
        self.decay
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

    /// Post-measurement energy `Tr[W^s e^(-beta H) W^s H] / Z_mu^s`, the
    /// finite-`mu` analogue of Eq. (18) with `A = H`.
    ///
    /// `W^s` and `H` are SU(2) symmetric, so `rho_mu^s` keeps the weak SU(2)
    /// symmetry of the thermal state and `<S_j . S_k>_mu^s =
    /// 3 <S_j^z S_k^z>_mu^s` for every `mu` (Baweja Secs. III A-III B). The
    /// estimator is therefore
    ///
    /// `3 J sum_b <S_i^z S_j^z>_mu^s`,
    ///
    /// with every correlator taken from the trace state `|alpha>` between the
    /// two Kraus strings, where the module documentation places observables at
    /// every `mu`.
    ///
    /// The expansion order of the Hamiltonian string does *not* estimate this
    /// quantity; see [`Self::beta_derivative_energy`].
    pub fn energy(&self) -> f64 {
        trace_state_energy(&self.model, &self.spins[0])
    }

    /// `-d ln Z_mu^s / d beta = -<n>/beta + J N_b/4`, the energy conjugate to
    /// the inverse temperature of the sampled partition function
    /// `Z_mu^s = Tr[W^s e^(-beta H) W^s]`.
    ///
    /// As in the projective family this is *not* the post-measurement energy
    /// [`Self::energy`]: the derivative inserts `H` between the two Kraus
    /// strings, `-d ln Z_mu^s/d beta = Tr[W^s H e^(-beta H) W^s]/Z_mu^s`,
    /// whereas the post-measurement expectation value keeps the second
    /// `W^s` next to `H`. The two coincide only at `mu = 0`, where both Kraus
    /// operators are multiples of the identity, and otherwise differ by an
    /// `O(1)` amount that grows with `mu` (on the end bond `(0,1)` of the open
    /// four-site chain at `beta = 2`: `-1.1873` at `mu = 0.5`, `-1.3034` at
    /// `mu = 2` and `-1.3477` at `mu = 40`, against the exact post-measurement
    /// energies `-1.1811`, `-1.2403` and `-1.1781`).
    ///
    /// The estimator is exact for its own quantity, so it is a sharp check of
    /// the finite-`mu` vertex weights of Eqs. (31)-(32) against a finite
    /// difference of the exact partition function from ED.
    pub fn beta_derivative_energy(&self) -> f64 {
        -(self.order() as f64) / self.model.beta() + self.model.energy_shift()
    }

    /// Fraction of measurement vertices that carry a non-identity operator.
    ///
    /// It is `0` at `mu = 0` (both strings are pure identity, i.e. the
    /// unmeasured limit) and approaches `1` as `mu -> infinity` for singlet
    /// outcomes, whose `O_0^0` weight `y` vanishes.
    pub fn non_identity_fraction(&self) -> f64 {
        let mut non_identity = 0usize;
        for bond in &self.measured {
            for side in [MeasurementSide::Right, MeasurementSide::Left] {
                if !matches!(bond.propagation(side), Propagation::Identity) {
                    non_identity += 1;
                }
            }
        }
        non_identity as f64 / (2 * self.measured.len()) as f64
    }

    /// Acceptance rate of the Hamiltonian diagonal update.
    pub fn acceptance(&self) -> f64 {
        if self.diagonal_proposed == 0 {
            0.0
        } else {
            self.diagonal_accepted as f64 / self.diagonal_proposed as f64
        }
    }

    /// Fraction of local measurement-vertex updates that changed the vertex
    /// type. It is `0` at `mu = 0`, where every vertex is the identity.
    pub fn vertex_change_rate(&self) -> f64 {
        if self.vertex_updates == 0 {
            0.0
        } else {
            self.vertex_changes as f64 / self.vertex_updates as f64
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
    /// Both supported classes are sign free at every `mu` (see the module
    /// documentation), so this is exactly `1.0`; a value below one would
    /// indicate a sign problem or an inconsistent operator string.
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

    /// One sweep: Hamiltonian diagonal update, the local vertex update of the
    /// two measurement strings and the deterministic-loop update of the whole
    /// `W_b H W_c` string.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        self.diagonal_update(rng);
        self.measurement_diagonal_update(rng);
        self.loop_update(rng);
        self.sign_sum += self.configuration_sign();
        self.sign_samples += 1;
    }

    /// Post-measurement `S_a^z S_b^z` at the measurement slice for two
    /// unmeasured sites (the weak-measurement analogue of Baweja Eq. (26)).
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
    /// `W^s` and `H` are SU(2) symmetric, so `rho_mu^s` keeps the weak SU(2)
    /// symmetry of the thermal state and `S_a . S_b = 3 S_a^z S_b^z` for every
    /// `mu` (Baweja Secs. III A-III B).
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

    /// Local, state-preserving resampling of the measurement vertices.
    ///
    /// `O_0^s` and `O_1^s` both leave the measured pair unchanged, while
    /// `O_2^s` exchanges it, so only the `O_0 <-> O_1` pair of one string can
    /// be resampled without propagating a different state through the rest of
    /// the string. The conditional probabilities follow from the vertex
    /// weights of Eq. (31) (see the module table):
    ///
    /// * antiparallel pair, singlet: `(O_0^0, O_1^0)` with weights
    ///   `(y, (1 - y)/2)`, i.e. `(2 y, 1 - y) / (1 + y)`;
    /// * parallel pair, triplet: `(O_0^1, O_1^1)` with weights
    ///   `((1 + y)/2, (1 - y)/2)`;
    /// * parallel pair, singlet: only `O_0^0` survives (`O_1^0`, `O_2^0`
    ///   annihilate a parallel pair), so the vertex is frozen;
    /// * antiparallel pair, triplet: only `O_0^1` is state preserving
    ///   (`O_1^1` annihilates the pair), and `O_2^1` is reached through the
    ///   loop update.
    ///
    /// The local move is a Gibbs resample of its own conditional distribution,
    /// so its acceptance is exactly one for every allowed pair of vertex types.
    fn measurement_diagonal_update(&mut self, rng: &mut impl Rng) {
        let decay = self.decay;
        let last = self.spins.len() - 1;
        for index in 0..self.measured.len() {
            let outcome = self.measured[index].outcome;
            let source = self.measured[index].source;
            let target = self.measured[index].target;
            for (side, row) in [(MeasurementSide::Right, 0), (MeasurementSide::Left, last)] {
                let current = self.measured[index].propagation(side);
                let parallel = self.spins[row][source] == self.spins[row][target];
                let next = match (outcome, parallel) {
                    (BondOutcome::Singlet, true) => Propagation::Identity,
                    (BondOutcome::Singlet, false) => {
                        if !matches!(current, Propagation::Identity | Propagation::Diagonal) {
                            // `O_2^0` is revisited by the loop update.
                            continue;
                        }
                        self.vertex_updates += 1;
                        let diagonal = rng.random::<f64>() < (1.0 - decay) / (1.0 + decay);
                        if diagonal {
                            Propagation::Diagonal
                        } else {
                            Propagation::Identity
                        }
                    }
                    (BondOutcome::Triplet, true) => {
                        if !matches!(current, Propagation::Identity | Propagation::Diagonal) {
                            continue;
                        }
                        self.vertex_updates += 1;
                        let diagonal = rng.random::<f64>() < 0.5 * (1.0 - decay);
                        if diagonal {
                            Propagation::Diagonal
                        } else {
                            Propagation::Identity
                        }
                    }
                    (BondOutcome::Triplet, false) => continue,
                };
                if next != current {
                    self.vertex_changes += 1;
                    self.measured[index].set_propagation(side, next);
                }
            }
        }
    }

    /// Deterministic-loop decomposition of `W_b H W_c` (Baweja Appendix A),
    /// identical to the projective construction: the loop connection of a
    /// measurement vertex is fixed by its operator type
    /// ([`connection`]), so the partition into loops does not depend on the
    /// `O_1 <-> O_2` types that the loop update changes.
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
        // `O_1` and `O_2` have equal weight magnitudes at every `mu`, so a
        // symmetric loop flip preserves the weight: it is accepted exactly when
        // every vertex stays allowed.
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

    /// Flip every selected loop, toggling the operator types of the Hamiltonian
    /// vertices and of the non-identity measurement vertices whose input and
    /// output legs end up in differently flipped loops.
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

    /// Propagate the trace state through `W_c`, the Hamiltonian string and
    /// `W_b` into [`Self::check`], returning whether the string closes back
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
