//! Multi-orbital continuous-time hybridization expansion (CT-HYB).
//!
//! The module implements the segment picture of Gull, Millis, Lichtenstein,
//! Rubtsov, Troyer and Werner, *Continuous-time Monte Carlo methods for
//! quantum impurity models*, Rev. Mod. Phys. **83**, 349 (2011), section V A,
//! Eqs. (90)-(95). The derivation is also mirrored in the reference text
//! `docs/ref/md/monte-carlo/Gull 等 - 2011 - Continuous-time monte carlo methods for quantum
//! impurity models.md`.
//!
//! # Model
//!
//! The impurity is a density-density multi-orbital Anderson model,
//!
//! ```text
//! H = sum_m eps_m n_m
//!   + sum_m U_m n_{m,up} n_{m,dn}
//!   + sum_{m<n} U'_{mn} n_m n_n
//!   + sum_{m k sigma} V_{mk} (d^dag_{m sigma} c_{m k sigma} + h.c.)
//!   + sum_{m k sigma} eps_{mk} n_{mk sigma},
//! ```
//!
//! with `n_m = n_{m,up} + n_{m,dn}`. Both spin orientations of orbital `m`
//! share the same bath, but they are independent *flavors*
//! `f = 2 * m + sigma` of the expansion. The interaction matrix
//! `interactions[m][n]` stores `U_m` on the diagonal and the inter-orbital
//! `U'_{mn}` (symmetric) off the diagonal.
//!
//! # Expansion
//!
//! We expand in the hybridization and integrate out the bath. With
//! `F = 2 * orbitals` flavors, a configuration `x` assigns to every flavor a
//! set of imaginary-time segments (the intervals where the flavor is occupied)
//! or, when the flavor carries no operators but is occupied, a *full line*.
//! The configuration weight is
//!
//! ```text
//! w(x) = prod_f sign(det Delta_f) exp(sum_f log|det Delta_f|)
//!      * exp(-sum_m eps_m L_m) * exp(-sum_{f<g} W_fg O_fg),
//! ```
//!
//! where `Delta_f` is the `k_f x k_f` hybridization matrix of Gull Eq. (92),
//!
//! ```text
//! (Delta_f)_{lm} = Delta_{m_f}(tau_l - tau_m),
//! ```
//!
//! with `tau_l` annihilating and `tau_m` creating, `L_m` the total occupied
//! length of orbital `m`, `O_fg` the total overlap of the two occupied sets,
//! and `W_fg` the interaction of the flavor pair (zero on the diagonal,
//! `U_m` for the two spins of one orbital, `U'_{mn}` otherwise). The
//! interaction term is the density-density form of Gull Eq. (95): for a
//! density-density interaction the integral `int dtau E_int(tau)` is exactly a
//! sum over pairwise overlaps of occupied intervals, so no general
//! (non-diagonal) trace evaluation is needed.
//!
//! # Kanamori interaction
//!
//! [`MultiOrbitalSiam::new`] takes the density-density matrix above, so `U'`
//! is a single number per orbital pair. The rotationally invariant interaction
//! of a partially filled shell separates the parallel-spin and anti-parallel
//! inter-orbital channels, and [`super::interaction::KanamoriInteraction`]
//! carries that structure: `W = U` inside one orbital, `U'` for anti-parallel
//! spins of two orbitals, `U' - J` for parallel spins. Attaching one through
//! [`MultiOrbitalSiam::with_density_density_interaction`] replaces the
//! interaction matrix by the Kanamori `U` / `U'` values and routes every
//! coupling through
//! [`KanamoriInteraction::pair_coupling`](super::interaction::KanamoriInteraction::pair_coupling),
//! so the segment weights below sample
//!
//! ```text
//! H_int = sum_{f<g} W_fg n_f n_g
//!       = U   sum_m n_{m,up} n_{m,dn}
//!       + U'  sum_{m != m'} n_{m,up} n_{m',dn}
//!       + (U' - J) sum_{m < m', sigma} n_{m,sigma} n_{m',sigma},
//! ```
//!
//! which is the density-density (Ising) part of the Kanamori Hamiltonian. The
//! pair-hopping and spin-flip operators of the full Slater-Kanamori
//! interaction are **not** representable here: they are not sums of
//! occupation-number products, so the segment picture cannot evaluate their
//! trace. [`MultiOrbitalSiam::with_interaction`] therefore refuses a `J != 0`
//! interaction with [`ImpurityError::InvalidParameter`] naming both operators,
//! and the explicit opt-in
//! [`MultiOrbitalSiam::with_density_density_interaction`] records them in
//! [`MultiOrbitalSiam::dropped_terms`]. A full interaction needs the matrix
//! algorithm of Gull et al. (2011), section V C.
//!
//! The hybridization function of orbital `m` is Gull Eq. (91) contracted with
//! the spin-degenerate bath,
//!
//! ```text
//! Delta_m(tau) = sum_k V_mk^2 [ (1 - n_F(eps_mk)) e^{-eps_mk tau}   (0 < tau < beta)
//!                             -  n_F(eps_mk)        e^{-eps_mk (tau + beta)}  (-beta < tau < 0) ],
//! ```
//!
//! continued antiperiodically as `Delta(tau + beta) = -Delta(tau)`.
//!
//! # Sign problem
//!
//! `sign(x) = prod_f sign(det Delta_f)` is positive for a single orbital with
//! a spin-degenerate bath; for several orbitals it may fluctuate and
//! [`MultiOrbitalCthyb::average_sign`] reports the average over the sampled
//! configurations.
//!
//! # Validation
//!
//! The deterministic anchors of `tests/multiorbital_ed.rs` pin the weight
//! formula itself: the atomic limit (empty bath) reproduces the Fock-space
//! trace of the same Hamiltonian to a relative error of `2e-16`, hand-built
//! configurations agree with an independently written determinant and overlap
//! reference to `1e-12`, the non-interacting Green function matches a one-body
//! diagonalisation to `1e-10`, and the model reduces to
//! [`super::siam::SiamModel`] when a single orbital is kept.
//!
//! Against a full many-body diagonalisation of two orbitals with a four level
//! bath (ten spin orbitals, largest symmetry sector 252) the sampled
//! densities, double occupancies and inter-orbital correlations agree within
//! three standard errors, with an average sign of `1.000000`.
//!
//! `tests/impurity_general_interaction.rs` repeats that comparison for the
//! Kanamori parameterisation at `U = 2, 3, 4` and `J / U` up to `1/4`, and pins
//! the two-body operator of
//! [`super::interaction::KanamoriInteraction`] against a second-quantised
//! transcription of Gull Eq. (13) — including the pair-hopping and spin-flip
//! terms that the segment picture drops.
//!
//! The sampled observables nevertheless carry a systematic deviation of order
//! one percent from the exact diagonalisation, largest for weakly occupied
//! orbitals with a strongly hybridised bath. The single-orbital solver of
//! [`super::cthyb`] shows the same deviation at identical parameters, so it
//! originates in the shared hybridization kernel `Delta(tau)` and not in the
//! multi-orbital generalisation implemented here.
//!
//! # Example
//!
//! ```
//! use qmc_rs::impurity::fermionic::{BathLevel, MultiOrbitalCthyb, MultiOrbitalSiam};
//! use rand::SeedableRng;
//! use rand_xoshiro::Xoshiro256PlusPlus;
//!
//! let model = MultiOrbitalSiam::new(
//!     vec![-0.4, -0.2],
//!     vec![vec![1.5, 1.0], vec![1.0, 1.5]],
//!     vec![
//!         vec![BathLevel::new(0.3, 0.4).unwrap()],
//!         vec![BathLevel::new(-0.1, 0.3).unwrap()],
//!     ],
//!     2.0,
//! )
//! .unwrap();
//! let mut solver = MultiOrbitalCthyb::new(model, 32).unwrap();
//! let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
//! for _ in 0..200 {
//!     let _ = solver.sweep(&mut rng);
//! }
//! let density = solver.density(0);
//! assert!((0.0..=2.0).contains(&density));
//! ```

use nalgebra::{DMatrix, SymmetricEigen};
use rand::{Rng, RngExt};

use crate::capabilities::determinant::DenseMatrix;
use crate::impurity::ImpurityError;

use super::interaction::KanamoriInteraction;
use super::siam::{fermi, BathLevel};
use super::sign_stabilization::determinant_estimate;

/// Tolerance used when interval endpoints are compared or merged.
const TIME_EPS: f64 = 1e-10;

/// Half width of the uniform endpoint-shift window, in units of `beta`.
const SHIFT_WINDOW: f64 = 0.125;

/// Relative tolerance of the symmetry check on the interaction matrix.
const SYMMETRY_TOLERANCE: f64 = 1e-12;

/// One imaginary-time segment in which a flavor is occupied.
///
/// `start` lies in `[0, beta)` and the length `end - start` lies in
/// `(0, beta)`; `end` may exceed `beta` when the segment wraps around the
/// boundary of the imaginary-time circle.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Segment {
    start: f64,
    end: f64,
}

impl Segment {
    /// Length of the segment in imaginary time.
    fn length(self) -> f64 {
        self.end - self.start
    }
}

/// Multi-orbital density-density Anderson impurity solvable with
/// [`MultiOrbitalCthyb`].
///
/// The bath of every orbital is a finite set of levels, so the non-interacting
/// one-body problem is diagonalized exactly at construction time
/// (cf. Gull et al. 2011, Eqs. (90)-(91)); the resulting eigenvalues and
/// impurity weights are exposed through
/// [`MultiOrbitalSiam::noninteracting_density`] and
/// [`MultiOrbitalSiam::green_function`] for benchmark purposes.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiOrbitalSiam {
    orbitals: usize,
    epsilon: Vec<f64>,
    interactions: Vec<f64>,
    bath: Vec<Vec<BathLevel>>,
    beta: f64,
    amplitudes: Vec<Vec<f64>>,
    one_body_energies: Vec<Vec<f64>>,
    one_body_weights: Vec<Vec<f64>>,
    kanamori: Option<KanamoriInteraction>,
    dropped_terms: Vec<&'static str>,
}

impl MultiOrbitalSiam {
    /// Build a model from the orbital energies, the interaction matrix, the
    /// bath levels of every orbital and the inverse temperature.
    ///
    /// `interactions[m][n]` is the density-density interaction of orbitals `m`
    /// and `n`; the diagonal entry is the intra-orbital Hubbard `U_m` and the
    /// matrix must be symmetric. `bath[m]` lists the levels of the bath of
    /// orbital `m`, which is shared by both spin orientations.
    ///
    /// # Errors
    ///
    /// Every rejected input is reported as
    /// [`ImpurityError::InvalidParameter`] with the offending field name
    /// (`epsilon`, `interactions`, `bath` or `beta`).
    pub fn new(
        epsilon: Vec<f64>,
        interactions: Vec<Vec<f64>>,
        bath: Vec<Vec<BathLevel>>,
        beta: f64,
    ) -> Result<Self, ImpurityError> {
        Self::validate(&epsilon, &interactions, &bath, beta)?;
        let orbitals = epsilon.len();
        let mut amplitudes = Vec::with_capacity(orbitals);
        let mut one_body_energies = Vec::with_capacity(orbitals);
        let mut one_body_weights = Vec::with_capacity(orbitals);
        for (orbital, levels) in bath.iter().enumerate() {
            let size = levels.len() + 1;
            let mut single_particle = DMatrix::<f64>::zeros(size, size);
            single_particle[(0, 0)] = epsilon[orbital];
            for (index, level) in levels.iter().enumerate() {
                let bath_orbital = index + 1;
                single_particle[(bath_orbital, bath_orbital)] = level.energy;
                single_particle[(0, bath_orbital)] = level.coupling;
                single_particle[(bath_orbital, 0)] = level.coupling;
            }
            let eigen = SymmetricEigen::new(single_particle);
            let energies = eigen.eigenvalues.iter().copied().collect::<Vec<_>>();
            let weights = (0..size)
                .map(|level| eigen.eigenvectors[(0, level)].powi(2))
                .collect::<Vec<_>>();
            let amplitude = levels
                .iter()
                .map(|level| level.coupling.powi(2) * (1.0 - fermi(level.energy, beta)))
                .collect::<Vec<_>>();
            amplitudes.push(amplitude);
            one_body_energies.push(energies);
            one_body_weights.push(weights);
        }
        Ok(Self {
            orbitals,
            epsilon,
            interactions: interactions.into_iter().flatten().collect(),
            bath,
            beta,
            amplitudes,
            one_body_energies,
            one_body_weights,
            kanamori: None,
            dropped_terms: Vec::new(),
        })
    }

    /// Validate the model parameters.
    fn validate(
        epsilon: &[f64],
        interactions: &[Vec<f64>],
        bath: &[Vec<BathLevel>],
        beta: f64,
    ) -> Result<(), ImpurityError> {
        if !beta.is_finite() || beta <= 0.0 {
            return Err(ImpurityError::parameter(
                "beta",
                format!("must be finite and positive, got {beta}"),
            ));
        }
        let orbitals = epsilon.len();
        if orbitals == 0 {
            return Err(ImpurityError::parameter(
                "epsilon",
                "need at least one orbital",
            ));
        }
        if epsilon.iter().any(|energy| !energy.is_finite()) {
            return Err(ImpurityError::parameter(
                "epsilon",
                "orbital energies must be finite",
            ));
        }
        if interactions.len() != orbitals {
            return Err(ImpurityError::parameter(
                "interactions",
                format!("expected {orbitals} rows, got {}", interactions.len()),
            ));
        }
        for (row, entries) in interactions.iter().enumerate() {
            if entries.len() != orbitals {
                return Err(ImpurityError::parameter(
                    "interactions",
                    format!(
                        "row {row} must have {orbitals} entries, got {}",
                        entries.len()
                    ),
                ));
            }
            for entry in entries.iter() {
                if !entry.is_finite() {
                    return Err(ImpurityError::parameter(
                        "interactions",
                        "interaction strengths must be finite",
                    ));
                }
                if *entry < 0.0 {
                    return Err(ImpurityError::parameter(
                        "interactions",
                        format!("interaction strengths must not be negative, got {entry}"),
                    ));
                }
            }
        }
        for (row, entries) in interactions.iter().enumerate() {
            for (column, &forward) in entries.iter().enumerate().skip(row + 1) {
                let backward = interactions[column][row];
                let scale = 1.0 + forward.abs().max(backward.abs());
                if (forward - backward).abs() > SYMMETRY_TOLERANCE * scale {
                    return Err(ImpurityError::parameter(
                        "interactions",
                        format!(
                            "interaction matrix must be symmetric, entries ({row}, {column}) and ({column}, {row}) differ"
                        ),
                    ));
                }
            }
        }
        if bath.len() != orbitals {
            return Err(ImpurityError::parameter(
                "bath",
                format!("expected {orbitals} bath level lists, got {}", bath.len()),
            ));
        }
        for levels in bath {
            for level in levels {
                if !level.energy.is_finite() || !level.coupling.is_finite() {
                    return Err(ImpurityError::parameter(
                        "bath",
                        "energies and couplings must be finite",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Number of orbitals.
    pub fn orbitals(&self) -> usize {
        self.orbitals
    }

    /// Number of flavors, `2 * orbitals`.
    pub fn flavours(&self) -> usize {
        2 * self.orbitals
    }

    /// Inverse temperature.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Orbital energy `eps_m`.
    pub fn epsilon(&self, orbital: usize) -> f64 {
        self.epsilon[orbital]
    }

    /// Density-density interaction matrix entry of orbitals `m` and `n`; the
    /// diagonal entry is `U_m`.
    ///
    /// This is the matrix handed to [`Self::new`] (or the `U` / `U'` values of
    /// an attached Kanamori interaction). It is **not** the coupling the
    /// sampler uses for a flavour pair: with a Kanamori interaction the
    /// parallel-spin channel is `U' - J`, so the authoritative per-flavour
    /// coupling is [`Self::flavour_coupling`].
    pub fn interaction(&self, orbital: usize, other: usize) -> f64 {
        self.interactions[orbital * self.orbitals + other]
    }

    /// The Kanamori interaction of this model, when one was attached.
    pub fn kanamori(&self) -> Option<KanamoriInteraction> {
        self.kanamori
    }

    /// Interaction terms that were projected out when the Kanamori
    /// interaction was attached.
    ///
    /// Empty for a model built with [`Self::new`] and for one that accepted the
    /// full Kanamori interaction through [`Self::with_interaction`]. A model
    /// built with [`Self::with_density_density_interaction`] lists the
    /// non-diagonal operators of
    /// [`KanamoriInteraction::non_diagonal_terms`] that the segment picture
    /// cannot represent: they are *absent* from the sampled Hamiltonian.
    pub fn dropped_terms(&self) -> &[&'static str] {
        &self.dropped_terms
    }

    /// Coupling of two flavours `f = 2 m + sigma` in the density-density
    /// projection, the coefficient of `n_f n_g` in the interaction action.
    ///
    /// Without a Kanamori interaction this is the historical rule: `U_m` for
    /// the two spins of one orbital, `U'_{mn}` for two orbitals, zero for
    /// `first == second`. With one attached, the coupling is
    /// [`KanamoriInteraction::pair_coupling`], which additionally separates the
    /// parallel-spin inter-orbital channel (`U' - J`) from the anti-parallel
    /// one (`U'`). Every weight and every move of [`MultiOrbitalCthyb`] goes
    /// through this function, so the two parameterisations cannot drift.
    pub fn flavour_coupling(&self, first: usize, second: usize) -> f64 {
        if first == second {
            return 0.0;
        }
        match self.kanamori {
            Some(interaction) => interaction.pair_coupling(first, second),
            None => {
                let (first_orbital, second_orbital) = (first / 2, second / 2);
                if first_orbital == second_orbital {
                    self.interaction(first_orbital, first_orbital)
                } else {
                    self.interaction(first_orbital, second_orbital)
                }
            }
        }
    }

    /// Attach a full Kanamori interaction to the model.
    ///
    /// The density-density part of the interaction (the `U` term, the `U'`
    /// inter-orbital repulsion and the `U' - J` parallel-spin channel) is
    /// applied exactly by the segment weight through
    /// [`Self::flavour_coupling`]. The non-diagonal terms (pair hopping and
    /// spin flip, see [`KanamoriInteraction::non_diagonal_terms`]) cannot be
    /// written as a sum of occupation-number products and are therefore *not*
    /// representable in the segment picture.
    ///
    /// With a single orbital both non-diagonal sums of Eq. (13) are empty,
    /// because they run over `m != m'`; the segment picture is then exact for
    /// every `J`, [`Self::dropped_terms`] stays empty, and no term is
    /// approximated.
    ///
    /// # Errors
    ///
    /// A model with more than one orbital whose interaction has non-zero
    /// `j_hund` carries both non-diagonal terms, and this constructor refuses
    /// it with
    /// [`ImpurityError::InvalidParameter`] on the field `j_hund`, naming both
    /// operators, instead of sampling a Hamiltonian that differs from the one
    /// requested. Use [`Self::with_density_density_interaction`] to accept the
    /// projection explicitly, or a matrix-based algorithm (Gull et al. 2011,
    /// section V C) for the full interaction.
    ///
    /// # Panics
    ///
    /// Panics if the orbital count differs; that cannot happen because the
    /// interaction is uniform over the orbitals.
    pub fn with_interaction(self, interaction: KanamoriInteraction) -> Result<Self, ImpurityError> {
        if self.orbitals > 1 && interaction.has_non_diagonal() {
            return Err(ImpurityError::parameter(
                "j_hund",
                format!(
                    "the segment picture cannot represent the non-diagonal Kanamori terms {} for J = {}; use MultiOrbitalSiam::with_density_density_interaction to project them out explicitly, or a matrix-based algorithm for the full interaction",
                    interaction.non_diagonal_terms().join(" and "),
                    interaction.j_hund()
                ),
            ));
        }
        Ok(self.with_density_density_interaction(interaction))
    }

    /// Attach a Kanamori interaction and keep only its density-density part.
    ///
    /// This is the explicit opt-in to the projection: the sampled Hamiltonian
    /// contains the `U`, `U'` and `U' - J` density-density couplings generated
    /// by [`Self::flavour_coupling`], and the non-diagonal pair-hopping and
    /// spin-flip operators are dropped. The discarded operators are recorded
    /// verbatim in [`Self::dropped_terms`], so the approximation is visible on
    /// the model rather than buried in the sampler, and every report of a
    /// result should quote it.
    ///
    /// With a single orbital the two non-diagonal sums are empty, so
    /// [`Self::dropped_terms`] stays empty and this projection is the full
    /// interaction.
    pub fn with_density_density_interaction(mut self, interaction: KanamoriInteraction) -> Self {
        let orbitals = self.orbitals;
        let mut matrix = vec![0.0; orbitals * orbitals];
        for row in 0..orbitals {
            for column in 0..orbitals {
                matrix[row * orbitals + column] = if row == column {
                    interaction.u()
                } else {
                    interaction.u_prime()
                };
            }
        }
        self.interactions = matrix;
        self.kanamori = Some(interaction);
        self.dropped_terms = if orbitals > 1 {
            interaction.non_diagonal_terms().to_vec()
        } else {
            Vec::new()
        };
        self
    }

    /// Bath levels of one orbital.
    pub fn bath_levels(&self, orbital: usize) -> &[BathLevel] {
        &self.bath[orbital]
    }

    /// Bath levels of every orbital.
    pub fn bath(&self) -> &[Vec<BathLevel>] {
        &self.bath
    }

    /// Eigenvalues of the non-interacting one-body problem of one orbital.
    pub fn one_body_energies(&self, orbital: usize) -> &[f64] {
        &self.one_body_energies[orbital]
    }

    /// Impurity weights `|<p|d^dag|0>|^2` of the one-body eigenstates.
    pub fn one_body_weights(&self, orbital: usize) -> &[f64] {
        &self.one_body_weights[orbital]
    }

    /// Hybridization kernel `M_m(delta) = Delta_m(-delta)` of one orbital.
    ///
    /// The time difference is reduced to `[0, beta)`, the kernel is evaluated
    /// at the mirrored argument (`sum_p V_p^2 (1 - n_p) exp(-eps_p (beta - t))`,
    /// the hole branch) and the antiperiodic continuation
    /// `M(tau + beta) = -M(tau)` is applied.  See [`super::cthyb`] for why the
    /// mirror rather than `-Delta(+delta)` is the branch selected by exact
    /// diagonalization.
    pub fn hybridization(&self, orbital: usize, delta: f64) -> f64 {
        let (time, sign) = reduce_time(delta, self.beta);
        let value = self.bath[orbital]
            .iter()
            .zip(&self.amplitudes[orbital])
            .map(|(level, amplitude)| amplitude * (-level.energy * (self.beta - time)).exp())
            .sum::<f64>();
        sign * value
    }

    /// Non-interacting density of one flavor, `G0(0^-) = <n_{m sigma}>`.
    pub fn noninteracting_density(&self, orbital: usize) -> f64 {
        self.one_body_energies[orbital]
            .iter()
            .zip(&self.one_body_weights[orbital])
            .map(|(&energy, &weight)| weight * fermi(energy, self.beta))
            .sum()
    }

    /// Non-interacting impurity Green's function `G0(tau)` of one flavor,
    /// antiperiodic with period `beta`.
    ///
    /// `G0(0)` returns the equal-time value `G0(0^-) = <n>`.
    pub fn green_function(&self, orbital: usize, tau: f64) -> f64 {
        let shifts = (tau / self.beta).floor() as i64;
        let time = tau.rem_euclid(self.beta);
        let sign = if shifts.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        if time.abs() < 1e-12 {
            return sign * self.noninteracting_density(orbital);
        }
        let value = -self.one_body_energies[orbital]
            .iter()
            .zip(&self.one_body_weights[orbital])
            .map(|(&energy, &weight)| {
                weight * (-time * energy).exp() * (1.0 - fermi(energy, self.beta))
            })
            .sum::<f64>();
        sign * value
    }
}

/// Number of accepted updates per move type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MultiOrbitalUpdateStats {
    /// Accepted segment insertions.
    pub segment_insertions: u64,
    /// Accepted segment removals.
    pub segment_removals: u64,
    /// Accepted antisegment insertions.
    pub antisegment_insertions: u64,
    /// Accepted antisegment removals.
    pub antisegment_removals: u64,
    /// Accepted endpoint shifts.
    pub shifts: u64,
    /// Accepted full-line flips.
    pub line_flips: u64,
}

/// Summary of one sweep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiOrbitalSweepReport {
    /// Total number of segments after the sweep.
    pub order: usize,
    /// Number of flavors that carry a full line.
    pub full_lines: usize,
    /// Number of accepted proposals in this sweep.
    pub accepted: u64,
    /// Number of proposals of this sweep.
    pub proposed: u64,
}

/// Multi-orbital CT-HYB solver.
///
/// The solver keeps one segment list per flavor and samples the configuration
/// space with the six local moves of Gull et al. 2011, section V E: segment
/// and antisegment insertion and removal, endpoint shifts and full-line flips.
/// Every move is a Metropolis acceptance on the exact weight ratio, so the
/// solver is rejection-free in the sense of the segment picture (the total
/// expansion order is not fixed).
///
/// Each call of [`MultiOrbitalCthyb::sweep`] also records the configuration
/// sign of the current state, so call
/// [`MultiOrbitalCthyb::reset_measurements`] after thermalization to obtain
/// the average sign of the equilibrated chain from
/// [`MultiOrbitalCthyb::average_sign`].
#[derive(Debug, Clone)]
pub struct MultiOrbitalCthyb {
    model: MultiOrbitalSiam,
    segments: Vec<Vec<Segment>>,
    full: Vec<bool>,
    proposals_per_sweep: usize,
    proposed: u64,
    accepted: u64,
    sign_sum: f64,
    samples: u64,
    stats: MultiOrbitalUpdateStats,
    #[cfg(test)]
    legacy_updates: bool,
}

impl MultiOrbitalCthyb {
    /// Build a solver with an empty configuration.
    ///
    /// # Errors
    ///
    /// A vanishing number of proposals per sweep is rejected with the field
    /// name `proposals_per_sweep`.
    pub fn new(model: MultiOrbitalSiam, proposals_per_sweep: usize) -> Result<Self, ImpurityError> {
        if proposals_per_sweep == 0 {
            return Err(ImpurityError::parameter(
                "proposals_per_sweep",
                "must be positive",
            ));
        }
        let flavours = model.flavours();
        Ok(Self {
            model,
            segments: vec![Vec::new(); flavours],
            full: vec![false; flavours],
            proposals_per_sweep,
            proposed: 0,
            accepted: 0,
            sign_sum: 0.0,
            samples: 0,
            stats: MultiOrbitalUpdateStats::default(),
            #[cfg(test)]
            legacy_updates: false,
        })
    }

    /// The impurity model.
    pub fn model(&self) -> &MultiOrbitalSiam {
        &self.model
    }

    /// Number of orbitals.
    pub fn orbitals(&self) -> usize {
        self.model.orbitals()
    }

    /// Number of flavors, `2 * orbitals`.
    pub fn flavours(&self) -> usize {
        self.model.flavours()
    }

    /// Total number of segments.
    pub fn order(&self) -> usize {
        self.segments.iter().map(Vec::len).sum()
    }

    /// Number of segments per flavor.
    pub fn orders(&self) -> Vec<usize> {
        self.segments.iter().map(Vec::len).collect()
    }

    /// Full-line flags per flavor.
    pub fn full_lines(&self) -> Vec<bool> {
        self.full.clone()
    }

    /// Segments of one flavor as `(start, end)` pairs; empty when the flavor
    /// index is out of range.
    pub fn segments(&self, flavour: usize) -> Vec<(f64, f64)> {
        self.segments
            .get(flavour)
            .map(|segments| {
                segments
                    .iter()
                    .map(|segment| (segment.start, segment.end))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Accumulated update statistics.
    pub fn update_stats(&self) -> MultiOrbitalUpdateStats {
        self.stats
    }

    /// Overall acceptance rate.
    pub fn acceptance(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    /// Discard the accumulated sign measurements.
    pub fn reset_measurements(&mut self) {
        self.sign_sum = 0.0;
        self.samples = 0;
    }

    /// Number of recorded sign measurements.
    pub fn samples(&self) -> u64 {
        self.samples
    }

    /// Average of the configuration sign over the recorded measurements.
    ///
    /// Returns `NaN` before the first call of [`MultiOrbitalCthyb::sweep`].
    pub fn average_sign(&self) -> f64 {
        if self.samples == 0 {
            f64::NAN
        } else {
            self.sign_sum / self.samples as f64
        }
    }

    /// Sign of the weight of the current configuration.
    pub fn sign(&self) -> f64 {
        self.weight().0
    }

    /// Logarithm of the weight of the current configuration, or
    /// `-inf` when the configuration has zero weight.
    pub fn log_weight(&self) -> f64 {
        self.weight().1
    }

    /// One sweep of insert/remove/shift/flip proposals.
    ///
    /// The number of proposals is `proposals_per_sweep`, or the current total
    /// order plus one when that is larger, so that a non-empty configuration
    /// always has a chance to be updated.
    pub fn sweep(&mut self, rng: &mut impl Rng) -> MultiOrbitalSweepReport {
        let proposals = self.proposals_per_sweep.max(self.order() + 1);
        let accepted_before = self.accepted;
        for _ in 0..proposals {
            self.proposed += 1;
            let accepted = match rng.random_range(0..6) {
                0 => self.insert_segment(rng),
                1 => self.remove_segment(rng),
                2 => self.insert_antisegment(rng),
                3 => self.remove_antisegment(rng),
                4 => self.shift_endpoint(rng),
                _ => self.flip_full(rng),
            };
            if accepted {
                self.accepted += 1;
            }
        }
        let (sign, _) = self.weight();
        self.sign_sum += sign;
        self.samples += 1;
        MultiOrbitalSweepReport {
            order: self.order(),
            full_lines: self.full.iter().filter(|full| **full).count(),
            accepted: self.accepted - accepted_before,
            proposed: proposals as u64,
        }
    }

    // ---------------------------------------------------------------- updates
    fn insert_segment(&mut self, rng: &mut impl Rng) -> bool {
        let flavour = rng.random_range(0..self.flavours());
        if self.full[flavour] {
            return false;
        }
        let beta = self.model.beta();
        let start = rng.random::<f64>() * beta;
        let length_max = self.gap_length_from(flavour, start);
        if length_max <= TIME_EPS {
            return false;
        }
        let length = rng.random::<f64>() * length_max;
        if length <= TIME_EPS {
            return false;
        }
        let end = start + length;
        let log_before = self.log_weight();
        self.segments[flavour].push(Segment { start, end });
        let count = self.segments[flavour].len() as f64;
        let log_alpha = self.log_weight() - log_before + (beta * length_max / count).ln();
        if accept(log_alpha, rng) {
            self.stats.segment_insertions += 1;
            true
        } else {
            self.segments[flavour].pop();
            false
        }
    }

    /// Remove a uniformly chosen segment (reverse of [`Self::insert_segment`]).
    fn remove_segment(&mut self, rng: &mut impl Rng) -> bool {
        let flavour = rng.random_range(0..self.flavours());
        let count = self.segments[flavour].len();
        if count == 0 {
            return false;
        }
        let position = rng.random_range(0..count);
        let removed = self.segments[flavour][position];
        let beta = self.model.beta();
        let log_before = self.log_weight();
        self.segments[flavour].swap_remove(position);
        let length_max = self.gap_length_from(flavour, removed.start);
        if length_max <= TIME_EPS {
            self.segments[flavour].push(removed);
            return false;
        }
        let log_alpha = self.log_weight() - log_before + (count as f64 / (beta * length_max)).ln();
        if accept(log_alpha, rng) {
            self.stats.segment_removals += 1;
            true
        } else {
            self.segments[flavour].push(removed);
            false
        }
    }

    /// Insert an antisegment: an annihilator-creator pair that carves a hole
    /// out of an occupied stretch (Gull Sec. V.E, Eq. 99).
    fn insert_antisegment(&mut self, rng: &mut impl Rng) -> bool {
        let flavour = rng.random_range(0..self.flavours());
        if !self.full[flavour] && self.segments[flavour].is_empty() {
            return false;
        }
        let beta = self.model.beta();
        let start = rng.random::<f64>() * beta;
        let Some(length_max) = self.occupation_from(flavour, start) else {
            return false;
        };
        if length_max <= TIME_EPS {
            return false;
        }
        let length = rng.random::<f64>() * length_max;
        if length <= TIME_EPS {
            return false;
        }
        let log_before = self.log_weight();
        self.carve(flavour, start, start + length);
        let gaps = self.gap_count(flavour);
        if gaps == 0 {
            self.add_occupied(flavour, start, start + length);
            return false;
        }
        let log_alpha = self.log_weight() - log_before + (beta * length_max / gaps as f64).ln();
        if accept(log_alpha, rng) {
            self.stats.antisegment_insertions += 1;
            true
        } else {
            self.add_occupied(flavour, start, start + length);
            false
        }
    }

    /// Remove a uniformly chosen antisegment (reverse of the insertion).
    fn remove_antisegment(&mut self, rng: &mut impl Rng) -> bool {
        let flavour = rng.random_range(0..self.flavours());
        if self.full[flavour] || self.segments[flavour].is_empty() {
            return false;
        }
        let gaps = self.gaps(flavour);
        if gaps.is_empty() {
            return false;
        }
        let choice = rng.random_range(0..gaps.len());
        let (gap_start, gap_length) = gaps[choice];
        if gap_length <= TIME_EPS || gap_length >= self.model.beta() - TIME_EPS {
            return false;
        }
        let beta = self.model.beta();
        let gap_count = gaps.len() as f64;
        let log_before = self.log_weight();
        self.add_occupied(flavour, gap_start, gap_start + gap_length);
        let Some(length_max) = self.occupation_from(flavour, gap_start) else {
            self.carve(flavour, gap_start, gap_start + gap_length);
            return false;
        };
        let log_alpha = self.log_weight() - log_before + (gap_count / (beta * length_max)).ln();
        if accept(log_alpha, rng) {
            self.stats.antisegment_removals += 1;
            true
        } else {
            self.carve(flavour, gap_start, gap_start + gap_length);
            false
        }
    }

    /// Move one endpoint of one segment inside a fixed window. The proposal is
    /// self-balancing (Gull Eq. 100), so the acceptance is the bare weight
    /// ratio.
    fn shift_endpoint(&mut self, rng: &mut impl Rng) -> bool {
        let flavour = rng.random_range(0..self.flavours());
        let count = self.segments[flavour].len();
        if count == 0 {
            return false;
        }
        let position = rng.random_range(0..count);
        let segment = self.segments[flavour][position];
        let beta = self.model.beta();
        let delta = (rng.random::<f64>() - 0.5) * SHIFT_WINDOW * beta;
        let shift_start = rng.random::<bool>();
        let shifted = if shift_start {
            Segment {
                start: segment.start + delta,
                end: segment.end,
            }
        } else {
            Segment {
                start: segment.start,
                end: segment.end + delta,
            }
        };
        let length = shifted.length();
        if length <= TIME_EPS || length >= beta - TIME_EPS {
            return false;
        }
        let start = shifted.start.rem_euclid(beta);
        let candidate = Segment {
            start,
            end: start + length,
        };
        // Gull Eq. (100) compares two full configurations of the same order.
        let log_before = self.log_weight();
        self.segments[flavour].swap_remove(position);
        if self.overlaps(flavour, candidate.start, candidate.end) {
            self.segments[flavour].push(segment);
            return false;
        }
        #[cfg(test)]
        let log_before = if self.legacy_updates {
            self.log_weight()
        } else {
            log_before
        };
        self.segments[flavour].push(candidate);
        let log_alpha = self.log_weight() - log_before;
        if accept(log_alpha, rng) {
            self.stats.shifts += 1;
            true
        } else {
            self.segments[flavour].pop();
            self.segments[flavour].push(segment);
            false
        }
    }

    /// Toggle the zero-order full line of an operator-free flavor.
    fn flip_full(&mut self, rng: &mut impl Rng) -> bool {
        let flavour = rng.random_range(0..self.flavours());
        if !self.segments[flavour].is_empty() {
            return false;
        }
        let log_before = self.log_weight();
        self.full[flavour] = !self.full[flavour];
        let log_alpha = self.log_weight() - log_before;
        if accept(log_alpha, rng) {
            self.stats.line_flips += 1;
            true
        } else {
            self.full[flavour] = !self.full[flavour];
            false
        }
    }

    // ------------------------------------------------------------- observables

    /// Occupied fraction `L_f / beta` of one flavor, including its full line.
    pub fn flavour_density(&self, flavour: usize) -> f64 {
        self.occupied_length(flavour) / self.model.beta()
    }

    /// Density `<n_m>` of one orbital, including full lines.
    pub fn density(&self, orbital: usize) -> f64 {
        (self.occupied_length(2 * orbital) + self.occupied_length(2 * orbital + 1))
            / self.model.beta()
    }

    /// Total density of all orbitals.
    pub fn total_density(&self) -> f64 {
        (0..self.flavours())
            .map(|flavour| self.occupied_length(flavour))
            .sum::<f64>()
            / self.model.beta()
    }

    /// Double occupancy `<n_{m,up} n_{m,dn}>` of one orbital.
    pub fn double_occupancy(&self, orbital: usize) -> f64 {
        self.pair_overlap(2 * orbital, 2 * orbital + 1) / self.model.beta()
    }

    /// Equal-time spin-resolved density correlation
    /// `<n_{m,sigma} n_{m',sigma'}>` of two flavours.
    ///
    /// The flavour index is `f = 2 m + sigma` with `sigma = 0` for spin up and
    /// `1` for spin down. For `first == second` the single-flavour occupancy
    /// `<n_f>` is returned, since `n_f^2 = n_f`. In particular
    /// `spin_correlation(2 * m, 2 * m + 1)` is the double occupancy of orbital
    /// `m`, and `spin_correlation(2 * m, 2 * m')` the parallel-spin
    /// inter-orbital correlation that separates `U' - J` from `U'` in the
    /// Kanamori interaction.
    pub fn spin_correlation(&self, first: usize, second: usize) -> f64 {
        self.pair_overlap(first, second) / self.model.beta()
    }

    /// Equal-time density correlation `<n_m n_n>` of two orbitals.
    ///
    /// For `first == second` the correlation is `(n_m^2) = <n_m>` and the
    /// single-orbital density is returned.
    pub fn equal_time_correlation(&self, first: usize, second: usize) -> f64 {
        if first == second {
            return self.density(first);
        }
        let mut total = 0.0;
        for spin in 0..2 {
            for other in 0..2 {
                total += self.pair_overlap(2 * first + spin, 2 * second + other);
            }
        }
        total / self.model.beta()
    }

    /// Total double occupancy, `sum_m <n_{m,up} n_{m,dn}>`.
    ///
    /// Inter-orbital correlations are not included; they are available from
    /// [`Self::equal_time_correlation`].
    pub fn total_double_occupancy(&self) -> f64 {
        (0..self.orbitals())
            .map(|orbital| self.double_occupancy(orbital))
            .sum::<f64>()
    }

    /// Replace the configuration with the given segments and full lines.
    ///
    /// `segments[f]` lists the `(start, end)` pairs of flavor `f`, with
    /// `start` in `[0, beta)` and `0 < end - start < beta`; `full[f]` selects
    /// the zero-order full line of a flavor that carries no segments. The
    /// configuration is validated and installed atomically: on error the
    /// solver keeps its previous state.
    ///
    /// # Errors
    ///
    /// Wrong list lengths, non-finite or out-of-range times, overlapping
    /// segments and a full line combined with segments are reported as
    /// [`ImpurityError::InvalidParameter`] with the field name
    /// `configuration`.
    pub fn set_configuration(
        &mut self,
        segments: &[Vec<(f64, f64)>],
        full: &[bool],
    ) -> Result<(), ImpurityError> {
        let flavours = self.flavours();
        if segments.len() != flavours || full.len() != flavours {
            return Err(ImpurityError::parameter(
                "configuration",
                format!(
                    "expected {flavours} flavors, got {} segment lists and {} full-line flags",
                    segments.len(),
                    full.len()
                ),
            ));
        }
        let beta = self.model.beta();
        let mut staged = Vec::with_capacity(flavours);
        for (flavour, entries) in segments.iter().enumerate() {
            if full[flavour] && !entries.is_empty() {
                return Err(ImpurityError::parameter(
                    "configuration",
                    format!("flavor {flavour} cannot carry a full line and segments"),
                ));
            }
            let mut built = Vec::with_capacity(entries.len());
            for &(start, end) in entries {
                if !start.is_finite() || !end.is_finite() {
                    return Err(ImpurityError::parameter(
                        "configuration",
                        "segment endpoints must be finite",
                    ));
                }
                let length = end - start;
                if start < 0.0 || start >= beta {
                    return Err(ImpurityError::parameter(
                        "configuration",
                        format!("segment start {start} outside [0, {beta})"),
                    ));
                }
                if length <= TIME_EPS || length >= beta {
                    return Err(ImpurityError::parameter(
                        "configuration",
                        format!("segment length {length} outside (0, {beta})"),
                    ));
                }
                built.push(Segment { start, end });
            }
            for first in 0..built.len() {
                for second in (first + 1)..built.len() {
                    let left = split_interval(built[first].start, built[first].end, beta);
                    let right = split_interval(built[second].start, built[second].end, beta);
                    let overlap = right
                        .iter()
                        .map(|&(start, end)| occupied_overlap(&left, start, end, beta))
                        .sum::<f64>();
                    if overlap > TIME_EPS {
                        return Err(ImpurityError::parameter(
                            "configuration",
                            format!("segments of flavor {flavour} overlap in time"),
                        ));
                    }
                }
            }
            staged.push(built);
        }
        self.segments = staged;
        self.full = full.to_vec();
        Ok(())
    }

    // ---------------------------------------------------------------- weights

    /// Weight of the current configuration as `(sign, log|w|)`.
    pub fn weight(&self) -> (f64, f64) {
        let mut sign = 1.0;
        let mut log_weight = 0.0;
        for flavour in 0..self.flavours() {
            if self.segments[flavour].is_empty() {
                continue;
            }
            let Some((determinant_sign, log_abs)) = self.determinant(flavour) else {
                return (0.0, f64::NEG_INFINITY);
            };
            sign *= determinant_sign;
            log_weight += log_abs;
        }
        for orbital in 0..self.orbitals() {
            let length = self.occupied_length(2 * orbital) + self.occupied_length(2 * orbital + 1);
            log_weight -= self.model.epsilon(orbital) * length;
        }
        let intervals = (0..self.flavours())
            .map(|flavour| self.occupied_intervals(flavour))
            .collect::<Vec<_>>();
        for first in 0..self.flavours() {
            for second in (first + 1)..self.flavours() {
                let coupling = self.interaction_coupling(first, second);
                if coupling == 0.0 {
                    continue;
                }
                let overlap = intervals[second]
                    .iter()
                    .map(|&(start, end)| {
                        occupied_overlap(&intervals[first], start, end, self.model.beta())
                    })
                    .sum::<f64>();
                log_weight -= coupling * overlap;
            }
        }
        (sign, log_weight)
    }

    /// Sign and logarithm of the absolute determinant of one flavor.
    /// Hybridization matrix of one flavour, `None` when the flavour is empty.
    fn segment_matrix(&self, flavour: usize) -> Option<DenseMatrix> {
        let segments = &self.segments[flavour];
        let size = segments.len();
        if size == 0 {
            return None;
        }
        let orbital = flavour / 2;
        let mut entries = Vec::with_capacity(size * size);
        for annihilation in segments {
            for creation in segments {
                entries.push(
                    self.model
                        .hybridization(orbital, annihilation.end - creation.start),
                );
            }
        }
        DenseMatrix::from_row_major(size, size, entries).ok()
    }

    fn determinant(&self, flavour: usize) -> Option<(f64, f64)> {
        let Some(matrix) = self.segment_matrix(flavour) else {
            return Some((1.0, 0.0));
        };
        let estimate = determinant_estimate(&matrix).ok()?;
        if estimate.sign() == 0.0 || !estimate.log_abs_det().is_finite() {
            return None;
        }
        Some((estimate.sign(), estimate.log_abs_det()))
    }

    /// Pivot ratio `min|u_ii| / max|u_ii|` of the hybridization determinant of
    /// one flavour (`1.0` for an empty flavour, `0.0` when it is singular).
    pub fn determinant_pivot_ratio(&self, flavour: usize) -> f64 {
        match self.segment_matrix(flavour) {
            None => 1.0,
            Some(matrix) => determinant_estimate(&matrix)
                .map(|estimate| estimate.pivot_ratio())
                .unwrap_or(0.0),
        }
    }

    /// Numerical resolution of [`Self::sign`]: the smallest pivot ratio over the
    /// occupied flavours.
    pub fn sign_resolution(&self) -> f64 {
        (0..self.flavours())
            .map(|flavour| self.determinant_pivot_ratio(flavour))
            .fold(1.0_f64, f64::min)
    }

    /// Interaction of two flavors; zero for a flavor with itself.
    ///
    /// Delegates to [`MultiOrbitalSiam::flavour_coupling`], the single source
    /// of truth for the density-density coupling, so a Kanamori interaction
    /// reaches every weight and every move.
    fn interaction_coupling(&self, first: usize, second: usize) -> f64 {
        self.model.flavour_coupling(first, second)
    }

    /// Overlap of the occupied sets of two flavors.
    fn pair_overlap(&self, first: usize, second: usize) -> f64 {
        let beta = self.model.beta();
        let intervals = self.occupied_intervals(first);
        self.occupied_intervals(second)
            .iter()
            .map(|&(start, end)| occupied_overlap(&intervals, start, end, beta))
            .sum()
    }

    // ---------------------------------------------------------------- geometry
    fn occupied_length(&self, flavour: usize) -> f64 {
        if self.full[flavour] {
            self.model.beta()
        } else {
            self.segments[flavour]
                .iter()
                .map(|segment| segment.length())
                .sum()
        }
    }

    /// Occupied intervals of one flavor on `[0, beta)`.
    fn occupied_intervals(&self, flavour: usize) -> Vec<(f64, f64)> {
        let beta = self.model.beta();
        if self.full[flavour] {
            return vec![(0.0, beta)];
        }
        let mut intervals = Vec::with_capacity(2 * self.segments[flavour].len());
        for segment in &self.segments[flavour] {
            if segment.end <= beta {
                intervals.push((segment.start, segment.end));
            } else {
                intervals.push((segment.start, beta));
                intervals.push((0.0, segment.end - beta));
            }
        }
        intervals.sort_by(|left, right| left.0.partial_cmp(&right.0).expect("finite times"));
        intervals
    }

    /// Maximal empty length starting at `time` (zero when `time` is occupied).
    fn gap_length_from(&self, flavour: usize, time: f64) -> f64 {
        let beta = self.model.beta();
        if self.full[flavour] {
            return 0.0;
        }
        let mut distance = beta;
        for (start, end) in self.occupied_intervals(flavour) {
            if time > start - TIME_EPS && time < end - TIME_EPS {
                return 0.0;
            }
            let mut ahead = (start - time).rem_euclid(beta);
            if ahead < TIME_EPS {
                ahead = 0.0;
            }
            if ahead < distance {
                distance = ahead;
            }
        }
        distance
    }

    /// Maximal occupied length starting at `time`, or `None` in a gap.
    fn occupation_from(&self, flavour: usize, time: f64) -> Option<f64> {
        let beta = self.model.beta();
        if self.full[flavour] {
            return Some(beta);
        }
        #[cfg(test)]
        if self.legacy_updates {
            return self
                .occupied_intervals(flavour)
                .into_iter()
                .find_map(|(start, end)| {
                    (time >= start - TIME_EPS && time < end - TIME_EPS).then_some(end - time)
                });
        }
        // An antisegment can cross beta. Splitting here would allow filling
        // a wrapping gap without ever proposing its reverse (Gull Eq. 99).
        for segment in &self.segments[flavour] {
            let offset = (time - segment.start).rem_euclid(beta);
            if offset < segment.length() - TIME_EPS {
                return Some(segment.length() - offset);
            }
        }
        None
    }

    /// Empty intervals of one flavor as `(start, length)`; a gap that wraps the
    /// boundary is returned as a single entry.
    fn gaps(&self, flavour: usize) -> Vec<(f64, f64)> {
        let beta = self.model.beta();
        if self.full[flavour] {
            return Vec::new();
        }
        let occupied = self.occupied_intervals(flavour);
        if occupied.is_empty() {
            return vec![(0.0, beta)];
        }
        let mut gaps = Vec::with_capacity(occupied.len());
        let mut start = occupied[occupied.len() - 1].1;
        for &(interval_start, interval_end) in &occupied {
            let length = interval_start - start;
            if length > TIME_EPS {
                gaps.push((start, length));
            }
            start = interval_end;
        }
        // The gap that wraps the boundary: from the last end forward through
        // `beta` and `0` to the first occupied start.
        let length = occupied[0].0 + beta - start;
        if length > TIME_EPS {
            gaps.push((start, length));
        }
        gaps
    }

    fn gap_count(&self, flavour: usize) -> usize {
        self.gaps(flavour).len()
    }

    fn overlaps(&self, flavour: usize, start: f64, end: f64) -> bool {
        let beta = self.model.beta();
        let candidate = split_interval(start, end, beta);
        self.segments[flavour].iter().any(|segment| {
            let existing = split_interval(segment.start, segment.end, beta);
            candidate.iter().any(|&(start, end)| {
                existing
                    .iter()
                    .any(|&(other_start, other_end)| start < other_end && other_start < end)
            })
        })
    }

    /// Occupied pattern as sorted disjoint intervals on `[0, beta)`.
    fn pattern(&self, flavour: usize) -> Vec<(f64, f64)> {
        self.occupied_intervals(flavour)
    }

    /// Replace the flavor's pattern, folding a leading `(0, x)` and a trailing
    /// `(y, beta)` piece into one wrapping segment.
    fn set_pattern(&mut self, flavour: usize, intervals: Vec<(f64, f64)>) {
        let beta = self.model.beta();
        let mut intervals = intervals
            .into_iter()
            .filter(|(start, end)| end - start > TIME_EPS)
            .collect::<Vec<_>>();
        intervals.sort_by(|left, right| left.0.partial_cmp(&right.0).expect("finite times"));
        self.segments[flavour].clear();
        if intervals.is_empty() {
            self.full[flavour] = false;
            return;
        }
        if intervals.len() == 1 && intervals[0].0 <= TIME_EPS && intervals[0].1 >= beta - TIME_EPS {
            self.full[flavour] = true;
            return;
        }
        self.full[flavour] = false;
        let mut first = 0;
        let mut last = intervals.len();
        let wraps =
            intervals[0].0 <= TIME_EPS && intervals[intervals.len() - 1].1 >= beta - TIME_EPS;
        if wraps {
            let head = intervals[intervals.len() - 1].0;
            let tail = intervals[0].1 + beta;
            self.segments[flavour].push(Segment {
                start: head,
                end: tail,
            });
            first = 1;
            last = intervals.len() - 1;
        }
        for &(start, end) in &intervals[first..last] {
            self.segments[flavour].push(Segment { start, end });
        }
    }

    /// Add `[start, end)` to the occupied pattern, merging overlaps.
    fn add_occupied(&mut self, flavour: usize, start: f64, end: f64) {
        let beta = self.model.beta();
        let mut pieces = self.pattern(flavour);
        let offset = start.rem_euclid(beta);
        let length = end - start;
        if offset + length <= beta {
            pieces.push((offset, offset + length));
        } else {
            pieces.push((offset, beta));
            pieces.push((0.0, offset + length - beta));
        }
        pieces.sort_by(|left, right| left.0.partial_cmp(&right.0).expect("finite times"));
        let mut merged: Vec<(f64, f64)> = Vec::with_capacity(pieces.len());
        for piece in pieces {
            match merged.last_mut() {
                Some(last) if piece.0 <= last.1 + TIME_EPS => {
                    last.1 = last.1.max(piece.1);
                }
                _ => merged.push(piece),
            }
        }
        self.set_pattern(flavour, merged);
    }

    /// Remove `[start, end)` from the occupied pattern.
    fn carve(&mut self, flavour: usize, start: f64, end: f64) {
        let beta = self.model.beta();
        let pieces = self.pattern(flavour);
        let mut result = Vec::with_capacity(2 * pieces.len());
        for (outer_start, outer_end) in pieces {
            let mut remaining = vec![(outer_start, outer_end)];
            for shift in [-beta, 0.0, beta] {
                let hole_start = start + shift;
                let hole_end = end + shift;
                let mut next = Vec::with_capacity(remaining.len() + 1);
                for (piece_start, piece_end) in remaining {
                    if hole_end <= piece_start + TIME_EPS || hole_start >= piece_end - TIME_EPS {
                        next.push((piece_start, piece_end));
                        continue;
                    }
                    if hole_start > piece_start + TIME_EPS {
                        next.push((piece_start, hole_start));
                    }
                    if hole_end < piece_end - TIME_EPS {
                        next.push((hole_end, piece_end));
                    }
                }
                remaining = next;
            }
            result.extend(remaining);
        }
        self.set_pattern(flavour, result);
    }
}

/// Overlap of `[start, end)` with a periodic set of intervals on `[0, beta)`.
fn occupied_overlap(intervals: &[(f64, f64)], start: f64, end: f64, beta: f64) -> f64 {
    let mut total = 0.0;
    for shift in [-beta, 0.0, beta] {
        let lower = start + shift;
        let upper = end + shift;
        for &(interval_start, interval_end) in intervals {
            let overlap_start = lower.max(interval_start);
            let overlap_end = upper.min(interval_end);
            if overlap_end > overlap_start {
                total += overlap_end - overlap_start;
            }
        }
    }
    total
}

/// Reduce a time difference into `[0, beta)` and return the antiperiodic sign
/// that the reduction introduced.
fn reduce_time(delta: f64, beta: f64) -> (f64, f64) {
    let wraps = (delta / beta).floor();
    let mut reduced = delta - wraps * beta;
    if reduced < 0.0 {
        reduced += beta;
    }
    if reduced >= beta {
        reduced -= beta;
    }
    let sign = if (wraps as i64).rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    };
    (reduced, sign)
}

fn split_interval(start: f64, end: f64, beta: f64) -> Vec<(f64, f64)> {
    if end <= beta {
        vec![(start, end)]
    } else {
        vec![(start, beta), (0.0, end - beta)]
    }
}

#[cfg(test)]
#[test]
fn wrapping_antisegment_has_a_reverse_move() {
    let model = MultiOrbitalSiam::new(
        vec![-1.0],
        vec![vec![3.0]],
        vec![vec![BathLevel::new(0.3, 0.45).unwrap()]],
        8.0,
    )
    .unwrap();
    let mut solver = MultiOrbitalCthyb::new(model, 48).unwrap();
    solver
        .set_configuration(&[vec![(7.0, 9.0)], vec![]], &[false, false])
        .unwrap();
    let before = solver.occupied_intervals(0);
    let log_weight = solver.log_weight();
    assert_eq!(solver.occupation_from(0, 7.5), Some(1.5));
    assert_eq!(solver.occupation_from(0, 0.25), Some(0.75));
    solver.carve(0, 7.5, 8.5);
    assert!(solver.gaps(0).contains(&(7.5, 1.0)));
    solver.add_occupied(0, 7.5, 8.5);
    assert_eq!(solver.occupied_intervals(0), before);
    assert_eq!(solver.log_weight(), log_weight);
    assert_eq!(solver.occupation_from(0, 7.5), Some(1.5));
}

#[cfg(test)]
#[test]
#[ignore = "negative control for the historical shift and split antisegment proposals"]
fn low_temperature_double_occupancy_bias() {
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    // Rounded ED anchors checked in low_temperature_double_occupancy_matches_ed.
    let exact_density = 1.493971;
    let exact_double = 0.024207;
    let interaction = KanamoriInteraction::new(3.0, 2.0, 0.5, 0.5).unwrap();
    let levels = [(0.30, 0.45), (-0.20, 0.40), (0.10, 0.35)];
    let model = MultiOrbitalSiam::new(
        vec![-1.40, -1.50, -1.60],
        vec![vec![0.0; 3]; 3],
        levels
            .into_iter()
            .map(|(e, v)| vec![BathLevel::new(e, v).unwrap()])
            .collect(),
        8.0,
    )
    .unwrap()
    .with_density_density_interaction(interaction);
    let mut solver = MultiOrbitalCthyb::new(model, 48).unwrap();
    solver.legacy_updates = true;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x33_6002);
    for _ in 0..4_000 {
        solver.sweep(&mut rng);
    }
    solver.reset_measurements();
    let mut density = 0.0;
    let mut doubles = [0.0; 40];
    for bin in &mut doubles {
        let mut n = 0.0;
        let mut sign = 0.0;
        for _ in 0..600 {
            solver.sweep(&mut rng);
            let s = solver.sign();
            sign += s;
            n += s * solver.total_density();
            *bin += s * solver.total_double_occupancy();
        }
        density += n / sign / 40.0;
        *bin /= sign;
    }
    let double = doubles.iter().sum::<f64>() / 40.0;
    let error = (doubles.iter().map(|d| (d - double).powi(2)).sum::<f64>() / (39.0 * 40.0)).sqrt();
    let density_gap = (density - exact_density) / exact_density;
    let double_gap = (double - exact_double) / exact_double;
    println!("legacy density {density:.6}, double {double:.6} +/- {error:.6}, gap {double_gap:.6}");
    assert!(density_gap.abs() < 0.03);
    assert!(double_gap < -0.04);
}

fn accept(log_alpha: f64, rng: &mut impl Rng) -> bool {
    log_alpha >= 0.0 || rng.random::<f64>() < log_alpha.exp()
}
