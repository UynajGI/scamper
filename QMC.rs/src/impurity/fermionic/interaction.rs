//! Kanamori (Slater-Kanamori) two-body interaction for multi-orbital impurities.
//!
//! [`MultiOrbitalSiam`](super::multiorbital::MultiOrbitalSiam) stores a
//! density-density interaction matrix: `U_m` on the diagonal and `U'_{mn}` off
//! the diagonal. That covers the density-density multi-orbital Anderson model,
//! but the rotationally invariant interaction of a partially filled `d` or `f`
//! shell also contains the Hund exchange and the pair-hopping term, and those
//! two terms distinguish the parallel-spin inter-orbital coupling from the
//! anti-parallel one. This module supplies the standard **Slater-Kanamori
//! (SK)** parameterisation of that interaction together with the
//! flavour-resolved coupling matrices the segment picture consumes.
//!
//! # Hamiltonian
//!
//! With a uniform Hubbard `U`, Hund coupling `J = j_hund` and pair-hopping
//! `J_pair`, the interaction of `n` orbitals is (Kanamori 1963; Gull et al.
//! 2011, Rev. Mod. Phys. **83**, 349, Eq. (13))
//!
//! ```text
//! H_int = U   sum_m            n_{m,up} n_{m,dn}
//!       + U'  sum_{m != m'}    n_{m,up} n_{m',dn}
//!       + (U' - J) sum_{m < m', sigma} n_{m,sigma} n_{m',sigma}
//!       - J   sum_{m != m'}  ( d^dag_{m,up} d^dag_{m,dn} d_{m',up} d_{m',dn}
//!                            + d^dag_{m,up} d^dag_{m',dn} d_{m',up} d_{m,dn} ).
//! ```
//!
//! The first line is the intra-orbital Hubbard repulsion, the second and third
//! lines the inter-orbital repulsion for anti-parallel and parallel spins, and
//! the last line holds the pair-hopping and the spin-flip (exchange) term. Both
//! operators of the last line are **non-diagonal** in the occupation-number
//! basis.
//!
//! The parameters are not independent. Coulomb integrals in the Slater
//! parameterisation obey `U' = U - 2 J`, and the pair-hopping amplitude equals
//! the Hund coupling, `J_pair = J`; [`KanamoriInteraction::new`] enforces both
//! relations and [`KanamoriInteraction::from_slater`] derives them from
//! `U` and the ratio `J / U`.
//!
//! # Density-density projection and the segment picture
//!
//! The segment picture of Gull et al. (2011), section V, evaluates the trace of
//! a **density-density** interaction exactly: the interaction action becomes a
//! sum over pairwise overlaps of the occupied imaginary-time intervals
//! (Gull et al. 2011, Eq. (95)), so no general trace over the Fock space is
//! needed. Only the diagonal part of the Hamiltonian above survives that
//! treatment. Its coupling of two flavours `f = 2 m + sigma` and
//! `g = 2 m' + sigma'` is
//!
//! ```text
//! W_{fg} = U        if m == m'                     (one orbital, both spins)
//!        = U'       if m != m' and sigma != sigma'  (anti-parallel spins)
//!        = U' - J   if m != m' and sigma == sigma'  (parallel spins)
//! ```
//!
//! which is exactly the `S^z S^z` truncation of the Hund exchange: writing
//! `-2 J S_m . S_m' = -2 J S^z_m S^z_m' - J (S^+_m S^-_m' + S^-_m S^+_m')`,
//! dropping the last bracket leaves the Ising shift that separates `U'` from
//! `U' - J` above. [`KanamoriInteraction::pair_coupling`] is the single
//! implementation of `W`, and
//! [`KanamoriInteraction::density_couplings`] exposes the whole matrix.
//!
//! The two operators of the last line cannot be written as a sum of
//! occupation-number products, hence they cannot be folded into the segment
//! weight. [`KanamoriInteraction::has_non_diagonal`] reports whether they are
//! present, and [`KanamoriInteraction::non_diagonal_terms`] names them.
//! [`MultiOrbitalSiam::with_interaction`](super::multiorbital::MultiOrbitalSiam::with_interaction)
//! refuses such an interaction instead of dropping the terms silently, and
//! [`MultiOrbitalSiam::with_density_density_interaction`](super::multiorbital::MultiOrbitalSiam::with_density_density_interaction)
//! is the explicit opt-in to the projection, which records the discarded terms
//! in [`dropped_terms`](super::multiorbital::MultiOrbitalSiam::dropped_terms).
//!
//! # Two-body matrix
//!
//! [`KanamoriInteraction::matrix`] returns the interaction as an operator on
//! normal-ordered flavour pairs,
//!
//! ```text
//! H_int = sum_{a<b} sum_{c<d} V_{(ab),(cd)} d^dag_a d^dag_b d_d d_c ,
//! ```
//!
//! with `V` computed from the case analysis above (never tabulated). The
//! resulting matrix is `F^2 x F^2` for `F` flavours: `16 x 16` for two
//! orbitals, `64 x 64` for four. It is the form an exact diagonalisation wants,
//! and `tests/impurity_general_interaction.rs` uses it as one of two
//! independent constructions of the Hamiltonian.
//!
//! # Example
//!
//! ```
//! use qmc_rs::impurity::fermionic::KanamoriInteraction;
//!
//! // U = 4 eV, J = 0.4 eV: U' = U - 2 J = 3.2 eV and J_pair = J.
//! let interaction = KanamoriInteraction::new(4.0, 3.2, 0.4, 0.4).unwrap();
//! assert!(interaction.has_non_diagonal());
//! assert_eq!(interaction.non_diagonal_terms().len(), 2);
//!
//! // Flavour f = 2 m + sigma, so 0/1 are orbital 0 and 2/3 orbital 1.
//! assert_eq!(interaction.pair_coupling(0, 1), 4.0);   // same orbital
//! assert_eq!(interaction.pair_coupling(0, 3), 3.2);   // anti-parallel spins
//! // `U' - J` is 2.8000000000000003 in binary floating point, so compare with
//! // a tolerance: `parallel_coupling()` is the exact expression the weight uses.
//! assert!((interaction.pair_coupling(0, 2) - 2.8).abs() < 1e-12); // parallel spins
//!
//! // A vanishing Hund coupling leaves a pure density-density interaction.
//! let diagonal = KanamoriInteraction::new(4.0, 4.0, 0.0, 0.0).unwrap();
//! assert!(!diagonal.has_non_diagonal());
//! ```

use nalgebra::DMatrix;

use crate::impurity::ImpurityError;

/// Relative tolerance of the two Slater relations `U' = U - 2 J` and
/// `J_pair = J`.
const KANAMORI_TOLERANCE: f64 = 1e-10;

/// Slater-Kanamori two-body interaction of a multi-orbital impurity.
///
/// The four parameters are the Hubbard `u`, the inter-orbital `u_prime`, the
/// Hund coupling `j_hund` and the pair-hopping amplitude `j_pair`; see the
/// [module documentation](self) for the Hamiltonian and the two constraints
/// that tie them together.
///
/// The interaction is *uniform* over the orbitals: every orbital carries the
/// same `u`, and every orbital pair the same `u_prime` and `j_hund`. A
/// material with inequivalent shells needs one instance per shell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KanamoriInteraction {
    u: f64,
    u_prime: f64,
    j_hund: f64,
    j_pair: f64,
}

impl KanamoriInteraction {
    /// Construct a validated interaction from the four parameters.
    ///
    /// # Errors
    ///
    /// Every rejected input is reported as [`ImpurityError::InvalidParameter`]
    /// with the offending field name:
    ///
    /// * a non-finite or negative parameter → that parameter's name;
    /// * `u_prime != u - 2 * j_hund` → `u_prime`;
    /// * `j_pair != j_hund` → `j_pair`.
    pub fn new(u: f64, u_prime: f64, j_hund: f64, j_pair: f64) -> Result<Self, ImpurityError> {
        for (field, value) in [
            ("u", u),
            ("u_prime", u_prime),
            ("j_hund", j_hund),
            ("j_pair", j_pair),
        ] {
            if !value.is_finite() {
                return Err(ImpurityError::parameter(
                    field,
                    format!("must be finite, got {value}"),
                ));
            }
            if value < 0.0 {
                return Err(ImpurityError::parameter(
                    field,
                    format!("must not be negative, got {value}"),
                ));
            }
        }
        let expected_prime = u - 2.0 * j_hund;
        let prime_scale = 1.0 + expected_prime.abs().max(u_prime.abs());
        if (u_prime - expected_prime).abs() > KANAMORI_TOLERANCE * prime_scale {
            return Err(ImpurityError::parameter(
                "u_prime",
                format!(
                    "the Slater relation U' = U - 2 J requires {expected_prime} for U = {u} and J = {j_hund}, got {u_prime}"
                ),
            ));
        }
        let pair_scale = 1.0 + j_pair.abs().max(j_hund.abs());
        if (j_pair - j_hund).abs() > KANAMORI_TOLERANCE * pair_scale {
            return Err(ImpurityError::parameter(
                "j_pair",
                format!("the pair-hopping amplitude must equal the Hund coupling J = {j_hund}, got {j_pair}"),
            ));
        }
        Ok(Self {
            u,
            u_prime,
            j_hund,
            j_pair,
        })
    }

    /// Construct the interaction from the Hubbard `u` and the ratio `j_ratio =
    /// J / U` of the Slater parameterisation.
    ///
    /// Derives `j_hund = j_ratio * u`, `u_prime = u - 2 * j_hund` and
    /// `j_pair = j_hund`, so the two Slater relations hold by construction.
    ///
    /// # Errors
    ///
    /// `u` must be finite and non-negative and `j_ratio` must lie in
    /// `[0, 1/3]`. The upper bound is the physical range of the Slater
    /// parameterisation: beyond `J = U / 3` the parallel-spin inter-orbital
    /// coupling `U' - J = U - 3 J` turns attractive and the interaction is no
    /// longer a repulsive Kanamori model.
    pub fn from_slater(u: f64, j_ratio: f64) -> Result<Self, ImpurityError> {
        if !u.is_finite() || u < 0.0 {
            return Err(ImpurityError::parameter(
                "u",
                format!("must be finite and non-negative, got {u}"),
            ));
        }
        if !j_ratio.is_finite() || !(0.0..=1.0 / 3.0).contains(&j_ratio) {
            return Err(ImpurityError::parameter(
                "j_ratio",
                format!("must lie in [0, 1/3], got {j_ratio}"),
            ));
        }
        let j_hund = j_ratio * u;
        Self::new(u, u - 2.0 * j_hund, j_hund, j_hund)
    }

    /// Hubbard repulsion `U` of one orbital.
    pub fn u(&self) -> f64 {
        self.u
    }

    /// Inter-orbital repulsion `U'` between opposite spins of two orbitals.
    pub fn u_prime(&self) -> f64 {
        self.u_prime
    }

    /// Hund coupling `J`.
    pub fn j_hund(&self) -> f64 {
        self.j_hund
    }

    /// Pair-hopping amplitude `J_pair`, equal to [`Self::j_hund`].
    pub fn j_pair(&self) -> f64 {
        self.j_pair
    }

    /// Inter-orbital coupling of two **parallel** spins, `U' - J`.
    pub fn parallel_coupling(&self) -> f64 {
        self.u_prime - self.j_hund
    }

    /// Whether the parallel-spin inter-orbital coupling `U' - J` is attractive.
    ///
    /// This happens for `J > U / 3`, outside the range of
    /// [`Self::from_slater`] but reachable through [`Self::new`]. The segment
    /// weight handles a negative coupling exactly (it only flips the sign of
    /// the exponential), so such a model is solvable; the flag exists so a
    /// caller can reject an unphysical parameter set.
    pub fn has_attractive_parallel_channel(&self) -> bool {
        self.parallel_coupling() < 0.0
    }

    /// Whether the interaction contains the non-diagonal pair-hopping and
    /// spin-flip terms.
    ///
    /// Both amplitudes are proportional to `J`, so the interaction is
    /// density-density exactly when `j_hund == 0`.
    pub fn has_non_diagonal(&self) -> bool {
        self.j_hund != 0.0
    }

    /// Whether the interaction is purely density-density, i.e. exactly
    /// representable in the segment picture.
    pub fn is_density_density(&self) -> bool {
        !self.has_non_diagonal()
    }

    /// The non-diagonal operators of [`Self::has_non_diagonal`], by name.
    ///
    /// The strings are the terms that a density-density (segment-picture)
    /// treatment has to discard; they are quoted verbatim by
    /// [`MultiOrbitalSiam::with_interaction`](super::multiorbital::MultiOrbitalSiam::with_interaction)
    /// and by
    /// [`dropped_terms`](super::multiorbital::MultiOrbitalSiam::dropped_terms).
    /// An empty slice means the interaction is exactly density-density.
    pub fn non_diagonal_terms(&self) -> &'static [&'static str] {
        if self.has_non_diagonal() {
            &[
                "pair hopping -J sum_{m != m'} d^dag_{m,up} d^dag_{m,dn} d_{m',up} d_{m',dn}",
                "spin flip -J sum_{m != m'} d^dag_{m,up} d^dag_{m',dn} d_{m',up} d_{m,dn}",
            ]
        } else {
            &[]
        }
    }

    /// Density-density coupling `W_{fg}` of two flavours.
    ///
    /// The flavour index is `f = 2 m + sigma` with `sigma = 0` for spin up and
    /// `1` for spin down, matching
    /// [`MultiOrbitalSiam::flavours`](super::multiorbital::MultiOrbitalSiam::flavours).
    /// The returned value is the coefficient of `n_f n_g` in the
    /// density-density projection: `U` for the two spins of one orbital, `U'`
    /// for anti-parallel spins of two orbitals, `U' - J` for parallel spins,
    /// and zero for `f == g` (a flavour does not interact with itself).
    ///
    /// This function is the single source of truth for the coupling: both
    /// [`Self::density_couplings`] and the segment weight of
    /// [`MultiOrbitalSiam`](super::multiorbital::MultiOrbitalSiam) call it, so
    /// the two cannot drift apart.
    pub fn pair_coupling(&self, first: usize, second: usize) -> f64 {
        if first == second {
            return 0.0;
        }
        if first / 2 == second / 2 {
            self.u
        } else if first % 2 != second % 2 {
            self.u_prime
        } else {
            self.parallel_coupling()
        }
    }

    /// The density-density coupling matrix `W` of `flavours` flavours.
    ///
    /// `W[(f, g)] = ` [`Self::pair_coupling`].
    pub fn density_couplings(&self, flavours: usize) -> DMatrix<f64> {
        let mut couplings = DMatrix::zeros(flavours, flavours);
        for first in 0..flavours {
            for second in (first + 1)..flavours {
                let coupling = self.pair_coupling(first, second);
                couplings[(first, second)] = coupling;
                couplings[(second, first)] = coupling;
            }
        }
        couplings
    }

    /// Coefficient of `d^dag_a d^dag_b d_d d_c` in the normal-ordered
    /// interaction, for `a < b` and `c < d`.
    ///
    /// Returns zero when the two pairs are unrelated, `U`, `U'` or `U' - J`
    /// when they coincide, `+J` for the pair-hopping pair and `-J` for the
    /// spin-flip pair. Indices outside the four-pair structure are handled by
    /// returning zero, so the routine is total.
    ///
    /// # Panics
    ///
    /// Debug builds assert `a < b` and `c < d`; the normal ordering is part of
    /// the contract of [`Self::matrix`].
    pub fn matrix_element(&self, a: usize, b: usize, c: usize, d: usize) -> f64 {
        debug_assert!(a < b, "normal-ordered pair requires a < b");
        debug_assert!(c < d, "normal-ordered pair requires c < d");
        if (a, b) == (c, d) {
            return self.pair_coupling(a, b);
        }
        // Pair hopping: both pairs are the two spins of one orbital.
        if a / 2 == b / 2 && c / 2 == d / 2 && a / 2 != c / 2 {
            return self.j_pair;
        }
        // Spin flip: both pairs span the same two orbitals with opposite spins.
        let mut first_orbitals = [a / 2, b / 2];
        let mut second_orbitals = [c / 2, d / 2];
        first_orbitals.sort_unstable();
        second_orbitals.sort_unstable();
        if first_orbitals == second_orbitals
            && first_orbitals[0] != first_orbitals[1]
            && a % 2 != b % 2
            && c % 2 != d % 2
        {
            return -self.j_hund;
        }
        0.0
    }

    /// The interaction as a `flavours^2 x flavours^2` operator on normal-ordered
    /// flavour pairs.
    ///
    /// The matrix represents
    ///
    /// ```text
    /// H_int = sum_{a<b} sum_{c<d} V_{(ab),(cd)} d^dag_a d^dag_b d_d d_c
    /// ```
    ///
    /// with `V[(a * flavours + b), (c * flavours + d)] = `
    /// [`Self::matrix_element`]. For two orbitals (`flavours = 4`) that is a
    /// `16 x 16` matrix, for four orbitals a `64 x 64` one; the entries are
    /// computed from the Kanamori formula, never tabulated.
    pub fn matrix(&self, flavours: usize) -> DMatrix<f64> {
        let pairs = flavours * flavours;
        let mut operator = DMatrix::zeros(pairs, pairs);
        for a in 0..flavours {
            for b in (a + 1)..flavours {
                for c in 0..flavours {
                    for d in (c + 1)..flavours {
                        let value = self.matrix_element(a, b, c, d);
                        if value != 0.0 {
                            operator[(a * flavours + b, c * flavours + d)] = value;
                        }
                    }
                }
            }
        }
        operator
    }
}
