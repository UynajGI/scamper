//! Diagrammatic expansions for quantum impurity models.
//!
//! The first entry is the single-site Holstein model. Its self-energy is
//! expanded in the electron-phonon coupling; the tadpole, sunset, and the
//! two `g^4` diagrams (rainbow and crossed) are implemented and validated
//! against exact diagonalization of the phonon Fock space.
//!
//! [`diagmc`] adds the minimal full-topology diagrammatic Monte Carlo
//! sampler: it samples every matching of the `2 n` interaction vertices of
//! the self-energy (nested, crossed and sequential topologies) with
//! Metropolis updates, an explicit symmetry factor and phase tracking. It
//! reproduces the `g^2` diagram exactly and is validated against exact
//! enumeration of its own configuration space; the external-point and
//! equal-time insertions that would be needed for a converged
//! arbitrary-order result are documented as not implemented.
//!
//! [`cdet`] adds the determinant ("CDet") expansion for a single Fermi
//! polaron: the bath exchange bubbles are summed by an `n x n` determinant of
//! bare bath propagators, the closed impurity loop factors out, and the
//! truncated series is validated against exact diagonalization of the finite
//! ring. It also carries a Metropolis sampler for the same weights.
//!
//! [`ep_ctint`] adds the retarded-interaction continuous-time Monte Carlo
//! (CT-INT) expansion of a Holstein chain: the phonons are traced out exactly,
//! every diagram is a pair of density operators joined by the retarded kernel
//! `D(tau) = g^2 [(1+n_B) e^(-omega tau) + n_B e^(omega tau)]`, and the fermion
//! sector is a determinant over the bare lattice propagators. It is validated
//! against the closed-form single-site trace, against Fock-space exact
//! diagonalization, and against second-order perturbation theory.

pub mod cdet;
pub mod diagmc;
pub mod electron_gas;
pub mod ep_ctint;
pub mod holstein;
pub mod mc;
pub mod quasi_mc;
pub mod skeleton;

pub use ep_ctint::{EpCtintRun, EpCtintSampler, HolsteinLattice, PhononLine};
pub use holstein::{fourth_order_self_energy, second_order_self_energy, HolsteinModel};
pub use mc::{CdetPolaron, EpCtintHolstein};
pub use quasi_mc::PathIntegralModel;

use std::fmt;

/// Errors raised by the diagrammatic helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiagrammaticError {
    /// A model parameter is outside its valid domain.
    InvalidParameter {
        /// Field name.
        field: &'static str,
        /// Human-readable reason.
        reason: String,
    },
}

impl DiagrammaticError {
    pub(crate) fn parameter(field: &'static str, reason: impl Into<String>) -> Self {
        Self::InvalidParameter {
            field,
            reason: reason.into(),
        }
    }
}

impl fmt::Display for DiagrammaticError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { field, reason } => {
                write!(formatter, "invalid parameter `{field}`: {reason}")
            }
        }
    }
}

impl std::error::Error for DiagrammaticError {}
