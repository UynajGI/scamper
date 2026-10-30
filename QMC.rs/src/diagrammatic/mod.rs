//! Diagrammatic expansions for quantum impurity models.
//!
//! The first entry is the single-site Holstein model. Its self-energy is
//! expanded in the electron-phonon coupling; the tadpole and sunset
//! diagrams are implemented and validated against exact diagonalization of
//! the phonon Fock space. The all-order DiagMC sampler that sums the
//! remaining rainbow and crossed diagrams is the next step.

pub mod holstein;
pub mod quasi_mc;

pub use holstein::{second_order_self_energy, HolsteinModel};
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
