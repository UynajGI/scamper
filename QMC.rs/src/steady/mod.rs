//! Non-equilibrium / steady-state family (F6).
//!
//! The first entry is a quantum-jump (trajectory) Monte Carlo solver for a
//! driven, damped two-level system. A pure state is evolved under the
//! non-Hermitian effective Hamiltonian `H_eff = H - i/2 sum L^dag L` and
//! stochastically interrupted by Lindblad jumps; the time average over one
//! long trajectory converges to the steady-state density matrix.
//!
//! This is the stochastic-wave-function counterpart of the Keldysh
//! continuous-time QMC described by Erpenbeck, Gull, and Cohen (2023). It is
//! deliberately a separate family: the state is a pure trajectory, not an
//! imaginary-time configuration, and it shares no kernel with the
//! imaginary-time families.

use std::fmt;

pub mod mc;
pub mod two_level;

pub use mc::SteadyTwoLevel;
pub use two_level::{QuantumJumpSampler, TwoLevelModel};

/// Errors raised by the steady-state family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SteadyError {
    /// A parameter is missing, non-finite, negative, or outside the stable
    /// integration range.
    InvalidParameter {
        /// Parameter name.
        field: &'static str,
        /// Human-readable reason.
        reason: String,
    },
}

impl SteadyError {
    pub(crate) fn parameter(field: &'static str, reason: impl Into<String>) -> Self {
        Self::InvalidParameter {
            field,
            reason: reason.into(),
        }
    }
}

impl fmt::Display for SteadyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { field, reason } => {
                write!(formatter, "invalid {field}: {reason}")
            }
        }
    }
}

impl std::error::Error for SteadyError {}
