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
//!
//! The trajectory solver is generalised by [`trajectory`]: a dense
//! finite-dimensional Lindblad integrator with arbitrary jump operators, a
//! second-order jump-placement scheme and entanglement-entropy observables.
//! It is validated against the exact master equation (dense Liouvillian
//! propagation) rather than only against closed-form single-channel decay.
//!
//! The second entry is a deterministic steady-state inchworm (IQMC) prototype
//! for the single-orbital Anderson model on the Keldysh contour, formulated
//! directly in the steady state (time-difference representation). It provides
//! the exact one-loop hybridisation self-energy resummed by the time-difference
//! Keldysh Dyson equation (benchmark-exact for `U = 0`: the paper's resonant
//! level model), a static Hartree interaction vertex, and the fixed-point
//! skeleton of the inchworm self-consistency condition with tracked residuals.
//! The restricted-propagator (NCA/OCA) layer and the Kondo regime are *not*
//! implemented. See [`inchworm`] for the equations, what is exact versus
//! truncated, and the exact equation that blocks the remaining diagrams.

use std::fmt;

pub mod inchworm;
pub mod inchworm_keldysh;
pub mod keldysh;
pub mod mc;
pub mod resonant;
pub mod trajectory;
pub mod two_level;

pub use inchworm_keldysh::{
    ContourGrid, InchwormKeldysh, InchwormKeldyshConfig, InchwormKeldyshSolution,
};
pub use keldysh::{
    BathLevel, KeldyshConfig, KeldyshContour, KeldyshModel, KeldyshProbe, KeldyshSampler,
};
pub use mc::{KeldyshRealTime, LindbladTrajectory, SteadyTwoLevel};
pub use trajectory::{
    bipartite_entropy, purity, von_neumann_entropy, JumpScheme, LindbladModel, TrajectorySampler,
};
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
