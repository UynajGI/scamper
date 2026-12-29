//! Post-processing analysis for QMC data.
//!
//! The estimators in this module consume the output of a QMC run and turn it
//! into a physical quantity.
//!
//! - [`continuation`] solves the analytic-continuation problem: a spectral
//!   function from imaginary-time correlators, by maximum entropy.
//! - [`resummation`] accelerates or resums a coupling-constant expansion,
//!   which diagrammatic QMC delivers as an asymptotic series: Pade
//!   approximants, Borel-Pade summation, and Wynn's epsilon algorithm.

use std::fmt;

pub mod continuation;
pub mod deac;
pub mod extrapolation;
pub mod resummation;
pub mod weights;

pub use continuation::{maximum_entropy, maximum_entropy_svd, MaxEntInput, MaxEntSolution};
pub use resummation::{
    gauss_laguerre, BorelPade, Estimator, Pade, PadeFit, PowerSeriesResummation, Resummation,
    Series, Shanks, DEFAULT_QUADRATURE, MAX_FACTORIAL, MAX_QUADRATURE, SINGULAR_DENOMINATOR,
    SINGULAR_PIVOT,
};

/// Failure of a post-processing step.
#[derive(Debug, Clone, PartialEq)]
pub enum AnalysisError {
    /// An input field is outside its valid domain.
    Invalid {
        /// Field name.
        field: &'static str,
        /// Human-readable reason.
        reason: String,
    },
    /// An iterative estimator did not reach its convergence target.
    NotConverged {
        /// Final gradient norm.
        gradient: f64,
    },
    /// A linear system or a rational approximant is singular, so the
    /// estimator has no value.
    SingularSystem {
        /// Component name.
        field: &'static str,
        /// Human-readable reason.
        reason: String,
    },
}

impl AnalysisError {
    pub(crate) fn invalid(field: &'static str, reason: impl Into<String>) -> Self {
        Self::Invalid {
            field,
            reason: reason.into(),
        }
    }
}

impl fmt::Display for AnalysisError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid { field, reason } => write!(formatter, "invalid `{field}`: {reason}"),
            Self::NotConverged { gradient } => {
                write!(
                    formatter,
                    "not converged: final gradient norm {gradient:.3e}"
                )
            }
            Self::SingularSystem { field, reason } => {
                write!(formatter, "singular `{field}`: {reason}")
            }
        }
    }
}

impl std::error::Error for AnalysisError {}
