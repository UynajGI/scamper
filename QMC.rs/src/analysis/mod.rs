//! Post-processing analysis for QMC data.
//!
//! The first entry is Maximum Entropy analytic continuation of imaginary-time
//! data (Gubernatis, Kawashima & Werner 2016, Chapter 12 and Appendix O):
//! recover a non-negative spectral function from a discretized kernel
//! `G_i = sum_j K_ij A_j` with Gaussian errors by maximizing
//! `alpha S(A) - chi^2/2`.

use std::fmt;

pub mod continuation;

pub use continuation::{maximum_entropy, maximum_entropy_svd, MaxEntInput, MaxEntSolution};

/// Errors raised by the analysis helpers.
#[derive(Debug, Clone, PartialEq)]
pub enum AnalysisError {
    /// A dimension, value, or parameter is invalid.
    Invalid {
        /// Field name.
        field: &'static str,
        /// Human-readable reason.
        reason: String,
    },
    /// The Maximum Entropy Newton iteration did not converge.
    NotConverged {
        /// Last gradient norm.
        gradient: f64,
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
            Self::Invalid { field, reason } => write!(formatter, "invalid {field}: {reason}"),
            Self::NotConverged { gradient } => {
                write!(
                    formatter,
                    "Maximum Entropy did not converge (|grad| = {gradient})"
                )
            }
        }
    }
}

impl std::error::Error for AnalysisError {}
