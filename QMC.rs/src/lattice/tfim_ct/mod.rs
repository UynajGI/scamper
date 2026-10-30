//! Continuous-time worldline QMC for the ferromagnetic TFIM.
//!
//! Continuous field-flip times, no Trotter discretization; pair
//! insertion/removal/move and initial-spin flips sample the worldlines.

pub mod mc;
pub mod sampler;

pub use mc::CtTfim;
pub use sampler::CtTfimSampler;
