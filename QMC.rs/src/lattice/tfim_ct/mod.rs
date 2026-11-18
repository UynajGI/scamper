//! Continuous-time worldline QMC for the ferromagnetic TFIM.
//!
//! Continuous field-flip times, no Trotter discretization; pair
//! insertion/removal/move and initial-spin flips sample the worldlines.
//!
//! Couplings live on bonds: [`CtTfimSampler::new`] scales the graph's bond
//! weights by one scalar `J` (`J_b = J * w_b`), and
//! [`CtTfimSampler::with_couplings`] takes the per-bond table directly, which
//! is how a long-range `J_ij` reaches the sampler.

pub mod mc;
pub mod sampler;

pub use mc::CtTfim;
pub use sampler::CtTfimSampler;
