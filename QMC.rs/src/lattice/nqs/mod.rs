//! Neural quantum states for lattice spin models.
//!
//! A restricted Boltzmann machine provides the amplitude
//! `psi(s) = exp(sum a_i s_i) prod_j 2 cosh(b_j + W_ji s_i)` for the
//! ferromagnetic TFIM. Configurations are sampled by Metropolis, and the
//! parameters are optimized with stochastic reconfiguration.

pub mod mc;
pub mod model;
pub mod sampler;
pub mod tvmc;

pub use mc::{RbmTfim, TvmcTfim};
pub use model::RbmTfimModel;
pub use sampler::RbmTfimSampler;
pub use tvmc::TvmcTfimSampler;
