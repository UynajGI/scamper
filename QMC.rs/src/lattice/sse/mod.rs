//! Stochastic series expansion (SSE) for the transverse-field Ising model.
//!
//! The finite-`M` operator string is sampled by a diagonal update
//! (`H_0 = h`, `H_1 = J(sigma_z sigma_z + 1)`) and a space-time cluster
//! update. The simulated operator sum is the antiferromagnetic TFIM plus the
//! constant `J N_b + h N`; `SseTfimSampler::energy` removes that shift.

pub mod mc;
pub mod model;
pub(super) mod resident;
pub mod sampler;

pub use mc::SseTfim;
pub use model::SseTfimModel;
pub use sampler::SseTfimSampler;
