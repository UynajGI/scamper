//! Gutzwiller-projected Slater-determinant variational Monte Carlo.
//!
//! A half-filled non-interacting Fermi sea on the shared CSR graph is
//! multiplied by `prod_i [1 - (1-g) n_i^up n_i^down]` and sampled with
//! Metropolis hops. The local energy includes the fermionic determinant
//! ratios of the hopping terms, so the variational energy is an upper bound
//! on the exact Hubbard ground-state energy.

pub mod mc;
pub mod model;
pub mod sampler;

pub use mc::GutzwillerHubbard;
pub use model::GutzwillerHubbardModel;
pub use sampler::GutzwillerHubbardSampler;
