//! Stochastic series expansion for the antiferromagnetic Heisenberg model.
//!
//! The finite-`M` operator string is sampled by a diagonal update
//! (`H_1 = J(1/4 - S_i^z S_j^z)`) and a deterministic-loop update that flips
//! every loop with probability 1/2 and toggles crossed operators between
//! `H_1` and the exchange `H_2`. The sampled operator sum is the positive
//! decomposition of `-H + J N_b/4`; `SseHeisenbergSampler::energy` removes
//! that shift. Only bipartite graphs are accepted.

pub mod mc;
pub mod model;
pub mod post_measurement;
pub mod sampler;

pub use mc::SseHeisenberg;
pub use model::SseHeisenbergModel;
pub use post_measurement::{FrozenPostMeasurementHeisenberg, PostMeasurementHeisenberg};
pub use sampler::SseHeisenbergSampler;
