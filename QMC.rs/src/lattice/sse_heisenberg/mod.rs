//! Stochastic series expansion for the antiferromagnetic Heisenberg model.
//!
//! The finite-`M` operator string is sampled by a diagonal update
//! (`H_1 = J(1/4 - S_i^z S_j^z)`) and a deterministic-loop update that flips
//! every loop with probability 1/2 and toggles crossed operators between
//! `H_1` and the exchange `H_2`. The sampled operator sum is the positive
//! decomposition of `-H + J N_b/4`; `SseHeisenbergSampler::energy` removes
//! that shift. Only bipartite graphs are accepted.
//!
//! `post_measurement` adds the post-measurement ensembles
//! `rho^s ∝ P^s e^{-beta H} P^s`: diagonal `S^z` conditioning
//! (`PostMeasurementHeisenberg`, `FrozenPostMeasurementHeisenberg`) and the
//! sign-free non-diagonal total-spin measurements of Baweja, Luitz & Garratt
//! 2025 (`NonDiagonalPostMeasurementHeisenberg`, nearest-neighbour singlets).
//!
//! `weak_measurement` adds the finite-strength generalization
//! `rho_mu^s ∝ W^s e^{-beta H} W^s` of that paper's Sec. III B, with
//! `W^s = w_s exp[(s - 1/2) mu S_j . S_k]`: `WeakMeasurementHeisenberg`
//! interpolates between the unmeasured thermal state (`mu = 0`) and the
//! projective ensembles (`mu -> infinity`).

pub mod mc;
pub mod model;
pub mod on_the_fly;
pub mod post_measurement;
pub mod rotated_measurement;
pub mod sampler;
pub mod weak_measurement;

pub use mc::{RotatedMeasurement, SseHeisenberg};
pub use model::SseHeisenbergModel;
pub use on_the_fly::{OnTheFlyOperators, Operator, Vertex, VertexKind};
pub use post_measurement::{
    BondOutcome, FrozenPostMeasurementHeisenberg, NonDiagonalPostMeasurementHeisenberg,
    PostMeasurementHeisenberg,
};
pub use rotated_measurement::{
    RotatedChannel, RotatedPostMeasurementEstimate, RotatedPostMeasurementHeisenberg, RotatedVertex,
};
pub use sampler::SseHeisenbergSampler;
pub use weak_measurement::WeakMeasurementHeisenberg;
