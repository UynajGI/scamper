//! Worm algorithm for the Trotterized transverse-field Ising model.
//!
//! The worm acts on the high-temperature bond expansion of the space-time
//! Ising model produced by the [`crate::lattice::pimc`] Trotter mapping. It
//! complements the Wolff cluster sampler: the worm yields the spin-spin
//! correlation `G(r, tau)` directly from the head-tail statistics, while the
//! closed sector supplies its exact normalization.

pub mod heisenberg;
pub mod mc;
pub mod sampler;

pub use heisenberg::WormHeisenbergSampler;
pub use mc::{WormHeisenberg, WormTfim};
pub use sampler::WormTfimSampler;
