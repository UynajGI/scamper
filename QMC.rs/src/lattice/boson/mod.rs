//! Canonical lattice-boson path-integral QMC (F1).
//!
//! The model is the Bose–Hubbard Hamiltonian on a shared
//! [`crate::graph::CsrGraph`], restricted to a fixed particle number and a
//! per-site occupation cutoff. For small canonical sectors the exact kernel
//! `exp(-tau H)` is dense; the sampler performs Metropolis updates on the
//! periodic path `Tr K^M`. This is the validated small-system reference
//! representation; a worldline/worm kernel is the production follow-up for
//! larger lattices.

pub mod mc;
pub mod model;
pub mod sampler;

pub use mc::BosonPimc;
pub use model::{BoseHubbardModel, MAX_KERNEL_DIMENSION};
pub use sampler::BosonPimcSampler;
