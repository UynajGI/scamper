//! Lattice-boson path-integral QMC (F1).
//!
//! The model is the Bose–Hubbard Hamiltonian on a shared
//! [`crate::graph::CsrGraph`], with a per-site occupation cutoff, in either
//! the canonical or the grand-canonical ensemble. For small truncated spaces
//! the exact kernel `exp(-tau H)` is dense; the sampler performs exact
//! conditional (heat-bath) updates on the periodic path `Tr K^M`. In the
//! grand-canonical ensemble a global worldline shift supplies the
//! particle-number-changing moves that the number-conserving kernel cannot.
//! This is the validated small-system reference representation; a scalable
//! worldline/worm kernel with winding estimators is the production follow-up.

pub mod mc;
pub mod model;
pub mod sampler;

pub use mc::{BosonGrandPimc, BosonPimc};
pub use model::{BoseEnsemble, BoseHubbardModel, MAX_KERNEL_DIMENSION};
pub use sampler::BosonPimcSampler;
