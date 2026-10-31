//! Lattice-boson QMC (F1).
//!
//! The model is the Bose–Hubbard Hamiltonian on a shared
//! [`crate::graph::CsrGraph`], with a per-site occupation cutoff, in either
//! the canonical or the grand-canonical ensemble.
//!
//! Two representations are provided:
//!
//! * [`BosonPimcSampler`] — the validated small-system reference. For small
//!   truncated spaces the exact kernel `exp(-tau H)` is dense and the sampler
//!   performs exact conditional (heat-bath) updates on the periodic path
//!   `Tr K^M`. Its cost is set by the dense Hilbert-space dimension, so it is
//!   only a reference implementation.
//! * [`worm::BoseWormSampler`] — the production continuous-time worldline
//!   worm in the grand-canonical ensemble. It stores continuous imaginary-time
//!   hopping events on the CSR graph and is updated by a head/tail worm whose
//!   local detailed balance follows Alet–Wessel–Troyer (2005) Eq. (14) and
//!   Eq. (25). Its cost per update is `O(kinks per site)` and does not depend
//!   on any truncated Hilbert-space dimension.

pub mod mc;
pub mod model;
pub mod sampler;
pub mod worm;

pub use mc::{BosonGrandPimc, BosonPimc, BosonWorm};
pub use model::{BoseEnsemble, BoseHubbardModel, MAX_KERNEL_DIMENSION};
pub use sampler::BosonPimcSampler;
pub use worm::{BoseWormModel, BoseWormSampler, BoseWormStats, MAX_WORM_OCCUPATION};
