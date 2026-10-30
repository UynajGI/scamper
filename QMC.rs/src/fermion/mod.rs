//! Determinantal / auxiliary-field family foundations.
//!
//! The first shared capability is dense linear algebra for determinant QMC:
//! LU factorization, determinant sign/magnitude, inverse, and the
//! Sherman-Morrison rank-one update. CT-INT already uses it; the lattice
//! DQMC/CT-INT/CT-AUX and AFQMC families build on the same module.

pub mod afqmc;
pub mod ctaux;
pub mod ctint;
pub mod dqmc;
pub mod hubbard;
pub mod mc;
pub mod stabilization;

pub use afqmc::AfqmcSampler;
pub use ctaux::{LatticeAuxSampler, LatticeAuxSweepReport, LatticeAuxVertex};
pub use ctint::{CtintLatticeSampler, CtintLatticeSweepReport, CtintLatticeVertex};
pub use dqmc::{DqmcSampler, DqmcSweepReport};
pub use hubbard::{DqmcObservables, HubbardModel};
pub use mc::{AfqmcHubbard, CtauxHubbard, CtintHubbard, DqmcHubbard};
pub use stabilization::StabilizedProduct;
