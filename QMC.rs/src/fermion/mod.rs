//! Determinantal / auxiliary-field family foundations.
//!
//! The first shared capability is dense linear algebra for determinant QMC:
//! LU factorization, determinant sign/magnitude, inverse, and the
//! Sherman-Morrison rank-one update. CT-INT already uses it; the lattice
//! DQMC/CT-INT/CT-AUX and AFQMC families build on the same module.
//!
//! [`fft`] is a separate, *determinant-free* research prototype: a momentum-space
//! single-particle transfer kernel with FFT-accelerated convolutions, an FFBS
//! worldline block sampler, the exact Hirsch Gibbs conditional, and a
//! permutation-cycle sector weight. What it validates (and what it does not) is
//! documented in that module.

pub mod afqmc;
pub mod auxiliary;
pub mod ctaux;
pub mod ctint;
pub mod dqmc;
pub mod dqmc_canonical;
pub mod fft;
pub mod hubbard;
pub mod mc;
pub mod projector;
pub mod stabilization;

pub use afqmc::AfqmcSampler;
pub use ctaux::{
    LatticeAuxObservables, LatticeAuxSampler, LatticeAuxSweepReport, LatticeAuxVertex,
};
pub use ctint::{
    CtintLatticeObservables, CtintLatticeSampler, CtintLatticeSweepReport, CtintLatticeVertex,
};
#[cfg(feature = "mpi")]
pub use dqmc::stabilized_configuration_batch_with_mpi_checkpoint;
pub use dqmc::{
    stabilized_configuration, stabilized_configuration_batch,
    stabilized_configuration_batch_with_backend, stabilized_configuration_batch_with_pool,
    stabilized_configuration_batch_with_pool_checkpoint,
    stabilized_configuration_batch_with_pool_stats, DqmcBatchExecutor, DqmcCheckpoint,
    DqmcCheckpointError, DqmcPoolReport, DqmcSampler, DqmcSweepReport, DqmcWorkspaceStats,
    StabilizedDqmcConfiguration, StabilizedSpin, ThermalDqmcError, ThermalDqmcObservables,
    ThermalDqmcSampler, ThermalDqmcSweepReport,
};
pub use fft::{
    canonical_sector_weight, FftError, FourierKernel, MessageScratch, MomentumGrid, SectorWeight,
    WorldlineSampler, C64,
};
pub use hubbard::{DqmcObservables, ExtendedHubbardModel, HubbardModel};
pub use mc::{AfqmcHubbard, CtauxHubbard, CtintHubbard, DqmcHubbard};
pub use projector::{
    ProjectorConfig, ProjectorError, ProjectorEstimate, ProjectorMeasurement, ProjectorQmc,
    SweepStats,
};
pub use stabilization::{ManyElectronPropagator, StabilizedProduct};
