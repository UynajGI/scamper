//! Fixed-length stochastic series expansion for real positive local operators.
//!
//! For an arbitrary finite spin or bosonic basis, compile one- or two-site
//! Hamiltonians through [`BondMatrixModel`]. [`SseBondMatrixSampler`] also
//! accepts existing [`crate::lattice::PositiveOperatorModel`] implementations.
//! Use [`SseBondMatrix`] to run under Carlo and register observables. Choose a
//! cutoff with headroom above the expansion order and monitor the maximum
//! order and worm aborts in [`SseDiagnostics`].

mod mc;
mod model;
mod observables;
mod sampler;
mod scattering;
mod wang_landau;

pub use wang_landau::{wang_landau, WangLandauSeries};

pub use mc::SseBondMatrix;
pub use model::{BondMatrix, BondMatrixModel};
pub use observables::{SseMeasureView, SseObservable};
pub use sampler::{
    SseBondMatrixSampler, SseConfiguration, SseDiagnostics, SseOperator, SseSettings,
};
