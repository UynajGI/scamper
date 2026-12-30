//! Continuous-time lattice QMC on arbitrary adjacency graphs.
//!
//! The runtime pipeline is:
//!
//! `CsrGraph -> LocalHilbertSpace -> sparse OperatorTerm catalog ->`
//! `continuous-time configuration -> diagonal updates + directed loops`.
//!
//! The production implementation supports arbitrary quantum spin `S`,
//! Heisenberg/XY/XXZ/XYZ exchange, transverse and longitudinal fields, and
//! single-ion anisotropy. Fermionic local spaces are reserved at the trait
//! boundary but require a future sign/determinant backend.

pub mod boson;
pub mod configuration;
pub mod directed_loop;
pub mod error;
pub mod gutzwiller;
pub mod local_space;
mod matsubara;
pub mod mc;
pub mod model;
pub mod nqs;
pub mod observables;
pub mod pimc;
pub mod scaling;
pub mod scattering;
pub mod sse;
pub mod sse_bond_matrix;
pub mod sse_heisenberg;
pub mod tfim_ct;
pub mod updates;
pub mod vertex;
pub mod worm;

pub use boson::{BoseEnsemble, BoseHubbardModel, BosonGrandPimc, BosonPimc, BosonPimcSampler};
pub use configuration::{LatticeConfiguration, WorldlineIndex};
pub use directed_loop::{SuNLoop, SuNLoopSampler};
pub use error::LatticeQmcError;
pub use gutzwiller::{GutzwillerHubbard, GutzwillerHubbardModel, GutzwillerHubbardSampler};
pub use local_space::{
    BasisState, LocalHilbertSpace, LocalSpaceError, ParticleStatistics, SpinSpace,
};
pub use matsubara::matsubara_z_with_backend;
pub use mc::LatticeQmc;
pub use model::{
    CustomSpinModel, CustomSpinModelBuilder, EdgeCoupling, GaugePolicy, OperatorTerm,
    PositiveOperatorModel, SiteCoupling, SpinLatticeModel, SpinModelBuilder, TermLocation,
};
pub use nqs::{RbmTfim, RbmTfimModel, RbmTfimSampler, TvmcTfim, TvmcTfimSampler};
pub use observables::{
    measure_observables, site_time_averaged_magnetizations, BuiltinObservable, LatticeMeasureView,
    LatticeObservable, LatticeObservablePlan, LatticeObservables,
};
pub use pimc::{PimcObservables, PimcTfim, PimcTfimModel};
pub use scaling::{
    data_collapse, linear_fit, nu_from_straightness, tfim_critical_gap, tfim_momentum_gap,
    zero_temperature_extrapolation, BinderCumulant, Collapse, CollapsedPoint, Crossing,
    CrossingSeries, CumulantCurve, ExtrapolationOrder, LinearFit, PowerLawFit, ScalingError,
    ZeroTemperatureExtrapolation,
};
pub use scattering::{ScatteringChoice, ScatteringDiagnostics, ScatteringPolicy, ScatteringTable};
pub use sse::{SseTfim, SseTfimModel, SseTfimSampler};
pub use sse_heisenberg::{
    FrozenPostMeasurementHeisenberg, PostMeasurementHeisenberg, RotatedMeasurement, SseHeisenberg,
    SseHeisenbergModel, SseHeisenbergSampler,
};
pub use tfim_ct::{CtTfim, CtTfimSampler};
pub use updates::{ContinuousLatticeEngine, LatticeUpdateStats};
pub use vertex::{Event, Vertex, VertexKind};
pub use worm::{WormHeisenberg, WormTfim, WormTfimSampler};
