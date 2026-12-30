pub mod correlation;
pub mod disorder;
pub mod energy;
pub mod magnetization;
pub mod scaling;

mod common;

pub use common::{DefaultObservableSet, EmptyObservableSet, MomentSpec, Observable, ObservableSet};
pub use correlation::{compute_correlation_1d, compute_correlation_1d_with_context};
pub use energy::{EnergyPerSite, TotalEnergy};
pub use magnetization::Magnetization;
