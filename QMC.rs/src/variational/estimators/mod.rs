//! Estimators over sampled configurations.

pub use correlated::{correlated_energy, CorrelatedEnergy};
pub use local_energy::{local_energy, LocalEnergy};

mod correlated;
mod local_energy;
