//! Green's-function Monte Carlo through the validated DMC propagator.
//!
//! GFMC and diffusion Monte Carlo share the same imaginary-time
//! drift-diffusion + branching population. The DMC kernel in
//! [`super::dmc`] already carries the GFMC essentials: a stochastic walker
//! population, branching with population control, fixed-node rejection for
//! signed trial states, and a descendant-weighted forward-walking pure
//! estimator. This wrapper exposes that propagator under the GFMC name and
//! implements the Carlo.rs [`MonteCarlo`] contract so a GFMC run is a normal
//! scheduler task instead of a hand-driven loop.
//!
//! The two names are kept separate because the literature uses them for the
//! same branching projection with different estimator conventions; there is
//! no second stochastic kernel to maintain.

use super::dmc::{DmcKernel, DmcStats};
use crate::variational::error::VariationalError;
use crate::variational::wavefunction::{Positions, WaveFunctionParams};

/// Scheduler name of the GFMC kernel.
pub const GFMC_NAME: &str = "GreenFunctionMonteCarlo";

/// Green's-function Monte Carlo wrapper around the branching DMC kernel.
pub struct GfmcKernel<W: WaveFunctionParams<Config = Positions>> {
    inner: DmcKernel<W>,
}

impl<W: WaveFunctionParams<Config = Positions>> GfmcKernel<W> {
    /// Wrap an initialized DMC/GFMC population.
    pub const fn from_dmc(inner: DmcKernel<W>) -> Self {
        Self { inner }
    }

    /// Underlying propagator.
    pub const fn inner(&self) -> &DmcKernel<W> {
        &self.inner
    }

    /// Mutable underlying propagator.
    pub fn inner_mut(&mut self) -> &mut DmcKernel<W> {
        &mut self.inner
    }

    /// One imaginary-time projection step.
    pub fn step(&mut self, rng: &mut impl rand::Rng) -> Result<(), VariationalError> {
        self.inner.step(rng)
    }

    /// Accumulated branching and estimator statistics.
    pub const fn stats(&self) -> &DmcStats {
        self.inner.stats()
    }

    /// Mixed-estimator energy accumulated so far.
    pub fn mixed_energy(&self) -> f64 {
        self.inner.stats().mixed_energy()
    }

    /// Forward-walking pure-estimator energy accumulated so far.
    pub fn pure_energy(&self) -> f64 {
        self.inner.stats().pure_energy()
    }

    /// Current walker population.
    pub fn population(&self) -> usize {
        self.inner.population()
    }
}
