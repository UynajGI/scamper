//! Carlo.rs adapter for the continuous-time TFIM worldline sampler.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::lattice::error::LatticeQmcError;
use crate::lattice::mc::{graph_from_params, required, to_carlo_error};

use super::sampler::CtTfimSampler;

/// Runnable continuous-time TFIM worldline solver.
pub struct CtTfim {
    sampler: CtTfimSampler,
}

impl CtTfim {
    /// Construct from a graph and validated parameters.
    pub fn new(
        graph: crate::graph::CsrGraph,
        coupling: f64,
        field: f64,
        beta: f64,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<Self, LatticeQmcError> {
        Ok(Self {
            sampler: CtTfimSampler::new(graph, coupling, field, beta, rng)?,
        })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &CtTfimSampler {
        &self.sampler
    }
}

impl MonteCarlo for CtTfim {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.measure("CtTfimEnergy", self.sampler.energy());
        ctx.measure("CtTfimNearestNeighborZ", self.sampler.nearest_neighbor_z());
        ctx.measure("CtTfimOrder", self.sampler.order() as f64);
        ctx.measure("CtTfimAcceptance", self.sampler.acceptance());
        ctx.measure(
            "CtTfimAbsMagnetizationZ",
            self.sampler.abs_magnetization_z(),
        );
    }

    fn name(&self) -> &'static str {
        "CtTfim"
    }
}

impl FromParams for CtTfim {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let graph = graph_from_params(params).map_err(to_carlo_error)?;
        let beta = required::<f64>(params, "beta")?;
        let coupling = required::<f64>(params, "J")?;
        let field = required::<f64>(params, "h")?;
        Self::new(graph, coupling, field, beta, rng).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        let graph = graph_from_params(params).map_err(to_carlo_error)?;
        let beta = required::<f64>(params, "beta")?;
        let coupling = required::<f64>(params, "J")?;
        let field = required::<f64>(params, "h")?;
        CtTfimSampler::new(
            graph,
            coupling,
            field,
            beta,
            &mut Xoshiro256PlusPlus::seed_from_u64(1),
        )
        .map(|_| ())
        .map_err(to_carlo_error)
    }
}
