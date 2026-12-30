//! Carlo.rs adapter for the TFIM stochastic-series-expansion solver.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::adapters::carlo::required;
use crate::lattice::error::LatticeQmcError;
use crate::lattice::mc::{graph_from_params, to_carlo_error};

use super::model::SseTfimModel;
use super::sampler::SseTfimSampler;

/// Runnable TFIM SSE solver.
pub struct SseTfim {
    sampler: SseTfimSampler,
}

impl SseTfim {
    /// Construct from a validated model.
    pub fn new(model: SseTfimModel, rng: &mut Xoshiro256PlusPlus) -> Result<Self, LatticeQmcError> {
        Ok(Self {
            sampler: SseTfimSampler::new(model, rng)?,
        })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &SseTfimSampler {
        &self.sampler
    }
}

impl MonteCarlo for SseTfim {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.measure("SseEnergy", self.sampler.energy());
        ctx.measure("SseOrder", self.sampler.order() as f64);
        ctx.measure("SseAcceptance", self.sampler.acceptance());
        ctx.measure("SseClusterAcceptance", self.sampler.cluster_acceptance());
        let (neighbors, magnetization) = self
            .sampler
            .spin_observables_with_context(ctx.compute_context());
        ctx.measure("SseNearestNeighborZ", neighbors);
        ctx.measure("SseAbsMagnetizationZ", magnetization);
    }

    fn name(&self) -> &'static str {
        "SseTfim"
    }
}

impl FromParams for SseTfim {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let model = model_from_params(params)?;
        Self::new(model, rng).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        model_from_params(params).map(|_| ())
    }
}

fn model_from_params(params: &Params) -> Result<SseTfimModel, CarloError> {
    let graph = graph_from_params(params).map_err(to_carlo_error)?;
    let beta = required::<f64>(params, "beta")?;
    let coupling = required::<f64>(params, "J")?;
    let field = required::<f64>(params, "h")?;
    let slices = if params.contains("slices") {
        required::<usize>(params, "slices")?
    } else {
        64
    };
    SseTfimModel::new(graph, coupling, field, beta, slices).map_err(to_carlo_error)
}
