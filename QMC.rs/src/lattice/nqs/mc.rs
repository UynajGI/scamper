//! Carlo.rs adapter for the RBM neural-quantum-state solver.
//!
//! Training happens once at construction; the Monte Carlo sweeps then sample
//! `|psi|^2` and report the local energy and diagonal observables.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::lattice::error::LatticeQmcError;
use crate::lattice::mc::{graph_from_params, required, to_carlo_error};

use super::model::RbmTfimModel;
use super::sampler::RbmTfimSampler;

/// Runnable RBM TFIM solver.
pub struct RbmTfim {
    sampler: RbmTfimSampler,
}

impl RbmTfim {
    /// Train the RBM and return a sampler ready for measurements.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: RbmTfimModel,
        rng: &mut Xoshiro256PlusPlus,
        training_steps: usize,
        training_samples: usize,
        learning_rate: f64,
        moves_per_sweep: usize,
    ) -> Result<Self, LatticeQmcError> {
        let mut sampler = RbmTfimSampler::new(model, moves_per_sweep, rng)?;
        for _ in 0..training_steps {
            sampler.train_step(rng, training_samples, learning_rate, 1e-3)?;
        }
        Ok(Self { sampler })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &RbmTfimSampler {
        &self.sampler
    }
}

impl MonteCarlo for RbmTfim {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.measure("RbmEnergy", self.sampler.local_energy());
        ctx.measure("RbmAcceptance", self.sampler.acceptance());
        ctx.measure("RbmNearestNeighborZ", self.sampler.nearest_neighbor_z());
        ctx.measure("RbmAbsMagnetizationZ", self.sampler.abs_magnetization_z());
    }

    fn name(&self) -> &'static str {
        "RbmTfim"
    }
}

impl FromParams for RbmTfim {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let model = model_from_params(params)?;
        let sites = model.sites();
        let steps = params.get::<usize>("training_steps").unwrap_or(200);
        let samples = params.get::<usize>("training_samples").unwrap_or(400);
        let learning_rate = params.get::<f64>("learning_rate").unwrap_or(0.05);
        let moves = params.get::<usize>("moves_per_sweep").unwrap_or(sites);
        Self::new(model, rng, steps, samples, learning_rate, moves).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        model_from_params(params).map(|_| ())
    }
}

fn model_from_params(params: &Params) -> Result<RbmTfimModel, CarloError> {
    let graph = graph_from_params(params).map_err(to_carlo_error)?;
    let coupling = required::<f64>(params, "J")?;
    let field = required::<f64>(params, "h")?;
    let hidden = params
        .get::<usize>("hidden")
        .unwrap_or(2 * graph.site_count());
    RbmTfimModel::new(graph, coupling, field, hidden).map_err(to_carlo_error)
}
