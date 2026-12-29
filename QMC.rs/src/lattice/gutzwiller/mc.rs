//! Carlo.rs adapter for the lattice Gutzwiller variational solver.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::adapters::carlo::required;
use crate::lattice::error::LatticeQmcError;
use crate::lattice::mc::{graph_from_params, to_carlo_error};

use super::model::GutzwillerHubbardModel;
use super::sampler::GutzwillerHubbardSampler;

/// Runnable Gutzwiller Hubbard variational solver.
pub struct GutzwillerHubbard {
    sampler: GutzwillerHubbardSampler,
}

impl GutzwillerHubbard {
    /// Construct from a validated model.
    pub fn new(
        model: GutzwillerHubbardModel,
        moves_per_sweep: usize,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<Self, LatticeQmcError> {
        Ok(Self {
            sampler: GutzwillerHubbardSampler::new(model, moves_per_sweep, rng)?,
        })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &GutzwillerHubbardSampler {
        &self.sampler
    }
}

impl MonteCarlo for GutzwillerHubbard {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.measure("GutzwillerEnergy", self.sampler.local_energy());
        ctx.measure("GutzwillerAcceptance", self.sampler.acceptance());
        ctx.measure("GutzwillerDoubleOccupancy", self.sampler.double_occupancy());
        ctx.measure("GutzwillerDensity", self.sampler.density());
    }

    fn name(&self) -> &'static str {
        "GutzwillerHubbard"
    }
}

impl FromParams for GutzwillerHubbard {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let model = model_from_params(params)?;
        let moves = params.get::<usize>("moves_per_sweep").unwrap_or(8);
        Self::new(model, moves, rng).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        model_from_params(params).map(|_| ())
    }
}

fn model_from_params(params: &Params) -> Result<GutzwillerHubbardModel, CarloError> {
    let graph = graph_from_params(params).map_err(to_carlo_error)?;
    let hopping = required::<f64>(params, "t")?;
    let interaction = required::<f64>(params, "U")?;
    let chemical_potential = params.get::<f64>("mu").unwrap_or(0.0);
    let gutzwiller = params.get::<f64>("g").unwrap_or(1.0);
    GutzwillerHubbardModel::new(graph, hopping, interaction, chemical_potential, gutzwiller)
        .map_err(to_carlo_error)
}
