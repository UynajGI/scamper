//! Carlo.rs adapter for the TFIM worm solver.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::lattice::error::LatticeQmcError;
use crate::lattice::mc::{graph_from_params, required, to_carlo_error};
use crate::lattice::pimc::PimcTfimModel;

use super::sampler::WormTfimSampler;

/// Runnable worm sampler for the Trotterized TFIM.
pub struct WormTfim {
    sampler: WormTfimSampler,
}

impl WormTfim {
    /// Construct from a validated model and a fixed tail vertex.
    pub fn new(
        model: PimcTfimModel,
        tail_slice: usize,
        tail_site: usize,
    ) -> Result<Self, LatticeQmcError> {
        Ok(Self {
            sampler: WormTfimSampler::new(model, tail_slice, tail_site)?,
        })
    }

    /// Current sampler state.
    pub fn sampler(&self) -> &WormTfimSampler {
        &self.sampler
    }
}

impl MonteCarlo for WormTfim {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.measure("WormTfimAverageGreen", self.sampler.average_green());
        ctx.measure("WormTfimClosedFraction", self.sampler.closed_fraction());
        ctx.measure("WormTfimBondDensity", self.sampler.bond_density());
        ctx.measure("WormTfimAcceptance", self.sampler.acceptance());
    }

    fn name(&self) -> &'static str {
        "WormTfim"
    }
}

impl FromParams for WormTfim {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let beta = required::<f64>(params, "beta")?;
        let coupling = params.get::<f64>("J").unwrap_or(1.0);
        let field = params.get::<f64>("h").unwrap_or(1.0);
        let slices = params.get::<usize>("slices").unwrap_or(32);
        let graph = graph_from_params(params).map_err(to_carlo_error)?;
        let model =
            PimcTfimModel::new(graph, coupling, field, beta, slices).map_err(to_carlo_error)?;
        let tail_slice = params.get::<usize>("worm_tail_slice").unwrap_or(0);
        let tail_site = params.get::<usize>("worm_tail_site").unwrap_or(0);
        Self::new(model, tail_slice, tail_site).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        let beta = required::<f64>(params, "beta")?;
        let coupling = params.get::<f64>("J").unwrap_or(1.0);
        let field = params.get::<f64>("h").unwrap_or(1.0);
        let slices = params.get::<usize>("slices").unwrap_or(32);
        PimcTfimModel::validate_parameters(coupling, field, beta, slices).map_err(to_carlo_error)
    }
}
