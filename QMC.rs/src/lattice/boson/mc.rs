//! Carlo.rs adapter for the exact-kernel Bose–Hubbard path sampler.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::lattice::error::LatticeQmcError;
use crate::lattice::mc::{graph_from_params, required, to_carlo_error};

use super::model::BoseHubbardModel;
use super::sampler::BosonPimcSampler;

/// Runnable canonical Bose–Hubbard path-integral solver.
pub struct BosonPimc {
    sampler: BosonPimcSampler,
}

impl BosonPimc {
    /// Construct from a validated model.
    pub fn new(
        model: BoseHubbardModel,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<Self, LatticeQmcError> {
        Ok(Self {
            sampler: BosonPimcSampler::new(model, rng)?,
        })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &BosonPimcSampler {
        &self.sampler
    }
}

impl MonteCarlo for BosonPimc {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let sites = self.sampler.model().graph().site_count();
        let double = (0..sites)
            .map(|site| self.sampler.double_occupancy(site))
            .sum::<f64>()
            / sites as f64;
        ctx.measure("BosonEnergy", self.sampler.energy());
        ctx.measure(
            "BosonDensity",
            self.sampler.model().particles() as f64 / sites as f64,
        );
        ctx.measure("BosonDoubleOccupancy", double);
        ctx.measure("BosonAcceptance", self.sampler.acceptance());
        ctx.measure("BosonParticles", self.sampler.model().particles() as f64);
        ctx.measure("BosonSlices", self.sampler.model().slices() as f64);
        ctx.measure("BosonDeltaTau", self.sampler.model().delta_tau());
    }

    fn name(&self) -> &'static str {
        "BosonPimc"
    }
}

impl FromParams for BosonPimc {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let model = model_from_params(params)?;
        Self::new(model, rng).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        model_from_params(params).map(|_| ())
    }
}

fn model_from_params(params: &Params) -> Result<BoseHubbardModel, CarloError> {
    let graph = graph_from_params(params).map_err(to_carlo_error)?;
    let sites = graph.site_count();
    let beta = required::<f64>(params, "beta")?;
    let hopping = required::<f64>(params, "t")?;
    let interaction = required::<f64>(params, "U")?;
    let chemical_potential = params.get::<f64>("mu").unwrap_or(0.0);
    let max_occupation = params.get::<usize>("max_occupation").unwrap_or(2);
    let particles = params.get::<usize>("particles").unwrap_or(sites);
    let slices = params.get::<usize>("slices").unwrap_or(32);
    BoseHubbardModel::new(
        graph,
        hopping,
        interaction,
        chemical_potential,
        max_occupation,
        particles,
        beta,
        slices,
    )
    .map_err(to_carlo_error)
}
