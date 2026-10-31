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
        if model.particles().is_none() {
            return Err(LatticeQmcError::parameter(
                "ensemble",
                "BosonPimc requires a canonical model; use BosonGrandPimc",
            ));
        }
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
        let particles = self
            .sampler
            .model()
            .particles()
            .expect("canonical BosonPimc");
        ctx.measure("BosonDensity", particles as f64 / sites as f64);
        ctx.measure("BosonDoubleOccupancy", double);
        ctx.measure("BosonAcceptance", self.sampler.acceptance());
        ctx.measure("BosonParticles", particles as f64);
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

/// Runnable grand-canonical Bose–Hubbard path-integral solver.
pub struct BosonGrandPimc {
    sampler: BosonPimcSampler,
}

impl BosonGrandPimc {
    /// Construct from a validated grand-canonical model.
    pub fn new(
        model: BoseHubbardModel,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<Self, LatticeQmcError> {
        if model.particles().is_some() {
            return Err(LatticeQmcError::parameter(
                "ensemble",
                "BosonGrandPimc requires a grand-canonical model; use BosonPimc",
            ));
        }
        Ok(Self {
            sampler: BosonPimcSampler::new(model, rng)?,
        })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &BosonPimcSampler {
        &self.sampler
    }
}

impl MonteCarlo for BosonGrandPimc {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let sites = self.sampler.model().graph().site_count();
        let density = (0..sites)
            .map(|site| self.sampler.density(site))
            .sum::<f64>()
            / sites as f64;
        let double = (0..sites)
            .map(|site| self.sampler.double_occupancy(site))
            .sum::<f64>()
            / sites as f64;
        ctx.measure("BosonGrandEnergy", self.sampler.energy());
        ctx.measure("BosonGrandDensity", density);
        ctx.measure("BosonGrandParticles", density * sites as f64);
        ctx.measure("BosonGrandDoubleOccupancy", double);
        ctx.measure("BosonGrandAcceptance", self.sampler.acceptance());
        ctx.measure("BosonGrandSlices", self.sampler.model().slices() as f64);
        ctx.measure("BosonGrandDeltaTau", self.sampler.model().delta_tau());
    }

    fn name(&self) -> &'static str {
        "BosonGrandPimc"
    }
}

impl FromParams for BosonGrandPimc {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let model = grand_model_from_params(params)?;
        Self::new(model, rng).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        grand_model_from_params(params).map(|_| ())
    }
}

fn grand_model_from_params(params: &Params) -> Result<BoseHubbardModel, CarloError> {
    let graph = graph_from_params(params).map_err(to_carlo_error)?;
    let beta = required::<f64>(params, "beta")?;
    let hopping = required::<f64>(params, "t")?;
    let interaction = required::<f64>(params, "U")?;
    let chemical_potential = params.get::<f64>("mu").unwrap_or(0.0);
    let nearest_neighbor = params.get::<f64>("V").unwrap_or(0.0);
    let max_occupation = params.get::<usize>("max_occupation").unwrap_or(2);
    let slices = params.get::<usize>("slices").unwrap_or(32);
    BoseHubbardModel::with_nearest_neighbor_grand_canonical(
        graph,
        hopping,
        interaction,
        chemical_potential,
        nearest_neighbor,
        max_occupation,
        beta,
        slices,
    )
    .map_err(to_carlo_error)
}

fn model_from_params(params: &Params) -> Result<BoseHubbardModel, CarloError> {
    let graph = graph_from_params(params).map_err(to_carlo_error)?;
    let sites = graph.site_count();
    let beta = required::<f64>(params, "beta")?;
    let hopping = required::<f64>(params, "t")?;
    let interaction = required::<f64>(params, "U")?;
    let chemical_potential = params.get::<f64>("mu").unwrap_or(0.0);
    let nearest_neighbor = params.get::<f64>("V").unwrap_or(0.0);
    let max_occupation = params.get::<usize>("max_occupation").unwrap_or(2);
    let particles = params.get::<usize>("particles").unwrap_or(sites);
    let slices = params.get::<usize>("slices").unwrap_or(32);
    BoseHubbardModel::with_nearest_neighbor(
        graph,
        hopping,
        interaction,
        chemical_potential,
        nearest_neighbor,
        max_occupation,
        particles,
        beta,
        slices,
    )
    .map_err(to_carlo_error)
}
