//! Carlo.rs adapter for the Bose–Hubbard solvers: the exact-kernel path
//! sampler and the continuous-time worldline worm.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::adapters::carlo::required;
use crate::lattice::error::LatticeQmcError;
use crate::lattice::mc::{graph_from_params, to_carlo_error};

use super::model::BoseHubbardModel;
use super::sampler::BosonPimcSampler;
use super::worm::{BoseWormModel, BoseWormSampler};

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

/// Runnable continuous-time worldline worm for the grand-canonical
/// Bose–Hubbard model.
///
/// Unlike [`BosonGrandPimc`], the cost per update is set by the number of
/// continuous-time hopping events per site, not by the dense Hilbert-space
/// dimension, so this is the production boson solver.
pub struct BosonWorm {
    sampler: BoseWormSampler,
}

impl BosonWorm {
    /// Construct from a validated continuous-time model.
    pub fn new(
        model: BoseWormModel,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<Self, LatticeQmcError> {
        Ok(Self {
            sampler: BoseWormSampler::new(model, rng)?,
        })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &BoseWormSampler {
        &self.sampler
    }
}

impl MonteCarlo for BosonWorm {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
        // Observables are only unbiased for a closed worm; finish the worm
        // here so every measurement samples the diagonal (physical) sector.
        if !self.sampler.is_closed() {
            self.sampler.close_worm(&mut ctx.rng);
        }
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let sampler = &self.sampler;
        let sites = sampler.model().site_count();
        let stats = sampler.stats();
        let density = sampler.total_density();
        ctx.measure("BosonWormEnergy", sampler.energy());
        ctx.measure("BosonWormDensity", density);
        ctx.measure("BosonWormParticles", density * sites as f64);
        ctx.measure("BosonWormDoubleOccupancy", sampler.mean_double_occupancy());
        ctx.measure("BosonWormAverageSign", sampler.average_sign());
        ctx.measure("BosonWormKinks", sampler.kink_count() as f64);
        ctx.measure("BosonWormWormAcceptance", stats.worm_acceptance());
        ctx.measure("BosonWormRelocateAcceptance", stats.relocate_acceptance());

        ctx.measure("BosonWormInsertAcceptance", stats.insert_acceptance());
        ctx.measure("BosonWormRemoveAcceptance", stats.remove_acceptance());
        ctx.measure("BosonWormMoveTimeAcceptance", stats.move_time_acceptance());

        ctx.measure("BosonWormBaseAcceptance", stats.base_acceptance());
        ctx.measure("BosonWormCloseFraction", stats.close_fraction());
        ctx.measure(
            "BosonWormMaxOccupation",
            sampler.model().max_occupation() as f64,
        );
        // Winding numbers and the helicity density of the closed configuration.
        // A periodic direction of length two carries no integer winding and a
        // missing axis has none either, so those columns are NaN; a graph
        // without any periodic direction has identically zero winding.
        ctx.measure(
            "BosonWormWindingX",
            sampler.winding(0).map_or(f64::NAN, f64::from),
        );
        ctx.measure(
            "BosonWormWindingY",
            sampler.winding(1).map_or(f64::NAN, f64::from),
        );
        ctx.measure(
            "BosonWormWindingSquared",
            sampler.winding_squared().unwrap_or(f64::NAN),
        );
        ctx.measure(
            "BosonWormSuperfluidDensity",
            sampler.superfluid_density().unwrap_or(f64::NAN),
        );
        ctx.measure(
            "BosonWormCirculationAcceptance",
            stats.circulation_acceptance(),
        );
    }

    fn name(&self) -> &'static str {
        "BosonWorm"
    }
}

impl FromParams for BosonWorm {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let model = worm_model_from_params(params)?;
        Self::new(model, rng).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        worm_model_from_params(params).map(|_| ())
    }
}

fn worm_model_from_params(params: &Params) -> Result<BoseWormModel, CarloError> {
    let graph = graph_from_params(params).map_err(to_carlo_error)?;
    let beta = required::<f64>(params, "beta")?;
    let hopping = required::<f64>(params, "t")?;
    let interaction = required::<f64>(params, "U")?;
    let chemical_potential = params.get::<f64>("mu").unwrap_or(0.0);
    let max_occupation = params.get::<usize>("max_occupation").unwrap_or(2);
    BoseWormModel::new(
        graph,
        hopping,
        interaction,
        chemical_potential,
        max_occupation,
        beta,
    )
    .map_err(to_carlo_error)
}
