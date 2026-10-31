//! Carlo.rs adapter for the Heisenberg stochastic-series-expansion solver.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::lattice::error::LatticeQmcError;
use crate::lattice::mc::{graph_from_params, required, to_carlo_error};

use super::model::SseHeisenbergModel;
use super::sampler::SseHeisenbergSampler;

/// Runnable Heisenberg SSE solver.
pub struct SseHeisenberg {
    sampler: SseHeisenbergSampler,
    structure_factor_q: f64,
}

impl SseHeisenberg {
    /// Construct from a validated model.
    pub fn new(
        model: SseHeisenbergModel,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<Self, LatticeQmcError> {
        Ok(Self {
            sampler: SseHeisenbergSampler::new(model, rng)?,
            structure_factor_q: std::f64::consts::PI,
        })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &SseHeisenbergSampler {
        &self.sampler
    }
}

impl MonteCarlo for SseHeisenberg {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.measure("SseHeisenbergEnergy", self.sampler.energy());
        ctx.measure("SseHeisenbergOrder", self.sampler.order() as f64);
        ctx.measure("SseHeisenbergAcceptance", self.sampler.acceptance());
        ctx.measure(
            "SseHeisenbergLoopAcceptance",
            self.sampler.loop_acceptance(),
        );
        ctx.measure(
            "SseHeisenbergNearestNeighborZ",
            self.sampler.nearest_neighbor_z(),
        );
        ctx.measure(
            "SseHeisenbergAbsMagnetizationZ",
            self.sampler.abs_magnetization_z(),
        );
        ctx.measure(
            "SseHeisenbergStructureFactorZ",
            self.sampler
                .static_structure_factor_z(self.structure_factor_q),
        );
        let order = self.sampler.order() as f64;
        ctx.measure("SseHeisenbergOrderSquared", order * order);
        let model = self.sampler.model();
        ctx.measure(
            "SseHeisenbergSusceptibilityZ",
            model.beta() * self.sampler.magnetization_squared_z() / model.sites() as f64,
        );
    }

    fn name(&self) -> &'static str {
        "SseHeisenberg"
    }
}

impl FromParams for SseHeisenberg {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let model = model_from_params(params)?;
        let mut solver = Self::new(model, rng).map_err(to_carlo_error)?;
        if let Some(q) = params.get::<f64>("structure_factor_q") {
            if !q.is_finite() {
                return Err(CarloError::InvalidConfig {
                    field: "structure_factor_q".into(),
                    reason: "must be finite".into(),
                });
            }
            solver.structure_factor_q = q;
        }
        Ok(solver)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        model_from_params(params).map(|_| ())
    }
}

fn model_from_params(params: &Params) -> Result<SseHeisenbergModel, CarloError> {
    let graph = graph_from_params(params).map_err(to_carlo_error)?;
    let beta = required::<f64>(params, "beta")?;
    let coupling = required::<f64>(params, "J")?;
    let slices = params.get::<usize>("slices").unwrap_or(64);
    SseHeisenbergModel::new(graph, coupling, beta, slices).map_err(to_carlo_error)
}
