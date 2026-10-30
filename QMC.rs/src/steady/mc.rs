//! Carlo.rs adapter for the two-level quantum-jump solver.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

use super::{QuantumJumpSampler, SteadyError, TwoLevelModel};

/// Runnable steady-state two-level solver.
pub struct SteadyTwoLevel {
    sampler: QuantumJumpSampler,
}

impl SteadyTwoLevel {
    /// Construct from a validated model.
    pub fn new(model: TwoLevelModel) -> Result<Self, SteadyError> {
        Ok(Self {
            sampler: QuantumJumpSampler::new(model)?,
        })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &QuantumJumpSampler {
        &self.sampler
    }
}

impl MonteCarlo for SteadyTwoLevel {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.step(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.measure("SteadySigmaZ", self.sampler.sigma_z());
        ctx.measure("SteadySigmaX", self.sampler.sigma_x());
        ctx.measure("SteadyJumpRate", self.sampler.jump_rate());
        ctx.measure("SteadyNorm", self.sampler.norm());
    }

    fn name(&self) -> &'static str {
        "SteadyTwoLevel"
    }
}

impl FromParams for SteadyTwoLevel {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let model = TwoLevelModel::new(
            params.get::<f64>("drive").unwrap_or(1.0),
            params.get::<f64>("detuning").unwrap_or(0.0),
            params.get::<f64>("decay").unwrap_or(0.1),
            params.get::<f64>("dephasing").unwrap_or(0.0),
            params.get::<f64>("time_step").unwrap_or(0.01),
        )
        .map_err(to_carlo_error)?;
        Self::new(model).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        TwoLevelModel::new(
            params.get::<f64>("drive").unwrap_or(1.0),
            params.get::<f64>("detuning").unwrap_or(0.0),
            params.get::<f64>("decay").unwrap_or(0.1),
            params.get::<f64>("dephasing").unwrap_or(0.0),
            params.get::<f64>("time_step").unwrap_or(0.01),
        )
        .map(|_| ())
        .map_err(to_carlo_error)
    }
}

fn to_carlo_error(error: SteadyError) -> CarloError {
    match error {
        SteadyError::InvalidParameter { field, reason } => CarloError::InvalidConfig {
            field: field.into(),
            reason,
        },
    }
}
