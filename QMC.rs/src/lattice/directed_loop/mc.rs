//! Carlo.rs adapter for the SU(N) loop sampler.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::adapters::carlo::required;
use crate::graph::CsrGraph;
use crate::lattice::error::LatticeQmcError;
use crate::lattice::mc::{graph_from_params, to_carlo_error};

use super::su_n::SuNLoopSampler;

/// Runnable SU(N) loop solver.
///
/// Wraps [`SuNLoopSampler`] in the [`MonteCarlo`] protocol. `colors = 2` runs
/// the strictly positive sublattice-rotated expansion (bipartite graphs only);
/// `colors >= 3` runs the sign-reweighted permutation expansion, where
/// `SuNLoopAverageSign` is a physical observable and not identically one.
pub struct SuNLoop {
    sampler: SuNLoopSampler,
}

impl SuNLoop {
    /// Construct from a graph, the number of colours `N`, `J` and `beta`.
    pub fn new(
        graph: CsrGraph,
        colors: usize,
        coupling: f64,
        beta: f64,
    ) -> Result<Self, LatticeQmcError> {
        Ok(Self {
            sampler: SuNLoopSampler::new(graph, colors, coupling, beta)?,
        })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &SuNLoopSampler {
        &self.sampler
    }
}

impl MonteCarlo for SuNLoop {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.measure("SuNLoopAverageSign", self.sampler.average_sign());
        ctx.measure("SuNLoopMeanOrder", self.sampler.mean_order());
        ctx.measure("SuNLoopEnergy", self.sampler.energy());
        ctx.measure("SuNLoopEnergyFromPairs", self.sampler.energy_from_pairs());
    }

    fn name(&self) -> &'static str {
        "SuNLoop"
    }
}

impl FromParams for SuNLoop {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let beta = required::<f64>(params, "beta")?;
        let coupling = params.get::<f64>("J").unwrap_or(1.0);
        let colors = params.get::<usize>("colors").unwrap_or(2);
        let graph = graph_from_params(params).map_err(to_carlo_error)?;
        Self::new(graph, colors, coupling, beta).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        let beta = required::<f64>(params, "beta")?;
        if !beta.is_finite() || beta <= 0.0 {
            return Err(CarloError::InvalidConfig {
                field: "beta".into(),
                reason: format!("must be finite and positive, got {beta}"),
            });
        }
        let coupling = params.get::<f64>("J").unwrap_or(1.0);
        if !coupling.is_finite() || coupling <= 0.0 {
            return Err(CarloError::InvalidConfig {
                field: "J".into(),
                reason: format!("must be finite and positive, got {coupling}"),
            });
        }
        let colors = params.get::<usize>("colors").unwrap_or(2);
        if colors < 2 {
            return Err(CarloError::InvalidConfig {
                field: "colors".into(),
                reason: format!("must be at least 2 (the model needs N >= 2), got {colors}"),
            });
        }
        if colors > u8::MAX as usize {
            return Err(CarloError::InvalidConfig {
                field: "colors".into(),
                reason: format!(
                    "must not exceed {} (colour labels are u8), got {colors}",
                    u8::MAX
                ),
            });
        }
        Ok(())
    }
}
