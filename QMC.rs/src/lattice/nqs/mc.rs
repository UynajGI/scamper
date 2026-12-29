//! Carlo.rs adapter for the RBM neural-quantum-state solver.
//!
//! Training happens once at construction; the Monte Carlo sweeps then sample
//! `|psi|^2` and report the local energy and diagonal observables.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::adapters::carlo::required;
use crate::lattice::error::LatticeQmcError;
use crate::lattice::mc::{graph_from_params, to_carlo_error};

use super::model::RbmTfimModel;
use super::sampler::RbmTfimSampler;
use super::tvmc::TvmcTfimSampler;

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

/// Runnable t-VMC quench solver.
pub struct TvmcTfim {
    sampler: TvmcTfimSampler,
    site_a: usize,
    site_b: usize,
    step_samples: usize,
    regularization: f64,
    measure_samples: usize,
}

impl TvmcTfim {
    /// Wrap a prepared complex-RBM sampler.
    pub fn new(
        sampler: TvmcTfimSampler,
        site_a: usize,
        site_b: usize,
        step_samples: usize,
        regularization: f64,
        measure_samples: usize,
    ) -> Result<Self, LatticeQmcError> {
        let sites = sampler.model().sites();
        if site_a >= sites || site_b >= sites {
            return Err(LatticeQmcError::parameter(
                "sites",
                "correlation sites are outside the lattice",
            ));
        }
        if step_samples == 0 || measure_samples == 0 {
            return Err(LatticeQmcError::parameter("samples", "must be at least 1"));
        }
        if !regularization.is_finite() || regularization < 0.0 {
            return Err(LatticeQmcError::parameter(
                "regularization",
                "must be finite and non-negative",
            ));
        }
        Ok(Self {
            sampler,
            site_a,
            site_b,
            step_samples,
            regularization,
            measure_samples,
        })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &TvmcTfimSampler {
        &self.sampler
    }
}

impl MonteCarlo for TvmcTfim {
    type Rng = Xoshiro256PlusPlus;

    /// One t-VMC time step.
    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler
            .step(&mut ctx.rng, self.step_samples, self.regularization)
            .expect("t-VMC step");
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let correlation = self.sampler.measure_correlation_z(
            self.site_a,
            self.site_b,
            self.measure_samples,
            &mut ctx.rng,
        );
        ctx.measure("TvmcCorrelation", correlation);
        ctx.measure("TvmcAcceptance", self.sampler.acceptance());
    }

    fn name(&self) -> &'static str {
        "TvmcTfim"
    }
}

impl FromParams for TvmcTfim {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let graph = graph_from_params(params).map_err(to_carlo_error)?;
        let coupling = required::<f64>(params, "J")?;
        let field = required::<f64>(params, "h")?;
        let initial_field = params.get::<f64>("h_initial").unwrap_or(field);
        let hidden = params
            .get::<usize>("hidden")
            .unwrap_or(2 * graph.site_count());
        let steps = params.get::<usize>("training_steps").unwrap_or(200);
        let samples = params.get::<usize>("training_samples").unwrap_or(400);
        let learning_rate = params.get::<f64>("learning_rate").unwrap_or(0.05);
        let time_step = params.get::<f64>("time_step").unwrap_or(0.01);
        let moves = params
            .get::<usize>("moves_per_sweep")
            .unwrap_or(graph.site_count());
        let step_samples = params.get::<usize>("step_samples").unwrap_or(400);
        let regularization = params.get::<f64>("regularization").unwrap_or(1e-3);
        let measure_samples = params.get::<usize>("measure_samples").unwrap_or(500);
        let site_a = params.get::<usize>("site_a").unwrap_or(0);
        let site_b = params.get::<usize>("site_b").unwrap_or(1);
        let initial_model = RbmTfimModel::new(graph.clone(), coupling, initial_field, hidden)
            .map_err(to_carlo_error)?;
        let evolved_model =
            RbmTfimModel::new(graph, coupling, field, hidden).map_err(to_carlo_error)?;
        let mut real = RbmTfimSampler::new(initial_model, moves, rng).map_err(to_carlo_error)?;
        for _ in 0..steps {
            real.train_step(rng, samples, learning_rate, 1e-3)
                .map_err(to_carlo_error)?;
        }
        let sampler = TvmcTfimSampler::from_real(evolved_model, &real, moves, time_step, rng)
            .map_err(to_carlo_error)?;
        Self::new(
            sampler,
            site_a,
            site_b,
            step_samples,
            regularization,
            measure_samples,
        )
        .map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        let graph = graph_from_params(params).map_err(to_carlo_error)?;
        let coupling = required::<f64>(params, "J")?;
        let field = required::<f64>(params, "h")?;
        let initial_field = params.get::<f64>("h_initial").unwrap_or(field);
        let hidden = params
            .get::<usize>("hidden")
            .unwrap_or(2 * graph.site_count());
        RbmTfimModel::new(graph.clone(), coupling, initial_field, hidden)
            .map_err(to_carlo_error)?;
        RbmTfimModel::new(graph, coupling, field, hidden).map_err(to_carlo_error)?;
        Ok(())
    }
}
