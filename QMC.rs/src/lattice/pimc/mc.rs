//! Carlo.rs adapter for the Trotterized TFIM path-integral solver.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::adapters::carlo::required;
use crate::lattice::error::LatticeQmcError;
use crate::lattice::mc::{graph_from_params, to_carlo_error};

use super::model::PimcTfimModel;
use super::observables::measure_observables;
use super::state::PimcState;
use super::updates::WolffUpdater;

/// Runnable path-integral QMC for the transverse-field Ising model.
pub struct PimcTfim {
    model: PimcTfimModel,
    state: PimcState,
    updater: WolffUpdater,
    clusters_per_sweep: usize,
    last_cluster_size: usize,
}

impl PimcTfim {
    /// Construct a runnable simulation.
    pub fn new(
        model: PimcTfimModel,
        clusters_per_sweep: usize,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<Self, LatticeQmcError> {
        if clusters_per_sweep == 0 {
            return Err(LatticeQmcError::parameter(
                "clusters_per_sweep",
                "must be at least 1",
            ));
        }
        let state = PimcState::random(&model, rng);
        let updater = WolffUpdater::new(&model);
        Ok(Self {
            model,
            state,
            updater,
            clusters_per_sweep,
            last_cluster_size: 0,
        })
    }

    /// Model parameters.
    pub fn model(&self) -> &PimcTfimModel {
        &self.model
    }

    /// Current space-time configuration.
    pub fn state(&self) -> &PimcState {
        &self.state
    }
}

impl MonteCarlo for PimcTfim {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        for _ in 0..self.clusters_per_sweep {
            let report = self
                .updater
                .update(&self.model, &mut self.state, &mut ctx.rng);
            self.last_cluster_size = report.cluster_size;
        }
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let observables = measure_observables(&self.model, &self.state, self.last_cluster_size);
        ctx.measure("PimcMagnetizationZ", observables.magnetization_z);
        ctx.measure("PimcAbsMagnetizationZ", observables.abs_magnetization_z);
        ctx.measure("PimcM2Z", observables.magnetization_z_squared);
        ctx.measure("PimcM4Z", observables.magnetization_z_fourth);
        ctx.measure(
            "PimcEqualTimeM2",
            observables.equal_time_magnetization_squared,
        );
        ctx.measure(
            "PimcEqualTimeM4",
            observables.equal_time_magnetization_fourth,
        );
        ctx.measure("PimcNearestNeighborZ", observables.nearest_neighbor_z);
        ctx.measure("PimcExchangeEnergy", observables.exchange_energy);
        ctx.measure("PimcClusterFraction", observables.cluster_fraction);
        ctx.measure("PimcSlices", self.model.slices() as f64);
        ctx.measure("PimcDeltaTau", self.model.delta_tau());
    }

    fn name(&self) -> &'static str {
        "PimcTfim"
    }
}

impl FromParams for PimcTfim {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let beta = required::<f64>(params, "beta")?;
        let coupling = params.get::<f64>("J").unwrap_or(1.0);
        let field = params.get::<f64>("h").unwrap_or(1.0);
        let slices = params.get::<usize>("slices").unwrap_or(32);
        let clusters = params.get::<usize>("clusters_per_sweep").unwrap_or(1);
        let graph = graph_from_params(params).map_err(to_carlo_error)?;
        let model =
            PimcTfimModel::new(graph, coupling, field, beta, slices).map_err(to_carlo_error)?;
        Self::new(model, clusters, rng).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        let beta = required::<f64>(params, "beta")?;
        let coupling = params.get::<f64>("J").unwrap_or(1.0);
        let field = params.get::<f64>("h").unwrap_or(1.0);
        let slices = params.get::<usize>("slices").unwrap_or(32);
        PimcTfimModel::validate_parameters(coupling, field, beta, slices).map_err(to_carlo_error)
    }
}
