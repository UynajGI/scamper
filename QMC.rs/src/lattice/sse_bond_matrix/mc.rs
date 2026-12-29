//! Carlo.rs adapter for the bond-matrix SSE sampler.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::adapters::carlo::{invalid, reject_unknown_keys, required};
use crate::lattice::mc::{spin_model_from_params, to_carlo_error};
use crate::lattice::{
    LatticeMeasureView, LatticeObservablePlan, LatticeQmcError, LatticeUpdateStats,
    PositiveOperatorModel, SpinLatticeModel,
};

use super::{SseBondMatrixSampler, SseMeasureView, SseObservable, SseSettings};

const DEFAULT_OBSERVABLES: [&str; 3] = ["SseEnergy", "SseEnergyPerSite", "SseOrder"];

/// Bond-matrix SSE in Carlo's run lifecycle.
///
/// [`FromParams`] uses the standard spin model catalog. Construct an adapter
/// directly and pass it to [`carlo_rs::Run::from_parts`] for custom models
/// and observables. Measurements use total energy in input Hamiltonian units,
/// energy per graph site, and dimensionless expansion order.
pub struct SseBondMatrix<M: PositiveOperatorModel + 'static = SpinLatticeModel> {
    sampler: SseBondMatrixSampler<M>,
    observables: Vec<Box<dyn SseObservable<M>>>,
    lattice_observables: LatticeObservablePlan<M>,
}

impl<M: PositiveOperatorModel + 'static> SseBondMatrix<M> {
    /// Construct a simulation from a validated local operator catalog.
    pub fn new(
        model: M,
        beta: f64,
        settings: SseSettings,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<Self, LatticeQmcError> {
        Ok(Self {
            sampler: SseBondMatrixSampler::new(model, beta, settings, rng)?,
            observables: Vec::new(),
            lattice_observables: LatticeObservablePlan::none(),
        })
    }

    #[cfg(feature = "hdf5")]
    fn check_observable_state(&self) -> Result<(), CarloError> {
        if !self.lattice_observables.is_empty() {
            return Err(invalid(
                "checkpoint",
                "projected lattice observables cannot resume",
            ));
        }
        for observable in &self.observables {
            if observable
                .checkpoint_schema()
                .unwrap_or_default()
                .trim()
                .is_empty()
            {
                return Err(invalid(
                    "checkpoint",
                    format!(
                        "SSE observable `{}` has no checkpoint schema",
                        observable.name()
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Current sampler state and diagnostics.
    pub fn sampler(&self) -> &SseBondMatrixSampler<M> {
        &self.sampler
    }

    /// Register a scalar operator-string observable in addition to energy and order.
    pub fn with_observable(
        mut self,
        observable: impl SseObservable<M> + 'static,
    ) -> Result<Self, LatticeQmcError> {
        let name = observable.name();
        if name.trim().is_empty() || name.starts_with("_ll_") {
            return Err(LatticeQmcError::InvalidObservablePlan(format!(
                "invalid SSE observable name `{name}`"
            )));
        }
        if DEFAULT_OBSERVABLES.contains(&name)
            || self
                .observables
                .iter()
                .any(|observable| observable.name() == name)
            || self
                .lattice_observables
                .names()
                .any(|existing| existing == name)
        {
            return Err(duplicate_observable(name));
        }
        self.observables.push(Box::new(observable));
        Ok(self)
    }

    /// Reuse lattice observables on a conditional sample of the imaginary-time
    /// worldlines. Each measurement consumes additional Carlo RNG draws and
    /// shares one projected configuration across the plan. Continuous-time
    /// update counters are zero in this view; SSE counters live on the sampler.
    pub fn with_lattice_observables(
        mut self,
        observables: LatticeObservablePlan<M>,
    ) -> Result<Self, LatticeQmcError> {
        for name in observables.names() {
            if DEFAULT_OBSERVABLES.contains(&name)
                || self
                    .observables
                    .iter()
                    .any(|observable| observable.name() == name)
            {
                return Err(duplicate_observable(name));
            }
        }
        self.lattice_observables = observables;
        Ok(self)
    }
}

impl<M: PositiveOperatorModel + 'static> MonteCarlo for SseBondMatrix<M> {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let energy = self.sampler.energy();
        let model = self.sampler.model();
        let configuration = self.sampler.configuration();
        ctx.measure(DEFAULT_OBSERVABLES[0], energy);
        ctx.measure(
            DEFAULT_OBSERVABLES[1],
            energy / model.graph().site_count() as f64,
        );
        ctx.measure(DEFAULT_OBSERVABLES[2], configuration.order() as f64);

        let view = SseMeasureView::from_sample(model, configuration);
        for observable in &mut self.observables {
            let value = observable
                .measure(&view)
                .unwrap_or_else(|error| panic!("SSE observable `{}`: {error}", observable.name()));
            ctx.measure(observable.name(), value);
        }
        if !self.lattice_observables.is_empty() {
            let worldlines = view
                .sample_worldlines(&mut ctx.rng)
                .unwrap_or_else(|error| panic!("SSE worldline projection: {error}"));
            let stats = LatticeUpdateStats::default();
            let mut view = LatticeMeasureView::new(&worldlines, model, &stats);
            self.lattice_observables
                .measure_all(&mut view, |name, value| ctx.measure(name, value))
                .unwrap_or_else(|error| panic!("SSE lattice observable: {error}"));
        }
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some("qmc-rs/sse-bond-matrix/v1")
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        self.check_observable_state()?;
        let sampler = self.sampler.checkpoint_bytes().map_err(checkpoint_error)?;
        // Preserve the exact v1 sampler-only payload for existing runs.
        if self.observables.is_empty() {
            return Ok(sampler);
        }
        let mut states = Vec::with_capacity(self.observables.len());
        for observable in &self.observables {
            states.push((
                observable.name(),
                observable.checkpoint_schema(),
                observable.checkpoint_state().map_err(checkpoint_error)?,
            ));
        }
        serde_json::to_vec(&(sampler, states)).map_err(checkpoint_error)
    }

    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        self.check_observable_state()?;
        if self.observables.is_empty() {
            return self
                .sampler
                .restore_checkpoint_bytes(bytes)
                .map_err(checkpoint_error);
        }
        type ObserverState = (String, String, Vec<u8>);
        let (sampler, states): (Vec<u8>, Vec<ObserverState>) =
            serde_json::from_slice(bytes).map_err(checkpoint_error)?;
        if states.len() != self.observables.len() {
            return Err(checkpoint_error("SSE observable count changed"));
        }
        let mut replacements = Vec::with_capacity(states.len());
        for (observable, (name, schema, state)) in self.observables.iter().zip(states) {
            if observable.name() != name || observable.checkpoint_schema() != Some(schema.as_str())
            {
                return Err(checkpoint_error(format!(
                    "incompatible SSE observable `{name}`"
                )));
            }
            let restored = observable.restored(&state).map_err(checkpoint_error)?;
            if restored.name() != name || restored.checkpoint_schema() != Some(schema.as_str()) {
                return Err(checkpoint_error(format!(
                    "restored SSE observable `{name}` changed identity"
                )));
            }
            replacements.push(restored);
        }
        // Sampler restore validates before mutation. Commit observers only after it succeeds.
        self.sampler
            .restore_checkpoint_bytes(&sampler)
            .map_err(checkpoint_error)?;
        self.observables = replacements;
        Ok(())
    }

    fn name(&self) -> &'static str {
        "SseBondMatrix"
    }
}

impl FromParams for SseBondMatrix<SpinLatticeModel> {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let (beta, settings) = run_params(params)?;
        let model = spin_model_from_params(params)?;
        Self::new(model, beta, settings, rng).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        run_params(params)?;
        spin_model_from_params(params)?;
        Ok(())
    }
}

fn run_params(params: &Params) -> Result<(f64, SseSettings), CarloError> {
    // Only model inputs and SSE controls. Continuous-time schedule keys have
    // no meaning for a fixed string, and SSE always uses heat-bath scattering.
    reject_unknown_keys(
        params,
        &[
            "beta",
            "cutoff",
            "worms_per_sweep",
            "max_worm_steps",
            "model",
            "topology",
            "L",
            "Lx",
            "Ly",
            "dims",
            "edges",
            "adjacency",
            "n_sites",
            "pbc",
            "spin",
            "spins_by_site",
            "two_s",
            "two_s_by_site",
            "gauge",
            "bond_shift",
            "site_shift",
            "shift_margin",
            "J",
            "J_xy",
            "J_x",
            "J_y",
            "J_z",
            "h_x",
            "h_z",
            "D",
        ],
    )?;
    for key in [
        "J",
        "J_xy",
        "J_x",
        "J_y",
        "J_z",
        "h_x",
        "h_z",
        "D",
        "spin",
        "bond_shift",
        "site_shift",
        "shift_margin",
    ] {
        if params.contains(key) && !required::<f64>(params, key)?.is_finite() {
            return Err(invalid(key, "must be finite"));
        }
    }
    for key in [
        "L",
        "Lx",
        "Ly",
        "n_sites",
        "worms_per_sweep",
        "max_worm_steps",
    ] {
        if params.contains(key) {
            required::<usize>(params, key)?;
        }
    }
    if params.contains("pbc") {
        required::<bool>(params, "pbc")?;
    }
    if params.contains("two_s") {
        required::<u16>(params, "two_s")?;
    }
    let beta = required::<f64>(params, "beta")?;
    if !beta.is_finite() || beta <= 0.0 {
        return Err(to_carlo_error(LatticeQmcError::parameter(
            "beta",
            "must be finite and positive",
        )));
    }
    let mut settings = SseSettings::new(required::<usize>(params, "cutoff")?);
    if let Some(worms) = params.get::<usize>("worms_per_sweep") {
        settings.worms_per_sweep = worms;
    }
    if let Some(steps) = params.get::<usize>("max_worm_steps") {
        settings.max_worm_steps = steps;
    }
    settings.validate().map_err(to_carlo_error)?;
    Ok((beta, settings))
}

#[cfg(feature = "hdf5")]
fn checkpoint_error(error: impl ToString) -> CarloError {
    CarloError::CheckpointCorrupted {
        detail: error.to_string(),
    }
}

fn duplicate_observable(name: &str) -> LatticeQmcError {
    LatticeQmcError::InvalidObservablePlan(format!("duplicate SSE observable `{name}`"))
}
