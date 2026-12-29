use super::{
    check_keldysh_runtime, publish_keldysh, to_carlo_error, validate_keldysh_result,
    validate_probe, KeldyshConfig, KeldyshModel, KeldyshProbe, KeldyshResult, KeldyshSampler,
    SteadyError,
};
use carlo_rs::{CarloError, Context, MonteCarlo, RunPhase};
use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;

/// One independent centered, resummed Keldysh job per Carlo sweep.
///
/// Use `Run::from_parts` with zero outer warmup to retain every job. HDF5
/// continuation reconstructs the last result from its seed without advancing
/// the context RNG or publishing the completed job again.
pub struct ResummedRealTime {
    model: KeldyshModel,
    probe: KeldyshProbe,
    config: KeldyshConfig,
    result: Option<KeldyshResult>,
    pending: bool,
    failure: Option<CarloError>,
    #[cfg(feature = "hdf5")]
    steps: u64,
    #[cfg(feature = "hdf5")]
    last_seed: u64,
}

impl ResummedRealTime {
    /// Validate the thermal expansion budget and the real-time probe.
    ///
    /// # Errors
    /// Rejects more than three orbitals, an invalid budget, a cutoff below
    /// the thermal Poisson mean or a probe outside the contour.
    pub fn new(
        model: KeldyshModel,
        probe: KeldyshProbe,
        config: KeldyshConfig,
    ) -> Result<Self, SteadyError> {
        config.validate_budget()?;
        config
            .thermalization
            .checked_add(config.measurements)
            .ok_or_else(|| SteadyError::parameter("measurements", "budget overflow"))?;
        validate_probe(&probe, model.contour().max_time())?;
        if model.orbitals() > 3 {
            return Err(SteadyError::parameter(
                "bath",
                "at most two bath levels are supported",
            ));
        }
        if model.interaction().abs() * 0.25 * model.contour().beta() > config.max_order as f64 {
            return Err(SteadyError::parameter(
                "max_order",
                "below the thermal Poisson mean",
            ));
        }
        Ok(Self {
            model,
            probe,
            config,
            result: None,
            pending: false,
            failure: None,
            #[cfg(feature = "hdf5")]
            steps: 0,
            #[cfg(feature = "hdf5")]
            last_seed: 0,
        })
    }

    /// Last completed estimate, absent before sampling or after sampling fails.
    pub fn result(&self) -> Option<&KeldyshResult> {
        self.result.as_ref()
    }

    fn sample(&self, seed: u64) -> Result<KeldyshResult, SteadyError> {
        let result = KeldyshSampler::new_centered(&self.model, seed)?
            .run_resummed(&self.config, &self.probe)?;
        validate_keldysh_result(&result)?;
        Ok(result)
    }

    #[cfg(feature = "hdf5")]
    fn identity(&self) -> Vec<u8> {
        use crate::capabilities::snapshot::State;
        let mut out = self.name().as_bytes().to_vec();
        let m = &self.model;
        [
            m.epsilon_0(),
            m.interaction(),
            m.contour().beta(),
            m.contour().max_time(),
        ]
        .put(&mut out);
        m.orbitals().put(&mut out);
        m.bath_one_body().as_slice().put(&mut out);
        m.couplings().put(&mut out);
        self.probe.origin().put(&mut out);
        self.probe.offsets().len().put(&mut out);
        self.probe.offsets().put(&mut out);
        let c = &self.config;
        [c.thermalization, c.measurements, c.bins, c.max_order].put(&mut out);
        out
    }
}

impl MonteCarlo for ResummedRealTime {
    type Rng = Xoshiro256PlusPlus;

    fn name(&self) -> &'static str {
        "ResummedRealTime"
    }

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        if self.failure.is_some() {
            return;
        }
        let seed = ctx.rng.random::<u64>();
        match self.sample(seed) {
            Ok(result) => {
                self.result = Some(result);
                self.pending = ctx.phase() != RunPhase::Thermalization;
                #[cfg(feature = "hdf5")]
                {
                    self.steps += 1;
                    self.last_seed = seed;
                }
            }
            Err(error) => {
                self.result = None;
                self.pending = false;
                self.failure = Some(to_carlo_error(error));
            }
        }
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        if self.failure.is_none() {
            let name = self.name();
            self.failure =
                publish_keldysh(self.result.as_ref(), &mut self.pending, name, ctx).err();
        }
    }

    fn check_runtime(&self) -> Result<(), CarloError> {
        check_keldysh_runtime(&self.failure, self.name())
    }

    #[cfg(feature = "hdf5")]
    crate::adapters::carlo::direct_checkpoint!("ResummedRealTime");

    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        self.check_runtime()?;
        if self.pending || self.steps == 0 {
            return Err(CarloError::InvalidConfig {
                field: self.name().into(),
                reason: "checkpoint requires a completed Carlo sweep".into(),
            });
        }
        crate::adapters::carlo::Clock {
            steps: self.steps,
            ..Default::default()
        }
        .encode(&self.identity(), &self.last_seed)
    }

    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        use crate::adapters::carlo::{corrupt, Clock};
        let mut seed = 0u64;
        let clock = Clock::decode(bytes, &self.identity(), &mut seed)?;
        if clock.steps == 0 || clock.reset.is_some() || clock.reported.is_some() {
            return Err(corrupt("invalid resummed sweep clock"));
        }
        let result = self.sample(seed).map_err(corrupt)?;
        self.steps = clock.steps;
        self.last_seed = seed;
        self.result = Some(result);
        self.pending = false;
        self.failure = None;
        Ok(())
    }
}
