//! Carlo adapter for consecutive finite projection windows.
use super::{paired::Pairing, AfqmcSampler, HubbardModel};
use carlo_rs::{ComputeContext, Context, MonteCarlo, RunPhase};
use rand::seq::SliceRandom;
use rand_xoshiro::Xoshiro256PlusPlus as Stream;

#[cfg(feature = "hdf5")]
mod checkpoint;

#[cfg(feature = "hdf5")]
fn checkpoint_error(_: checkpoint::InvalidState) -> carlo_rs::CarloError {
    carlo_rs::CarloError::CheckpointCorrupted {
        detail: "invalid or incompatible AFQMC window state".into(),
    }
}

#[cfg(test)]
#[test]
fn failed_window_cannot_publish_or_resume() {
    use crate::graph::CsrGraph;
    use rand::SeedableRng;
    let model = HubbardModel::new(
        CsrGraph::square(2, 2, false).unwrap(),
        1.0,
        2.0,
        0.0,
        0.1,
        4,
    )
    .unwrap();
    let mut ctx = Context::new_with_binsize(Stream::seed_from_u64(42), 0, 1);
    ctx.enter_phase(RunPhase::Measurement);
    let adapter = AfqmcWindows::independent(model.clone(), 4, 0.5, 2).unwrap();
    let mut run = carlo_rs::Run::from_parts(
        Context::new_with_binsize(Stream::seed_from_u64(42), 0, 1),
        adapter,
        carlo_rs::TaskId(0),
        carlo_rs::RunId(0),
        carlo_rs::RunConfig {
            thermalization_sweeps: 0,
            binsize: 1,
            ..Default::default()
        },
    );
    assert_eq!(run.try_step().unwrap(), 1);
    run.mc_mut().sampler.walkers.clear();
    let result = run.try_step();
    assert!(run.mc().status().is_err());
    assert_eq!((run.sweep_count(), run.sweeps_done()), (1, 1));
    assert!(result.is_err());
    assert_eq!(run.step(), 0);
    #[cfg(feature = "hdf5")]
    assert!(run.mc().checkpoint_bytes().is_err());
    assert!(run.try_finalize(42).is_err());

    for independent in [true, false] {
        let mut adapter = AfqmcWindows::independent(model.clone(), 4, 0.5, 2).unwrap();
        adapter.independent = independent;
        adapter.sweep(&mut ctx);
        assert!(adapter.last.is_some());
        adapter.sampler.walkers.clear();
        adapter.sweep(&mut ctx);
        adapter.measure(&mut ctx);
        assert!(adapter.last.is_none());
        assert!(adapter.status().is_err());
        let values = ctx.finalize_measurements();
        assert_eq!(values.len(), 1);
        assert_eq!(values["AfqmcWindowValid"].mean, 0.0);
        #[cfg(feature = "hdf5")]
        assert!(adapter.checkpoint_bytes().is_err());
    }
}

/// Use with `carlo_rs::Run::from_parts`. Each thermalization sweep advances
/// one slice. Each measurement starts at the current ket and advances it by
/// `depth` slices. Consecutive windows share ancestry. Use independent runs
/// for uncertainty estimates. Both Carlo energies are totals and double
/// occupancies are per site. Check `status` before accepting any results.
pub struct AfqmcWindows {
    sampler: AfqmcSampler,
    depth: usize,
    independent: bool,
    last: Option<(f64, f64)>,
    bra_rng: Option<Stream>,
    ket_ess_fraction: Option<f64>,
    guide: Option<super::phase_projection::KineticGuide>,
    phase_diagnostics: Option<[f64; 3]>,
    growth: Option<Growth>,
    spin_force_bias: bool,
    pairing: Pairing,
    error: Option<String>,
}

#[derive(Default)]
struct Growth {
    ket: f64,
    last: Option<f64>,
}

impl Growth {
    fn record(&mut self, bra: f64) -> Result<(), String> {
        let output = self.ket + bra;
        if !output.is_finite() {
            return Err("nonfinite window log growth".into());
        }
        self.last = Some(output);
        Ok(())
    }
}

impl AfqmcWindows {
    /// Wrap the sampler's own BP path, including the constrained Phase path.
    ///
    /// # Errors
    /// Rejects an empty population or zero depth.
    pub fn replay(sampler: AfqmcSampler, depth: usize) -> Result<Self, String> {
        if depth == 0 || sampler.population() == 0 {
            return Err("positive population and replay depth required".into());
        }
        Ok(Self {
            sampler,
            depth,
            independent: false,
            last: None,
            bra_rng: None,
            ket_ess_fraction: None,
            guide: None,
            phase_diagnostics: None,
            growth: None,
            spin_force_bias: false,
            pairing: Pairing::Cyclic(1),
            error: None,
        })
    }

    /// Fresh independent bra for each window, with norm-guided ket evolution.
    /// The Carlo context's compute pool can parallelize walkers and pair
    /// contractions, including growth, spin-biased and square windows. Both
    /// populations still draw from the same stream in projection order.
    ///
    /// # Errors
    /// Requires a paired staggered trial and positive depth and population.
    pub fn independent(
        model: HubbardModel,
        walkers: usize,
        field: f64,
        depth: usize,
    ) -> Result<Self, String> {
        let mut run = Self::replay(
            AfqmcSampler::with_paired_norm_guide(model, walkers, field)?,
            depth,
        )?;
        run.independent = true;
        Ok(run)
    }

    /// Independent paired spin windows with pre-window ket and fresh bra log
    /// growth. Use binsize one for replica weighting. The independent Phase
    /// measurement names apply with density and phase signal fixed at one.
    pub fn independent_with_growth(
        model: HubbardModel,
        walkers: usize,
        field: f64,
        depth: usize,
    ) -> Result<Self, String> {
        let mut run = Self::independent(model, walkers, field, depth)?;
        run.growth = Some(Growth::default());
        Ok(run)
    }

    /// Use compensated local spin proposals for warmup, ket and fresh bra.
    ///
    /// # Errors
    /// Requires a fresh [Self::independent_with_growth] run. Set only once.
    pub fn with_spin_force_bias(mut self) -> Result<Self, String> {
        if !self.independent
            || self.is_independent_phase()
            || self.growth.is_none()
            || self.spin_force_bias
            || matches!(self.pairing, Pairing::Square)
            || self.sampler.path_attempts != 0
            || self.error.is_some()
        {
            return Err("spin force bias requires fresh independent paired growth windows".into());
        }
        self.spin_force_bias = true;
        Ok(self)
    }

    /// Pool cyclic pairings of the shuffled bra. One preserves the default
    /// estimate and checkpoint identity.
    ///
    /// # Errors
    /// Requires fresh [Self::with_spin_force_bias] windows and a positive
    /// divisor of the population. A nondefault count can be set only once.
    pub fn with_pair_rotations(mut self, rotations: usize) -> Result<Self, String> {
        if !self.spin_force_bias
            || !matches!(self.pairing, Pairing::Cyclic(1))
            || self.sampler.path_attempts != 0
            || self.error.is_some()
        {
            return Err(
                "pair rotations require fresh spin force bias windows with default pairing".into(),
            );
        }
        AfqmcSampler::validate_pair_rotations(self.sampler.population(), rotations)?;
        self.pairing = Pairing::Cyclic(rotations);
        Ok(self)
    }

    /// Stratify 512 walkers and pool four sublattice-preserving images on the
    /// open 4×4 square. Warmup and depth must span whole periods of β = 0.1.
    ///
    /// # Errors
    /// Requires fresh independent spin growth windows without other proposals.
    pub fn with_square_symmetry(mut self) -> Result<Self, String> {
        if !self.independent
            || self.is_independent_phase()
            || self.growth.is_none()
            || self.spin_force_bias
            || self.sampler.path_attempts != 0
            || self.error.is_some()
            || !matches!(self.pairing, Pairing::Cyclic(1))
        {
            return Err("square symmetry requires fresh independent spin growth windows".into());
        }
        AfqmcSampler::validate_square(&self.sampler.model, self.sampler.population(), self.depth)?;
        self.pairing = Pairing::Square;
        Ok(self)
    }

    /// Independent charge-channel windows with a jumped Xoshiro bra stream.
    /// The bra resamples every step. For the ket, `None` resamples every
    /// step and `Some(f)` resamples at or below an ESS of `f * walkers`.
    pub fn independent_phase(
        model: HubbardModel,
        walkers: usize,
        up: usize,
        down: usize,
        depth: usize,
        ket_ess_fraction: Option<f64>,
    ) -> Result<Self, String> {
        Self::phase_windows(
            AfqmcSampler::with_phase_norm_guide(model, walkers, up, down)?,
            depth,
            ket_ess_fraction,
        )
    }

    /// Charge-channel projections from paired staggered orbitals on both sides.
    /// Requires a bipartite half-filled model at zero chemical potential.
    pub fn independent_staggered_phase(
        model: HubbardModel,
        walkers: usize,
        field: f64,
        depth: usize,
        ket_ess_fraction: Option<f64>,
    ) -> Result<Self, String> {
        Self::phase_windows(
            AfqmcSampler::staggered_phase(model, walkers, field)?,
            depth,
            ket_ess_fraction,
        )
    }

    fn phase_windows(
        sampler: AfqmcSampler,
        depth: usize,
        ket_ess_fraction: Option<f64>,
    ) -> Result<Self, String> {
        if ket_ess_fraction.is_some_and(|f| !(f > 0. && f <= 1.)) {
            return Err("ket ESS fraction must be in (0,1]".into());
        }
        let mut run = Self::replay(sampler, depth)?;
        run.independent = true;
        run.ket_ess_fraction = ket_ess_fraction;
        Ok(run)
    }

    /// Select both populations with exp(-time * hopping energy) and
    /// compensate the offspring weights. Set once before the first sweep.
    pub fn with_kinetic_guide(mut self, time: f64) -> Result<Self, String> {
        if !self.is_independent_phase()
            || self.bra_rng.is_some()
            || self.guide.is_some()
            || self.growth.is_some()
        {
            return Err("kinetic selection requires a fresh independent Phase run".into());
        }
        self.guide = Some(super::phase_projection::KineticGuide::new(
            &self.sampler,
            time,
        )?);
        Ok(self)
    }

    /// Record the pre-window ket log growth (including warmup) plus the
    /// fresh bra's log growth, excluding the overlap.
    ///
    /// # Errors
    /// Requires a fresh independent Phase run with kinetic selection enabled once.
    pub fn with_growth_tracking(mut self) -> Result<Self, String> {
        if !self.is_independent_phase()
            || self.guide.is_none()
            || self.bra_rng.is_some()
            || self.growth.is_some()
        {
            return Err(
                "growth tracking requires a fresh kinetic-guided independent Phase run".into(),
            );
        }
        self.growth = Some(Growth::default());
        Ok(self)
    }

    /// Track cumulative ket growth including warmup plus each fresh bra's growth.
    /// Use binsize one with `PhaseProjection::growth_replicas`, keeping overlap separate.
    ///
    /// # Errors
    /// Requires fresh independent Phase windows without kinetic selection or tracking.
    pub fn with_unguided_growth_tracking(mut self) -> Result<Self, String> {
        if !self.is_independent_phase()
            || self.guide.is_some()
            || self.bra_rng.is_some()
            || self.growth.is_some()
        {
            return Err("unguided tracking requires a fresh independent Phase run without kinetic selection".into());
        }
        self.growth = Some(Growth::default());
        Ok(self)
    }

    fn advance_ket(
        &mut self,
        rng: &mut Stream,
        compute: Option<&ComputeContext>,
    ) -> Result<(), String> {
        use rand::RngExt;
        let s = &mut self.sampler;
        if self.ket_ess_fraction.is_some() || self.guide.is_some() || self.growth.is_some() {
            let ess = match compute {
                Some(ctx) => s
                    .propagate_phase_with_context(ctx, rng)
                    .map_err(|e| e.to_string())?,
                None => s.propagate_phase(rng),
            };
            let n = s.phase_walkers.len() as f64;
            let total = s.phase_walkers.iter().map(|w| w.weight).sum::<f64>();
            if !total.is_finite() || total <= 0. || !ess.is_finite() {
                return Err("invalid Phase weights".into());
            }
            let resample = self
                .ket_ess_fraction
                .is_none_or(|fraction| ess <= fraction * n);
            if let Some(guide) = self.guide.as_ref().filter(|_| resample) {
                return guide.resample(s, rng, self.growth.as_mut().map(|g| &mut g.ket));
            }
            // Both systematic resampling and simple normalization remove this mean weight.
            if let Some(growth) = &mut self.growth {
                growth.ket += (total / n).ln();
                if !growth.ket.is_finite() {
                    return Err("nonfinite ket log growth".into());
                }
            }
            if resample {
                s.resample_phase(rng);
            } else {
                // Keep the next auxiliary field aligned with the every-step control.
                let _ = rng.random::<f64>();
                for w in &mut s.phase_walkers {
                    w.weight = (w.weight / total) * n;
                }
            }
        } else if let Some(ctx) = compute {
            s.sweep_with_context(ctx, rng).map_err(|e| e.to_string())?;
        } else {
            s.sweep(rng);
        }
        if s.population() == 0 {
            return Err("lost AFQMC population".into());
        }
        Ok(())
    }

    fn is_independent_phase(&self) -> bool {
        self.independent && self.sampler.constraint() == super::Constraint::Phase
    }

    /// # Errors
    /// Returns the first projection failure. Failed runs stop evolving and
    /// record zero validity without inserting fake energy or occupancy data.
    pub fn status(&self) -> Result<(), &str> {
        self.error.as_deref().map_or(Ok(()), Err)
    }

    /// Ket at the next window boundary.
    pub const fn sampler(&self) -> &AfqmcSampler {
        &self.sampler
    }

    fn advance_paired_ket(
        &mut self,
        steps: usize,
        rng: &mut Stream,
        compute: Option<&ComputeContext>,
    ) -> Result<(), String> {
        let increment = self.pairing.advance(
            &mut self.sampler,
            steps,
            rng,
            self.growth.is_some(),
            self.spin_force_bias,
            compute,
        )?;
        if let Some(growth) = &mut self.growth {
            growth.ket += increment;
            if !growth.ket.is_finite() {
                return Err("nonfinite ket log growth".into());
            }
        }
        Ok(())
    }

    fn advance_paired_window(
        &mut self,
        thermalizing: bool,
        rng: &mut Stream,
        compute: Option<&ComputeContext>,
    ) -> Result<(), String> {
        if thermalizing && self.growth.is_none() {
            // Plain warmup already dispatches to the norm-guided sampler sweep.
            return self.advance_ket(rng, compute);
        }
        if !thermalizing
            && matches!(self.pairing, Pairing::Square)
            && !self
                .sampler
                .effective_count
                .is_multiple_of(self.sampler.model.slices() as u64)
        {
            return Err("square warmup must end on a resampling boundary".into());
        }
        let _workspace = compute
            .map(|ctx| {
                self.pairing
                    .reserve_window(ctx, &self.sampler, !thermalizing)
            })
            .transpose()
            .map_err(|e| e.to_string())?;
        if thermalizing {
            return self.advance_paired_ket(1, rng, compute);
        }

        // The two populations share one stream. Project and shuffle the fresh
        // bra, contract against the pre-window ket, then advance that ket.
        let mut bra = self.sampler.clone();
        for w in &mut bra.walkers {
            w.up.clone_from(&bra.trial_up);
            w.down.clone_from(&bra.trial_down);
        }
        let bra_log = self.pairing.advance(
            &mut bra,
            self.depth,
            rng,
            self.growth.is_some(),
            self.spin_force_bias,
            compute,
        )?;
        bra.walkers.shuffle(rng);
        let obs = match self.pairing {
            Pairing::Square => self.sampler.join_square(&bra, compute)?,
            Pairing::Cyclic(count) => self
                .sampler
                .join_paired_with_compute(&bra, count, compute)?,
        };
        if let Some(growth) = &mut self.growth {
            growth.record(bra_log)?;
            self.phase_diagnostics = Some([1., 1., obs.mean_overlap]);
        }
        self.advance_paired_ket(self.depth, rng, compute)?;
        self.last = Some((
            obs.energy * self.sampler.model.site_count() as f64,
            obs.double_occupancy,
        ));
        Ok(())
    }

    fn advance(&mut self, ctx: &mut Context<Stream>) -> Result<(), String> {
        self.last = None;
        let thermalizing = ctx.phase() == RunPhase::Thermalization;
        let compute = ctx.compute_context();
        let compute = (compute.threads() > 1 || compute.memory_limit_bytes() != usize::MAX)
            .then(|| compute.clone());
        let rng = &mut ctx.rng;
        self.phase_diagnostics = None;
        if self.is_independent_phase() && self.bra_rng.is_none() {
            let mut bra = rng.clone();
            bra.jump();
            self.bra_rng = Some(bra);
        }
        if let Some(growth) = &mut self.growth {
            growth.last = None;
        }
        if self.independent && !self.is_independent_phase() {
            return self.advance_paired_window(thermalizing, rng, compute.as_ref());
        }
        if thermalizing {
            self.advance_ket(rng, compute.as_ref())?;
        } else if let Some(bra) = &mut self.bra_rng {
            let mut bra_log = 0.;
            let obs = self.sampler.project_bra(
                self.depth,
                bra,
                self.guide.as_ref(),
                self.growth.is_some().then_some(&mut bra_log),
            )?;
            if let Some(growth) = &mut self.growth {
                growth.record(bra_log)?;
            }
            for _ in 0..self.depth {
                self.advance_ket(rng, compute.as_ref())?;
            }
            self.phase_diagnostics = Some([obs.density, obs.phase_signal, obs.mean_overlap]);
            self.last = Some((
                obs.energy * self.sampler.model.site_count() as f64,
                obs.double_occupancy,
            ));
        } else {
            let obs = match &compute {
                Some(ctx) => {
                    self.sampler
                        .sample_back_propagated_with_context(ctx, rng, self.depth, &[])?
                }
                None => self.sampler.sample_back_propagated(rng, self.depth, &[])?,
            }
            .back_propagated;
            self.last = Some((obs.energy, obs.double_occupancy));
        }
        Ok(())
    }
}

impl MonteCarlo for AfqmcWindows {
    type Rng = Stream;

    fn check_runtime(&self) -> Result<(), carlo_rs::CarloError> {
        self.status()
            .map_err(|error| carlo_rs::CarloError::InvalidConfig {
                field: "AfqmcWindows.runtime".into(),
                reason: error.to_string(),
            })
    }

    fn sweep(&mut self, ctx: &mut Context<Stream>) {
        if self.error.is_none() {
            self.error = self.advance(ctx).err();
        }
    }
    fn measure(&mut self, ctx: &mut Context<Stream>) {
        ctx.measure(
            "AfqmcWindowValid",
            f64::from(self.error.is_none() && self.last.is_some()),
        );
        if let Some((energy, double)) = self.last {
            let (e, d) = if self.independent {
                ("AfqmcIndependentEnergy", "AfqmcIndependentDoubleOccupancy")
            } else {
                ("AfqmcBpEnergy", "AfqmcBpDoubleOccupancy")
            };
            ctx.measure(e, energy);
            ctx.measure(d, double);
            if let Some([density, signal, overlap]) = self.phase_diagnostics {
                ctx.measure("AfqmcIndependentDensity", density);
                ctx.measure("AfqmcIndependentPhaseSignal", signal);
                ctx.measure("AfqmcIndependentOverlap", overlap);
                if let Some(log) = self.growth.as_ref().and_then(|g| g.last) {
                    ctx.measure("AfqmcIndependentLogGrowth", log);
                }
            }
        }
    }
    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some("afqmc-windows/v1")
    }
    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, carlo_rs::CarloError> {
        self.snapshot().map_err(checkpoint_error)
    }
    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), carlo_rs::CarloError> {
        self.restore(bytes).map_err(checkpoint_error)
    }
}
