use carlo_rs::{
    Context, MonteCarlo, Params, RayonBackend, Results, RunConfig, RunPhase, Scheduler,
};
use qmc_rs::{
    algorithm::UpdateSchedule,
    graph::CsrGraph,
    lattice::{
        local_space::SpinSpace, CustomSpinModel, LatticeMeasureView, LatticeObservable,
        LatticeObservablePlan, LatticeQmc, LatticeQmcError, OperatorTerm, ScatteringPolicy,
        TermLocation, VertexKind,
    },
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

#[test]
fn continuous_xxz_replicas_pool_complete_bins() {
    let mut params = Params::new();
    params.set("beta", 2.0);
    params.set("model", "xxz");
    params.set("topology", "square");
    params.set("L", 2);
    params.set("pbc", false);
    params.set("two_s", 1);
    params.set("J_xy", -0.5);
    params.set("J_z", 0.2);
    params.set("validate_each_sweep", true);
    params.set("adaptive_schedule", false);
    params.set("observables", "Energy,EnergyPerSite");
    let config = RunConfig {
        thermalization_sweeps: 4,
        measurement_sweeps: 16,
        binsize: 4,
        base_seed: 42,
        ..Default::default()
    };
    let replicas = Scheduler::new(RayonBackend::new(2), config)
        .try_run_parallel::<LatticeQmc>(2, &params)
        .unwrap();
    assert_eq!(replicas.len(), 2);
    assert_ne!(
        replicas[0].metadata().base_seed,
        replicas[1].metadata().base_seed
    );
    let mut sum = 0.0;
    for result in &replicas {
        let energy = result.get("Energy").unwrap();
        assert_eq!(energy.n_bins, 4);
        assert_eq!(energy.mean / 4.0, result.get("EnergyPerSite").unwrap().mean);
        sum += energy.mean;
    }
    let merged = Results::merge(&replicas);
    let pooled = merged.get("Energy").unwrap();
    assert_eq!(pooled.n_bins, 8);
    assert!((pooled.mean - sum / 2.0).abs() < 1e-12);
}

struct MagnetizationSquared;

impl LatticeObservable<CustomSpinModel> for MagnetizationSquared {
    fn name(&self) -> &'static str {
        "CustomM2"
    }

    fn measure(
        &mut self,
        view: &mut LatticeMeasureView<'_, CustomSpinModel>,
    ) -> Result<f64, LatticeQmcError> {
        let m = view.uniform_magnetization()?;
        Ok(m * m)
    }
}

#[test]
fn transverse_field_custom_observable_matches_builtin() -> Result<(), LatticeQmcError> {
    let mut model = CustomSpinModel::builder(CsrGraph::chain(2, false)?, SpinSpace::uniform(2, 1)?);
    for i in 0..2 {
        model = model.term(OperatorTerm::from_sparse(
            format!("field-{i}"),
            TermLocation::Site(i),
            vec![i],
            vec![2],
            vec![
                VertexKind::new("up", vec![1, 1], 1.0)?,
                VertexKind::new("down", vec![0, 0], 1.0)?,
                VertexKind::new("raise", vec![0, 1], 0.25)?,
                VertexKind::new("lower", vec![1, 0], 0.25)?,
            ],
            ScatteringPolicy::LowBounce,
            1.0,
        )?);
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(99);
    let plan = LatticeObservablePlan::from_names(&["M2Z"])?.with_custom(MagnetizationSquared)?;
    let mut mc = LatticeQmc::new(model.build()?, 2.0, UpdateSchedule::new(8, 4, 64), &mut rng)?
        .with_observables(plan);
    let mut ctx = Context::new_with_binsize(rng, 0, 4);
    ctx.enter_phase(RunPhase::Measurement);
    mc.on_phase_start(RunPhase::Measurement, &mut ctx);
    for _ in 0..16 {
        mc.sweep(&mut ctx);
        mc.configuration().validate(mc.engine().model())?;
        mc.measure(&mut ctx);
        mc.check_runtime().unwrap();
        ctx.advance_sweep();
    }
    let estimates = ctx.finalize_measurements();
    assert_eq!(estimates["CustomM2"].n_bins, 4);
    assert_eq!(estimates["CustomM2"].mean, estimates["M2Z"].mean);
    Ok(())
}
