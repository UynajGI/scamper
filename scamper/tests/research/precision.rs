use std::sync::atomic::AtomicBool;

use scamper::carlo_rs::diagnostics::precision::{Config, Reason, State, Target};
use scamper::carlo_rs::{Params, RayonBackend, RunConfig, Scheduler};
use scamper::cmc_rs::{ClassicalMC, HeatBathCore, IsingModel};

pub fn run() -> crate::Fallible<()> {
    type Chain = ClassicalMC<IsingModel, HeatBathCore>;
    let mut params = Params::new();
    params.set("lattice_type", "chain");
    params.set("L", 4_usize);
    params.set("pbc", true);
    params.set("J", 1.0);
    params.set("beta", 0.5);
    params.set("initial_state", "cold");
    let scheduler = Scheduler::new(
        RayonBackend::new(1),
        RunConfig {
            base_seed: 122941,
            thermalization_sweeps: 64,
            measurement_sweeps: 4096,
            binsize: 8,
            ..RunConfig::default()
        },
    );
    let cfg = Config {
        parent: "ising-ring-energy".into(),
        streams: vec![122941],
        warmup: 64,
        target: Target::Absolute(0.25),
        min_samples: 512,
        min_ess: Some(64.0),
        max_rhat: None,
        interval: 128,
        budget: 4096,
    };
    let mut state = State::new(cfg.clone())?;
    let results = state.run(&scheduler, &params, &AtomicBool::new(false), |m: &Chain| {
        vec![m.system.energy]
    })?;
    let state = State::restore(&cfg, &state.save()?)?;
    let last = state.checks().last().ok_or("no precision checks")?;
    if state.reason() != Some(Reason::Precision)
        || results.metadata().measurement_sweeps != state.samples() as u64
        || last.samples < 512
        || last.stderr.ok_or("missing stderr")? > 0.25
        || last.ess.ok_or("missing ESS")? < 64.0
    {
        return Err("unexpected precision decision".into());
    }
    println!(
        "precision seed=122941 reason=Precision samples={} checks={} stderr={} ess={}",
        last.samples,
        state.checks().len(),
        last.stderr.unwrap(),
        last.ess.unwrap()
    );
    Ok(())
}
