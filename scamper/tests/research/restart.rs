use scamper::carlo_rs::diagnostics::precision::{Config, Reason, State, Target};
use scamper::carlo_rs::job::resume::{failures, inspect, Action, Session, Spec};
use scamper::carlo_rs::output::archive::{Observable, Stream};
use scamper::carlo_rs::{Params, RngStreamKey, Run, RunConfig, RunId, TaskId};
use scamper::cmc_rs::{ClassicalMC, HeatBathCore, IsingModel};

use crate::{BETA, J, SITES};

type Chain = ClassicalMC<IsingModel, HeatBathCore>;

fn energy(chain: &Chain) -> f64 {
    chain.system.energy
}

pub fn run(root: &std::path::Path) -> crate::Fallible<()> {
    let mut params = Params::new();
    params.set("lattice_type", "chain");
    params.set("L", SITES);
    params.set("pbc", true);
    params.set("J", J);
    params.set("beta", BETA);
    params.set("initial_state", "cold");
    let spec = Spec {
        stream: Stream {
            task_id: 1,
            chain: 0,
            replica: 0,
            base_seed: 20261229,
        },
        params,
        schema: "ising-ring/heat-bath/v1".into(),
        thermalization: 8,
        target: 32,
        name: "Energy".into(),
        observable: Observable {
            unit: "J".into(),
            normalization: "total".into(),
        },
    };
    let controller = Config {
        parent: spec.schema.clone(),
        streams: vec![spec.seed()],
        // Session::step forwards only production rows to State::push.
        warmup: 0,
        target: Target::Absolute(1e-12),
        min_samples: 16,
        min_ess: Some(4.),
        max_rhat: None,
        interval: 8,
        budget: spec.target as usize,
    };
    let step = |job: &mut Session<Chain>| -> crate::Fallible<_> {
        let sample = job.step()?;
        Ok((
            sample,
            job.run().sweeps_done(),
            job.run().context().rng.clone(),
        ))
    };
    for (stage, cut) in [("warmup", 4), ("measurement", 17), ("write", 22)] {
        let path = root.join(stage);
        let mut job = Session::open(&path, &spec, Action::Retry, energy)?;
        let mut history = Vec::new();
        let mut state = State::new(controller.clone())?;
        for _ in 0..cut {
            let row = step(&mut job)?;
            if let Some((_, value)) = row.0 {
                state.push(&[value])?;
            }
            history.push(row);
        }
        job.controller = state.save()?;
        job.commit()?;
        if stage == "write" {
            job.step()?;
            drop(job.prepare()?);
        }
        drop(job);
        assert_eq!(inspect(&path, &spec)?.sweeps, cut);
        let mut resumed = Session::open(&path, &spec, Action::Resume, energy)?;
        let mut restored = State::restore(&controller, &resumed.controller)?;
        assert_eq!(restored.samples() as u64, resumed.run().sweeps_done());
        while !resumed.run().is_complete() {
            let row = step(&mut resumed)?;
            if let Some((_, value)) = row.0 {
                restored.push(&[value])?;
            }
            history.push(row);
        }
        resumed.controller = restored.save()?;
        resumed.commit()?;
        let mut reference = State::new(controller.clone())?;
        assert!(failures(&path, std::slice::from_ref(&spec)).is_empty());
        let config = RunConfig {
            thermalization_sweeps: 8,
            measurement_sweeps: 32,
            binsize: 1,
            base_seed: 20261229,
            ..RunConfig::default()
        };
        let seed = RngStreamKey::new(config.base_seed).with_task(1).seed();
        let mut full =
            Run::<Chain, _>::new(&spec.params, TaskId::new(1), RunId::new(0), &config, seed)?;
        for (index, (sample, count, rng)) in history.into_iter().enumerate() {
            let measured = full.try_step()?;
            assert_eq!(measured, u64::from(index >= 8));
            assert_eq!(
                sample,
                (index >= 8).then(|| (index as u64, energy(full.mc())))
            );
            assert_eq!(count, full.sweeps_done());
            assert_eq!(rng, full.context().rng);
            if measured == 1 {
                reference.push(&[energy(full.mc())])?;
            }
        }
        assert_eq!(restored.reason(), Some(Reason::Budget));
        assert_eq!(resumed.controller, reference.save()?);
        assert_eq!(full.sweeps_done(), spec.target);
        println!("restart stage={stage} boundary={cut} samples=32 rng=equal counts=equal");
    }
    Ok(())
}
