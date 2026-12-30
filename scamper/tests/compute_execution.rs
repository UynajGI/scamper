//! Downstream use through the facade, without direct kernel dependencies.
use scamper::carlo_rs::job::resume::{inspect, Action, Session, Spec};
use scamper::carlo_rs::output::archive::{self, Observable, Stream};
use scamper::carlo_rs::{Params, RayonBackend, RunConfig, Scheduler};
use scamper::cmc_rs::{ClassicalMC, HeatBathCore, IsingModel};
use scamper::compute::ComputeContext;
use serde_json::json;
use std::path::Path;

type Chain = ClassicalMC<IsingModel, HeatBathCore>;

fn ring() -> Params {
    let mut params = Params::new();
    params.set("L", 8_usize);
    params.set("lattice_type", "chain");
    params.set("beta", 0.5);
    params.set("J", 1.0);
    params
}

#[test]
fn explicit_scheduler_keeps_legacy_seeds_and_returns_task_order() {
    let config = RunConfig {
        thermalization_sweeps: 8,
        measurement_sweeps: 64,
        binsize: 4,
        base_seed: 73,
        ..Default::default()
    };
    let scheduler = Scheduler::new(RayonBackend::new(2), config);
    let mut params = ring();
    let legacy = scheduler.try_run_parallel::<Chain>(7, &params).unwrap();
    let single = scheduler.try_run_one::<Chain>(&params).unwrap();
    assert!(single.attribute("compute_execution_plan").is_none());
    for threads in [1, 3] {
        let cpu = ComputeContext::cpu(threads, 1 << 20).unwrap();
        let one = scheduler
            .try_run_one_with_compute::<Chain>(&params, cpu.clone())
            .unwrap();
        assert_eq!(
            one.get("Energy").unwrap().mean,
            single.get("Energy").unwrap().mean
        );
        assert_eq!(
            one.attribute("compute_execution_plan"),
            Some(&json!(cpu.plan()))
        );
        let results = scheduler
            .try_run_parallel_with_compute::<Chain>(7, &params, &cpu)
            .unwrap();
        assert_eq!(results.len(), 7);
        for (id, result) in results.iter().enumerate() {
            assert_eq!(result.attribute("compute_task_id"), Some(&json!(id)));
            assert_eq!(
                result.attribute("compute_execution_plan"),
                Some(&json!(cpu.plan()))
            );
            let old = legacy
                .iter()
                .find(|r| r.metadata().base_seed == result.metadata().base_seed)
                .unwrap();
            for name in ["Energy", "Magnetization"] {
                let a = old.get(name).unwrap();
                let b = result.get(name).unwrap();
                assert_eq!((a.mean, a.stderr, a.n_bins), (b.mean, b.stderr, b.n_bins));
            }
        }
    }
    let cpu = ComputeContext::cpu(2, 1 << 20).unwrap();
    params.set("beta", -1.);
    assert!(scheduler
        .try_run_parallel_with_compute::<Chain>(7, &params, &cpu)
        .is_err());
    assert!(scheduler
        .try_run_one_with_compute::<Chain>(&params, cpu)
        .is_err());
}

#[test]
fn session_replays_history_but_uses_new_resources_for_future_sweeps() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("compute-session-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let spec = Spec {
        stream: Stream {
            task_id: 7,
            chain: 2,
            replica: 0,
            base_seed: 91,
        },
        params: ring(),
        schema: "ring-v1".into(),
        thermalization: 3,
        target: 12,
        name: "Energy".into(),
        observable: Observable {
            unit: "J".into(),
            normalization: "total".into(),
        },
    };
    let observe = |mc: &Chain| mc.system.energy;
    let mut session = Session::open_with_compute(
        &root,
        &spec,
        Action::Retry,
        observe,
        ComputeContext::cpu(2, 4096).unwrap(),
    )
    .unwrap();
    while session.run().sweeps_done() < 4 {
        session.step().unwrap();
    }
    session.controller = vec![4, 2];
    session.commit().unwrap();
    drop(session);
    let pool = ComputeContext::cpu(3, 8192).unwrap();
    let mut restored =
        Session::open_with_compute(&root, &spec, Action::Resume, observe, pool.clone()).unwrap();
    assert_eq!(restored.controller, [4, 2]);
    assert_eq!(restored.run().sweeps_done(), 4);
    let guard = pool.reserve_bytes(32).unwrap();
    assert_eq!(
        restored.run().context().compute_context().reserved_bytes(),
        32
    );
    drop(guard);
    while !restored.run().is_complete() {
        restored.step().unwrap();
    }
    restored.commit().unwrap();
    assert_eq!(inspect(&root, &spec).unwrap().measurements, 12);
    for (generation, threads) in [(1, 2), (2, 3)] {
        let path = spec.directory(&root).join(format!("{generation:020}"));
        let parts = archive::read(&path).unwrap();
        let plan = parts[0]
            .results
            .attribute("compute_execution_plan")
            .unwrap();
        assert_eq!(plan["threads"], threads);
        assert_eq!(plan["sweep_order"], "sequential");
    }
    std::fs::remove_dir_all(root).unwrap();
}
