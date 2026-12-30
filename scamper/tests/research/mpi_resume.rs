//! Default-feature consumer of the logical streams used across MPI ranks.
//! The actual MPI launches live in Carlo.rs/tests/upgrade_h02.rs.

use scamper::carlo_rs::job::resume::{inspect, Action, Session, Spec};
use scamper::carlo_rs::output::archive::{self, Observable, Stream};
use scamper::carlo_rs::{Backend, Params, RayonBackend, RngStreamKey};
use scamper::cmc_rs::{ClassicalMC, HeatBathCore, IsingModel};
use std::sync::Mutex;

type Chain = ClassicalMC<IsingModel, HeatBathCore>;

fn energy(chain: &Chain) -> f64 {
    chain.system.energy
}

pub fn run(root: &std::path::Path) -> crate::Fallible<()> {
    let root = root.join("mpi_resume");
    let mut params = Params::new();
    params.set("lattice_type", "chain");
    params.set("L", 4_usize);
    params.set("pbc", true);
    params.set("J", 1.0);
    params.set("beta", 0.5);
    params.set("initial_state", "cold");
    let seed = 20261229;
    let tasks = 7;
    let mut reference = Vec::new();
    for task_id in 0..tasks {
        let spec = Spec {
            stream: Stream {
                task_id: task_id as u64,
                chain: 7,
                replica: 3,
                base_seed: seed,
            },
            params: params.clone(),
            schema: "ising/heat-bath/v1/np=2".into(),
            thermalization: 4,
            target: 16,
            name: "Energy".into(),
            observable: Observable {
                unit: "J".into(),
                normalization: "total".into(),
            },
        };
        let key = RngStreamKey::new(seed)
            .with_task(task_id as u64)
            .with_chain(7)
            .with_replica(3);
        assert_eq!(spec.seed(), key.seed());
        let mut full = Session::open(&root, &spec, Action::Retry, energy)?;
        let mut values = Vec::new();
        while !full.run().is_complete() {
            if let Some((_, value)) = full.step()? {
                values.push(value);
            }
        }
        let mut prefix = Session::open(&root, &spec, Action::Retry, energy)?;
        for _ in 0..10 {
            prefix.step()?;
        }
        prefix.commit()?;
        prefix.step()?;
        drop(prefix.prepare()?);
        drop(prefix);
        let mut resized = spec.clone();
        resized.schema = "ising/heat-bath/v1/np=4".into();
        let err = Session::open(&root, &resized, Action::Resume, energy)
            .err()
            .expect("topology change accepted");
        assert!(err.to_string().contains("incompatible checkpoint"));
        reference.push((spec, values, full.run().context().rng.clone()));
    }

    let seen = Mutex::new(Vec::new());
    RayonBackend::default().spawn_tasks(tasks, seed, |id, _| {
        let (spec, expected, rng) = &reference[id];
        let mut job = Session::open(&root, spec, Action::Resume, energy).unwrap();
        assert_eq!(job.run().sweep_count(), 10);
        while !job.run().is_complete() {
            job.step().unwrap();
        }
        assert_eq!(&job.run().context().rng, rng);
        job.commit().unwrap();
        assert_eq!(inspect(&root, spec).unwrap().measurements, 16);
        let mut values = Vec::new();
        for (generation, range) in [(1, 4..10), (2, 10..20)] {
            let dir = spec.directory(&root).join(format!("{generation:020}"));
            let rows = archive::read(&dir).unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].stream, spec.stream);
            assert_eq!(rows[0].range, range);
            values.extend_from_slice(&rows[0].samples[&spec.name]);
        }
        assert_eq!(&values, expected);
        seen.lock().unwrap().push(id);
    });
    let mut seen = seen.into_inner().unwrap();
    seen.sort_unstable();
    assert!(seen.into_iter().eq(0..tasks));
    println!("mpi_resume serial_to_rayon tasks={tasks} samples=112 rng=equal resize=rejected");
    Ok(())
}
