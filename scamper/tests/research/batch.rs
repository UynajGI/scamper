use std::path::Path;
use std::process::Command;

use scamper::carlo_rs::job::grid::{Budget, GridTask, TaskGrid, Value};
use scamper::carlo_rs::job::resume::{failures, inspect, Action, Session, Spec};
use scamper::carlo_rs::job::slurm::{preview, Preview, Resources};
use scamper::carlo_rs::output::archive::{self, Observable, Stream};
use scamper::carlo_rs::Params;
use scamper::cmc_rs::{ClassicalMC, HeatBathCore, IsingModel};

use crate::Fallible;

type Chain = ClassicalMC<IsingModel, HeatBathCore>;

fn spec(task: &GridTask) -> Fallible<Spec> {
    let info = task.task_info()?;
    let mut params = Params::new();
    for key in task.params.keys() {
        params.set(key, &info.params()[key]);
    }
    Ok(Spec {
        stream: Stream {
            task_id: task.task_id,
            chain: task.chain,
            replica: task.replica,
            base_seed: task.base_seed,
        },
        params,
        schema: task.solver.clone(),
        thermalization: task.budget.thermalization,
        target: task.budget.sweeps,
        name: "Energy".into(),
        observable: Observable {
            unit: "J".into(),
            normalization: "total".into(),
        },
    })
}

fn execute(root: &Path, spec: &Spec, action: Action, interrupt: bool) -> Fallible<Vec<f64>> {
    let mut job = Session::<Chain>::open(root, spec, action, |c| c.system.energy)?;
    let mut samples = Vec::new();
    while !job.run().is_complete() {
        if let Some((_, energy)) = job.step()? {
            samples.push(energy);
        }
        if interrupt && samples.len() == 4 {
            job.commit()?;
            return Err("interrupted after checkpoint".into());
        }
    }
    job.commit()?;
    Ok(samples)
}

fn launch(plan: &Preview, inject: bool) -> Fallible<Vec<usize>> {
    let script = plan.script.as_ref().ok_or("empty batch")?;
    let mut failed = Vec::new();
    for group in plan.indices.chunks(RES.parallelism) {
        let mut children = Vec::new();
        for &id in group {
            let child = Command::new("sh")
                .args(["-c", script])
                .env("SLURM_ARRAY_TASK_ID", id.to_string())
                .env("BATCH_INTERRUPT", if inject { "1" } else { "0" })
                .spawn();
            children.push((id, child));
        }
        // Reap every started worker even if a sibling failed to launch.
        let mut error = None;
        for (id, child) in children {
            match child.and_then(|mut child| child.wait()) {
                Ok(status) if status.success() => {}
                Ok(_) => failed.push(id),
                Err(e) => error = Some(e),
            }
        }
        if let Some(e) = error {
            return Err(e.into());
        }
    }
    Ok(failed)
}

const RES: Resources = Resources {
    cpus: 1,
    memory_mib: 256,
    minutes: 10,
    parallelism: 2,
};

pub fn run(root: &std::path::Path) -> crate::Fallible<()> {
    let budget = Budget {
        sweeps: 16,
        thermalization: 4,
        binsize: 1,
    };
    let mut grid = TaskGrid::new("ising-ring/heat-bath/v1", 20261229, 2, 2, budget);
    grid.axis("beta", "1/J", [Value::Float(0.25), Value::Float(0.5)])?;
    grid.fixed("L", "sites", Value::Int(4))?;
    grid.fixed("J", "J", Value::Float(1.0))?;
    grid.fixed("pbc", "", Value::Bool(true))?;
    grid.fixed("lattice_type", "", Value::Text("chain".into()))?;
    grid.fixed("initial_state", "", Value::Text("cold".into()))?;
    let tasks: Vec<_> = grid.plan()?.iter().collect();
    let specs = tasks.iter().map(spec).collect::<Fallible<Vec<_>>>()?;
    let mut args = std::env::args().skip(2);
    if let Some(mode) = args.next() {
        if mode != "worker" {
            return Err("unexpected batch argument".into());
        }
        let dir = args.next().ok_or("missing directory")?;
        let id: usize = args.next().ok_or("missing index")?.parse()?;
        assert_eq!(std::env::var("SLURM_ARRAY_TASK_ID")?, id.to_string());
        let action = match args.next().as_deref() {
            Some("Retry") => Action::Retry,
            Some("Resume") => Action::Resume,
            _ => return Err("unexpected batch action".into()),
        };
        let inject = std::env::var("BATCH_INTERRUPT")? == "1";
        if inject && id == 1 {
            return Err("interrupted before checkpoint".into());
        }
        execute(Path::new(&dir), &specs[id], action, inject && id == 6)?;
        return Ok(());
    }

    let single = root.join("single");
    let array = root.join("array ' $(false)");
    let baseline = specs
        .iter()
        .map(|s| execute(&single, s, Action::Retry, false))
        .collect::<Fallible<Vec<_>>>()?;
    let exe = std::env::current_exe()?;
    let program = exe.to_str().ok_or("non-UTF8 executable")?;
    let dir = array.to_str().ok_or("non-UTF8 output root")?;
    let argv = |i: usize, _: &GridTask, action: Action| {
        vec![
            program.into(),
            "batch".into(),
            "worker".into(),
            dir.into(),
            i.to_string(),
            format!("{action:?}"),
        ]
    };
    let initial = preview(&tasks, None, RES, 1, argv)?;
    assert_eq!(initial.indices, (0..8).collect::<Vec<_>>());
    assert_eq!(launch(&initial, true)?, [1, 6]);
    let failed = failures(&array, &specs);
    let retry = preview(&tasks, Some(&failed), RES, 1, argv)?;
    assert_eq!(retry.indices, [1, 6]);
    assert_eq!(retry.remaining_sweeps, 32);
    assert!(launch(&retry, false)?.is_empty());
    assert!(failures(&array, &specs).is_empty());
    assert_eq!(std::fs::read_dir(&array)?.count(), specs.len());
    for (i, s) in specs.iter().enumerate() {
        let end = inspect(&array, s)?;
        assert_eq!(end.generation, if i == 6 { 2 } else { 1 });
        let mut values = Vec::new();
        for n in 1..=end.generation {
            let path = s.directory(&array).join(format!("{n:020}"));
            for segment in archive::read(&path)? {
                assert_eq!(segment.stream, s.stream);
                values.extend_from_slice(&segment.samples[&s.name]);
            }
        }
        assert_eq!(values, baseline[i]);
    }
    let mut conflict = specs.clone();
    conflict[4].schema.push_str("-changed");
    let failed = failures(&array, &conflict);
    let blocked = preview(&tasks, Some(&failed), RES, 1, argv)?;
    assert_eq!(blocked.blocked, [4]);
    assert!(blocked.script.is_none());
    println!("batch tasks=8 parallelism=2 retry=1 resume=1 conflict=rejected samples=equal");
    Ok(())
}
