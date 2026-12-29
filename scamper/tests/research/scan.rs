use std::collections::HashSet;
use std::path::Path;
use std::thread;

use scamper::carlo_rs::job::grid::{Budget, GridTask, TaskGrid, Value};
use scamper::carlo_rs::output::archive::Segment;
use scamper::carlo_rs::{Params, RayonBackend, RngStreamKey, RunConfig, Scheduler};
use scamper::cmc_rs::{ClassicalMC, HeatBathCore, IsingModel};
use scamper::qmc_rs::lattice::sse::SseTfim;

use crate::{archive, Fallible};

const BUDGET: Budget = Budget {
    thermalization: 32,
    sweeps: 128,
    binsize: 8,
};
const TEMPERATURES: [f64; 4] = [1.0, 2.0, 4.0, 8.0];

fn plan(solver: &str, temperatures: &[f64], chains: usize) -> Fallible<Vec<GridTask>> {
    use Value::{Bool, Float, Int, Text};
    let mut grid = TaskGrid::new(solver, 122903, chains, 1, BUDGET);
    grid.axis("L", "sites", [Int(4), Int(8)])?;
    grid.axis("T", "K", temperatures.iter().copied().map(Float))?;
    grid.derived("beta", "1/K", |p| match p["T"].value {
        Float(t) if t > 0.0 => Ok(Float(t.recip())),
        _ => Err("expected positive temperature".into()),
    })?;
    grid.fixed("J", "K", Float(1.0))?;
    grid.fixed("pbc", "", Bool(true))?;
    match solver {
        "cmc" => {
            grid.fixed("lattice_type", "", Text("chain".into()))?;
            grid.fixed("initial_state", "", Text("cold".into()))?;
        }
        "sse" => {
            grid.fixed("topology", "", Text("chain".into()))?;
            grid.fixed("h", "K", Float(0.0))?;
            grid.fixed("slices", "", Int(64))?;
        }
        _ => return Err(format!("unknown solver {solver}").into()),
    }
    let tasks: Vec<_> = grid.plan()?.iter().collect();
    let mut seeds = HashSet::new();
    for task in &tasks {
        let key = RngStreamKey::new(task.base_seed)
            .with_task(task.task_id)
            .with_chain(task.chain)
            .with_replica(task.replica);
        if task.stream_key() != key || !seeds.insert(key.seed()) {
            return Err(format!("invalid or duplicate stream {key:?}").into());
        }
    }
    if tasks.len() != 2 * temperatures.len() * chains {
        return Err(format!("incomplete {solver} grid").into());
    }
    Ok(tasks)
}

fn solve(task: &GridTask) -> Fallible<Segment> {
    let info = task.task_info()?;
    let mut params = Params::new();
    for name in task.params.keys().filter(|k| *k != "T") {
        params.set(name, &info.params()[name]);
    }
    let config = RunConfig {
        thermalization_sweeps: task.budget.thermalization,
        measurement_sweeps: task.budget.sweeps,
        binsize: task.budget.binsize.try_into()?,
        base_seed: task.stream_key().seed(),
        progress_interval: 0,
        checkpoint_interval: 0,
    };
    let scheduler = Scheduler::new(RayonBackend::new(1), config);
    let (name, results) = match task.solver.as_str() {
        "cmc" => (
            "Energy",
            scheduler.try_run_one::<ClassicalMC<IsingModel, HeatBathCore>>(&params)?,
        ),
        "sse" => ("SseEnergy", scheduler.try_run_one::<SseTfim>(&params)?),
        _ => return Err("unknown solver".into()),
    };
    archive::energy(task, name, results)
}

// try_run_one executes on its caller. Scope real workers around independent chains.
fn execute(tasks: &[GridTask], workers: usize, batch: usize) -> Fallible<Vec<Segment>> {
    let mut records = Vec::with_capacity(tasks.len());
    for group in tasks.chunks(batch) {
        thread::scope(|scope| -> Fallible<()> {
            let mut handles = Vec::new();
            for chunk in group.chunks(group.len().div_ceil(workers)) {
                handles.push(scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|task| solve(task).map_err(|e| format!("{task:?}: {e}")))
                        .collect::<Result<Vec<_>, String>>()
                }));
            }
            for handle in handles {
                records.extend(handle.join().map_err(|_| "scan worker panicked")??);
            }
            Ok(())
        })?;
    }
    records.sort_by_key(|s| (s.stream.task_id, s.stream.chain, s.stream.replica));
    Ok(records)
}

pub fn run(root: &Path) -> Fallible<()> {
    for solver in ["cmc", "sse"] {
        let dir = root.join(solver);
        let mut tasks = plan(solver, &TEMPERATURES[..3], 4)?;
        let mut records = execute(&tasks, 1, 24)?;
        archive::compare(&records, &execute(&tasks, 4, 24)?)?;
        tasks.reverse();
        archive::compare(&records, &execute(&tasks, 1, 24)?)?;
        archive::compare(&records, &execute(&tasks, 3, 7)?)?;
        archive::publish(&dir, &mut records, 0)?;
        let baseline = records.len();
        let mut counts = Vec::new();
        for chains in [4, 5] {
            let expanded = plan(solver, &TEMPERATURES, chains)?;
            let (old, new): (Vec<_>, Vec<_>) =
                expanded.iter().cloned().partition(|t| tasks.contains(t));
            archive::compare(&records, &execute(&old, 2, 7)?)?;
            let start = records.len();
            records.extend(execute(&new, 2, 7)?);
            archive::publish(&dir, &mut records, start)?;
            counts.push(records.len());
            tasks = expanded;
        }
        let offline = archive::reject_conflict(&dir, &records)?;
        println!(
            "scan solver={solver} baseline={baseline} temperature={} chains={} offline={offline} conflict=rejected",
            counts[0], counts[1]
        );
    }
    Ok(())
}
