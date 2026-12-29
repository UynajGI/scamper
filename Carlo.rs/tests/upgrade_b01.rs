use carlo_rs::job::grid::{Budget, GridTask, TaskGrid, Value};
use carlo_rs::job::TaskMaker;
use carlo_rs::{RngPhase, RngStreamKey};
use std::collections::{BTreeMap, HashSet};
use Value::{Float, Int};

const BUDGET: Budget = Budget {
    sweeps: 1000,
    thermalization: 100,
    binsize: 10,
};

fn scan(solver: &str, temperatures: &[f64], chains: usize, reverse: bool) -> TaskGrid {
    let mut grid = TaskGrid::new(solver, 42, chains, 1, BUDGET);
    let temps = temperatures.iter().copied().map(Float);
    if reverse {
        grid.axis("T", "K", temps).unwrap();
        grid.axis("L", "", [Int(8), Int(4)]).unwrap();
    } else {
        grid.axis("L", "", [Int(4), Int(8)]).unwrap();
        grid.axis("T", "K", temps).unwrap();
    }
    grid.fixed("J", "K", Float(1.0)).unwrap();
    grid.derived("beta", "1/K", |p| match p["T"].value {
        Float(t) if t > 0.0 => Ok(Float(1.0 / t)),
        _ => Err("expected positive T".into()),
    })
    .unwrap();
    grid
}

#[test]
fn preview_and_stream_agree_for_both_solvers() {
    let mut seeds = HashSet::new();
    for solver in ["cmc", "qmc"] {
        let mut grid = scan(solver, &[1.0, 2.0, 4.0], 4, false);
        let plan = grid.plan().unwrap();
        assert_eq!(plan.len(), 24);
        let tasks: Vec<_> = plan.iter().collect();
        assert_eq!(tasks.len(), 24);
        assert_eq!(plan.preview(3), tasks[..3]);
        assert!(plan.preview(0).is_empty());
        let mut names = HashSet::new();
        for task in &tasks {
            assert_eq!(task.solver, solver);
            assert_eq!(task.params["T"].unit, "K");
            assert_eq!(task.params["J"].value, Float(1.0));
            let info = task.task_info().unwrap();
            assert!(names.insert(info.name().to_owned()));
            assert_eq!(info.get::<u64>("sweeps"), Some(1000));
            assert_eq!(info.get::<u64>("thermalization"), Some(100));
            assert_eq!(info.get::<u64>("binsize"), Some(10));
            let t = info.get::<f64>("T").unwrap();
            assert_eq!(task.params["beta"].value, Float(1.0 / t));
            assert!(seeds.insert(task.stream_key().seed()));
        }
        grid.constrain(|p| !(p["L"].value == Int(8) && p["beta"].value == Float(0.5)));
        let filtered = grid.plan().unwrap();
        assert_eq!(filtered.len(), 20);
        let expected: Vec<_> = tasks
            .into_iter()
            .filter(|t| !(t.params["L"].value == Int(8) && t.params["T"].value == Float(2.0)))
            .collect();
        assert_eq!(filtered.preview(100), expected);
    }
}

fn coordinates(task: &GridTask) -> (i64, u64, u64, u64) {
    let (Int(l), Float(t)) = (&task.params["L"].value, &task.params["T"].value) else {
        panic!("invalid scan types");
    };
    (*l, t.to_bits(), task.chain, task.replica)
}

#[test]
fn b03_reorder_batch_append_and_schedule_by_logical_coordinates() {
    let grid = scan("cmc", &[1.0, 2.0, 4.0], 4, false);
    let original: BTreeMap<_, _> = grid
        .plan()
        .unwrap()
        .iter()
        .map(|task| (coordinates(&task), task.stream_key()))
        .collect();
    assert_eq!(original.len(), 24);
    for temps in [&[4.0, 2.0, 1.0][..], &[3.0, 1.0, 4.0, 2.0]] {
        let expanded = scan("cmc", temps, 6, true);
        let tasks = expanded.plan().unwrap().preview(48);
        let mut matched = 0;
        for batch in tasks.rchunks(7) {
            std::thread::scope(|scope| {
                for task in batch {
                    if let Some(key) = original.get(&coordinates(task)) {
                        matched += 1;
                        scope.spawn(move || {
                            assert_eq!(task.stream_key(), *key);
                            assert_eq!(
                                task.stream_key().with_phase(RngPhase::Measurement).seed(),
                                RngStreamKey::new(42)
                                    .with_task(task.task_id)
                                    .with_chain(task.chain)
                                    .with_replica(task.replica)
                                    .with_phase(RngPhase::Measurement)
                                    .seed()
                            );
                        });
                    }
                }
            });
        }
        assert_eq!(matched, 24);
    }
}

#[test]
fn identity_includes_types_and_units_but_excludes_budget_and_stream_coordinates() {
    let mut grid = TaskGrid::new("cmc", 42, 2, 2, BUDGET);
    grid.fixed("x", "K", Int(1)).unwrap();
    let tasks = grid.plan().unwrap().preview(4);
    let id = tasks[0].task_id;
    let mut keys = HashSet::new();
    for t in tasks {
        assert_eq!(t.task_id, id);
        assert!(keys.insert(t.stream_key()));
    }
    assert_eq!(keys.len(), 4);
    for (unit, value, same) in [
        ("K", Int(1), true),
        ("", Int(1), false),
        ("K", Float(1.0), false),
    ] {
        let budget = Budget {
            sweeps: 2000,
            ..BUDGET
        };
        let mut other = TaskGrid::new("cmc", 99, 1, 1, budget);
        other.fixed("x", unit, value).unwrap();
        assert_eq!(other.plan().unwrap().preview(1)[0].task_id == id, same);
    }
}

#[test]
fn rejects_invalid_fields_and_late_errors_before_dispatch() {
    let mut grid = TaskGrid::new("cmc", 0, 1, 1, BUDGET);
    assert!(grid.axis("x", "", []).is_err());
    assert!(grid.axis("x", "", [Int(1), Float(2.0)]).is_err());
    assert!(grid.axis("x", "", [Float(-0.0), Float(0.0)]).is_err());
    assert!(grid.fixed("x", "", Float(f64::NAN)).is_err());
    assert!(grid.fixed(" ", "", Int(1)).is_err());
    assert!(grid.fixed("sweeps", "", Int(1)).is_err());
    grid.fixed("x", "", Int(1)).unwrap();
    assert!(grid.axis("x", "", [Int(1)]).is_err());
    assert!(grid.derived("x", "", |_| Ok(Int(1))).is_err());
    for (solver, chains, replicas) in [("", 1, 1), ("a", 0, 1), ("a", 1, 0), ("a", usize::MAX, 2)] {
        assert!(TaskGrid::new(solver, 0, chains, replicas, BUDGET)
            .plan()
            .is_err());
    }
    let budget = Budget {
        binsize: 0,
        ..BUDGET
    };
    assert!(TaskGrid::new("a", 0, 1, 1, budget).plan().is_err());
    assert!(scan("cmc", &[1.0, 2.0], usize::MAX, false).plan().is_err());
    let invalid = scan("cmc", &[1.0, 0.0], 1, false);
    let err = invalid.plan().err().unwrap().to_string();
    assert!(err.contains("beta") && err.contains("positive T"));
}

#[test]
fn preview_does_not_expand_the_chain_count() {
    let mut grid = TaskGrid::new("cmc", 42, usize::MAX, 1, BUDGET);
    grid.fixed("L", "", Int(4)).unwrap();
    let plan = grid.plan().unwrap();
    assert_eq!(plan.len(), usize::MAX);
    let first = plan.preview(2);
    assert_eq!((first[0].chain, first[1].chain), (0, 1));
    assert!(std::sync::Arc::ptr_eq(&first[0].params, &first[1].params));
    grid.constrain(|_| false);
    assert!(grid.plan().unwrap().is_empty());
}

#[test]
fn legacy_task_maker_still_snapshots_parameters() {
    let mut maker = TaskMaker::new();
    assert!(maker.task().is_err());
    maker
        .set("sweeps", "50")
        .set("thermalization", "0")
        .set("binsize", "5");
    maker.set("L", "4").task().unwrap();
    assert_eq!(maker.current_task_name(), "task0002");
    maker.set("L", "8").task().unwrap();
    let tasks = maker.make_tasks();
    assert_eq!(tasks[0].name(), "task0001");
    assert_eq!(tasks[0].get::<usize>("L"), Some(4));
    assert_eq!(tasks[1].get::<usize>("L"), Some(8));
}

#[test]
#[ignore = "resource measurement only, run alone with --ignored --nocapture"]
fn plan_320000_without_running_solvers() {
    let mut grid = TaskGrid::new("cmc", 42, 4, 1, BUDGET);
    grid.axis("L", "", (1..=200).map(Int)).unwrap();
    grid.axis("T", "K", (1..=400).map(|i| Float(f64::from(i) / 100.0)))
        .unwrap();
    let plan = grid.plan().unwrap();
    assert_eq!(plan.len(), 320_000);
    let mut count = 0;
    for task in plan.iter() {
        std::hint::black_box(task);
        count += 1;
    }
    assert_eq!(count, 320_000);
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let peak = status.lines().find(|s| s.starts_with("VmHWM:")).unwrap();
        eprintln!("tasks={count} {peak}");
    }
}
