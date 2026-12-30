use carlo_rs::job::grid::{Budget, GridTask, TaskGrid};
use carlo_rs::job::resume::{Action, Boundary, Failure};
use carlo_rs::job::slurm::{preview, Resources};
use carlo_rs::output::archive::Stream;
use std::process::Command;

const RES: Resources = Resources {
    cpus: 2,
    memory_mib: 512,
    minutes: 15,
    parallelism: 2,
};

fn tasks() -> Vec<GridTask> {
    let budget = Budget {
        sweeps: 8,
        thermalization: 2,
        binsize: 1,
    };
    let grid = TaskGrid::new("ising", 17, 2, 2, budget);
    grid.plan().unwrap().iter().collect()
}

fn missing(t: &GridTask) -> Failure {
    Failure {
        stream: Stream {
            task_id: t.task_id,
            chain: t.chain,
            replica: t.replica,
            base_seed: t.base_seed,
        },
        last: None,
        action: Some(Action::Retry),
        reason: "no checkpoint".into(),
    }
}

#[test]
fn single_gpu_serializes_retries_without_overriding_scheduler_binding() {
    use carlo_rs::job::slurm::preview_single_gpu;
    let tasks = tasks();
    let failures = [missing(&tasks[3]), missing(&tasks[0])];
    let cmd = |i: usize, _: &GridTask, _: Action| vec!["worker".to_owned(), i.to_string()];
    let cpu = preview(&tasks, Some(&failures), RES, 10, cmd).unwrap();
    assert_eq!(cpu.estimated_ms, 100);
    let cpu_script = cpu.script.unwrap();
    assert!(!cpu_script.contains("--gres"));
    for partition in [None, Some("a40_lab-1")] {
        let plan = preview_single_gpu(&tasks, Some(&failures), RES, 10, partition, cmd).unwrap();
        assert_eq!(plan.indices, [0, 3]);
        assert_eq!(plan.estimated_ms, 200);
        let mut directives = "#SBATCH --gres=gpu:1\n".to_owned();
        if let Some(name) = partition {
            directives.push_str(&format!("#SBATCH --partition={name}\n"));
        }
        let expected = cpu_script
            .replace("0,3%2", "0,3%1")
            .replace("set -eu", &format!("{directives}set -eu"));
        assert_eq!(plan.script.unwrap(), expected);
    }
    for invalid in ["", "-gpu", "a,b", "a b", "a\n#SBATCH --gres=gpu:2"] {
        assert!(preview_single_gpu(&tasks, None, RES, 1, Some(invalid), cmd).is_err());
    }
    assert!(preview_single_gpu(
        &tasks,
        None,
        Resources {
            parallelism: 0,
            ..RES
        },
        1,
        None,
        cmd
    )
    .is_err());
}

#[test]
fn sparse_retries_keep_original_coordinates_and_subtract_progress() {
    let tasks = tasks();
    let mut partial = missing(&tasks[3]);
    partial.action = Some(Action::Resume);
    partial.last = Some(Boundary {
        generation: 1,
        sweeps: 5,
        measurements: 3,
        target: 8,
    });
    let mut blocked = missing(&tasks[2]);
    blocked.action = None;
    let failed = [partial, blocked, missing(&tasks[1])];
    let p = preview(&tasks, Some(&failed), RES, 20, |i, t, action| {
        assert_eq!(t, &tasks[i]);
        vec!["research".into(), format!("{action:?}"), i.to_string()]
    })
    .unwrap();
    assert_eq!(p.indices, [1, 3]);
    assert_eq!(p.blocked, [2]);
    assert_eq!(p.remaining_sweeps, 15);
    assert_eq!(p.estimated_ms, 200);
    let script = p.script.unwrap();
    for line in [
        "#SBATCH --array=1,3%2",
        "#SBATCH --cpus-per-task=2",
        "#SBATCH --mem=512M",
        "#SBATCH --time=15",
        "1) exec 'research' 'Retry' '1' ;;",
        "3) exec 'research' 'Resume' '3' ;;",
    ] {
        assert!(script.contains(line), "{script}");
    }
    let done = preview(&tasks, Some(&[]), RES, 20, |_, _, _| unreachable!()).unwrap();
    assert!(done.script.is_none());
    assert_eq!(done.estimated_ms, 0);
}

#[test]
fn extension_charges_only_new_measurements() {
    let tasks = tasks();
    let mut f = missing(&tasks[2]);
    f.action = Some(Action::Extend);
    f.last = Some(Boundary {
        generation: 1,
        sweeps: 8,
        measurements: 6,
        target: 6,
    });
    let p = preview(&tasks, Some(&[f]), RES, 10, |_, _, action| {
        assert_eq!(action, Action::Extend);
        vec!["worker".into()]
    })
    .unwrap();
    assert_eq!(p.indices, [2]);
    assert_eq!(p.remaining_sweeps, 2);
    assert_eq!(p.estimated_ms, 20);
}

#[test]
fn invalid_manifests_and_resources_are_rejected() {
    let mut tasks = tasks();
    let cmd = |_: usize, _: &GridTask, _: Action| vec!["worker".to_owned()];
    let mut stale = missing(&tasks[0]);
    stale.stream.base_seed += 1;
    assert!(preview(&tasks, Some(&[stale]), RES, 1, cmd).is_err());
    let duplicates = [missing(&tasks[0]), missing(&tasks[0])];
    assert!(preview(&tasks, Some(&duplicates), RES, 1, cmd).is_err());
    let mut invalid = missing(&tasks[0]);
    invalid.action = Some(Action::Resume);
    assert!(preview(&tasks, Some(&[invalid]), RES, 1, cmd).is_err());
    let zero = Resources { cpus: 0, ..RES };
    assert!(preview(&tasks, None, zero, 1, cmd).is_err());
    assert!(preview(&tasks, None, RES, u64::MAX, cmd).is_err());
    for arg in ["bad\0path", "x\n#SBATCH --exclusive", "bad\rpath"] {
        assert!(preview(&tasks, None, RES, 1, |_, _, _| vec![
            "worker".into(),
            arg.into()
        ])
        .is_err());
    }
    tasks[1] = tasks[0].clone();
    tasks[1].base_seed += 1;
    assert!(preview(&tasks, None, RES, 1, cmd).is_err());
}

#[test]
#[cfg(unix)]
fn shell_preserves_literal_paths_and_rejects_unknown_indices() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("print ' $(touch injected)");
    std::os::unix::fs::symlink("/usr/bin/printf", &path).unwrap();
    let arg = "a' \"; touch injected; # $(touch injected) `touch injected` $HOME";
    let p = preview(&tasks(), None, RES, 10, |i, _, _| {
        vec![
            path.to_str().unwrap().into(),
            "%s:%s".into(),
            i.to_string(),
            arg.into(),
        ]
    })
    .unwrap();
    assert_eq!(p.estimated_ms, 200);
    let script = p.script.unwrap();
    let run = |id: &str| {
        Command::new("sh")
            .current_dir(tmp.path())
            .env("SLURM_ARRAY_TASK_ID", id)
            .args(["-c", &script])
            .output()
            .unwrap()
    };
    let out = run("2");
    assert!(out.status.success());
    assert_eq!(out.stdout, format!("2:{arg}").as_bytes());
    for bad in ["", "4", "-1", "2; touch injected"] {
        assert!(!run(bad).status.success());
    }
    assert!(!tmp.path().join("injected").exists());
}
