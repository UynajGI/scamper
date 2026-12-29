#![cfg(all(feature = "mpi", feature = "hdf5"))]

use carlo_rs::{
    run_distributed, CarloError, Context, DistributedConfig, FromParams, MonteCarlo, Params, Run,
    RunConfig, RunId, RunPhase, TaskId, TaskSpec,
};
use mpi::traits::*;
use rand_xoshiro::Xoshiro256PlusPlus as Stream;
use std::{env, fs, path::Path, process::Command};

struct Counter {
    step: u64,
    fault: String,
    failed: bool,
}

impl FromParams for Counter {
    fn from_params(_: &Params, _: &mut Stream) -> Result<Self, CarloError> {
        let world = mpi::topology::SimpleCommunicator::world();
        let fault = if world.rank() == world.size() - 1 {
            env::var("CARLO_FAULT").unwrap()
        } else {
            String::new()
        };
        Ok(Self {
            step: 0,
            fault,
            failed: false,
        })
    }
}

impl MonteCarlo for Counter {
    type Rng = Stream;
    fn sweep(&mut self, _: &mut Context<Stream>) {
        self.step += 1;
        self.failed |= matches!(
            (self.fault.as_str(), self.step),
            ("first", 1) | ("middle", 7)
        );
    }
    fn measure(&mut self, ctx: &mut Context<Stream>) {
        ctx.measure(
            "count",
            if self.fault == "wire" && self.step == 12 {
                f64::NAN
            } else {
                self.step as f64
            },
        );
        self.failed |= self.fault == "measure" && self.step == 7;
    }
    fn measure_with_comm(
        &mut self,
        ctx: &mut Context<Stream>,
        comm: &mpi::topology::SimpleCommunicator,
    ) {
        // A peer that enters measurement after a failed sweep would hang here.
        comm.barrier();
        self.measure(ctx);
    }
    fn on_phase_start(&mut self, phase: RunPhase, _: &mut Context<Stream>) {
        self.failed |= self.fault == "finish" && phase == RunPhase::Finished;
    }
    fn check_runtime(&self) -> Result<(), CarloError> {
        if self.failed {
            return Err(CarloError::InvalidConfig {
                field: "counter".into(),
                reason: format!("injected {} at {}", self.fault, self.step),
            });
        }
        Ok(())
    }
    fn checkpoint_schema() -> Option<&'static str> {
        Some("mpi-counter/v1")
    }
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        Ok(self.step.to_le_bytes().to_vec())
    }
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        self.step = u64::from_le_bytes(bytes.try_into().unwrap());
        // mpiexec can interleave fragments of stderr from different ranks.
        let rank = mpi::topology::SimpleCommunicator::world().rank();
        let dir = env::var_os("CARLO_RESTORES").unwrap();
        let record = Path::new(&dir).join(rank.to_string());
        fs::File::create_new(&record).unwrap();
        fs::write(record, bytes).unwrap();
        Ok(())
    }
}

fn check_progress() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    assert_eq!(world.size(), 2);
    let config = RunConfig {
        thermalization_sweeps: 2,
        measurement_sweeps: 10,
        binsize: 2,
        ..Default::default()
    };
    for source in 0..2 {
        for (kind, done) in [("first", 0_u64), ("middle", 6), ("measure", 6)] {
            let mut run = Run::<Counter, Stream>::new(
                &Params::new(),
                TaskId::new(1),
                RunId::new(1),
                &config,
                123,
            )
            .unwrap();
            run.mc_mut().fault = if world.rank() == source {
                kind.into()
            } else {
                String::new()
            };
            for _ in 0..done {
                run.try_step_with_comm(&world).unwrap();
            }
            let error = run.try_step_with_comm(&world).unwrap_err();
            assert!(error.to_string().contains(kind));
            let expected = (done, done.saturating_sub(2));
            assert_eq!((run.sweep_count(), run.sweeps_done()), expected);
            assert_eq!(run.step_with_comm(&world), 0);
            assert_eq!((run.sweep_count(), run.sweeps_done()), expected);
        }
    }
    eprintln!("rank rejected all six invalid steps");
}

#[test]
#[ignore = "launched by distributed_errors"]
fn mpi_child() {
    let workers = env::var("CARLO_WORKERS").unwrap().parse().unwrap();
    let fault = env::var("CARLO_FAULT").unwrap();
    if fault == "progress" {
        return check_progress();
    }
    let config = DistributedConfig {
        ranks_per_run: workers,
        job_dir: env::var_os("CARLO_JOB").unwrap().into(),
        run_config: RunConfig {
            binsize: 2,
            progress_interval: 1,
            checkpoint_interval: 4,
            base_seed: 123,
            ..Default::default()
        },
        tasks: vec![TaskSpec {
            id: 1,
            target_sweeps: if fault == "controller" { 11 } else { 10 },
            thermalization: 2,
            params: Params::new(),
        }],
        ..Default::default()
    };
    let outcome = run_distributed::<Counter, Stream>(config);
    if fault == "none" {
        let results = outcome.unwrap();
        if !results.is_empty() {
            let count = results[0].get("count").unwrap();
            assert_eq!((count.mean, count.n_bins), (7.5, 5));
            eprintln!("controller complete");
        }
    } else {
        let message = outcome.expect_err("rank returned success").to_string();
        eprintln!("rank rejected {message}");
        let expected = match fault.as_str() {
            "controller" => "target changed",
            "wire" => "invalid worker report",
            "first" => "injected first at 1",
            "middle" => "injected middle at 7",
            "measure" => "injected measure at 7",
            "finish" => "injected finish at 12",
            _ => unreachable!(),
        };
        assert!(message.contains(expected));
    }
}

fn launch(job: &Path, workers: usize, fault: &str) -> Vec<u64> {
    let restores = tempfile::tempdir().unwrap();
    let output = Command::new("timeout")
        .args([
            "-k",
            "5s",
            "25s",
            "mpiexec",
            "-n",
            &(workers + 1).to_string(),
        ])
        .arg(env::current_exe().unwrap())
        .args(["--exact", "mpi_child", "--ignored", "--nocapture"])
        .env("CARLO_JOB", job)
        .env("CARLO_RESTORES", restores.path())
        .env("CARLO_WORKERS", workers.to_string())
        .env("CARLO_FAULT", fault)
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&output.stderr);
    eprintln!("workers={workers} {fault} {}\n{log}", output.status);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stdout)
    );
    if fault == "none" {
        assert_eq!(log.matches("controller complete").count(), 1);
    } else {
        assert_eq!(log.matches("rank rejected").count(), workers + 1);
    }
    fs::read_dir(restores.path())
        .unwrap()
        .map(|entry| {
            let entry = entry.unwrap();
            let rank: usize = entry.file_name().into_string().unwrap().parse().unwrap();
            assert!((1..=workers).contains(&rank));
            u64::from_le_bytes(fs::read(entry.path()).unwrap().try_into().unwrap())
        })
        .collect()
}

#[test]
#[ignore = "requires mpiexec and GNU timeout"]
fn distributed_errors() {
    launch(tempfile::tempdir().unwrap().path(), 1, "progress");
    for workers in [1, 2] {
        let job = tempfile::tempdir().unwrap();
        let dir = job.path().join("task_0001/run0001");
        let result = dir.join("result.json");
        let marker = dir.join("mpi-checkpoint.json");
        let snapshot = || {
            let mut files = std::collections::BTreeMap::new();
            for entry in fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                files.insert(path.clone(), fs::read(path).unwrap());
            }
            files
        };
        launch(job.path(), workers, "first");
        assert_eq!(snapshot().len(), 1);
        assert!(!result.exists());
        launch(job.path(), workers, "middle");
        assert!(!result.exists());
        let saved = snapshot();
        assert_eq!(saved.len(), workers + 2);
        let commit: serde_json::Value = serde_json::from_slice(&saved[&marker]).unwrap();
        assert_eq!(commit["sweep_count"], 4);
        assert_eq!(commit["measurement_sweeps_done"], 2);
        launch(job.path(), workers, "controller");
        assert_eq!(snapshot(), saved);
        assert_eq!(launch(job.path(), workers, "measure"), vec![4; workers]);
        assert_eq!(snapshot(), saved);
        launch(job.path(), workers, "finish");
        assert!(!result.exists());
        assert!(marker.exists());
        if workers == 1 {
            let before = snapshot();
            launch(job.path(), workers, "wire");
            assert_eq!(snapshot(), before);
        }
        assert_eq!(launch(job.path(), workers, "none"), vec![8; workers]);
        assert!(result.exists());
        assert_eq!(snapshot().len(), 2);
        launch(tempfile::tempdir().unwrap().path(), workers, "none");
    }
}
