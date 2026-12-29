//! Run via `mpiexec -n 2 .../r0_mpi steady|cdet JOB_DIR pause|finish`.
//! Repeat pause to observe the committed sweep counter advance across launches.
#[cfg(all(feature = "hdf5", feature = "mpi"))]
fn main() {
    use carlo_rs::{run_distributed, DistributedConfig, Params, RunConfig, TaskSpec};
    use qmc_rs::{diagrammatic::CdetPolaron, steady::SteadyTwoLevel};
    use rand_xoshiro::Xoshiro256PlusPlus as Rng;
    let args = std::env::args().collect::<Vec<_>>();
    // Optional last argument sets the group size for rank-local failure tests.
    assert!((4..=5).contains(&args.len()));
    let ranks_per_run = args.get(4).map_or(1, |n| n.parse().unwrap());
    let pause = match args[3].as_str() {
        "pause" => true,
        "finish" => false,
        _ => panic!("expected pause or finish"),
    };
    let mut params = Params::new();
    let (target, poll) = match args[1].as_str() {
        "steady" => (65536, 4011),
        "cdet" => {
            params.set("sites", 4);
            params.set("t_c", 0.5);
            params.set("t_d", 0.3);
            params.set("eps_d", 0.2);
            params.set("U", 0.4);
            params.set("beta", 2.0);
            params.set("secondary_stride", 5);
            (512, 39)
        }
        _ => panic!("expected steady or cdet"),
    };
    let config = DistributedConfig {
        run_config: RunConfig {
            base_seed: 20261226,
            thermalization_sweeps: 16,
            measurement_sweeps: target,
            binsize: 16,
            progress_interval: poll,
            checkpoint_interval: 0,
        },
        ranks_per_run,
        run_time: pause.then_some(std::time::Duration::ZERO),
        checkpoint_time: None,
        job_dir: args[2].clone().into(),
        tasks: vec![TaskSpec {
            id: 3,
            target_sweeps: target,
            thermalization: 16,
            params,
        }],
    };
    let results = if args[1] == "steady" {
        run_distributed::<SteadyTwoLevel, Rng>(config)
    } else {
        run_distributed::<CdetPolaron, Rng>(config)
    }
    .unwrap();
    if !pause {
        for result in results {
            for (name, e) in result.estimates() {
                if !name.starts_with("_ll_") {
                    println!(
                        "{name} {:016x} {:016x} {}",
                        e.mean.to_bits(),
                        e.stderr.to_bits(),
                        e.n_bins
                    );
                }
            }
        }
    }
}

#[cfg(not(all(feature = "hdf5", feature = "mpi")))]
fn main() {
    eprintln!("r0_mpi requires --features mpi,hdf5");
}
