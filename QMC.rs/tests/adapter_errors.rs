use carlo_rs::{
    CarloError, Context, FromParams, MonteCarlo, Params, RayonBackend, Run, RunConfig, RunId,
    Scheduler, TaskId,
};
use nalgebra::DMatrix;
use qmc_rs::{
    fermion::auxiliary::{AuxiliaryModel, FieldError, FieldSampler},
    impurity::{fermionic::LocalMatrixTrace, two_particle::carlo::G4Sampler},
    variational::{
        electronic_structure::*,
        kernel::{
            fciqmc::{FockHamiltonian, FockState},
            fock_extensions::{
                mc::{Method as TrialMethod, Trials},
                Sector,
            },
        },
        Positions,
    },
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus as Stream;

fn config() -> RunConfig {
    RunConfig {
        base_seed: 42,
        thermalization_sweeps: 0,
        measurement_sweeps: 4,
        binsize: 1,
        ..Default::default()
    }
}

fn reject<M: MonteCarlo<Rng = Stream>>(
    model: M,
    name: &str,
    prepare: impl FnOnce(&mut Context<Stream>),
) {
    let ctx = Context::new_with_binsize(Stream::seed_from_u64(42), 0, 1);
    let mut run = Run::from_parts(ctx, model, TaskId(0), RunId(0), config());
    #[cfg(feature = "hdf5")]
    let (path, saved) = {
        let path = std::env::temp_dir().join(format!("qmc-{name}-{}.h5", std::process::id()));
        run.write_checkpoint(&path).unwrap();
        let saved = std::fs::read(&path).unwrap();
        (path, saved)
    };
    prepare(run.context_mut());
    let result = run.try_step();
    eprintln!(
        "{name}: {result:?}, progress {:?}",
        (run.sweep_count(), run.sweeps_done())
    );
    #[cfg(feature = "hdf5")]
    {
        assert!(run.mc().checkpoint_bytes().is_err());
        let write = run.write_checkpoint(&path);
        let after = std::fs::read(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert!(write.is_err());
        assert!(saved == after, "{name} checkpoint changed");
    }
    let error = result.unwrap_err().to_string();
    assert!(error.contains(name), "{error}");
    assert_eq!(run.try_run(2).unwrap_err().to_string(), error);
    assert_eq!(run.step(), 0);
    assert_eq!((run.sweep_count(), run.sweeps_done()), (0, 0));
    assert_eq!(run.try_finalize(42).unwrap_err().to_string(), error);
}

struct BadProposal;
impl AuxiliaryModel for BadProposal {
    fn sites(&self) -> usize {
        1
    }
    fn steps(&self) -> usize {
        1
    }
    fn action(&self, _: &[f64]) -> Result<f64, FieldError> {
        Ok(0.)
    }
    fn blocks(&self, _: &[f64], _: usize) -> [DMatrix<f64>; 2] {
        std::array::from_fn(|_| DMatrix::identity(1, 1))
    }
    fn propose(&self, _: &mut [f64], _: &mut Stream) -> f64 {
        f64::NAN
    }
    fn identity(&self) -> String {
        "bad-proposal".into()
    }
}
fn fields() -> FieldSampler<BadProposal> {
    FieldSampler::new(BadProposal, vec![0.], 1).unwrap()
}
#[test]
fn nonfinite_proposal() {
    reject(fields(), "FieldSampler", |_| {});
}

#[test]
fn lattice_rate_overflow() {
    let trial = Trial {
        spins: [1, 0],
        orbitals: vec![vec![(
            1.,
            Primitive::Slater1s {
                center: [0.; 3],
                exponent: 1.,
            },
        )]],
        expansion: Expansion::Slater(vec![Configuration {
            coefficient: 1.,
            occupied: [vec![0], vec![]],
        }]),
    };
    let atom = Molecule::new(
        trial,
        vec![Ion {
            center: [0.; 3],
            charge: 1.,
            ecp: None,
        }],
        None,
    )
    .unwrap();
    let solver = Population::new(
        atom,
        Method::Lrdmc {
            dt: 0.02,
            spacing: 1e-200,
        },
        vec![Positions::from_flat(vec![0.6, 0.2, 0.1]).unwrap()],
    )
    .unwrap();
    reject(ElectronicRun::new(solver), "ElectronicRun", |_| {});
}

#[test]
fn unstable_thermal_trajectory() {
    struct Level;
    impl FockHamiltonian for Level {
        fn contains(&self, _: FockState) -> bool {
            true
        }
        fn diagonal(&self, _: FockState) -> f64 {
            2.
        }
        fn off_diagonal(&self, _: FockState, _: &mut Vec<(FockState, f64)>) {}
    }
    let sector = Sector::new(&Level, vec![FockState { up: 1, down: 0 }]).unwrap();
    let trials = Trials::new(
        &sector,
        TrialMethod::Thermal {
            population: 2,
            dbeta: 1.,
            shift: 0.,
        },
        1,
    )
    .unwrap();
    reject(trials, "Trials", |_| {});
}

#[test]
fn incompatible_array() {
    let atom = LocalMatrixTrace::new(1., 2, DMatrix::zeros(4, 4)).unwrap();
    let model = G4Sampler::new(atom, (0, 0), (1, 0), 0).unwrap();
    reject(model, "G4", |ctx| {
        ctx.try_measure_array("MatsubaraG4", &[0.]).unwrap()
    });
}

// These adapters are normally constructed with Run::from_parts. Supply a
// test-only factory for the scheduler without adding a public Params schema.
struct Probe(FieldSampler<BadProposal>);
impl FromParams for Probe {
    fn from_params(_: &Params, _: &mut Stream) -> Result<Self, CarloError> {
        Ok(Self(fields()))
    }
}
impl MonteCarlo for Probe {
    type Rng = Stream;
    fn sweep(&mut self, ctx: &mut Context<Stream>) {
        self.0.sweep(ctx)
    }
    fn measure(&mut self, ctx: &mut Context<Stream>) {
        self.0.measure(ctx)
    }
    fn check_runtime(&self) -> Result<(), CarloError> {
        self.0.check_runtime()
    }
}
#[test]
fn scheduler_rejects_failed_proposal() {
    let scheduler = Scheduler::new(RayonBackend::new(2), config());
    let params = Params::new();
    let serial = scheduler.try_run_one::<Probe>(&params).unwrap_err();
    let parallel = scheduler.try_run_parallel::<Probe>(4, &params).unwrap_err();
    assert!(serial.to_string().contains("FieldSampler"));
    assert_eq!(serial.to_string(), parallel.to_string());
}

#[cfg(feature = "mpi")]
#[test]
#[ignore = "requires mpiexec and GNU timeout"]
fn distributed_proposal() {
    use carlo_rs::{run_distributed, DistributedConfig, TaskSpec};
    use std::{env, fs, process::Command};
    const JOB: &str = "QMC_PROPOSAL_TEST_JOB";
    if let Some(dir) = env::var_os(JOB) {
        let job = DistributedConfig {
            ranks_per_run: 1,
            job_dir: dir.into(),
            run_config: config(),
            tasks: vec![TaskSpec {
                id: 1,
                target_sweeps: 4,
                thermalization: 0,
                params: Params::new(),
            }],
            ..Default::default()
        };
        let error = run_distributed::<Probe, Stream>(job).unwrap_err();
        eprintln!("{error}");
        assert!(error.to_string().contains("FieldSampler"));
        return;
    }
    let dir = env::temp_dir().join(format!("qmc-proposal-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let status = Command::new("timeout")
        .args(["-k", "5s", "25s", "mpiexec", "-n", "2"])
        .arg(env::current_exe().unwrap())
        .args([
            "--exact",
            "distributed_proposal",
            "--ignored",
            "--nocapture",
        ])
        .env(JOB, &dir)
        .status()
        .unwrap();
    let run = dir.join("task_0001/run0001");
    let assigned = run.join("mpi-assignment.json").is_file();
    let published = run.join("result.json").exists() || run.join("mpi-checkpoint.json").exists();
    fs::remove_dir_all(dir).unwrap();
    assert!(status.success() && assigned && !published);
}
