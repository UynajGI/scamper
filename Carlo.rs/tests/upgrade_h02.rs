//! Launch each ignored test separately with H02_ROOT (shared scratch) and
//! H02_NP (expected world size). Run prefix, reject_resize at a different
//! size, then resume at the original size against the same directory.

use std::path::Path;
use std::sync::Mutex;

use carlo_rs::job::resume::{inspect, Action, Session, Spec};
use carlo_rs::output::archive::{self, Observable, Stream};
use carlo_rs::{
    Backend, CarloError, Context, FromParams, MonteCarlo, Params, RayonBackend, RngPhase,
    RngStreamKey,
};
use rand_core::Rng as _;
use rand_xoshiro::Xoshiro256PlusPlus;

const TASKS: usize = 11;
const SEED: u64 = 20261229;
const CUT: u64 = 9;

// Integer increments keep every partial sum exactly representable in JSON.
struct Walk(i64);

impl FromParams for Walk {
    fn from_params(_: &Params, _: &mut Self::Rng) -> Result<Self, CarloError> {
        Ok(Self(0))
    }
}

impl MonteCarlo for Walk {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.0 += i64::from(ctx.rng.next_u32() as i32);
    }
}

fn position(walk: &Walk) -> f64 {
    walk.0 as f64
}

fn spec(id: usize, size: usize) -> Spec {
    Spec {
        stream: Stream {
            task_id: id as u64,
            chain: 7,
            replica: 3,
            base_seed: SEED,
        },
        params: Params::new(),
        // This caller pins the dispatch topology. Session itself is serial.
        schema: format!("walk/v1/np={size}"),
        thermalization: 3,
        target: 19,
        name: "position".into(),
        observable: Observable {
            unit: "step".into(),
            normalization: "total".into(),
        },
    }
}

fn check(root: &Path, id: usize, size: usize, complete: bool) {
    let s = spec(id, size);
    let boundary = inspect(root, &s).unwrap();
    let end = s.thermalization + s.target;
    assert_eq!(boundary.generation, if complete { 2 } else { 1 });
    assert_eq!(boundary.sweeps, if complete { end } else { CUT });
    let mut rng: Xoshiro256PlusPlus = RngStreamKey::new(SEED)
        .with_task(id as u64)
        .with_chain(7)
        .with_replica(3)
        .seeded();
    let mut x = 0_i64;
    let expected: Vec<_> = (0..boundary.sweeps)
        .map(|_| {
            x += i64::from(rng.next_u32() as i32);
            x as f64
        })
        .skip(s.thermalization as usize)
        .collect();
    let mut start = s.thermalization;
    let mut actual = Vec::new();
    #[cfg(feature = "hdf5")]
    let stored = archive::read(&s.directory(&root.join("h5"))).unwrap();
    #[cfg(feature = "hdf5")]
    assert_eq!(stored.len(), boundary.generation as usize);
    for generation in 1..=boundary.generation {
        let dir = s.directory(root).join(format!("{generation:020}"));
        let rows = archive::read(&dir).unwrap();
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        let stop = if generation == 1 { CUT } else { end };
        assert_eq!(row.stream, s.stream);
        assert_eq!(row.range, start..stop);
        assert_eq!(row.samples[&s.name].len() as u64, stop - start);
        actual.extend_from_slice(&row.samples[&s.name]);
        #[cfg(feature = "hdf5")]
        {
            let h5 = &stored[generation as usize - 1];
            assert_eq!(h5.stream, row.stream);
            assert_eq!(h5.range, row.range);
            assert_eq!(h5.samples, row.samples);
        }
        start = stop;
    }
    assert_eq!(actual, expected, "task {id}");
}

fn execute(root: &Path, id: usize, size: usize, rank: usize, resume: bool) {
    assert_eq!(rank, id % size);
    let s = spec(id, size);
    let action = if resume {
        Action::Resume
    } else {
        Action::Retry
    };
    if resume {
        check(root, id, size, false);
    }
    let mut job = Session::open(root, &s, action, position).unwrap();
    let owner = format!("{id}@{rank}/{size}").into_bytes();
    if resume {
        assert_eq!(job.controller, owner);
    }
    job.controller = owner;
    let stop = if resume {
        s.thermalization + s.target
    } else {
        CUT
    };
    while job.run().sweep_count() < stop {
        job.step().unwrap();
    }
    let dir = job.commit().unwrap();
    #[cfg(feature = "hdf5")]
    {
        let out = s.directory(&root.join("h5"));
        let rows = archive::read(&dir).unwrap();
        archive::append(&out, archive::Format::Hdf5, &rows[0]).unwrap();
        assert!(archive::append(&out, archive::Format::Hdf5, &rows[0]).is_err());
    }
    assert!(dir.is_dir());
    if !resume {
        job.step().unwrap();
        drop(job.prepare().unwrap());
    }
    check(root, id, size, resume);
}

// BackendTask RNG includes physical rank under MPI. The simulation instead
// uses the stable logical chain and replica above, even after redistribution.
fn dispatch<B: Backend<Rng = Xoshiro256PlusPlus>>(
    backend: &B,
    rank: usize,
    size: usize,
    f: impl Fn(usize) + Sync,
) -> bool {
    let seen = Mutex::new(Vec::new());
    backend.spawn_tasks(TASKS, SEED, |id, rng| {
        // Never unwind past spawn_tasks: MpiBackend ends with a barrier.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let key = RngStreamKey::new(SEED)
                .with_task(id as u64)
                .with_replica(rank as u64)
                .with_phase(RngPhase::BackendTask);
            assert_eq!(*rng, key.seeded::<Xoshiro256PlusPlus>());
            assert_eq!(id % size, rank);
            f(id);
        }));
        if result.is_ok() {
            seen.lock().unwrap().push(id);
        }
    });
    let mut seen = seen.into_inner().unwrap();
    seen.sort_unstable();
    seen.into_iter().eq((rank..TASKS).step_by(size))
}

#[test]
fn serial_and_rayon_resume() {
    let tmp = tempfile::tempdir().unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    for resume in [false, true] {
        for id in 0..TASKS {
            execute(&tmp.path().join("serial"), id, 1, 0, resume);
        }
        pool.install(|| {
            assert!(dispatch(&RayonBackend::new(4), 0, 1, |id| {
                execute(&tmp.path().join("rayon"), id, 1, 0, resume);
            }));
        });
    }
}

#[cfg(feature = "mpi")]
mod distributed {
    use super::*;
    use carlo_rs::MpiBackend;
    use mpi::collective::SystemOperation;
    use mpi::topology::SimpleCommunicator;
    use mpi::traits::CommunicatorCollectives;
    use std::path::PathBuf;

    fn world() -> (MpiBackend, PathBuf, usize, usize) {
        let root = PathBuf::from(std::env::var_os("H02_ROOT").expect("shared scratch directory"));
        let expected: usize = std::env::var("H02_NP").unwrap().parse().unwrap();
        let backend = MpiBackend::new().unwrap();
        let rank = backend.rank() as usize;
        let size = backend.size() as usize;
        assert_eq!(size, expected);
        assert!(matches!(size, 1 | 2 | 4));
        (backend, root, rank, size)
    }

    fn votes(local: bool) -> i32 {
        let mut total = 0_i32;
        SimpleCommunicator::world().all_reduce_into(
            &i32::from(local),
            &mut total,
            SystemOperation::sum(),
        );
        total
    }

    // Session has no collective commit. Validate every prefix before allowing
    // any rank to start its suffix. Return the same failure count everywhere.
    fn advance(backend: &MpiBackend, root: &Path, resume: bool) -> i32 {
        let rank = backend.rank() as usize;
        let size = backend.size() as usize;
        if resume {
            let failed = std::sync::atomic::AtomicBool::new(false);
            let ok = dispatch(backend, rank, size, |id| {
                if let Err(e) = Session::open(root, &spec(id, size), Action::Resume, position) {
                    eprintln!("rank={rank} task={id} resume failed: {e}");
                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });
            let count = votes(!ok || failed.into_inner());
            if count != 0 {
                return count;
            }
        }
        let ok = dispatch(backend, rank, size, |id| {
            execute(root, id, size, rank, resume);
        });
        votes(!ok)
    }

    fn run_phase(resume: bool) {
        let (backend, root, rank, size) = world();
        assert_eq!(advance(&backend, &root, resume), 0);
        // The controller must see all committed samples on shared storage.
        if rank == 0 {
            for id in 0..TASKS {
                check(&root, id, size, resume);
            }
            println!(
                "mpi_resume np={size} resume={resume} tasks={TASKS} hdf5={}",
                cfg!(feature = "hdf5")
            );
        }
    }

    #[test]
    #[ignore = "mpirun, fresh H02_ROOT"]
    fn prefix() {
        run_phase(false);
    }

    #[test]
    #[ignore = "mpirun after prefix at the original size"]
    fn resume() {
        run_phase(true);
    }

    #[test]
    #[ignore = "mpirun after prefix with H02_ORIGINAL_NP"]
    fn reject_resize() {
        let (backend, root, rank, size) = world();
        let old: usize = std::env::var("H02_ORIGINAL_NP").unwrap().parse().unwrap();
        assert_ne!(old, size);
        let ok = dispatch(&backend, rank, size, |id| {
            check(&root, id, old, false);
            let result = Session::open(&root, &spec(id, size), Action::Resume, position);
            let err = result.err().expect("changed topology was accepted");
            assert!(err.to_string().contains("incompatible checkpoint"), "{err}");
            check(&root, id, old, false);
        });
        assert_eq!(votes(ok), size as i32);
    }

    #[test]
    #[ignore = "mpirun with a fresh conflict subdirectory"]
    fn conflict() {
        let (backend, root, rank, size) = world();
        let root = root.join("conflict");
        let s = spec(0, size);
        // Every rank holds a writer based on generation zero, including np=1.
        let stale = (|| -> Result<_, CarloError> {
            let mut job = Session::open(&root, &s, Action::Retry, position)?;
            for _ in 0..CUT + 1 {
                job.step()?;
            }
            Ok(job)
        })();
        assert_eq!(votes(stale.is_ok()), size as i32);
        let mut stale = stale.unwrap();
        let pending = stale.prepare();
        assert_eq!(votes(pending.is_ok()), size as i32);
        let pending = pending.unwrap();
        let winner =
            rank != 0 || std::panic::catch_unwind(|| execute(&root, 0, size, 0, false)).is_ok();
        assert_eq!(votes(winner), size as i32);
        let rejected = pending
            .publish()
            .is_err_and(|e| e.to_string().contains("stale writer"));
        assert_eq!(votes(rejected), size as i32);
        backend.barrier();
        check(&root, 0, size, false);
    }

    #[test]
    #[ignore = "mpirun with a fresh failure subdirectory"]
    fn propagate_failure() {
        let (backend, root, rank, size) = world();
        let root = root.join("failure");
        let bad = size - 1;
        let ok = dispatch(&backend, rank, size, |id| {
            execute(&root, id, size, rank, false);
            if id == bad {
                let dir = spec(id, size).directory(&root).join(format!("{:020}", 1));
                std::fs::write(dir.join("checksum"), b"broken").unwrap();
            }
        });
        assert_eq!(votes(ok), size as i32);
        assert_eq!(advance(&backend, &root, true), 1);
        let err = inspect(&root, &spec(bad, size)).unwrap_err();
        assert!(err.to_string().contains("checkpoint checksum mismatch"));
        for id in 0..TASKS {
            let s = spec(id, size);
            assert!(!s.directory(&root).join(format!("{:020}", 2)).exists());
            if id != bad {
                check(&root, id, size, false);
            }
        }
    }
}
