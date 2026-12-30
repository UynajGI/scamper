//! Direct energy differences and Fourier sums do not share device implementations.
use carlo_rs::compute::{
    adaptive::RetryPolicy::{FailFast, Reassign},
    fleet::{DevicePool, DeviceSpec},
    ComputeContext, ComputeError,
};
use cmc_rs::{
    algorithms::ising_colored_sweeps_with_pool, build_chain,
    observables::spin_structure_factor_with_pool, IsingModel, System,
};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

#[cfg(feature = "mpi")]
#[test]
#[ignore = "mpiexec with CARLO_BATCH_CHECKPOINT and optional CARLO_RESUME"]
fn mpi_checkpoint_restart() {
    use carlo_rs::{
        compute::CheckpointMode::{New, Required},
        job::slurm::RankBinding,
        MpiBackend,
    };
    let mpi = MpiBackend::new().unwrap();
    let gpu = std::env::var_os("CARLO_BATCH_DUAL").is_some();
    let host = ComputeContext::cpu(1, 192 << 20).unwrap();
    let (local_rank, _) = mpi.local_rank_size();
    let binding = if gpu && local_rank < 2 {
        RankBinding::SharedGpus { gpus_per_node: 2 }
    } else {
        RankBinding::Cpu
    };
    let ctx = mpi.bind_compute_context(&host, binding, 96 << 20).unwrap();
    assert_eq!(
        ctx.cuda_ordinal(),
        (gpu && local_rank < 2).then_some(local_rank as usize)
    );
    let path = std::path::PathBuf::from(std::env::var_os("CARLO_BATCH_CHECKPOINT").unwrap());
    let finish = std::env::var_os("CARLO_RESUME").is_some();
    let (window, mode, limit, end) = if finish {
        (5, Required, u64::MAX, 11)
    } else {
        (6, New, 4, 4)
    };
    use carlo_rs::compute::resident::ResidentBackend;
    use cmc_rs::algorithms::ising::{
        ising_colored_sweep_with_backend, ising_colored_sweeps_with_mpi_checkpoint as run,
        IsingCheckpoint,
    };
    let groups = [[0, 2, 4, 6], [1, 3, 5, 7]];
    let models: Vec<_> = (0..11)
        .map(|i| IsingModel::new(if i == 3 { -0.5 } else { 1. }))
        .collect();
    let mut systems: Vec<_> = models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let mut s = System::new(build_chain(8, true), 1, 1., i as f64 / 8.);
            s.spins[i % 8] = -1.;
            s.recompute_energy(m);
            s
        })
        .collect();
    let mut rngs: Vec<_> = (0..11)
        .map(|i| Xoshiro256PlusPlus::seed_from_u64(45 + i))
        .collect();
    let mut expected = systems.clone();
    let mut draws = rngs.clone();
    let checkpoint = |generation| IsingCheckpoint {
        path: &path,
        generation,
        mode,
    };
    if finish || mpi.size() > 1 {
        assert!(run(
            &mpi,
            &ctx,
            &mut systems,
            &models,
            &groups,
            &mut rngs,
            4,
            checkpoint(if mpi.is_controller() { 2 } else { 1 }),
            window,
            limit
        )
        .is_err());
    }
    let result = run(
        &mpi,
        &ctx,
        &mut systems,
        &models,
        &groups,
        &mut rngs,
        4,
        checkpoint(1),
        window,
        limit,
    )
    .unwrap();
    assert_eq!(result.next, end as u64);
    assert_eq!(
        result.reports.len(),
        if mpi.is_controller() { end } else { 0 }
    );
    for i in 0..11 {
        if finish && mpi.is_controller() {
            for _ in 0..4 {
                ising_colored_sweep_with_backend(
                    &host,
                    ResidentBackend::Cpu,
                    &mut expected[i],
                    &models[i],
                    &groups,
                    &mut draws[i],
                )
                .unwrap();
            }
            assert_eq!(result.reports[i].attempted, 32);
        }
        assert_eq!(systems[i].spins, expected[i].spins);
        assert_eq!(systems[i].energy, expected[i].energy);
    }
    assert_eq!(rngs, draws);
    assert_eq!(ctx.reserved_bytes(), 0);
    println!(
        "checkpoint rank {}/{} cuda={:?} end={end}",
        mpi.rank(),
        mpi.size(),
        ctx.cuda_ordinal()
    );
}

fn chains(pool: &DevicePool) {
    let groups = [[6, 2, 4, 0], [3, 5, 1, 7]];
    let models: Vec<_> = (0..7)
        .map(|i| IsingModel::new(if i == 5 { -0.5 } else { 1. }))
        .collect();
    let mut systems: Vec<_> = models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let mut graph = build_chain(8, true);
            if i >= 3 {
                graph.edges[i].weight = -0.5;
            }
            let mut s = System::new(graph, 1, 1., i as f64 / 8.);
            s.spins[i] = -1.;
            s.recompute_energy(m);
            s
        })
        .collect();
    let mut rngs: Vec<_> = (0..7)
        .map(|i| Xoshiro256PlusPlus::seed_from_u64(506 + i))
        .collect();
    let mut serial = rngs.clone();
    let mut expected = systems.clone();
    use carlo_rs::compute::CheckpointMode::{Auto, New, Required};
    use cmc_rs::algorithms::ising::{
        ising_colored_sweeps_with_pool_checkpoint as resume, IsingCheckpoint,
    };
    let path = std::env::temp_dir().join(format!(
        "ising-{}-{}.bin",
        std::process::id(),
        rand::random::<u64>()
    ));
    let checkpoint = |mode| IsingCheckpoint {
        path: &path,
        generation: 4,
        mode,
    };
    let host = ComputeContext::cpu(2, 1 << 20).unwrap();
    let limited = DevicePool::new(
        &host,
        &[
            CPU,
            DeviceSpec::Cpu {
                capacity: 1,
                memory_limit_bytes: 1,
            },
        ],
    )
    .unwrap();
    // The second lane fails after the first two chains commit to disk.
    assert!(resume(
        &limited,
        FailFast,
        &mut systems,
        &models,
        &groups,
        &mut rngs,
        4,
        checkpoint(New)
    )
    .is_err());
    assert!(path.is_file());
    assert_eq!(rngs, serial);
    assert_eq!(systems[0].spins, expected[0].spins);
    let mut changed = serial.clone();
    changed.swap(0, 1);
    assert!(resume(
        pool,
        FailFast,
        &mut systems,
        &models,
        &groups,
        &mut changed,
        4,
        checkpoint(Auto)
    )
    .is_err());
    let mut recovered = systems.clone();
    let mut draws = rngs.clone();
    let (saved, remaining) = resume(
        pool,
        FailFast,
        &mut recovered,
        &models,
        &groups,
        &mut draws,
        4,
        checkpoint(Required),
    )
    .unwrap();
    assert_eq!((saved.len(), remaining.committed), (7, 5));
    let (_, done) = resume(
        &limited,
        FailFast,
        &mut systems.clone(),
        &models,
        &groups,
        &mut rngs.clone(),
        4,
        checkpoint(Auto),
    )
    .unwrap();
    assert_eq!(done.committed, 0);
    std::fs::remove_file(path).unwrap();
    // A late invalid chain must not publish any previously staged updates or random draws.
    systems[6].energy += 1.;
    assert!(matches!(
        ising_colored_sweeps_with_pool(
            pool,
            Reassign,
            &mut systems,
            &models,
            &groups,
            &mut rngs,
            4
        ),
        Err(ComputeError::InvalidInput(_))
    ));
    systems[6].energy -= 1.;
    assert_eq!(rngs, serial);
    for (s, e) in systems.iter().zip(&expected) {
        assert_eq!(s.spins, e.spins);
        assert_eq!(s.energy, e.energy);
    }
    let (reports, schedule) = ising_colored_sweeps_with_pool(
        pool,
        FailFast,
        &mut systems,
        &models,
        &groups,
        &mut rngs,
        4,
    )
    .unwrap();
    assert_eq!(schedule.committed, 7);
    assert!(schedule.slots.iter().all(|s| s.committed > 0));
    assert_eq!(reports.len(), 7);
    assert!(!reports[0].reused_plan);
    assert!(reports[1].reused_plan);
    for (i, s) in expected.iter_mut().enumerate() {
        let mut accepted = 0;
        for _ in 0..4 {
            for &site in groups.iter().flatten() {
                let mut flipped = s.clone();
                flipped.spins[site] *= -1.;
                let d = flipped.recompute_energy(&models[i]) - s.energy;
                if s.beta * d <= 0. || serial[i].random::<f64>().ln() < -s.beta * d {
                    *s = flipped;
                    accepted += 1;
                }
            }
        }
        assert_eq!(s.spins, systems[i].spins);
        assert_eq!(s.energy, systems[i].energy);
        assert_eq!(recovered[i].spins, s.spins);
        assert_eq!(recovered[i].energy, s.energy);
        assert_eq!(draws[i], serial[i]);
        assert_eq!(saved[i].accepted, accepted);
        let r = &reports[i];
        assert_eq!((r.attempted, r.accepted), (32, accepted));
        assert_eq!((r.resident.operations, r.resident.readback_bytes), (8, 256));
        if i >= 3 {
            assert!(!r.reused_plan);
        }
    }
    assert_eq!(rngs, serial);
}
fn spectra(pool: &DevicePool) {
    let spins: Vec<_> = (0..7 * 12)
        .map(|i| ((i * i + 3 * i + 1) % 17) as f64 - 8.)
        .collect();
    let (values, report) =
        spin_structure_factor_with_pool(pool, FailFast, &spins, 2, &[3, 2]).unwrap();
    assert_eq!((values.len(), report.committed), (7, 7));
    assert!(report.slots.iter().all(|s| s.committed > 0));
    for (s, row) in spins.as_chunks::<12>().0.iter().zip(values) {
        assert_eq!(row.len(), 6);
        for (k, got) in row.into_iter().enumerate() {
            let mut total = 0.;
            for c in 0..2 {
                let (mut x, mut y) = (0., 0.);
                for i in 0..6 {
                    let phase = std::f64::consts::TAU
                        * (((i % 3) * (k % 3)) as f64 / 3. + ((i / 3) * (k / 3)) as f64 / 2.);
                    x += s[2 * i + c] * phase.cos();
                    y += s[2 * i + c] * phase.sin();
                }
                total += x * x + y * y;
            }
            assert!(
                (got - total / 6.).abs() < 1e-10,
                "mode {k}: {got} vs {}",
                total / 6.
            );
        }
    }
    for bad in [&spins[..0], &spins[1..], &[f64::NAN; 12]] {
        assert!(spin_structure_factor_with_pool(pool, Reassign, bad, 2, &[3, 2]).is_err());
    }
}
fn reuse_across_windows(pool: &DevicePool) {
    let groups = [[0, 2, 4], [1, 3, 5]];
    let count = 25;
    let models: Vec<_> = (0..count).map(|_| IsingModel::new(1.)).collect();
    let mut systems: Vec<_> = models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let mut s = System::new(build_chain(6, true), 1, 1., i as f64 / 17.);
            s.spins[i % 6] = -1.;
            s.recompute_energy(m);
            s
        })
        .collect();
    let mut rngs: Vec<_> = (0..count)
        .map(|i| Xoshiro256PlusPlus::seed_from_u64(i as u64 + 71))
        .collect();
    let mut reference = systems.clone();
    let mut serial = rngs.clone();
    let (reports, schedule) = ising_colored_sweeps_with_pool(
        pool,
        FailFast,
        &mut systems,
        &models,
        &groups,
        &mut rngs,
        2,
    )
    .unwrap();
    assert!(schedule.windows > 2);
    let active = schedule.slots.iter().filter(|s| s.committed > 0).count();
    assert_eq!(reports.iter().filter(|r| !r.reused_plan).count(), active);
    for (i, s) in reference.iter_mut().enumerate() {
        for _ in 0..2 {
            for &j in groups.iter().flatten() {
                let delta = 2. * s.spins[j] * (s.spins[(j + 5) % 6] + s.spins[(j + 1) % 6]);
                if delta * s.beta <= 0. || serial[i].random::<f64>().ln() < -delta * s.beta {
                    s.spins[j] *= -1.;
                }
            }
        }
        assert_eq!(s.spins, systems[i].spins);
        assert_eq!(s.recompute_energy(&models[i]), systems[i].energy);
        assert_eq!(reports[i].resident.operations, 4);
        assert_eq!(reports[i].resident.readback_bytes, 4 * 3 * 8);
    }
    assert_eq!(rngs, serial);
}
fn check(devices: &[DeviceSpec]) {
    let ctx = ComputeContext::cpu(3, 192 << 20).unwrap();
    let pool = DevicePool::new(&ctx, devices).unwrap();
    reuse_across_windows(&pool);
    chains(&pool);
    spectra(&pool);
    assert_eq!(ctx.reserved_bytes(), 0);
}
const CPU: DeviceSpec = DeviceSpec::Cpu {
    capacity: 2,
    memory_limit_bytes: 32 << 20,
};
#[test]
fn new_ensemble_must_not_replace_a_competing_first_publication() {
    use carlo_rs::compute::CheckpointMode;
    use cmc_rs::algorithms::ising::{ising_colored_sweeps_with_pool_checkpoint, IsingCheckpoint};
    let path = std::env::temp_dir().join(format!(
        "first-chain-{}-{}",
        std::process::id(),
        rand::random::<u64>()
    ));
    let ctx = ComputeContext::cpu(1, 1 << 20).unwrap();
    let pool = DevicePool::new(&ctx, &[CPU]).unwrap();
    let model = IsingModel::new(1.);
    let mut s = System::new(build_chain(4, true), 1, 1., 0.5);
    s.recompute_energy(&model);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(51);
    let initial = rng.clone();
    let (won, result) = std::thread::scope(|scope| {
        let run = scope.spawn(|| {
            ising_colored_sweeps_with_pool_checkpoint(
                &pool,
                FailFast,
                std::slice::from_mut(&mut s),
                &[model],
                &[[0, 2], [1, 3]],
                std::slice::from_mut(&mut rng),
                2048,
                IsingCheckpoint {
                    path: &path,
                    generation: 1,
                    mode: CheckpointMode::New,
                },
            )
        });
        while ctx.reserved_bytes() == 0 && !run.is_finished() {
            std::thread::yield_now();
        }
        let won = match std::fs::File::create_new(&path) {
            Ok(_) => true,
            Err(e) => {
                assert_eq!(e.kind(), std::io::ErrorKind::AlreadyExists);
                false
            }
        };
        (won, run.join().unwrap())
    });
    let length = std::fs::metadata(&path).unwrap().len();
    std::fs::remove_file(path).unwrap();
    assert_eq!(result.is_err(), won);
    assert_eq!(length == 0, won);
    if won {
        assert_eq!(rng, initial);
    }
}

#[test]
fn independent_chains_and_periodic_modes_match_direct_sums() {
    check(&[CPU, CPU, CPU]);
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires two explicitly selected idle GPUs"]
fn ensembles_dual_device() {
    let gpu = |ordinal| DeviceSpec::CudaNative {
        ordinal,
        capacity: 2,
        memory_limit_bytes: 64 << 20,
    };
    check(&[gpu(0), CPU, gpu(1)]);
}
