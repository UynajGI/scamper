//! Serial evolution provides the oracle for every population, irrespective of placement.
use carlo_rs::compute::{
    adaptive::RetryPolicy::{FailFast, Reassign},
    fleet::{DevicePool, DeviceSpec},
    ComputeContext, ComputeError,
};
use qmc_rs::fermion::afqmc::{Constraint, PopulationControl};
use qmc_rs::fermion::dqmc::{stabilized_configuration, stabilized_configuration_batch_with_pool};
use qmc_rs::fermion::{AfqmcSampler, HubbardModel};
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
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
    use qmc_rs::fermion::dqmc::{
        stabilized_configuration_batch_with_mpi_checkpoint as run, DqmcCheckpoint,
    };
    let model =
        HubbardModel::new(CsrGraph::chain(3, true).unwrap(), 1., 4., 0.25, 2.25, 9).unwrap();
    let mut fields: Vec<Vec<i8>> = (0..11)
        .map(|i| {
            (0..27)
                .map(|j| if (i * 3 + j * 5) % 13 < 6 { 1 } else { -1 })
                .collect()
        })
        .collect();
    let checkpoint = |max_new| DqmcCheckpoint {
        path: &path,
        generation: 7,
        mode,
        max_new,
    };
    let invalid = if mpi.is_controller() { 0 } else { limit };
    assert!(run(&mpi, &ctx, window, &model, &fields, checkpoint(invalid)).is_err());
    // A malformed *uncommitted* field past the limit must stop all ranks before solve.
    let old = fields[9].pop().unwrap();
    let error = run(&mpi, &ctx, window, &model, &fields, checkpoint(limit))
        .expect_err("invalid field was accepted");
    if !finish {
        assert!(error.to_string().contains("logical ID 9"));
        assert!(!path.exists());
    }
    fields[9].push(old);
    let output = run(&mpi, &ctx, window, &model, &fields, checkpoint(limit)).unwrap();
    assert_eq!(output.is_some(), mpi.is_controller());
    if let Some(values) = output {
        assert_eq!(values.len(), end);
        for (i, item) in values.iter().enumerate() {
            let actual = item.as_ref().unwrap();
            let reference = stabilized_configuration(&model, &fields[i]).unwrap();
            for (a, b) in [(&actual.up, &reference.up), (&actual.down, &reference.down)] {
                assert_eq!(a.sign, b.sign);
                close(a.log_abs_det, b.log_abs_det);
                assert_eq!(a.green.data().len(), 9);
                for (&x, &y) in a.green.data().iter().zip(b.green.data()) {
                    close(x, y);
                }
            }
        }
    }
    assert_eq!(ctx.reserved_bytes(), 0);
    println!(
        "checkpoint rank {}/{} cuda={:?} end={end}",
        mpi.rank(),
        mpi.size(),
        ctx.cuda_ordinal()
    );
}

fn close(x: f64, y: f64) {
    assert!((x - y).abs() <= 1e-9 * (1. + y.abs()), "{x} vs {y}");
}
fn workspace_reuse(host: &ComputeContext, spec: DeviceSpec, model: &HubbardModel, field: &[i8]) {
    use qmc_rs::fermion::dqmc::{
        stabilized_configuration_batch_with_pool_stats, DqmcBatchExecutor,
    };
    let pool = DevicePool::new(host, &[spec]).unwrap();
    let mut fields = vec![field; 11];
    fields[2] = &[];
    let (results, stats) =
        stabilized_configuration_batch_with_pool_stats(&pool, FailFast, model, &fields).unwrap();
    let lane = &stats.lanes[0];
    assert_eq!((lane.preparations, lane.half_hop_uploads), (1, 1));
    assert!(lane.batches > 2 && lane.batches == stats.schedule.windows);
    assert!(lane.operations > 0 && lane.upload_bytes > 0 && lane.readback_bytes > 0);
    for (i, v) in results.iter().enumerate() {
        assert_eq!(v.is_err(), i == 2);
    }
    assert_eq!(host.reserved_bytes(), 0);
    let other = HubbardModel::new(CsrGraph::chain(3, true).unwrap(), 0.5, 2., 0., 1.5, 9).unwrap();
    let (_, ctx) = pool.lanes().next().unwrap();
    let mut exec = DqmcBatchExecutor::new(ctx, spec.backend(), model);
    assert!(exec.evaluate_batch(&[field; 0]).unwrap().is_empty());
    assert_eq!(exec.stats().preparations, 0);
    for (m, expected) in [(model, 1), (model, 1), (&other, 2), (model, 3)] {
        exec.set_model(m);
        let output = exec.evaluate_batch(&[field]).unwrap();
        let got = output[0].as_ref().unwrap();
        let reference = stabilized_configuration(m, field).unwrap();
        close(got.up.log_abs_det, reference.up.log_abs_det);
        for (&a, &b) in got
            .down
            .green
            .data()
            .iter()
            .zip(reference.down.green.data())
        {
            close(a, b);
        }
        assert_eq!(
            (exec.stats().preparations, exec.stats().half_hop_uploads),
            (expected, expected)
        );
    }
}
fn check(specs: &[DeviceSpec]) {
    let host = ComputeContext::cpu(3, 192 << 20).unwrap();
    let pool = DevicePool::new(&host, specs).unwrap();
    let model =
        HubbardModel::new(CsrGraph::chain(3, true).unwrap(), 1., 4., 0.25, 2.25, 9).unwrap();
    let field: Vec<i8> = b"+--++--++-+++-++-+++---+++-"
        .iter()
        .map(|&v| if v == b'+' { 1 } else { -1 })
        .collect();
    workspace_reuse(&host, specs[0], &model, &field);
    let mut configs: Vec<_> = (0..9)
        .map(|shift| {
            let mut v = field.clone();
            v.rotate_left(shift);
            v
        })
        .collect();
    configs[3].pop();
    let (out, report) =
        stabilized_configuration_batch_with_pool(&pool, FailFast, &model, &configs).unwrap();
    assert_eq!((report.committed, out.len()), (9, 9));
    assert!(report.slots.iter().all(|s| s.committed > 0));
    use carlo_rs::compute::CheckpointMode::{Auto, New, Required};
    use qmc_rs::fermion::dqmc::{
        stabilized_configuration_batch_with_pool_checkpoint as resume, DqmcCheckpoint,
    };
    let path = std::env::temp_dir().join(format!(
        "dqmc-{}-{}.bin",
        std::process::id(),
        rand::random::<u64>()
    ));
    let snapshot = |mode, max_new| DqmcCheckpoint {
        path: &path,
        generation: 9,
        mode,
        max_new,
    };
    let (prior, first) = resume(&pool, FailFast, &model, &configs, snapshot(New, 4)).unwrap();
    assert_eq!((prior.len(), first.schedule.committed), (4, 4));
    assert!(prior[3].is_err());
    let cpu = DevicePool::new(&host, &[CPU]).unwrap();
    assert!(resume(&cpu, FailFast, &model, &configs, snapshot(New, 1)).is_err());
    let mut modified = configs.clone();
    modified[8][0] *= -1;
    assert!(resume(&cpu, FailFast, &model, &modified, snapshot(Auto, 1)).is_err());
    let (full, rest) = resume(
        &cpu,
        FailFast,
        &model,
        &configs,
        snapshot(Required, u64::MAX),
    )
    .unwrap();
    assert_eq!((full.len(), rest.schedule.committed), (9, 5));
    let (_, again) = resume(&pool, FailFast, &model, &configs, snapshot(Auto, 1)).unwrap();
    assert_eq!(again.schedule.committed, 0);
    assert!(again.lanes.iter().all(|l| l.preparations == 0));
    std::fs::remove_file(path).unwrap();
    for (i, (v, actual)) in full.iter().zip(&out).enumerate() {
        if i == 3 {
            assert!(v.is_err());
            continue;
        }
        let got = v.as_ref().unwrap();
        close(
            got.down.log_abs_det,
            actual.as_ref().unwrap().down.log_abs_det,
        );
        if i < 4 {
            assert_eq!(
                got.up.green.data(),
                prior[i].as_ref().unwrap().up.green.data()
            );
        }
    }
    assert_eq!(out[0].as_ref().unwrap().sign_and_log_abs_weight().0, -1.);
    for (i, result) in out.into_iter().enumerate() {
        if i == 3 {
            assert!(result.is_err());
            continue;
        }
        let actual = result.unwrap();
        let expected = stabilized_configuration(&model, &configs[i]).unwrap();
        for (x, y) in [(actual.up, expected.up), (actual.down, expected.down)] {
            assert_eq!(x.sign, y.sign);
            close(x.log_abs_det, y.log_abs_det);
            assert_eq!(x.green.data().len(), 9);
            for (&a, &b) in x.green.data().iter().zip(y.green.data()) {
                close(a, b);
            }
        }
    }
    let model = HubbardModel::new(CsrGraph::chain(4, false).unwrap(), 1., 2., 0., 0.8, 10).unwrap();
    let tiny = DevicePool::new(
        &host,
        &[
            specs[0],
            DeviceSpec::Cpu {
                capacity: 2,
                memory_limit_bytes: 1,
            },
        ],
    )
    .unwrap();
    for mut serial in [
        AfqmcSampler::with_filling(model.clone(), 7, Constraint::Path, 2, 1)
            .unwrap()
            .with_population_control(PopulationControl::Comb),
        AfqmcSampler::with_released_phase(model.clone(), 7, 2, 1).unwrap(),
        AfqmcSampler::with_phase_norm_guide(model, 7, 2, 1).unwrap(),
    ] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2718);
        let mut reference = rng.clone();
        let mut parallel = serial.clone();
        let before = format!("{parallel:?}");
        assert!(matches!(
            parallel.sweep_with_pool(&tiny, Reassign, &mut rng),
            Err(ComputeError::BudgetExceeded { .. })
        ));
        assert_eq!(before, format!("{parallel:?}"));
        assert_eq!(rng, reference);
        for _ in 0..4 {
            // Comb resampling can change the population after the propagation.
            let inputs = serial.population() as u64;
            serial.sweep(&mut reference);
            let report = parallel.sweep_with_pool(&pool, FailFast, &mut rng).unwrap();
            assert_eq!(rng, reference);
            assert_eq!((report.committed, report.retries), (inputs, 0));
            assert!(report.slots.iter().all(|s| s.committed > 0));
            assert_eq!(parallel.population(), serial.population());
            assert_eq!(parallel.phase_totals().1, serial.phase_totals().1);
            if serial.phase_totals().1 == 0 {
                assert_eq!(parallel.path_acceptance(), serial.path_acceptance());
            } else {
                close(parallel.mean_cos_phase(), serial.mean_cos_phase());
            }
            close(
                parallel.mean_effective_samples(),
                serial.mean_effective_samples(),
            );
            let pairs = [(0, 1), (0, 3)];
            let a = parallel.current_observables(&pairs);
            let b = serial.current_observables(&pairs);
            close(a.energy, b.energy);
            close(a.density, b.density);
            close(a.double_occupancy, b.double_occupancy);
            for (x, y) in a.correlations.into_iter().zip(b.correlations) {
                close(x, y);
            }
            assert_eq!(host.reserved_bytes(), 0);
        }
    }
}
const CPU: DeviceSpec = DeviceSpec::Cpu {
    capacity: 2,
    memory_limit_bytes: 32 << 20,
};
#[test]
fn quantum_pool_preserves_fields_signs_population_and_rng() {
    check(&[CPU, CPU, CPU]);
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires two explicitly selected idle GPUs"]
fn walkers_dual_device() {
    let gpu = |ordinal| DeviceSpec::CudaNative {
        ordinal,
        capacity: 2,
        memory_limit_bytes: 64 << 20,
    };
    check(&[gpu(1), CPU, gpu(0)]);
}
