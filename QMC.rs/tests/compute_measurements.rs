//! Compare explicit resident measurements with analytic integrals and scalar estimators.
use carlo_rs::compute::{resident::ResidentBackend, Complex64, ComputeContext, ComputeError};
use qmc_rs::algorithm::{QmcKernel, UpdateSchedule};
use qmc_rs::fermion::fft::{FourierKernel, MomentumGrid, C64};
use qmc_rs::graph::CsrGraph;
use qmc_rs::impurity::fermionic::{KanamoriInteraction, MatrixCthyb};
use qmc_rs::impurity::{BathLevel, CthybSampler, SiamModel};
use qmc_rs::lattice::{
    matsubara_z_with_backend as measure, ContinuousLatticeEngine, LatticeConfiguration,
    PositiveOperatorModel, SpinLatticeModel, SseHeisenbergModel, SseHeisenbergSampler,
    SseTfimModel, SseTfimSampler, WorldlineIndex,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus as Rng;
use std::f64::consts::TAU;

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-11 * (1. + b.abs()), "{a} != {b}");
}

// Integrate each constant segment directly rather than summing the jumps.
fn integral(
    c: &LatticeConfiguration,
    model: &SpinLatticeModel,
    site: usize,
    mode: i32,
) -> Complex64 {
    let index = WorldlineIndex::build(c, model).unwrap();
    let w = TAU * f64::from(mode) / c.beta();
    let mut start = 0.;
    let mut sum = Complex64::default();
    for end in index.events(site).iter().map(|e| e.tau).chain([c.beta()]) {
        let state = index.state_before(c, model, site, (start + end) * 0.5);
        let m = model.site_magnetization(site, state);
        sum += if mode == 0 {
            Complex64::new(end - start, 0.)
        } else {
            Complex64::new(
                (w * end).sin() - (w * start).sin(),
                (w * end).cos() - (w * start).cos(),
            ) / w
        } * m;
        start = end;
    }
    sum / c.beta()
}

fn matsubara(ctx: &ComputeContext, backend: ResidentBackend) {
    let model = SpinLatticeModel::xxz(CsrGraph::chain(4, false).unwrap(), 1, -1.2, 0.4).unwrap();
    let beta = 5.;
    let mut config = LatticeConfiguration::new(beta, vec![1, 0, 1, 0], &model).unwrap();
    let mut samples = vec![config.clone()];
    let mut engine = ContinuousLatticeEngine::new(model, UpdateSchedule::new(8, 4, 64));
    let mut rng = Rng::seed_from_u64(7001);
    for _ in 0..16 {
        engine.sweep(&mut config, &mut rng).unwrap();
        samples.push(config.clone());
    }
    let model = engine.model();
    let modes = [1, 0, -1, 3, 1];
    let result = measure(ctx, backend, model, &samples, &modes).unwrap();
    assert_eq!(result.len(), 80);
    assert_eq!(result[..16], result[64..]);
    assert!(result[..16].iter().any(|z| z.im.abs() > 1e-6));
    for (block, mode) in result.as_chunks::<16>().0.iter().zip(modes) {
        for i in 0..4 {
            for j in 0..4 {
                let reference: Complex64 = samples
                    .iter()
                    .map(|c| integral(c, model, i, mode).conj() * integral(c, model, j, mode))
                    .sum::<Complex64>()
                    * beta
                    / (samples.len() as f64);
                assert!((block[4 * i + j] - reference).norm() < 1e-12);
                assert!((block[4 * i + j] - block[4 * j + i].conj()).norm() < 1e-12);
            }
        }
    }
    let tiny = ComputeContext::cpu(1, 64).unwrap();
    assert!(matches!(
        measure(&tiny, backend, model, &samples, &modes),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert!(measure(ctx, backend, model, &[], &modes).is_err());
    assert!(measure(ctx, backend, model, &samples, &[]).is_err());
    samples.push(LatticeConfiguration::new(3., vec![1; 4], model).unwrap());
    assert!(measure(ctx, backend, model, &samples, &modes).is_err());
    let other = SpinLatticeModel::heisenberg(CsrGraph::chain(2, false).unwrap(), 1, 1.).unwrap();
    samples[1] = LatticeConfiguration::new(beta, vec![0, 1], &other).unwrap();
    assert!(
        matches!(measure(ctx,backend,model,&samples[..2],&modes),Err(ComputeError::Execution(e)) if e.contains("configuration 1"))
    );
}

fn forward(ctx: &ComputeContext, backend: ResidentBackend) {
    for dims in [&[7][..], &[3, 5], &[2, 3, 5]] {
        let mut kernel =
            FourierKernel::new(MomentumGrid::new(dims).unwrap(), 0.7, 0.1, 1.5, 0.4, 4).unwrap();
        let n = kernel.site_count();
        let fields: Vec<_> = (0..4 * n).map(|i| if i % 7 < 3 { 1 } else { -1 }).collect();
        kernel.set_fields(&fields).unwrap();
        assert!(kernel
            .prepare_resident_forward(ctx, backend, 0, 1024)
            .is_err());
        assert!(kernel
            .prepare_resident_forward(&ComputeContext::cpu(1, 64).unwrap(), backend, 3, 1024)
            .is_err());
        let mut plan = kernel
            .prepare_resident_forward(ctx, backend, 3, 1 << 24)
            .unwrap();
        let mut data: Vec<_> = (0..3 * n)
            .map(|i| C64::new((i as f64).cos(), (i as f64 * 0.23).sin()))
            .collect();
        let mut expected = data.clone();
        assert!(kernel
            .forward_batch_resident(&mut plan, 2, &[0], &mut data)
            .is_err());
        assert!(kernel
            .forward_batch_resident(&mut plan, 0, &[0, 4], &mut data)
            .is_err());
        assert!(kernel
            .forward_batch_resident(&mut plan, 0, &[0], &mut data[1..])
            .is_err());
        assert_eq!(data, expected);
        assert_eq!(plan.stats().upload_bytes, 0);
        for spin in [0, 1] {
            let slices = [2, 0, 3, 2];
            for lane in expected.chunks_exact_mut(n) {
                for t in slices {
                    let input = lane.to_vec();
                    for (i, z) in lane.iter_mut().enumerate() {
                        *z = input
                            .iter()
                            .enumerate()
                            .fold(C64::default(), |sum, (j, &x)| {
                                sum + kernel.element(t, spin, i, j) * x
                            });
                    }
                }
            }
            let before = plan.stats();
            kernel
                .forward_batch_resident(&mut plan, spin, &slices, &mut data)
                .unwrap();
            let after = plan.stats();
            assert_eq!(after.operations - before.operations, 20);
            assert_eq!(
                after.readback_bytes - before.readback_bytes,
                (16 * data.len()) as u64
            );
            assert_eq!(
                after.upload_bytes - before.upload_bytes,
                (56 * data.len()) as u64
            );
            for (x, y) in data.iter().zip(&expected) {
                close(x.re, y.re);
                close(x.im, y.im);
            }
        }
    }
}

fn sse(ctx: &ComputeContext, backend: ResidentBackend) {
    let mut rng = Rng::seed_from_u64(351);
    let mut tf = SseTfimSampler::new(
        SseTfimModel::new(CsrGraph::chain(7, false).unwrap(), 1., 1.2, 2., 97).unwrap(),
        &mut rng,
    )
    .unwrap();
    let mut heis = SseHeisenbergSampler::new(
        SseHeisenbergModel::new(CsrGraph::chain(6, true).unwrap(), 1., 2., 80).unwrap(),
        &mut rng,
    )
    .unwrap()
    .with_compact_storage();
    let tiny = ComputeContext::cpu(1, 8).unwrap();
    assert!(tf.spin_observables_with_backend(&tiny, backend).is_err());
    assert!(heis
        .z_correlations_with_backend(&tiny, backend, &[(2, 3)])
        .is_err());
    assert!(heis
        .z_correlations_with_backend(ctx, backend, &[(6, 1)])
        .is_err());
    assert!(heis
        .static_structure_factor_z_with_backend(ctx, backend, f64::NAN)
        .is_err());
    let pairs: Vec<_> = (0..1031).map(|i| (i % 6, (i / 6) % 6)).collect();
    let limited = ComputeContext::cpu(1, 1 << 20).unwrap();
    assert!(matches!(
        heis.z_correlations_with_backend(&limited, backend, &pairs),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert_eq!(limited.reserved_bytes(), 0);
    for steps in [0, 12] {
        for _ in 0..steps {
            tf.sweep(&mut rng);
            heis.sweep(&mut rng);
        }
        let (z, m) = tf.spin_observables_with_backend(ctx, backend).unwrap();
        close(z, tf.nearest_neighbor_z());
        close(m, tf.abs_magnetization_z());
        let actual = heis
            .z_correlations_with_backend(ctx, backend, &pairs)
            .unwrap();
        assert_eq!(actual.len(), pairs.len());
        for (&(i, j), x) in pairs.iter().zip(actual) {
            close(x, heis.z_correlation(i, j));
        }
        let q = 0.71;
        let expected: f64 = pairs[..36]
            .iter()
            .map(|&(i, j)| heis.z_correlation(i, j) * (q * (i as f64 - j as f64)).cos() / 6.)
            .sum();
        close(
            heis.static_structure_factor_z_with_backend(ctx, backend, q)
                .unwrap(),
            expected,
        );
    }
}

fn segment(ctx: &ComputeContext, backend: ResidentBackend) {
    let model = SiamModel::new(-0.8, 2., 8., vec![BathLevel::new(0.3, 1.1).unwrap()]).unwrap();
    let mut s = CthybSampler::new(model, 16).unwrap();
    let mut rng = Rng::seed_from_u64(713);
    let mut samplers = vec![s.clone()];
    for _ in 0..500 {
        s.sweep(&mut rng);
        if s.orders()[0] == samplers.len() + 2 {
            samplers.push(s.clone());
        }
        if samplers.len() == 3 {
            break;
        }
    }
    assert_eq!(samplers.len(), 3);
    samplers.extend([samplers[1].clone(), samplers[0].clone()]);
    let grid: Vec<_> = (0..32).map(|i| (i as f64 + 0.5) * 0.25).collect();
    let batch = CthybSampler::green_function_grid_batch_with_backend;
    let values = batch(ctx, backend, &samplers, &grid);
    assert_eq!(values.len(), samplers.len());
    for (item, s) in values.into_iter().zip(&samplers) {
        let actual = item.unwrap();
        assert_eq!(actual.len(), grid.len());
        for (x, y) in actual
            .into_iter()
            .zip(s.green_function_grid(&grid).unwrap())
        {
            close(x, y);
        }
    }
    let tiny = ComputeContext::cpu(1, 1).unwrap();
    assert_eq!(
        batch(&tiny, backend, &samplers, &grid)
            .iter()
            .map(Result::is_ok)
            .collect::<Vec<_>>(),
        [true, false, false, false, true]
    );
    let invalid = batch(ctx, backend, &samplers, &[0., 1., f64::NAN]);
    assert_eq!(invalid.len(), samplers.len());
    assert!(invalid.iter().all(Result::is_err));
}

fn matrix(ctx: &ComputeContext, backend: ResidentBackend) {
    let mut s = MatrixCthyb::kanamori(
        2.,
        &[-0.65; 2],
        KanamoriInteraction::new(3., 2., 0.5, 0.5).unwrap(),
        vec![vec![BathLevel::new(0.38, 0.85).unwrap()]; 2],
        4,
    )
    .unwrap();
    let mut rng = Rng::seed_from_u64(82);
    let mut samplers = vec![s.clone()];
    for _ in 0..500 {
        s.step(&mut rng).unwrap();
        if s.measure().unwrap().order == samplers.len() {
            samplers.push(s.clone());
        }
        if samplers.len() == 3 {
            break;
        }
    }
    assert_eq!(samplers.len(), 3);
    samplers.push(samplers[0].clone());
    let batch = MatrixCthyb::measure_batch_with_backend;
    let values = batch(ctx, backend, &samplers);
    assert_eq!(values.len(), samplers.len());
    for (item, s) in values.into_iter().zip(&samplers) {
        let x = item.unwrap();
        let y = s.measure().unwrap();
        assert_eq!(
            (x.order, x.sign, x.denominator),
            (y.order, y.sign, y.denominator)
        );
        assert_eq!(x.green, y.green);
        assert_eq!(x.occupations, y.occupations);
    }
    let tiny = ComputeContext::cpu(1, 1).unwrap();
    assert_eq!(
        batch(&tiny, backend, &samplers)
            .iter()
            .map(Result::is_ok)
            .collect::<Vec<_>>(),
        [true, false, false, true]
    );
}

#[test]
fn worldline_modes_match_segment_integrals() {
    matsubara(
        &ComputeContext::cpu(3, 1 << 20).unwrap(),
        ResidentBackend::Cpu,
    );
}
#[test]
fn fourier_batch_matches_dense_transfer_matrices() {
    forward(
        &ComputeContext::cpu(3, 1 << 20).unwrap(),
        ResidentBackend::Cpu,
    );
}
#[test]
fn tiled_sse_agrees_with_serial_measurements() {
    // Packed host and resident panels each need slightly more than 1 MiB.
    sse(
        &ComputeContext::cpu(3, 4 << 20).unwrap(),
        ResidentBackend::Cpu,
    );
}
#[test]
fn segment_connected_orders_preserve_sample_errors() {
    segment(
        &ComputeContext::cpu(3, 1 << 20).unwrap(),
        ResidentBackend::Cpu,
    );
}
#[test]
fn matrix_signs_and_empty_orders_preserve_sample_errors() {
    matrix(
        &ComputeContext::cpu(3, 1 << 20).unwrap(),
        ResidentBackend::Cpu,
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CARLO_CUDA_WORKER and one idle CUDA device"]
fn measurements_single_device() {
    let selector = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
    assert!(!selector.is_empty() && !selector.contains(','));
    let ctx = ComputeContext::serial();
    for (name, check) in [
        (
            "Matsubara",
            matsubara as fn(&ComputeContext, ResidentBackend),
        ),
        ("Fourier", forward),
        ("SSE", sse),
        ("CT-HYB", segment),
        ("matrix CT-HYB", matrix),
    ] {
        check(&ctx, ResidentBackend::CudaNative);
        assert_eq!(ctx.reserved_bytes(), 0);
        eprintln!("{name} OK");
    }
}
