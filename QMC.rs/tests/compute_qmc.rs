//! CPU integration against physical conventions and independent reference results.
use carlo_rs::{ComputeContext, ComputeError};
use qmc_rs::capabilities::determinant::DenseMatrix;
use qmc_rs::fermion::afqmc::{Constraint, PopulationControl};
use qmc_rs::fermion::dqmc::{stabilized_configuration, stabilized_configuration_batch};
use qmc_rs::fermion::{
    fft::{MomentumGrid, C64},
    ManyElectronPropagator,
};
use qmc_rs::fermion::{AfqmcSampler, HubbardModel};
use qmc_rs::graph::CsrGraph;
use qmc_rs::variational::optimizer::matrix_free::{MatrixFreeSr, SrConvention};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn chain() -> HubbardModel {
    HubbardModel::new(CsrGraph::chain(4, false).unwrap(), 1., 2., 0., 0.5, 10).unwrap()
}

#[test]
fn path_walkers_preserve_serial_population_control_and_rng() {
    let cpu = ComputeContext::cpu(3, 1 << 20).unwrap();
    let original = AfqmcSampler::new(chain(), 17).unwrap();
    for mut serial in [
        original.clone(),
        original
            .clone()
            .with_population_control(PopulationControl::Comb),
        original.with_absorbing_path().unwrap(),
    ] {
        let mut parallel = serial.clone();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(93);
        let mut reference = rng.clone();
        let tiny = ComputeContext::cpu(2, 1).unwrap();
        assert!(matches!(
            parallel.sweep_with_context(&tiny, &mut rng),
            Err(ComputeError::BudgetExceeded { .. })
        ));
        assert_eq!(rng, reference);
        for _ in 0..8 {
            serial.sweep(&mut reference);
            parallel.sweep_with_context(&cpu, &mut rng).unwrap();
            assert_eq!(rng, reference);
            assert_eq!(parallel.population(), serial.population());
            assert_eq!(parallel.path_acceptance(), serial.path_acceptance());
            assert_eq!(
                parallel.mean_effective_samples(),
                serial.mean_effective_samples()
            );
            let a = parallel.current_observables(&[(0, 1), (0, 3)]);
            let b = serial.current_observables(&[(0, 1), (0, 3)]);
            assert_eq!(
                (a.energy, a.density, a.double_occupancy, a.correlations),
                (b.energy, b.density, b.double_occupancy, b.correlations)
            );
            assert_eq!(cpu.reserved_bytes(), 0);
        }
    }
}

#[test]
fn phase_and_norm_walkers_keep_draw_order_across_window_sizes() {
    let pairs = [(0, 3), (1, 2)];
    let cpu = ComputeContext::cpu(4, 1 << 20).unwrap();
    let narrow = ComputeContext::cpu(1, 1 << 20).unwrap();
    let tiny = ComputeContext::cpu(2, 1).unwrap();
    for mut serial in [
        AfqmcSampler::with_constraint(chain(), 11, Constraint::Phase).unwrap(),
        AfqmcSampler::with_released_phase(chain(), 11, 2, 1).unwrap(),
        AfqmcSampler::with_phase_norm_guide(chain(), 11, 2, 1).unwrap(),
        AfqmcSampler::with_paired_norm_guide(chain(), 11, 0.5).unwrap(),
    ] {
        let mut parallel = serial.clone();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
        let mut control = rng.clone();
        assert!(matches!(
            parallel.sweep_with_context(&tiny, &mut rng),
            Err(ComputeError::BudgetExceeded { .. })
        ));
        assert!(parallel
            .sample_back_propagated_with_context(&tiny, &mut rng, 2, &pairs)
            .is_err());
        assert_eq!(tiny.reserved_bytes(), 0);
        assert_eq!(rng, control);
        for ctx in [&cpu, &narrow, &cpu] {
            serial.sweep(&mut control);
            parallel.sweep_with_context(ctx, &mut rng).unwrap();
            assert_eq!(rng, control);
            let a = serial
                .sample_back_propagated(&mut control, 2, &pairs)
                .unwrap();
            let b = parallel
                .sample_back_propagated_with_context(ctx, &mut rng, 2, &pairs)
                .unwrap();
            assert_eq!(rng, control);
            let (a_phase, a_count) = serial.phase_totals();
            let (b_phase, b_count) = parallel.phase_totals();
            assert_eq!((a_phase.to_bits(), a_count), (b_phase.to_bits(), b_count));
            assert_eq!(
                serial.released_phase_signal(),
                parallel.released_phase_signal()
            );
            for (x, y) in [(a.mixed, b.mixed), (a.back_propagated, b.back_propagated)] {
                assert_eq!(x.energy, y.energy);
                assert_eq!(x.density, y.density);
                assert_eq!(x.double_occupancy, y.double_occupancy);
                assert_eq!(x.effective_samples, y.effective_samples);
                assert_eq!(x.cos_phase.to_bits(), y.cos_phase.to_bits());
                assert_eq!(x.correlations, y.correlations);
            }
            assert_eq!(ctx.reserved_bytes(), 0);
        }
    }
}

#[test]
fn segment_grid_batch_preserves_configurations_and_refuses_invalid_grids() {
    use qmc_rs::impurity::{BathLevel, CthybSampler, SiamModel};
    let cpu = ComputeContext::cpu(3, 1 << 20).unwrap();
    let samplers = [0, 3, 7, 12].map(|steps| {
        let model = SiamModel::new(-0.8, 2., 2., vec![BathLevel::new(0.3, 0.7).unwrap()]).unwrap();
        let mut s = CthybSampler::new(model, 16).unwrap();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(82 + steps);
        for _ in 0..steps {
            s.sweep(&mut rng);
        }
        s
    });
    let grid = [0.25, 0.75, 1.25, 1.75];
    let batch = CthybSampler::green_function_grid_batch(&cpu, &samplers, &grid);
    assert_eq!(batch.len(), samplers.len());
    for (s, result) in samplers.iter().zip(batch) {
        let values = result.unwrap();
        assert_eq!(values, s.green_function_grid(&grid).unwrap());
        assert!(values.iter().all(|x| x.is_finite()));
    }
    for invalid in [&[0.25][..], &[0.25, 0.75, 1.4], &[0.25, 0.75, f64::NAN]] {
        let results = CthybSampler::green_function_grid_batch(&cpu, &samplers, invalid);
        assert_eq!(results.len(), samplers.len());
        assert!(results.iter().all(Result::is_err), "grid: {invalid:?}");
    }
}

#[test]
fn matrix_cthyb_keeps_signed_measurements_together() {
    use qmc_rs::impurity::fermionic::{BathLevel, KanamoriInteraction, MatrixCthyb};
    let cpu = ComputeContext::cpu(3, 1 << 20).unwrap();
    let samplers = [0, 11, 22, 33].map(|steps| {
        let mut s = MatrixCthyb::kanamori(
            2.,
            &[-0.65; 2],
            KanamoriInteraction::new(3., 2., 0.5, 0.5).unwrap(),
            vec![vec![BathLevel::new(0.38, 0.52).unwrap()]; 2],
            4,
        )
        .unwrap();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(71 + steps);
        for _ in 0..steps {
            s.step(&mut rng).unwrap();
        }
        s
    });
    let batch = MatrixCthyb::measure_batch(&cpu, &samplers);
    assert_eq!(batch.len(), samplers.len());
    for (s, result) in samplers.iter().zip(batch) {
        let x = result.unwrap();
        let y = s.measure().unwrap();
        assert_eq!(
            (x.order, x.sign, x.denominator),
            (y.order, y.sign, y.denominator)
        );
        assert_eq!(x.occupations, y.occupations);
        assert_eq!(x.green, y.green);
    }
}

#[test]
fn dqmc_batch_matches_both_spin_sectors_across_stabilization_blocks() {
    let model = chain();
    let fields = [
        vec![1; model.field_count()],
        vec![-1; 3],
        (0..model.field_count())
            .map(|i| if i % 3 == 0 { -1 } else { 1 })
            .collect(),
    ];
    let cpu = ComputeContext::cpu(3, 1 << 20).unwrap();
    let batch = stabilized_configuration_batch(&cpu, &model, &fields).unwrap();
    assert_eq!(batch.len(), 3);
    assert!(batch[1].is_err());
    for i in [0, 2] {
        let reference = stabilized_configuration(&model, &fields[i]).unwrap();
        let result = batch[i].as_ref().unwrap();
        assert_eq!(
            result.sign_and_log_abs_weight(),
            reference.sign_and_log_abs_weight()
        );
        assert_eq!(result.up.green.data(), reference.up.green.data());
        assert_eq!(result.down.green.data(), reference.down.green.data());
    }
    assert_eq!(cpu.reserved_bytes(), 0);
    let small = ComputeContext::cpu(1, 1).unwrap();
    assert!(matches!(
        stabilized_configuration_batch(&small, &model, &fields),
        Err(ComputeError::BudgetExceeded { .. })
    ));
}

#[test]
fn rectangular_momentum_transform_matches_plane_waves() {
    let grid = MomentumGrid::square(5, 4).unwrap();
    let input: Vec<_> = (0..20)
        .map(|i| C64::new(f64::from(i % 3), f64::from(i % 7) - 3.))
        .collect();
    let mut scratch = vec![C64::default(); grid.scratch_width()];
    let mut line = scratch.clone();
    let mut data = input.clone();
    grid.transform_into(&mut data, false, &mut scratch, &mut line);
    let mut legacy = input.clone();
    grid.transform_into(
        &mut legacy,
        false,
        &mut [C64::default(); 5],
        &mut [C64::default(); 5],
    );
    assert_eq!(legacy, data);
    for (k, &actual) in data.iter().enumerate() {
        let exact = input
            .iter()
            .enumerate()
            .fold(C64::default(), |acc, (r, &x)| {
                acc + x * grid.plane_phase(k, r).conj()
            });
        assert!((actual - exact).abs() < 1e-11);
    }
    grid.inverse_transform(&mut data);
    for (actual, expected) in data.iter().zip(input) {
        assert!((*actual - expected).abs() < 1e-12);
    }
}

#[test]
fn batched_momentum_uses_grid_order_and_commits_only_on_success() {
    use carlo_rs::compute::device_fft::FftBackend;

    let ctx = ComputeContext::cpu(3, 1 << 20).unwrap();
    let grid = MomentumGrid::square(5, 3).unwrap();
    let input: Vec<_> = (0..30)
        .map(|i| C64::new(f64::from(i % 7), f64::from(i % 11) - 2.))
        .collect();
    let mut data = input.clone();
    let mut wrong = ctx.prepare_fft(FftBackend::Cpu, &[5, 3], 2).unwrap();
    assert!(grid
        .transform_batch_with_plan(&mut wrong, &mut data, false)
        .is_err());
    let mut plan = ctx.prepare_fft(FftBackend::Cpu, &[3, 5], 2).unwrap();
    assert!(grid
        .transform_batch_with_plan(&mut plan, &mut data[..15], false)
        .is_err());
    assert_eq!(data, input);
    data[29].im = f64::INFINITY;
    let invalid = data.clone();
    assert!(matches!(
        grid.transform_batch_with_plan(&mut plan, &mut data, false),
        Err(ComputeError::NonFinite(_))
    ));
    assert_eq!(data, invalid);
    data[29] = input[29];
    grid.transform_batch_with_plan(&mut plan, &mut data, false)
        .unwrap();
    for (source, row) in input
        .as_chunks::<15>()
        .0
        .iter()
        .zip(data.as_chunks::<15>().0)
    {
        for (k, &actual) in row.iter().enumerate() {
            let expected = source
                .iter()
                .enumerate()
                .fold(C64::default(), |sum, (j, &v)| {
                    sum + v * grid.plane_phase(k, j).conj()
                });
            assert!((actual - expected).abs() < 1e-11);
        }
    }
    grid.transform_batch_with_plan(&mut plan, &mut data, true)
        .unwrap();
    assert!(data.iter().zip(input).all(|(&x, y)| (x - y).abs() < 1e-12));
}

#[test]
fn green_batch_isolates_a_singular_product_and_preserves_the_inputs() {
    let products = [
        vec![1., 2., 0., 3.],
        vec![-1., 0., 0., -1.],
        vec![2., 1., -1., 4.],
    ]
    .map(|entries| {
        let mut p = ManyElectronPropagator::new(2, 1).unwrap();
        p.push(&DenseMatrix::from_row_major(2, 2, entries).unwrap())
            .unwrap();
        p
    });
    let limited = ComputeContext::cpu(1, 1).unwrap();
    assert!(matches!(
        ManyElectronPropagator::green_function_batch(&limited, &products),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    let originals = products.each_ref().map(|p| p.product());
    for threads in [1, 3] {
        let ctx = ComputeContext::cpu(threads, 1 << 20).unwrap();
        let reports = ManyElectronPropagator::green_function_batch(&ctx, &products).unwrap();
        assert_eq!(reports.len(), 3);
        assert!(reports[1].is_err());
        for i in [0, 2] {
            let report = reports[i].as_ref().unwrap();
            let reference = products[i].green_function().unwrap();
            assert!(report.relative_residual < 1e-12);
            for (x, y) in report.green.data().iter().zip(reference.data()) {
                assert!((x - y).abs() < 1e-12);
            }
        }
        for (p, before) in products.iter().zip(&originals) {
            assert_eq!(p.product().data(), before.data());
        }
        assert_eq!(ctx.reserved_bytes(), 0);
    }
}

fn weighted_sr_oracle(backend: carlo_rs::compute::dense::DenseBackend) {
    // Independent x = ±1 with P(+1) = 3/4 and uniform y = ±2. For E = 2x - 3y,
    // covariance = diag(3/4, 4), force = (3/2, -12), so no CG is needed here.
    let sr = MatrixFreeSr::new([
        (4., vec![-1., -2.], 1.),
        (-8., vec![-1., 2.], 1.),
        (8., vec![1., -2.], 3.),
        (-4., vec![1., 2.], 3.),
    ])
    .unwrap();
    for threads in [1, 3] {
        let ctx = ComputeContext::cpu(threads, 8192).unwrap();
        for (mode, expected) in [
            (SrConvention::Relative, [-0.2, 0.3]),
            (SrConvention::NetKet, [-0.375, 12. / 17.]),
        ] {
            let step = sr
                .solve_with_backend((&ctx, backend), mode, 0.125, 0.25, 1e-12, 4)
                .unwrap();
            assert_eq!(step.delta.len(), 2);
            for (value, exact) in step.delta.iter().zip(expected) {
                assert!((value - exact).abs() < 1e-12, "{step:?}");
            }
            assert!(step.relative_residual <= 1e-12);
            assert_eq!(ctx.reserved_bytes(), 0);
        }
    }
}

#[test]
#[cfg_attr(
    feature = "gpu-wgpu",
    ignore = "requires VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json"
)]
fn zero_force_does_not_mask_an_unavailable_explicit_backend() {
    use carlo_rs::compute::dense::DenseBackend;
    let flat = MatrixFreeSr::new([(2., vec![3.], 1.), (2., vec![5.], 2.)]).unwrap();
    let ctx = ComputeContext::cpu(2, 8192).unwrap();
    let solve = |backend| {
        flat.solve_with_backend((&ctx, backend), SrConvention::Relative, 1., 0.1, 1e-10, 2)
    };
    assert_eq!(solve(DenseBackend::Cpu).unwrap().delta, [0.]);
    assert!(solve(DenseBackend::VulkanGpu).is_err());
    assert_eq!(ctx.reserved_bytes(), 0);
    // Existing CPU fast path needs only the vectors, not projection scratch.
    let tiny = ComputeContext::cpu(2, 7 * 8).unwrap();
    assert_eq!(
        flat.solve_with_context(&tiny, SrConvention::Relative, 1., 0.1, 1e-10, 2)
            .unwrap()
            .iterations,
        0
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CARLO_CUDA_WORKER built with CARLO_RESIDENT and one idle CUDA device"]
fn weighted_sr_single_device() {
    let selector = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
    assert!(!selector.is_empty() && !selector.contains(','));
    weighted_sr_oracle(carlo_rs::compute::dense::DenseBackend::CudaNative);
}

#[test]
fn weighted_sr_has_the_analytic_cpu_step() {
    weighted_sr_oracle(carlo_rs::compute::dense::DenseBackend::Cpu);
}

#[cfg(feature = "gpu-wgpu")]
#[test]
#[ignore = "requires VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json"]
fn weighted_sr_projects_on_lavapipe_and_checks_the_cpu_residual() {
    weighted_sr_oracle(carlo_rs::compute::dense::DenseBackend::VulkanSoftware);
}

#[test]
fn matrix_free_parallel_projection_matches_weighted_serial_solution() {
    let sr = MatrixFreeSr::new((0..513).map(|i| {
        let x = f64::from(i % 7) - 3.;
        let y = f64::from(i % 11) - 5.;
        (x - 2. * y, vec![x, y, x * y], 1. + f64::from(i % 3))
    }))
    .unwrap();
    let cpu = ComputeContext::cpu(3, 1 << 20).unwrap();
    for convention in [SrConvention::Relative, SrConvention::NetKet] {
        let reference = sr.solve(convention, 0.2, 0.03, 1e-11, 12).unwrap();
        let step = sr
            .solve_with_context(&cpu, convention, 0.2, 0.03, 1e-11, 12)
            .unwrap();
        assert_eq!(step.delta, reference.delta);
        assert_eq!(step.iterations, reference.iterations);
        assert!(step.relative_residual <= 1e-11);
        assert_eq!(cpu.reserved_bytes(), 0);
    }
    let small = ComputeContext::cpu(2, 3 * 7 * 8).unwrap();
    assert!(sr
        .solve_with_context(&small, SrConvention::Relative, 0.2, 0.03, 1e-11, 12)
        .is_err());
    assert_eq!(small.reserved_bytes(), 0);
}
