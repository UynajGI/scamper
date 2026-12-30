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
    let mut phase = AfqmcSampler::with_constraint(chain(), 8, Constraint::Phase).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
    let before = rng.clone();
    assert!(matches!(
        phase.sweep_with_context(&cpu, &mut rng),
        Err(ComputeError::Unsupported(_))
    ));
    assert_eq!(rng, before);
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
