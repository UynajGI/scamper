//! One contract for resident quantum kernels on CPU and one native device.
use carlo_rs::compute::{resident::ResidentBackend, ComputeContext, ComputeError};
use nalgebra::DMatrix;
use qmc_rs::fermion::afqmc::{Constraint, PopulationControl};
use qmc_rs::fermion::dqmc::{
    stabilized_configuration, stabilized_configuration_batch_with_backend as evaluate,
};
use qmc_rs::fermion::{AfqmcSampler, HubbardModel};
use qmc_rs::graph::CsrGraph;
use qmc_rs::variational::optimizer::matrix_free::{MatrixFreeSr, SrConvention};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn close(x: f64, y: f64) {
    assert!((x - y).abs() <= 1e-9 * (1. + y.abs()), "{x} vs {y}");
}

fn chain(beta: f64, slices: usize) -> HubbardModel {
    HubbardModel::new(CsrGraph::chain(4, false).unwrap(), 1., 2., 0., beta, slices).unwrap()
}

fn walkers(ctx: &ComputeContext, backend: ResidentBackend) {
    let model = chain(0.5, 10);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(93);
    let mut sampler = AfqmcSampler::with_paired_norm_guide(model.clone(), 7, 0.5).unwrap();
    let before = rng.clone();
    let state = format!("{sampler:?}");
    assert!(matches!(
        sampler.sweep_with_backend(ctx, backend, &mut rng),
        Err(ComputeError::Unsupported(_))
    ));
    assert_eq!(before, rng);
    assert_eq!(state, format!("{sampler:?}"));
    let unequal = AfqmcSampler::with_filling(model.clone(), 7, Constraint::Path, 2, 1).unwrap();
    for mut serial in [
        AfqmcSampler::new(model, 7).unwrap(),
        unequal
            .clone()
            .with_population_control(PopulationControl::Comb),
        unequal.clone().with_absorbing_path().unwrap(),
        unequal.with_free_projection().unwrap(),
    ] {
        let mut batch = serial.clone();
        let mut original = rng.clone();
        // Fail after field generation: enough for proposals, not the resident arena.
        let small = ComputeContext::cpu(1, 2500).unwrap();
        let before = format!("{batch:?}");
        assert!(matches!(
            batch.sweep_with_backend(&small, backend, &mut rng),
            Err(ComputeError::BudgetExceeded { .. })
        ));
        assert_eq!(before, format!("{batch:?}"));
        assert_eq!(original, rng);
        assert_eq!(small.reserved_bytes(), 0);
        for _ in 0..6 {
            serial.sweep(&mut original);
            batch.sweep_with_backend(ctx, backend, &mut rng).unwrap();
            assert_eq!(original, rng);
            assert_eq!(batch.population(), serial.population());
            assert_eq!(batch.path_acceptance(), serial.path_acceptance());
            close(batch.average_sign(), serial.average_sign());
            close(
                batch.mean_effective_samples(),
                serial.mean_effective_samples(),
            );
            let pairs = [(0, 1), (0, 3)];
            let a = batch.current_observables(&pairs);
            let b = serial.current_observables(&pairs);
            close(a.energy, b.energy);
            close(a.density, b.density);
            close(a.double_occupancy, b.double_occupancy);
            assert_eq!(a.correlations.len(), pairs.len());
            for (x, y) in a.correlations.into_iter().zip(b.correlations) {
                close(x, y);
            }
            assert_eq!(ctx.reserved_bytes(), 0);
        }
    }
}

#[test]
fn complex_walkers_replay_phase_draws_and_rollback() {
    phase_walkers(
        &ComputeContext::cpu(3, 1 << 20).unwrap(),
        ResidentBackend::Cpu,
    );
}

fn phase_walkers(ctx: &ComputeContext, backend: ResidentBackend) {
    let model = chain(0.8, 10);
    for mut serial in [
        AfqmcSampler::with_constraint(model.clone(), 7, Constraint::Phase).unwrap(),
        AfqmcSampler::with_filling(model.clone(), 7, Constraint::Phase, 2, 1)
            .unwrap()
            .with_population_control(PopulationControl::Comb),
        AfqmcSampler::with_released_phase(model.clone(), 7, 2, 1).unwrap(),
        AfqmcSampler::with_phase_norm_guide(model, 7, 2, 1).unwrap(),
    ] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2718);
        let mut original = rng.clone();
        let mut batch = serial.clone();
        for step in 0..8 {
            if step == 2 {
                // Enough to draw the fields, but not to upload both orbital blocks.
                let small = ComputeContext::cpu(1, 6800).unwrap();
                let before = format!("{batch:?}");
                assert!(matches!(
                    batch.sweep_with_backend(&small, backend, &mut rng),
                    Err(ComputeError::BudgetExceeded { .. })
                ));
                assert!(small.peak_reserved_bytes() >= 5000);
                assert_eq!(small.reserved_bytes(), 0);
                assert_eq!(before, format!("{batch:?}"));
                assert_eq!(rng, original);
            }
            serial.sweep(&mut original);
            batch.sweep_with_backend(ctx, backend, &mut rng).unwrap();
            assert_eq!(rng, original);
            assert_eq!(batch.population(), serial.population());
            assert_eq!(batch.phase_totals().1, serial.phase_totals().1);
            close(batch.mean_cos_phase(), serial.mean_cos_phase());
            close(
                batch.mean_effective_samples(),
                serial.mean_effective_samples(),
            );
            let pairs = [(0, 1), (0, 3)];
            let a = batch.current_observables(&pairs);
            let b = serial.current_observables(&pairs);
            close(a.energy, b.energy);
            close(a.density, b.density);
            close(a.double_occupancy, b.double_occupancy);
            assert_eq!(a.correlations.len(), pairs.len());
            for (x, y) in a.correlations.into_iter().zip(b.correlations) {
                close(x, y);
            }
            if let Some(signal) = serial.released_phase_signal() {
                close(batch.released_phase_signal().unwrap(), signal);
                assert!(signal.abs() < 1. - 1e-8);
            } else {
                assert!(batch.released_phase_signal().is_none());
            }
            assert_eq!(ctx.reserved_bytes(), 0);
        }
    }
}

fn fixed_fields(ctx: &ComputeContext, backend: ResidentBackend) {
    // An odd ring with a negative up-spin determinant. At nine slices the
    // full time product is still well conditioned enough for a direct inverse.
    let model =
        HubbardModel::new(CsrGraph::chain(3, true).unwrap(), 1., 4., 0.25, 2.25, 9).unwrap();
    let field: Vec<i8> = b"+--++--++-+++-++-+++---+++-"
        .iter()
        .map(|&c| if c == b'+' { 1 } else { -1 })
        .collect();
    let fields = [
        field.clone(),
        vec![1; 26],
        field.iter().map(|x| -x).collect(),
    ];
    let small = ComputeContext::cpu(1, 32).unwrap();
    assert!(evaluate(&small, backend, &model, &fields[..0])
        .unwrap()
        .is_empty());
    assert!(matches!(
        evaluate(&small, backend, &model, &fields),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert_eq!(small.reserved_bytes(), 0);
    let results = evaluate(ctx, backend, &model, &fields).unwrap();
    assert_eq!(results.len(), 3);
    assert!(matches!(
        results[1],
        Err(
            qmc_rs::capabilities::determinant::MatrixError::DimensionMismatch {
                expected: 27,
                actual: 26,
            }
        )
    ));
    for i in [0, 2] {
        let result = results[i].as_ref().unwrap();
        assert_eq!(result.sign_and_log_abs_weight().0, -1.);
        for (spin, sector) in [(1., &result.up), (-1., &result.down)] {
            let mut product = DMatrix::identity(3, 3);
            for t in 0..model.slices() {
                let slice = model.slice_matrix(spin, t, &fields[i]);
                product = DMatrix::from_fn(3, 3, |r, c| slice[(r, c)]) * product;
            }
            let shifted = product + DMatrix::identity(3, 3);
            let det = shifted.determinant();
            assert_eq!(sector.sign, det.signum());
            close(sector.log_abs_det, det.abs().ln());
            let inverse = shifted.try_inverse().unwrap();
            for r in 0..3 {
                for c in 0..3 {
                    close(sector.green[(r, c)], inverse[(r, c)]);
                }
            }
        }
    }
    // Long imaginary time: compare split-scale reference and particle-hole symmetry.
    let model = chain(32., 513);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x2173);
    let field: Vec<_> = (0..model.field_count())
        .map(|_| if rng.random::<bool>() { 1 } else { -1 })
        .collect();
    let reference = stabilized_configuration(&model, &field).unwrap();
    let result = evaluate(ctx, backend, &model, &[field])
        .unwrap()
        .remove(0)
        .unwrap();
    close(result.density_and_double_occupancy().0, 1.);
    for (actual, expected) in [(result.up, reference.up), (result.down, reference.down)] {
        assert_eq!(actual.sign, expected.sign);
        close(actual.log_abs_det, expected.log_abs_det);
        for (&a, &b) in actual.green.data().iter().zip(expected.green.data()) {
            close(a, b);
        }
    }
    assert_eq!(ctx.reserved_bytes(), 0);
}

fn conjugate_gradient(ctx: &ComputeContext, backend: ResidentBackend) {
    // E = 2x - 3y, independent x and y with covariance diag(3/4, 4).
    let sr = MatrixFreeSr::new([
        (4., vec![-1., -2.], 1.),
        (-8., vec![-1., 2.], 1.),
        (8., vec![1., -2.], 3.),
        (-4., vec![1., 2.], 3.),
    ])
    .unwrap();
    let tiny = ComputeContext::cpu(1, 64).unwrap();
    assert!(sr
        .solve_resident(
            (&tiny, backend),
            SrConvention::Relative,
            0.125,
            0.25,
            1e-12,
            4
        )
        .is_err());
    assert_eq!(tiny.reserved_bytes(), 0);
    for (mode, exact) in [
        (SrConvention::Relative, [-0.2, 0.3]),
        (SrConvention::NetKet, [-0.375, 12. / 17.]),
    ] {
        assert!(sr
            .solve_resident((ctx, backend), mode, 0.125, 0.25, 1e-12, 1)
            .is_err());
        assert_eq!(ctx.reserved_bytes(), 0);
        let (step, stats) = sr
            .solve_resident((ctx, backend), mode, 0.125, 0.25, 1e-12, 4)
            .unwrap();
        assert_eq!(step.iterations, 2);
        assert!(step.relative_residual <= 1e-12);
        assert_eq!(step.delta.len(), 2);
        for (x, y) in step.delta.into_iter().zip(exact) {
            assert!((x - y).abs() < 1e-12);
        }
        // X, shift, rhs once; two scalars per iteration, then one certified vector.
        assert_eq!(stats.upload_bytes, (4 * 2 + 2 + 2) * 8);
        assert_eq!(stats.readback_bytes, (2 * 2 + 2) * 8);
        assert_eq!(ctx.reserved_bytes(), 0);
    }
    let flat = MatrixFreeSr::new([(2., vec![3.], 1.), (2., vec![5.], 2.)]).unwrap();
    let (zero, stats) = flat
        .solve_resident((ctx, backend), SrConvention::Relative, 1., 0.25, 1e-12, 4)
        .unwrap();
    assert_eq!(zero.iterations, 0);
    assert_eq!(zero.delta, [0.]);
    // CPU short-circuits. An explicit CUDA request must actually prepare X,
    // shift and RHS even for a zero step, but must not download an iterate.
    let expected = match backend {
        ResidentBackend::Cpu => (0, 0, 0),
        ResidentBackend::CudaNative => ((2 + 1 + 1) * 8, 0, 2),
    };
    assert_eq!(
        (stats.upload_bytes, stats.readback_bytes, stats.operations),
        expected
    );
    assert_eq!(ctx.reserved_bytes(), 0);
}

#[cfg(not(feature = "cuda"))]
#[test]
fn unavailable_device_preserves_the_walkers_and_is_not_hidden_by_zero_force() {
    let ctx = ComputeContext::serial();
    let backend = ResidentBackend::CudaNative;
    let model = chain(0.5, 10);
    let mut batch = AfqmcSampler::new(model.clone(), 7).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(109);
    let saved = rng.clone();
    let before = format!("{batch:?}");
    assert!(matches!(
        batch.sweep_with_backend(&ctx, backend, &mut rng),
        Err(ComputeError::Unsupported(_))
    ));
    assert_eq!(rng, saved);
    assert_eq!(before, format!("{batch:?}"));
    assert!(matches!(
        evaluate(&ctx, backend, &model, &[vec![1; model.field_count()]]),
        Err(ComputeError::Unsupported(_))
    ));
    let flat = MatrixFreeSr::new([(2., vec![3.], 1.)]).unwrap();
    assert!(flat
        .solve_resident((&ctx, backend), SrConvention::Relative, 1., 0.25, 1e-12, 4)
        .is_err());
    assert_eq!(ctx.reserved_bytes(), 0);
}

#[test]
fn real_walkers_replay_serial_sweeps_after_rejected_workspaces() {
    for threads in [1, 3] {
        walkers(
            &ComputeContext::cpu(threads, 1 << 20).unwrap(),
            ResidentBackend::Cpu,
        );
    }
}

#[test]
fn fixed_fields_match_negative_determinants_and_low_temperature_reference() {
    fixed_fields(
        &ComputeContext::cpu(3, 1 << 20).unwrap(),
        ResidentBackend::Cpu,
    );
}

#[test]
fn resident_cg_certifies_weighted_steps_without_reuploading_vectors() {
    conjugate_gradient(
        &ComputeContext::cpu(3, 1 << 20).unwrap(),
        ResidentBackend::Cpu,
    );
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires CARLO_CUDA_WORKER with resident and solver support and one idle device"]
fn quantum_single_device() {
    let selector = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
    assert!(!selector.is_empty() && !selector.contains(','));
    let ctx = ComputeContext::serial();
    let backend = ResidentBackend::CudaNative;
    walkers(&ctx, backend);
    phase_walkers(&ctx, backend);
    eprintln!("AFQMC real, phase, released, norm replay and rollback OK");
    fixed_fields(&ctx, backend);
    eprintln!("DQMC signed determinant and low temperature OK");
    conjugate_gradient(&ctx, backend);
    eprintln!("resident SR transfers and convergence OK");
}
