//! Independent checks shared by CPU and the opt-in single-device CUDA test.
use carlo_rs::compute::dense::{DenseBackend, DenseShape};
use carlo_rs::compute::device_fft::FftBackend;
use carlo_rs::compute::fft::{FftDirection as Dir, FftNormalization as Norm};
use carlo_rs::compute::{Complex64 as Z, ComputeContext, ComputeError};
use std::f64::consts::TAU;

const SHAPE: DenseShape = DenseShape {
    rows: 2,
    inner: 3,
    cols: 4,
};
const LEFT: [f64; 6] = [1., 2., -1., 0., 3., 2.];
const RIGHT: [f64; 12] = [1., 2., 3., 4., 0., 1., 0., 2., -1., 1., 2., 0.];
const PRODUCT: [f64; 8] = [2., 3., 1., 8., -2., 5., 4., 6.];

fn rectangular_products(backend: DenseBackend) {
    let ctx = ComputeContext::cpu(3, 1 << 20).unwrap();
    let mut real = ctx.prepare_dense(backend, SHAPE, &LEFT).unwrap();
    eprintln!("DGEMM {}", real.name());
    assert_eq!(real.apply(&RIGHT).unwrap(), PRODUCT);
    assert_eq!(real.apply(&RIGHT.map(|v| -v)).unwrap(), PRODUCT.map(|v| -v));
    drop(real);
    let mut a = LEFT.map(|v| Z::new(v, 1. - v));
    a[1].im += 2f64.powi(-35);
    let plan = ctx.plan_complex_dense(backend, SHAPE).unwrap();
    let hold = ctx
        .reserve_bytes(ctx.memory_limit_bytes() - plan.workspace_bytes + 1)
        .unwrap();
    assert!(matches!(
        ctx.prepare_complex_dense(backend, SHAPE, &a),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    drop(hold);
    let mut matrix = ctx.prepare_complex_dense(backend, SHAPE, &a).unwrap();
    assert_eq!(ctx.reserved_bytes(), plan.workspace_bytes);
    assert_eq!(matrix.plan(), plan);
    eprintln!("ZGEMM {}", matrix.name());
    assert!(matches!(
        matrix.apply(&[]),
        Err(ComputeError::InvalidInput(_))
    ));
    for bad in [f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(matches!(
            matrix.apply(&[Z::new(1., bad); 12]),
            Err(ComputeError::NonFinite(_))
        ));
    }
    for offset in [-1., 3., -1.] {
        let b = RIGHT.map(|v| Z::new(v, offset + v));
        let output = matrix.apply(&b).unwrap();
        assert_eq!(output.len(), 8);
        for (i, actual) in output.iter().enumerate() {
            let expected: Z = (0..3).map(|k| a[i / 4 * 3 + k] * b[k * 4 + i % 4]).sum();
            assert_eq!(*actual, expected);
        }
    }
    drop(matrix);
    assert_eq!(ctx.reserved_bytes(), 0);
}

// Direct multidimensional DFT; the batch index must never enter the phase.
fn direct(input: &[Z], dims: &[usize], k: usize) -> Z {
    input
        .iter()
        .enumerate()
        .map(|(mut j, &v)| {
            let mut frequency = k;
            let mut cycles = 0.;
            for &n in dims.iter().rev() {
                cycles += ((j % n) * (frequency % n)) as f64 / n as f64;
                j /= n;
                frequency /= n;
            }
            v * Z::from_polar(1., -TAU * cycles)
        })
        .sum()
}

fn transforms(backend: FftBackend, threads: usize) {
    let ctx = ComputeContext::cpu(threads, 16 << 20).unwrap();
    for dims in [&[7][..], &[3, 5], &[2, 3, 5]] {
        let n = dims.iter().product::<usize>();
        let mut plan = ctx.prepare_fft(backend, dims, 3).unwrap();
        assert_eq!((plan.shape(), plan.batch()), (dims, 3));
        let charge = ctx.reserved_bytes();
        let input: Vec<_> = (0..3 * n)
            .map(|i| Z::new((i % 11) as f64 - 3., (i % 7) as f64 + (i / n) as f64))
            .collect();
        assert!(matches!(
            plan.transform(&input[..n], Dir::Forward, Norm::None),
            Err(ComputeError::InvalidInput(_))
        ));
        let mut bad = input.clone();
        bad[3 * n - 1].im = f64::NAN;
        assert!(matches!(
            plan.transform(&bad, Dir::Forward, Norm::None),
            Err(ComputeError::NonFinite(_))
        ));
        let mut max_error = 0f64;
        for (normalization, scale) in [
            (Norm::None, 1.),
            (Norm::Inverse, 1.),
            (Norm::Ortho, 1. / (n as f64).sqrt()),
            (Norm::Forward, 1. / n as f64),
        ] {
            let out = plan.transform(&input, Dir::Forward, normalization).unwrap();
            assert_eq!(out.len(), input.len());
            for (i, &value) in out.iter().enumerate() {
                let start = i / n * n;
                let error = (value - direct(&input[start..start + n], dims, i % n) * scale).norm();
                assert!(error < 2e-11, "{dims:?} {i} error={error}");
                max_error = max_error.max(error);
            }
            let back = plan.transform(&out, Dir::Inverse, normalization).unwrap();
            let gain = if normalization == Norm::None {
                n as f64
            } else {
                1.
            };
            assert_eq!(back.len(), input.len());
            assert!(back
                .iter()
                .zip(&input)
                .all(|(z, x)| (z / gain - x).norm() < 2e-12));
            assert_eq!(ctx.reserved_bytes(), charge);
        }
        eprintln!(
            "FFT {} {dims:?} batch=3 max_error={max_error:e}",
            plan.name()
        );
        drop(plan);
        assert_eq!(ctx.reserved_bytes(), 0);
    }
}

#[test]
fn complex_cpu_and_fft_match_direct_references() {
    rectangular_products(DenseBackend::Cpu);
    for threads in [1, 4] {
        transforms(FftBackend::Cpu, threads);
    }
}

#[test]
fn reject_bad_shapes_unsupported_devices_and_insufficient_memory() {
    let ctx = ComputeContext::cpu(1, 1).unwrap();
    for (dims, batch) in [(&[][..], 1), (&[3, 0], 1), (&[1, 1, 1, 1], 1), (&[1], 0)] {
        assert!(matches!(
            ctx.prepare_fft(FftBackend::Cpu, dims, batch),
            Err(ComputeError::InvalidInput(_))
        ));
    }
    for backend in [FftBackend::Cpu, FftBackend::CudaNative] {
        assert!(matches!(
            ctx.prepare_fft(backend, &[usize::MAX], 2),
            Err(ComputeError::ShapeOverflow)
        ));
    }
    assert!(matches!(
        ctx.prepare_fft(FftBackend::Cpu, &[7], 2),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert_eq!(ctx.reserved_bytes(), 0);
    let ctx = ComputeContext::serial();
    for backend in [
        DenseBackend::CudaCupy,
        DenseBackend::VulkanSoftware,
        DenseBackend::VulkanGpu,
    ] {
        assert!(matches!(
            ctx.plan_complex_dense(backend, SHAPE),
            Err(ComputeError::Unsupported(_))
        ));
    }
    assert!(matches!(
        ctx.prepare_complex_dense(DenseBackend::Cpu, SHAPE, &[Z::new(f64::NAN, 0.); 6]),
        Err(ComputeError::NonFinite(_))
    ));
    #[cfg(not(feature = "cuda"))]
    assert!(matches!(
        ctx.prepare_fft(FftBackend::CudaNative, &[3], 1),
        Err(ComputeError::Unsupported(_))
    ));
    assert_eq!(ctx.reserved_bytes(), 0);
}

#[test]
fn calibration_distinguishes_invalid_input_from_unavailable_candidate() {
    use DenseBackend::{Cpu, CudaNative, VulkanSoftware};
    let ctx = ComputeContext::cpu(1, (6 + 8) * 8).unwrap();
    for (backend, pairs) in [
        (Cpu, 12),
        (VulkanSoftware, 12),
        (CudaNative, 11),
        (CudaNative, 129),
    ] {
        assert!(matches!(
            ctx.calibrate_dense(backend, SHAPE, &LEFT, &RIGHT, pairs),
            Err(ComputeError::InvalidInput(_))
        ));
    }
    assert!(matches!(
        ctx.calibrate_dense(CudaNative, SHAPE, &LEFT, &[f64::NAN; 12], 12),
        Err(ComputeError::NonFinite(_))
    ));
    let (mut matrix, report) = ctx
        .calibrate_dense(CudaNative, SHAPE, &LEFT, &RIGHT, 12)
        .unwrap();
    assert_eq!(report.selected, Cpu);
    assert!(!report.validated && !report.reason.is_empty());
    assert!(report.pairs.is_empty() && report.speedup_ci95.is_none());
    assert_eq!(matrix.apply(&RIGHT).unwrap(), PRODUCT);
    drop(matrix);
    assert_eq!(ctx.reserved_bytes(), 0);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CARLO_CUDA_WORKER and a single idle CUDA device"]
fn native_single_device() {
    use DenseBackend::{Cpu, CudaNative};
    let selector = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
    assert!(!selector.is_empty() && !selector.contains(','));
    rectangular_products(CudaNative);
    transforms(FftBackend::CudaNative, 2);
    let ctx = ComputeContext::serial();
    let (mut matrix, report) = ctx
        .calibrate_dense(CudaNative, SHAPE, &LEFT, &RIGHT, 12)
        .unwrap();
    eprintln!("{report:?}");
    assert!(report.validated);
    assert_eq!(report.pairs.len(), 12);
    for (i, sample) in report.pairs.iter().enumerate() {
        assert_eq!(sample.cpu_first, i % 2 == 0);
        assert!(sample.cpu_ns > 0 && sample.candidate_ns > 0);
    }
    let [lower, upper] = report.speedup_ci95.unwrap();
    assert!(lower > 0. && lower <= upper);
    assert_eq!(report.selected, if lower > 1. { CudaNative } else { Cpu });
    assert_eq!(matrix.plan().backend, report.selected);
    assert_eq!(matrix.apply(&RIGHT).unwrap(), PRODUCT);
}
