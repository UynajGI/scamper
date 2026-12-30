//! Fixed-shape matrix products: exact dyadic inputs, column and row tails.
use carlo_rs::compute::dense::{DenseBackend, DenseShape};
use carlo_rs::{ComputeContext, ComputeError};
use DenseBackend::{Cpu, CudaCupy, VulkanGpu, VulkanSoftware};

const SHAPE: DenseShape = DenseShape {
    rows: 9,
    inner: 5,
    cols: 11,
};

fn products(backend: DenseBackend, threads: usize) {
    let DenseShape { rows, inner, cols } = SHAPE;
    let plan = ComputeContext::serial().plan_dense(backend, SHAPE).unwrap();
    assert_eq!(plan.backend, backend);
    assert_eq!(plan.shape, SHAPE);
    let transfer = (
        plan.initial_upload_bytes,
        plan.upload_bytes,
        plan.readback_bytes,
    );
    if backend == Cpu {
        assert_eq!(transfer, (0, 0, 0));
        assert_eq!(plan.workspace_bytes, (rows * inner + rows * cols) * 8);
    } else {
        assert_eq!(
            transfer,
            (rows * inner * 8, inner * cols * 8, rows * cols * 8)
        );
    }
    let ctx = ComputeContext::cpu(threads, plan.workspace_bytes).unwrap();
    let mut left: Vec<_> = (0..rows * inner).map(|i| i as f64 - 19.).collect();
    left[0] += 2f64.powi(-33); // A single-precision implementation loses this bit.
    let hold = ctx.reserve_bytes(1).unwrap();
    assert!(matches!(
        ctx.prepare_dense(backend, SHAPE, &left),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    drop(hold);
    let mut matrix = ctx.prepare_dense(backend, SHAPE, &left).unwrap();
    assert_eq!(ctx.reserved_bytes(), plan.workspace_bytes);
    assert_eq!(matrix.plan(), plan);
    assert!(!matrix.name().is_empty());
    eprintln!("{backend:?} {} {plan:?}", matrix.name());
    assert!(matches!(
        matrix.apply(&[]),
        Err(ComputeError::InvalidInput(_))
    ));
    for value in [f64::NAN, f64::NEG_INFINITY, f64::MAX] {
        assert!(matches!(
            matrix.apply(&vec![value; inner * cols]),
            Err(ComputeError::NonFinite(_))
        ));
    }
    for shift in [0, 7, 0] {
        let right: Vec<_> = (0..inner * cols)
            .map(|i| ((i + shift) % 13) as f64 - 6.)
            .collect();
        let mut reference = vec![0.; rows * cols];
        for (a, out) in left
            .chunks_exact(inner)
            .zip(reference.chunks_exact_mut(cols))
        {
            for (&x, b) in a.iter().zip(right.chunks_exact(cols)) {
                for (sum, y) in out.iter_mut().zip(b) {
                    *sum += x * y;
                }
            }
        }
        assert_eq!(matrix.apply_profiled(&right).unwrap().values, reference);
        assert_eq!(ctx.reserved_bytes(), plan.workspace_bytes);
    }
    drop(matrix);
    assert_eq!(ctx.reserved_bytes(), 0);
}

#[test]
fn cpu_reuses_resident_left_and_recovers_after_bad_input() {
    for threads in [1, 4] {
        products(Cpu, threads);
    }
}

#[test]
fn preview_checks_all_dimensions_before_allocation() {
    let ctx = ComputeContext::serial();
    for (rows, inner, cols) in [
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 0),
        (usize::MAX, 2, 1),
        (1, 2, usize::MAX),
        (65536, 1, 65536),
    ] {
        let error = ctx
            .plan_dense(Cpu, DenseShape { rows, inner, cols })
            .unwrap_err();
        if [rows, inner, cols].contains(&0) {
            assert!(matches!(error, ComputeError::InvalidInput(_)));
        } else {
            assert_eq!(error, ComputeError::ShapeOverflow);
        }
    }
    assert!(matches!(
        ctx.prepare_dense(Cpu, SHAPE, &[1.]),
        Err(ComputeError::InvalidInput(_))
    ));
    assert!(matches!(
        ctx.prepare_dense(Cpu, SHAPE, &[f64::INFINITY; 45]),
        Err(ComputeError::NonFinite(_))
    ));
    for (backend, enabled) in [
        (CudaCupy, cfg!(feature = "cuda")),
        (VulkanGpu, cfg!(feature = "gpu-wgpu")),
        (VulkanSoftware, cfg!(feature = "gpu-wgpu")),
    ] {
        let result = ctx.plan_dense(backend, SHAPE);
        if enabled {
            let plan = result.unwrap();
            assert_eq!(plan.backend, backend);
            assert_eq!(plan.workspace_bytes, 8 * (2 * 45 + 2 * 55 + 3 * 99));
        } else {
            assert!(matches!(result, Err(ComputeError::Unsupported(_))));
        }
    }
    assert_eq!(ctx.peak_reserved_bytes(), 0);
}

#[cfg(feature = "gpu-wgpu")]
#[test]
#[ignore = "requires VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json"]
fn lavapipe_f64_is_not_a_hardware_adapter() {
    let ctx = ComputeContext::serial();
    assert!(matches!(
        ctx.prepare_dense(VulkanGpu, SHAPE, &[1.; 45]),
        Err(ComputeError::Unsupported(_))
    ));
    assert_eq!(ctx.reserved_bytes(), 0);
    products(VulkanSoftware, 2);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CuPy and exactly one explicitly selected CUDA GPU"]
fn cuda_cupy_resident_products() {
    let selector = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
    assert!(!selector.is_empty() && !selector.contains(','));
    products(CudaCupy, 2);
}
