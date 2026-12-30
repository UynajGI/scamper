//! Resident transforms and sparse operators must not round-trip their working set.
use carlo_rs::compute::{
    fft::{
        FftDirection::{Forward, Inverse},
        FftNormalization as Norm,
    },
    resident::ResidentBackend::{self, Cpu},
    sparse::CsrView,
    Complex64 as Z, ComputeContext,
};
use std::f64::consts::TAU;

fn transforms(ctx: &ComputeContext, backend: ResidentBackend) {
    const LIMIT: usize = 16 << 20;
    let mut arena = ctx.resident(backend, 128).unwrap();
    let base = ctx.reserved_bytes();
    let guard = arena.allocate(1).unwrap();
    arena.upload(guard, &[-31.]).unwrap();
    for shape in [&[7][..], &[3, 5], &[2, 3, 5]] {
        let n: usize = shape.iter().product();
        let slot = arena.allocate_complex(n * 2).unwrap();
        let mut input = vec![Z::default(); n * 2];
        // Delta at (-1,...,-1) and an independent DC impulse in the second batch.
        input[n - 1] = Z::new(3., -2.);
        input[n] = Z::new(-1., -4.);
        assert!(arena
            .fft(slot, shape, 2, Forward, Norm::None, LIMIT)
            .is_err());
        arena.upload_complex(slot, &input).unwrap();
        for (bad, batch) in [
            (&[][..], 2),
            (&[0], 2),
            (&[1, 1, 1, n], 2),
            (shape, 0),
            (shape, 3),
            (shape, usize::MAX),
        ] {
            assert!(arena
                .fft(slot, bad, batch, Forward, Norm::None, LIMIT)
                .is_err());
        }
        assert_eq!(arena.download_complex(slot).unwrap(), input);
        for (norm, scale) in [
            (Norm::Forward, 1. / n as f64),
            (Norm::Inverse, 1.),
            (Norm::Ortho, 1. / (n as f64).sqrt()),
            (Norm::None, 1.),
        ] {
            let before = arena.stats();
            arena.fft(slot, shape, 2, Forward, norm, LIMIT).unwrap();
            let spectrum = arena.download_complex(slot).unwrap();
            for i in 0..n {
                let mut index = i;
                let mut cycles = 0.;
                for &axis in shape.iter().rev() {
                    cycles += (index % axis) as f64 / axis as f64;
                    index /= axis;
                }
                let want = Z::from_polar(scale, TAU * cycles) * input[n - 1];
                assert!((spectrum[i] - want).norm() < 2e-12);
                assert!((spectrum[i + n] - input[n] * scale).norm() < 2e-12);
            }
            arena.fft(slot, shape, 2, Inverse, norm, LIMIT).unwrap();
            let after = arena.stats();
            assert_eq!(after.operations, before.operations + 2);
            assert_eq!(after.upload_bytes, before.upload_bytes);
            assert_eq!(after.readback_bytes, before.readback_bytes + 32 * n as u64);
            assert_eq!(after.used, 1 + 4 * n);
            assert!((base..=base + LIMIT).contains(&ctx.reserved_bytes()));
            let gain = if norm == Norm::None { n as f64 } else { 1. };
            let output = arena.download_complex(slot).unwrap();
            assert!(output
                .iter()
                .zip(&input)
                .all(|(&v, &x)| (v - x * gain).norm() < 2e-11));
        }
        arena.release_complex(slot).unwrap();
        assert!(arena
            .fft(slot, shape, 2, Forward, Norm::None, LIMIT)
            .is_err());
    }
    assert_eq!(arena.download(guard).unwrap(), [-31.]);
    assert_eq!(arena.stats().operations, 24);
    drop(arena);
    // Small cuFFT plans may not need scratch. A large prime exercises the
    // workspace handshake, including a stricter limit on a cached plan.
    let mut arena = ctx.resident(backend, 2018).unwrap();
    let slot = arena.allocate_complex(1009).unwrap();
    let input = vec![Z::new(1., -2.); 1009];
    arena.upload_complex(slot, &input).unwrap();
    let Err(carlo_rs::compute::ComputeError::BudgetExceeded {
        requested,
        available: 0,
    }) = arena.fft(slot, &[1009], 1, Forward, Norm::None, 0)
    else {
        panic!("expected nonzero workspace");
    };
    assert!(requested > 0);
    assert_eq!(arena.download_complex(slot).unwrap(), input);
    arena
        .fft(slot, &[1009], 1, Forward, Norm::None, requested)
        .unwrap();
    let spectrum = arena.download_complex(slot).unwrap();
    assert!((spectrum[0] - input[0] * 1009.).norm() < 1e-10);
    assert!(arena
        .fft(slot, &[1009], 1, Inverse, Norm::Inverse, requested - 1)
        .is_err());
    assert_eq!(arena.download_complex(slot).unwrap(), spectrum);
    assert_eq!(arena.stats().operations, 1);
    drop(arena);
    assert_eq!(ctx.reserved_bytes(), 0);
}

fn sparse(ctx: &ComputeContext, backend: ResidentBackend) {
    let offsets = [0, 3, 3, 4, 5];
    let cols = [2, 0, 2, 1, 0];
    let a = CsrView::new(4, 3, &offsets, &cols, &[2., -1., 3., -2., 4.]).unwrap();
    let empty = CsrView::new(4, 3, &[0; 5], &[], &[]).unwrap();
    let mut arena = ctx.resident(backend, 22).unwrap();
    let x = arena.allocate(3).unwrap();
    let y = arena.allocate(4).unwrap();
    let matrix = arena.upload_csr(&a).unwrap();
    assert_eq!((matrix.rows(), matrix.cols(), matrix.nnz()), (4, 3, 5));
    assert_eq!(arena.stats().used, 22);
    assert!(arena.upload_csr(&empty).is_err());
    assert!(arena.spmv(y, &matrix, x).is_err());
    arena.upload(x, &[2., -3., 5.]).unwrap();
    assert!(arena.spmv(x, &matrix, x).is_err());
    arena.spmv(y, &matrix, x).unwrap();
    assert_eq!(arena.download(y).unwrap(), [23., 0., 6., 8.]);
    arena.upload(x, &[1., 2., 3.]).unwrap();
    arena.spmv(y, &matrix, x).unwrap();
    assert_eq!(arena.download(y).unwrap(), [14., 0., -4., 4.]);
    arena.release_csr(matrix).unwrap();
    let graph = arena.upload_neighbors(&offsets, &cols, 3).unwrap();
    assert_eq!(arena.stats().used, 17);
    assert!(arena.spmv(y, &matrix, x).is_err());
    assert!(arena.release_csr(matrix).is_err());
    arena.spmv(y, &graph, x).unwrap();
    assert_eq!(arena.download(y).unwrap(), [7., 0., 2., 1.]);
    arena.release_csr(graph).unwrap();
    for weighted in [true, false] {
        let m = if weighted {
            arena.upload_csr(&empty)
        } else {
            arena.upload_neighbors(&[0; 5], &[], 3)
        }
        .unwrap();
        assert_eq!(arena.stats().used, 12);
        arena.spmv(y, &m, x).unwrap();
        assert_eq!(arena.download(y).unwrap(), [0.; 4]);
        arena.release_csr(m).unwrap();
    }
    let stats = arena.stats();
    assert_eq!((stats.used, stats.peak, stats.operations), (7, 22, 5));
    assert_eq!(stats.upload_bytes, 8 * (15 + 6 + 10 + 5 + 5));
    assert_eq!(stats.readback_bytes, 5 * 4 * 8);
    let foreign = arena.upload_csr(&a).unwrap();
    drop(arena);
    let mut arena = ctx.resident(backend, 22).unwrap();
    let x = arena.allocate(3).unwrap();
    let y = arena.allocate(4).unwrap();
    arena.upload(x, &[2., -3., 5.]).unwrap();
    let local = arena.upload_csr(&a).unwrap();
    assert!(arena.release_csr(foreign).is_err());
    assert!(arena.spmv(y, &foreign, x).is_err());
    arena.spmv(y, &local, x).unwrap();
    assert_eq!(arena.download(y).unwrap(), [23., 0., 6., 8.]);
    drop(arena);
    assert_eq!(ctx.reserved_bytes(), 0);
}

#[test]
fn in_place_fft_matches_multidimensional_impulses_and_refuses_short_workspace() {
    for threads in [1, 4] {
        transforms(&ComputeContext::cpu(threads, 32 << 20).unwrap(), Cpu);
    }
}

#[test]
fn sparse_reuse_counts_payloads_and_preserves_empty_and_duplicate_rows() {
    for threads in [1, 4] {
        sparse(&ComputeContext::cpu(threads, 4096).unwrap(), Cpu);
    }
}

#[test]
fn invalid_sparse_inputs_do_not_charge_the_arena() {
    let ctx = ComputeContext::serial();
    let mut arena = ctx.resident(Cpu, 4).unwrap();
    for (offsets, indices, cols) in [
        (&[0][..], &[][..], 1),
        (&[0, 0], &[], 0),
        (&[0, 1], &[3], 3),
        (&[0, 2, 1], &[0], 1),
        (&[0, 2], &[0], 1),
        (&[0, 3], &[0, 1, 2], 3),
    ] {
        assert!(arena.upload_neighbors(offsets, indices, cols).is_err());
    }
    assert!(arena
        .upload_csr(&CsrView::new(0, 1, &[0], &[], &[]).unwrap())
        .is_err());
    assert_eq!(arena.stats().used, 0);
    assert_eq!(arena.stats().upload_bytes, 0);
    let x = arena.allocate(1).unwrap();
    arena.upload(x, &[1.]).unwrap();
    let m = arena.upload_neighbors(&[0, 1], &[0], 1).unwrap();
    assert!(arena.spmv(x, &m, x).is_err());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires one idle GPU and a resident worker"]
fn transforms_single_device() {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
    assert!(!visible.is_empty() && !visible.contains(','));
    let ctx = ComputeContext::serial();
    transforms(&ctx, ResidentBackend::CudaNative);
    sparse(&ctx, ResidentBackend::CudaNative);
}
