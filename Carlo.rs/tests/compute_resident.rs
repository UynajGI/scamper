//! Identical CPU and single-device contracts, with no intermediate host reads.
use carlo_rs::compute::{
    dense::{DenseBackend, DenseShape},
    resident::ResidentBackend::{self, Cpu, CudaNative},
    ComputeContext, ComputeError, RngEvent,
};
use carlo_rs::RngStreamKey;

#[test]
fn arena_charges_the_context_and_handles_belong_to_one_generation() {
    let ctx = ComputeContext::cpu(2, 63).unwrap();
    assert!(matches!(
        ctx.resident(Cpu, 8),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert!(ctx.resident(Cpu, usize::MAX).is_err());
    assert!(ctx.resident(Cpu, 0).is_err());
    assert_eq!(ctx.reserved_bytes(), 0);
    let ctx = ComputeContext::serial();
    let mut a = ctx.resident(Cpu, 7).unwrap();
    let mut b = ctx.resident(Cpu, 7).unwrap();
    let x = a.allocate(7).unwrap();
    let y = b.allocate(7).unwrap();
    assert!(a.allocate(1).is_err());
    assert!(a.allocate(0).is_err());
    a.upload(x, &[1.; 7]).unwrap();
    b.upload(y, &[2.; 7]).unwrap();
    assert!(a.download(y).is_err());
    assert!(a.upload(y, &[0.; 7]).is_err());
    assert!(a.release(y).is_err());
    assert_eq!(a.stats().used, 7);
    a.release(x).unwrap();
    assert_eq!((a.stats().used, a.stats().peak), (0, 7));
    let new = a.allocate(7).unwrap();
    assert!(a.download(new).is_err());
    a.upload(new, &[3.; 7]).unwrap();
    assert!(a.download(x).is_err());
    assert!(a.release(x).is_err());
    assert!(a.multiply(x, new, new).is_err());
    assert_eq!(a.download(new).unwrap(), [3.; 7]);
    assert_eq!(b.download(y).unwrap(), [2.; 7]);
    drop((a, b));
    assert_eq!(ctx.reserved_bytes(), 0);
    #[cfg(not(feature = "cuda"))]
    assert!(matches!(
        ctx.resident(CudaNative, 8),
        Err(ComputeError::Unsupported(_))
    ));
}

fn chain(ctx: &ComputeContext, backend: ResidentBackend) {
    let mut s = ctx.resident(backend, 13).unwrap();
    eprintln!("resident {}", s.name());
    let a = s.allocate(3).unwrap();
    let b = s.allocate(3).unwrap();
    let c = s.allocate(3).unwrap();
    let d = s.allocate(3).unwrap();
    let z = s.allocate(1).unwrap();
    assert!(s.upload(a, &[1., 2.]).is_err());
    assert!(s.upload(a, &[1., f64::INFINITY, 0.]).is_err());
    assert!(s.download(a).is_err());
    s.upload(a, &[1., -2., 3.]).unwrap();
    assert!(s.multiply(c, a, b).is_err());
    assert!(s.download(c).is_err());
    s.upload(b, &[4., 1., -2.]).unwrap();
    assert!(s.multiply(a, a, b).is_err());
    assert!(s.axpy(d, a, b, f64::NAN).is_err());
    assert!(s.dot(d, a, b).is_err());
    assert!(s.multiply(z, a, b).is_err());
    s.multiply(c, a, b).unwrap(); // [4,-2,-6]
    s.axpy(d, c, a, -0.5).unwrap(); // [-1,-1,6]
    s.dot(z, d, b).unwrap();
    let stats = s.stats();
    assert_eq!((stats.capacity, stats.used, stats.peak), (13, 13, 13));
    assert_eq!(
        (stats.upload_bytes, stats.readback_bytes, stats.operations),
        (48, 0, 3)
    );
    assert_eq!(s.download(z).unwrap(), [-17.]);
    assert_eq!(s.stats().readback_bytes, 8);
    assert_eq!(s.download(d).unwrap(), [-1., -1., 6.]);
    assert_eq!(s.stats().readback_bytes, 32);
    s.release(c).unwrap();
    let replacement = s.allocate(3).unwrap();
    assert!(s.download(replacement).is_err());
    assert!(s.download(c).is_err());
    s.multiply(replacement, a, a).unwrap();
    assert_eq!(s.download(replacement).unwrap(), [1., 4., 9.]);
}

fn transposes(ctx: &ComputeContext, backend: ResidentBackend) {
    let mut s = ctx.resident(backend, 26).unwrap();
    let a = s.allocate(6).unwrap();
    let b = s.allocate(12).unwrap();
    let out = s.allocate(8).unwrap();
    let shape = DenseShape {
        rows: 2,
        inner: 3,
        cols: 4,
    };
    for (ta, left) in [
        (false, [1., 2., 3., -2., 0., 1.]),
        (true, [1., -2., 2., 0., 3., 1.]),
    ] {
        s.upload(a, &left).unwrap();
        for (tb, right) in [
            (false, [1., 2., 3., 4., 0., -1., 2., 1., 3., 2., -1., 0.]),
            (true, [1., 0., 3., 2., -1., 2., 3., 2., -1., 4., 1., 0.]),
        ] {
            s.upload(b, &right).unwrap();
            s.gemm(out, a, b, shape, ta, tb).unwrap();
            assert_eq!(
                s.download(out).unwrap(),
                [10., 6., 4., 6., 1., -2., -7., -8.],
                "ta={ta} tb={tb}"
            );
        }
    }
    for rows in [0, 3, usize::MAX] {
        assert!(s
            .gemm(out, a, b, DenseShape { rows, ..shape }, false, false)
            .is_err());
    }
    assert_eq!(s.stats().operations, 4);
}

fn draws(ctx: &ComputeContext, backend: ResidentBackend) {
    const N: usize = 8192 + 7; // One complete pinned page plus a short tail.
    let mut s = ctx.resident(backend, N).unwrap();
    let buf = s.allocate(N).unwrap();
    let mut event = RngEvent {
        key: RngStreamKey::new(u64::MAX)
            .with_task(9)
            .with_chain(13)
            .with_run(1)
            .with_substream(5)
            .with_thread(7),
        step: 1 << 61,
        sample: 0,
        purpose: 37,
        draw: u64::MAX,
    };
    for start in [0, (1 << 32) - 3, u64::MAX - (N as u64 - 1)] {
        event.sample = start;
        s.uniform(buf, event).unwrap();
        for (index, actual) in s.download(buf).unwrap().iter().enumerate() {
            let reference = RngEvent {
                sample: start + index as u64,
                ..event
            }
            .uniform();
            assert_eq!(actual.to_bits(), reference.to_bits(), "{start} + {index}");
        }
    }
    event.sample += 1;
    assert!(s.uniform(buf, event).is_err());
    let stats = s.stats();
    assert_eq!(stats.upload_bytes, 0);
    assert_eq!(stats.readback_bytes as usize, 3 * N * 8);
    assert_eq!(stats.operations, 3);
    let page: Vec<_> = (0..N).map(|i| i as f64 - 0.25).collect();
    s.upload(buf, &page).unwrap();
    assert_eq!(s.download(buf).unwrap(), page);
    assert_eq!(s.stats().upload_bytes, (N * 8) as u64);
}

fn column_batches(ctx: &ComputeContext, backend: ResidentBackend) {
    use nalgebra::DMatrix;
    let shape = DenseShape {
        rows: 2,
        inner: 3,
        cols: 4,
    };
    let mut s = ctx.resident(backend, 78).unwrap();
    let a = s.allocate(18).unwrap();
    let b = s.allocate(36).unwrap();
    let dst = s.allocate(24).unwrap();
    let left: Vec<_> = (0..18).map(|i| f64::from(i - 7)).collect();
    let right: Vec<_> = (0..36).map(|i| f64::from(i * i % 17 - 8)).collect();
    s.upload(a, &left).unwrap();
    assert!(s.gemm_batch(dst, a, b, shape, 3).is_err());
    s.upload(b, &right).unwrap();
    let square = DenseShape {
        rows: 3,
        inner: 3,
        cols: 3,
    };
    assert!(s.gemm_batch(a, a, a, square, 2).is_err());
    for count in [0, 2, 4, usize::MAX] {
        assert!(s.gemm_batch(dst, a, b, shape, count).is_err());
    }
    for inner in [0, usize::MAX] {
        assert!(s
            .gemm_batch(dst, a, b, DenseShape { inner, ..shape }, 3)
            .is_err());
    }
    assert!(s.download(dst).is_err());
    s.gemm_batch(dst, a, b, shape, 3).unwrap();
    assert_eq!(s.stats().operations, 1);
    assert_eq!(s.stats().upload_bytes, 54 * 8);
    assert_eq!(s.stats().readback_bytes, 0);
    let output = s.download(dst).unwrap();
    assert_eq!(output.len(), 24);
    for (i, chunk) in output.as_chunks::<8>().0.iter().enumerate() {
        let x = DMatrix::from_column_slice(2, 3, &left[i * 6..][..6]);
        let y = DMatrix::from_column_slice(3, 4, &right[i * 12..][..12]);
        assert_eq!(chunk, (x * y).as_slice());
    }
    s.release(a).unwrap();
    let replacement = s.allocate(18).unwrap();
    s.upload(replacement, &[0.; 18]).unwrap();
    assert!(s.gemm_batch(dst, a, b, shape, 3).is_err());
    assert_eq!(s.download(dst).unwrap(), output);
    s.gemm_batch(dst, replacement, b, shape, 3).unwrap();
    assert_eq!(s.download(dst).unwrap(), [0.; 24]);
}

fn complex_diagonal(ctx: &ComputeContext, backend: ResidentBackend) {
    use carlo_rs::compute::Complex64;
    const N: usize = 513;
    let mut s = ctx.resident(backend, 8 * N).unwrap();
    let src = s.allocate_complex(N).unwrap();
    let dst = s.allocate_complex(N).unwrap();
    let short = s.allocate_complex(N - 1).unwrap();
    let factors = s.allocate(N).unwrap();
    let wrong = s.allocate(N - 1).unwrap();
    let input: Vec<_> = (0..N)
        .map(|i| Complex64::new(i as f64 - 1., 0.5 - i as f64))
        .collect();
    let scale: Vec<_> = (0..N).map(|i| (i % 7) as f64 - 3.).collect();
    s.upload_complex(src, &input).unwrap();
    assert!(s.scale_complex(dst, src, factors).is_err());
    s.upload(factors, &scale).unwrap();
    s.upload(wrong, &scale[1..]).unwrap();
    assert!(s.scale_complex(src, src, factors).is_err());
    assert!(s.scale_complex(short, src, factors).is_err());
    assert!(s.scale_complex(dst, src, wrong).is_err());
    assert!(s.download_complex(dst).is_err());
    s.scale_complex(dst, src, factors).unwrap();
    assert_eq!(s.stats().operations, 1);
    assert_eq!(s.stats().readback_bytes, 0);
    let expected: Vec<_> = input.iter().zip(scale).map(|(z, x)| z * x).collect();
    assert_eq!(s.download_complex(dst).unwrap(), expected);
    assert_eq!(s.download_complex(src).unwrap(), input);
}

fn exercise(ctx: ComputeContext, backend: ResidentBackend) {
    complex_diagonal(&ctx, backend);
    column_batches(&ctx, backend);
    chain(&ctx, backend);
    transposes(&ctx, backend);
    draws(&ctx, backend);
    let rows = [vec![1., 2.], vec![0., -1.], vec![3., 0.]];
    let dense = match backend {
        Cpu => DenseBackend::Cpu,
        CudaNative => DenseBackend::CudaNative,
    };
    let mut gram = ctx
        .shifted_gram_with_backend(dense, &rows, &[0.5, 2.])
        .unwrap();
    for x in [[1., -1.], [0., 3.], [-2., 5.]] {
        let mut out = [0.; 2];
        gram.apply(&x, &mut out).unwrap();
        assert_eq!(out, [10.5 * x[0] + 2. * x[1], 2. * x[0] + 7. * x[1]]);
        let mut reference = [0.; 2];
        gram.apply_reference(&x, &mut reference).unwrap();
        assert_eq!(out, reference);
    }
    drop(gram);
    assert_eq!(ctx.reserved_bytes(), 0);
}

#[test]
fn cpu_sessions_replay_transposes_draws_and_resident_chains() {
    for threads in [1, 4] {
        exercise(ComputeContext::cpu(threads, 1 << 20).unwrap(), Cpu);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CARLO_CUDA_WORKER built with CARLO_RESIDENT and one idle CUDA device"]
fn resident_single_device() {
    let selector = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
    assert!(!selector.is_empty() && !selector.contains(','));
    exercise(ComputeContext::serial(), CudaNative);
}
