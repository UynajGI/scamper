//! Shared CPU and single-device acceptance for fixed-size solvers and complex arenas.
use carlo_rs::compute::{
    dense::DenseShape,
    linalg::MatrixOp::{self, Adjoint, Normal, Transpose},
    resident::{
        ComplexProduct,
        ResidentBackend::{self, Cpu, CudaNative},
    },
    Complex64, ComputeContext, ComputeError,
};
use nalgebra::DMatrix;

fn close(actual: &DMatrix<f64>, expected: &DMatrix<f64>) {
    let error = (actual - expected).norm();
    assert!(
        error <= 1e-12 * expected.norm().max(1.),
        "error={error}: {actual} vs {expected}"
    );
}

fn factor_and_solve(backend: ResidentBackend) {
    // Two successive pivot swaps distinguish a permutation from its inverse.
    let a = DMatrix::from_row_slice(3, 3, &[0., 1., 3., 5., 2., 1., 1., 6., -1.]);
    let x = DMatrix::from_row_slice(3, 2, &[4., -1., 2., 3., -3., 0.5]);
    let b = &a * &x;
    let zero = DMatrix::zeros(3, 3);
    let ctx = ComputeContext::serial();
    let mut plan = ctx.prepare_solver(backend, 3, 2).unwrap();
    let bytes = plan.workspace_bytes();
    eprintln!("solver {} workspace={bytes}", plan.name());
    assert_eq!(plan.name() == "carlo-cpu", backend == Cpu);
    assert!(bytes > 0);
    assert_eq!(ctx.reserved_bytes(), bytes);

    let lu = plan.lu_batch(&[zero.clone(), a.clone()]);
    assert!(lu[0].is_err());
    let lu = lu[1].as_ref().unwrap();
    assert_eq!(lu.permutation, [1, 2, 0]);
    assert_eq!(lu.l, lu.l.lower_triangle());
    assert!(lu.l.diagonal().iter().all(|&v| v == 1.));
    assert_eq!(lu.u, lu.u.upper_triangle());
    close(&(&lu.l * &lu.u), &a.select_rows(&lu.permutation));

    let eye = DMatrix::identity(3, 3);
    for (qr, original) in plan
        .qr_batch(&[a.clone(), zero.clone()])
        .into_iter()
        .zip([&a, &zero])
    {
        let qr = qr.unwrap();
        assert_eq!(qr.r, qr.r.upper_triangle());
        close(&(qr.q.transpose() * &qr.q), &eye);
        close(&(qr.q * qr.r), original);
    }
    let spd = &a * a.transpose();
    let mut almost = spd.clone();
    almost[(0, 1)] = almost[(0, 1)].next_up();
    let chol = plan.cholesky_batch(&[almost, -eye, spd.clone()]);
    assert!(chol[0].is_err() && chol[1].is_err());
    let l = chol[2].as_ref().unwrap();
    assert_eq!(*l, l.lower_triangle());
    assert!(l.diagonal().iter().all(|&v| v > 0.));
    close(&(l * l.transpose()), &spd);

    let mut bad = a.clone();
    bad[(1, 2)] = f64::INFINITY;
    assert!(plan.qr(&bad).is_err());
    assert!(plan.lu(&x).is_err());
    assert!(plan.solve(&a, &a).is_err());
    assert!(plan
        .solve(&a, &DMatrix::from_element(3, 2, f64::NAN))
        .is_err());
    let reports = plan.solve_batch(&[(a.clone(), b.clone()), (zero, b.clone()), (a.clone(), -&b)]);
    assert_eq!(reports.len(), 3);
    assert!(reports[1].is_err());
    for (index, sign) in [(0, 1.), (2, -1.)] {
        let run = reports[index].as_ref().unwrap();
        close(&run.solution, &(&x * sign));
        let error = (&a * &run.solution - &b * sign).norm() / b.norm();
        assert!(error < 1e-12 && (error - run.relative_residual).abs() < 1e-14);
    }
    let zeros = DMatrix::zeros(3, 2);
    assert_eq!(plan.solve(&a, &zeros).unwrap().relative_residual, 0.);
    assert_eq!(ctx.peak_reserved_bytes(), bytes);
    drop(plan);
    assert_eq!(ctx.reserved_bytes(), 0);
    let short = ComputeContext::cpu(1, bytes - 1).unwrap();
    assert!(short.prepare_solver(backend, 3, 2).is_err());
    assert_eq!(short.reserved_bytes(), 0);
    let exact = ComputeContext::cpu(1, bytes).unwrap();
    let mut plan = exact.prepare_solver(backend, 3, 2).unwrap();
    close(&plan.solve(&a, &b).unwrap().solution, &x);
}

#[test]
fn solver_reuses_workspace_and_recovers_after_item_errors() {
    factor_and_solve(Cpu);
}

#[test]
fn dimensions_checked_before_allocation_or_device_start() {
    let ctx = ComputeContext::cpu(1, 1).unwrap();
    for backend in [Cpu, CudaNative] {
        for (n, cols) in [(0, 1), (1, 0), (usize::MAX, 1), (2, usize::MAX)] {
            assert!(matches!(
                ctx.prepare_solver(backend, n, cols),
                Err(ComputeError::InvalidInput(_) | ComputeError::ShapeOverflow)
            ));
        }
    }
    assert!(matches!(
        ctx.prepare_solver(Cpu, 1, 1),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert_eq!(ctx.peak_reserved_bytes(), 0);
    #[cfg(not(feature = "cuda"))]
    assert!(matches!(
        ComputeContext::serial().prepare_solver(CudaNative, 1, 1),
        Err(ComputeError::Unsupported(_))
    ));
}

fn operand(data: &[Complex64], rows: usize, cols: usize, op: MatrixOp) -> DMatrix<Complex64> {
    match op {
        Normal => DMatrix::from_row_slice(rows, cols, data),
        Transpose => DMatrix::from_row_slice(cols, rows, data).transpose(),
        Adjoint => DMatrix::from_row_slice(cols, rows, data).adjoint(),
    }
}

fn complex_products(ctx: &ComputeContext, backend: ResidentBackend) {
    let shape = DenseShape {
        rows: 2,
        inner: 3,
        cols: 4,
    };
    let values = |len: usize| {
        (0..len)
            .map(|i| Complex64::new(i as f64 - 2., 3. - (i % 7) as f64))
            .collect::<Vec<_>>()
    };
    let mut session = ctx.resident(backend, 2 + 2 * 26 * 3).unwrap();
    let sentinel = session.allocate(1).unwrap();
    session.upload(sentinel, &[42.]).unwrap();
    for batch in [3, 1] {
        let a = session.allocate_complex(6 * batch).unwrap();
        let dst = session.allocate_complex(8 * batch).unwrap();
        let b = session.allocate_complex(12 * batch).unwrap();
        let av = values(6 * batch);
        let bv = values(12 * batch);
        assert!(session.download_complex(dst).is_err());
        session.upload_complex(a, &av).unwrap();
        assert!(session
            .complex_gemm(dst, a, b, shape, Normal, Normal)
            .is_err());
        session.upload_complex(b, &bv).unwrap();
        let config = ComplexProduct {
            shape,
            left: Normal,
            right: Normal,
            batch,
        };
        assert!(session.complex_gemm_batch(a, a, b, config).is_err());
        for invalid in [0, batch + 1, usize::MAX] {
            assert!(session
                .complex_gemm_batch(
                    dst,
                    a,
                    b,
                    ComplexProduct {
                        batch: invalid,
                        ..config
                    }
                )
                .is_err());
        }
        for left in [Normal, Transpose, Adjoint] {
            for right in [Normal, Transpose, Adjoint] {
                if batch == 1 {
                    session.complex_gemm(dst, a, b, shape, left, right).unwrap();
                } else {
                    session
                        .complex_gemm_batch(
                            dst,
                            a,
                            b,
                            ComplexProduct {
                                left,
                                right,
                                ..config
                            },
                        )
                        .unwrap();
                }
                let output = session.download_complex(dst).unwrap();
                assert_eq!(output.len(), 8 * batch);
                for (i, chunk) in output.as_chunks::<8>().0.iter().enumerate() {
                    let reference = operand(&av[i * 6..][..6], 2, 3, left)
                        * operand(&bv[i * 12..][..12], 3, 4, right);
                    assert_eq!(
                        DMatrix::from_row_slice(2, 4, chunk),
                        reference,
                        "{left:?} {right:?} batch {i}"
                    );
                }
            }
        }
        for slot in [a, b, dst] {
            session.release_complex(slot).unwrap();
        }
    }
    assert_eq!(session.download(sentinel).unwrap(), [42.]);
    let stats = session.stats();
    assert_eq!((stats.used, stats.peak, stats.operations), (1, 157, 18));
    assert_eq!(stats.upload_bytes, 8 + 16 * 18 * 4);
    assert_eq!(stats.readback_bytes, 8 + 16 * 8 * 4 * 9);
    drop(session);
    assert_eq!(ctx.reserved_bytes(), 0);
}

#[test]
fn complex_products_distinguish_adjoint_and_transpose_in_every_batch() {
    for threads in [1, 4] {
        complex_products(&ComputeContext::cpu(threads, 4096).unwrap(), Cpu);
    }
}

#[test]
fn mixed_arena_reuses_aligned_ranges_without_reviving_old_handles() {
    let ctx = ComputeContext::cpu(1, 64).unwrap();
    let mut arena = ctx.resident(Cpu, 8).unwrap();
    let first = arena.allocate(1).unwrap();
    let old = arena.allocate_complex(3).unwrap();
    let gap = arena.allocate(1).unwrap();
    assert_eq!(arena.stats().used, 8);
    assert!(arena.allocate_complex(1).is_err());
    assert!(arena.allocate_complex(usize::MAX).is_err());
    assert!(arena.allocate_complex(0).is_err());
    arena.release_complex(old).unwrap();
    let slot = arena.allocate_complex(3).unwrap();
    let data = [Complex64::new(0., -2.); 3];
    assert!(arena.upload_complex(old, &data).is_err());
    assert!(arena.release_complex(old).is_err());
    assert!(arena.upload_complex(slot, &data[..2]).is_err());
    assert!(arena
        .upload_complex(slot, &[Complex64::new(1., f64::NAN); 3])
        .is_err());
    assert!(arena.download_complex(slot).is_err());
    arena.upload_complex(slot, &data).unwrap();
    for handle in [first, gap] {
        arena.upload(handle, &[-7.]).unwrap();
    }
    assert_eq!(arena.download_complex(slot).unwrap(), data);
    drop(arena);
    let mut next = ctx.resident(Cpu, 8).unwrap();
    next.allocate(2).unwrap();
    next.allocate_complex(3).unwrap();
    assert!(next.upload_complex(slot, &data).is_err());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires one idle device and a CARLO_SOLVER + CARLO_RESIDENT worker"]
fn solver_single_device() {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
    assert!(!visible.is_empty() && !visible.contains(','));
    factor_and_solve(CudaNative);
    complex_products(&ComputeContext::serial(), CudaNative);
}
