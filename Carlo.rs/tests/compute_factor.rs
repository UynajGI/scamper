//! Shared CPU / one-device checks for complex factorization and economy QR.
use carlo_rs::compute::{
    resident::ResidentBackend::{self, Cpu, CudaNative},
    Complex64 as Z, ComputeContext,
};
use nalgebra::DMatrix;

fn close(a: &DMatrix<Z>, b: &DMatrix<Z>) {
    assert_eq!(a.shape(), b.shape());
    let error = (a - b).norm();
    assert!(
        error <= 1e-12 * b.norm().max(1.),
        "error={error} \n{a} vs {b}"
    );
}

fn check_qr(a: &DMatrix<Z>, q: &DMatrix<Z>, r: &DMatrix<Z>) {
    let (rows, cols) = a.shape();
    let rank = rows.min(cols);
    assert_eq!(q.shape(), (rows, rank));
    assert_eq!(r.shape(), (rank, cols));
    assert_eq!(*r, r.upper_triangle());
    close(&(q.adjoint() * q), &DMatrix::identity(rank, rank));
    close(&(q * r), a);
}

fn complex_solver(backend: ResidentBackend) {
    let ctx = ComputeContext::serial();
    let mut plan = ctx.prepare_complex_solver(backend, 3, 2).unwrap();
    let bytes = plan.workspace_bytes();
    eprintln!("complex solver {} workspace={bytes}", plan.name());
    assert_eq!(plan.name() == "carlo-cpu", backend == Cpu);
    assert_eq!(ctx.reserved_bytes(), bytes);
    // Successive row swaps make the inverse permutation distinguishable.
    let a = DMatrix::from_row_slice(
        3,
        3,
        &[
            (0., 0.),
            (1., -1.),
            (3., 2.),
            (7., 2.),
            (2., 0.),
            (1., 1.),
            (1., 0.),
            (6., -2.),
            (-1., 0.),
        ]
        .map(|(r, i)| Z::new(r, i)),
    );
    let singular = DMatrix::zeros(3, 3);
    let lu = plan.lu_batch(&[singular.clone(), a.clone()]);
    assert!(lu[0].is_err());
    let lu = lu[1].as_ref().unwrap();
    assert_eq!(lu.permutation, [1, 2, 0]);
    assert_eq!(lu.l, lu.l.lower_triangle());
    assert_eq!(lu.u, lu.u.upper_triangle());
    assert!(lu.l.diagonal().iter().all(|&v| v == Z::new(1., 0.)));
    close(&(&lu.l * &lu.u), &a.select_rows(&lu.permutation));
    let qr = plan.qr(&a).unwrap();
    check_qr(&a, &qr.q, &qr.r);
    let positive = &a * a.adjoint();
    let mut asymmetric = positive.clone();
    asymmetric[(0, 2)].im = asymmetric[(0, 2)].im.next_up();
    let mut imaginary = positive.clone();
    imaginary[(1, 1)].im = f64::EPSILON;
    let chol = plan.cholesky_batch(&[asymmetric, imaginary, -&positive, positive.clone()]);
    assert!(chol[..3].iter().all(Result::is_err));
    let l = chol[3].as_ref().unwrap();
    assert_eq!(*l, l.lower_triangle());
    assert!(l.diagonal().iter().all(|z| z.im == 0. && z.re > 0.));
    close(&(l * l.adjoint()), &positive);
    let x = DMatrix::from_fn(3, 2, |i, j| Z::new(i as f64 - 1., (i + 2 * j) as f64));
    let b = &a * &x;
    let mut invalid = b.clone();
    invalid[(2, 0)].im = f64::NAN;
    assert!(plan.solve(&a, &invalid).is_err());
    assert!(plan.solve(&a, &a).is_err());
    let reports = plan.solve_batch(&[
        (a.clone(), b.clone()),
        (singular, b.clone()),
        (a.clone(), -&b),
    ]);
    assert_eq!(reports.len(), 3);
    assert!(reports[1].is_err());
    for (i, want) in [(0, x.clone()), (2, -x)] {
        let answer = reports[i].as_ref().unwrap();
        close(&answer.solution, &want);
        let actual = (&a * (&answer.solution - want)).norm() / b.norm();
        assert!(
            answer.relative_residual >= 0. && (answer.relative_residual - actual).abs() < 1e-13
        );
    }
    drop(plan);
    assert_eq!(ctx.reserved_bytes(), 0);
    let short = ComputeContext::cpu(1, bytes - 1).unwrap();
    assert!(short.prepare_complex_solver(backend, 3, 2).is_err());
    assert_eq!(short.reserved_bytes(), 0);
}

fn rectangular(backend: ResidentBackend) {
    let ctx = ComputeContext::serial();
    for (rows, cols) in [(5, 3), (2, 5), (1, 4), (3, 1), (3, 3)] {
        let a = DMatrix::from_fn(rows, cols, |i, j| {
            Z::new(((i + 1) * (j + 2) % 7) as f64, (i + 2 * j) as f64 - 3.)
        });
        let real = a.map(|v| v.re);
        let lift = |v: f64| Z::new(v, 0.);
        let mut plan = ctx.prepare_qr(backend, rows, cols).unwrap();
        assert_eq!(plan.workspace_bytes(), ctx.reserved_bytes());
        let zero = DMatrix::zeros(rows, cols);
        let batch = plan.qr_batch(&[zero.clone(), DMatrix::zeros(rows + 1, cols), real.clone()]);
        assert!(batch[1].is_err());
        for (i, m) in [(0, zero), (2, real)] {
            let qr = batch[i].as_ref().unwrap();
            check_qr(&m.map(lift), &qr.q.map(lift), &qr.r.map(lift));
        }
        drop(plan);
        let mut plan = ctx.prepare_complex_qr(backend, rows, cols).unwrap();
        assert_eq!(plan.workspace_bytes(), ctx.reserved_bytes());
        let mut bad = a.clone();
        bad[(0, 0)].im = f64::INFINITY;
        let batch = plan.qr_batch(&[a.clone(), bad, -&a]);
        assert!(batch[1].is_err());
        for (i, m) in [(0, a.clone()), (2, -a)] {
            let qr = batch[i].as_ref().unwrap();
            check_qr(&m, &qr.q, &qr.r);
        }
        drop(plan);
        assert_eq!(ctx.reserved_bytes(), 0);
    }
}

#[test]
fn complex_pivoting_hermitian_validation_and_multiple_rhs() {
    complex_solver(Cpu);
}

#[test]
fn real_and_complex_economy_qr_cover_wide_tall_and_singleton_axes() {
    rectangular(Cpu);
}

#[test]
fn invalid_dimensions_and_insufficient_budget_are_rejected_before_use() {
    let ctx = ComputeContext::cpu(1, 1).unwrap();
    for backend in [Cpu, CudaNative] {
        for (rows, cols) in [(0, 1), (1, 0), (usize::MAX, 2), (2, 3)] {
            assert!(ctx.prepare_complex_solver(backend, rows, cols).is_err());
            assert!(ctx.prepare_qr(backend, rows, cols).is_err());
            assert!(ctx.prepare_complex_qr(backend, rows, cols).is_err());
            assert_eq!(ctx.reserved_bytes(), 0);
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires one idle GPU and a solver worker"]
fn factor_single_device() {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
    assert!(!visible.is_empty() && !visible.contains(','));
    complex_solver(CudaNative);
    rectangular(CudaNative);
}
