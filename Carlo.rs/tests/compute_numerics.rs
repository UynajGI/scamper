//! Small independent references, identical inputs for serial and worker-pool paths.
use carlo_rs::compute::fft::{
    linear_convolution, summed_autocorrelation, FftDirection, FftNormalization, FftPlan,
};
use carlo_rs::compute::linalg::{LinalgError, MatrixOp};
use carlo_rs::compute::sparse::{CsrView, ScatterPolicy};
use carlo_rs::compute::{Complex64 as C, ComputeContext, ComputeError};
use nalgebra::{DMatrix, DVector};
use std::f64::consts::TAU;

const EPS: f64 = 1e-11;

fn contexts() -> [ComputeContext; 2] {
    [
        ComputeContext::serial(),
        ComputeContext::cpu(3, 1 << 20).unwrap(),
    ]
}

#[test]
fn compensated_reductions_and_scans_are_partition_invariant() {
    let x = [1e16, 1., -1e16, 3.].repeat(2049);
    let [serial, parallel] = contexts();
    let reference = serial.prefix_sum(&x).unwrap();
    for ctx in [serial, parallel] {
        assert_eq!(ctx.sum(&[]).unwrap(), 0.);
        assert_eq!(ctx.sum(&x).unwrap(), 8196.);
        assert_eq!(ctx.dot(&x, &vec![0.5; x.len()]).unwrap(), 4098.);
        let prefix = ctx.prefix_sum(&x).unwrap();
        assert_eq!(prefix, reference);
        for (i, block) in prefix.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(block[3], (4 * (i + 1)) as f64);
        }
        assert_eq!(
            ctx.segmented_sum(&x, &[0, 3, 3, x.len()]).unwrap(),
            [1., 0., 8195.]
        );
        assert!(ctx.segmented_sum(&x, &[0, 5, 2, x.len()]).is_err());
        assert!(matches!(
            ctx.dot(&[f64::MAX], &[2.]),
            Err(ComputeError::NonFinite(_))
        ));
        assert_eq!(ctx.reserved_bytes(), 0);
    }
}

#[test]
fn broadcast_mask_sort_and_inverse_cdf_have_explicit_edge_semantics() {
    for ctx in contexts() {
        let a = ctx.buffer(vec![2., -1.], &[2, 1]).unwrap();
        let b = ctx.buffer(vec![0., 1., 2., 3.], &[4]).unwrap();
        let row = b.strided_view(&[2], &[2], 1).unwrap();
        let x = ctx.broadcast(a.view(), row, &[2, 2], |x, y| x * y).unwrap();
        assert_eq!(x, [2., 6., -1., -3.]);
        assert!(ctx.broadcast(a.view(), row, &[3, 2], |x, y| x + y).is_err());
        assert_eq!(
            ctx.mask(&x, &[false, true, true, false]).unwrap(),
            [6., -1.]
        );
        assert_eq!(ctx.elementwise(&x, f64::abs).unwrap(), [2., 6., 1., 3.]);
        assert!(ctx.zip_map(&[1.], &[0.], |a, b| a / b).is_err());
        assert_eq!(
            ctx.stable_argsort(&[2., 0., -0., 2., -1.]).unwrap(),
            [4, 1, 2, 0, 3]
        );
        assert_eq!(ctx.histogram(&[2, 1, 2, 1, 1], 4).unwrap(), [0, 3, 2, 0]);
        assert!(ctx.histogram(&[4], 4).is_err());
        let weights = [0., f64::MAX, 0., f64::MAX, 0.];
        assert_eq!(
            ctx.resample_indices(&weights, &[0., 0.499, 0.5, 0.999])
                .unwrap(),
            [1, 1, 3, 3]
        );
        assert!(ctx.resample_indices(&[0.], &[0.]).is_err());
        assert!(ctx.resample_indices(&weights, &[1.]).is_err());
    }
}

#[test]
fn csr_empty_rows_duplicate_entries_and_scatter_conflicts() {
    let offsets = [0, 3, 3, 4];
    let indices = [2, 0, 2, 1];
    let values = [2., 1., -3., 5.];
    let x = [4., 3., 2.];
    let matrix = CsrView::new(3, 3, &offsets, &indices, &values).unwrap();
    assert!(CsrView::new(3, 3, &[0, 3, 2, 4], &indices, &values).is_err());
    assert!(CsrView::new(3, 2, &offsets, &indices, &values).is_err());
    for ctx in contexts() {
        assert_eq!(ctx.spmv(&matrix, &x).unwrap(), [2., 0., 15.]);
        assert_eq!(
            ctx.neighbor_sum(&offsets, &indices, &x).unwrap(),
            [8., 0., 3.]
        );
        assert_eq!(ctx.gather(&x, &indices).unwrap(), [2., 4., 2., 3.]);
        let scatter = |policy| ctx.scatter(4, &indices, &values, policy);
        assert!(scatter(ScatterPolicy::Reject).is_err());
        assert_eq!(scatter(ScatterPolicy::Last).unwrap(), [1., 5., -3., 0.]);
        assert_eq!(scatter(ScatterPolicy::Sum).unwrap(), [1., 5., -1., 0.]);
        assert_eq!(ctx.reserved_bytes(), 0);
    }
}

#[test]
fn batched_two_dimensional_fft_agrees_with_direct_dft() {
    let input: Vec<_> = (0..36)
        .map(|i| C::new((i % 7) as f64 - 3., (i % 5) as f64))
        .collect();
    for ctx in contexts() {
        let plan = FftPlan::new(&ctx, &[3, 4], &[1, 0]).unwrap();
        let mut data = input.clone();
        plan.transform(&mut data, FftDirection::Forward, FftNormalization::Ortho)
            .unwrap();
        for (block, freq) in input
            .as_chunks::<12>()
            .0
            .iter()
            .zip(data.as_chunks::<12>().0)
        {
            for (k, actual) in freq.iter().enumerate() {
                let expected = block
                    .iter()
                    .enumerate()
                    .map(|(j, z)| {
                        let cycles = (j / 4 * (k / 4)) as f64 / 3. + (j % 4 * (k % 4)) as f64 / 4.;
                        z * C::from_polar(1., -TAU * cycles)
                    })
                    .sum::<C>()
                    / 12f64.sqrt();
                assert!((*actual - expected).norm() < EPS);
            }
        }
        plan.transform(&mut data, FftDirection::Inverse, FftNormalization::Ortho)
            .unwrap();
        assert!(data.iter().zip(&input).all(|(a, b)| (a - b).norm() < EPS));
        assert!(plan
            .forward_real(&[0.; 11], FftNormalization::None)
            .is_err());
        assert!(FftPlan::new(&ctx, &[2, 3], &[1, 1]).is_err());
        drop(plan);
        assert_eq!(ctx.reserved_bytes(), 0);
    }
}

#[test]
fn convolution_and_chain_correlations_distinguish_padding_from_wraparound() {
    let rows = [[1., 2., 4.], [3., 0., -1.]];
    for ctx in contexts() {
        for (padding, expected) in [(8, [31., 10., 1.]), (3, [31., 11., 11.])] {
            let actual = summed_autocorrelation(&ctx, 2, 3, padding, |i, j| rows[i][j]).unwrap();
            assert_eq!(actual.len(), 3);
            assert!(actual
                .iter()
                .zip(expected)
                .all(|(x, y)| (x - y).abs() < EPS));
        }
        let a = rows[0].map(C::from);
        let b = [C::from(1.), C::from(-1.)];
        assert!(linear_convolution(&ctx, &a, &b, 3).is_err());
        let result = linear_convolution(&ctx, &a, &b, 8).unwrap();
        assert_eq!(result.len(), 4);
        assert!(result
            .iter()
            .zip([1., 1., 2., -4.])
            .all(|(z, y)| (*z - y).norm() < EPS));
        let plan = FftPlan::new(&ctx, &[3], &[0]).unwrap();
        let freq = plan
            .forward_real(&rows[0], FftNormalization::Forward)
            .unwrap();
        let restored = plan.inverse_real(&freq, FftNormalization::Forward).unwrap();
        assert!(restored
            .iter()
            .zip(rows[0])
            .all(|(x, y)| (x - y).abs() < EPS));
    }
}

#[test]
fn arbitrary_length_strided_fft_matches_direct_sums_and_replays() {
    for n in [1, 6, 17, 31, 65, 257] {
        let input: Vec<_> = (0..6 * n)
            .map(|j| C::new((j as f64).cos(), (j % 5) as f64))
            .collect();
        let reference: Vec<_> = (0..input.len())
            .map(|i| {
                let base = i / (2 * n) * (2 * n) + i % 2;
                let k = i / 2 % n;
                (0..n)
                    .map(|j| {
                        let angle = -TAU * ((j * k) % n) as f64 / n as f64;
                        input[base + 2 * j] * C::from_polar(1., angle)
                    })
                    .sum::<C>()
                    / n as f64
            })
            .collect();
        let mut serial = None;
        for ctx in contexts() {
            let plan = FftPlan::new(&ctx, &[n, 2], &[0]).unwrap();
            let mut actual = input.clone();
            plan.transform(
                &mut actual,
                FftDirection::Forward,
                FftNormalization::Forward,
            )
            .unwrap();
            assert!(
                actual
                    .iter()
                    .zip(&reference)
                    .all(|(x, y)| (x - y).norm() < EPS),
                "n={n}"
            );
            assert_eq!(&actual, serial.get_or_insert_with(|| actual.clone()));
            plan.transform(
                &mut actual,
                FftDirection::Inverse,
                FftNormalization::Forward,
            )
            .unwrap();
            assert!(
                actual.iter().zip(&input).all(|(x, y)| (x - y).norm() < EPS),
                "n={n}"
            );
        }
    }
}

#[test]
fn non_radix_fft_uses_one_workspace_when_memory_is_tight() {
    let ctx = ComputeContext::cpu(4, 1 << 16).unwrap();
    let plan = FftPlan::new(&ctx, &[17], &[0]).unwrap();
    let (line, temp) = plan.scratch_lengths();
    let width = (line + temp) * std::mem::size_of::<C>();
    let available = ctx.memory_limit_bytes() - ctx.reserved_bytes();
    let hold = ctx.reserve_bytes(available - width).unwrap();
    let extra = ctx.reserve_bytes(1).unwrap();
    let mut values = [C::from(1.); 68];
    assert!(matches!(
        plan.transform(&mut values, FftDirection::Forward, FftNormalization::None),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert_eq!(values, [C::from(1.); 68]);
    drop(extra);
    plan.transform(&mut values, FftDirection::Forward, FftNormalization::None)
        .unwrap();
    for (i, value) in values.iter().enumerate() {
        let expected = if i % 17 == 0 { 17. } else { 0. };
        assert!((*value - C::from(expected)).norm() < EPS);
    }
    drop((plan, hold));
    assert_eq!(ctx.reserved_bytes(), 0);
    assert!(matches!(
        FftPlan::new(&ctx, &[usize::MAX], &[0]),
        Err(ComputeError::ShapeOverflow)
    ));
}

#[test]
fn complex_strided_products_distinguish_adjoint_and_transpose() {
    let parent = DMatrix::from_row_slice(
        3,
        2,
        &[
            C::i(),
            C::from(3.),
            C::from(1.),
            -C::i(),
            C::from(99.),
            C::from(99.),
        ],
    );
    let a = parent.view((0, 0), (2, 2));
    let x = DVector::from_vec(vec![C::from(2.), C::from(1.)]);
    for ctx in contexts() {
        assert_eq!(
            ctx.gemv(&a, MatrixOp::Adjoint, &x).unwrap().as_slice(),
            &[C::new(1., -2.), C::new(6., 1.)]
        );
        assert_eq!(
            ctx.gemv(&a, MatrixOp::Transpose, &x).unwrap().as_slice(),
            &[C::new(1., 2.), C::new(6., -1.)]
        );
        let product = ctx
            .gemm(&a, MatrixOp::Normal, &a, MatrixOp::Adjoint)
            .unwrap();
        assert_eq!(product[(0, 1)], C::new(0., 4.));
        assert_eq!(product[(1, 0)], C::new(0., -4.));
    }
}

#[test]
fn factorization_reconstruction_residual_and_per_item_failure() {
    let a = DMatrix::from_row_slice(3, 2, &[1., 2., 3., 4., 5., 7.]);
    let spd = DMatrix::from_row_slice(2, 2, &[4., 1., 1., 3.]);
    let singular = DMatrix::from_row_slice(2, 2, &[1., 2., 2., 4.]);
    let b = DMatrix::from_column_slice(2, 1, &[6., 7.]);
    for ctx in contexts() {
        let qr = ctx.qr(&a).unwrap();
        assert!((&qr.q * qr.r - &a).norm() < EPS);
        assert!((qr.q.transpose() * qr.q - DMatrix::identity(2, 2)).norm() < EPS);
        let svd = ctx.svd(&a).unwrap();
        assert_eq!(svd.rank, 2);
        assert!((svd.u * DMatrix::from_diagonal(&svd.singular_values) * svd.v_t - &a).norm() < EPS);
        assert_eq!(ctx.svd(&singular).unwrap().rank, 1);
        let l = ctx.cholesky(&spd).unwrap();
        assert!((&l * l.transpose() - &spd).norm() < EPS);
        let systems = [(singular.clone(), b.clone()), (spd.clone(), b.clone())];
        let results = ctx.solve_batch(&systems);
        assert!(matches!(results[0], Err(LinalgError::Singular)));
        let solution = results[1].as_ref().unwrap();
        assert!(solution.relative_residual < EPS);
        assert!((&spd * &solution.solution - &b).norm() / b.norm() < EPS);
        assert_eq!(ctx.reserved_bytes(), 0);
    }
}

#[test]
fn batched_products_and_pivoted_lu_keep_item_order_under_a_shared_limit() {
    let a = DMatrix::from_row_slice(2, 2, &[0., 3., 2., 1.]);
    let bad = DMatrix::<f64>::zeros(2, 2);
    let pairs = [(a.clone(), a.clone()), (a.clone(), DMatrix::zeros(3, 1))];
    let vectors = [
        (a.clone(), DVector::from_vec(vec![1., 2.])),
        (a.clone(), DVector::zeros(1)),
    ];
    for threads in [1, 3] {
        // Enough for a single LU with its pivots, but not two at once.
        let ctx = ComputeContext::cpu(threads, 8 * 8 + 2 * size_of::<(usize, usize)>()).unwrap();
        let matrices = [a.clone(), bad.clone(), a.clone()];
        let factors = ctx.lu_batch(&matrices);
        assert!(matches!(factors[1], Err(LinalgError::Singular)));
        for i in [0, 2] {
            let lu = factors[i].as_ref().unwrap();
            let mut pivoted = a.clone();
            lu.p().permute_rows(&mut pivoted);
            assert_eq!(lu.l() * lu.u(), pivoted);
        }
        let products = ctx.gemm_batch(&pairs, MatrixOp::Transpose, MatrixOp::Normal);
        assert_eq!(products[0].as_ref().unwrap(), &(a.transpose() * &a));
        assert!(products[1].is_err());
        let applied = ctx.gemv_batch(&vectors, MatrixOp::Normal);
        assert_eq!(applied[0].as_ref().unwrap().as_slice(), &[6., 4.]);
        assert!(applied[1].is_err());
        assert_eq!(ctx.reserved_bytes(), 0);
    }
}

#[test]
fn shifted_gram_reuses_scratch_and_obeys_memory_limit() {
    let rows = [vec![1., 2.], vec![3., -1.]];
    let shift = [1., 2.];
    for ctx in contexts() {
        let mut gram = ctx.shifted_gram(&rows, &shift).unwrap();
        let mut output = [0.; 2];
        // X^T X + D = [[11,-1],[-1,7]].
        gram.apply(&[2., 3.], &mut output).unwrap();
        assert_eq!(output, [19., 19.]);
        gram.apply(&[0., 1.], &mut output).unwrap();
        assert_eq!(output, [-1., 7.]);
        drop(gram);
        assert_eq!(ctx.reserved_bytes(), 0);
    }
    let tiny = ComputeContext::cpu(2, 1).unwrap();
    assert!(matches!(
        tiny.shifted_gram(&rows, &shift),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert!(matches!(
        FftPlan::new(&tiny, &[8], &[0]),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert!(matches!(
        tiny.qr(&DMatrix::<f64>::identity(2, 2)),
        Err(LinalgError::Compute(ComputeError::BudgetExceeded { .. }))
    ));
    assert_eq!(tiny.reserved_bytes(), 0);
}
