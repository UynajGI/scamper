//! Explicit CPU budgets must not change bin alignment, chain order or diagnostics.
use carlo_rs::diagnostics::chains::{
    diagnose, diagnose_vector, diagnose_vector_with_context, diagnose_with_context, ChainError,
};
use carlo_rs::merge::{cov_of_mean, cov_of_mean_with_compute};
use carlo_rs::{jackknife, jackknife_with_compute, ComputeContext, ComputeError};
use ndarray::{array, Array3, ArrayD};

#[test]
fn paired_deletions_match_direct_complex_division_across_windows() {
    use carlo_rs::compute::Complex64 as C;
    use carlo_rs::evaluable::{paired_ratio, paired_ratio_with_compute};
    let bins: Vec<_> = (0..19)
        .map(|i| [i as f64, (i % 4) as f64, 1., (i % 3) as f64 - 1.])
        .collect();
    let ratio = |skip| {
        let (mut n, mut d) = (C::default(), C::default());
        for (i, &[a, b, c, e]) in bins.iter().enumerate() {
            if i != skip {
                n += C::new(a, b);
                d += C::new(c, e);
            }
        }
        let q = n / d;
        [q.re, q.im]
    };
    let deletions: Vec<_> = (0..bins.len()).map(ratio).collect();
    let n = bins.len() as f64;
    let center = [0, 1].map(|i| deletions.iter().map(|q| q[i]).sum::<f64>() / n);
    let reference = paired_ratio(&bins, 0.).unwrap();
    for i in 0..2 {
        assert!((reference.mean[i] - ratio(usize::MAX)[i]).abs() < 1e-13);
        for j in 0..2 {
            let cov = deletions
                .iter()
                .map(|q| (q[i] - center[i]) * (q[j] - center[j]))
                .sum::<f64>()
                * (n - 1.)
                / n;
            assert!((reference.covariance[i][j] - cov).abs() < 1e-13);
        }
    }
    for budget in [1, 128, 4096] {
        let ctx = ComputeContext::cpu(3, budget).unwrap();
        let result = paired_ratio_with_compute(&ctx, &bins, 0.).unwrap();
        assert_eq!(result.mean, reference.mean);
        assert_eq!(result.denominator, reference.denominator);
        assert_eq!(result.denominator_error, reference.denominator_error);
        assert_eq!(result.covariance, reference.covariance);
        assert_eq!(ctx.peak_reserved_bytes() > 0, budget > 1);
        let singular = [[1., 0., 1., 0.], [2., 1., -1., 0.], [3., 0., 2., 0.]];
        assert!(paired_ratio_with_compute(&ctx, &singular, 0.).is_err());
        assert_eq!(ctx.reserved_bytes(), 0);
    }
}

#[test]
fn complex_observables_keep_partial_bins_and_names_even_with_no_free_scratch() {
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;
    let mut run = carlo_rs::Context::new_with_compute(
        Xoshiro256PlusPlus::seed_from_u64(31),
        0,
        4,
        ComputeContext::serial(),
    );
    for i in 0..13 {
        for j in 0..11 {
            let x = (i + j) as f64;
            run.measure_complex(&format!("obs{j}"), x, -2. * x);
        }
    }
    let serial = run.finalize_complex_measurements();
    assert_eq!(serial.len(), 11);
    assert_eq!(serial["obs7"].re.mean, 13.);
    assert_eq!(serial["obs7"].im.mean, -26.);
    let cpu = ComputeContext::cpu(4, 384).unwrap();
    run.set_compute_context(cpu.clone());
    for occupied in [0, 384] {
        let _hold = cpu.reserve_bytes(occupied).unwrap();
        let actual = run.finalize_complex_measurements();
        assert_eq!(
            serde_json::to_value(actual).unwrap(),
            serde_json::to_value(&serial).unwrap()
        );
        assert!(cpu.peak_reserved_bytes() > 0);
        assert_eq!(cpu.reserved_bytes(), occupied);
    }
}

#[test]
fn covariance_preserves_tensor_axes_and_noncontiguous_bin_order() {
    let bins = Array3::from_shape_fn((7, 2, 3), |(k, i, j)| {
        (k * k + 3 * i * k + j * (7 - k)) as f64
    })
    .permuted_axes([2, 1, 0])
    .into_dyn();
    let reference = cov_of_mean(&bins);
    assert_eq!(reference.shape(), &[3, 2, 3, 2]);
    for threads in [1, 3] {
        let ctx = ComputeContext::cpu(threads, 1 << 18).unwrap();
        assert_eq!(cov_of_mean_with_compute(&ctx, &bins).unwrap(), reference);
        let bad = array![[0., f64::INFINITY]].into_dyn();
        assert!(matches!(
            cov_of_mean_with_compute(&ctx, &bad),
            Err(ComputeError::NonFinite(_))
        ));
        assert_eq!(ctx.reserved_bytes(), 0);
    }
    let small = ComputeContext::cpu(1, 6 * 6 * 8).unwrap();
    assert!(matches!(
        cov_of_mean_with_compute(&small, &bins),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert_eq!(small.reserved_bytes(), 0);
}

#[test]
fn synchronized_deletions_match_serial_even_for_a_partial_final_batch() {
    let sets = [
        array![[2., 4., 1., 5., 8.], [5., 6., 4., 6., 2.]].into_dyn(),
        array![[3.], [2.], [1.], [4.], [8.]].into_dyn(),
    ];
    let derive = |x: &[ArrayD<f64>]| &x[0] / x[1][[0, 0]];
    let ctx = ComputeContext::cpu(3, 1 << 18).unwrap();
    for covariance in [false, true] {
        let expected = jackknife(derive, &sets, covariance).unwrap();
        let result = jackknife_with_compute(&ctx, derive, &sets, covariance).unwrap();
        assert_eq!(result, expected);
        assert_eq!(result.2.is_some(), covariance);
    }
    let tiny = ComputeContext::cpu(3, 5 * 2 * 8).unwrap();
    assert!(jackknife_with_compute(&tiny, derive, &sets, true).is_err());
    assert_eq!(tiny.reserved_bytes(), 0);
    let invalid = [array![1., 0., 0.].into_dyn()];
    assert!(jackknife_with_compute(&ctx, |x| x[0].mapv(f64::recip), &invalid, false).is_err());
    assert_eq!(ctx.reserved_bytes(), 0);
    let one = [array![[5.]].into_dyn()];
    let (mean, err, cov) = jackknife_with_compute(&ctx, |x| x[0].clone(), &one, true).unwrap();
    assert_eq!(mean[[0, 0]], 5.);
    assert!(err[[0, 0]].is_nan() && cov.is_none());
}

#[test]
fn chain_diagnostics_keep_split_truncation_and_first_error_order() {
    let mut chains: Vec<Vec<_>> = (0..4)
        .map(|c| {
            (0..513 + c)
                .map(|i| f64::from((i * 17 + c * 11) % 103))
                .collect()
        })
        .collect();
    let ctx = ComputeContext::cpu(3, 1 << 22).unwrap();
    let serial = diagnose(&chains).unwrap();
    let result = diagnose_with_context(&ctx, &chains).unwrap();
    assert_eq!(result.used_per_chain, 512);
    assert_eq!(result.trends[3].discarded, 4);
    assert_eq!(result.split_rhat, serial.split_rhat);
    assert_eq!(result.folded_rhat, serial.folded_rhat);
    assert_eq!(result.bulk_ess, serial.bulk_ess);
    assert_eq!(result.tail_ess, serial.tail_ess);
    let vectors: Vec<Vec<_>> = chains
        .iter()
        .map(|c| c.iter().map(|&x| vec![x, (x * 0.2).cos()]).collect())
        .collect();
    let a = diagnose_vector(&vectors).unwrap();
    let b = diagnose_vector_with_context(&ctx, &vectors).unwrap();
    assert_eq!(a.worst_rhat, b.worst_rhat);
    assert_eq!(a.worst_bulk_ess, b.worst_bulk_ess);
    assert_eq!(a.worst_tail_ess, b.worst_tail_ess);
    assert_eq!(b.components[0].bulk_ess, serial.bulk_ess);
    let tiny = ComputeContext::cpu(2, 1).unwrap();
    assert!(matches!(
        diagnose_with_context(&tiny, &chains),
        Err(ChainError::Compute(ComputeError::BudgetExceeded { .. }))
    ));
    chains[2][0] = f64::NAN;
    chains[1][513] = f64::INFINITY;
    assert!(matches!(
        diagnose_with_context(&ctx, &chains),
        Err(ChainError::NonFinite {
            chain: 1,
            draw: 513
        })
    ));
    assert_eq!(ctx.reserved_bytes(), 0);
}
