use super::{distance, fixture, forward, two_point, whiten_covariance, TRUTH};
use qmc_rs::analysis::deac::fixed_integral_nnls;

fn innovations(v: &[f64]) -> Vec<f64> {
    std::iter::once(v[0] * 1e3)
        .chain(
            v.windows(2)
                .map(|w| (w[1] - 0.4 * w[0]) * 1e3 / 0.84_f64.sqrt()),
        )
        .collect()
}

#[test]
fn r4c_grids() {
    for noise in [0., 1e-3] {
        for (n, expected_chi) in [
            (5, 7.942947394925125),
            (9, 7.359178374691567),
            (17, 7.31709136585239),
            (33, 7.301911360786725),
        ] {
            let (mut raw, cov) = fixture();
            let step = 2. / (n - 1) as f64;
            raw.omega = (0..n).map(|i| i as f64 * step - 1.).collect();
            raw.default = vec![1. / (n as f64 * step); n];
            raw.kernel.clear();
            for i in 0..16 {
                for &w in &raw.omega {
                    raw.kernel
                        .push(step * (-w * i as f64 * 0.5).exp() / (1. + (-8. * w).exp()));
                }
            }
            let mut target = vec![0.; n];
            for (j, x) in TRUTH.iter().enumerate() {
                target[j * (n - 1) / 4] = 0.5 * x / step;
            }
            assert!(distance(&forward(&raw.kernel, &target), &raw.values) < 1e-14);
            let mut perturbation = 0.;
            for (i, y) in raw.values.iter_mut().enumerate() {
                perturbation = 0.4 * perturbation + 0.84_f64.sqrt() * (1.7 * i as f64).cos();
                *y += noise * perturbation;
            }
            let white = whiten_covariance(&raw, &cov, 1e-12).unwrap();
            assert_eq!(white.values.len(), 16);
            let fit = fixed_integral_nnls(&white, 1.).unwrap();
            let a = &fit.spectral;
            assert!(a.iter().all(|v| v.is_finite() && *v >= 0.));
            assert!((step * a.iter().sum::<f64>() - 1.).abs() < 1e-12);
            let model = forward(&raw.kernel, a);
            let dg = distance(&model, &raw.values);
            let da = distance(a, &target);
            let chi = fit.chi_squared;
            eprintln!("NNLS noise={noise} grid={n} dg={dg:e} da={da:e} chi={chi:e}");
            if noise == 0. {
                assert!(dg < 1e-5 && da < 1e-3 && chi < 1e-3);
            } else {
                // Independent NumPy active-set fit on the same perturbation.
                assert!((chi - expected_chi).abs() < 1e-9);
            }
            // Check objective and every feasible vertex direction in original
            // coordinates using AR(1) innovations, independent of whitening.
            let r = innovations(
                &model
                    .iter()
                    .zip(&raw.values)
                    .map(|(x, y)| x - y)
                    .collect::<Vec<_>>(),
            );
            assert!((chi - r.iter().map(|v| v * v).sum::<f64>()).abs() < 1e-10);
            for (j, &density) in a.iter().enumerate() {
                let d = raw
                    .kernel
                    .chunks_exact(n)
                    .zip(&model)
                    .map(|(row, y)| row[j] / step - y)
                    .collect::<Vec<_>>();
                let g: f64 = innovations(&d).iter().zip(&r).map(|(x, y)| x * y).sum();
                assert!(
                    g >= -1e-8 && (density == 0. || g.abs() < 1e-8),
                    "j={j}, g={g}"
                );
            }
        }
    }
}

#[test]
fn weighted_nonunit_integral_and_boundary() {
    let mut input = two_point();
    input.values = vec![1., 1.];
    input.errors = vec![1., 2.];
    let fit = fixed_integral_nnls(&input, 2.).unwrap();
    assert!(distance(&fit.spectral, &[1.4, 2.6]) < 1e-12);
    assert!((fit.chi_squared - 0.8).abs() < 1e-12);
    input.values = vec![-1., 4.];
    assert_eq!(fixed_integral_nnls(&input, 2.).unwrap().spectral, [0., 4.]);
}

#[test]
fn degenerate_columns() {
    let mut input = two_point();
    input.omega = vec![0., 1., 2.];
    input.values = vec![0.25];
    input.errors = vec![1.];
    input.kernel = vec![0., 0., 1.];
    let fit = fixed_integral_nnls(&input, 1.).unwrap();
    assert!((fit.spectral[2] - 0.25).abs() < 1e-12);
    assert!((fit.spectral[0] + fit.spectral[1] - 0.75).abs() < 1e-12);
    input.kernel.fill(0.);
    let fit = fixed_integral_nnls(&input, 1.).unwrap();
    assert_eq!(fit.chi_squared, 0.0625);
    assert_eq!(fit.spectral.iter().sum::<f64>(), 1.);
}

#[test]
fn rejects_invalid_fit_inputs() {
    let (input, _) = fixture();
    for bad in [0., -1., f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(fixed_integral_nnls(&input, bad).is_err());
    }
    let cases: &[fn(&mut qmc_rs::analysis::MaxEntInput)] = &[
        |v| v.kernel.clear(),
        |v| v.kernel[0] = f64::NAN,
        |v| v.values.clear(),
        |v| v.values[1] = f64::INFINITY,
        |v| v.errors.clear(),
        |v| v.errors[0] = 0.,
        |v| v.errors[0] = -1.,
        |v| v.errors[0] = f64::NAN,
        |v| v.omega.reverse(),
        |v| v.omega[2] = 0.1,
        |v| v.omega[1] = f64::INFINITY,
        |v| v.kernel[0] = f64::MAX,
        |v| v.kernel[0] = 1e200,
    ];
    for change in cases {
        let mut v = input.clone();
        change(&mut v);
        assert!(fixed_integral_nnls(&v, 1.).is_err());
    }
}
