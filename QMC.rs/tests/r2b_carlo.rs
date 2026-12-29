use carlo_rs::{merge::AddSamplesState, ResultObservable};
use ndarray::{arr0, Array1};
use qmc_rs::impurity::two_particle::carlo::vertex_jackknife;

fn bins(values: &[f64]) -> ResultObservable<f64> {
    let samples = Array1::from_iter(values.iter().flat_map(|v| [*v, *v])).into_dyn();
    let mut state = AddSamplesState::new(1, &[], 2, true);
    for i in (0..samples.len()).step_by(2) {
        state.add_rebin_bin(&samples, i);
    }
    ResultObservable {
        internal_bin_length: 1,
        rebin_length: 2,
        mean: state.mean(),
        error: state.std_of_mean(),
        covariance: None,
        autocorrelation_time: arr0(0.).into_dyn(),
        rebin_means: state.rebin_means(),
    }
}

fn density_chain([up, down, double, d]: [f64; 4]) -> carlo_rs::Results {
    let estimate = |mean| carlo_rs::Estimate {
        mean,
        stderr: 0.,
        n_bins: 3,
        autocorr_time: 1.,
    };
    let mut result = carlo_rs::Results::from_measurements_with_arrays(
        &[("MatrixDenominator".into(), estimate(d))].into(),
        &[(
            "MatrixOccupations".into(),
            carlo_rs::ArrayEstimate {
                shape: vec![3],
                elements: [up, down, double].map(estimate).to_vec(),
            },
        )]
        .into(),
    );
    let mut meta = result.metadata().clone();
    meta.measurement_sweeps = 12;
    meta.attributes.insert("binsize".into(), 4.into());
    result.set_metadata(meta);
    result
}

#[test]
fn reject_unresolved_density() {
    let chains = [0.5, -0.49, -0.009].map(|d| density_chain([0., 0., 0.01, d]));
    let result = qmc_rs::impurity::two_particle::carlo::connected_density(&chains, 0);
    assert!(result.is_err(), "{result:?}");
}

#[test]
fn correlated_reweighted_amputation() {
    let signs = [1., 1., 0.75, 1.];
    let greens = [0.4, 0.6, 0.35, 0.5];
    let four = [0.1, 0.3, -0.05, 0.2];
    let s = bins(&signs);
    let g = bins(&greens);
    let a = bins(&four);
    let zero = bins(&[0.; 4]);
    // Equal external indices, zero transfer: Wick contractions cancel.
    // G is imaginary. Compute ratios independently on each deletion.
    let calc = |k: usize| {
        let sum = |x: [f64; 4]| {
            x.iter()
                .enumerate()
                .filter(|(i, _)| *i != k)
                .map(|(_, v)| v)
                .sum::<f64>()
        };
        -2. * sum(four) * sum(signs).powi(3) / sum(greens).powi(4)
    };
    let center = (0..4).map(calc).sum::<f64>() / 4.;
    let error = (0.75 * (0..4).map(|k| (calc(k) - center).powi(2)).sum::<f64>()).sqrt();
    let evaluate = |sign: &ResultObservable<f64>| {
        vertex_jackknife(
            2.,
            (0, 0),
            (0, 0),
            0,
            [&a, &zero],
            |_, _| Some([&zero, &g]),
            Some(sign),
        )
    };
    let [(real, err, _), (imag, imag_err, _)] = evaluate(&s).unwrap();
    eprintln!("Carlo vertex={} +/- {}", real[[]], err[[]]);
    assert!((real[[]] - (4. * calc(4) - 3. * center)).abs() < 1e-12);
    assert!((err[[]] - error).abs() < 1e-12 && error > 0.);
    assert_eq!((imag[[]], imag_err[[]]), (0., 0.));
    assert!(evaluate(&bins(&[1., -1., 0., 1.])).is_err());
    assert!(evaluate(&bins(&[1., 1., 1.])).is_err());
    assert!(evaluate(&zero).is_err());
    assert!(evaluate(&bins(&[1., 1., -0.5, 1.])).is_err());
    let old_g = bins(&[0.4, 0.6, -0.2, 0.5]);
    assert!(vertex_jackknife(
        2.,
        (0, 0),
        (0, 0),
        0,
        [&a, &zero],
        |_, _| Some([&zero, &old_g]),
        Some(&bins(&[1., 1., -0.5, 1.]))
    )
    .is_err());
}

#[test]
fn complex_leg_significance() {
    let four = bins(&[0.1; 3]);
    let zero = bins(&[0.; 3]);
    let evaluate = |x: &ResultObservable<f64>, y: &ResultObservable<f64>| {
        vertex_jackknife(
            2.,
            (0, 0),
            (0, 0),
            0,
            [&four, &zero],
            |_, _| Some([x, y]),
            None,
        )
    };
    let noisy = bins(&[0.5, -0.49, -0.009]);
    assert!(evaluate(&noisy, &noisy).is_err());
    assert!(evaluate(&four, &noisy).is_err());
    let im = bins(&[-0.2; 3]);
    let [(re, _, _), (imag, _, _)] = evaluate(&four, &im).unwrap();
    let expected = -0.2 / nalgebra::Complex::<f64>::new(0.1, -0.2).powu(4);
    assert!((re[[]] - expected.re).abs() < 1e-12);
    assert!((imag[[]] - expected.im).abs() < 1e-12);
}

#[test]
fn signed_density_joint_error_and_bin_width() {
    use qmc_rs::impurity::two_particle::carlo::connected_density;
    // Negative sign with perfectly correlated occupations. Only the double
    // occupancy ratio fluctuates, so its deletion scatter is known directly.
    let mut chains = [-0.8, -0.9, -1.].map(|d| density_chain([0.5 * d, 0.25 * d, -0.1, d]));
    let got = connected_density(&chains, 0).unwrap();
    let deleted = [1.9, 1.8, 1.7].map(|d| 0.2 / d - 0.125);
    let center = deleted.iter().sum::<f64>() / 3.;
    let err = (2. / 3. * deleted.iter().map(|v| (v - center).powi(2)).sum::<f64>()).sqrt();
    assert!((got.mean - (3. * (0.3 / 2.7 - 0.125) - 2. * center)).abs() < 1e-14);
    assert!((got.stderr - err).abs() < 1e-14 && err > 0.);
    for chain in &mut chains {
        chain.set_attribute("binsize", 5);
    }
    assert!(connected_density(&chains, 0).is_err());
}
