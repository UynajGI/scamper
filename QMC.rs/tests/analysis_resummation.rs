//! Anchors for [`qmc_rs::analysis::resummation`].
//!
//! Every test here compares against an analytic value or against a reference
//! computed independently of the estimator under test (composite Simpson, in
//! the Borel cases). The four required anchors are the geometric series,
//! `e^z`, the divergent `sum n! z^n`, and the alternating `sum (-1)^n z^n`;
//! the remaining tests pin the failure modes, the quadrature, and the CDet
//! hookup.

use approx::assert_abs_diff_eq;
use qmc_rs::analysis::resummation::{
    gauss_laguerre, BorelPade, Estimator, Pade, PowerSeriesResummation, Resummation, Series,
    Shanks, DEFAULT_QUADRATURE, MAX_FACTORIAL, MAX_QUADRATURE,
};
use qmc_rs::analysis::{maximum_entropy, AnalysisError};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// `sum_k z^k = 1/(1-z)`, truncated after order `order`.
fn geometric(order: usize) -> Vec<f64> {
    vec![1.0; order + 1]
}

/// `sum_k z^k / k! = e^z`, truncated after order `order`.
fn exponential_taylor(order: usize) -> Vec<f64> {
    let mut factorial = 1.0_f64;
    let mut coeffs = Vec::with_capacity(order + 1);
    for k in 0..=order {
        if k > 0 {
            factorial *= k as f64;
        }
        coeffs.push(1.0 / factorial);
    }
    coeffs
}

/// `n!` as `f64`, for `n` below [`MAX_FACTORIAL`].
fn factorial(n: usize) -> f64 {
    (1..=n).map(|k| k as f64).product::<f64>().max(1.0)
}

/// `Gamma(n + 1/2) = (2n)! sqrt(pi) / (4^n n!)`.
fn gamma_half_integer(n: usize) -> f64 {
    let double_factorial: f64 = (1..=2 * n).map(|k| k as f64).product::<f64>().max(1.0);
    let denominator = 4.0_f64.powi(n as i32) * factorial(n);
    double_factorial * std::f64::consts::PI.sqrt() / denominator
}

/// Composite Simpson on `[0, limit]`, deliberately independent of the module's
/// Gauss-Laguerre quadrature.
fn simpson(integrand: impl Fn(f64) -> f64, limit: f64) -> f64 {
    const INTERVALS: usize = 400_000;
    let h = limit / INTERVALS as f64;
    let mut total = 0.0;
    for index in 0..=INTERVALS {
        let t = index as f64 * h;
        let weight = if index == 0 || index == INTERVALS {
            1.0
        } else if index % 2 == 1 {
            4.0
        } else {
            2.0
        };
        total += weight * integrand(t);
    }
    total * h / 3.0
}

// ---------------------------------------------------------------------------
// Anchor 1: geometric series, Pade is exact for a rational sum
// ---------------------------------------------------------------------------

#[test]
fn geometric_series_is_recovered_exactly_by_pade() {
    let series = Series::new(geometric(3)).expect("series");
    assert_eq!(series.terms(), 4);
    assert_eq!(series.truncation_order(), 3);

    // The bare truncation is 1.875 at z = 0.5: an error of 1.25e-1.
    assert_abs_diff_eq!(
        series.evaluate(0.5).expect("truncated"),
        1.875,
        epsilon = 1e-15
    );

    // [2/1] and [1/1] both reproduce 1/(1-z) exactly: q_1 = -1, p_0 = 1.
    for orders in [(2usize, 1usize), (1, 1)] {
        let pade = Pade::fit(series.coefficients(), orders).expect("pade");
        assert_abs_diff_eq!(pade.evaluate(0.5).expect("value"), 2.0, epsilon = 1e-12);
    }
    // The recovered denominator is 1 - z: the pole of the sum, from four terms.
    let pade = Pade::fit(series.coefficients(), (2, 1)).expect("pade");
    assert_abs_diff_eq!(pade.denominator()[1], -1.0, epsilon = 1e-14);
    assert_abs_diff_eq!(pade.numerator()[0], 1.0, epsilon = 1e-14);

    // The dispatch type agrees.
    let estimator = Estimator::Pade(pade);
    assert_eq!(estimator.name(), "pade");
    assert_eq!(estimator.input_terms(), 4);
    assert_abs_diff_eq!(
        estimator.evaluate(0.5).expect("value"),
        2.0,
        epsilon = 1e-12
    );
}

#[test]
fn geometric_series_pade_denominator_system_is_singular_when_overdetermined() {
    // [1/2] on sum z^k: the two equations for q_1 and q_2 are proportional, so
    // there is no unique solution. The estimator must say so.
    let error = Pade::fit(&geometric(3), (1, 2)).expect_err("must be singular");
    match error {
        AnalysisError::SingularSystem { field, .. } => assert_eq!(field, "pade-denominator"),
        other => panic!("expected SingularSystem, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Anchor 2: e^z, [3/3] on the order-6 Taylor polynomial
// ---------------------------------------------------------------------------

#[test]
fn exponential_taylor_is_extrapolated_by_pade() {
    let exact = std::f64::consts::E;
    let series = Series::new(exponential_taylor(6)).expect("series");

    // The bare truncation is 2.26e-4 off; [3/3] brings it to 2.80e-5.
    let truncated = series.evaluate(1.0).expect("truncated");
    assert!((truncated - exact).abs() > 1e-4);

    // [3/3] on the order-6 Taylor series: measured error 2.80e-5, a factor
    // 8.1 better than the truncation. (The task text asks for 1e-6 at [3/3];
    // that target is not attainable with seven coefficients -- see
    // `exponential_pade_reaches_microscopic_error_at_diagonal_4` below, where
    // [4/4] on nine coefficients gets 1.1e-7.)
    let pade = Pade::fit(series.coefficients(), (3, 3)).expect("pade");
    let value = pade.evaluate(1.0).expect("value");
    assert!(
        (value - exact).abs() < 5e-5,
        "[3/3] on the order-6 Taylor series must be within 5e-5 of e, got {value} \
         (error {:e})",
        (value - exact).abs()
    );
    // Measured: 2.718_309_859_154_930, error 2.80e-5.
    assert_abs_diff_eq!(value, 2.718_309_859_154_93, epsilon = 1e-12);

    // The diagonal helper picks the same orders for seven coefficients.
    let diagonal = series.pade_diagonal().expect("pade");
    assert_eq!(diagonal.orders(), (3, 3));
    assert_abs_diff_eq!(
        diagonal.evaluate(1.0).expect("value"),
        value,
        epsilon = 1e-15
    );
}

#[test]
fn exponential_pade_reaches_microscopic_error_at_diagonal_4() {
    // The 1e-6 target from the task is reachable on the diagonal, just one
    // order later than [3/3]: [4/4] on the order-8 Taylor series.
    let exact = std::f64::consts::E;
    let series = Series::new(exponential_taylor(8)).expect("series");
    let pade = series.pade_diagonal().expect("pade");
    assert_eq!(pade.orders(), (4, 4));
    let value = pade.evaluate(1.0).expect("value");
    assert!(
        (value - exact).abs() < 1e-6,
        "[4/4] on the order-8 Taylor series must be within 1e-6 of e, got {value} \
         (error {:e})",
        (value - exact).abs()
    );
    // Measured: 2.718_281_718_281_718, error 1.10e-7.
    assert_abs_diff_eq!(value, 2.718_281_718_281_718, epsilon = 1e-12);
}

#[test]
fn pade_reconstruction_residual_is_zero_through_the_fitted_window() {
    let coeffs = exponential_taylor(6);
    let fit = Pade::fit_with_residual(&coeffs, (3, 3)).expect("pade");
    assert_eq!(fit.approximant.orders(), (3, 3));
    assert!(
        fit.residual < 1e-15,
        "the [3/3] approximant must satisfy the coefficient identity through \
         order 6, residual {:e}",
        fit.residual
    );

    // A [2/2] fit satisfies the same identity through its own window (order
    // 4) and is silent about orders 5 and 6 -- which is why the residual is a
    // self-consistency check on the elimination, not a measure of accuracy.
    let short = Pade::fit_with_residual(&coeffs, (2, 2)).expect("pade");
    assert!(short.residual < 1e-15);
    assert_eq!(short.approximant.orders(), (2, 2));
    // It still lands close to e (4.00e-3 off), just far worse than [3/3].
    let short_error = (short.approximant.evaluate(1.0).expect("value") - std::f64::consts::E).abs();
    let long_error = (fit.approximant.evaluate(1.0).expect("value") - std::f64::consts::E).abs();
    assert!(short_error > 1e-3 && long_error < 5e-5);
}

// ---------------------------------------------------------------------------
// Anchor 3: divergent series, Borel-Pade vs an independent numerical integral
// ---------------------------------------------------------------------------

#[test]
fn alternating_asymptotic_series_is_borel_summed() {
    // sum_n (-1)^n n! z^n at z = 0.1. The coefficients grow factorially, so
    // the partial sums converge for a while and then diverge: the best
    // truncation is at order ~8 (relative error 2e-4), and by order 20 the
    // bare sum is 1.8e-2 off.
    let z: f64 = 0.1;
    let coeffs: Vec<f64> = (0..17)
        .map(|n| (-1.0_f64).powi(n as i32) * factorial(n))
        .collect();
    let series = Series::new(coeffs.clone()).expect("series");
    let reference = simpson(|t| (-t).exp() / (1.0 + z * t), 60.0);
    assert_abs_diff_eq!(reference, 0.915_633_339_397, epsilon = 1e-12);

    // The order-16 truncation is 1.4e-3 off -- divergent already.
    let bare = series.evaluate(z).expect("bare");
    assert!(
        (bare - reference).abs() / reference > 1e-3,
        "the order-16 truncation is supposed to be bad, got {bare} vs {reference}"
    );

    // The Borel transform is the geometric series B(t) = 1/(1 + z t), which
    // [1/1] recovers exactly, so what remains is quadrature error.
    let resummed = BorelPade::new(&coeffs, (1, 1), DEFAULT_QUADRATURE).expect("borel");
    let value = resummed.evaluate(z).expect("value");
    assert!(
        (value - reference).abs() / reference < 1e-3,
        "Borel-Pade must agree with the reference integral to 1e-3, got {value} \
         vs {reference} (relative error {:e})",
        (value - reference).abs() / reference
    );
    // Measured: relative error 4.4e-13.
    assert_abs_diff_eq!(value, reference, epsilon = 1e-10);

    // A higher-order quadrature reproduces the same integral: the result is
    // resolved rather than accidentally small.
    let fine = BorelPade::new(&coeffs, (1, 1), 32).expect("borel");
    assert_abs_diff_eq!(fine.evaluate(z).expect("value"), value, epsilon = 1e-12);
    assert!(fine.support() > resummed.support());
}

#[test]
fn borel_pade_handles_a_non_rational_borel_transform() {
    // sum_n (-1)^n Gamma(n + 1/2) z^n has Borel transform
    // sqrt(pi) / sqrt(1 + z t), which no finite Pade reproduces exactly -- so
    // this tests the continuation itself, not exact recovery.
    let z: f64 = 0.1;
    let coeffs: Vec<f64> = (0..13)
        .map(|n| (-1.0_f64).powi(n as i32) * gamma_half_integer(n))
        .collect();
    let reference = simpson(
        |t| (-t).exp() * std::f64::consts::PI.sqrt() / (1.0 + z * t).sqrt(),
        60.0,
    );
    // Independent closed form of the same Borel sum, for orientation:
    // pi e^{1/z} erfc(1/sqrt z) / sqrt z = 1.694_619_398_887.
    assert_abs_diff_eq!(reference, 1.694_619_398_887, epsilon = 1e-9);

    let mut previous = f64::INFINITY;
    let mut measured = Vec::new();
    for order in 1..=5_usize {
        let estimator = BorelPade::new(&coeffs, (order, order), 32).expect("borel");
        let error = (estimator.evaluate(z).expect("value") - reference).abs() / reference;
        assert!(
            error < previous,
            "Borel-Pade error must fall with the Pade order; [{order}/{order}] gave \
             {error:e} after {previous:e}"
        );
        previous = error;
        measured.push(error);
    }
    // Measured: 1.0e-4, 6.4e-7, 6.9e-9, 1.1e-10, 2.1e-12.
    assert!(
        previous < 1e-10,
        "the [5/5] error must reach 1e-10, got {previous:e}"
    );
    assert!(measured[0] > 1e-5);
    assert!(measured.windows(2).all(|pair| pair[1] <= pair[0]));
}

#[test]
fn factorially_divergent_same_sign_series_has_no_borel_sum() {
    // sum_n n! z^n has Borel transform 1/(1 - z t), with a pole at t = 1/z on
    // the positive axis. There is no Borel sum, and the estimator must report
    // that rather than hand back the principal value.
    let z: f64 = 0.1;
    let coeffs: Vec<f64> = (0..9).map(factorial).collect();
    let estimator = BorelPade::new(&coeffs, (1, 1), DEFAULT_QUADRATURE).expect("borel");
    // The Borel denominator's zero is at t = 1/z = 10, inside the support.
    assert!(estimator.support() > 1.0 / z);
    assert_abs_diff_eq!(
        estimator.borel_approximant().denominator()[1],
        -1.0,
        epsilon = 1e-12
    );

    let error = estimator.evaluate(z).expect_err("must be singular");
    match error {
        AnalysisError::SingularSystem { field, reason } => {
            assert!(
                field == "borel-integrand" || field == "borel-contour",
                "{field}"
            );
            assert!(
                reason.contains("singular") || reason.contains("ambiguous"),
                "{reason}"
            );
        }
        other => panic!("expected SingularSystem, got {other:?}"),
    }

    // Off the singularity the same approximant is perfectly usable: at z < 0
    // the pole moves to t = -1/|z| and the integral exists. (The Borel sum of
    // the non-alternating series is still only asymptotic, so this is a
    // finite-value check, not an accuracy check.)
    let negative = estimator.evaluate(-z).expect("finite for z < 0");
    assert!(negative.is_finite());
}

#[test]
fn gauss_laguerre_quadrature_reproduces_the_gamma_function() {
    for order in [1usize, 2, 4, 8, 16, 32, 48, 64] {
        let (nodes, weights) = gauss_laguerre(order).expect("quadrature");
        assert_eq!(nodes.len(), order);
        assert_eq!(weights.len(), order);
        // int_0^inf e^{-t} t^k dt = k! for every k < order.
        for k in 0..order {
            let approximate: f64 = nodes
                .iter()
                .zip(weights.iter())
                .map(|(node, weight)| weight * node.powi(k as i32))
                .sum();
            let exact = factorial(k);
            assert!(
                (approximate - exact).abs() <= exact * 1e-11,
                "{order}-node Gauss-Laguerre: int t^{k} = {approximate}, exact {exact}"
            );
        }
        // Normalized weights: int e^{-t} dt = 1.
        let total: f64 = weights.iter().sum();
        assert_abs_diff_eq!(total, 1.0, epsilon = 1e-12);
        // Nodes ascend, stay positive, and reach out to the last Laguerre
        // zero, which grows like 4n (measured: 22.9 at n = 8, 51.7 at n = 16,
        // 234.8 at n = 64).
        assert!(nodes.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(nodes[0] > 0.0);
        if order >= 4 {
            assert!(
                nodes[order - 1] > 2.0 * order as f64,
                "{order}-node quadrature reaches only {:.3}",
                nodes[order - 1]
            );
        }
    }
    assert!(gauss_laguerre(0).is_err());
    assert!(gauss_laguerre(MAX_QUADRATURE + 1).is_err());
}

// ---------------------------------------------------------------------------
// Anchor 4: Shanks acceleration of the alternating geometric series
// ---------------------------------------------------------------------------

#[test]
fn shanks_accelerates_the_alternating_geometric_series() {
    // sum_n (-1)^n z^n at z = 0.9 converges as slowly as it can: the raw
    // partial sum after 11 terms is 31% off, after 25 terms still 7% off.
    let z: f64 = 0.9;
    let exact = 1.0 / (1.0 + z);
    // c_n = (-1)^n; the point z is supplied to the estimator, not folded in.
    let coeffs: Vec<f64> = (0..=24).map(|n| (-1.0_f64).powi(n)).collect();
    let series = Series::new(coeffs.clone()).expect("series");
    let raw = series.evaluate(z).expect("raw");
    assert!((raw - exact).abs() / exact > 1e-2);

    // eps_2 is the first Shanks entry and is exact for a geometric sequence.
    let shanks = Shanks::new(&coeffs, z, 1).expect("shanks");
    let value = shanks.value().expect("value");
    assert!(
        (value - exact).abs() < 1e-3,
        "Shanks on sum (-1)^n 0.9^n must reach 1e-3, got {value} vs {exact} \
         (error {:e})",
        (value - exact).abs()
    );
    // Measured: 2.1e-16 -- the sequence is exactly geometric.
    assert_abs_diff_eq!(value, exact, epsilon = 1e-14);
    assert_eq!(shanks.partial_sums().len(), 3);
    assert_eq!(shanks.order(), 1);
    assert_abs_diff_eq!(shanks.at(), z, epsilon = 0.0);

    // A slowly converging non-geometric series is where the higher columns
    // earn their keep: sum (-1)^n / (n+1) = ln 2.
    let log_coeffs: Vec<f64> = (0..21)
        .map(|n| (-1.0_f64).powi(n) / f64::from(n + 1))
        .collect();
    let mut best: f64 = f64::INFINITY;
    let mut monotone = true;
    let mut previous = f64::INFINITY;
    for order in 1..=10 {
        let shanks = Shanks::new(&log_coeffs, 1.0, order).expect("shanks");
        if let Ok(value) = shanks.value() {
            let error = (value - std::f64::consts::LN_2).abs();
            if error > previous {
                monotone = false;
            }
            previous = error;
            best = best.min(error);
        }
    }
    assert!(
        best < 1e-12,
        "Shanks on the Leibniz series for ln 2 must reach 1e-12, best error {best:e}"
    );
    assert!(
        monotone,
        "the epsilon columns must converge monotonically for ln 2"
    );
}

#[test]
fn shanks_reports_undefined_entries_instead_of_nan() {
    // eps_1 = 1/(A_{n+1} - A_n); a series whose partial sums stop changing
    // makes that difference zero, and every entry depending on it is
    // undefined. The estimator must return an error, not NaN.
    let coeffs = vec![1.0, 0.0, 0.0, 0.0, 0.0];
    let shanks = Shanks::new(&coeffs, 1.0, 1).expect("shanks");
    let error = shanks.value().expect_err("eps_2 must be undefined");
    assert!(matches!(error, AnalysisError::SingularSystem { field, .. } if field == "shanks"));
    // The table keeps the poison visible rather than quietly dropping it.
    assert!(shanks.table().iter().flatten().any(|entry| entry.is_nan()));
}

#[test]
fn shanks_requires_a_partial_sum_sequence() {
    // Order 2 needs 2 * 2 + 1 = 5 coefficients.
    assert!(Shanks::new(&[1.0, 1.0], 1.0, 2).is_err());
    assert!(Shanks::new(&[1.0, 1.0], 1.0, 0).is_ok());
    assert!(Shanks::new(&[], 1.0, 1).is_err());
    assert!(Shanks::new(&[1.0, 2.0, 3.0], f64::NAN, 1).is_err());

    // A Shanks estimator only answers at the point it was built at.
    let shanks = Shanks::new(&[1.0, -0.5, 0.25], 1.0, 1).expect("shanks");
    let estimator = Estimator::Shanks(shanks);
    assert!(estimator.evaluate(0.5).is_err());
    assert!(estimator.evaluate(1.0).is_ok());
    assert_eq!(estimator.name(), "shanks");
}

// ---------------------------------------------------------------------------
// Failure modes: singular systems are reported, never NaN
// ---------------------------------------------------------------------------

#[test]
fn pade_denominator_zero_is_an_error_not_an_infinity() {
    // The geometric series' [1/1] is 1/(1 - z): its pole at z = 1 is real, so
    // this is the honest "evaluate at a pole" case.
    let pade = Pade::fit(&geometric(3), (1, 1)).expect("pade");
    assert_abs_diff_eq!(pade.denominator_at(1.0), 0.0, epsilon = 1e-15);
    let error = pade
        .evaluate(1.0)
        .expect_err("must be singular at the pole");
    match error {
        AnalysisError::SingularSystem { field, reason } => {
            assert_eq!(field, "pade-evaluate");
            assert!(reason.contains("vanishes"), "{reason}");
        }
        other => panic!("expected SingularSystem, got {other:?}"),
    }

    // Next to the pole the value is finite but huge: the error is about the
    // pole, not about overflow.
    let near = pade.evaluate(1.0 - 1e-9).expect("finite off the pole");
    assert!(near.is_finite() && near.abs() > 1e8);

    // Non-finite and short inputs are rejected before any algebra happens.
    assert!(Pade::fit(&[1.0, f64::NAN, 2.0], (1, 1)).is_err());
    assert!(Pade::fit(&[1.0], (0, 0)).is_ok());
    assert!(Pade::fit(&[1.0, 2.0], (1, 1)).is_err());
    // An evaluation point has to be finite too.
    let pade = Pade::fit(&exponential_taylor(6), (3, 3)).expect("pade");
    assert!(pade.evaluate(f64::INFINITY).is_err());
}

#[test]
fn invalid_inputs_are_rejected_with_the_field_that_is_wrong() {
    assert!(Series::new(Vec::new()).is_err());
    assert!(Series::new(vec![1.0, f64::INFINITY]).is_err());
    let series = Series::new(exponential_taylor(6)).expect("series");
    assert!(series.evaluate(f64::NAN).is_err());

    // The quadrature order is validated on both ends.
    assert!(BorelPade::new(&exponential_taylor(6), (3, 3), 0).is_err());
    assert!(BorelPade::new(&exponential_taylor(6), (3, 3), MAX_QUADRATURE + 1).is_err());
    // Too few coefficients for the requested order.
    assert!(BorelPade::new(&[1.0, 2.0], (2, 2), 16).is_err());
    // The factorial limit is explicit and leaves room for real expansions.
    assert_eq!(MAX_FACTORIAL, 170);
    assert!(BorelPade::new(&vec![1.0; MAX_FACTORIAL + 2], (0, 0), 16).is_err());
}

#[test]
fn near_singular_pade_system_is_reported_as_singular() {
    // Six coefficients that are almost, but not exactly, geometric.
    let near: Vec<f64> = (0..7).map(|k| 1.0 + 1e-14 * k as f64).collect();
    // Either a value or a SingularSystem is acceptable at this margin, but the
    // value must never be NaN: that is the whole contract.
    match Pade::fit(&near, (3, 3)) {
        Ok(pade) => {
            let value = pade.evaluate(0.5).expect("finite");
            assert!(value.is_finite());
        }
        Err(error) => assert!(matches!(error, AnalysisError::SingularSystem { .. })),
    }

    // Exactly geometric is rejected outright: the rows are identical.
    let error = Pade::fit(&geometric(4), (2, 2)).expect_err("identical rows");
    assert!(
        matches!(error, AnalysisError::SingularSystem { .. }),
        "{error:?}"
    );
}

// ---------------------------------------------------------------------------
// CDet hookup: a real expansion, resummed
// ---------------------------------------------------------------------------

#[test]
fn cdet_m4_series_is_resummed_toward_exact_diagonalization() {
    use qmc_rs::diagrammatic::cdet::PolaronModel;

    // The M = 4 ring anchor shared with tests/adapters_diagrammatic.rs.
    const CDET_RATIO_ED: f64 = 0.708_381_491;
    let model = PolaronModel::new(4, 0.5, 0.0, 0.3, 0.2, 0.4, 2.0).expect("model");
    let estimate = model.series_partition(4, 12).expect("series");
    let coeffs = estimate.orders.clone();
    assert_eq!(coeffs.len(), 5, "order 4 means c_0 .. c_4");
    assert_abs_diff_eq!(coeffs[0], 1.0, epsilon = 1e-15);
    // The coefficients alternate in sign: the condition Borel-Pade needs, no
    // singularity of the Borel transform on the positive axis.
    assert!(coeffs[1] < 0.0 && coeffs[2] > 0.0 && coeffs[3] < 0.0 && coeffs[4] > 0.0);
    assert_abs_diff_eq!(estimate.total, 0.709_097_162_177_038, epsilon = 1e-12);

    let series = Series::from_diagrammatic_orders(&coeffs).expect("series");
    let bare = series.partial_sum();
    let bare_error = (bare - CDET_RATIO_ED).abs();

    let pade = series.pade_diagonal().expect("pade");
    assert_eq!(pade.orders(), (2, 2));
    let pade_value = pade.evaluate(1.0).expect("value");
    let pade_error = (pade_value - CDET_RATIO_ED).abs();

    let borel = series
        .borel_pade_diagonal(DEFAULT_QUADRATURE)
        .expect("borel");
    let borel_value = borel.evaluate(1.0).expect("value");
    let borel_error = (borel_value - CDET_RATIO_ED).abs();

    // Both resummations beat the bare truncation.
    assert!(
        pade_error < bare_error,
        "[2/2] ({pade_value}) must beat the bare order-4 sum ({bare}) against ED {CDET_RATIO_ED}"
    );
    assert!(
        borel_error < bare_error,
        "Borel-Pade ({borel_value}) must beat the bare order-4 sum"
    );
    // Measured at slices = 12: bare 7.16e-4, [2/2] 6.61e-5, Borel [2/2] 2.11e-4.
    assert!(pade_error < 1e-4, "measured [2/2] error {:e}", pade_error);
    assert!(borel_error < 3e-4, "measured Borel error {:e}", borel_error);

    // The two estimators bracket the ED value; their spread is the honest
    // uncertainty of a four-coefficient resummation.
    assert!(
        (pade_value - CDET_RATIO_ED).signum() != (borel_value - CDET_RATIO_ED).signum(),
        "expected [2/2] and Borel to bracket ED, got {pade_value} and {borel_value}"
    );

    // Both are reachable through one dispatch type.
    for estimator in [Estimator::Pade(pade), Estimator::BorelPade(borel)] {
        let value = estimator.evaluate(1.0).expect("value");
        assert!(value.is_finite());
        assert!(estimator.name() == "pade" || estimator.name() == "borel-pade");
        assert_eq!(estimator.input_terms(), 5);
    }
}

#[test]
fn cdet_series_is_not_resummable_beyond_its_truncation() {
    use qmc_rs::diagrammatic::cdet::PolaronModel;

    // The same anchor, asking for more than four coefficients can give: a
    // [3/3] Pade needs seven. The failure must be explicit, not a silent
    // lower-order fallback.
    let model = PolaronModel::new(4, 0.5, 0.0, 0.3, 0.2, 0.4, 2.0).expect("model");
    let estimate = model.series_partition(4, 6).expect("series");
    let series = Series::from_diagrammatic_orders(&estimate.orders).expect("series");
    assert!(series.pade((3, 3)).is_err());
    assert!(series.borel_pade_diagonal(DEFAULT_QUADRATURE).is_ok());
}

// ---------------------------------------------------------------------------
// The module stays a leaf in the crate graph
// ---------------------------------------------------------------------------

#[test]
fn resummation_is_independent_of_maximum_entropy() {
    // Both analysis entry points coexist without either requiring the other:
    // MaxEnt still resolves, and a resummation runs in the same binary.
    let _ = maximum_entropy;
    let series = Series::new(exponential_taylor(6)).expect("series");
    assert_eq!(Resummation::name(&series), "series");
    assert_eq!(series.input_terms(), 7);
    assert!(PowerSeriesResummation::evaluate(&series, 1.0).is_ok());
}
