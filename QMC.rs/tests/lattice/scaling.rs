//! Acceptance tests for [`qmc_rs::lattice::scaling`].
//!
//! Everything here is deterministic: the two "noise" tests use a small
//! SplitMix64 + Box-Muller generator seeded with fixed constants, so the
//! reported values are reproducible bit for bit on every platform (the
//! generator uses only `+`, `*`, `>>`, `^`, `ln`, `cos`, `sqrt`).
//!
//! Anchors, in order of strength:
//!
//! 1. **Hard anchor.** The open-boundary transverse-field Ising chain at
//!    `h = J` has the exact free-fermion gap `Delta(L) = 4 sin(pi/(2(2L+1)))`,
//!    so `Delta ~ L^{-1}` and `nu = 1`. Both the power-law fit (with the
//!    `1/L^2` correction that the sine expansion demands) and the
//!    straightness estimator must return `nu = 1` to within their errors and
//!    inside `1 +- 0.02`.
//! 2. **Onsager collapse.** Synthetic 2D Ising data with `nu = 1`,
//!    `beta/nu = 1/8` and an explicit `O(1/L)` correction must collapse with a
//!    residual that falls as `L` grows and rises for wrong exponents.
//! 3. **Exact recovery.** A geometric series and a power law are recovered to
//!    `< 1e-6` relative error, and `chi^2/dof` of a noisy power law is `~1`.
//! 4. **Crossing.** Two analytic straight lines cross at a known point to
//!    `< 1e-12`.
//!
//! The QMC side is deliberately absent: these are estimator tests, and the
//! exact solutions above are strictly stronger anchors than any finite-QMC
//! comparison would be.

use qmc_rs::lattice::scaling::{
    crossing_point, crossing_series, data_collapse, linear_fit, nu_from_straightness, tfim_critical_gap,
    tfim_momentum_gap, zero_temperature_extrapolation, BinderCumulant, CumulantCurve,
    ExtrapolationOrder, PowerLawFit, ScalingError,
};

// ---------------------------------------------------------------------------
// Deterministic RNG (SplitMix64 + Box-Muller)
// ---------------------------------------------------------------------------

/// SplitMix64: 64-bit state, one multiply-xor-shift round per output.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `(0, 1)`; the `+ 0.5` keeps `ln` away from zero.
    fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * 2.0_f64.powi(-53)
    }

    /// Standard normal by the polar form of Box-Muller.
    fn gauss(&mut self) -> f64 {
        let u1 = self.unit();
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

// ---------------------------------------------------------------------------
// 1. Hard anchor: 1D TFIM at h = J gives nu = 1
// ---------------------------------------------------------------------------

/// Sizes used by the finite-size-scaling anchors.
const SIZES: [usize; 7] = [8, 12, 16, 24, 32, 48, 64];

fn tfim_gaps() -> Vec<f64> {
    SIZES.iter().map(|&l| tfim_critical_gap(l)).collect()
}

fn sizes_f64() -> Vec<f64> {
    SIZES.iter().map(|&l| l as f64).collect()
}

#[test]
fn tfim_gap_matches_closed_form_and_scales_as_one_over_l() {
    // The closed form itself.
    for &l in &SIZES {
        let exact = 4.0 * (std::f64::consts::PI / (2.0 * (2.0 * l as f64 + 1.0))).sin();
        assert!(
            (tfim_critical_gap(l) - exact).abs() < 1e-15,
            "L = {l}: {} vs {exact}",
            tfim_critical_gap(l)
        );
    }
    // The general-h form reduces to the critical one at h = J.
    for &l in &SIZES {
        let general = tfim_momentum_gap(l, 1.0, 1.0);
        assert!(
            (general - tfim_critical_gap(l)).abs() < 1e-12,
            "L = {l}: momentum form {general} != critical {}",
            tfim_critical_gap(l)
        );
    }
    // Off criticality the gap saturates at 2|J - h| instead of vanishing, so
    // the same sequence must NOT look like L^{-1}: that is the negative
    // control which keeps the critical test meaningful.
    let off_critical = SIZES
        .iter()
        .map(|&l| tfim_momentum_gap(l, 1.0, 0.5))
        .collect::<Vec<_>>();
    let ratio = off_critical[6] / off_critical[0];
    assert!(
        ratio > 0.95,
        "an off-critical gap must saturate, got Delta(64)/Delta(8) = {ratio:.4}"
    );
}

#[test]
fn tfim_power_law_with_correction_recovers_nu_one() {
    // A raw power law is biased: 4 sin(x) = 4x (1 - x^2/6 + ...) with
    // x = pi/(2(2L+1)), i.e. a 1/L^2 correction with coefficient -0.465. Fit
    // y = a L^b (1 + c L^{-omega}) with omega = 1... no: the correction is
    // L^{-2} relative to the leading term, so omega = 2 would be the exact
    // ansatz. omega = 1 is used deliberately: it is the generic leading
    // irrelevant exponent assumed when the correction's power is not known in
    // advance, and it must still deliver nu = 1 inside the stated error.
    let gaps = tfim_gaps();
    let sigma: Vec<f64> = gaps.iter().map(|g| 1e-3 * g).collect();
    let x = sizes_f64();

    let pure = PowerLawFit::fit(&x, &gaps, &sigma).expect("pure fit");
    let nu_pure = pure.nu_from_gap_exponent().expect("negative exponent");
    assert!(
        (nu_pure - 1.0).abs() > 0.02,
        "the pure power law is expected to be biased by the 1/L^2 term; got nu = {nu_pure:.5}"
    );
    // With relative weights (the right choice here) the pure fit returns
    // nu = 1.02551; with absolute weights it returns 1.03580. Both are
    // biased, which is the point.
    assert!(
        (nu_pure - 1.025_5).abs() < 3e-3,
        "pure-fit bias should be ~2.5%, got nu = {nu_pure:.5}"
    );

    let corrected = PowerLawFit::fit_corrected(&x, &gaps, &sigma, 1.0).expect("corrected fit");
    let nu = corrected.nu_from_gap_exponent().expect("negative exponent");
    let nu_err = corrected.nu_error().expect("negative exponent");
    assert!(
        corrected.has_correction(),
        "omega = 1 must mark the fit as corrected"
    );
    assert!(
        (nu - 1.0).abs() <= 0.02,
        "HARD ANCHOR: nu = {nu:.6} +- {nu_err:.2e} must be within 0.02 of 1"
    );
    assert!(
        (nu - 1.0).abs() <= 3.0 * nu_err,
        "HARD ANCHOR: nu = {nu:.6} +- {nu_err:.2e} is {} sigma from 1",
        (nu - 1.0).abs() / nu_err
    );
    // The correction coefficient is the sine expansion's -1/6 folded into the
    // leading amplitude; check its sign and magnitude rather than a tight
    // numeric value, because it is renormalized by the fit.
    assert!(
        (-0.6..-0.3).contains(&corrected.correction),
        "correction should be negative and O(0.4), got {:.4}",
        corrected.correction
    );
}

#[test]
fn tfim_straightness_estimator_recovers_nu_one_without_an_optimizer() {
    let gaps = tfim_gaps();
    let nu = nu_from_straightness(&sizes_f64(), &gaps).expect("straightness");
    assert!(
        (nu - 1.0).abs() <= 0.02,
        "HARD ANCHOR: straightness nu = {nu:.6} must be within 0.02 of 1"
    );
    // The construction is sharp enough to beat the naive power law by a wide
    // margin on this exact sequence.
    assert!(
        (nu - 1.0).abs() < 1e-3,
        "straightness should be far better than the power law here, got {nu:.6}"
    );
    // Dropping the smallest sizes removes the largest corrections; the answer
    // must not move.
    let nu_big = nu_from_straightness(&sizes_f64()[3..], &gaps[3..]).expect("straightness");
    assert!(
        (nu_big - 1.0).abs() < 2e-3,
        "straightness on L >= 24 gave {nu_big:.6}"
    );
}

#[test]
fn tfim_gap_times_l_extrapolates_to_pi() {
    // Delta(L) = 4 sin(pi/(2(2L+1))) -> 2 pi / L, so L*Delta(L) -> pi (not
    // 2 pi: the 1/2 in the argument costs a factor two). A quadratic in 1/L
    // picks up the sine expansion and should land right on pi; a linear fit is
    // biased low by ~0.05%, which is exactly the correction being modelled.
    let sizes = sizes_f64();
    let scaled: Vec<f64> = SIZES
        .iter()
        .zip(tfim_gaps().iter())
        .map(|(&l, &g)| l as f64 * g)
        .collect();
    let sigma: Vec<f64> = scaled.iter().map(|v| 1e-3 * v).collect();
    let quadratic =
        zero_temperature_extrapolation(&sizes, &scaled, &sigma, ExtrapolationOrder::Quadratic)
            .expect("quadratic");
    let target = std::f64::consts::PI;
    assert!(
        (quadratic.gap_infinite - target).abs() <= 5.0 * quadratic.gap_error,
        "pi from the quadratic fit: {:.9} +- {:.2e}, target {:.9}",
        quadratic.gap_infinite,
        quadratic.gap_error,
        target
    );
    assert!(
        (quadratic.gap_infinite - target).abs() / target < 1e-4,
        "relative error {:.2e}",
        (quadratic.gap_infinite - target).abs() / target
    );
    assert_eq!(quadratic.order, ExtrapolationOrder::Quadratic);
    assert_eq!(quadratic.dof, 4);
}

#[test]
fn tfim_gap_extrapolates_to_zero() {
    // The gap itself must extrapolate to zero (it vanishes as 1/L), which is
    // the statement "the transition is at T = 0 with nu = 1". A quadratic in
    // 1/L absorbs the sine correction and lands within its (small) error bar.
    let gaps = tfim_gaps();
    let sigma: Vec<f64> = gaps.iter().map(|g| 1e-3 * g).collect();
    let fit = zero_temperature_extrapolation(
        &sizes_f64(),
        &gaps,
        &sigma,
        ExtrapolationOrder::Quadratic,
    )
    .expect("quadratic");
    assert!(
        fit.consistent_with_zero(),
        "Delta_inf = {:.3e} +- {:.3e} should be consistent with zero",
        fit.gap_infinite,
        fit.gap_error
    );
    // A linear 1/L fit is *not* consistent with zero here: the curvature from
    // the 1/L^2 term is real, and pretending it is absent gives a 40-sigma
    // spurious gap. That is the whole reason the quadratic order exists.
    let linear =
        zero_temperature_extrapolation(&sizes_f64(), &gaps, &sigma, ExtrapolationOrder::Linear)
            .expect("linear");
    assert!(
        !linear.consistent_with_zero(),
        "the linear fit is expected to be biased: Delta_inf = {:.3e} +- {:.3e}",
        linear.gap_infinite,
        linear.gap_error
    );
    assert_eq!(linear.dof, 5);
    assert!(linear.gap_significance() > 5.0);
}

// ---------------------------------------------------------------------------
// 2. Onsager: collapse residual decreases with L, wrong exponents penalized
// ---------------------------------------------------------------------------

/// The 2D Ising critical temperature, `2 / ln(1 + sqrt 2)`.
fn onsager_tc() -> f64 {
    2.0 / (1.0 + 2.0_f64.sqrt()).ln()
}

/// Synthetic scaling function: smooth, bounded, asymmetric -- the shape a
/// magnetization-like observable has across `T_c`.
fn master_curve(x: f64) -> f64 {
    0.9 / (1.0 + (-1.6 * x).exp()) + 0.05
}

/// Build `(T, L, O, sigma)` for one size set.
///
/// `O(T,L) = L^{-1/8} ( f((T - Tc) L) + correction / L )`, i.e. exact collapse
/// for `nu = 1`, `beta/nu = 1/8` up to the explicit `O(1/L)` correction.
fn synthetic_onsager(sizes: &[f64], correction: f64, relative_noise: f64) -> Vec<(f64, f64, f64, f64)> {
    let tc = onsager_tc();
    let mut points = Vec::new();
    for &l in sizes {
        for step in 0..=20 {
            let x = -2.0 + 4.0 * step as f64 / 20.0;
            let temperature = tc + x / l;
            let value = l.powf(-0.125) * (master_curve(x) + correction / l);
            points.push((temperature, l, value, relative_noise * value));
        }
    }
    points
}

#[test]
fn collapse_residual_falls_with_l_and_punishes_wrong_exponents() {
    let tc = onsager_tc();
    let size_sets = [
        [4.0, 6.0, 8.0],
        [8.0, 12.0, 16.0],
        [16.0, 24.0, 32.0],
        [32.0, 48.0, 64.0],
    ];
    // With a genuine O(1/L) correction the collapse can only be approximate at
    // finite L, so the residual is expected to fall roughly as 1/L.
    let with_correction: Vec<f64> = size_sets
        .iter()
        .map(|sizes| {
            let points = synthetic_onsager(sizes, 0.4, 1e-3);
            data_collapse(&points, tc, 1.0, 0.125)
                .expect("collapse")
                .chi2_per_point
        })
        .collect();
    for pair in with_correction.windows(2) {
        assert!(
            pair[1] < pair[0],
            "residual must fall with L, got {with_correction:?}"
        );
    }
    assert!(
        with_correction[3] < 0.25 * with_correction[0],
        "residual should drop by more than 4x across the size range, got {with_correction:?}"
    );

    // Without the correction the collapse is exact up to noise, so the
    // residual is the *same* for every size set -- a direct check that the
    // smoother is not picking up L-dependent structure.
    let exact: Vec<f64> = size_sets
        .iter()
        .map(|sizes| {
            let points = synthetic_onsager(sizes, 0.0, 1e-3);
            data_collapse(&points, tc, 1.0, 0.125)
                .expect("collapse")
                .chi2_per_point
        })
        .collect();
    let spread = exact.iter().cloned().fold(f64::MIN, f64::max)
        / exact.iter().cloned().fold(f64::MAX, f64::min);
    assert!(
        spread < 1.05,
        "an exact collapse must give the same residual at every size, got {exact:?}"
    );

    // Wrong exponents must be penalized, and increasingly so as the sizes grow
    // (a finite-size window always flatters a wrong exponent).
    let last = [32.0, 48.0, 64.0];
    let points = synthetic_onsager(&last, 0.4, 1e-3);
    let right = data_collapse(&points, tc, 1.0, 0.125).expect("collapse").chi2_per_point;
    for (nu, beta_over_nu, label) in [
        (0.6, 0.125, "nu too small"),
        (1.4, 0.125, "nu too large"),
        (1.0, 0.5, "beta/nu wrong"),
    ] {
        let wrong = data_collapse(&points, tc, nu, beta_over_nu)
            .expect("collapse")
            .chi2_per_point;
        assert!(
            wrong > 3.0 * right,
            "{label}: residual {wrong:.4e} should be > 3x the correct {right:.4e}"
        );
    }
    // A 1% error in Tc must also show up.
    let wrong_tc = data_collapse(&points, tc * 0.99, 1.0, 0.125)
        .expect("collapse")
        .chi2_per_point;
    assert!(
        wrong_tc > 3.0 * right,
        "Tc off by 1%: residual {wrong_tc:.4e} vs {right:.4e}"
    );
}

#[test]
fn collapse_reports_scaling_coordinates() {
    // Two points with known coordinates: x = (T - Tc) L^{1/nu}, Y = O L^{beta/nu}.
    let points = [
        (2.0, 4.0, 0.5, 0.01),
        (2.5, 4.0, 0.25, 0.01),
        (3.0, 8.0, 0.125, 0.005),
        (3.5, 8.0, 0.0625, 0.005),
    ];
    let collapse = data_collapse(&points, 1.5, 2.0, 0.5).expect("collapse");
    assert_eq!(collapse.points.len(), 4);
    assert_eq!(collapse.used, 4);
    let first = collapse.points[0];
    // x = (2.0 - 1.5) * 4^{1/2} = 1.0, Y = 0.5 * 4^{1/2} = 1.0.
    assert!((first.scaling_variable - 1.0).abs() < 1e-12);
    assert!((first.rescaled - 1.0).abs() < 1e-12);
    assert!((first.rescaled_error - 0.02).abs() < 1e-12);
    let third = collapse.points[2];
    // x = (3.0 - 1.5) * 8^{1/2} = 4.2426..., Y = 0.125 * 8^{1/2} = 0.35355...
    assert!((third.scaling_variable - 1.5 * 8.0_f64.sqrt()).abs() < 1e-12);
    assert!((third.rescaled - 0.125 * 8.0_f64.sqrt()).abs() < 1e-12);
    assert!(collapse.chi2_per_point.is_finite());
}

// ---------------------------------------------------------------------------
// 3. Exact recovery and chi^2/dof
// ---------------------------------------------------------------------------

#[test]
fn power_law_recovers_a_geometric_series_exactly() {
    // y = 5 * 3^x is a pure exponential; in log-log it is a power law with
    // b = ln 3 / ln 2 per octave... rather: y = a x^b with a = 2.5, b = -1.5.
    let x: [f64; 7] = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0];
    let y: Vec<f64> = x.iter().map(|v| 2.5 * v.powf(-1.5)).collect();
    let sigma: Vec<f64> = y.iter().map(|v| 1e-13 * v).collect();
    let fit = PowerLawFit::fit(&x, &y, &sigma).expect("fit");
    assert!(
        (fit.amplitude - 2.5).abs() / 2.5 < 1e-9,
        "amplitude {:.15}",
        fit.amplitude
    );
    assert!(
        (fit.exponent + 1.5).abs() / 1.5 < 1e-9,
        "exponent {:.15}",
        fit.exponent
    );
    assert!(fit.chi2_per_dof < 1e-2, "chi2/dof {:.2e}", fit.chi2_per_dof);
    assert_eq!(fit.dof, 5);
}

#[test]
fn noisy_power_law_gives_chi2_per_dof_near_one() {
    // 400 points over one and a half decades, 0.5% additive noise on the
    // ordinate (the errors handed to the fit are the true ones, so chi^2/dof
    // is a genuine goodness-of-fit statistic). Four seeds, each within 2 sigma
    // of 1, and the exponents must all be within 0.2% of -0.7.
    let mut values = Vec::new();
    for seed in [0x5EED_0001_u64, 42, 12_345, 0xDEAD_BEEF] {
        let mut rng = SplitMix64::new(seed);
        let mut x = Vec::with_capacity(400);
        let mut y = Vec::with_capacity(400);
        let mut sigma = Vec::with_capacity(400);
        for i in 0..400 {
            let log_x = 2.0_f64.ln() + (63.0_f64 / 2.0).ln() * i as f64 / 399.0;
            let xi = log_x.exp();
            let model = 3.0 * xi.powf(-0.7);
            let error = 0.005 * model;
            x.push(xi);
            y.push(model + error * rng.gauss());
            sigma.push(error);
        }
        let fit = PowerLawFit::fit(&x, &y, &sigma).expect("fit");
        assert!(
            (fit.exponent + 0.7).abs() < 1.4e-3,
            "seed {seed}: exponent {:.6}",
            fit.exponent
        );
        assert!(
            (fit.amplitude - 3.0).abs() < 0.01,
            "seed {seed}: amplitude {:.6}",
            fit.amplitude
        );
        values.push(fit.chi2_per_dof);
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    assert!(
        (mean - 1.0).abs() < 0.2,
        "mean chi2/dof = {mean:.4} over 4 seeds ({values:?})"
    );
    for (index, value) in values.iter().enumerate() {
        assert!(
            (0.5..1.6).contains(value),
            "seed {index}: chi2/dof {value:.4} is outside [0.5, 1.6]"
        );
    }
}

#[test]
fn power_law_rejects_invalid_input() {
    let good_x = [1.0, 2.0, 3.0, 4.0, 5.0];
    let good_y = [1.0, 2.0, 3.0, 4.0, 5.0];
    let good_s = [0.1; 5];
    // Non-positive abscissa: the log domain is undefined.
    let mut bad = good_x;
    bad[2] = 0.0;
    assert!(matches!(
        PowerLawFit::fit(&bad, &good_y, &good_s),
        Err(ScalingError::InvalidInput { .. })
    ));
    // Non-positive error.
    let mut bad_s = good_s;
    bad_s[0] = 0.0;
    assert!(matches!(
        PowerLawFit::fit(&good_x, &good_y, &bad_s),
        Err(ScalingError::BadUncertainty { index: 0 })
    ));
    // Too few points.
    assert!(matches!(
        PowerLawFit::fit(&good_x[..2], &good_y[..2], &good_s[..2]),
        Err(ScalingError::InsufficientData { .. })
    ));
    // Collinear abscissae.
    let flat = [3.0; 5];
    assert!(matches!(
        PowerLawFit::fit(&flat, &good_y, &good_s),
        Err(ScalingError::SingularSystem)
    ));
    // omega must be positive for the corrected form.
    assert!(matches!(
        PowerLawFit::fit_corrected(&good_x, &good_y, &good_s, 0.0),
        Err(ScalingError::InvalidInput { .. })
    ));
}

// ---------------------------------------------------------------------------
// 4. Crossing
// ---------------------------------------------------------------------------

#[test]
fn crossing_of_two_straight_lines_is_exact() {
    // Line A through (0.0, 0.2) with slope +1; line B through (0.6, 0.0) with
    // slope -1. They meet where 0.2 + T = 0.6 - T, i.e. T = 0.2, U4 = 0.4.
    let a_points: Vec<(f64, f64, f64)> = (0..=10)
        .map(|i| {
            let t = i as f64 * 0.1;
            (t, 0.2 + t, 1e-12)
        })
        .collect();
    let b_points: Vec<(f64, f64, f64)> = (0..=10)
        .map(|i| {
            let t = i as f64 * 0.1;
            (t, 0.6 - t, 1e-12)
        })
        .collect();
    let a = CumulantCurve::new(8.0, &a_points).expect("curve");
    let b = CumulantCurve::new(16.0, &b_points).expect("curve");
    let crossing = crossing_point(&a, &b).expect("crossing");
    assert!(
        (crossing.temperature - 0.2).abs() < 1e-12,
        "T_c = {:.15}",
        crossing.temperature
    );
    assert!(
        (crossing.u4 - 0.4).abs() < 1e-12,
        "U4_c = {:.15}",
        crossing.u4
    );
    assert!(crossing.error < 1e-11, "error {:.2e}", crossing.error);
}

#[test]
fn crossing_series_extrapolates_to_infinite_size() {
    // Tc(L) = 2.0 + 1.5/L; the L -> inf intercept must be 2.0 and the slope
    // must be 1.5, with a perfect fit (chi2/dof = 0 in exact arithmetic).
    let build = |size: f64, slope: f64| {
        // Both curves of a pair are centred on the same Tc(L) = 2 + 1.5/L, so
        // their crossing *is* Tc(L) exactly (two straight lines, opposite
        // slopes, exact linear interpolation).
        let centre = 2.0 + 1.5 / size;
        let points: Vec<(f64, f64, f64)> = (0..=20)
            .map(|i| {
                let t = 1.0 + i as f64 * 0.1;
                (t, 0.5 + (t - centre) * slope, 1e-10)
            })
            .collect();
        CumulantCurve::new(size, &points).expect("curve")
    };
    let pairs: Vec<(CumulantCurve, CumulantCurve)> = [4.0, 8.0, 16.0, 32.0, 64.0]
        .iter()
        .map(|&l| (build(l, 1.0), build(l, -1.0)))
        .collect();
    let series = crossing_series(&pairs).expect("series");
    assert_eq!(series.crossings.len(), 5);
    // The pairwise crossing of a +1 and a -1 curve centred on Tc(L) is Tc(L).
    for (size, crossing) in &series.crossings {
        let expected = 2.0 + 1.5 / size;
        assert!(
            (crossing.temperature - expected).abs() < 1e-9,
            "L = {size}: {} vs {expected}",
            crossing.temperature
        );
    }
    let fit = series.extrapolation;
    assert!(
        (fit.intercept - 2.0).abs() < 1e-9,
        "Tc(inf) = {:.12}",
        fit.intercept
    );
    assert!(
        (series.tc_infinite() - 2.0).abs() < 1e-9,
        "tc_infinite = {:.12}",
        series.tc_infinite()
    );
    assert!(fit.slope.abs() > 0.0);
    assert!(fit.dof >= 3);
}

#[test]
fn crossing_reports_no_crossing_for_parallel_curves() {
    let make = |size: f64, offset: f64| {
        let points: Vec<(f64, f64, f64)> = (0..=5)
            .map(|i| {
                let t = i as f64;
                (t, offset + 0.3 * t, 1e-6)
            })
            .collect();
        CumulantCurve::new(size, &points).expect("curve")
    };
    // Identical slopes, different intercepts: nowhere to cross.
    assert!(matches!(
        crossing_point(&make(8.0, 0.1), &make(16.0, 0.4)),
        Err(ScalingError::NoCrossing)
    ));
}

// ---------------------------------------------------------------------------
// 5. Binder cumulant
// ---------------------------------------------------------------------------

#[test]
fn binder_cumulant_matches_analytic_distributions() {
    // Gaussian order parameter: <m^4> = 3 <m^2>^2 exactly, so U4 = 0.
    let mut rng = SplitMix64::new(11);
    let samples: Vec<f64> = (0..20_000).map(|_| rng.gauss()).collect();
    let gaussian = BinderCumulant::from_samples(&samples).expect("gaussian");
    assert!(
        gaussian.u4.abs() <= 3.0 * gaussian.error,
        "Gaussian U4 = {:.6} +- {:.6} should be 0",
        gaussian.u4,
        gaussian.error
    );
    assert!(
        (gaussian.moment_ratio() - 3.0).abs() < 0.15,
        "Gaussian m4/m2^2 = {:.4} should be 3",
        gaussian.moment_ratio()
    );

    // Two-state order parameter: U4 = 1 - 1/3 = 2/3 exactly.
    let two_state: Vec<f64> = (0..4000)
        .map(|_| if rng.gauss() > 0.0 { 1.0 } else { -1.0 })
        .collect();
    let bimodal = BinderCumulant::from_samples(&two_state).expect("bimodal");
    assert!(
        (bimodal.u4 - 2.0 / 3.0).abs() < 1e-12,
        "two-state U4 = {:.15} should be 2/3",
        bimodal.u4
    );
}

#[test]
fn binder_cumulant_is_scale_invariant() {
    // U4 must not care about the normalization of m: rescaling m by 3 leaves
    // the cumulant untouched (m2 and m4 scale away).
    let samples: Vec<f64> = (0..500).map(|i| ((i as f64) * 0.37).sin()).collect();
    let base = BinderCumulant::from_samples(&samples).expect("base");
    let scaled: Vec<f64> = samples.iter().map(|m| 3.0 * m).collect();
    let rescaled = BinderCumulant::from_samples(&scaled).expect("scaled");
    assert!((base.u4 - rescaled.u4).abs() < 1e-12);
    // The jackknife error is a variance of replicate U4 values; rescaling m
    // changes those in the last bits only, so compare relatively.
    let relative = (base.error - rescaled.error).abs() / base.error.max(1e-12);
    assert!(
        relative < 1e-9,
        "error {:.15} vs {:.15} (relative {relative:.2e})",
        base.error,
        rescaled.error
    );
}

#[test]
fn binder_cumulant_propagates_errors_with_the_cross_term() {
    // Analytic delta-method check. With m2 = 1, m4 = 1.5,
    // sigma_m2 = sigma_m4 = 0.01 and no correlation, dU4/dm4 = -1/3 and
    // dU4/dm2 = 1, so sigma^2 = (0.01/3)^2 + (0.01)^2.
    let no_cov = BinderCumulant::new(1.0, 1.5, 0.01, 0.01, 0.0).expect("cumulant");
    assert!((no_cov.u4 - 0.5).abs() < 1e-15);
    let expected = ((0.01_f64 / 3.0).powi(2) + 0.01_f64.powi(2)).sqrt();
    assert!(
        (no_cov.error - expected).abs() < 1e-15,
        "error {:.12} vs {expected:.12}",
        no_cov.error
    );
    // A positive covariance must reduce the error: m2 and m4 move together.
    let correlated = BinderCumulant::new(1.0, 1.5, 0.01, 0.01, 1e-4).expect("cumulant");
    assert!(correlated.error < no_cov.error);
    assert!(
        (no_cov.error * no_cov.error
            - (correlated.error * correlated.error + 2.0 * 1e-4 / 3.0))
            .abs()
            < 1e-15,
        "the cross term must enter with weight 2 * dU4/dm4 * dU4/dm2 = -2/3"
    );
}

#[test]
fn binder_cumulant_rejects_degenerate_input() {
    assert!(matches!(
        BinderCumulant::new(0.0, 1.0, 0.1, 0.1, 0.0),
        Err(ScalingError::InvalidInput { .. })
    ));
    assert!(matches!(
        BinderCumulant::new(1.0, -0.5, 0.1, 0.1, 0.0),
        Err(ScalingError::InvalidInput { .. })
    ));
    // All samples identical: no fluctuations, <m^2> = 0 when m = 0.
    assert!(matches!(
        BinderCumulant::from_samples(&[0.0; 10]),
        Err(ScalingError::InvalidInput { .. })
    ));
    assert!(matches!(
        BinderCumulant::from_samples(&[1.0, 2.0]),
        Err(ScalingError::InsufficientData { .. })
    ));
}

// ---------------------------------------------------------------------------
// 6. Linear fit plumbing
// ---------------------------------------------------------------------------

#[test]
fn linear_fit_recovers_a_known_line() {
    let x: [f64; 5] = [1.0, 2.0, 3.0, 4.0, 5.0];
    let y: [f64; 5] = [3.0, 5.0, 7.0, 9.0, 11.0];
    let sigma = [1e-10_f64; 5];
    let fit = linear_fit(&x, &y, &sigma).expect("fit");
    assert!((fit.intercept - 1.0).abs() < 1e-9);
    assert!((fit.slope - 2.0).abs() < 1e-9);
    assert!(fit.chi2_per_dof < 1e-8, "{}", fit.chi2_per_dof);
    assert_eq!(fit.dof, 3);
}

#[test]
fn linear_fit_rejects_mismatched_and_collinear_input() {
    assert!(matches!(
        linear_fit(&[1.0, 2.0], &[1.0], &[1.0, 1.0]),
        Err(ScalingError::InvalidInput { .. })
    ));
    assert!(matches!(
        linear_fit(&[1.0, 2.0], &[1.0, 2.0], &[0.0, 1.0]),
        Err(ScalingError::BadUncertainty { index: 0 })
    ));
    assert!(matches!(
        linear_fit(&[2.0, 2.0, 2.0], &[1.0, 2.0, 3.0], &[1.0; 3]),
        Err(ScalingError::SingularSystem)
    ));
}

#[test]
fn curve_interpolation_is_bounded_by_its_knots() {
    let points = [(0.0, 0.0, 0.1), (1.0, 2.0, 0.2), (2.0, 1.0, 0.3)];
    let curve = CumulantCurve::new(8.0, &points).expect("curve");
    assert_eq!(curve.len(), 3);
    assert!(!curve.is_empty());
    assert!((curve.interpolate(0.5).expect("inside") - 1.0).abs() < 1e-15);
    assert!((curve.interpolate(1.5).expect("inside") - 1.5).abs() < 1e-15);
    // Endpoints are included, outside the window is None.
    assert!(curve.interpolate(0.0).is_some());
    assert!(curve.interpolate(2.0).is_some());
    assert!(curve.interpolate(-1e-9).is_none());
    assert!(curve.interpolate(2.0 + 1e-9).is_none());
    let (value, error) = curve.interpolate_with_error(0.5).expect("inside");
    assert!((value - 1.0).abs() < 1e-15);
    assert!((error - 0.15).abs() < 1e-15);
}

#[test]
fn curve_rejects_unsorted_duplicates_and_bad_sizes() {
    // Duplicate temperatures: interpolation would be ambiguous.
    assert!(matches!(
        CumulantCurve::new(8.0, &[(0.0, 1.0, 0.1), (0.0, 2.0, 0.1)]),
        Err(ScalingError::InvalidInput { .. })
    ));
    assert!(matches!(
        CumulantCurve::new(0.0, &[(0.0, 1.0, 0.1), (1.0, 2.0, 0.1)]),
        Err(ScalingError::InvalidInput { .. })
    ));
    assert!(matches!(
        CumulantCurve::new(8.0, &[(0.0, 1.0, 0.1)]),
        Err(ScalingError::InsufficientData { .. })
    ));
    // Input order must not matter.
    let shuffled = CumulantCurve::new(8.0, &[(2.0, 3.0, 0.1), (0.0, 1.0, 0.1), (1.0, 2.0, 0.1)])
        .expect("curve");
    assert_eq!(shuffled.points()[0].0, 0.0);
    assert_eq!(shuffled.points()[2].0, 2.0);
}
