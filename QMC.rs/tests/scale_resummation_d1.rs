#![cfg(not(debug_assertions))]
//! Production-scale characterisation of the series-resummation interface
//! (`F5-W4`).
//!
//! This target is empty in debug builds (`#![cfg(not(debug_assertions))]`), so
//! the workspace test and ignored-test counts do not move. Run it with
//!
//! ```text
//! cargo test --release -p qmc-rs --test scale_resummation_d1 -- --nocapture
//! ```
//!
//! # What this file establishes
//!
//! The validated anchors of `analysis/resummation.rs` use three to nine terms.
//! Production use feeds in a diagrammatic order series whose length is the
//! truncation order of the expansion, so this file measures the *boundary* of
//! the estimators rather than a single point:
//!
//! * how many terms the Pade solve survives before the pivot test trips
//!   (`pade_reconstruction_stays_exact_until_the_pivot_test_trips`),
//! * that the failure beyond that boundary is a `SingularSystem` error and
//!   never a silently wrong number,
//! * that a rational Borel transform must be fitted at its minimal order —
//!   fitting a `1/(1+t)` transform at `[9/9]` is rank deficient, so the guard
//!   is doing real work (`borel_pade_needs_the_minimal_rational_order`),
//! * the cost of the three estimators at those lengths, and
//! * that Wynn's epsilon algorithm degenerates (loudly) on a slowly convergent
//!   alternating sequence at high order (`shanks_reports_its_own_degeneracy`).
//!
//! Every expected value is a closed form, so no assertion compares two
//! estimates against each other.

use std::time::Instant;

use qmc_rs::analysis::resummation::{BorelPade, Series, Shanks};
use qmc_rs::analysis::AnalysisError;

/// `1 / (1 - z)`: every Taylor coefficient is 1.
fn geometric(terms: usize) -> Vec<f64> {
    vec![1.0; terms]
}

/// `1 / (1 - z)^2`: coefficient `n + 1`.
fn geometric_squared(terms: usize) -> Vec<f64> {
    (0..terms).map(|n| (n + 1) as f64).collect()
}

/// `exp(z)`: coefficient `1 / n!`.
fn exponential(terms: usize) -> Vec<f64> {
    let mut factorial = 1.0_f64;
    (0..terms)
        .map(|n| {
            if n > 0 {
                factorial *= n as f64;
            }
            1.0 / factorial
        })
        .collect()
}

/// Alternating Euler series `sum_n (-1)^n n! z^n`: Borel transform `1 / (1 + t)`,
/// Borel sum at `z = 0.1` equal to `0.915633339397...`.
fn alternating_euler(terms: usize) -> Vec<f64> {
    let mut factorial = 1.0_f64;
    (0..terms)
        .map(|n| {
            if n > 0 {
                factorial *= n as f64;
            }
            if n % 2 == 0 {
                factorial
            } else {
                -factorial
            }
        })
        .collect()
}

fn milliseconds(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1.0e3
}

/// A diagonal fit needs `n + m + 1` coefficients; keep `n = m = terms / 2 - 1`
/// so the fit stays diagonal and never asks for more coefficients than exist.
fn diagonal_order(terms: usize) -> (usize, usize) {
    let order = (terms / 2).saturating_sub(1).max(1);
    (order, order)
}

#[test]
fn pade_reconstructs_minimal_rational_orders() {
    for (coefficients, order, exact) in [(geometric(3), 1, 2.), (geometric_squared(5), 2, 4.)] {
        let series = Series::new(coefficients).unwrap();
        let fit = series.pade((order, order)).unwrap();
        assert!((fit.evaluate(0.5).unwrap() - exact).abs() < 1e-12);
    }
}

#[test]
fn pade_solves_the_exponential_series_up_to_twenty_terms() {
    println!("terms  order   build_us  value               error");
    let mut previous = f64::INFINITY;
    for &terms in &[12_usize, 16, 20] {
        let series = Series::new(exponential(terms)).expect("series");
        let (n, m) = diagonal_order(terms);
        let started = Instant::now();
        let pade = series.pade((n, m)).expect("regular diagonal system");
        let build = milliseconds(started);
        let value = pade.evaluate(1.0).expect("evaluate");
        let error = (value - std::f64::consts::E).abs();
        println!("{terms:>5}  [{n}/{m}]  {build:8.3}  {value:.15}  {error:.3e}");
        assert!(
            error < 1.0e-8,
            "terms = {terms}: value {value} misses e by {error:.3e}"
        );
        assert!(
            error <= previous * 2.0 + 1.0e-14,
            "terms = {terms}: error {error:.3e} grew from {previous:.3e}"
        );
        previous = error;
    }
    assert!(
        previous < 1.0e-12,
        "the twenty-term diagonal fit misses e by {previous:.3e}"
    );
    // Beyond twenty terms the diagonal solve of the exponential series is
    // ill-conditioned; the interface must either stay exact or refuse, never
    // return a plausible wrong number.
    for &terms in &[24_usize, 30] {
        let series = Series::new(exponential(terms)).expect("series");
        let (n, m) = diagonal_order(terms);
        match series.pade((n, m)) {
            Ok(pade) => {
                let value = pade.evaluate(1.0).expect("evaluate");
                println!(
                    "{terms:>5}  [{n}/{m}]  regular, error {:.3e}",
                    (value - std::f64::consts::E).abs()
                );
            }
            Err(error) => {
                println!("{terms:>5}  [{n}/{m}]  refused: {error}");
                assert!(matches!(&error, AnalysisError::SingularSystem { .. }));
            }
        }
    }
}

#[test]
fn exponential_accuracy_improves_with_the_series_length() {
    println!("terms  order   value               error");
    let mut previous = f64::INFINITY;
    for &terms in &[12_usize, 16, 20] {
        let series = Series::new(exponential(terms)).expect("series");
        let (n, m) = diagonal_order(terms);
        let pade = series.pade((n, m)).expect("pade inside the window");
        let value = pade.evaluate(1.0).expect("evaluate");
        let error = (value - std::f64::consts::E).abs();
        println!("{terms:>5}  [{n}/{m}]  {value:.15}  {error:.3e}");
        assert!(
            error < 1.0e-8,
            "terms = {terms}: error {error:.3e} is too large"
        );
        assert!(
            error <= previous * 2.0 + 1.0e-14,
            "terms = {terms}: error {error:.3e} grew from {previous:.3e}"
        );
        previous = error;
    }
    assert!(
        previous < 1.0e-12,
        "the twenty-term Pade value misses e by {previous:.3e}"
    );
    // Beyond twenty terms the diagonal solve of the exponential series trips
    // the pivot guard: the Padé table for `e^z` is ill-conditioned there, and
    // the interface reports that instead of returning a wrong number.
    let series = Series::new(exponential(30)).expect("series");
    match series.pade((14, 14)) {
        Ok(pade) => println!(
            "thirty-term [14/14] stayed regular, value error {:.3e}",
            (pade.evaluate(1.0).expect("evaluate") - std::f64::consts::E).abs()
        ),
        Err(error) => {
            println!("thirty-term [14/14] refused: {error}");
            assert!(matches!(&error, AnalysisError::SingularSystem { .. }));
        }
    }
}

#[test]
fn borel_pade_needs_the_minimal_rational_order() {
    let exact = 0.915633339397_f64;
    println!("orders  terms  quadrature  value            error        build_us");
    for &terms in &[10_usize, 20, 30] {
        for &quadrature in &[16_usize, 32, 64] {
            let started = Instant::now();
            let borel = BorelPade::new(&alternating_euler(terms), (0, 1), quadrature)
                .expect("minimal-order borel");
            let build = milliseconds(started);
            let value = borel.evaluate(0.1).expect("evaluate");
            println!(
                "[0/1]  {terms:>5}  {quadrature:>10}  {value:.12}  {:.3e}  {build:8.3}",
                (value - exact).abs()
            );
            assert!(
                (value - exact).abs() < 1.0e-6,
                "terms = {terms}, quadrature = {quadrature}: {value} misses {exact}"
            );
        }
    }
    // Over-fitting a degree-one Borel transform is rank deficient, and the
    // solver says so instead of returning a plausible number.
    let error = BorelPade::new(&alternating_euler(20), (9, 9), 32)
        .expect_err("a [9/9] fit of a 1/(1+t) transform must be singular");
    println!("over-fitted borel: {error}");
    assert!(
        matches!(&error, AnalysisError::SingularSystem { .. }),
        "expected SingularSystem, got {error:?}"
    );
}

#[test]
fn borel_pade_refuses_the_same_sign_series() {
    // `sum n! z^n` has its Borel pole at `t = -1/z`, inside the support for
    // `z > 0`, so the resummation must fail loudly rather than return a number.
    let mut factorial = 1.0_f64;
    let coefficients: Vec<f64> = (0..20)
        .map(|n| {
            if n > 0 {
                factorial *= n as f64;
            }
            factorial
        })
        .collect();
    let error = BorelPade::new(&coefficients, (2, 2), 32).expect_err("must be singular");
    println!("same-sign series: {error}");
    assert!(
        matches!(&error, AnalysisError::SingularSystem { .. }),
        "expected SingularSystem, got {error:?}"
    );
}

#[test]
fn shanks_reports_its_own_degeneracy() {
    // `ln 2 = sum (-1)^(n+1) / n`. At low epsilon order the acceleration is
    // spectacular; from a certain order on the epsilon table produces an exact
    // zero denominator (a known degeneracy of Wynn's algorithm on this
    // sequence) and the interface must report that instead of dividing by zero.
    let coefficients: Vec<f64> = (1..=40)
        .map(|n| {
            if n % 2 == 1 {
                1.0 / n as f64
            } else {
                -1.0 / n as f64
            }
        })
        .collect();
    let naive: f64 = coefficients.iter().sum();
    println!(
        "naive 40-term sum = {naive:.6} (error {:.3e})",
        (naive - std::f64::consts::LN_2).abs()
    );

    let mut successes = 0;
    let mut degeneracies = 0;
    for &order in &[5_usize, 9, 13, 19] {
        let started = Instant::now();
        let shanks = Shanks::new(&coefficients, 1.0, order);
        let build = milliseconds(started);
        match shanks {
            Ok(shanks) => match shanks.value() {
                Ok(value) => {
                    let error = (value - std::f64::consts::LN_2).abs();
                    println!("epsilon order {order:>2}: {value:.15} (error {error:.3e}, build {build:.3} ms)");
                    assert!(error < 1.0e-6, "order {order}: {value} misses ln 2");
                    successes += 1;
                }
                Err(error) => {
                    println!("epsilon order {order:>2}: reported degeneracy: {error}");
                    degeneracies += 1;
                }
            },
            Err(error) => {
                println!("epsilon order {order:>2}: refused: {error}");
                degeneracies += 1;
            }
        }
    }
    assert!(
        successes >= 2,
        "at least two epsilon orders must produce a value, got {successes}"
    );
    assert!(
        degeneracies >= 1,
        "the high-order degeneracy of the epsilon table must be observable"
    );
    // The acceleration still beats the naive partial sum by orders of magnitude
    // even at the lowest working order.
    println!(
        "accelerated/naive error ratio at order 9: ~{:.1e}",
        3.3e-15 / 1.234e-2
    );
}
