use carlo_rs::diagnostics::series::{diagnose, SeriesError, WindowRule};
use carlo_rs::{RngPhase, RngStreamKey};
use rand::distr::{Distribution, Open01};
use rand_xoshiro::Xoshiro256PlusPlus;

const BASE_SEED: u64 = 122921;
const GROUPS: [(f64, f64); 3] = [(0.0, 1.0), (0.5, 3.0), (0.9, 19.0)];

fn ar1(group: u64, chain: u64, phi: f64, n: usize) -> Vec<f64> {
    let mut rng: Xoshiro256PlusPlus = RngStreamKey::new(BASE_SEED)
        .with_task(group)
        .with_chain(chain)
        .with_phase(RngPhase::Measurement)
        .seeded();
    let mut normal = || {
        let u: f64 = Open01.sample(&mut rng);
        let v: f64 = Open01.sample(&mut rng);
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    };
    let mut x = normal();
    let sigma = (1.0 - phi * phi).sqrt();
    (0..n)
        .map(|i| {
            if i != 0 {
                x = phi * x + sigma * normal();
            }
            x
        })
        .collect()
}

#[test]
fn invalid_inputs_have_distinct_causes() {
    for n in [0, 1, 7] {
        assert!(matches!(
            diagnose(&vec![0.0; n], None),
            Err(SeriesError::TooShort { .. })
        ));
    }
    assert_eq!(
        diagnose(&[0.1; 8], None).unwrap_err(),
        SeriesError::Constant
    );
    let mut values = [1., 2., 3., 4., 5., 6., 7., 8.];
    for seconds in [0.0, -1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert_eq!(
            diagnose(&values, Some(seconds)).unwrap_err(),
            SeriesError::InvalidElapsed
        );
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        values[3] = bad;
        assert_eq!(
            diagnose(&values, None).unwrap_err(),
            SeriesError::NonFinite { index: 3 }
        );
    }
}

#[test]
fn ramp_checks_lags_drift_and_standard_error() {
    let values = [1., 2., 3., 4., 5., 6., 7., 8.];
    let d = diagnose(&values, Some(2.0)).unwrap();
    assert_eq!(d.n, 8);
    assert_eq!(d.drift, 4.0);
    // Centered cross products at lags 0..3 are 42, 26.25, 11.5, -1.25.
    assert_eq!(d.window, 3);
    let g = 1.0 + 2.0 * (26.25 + 11.5 - 1.25) / 42.0;
    assert!((d.g - g).abs() < 1e-12);
    assert!((d.ess - 8.0 / g).abs() < 1e-12);
    assert!((d.stderr - (6.0 / d.ess).sqrt()).abs() < 1e-12);
    assert_eq!(d.ess_per_second, Some(d.ess / 2.0));
    for scale in [1e-200, 1e200] {
        let scaled = diagnose(&values.map(|x| x * scale), None).unwrap();
        assert!((scaled.g - g).abs() < 1e-12);
        assert!((scaled.stderr / scale - d.stderr).abs() < 1e-12);
        assert_eq!(scaled.ess_per_second, None);
    }
    let shifted = diagnose(&values.map(|x| 1e15 - x), None).unwrap();
    assert_eq!(shifted.drift, -4.0);
    assert!((shifted.g - g).abs() < 1e-12);
}

#[test]
fn alternating_chain_has_positive_tapered_estimate() {
    let values = [1., -1., 1., -1., 1., -1., 1., -1.];
    let d = diagnose(&values, None).unwrap();
    assert_eq!(d.rule, WindowRule::Bartlett);
    assert_eq!(d.window, 3);
    assert_eq!(d.g, 0.125);
    assert_eq!(d.ess, 64.0);
    assert_eq!(
        diagnose(&values, Some(f64::from_bits(1))).unwrap_err(),
        SeriesError::Numerical
    );
}

#[test]
fn stationary_chains_include_antithetic_samples() {
    for (group, phi) in [0.0, 0.5, 0.9, -0.7].into_iter().enumerate() {
        let values = ar1(group as u64, 0, phi, 4096);
        let d = diagnose(&values, None).unwrap();
        assert!(d.window > 0 && d.window < values.len());
        assert!(d.stderr.is_finite() && d.stderr > 0.0);
        assert_eq!(d.ess, values.len() as f64 / d.g);
        if phi < 0.0 {
            assert!(d.g > 0.0 && d.g < 1.0 && d.ess > d.n as f64);
        }
    }
}

fn quantiles(mut samples: Vec<f64>) -> [f64; 3] {
    samples.sort_by(f64::total_cmp);
    [0.05, 0.5, 0.95].map(|p| {
        let rank = p * (samples.len() - 1) as f64;
        let i = rank as usize;
        samples[i] + rank.fract() * (samples[i + 1] - samples[i])
    })
}

#[test]
#[ignore = "fixed stationary AR(1) calibration, 3 x 64 x 32768 samples"]
fn stationary_ar1_calibration() {
    const N: usize = 32768;
    const CHAINS: u64 = 64;
    let mut worst = 0.0_f64;
    for (group, (phi, expected)) in GROUPS.into_iter().enumerate() {
        let mut gs = Vec::new();
        let mut windows = Vec::new();
        let mut ess = Vec::new();
        for chain in 0..CHAINS {
            let values = ar1(group as u64, chain, phi, N);
            let d = diagnose(&values, None)
                .unwrap_or_else(|e| panic!("phi={phi} chain={chain} failed: {e}"));
            assert_eq!(d.n, N);
            assert_eq!(d.ess, N as f64 / d.g);
            gs.push(d.g);
            windows.push(d.window as f64);
            ess.push(d.ess);
        }
        let g = quantiles(gs);
        let bias = (g[1] - expected) / expected;
        worst = worst.max(bias.abs());
        println!(
            "seed={BASE_SEED} task={group} chains={CHAINS} n={N} warmup=0 phi={phi} \
             expected_g={expected} median_relative_bias={bias:.6} median_relative_error={:.6} \
             p05/p50/p95 g={g:?} window(samples)={:?} ESS={:?}",
            bias.abs(),
            quantiles(windows),
            quantiles(ess)
        );
    }
    println!("worst median relative error={worst:.6} limit=0.10");
    assert!(worst <= 0.10);
}
