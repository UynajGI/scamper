//! Independent-chain tests of the real-time interaction expansion.
use nalgebra::Complex;
use qmc_rs::steady::keldysh::{
    exact_reference, BathLevel, KeldyshConfig, KeldyshContour, KeldyshModel, KeldyshProbe,
    KeldyshSampler,
};

type C = Complex<f64>;

fn sample(
    model: &KeldyshModel,
    probe: &KeldyshProbe,
    seed: u64,
    bins: usize,
) -> qmc_rs::steady::keldysh::KeldyshResult {
    let config = KeldyshConfig {
        thermalization: 2000,
        measurements: 20_000,
        bins,
        max_order: 64,
    };
    KeldyshSampler::new(model, seed)
        .run(&config, probe)
        .expect("CT-INT")
}

#[test]
fn atomic_limit_and_contour_turn() {
    let contour = KeldyshContour::new(2.0, 2.0).unwrap();
    let i = C::i();
    for (s, jacobian) in [
        (2.0, C::new(1.0, 0.0)),
        (2.001, C::new(-1.0, 0.0)),
        (4.0, C::new(-1.0, 0.0)),
        (4.001, -i),
    ] {
        assert_eq!(contour.jacobian(s), jacobian);
    }
    let probe = KeldyshProbe::new(0.0, vec![0.0, 1.0, 2.0]).unwrap();
    for u in [0.0, 0.2] {
        let model = KeldyshModel::new(-0.1, u, contour, &[BathLevel::new(1.0, 0.0)]).unwrap();
        let result = sample(&model, &probe, 711, 50);
        let x = 0.2_f64.exp();
        let y = (0.4 - 2.0 * u).exp();
        let z = 1.0 + 2.0 * x + y;
        for (k, &t) in probe.offsets().iter().enumerate() {
            let a = C::from_polar(1.0, 0.1 * t);
            let b = C::from_polar(1.0, (0.1 - u) * t);
            for (est, target) in [
                (result.lesser()[k], i * (x * a + y * b) / z),
                (result.greater()[k], -i * (a + x * b) / z),
            ] {
                let delta = (est.mean() - target).norm();
                println!(
                    "atom U={u} t={t} error={delta:.6} se={:.6}",
                    est.error().norm()
                );
                assert!(delta < 4.0 * est.error().norm() + 1e-11);
                if u == 0.0 {
                    assert!(delta < 1e-11);
                }
            }
        }
    }
}

#[test]
fn ctint_requires_complete_bins_and_pairs_retarded_samples() {
    let model = KeldyshModel::new(
        -0.1,
        0.2,
        KeldyshContour::new(2.0, 2.0).unwrap(),
        &[BathLevel::new(1.0, 0.4)],
    )
    .unwrap();
    let probe = KeldyshProbe::new(0.8, vec![0.0, 1.0]).unwrap();
    let run = |measurements, bins| {
        KeldyshSampler::new(&model, 91).run(
            &KeldyshConfig {
                thermalization: 2000,
                measurements,
                bins,
                max_order: 64,
            },
            &probe,
        )
    };
    let single = run(100, 1);
    println!(
        "one bin {:?}",
        single.as_ref().map(|r| r.lesser()[1].error())
    );
    let result = run(100, 10).unwrap();
    let ret = result.retarded();
    println!(
        "equal-time lesser {:?} retarded {:?}, unequal {:?}",
        result.lesser()[0].error(),
        ret[0].error(),
        ret[1].error()
    );
    assert!(single.is_err());
    assert!(run(100, 0).is_err());
    assert!(run(1, 2).is_err());
    assert!(run(2, 3).is_err());
    assert!(result.lesser()[0].error().norm() > 0.0);
    assert!(ret[0].error().norm() < 1e-13);
    assert!((ret[1].error().re - ret[1].error().im).abs() > 1e-6);
}

#[test]
fn normalization_is_independent_of_bin_boundaries() {
    let model = KeldyshModel::new(
        -0.1,
        0.2,
        KeldyshContour::new(2.0, 2.0).unwrap(),
        &[BathLevel::new(1.0, 0.4)],
    )
    .unwrap();
    let probe = KeldyshProbe::new(0.8, vec![1.0]).unwrap();
    let reference = sample(&model, &probe, 91, 2).lesser()[0].mean();
    for bins in [37, 10_000] {
        let estimate = sample(&model, &probe, 91, bins).lesser()[0];
        assert_eq!(estimate.bins(), bins);
        assert!((estimate.mean() - reference).norm() < 1e-11);
        assert!(estimate.error().norm() > 0.0);
    }
}

#[test]
#[cfg_attr(debug_assertions, ignore = "independent release chains")]
fn finite_u_independent_chains() {
    compare_chains(20_261_118, 16);
}

#[test]
#[ignore = "64 independent holdout chains"]
fn finite_u_holdout() {
    compare_chains(100_000, 64);
}

fn compare_chains(seed: u64, count: u64) {
    let times = [0.0, 0.5, 1.0, 1.5, 2.0];
    let model = KeldyshModel::new(
        -0.3,
        0.2,
        KeldyshContour::new(4.0, 5.0).unwrap(),
        &[BathLevel::new(-1.0, 0.8), BathLevel::new(1.0, 0.8)],
    )
    .unwrap();
    let probe = KeldyshProbe::new(0.8, times.to_vec()).unwrap();
    let chains: Vec<_> = (0..count)
        .map(|j| sample(&model, &probe, seed + j, 50))
        .collect();
    let n = chains.len() as f64;
    let exact = exact_reference(&model, &times).unwrap();
    println!(
        "phase={:.6} order={:.6}",
        chains.iter().map(|r| r.mean_phase()).sum::<f64>() / n,
        chains.iter().map(|r| r.mean_order()).sum::<f64>() / n
    );
    for (k, t) in times.iter().enumerate() {
        for (name, target) in [
            ("lesser", exact.lesser()[k]),
            ("greater", exact.greater()[k]),
        ] {
            let values: Vec<_> = chains
                .iter()
                .map(|r| {
                    if name == "lesser" {
                        r.lesser()[k].mean()
                    } else {
                        r.greater()[k].mean()
                    }
                })
                .collect();
            let mean = values.iter().sum::<C>() / n;
            if name == "lesser" {
                println!(
                    "first dt={t} error={:.7} se={:.7}",
                    (values[0] - target).norm(),
                    chains[0].lesser()[k].error().norm()
                );
            }
            let delta = mean - target;
            let se = |f: fn(C) -> f64| {
                (values.iter().map(|&v| f(v - mean).powi(2)).sum::<f64>() / (n * (n - 1.0))).sqrt()
            };
            let re = se(|v| v.re);
            let im = se(|v| v.im);
            println!(
                "{name} dt={t} mean={mean:.7} delta={delta:.7} se=({re:.7},{im:.7}) norm={:.7}",
                delta.norm()
            );
            assert!(delta.re.abs() < 4.0 * re && delta.im.abs() < 4.0 * im);
            assert!(delta.norm() < 0.005);
            if k == 2 && name == "lesser" {
                // Negative control: reversing the external times flips Re G<.
                assert!((-mean.conj() - target).norm() > 0.5);
            }
        }
    }
}
