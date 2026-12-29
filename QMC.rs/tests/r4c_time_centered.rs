//! Centered CT-INT. All interacting references are evaluated after sampling.
use nalgebra::Complex;
use qmc_rs::steady::keldysh::{
    exact_reference, BathLevel, KeldyshConfig, KeldyshContour, KeldyshModel, KeldyshProbe,
    KeldyshSampler,
};

type C = Complex<f64>;

fn budget() -> KeldyshConfig {
    KeldyshConfig {
        thermalization: 2000,
        measurements: 20_000,
        bins: 50,
        max_order: 64,
    }
}

fn model(u: f64, time: f64) -> KeldyshModel {
    KeldyshModel::new(
        -0.3,
        u,
        KeldyshContour::new(time, 5.).unwrap(),
        &[BathLevel::new(-1., 0.8), BathLevel::new(1., 0.8)],
    )
    .unwrap()
}

#[test]
fn symmetric_atom_samples_even_orders_and_their_partition_weight() {
    // At epsilon = -U/2 each free spin is a fair Bernoulli variable.
    // E[(n-1/2)^k]^2 = 4^-k for even k, zero otherwise. Thus Z_abs
    // is cosh(U L/4), while the paired partition sum is cosh(U beta/4).
    let contour = KeldyshContour::new(2., 2.).unwrap();
    let atom = KeldyshModel::new(-0.4, 0.8, contour, &[BathLevel::new(1., 0.)]).unwrap();
    let probe = KeldyshProbe::new(0., vec![0., 2.]).unwrap();
    let config = KeldyshConfig {
        measurements: 80_000,
        ..budget()
    };
    let result = KeldyshSampler::new_centered(&atom, 711)
        .unwrap()
        .run(&config, &probe)
        .unwrap();
    let lambda = 1.2_f64;
    assert!((result.mean_order() - lambda * lambda.tanh()).abs() < 0.035);
    let partition = 0.4_f64.cosh() / lambda.cosh();
    for phase in [result.raw_phase(), result.paired_phase()] {
        assert!((phase - partition).norm() < 0.02);
    }
    let retarded = result.retarded();
    assert!((retarded[1].mean() + C::i() * 0.8_f64.cos()).norm() < 0.03);
}

#[test]
fn asymmetric_finite_bath_matches_both_lehmann_channels() {
    let m = model(0.2, 4.);
    let probe = KeldyshProbe::new(0.8, vec![0., 0.5, 2.75]).unwrap();
    let runs: Vec<_> = (0..8)
        .map(|seed| {
            KeldyshSampler::new_centered(&m, 310_000 + seed)
                .unwrap()
                .run(&budget(), &probe)
                .unwrap()
        })
        .collect();
    let reference = exact_reference(&m, probe.offsets()).unwrap();
    for j in 0..probe.offsets().len() {
        let lesser = runs.iter().map(|r| r.lesser()[j].mean()).sum::<C>() / 8.;
        let greater = runs.iter().map(|r| r.greater()[j].mean()).sum::<C>() / 8.;
        assert!((lesser - reference.lesser()[j]).norm() < 0.01);
        assert!((greater - reference.greater()[j]).norm() < 0.01);
    }
}

#[test]
fn resummed_free_bath_is_stationary_and_rejects_unsupported_inputs() {
    let probe = KeldyshProbe::new(0., vec![0., 1., 15.]).unwrap();
    let cfg = KeldyshConfig {
        thermalization: 0,
        measurements: 13,
        bins: 5,
        max_order: 1,
    };
    let m = model(0., 16.);
    let mut sampler = KeldyshSampler::new_centered(&m, 717).unwrap();
    let result = sampler.run_resummed(&cfg, &probe).unwrap();
    let translated = KeldyshProbe::new(1., probe.offsets().to_vec()).unwrap();
    assert_eq!(result, sampler.run_resummed(&cfg, &translated).unwrap());
    assert_eq!(result.peak_order(), 0);
    let ed = exact_reference(&m, probe.offsets()).unwrap();
    for i in 0..probe.offsets().len() {
        assert_eq!(result.lesser()[i].bins(), 5);
        assert!((result.lesser()[i].mean() - ed.lesser()[i]).norm() < 1e-11);
        assert!((result.greater()[i].mean() - ed.greater()[i]).norm() < 1e-11);
        assert!((result.retarded()[i].mean() - ed.greater()[i] + ed.lesser()[i]).norm() < 1e-11);
    }
    assert!(KeldyshSampler::new(&m, 717)
        .run_resummed(&cfg, &probe)
        .is_err());
    let large = KeldyshModel::new(-0.1, 0.2, m.contour(), &[BathLevel::new(1., 0.2); 3]).unwrap();
    assert!(KeldyshSampler::new_centered(&large, 717)
        .unwrap()
        .run_resummed(&cfg, &probe)
        .is_err());
    let outside = KeldyshProbe::new(1.1, probe.offsets().to_vec()).unwrap();
    assert!(sampler.run_resummed(&cfg, &outside).is_err());
    let mut strong = KeldyshSampler::new_centered(&model(1.6, 16.), 717).unwrap();
    assert!(strong.run_resummed(&cfg, &probe).is_err());
}

#[test]
fn resummed_atom_matches_closed_form_at_particle_hole_symmetry() {
    let m = KeldyshModel::new(
        -0.4,
        0.8,
        KeldyshContour::new(16., 5.).unwrap(),
        &[BathLevel::new(0., 0.)],
    )
    .unwrap();
    let probe = KeldyshProbe::new(0., vec![0., 2., 15.]).unwrap();
    let cfg = KeldyshConfig {
        thermalization: 0,
        measurements: 4000,
        bins: 21,
        max_order: 32,
    };
    let mut sampler = KeldyshSampler::new_centered(&m, 719).unwrap();
    let r = sampler.run_resummed(&cfg, &probe).unwrap();
    let contour = KeldyshSampler::new_centered(&m, 719)
        .unwrap()
        .run(&budget(), &probe)
        .unwrap();
    assert!((contour.lesser()[1].mean().re + 0.5 * 0.8f64.sin() * 1.0f64.tanh()).abs() < 0.03);
    assert!((r.mean_order() - 1.).abs() < 0.06);
    assert!((r.occupation().mean().re - 0.5).abs() < 1e-12);
    for (i, &t) in probe.offsets().iter().enumerate() {
        let a = (0.4 * t).cos();
        let b = (0.4 * t).sin() * 1.0f64.tanh();
        assert!((r.retarded()[i].mean() + C::i() * a).norm() < 1e-11);
        assert!((r.lesser()[i].mean() - C::new(-b, a) * 0.5).norm() < 0.03);
    }
}

#[test]
fn original_contour_probe_trajectory() {
    // Archived contour-probe.log, first weak-coupling T=16 chain.
    let probe = KeldyshProbe::new(0.8, vec![0., 1., 15.]).unwrap();
    let r = KeldyshSampler::new(&model(0.2, 16.), 100000)
        .run(&budget(), &probe)
        .unwrap();
    assert_eq!(r.mean_order(), 4.7121);
    assert_eq!(r.peak_order(), 16);
    let raw = C::new(0.016251104279112593, -0.001203482202809592);
    assert!((r.raw_phase() - raw).norm() < 1e-12);
    assert!((r.paired_phase() - 0.0129).norm() < 1e-12);
    let archived = C::new(0.044675353954773823, -0.012546929120623527);
    assert!((r.lesser()[2].mean() - archived).norm() < 1e-12);
}

fn stats(values: impl Iterator<Item = C>) -> (C, f64) {
    let values: Vec<_> = values.collect();
    let n = values.len() as f64;
    let mean = values.iter().copied().sum::<C>() / n;
    let scatter = values.iter().map(|&x| (x - mean).norm_sqr()).sum::<f64>();
    (mean, (scatter / (n * (n - 1.))).sqrt())
}

fn long_probe(u: f64, resummed: bool, start: u64) {
    let m = model(u, 16.);
    let probe = KeldyshProbe::new(0.8, vec![0., 1., 15.]).unwrap();
    let mut runs = Vec::new();
    for seed in start..start + 16 {
        let mut sampler = KeldyshSampler::new_centered(&m, seed).unwrap();
        let result = if resummed {
            sampler.run_resummed(&budget(), &probe)
        } else {
            sampler.run(&budget(), &probe)
        };
        match result {
            Ok(r) => runs.push(r),
            Err(e) => eprintln!("U={u} seed={seed} failed {e}"),
        }
    }
    assert_eq!(runs.len(), 16, "refuse partial ensemble for U={u}");
    let (raw, dr) = stats(runs.iter().map(|r| r.raw_phase()));
    let (paired, dp) = stats(runs.iter().map(|r| r.paired_phase()));
    let peak = runs.iter().map(|r| r.peak_order()).max().unwrap();
    println!("U={u} peak={peak} raw={raw} SE={dr} paired={paired} SE={dp}");
    assert!(peak < budget().max_order);
    assert!(raw.norm() > 3. * dr && paired.norm() > 3. * dp);
    let (g, se) = stats(runs.iter().map(|r| r.lesser()[2].mean()));
    let reference = exact_reference(&m, probe.offsets()).unwrap();
    let error = (g - reference.lesser()[2]).norm();
    println!("U={u} G_less(15)={g} error={error} SE={se}");
    assert!(error <= 0.01 && error < 3. * se);
    if resummed {
        for (i, &time) in probe.offsets().iter().enumerate() {
            for (channel, expected) in [reference.lesser(), reference.greater()].iter().enumerate()
            {
                let (value, scatter) = stats(runs.iter().map(|r| {
                    let values = if channel == 0 {
                        r.lesser()
                    } else {
                        r.greater()
                    };
                    values[i].mean()
                }));
                let delta = (value - expected[i]).norm();
                println!("t={time} channel={channel} delta={delta} SE={scatter}");
                assert!(delta <= 0.01 && delta < 3. * scatter);
            }
        }
    }
}

#[test]
#[ignore = "release: same contour and partition samples, independent holdout"]
fn centered_contour_holdout() {
    for u in [0.2, 0.8] {
        long_probe(u, false, 1_240_001);
    }
}

#[test]
#[ignore = "release: archived strong-coupling vertex estimator and unchanged random stream"]
fn original_centered_contour_control() {
    let m = model(0.8, 16.);
    let probe = KeldyshProbe::new(0.8, vec![0., 1., 15.]).unwrap();
    let mut previous = Vec::new();
    for seed in 100000..100016 {
        let mut chain = KeldyshSampler::new_centered(&m, seed).unwrap();
        let mut legacy = chain.clone();
        let old = legacy.run_vertex_estimator(&budget(), &probe).unwrap();
        let current = chain.run(&budget(), &probe).unwrap();
        assert_eq!(old.raw_phase(), current.raw_phase());
        assert_eq!(old.paired_phase(), current.paired_phase());
        assert_eq!(old.mean_order(), current.mean_order());
        assert_eq!(old.acceptance(), current.acceptance());
        for _ in 0..128 {
            chain.sweep(64);
            legacy.sweep(64);
            assert_eq!(chain.order(), legacy.order());
        }
        previous.push(old.lesser()[2].mean());
    }
    let reference = exact_reference(&m, probe.offsets()).unwrap();
    let error = (stats(previous.into_iter()).0 - reference.lesser()[2]).norm();
    println!("legacy G_less(15) error={error}");
    assert!((error - 0.10186605129119736).abs() < 1e-10);
}

#[test]
#[ignore = "16-chain release accuracy audit"]
fn centered_long_weak() {
    long_probe(0.2, false, 100000);
}

#[test]
#[ignore = "16-chain strong-coupling stress test, convergence unknown"]
fn centered_long_strong() {
    long_probe(0.8, false, 100000);
}

#[test]
#[ignore = "release: same budget and independent holdout for both interactions"]
fn resummed_long_time() {
    for start in [100000, 1240001] {
        for u in [0.2, 0.8] {
            println!("start={start}");
            long_probe(u, true, start);
        }
    }
}
