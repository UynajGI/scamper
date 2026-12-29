use carlo_rs::{Context, Run, RunConfig, RunId, TaskId};
use qmc_rs::fermion::fft::{
    resolved_ratio, CoupledWorldlineSampler, FieldUpdate, FourierKernel, MomentumGrid, RingRun, C64,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

#[test]
fn ratio_diagnostics_preserve_reporting_thresholds() {
    use qmc_rs::fermion::fft::{try_resolved_ratio, RatioError};

    let row = |d, n| [C64::real(d), C64::real(n)];
    let good = row(1., 2.);
    let reject = |rows: &[[C64; 2]], error| {
        assert_eq!(try_resolved_ratio(rows), Err(error));
        assert!(resolved_ratio(rows).is_none());
    };
    reject(&[good], RatioError::TooFewReplicas { count: 1 });
    reject(
        &[good, [C64::new(1., f64::NAN), good[1]]],
        RatioError::NonFiniteDenominator { index: 1 },
    );
    reject(
        &[row(1., f64::INFINITY), good],
        RatioError::NonFiniteNumerator { index: 0 },
    );
    reject(
        &[row(f64::MAX, 1.); 2],
        RatioError::NonFiniteDenominatorStats,
    );
    reject(
        &[row(f64::EPSILON, 0.); 2],
        RatioError::VanishingDenominator,
    );
    reject(&[good, row(0.49, 0.)], RatioError::UnresolvedDenominator);
    reject(&[row(1., f64::MAX); 2], RatioError::NonFiniteRatio);
    reject(
        &[row(1., f64::MAX), row(1., -f64::MAX)],
        RatioError::NonFiniteStandardError,
    );
    for rows in [
        [good, row(0.5, 1.)],
        [row(2. * f64::EPSILON, 4. * f64::EPSILON); 2],
    ] {
        let result = try_resolved_ratio(&rows).unwrap();
        assert_eq!(result, (C64::real(2.), 0.));
        assert_eq!(resolved_ratio(&rows), Some(result));
    }
}

#[test]
fn phase_gate() {
    let row = |x| [C64::real(x), C64::real(2.0 * x)];
    for d in [0.0, 1e-20, f64::NAN, f64::INFINITY] {
        assert!(resolved_ratio(&[row(d); 4]).is_none());
    }
    assert!(resolved_ratio(&[row(1.0), row(-0.999999999)]).is_none());
    assert!(resolved_ratio(&[row(1.0), row(0.49)]).is_none());
    let (ratio, se) = resolved_ratio(&[row(1.0), row(0.5)]).unwrap();
    assert_eq!((ratio.re, se), (2.0, 0.0));
}

fn model(seed: u64, u: f64) -> RingRun {
    let kernel = FourierKernel::new(MomentumGrid::chain(6).unwrap(), 1.0, 0.0, u, 0.25, 8).unwrap();
    let mut s = CoupledWorldlineSampler::new(
        kernel,
        3,
        FieldUpdate::Gibbs,
        &mut Xoshiro256PlusPlus::seed_from_u64(seed),
    )
    .unwrap();
    s.set_block_links(Some(4)).unwrap();
    RingRun::new(s).unwrap()
}

fn run(c: &RunConfig) -> Run<RingRun, Xoshiro256PlusPlus> {
    Run::from_parts(
        Context::new_with_binsize(
            Xoshiro256PlusPlus::seed_from_u64(c.base_seed),
            c.thermalization_sweeps,
            c.binsize,
        ),
        model(901, 1.0),
        TaskId::new(0),
        RunId::new(0),
        c.clone(),
    )
}

fn config() -> RunConfig {
    RunConfig {
        thermalization_sweeps: 9,
        measurement_sweeps: 64,
        binsize: 4,
        base_seed: 913,
        ..Default::default()
    }
}

const KEYS: [&str; 3] = ["fft_phase", "fft_signed_step", "fft_signed_szz"];

#[test]
fn raw_output_matches_sweeps() {
    let c = config();
    let mut r = run(&c);
    r.run(9);
    let mut sums = [C64::default(); 3];
    for _ in 0..64 {
        r.step();
        let s = r.mc().sampler();
        let d = s.configuration_weight().signed_phase();
        let [a, b] = [0, 1].map(|i| s.momentum_histogram(i));
        sums[0] += d;
        sums[1] += d.scale(a[0] + b[0] - a[3] - b[3]);
        sums[2] += d.scale(s.spin_structure_factor_z(3).unwrap());
    }
    let results = r.finalize(c.base_seed);
    for (key, sum) in KEYS.into_iter().zip(sums) {
        let value = results.get_complex(key).unwrap();
        let mean = C64::new(value.re.mean, value.im.mean);
        println!("{key} {mean:?}");
        assert!((mean - sum.scale(1.0 / 64.0)).abs() < 1e-13);
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn strict_resume_preserves_sweep_anchor_and_rejects_measure_changes() {
    use carlo_rs::MonteCarlo;
    let adapter = |strict| {
        let kernel =
            FourierKernel::new(MomentumGrid::chain(4).unwrap(), 1., 0., 1., 0.25, 8).unwrap();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(901);
        let mut s = CoupledWorldlineSampler::new(kernel, 2, FieldUpdate::Gibbs, &mut rng).unwrap();
        s.sweep(&mut rng);
        s.set_configuration(&[1; 32], &vec![vec![0; 8]; 4], &[0, 1, 0, 1])
            .unwrap();
        if strict {
            s.enable_strict_modulus().unwrap();
        }
        RingRun::new(s).unwrap()
    };
    let mut standard = adapter(false);
    let mut strict = adapter(true);
    let original = standard.checkpoint_bytes().unwrap();
    let start = strict.checkpoint_bytes().unwrap();
    let mut restored = adapter(true);
    restored.restore_checkpoint_bytes(&start).unwrap();
    assert!(standard.restore_checkpoint_bytes(&start).is_err());
    assert!(strict.restore_checkpoint_bytes(&original).is_err());
    assert_eq!(standard.checkpoint_bytes().unwrap(), original);
    assert_eq!(strict.checkpoint_bytes().unwrap(), start);
    let mut a = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(913), 0, 2);
    let mut b = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(913), 0, 2);
    for _ in 0..17 {
        strict.sweep(&mut a);
        restored.sweep(&mut b);
        assert_eq!(
            strict.checkpoint_bytes().unwrap(),
            restored.checkpoint_bytes().unwrap()
        );
    }
    assert_eq!(strict.sampler().phase_samples(), 17);
    assert!(standard
        .restore_checkpoint_bytes(&strict.checkpoint_bytes().unwrap())
        .is_err());
}

#[cfg(feature = "hdf5")]
#[test]
fn resume_mid_bin() {
    let c = config();
    let path = std::env::temp_dir().join(format!(
        "fft-{}-{}.h5",
        std::process::id(),
        rand::random::<u64>()
    ));
    let mut full = run(&c);
    full.run(24);
    let mut first = run(&c);
    first.run(24);
    first.write_checkpoint(&path).unwrap();
    drop(first);
    let wrong = Run::resume_from_parts(&path, model(902, 2.0), &c);
    let resumed = Run::resume_from_parts(&path, model(902, 1.0), &c);
    println!("bytes={}", std::fs::metadata(&path).unwrap().len());
    std::fs::remove_file(path).unwrap();
    assert!(wrong.is_err());
    let mut split = resumed.unwrap().unwrap();
    for i in 24..=73 {
        if i > 24 {
            full.step();
            split.step();
        }
        assert_eq!(split.sweep_count(), i);
        let (a, b) = (full.mc().sampler(), split.mc().sampler());
        assert_eq!(a.phase_samples(), b.phase_samples());
        assert_eq!(a.average_phase(), b.average_phase());
        assert_eq!(a.fields(), b.fields());
        for spin in 0..2 {
            assert_eq!(a.momenta(spin), b.momenta(spin));
            assert_eq!(a.image(spin), b.image(spin));
        }
    }
    let (a, b) = (full.finalize(c.base_seed), split.finalize(c.base_seed));
    for key in KEYS {
        let x = a.get_complex(key).unwrap();
        let y = b.get_complex(key).unwrap();
        assert_eq!(format!("{x:?}"), format!("{y:?}"));
    }
}
