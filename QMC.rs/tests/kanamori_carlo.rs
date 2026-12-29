//! Carlo lifecycle and persistence checks for the matrix impurity sampler.
use carlo_rs::{FromParams, Params, Run, RunConfig, RunId, TaskId};
use qmc_rs::impurity::fermionic::MatrixCthyb;
use rand_xoshiro::Xoshiro256PlusPlus;

type Chain = Run<MatrixCthyb, Xoshiro256PlusPlus>;

fn params() -> Params {
    let mut p = Params::new();
    p.set("beta", 2.);
    p.set("u", 3.);
    p.set("j", 0.92);
    p.set("epsilon", "[-0.65,-0.65]");
    p.set("bath", "[[[0.38,0.52]],[[0.38,0.52]]]");
    p.set("bins", 4);
    p
}

fn config() -> RunConfig {
    RunConfig {
        thermalization_sweeps: 7,
        measurement_sweeps: 320,
        binsize: 16,
        ..Default::default()
    }
}

#[test]
fn parameters_and_output() {
    for (key, value) in [
        ("beta", "NaN"),
        ("beta", "-1"),
        ("epsilon", "[]"),
        ("j", "2"),
        ("u", "inf"),
        ("bins", "0"),
        ("bath", "[[]]"),
        ("bath", "[[[1]],[]]"),
        ("unknown", "0"),
    ] {
        let mut p = params();
        p.set(key, value);
        assert!(MatrixCthyb::validate_params(&p).is_err(), "{key}={value}");
        assert!(Chain::new(&p, TaskId(0), RunId(0), &config(), 8).is_err());
    }
    assert!(MatrixCthyb::validate_params(&Params::new()).is_err());
    let mut a = Chain::new(&params(), TaskId(0), RunId(0), &config(), 8).unwrap();
    a.run(327);
    assert!(a.is_complete());
    let results = a.finalize(8);
    let parsed = carlo_rs::Results::from_json(&results.to_json().unwrap()).unwrap();
    for name in ["MatrixOrder", "MatrixSign", "MatrixDenominator"] {
        let x = parsed.get(name).unwrap();
        assert_eq!(x.n_bins, 20);
        assert!(x.mean > 0. && x.stderr.is_finite());
    }
    for (name, len) in [("MatrixOccupations", 6), ("MatrixGreen", 16)] {
        let a = &parsed.get_array(name).unwrap().elements;
        assert_eq!(a.len(), len);
        assert!(a.iter().any(|x| x.mean != 0.));
        for (x, y) in a.iter().zip(&results.get_array(name).unwrap().elements) {
            assert_eq!(x.n_bins, 20);
            assert!((x.mean - y.mean).abs() < 1e-14 && (x.stderr - y.stderr).abs() < 1e-14);
        }
    }
}

#[test]
fn bath_overflow_aborts_run_and_scheduler() {
    use carlo_rs::{RayonBackend, Scheduler};

    let mut p = params();
    let levels = "[[0,1e154],[0,1e154],[0,1e154],[0,1e154]]";
    p.set("bath", format!("[{levels},{levels}]"));
    MatrixCthyb::validate_params(&p).unwrap();
    for warmup in [0, 100] {
        let cfg = RunConfig {
            thermalization_sweeps: warmup,
            binsize: 1,
            ..config()
        };
        let mut run = Chain::new(&p, TaskId(0), RunId(0), &cfg, 8).unwrap();
        let error = run.try_run(100).unwrap_err().to_string();
        assert!(error.contains("MatrixCthyb.runtime") && error.contains("bath kernel"));
        let attempts = run.context().attempted_updates();
        assert!((1..400).contains(&attempts));
        assert_eq!(run.sweep_count(), (attempts - 1) / 4);
        assert_eq!(run.sweeps_done(), run.sweep_count().saturating_sub(warmup));
        assert!(!run.is_complete());
        assert_eq!(run.try_step().unwrap_err().to_string(), error);
        assert_eq!(run.context().attempted_updates(), attempts);
        assert_eq!(run.try_finalize(8).unwrap_err().to_string(), error);

        let scheduler = Scheduler::new(RayonBackend::new(2), cfg);
        for err in [
            scheduler.try_run_one::<MatrixCthyb>(&p).unwrap_err(),
            scheduler
                .try_run_parallel::<MatrixCthyb>(4, &p)
                .unwrap_err(),
        ] {
            let text = err.to_string();
            assert!(text.contains("MatrixCthyb.runtime") && text.contains("bath kernel"));
        }
    }
}

#[cfg(feature = "hdf5")]
mod checkpoint {
    use super::*;
    use carlo_rs::MonteCarlo;
    use rand::Rng;

    #[test]
    fn nonfinite_proposal_stops_chain_and_blocks_checkpoint() {
        let mut p = params();
        // Each V² is finite, but the sum of four V²/2 terms overflows.
        let levels = "[[0,1e154],[0,1e154],[0,1e154],[0,1e154]]";
        p.set("bath", format!("[{levels},{levels}]"));
        let mut a = Chain::new(&p, TaskId(0), RunId(0), &config(), 8).unwrap();
        let good = a.mc().checkpoint_bytes().unwrap();
        a.run(100);
        assert!(a.mc().runtime_error().unwrap().contains("bath kernel"));
        assert!(a.mc().measure().is_err());
        assert!(a.mc().checkpoint_bytes().is_err());
        let attempted = a.context().attempted_updates();
        assert!((1..400).contains(&attempted));
        a.run(100);
        assert_eq!(a.context().attempted_updates(), attempted);
        assert!(!a
            .context()
            .finalize_measurements()
            .contains_key("MatrixSign"));
        let path = std::env::temp_dir().join(format!("kanamori-failed-{}.h5", std::process::id()));
        assert!(a.write_checkpoint(&path).is_err());
        if path.exists() {
            assert!(Chain::resume_from_parts(&path, a.mc().clone(), &config()).is_err());
            std::fs::remove_file(path).unwrap();
        }
        assert!(a.mc_mut().restore_checkpoint_bytes(b"bad").is_err());
        assert!(a.mc().runtime_error().is_some());
        a.mc_mut().restore_checkpoint_bytes(&good).unwrap();
        assert!(a.mc().runtime_error().is_none());
        assert_eq!(a.mc().checkpoint_bytes().unwrap(), good);
    }

    #[test]
    fn rejected_payload_is_atomic() {
        let mut a = Chain::new(&params(), TaskId(0), RunId(0), &config(), 8).unwrap();
        while a.mc().measure().unwrap().order == 0 {
            a.step();
            assert!(!a.is_complete());
        }
        let bytes = a.mc().checkpoint_bytes().unwrap();
        assert_eq!(
            MatrixCthyb::checkpoint_schema(),
            Some("qmc/matrix-cthyb/v1")
        );
        for pointer in ["/0", "/1/0", "/2/0/0", "/2/0/2", "/3", "/4", "/5"] {
            let mut bad: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            *bad.pointer_mut(pointer).unwrap() = match pointer {
                "/0" => 2.into(),
                "/2/0/0" => 99.into(),
                "/3" => serde_json::json!([0, f64::NAN.to_bits()]),
                _ => 0.into(),
            };
            assert!(
                a.mc_mut()
                    .restore_checkpoint_bytes(&serde_json::to_vec(&bad).unwrap())
                    .is_err(),
                "{pointer}"
            );
            assert_eq!(a.mc().checkpoint_bytes().unwrap(), bytes);
        }
        assert!(a
            .mc_mut()
            .restore_checkpoint_bytes(&bytes[..bytes.len() - 1])
            .is_err());
        assert_eq!(a.mc().checkpoint_bytes().unwrap(), bytes);
    }

    // Exercise Carlo's HDF5 schema check independently of the payload version.
    struct Incompatible;
    impl MonteCarlo for Incompatible {
        type Rng = Xoshiro256PlusPlus;
        fn checkpoint_schema() -> Option<&'static str> {
            Some("qmc/matrix-cthyb/v2")
        }
        fn sweep(&mut self, _: &mut carlo_rs::Context<Self::Rng>) {
            unreachable!()
        }
        fn restore_checkpoint_bytes(&mut self, _: &[u8]) -> Result<(), carlo_rs::CarloError> {
            panic!("incompatible state reached the model reader")
        }
    }

    #[test]
    fn resume_inside_partial_bins_and_both_sectors() {
        let path = std::env::temp_dir().join(format!("kanamori-{}.h5", std::process::id()));
        let cfg = config();
        let mut seen = [false; 2];
        for split in [
            3, 7, 13, 24, 42, 58, 72, 95, 118, 139, 164, 197, 217, 241, 276, 306,
        ] {
            let mut a = Chain::new(&params(), TaskId(2), RunId(3), &cfg, 7191).unwrap();
            a.run(split);
            let m = a.mc().measure().unwrap();
            if split > 7 {
                let sector = usize::from(m.denominator == 0.);
                if m.order == 0 || seen[sector] || (split - 7) % 16 == 0 {
                    continue;
                }
                seen[sector] = true;
            }
            a.write_checkpoint(&path).unwrap();
            assert!(matches!(
                carlo_rs::Run::resume_from_parts(&path, Incompatible, &cfg),
                Err(carlo_rs::CarloError::CheckpointCorrupted { detail }) if detail.contains("qmc/matrix-cthyb/v2")
            ));
            assert!(
                Chain::resume_from_parts(&path, a.mc().clone().with_spin_swaps(), &cfg).is_err()
            );
            let mut b = Chain::resume(&path, &params(), &cfg, 9999)
                .unwrap()
                .unwrap();
            eprintln!(
                "split={split} order={} Z={} bytes={}",
                m.order,
                m.denominator,
                std::fs::metadata(&path).unwrap().len()
            );
            for (key, value) in [("bins", "8"), ("j", "0.1"), ("bath", "[[],[]]")] {
                let mut p = params();
                p.set(key, value);
                assert!(Chain::resume(&path, &p, &cfg, 7191).is_err());
            }
            assert!(Chain::resume(
                &path,
                &params(),
                &RunConfig {
                    binsize: 8,
                    ..cfg.clone()
                },
                7191
            )
            .is_err());
            loop {
                assert_eq!(
                    a.mc().checkpoint_bytes().unwrap(),
                    b.mc().checkpoint_bytes().unwrap()
                );
                assert_eq!(
                    a.context().attempted_updates(),
                    b.context().attempted_updates()
                );
                assert_eq!(
                    a.context().rng.clone().next_u64(),
                    b.context().rng.clone().next_u64()
                );
                assert_eq!(a.context().phase(), b.context().phase());
                if a.is_complete() {
                    break;
                }
                assert_eq!(a.step(), b.step());
            }
            assert!(b.is_complete());
            let (a, b) = (a.finalize(7191), b.finalize(7191));
            let stats = |e: &carlo_rs::Estimate| (e.mean, e.stderr, e.n_bins);
            for name in ["MatrixSign", "MatrixDenominator", "MatrixOrder"] {
                assert_eq!(stats(a.get(name).unwrap()), stats(b.get(name).unwrap()));
            }
            for name in ["MatrixOccupations", "MatrixGreen"] {
                let array = |r: &carlo_rs::Results| {
                    r.get_array(name)
                        .unwrap()
                        .elements
                        .iter()
                        .map(stats)
                        .collect::<Vec<_>>()
                };
                assert_eq!(array(&a), array(&b));
            }
            std::fs::remove_file(&path).unwrap();
            if seen == [true, true] {
                break;
            }
        }
        assert_eq!(seen, [true, true]);
    }
}
