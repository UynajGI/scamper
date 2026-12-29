use super::{ed, LocalMatrixTrace, SeedableRng, Xoshiro256PlusPlus, BETA};
use nalgebra::{DMatrix, DVector};
use qmc_rs::impurity::fermionic::{matrix_cthyb::MatrixG4, BathLevel};

fn local(u: f64) -> LocalMatrixTrace {
    let energies = DVector::from_vec(vec![0., -0.55, -0.55, u - 1.1]);
    LocalMatrixTrace::new(BETA, 2, DMatrix::from_diagonal(&energies)).unwrap()
}

fn sampler(u: f64, second: usize, w: i32) -> MatrixG4 {
    let bath = vec![BathLevel {
        energy: 0.23,
        coupling: 0.38,
    }];
    MatrixG4::new(local(u), bath, (0, -1), (second, -1), w).unwrap()
}

mod carlo {
    use super::{sampler, MatrixG4, Xoshiro256PlusPlus};
    use carlo_rs::{FromParams, Params, Run, RunConfig, RunId, TaskId};

    type Chain = Run<MatrixG4, Xoshiro256PlusPlus>;

    fn params() -> Params {
        let mut p = Params::new();
        for (key, value) in [
            ("beta", "2"),
            ("epsilon", "-0.55"),
            ("u", "2"),
            ("bath", "[[0.23,0.38]]"),
            ("a", "0"),
            ("b", "0"),
            ("n", "-1"),
            ("m", "-1"),
            ("transfer", "1"),
        ] {
            p.set(key, value);
        }
        p
    }

    fn config() -> RunConfig {
        RunConfig {
            thermalization_sweeps: 7,
            measurement_sweeps: 1024,
            binsize: 16,
            ..Default::default()
        }
    }

    #[test]
    fn reject_parameters_and_propagate_failures() {
        assert!(MatrixG4::validate_params(&Params::new()).is_err());
        for (key, value) in [
            ("a", "2"),
            ("b", "-1"),
            ("n", "2147483647"),
            ("m", "2147483647"),
            ("transfer", "0.5"),
            ("beta", "0"),
            ("epsilon", "NaN"),
            ("u", "inf"),
            ("bath", "[[1]]"),
            ("bins", "1"),
        ] {
            let mut p = params();
            p.set(key, value);
            assert!(MatrixG4::validate_params(&p).is_err(), "{key}");
            assert!(Chain::new(&p, TaskId(0), RunId(0), &config(), 8310).is_err());
        }
        let mut p = params();
        p.set("bath", "[[0,1e154],[0,1e154],[0,1e154],[0,1e154]]");
        let mut run = Chain::new(&p, TaskId(0), RunId(0), &config(), 8310).unwrap();
        let error = run.try_run(100).unwrap_err().to_string();
        assert!(error.contains("MatrixG4.runtime") && error.contains("bath kernel"));
        let attempts = run.context().attempted_updates();
        assert_eq!(run.sweep_count(), (attempts - 1) / 4);
        assert!(run.mc().measure().is_err());
        assert_eq!(run.try_step().unwrap_err().to_string(), error);
        assert_eq!(run.context().attempted_updates(), attempts);
        #[cfg(feature = "hdf5")]
        assert!(carlo_rs::MonteCarlo::checkpoint_bytes(run.mc()).is_err());
        assert_eq!(run.try_finalize(8310).unwrap_err().to_string(), error);

        let mut run = Chain::new(&params(), TaskId(0), RunId(0), &config(), 8310).unwrap();
        run.context_mut()
            .register_observable_with_shape("MatrixG4", 16, &[3]);
        assert!(run.try_run(8).is_err());
        assert!(run.mc().measure().is_err());
    }

    #[test]
    fn direct_bins_and_rng() {
        let cfg = config();
        let mut run = Chain::new(&params(), TaskId(0), RunId(0), &cfg, 8310).unwrap();
        let mut direct = sampler(2., 0, 1);
        let mut rng = run.context().rng.clone();
        let mut sum = [0.; 4];
        let mut seen = [false; 2];
        while !run.is_complete() {
            direct.sweep(&mut rng).unwrap();
            run.try_step().unwrap();
            assert_eq!(run.context().rng, rng);
            assert_eq!(run.context().attempted_updates(), 4 * run.sweep_count());
            let count = run.sweeps_done() as usize;
            if count == 0 {
                continue;
            }
            let row = direct.measure().unwrap();
            sum[0] += row.numerator[0];
            sum[1] += row.numerator[1];
            sum[2] += row.denominator;
            if count.is_multiple_of(cfg.binsize) {
                let bins = run.context().measurements().observables()["MatrixG4"].bins();
                assert_eq!(bins.len(), count / cfg.binsize);
                assert_eq!(
                    bins.last().unwrap().as_slice().unwrap(),
                    sum.map(|x| x / cfg.binsize as f64)
                );
                sum = [0.; 4];
            } else if row.order > 0 {
                let sector = usize::from(row.denominator == 0.);
                if !seen[sector] {
                    #[cfg(feature = "hdf5")]
                    {
                        run = round_trip(&mut run, &cfg, sector);
                    }
                    seen[sector] = true;
                }
            }
        }
        assert_eq!(seen, [true; 2]);
    }

    #[cfg(feature = "hdf5")]
    fn round_trip(run: &mut Chain, cfg: &RunConfig, sector: usize) -> Chain {
        use carlo_rs::MonteCarlo;
        assert_eq!(MatrixG4::checkpoint_schema(), Some("qmc/matrix-g4/v1"));
        let path =
            std::env::temp_dir().join(format!("matrix-g4-{}-{sector}.h5", std::process::id()));
        run.write_checkpoint(&path).unwrap();
        for (key, value) in [
            ("a", "1"),
            ("b", "1"),
            ("n", "0"),
            ("m", "0"),
            ("transfer", "0"),
            ("beta", "3"),
            ("u", "1"),
            ("epsilon", "0"),
            ("bath", "[]"),
        ] {
            let mut p = params();
            p.set(key, value);
            assert!(Chain::resume(&path, &p, cfg, 8310).is_err(), "{key}");
        }
        let resumed = Chain::resume(&path, &params(), cfg, 9999).unwrap().unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(run.context().rng, resumed.context().rng);
        assert_eq!(run.sweep_count(), resumed.sweep_count());
        let row = run.mc().measure().unwrap();
        assert!(row.order > 0);
        assert_eq!(usize::from(row.denominator == 0.), sector);
        let before = &run.context().measurements().observables()["MatrixG4"];
        let after = &resumed.context().measurements().observables()["MatrixG4"];
        assert_eq!(before.bins(), after.bins());
        assert_eq!(before.total_count(), after.total_count());
        let bytes = run.mc().checkpoint_bytes().unwrap();
        assert_eq!(resumed.mc().checkpoint_bytes().unwrap(), bytes);
        for pointer in ["/0", "/2/0/0", "/2/0/2", "/3", "/4", "/5"] {
            let mut bad: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            *bad.pointer_mut(pointer).unwrap() = match pointer {
                "/2/0/0" => 2.into(),
                "/3" => serde_json::json!([1, 1, 1]),
                "/5" => f64::NAN.to_bits().into(),
                _ => 0.into(),
            };
            assert!(run
                .mc_mut()
                .restore_checkpoint_bytes(&serde_json::to_vec(&bad).unwrap())
                .is_err());
            assert_eq!(run.mc().checkpoint_bytes().unwrap(), bytes);
        }
        resumed
    }
}

#[test]
fn bath_updates_in_both_sectors() {
    let mut mc = sampler(2., 0, 1);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(8310);
    let mut prev = mc.measure().unwrap();
    assert_eq!(
        (prev.order, prev.denominator, prev.numerator),
        (0, 1., [0.; 2])
    );
    let mut changes = [[false; 2]; 2];
    let mut signs = [false; 2];
    for _ in 0..8192 {
        mc.step(&mut rng).unwrap();
        let row = mc.measure().unwrap();
        let worm = row.denominator == 0.;
        if worm {
            signs[usize::from(row.sign > 0.)] = true;
            assert!((row.numerator[0].hypot(row.numerator[1]) - BETA.powi(2)).abs() < 1e-12);
        } else {
            assert_eq!(row.denominator, row.sign);
            assert_eq!(row.numerator, [0.; 2]);
        }
        if prev.order != row.order {
            assert_eq!(prev.denominator == 0., worm);
            changes[usize::from(worm)][usize::from(prev.order < row.order)] = true;
        }
        prev = row;
    }
    assert_eq!(changes, [[true; 2]; 2]);
    assert_eq!(signs, [true; 2]);
    assert!(MatrixG4::new(local(0.), vec![], (0, 0), (2, 0), 0).is_err());
    assert!(MatrixG4::new(local(0.), vec![], (0, i32::MAX), (1, 0), 1).is_err());
    let full = LocalMatrixTrace::new(BETA, 4, super::dimer(2.)).unwrap();
    assert!(MatrixG4::new(full, vec![], (0, 0), (1, 0), 0).is_err());
}

// With no bath there are no lines to cut, but the external string has
// nonzero support. At H_loc = 0 the up/down worm trace has magnitude 1 and Z = 4.
#[test]
fn worm_survives_without_bath_lines() {
    let atom = LocalMatrixTrace::new(BETA, 2, DMatrix::zeros(4, 4)).unwrap();
    let mut mc = MatrixG4::new(atom, vec![], (0, -1), (1, -1), 0).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(8310);
    let mut visits = 0;
    for _ in 0..1024 {
        mc.sweep(&mut rng).unwrap();
        let row = mc.measure().unwrap();
        assert_eq!(row.order, 0);
        if row.denominator == 0. {
            assert!((row.numerator[0].hypot(row.numerator[1]) - BETA.powi(2)).abs() < 1e-12);
            visits += 1;
        }
    }
    assert!(visits > 0 && visits < 1024);
}

#[test]
#[ignore = "release: 32 independent CT-HYB chains per ED point"]
fn bath_g4_vs_dense_ed() {
    const SAMPLES: usize = 4096;
    for (u, second, w) in [(2., 1, 0), (2., 0, 1), (0., 1, 0)] {
        let exact = ed(u, second, w);
        let mut bins = Vec::new();
        for seed in 8310..8342 {
            let mut mc = sampler(u, second, w);
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            for _ in 0..256 {
                mc.sweep(&mut rng).unwrap();
            }
            let mut sum = [0.; 4];
            for _ in 0..SAMPLES {
                mc.sweep(&mut rng).unwrap();
                let row = mc.measure().unwrap();
                sum[0] += row.numerator[0];
                sum[1] += row.numerator[1];
                sum[2] += row.denominator;
            }
            bins.push(sum.map(|x| x / SAMPLES as f64));
        }
        let ratio = carlo_rs::evaluable::paired_ratio(&bins, f64::EPSILON).unwrap();
        assert_eq!(bins.len(), 32);
        assert!(ratio.denominator[0].abs() > 5. * ratio.denominator_error);
        for (i, &target) in exact[..2].iter().enumerate() {
            let mean = ratio.mean[i];
            let se = ratio.covariance[i][i].sqrt();
            eprintln!(
                "U={u} second={second} w={w} G4/beta[{i}] ED {target:.8} MC {mean:.8} +/- {se:.8}"
            );
            assert!((mean - target).abs() < 5. * se + 1e-10);
        }
    }
}
