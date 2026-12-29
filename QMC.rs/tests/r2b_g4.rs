use carlo_rs::{Context, Run, RunConfig, RunId, TaskId};
use nalgebra::{Complex, DMatrix};
use qmc_rs::impurity::{fermionic::LocalMatrixTrace, two_particle::carlo::G4Sampler};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::f64::consts::PI;

#[path = "r2b_g4/matrix_worm.rs"]
mod matrix_worm;

type C = Complex<f64>;
type Chain = Run<G4Sampler, Xoshiro256PlusPlus>;
const BETA: f64 = 2.;

// Spinful Anderson dimer in bit order impurity up/down, bath up/down.
fn dimer(u: f64) -> DMatrix<f64> {
    let mut h = DMatrix::zeros(16, 16);
    for s in 0usize..16 {
        h[(s, s)] = -0.55 * (s & 3).count_ones() as f64
            + 0.23 * (s >> 2).count_ones() as f64
            + if s & 3 == 3 { u } else { 0. };
        for f in 0..2 {
            if ((s >> f) ^ (s >> (f + 2))) & 1 != 0 {
                h[(s, s ^ (5 << f))] = if s & (2 << f) == 0 { 0.38 } else { -0.38 };
            }
        }
    }
    h
}

// Integral of exp(sum z_i x_i) over the unit 3-simplex in gap coordinates.
// Complete homogeneous polynomials avoid small denominators at degeneracy.
fn simplex(z: [C; 4]) -> C {
    let mut h = [C::default(); 80];
    h[0] = C::new(1., 0.);
    for a in z {
        for k in 1..h.len() {
            let previous = h[k - 1];
            h[k] += a * previous;
        }
    }
    let mut fact = 2.;
    h.iter()
        .enumerate()
        .map(|(k, &x)| {
            fact *= (k + 3) as f64;
            x / fact
        })
        .sum()
}

// Full dense ED, independent of the solver's block traces and particle_hole.
fn ed(u: f64, second: usize, w: i32) -> [f64; 6] {
    let eig = dimer(u).symmetric_eigen();
    let e = eig.eigenvalues;
    let p = e.map(|x| (-BETA * x).exp());
    let z = p.sum();
    let annihilate = |f: usize| {
        let bit = 1 << f;
        let a = DMatrix::from_fn(16, 16, |i, j| {
            if j & bit == 0 || i != j ^ bit {
                0.
            } else if (j & (bit - 1)).count_ones().is_multiple_of(2) {
                1.
            } else {
                -1.
            }
        });
        eig.eigenvectors.transpose() * a * &eig.eigenvectors
    };
    let a = annihilate(0);
    let b = annihilate(second);
    let green = |op: &DMatrix<f64>, k: i32| {
        let mut g = C::default();
        for i in 0..16 {
            for j in 0..16 {
                g += C::new((p[i] + p[j]) * op[(i, j)].powi(2) / z, 0.)
                    / C::new(e[i] - e[j], (2 * k + 1) as f64 * PI / BETA);
            }
        }
        g
    };
    let ops = [a.clone(), a.transpose(), b.clone(), b.transpose()];
    let phase = [-PI, -(2 * w - 1) as f64 * PI, (2 * w - 1) as f64 * PI];
    let mut raw = C::default();
    // Latest operator first. The fourth operator at zero stays rightmost.
    for (r, s, t, sign) in [
        (0, 1, 2, 1.),
        (1, 2, 0, 1.),
        (2, 0, 1, 1.),
        (2, 1, 0, -1.),
        (1, 0, 2, -1.),
        (0, 2, 1, -1.),
    ] {
        for i in 0..16 {
            for j in 0..16 {
                for k in 0..16 {
                    for l in 0..16 {
                        let m = ops[r][(i, j)] * ops[s][(j, k)] * ops[t][(k, l)] * ops[3][(l, i)];
                        if m.abs() < 1e-14 {
                            continue;
                        }
                        raw += simplex([
                            C::new(-BETA * e[i], 0.),
                            C::new(-BETA * e[j], phase[r]),
                            C::new(-BETA * e[k], phase[r] + phase[s]),
                            C::new(-BETA * e[l], -PI),
                        ]) * (sign * m * BETA * BETA / z);
                    }
                }
            }
        }
    }
    let (g, h, x, y) = (
        green(&a, -1),
        green(&a, w - 1),
        green(&b, -1),
        green(&b, w - 1),
    );
    let mut connected = raw;
    if w == 0 {
        connected -= g * x;
    }
    if second == 0 {
        connected += g * h;
    }
    let vertex = -BETA * connected / (g * h * x * y);
    [
        raw.re,
        raw.im,
        connected.re,
        connected.im,
        vertex.re,
        vertex.im,
    ]
}

fn model(u: f64, second: usize, w: i32) -> G4Sampler {
    G4Sampler::new(
        LocalMatrixTrace::new(BETA, 4, dimer(u)).unwrap(),
        (0, -1),
        (second, -1),
        w,
    )
    .unwrap()
}
fn run(mc: G4Sampler, seed: u64, cfg: &RunConfig) -> Chain {
    Chain::from_parts(
        Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(seed), 0, cfg.binsize),
        mc,
        TaskId(0),
        RunId(seed),
        cfg.clone(),
    )
}

// Independent deletion scatter directly from the measured complex means.
fn check_covariance(runs: &[Chain], second: usize, w: i32, cov: &[[f64; 6]; 6]) {
    let rows: Vec<[C; 5]> = runs
        .iter()
        .map(|run| {
            let arrays = run.context().finalize_measurements_split().1;
            let values = &arrays["MatsubaraG4"].elements;
            std::array::from_fn(|i| C::new(values[2 * i].mean, values[2 * i + 1].mean))
        })
        .collect();
    let n = rows.len() as f64;
    let deleted: Vec<_> = (0..rows.len())
        .map(|skip| {
            let [raw, a, b, c, d] = std::array::from_fn(|i| {
                rows.iter()
                    .enumerate()
                    .filter(|(j, _)| *j != skip)
                    .map(|(_, r)| r[i])
                    .sum::<C>()
                    / (n - 1.)
            });
            let mut conn = raw;
            if w == 0 {
                conn -= a * d;
            }
            if second == 0 {
                conn += a * b;
            }
            let v = -BETA * conn / (a * b * c * d);
            [raw.re, raw.im, conn.re, conn.im, v.re, v.im]
        })
        .collect();
    let mean = |i: usize| deleted.iter().map(|r| r[i]).sum::<f64>() / n;
    for (i, row) in cov.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            let (x, y) = (mean(i), mean(j));
            let expected =
                (n - 1.) / n * deleted.iter().map(|r| (r[i] - x) * (r[j] - y)).sum::<f64>();
            assert!((value - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn reject_partial_g4_bins() {
    let cfg = RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: 12,
        binsize: 5,
        ..Default::default()
    };
    let runs = [1, 2, 3].map(|seed| {
        let mut r = run(model(2., 1, 0), seed, &cfg);
        r.run(12);
        let raw = r.context().finalize_measurements_split().1;
        let values = &raw["MatsubaraG4"].elements;
        assert_eq!(values[0].n_bins, 3);
        assert!((values[10].mean - 1. / 12.).abs() < 1e-15);
        r
    });
    assert!(
        matches!(G4Sampler::analyze(&runs), Err(carlo_rs::CarloError::InvalidConfig { reason, .. }) if reason == "partial or mismatched bins")
    );
}

#[test]
fn use_registered_g4_width_even_when_the_bin_count_is_unchanged() {
    let cfg = RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: 12,
        binsize: 4,
        ..Default::default()
    };
    let mut runs = std::array::from_fn::<_, 16, _>(|i| {
        let seed = i as u64 + 1;
        let mut r = run(model(2., 1, 0), seed, &cfg);
        r.context_mut()
            .register_observable_with_shape("MatsubaraG4", 5, &[11]);
        r.run(12);
        r
    });
    assert!(
        matches!(G4Sampler::analyze(&runs), Err(carlo_rs::CarloError::InvalidConfig { reason, .. }) if reason == "partial or mismatched bins")
    );
    for (seed, r) in (1..).zip(&mut runs) {
        *r = run(model(2., 1, 0), seed, &cfg);
        r.run(12);
    }
    assert!(G4Sampler::analyze(&runs).is_ok());
}

#[test]
fn reject_incompatible_measurements() {
    let atom = LocalMatrixTrace::new(BETA, 4, dimer(2.)).unwrap();
    assert!(G4Sampler::new(atom.clone(), (4, 0), (0, 0), 0).is_err());
    assert!(G4Sampler::new(atom, (0, i32::MAX), (1, 0), 1).is_err());
    let cfg = RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: 16,
        binsize: 4,
        ..Default::default()
    };
    let complete = |seed, transfer, binsize| {
        let mut r = run(
            model(2., 1, transfer),
            seed,
            &RunConfig {
                binsize,
                ..cfg.clone()
            },
        );
        r.run(16);
        r
    };
    let mut runs = [complete(1, 0, 4), complete(2, 0, 4), complete(3, 1, 4)];
    assert!(G4Sampler::analyze(&runs).is_err());
    runs[2] = complete(3, 0, 8);
    assert!(G4Sampler::analyze(&runs).is_err());
    runs[2] = complete(3, 0, 4);
    assert!(G4Sampler::analyze(&runs).is_ok());
}

#[cfg(feature = "hdf5")]
mod checkpoints {
    use super::*;
    use carlo_rs::{CarloError, MonteCarlo};

    // Write the original accumulator, including its partial sums, through Carlo.
    // Only the physical integrand is shared with the current sampler.
    struct Historical<const VERSION: u8, const WIDTH: usize>(G4Sampler);

    impl<const VERSION: u8, const WIDTH: usize> MonteCarlo for Historical<VERSION, WIDTH> {
        type Rng = Xoshiro256PlusPlus;

        fn sweep(&mut self, _: &mut Context<Self::Rng>) {}

        fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
            let mut single = Context::new_with_binsize(ctx.rng.clone(), 0, 1);
            single.advance_sweep();
            self.0.measure(&mut single);
            let mut row = [0.; 11];
            let bin = &single.measurements().observables()["MatsubaraG4"].bins()[0];
            row[..10].copy_from_slice(&bin.as_slice().unwrap()[..10]);
            row[10] = f64::from(ctx.sweep_count() == 1);
            ctx.rng = single.rng;
            ctx.try_measure_array("MatsubaraG4", &row[..WIDTH]).unwrap();
        }

        fn checkpoint_schema() -> Option<&'static str> {
            Some(match VERSION {
                1 => "qmc/matsubara-g4/v1",
                2 => "qmc/matsubara-g4/v2",
                _ => "qmc/matsubara-g4/unknown",
            })
        }

        fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
            let mut bytes = BETA.to_le_bytes().to_vec();
            for f in [0_u64, 0, 1, 1] {
                bytes.extend(f.to_le_bytes());
                bytes.extend((-1_i32).to_le_bytes());
            }
            for x in dimer(2.).iter() {
                bytes.extend(x.to_le_bytes());
            }
            Ok(bytes)
        }
    }

    fn restore<const VERSION: u8, const WIDTH: usize>(
        cfg: &RunConfig,
        seed: u64,
    ) -> Result<Chain, CarloError> {
        let path = std::env::temp_dir().join(format!(
            "g4-{}-{VERSION}-{WIDTH}-{seed}.h5",
            std::process::id()
        ));
        let mut old = Run::from_parts(
            Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(seed), 0, cfg.binsize),
            Historical::<VERSION, WIDTH>(model(2., 1, 0)),
            TaskId(0),
            RunId(seed),
            cfg.clone(),
        );
        old.try_run(13).unwrap();
        if seed == 0 {
            old.context_mut()
                .try_measure_array("MatsubaraG4", &[0.; WIDTH])
                .unwrap();
        }
        old.write_checkpoint(&path).unwrap();
        let wrong_model = Chain::resume_from_parts(&path, model(2., 1, 1), cfg);
        let result = Chain::resume_from_parts(&path, model(2., 1, 0), cfg);
        assert!(wrong_model.is_err());
        std::fs::remove_file(&path).unwrap();
        let mut resumed = result?.unwrap();
        let samples = &resumed.context().measurements().observables()["MatsubaraG4"];
        assert_eq!(samples.shape(), &[WIDTH]);
        assert_eq!((samples.num_bins(), samples.total_count()), (1, 13));
        resumed.try_run(7)?;
        resumed.write_checkpoint(&path)?;
        let result = Chain::resume_from_parts(&path, model(2., 1, 0), cfg);
        std::fs::remove_file(path).unwrap();
        let mut resumed = result?.unwrap();
        resumed.try_run(resumed.remaining_sweeps())?;
        Ok(resumed)
    }

    #[test]
    fn historical_g4_replay() {
        let cfg = RunConfig {
            thermalization_sweeps: 0,
            measurement_sweeps: 64,
            binsize: 8,
            ..Default::default()
        };
        let mut restored = Vec::new();
        let mut continuous = Vec::new();
        for seed in 1..=8 {
            let resumed = if seed % 2 == 1 {
                restore::<1, 10>(&cfg, seed)
            } else {
                restore::<2, 11>(&cfg, seed)
            }
            .unwrap();
            let mut reference = run(model(2., 1, 0), seed, &cfg);
            reference.try_run(64).unwrap();
            assert_eq!(resumed.context().rng, reference.context().rng);
            let physical = |chain: &Chain| {
                chain.context().measurements().observables()["MatsubaraG4"]
                    .bins()
                    .iter()
                    .map(|b| b.as_slice().unwrap()[..10].to_vec())
                    .collect::<Vec<_>>()
            };
            assert_eq!(physical(&resumed), physical(&reference));
            restored.push(resumed);
            continuous.push(reference);
        }
        let actual = G4Sampler::analyze(&restored).unwrap();
        let expected = G4Sampler::analyze(&continuous).unwrap();
        assert_eq!(actual.covariance, expected.covariance);
        for (a, b) in actual
            .components
            .elements
            .iter()
            .zip(expected.components.elements)
        {
            assert_eq!((a.mean, a.stderr), (b.mean, b.stderr));
        }
        for result in [
            restore::<0, 10>(&cfg, 1),
            restore::<1, 9>(&cfg, 1),
            restore::<2, 11>(&cfg, 0),
        ] {
            assert!(matches!(
                result,
                Err(CarloError::CheckpointCorrupted { .. })
            ));
        }
    }
}

#[test]
fn live_g4_vs_dense_ed() {
    let cfg = RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: 4096,
        binsize: 128,
        ..Default::default()
    };
    for (u, second, w) in [(2., 1, 0), (2., 0, 1), (0., 1, 0)] {
        let exact = ed(u, second, w);
        if u == 0. {
            assert!(exact[4].hypot(exact[5]) < 1e-10);
        }
        let mc = model(u, second, w);
        let mut runs = Vec::new();
        for seed in 8310..8342 {
            let mut chain = run(mc.clone(), seed, &cfg);
            chain.run(147);
            #[cfg(feature = "hdf5")]
            if seed == 8310 && w == 0 && u > 0. {
                let path = std::env::temp_dir().join(format!("r2b-g4-{}.h5", std::process::id()));
                chain.write_checkpoint(&path).unwrap();
                assert!(Chain::resume_from_parts(&path, model(u, second, 1), &cfg).is_err());
                let mut restored = Chain::resume_from_parts(&path, mc.clone(), &cfg)
                    .unwrap()
                    .unwrap();
                std::fs::remove_file(path).unwrap();
                restored.run(3949);
                chain.run(3949);
                let raw = |r: &Chain| {
                    r.context().finalize_measurements_split().1["MatsubaraG4"]
                        .elements
                        .iter()
                        .map(|e| (e.mean, e.stderr))
                        .collect::<Vec<_>>()
                };
                assert_eq!(raw(&chain), raw(&restored));
                chain = restored;
            }
            chain.run(chain.remaining_sweeps());
            runs.push(chain);
        }
        let estimate = G4Sampler::analyze(&runs).unwrap();
        let cov = estimate.covariance;
        check_covariance(&runs, second, w, &cov);
        eprintln!(
            "U={u} second={second} w={w} cov04={} cov45={}",
            cov[0][4], cov[4][5]
        );
        for (i, (&value, obs)) in exact.iter().zip(&estimate.components.elements).enumerate() {
            eprintln!(
                "{i}: ED {value:.8} MC {:.8} +/- {:.8}",
                obs.mean, obs.stderr
            );
            assert_eq!(obs.n_bins, 32);
            assert!((obs.mean - value).abs() < 5. * obs.stderr + 1e-10);
            assert!((obs.stderr.powi(2) - cov[i][i]).abs() < 1e-12);
        }
        assert!(cov[0][4].abs() > 1e-10 && cov[4][5].abs() > 1e-10);
        assert!(G4Sampler::analyze(&runs[..2]).is_err());
        runs.push(run(mc, 99, &cfg));
        assert!(G4Sampler::analyze(&runs).is_err());
    }
}
