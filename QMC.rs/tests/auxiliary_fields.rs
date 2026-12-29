use carlo_rs::{Context, Estimate, MonteCarlo, Run, RunConfig, RunId, TaskId};
use nalgebra::DMatrix;
use qmc_rs::fermion::auxiliary::{
    displaced, evaluate, AuxiliaryModel, FieldError, FieldSampler, IsingMatter, Phonons,
};
use qmc_rs::fermion::HubbardModel;
use qmc_rs::graph::{CsrGraph, EdgeSpec};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus as Stream;

#[path = "auxiliary_fields/ssh.rs"]
mod ssh;

fn dimer(u: f64, l: usize) -> HubbardModel {
    HubbardModel::new(
        CsrGraph::from_edges(2, [EdgeSpec::new(0, 1)]).unwrap(),
        1.,
        u,
        0.,
        1.,
        l,
    )
    .unwrap()
}
fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() < tol, "{x} vs {y}, tolerance {tol}");
}
#[test]
fn zero_coupling_and_displaced() {
    let h = dimer(0., 6);
    let p = Phonons::new(h.clone(), 1., 1., 0., 0.).unwrap();
    let x: Vec<_> = (0..12).map(|i| (i as f64).sin()).collect();
    for k in 0..=6 {
        let a = displaced(&h, &[1.; 12], k).unwrap();
        let b = displaced(&p, &x, k).unwrap();
        let f = |e: f64| (-e * k as f64 / 6.).exp() / (1. + (-e).exp());
        for g in a.iter().chain(&b) {
            close(g[(0, 0)], (f(-1.) + f(1.)) / 2., 1e-12);
            close(g[(0, 1)], (f(-1.) - f(1.)) / 2., 1e-12);
        }
    }
    let m = dimer(2., 3);
    let fields = [1, -1, -1, 1, 1, 1];
    let x = fields.map(f64::from);
    let old = m.green_function(1., &fields).unwrap();
    let mut g = DMatrix::from_row_slice(2, 2, old.inverse().data());
    for k in 0..=3 {
        close((&displaced(&m, &x, k).unwrap()[0] - &g).norm(), 0., 1e-12);
        if k < 3 {
            g = DMatrix::from_row_slice(2, 2, m.slice_matrix(1., k, &fields).data()) * g;
        }
    }
    assert!(displaced(&m, &x, 4).is_err());
    assert!(evaluate(&m, &[0.; 6]).is_err());
    assert!(Phonons::new(m, 1., 1., 0., 0.).is_err());
}

fn enumerate(
    model: &impl AuxiliaryModel,
    size: usize,
    obs: impl Fn(&qmc_rs::fermion::auxiliary::Configuration, &[f64]) -> f64,
) -> f64 {
    let mut z = 0.;
    let mut sum = 0.;
    for mask in 0..(1 << size) {
        let x: Vec<_> = (0..size)
            .map(|i| if mask & (1 << i) == 0 { 1. } else { -1. })
            .collect();
        let c = evaluate(model, &x).unwrap();
        let w = c.sign * c.log_abs_weight.exp();
        z += w;
        sum += w * obs(&c, &x);
    }
    sum / z
}
#[test]
fn hubbard_ed_time_step() {
    // Independent diagonalization of the singlet sector; remaining multiplets
    // are the triplet, odd sectors, vacuum, full and antisymmetric doublon.
    let u = 2.;
    let log_z = |v: f64| {
        let h = nalgebra::Matrix2::new(-v / 2., -2., -2., v / 2.);
        let singlet = h.symmetric_eigen().eigenvalues.map(|e| (-e).exp()).sum();
        (singlet + 6. * (v / 2.).cosh() + 8. * 1f64.cosh()).ln()
    };
    let exact = 0.25 - (log_z(u + 1e-5) - log_z(u - 1e-5)) / 4e-5;
    let mut errors = Vec::new();
    for l in [2, 4, 6] {
        let d = enumerate(&dimer(u, l), 2 * l, |c, _| {
            c.spins.density_and_double_occupancy().1
        });
        eprintln!("Hubbard L={l} D={d:.9} ED={exact:.9}");
        errors.push(d - exact);
    }
    assert!(errors[2].abs() < errors[1].abs() && errors[1].abs() < errors[0].abs());
    close((9. * errors[2] - 4. * errors[1]) / 5., 0., 0.0003);
}

#[test]
fn kondo_atomic_and_link_ed() {
    let atom = HubbardModel::new(CsrGraph::from_edges(1, []).unwrap(), 0., 0., 0., 1., 3).unwrap();
    let m = IsingMatter::kondo(atom, 2.).unwrap();
    let d = enumerate(&m, 1, |c, _| c.spins.density_and_double_occupancy().1);
    close(d, 1. / (2. + 2. * 0.5f64.cosh()), 1e-12);
    let mut z = 0.;
    let mut energy = 0.;
    for (q, w) in [(0f64, 6.), (1., 8.), (2., 2.)] {
        let r = q.hypot(0.7);
        z += w * r.cosh();
        energy -= w * q * q * r.sinh() / r;
    }
    let mut errors = Vec::new();
    for l in [4, 8] {
        let m = IsingMatter::z2(dimer(0., l), 0.7).unwrap();
        let e = enumerate(&m, l, |c, x| 4. * x[0] * c.spins.up.green[(0, 1)]);
        eprintln!("Z2 L={l} kinetic={e} ED={}", energy / z);
        errors.push(e - energy / z);
    }
    assert!(errors[1].abs() < 0.3 * errors[0].abs());
    close((4. * errors[1] - errors[0]) / 3., 0., 0.0002);
}

#[test]
fn carlo_and_checkpoint() {
    let model = Phonons::new(dimer(0., 4), 1., 1., 0.25, 0.1).unwrap();
    let build = || FieldSampler::new(model.clone(), vec![0.; 8], 2).unwrap();
    let mut a = build();
    let mut b = build();
    let mut ctx = Context::new(Stream::seed_from_u64(11), 0);
    for _ in 0..9 {
        a.sweep(&mut ctx);
    }
    let saved = a.checkpoint().unwrap();
    for i in 0..4 {
        let mut bad = saved.clone();
        bad[i] = serde_json::Value::Null;
        assert!(b.restore(bad).is_err());
        assert_eq!(b.fields(), &[0.; 8]);
    }
    b.restore(serde_json::from_str(&saved.to_string()).unwrap())
        .unwrap();
    let mut other = Context::restore_from_checkpoint(ctx.checkpoint_state(), ctx.rng.clone(), 1);
    for _ in 0..25 {
        a.sweep(&mut ctx);
        b.sweep(&mut other);
        assert_eq!(a.fields(), b.fields());
        a.status().unwrap();
    }
    let config = RunConfig {
        thermalization_sweeps: 10,
        measurement_sweeps: 100,
        binsize: 10,
        base_seed: 11,
        ..RunConfig::default()
    };
    let ctx = Context::new_with_binsize(Stream::seed_from_u64(11), 10, 10);
    let mut run = Run::from_parts(ctx, a, TaskId::new(0), RunId::new(11), config);
    run.run(110);
    run.mc().status().unwrap();
    let out = run.finalize(11);
    assert_eq!(out.get("AuxSign").unwrap().mean, 1.);
    assert_eq!(out.get("AuxDensitySigned").unwrap().n_bins, 10);
    assert!(out.to_json().unwrap().contains("AuxDoubleSigned"));
}

#[cfg(feature = "hdf5")]
#[test]
fn mid_bin_resume() {
    let build = |alpha| {
        FieldSampler::new(
            Phonons::new(dimer(0., 4), 1., 1., alpha, 0.1).unwrap(),
            vec![0.; 8],
            2,
        )
        .unwrap()
    };
    let cfg = RunConfig {
        thermalization_sweeps: 10,
        measurement_sweeps: 100,
        binsize: 10,
        base_seed: 11,
        ..RunConfig::default()
    };
    let ctx = Context::new_with_binsize(Stream::seed_from_u64(11), 10, 10);
    let mut run = Run::from_parts(
        ctx,
        build(0.25),
        TaskId::new(0),
        RunId::new(11),
        cfg.clone(),
    );
    run.run(43);
    let path = std::env::temp_dir().join(format!("qmc-aux-{}.h5", std::process::id()));
    assert!(!path.exists());
    run.write_checkpoint(&path).unwrap();
    let wrong = Run::resume_from_parts(&path, build(0.26), &cfg);
    let saved = Run::resume_from_parts(&path, build(0.25), &cfg);
    std::fs::remove_file(path).unwrap();
    assert!(wrong.is_err());
    let mut resumed = saved.unwrap().unwrap();
    assert_eq!(resumed.sweeps_done(), 33);
    for _ in 0..67 {
        run.step();
        resumed.step();
        run.mc().status().unwrap();
        resumed.mc().status().unwrap();
        assert_eq!(run.mc().fields(), resumed.mc().fields());
    }
    let a = run.finalize(11);
    let b = resumed.finalize(11);
    for name in ["AuxSign", "AuxDensitySigned", "AuxDoubleSigned"] {
        let x = a.get(name).unwrap();
        let y = b.get(name).unwrap();
        assert_eq!(y.n_bins, 10);
        assert_eq!(x.mean.to_bits(), y.mean.to_bits());
        assert_eq!(x.stderr.to_bits(), y.stderr.to_bits());
    }
}

// An independent external model exercises negative and singular determinants.
struct Probe(f64);
impl AuxiliaryModel for Probe {
    fn sites(&self) -> usize {
        1
    }
    fn steps(&self) -> usize {
        1
    }
    fn identity(&self) -> String {
        format!("probe/{}", self.0)
    }
    fn action(&self, _: &[f64]) -> Result<f64, FieldError> {
        Ok(0.)
    }
    fn blocks(&self, _: &[f64], _: usize) -> [DMatrix<f64>; 2] {
        [self.0, 1.].map(|v| DMatrix::from_element(1, 1, v))
    }
    fn propose(&self, _: &mut [f64], _: &mut Stream) -> f64 {
        0.
    }
}
#[test]
fn external_signed_model() {
    assert_eq!(evaluate(&Probe(-2.), &[]).unwrap().sign, -1.);
    assert_eq!(
        evaluate(&Probe(-1.), &[]).unwrap_err(),
        FieldError::Numerical
    );
}

#[test]
fn noncommuting_optical_chain() {
    let h = HubbardModel::new(CsrGraph::chain(3, false).unwrap(), 1., 0., 0., 1., 3).unwrap();
    let m = Phonons::new(h, 1., 1., 0.4, 0.).unwrap();
    let x = [0., 1., 0., 1., 0., -1., -1., 0., 1.];
    // An open three-site chain has eigenvalues 0, ±hypot(t01,t12).
    let slice = |a: f64, b: f64| {
        let k = DMatrix::from_row_slice(3, 3, &[0., a, 0., a, 0., b, 0., b, 0.]);
        let r = a.hypot(b);
        DMatrix::identity(3, 3)
            + &k * ((r / 3.).sinh() / r)
            + &k * &k * (((r / 3.).cosh() - 1.) / (r * r))
    };
    let a = slice(0.6, 1.4);
    let b = slice(1.4, 1.4);
    let c = slice(0.6, 0.6);
    assert!((&a * &b - &b * &a).norm() > 0.01);
    let shifted = DMatrix::identity(3, 3) + c * &b * &a;
    close(
        evaluate(&m, &x).unwrap().log_abs_weight,
        2. * shifted.determinant().ln() - m.action(&x).unwrap(),
        1e-12,
    );
    close(
        (&displaced(&m, &x, 2).unwrap()[0] - b * a * shifted.try_inverse().unwrap()).norm(),
        0.,
        1e-12,
    );
}

#[test]
#[ignore = "release reference sampler"]
fn generic_hubbard_chain() {
    use carlo_rs::evaluable::paired_ratio;
    let h = dimer(2., 4);
    let target = enumerate(&h, 8, |c, _| c.spins.density_and_double_occupancy().1);
    let mut bins = Vec::new();
    for (seed, start) in [(219, 1.), (220, -1.)] {
        let mut rng = Stream::seed_from_u64(seed);
        let mut s = FieldSampler::new(h.clone(), vec![start; 8], 1).unwrap();
        for _ in 0..2000 {
            s.step(&mut rng).unwrap();
        }
        for _ in 0..100 {
            let mut bin = [0.; 4];
            for _ in 0..1000 {
                s.step(&mut rng).unwrap();
                let c = s.configuration();
                bin[0] += c.sign * c.spins.density_and_double_occupancy().1 / 1000.;
                bin[2] += c.sign / 1000.;
            }
            bins.push(bin);
        }
    }
    let ratio = paired_ratio(&bins, 1e-12).unwrap();
    let err = ratio.covariance[0][0].sqrt();
    eprintln!(
        "generic Hubbard D={} SE={err} exact={target}",
        ratio.mean[0]
    );
    assert!(ratio.denominator[0] > 5. * ratio.denominator_error);
    close(ratio.mean[0], target, 4. * err);
    bins[0][2] = 1.;
    bins[1][2] = -1.;
    assert!(paired_ratio(&bins[..2], 1e-12).is_err());
}

#[test]
fn density_feedback() {
    let mut m = Phonons::new(dimer(0., 2), 1., 1., 0., 0.).unwrap();
    for _ in 0..24 {
        let n = evaluate(&m, &[0.; 4])
            .unwrap()
            .spins
            .density_and_double_occupancy()
            .0;
        m = m.retune(n, 0.75, 1.5).unwrap();
    }
    let mu = m.chemical_potential();
    close(
        1. / (1. + (1. - mu).exp()) + 1. / (1. + (-1. - mu).exp()),
        0.75,
        1e-8,
    );
    assert!(m.retune(1., 3., 1.).is_err());
}

// In the SSH dimer q=n_bonding-n_antibonding is conserved. Diagonalize
// the relative harmonic oscillator in each q sector; the COM trace cancels.
fn ssh_ed(cutoff: usize) -> f64 {
    let mut z = 0.;
    let mut sum = 0.;
    for (q, w) in [(-2., 1.), (-1., 4.), (0., 6.), (1., 4.), (2., 1.)] {
        let h = DMatrix::from_fn(cutoff, cutoff, |i, j| {
            if i == j {
                i as f64 + 0.5 - q
            } else if i.abs_diff(j) == 1 {
                0.3 * q * (i.max(j) as f64).sqrt()
            } else {
                0.
            }
        });
        let weight = w * h.symmetric_eigen().eigenvalues.map(|e| (-e).exp()).sum();
        sum += weight * q;
        z += weight;
    }
    sum / z
}
#[test]
#[ignore = "release independent chains"]
fn phonon_thermalization() {
    let exact = ssh_ed(32);
    close(exact, ssh_ed(48), 1e-10);
    for ssh in [true, false] {
        let model = if ssh {
            Phonons::new(dimer(0., 8), 1., 1., 0.3, 0.).unwrap()
        } else {
            let atom =
                HubbardModel::new(CsrGraph::from_edges(1, []).unwrap(), 0., 0., 0., 1., 8).unwrap();
            Phonons::new(atom, 1., 1., 0., 0.6).unwrap()
        };
        let target = if ssh {
            exact
        } else {
            1. / (2. + 2. * (-0.18f64).exp())
        };
        let mut stats = Vec::new();
        for (seed, initial) in [(41, -2.), (79, 2.), (127, 0.)] {
            let mut rng = Stream::seed_from_u64(seed);
            let mut s =
                FieldSampler::new(model.clone(), vec![initial; 8 * model.sites()], 1).unwrap();
            for _ in 0..1000 {
                s.step(&mut rng).unwrap();
            }
            let mut bins = Vec::new();
            let mut accepted = 0;
            for _ in 0..100 {
                let mut b = 0.;
                for _ in 0..500 {
                    accepted += usize::from(s.step(&mut rng).unwrap());
                    let c = s.configuration();
                    assert_eq!(c.sign, 1.);
                    b += if ssh {
                        -4. * c.spins.up.green[(0, 1)]
                    } else {
                        c.spins.density_and_double_occupancy().1
                    };
                }
                bins.push(b / 500.);
            }
            let est = Estimate::from_bins(&bins);
            eprintln!(
                "SSH={ssh} seed={seed} accepted={accepted} result={} stderr={} ED={target}",
                est.mean, est.stderr
            );
            close(est.mean, target, 4. * est.stderr);
            for &(mean, err) in &stats {
                close(est.mean, mean, 4. * est.stderr.hypot(err));
            }
            stats.push((est.mean, est.stderr));
        }
    }
}
