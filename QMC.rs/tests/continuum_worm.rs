//! External caller, momentum-space traces and interacting two-particle ED.
use carlo_rs::{FromParams, Params, RayonBackend, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::lattice::pimc::continuum::{Model, Worm};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::f64::consts::PI;

#[path = "continuum_worm/audit.rs"]
mod audit;
#[path = "continuum_worm/segmented_carlo.rs"]
mod segmented_carlo;
#[path = "continuum_worm/winding_bias.rs"]
mod winding_bias;

fn gas() -> Model {
    Model {
        particles: 2,
        slices: 16,
        dimensions: 2,
        length: 4.,
        lambda: 1.,
        beta: 1.,
        spring: 0.,
        bias: 1.,
    }
}
fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() < tol, "{x} vs {y} (tol {tol})");
}
fn trace(m: Model, k: f64) -> (f64, f64) {
    let mut z = 0.;
    let mut e = 0.;
    for n in -20..=20 {
        let en = m.lambda * (2. * PI * n as f64 / m.length).powi(2);
        let w = (-k * m.beta * en).exp();
        z += w;
        e += w * en;
    }
    (z.powi(m.dimensions as i32), m.dimensions as f64 * e / z)
}
#[test]
fn ideal_bose_exchange_winding_and_energy() {
    let m = gas();
    let (z, e) = trace(m, 1.);
    let (z2, e2) = trace(m, 2.);
    let swap = z2 / (z * z + z2);
    let energy = 2. * ((1. - swap) * e + swap * e2);
    // Phase twist susceptibility, with k² times the cycle momentum variance.
    let sf = 1. - 2. * m.beta * ((1. - swap) * e + 2. * swap * e2) / m.dimensions as f64;
    let condensate = (z + 1.) / (z * z + z2);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(218);
    let mut w = Worm::new(m, &mut rng).unwrap();
    let (mut closed, mut exchanges, mut kinetic, mut flow, mut open) = (0., 0., 0., 0., 0.);
    let mut identity_energy = 0.;
    let mut blocks = [[0.; 3]; 60];
    let steps = if cfg!(debug_assertions) {
        60000
    } else {
        600000
    };
    for i in 0..steps + 1000 {
        w.step(&mut rng);
        if i < 1000 {
            continue;
        }
        if let Some(k) = w.path().kinetic() {
            closed += 1.;
            kinetic += k;
            exchanges += f64::from(w.path().permutation()[0] == 1);
            let fraction = w.superfluid_fraction().unwrap();
            flow += fraction;
            let block = &mut blocks[(i - 1000) / (steps / 60)];
            block[0] += 1.;
            block[1] += k;
            block[2] += fraction;
            if w.path().permutation()[0] == 0 {
                identity_energy += k;
            }
        } else {
            open += w.g1_numerator(|_| true);
            assert!(w.path().winding().is_none());
        }
    }
    println!("N2 D2 steps={steps} Z={closed} swap={} E={} sf={} N0/N={} exact={swap},{energy},{sf},{condensate}",exchanges/closed,kinetic/closed,flow/closed,open/closed);
    close(exchanges / closed, swap, 0.02);
    close(flow / closed, sf, 0.035);
    close(
        kinetic / closed,
        energy,
        if cfg!(debug_assertions) { 0.14 } else { 0.045 },
    );
    close(open / closed, condensate, 0.04);
    // Ratio standard errors from equal-time blocks, including covariance with Z.
    let se = |col: usize, avg: f64| {
        (blocks
            .iter()
            .map(|b| (b[col] - avg * b[0]).powi(2))
            .sum::<f64>()
            * 60.
            / 59.)
            .sqrt()
            / closed
    };
    let id = identity_energy / (closed - exchanges);
    println!(
        "SE(E)={} SE(sf)={} identity-only E={id} expected={}",
        se(1, kinetic / closed),
        se(2, flow / closed),
        2. * e
    );
    close(id, 2. * e, 0.16);
    assert!((id - energy).abs() > 0.25);
    // Del Maestro 6588ac413f, NDIM=2, --staging, p=218, C=0.05,
    // window=1, mu=-0.5, 100 bins of 500 closed configurations.
    if !cfg!(debug_assertions) {
        close(kinetic / closed, 0.935618, 0.11);
        close(flow / closed, 0.49268, 0.025);
    }
}
#[test]
fn three_strand_cycles_in_three_dimensions() {
    let m = Model {
        particles: 3,
        dimensions: 3,
        slices: 4,
        ..gas()
    };
    let z = trace(m, 1.).0;
    let z2 = trace(m, 2.).0;
    let z3 = trace(m, 3.).0;
    // The six permutations have multiplicities 1, 3, 2.
    let expected = 2. * z3 / (z.powi(3) + 3. * z * z2 + 2. * z3);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(220);
    let mut worm = Worm::new(m, &mut rng).unwrap();
    let (mut closed, mut triples, mut open_triples) = (0., 0., 0);
    for _ in 0..50000 {
        let previous = worm.path().clone();
        if !worm.step(&mut rng) {
            assert_eq!(&previous, worm.path());
        }
        let path = worm.path();
        let p = path.permutation();
        let triple = p[0] != 0 && p[p[0]] != 0;
        if let Some(w) = path.winding() {
            closed += 1.;
            triples += f64::from(triple);
            let sum = w.iter().map(|x| x * x).sum::<i64>();
            close(
                worm.superfluid_fraction().unwrap(),
                sum as f64 * 16. / 18.,
                1e-12,
            );
        } else {
            open_triples += usize::from(triple);
            assert!(worm.displacement().unwrap().iter().all(|x| x.abs() <= 2.));
        }
    }
    println!(
        "D3 N3 triples={} exact={expected} open triples={open_triples}",
        triples / closed
    );
    close(triples / closed, expected, 0.025);
    assert!(open_triples > 100);
}

#[test]
fn open_closed_normalization_and_spatial_density_matrix() {
    for bias in [0.5, 2.] {
        let m = Model {
            dimensions: 1,
            particles: 1,
            length: 6.,
            slices: 4,
            bias,
            ..gas()
        };
        let (z, _) = trace(m, 1.);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(813);
        let mut worm = Worm::new(m, &mut rng).unwrap();
        let (mut closed, mut whole, mut center) = (0., 0., 0.);
        for _ in 0..120000 {
            worm.step(&mut rng);
            closed += f64::from(worm.path().winding().is_some());
            whole += worm.g1_numerator(|_| true);
            center += worm.g1_numerator(|r| r[0].abs() < m.length / 8.);
        }
        // Integrate the Fourier series over the central quarter of the box.
        let mut expected = 1.;
        for n in 1..21 {
            let x = PI * n as f64 / 4.;
            expected += 2. * x.sin() / x * (-(8. * x / m.length).powi(2)).exp();
        }
        println!(
            "bias={bias} closed={closed} G/Z={} N0/N={} central={} exact={},{}",
            whole * bias / closed,
            whole / closed,
            4. * center / closed,
            1. / z,
            expected / z
        );
        close(whole / closed, 1. / z, 0.025);
        close(4. * center / closed, expected / z, 0.045);
        assert!((whole * bias / closed - 1. / z).abs() > 0.2);
    }
}

// Symmetrized plane waves |a,b> with fixed total momentum on the ring.
fn ed(m: Model, cut: i32) -> (f64, f64, f64) {
    let (mut z, mut energy, mut potential, mut zero) = (0., 0., 0., 0.);
    let v = |q: i32| {
        if q == 0 {
            m.spring * m.length.powi(2) / 24.
        } else {
            m.spring * m.length.powi(2) * (-1f64).powi(q) / (2. * PI * q as f64).powi(2)
        }
    };
    for p in -2 * cut..=2 * cut {
        let basis: Vec<_> = (-cut..=cut)
            .filter(|&a| a <= p - a && p - a <= cut)
            .collect();
        let n = basis.len();
        let norm = |a: i32| if 2 * a == p { 2f64.sqrt() } else { 1. };
        let interaction = DMatrix::from_fn(n, n, |i, j| {
            let (a, b) = (basis[i], basis[j]);
            (v(a - b) + v(a + b - p)) / (norm(a) * norm(b))
        });
        let mut h = interaction.clone();
        for (i, &a) in basis.iter().enumerate() {
            h[(i, i)] += m.lambda * (2. * PI / m.length).powi(2) * (a * a + (p - a).pow(2)) as f64;
        }
        let eig = SymmetricEigen::new(h);
        for (i, &e) in eig.eigenvalues.iter().enumerate() {
            let psi = eig.eigenvectors.column(i);
            let weight = (-m.beta * e).exp();
            z += weight;
            energy += e * weight;
            potential += weight * psi.dot(&(&interaction * psi));
            for (j, &a) in basis.iter().enumerate() {
                zero += weight * psi[j].powi(2) * (f64::from(a == 0) + f64::from(a == p));
            }
        }
    }
    (energy / z, potential / z, zero / (2. * z))
}
#[test]
fn harmonic_pair_against_continuum_ed() {
    let m = Model {
        dimensions: 1,
        spring: 1.5,
        ..gas()
    };
    let (e, v, n0) = ed(m, 12);
    let (e8, v8, n08) = ed(m, 8);
    close(n0, n08, 0.0001);
    close(e, e8, 0.0001);
    close(v, v8, 0.0001);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(219);
    let mut worm = Worm::new(m, &mut rng).unwrap();
    let (mut closed, mut energy, mut potential, mut accepted) = (0., 0., 0., 0.);
    let steps = if cfg!(debug_assertions) {
        80000
    } else {
        400000
    };
    for i in 0..steps + 1000 {
        let ok = worm.step(&mut rng);
        if i < 1000 {
            continue;
        }
        accepted += f64::from(ok);
        if let Some(x) = worm.potential() {
            closed += 1.;
            potential += x;
            energy += x + worm.path().kinetic().unwrap();
        }
    }
    println!(
        "pair steps={steps} Z={closed} acceptance={} E={} V={} ED={e},{v} cut8={e8},{v8}",
        accepted / steps as f64,
        energy / closed,
        potential / closed
    );
    let measured = (steps as f64 - closed) / (m.bias * closed);
    println!("pair N0/N={measured} ED={n0}");
    close(measured, n0, 0.04);
    close(potential / closed, v, 0.018);
    close(energy / closed, e, 0.12);
    assert!((potential / closed - m.spring * m.length.powi(2) / 24.).abs() > 0.1);
}
fn params() -> Params {
    let mut p = Params::new();
    p.set("particles", 2);
    p.set("dimensions", 2);
    p.set("slices", 16);
    p.set("length", 4.);
    p.set("lambda", 1.);
    p.set("beta", 1.);
    p.set("spring", 0.);
    p.set("bias", 1.);
    p
}
#[test]
fn carlo_entry_and_invalid_inputs() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    for m in [
        Model {
            spring: -1.,
            ..gas()
        },
        Model {
            lambda: f64::NAN,
            ..gas()
        },
        Model {
            length: 0.,
            ..gas()
        },
        Model { bias: 0., ..gas() },
        Model {
            particles: usize::MAX,
            ..gas()
        },
        Model { slices: 1, ..gas() },
        Model {
            dimensions: 4,
            ..gas()
        },
    ] {
        assert!(Worm::new(m, &mut rng).is_err());
    }
    assert!(Worm::validate_params(&Params::new()).is_err());
    let cfg = RunConfig {
        thermalization_sweeps: 1000,
        measurement_sweeps: 20000,
        binsize: 100,
        base_seed: 218,
        ..Default::default()
    };
    let results = Scheduler::new(RayonBackend::new(1), cfg).run_one::<Worm>(&params());
    let mean = |s: &str| results.get(s).unwrap().mean;
    close(mean("WormClosed") + mean("WormOpen"), 1., 1e-12);
    close(
        (0..16)
            .map(|i| mean(&format!("WormG1Slab{i}")))
            .sum::<f64>()
            / 16.,
        mean("WormCondensateG"),
        1e-12,
    );
    close(
        mean("WormSuperfluidZ") / mean("WormClosed"),
        0.48748346,
        0.06,
    );
}

#[cfg(feature = "hdf5")]
#[test]
fn resume_open_path() {
    use carlo_rs::{MonteCarlo, Run, RunId, TaskId};
    type Chain = Run<Worm, Xoshiro256PlusPlus>;
    let mut p = params();
    p.set("spring", 0.35);
    let cfg = RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: 1000,
        binsize: 10,
        base_seed: 218,
        ..Default::default()
    };
    let mut chain = Chain::new(&p, TaskId::new(0), RunId::new(0), &cfg, 218).unwrap();
    chain.run(100);
    for _ in 0..100 {
        if chain.mc().path().endpoints().is_some() {
            break;
        }
        chain.step();
    }
    assert!(chain.mc().path().endpoints().is_some());
    let file = std::env::temp_dir().join(format!("qmc-worm-{}.h5", std::process::id()));
    chain.write_checkpoint(&file).unwrap();
    let mut resumed = Chain::read_checkpoint(&file, &p, &cfg, 218)
        .unwrap()
        .unwrap();
    std::fs::remove_file(file).unwrap();
    assert!(resumed.mc_mut().restore_checkpoint_bytes(b"[]").is_err());
    for _ in 0..100 {
        assert_eq!(chain.mc().path(), resumed.mc().path());
        chain.step();
        resumed.step();
    }
}
