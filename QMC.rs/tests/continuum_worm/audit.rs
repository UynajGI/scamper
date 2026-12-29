use super::{close, ed, gas, trace, Model, SeedableRng, Worm, Xoshiro256PlusPlus};
use qmc_rs::lattice::pimc::continuum::{SectorCounts, Segmented};
use std::time::Instant;

// Raw time blocks. Keep both sector denominators inside every resample.
type Row = [f64; 12];
fn ratios(b: Row) -> Row {
    assert!(b[1] > 0. && b[1] < b[0], "missing sector in resample");
    let [n, z, a, e, v, s, c, g, l, h, f, r] = b;
    [
        z / n,
        a / n,
        e / z,
        v / z,
        s / z,
        c / z,
        g / z,
        l / z,
        h / (n - z),
        f / n,
        r / n,
        (f - r) / n,
    ]
}
fn jackknife(blocks: &[Row]) -> (Row, Row) {
    let mut sum = [0.; 12];
    for b in blocks {
        for (s, x) in sum.iter_mut().zip(b) {
            *s += x;
        }
    }
    let leave: Vec<_> = blocks
        .iter()
        .map(|b| ratios(std::array::from_fn(|i| sum[i] - b[i])))
        .collect();
    let n = leave.len() as f64;
    let error = std::array::from_fn(|i| {
        let mean = leave.iter().map(|r| r[i]).sum::<f64>() / n;
        (leave.iter().map(|r| (r[i] - mean).powi(2)).sum::<f64>() * (n - 1.) / n).sqrt()
    });
    (ratios(sum), error)
}
fn tagged(p: &[usize]) -> usize {
    let mut i = p[0];
    let mut k = 1;
    while i != 0 {
        i = p[i];
        k += 1;
        assert!(k <= p.len());
    }
    k
}
fn sample(m: Model, seed: u64, cut: bool, size: usize) -> (Row, Row) {
    run(m, seed, cut, size, false)
}
fn run(m: Model, seed: u64, cut: bool, size: usize, local: bool) -> (Row, Row) {
    let t = Instant::now();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut p: Vec<_> = (0..m.particles).collect();
    if cut {
        p.rotate_left(1);
    }
    enum Chain {
        Global(Worm),
        Local(Segmented),
    }
    let mut chain = if local {
        Chain::Local(Segmented::from_topology(m, p, cut, 5000, &mut rng).unwrap())
    } else {
        let w = Worm::from_topology(m, p, cut, &mut rng).unwrap();
        assert_eq!(
            tagged(w.path().permutation()),
            if cut { m.particles } else { 1 }
        );
        assert_eq!(w.path().endpoints().is_some(), cut);
        Chain::Global(w)
    };
    let mut was = match &mut chain {
        Chain::Global(w) => {
            for _ in 0..5000 {
                w.step(&mut rng);
            }
            w.path().endpoints().is_some()
        }
        Chain::Local(s) => {
            assert_eq!(s.is_open(), cut);
            for _ in 0..5000 {
                s.step(&mut rng);
            }
            s.is_open()
        }
    };
    let mut blocks = [[0.; 12]; 40];
    let mut lengths = [vec![false; m.particles], vec![false; m.particles]];
    let mut flux = [0; 2];
    for b in &mut blocks {
        for _ in 0..size {
            b[0] += 1.;
            let w: &Worm = match &mut chain {
                Chain::Local(s) => {
                    b[2] += f64::from(s.step(&mut rng));
                    s.measurement().expect("failed burn-in")
                }
                Chain::Global(w) => {
                    b[2] += f64::from(w.step(&mut rng));
                    w
                }
            };
            let k = tagged(w.path().permutation());
            let open = w.path().endpoints().is_some();
            lengths[usize::from(open)][k - 1] = true;
            let long = k > m.particles / 2;
            if open != was && long {
                b[10 + usize::from(was)] += 1.;
                flux[usize::from(was)] += 1;
            }
            was = open;
            if open {
                b[6] += 1. / m.bias;
                b[7] += 4. * w.g1_numerator(|r| r[0].abs() < m.length / 8.);
                b[9] += f64::from(long);
            } else {
                let v = w.potential().unwrap();
                b[1] += 1.;
                b[3] += v + w.path().kinetic().unwrap();
                b[4] += v;
                b[5] += w.superfluid_fraction().unwrap();
                b[8] += f64::from(long);
            }
        }
    }
    if let Chain::Local(s) = &chain {
        println!("seed={seed} {:?}", s.counts());
        assert!(s.condensate_fraction().is_some());
        assert!(blocks.iter().all(|b| b[1] > 0. && b[1] < b[0]));
        let (a, sa) = jackknife(&blocks[..20]);
        let (b, sb) = jackknife(&blocks[20..]);
        let drift = (0..=10)
            .map(|i| (a[i] - b[i]).abs() / sa[i].hypot(sb[i]).max(f64::MIN_POSITIVE))
            .fold(0., f64::max);
        println!(
            "first {} accepted={} Z={} max_half_drift={drift:.4}",
            2 * size,
            blocks[0][2] + blocks[1][2],
            blocks[0][1] + blocks[1][1]
        );
        assert!(drift < 5.);
    }
    let (x, se) = jackknife(&blocks);
    if let Chain::Local(s) = &chain {
        close(s.condensate_fraction().unwrap(), x[5], 1e-10);
    }
    let coarse: Vec<Row> = blocks
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| std::array::from_fn(|i| b[0][i] + b[1][i]))
        .collect();
    let se2 = jackknife(&coarse).1;
    let visited = lengths.each_ref().map(|v| v.iter().filter(|&&x| x).count());
    println!("seed={seed} N={} M={} cut={cut} size={size} sec={:.3} visited={visited:?} flux={flux:?}\nmean={x:.7?}\nse={se:.7?}\nse2={se2:.7?}",m.particles,m.slices,t.elapsed().as_secs_f64());
    if m.spring == 0. {
        // Do not demand a visit to exponentially rare tails. Require every
        // length with at least 100 expected observations in its sector.
        let z = partition(m);
        let n = m.particles;
        let norm = n as f64 * z[n] + m.bias * z[..n].iter().sum::<f64>();
        for k in 1..=n {
            let scale = (blocks.len() * size) as f64 * z[n - k] / norm;
            for (seen, weight) in lengths.iter().zip([trace(m, k as f64).0, m.bias]) {
                assert!(seen[k - 1] || scale * weight < 100., "missing k={k}");
            }
        }
    } else {
        assert_eq!(visited, [m.particles; 2]);
    }
    assert!(flux.into_iter().all(|x| x > 100));
    close(x[11], 0., 5. * se[11] + 1e-10);
    (x, se)
}

// Canonical recursion via the cycle containing a specified particle.
fn partition(m: Model) -> Vec<f64> {
    let n = m.particles;
    let mut z = vec![1.];
    for j in 1..=n {
        z.push(
            (1..=j)
                .map(|k| trace(m, k as f64).0 * z[j - k])
                .sum::<f64>()
                / j as f64,
        );
    }
    z
}
fn exact(m: Model) -> Row {
    let n = m.particles;
    let z = partition(m);
    let mut x = [0.; 12];
    x[4] = 1.;
    for k in 1..=n {
        let (q, e) = trace(m, k as f64);
        let g = z[n - k] / (n as f64 * z[n]);
        let p = q * g;
        x[2] += p * n as f64 * e;
        x[4] -= 2. * m.beta * p * k as f64 * e / m.dimensions as f64;
        x[5] += g;
        x[6] += g
            * (1.
                + 2. * (1..=20)
                    .map(|j| {
                        let a = std::f64::consts::PI * j as f64 / 4.;
                        a.sin() / a
                            * (-(k as f64) * m.beta * m.lambda * (8. * a / m.length).powi(2)).exp()
                    })
                    .sum::<f64>());
        if k > n / 2 {
            x[7] += p;
            x[8] += g;
            x[9] += p * (m.bias / q).min(1.) / 3.;
        }
    }
    x[0] = 1. / (1. + m.bias * x[5]);
    x[8] /= x[5];
    x[9] *= x[0];
    x[10] = x[9];
    x
}
fn ideal(m: Model, seed: u64, size: usize) {
    let target = exact(m);
    println!("exact={target:.7?}");
    for cut in [false, true] {
        let (x, s) = sample(m, seed + u64::from(cut), cut, size);
        for i in [0, 2, 4, 5, 6, 7, 8, 9, 10] {
            close(x[i], target[i], 5. * s[i] + 1e-9);
        }
    }
}
#[test]
fn topology_and_action_scale() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(311);
    for p in [vec![0], vec![1, 1], vec![2, 0]] {
        assert!(Worm::from_topology(gas(), p, true, &mut rng).is_err());
    }
    // lambda*beta is representable even though 2*lambda overflows.
    let wide = Model {
        lambda: 1e308,
        beta: 1e-290,
        length: 1e9,
        ..gas()
    };
    let w = Worm::new(wide, &mut rng).unwrap();
    assert!(w.path().kinetic().unwrap().is_finite());
    assert!(w.path().beads().iter().all(|v| v.is_finite()));
    let large = Model {
        spring: 2e306,
        slices: 1024,
        ..gas()
    };
    let w = Worm::new(large, &mut rng).unwrap();
    let v = w.potential().unwrap();
    assert!(v.is_finite() && (v * 1024.).is_infinite());
}

#[test]
fn long_cycles_and_sector_flux() {
    ideal(
        Model {
            particles: 8,
            slices: 2,
            bias: 0.7,
            length: 5.,
            ..gas()
        },
        320,
        2000,
    );
}
#[test]
#[ignore = "release scale and time-step audit"]
fn release_envelope() {
    ideal(
        Model {
            particles: 64,
            slices: 4,
            dimensions: 3,
            ..gas()
        },
        328,
        5000,
    );
    ideal(
        Model {
            particles: 64,
            slices: 32,
            dimensions: 3,
            length: 8.,
            ..gas()
        },
        330,
        5000,
    );
    ideal(
        Model {
            particles: 10,
            slices: 16,
            dimensions: 3,
            beta: 1600.,
            bias: 1.5,
            ..gas()
        },
        340,
        5000,
    );
    let m = Model {
        dimensions: 1,
        spring: 1.5,
        ..gas()
    };
    let weak = Model {
        particles: 12,
        dimensions: 2,
        slices: 16,
        spring: 0.02,
        ..gas()
    };
    let (u, a) = sample(weak, 342, false, 5000);
    let (v, b) = sample(weak, 343, true, 5000);
    for i in 0..=10 {
        close(u[i], v[i], 5. * a[i].hypot(b[i]));
    }
    frozen_control(weak);
    let reference = ed(m, 12);
    let data = [2, 4, 8, 16, 32]
        .map(|slices| sample(Model { slices, ..m }, 350 + slices as u64, false, 25000));
    for (j, pair) in data.windows(2).enumerate() {
        for (i, target) in [(2, reference.0), (3, reference.1), (5, reference.2)] {
            let estimate = (4. * pair[1].0[i] - pair[0].0[i]) / 3.;
            let se = (4. * pair[1].1[i]).hypot(pair[0].1[i]) / 3.;
            println!(
                "M={} col={i} extrap={estimate:.7} se={se:.7} ED={target:.7}",
                2 << j
            );
            if j == 3 {
                close(estimate, target, 5. * se);
            }
        }
    }
}
fn frozen_control(weak: Model) {
    // Stress the independence proposal and report sticking explicitly.
    for cut in [false, true] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(344 + u64::from(cut));
        let mut p: Vec<_> = (0..weak.particles).collect();
        if cut {
            p.rotate_left(1);
        }
        let mut w = Worm::from_topology(Model { spring: 2., ..weak }, p, cut, &mut rng).unwrap();
        let t = Instant::now();
        for _ in 0..5000 {
            w.step(&mut rng);
        }
        let mut accepted = 0;
        let mut z = 0;
        for _ in 0..50000 {
            accepted += usize::from(w.step(&mut rng));
            z += usize::from(w.path().winding().is_some());
        }
        println!(
            "stress cut={cut} accepted={accepted} z={z} sec={:.3}",
            t.elapsed().as_secs_f64()
        );
        assert_eq!((accepted, z), if cut { (1, 0) } else { (10, 34507) });
    }
}

fn strong() -> Model {
    Model {
        particles: 12,
        spring: 2.,
        ..gas()
    }
}
#[test]
#[ignore = "release frozen independence control"]
fn global_freeze() {
    frozen_control(strong());
}

#[test]
fn guarded_ratios() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(401);
    assert_eq!(SectorCounts::default().normalize(1.), None);
    let mut saw_open_only = false;
    for _ in 0..16 {
        let mut chain = Segmented::from_topology(gas(), vec![1, 0], true, 500, &mut rng).unwrap();
        for _ in 0..501 {
            chain.step(&mut rng);
        }
        if chain.counts().open() == 1 {
            assert_eq!(chain.counts().closed(), 0);
            assert_eq!(chain.condensate_fraction(), None);
            assert_eq!(chain.counts().normalize(1.), None);
            saw_open_only = true;
            break;
        }
    }
    assert!(saw_open_only);
    assert!(Segmented::from_topology(gas(), vec![0, 1], false, 0, &mut rng).is_err());
    for burn in [1, 100] {
        let mut chain = Segmented::from_topology(gas(), vec![1, 0], true, burn, &mut rng).unwrap();
        for _ in 0..burn.max(20) {
            chain.step(&mut rng);
            assert!(chain.measurement().is_none());
            assert_eq!(chain.condensate_fraction(), None);
        }
    }
}
#[test]
fn segmented_ideal() {
    let m = Model {
        bias: 1.5,
        slices: 4,
        ..gas()
    };
    let target = exact(m);
    let (x, se) = run(m, 402, true, 2500, true);
    for i in [0, 2, 4, 5, 6, 7, 8] {
        close(x[i], target[i], 5. * se[i] + 1e-9);
    }
}
#[test]
#[ignore = "release segmented chains"]
fn segmented_strong() {
    let m = strong();
    let results = [344, 345, 404, 405].map(|seed| run(m, seed, seed % 2 == 1, 25000, true));
    for (a, (x, s)) in results.iter().enumerate() {
        for (y, t) in &results[..a] {
            for i in 0..=10 {
                close(x[i], y[i], 5. * s[i].hypot(t[i]));
            }
        }
    }
}
#[test]
#[ignore = "release segmented ED"]
fn segmented_pair() {
    let m = Model {
        dimensions: 1,
        spring: 2.,
        ..gas()
    };
    let target = ed(m, 12);
    println!("ED={target:?}");
    for seed in [406, 407] {
        let (x, s) = run(m, seed, seed % 2 == 1, 25000, true);
        for (i, v) in [(2, target.0), (3, target.1), (5, target.2)] {
            close(x[i], v, 5. * s[i]);
        }
    }
}
