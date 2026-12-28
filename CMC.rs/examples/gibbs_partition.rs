//! Fixed-budget R18 experiment. Run one group (0..7) or `pilot`.
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus as Rng;
use serde_json::json;
use std::time::Instant;

const T: f64 = 0.91;
const Z: f64 = 0.025;
type Point = [f64; 3];

fn lattice(k: usize, l: f64) -> Vec<Point> {
    let d = (1usize..).find(|n| n.pow(3) >= k).expect("bounded k");
    (0..k)
        .map(|i| [i % d, i / d % d, i / d / d].map(|j| (j as f64 + 0.5) * l / d as f64))
        .collect()
}

fn lj(r2: f64) -> f64 {
    let s = r2.recip().powi(3);
    4.0 * s * (s - 1.0)
}

// Coordinates are wrapped, so at most one image shift is needed per axis.
fn energy(p: Point, rest: &[Point], l: f64) -> f64 {
    let mut u = 0.0;
    for q in rest {
        let mut r2 = 0.0;
        for j in 0..3 {
            let d = (p[j] - q[j]).abs();
            r2 += d.min(l - d).powi(2);
        }
        if r2 < 6.25 {
            u += lj(r2) - lj(6.25);
        }
    }
    u
}

fn window(seed: u64, k: usize, v: f64) {
    let start = Instant::now();
    let mut rng = Rng::seed_from_u64(seed);
    let l = v.cbrt();
    let mut points = lattice(k, l);
    let log_ratio = (Z * v / (k + 1) as f64).ln();
    let mut hist = [0u64; 2];
    let mut crossings = [0u64; 2];
    for step in 0..550_000 {
        let n = points.len();
        match rng.random_range(0..4) {
            0 if n == k => {
                let p = [(); 3].map(|_| rng.random::<f64>() * l);
                if rng.random::<f64>().ln() < log_ratio - energy(p, &points, l) / T {
                    points.push(p);
                }
            }
            1 if n > k => {
                let old = points.swap_remove(rng.random_range(0..n));
                if rng.random::<f64>().ln() >= energy(old, &points, l) / T - log_ratio {
                    points.push(old);
                }
            }
            2 | 3 if n > 0 => {
                let old = points.swap_remove(rng.random_range(0..n));
                let p = old.map(|x| (x + rng.random_range(-0.45..0.45)).rem_euclid(l));
                let delta = energy(p, &points, l) - energy(old, &points, l);
                points.push(if rng.random::<f64>().ln() < -delta / T {
                    p
                } else {
                    old
                });
            }
            _ => (),
        }
        if step >= 50_000 {
            hist[points.len() - k] += 1;
            crossings[n - k] += u64::from(n != points.len());
        }
    }
    println!(
        "{}",
        json!({"seed":seed,"k":k,"v":v,"z":Z,"hist":hist,"crossings":crossings,"seconds":start.elapsed().as_secs_f64()})
    );
}

// Standalone reference only. No Gibbs state, proposals or weights feed the windows.
fn direct(seed: u64) -> Result<(), Box<dyn std::error::Error>> {
    use cmc_rs::particle::{
        gibbs::GibbsEnsemble, CutoffTreatment, LennardJones, OrthorhombicCell,
        ParticleConfiguration, SimulationCell,
    };
    let l = 150.0_f64.cbrt();
    let config =
        ParticleConfiguration::new(lattice(4, l), vec![0; 4], OrthorhombicCell::new([l; 3])?)?;
    let potential = LennardJones::with_treatment(1., 1., 2.5, CutoffTreatment::ShiftedPotential)?;
    let mut state = GibbsEnsemble::new([config.clone(), config], potential, 1. / T, 0.45, 0.2)?;
    let mut rng = Rng::seed_from_u64(seed);
    let mut sums = [0.; 7];
    let mut flips = 0;
    let mut last = None;
    for step in 0..220_000 {
        state.translate(&mut rng);
        for _ in 0..8 {
            state.attempt_biased_transfer(std::num::NonZeroUsize::MIN, &mut rng);
        }
        state.attempt_volume_exchange(&mut rng);
        if step < 20_000 {
            continue;
        }
        let [a, b] = state.boxes();
        let n = a.len();
        let v = a.configuration().cell().volume();
        let w = b.configuration().cell().volume();
        assert!(n + b.len() == 8 && (v + w - 300.).abs() < 1e-9 && v.min(w) >= 125. - 1e-9);
        let x = n as f64 / v;
        let y = b.len() as f64 / w;
        if x != y && last.replace(x > y).is_some_and(|old| old != (x > y)) {
            flips += 1;
        }
        let side = if x >= y { v } else { w };
        for (s, t) in sums.iter_mut().zip([
            x.max(y),
            x.min(y),
            side.cbrt(),
            n as f64,
            v,
            x - y,
            f64::from(n == 0 || n == 8),
        ]) {
            *s += t;
        }
    }
    println!(
        "{}",
        json!({"seed":seed,"direct":sums.map(|x|x/200_000.),"flips":flips})
    );
    Ok(())
}

fn window_seed(g: usize, m: usize, bank: usize, i: usize, k: usize) -> u64 {
    let base = if m == 32 {
        2_100_000 + 1000 * g + 256 * bank
    } else {
        1_800_000 + 10000 * g + 200 * m + 200 * bank
    };
    (base + 8 * i + k) as u64
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let arg = args
        .next()
        .ok_or("expected group 0..7 [--confirm] or pilot")?;
    if arg == "coverage" {
        let i: u64 = args.next().ok_or("missing volume index")?.parse()?;
        if i >= 16 || args.next().is_some() {
            return Err("expected volume index 0..15".into());
        }
        let v = 125. + 695. * (i as f64 + 0.5) / 16.;
        for bank in 0..2 {
            for k in [0, 40, 100, 140, 147, 160, 175, 188] {
                window(2_200_000 + 10_000 * bank + 256 * i + k as u64, k, v);
            }
        }
        return Ok(());
    }
    let confirm = match args.next().as_deref() {
        None => false,
        Some("--confirm") if arg != "pilot" && args.next().is_none() => true,
        _ => return Err("invalid arguments".into()),
    };
    if arg == "pilot" {
        for k in [0, 40, 100, 140, 147, 160] {
            window(2_000_000 + k as u64, k, 225.);
        }
        return Ok(());
    }
    let g: usize = arg.parse()?;
    if g >= 8 {
        return Err("invalid group".into());
    }
    let grids: &[usize] = if confirm { &[32] } else { &[8, 16] };
    for &m in grids {
        for bank in 0..2 {
            for i in 0..m {
                let v = 125. + 50. * (i as f64 + 0.5) / m as f64;
                for k in 0..8 {
                    window(window_seed(g, m, bank, i, k), k, v);
                }
            }
        }
    }
    if !confirm {
        direct(1_900_000 + g as u64)?;
    }
    Ok(())
}

#[test]
fn disjoint_windows() {
    let mut seen = std::collections::BTreeSet::new();
    for g in 0..8 {
        for m in [8, 16, 32] {
            for b in 0..2 {
                for i in 0..m {
                    for k in 0..8 {
                        assert!(seen.insert(window_seed(g, m, b, i, k)));
                    }
                }
            }
        }
    }
    assert_eq!(seen.len(), 7168);
}

#[test]
fn shifted_images() {
    let rest = [[0.; 3]];
    assert_eq!(energy([2.5, 0., 0.], &rest, 6.), 0.);
    assert_eq!(energy([3., 0., 0.], &rest, 6.), 0.);
    assert!((energy([5., 0., 0.], &rest, 6.) - 0.016316891136).abs() < 1e-14);
    assert!((energy([1., 1., 0.], &rest, 6.) + 0.4375 - 0.016316891136).abs() < 1e-14);
}
