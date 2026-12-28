use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus as Rng;
use serde_json::json;

const M: usize = 24;

type Point = [f64; 3];
const LINKS: [(usize, usize); 12] = [
    (0, 0),
    (0, 40),
    (0, 100),
    (0, 140),
    (0, 147),
    (0, 160),
    (0, 175),
    (0, 188),
    (1, 160),
    (1, 175),
    (1, 188),
    (2, 188),
];

#[inline]
fn pair(r2: f64, stage: usize) -> f64 {
    if r2 >= 6.25 || stage == 0 {
        return 0.;
    }
    let sigma2 = (stage as f64 / M as f64).powi(2);
    let x = (sigma2 / r2).powi(3);
    let c = (sigma2 / 6.25).powi(3);
    4. * (x * (x - 1.) - c * (c - 1.))
}

fn interaction(points: &[Point], i: usize, p: Point, stage: usize, l: f64) -> f64 {
    let mut sum = 0.;
    for (j, q) in points.iter().enumerate() {
        if i == j {
            continue;
        }
        let mut r2 = 0.;
        for a in 0..3 {
            let d = (p[a] - q[a]).abs();
            r2 += d.min(l - d).powi(2);
        }
        let level = if i == 0 || j == 0 { stage } else { M };
        sum += pair(r2, level);
    }
    sum
}

fn run(index: usize, mobile: bool) {
    let block = if mobile { 1_000_000 } else { 200_000 };
    let freeze = if mobile { 14 } else { 12 };
    let bank = index / 12;
    let (i, k) = LINKS[index % 12];
    let seed = (2_300_000 + usize::from(mobile) * 100_000 + 10_000 * bank + 256 * i + k) as u64;
    let v = 125. + 695. * (i as f64 + 0.5) / 16.;
    let l = v.cbrt();
    let mut rng = Rng::seed_from_u64(seed);
    let d = (1usize..).find(|n| n.pow(3) > k).unwrap();
    let mut x: Vec<_> = (0..=k)
        .map(|a| [a % d, a / d % d, a / d / d].map(|b| (b as f64 + 0.5) * l / d as f64))
        .collect();
    let mut j: usize = 0;
    let mut bias = [0.; M + 1];
    let mut hist = [[0u32; M + 1]; 20];
    let mut edges = [[0u32; 2]; M];
    let mut last = None;
    let mut passages = [0u32; 2];
    let mut start = 0;
    for t in 0..(freeze + 20) * block {
        if t == freeze * block {
            start = j;
        }
        let old = j;
        match rng.random_range(0..10) {
            a if a < (if mobile { 2 } else { 3 }) && (!mobile || t >= block) => {
                let next = if rng.random() {
                    j.saturating_sub(1)
                } else {
                    (j + 1).min(M)
                };
                if next != j {
                    let delta = interaction(&x, 0, x[0], next, l) - interaction(&x, 0, x[0], j, l);
                    if rng.random::<f64>().ln() < bias[next] - bias[j] - delta / 0.91 {
                        j = next;
                    }
                }
            }
            3 if j == M => x.swap(0, rng.random_range(0..=k)),
            _ => {
                let a = if if mobile {
                    rng.random_bool(0.2)
                } else {
                    j == 0 && rng.random_bool(0.1)
                } {
                    0
                } else {
                    rng.random_range(0..=k)
                };
                let y = if a == 0 && j == 0 {
                    [(); 3].map(|_| l * rng.random::<f64>())
                } else {
                    let width = if (k as f64 / v) > 0.95 { 0.075 } else { 0.2 };
                    x[a].map(|r| (r + rng.random_range(-width..width)).rem_euclid(l))
                };
                let delta = interaction(&x, a, y, j, l) - interaction(&x, a, x[a], j, l);
                if rng.random::<f64>().ln() < -delta / 0.91 {
                    x[a] = y;
                }
            }
        }
        let epoch = t / block;
        if mobile && (1..13).contains(&epoch) {
            bias[j] -= 0.01 * 0.65f64.powi(epoch as i32 - 1);
        } else if !mobile && epoch < 11 {
            bias[j] -= 0.25 * 0.5f64.powi(epoch as i32);
        }
        if t < freeze * block {
            continue;
        }
        hist[epoch - freeze][j] += 1;
        if old != j {
            edges[old.min(j)][usize::from(j < old)] += 1;
        }
        if j == 0 || j == M {
            if last.is_some_and(|a| a != j) {
                passages[usize::from(j == 0)] += 1;
            }
            last = Some(j);
        }
    }
    println!(
        "{}",
        json!({"seed":seed,"k":k,"v":v,"bank":bank,"bias":bias,"hist":hist,"edges":edges,"passages":passages,"start":start,"end":j})
    );
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mobile = args.get(1).is_some_and(|s| s == "--mobile");
    if args.len() == 1 + usize::from(mobile) {
        if let Ok(i @ 0..=23) = args[0].parse::<usize>() {
            run(i, mobile);
            return;
        }
    }
    eprintln!("expected a window index 0..23 [--mobile]");
    std::process::exit(2);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn endpoints_and_shift() {
        assert_eq!(pair(0., 0), 0.);
        for j in 0..=M {
            assert_eq!(pair(6.25, j), 0.);
        }
        assert!((pair(1., M) - 0.016316891136).abs() < 1e-14);
        assert!((pair(2., M) + 0.4375 - 0.016316891136).abs() < 1e-14);
    }

    #[test]
    fn physical_and_ghost_deltas_match_full_energy() {
        let mut x = vec![[0.; 3], [1.1, 0., 0.], [4.95, 1.1, 0.]];
        for j in [0, M / 2, M] {
            for i in 0..3 {
                let total =
                    |x: &[Point]| (0..3).map(|k| interaction(x, k, x[k], j, 5.)).sum::<f64>() / 2.;
                let mut y = x.clone();
                y[i][2] += 0.1;
                let diff = interaction(&x, i, y[i], j, 5.) - interaction(&x, i, x[i], j, 5.);
                assert!((total(&y) - total(&x) - diff).abs() < 1e-10);
                x = y;
            }
        }
    }
}
