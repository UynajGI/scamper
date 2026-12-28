//! Independent correlated fields for the ignored `correlated_crossing_free_shift` test.
//! Run in release with an empty output directory. A second invocation with
//! `--extend` after the directory writes three times as many independent
//! fields in `perc-extra/`. Use `--large` for the independent L=2048,4096 holdout.
//! `--fine` replays the holdout with eight subintervals per original interval.
//! Set PERC_SHIFT_DIR to the absolute base directory
//! and PERC_SHIFT_BATCH to initial, extra or pooled for the test. Rows contain
//! first horizontal crossing probability, then periodic S_max on the C04 grid.
use cmc_rs::{inverse_normal_cdf, CorrelatedFieldSpec, CorrelatedGaussianField};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Clone, Copy)]
struct Cohort {
    seed: u64,
    exponent: f64,
}

const ORIGINAL: Cohort = Cohort {
    seed: 0x1226_09a5_0000_0000,
    exponent: 1.5,
};
const INDEPENDENT: Cohort = Cohort {
    seed: 0x1227_0f15_0000_0000,
    exponent: 1.5,
};
const LOWER: Cohort = Cohort {
    seed: 0x1227_0f17_0125_0000,
    exponent: 1.25,
};
const UPPER: Cohort = Cohort {
    seed: 0x1227_0f17_0175_0000,
    exponent: 1.75,
};

// Negative component sizes at roots, i32::MAX for inactive sites.
fn root(tree: &mut [i32], mut v: usize) -> usize {
    while tree[v] >= 0 {
        let parent = tree[v] as usize;
        if tree[parent] >= 0 {
            tree[v] = tree[parent];
        }
        v = parent;
    }
    v
}

fn join(tree: &mut [i32], mut a: usize, b: usize) -> usize {
    if tree[b] == i32::MAX {
        return a;
    }
    let mut b = root(tree, b);
    if a != b {
        if tree[a] > tree[b] {
            std::mem::swap(&mut a, &mut b);
        }
        tree[a] += tree[b];
        tree[b] = a as i32;
    }
    a
}

fn grid<const K: usize>(subdivisions: usize) -> [f64; K] {
    assert_eq!(K, 110 * subdivisions + 1);
    std::array::from_fn(|i| {
        inverse_normal_cdf(1.0 - (0.30 + i as f64 / subdivisions as f64 * 0.004))
    })
}

fn sample<const K: usize>(
    side: usize,
    shard: usize,
    n: usize,
    cuts: &[f64; K],
    cohort: Cohort,
) -> Vec<(f64, [usize; K])> {
    let volume = side * side;
    let mut field = CorrelatedGaussianField::new(
        CorrelatedFieldSpec::new(&[side, side], cohort.exponent).unwrap(),
    )
    .unwrap();
    let seed = cohort.seed + (256 * side + shard) as u64;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut order: Vec<_> = (0..volume).collect();
    let mut torus = vec![i32::MAX; volume];
    // Virtual vertices connect the two open boundaries separately.
    let mut open = vec![i32::MAX; volume + 2];
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        field.sample(&mut rng);
        let z = field.values();
        order.sort_unstable_by(|&a, &b| z[b].total_cmp(&z[a]));
        torus.fill(i32::MAX);
        open.fill(i32::MAX);
        open[volume..].fill(-1);
        let mut crossing = None;
        let mut largest = 0;
        let mut sizes = [0; K];
        let mut k = 0;
        for &v in &order {
            while k < cuts.len() && z[v] <= cuts[k] {
                sizes[k] = largest;
                k += 1;
            }
            if k == cuts.len() && crossing.is_some() {
                break;
            }
            let x = v % side;
            let neighbors = [
                (if x == 0 { v + side - 1 } else { v - 1 }, x != 0),
                (
                    if x + 1 == side { v + 1 - side } else { v + 1 },
                    x + 1 != side,
                ),
                ((v + volume - side) % volume, v >= side),
                ((v + side) % volume, v + side < volume),
            ];
            torus[v] = -1;
            let mut a = v;
            for (u, _) in neighbors {
                a = join(&mut torus, a, u);
            }
            largest = largest.max((-torus[a]) as usize);
            if crossing.is_none() {
                open[v] = -1;
                let mut b = v;
                for (u, interior) in neighbors {
                    if interior {
                        b = join(&mut open, b, u);
                    }
                }
                if x == 0 {
                    b = join(&mut open, b, volume);
                }
                if x + 1 == side {
                    join(&mut open, b, volume + 1);
                }
                if root(&mut open, volume) == root(&mut open, volume + 1) {
                    crossing = Some(probability(z[v]));
                }
            }
        }
        sizes[k..].fill(largest);
        rows.push((crossing.unwrap(), sizes));
    }
    rows
}

fn probability(value: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..52 {
        let mid = (lo + hi) * 0.5;
        if value > inverse_normal_cdf(1.0 - mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

fn lift(tree: &[i32], dx: &[i32], mut v: usize) -> (usize, i32) {
    let mut x = 0;
    while tree[v] >= 0 {
        x += dx[v];
        v = tree[v] as usize;
    }
    (v, x)
}

fn winding_edge(tree: &mut [i32], dx: &mut [i32], v: usize, u: usize, step: i32) -> bool {
    if tree[u] == i32::MAX {
        return false;
    }
    let (a, x) = lift(tree, dx, v);
    let (b, y) = lift(tree, dx, u);
    let shift = x + step - y;
    if a == b {
        return shift != 0;
    }
    if tree[a] <= tree[b] {
        tree[a] += tree[b];
        tree[b] = a as i32;
        dx[b] = shift;
    } else {
        tree[b] += tree[a];
        tree[a] = b as i32;
        dx[a] = -shift;
    }
    false
}

fn thresholds(side: usize, shard: usize, n: usize, cohort: Cohort) -> Vec<(f64, f64)> {
    let size = side * side;
    let mut field = CorrelatedGaussianField::new(
        CorrelatedFieldSpec::new(&[side, side], cohort.exponent).expect("registered side"),
    )
    .expect("field allocation");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(cohort.seed + (256 * side + shard) as u64);
    let mut order: Vec<_> = (0..size).collect();
    let mut torus = vec![i32::MAX; size];
    let mut dx = vec![0; size];
    let mut open = vec![i32::MAX; size];
    let mut touched = vec![0u8; size];
    let mut result = Vec::with_capacity(n);
    for _ in 0..n {
        field.sample(&mut rng);
        let z = field.values();
        order.sort_unstable_by(|&a, &b| z[b].total_cmp(&z[a]));
        torus.fill(i32::MAX);
        open.fill(i32::MAX);
        let mut crossing = None;
        let mut wrapping = None;
        for &v in &order {
            let x = v % side;
            torus[v] = -1;
            open[v] = -1;
            let mut component = v;
            let mut mask = u8::from(x == 0) | (u8::from(x + 1 == side) << 1);
            for (u, step, interior) in [
                (v - x + (x + side - 1) % side, -1, x != 0),
                (v - x + (x + 1) % side, 1, x + 1 != side),
                ((v + size - side) % size, 0, v >= side),
                ((v + side) % size, 0, v + side < size),
            ] {
                if wrapping.is_none() && winding_edge(&mut torus, &mut dx, v, u, step) {
                    wrapping = Some(probability(z[v]));
                }
                if crossing.is_none() && interior && open[u] != i32::MAX {
                    let r = root(&mut open, u);
                    if r != component {
                        mask |= touched[r];
                        component = join(&mut open, component, r);
                    }
                }
            }
            touched[component] = mask;
            if crossing.is_none() && mask == 3 {
                crossing = Some(probability(z[v]));
            }
            if let (Some(p), Some(q)) = (crossing, wrapping) {
                result.push((p, q));
                break;
            }
        }
    }
    result
}

fn paired(dir: &Path, side: usize, pooled: bool) -> std::io::Result<()> {
    let count = match side {
        512 => 1024,
        1024 => 384,
        _ => 2048,
    };
    std::fs::create_dir_all(dir)?;
    let mut out = BufWriter::new(std::fs::File::create_new(
        dir.join(format!("paired-{side}.csv")),
    )?);
    let cohort = if pooled { ORIGINAL } else { INDEPENDENT };
    let jobs: Vec<_> = (0..16)
        .map(|i| {
            let n = if pooled {
                count / 2 * if i < 8 { 1 } else { 3 }
            } else {
                count
            };
            (
                n,
                std::thread::spawn(move || thresholds(side, i, n, cohort)),
            )
        })
        .collect();
    for (expected, job) in jobs {
        let rows = job
            .join()
            .map_err(|_| std::io::Error::other("paired worker failed"))?;
        if rows.len() != expected {
            return Err(std::io::Error::other("missing spanning event"));
        }
        for (p, q) in rows {
            writeln!(out, "{p},{q}")?;
        }
    }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_mean_replays_every_mode_draw() {
        for side in [8, 16, 32, 64, 128] {
            let mut field =
                CorrelatedGaussianField::new(CorrelatedFieldSpec::new(&[side, side], 1.5).unwrap())
                    .unwrap();
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(25);
            let mut replay = rng.clone();
            let mut sigma = None;
            for _ in 0..12 {
                field.sample(&mut rng);
                let mean = field.values().iter().sum::<f64>() / (side * side) as f64;
                let z = mean_draw(&mut replay, side);
                let scale = *sigma.get_or_insert(mean / z);
                assert!((mean - scale * z).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn winding_requires_a_noncontractible_horizontal_cycle() {
        for (sites, expected) in [
            (vec![0, 3, 4, 7], false),
            (vec![1, 5, 9, 13], false),
            (vec![0, 1, 5, 6, 10, 11], false),
            (vec![0, 1, 2, 3], true),
            (vec![0, 1, 5, 6, 10, 11, 15, 12], true),
        ] {
            let mut tree = vec![i32::MAX; 16];
            let mut dx = vec![0; 16];
            let mut wraps = false;
            for v in sites {
                tree[v] = -1;
                for (u, delta) in [
                    (v / 4 * 4 + (v + 1) % 4, 1),
                    (v / 4 * 4 + (v + 3) % 4, -1),
                    ((v + 4) % 16, 0),
                    ((v + 12) % 16, 0),
                ] {
                    wraps |= winding_edge(&mut tree, &mut dx, v, u, delta);
                }
            }
            assert_eq!(wraps, expected);
        }
    }

    #[test]
    fn replay_matches_virtual_boundary_crossings() {
        for side in [8, 16, 32] {
            let old = sample(side, 2, 64, &grid::<111>(1), INDEPENDENT);
            let new = thresholds(side, 2, 64, INDEPENDENT);
            assert_eq!(old.len(), new.len());
            assert!(old.iter().zip(&new).all(|(a, b)| a.0 == b.0));
        }
    }

    #[test]
    fn exponent_and_seed_each_affect_fields() {
        let cuts = grid::<111>(1);
        let lower = sample(16, 0, 8, &cuts, LOWER);
        let same_seed = Cohort {
            seed: LOWER.seed,
            ..UPPER
        };
        assert_ne!(lower, sample(16, 0, 8, &cuts, same_seed));
        assert_ne!(
            sample(16, 0, 8, &cuts, UPPER),
            sample(16, 0, 8, &cuts, same_seed)
        );
        assert_eq!(lower, sample(16, 0, 8, &cuts, LOWER));
    }

    #[test]
    fn refinement_preserves_fields_and_every_original_grid_point() {
        for side in [8, 16, 32] {
            let coarse = sample(side, 2, 32, &grid::<111>(1), ORIGINAL);
            let fine = sample(side, 2, 32, &grid::<881>(8), ORIGINAL);
            for ((p, a), (q, b)) in coarse.iter().zip(&fine) {
                assert_eq!(p, q);
                assert!(a.iter().eq(b.iter().step_by(8)));
                assert!(b.is_sorted());
            }
        }
    }
}

fn mean_draw(rng: &mut Xoshiro256PlusPlus, side: usize) -> f64 {
    use rand::{Rng, RngExt};
    let u = 1.0 - rng.random::<f64>();
    let v = rng.random::<f64>();
    // Four self-conjugate modes each consume two uniforms for one real draw.
    for _ in 2..side * side + 4 {
        rng.next_u64();
    }
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

fn replay_means(dir: &Path, side: usize) -> std::io::Result<()> {
    let large = side > 1024;
    let shards = if large { 24 } else { 16 };
    let count = match side {
        512 => 1024,
        1024 => 384,
        2048 => 128,
        4096 => 64,
        _ => 2048,
    };
    let mut out = BufWriter::new(std::fs::File::create_new(
        dir.join(format!("means-{side}.csv")),
    )?);
    for (bank, cohort) in [ORIGINAL, INDEPENDENT].into_iter().enumerate() {
        if large && bank != 0 {
            break;
        }
        let first = sample(side, 0, 1, &grid::<111>(1), cohort)[0].0;
        for shard in 0..shards {
            let mut rng =
                Xoshiro256PlusPlus::seed_from_u64(cohort.seed + (256 * side + shard) as u64);
            let n = if !large && bank == 0 {
                count / 2 * if shard < 8 { 1 } else { 3 }
            } else {
                count
            };
            for _ in 0..n {
                writeln!(out, "{bank},{first},{}", mean_draw(&mut rng, side))?;
            }
        }
    }
    out.flush()
}

fn main() -> std::io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let invalid = || {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "expected --threshold or --probability with numeric stdin, or directory and optional --extend, --large, --fine, --fine-pooled L, --independent L, --paired L, --paired-pooled L, --means L, --a125 L or --a175 L",
        )
    };
    let base = args.next().ok_or_else(invalid)?;
    if base == "--threshold" || base == "--probability" {
        if args.next().is_some() {
            return Err(invalid());
        }
        let mut out = BufWriter::new(std::io::stdout().lock());
        for line in std::io::stdin().lines() {
            let x = line?.parse::<f64>().map_err(|_| invalid())?;
            if !x.is_finite() {
                return Err(invalid());
            }
            let y = if base == "--threshold" {
                inverse_normal_cdf(1.0 - x)
            } else {
                probability(x)
            };
            if !y.is_finite() {
                return Err(invalid());
            }
            writeln!(out, "{y}")?;
        }
        return out.flush();
    }
    let base = Path::new(&base);
    let original = &[8, 16, 32, 64, 128, 256, 512, 1024][..];
    let (dir, sides, first, shards, factor) = match (args.next(), args.next()) {
        (None, None) => (base.to_owned(), original, 0, 8, 1),
        (Some(flag), Some(size)) if flag == "--means" && args.next().is_none() => {
            let side = size
                .to_str()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|l| l.is_power_of_two() && (32..=4096).contains(l))
                .ok_or_else(invalid)?;
            return replay_means(base, side);
        }
        (Some(flag), None) if flag == "--extend" => (base.join("perc-extra"), original, 8, 8, 3),
        (Some(flag), None) if flag == "--large" => (base.to_owned(), &[2048, 4096][..], 0, 24, 1),
        (Some(flag), None) if flag == "--fine" => {
            return run(base, &[2048, 4096], 0, 24, 1, grid::<881>(8), ORIGINAL);
        }
        (Some(flag), Some(size))
            if (flag == "--fine-pooled"
                || flag == "--independent"
                || flag == "--paired"
                || flag == "--paired-pooled"
                || flag == "--a125"
                || flag == "--a175")
                && args.next().is_none() =>
        {
            let side = size
                .to_str()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|s| original[2..].contains(s))
                .ok_or_else(invalid)?;
            if flag == "--paired" {
                return paired(base, side, false);
            }
            if flag == "--paired-pooled" {
                return paired(&base.join("pooled"), side, true);
            }
            if flag == "--a125" || flag == "--a175" {
                let (folder, cohort) = if flag == "--a125" {
                    ("a125", LOWER)
                } else {
                    ("a175", UPPER)
                };
                return run(
                    &base.join(folder),
                    &[side],
                    0,
                    16,
                    4,
                    grid::<881>(8),
                    cohort,
                );
            }
            if flag == "--independent" {
                return run(base, &[side], 0, 16, 4, grid::<881>(8), INDEPENDENT);
            }
            return std::thread::scope(|scope| {
                let extra = scope.spawn(|| {
                    run(
                        &base.join("perc-extra"),
                        &[side],
                        8,
                        8,
                        3,
                        grid::<881>(8),
                        ORIGINAL,
                    )
                });
                let initial = run(base, &[side], 0, 8, 1, grid::<881>(8), ORIGINAL);
                extra
                    .join()
                    .map_err(|_| std::io::Error::other("extra worker failed"))??;
                initial
            });
        }
        _ => return Err(invalid()),
    };
    run(&dir, sides, first, shards, factor, grid::<111>(1), ORIGINAL)
}

fn run<const K: usize>(
    dir: &Path,
    sides: &[usize],
    first: usize,
    shards: usize,
    factor: usize,
    cuts: [f64; K],
    cohort: Cohort,
) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let start = std::time::Instant::now();
    for &side in sides {
        let n = match side {
            512 => 4096,
            1024 | 4096 => 1536,
            2048 => 3072,
            _ => 8192,
        };
        let n = n * factor;
        let file = std::fs::File::create_new(dir.join(format!("perc-{side}.csv")))?;
        let mut out = BufWriter::new(file);
        let jobs: Vec<_> = (first..first + shards)
            .map(|s| std::thread::spawn(move || sample(side, s, n / shards, &cuts, cohort)))
            .collect();
        for job in jobs {
            for (p, sizes) in job
                .join()
                .map_err(|_| std::io::Error::other("field worker failed"))?
            {
                write!(out, "{p}")?;
                for m in sizes {
                    write!(out, ",{m}")?;
                }
                writeln!(out)?;
            }
        }
        out.flush()?;
        eprintln!("L={side} N={n} elapsed={:?}", start.elapsed());
    }
    Ok(())
}
