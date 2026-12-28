//! Weighted first passages in a fixed-temperature two-box ensemble.
mod gibbs_common;
use cmc_rs::particle::ParticleError;
use gibbs_common::{initial, snapshot, sweep, State};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde_json::json;
#[derive(Clone, Copy, PartialEq)]
enum Coordinate {
    Fixed,
    Ranked,
    Gap,
}

impl Coordinate {
    fn score(self, path: &Path, dense: usize) -> f64 {
        match self {
            Self::Gap => gap(&path.state, dense),
            Self::Fixed | Self::Ranked => excess(path, dense),
        }
    }

    fn steps(self) -> usize {
        match self {
            Self::Gap => 16,
            Self::Fixed | Self::Ranked => 64,
        }
    }
}

const COPIES: usize = 4;
const BINS: usize = 21;
const WARMUP: usize = 32768;

fn advance(state: &mut State, seed: u64, steps: usize) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    for _ in 0..steps {
        sweep(state, &mut rng);
    }
}

fn replay(
    mut state: State,
    seeds: &[u64],
    steps: usize,
) -> Result<Vec<[(usize, f64); 2]>, ParticleError> {
    let mut trace = vec![snapshot(&state)];
    for &seed in seeds {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        for _ in 0..steps {
            sweep(&mut state, &mut rng);
            let point = snapshot(&state);
            assert_eq!(point[0].0 + point[1].0, 152);
            assert!((point[0].1 + point[1].1 - 760.).abs() < 1e-9);
            trace.push(point);
        }
        for system in state.boxes() {
            system.validate(state.potential())?;
        }
    }
    Ok(trace)
}

fn systematic(weights: &[f64], slots: &mut [usize], rng: &mut Xoshiro256PlusPlus) -> f64 {
    let weight = weights.iter().sum::<f64>() / slots.len() as f64;
    assert!(weight > 0. && weight.is_finite());
    let offset = rng.random::<f64>();
    let mut i = 0;
    let mut cumulative = weights[0];
    for (j, slot) in slots.iter_mut().enumerate() {
        let position = (j as f64 + offset) * weight;
        while cumulative <= position && i + 1 < weights.len() {
            i += 1;
            cumulative += weights[i];
        }
        *slot = i;
    }
    weight
}

#[derive(Clone)]
struct Path {
    state: State,
    seeds: Vec<u64>,
    weight: f64,
}

fn gap(state: &State, dense: usize) -> f64 {
    let p = snapshot(state);
    p[dense].0 as f64 / p[dense].1 - p[1 - dense].0 as f64 / p[1 - dense].1
}

fn excess(path: &Path, dense: usize) -> f64 {
    let (n, v) = snapshot(&path.state)[dense];
    n as f64 - 0.2 * v
}

fn stratum(rank: usize) -> usize {
    [1, 2, 4, 8, 14].partition_point(|&edge| edge <= rank)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let seed: u64 = args.next().ok_or("missing seed")?.parse()?;
    let blocks: usize = args.next().ok_or("missing blocks")?.parse()?;
    let mode = match args.next().as_deref() {
        None => Coordinate::Fixed,
        Some("--ranked") => Coordinate::Ranked,
        Some("--gap") => Coordinate::Gap,
        _ => return Err("unknown path coordinate".into()),
    };
    if !(1..=4096).contains(&blocks) || args.next().is_some() {
        return Err("expected SEED BLOCKS (1..4096) [--ranked|--gap]".into());
    }
    let ranked = mode != Coordinate::Fixed;
    let steps = mode.steps();
    let dense = (seed % 2) as usize;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut start = initial(dense)?;
    let warm_seed: u64 = rng.random();
    advance(&mut start, warm_seed, WARMUP);
    if gap(&start, dense) < 0.3 {
        return Err("warmup did not end in source basin".into());
    }
    let mut paths = vec![
        Path {
            state: start.clone(),
            seeds: vec![],
            weight: 1. / COPIES as f64
        };
        COPIES
    ];
    let mut absorbed = 0.;
    let mut minimum = gap(&start, dense);
    let mut hits = 0;
    let mut sweeps = 0;
    for block in 1..=blocks {
        let mut bins: [Vec<Path>; BINS] = std::array::from_fn(|_| Vec::new());
        let mut survivors = Vec::with_capacity(paths.len());
        for mut path in paths.drain(..) {
            let stream = rng.random();
            path.seeds.push(stream);
            advance(&mut path.state, stream, steps);
            sweeps += steps;
            let delta = gap(&path.state, dense);
            minimum = minimum.min(delta);
            if delta <= -0.3 {
                if hits == 0 {
                    let trace = replay(start.clone(), &path.seeds, steps)?;
                    assert_eq!(trace.last().unwrap(), &snapshot(&path.state));
                    println!(
                        "{}",
                        json!({"trace":trace,"streams":path.seeds,"weight":path.weight,"block":block,"warm_seed":warm_seed})
                    );
                }
                absorbed += path.weight;
                hits += 1;
                continue;
            }
            survivors.push(path);
        }
        if ranked {
            survivors.sort_by(|a, b| mode.score(a, dense).total_cmp(&mode.score(b, dense)));
        }
        for (rank, path) in survivors.into_iter().enumerate() {
            let bin = if ranked {
                stratum(rank)
            } else {
                (((excess(&path, dense) + 64.) / 8.) as usize).min(BINS - 1)
            };
            bins[bin].push(path);
        }
        for bin in bins.iter().filter(|b| !b.is_empty()) {
            let weights: Vec<_> = bin.iter().map(|p| p.weight).collect();
            let mut slots = [0; COPIES];
            let weight = systematic(&weights, &mut slots, &mut rng);
            for i in slots {
                let mut p = bin[i].clone();
                p.weight = weight;
                paths.push(p);
            }
        }
        let mass = absorbed + paths.iter().map(|p| p.weight).sum::<f64>();
        assert!((mass - 1.).abs() < 1e-10);
        println!(
            "{}",
            json!({"seed":seed,"ranked":ranked,"block":block,"block_size":steps,"warmup":WARMUP,"dense":dense,"live":paths.len(),"sweeps":sweeps,"minimum_gap":minimum,"absorbed":absorbed,"hits":hits,"mass":mass})
        );
        if paths.is_empty() {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_resampling_conserves_mass_and_unbiased_selection() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1827);
        let mut frequencies = [0_usize; 3];
        for _ in 0..8192 {
            let mut slots = vec![0; 4];
            let mass = systematic(&[0.125, 0.25, 0.625], &mut slots, &mut rng);
            assert_eq!(mass, 0.25);
            for slot in slots {
                frequencies[slot] += 1;
            }
        }
        for (n, expected) in frequencies.into_iter().zip([4096, 8192, 20480]) {
            assert!(n.abs_diff(expected) < 256);
        }
    }

    #[test]
    fn gap_order_tracks_the_original_dense_box() {
        let state = initial(0).unwrap();
        let path = Path {
            state,
            seeds: vec![],
            weight: 1.,
        };
        assert_eq!(
            Coordinate::Gap.score(&path, 0),
            -Coordinate::Gap.score(&path, 1)
        );
        assert!(Coordinate::Gap.score(&path, 0) > 0.5);
        assert_eq!(Coordinate::Gap.steps(), 16);
        assert_eq!(Coordinate::Ranked.steps(), 64);
    }

    #[test]
    fn frontier_strata_keep_both_tails() {
        let counts = (0..24).fold([0; 6], |mut totals, rank| {
            totals[stratum(rank)] += 1;
            totals
        });
        assert_eq!(counts, [1, 1, 2, 4, 6, 10]);
    }

    #[test]
    fn replay_recovers_an_actual_fixed_temperature_path() {
        let state = initial(0).unwrap();
        let mut advanced = state.clone();
        for seed in [1, 2, 3] {
            advance(&mut advanced, seed, 16);
        }
        let trajectory = replay(state, &[1, 2, 3], 16).unwrap();
        assert_eq!(trajectory.len(), 49);
        assert_eq!(trajectory.last().unwrap(), &snapshot(&advanced));
    }
}
