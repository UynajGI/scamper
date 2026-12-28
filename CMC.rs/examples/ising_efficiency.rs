use cmc_rs::{
    build_square, statistics::checked_statistical_efficiency, Algorithm, IsingModel,
    MetropolisCore, SWCore, SimulationPhase, StatisticalEfficiency, System, WolffCore,
};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde_json::{json, Value};
use std::time::Instant;

const CHAINS: usize = 8;
const TARGET_SE: f64 = 0.001;
const NAMES: [&str; 2] = ["energy_per_site", "abs_m_per_site"];

fn exact_4x4(beta: f64) -> [f64; 2] {
    let mut partition = 0.0;
    let mut moments = [0.0; 2];
    for bits in 0..=u16::MAX {
        let mut energy = 0;
        for site in 0..16 {
            for next in [4 * (site / 4) + (site + 1) % 4, (site + 4) % 16] {
                energy += if ((bits >> site) ^ (bits >> next)) & 1 == 0 {
                    -1
                } else {
                    1
                };
            }
        }
        let weight = (-beta * f64::from(energy)).exp();
        partition += weight;
        moments[0] += weight * f64::from(energy);
        moments[1] += weight * (2.0 * f64::from(bits.count_ones()) - 16.0).abs();
    }
    moments.map(|sum| sum / (16.0 * partition))
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

fn mean_se(xs: &[f64]) -> (f64, f64) {
    let avg = mean(xs);
    let ss = xs.iter().map(|x| (x - avg).powi(2)).sum::<f64>();
    (avg, (ss / (xs.len() * (xs.len() - 1)) as f64).sqrt())
}

#[derive(Clone, Copy)]
struct Condition {
    length: usize,
    beta: f64,
    seed: u64,
    warmup: usize,
    steps: usize,
}

struct Chain {
    values: [Vec<f64>; 2],
    warmup_s: f64,
    measurement_s: f64,
    flipped: usize,
}

impl Chain {
    fn efficiency(&self, obs: usize) -> Option<StatisticalEfficiency> {
        checked_statistical_efficiency(&self.values[obs], self.measurement_s)
    }
}

fn sample<A: Algorithm<IsingModel>>(
    cfg: Condition,
    chain: usize,
    mut kernel: A,
    cluster: fn(&A) -> usize,
) -> Chain {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(cfg.seed + chain as u64);
    let model = IsingModel::new(1.0);
    let mut system = System::new(build_square(cfg.length, cfg.length, true), 1, 1.0, cfg.beta);
    if chain % 2 == 1 {
        for spin in &mut system.spins {
            *spin = if rng.random::<bool>() { 1.0 } else { -1.0 };
        }
    }
    system.recompute_energy(&model);
    let n = system.n_sites() as f64;
    let start = Instant::now();
    for _ in 0..cfg.warmup {
        kernel.sweep_with_phase(
            &mut system,
            &model,
            &mut rng,
            SimulationPhase::Thermalization,
        );
    }
    let warmup_s = start.elapsed().as_secs_f64();
    let mut values = [Vec::with_capacity(cfg.steps), Vec::with_capacity(cfg.steps)];
    let mut flipped = 0;
    let start = Instant::now();
    for _ in 0..cfg.steps {
        kernel.sweep(&mut system, &model, &mut rng);
        flipped += cluster(&kernel);
        values[0].push(system.energy / n);
        values[1].push(system.spins.iter().sum::<f64>().abs() / n);
    }
    let measurement_s = start.elapsed().as_secs_f64();
    assert_eq!(system.energy_error(&model), 0.0);
    Chain {
        values,
        warmup_s,
        measurement_s,
        flipped,
    }
}

fn summarize(chains: &[Chain], obs: usize, reference: Option<f64>) -> Value {
    let means: Vec<_> = chains.iter().map(|c| mean(&c.values[obs])).collect();
    let (avg, se) = mean_se(&means);
    let (cold, cold_se) = mean_se(&means.iter().step_by(2).copied().collect::<Vec<_>>());
    let (hot, hot_se) = mean_se(&means.iter().skip(1).step_by(2).copied().collect::<Vec<_>>());
    let warm = chains.iter().map(|c| c.warmup_s).sum::<f64>();
    let measured = chains.iter().map(|c| c.measurement_s).sum::<f64>();
    let stats: Vec<_> = chains.iter().filter_map(|c| c.efficiency(obs)).collect();
    let complete = stats.len() == CHAINS;
    let ess = stats.iter().map(|s| s.effective_samples).sum::<f64>();
    // Bonferroni over 72 start comparisons and 18 enumeration checks, two-sided α=0.05.
    let separated = (hot - cold).abs() > 15.76 * hot_se.hypot(cold_se);
    let mismatch = reference.is_some_and(|target| (avg - target).abs() > 5.976 * se);
    let low_ess = stats.iter().any(|s| s.effective_samples < 32.0);
    let review = !complete || low_ess || separated || mismatch || se == 0.0;
    json!({"observable": NAMES[obs], "mean": avg, "se": se, "exact": reference,
        "cold_mean": cold, "hot_mean": hot, "separated": separated, "exact_mismatch": mismatch,
        "low_ess": low_ess, "degenerate_chains": CHAINS - stats.len(), "review": review,
        "ess": complete.then_some(ess), "ess_per_second": complete.then_some(ess / measured),
        "total_s": warm + measured, "target_se": TARGET_SE,
        "estimated_total_s_at_target": (!review).then(|| warm + measured * (se / TARGET_SE).powi(2))})
}

fn experiment<A: Algorithm<IsingModel> + Default>(
    cfg: Condition,
    exact: Option<[f64; 2]>,
    cluster: fn(&A) -> usize,
) {
    let name = A::default().name();
    let pilot = sample(
        Condition {
            steps: 512,
            warmup: 256,
            ..cfg
        },
        CHAINS,
        A::default(),
        cluster,
    );
    let pilot_tau = [0, 1].map(|i| {
        pilot
            .efficiency(i)
            .map(|s| s.integrated_autocorrelation_time)
    });
    let cfg = Condition {
        warmup: cfg
            .warmup
            .max((20.0 * pilot_tau.iter().flatten().copied().fold(0.0, f64::max)).ceil() as usize),
        ..cfg
    };
    let chains: Vec<_> = (0..CHAINS)
        .map(|i| sample(cfg, i, A::default(), cluster))
        .collect();
    let rows: Vec<_> = chains
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let observations = [0, 1].map(|k| {
                let stats = c.efficiency(k);
                json!({"observable": NAMES[k], "mean": mean(&c.values[k]),
                "tau_int": stats.map(|s| s.integrated_autocorrelation_time),
                "ess": stats.map(|s| s.effective_samples),
                "blocks": c.values[k].as_chunks::<64>().0.iter().map(|block| mean(block)).collect::<Vec<_>>()})
            });
            json!({"seed": cfg.seed + i as u64, "hot": i % 2 == 1, "warmup_s": c.warmup_s,
            "measurement_s": c.measurement_s, "observations": observations,
            "mean_cluster_size": (c.flipped > 0).then_some(c.flipped as f64 / cfg.steps as f64)})
        })
        .collect();
    let summary = [0, 1].map(|k| summarize(&chains, k, exact.map(|v| v[k])));
    println!(
        "{}",
        json!({"algorithm": name, "length": cfg.length, "beta": cfg.beta,
        "steps": cfg.steps, "warmup": cfg.warmup, "block_size": 64, "pilot_tau": pilot_tau,
        "pilot_seed": cfg.seed + CHAINS as u64, "chains": rows, "summary": summary})
    );
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let steps = args
        .get(1)
        .map_or(4096, |s| s.parse::<usize>().expect("invalid steps"));
    assert!(steps >= 64 && steps.is_multiple_of(64));
    if let [mode, _, size, temperature, algorithm, base_seed] = args.as_slice() {
        assert_eq!(mode, "single");
        let length = size.parse().expect("invalid length");
        assert!(matches!(length, 4 | 16 | 32 | 64));
        let beta = temperature.parse::<f64>().expect("invalid beta");
        assert!(beta.is_finite() && (0.0..=1.0).contains(&beta));
        if beta == 0.0 && algorithm == "metropolis" {
            eprintln!("Metropolis at beta=0 flips every spin per sweep and cannot sample energy or absolute magnetization");
            std::process::exit(2);
        }
        let seed = base_seed.parse().expect("invalid seed");
        assert!(seed <= u64::MAX - CHAINS as u64);
        let cfg = Condition {
            length,
            beta,
            seed,
            steps,
            warmup: (steps / 4).max(1024),
        };
        let exact = (length == 4).then(|| exact_4x4(beta));
        return match algorithm.as_str() {
            "metropolis" => experiment::<MetropolisCore>(cfg, exact, |_| 0),
            "wolff" => experiment::<WolffCore>(cfg, exact, WolffCore::last_cluster_size),
            "sw" => experiment::<SWCore>(cfg, exact, |_| 0),
            _ => panic!("expected metropolis, wolff or sw"),
        };
    }
    let lengths: &[usize] = match args.first().map(String::as_str) {
        None | Some("calibrate") => &[4],
        Some("full") => &[4, 16, 32, 64],
        _ => panic!("usage: ising_efficiency [calibrate|full] [steps] or single steps L beta algorithm seed"),
    };
    assert!(args.len() <= 2);
    for &length in lengths {
        for (t, beta) in [0.30, 0.5 * 2.0_f64.sqrt().ln_1p(), 0.55]
            .into_iter()
            .enumerate()
        {
            let exact = (length == 4).then(|| exact_4x4(beta));
            let seed = 0xc03_0000 + (length * 1000 + t * 100) as u64;
            let cfg = Condition {
                length,
                beta,
                seed,
                steps,
                warmup: 1024,
            };
            experiment::<MetropolisCore>(cfg, exact, |_| 0);
            experiment::<WolffCore>(
                Condition {
                    seed: seed + 10,
                    ..cfg
                },
                exact,
                WolffCore::last_cluster_size,
            );
            experiment::<SWCore>(
                Condition {
                    seed: seed + 20,
                    ..cfg
                },
                exact,
                |_| 0,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_kernels_match_independent_row_enumeration() {
        let beta = 0.4;
        let mut weight = 0.0;
        let mut exact = [0.0; 3];
        for state in 0_u16..=u16::MAX {
            let down = state.rotate_left(4);
            let right = ((state & 0x7777) << 1) | ((state & 0x8888) >> 3);
            let walls = (state ^ down).count_ones() + (state ^ right).count_ones();
            let e = f64::from(walls) / 8.0 - 2.0;
            let m = (f64::from(state.count_ones()) / 8.0 - 1.0).abs();
            let w = (-beta * 16.0 * e).exp();
            weight += w;
            for (sum, x) in exact.iter_mut().zip([e, m, e * e]) {
                *sum += w * x;
            }
        }
        let exact = exact.map(|v| v / weight);
        for (observed, expected) in exact_4x4(beta).into_iter().zip(exact) {
            assert!((observed - expected).abs() < 1e-12);
        }
        let mut cfg = Condition {
            length: 4,
            beta,
            seed: 7_310_000,
            warmup: 1024,
            steps: 8192,
        };
        for kernel in 0..3 {
            cfg.seed += 100;
            let mut results = [Vec::new(), Vec::new(), Vec::new()];
            for i in 0..16 {
                let chain = match kernel {
                    0 => sample::<MetropolisCore>(cfg, i, MetropolisCore::default(), |_| 0),
                    1 => sample(cfg, i, WolffCore::default(), WolffCore::last_cluster_size),
                    _ => sample(cfg, i, SWCore::default(), |_| 0),
                };
                let [e, m] = chain.values;
                results[0].push(mean(&e));
                results[1].push(mean(&m));
                results[2].push(e.iter().map(|x| x * x).sum::<f64>() / e.len() as f64);
            }
            for (series, expected) in results.iter().zip(exact) {
                let (value, se) = mean_se(series);
                assert!(
                    se > 0.0 && (value - expected).abs() < 6.0 * se,
                    "kernel={kernel}: {value} ± {se} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn enumeration_and_replay() {
        assert_eq!(exact_4x4(0.0), [0.0, 12870.0 / 65536.0]);
        let cfg = Condition {
            length: 4,
            beta: 0.44,
            seed: 17,
            steps: 256,
            warmup: 128,
        };
        let run = || sample(cfg, 1, WolffCore::new(), WolffCore::last_cluster_size);
        let a = run();
        let b = run();
        assert_eq!(a.values, b.values);
        assert_eq!(a.flipped, b.flipped);
        assert!((cfg.steps..=cfg.steps * 16).contains(&a.flipped));
    }
}
