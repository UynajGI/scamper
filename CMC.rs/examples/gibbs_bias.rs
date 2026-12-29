//! Fixed-temperature sampling with a frozen symmetric bias on the density difference.
#[path = "gibbs_common/bias.rs"]
mod bias;
mod gibbs_common;
use bias::*;
use gibbs_common::{initial, snapshot, sweep};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let seed: u64 = args.next().ok_or("missing seed")?.parse()?;
    let mode = args.next().ok_or("expected --pilot or frozen bias file")?;
    let (steps, probe) = match args.next() {
        Some(_) if mode == "--pilot" => return Err("pilot uses a fixed schedule".into()),
        Some(n) if n == "--probe" => (131072, true),
        Some(n) => (n.parse::<usize>()?, false),
        None => (131072, false),
    };
    if args.next().is_some() || steps < 2 || steps.checked_add(32768).is_none() {
        return Err("expected SEED BIAS_FILE [STEPS|--probe] or SEED --pilot".into());
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut state = initial((seed % 2) as usize)?;
    if mode == "--pilot" {
        for _ in 0..4096 {
            sweep(&mut state, &mut rng);
        }
        let mut bias = [0.; K];
        for rate in [
            0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625,
        ] {
            let mut hist = [0; K];
            for _ in 0..8192 {
                biased_sweep(&mut state, &bias, &mut rng);
                let (i, t) = coordinate(&state);
                hist[i + usize::from(t >= 0.5)] += 1;
                bias[i] -= (1. - t) * rate;
                bias[i + 1] -= t * rate;
            }
            let low = bias.iter().copied().fold(f64::INFINITY, f64::min);
            for b in &mut bias {
                *b -= low;
            }
            println!(
                "{}",
                json!({"seed":seed,"rate":rate,"hist":hist,"bias":bias})
            );
        }
    } else {
        let bias: Bias = serde_json::from_str(&std::fs::read_to_string(mode)?)?;
        if !bias.contains(&0.) || bias.iter().any(|&b| !(0.0..=64.0).contains(&b)) {
            return Err("invalid frozen bias".into());
        }
        let mut selector = rng.clone();
        selector.jump();
        let mut probe_rng = selector.clone();
        probe_rng.jump();
        let mut header = json!({"seed":seed,"bias":bias,"warmup":32768,"steps":steps});
        if probe {
            header["probe_stride"] = json!(8);
        }
        println!("{header}");
        for step in 0..(32768 + steps) {
            biased_sweep(&mut state, &bias, &mut rng);
            if step < 32768 {
                continue;
            }
            if probe {
                if (step - 32768).is_multiple_of(8) {
                    let mut trial = state.clone();
                    sweep(&mut trial, &mut probe_rng);
                    println!(
                        "{}",
                        json!([step - 32768, snapshot(&state), snapshot(&trial)])
                    );
                }
                continue;
            }
            let u = selector.random::<f64>();
            let keep = u < retention(value(&state, &bias));
            println!("{}", json!([step - 32768, snapshot(&state), u, keep]));
        }
    }
    for system in state.boxes() {
        system.validate(state.potential())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrected_proposals_and_retained_measure() {
        let law = [0.1_f64, 0.4, 0.5];
        let bias = [3.0_f64, 0.25, 0.];
        for i in 0..3 {
            let pi = law[i] * bias[i].exp();
            assert!((pi * retention(bias[i]) - law[i]).abs() < 1e-14);
            for j in 0..3 {
                let flow = |a: usize, b: usize| {
                    law[a]
                        * bias[a].exp()
                        * (law[b] / law[a]).min(1.)
                        * correction(bias[a], bias[b])
                };
                assert!((flow(i, j) - flow(j, i)).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn single_particle_joint_distribution_before_and_after_selection() {
        use cmc_rs::particle::{
            gibbs::GibbsEnsemble, LennardJones, OrthorhombicCell, ParticleConfiguration,
        };

        let cell = OrthorhombicCell::new([5_f64.cbrt(); 3]).unwrap();
        let boxes = [
            ParticleConfiguration::new(vec![[0.; 3]], vec![0], cell.clone()).unwrap(),
            ParticleConfiguration::new(vec![], vec![], cell).unwrap(),
        ];
        let mut state =
            GibbsEnsemble::new(boxes, LennardJones::new(1., 1., 0.5).unwrap(), 1., 0.2, 1.8)
                .unwrap();
        let bias = std::array::from_fn(|i| 0.1 * i as f64);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1300412);
        let mut selector = rng.clone();
        selector.jump();
        let mut counts = [[0_usize; 4]; 2];
        for step in 0..102_048 {
            biased_sweep(&mut state, &bias, &mut rng);
            if step < 2048 {
                continue;
            }
            let [(n, v), _] = snapshot(&state);
            let bin = 2 * n + usize::from(v > 5.);
            counts[0][bin] += 1;
            if selector.random::<f64>() < retention(value(&state, &bias)) {
                counts[1][bin] += 1;
            }
        }
        // The occupied volume has density v/40 on [1,9]. Either box is equally likely.
        let mut biased = [0.; 2];
        for i in 0..80000 {
            let v = 1. + (i as f64 + 0.5) / 10000.;
            biased[usize::from(v > 5.)] += v * (5. / v).min(3.).exp();
        }
        let small = biased[0] / (2. * (biased[0] + biased[1]));
        for (bins, p) in counts.into_iter().zip([small, 0.15]) {
            let total = bins.iter().sum::<usize>() as f64;
            assert!(total > 15000.);
            for (observed, expected) in bins.into_iter().zip([0.5 - p, p, p, 0.5 - p]) {
                assert!((observed as f64 / total - expected).abs() < 0.018);
            }
        }
    }

    #[test]
    fn zero_bias_preserves_original_rng_and_state() {
        let mut x = initial(0).unwrap();
        let mut y = x.clone();
        let mut a = Xoshiro256PlusPlus::seed_from_u64(2468);
        let mut b = a.clone();
        for _ in 0..64 {
            sweep(&mut x, &mut a);
            biased_sweep(&mut y, &[0.; K], &mut b);
            assert_eq!(snapshot(&x), snapshot(&y));
        }
        assert_eq!(a.random::<u64>(), b.random::<u64>());
    }
}
