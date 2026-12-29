#[path = "gibbs_common/bias.rs"]
mod bias;
mod gibbs_common;
use bias::{biased_sweep, retention, value, Bias, K};
use cmc_rs::particle::{ParticleConfiguration, ParticleError, SimulationCell};
use gibbs_common::{initial, snapshot, sweep, State};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde_json::json;
use std::io::{BufWriter, Write};

type Centers = [[f64; 3]; 2];
const RADIUS: f64 = 0.90;
const WARMUP: usize = 32768;
const STEPS: usize = 262144;

fn centers(s: &State, rng: &mut Xoshiro256PlusPlus) -> Centers {
    s.boxes().each_ref().map(|b| {
        b.configuration()
            .cell()
            .lengths()
            .map(|l| rng.random_range(0.0..l))
    })
}

fn anchored_centers(s: &State, rng: &mut Xoshiro256PlusPlus) -> Centers {
    if s.boxes().iter().any(|b| b.is_empty()) {
        return [[0.; 3]; 2];
    }
    s.boxes().each_ref().map(|b| {
        let cfg = b.configuration();
        let origin = cfg.position(rng.random_range(0..cfg.len()));
        loop {
            let dx: [f64; 3] = std::array::from_fn(|_| rng.random_range(-RADIUS..RADIUS));
            if dx.iter().map(|x| x * x).sum::<f64>() >= RADIUS * RADIUS {
                continue;
            }
            let mut point = std::array::from_fn(|k| origin[k] + dx[k]);
            cfg.cell().wrap(&mut point);
            return point;
        }
    })
}

fn log_hastings(s: &State, next: &State) -> f64 {
    // Swapping centers preserves the two sphere occupancies in the proposal density.
    let pairs = |state: &State| (state.boxes()[0].len() * state.boxes()[1].len()) as f64;
    (pairs(s) / pairs(next)).ln()
}

fn energy(s: &State) -> f64 {
    s.boxes()[0].energy + s.boxes()[1].energy
}

fn proposal(state: &State, center: Centers) -> Result<([usize; 2], Option<State>), ParticleError> {
    let boxes = state.boxes();
    let mut inside = [Vec::new(), Vec::new()];
    let mut outside = [Vec::new(), Vec::new()];
    for (i, b) in boxes.iter().enumerate() {
        let c = b.configuration();
        if c.cell().minimum_length() <= 2. * RADIUS {
            return Err(ParticleError::InvalidMove(
                "overlapping periodic spheres".into(),
            ));
        }
        for pos in c.positions() {
            let dx = c.cell().displacement(&center[i], pos);
            if dx.iter().map(|x| x * x).sum::<f64>() < RADIUS * RADIUS {
                inside[i].push(std::array::from_fn(|k| center[1 - i][k] + dx[k]));
            } else {
                outside[i].push(*pos);
            }
        }
    }
    let counts = inside.each_ref().map(Vec::len);
    if counts.contains(&0)
        || counts[0] == counts[1]
        || outside.iter().any(Vec::is_empty)
        || outside[0].len() == outside[1].len()
    {
        return Ok((counts, None));
    }
    // The reverse map swaps centers. In physical coordinates the two translations
    // and the exchange of exteriors preserve the point-set volume element.
    let mut build = |i: usize| {
        let mut points = std::mem::take(&mut outside[1 - i]);
        points.append(&mut inside[i]);
        let labels = vec![0; points.len()];
        ParticleConfiguration::new(points, labels, *boxes[1 - i].configuration().cell())
    };
    let candidate = State::new(
        [build(0)?, build(1)?],
        state.potential().clone(),
        boxes[0].beta,
        0.15,
        0.08,
    );
    match candidate {
        Ok(next) => Ok((counts, Some(next))),
        Err(ParticleError::NonFiniteAcceptedEnergy) => Ok((counts, None)),
        Err(e) => Err(e),
    }
}

fn acceptance(state: &State, next: &State, bias: &Bias, anchored: bool) -> (f64, f64) {
    let de = energy(next) - energy(state);
    let mut log_ratio = -state.boxes()[0].beta * de + value(next, bias) - value(state, bias);
    if anchored {
        log_ratio += log_hastings(state, next);
    }
    (de, log_ratio)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let seed: u64 = args.next().ok_or("missing seed")?.parse()?;
    let mode = args.next().ok_or("missing mode")?;
    let bias: Bias = if mode == "--physical" {
        [0.; K]
    } else {
        serde_json::from_str(&std::fs::read_to_string(&mode)?)?
    };
    let mut anchored = false;
    let mut size = None;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--anchored" if !anchored => anchored = true,
            "--size" if size.is_none() => {
                size = Some(args.next().ok_or("missing size")?.parse::<usize>()?)
            }
            _ => return Err("invalid arguments".into()),
        }
    }
    if !bias.contains(&0.) || bias.iter().any(|b| !(0.0..=64.).contains(b)) {
        return Err("invalid arguments".into());
    }
    let dense = (seed % 2) as usize;
    let (mut state, warmup, steps) = match size {
        Some(n) if anchored && mode == "--physical" => (
            gibbs_common::initial_size(dense, n)?,
            81920,
            if n == 637 { 393216 } else { 196608 },
        ),
        Some(_) => return Err("--size requires --physical --anchored".into()),
        None => (initial(dense)?, WARMUP, STEPS),
    };
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut selector = rng.clone();
    selector.jump();
    let mut out = BufWriter::new(std::io::stdout().lock());
    let mut header = json!({"seed":seed,"bias":bias,"warmup":warmup,"steps":steps,"radius":RADIUS});
    if let Some(n) = size {
        header["particles"] = json!(n);
        header["initial_dense"] = json!(dense);
        header["initial_density"] = json!(0.625);
    }
    if anchored {
        header["anchored"] = json!(true);
    }
    writeln!(out, "{header}")?;
    for i in 0..warmup + steps {
        if mode == "--physical" {
            sweep(&mut state, &mut rng);
        } else {
            biased_sweep(&mut state, &bias, &mut rng);
        }
        let before = snapshot(&state);
        let center = if anchored {
            anchored_centers(&state, &mut rng)
        } else {
            centers(&state, &mut rng)
        };
        let (counts, candidate) = proposal(&state, center)?;
        let mut trial = None;
        if let Some(next) = candidate {
            let (de, log_ratio) = acceptance(&state, &next, &bias, anchored);
            if !log_ratio.is_finite() {
                return Err("invalid log ratio".into());
            }
            let draw = rng.random::<f64>();
            let accept = draw.ln() < log_ratio;
            trial = Some((de, log_ratio, draw, accept));
            if accept {
                state = next;
            }
        }
        if i < warmup {
            continue;
        }
        let u = selector.random::<f64>();
        let keep = u < retention(value(&state, &bias));
        writeln!(
            out,
            "{}",
            json!([i - warmup, before, counts, trial, snapshot(&state), u, keep])
        )?;
    }
    for b in state.boxes() {
        b.validate(state.potential())?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn production_starts() {
        for (n, liquid) in [(152, 125), (280, 216), (407, 343), (637, 512)] {
            for dense in 0..2 {
                let boxes = snapshot(&gibbs_common::initial_size(dense, n).unwrap());
                assert_eq!(boxes[dense].0, liquid);
                assert_eq!(boxes[1 - dense].0, n - liquid);
                assert!((boxes[dense].1 - liquid as f64 / 0.625).abs() < 1e-9);
                assert!((boxes[0].1 + boxes[1].1 - 5. * n as f64).abs() < 1e-9);
            }
        }
        assert!(gibbs_common::initial_size(0, 189).is_err());
    }

    #[test]
    fn independent_ideal_gas_preserves_count_law() {
        use cmc_rs::particle::{LennardJones, OrthorhombicCell};
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1540000);
        let potential = LennardJones::new(0.25, 1., 0.8).unwrap();
        let sides = [2.1_f64, 2.7_f64];
        let p = sides[0].powi(3) / (sides[0].powi(3) + sides[1].powi(3));
        for anchored in [false, true] {
            let mut histogram = [0u32; 9];
            let mut changed = 0;
            let trials = 100000;
            for _ in 0..trials {
                let n = (0..8).filter(|_| rng.random_bool(p)).count();
                let boxes = [n, 8 - n]
                    .into_iter()
                    .zip(sides)
                    .map(|(count, side)| {
                        let positions = (0..count)
                            .map(|_| std::array::from_fn(|_| rng.random_range(0.0..side)))
                            .collect();
                        ParticleConfiguration::new(
                            positions,
                            vec![0; count],
                            OrthorhombicCell::new([side; 3]).unwrap(),
                        )
                        .unwrap()
                    })
                    .collect::<Vec<_>>();
                let state =
                    State::new(boxes.try_into().unwrap(), potential.clone(), 0., 0.15, 0.08)
                        .unwrap();
                let center = if anchored {
                    anchored_centers(&state, &mut rng)
                } else {
                    centers(&state, &mut rng)
                };
                let mut count = n;
                if let (_, Some(next)) = proposal(&state, center).unwrap() {
                    let (_, ratio) = acceptance(&state, &next, &[0.; K], anchored);
                    if rng.random::<f64>().ln() < ratio {
                        count = next.boxes()[1].len();
                        changed += 1;
                    }
                }
                histogram[count] += 1;
            }
            assert!(changed > 1000);
            let mut mass = (1. - p).powi(8);
            let mut chi2 = 0.;
            for (k, observed) in histogram.into_iter().enumerate() {
                let expected = f64::from(trials) * mass;
                chi2 += (f64::from(observed) - expected).powi(2) / expected;
                mass *= (8 - k) as f64 / (k + 1) as f64 * p / (1. - p);
            }
            eprintln!("anchored={anchored} changed={changed} chi2={chi2}");
            assert!(chi2 < 32.);
        }
    }

    #[test]
    fn anchored_centers_obey_reverse_density() {
        let s = initial(0).unwrap();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1510012);
        let mut checked = 0;
        for _ in 0..100 {
            let c = anchored_centers(&s, &mut rng);
            let (counts, next) = proposal(&s, c).unwrap();
            assert!(!counts.contains(&0));
            if let Some(next) = next {
                let q = |state: &State| {
                    (counts[0] * counts[1]) as f64
                        / (state.boxes()[0].len() * state.boxes()[1].len()) as f64
                };
                assert!((q(&next) / q(&s) - log_hastings(&s, &next).exp()).abs() < 1e-12);
                let (rev, back) = proposal(&next, [c[1], c[0]]).unwrap();
                assert_eq!(counts, rev);
                assert_eq!(snapshot(&back.unwrap()), snapshot(&s));
                checked += 1;
            }
        }
        assert!(checked > 10);
    }

    #[test]
    fn inverse_preserves_periodic_point_sets() {
        let state = initial(0).unwrap();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1500500);
        let mut checked = 0;
        for _ in 0..512 {
            let centers = centers(&state, &mut rng);
            let (counts, Some(next)) = proposal(&state, centers).unwrap() else {
                continue;
            };
            let (back_counts, back) = proposal(&next, [centers[1], centers[0]]).unwrap();
            let back = back.unwrap();
            assert_eq!(counts, back_counts);
            assert_ne!(counts[0], counts[1]);
            assert_eq!(snapshot(&back), snapshot(&state));
            for (a, b) in state.boxes().iter().zip(back.boxes()) {
                let original = a.configuration();
                for x in original.positions() {
                    assert!(b.configuration().positions().iter().any(|y| original
                        .cell()
                        .displacement(x, y)
                        .iter()
                        .all(|c| c.abs() < 1e-12)));
                }
            }
            assert!((energy(&state) - energy(&back)).abs() < 1e-8);
            checked += 1;
        }
        assert!(checked > 10);
    }
}
