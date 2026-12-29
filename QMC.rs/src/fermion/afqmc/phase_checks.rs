//! Fixed-sector controls for the complex charge decomposition.
use super::*;
use crate::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus as Stream;
use rayon::prelude::*;

fn dilute(n: usize) -> AfqmcSampler {
    let model = HubbardModel::new(
        CsrGraph::square(2, 2, false).unwrap(),
        1.0,
        2.0,
        0.2,
        0.1,
        4,
    )
    .unwrap();
    AfqmcSampler::with_released_phase(model, n, 1, 1).unwrap()
}

#[test]
fn phase_long_projection_preserves_particle_number() {
    let model = HubbardModel::new(
        CsrGraph::square(2, 2, false).unwrap(),
        1.0,
        2.0,
        0.0,
        0.1,
        4,
    )
    .unwrap();
    for released in [false, true] {
        let mut s = if released {
            AfqmcSampler::with_released_phase(model.clone(), 16, 2, 2)
        } else {
            AfqmcSampler::with_constraint(model.clone(), 16, Constraint::Phase)
        }
        .unwrap();
        let mut rng = Stream::seed_from_u64(12001);
        for depth in [960, 96] {
            let bp = s.sample_back_propagated(&mut rng, depth, &[]).unwrap();
            for n in [bp.mixed.density, bp.back_propagated.density] {
                assert!(
                    (n - 1.0).abs() < 1e-9,
                    "released={released} depth={depth} n={n}"
                );
            }
        }
    }
}

#[test]
fn relative_phase_telescopes_across_gauge_fixes() {
    let mut s = dilute(1);
    let mut ket = s.phase_walkers[0].up.clone();
    let mut rng = Stream::seed_from_u64(18);
    for _ in 0..120 {
        let fields: Vec<_> = (0..4).map(|_| gaussian(&mut rng)).collect();
        let mean = fields.iter().sum::<f64>() / 4.0;
        let centered: Vec<_> = fields.iter().map(|x| x - mean).collect();
        ket = s.phase_slice(&centered) * ket;
        let z = s.phase_overlap(&ket, &ket);
        s.phase_apply(
            0,
            PhaseSample {
                fields,
                log_gaussian: 0.0,
            },
        );
        assert!((s.phase_walkers[0].phase - z / z.norm()).norm() < 1e-12);
    }
    let mut cancelled = dilute(2);
    cancelled.phase_walkers[1].phase = C::new(-1.0, 0.0);
    assert!(cancelled.current_double_occupancy().is_nan());
    for w in &mut cancelled.phase_walkers {
        w.back_path = Some(BackPath::start(&w.up, &w.down));
    }
    assert!(cancelled.back_propagated_observables(&[]).is_err());
}

#[test]
fn phase_norm_reconstructs_complex_path_weight() {
    let mut s = AfqmcSampler::with_phase_norm_guide(dilute(1).model, 1, 2, 1).unwrap();
    let mut rng = Stream::seed_from_u64(12001);
    let w = &mut s.phase_walkers[0];
    let mut up = w.up.clone();
    let mut down = w.down.clone();
    w.back_path = Some(BackPath::start(&up, &down));
    for _ in 0..48 {
        s.phase_norm_step(0, 4, &mut rng);
        let w = &s.phase_walkers[0];
        let fields = w.back_path.as_ref().unwrap().fields.last().unwrap();
        assert!(fields.iter().sum::<f64>().abs() < 1e-14);
        let slice = s.phase_slice(fields);
        up = &slice * up;
        down = &slice * down;
        let expected = s.phase_overlap(&up, &down);
        let actual = s.phase_measure_weight(w) * w.phase;
        assert!((actual - expected).norm() < 1e-11 * expected.norm());
    }
}

#[test]
#[ignore = "open-shell release without force bias"]
fn phase_open_shell_raw() {
    let runs: Vec<_> = (12001..12009u64)
        .into_par_iter()
        .map(|seed| {
            let model = HubbardModel::new(
                CsrGraph::square(2, 2, false).unwrap(),
                1.0,
                2.0,
                0.0,
                0.1,
                4,
            )
            .unwrap();
            let mut s = AfqmcSampler::with_released_phase(model, 512, 2, 2).unwrap();
            let mut rng = Stream::seed_from_u64(seed);
            let mut row = [0.0; 2];
            for step in 0..1776 {
                if step >= 240 && (step - 240) % 96 == 0 {
                    for w in &mut s.phase_walkers {
                        w.back_path = Some(BackPath::start(&w.up, &w.down));
                    }
                }
                for i in 0..s.population() {
                    let fields = (0..4).map(|_| gaussian(&mut rng)).collect();
                    s.phase_apply(
                        i,
                        PhaseSample {
                            fields,
                            log_gaussian: 0.0,
                        },
                    );
                }
                s.control_population_phase(&mut rng);
                if step >= 240 && (step - 240) % 96 == 95 {
                    let o = s.back_propagated_observables(&[]).unwrap();
                    row[0] += o.energy / 64.0;
                    row[1] += o.double_occupancy / 16.0;
                }
            }
            row
        })
        .collect();
    println!("raw phase {runs:?}");
    let mean = runs.iter().map(|row| row[1]).sum::<f64>() / runs.len() as f64;
    assert!(mean - 0.113_270_459_830_493 > 0.008);
}

// No selection. Each window uses the very same trajectories for all three
// ratios. In (1,1) both spin orbitals coincide, so the pair matrix element
// is the square (not absolute square) of the transition density.
fn trajectories(seed: u64, guided: bool) -> [f64; 7] {
    const N: usize = 4096;
    let mut rng = Stream::seed_from_u64(seed);
    let mut s = dilute(N);
    let mut cosine = vec![1.0; N];
    let mut result = [0.0; 7];
    let mut right = Vec::new();
    let mut slices = vec![Vec::new(); N];
    for step in 0..176 {
        if step >= 48 && step % 16 == 0 {
            right = s.phase_walkers.iter().map(|w| w.up.clone()).collect();
        }
        for i in 0..N {
            let sample = if guided {
                let moments = s.phase_moments(i).unwrap();
                s.phase_sample(&moments, &mut rng, 4)
            } else {
                PhaseSample {
                    fields: (0..4).map(|_| gaussian(&mut rng)).collect(),
                    log_gaussian: 0.0,
                }
            };
            let uniform = s.gamma * sample.fields.iter().sum::<f64>() / 2.0;
            if step >= 48 {
                slices[i].push(sample.fields.clone());
            }
            let old = s.phase_walkers[i].phase;
            s.phase_apply(i, sample);
            let rotation = s.phase_walkers[i].phase * old.conj() * C::from_polar(1.0, uniform);
            cosine[i] *= rotation.re.max(0.0);
        }
        if step < 48 || step % 16 != 15 {
            continue;
        }
        let mut num = [0.0; 3];
        let mut den = [0.0; 3];
        let mut square = 0.0;
        for (i, w) in s.phase_walkers.iter().enumerate() {
            let mut left = s.adjoint_up.clone();
            for fields in slices[i].drain(..).rev() {
                left = &left * s.phase_slice(&fields);
            }
            let pair = (0..4)
                .map(|j| (left[(0, j)] * right[i][(j, 0)]).powu(2))
                .sum::<C>();
            let d = pair / (4.0 * (&left * &right[i])[(0, 0)].powu(2));
            for (k, p) in [C::new(cosine[i], 0.0), C::new(1.0, 0.0), w.phase]
                .iter()
                .enumerate()
            {
                num[k] += w.weight * (p * d).re;
                den[k] += w.weight * p.re;
            }
            square += w.weight * w.weight;
        }
        for k in 0..3 {
            result[k] += num[k] / den[k] / 8.0;
        }
        result[5] = den[2] / den[1];
        result[6] = den[1] * den[1] / square;
    }
    result[3] = result[0] - result[1];
    result[4] = result[1] - result[2];
    result
}

#[test]
#[ignore = "same-trajectory comparison without population control"]
fn phase_no_selection() {
    for guided in [true, false] {
        let runs: Vec<_> = (63001..63009)
            .into_par_iter()
            .map(|seed| trajectories(seed, guided))
            .collect();
        for (k, label) in [
            "cos",
            "modulus",
            "released",
            "cos-modulus",
            "modulus-released",
            "signal",
            "ESS",
        ]
        .iter()
        .enumerate()
        {
            let mean = runs.iter().map(|r| r[k]).sum::<f64>() / 8.0;
            let se = (runs.iter().map(|r| (r[k] - mean).powi(2)).sum::<f64>() / 56.0).sqrt();
            println!("guided={guided} {label} {mean:.10} +/- {se:.10}");
            assert!(mean.is_finite() && se.is_finite());
        }
    }
}
