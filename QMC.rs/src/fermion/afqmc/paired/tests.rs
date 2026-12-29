use super::*;
use crate::graph::CsrGraph;
use nalgebra::{DVector, SymmetricEigen};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
fn model(scale: usize) -> HubbardModel {
    HubbardModel::new(
        CsrGraph::square(2, 2, false).unwrap(),
        1.0,
        2.0,
        0.0,
        0.1,
        4 * scale,
    )
    .unwrap()
}
fn windows(scale: usize) -> Vec<usize> {
    (0..16).map(|k| scale * (240 + 96 * k)).collect()
}

// Exterior square in the six two-fermion occupation states.
fn wedge(b: &DMatrix<f64>) -> DMatrix<f64> {
    DMatrix::from_fn(6, 6, |i, j| {
        let (a, c) = PAIRS[i];
        let (x, y) = PAIRS[j];
        b[(a, x)] * b[(c, y)] - b[(a, y)] * b[(c, x)]
    })
}

// Sum every Hirsch field before iterating. Independent of model slices,
// sampler orbitals, QR, Green functions and population control.
fn sector(dt: f64) -> (DMatrix<f64>, DVector<f64>, DMatrix<f64>, DVector<f64>) {
    let k = DMatrix::from_fn(4, 4, |i, j| {
        if (i ^ j).count_ones() == 1 {
            -1.0_f64
        } else {
            0.0
        }
    });
    let half = (-0.5 * dt * &k).exp();
    let mut transfer = DMatrix::<f64>::zeros(36, 36);
    let lambda = dt.exp().acosh();
    for bits in 0..16 {
        let spin = |s: f64| {
            let v = DVector::from_fn(4, |i, _| {
                (s * lambda * if bits & (1 << i) == 0 { -1.0 } else { 1.0 }).exp()
            });
            wedge(&(&half * DMatrix::from_diagonal(&v) * &half))
        };
        transfer += spin(1.0).kronecker(&spin(-1.0)) / 16.0;
    }
    let trial = |sign: f64| {
        let mut h = k.clone();
        for i in 0..4 {
            h[(i, i)] = if i == 0 || i == 3 {
                sign * 0.5
            } else {
                -sign * 0.5
            };
        }
        let eig = SymmetricEigen::new(h);
        let mut order = [0, 1, 2, 3];
        order.sort_by(|&i, &j| eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]));
        wedge(&eig.eigenvectors.select_columns(&order))
            .column(0)
            .into_owned()
    };
    let initial = trial(1.0).kronecker(&trial(-1.0));
    let eye = DMatrix::identity(4, 4);
    // Linear coefficient of wedge(I+xK) gives the kinetic generator.
    let generator = (wedge(&(&eye + &k)) - wedge(&(&eye - &k))) * 0.5;
    let id = DMatrix::identity(6, 6);
    let kinetic = generator.kronecker(&id) + id.kronecker(&generator);
    let doubles = DVector::from_fn(36, |i, _| {
        let (a, b) = PAIRS[i / 6];
        let (x, y) = PAIRS[i % 6];
        (f64::from(a == x || a == y) + f64::from(b == x || b == y)) / 4.0
    });
    (transfer, initial, kinetic, doubles)
}

mod attribution;
mod phase_sides;
pub(super) mod population;

fn exact(dt: f64, depth: usize, times: &[usize]) -> (f64, f64) {
    let (transfer, initial, kinetic, doubles) = sector(dt);
    let evolve = |mut v: DVector<f64>, steps: usize| {
        for _ in 0..steps {
            v = (&transfer * v).normalize();
        }
        v
    };
    let left = evolve(initial.clone(), depth);
    let mut right = initial;
    let (mut elapsed, mut d, mut e) = (0, 0.0, 0.0);
    for &time in times {
        right = evolve(right, time - elapsed);
        elapsed = time;
        let norm = left.dot(&right);
        let value = left.dot(&doubles.component_mul(&right)) / norm;
        d += value;
        e += left.dot(&(&kinetic * &right)) / (4.0 * norm) + 2.0 * (value - 0.25);
    }
    (d / times.len() as f64, e / times.len() as f64)
}

#[test]
fn four_site_ground_projection_curve() {
    let (_, _, mut h, doubles) = sector(0.025);
    for i in 0..36 {
        h[(i, i)] += 8.0 * doubles[i] - 2.0;
    }
    let eig = SymmetricEigen::new(h);
    let ground = eig.eigenvalues.imin();
    let v = eig.eigenvectors.column(ground);
    let e0 = eig.eigenvalues[ground] / 4.0;
    let d0 = v.dot(&doubles.component_mul(&v));
    use crate::fermion::afqmc::Constraint;
    let kinetic = AfqmcSampler::with_constraint(model(1), 1, Constraint::Phase).unwrap();
    let orbital = |t: &DMatrix<f64>| {
        DVector::from_fn(6, |i, _| {
            let (a, b) = PAIRS[i];
            t[(a, 0)] * t[(b, 1)] - t[(a, 1)] * t[(b, 0)]
        })
    };
    let trial = orbital(&kinetic.trial_up).kronecker(&orbital(&kinetic.trial_down));
    let (transfer, paired, kinetic, _) = sector(0.025);
    println!(
        "ED overlaps kinetic={} paired={}",
        v.dot(&trial),
        v.dot(&paired)
    );
    let mut left = trial.clone();
    let mut right = trial;
    let mut reference = [0.0; 2];
    for step in 1..=1680 {
        if step <= 96 {
            left = (&transfer * left).normalize();
        }
        right = (&transfer * right).normalize();
        if step >= 240 && (step - 240) % 96 == 0 {
            let z = left.dot(&right);
            let d = left.dot(&doubles.component_mul(&right)) / z;
            reference[0] += (left.dot(&(&kinetic * &right)) / (4.0 * z) + 2.0 * d - 0.5) / 16.0;
            reference[1] += d / 16.0;
        }
    }
    println!("kinetic finite reference {reference:?}");
    assert!((reference[0] + 1.207_093_766_162_191).abs() < 1e-11);
    assert!((reference[1] - 0.113_328_786_001_302).abs() < 1e-11);
    assert!((e0 + 1.207_106_781_186_548).abs() < 1e-12);
    assert!((d0 - 0.113_270_459_830_493).abs() < 1e-12);
    for scale in [1, 2] {
        let mut previous = (1.0, 1.0);
        for depth in [48, 96, 192, 384, 768] {
            let times: Vec<_> = (0..16).map(|k| scale * depth * (5 + 2 * k) / 2).collect();
            let (d, e) = exact(0.025 / scale as f64, scale * depth, &times);
            let errors = ((d - d0).abs(), (e - e0).abs());
            println!("scale={scale} depth={depth} D={d:.12} E={e:.12} errors={errors:?}");
            assert!(errors.0 < previous.0 && errors.1 < previous.1);
            previous = errors;
        }
    }
}

#[test]
fn hirsch_sum_matches_sector_replay() {
    for (scale, d, e) in [
        (1, 0.114_730_954_621_934, -1.205_069_831_766_146),
        (2, 0.114_693_359_275_088, -1.205_067_085_268_22),
    ] {
        let result = exact(0.025 / scale as f64, 96 * scale, &windows(scale));
        println!("scale={scale} exact={result:?}");
        assert!((result.0 - d).abs() < 1e-11 && (result.1 - e).abs() < 1e-11);
    }
}

#[test]
fn all_one_slice_joins_recover_the_sector_matrix_elements() {
    let sampler = AfqmcSampler::with_paired_staggered_trial(model(1), 1, 0.5).unwrap();
    let states: Vec<_> = (0..16)
        .map(|bits| {
            let fields: Vec<_> = (0..4)
                .map(|i| if bits & (1 << i) == 0 { -1 } else { 1 })
                .collect();
            let (up, ru) = (slice_matrix(&sampler.model, 1.0, &fields) * &sampler.trial_up)
                .qr()
                .unpack();
            let (_, rd) = (slice_matrix(&sampler.model, -1.0, &fields) * &sampler.trial_down)
                .qr()
                .unpack();
            (up, (ru.determinant() * rd.determinant()).abs())
        })
        .collect();
    let (mut norm, mut d, mut k) = (0.0, 0.0, 0.0);
    for (left, wl) in &states {
        for (right, wr) in &states {
            let (weight, kinetic, double) = insertion(left, right, &sampler.kinetic);
            norm += wl * wr * weight;
            k += wl * wr * kinetic;
            d += wl * wr * double;
        }
    }
    let (expected_d, expected_e) = exact(0.025, 1, &[1]);
    assert!((d / norm - expected_d).abs() < 1e-12);
    assert!((k / norm + 2.0 * (d / norm - 0.25) - expected_e).abs() < 1e-12);
}

#[test]
fn norm_replay_matches_original_contractions_on_the_same_paths() {
    use crate::fermion::afqmc::{overlap, BackPath};
    let mut s = AfqmcSampler::with_paired_norm_guide(model(1), 64, 0.5).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    s.advance_by_norm(20, &mut rng).unwrap();
    for w in &mut s.walkers {
        w.back_path = Some(BackPath::start(&w.up, &w.down));
    }
    s.advance_by_norm(12, &mut rng).unwrap();
    let mut old = s.clone();
    old.norm_guided = false;
    for w in &mut old.walkers {
        w.weight *= overlap(&old.trial_up, &w.up) * overlap(&old.trial_down, &w.down);
    }
    for (a, b) in [
        (
            s.current_observables(&PAIRS),
            old.current_observables(&PAIRS),
        ),
        (
            s.back_propagated_observables(&PAIRS).unwrap(),
            old.back_propagated_observables(&PAIRS).unwrap(),
        ),
    ] {
        assert!((a.energy - b.energy).abs() < 1e-11);
        assert!((a.density - b.density).abs() < 1e-11);
        assert!((a.double_occupancy - b.double_occupancy).abs() < 1e-11);
        for (x, y) in a.correlations.iter().zip(b.correlations) {
            assert!((x - y).abs() < 1e-11);
        }
    }
}

#[test]
fn node_has_nonzero_double_numerator() {
    let l = DMatrix::from_column_slice(2, 1, &[1.0, 1.0]).normalize();
    let r = DMatrix::from_column_slice(2, 1, &[1.0, -1.0]).normalize();
    let (norm, k, d) = insertion(&l, &r, &DMatrix::zeros(2, 2));
    assert_eq!((norm, k), (0.0, 0.0));
    assert!((d + 0.25).abs() < 1e-14);
}

#[test]
#[ignore = "independent full-window replicas in release mode"]
fn paired_projection_windows() {
    for (scale, depth, walkers, start) in [
        (1, 96, 768, 12001),
        (1, 48, 768, 22001),
        (1, 192, 768, 32001),
        (2, 192, 768, 42001),
        (1, 96, 3072, 52001),
    ] {
        let clock = std::time::Instant::now();
        let times = windows(scale);
        let (d, e) = exact(0.025 / scale as f64, depth, &times);
        let mut runs = Vec::new();
        for seed in start..start + 8 {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            let samples = AfqmcSampler::paired_projection(
                model(scale),
                walkers,
                0.5,
                depth,
                &times,
                &mut rng,
            )
            .unwrap();
            let mean = |metric: fn(&PairedEstimate) -> f64| {
                samples.iter().map(metric).sum::<f64>() / samples.len() as f64
            };
            runs.push([
                mean(|x| x.double_occupancy),
                mean(|x| x.energy),
                mean(|x| x.mean_overlap),
                mean(|x| x.small_fraction),
                mean(|x| x.small_contribution),
            ]);
        }
        let (dm, ds) = summary(&runs, 0);
        let (em, es) = summary(&runs, 1);
        println!(
            "scale={scale} depth={depth} N={walkers} start={start} exact=({d:.12},{e:.12}) \
             D={dm:.9} ± {ds:.9} delta={:+.9} E={em:.9} ± {es:.9} delta={:+.9} \
             overlap={:?} fraction={:?} tail={:?} elapsed={:?}",
            dm - d,
            em - e,
            summary(&runs, 2),
            summary(&runs, 3),
            summary(&runs, 4),
            clock.elapsed()
        );
        assert!((dm - d).abs() < 3.0 * ds && (em - e).abs() < 3.0 * es);
    }
}

#[test]
#[ignore = "full public BP replicas in release mode"]
fn norm_guided_bp_windows() {
    use super::super::PopulationControl::{Comb, Resample};
    use rayon::prelude::*;
    for (scale, depth, count, start, control) in [
        (1, 96, 768, 12001, Resample),
        (1, 96, 768, 12001, Comb),
        (1, 48, 768, 22001, Resample),
        (2, 192, 768, 42001, Resample),
        (1, 96, 3072, 52001, Resample),
    ] {
        let clock = std::time::Instant::now();
        let times = windows(scale);
        let (d, e) = exact(0.025 / scale as f64, depth, &times);
        let runs: Vec<_> = (start..start + 8u64)
            .into_par_iter()
            .map(|seed| {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
                let mut sampler = AfqmcSampler::with_paired_norm_guide(model(scale), count, 0.5)
                    .unwrap()
                    .with_population_control(control);
                let mut elapsed = 0;
                let mut result = [0.0; 2];
                for &time in &times {
                    for _ in elapsed..time {
                        sampler.sweep(&mut rng);
                    }
                    let obs = sampler
                        .sample_back_propagated(&mut rng, depth, &[])
                        .unwrap()
                        .back_propagated;
                    result[0] += obs.double_occupancy / 16.0;
                    result[1] += obs.energy / (4.0 * 16.0);
                    elapsed = time + depth;
                }
                result
            })
            .collect();
        let (dm, ds) = summary(&runs, 0);
        let (em, es) = summary(&runs, 1);
        println!("BP {scale} {depth} {count} {start} {control:?} D={dm:.9} +/- {ds:.9} diff={:.9} E={em:.9} +/- {es:.9} diff={:.9} {:?} {runs:?}",dm-d,em-e,clock.elapsed());
        assert!((dm - d).abs() < 3.0 * ds && (em - e).abs() < 3.0 * es);
    }
}

fn summary<const N: usize>(runs: &[[f64; N]], i: usize) -> (f64, f64) {
    let n = runs.len() as f64;
    let mean = runs.iter().map(|r| r[i]).sum::<f64>() / n;
    let se = (runs.iter().map(|r| (r[i] - mean).powi(2)).sum::<f64>() / (n * (n - 1.0))).sqrt();
    (mean, se)
}

// Counterfactual deletion on identical joins, never used in the estimator.
#[test]
#[ignore = "paired negative control for trial overlap selection"]
fn paired_projection_trial_selection() {
    let mut runs = Vec::new();
    for seed in 12001..12009 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut ket = AfqmcSampler::with_paired_staggered_trial(model(1), 768, 0.5).unwrap();
        let mut metrics = [0.0; 5];
        let mut elapsed = 0;
        for end in windows(1) {
            ket.advance_by_norm(end - elapsed, &mut rng).unwrap();
            elapsed = end;
            let mut bra = AfqmcSampler::with_paired_staggered_trial(model(1), 768, 0.5).unwrap();
            bra.advance_by_norm(96, &mut rng).unwrap();
            bra.walkers.shuffle(&mut rng);
            let (mut d, mut norm, mut small_d, mut small_norm) = (0.0, 0.0, 0.0, 0.0);
            for (l, r) in bra.walkers.iter().zip(&ket.walkers) {
                let (w, _, value) = insertion(&l.up, &r.up, &ket.kinetic);
                d += value;
                norm += w;
                if super::super::overlap(&ket.trial_up, &r.up).powi(2) < 0.01 {
                    small_d += value;
                    small_norm += w;
                }
            }
            let selected = (d - small_d) / (norm - small_norm);
            let values = [
                d / norm,
                small_d / norm,
                small_norm / norm,
                selected,
                selected - d / norm,
            ];
            for (slot, value) in metrics.iter_mut().zip(values) {
                *slot += value / 16.0;
            }
        }
        runs.push(metrics);
    }
    for (i, label) in ["D", "small D", "small mass", "selected", "paired shift"]
        .iter()
        .enumerate()
    {
        println!("{label}={:?}", summary(&runs, i));
    }
    let (shift, se) = summary(&runs, 4);
    assert!(shift > 3.0 * se);
}

// Same geometry, population, times and seeds as the periodic paired control
// in scale_afqmc_literature. Lanczos is a ground-state comparison only.
#[test]
#[ignore = "4x4 periodic paired projection against Lanczos"]
fn paired_projection_periodic_lanczos() {
    let model =
        HubbardModel::new(CsrGraph::square(4, 4, true).unwrap(), 1.0, 2.0, 0.0, 0.1, 4).unwrap();
    let times: Vec<_> = (0..16).map(|k| 960 + 96 * k).collect();
    let mut runs = Vec::new();
    for seed in 12001..12009 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let samples =
            AfqmcSampler::paired_projection(model.clone(), 512, 0.5, 96, &times, &mut rng).unwrap();
        let mean = |metric: fn(&PairedEstimate) -> f64| {
            samples.iter().map(metric).sum::<f64>() / samples.len() as f64
        };
        runs.push([
            mean(|x| x.double_occupancy),
            mean(|x| x.energy),
            mean(|x| x.mean_overlap),
        ]);
        println!("seed={seed} [D,E,overlap]={:?}", runs.last().unwrap());
    }
    for (i, reference) in [0.160_846_118_714_822, -1.626_098_232_762_519]
        .into_iter()
        .enumerate()
    {
        let (mean, se) = summary(&runs, i);
        println!(
            "Lanczos={reference} mean={mean} SE={se} residual={:+} z={:+}",
            mean - reference,
            (mean - reference) / se
        );
        assert!(mean.is_finite() && se.is_finite());
    }
}

#[test]
fn short_projection_and_invalid_windows() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(13);
    for times in [&[][..], &[1, 1], &[2, 1]] {
        assert!(AfqmcSampler::paired_projection(model(1), 4, 0.5, 1, times, &mut rng).is_err());
    }
    let sample = AfqmcSampler::paired_projection(model(1), 4, 0.5, 0, &[0], &mut rng).unwrap()[0];
    let (d, e) = exact(0.025, 0, &[0]);
    assert!((sample.double_occupancy - d).abs() < 1e-12 && (sample.energy - e).abs() < 1e-12);
}
