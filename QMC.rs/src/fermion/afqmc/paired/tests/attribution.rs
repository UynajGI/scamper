use super::*;
use crate::fermion::afqmc::{BackPath, PopulationControl};
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::Arc;

mod increments;

pub(super) fn state(m: &DMatrix<f64>) -> DVector<f64> {
    DVector::from_fn(6, |i, _| {
        let (a, b) = PAIRS[i];
        m[(a, 0)] * m[(b, 1)] - m[(a, 1)] * m[(b, 0)]
    })
}

// Compare exact conditional bra integration on the entire starting population
// with the actual descendant replay. Use occupation-space slices for the latter
// so the oracle shares neither QR, Green functions nor cofactor contractions.
fn replica(seed: u64, norm: bool, control: PopulationControl) -> [f64; 12] {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut s = if norm {
        AfqmcSampler::with_paired_norm_guide(model(1), 768, 0.5)
    } else {
        AfqmcSampler::with_paired_staggered_trial(model(1), 768, 0.5)
    }
    .unwrap()
    .with_population_control(control);
    let (transfer, _, _, doubles) = sector(0.025);
    let tu = state(&s.trial_up);
    let td = state(&s.trial_down);
    let trial = tu.kronecker(&td);
    let mut left = trial.clone();
    for _ in 0..96 {
        left = (&transfer * left).normalize();
    }
    let slices: Vec<_> = (0..16)
        .map(|bits| {
            let f: Vec<_> = (0..4)
                .map(|i| if bits & (1 << i) == 0 { -1 } else { 1 })
                .collect();
            let matrix = |spin| wedge(&slice_matrix(&s.model, spin, &f)).transpose();
            (matrix(1.0), matrix(-1.0))
        })
        .collect();
    for _ in 0..240 {
        s.sweep(&mut rng);
    }
    let mut result = [0.0; 12];
    for _ in 0..16 {
        let n = s.population();
        let mut all = [0.0; 4];
        for w in &mut s.walkers {
            let ket = state(&w.up).kronecker(&state(&w.down));
            let o = trial.dot(&ket);
            let guide = if norm { 1.0 } else { o };
            let z = left.dot(&ket) / guide;
            let d = left.dot(&doubles.component_mul(&ket)) / guide;
            all[0] += z;
            all[1] += d;
            if o >= 0.01 {
                all[2] += z;
                all[3] += d;
            }
            w.back_path = Some(BackPath::start(&w.up, &w.down));
        }
        let conditional = all[1] / all[0];
        for _ in 0..96 {
            s.sweep(&mut rng);
        }
        let bp = s.back_propagated_observables(&[]).unwrap().double_occupancy;
        let mut ancestors = HashSet::new();
        let mut sums = [0.0; 10];
        for w in &s.walkers {
            let path = w.back_path.as_ref().unwrap();
            ancestors.insert(Arc::as_ptr(&path.right));
            let (mut u, mut v) = (tu.clone(), td.clone());
            for fields in path.fields.iter().rev() {
                let bits = fields
                    .iter()
                    .enumerate()
                    .fold(0, |b, (i, &f)| b | ((f > 0) as usize) << i);
                u = &slices[bits].0 * u;
                v = &slices[bits].1 * v;
            }
            let bra = u.kronecker(&v);
            let ket = state(&path.right.0).kronecker(&state(&path.right.1));
            let overlap = bra.dot(&ket);
            let numerator = bra.dot(&doubles.component_mul(&ket));
            let guide = if norm { path.log_norm.exp() } else { overlap };
            let z = overlap / guide;
            let d = numerator / guide;
            let end = trial.dot(&state(&w.up).kronecker(&state(&w.down)));
            if norm {
                assert!((end - z).abs() < 1e-9);
            }
            sums[0] += z;
            sums[1] += d;
            if trial.dot(&ket) >= 0.01 {
                sums[2] += z;
                sums[3] += d;
            }
            if overlap / bra.norm() >= 0.01 {
                sums[4] += z;
                sums[5] += d;
            }
            sums[6] += overlap / bra.norm();
            sums[7] += numerator / bra.norm();
            sums[8] += end;
            sums[9] += end * numerator / overlap;
        }
        assert!((bp - sums[1] / sums[0]).abs() < 1e-9);
        let metrics = [
            bp,
            conditional,
            bp - conditional,
            all[3] / all[2] - conditional,
            sums[3] / sums[2] - bp,
            sums[5] / sums[4] - bp,
            sums[7] / sums[6],
            sums[9] / sums[8],
            ancestors.len() as f64 / n as f64,
            1.0 - all[2] / all[0],
            1.0 - sums[2] / sums[0],
            1.0 - sums[4] / sums[0],
        ];
        for (slot, value) in result.iter_mut().zip(metrics) {
            *slot += value / 16.0;
        }
        for w in &mut s.walkers {
            w.back_path = None;
        }
    }
    result
}

#[test]
#[ignore = "full conditional sector integration and descendant replay"]
fn bp_attribution() {
    for norm in [false, true] {
        for control in [PopulationControl::Resample, PopulationControl::Comb] {
            let clock = std::time::Instant::now();
            let runs: Vec<_> = (12001..12009u64)
                .into_par_iter()
                .map(|seed| replica(seed, norm, control))
                .collect();
            let stats: Vec<_> = (0..12).map(|i| summary(&runs, i)).collect();
            println!("norm={norm} {control:?} {:?} {stats:.9?}", clock.elapsed());
            if !norm {
                assert!(stats[0].0 - 0.114730954621934 > 3.0 * stats[0].1);
            } else {
                assert!((stats[0].0 - 0.114730954621934).abs() < 3.0 * stats[0].1);
            }
        }
    }
}
