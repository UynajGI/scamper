//! Telescope the exact remaining-window ratio through every field draw and
//! population-control operation. Parent IDs are per step, not per window.
use super::*;
use nalgebra::SMatrix;
use std::collections::HashMap;

type Sector = SMatrix<f64, 6, 6>;
fn ratio(left: &Sector, paths: &[(Sector, Sector)]) -> f64 {
    let mut z = 0.0;
    let mut d = 0.0;
    for (ket, inserted) in paths {
        z += left.dot(ket);
        d += left.dot(inserted);
    }
    d / z
}

fn future_windows(transfer: &[f64], mut z: Sector, doubles: &Sector) -> Vec<(Sector, Sector)> {
    let transfer = SMatrix::<f64, 36, 36>::from_column_slice(transfer);
    let mut future = Vec::new();
    let mut d = doubles.component_mul(&z);
    for _ in 0..=1680 {
        future.push((z, d));
        let evolve = |x: &Sector| {
            Sector::from_column_slice(
                (transfer * nalgebra::SVector::<f64, 36>::from_column_slice(x.as_slice()))
                    .as_slice(),
            )
        };
        let next = evolve(&z);
        d = evolve(&d) / next.norm();
        z = next.normalize();
    }
    future
}

fn field_layers(model: &HubbardModel) -> Vec<(Sector, Sector)> {
    (0..16)
        .map(|bits| {
            let f: Vec<_> = (0..4)
                .map(|i| if bits & (1 << i) == 0 { -1 } else { 1 })
                .collect();
            let matrix =
                |spin| Sector::from_column_slice(wedge(&slice_matrix(model, spin, &f)).as_slice());
            (matrix(1.0), matrix(-1.0).transpose())
        })
        .collect()
}

fn split(seed: u64, norm: bool) -> [f64; 7] {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut s = if norm {
        AfqmcSampler::with_paired_norm_guide(model(1), 768, 0.5)
    } else {
        AfqmcSampler::with_paired_staggered_trial(model(1), 768, 0.5)
    }
    .unwrap();
    let (transfer, _, _, doubles) = sector(0.025);
    let doubles = Sector::from_row_slice(doubles.as_slice());
    let mut bra = state(&s.trial_up).kronecker(&state(&s.trial_down));
    let mut left = Vec::new();
    for _ in 0..=96 {
        left.push(Sector::from_row_slice(bra.as_slice()));
        bra = (&transfer * bra).normalize();
    }
    let guide = |x: &Sector| if norm { x.norm() } else { left[0].dot(x) };
    let layers = field_layers(&s.model);
    // Also resolve the bias *before* insertion. Evaluate every future
    // window on the same summed 36-vector using its exact remaining bra.
    let future = future_windows(transfer.as_slice(), left[96], &doubles);
    let times = windows(1);
    let mut forward = s.clone();
    let mut stream = rng.clone();
    let mut prior = [0.0; 16];
    let mut increments = [0.0; 4];
    for step in 0..=1680 {
        let mut proposed = Sector::zeros();
        if step > 0 {
            let mut fields = stream.clone();
            for w in &forward.walkers {
                let bits = (0..4).fold(0, |b, j| b | ((fields.random::<bool>() as usize) << j));
                let ket = Sector::from_column_slice(
                    (state(&w.up) * state(&w.down).transpose()).as_slice(),
                );
                let (up, down) = &layers[bits];
                proposed += up * (ket / guide(&ket)) * down;
            }
            forward.sweep(&mut stream);
        }
        let mut selected = Sector::zeros();
        for w in &forward.walkers {
            let ket =
                Sector::from_column_slice((state(&w.up) * state(&w.down).transpose()).as_slice());
            selected += ket / guide(&ket);
        }
        for (i, &end) in times.iter().enumerate() {
            if step > end {
                continue;
            }
            let (den, num) = &future[end - step];
            let value = |x: &Sector| num.dot(x) / den.dot(x);
            let post = value(&selected);
            if step == 0 {
                increments[0] += post / 16.0;
            } else {
                let pre = value(&proposed);
                increments[1] += (pre - prior[i]) / 16.0;
                increments[2] += (post - pre) / 16.0;
            }
            if step == end {
                increments[3] += post / 16.0;
            }
            prior[i] = post;
        }
    }
    assert!((increments[0] - 0.114_730_954_621_934).abs() < 1e-11);
    assert!((increments[0] + increments[1] + increments[2] - increments[3]).abs() < 1e-9);
    for _ in 0..240 {
        s.sweep(&mut rng);
    }
    let mut stats = [0.0; 4];
    for _ in 0..16 {
        let public = s
            .clone()
            .sample_back_propagated(&mut rng.clone(), 96, &[])
            .unwrap()
            .back_propagated
            .double_occupancy;
        let mut paths: Vec<_> = s
            .walkers
            .iter()
            .map(|w| {
                let ket = Sector::from_column_slice(
                    (state(&w.up) * state(&w.down).transpose()).as_slice(),
                );
                let ket = ket / guide(&ket);
                (ket, doubles.component_mul(&ket))
            })
            .collect();
        let initial = ratio(&left[96], &paths);
        let (mut before, mut draw, mut selection) = (initial, 0.0, 0.0);
        for remaining in (0..96).rev() {
            let mut stream = rng.clone();
            let mut ids = HashMap::new();
            for (i, w) in s.walkers.iter_mut().enumerate() {
                let tag = BackPath::start(&w.up, &w.down);
                ids.insert(Arc::as_ptr(&tag.right), i);
                w.back_path = Some(tag);
                let bits = (0..4).fold(0, |b, j| b | ((stream.random::<bool>() as usize) << j));
                let (up, down) = &layers[bits];
                let (ket, inserted) = &mut paths[i];
                *ket = up * *ket * down;
                *inserted = up * *inserted * down;
            }
            // Unnormalized vectors still carry the incremental selection weight.
            let proposed = ratio(&left[remaining], &paths);
            s.sweep(&mut rng);
            paths = s
                .walkers
                .iter()
                .map(|w| {
                    let id = Arc::as_ptr(&w.back_path.as_ref().unwrap().right);
                    let (ket, inserted) = paths[ids[&id]];
                    let g = guide(&ket);
                    (ket / g, inserted / g)
                })
                .collect();
            let selected = ratio(&left[remaining], &paths);
            draw += proposed - before;
            selection += selected - proposed;
            before = selected;
        }
        assert!((initial + draw + selection - public).abs() < 1e-9);
        for (slot, x) in stats.iter_mut().zip([initial, draw, selection, public]) {
            *slot += x / 16.0;
        }
        for w in &mut s.walkers {
            w.back_path = None;
        }
    }
    assert!((increments[3] - stats[0]).abs() < 1e-9);
    [
        increments[0],
        increments[1],
        increments[2],
        stats[0],
        stats[1],
        stats[2],
        stats[3],
    ]
}

#[test]
#[ignore = "exact continuation before and after every systematic resampling"]
fn bp_increments() {
    for norm in [false, true] {
        let clock = std::time::Instant::now();
        let runs: Vec<_> = (12001..12009u64)
            .into_par_iter()
            .map(|seed| split(seed, norm))
            .collect();
        let stats: Vec<_> = (0..7).map(|i| summary(&runs, i)).collect();
        println!("split norm={norm} {:?} {stats:.9?}", clock.elapsed());
    }
}
