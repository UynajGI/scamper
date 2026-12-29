//! Fixed N_up=N_down=2. Sum signed paths before sampling fields.
use super::*;

#[path = "rings.rs"]
mod rings;

// Real-space reference without HS fields. On this ring K = -2 [n(0)-n(pi)].
fn reference(model: &HubbardModel) -> [f64; 2] {
    let states = half_filled_basis();
    let mut kinetic = DMatrix::<f64>::zeros(36, 36);
    let mut potential = kinetic.clone();
    let mut spin = kinetic.clone();
    for (i, &state) in states.iter().enumerate() {
        let mut staggered = 0.0;
        let mut energy = 0.0;
        for site in 0..4 {
            let up = ((state >> site) & 1) as f64;
            let down = ((state >> (site + 4)) & 1) as f64;
            staggered += (up - down) * if site % 2 == 0 { 1.0 } else { -1.0 };
            energy += (up - 0.5) * (down - 0.5);
            for offset in [0, 4] {
                for delta in [1, 3] {
                    let to = offset + (site + delta) % 4;
                    if let Some((out, sign)) = hop_sign(state, offset + site, to) {
                        let j = states.iter().position(|&s| s == out).unwrap();
                        kinetic[(j, i)] -= sign;
                    }
                }
            }
        }
        potential[(i, i)] = (-model.delta_tau() * model.interaction() * energy).exp();
        spin[(i, i)] = staggered * staggered / 16.0;
    }
    let half = (&kinetic * (-0.5 * model.delta_tau())).exp();
    let transfer = &half * &potential * &half;
    let mut rest = DMatrix::identity(36, 36);
    for _ in 1..model.slices() {
        rest = &transfer * rest;
    }
    let rho = &transfer * &rest;
    let z = rho.trace();
    [
        (-0.5 / z) * (kinetic * rho).trace(),
        (spin * potential * &half * rest * half).trace() / z,
    ]
}

// e2(P) = [(tr P)^2 - tr P^2]/2 sums both permutations and all paths.
// Differentiate e2(exp(xQ) P) at zero for staggered density moments.
// Q shifts k by pi, Q^2=I. Move the cut by a kinetic half step to put
// the density beside the potential (the momentum insertion commutes).
fn moments(kernel: &FourierKernel, spin: usize) -> [C64; 4] {
    let mut p = dense_propagator(kernel, spin);
    for (index, value) in p.iter_mut().enumerate() {
        *value = value.scale(kernel.half_kinetic(index / 4) / kernel.half_kinetic(index % 4));
    }
    let tr = dense_trace(&p, 4);
    let z = (tr * tr - dense_trace_square(&p, 4)).scale(0.5);
    let mut qp = p.clone();
    qp.rotate_left(8);
    let q = dense_trace(&qp, 4);
    let mut first = tr * q;
    let mut step = (p[0] - p[10]) * tr;
    for i in 0..4 {
        for j in 0..4 {
            first = first - qp[4 * i + j] * p[4 * j + i];
        }
        step = step - p[i] * p[4 * i] + p[8 + i] * p[4 * i + 2];
    }
    let second = z.scale(2.0) + q * q - dense_trace_square(&qp, 4);
    [z, step, first, second]
}

fn grouped(kernel: &FourierKernel) -> [C64; 3] {
    let [a, k, m, s] = moments(kernel, 0);
    let [b, l, n, t] = moments(kernel, 1);
    let spin = (s * b + a * t - (m * n).scale(2.0)).scale(1.0 / 16.0);
    [a * b, k * b + a * l, spin]
}

fn ring(slices: usize) -> HubbardModel {
    HubbardModel::new(
        CsrGraph::chain(4, true).unwrap(),
        1.0,
        1.0,
        0.0,
        slices as f64 / 32.0,
        slices,
    )
    .unwrap()
}

// Treat each complete chain as one observation, preserving numerator/weight
// correlations and all within-chain autocorrelation.
fn stats(values: impl Iterator<Item = C64>) -> (C64, f64) {
    let x: Vec<_> = values.collect();
    let n = x.len() as f64;
    assert!(n >= 2.0);
    let mean = x.iter().copied().sum::<C64>().scale(1.0 / n);
    let se = (x.iter().map(|&v| (v - mean).norm_sqr()).sum::<f64>() / (n * (n - 1.0))).sqrt();
    (mean, se)
}

fn compare(rows: &[[C64; 3]], exact: [f64; 2]) -> bool {
    let (d, se) = stats(rows.iter().map(|r| r[0]));
    let resolved = d.abs().is_finite() && d.abs() > 0.0 && d.abs() >= 3.0 * se;
    println!("d={d:?} se={se:.7} resolved={resolved}");
    for (i, target) in exact.into_iter().enumerate() {
        let (residual, error) = stats(rows.iter().map(|r| r[i + 1] - r[0].scale(target)));
        println!("observable={i} target={target:.9} residual={residual:?} se={error:.8}");
        if resolved {
            let ratio = stats(rows.iter().map(|r| r[i + 1])).0 / d;
            let uncertainty = stats(rows.iter().map(|r| r[i + 1] - ratio * r[0])).1 / d.abs();
            println!("ratio={ratio:?} se={uncertainty:.8}");
            assert!(residual.abs() < 3.0 * error);
        }
    }
    resolved
}

#[test]
fn unresolved_phase_suppresses_ratios() {
    let rows = [[C64::real(1.0); 3], [C64::real(-1.0); 3]];
    assert!(!compare(&rows, [0.0; 2]));
    assert!(!compare(&[[C64::default(); 3]; 2], [0.0; 2]));
}

#[test]
fn independent_fields_vs_two_worldline_starts() {
    let samples: usize = std::env::var("FFT_RING_SAMPLES").map_or(4096, |s| s.parse().unwrap());
    let first: u64 = std::env::var("FFT_RING_SEED").map_or(8517, |s| s.parse().unwrap());
    assert!(samples > 0);
    for slices in [2, 16] {
        let model = ring(slices);
        let exact = reference(&model);
        let kernel = FourierKernel::from_hubbard(&model, MomentumGrid::chain(4).unwrap()).unwrap();
        for mode in ["random", "ordered", "grouped"] {
            let started = std::time::Instant::now();
            let mut rows = Vec::new();
            let mut paired_rows = Vec::new();
            let mut survivors = 0;
            for seed in first..first + 16 {
                let mut paired = [C64::default(); 3];
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
                let mut sums = [C64::default(); 3];
                let mut fields = vec![1; 4 * slices];
                let mut sampler =
                    CoupledWorldlineSampler::new(kernel.clone(), 2, FieldUpdate::Gibbs, &mut rng)
                        .unwrap();
                if mode == "ordered" {
                    for i in (1..fields.len()).step_by(2) {
                        fields[i] = -1;
                    }
                    let paths = [0, 1, 0, 1].map(|k| vec![k; slices]);
                    sampler
                        .set_configuration(&fields, &paths, &[0, 1, 0, 1])
                        .unwrap();
                }
                if mode != "grouped" {
                    for _ in 0..256 {
                        sampler.sweep(&mut rng);
                    }
                }
                let mut independent = kernel.clone();
                for _ in 0..samples {
                    let sample = if mode == "grouped" {
                        for field in &mut fields {
                            *field = if rng.random() { 1 } else { -1 };
                        }
                        independent.set_fields(&fields).unwrap();
                        grouped(&independent)
                    } else {
                        sampler.sweep(&mut rng);
                        let d = sampler.configuration_weight().signed_phase();
                        let up = sampler.momentum_histogram(0);
                        let down = sampler.momentum_histogram(1);
                        let step = up[0] + down[0] - up[2] - down[2];
                        let spin = sampler.spin_structure_factor_z(2).unwrap();
                        let p = sampler.exchange_paired_phase();
                        survivors += usize::from(p.abs() > 0.0);
                        paired[0] += p;
                        paired[1] += p.scale(step);
                        paired[2] += p.scale(spin);
                        [d, d.scale(step), d.scale(spin)]
                    };
                    for (sum, entry) in sums.iter_mut().zip(sample) {
                        *sum += entry;
                    }
                }
                rows.push(sums.map(|v| v.scale(1.0 / samples as f64)));
                paired_rows.push(paired.map(|v| v.scale(1.0 / samples as f64)));
            }
            println!(
                "slices={slices} mode={mode} elapsed={:?}",
                started.elapsed()
            );
            let resolved = compare(&rows, exact);
            if mode == "grouped" || slices == 2 {
                assert!(resolved);
            }
            if mode != "grouped" {
                println!("exchange-paired survivors={survivors}/{}", 16 * samples);
                let paired_resolved = compare(&paired_rows, exact);
                if slices == 2 {
                    assert!(paired_resolved);
                }
            }
        }
    }
}

#[test]
fn exhaustive_grouping_matches_site_trace() {
    let model = ring(2);
    let mut kernel = FourierKernel::from_hubbard(&model, MomentumGrid::chain(4).unwrap()).unwrap();
    let mut sums = [C64::default(); 3];
    for bits in 0..256 {
        let fields: Vec<_> = (0..8)
            .map(|i| if bits & (1 << i) == 0 { -1 } else { 1 })
            .collect();
        kernel.set_fields(&fields).unwrap();
        for (sum, sample) in sums.iter_mut().zip(grouped(&kernel)) {
            *sum += sample;
        }
    }
    assert!(sums[0].re > 0.0);
    for (i, exact) in reference(&model).into_iter().enumerate() {
        let error = (sums[i + 1] - sums[0].scale(exact)).abs() / sums[0].re;
        println!("observable={i} exact={exact:.12} error={error:.3e}");
        assert!(error < 1e-12);
    }
}
