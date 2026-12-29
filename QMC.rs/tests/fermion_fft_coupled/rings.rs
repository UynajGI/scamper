//! Even rings. Independent site trace and a fixed-N sum of FFT paths.
use super::*;
use carlo_rs::{Context, Run, RunConfig, RunId, TaskId};
use qmc_rs::fermion::fft::{resolved_ratio, RingRun};

#[path = "exterior.rs"]
mod exterior;

// Site-basis reference. Odd separations have coefficient 2/V in n0-npi.
fn site_trace(model: &HubbardModel, n: usize) -> [f64; 2] {
    site_observables(model, n, model.site_count()).0
}

fn site_observables(model: &HubbardModel, n: usize, width: usize) -> ([f64; 2], f64) {
    let v = model.site_count();
    let parity = |r: usize| (r % width + r / width) % 2;
    let states: Vec<_> = (0..1u64 << (2 * v))
        .filter(|x| (x >> v).count_ones() as usize == n && x.count_ones() as usize == 2 * n)
        .collect();
    let size = states.len();
    let mut k = DMatrix::<f64>::zeros(size, size);
    let mut step = k.clone();
    let mut pot = k.clone();
    let mut spin = k.clone();
    for (i, &x) in states.iter().enumerate() {
        let mut m = 0.0;
        let mut energy = 0.0;
        for r in 0..v {
            let a = ((x >> r) & 1) as f64;
            let b = ((x >> (r + v)) & 1) as f64;
            m += if parity(r) == 0 { a - b } else { b - a };
            energy += (a - 0.5) * (b - 0.5);
            for s in [0, v] {
                for dest in (0..v).filter(|&d| parity(d) != parity(r)) {
                    if let Some((out, sign)) = hop_sign(x, s + r, s + dest) {
                        let j = states.binary_search(&out).unwrap();
                        step[(j, i)] += 2.0 * sign / v as f64;
                    }
                }
                for nb in model.graph().neighbors(r) {
                    if let Some((out, sign)) = hop_sign(x, s + r, s + nb.site) {
                        let j = states.binary_search(&out).unwrap();
                        k[(j, i)] -= sign * model.hopping() * model.graph().edge(nb.edge).weight;
                    }
                }
            }
        }
        pot[(i, i)] = (-model.delta_tau() * model.interaction() * energy).exp();
        spin[(i, i)] = m * m / (4 * v) as f64;
    }
    let h = (k * (-0.5 * model.delta_tau())).exp();
    // Use the largest factor attainable in this sector. The half-filled
    // bound would underflow after 1024 slices at quarter filling, U=20.
    let shift = pot.amax().ln();
    pot *= (-shift).exp();
    let t = &h * &pot * &h;
    let rest = t.pow((model.slices() - 1) as u32);
    let rho = t * &rest;
    let z = rho.trace();
    assert!(z.is_finite() && z > 0.0);
    (
        [
            (step * rho).trace() / z,
            (spin * pot * &h * rest * h).trace() / z,
        ],
        z.ln() + model.slices() as f64 * shift,
    )
}

// P at the potential cut, stored column-major. A slice acts as D² W.
// Divide out a common scalar after each slice and carry it in log space.
fn product(k: &mut FourierKernel, spin: usize) -> (Vec<C64>, f64) {
    let v = k.site_count();
    let mut p = vec![C64::default(); v * v];
    for i in 0..v {
        p[i * v + i] = C64::real(1.0);
    }
    let mut buf = vec![C64::default(); v];
    let mut log = 0.0;
    for l in 0..k.slices() {
        let mut scale = 0.0_f64;
        for col in p.chunks_mut(v) {
            k.convolve(l, spin, col, &mut buf);
            for (i, x) in col.iter_mut().enumerate() {
                *x = buf[i].scale(k.half_kinetic(i).powi(2) / v as f64);
                scale = scale.max(x.abs());
            }
        }
        assert!(scale.is_finite() && scale > 0.0);
        for x in &mut p {
            *x = x.scale(1.0 / scale);
        }
        log += scale.ln();
    }
    (p, log)
}

// B_j=P(e_{j-1}I-B_{j-1}), e_j=tr(B_j)/j. Differentiate for
// P(x)=exp(xQ)P with Q the pi shift. e'_j=tr(Q B_j).
fn sector(k: &mut FourierKernel, spin: usize, n: usize) -> ([C64; 4], f64) {
    let (p, log) = product(k, spin);
    let v = k.site_count();
    let pi = v / 2;
    let shift = |i| (i + pi) % v;
    let mut b = vec![C64::default(); v * v];
    let mut db = b.clone();
    let mut next = b.clone();
    let mut dn = b.clone();
    let mut e = C64::real(1.0);
    let mut de = C64::default();
    for j in 1..=n {
        for col in 0..v {
            for row in 0..v {
                let index = col * v + row;
                let mut x = p[index] * e;
                let mut y = p[index] * de;
                for r in 0..v {
                    x = x - p[r * v + row] * b[col * v + r];
                    y = y - p[r * v + row] * db[col * v + r];
                }
                next[index] = x;
                dn[index] = y;
            }
            for row in 0..v {
                dn[col * v + row] += next[col * v + shift(row)];
            }
        }
        std::mem::swap(&mut b, &mut next);
        std::mem::swap(&mut db, &mut dn);
        e = (0..v)
            .map(|i| b[i * v + i])
            .sum::<C64>()
            .scale(1.0 / j as f64);
        de = (0..v).map(|i| b[i * v + shift(i)]).sum();
    }
    let second = (0..v).map(|i| db[i * v + shift(i)]).sum();
    ([e, b[0] - b[pi * v + pi], de, second], log * n as f64)
}

fn sum_paths(k: &mut FourierKernel, n: usize) -> ([C64; 3], f64) {
    let ([a, x, m, s], la) = sector(k, 0, n);
    let ([b, y, h, t], lb) = sector(k, 1, n);
    (
        [
            a * b,
            x * b + a * y,
            (s * b + a * t - (m * h).scale(2.0)).scale(0.25 / k.site_count() as f64),
        ],
        la + lb,
    )
}

#[derive(Default)]
struct Sum {
    log: Option<f64>,
    values: [C64; 3],
}
impl Sum {
    fn add(&mut self, (values, log): ([C64; 3], f64)) {
        let old = self.log.unwrap_or(log);
        let max = old.max(log);
        for (a, b) in self.values.iter_mut().zip(values) {
            *a = a.scale((old - max).exp()) + b.scale((log - max).exp());
        }
        self.log = Some(max);
    }
}

fn kernel(v: usize, l: usize, u: f64) -> FourierKernel {
    FourierKernel::new(
        MomentumGrid::chain(v).unwrap(),
        1.0,
        0.0,
        u,
        l as f64 / 32.0,
        l,
    )
    .unwrap()
}

#[test]
fn scaling_and_free_boundary() {
    // Constant fields give opposite scalar factors for the two spins.
    // At t=0 the result is just two independent uniform fixed-N subsets.
    let mut k =
        FourierKernel::new(MomentumGrid::chain(6).unwrap(), 0.0, 0.0, 20.0, 32.0, 1024).unwrap();
    k.set_fields(&vec![1; 6144]).unwrap();
    let unscaled = dense_propagator(&k, 0);
    let (x, log) = sum_paths(&mut k, 3);
    println!("unscaled={:?} log={log:e} scaled={x:?}", unscaled[0]);
    assert!(!unscaled[0].abs().is_finite());
    for (value, exact) in x.into_iter().zip([400.0, 0.0, 60.0]) {
        assert!((value.scale(log.exp()) - C64::real(exact)).abs() < 1e-8);
    }
    // Compare the scaled single-spin trace to a positive subset sum. This
    // checks the absolute partition weight even when ratios look plausible.
    for l in [16, 64, 128, 256, 512, 1024] {
        let mut k = kernel(6, l, 0.0);
        k.set_fields(&vec![1; 6 * l]).unwrap();
        let ([z, ..], log) = sector(&mut k, 0, 3);
        let exact = (0u32..64)
            .filter(|bits| bits.count_ones() == 3)
            .map(|bits| {
                let e = (0..6)
                    .filter(|i| bits & (1 << i) != 0)
                    .map(|i| 2.0 * (std::f64::consts::TAU * i as f64 / 6.0).cos())
                    .sum::<f64>();
                (k.beta() * e).exp()
            })
            .sum::<f64>();
        let error = (z.scale(log.exp() / exact) - C64::real(1.0)).abs();
        println!("free beta={} relative={error:e}", k.beta());
        if l <= 64 {
            assert!(error < 1e-10);
        }
    }
}

#[test]
fn exact_six() {
    let mut k = kernel(6, 2, 1.0);
    let mut total = Sum::default();
    for bits in 0..4096 {
        let fields: Vec<_> = (0..12)
            .map(|i| if bits & (1 << i) == 0 { -1 } else { 1 })
            .collect();
        k.set_fields(&fields).unwrap();
        total.add(sum_paths(&mut k, 3));
    }
    let target = site_trace(
        &HubbardModel::new(CsrGraph::chain(6, true).unwrap(), 1.0, 1.0, 0.0, 0.0625, 2).unwrap(),
        3,
    );
    for (x, t) in total.values[1..].iter().zip(target) {
        let err = (*x / total.values[0] - C64::real(t)).abs();
        println!("exact={t:.12} err={err:e}");
        assert!(err < 1e-12);
    }
}

fn ffbs(k: FourierKernel, n: usize, seed: u64, ordered: bool, samples: usize) -> [C64; 3] {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let (v, l) = (k.site_count(), k.slices());
    let mut s = CoupledWorldlineSampler::new(k, n, FieldUpdate::Gibbs, &mut rng).unwrap();
    if ordered {
        let fields: Vec<_> = [1, -1].into_iter().cycle().take(v * l).collect();
        let image: Vec<_> = (0..n).cycle().take(2 * n).collect();
        let paths: Vec<_> = image.iter().map(|&i| vec![i; l]).collect();
        s.set_configuration(&fields, &paths, &image).unwrap();
    }
    let c = RunConfig {
        thermalization_sweeps: 128,
        measurement_sweeps: samples as u64,
        binsize: 8,
        base_seed: seed,
        ..Default::default()
    };
    let mut run = Run::from_parts(
        Context::new_with_binsize(rng, 128, 8),
        RingRun::new(s).unwrap(),
        TaskId::new(0),
        RunId::new(seed),
        c,
    );
    run.run(128 + samples as u64);
    let out = run.finalize(seed);
    ["fft_phase", "fft_signed_step", "fft_signed_szz"].map(|key| {
        let r = out.get_complex(key).unwrap();
        C64::new(r.re.mean, r.im.mean)
    })
}

#[test]
fn window() {
    scan(&[2, 8, 16]);
}

#[test]
fn transition() {
    scan(&[4, 6]);
}

fn scan(lengths: &[usize]) {
    let first = std::env::var("FFT_WINDOW_SEED").map_or(40001, |s| s.parse::<u64>().unwrap());
    let samples = 1024;
    let mut failures = 0;
    for (v, n) in [(6, 3), (8, 2)] {
        for &l in lengths {
            let start = std::time::Instant::now();
            let model = HubbardModel::new(
                CsrGraph::chain(v, true).unwrap(),
                1.0,
                1.0,
                0.0,
                l as f64 / 32.0,
                l,
            )
            .unwrap();
            let target = site_trace(&model, n);
            println!("V={v} N={n} L={l} exact={target:.9?} {:?}", start.elapsed());
            for mode in 0..3 {
                let start = std::time::Instant::now();
                let mut rows = Vec::new();
                let mut sums = Vec::new();
                let mut k = kernel(v, l, 1.0);
                for seed in first + mode * 100..first + mode * 100 + 16 {
                    if mode < 2 {
                        rows.push(ffbs(k.clone(), n, seed, mode == 1, samples));
                        continue;
                    }
                    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
                    let mut fields = vec![1; l * v];
                    let mut sum = Sum::default();
                    for _ in 0..samples {
                        for x in &mut fields {
                            *x = if rng.random() { 1 } else { -1 };
                        }
                        k.set_fields(&fields).unwrap();
                        sum.add(sum_paths(&mut k, n));
                    }
                    sums.push(sum);
                }
                if mode == 2 {
                    let max = sums
                        .iter()
                        .map(|s| s.log.unwrap())
                        .fold(f64::NEG_INFINITY, f64::max);
                    for s in sums {
                        rows.push(
                            s.values
                                .map(|x| x.scale((s.log.unwrap() - max).exp() / samples as f64)),
                        );
                    }
                }
                let (d, se) = stats(rows.iter().map(|r| r[0]));
                print!(
                    "mode={mode} {:.3}s d={:.6}{:+.6}i se={se:.6} sig={:.2}",
                    start.elapsed().as_secs_f64(),
                    d.re,
                    d.im,
                    d.abs() / se
                );
                for (i, t) in target.into_iter().enumerate() {
                    let pairs: Vec<_> = rows.iter().map(|r| [r[0], r[i + 1]]).collect();
                    let (res, err) = stats(rows.iter().map(|r| r[i + 1] - r[0].scale(t)));
                    let z = res.abs() / err;
                    if let Some((r, e)) = resolved_ratio(&pairs) {
                        print!(" {:.7}{:+.6}i±{e:.7} z={z:.3}", r.re, r.im);
                        if z >= 3.0 || !z.is_finite() {
                            failures += 1;
                        }
                    } else {
                        print!(" reject z={z:.3}");
                        if mode == 2 {
                            failures += 1;
                        }
                    }
                }
                println!();
            }
        }
    }
    assert_eq!(failures, 0);
}
