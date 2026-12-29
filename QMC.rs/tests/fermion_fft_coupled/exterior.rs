//! Small-ring FFT path regrouping. Antisymmetrize before multiplying slices.
use super::*;

fn basis(v: usize, n: usize) -> Vec<u64> {
    (0..1u64 << v)
        .filter(|x| x.count_ones() as usize == n)
        .collect()
}

// Pair the first incoming momentum with each outgoing momentum in turn.
// Crossing the earlier outgoing lines gives the alternating sign.
fn link(k: &FourierKernel, spin: usize, mut out: u64, input: u64) -> C64 {
    if input == 0 {
        return C64::real(1.0);
    }
    let i = input.trailing_zeros() as usize;
    let all = out;
    let mut sign = 1.0;
    let mut sum = C64::default();
    while out != 0 {
        let j = out.trailing_zeros() as usize;
        // Move the symmetric D W D cut to D² W for the spin insertion.
        let x = k
            .element(0, spin, j, i)
            .scale(sign * k.half_kinetic(j) / k.half_kinetic(i));
        sum += x * link(k, spin, all ^ (1 << j), input & (input - 1));
        sign = -sign;
        out &= out - 1;
    }
    sum
}

// Exact field sum on one time plane. The two spins share the SAME field.
fn plane(grid: &MomentumGrid, n: usize, u: f64) -> DMatrix<f64> {
    let v = grid.site_count();
    let mut k = FourierKernel::new(grid.clone(), 1.0, 0.0, u, 0.0625, 2).unwrap();
    let states = basis(v, n);
    let d = states.len();
    let size = d * d;
    let mut a = vec![C64::default(); size * size];
    for bits in 0..1usize << v {
        let field: Vec<_> = (0..v)
            .map(|i| if bits & (1 << i) == 0 { -1 } else { 1 })
            .collect();
        k.refresh_slice(0, &field);
        let [up, down] = [0, 1].map(|s| {
            let mut w = vec![C64::default(); size];
            for (j, &input) in states.iter().enumerate() {
                for (i, &out) in states.iter().enumerate() {
                    w[j * d + i] = link(&k, s, out, input);
                }
            }
            w
        });
        for (col, column) in a.chunks_exact_mut(size).enumerate() {
            for (r, block) in column.chunks_exact_mut(d).enumerate() {
                let y = down[col / d * d + r];
                for (x, &b) in block.iter_mut().zip(&up[(col % d) * d..]) {
                    *x += b * y;
                }
            }
        }
    }
    // Spatial inversion pairs conjugates. Retain the shifted Hirsch constant.
    let scale = (-u * v as f64 * k.beta() / (4 * k.slices()) as f64).exp() / (1usize << v) as f64;
    DMatrix::from_iterator(
        size,
        size,
        a.into_iter().map(|x| {
            assert!(x.im.abs() * scale < 1e-12);
            x.re * scale
        }),
    )
}

fn propagate(mut rho: DMatrix<f64>, l: usize) -> (DMatrix<f64>, f64) {
    assert!(l.is_power_of_two());
    let mut log = 0.0;
    for _ in 0..l.trailing_zeros() {
        rho = &rho * &rho;
        let scale = rho.amax();
        assert!(scale.is_finite() && scale > 0.0);
        rho /= scale;
        log = 2.0 * log + scale.ln();
    }
    let z = rho.trace();
    assert!(z.is_finite() && z > 0.0);
    (rho / z, log + z.ln())
}

fn measure(rho: &DMatrix<f64>, grid: &MomentumGrid, n: usize) -> [f64; 2] {
    let v = grid.site_count();
    let pi = grid.index(&grid.dims().iter().map(|x| x / 2).collect::<Vec<_>>());
    let states = basis(v, n);
    let d = states.len();
    let mut step = 0.0;
    let mut q = DMatrix::zeros(d * d, d * d);
    for i in 0..d * d {
        let x = states[i % d] | (states[i / d] << v);
        for s in [0, v] {
            let occ = |k| ((x >> (s + k)) & 1u64) as f64;
            step += (occ(0) - occ(pi)) * rho[(i, i)];
            for k in 0..v {
                if let Some((y, sign)) = hop_sign(x, s + k, s + grid.difference(k, pi)) {
                    let j = states.binary_search(&(y % (1 << v))).unwrap()
                        + d * states.binary_search(&(y >> v)).unwrap();
                    q[(j, i)] = if s == 0 { sign } else { -sign };
                }
            }
        }
    }
    [step, (&q * &q).dot(rho) / (4 * v) as f64]
}

// Free half filling only. A pair (k,k+Q) contributes zero, one or two
// particles. Only singly occupied pairs contribute to the spin trace.
// Scale out each orbital's larger Boltzmann factor before multiplying.
fn positive_free(k: &FourierKernel, q: usize) -> (f64, [f64; 2]) {
    assert_eq!(k.interaction(), 0.0);
    let v = k.site_count();
    let n = v / 2;
    let mut coeff = vec![[0.0; 4]; n + 1];
    coeff[0][0] = 1.0;
    let mut log = 0.0;
    for i in 0..v {
        let j = k.grid().difference(i, q);
        assert!(i != j && k.grid().difference(j, q) == i);
        if i > j {
            continue;
        }
        let mut next = vec![[0.0; 4]; n + 1];
        let [a, b] = [i, j].map(|p| {
            let x = 2.0 * k.slices() as f64 * k.half_kinetic(p).ln();
            log += x.max(0.0);
            [(-x.max(0.0)).exp(), x.min(0.0).exp()]
        });
        for (m, &[z, zero, pi, spin]) in coeff.iter().enumerate() {
            for (r, &x) in a.iter().enumerate() {
                for (s, &y) in b.iter().enumerate() {
                    if m + r + s > n {
                        continue;
                    }
                    let row = &mut next[m + r + s];
                    row[0] += x * y * z;
                    row[1] += x * y * (zero + if i == 0 { r as f64 * z } else { 0.0 });
                    row[2] += x * y * (pi + if j == q { s as f64 * z } else { 0.0 });
                    row[3] += x * y * (spin + if r != s { z } else { 0.0 });
                }
            }
        }
        coeff = next;
    }
    let [z, zero, pi, spin] = coeff[n];
    assert!(z.is_finite() && z > 0.0);
    (
        log + z.ln(),
        [2.0 * (zero - pi) / z, spin / (2 * v) as f64 / z],
    )
}

#[test]
fn free_square() {
    let grid = MomentumGrid::square(8, 8).unwrap();
    let q = grid.index(&[4, 4]);
    let k = FourierKernel::new(grid, 1.0, 0.0, 0.0, 32.0, 1024).unwrap();
    let (log, obs) = positive_free(&k, q);
    // 25 filled levels, 7 of 14 zero modes. Bound excited weight by
    // allowing any defects among the 50 gapped levels, ignoring fixed N.
    let mut ground = 0.0;
    for x in 0..8 {
        for y in 0..8 {
            let c = |i| (std::f64::consts::FRAC_PI_4 * i as f64).cos();
            ground += (2.0 * (c(x) + c(y))).max(0.0);
        }
    }
    let log0 = 32.0 * ground + 3432.0_f64.ln();
    let s0 = (25.0 + 14.0 * 0.5 * 7.0 / 13.0) / 128.0;
    let bound = (50.0 * (-32.0 * (2.0 - 2.0_f64.sqrt())).exp().ln_1p()).exp_m1();
    println!(
        "8x8 free log={log:.14} obs={obs:.14?} delta_log={} delta_s={} bound={bound:e}",
        log - log0,
        obs[1] - s0
    );
    assert!((0.0..bound).contains(&(log - log0)));
    assert!((obs[0] - 2.0).abs() <= 4.0 * bound && (obs[1] - s0).abs() <= 0.25 * bound);
}

#[test]
fn free() {
    let v = 6;
    let states = basis(v, 3);
    let mut k = kernel(v, 2, 0.0);
    k.refresh_slice(0, &[1; 6]);
    let single = DMatrix::from_fn(20, 20, |i, j| link(&k, 0, states[i], states[j]).re);
    for l in [16, 64, 128, 256, 512, 1024] {
        let beta = l as f64 / 32.0;
        let mut z = 0.0;
        let mut step = 0.0;
        let mut spin = 0.0;
        for &x in &states {
            let occ = |i: usize| ((x >> i) & 1) as f64;
            let e = (0..v)
                .map(|i| 2.0 * occ(i) * (std::f64::consts::TAU * i as f64 / v as f64).cos())
                .sum::<f64>();
            let w = (beta * e).exp();
            z += w;
            step += 2.0 * w * (occ(0) - occ(v / 2));
            spin += w
                * (0..v)
                    .map(|i| occ(i) * (1.0 - occ((i + v / 2) % v)))
                    .sum::<f64>()
                / (2 * v) as f64;
        }
        let (p, log) = propagate(single.clone(), l);
        let obs = measure(&p.kronecker(&p), k.grid(), 3);
        let err = (log - z.ln()).exp_m1().abs();
        let (lp, pair) = positive_free(&kernel(v, l, 0.0), v / 2);
        let ep = (lp - z.ln()).exp_m1().abs();
        assert!(ep < 1e-10);
        assert!((pair[0] - step / z).abs() < 1e-12 && (pair[1] - spin / z).abs() < 1e-12);
        println!("beta={beta} relative={err:e} positive={ep:e} obs={obs:.12?}");
        assert!(err < 1e-10);
        assert!((obs[0] - step / z).abs() < 1e-12 && (obs[1] - spin / z).abs() < 1e-12);
    }
}

#[test]
fn interacting() {
    for (dims, n) in [
        (&[4][..], 2),
        (&[6][..], 3),
        (&[8][..], 2),
        (&[2, 2][..], 2),
        (&[4, 2][..], 2),
    ] {
        let grid = MomentumGrid::new(dims).unwrap();
        for u in [1.0, 20.0] {
            let start = std::time::Instant::now();
            let (rho, log) = propagate(plane(&grid, n, u), 1024);
            let obs = measure(&rho, &grid, n);
            let fft = start.elapsed();
            let model = HubbardModel::new(
                CsrGraph::hypercubic(dims, true).unwrap(),
                1.0,
                u,
                0.0,
                32.0,
                1024,
            )
            .unwrap();
            let (target, reference) = site_observables(&model, n, dims[0]);
            let errors = [
                (log - reference).abs(),
                (obs[0] - target[0]).abs(),
                (obs[1] - target[1]).abs(),
            ];
            println!("dims={dims:?} N={n} U={u} logZ={log:.12} FFT={obs:.12?} site={target:.12?} errors={errors:?} fft={fft:?} total={:?}",start.elapsed());
            assert!(errors.into_iter().all(|x| x < 1e-9));
        }
    }
}
