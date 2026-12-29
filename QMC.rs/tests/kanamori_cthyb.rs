//! Independent, finite-bath acceptance tests for the matrix sampler.
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::impurity::fermionic::{
    BathLevel, KanamoriInteraction, MatrixCthyb, MultiOrbitalCthyb, MultiOrbitalSiam,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

const BETA: f64 = 2.;
const U: f64 = 3.;
const EPS: f64 = -0.65;
const LEVEL: f64 = 0.38;
const V: f64 = 0.52;
const BINS: usize = 4;
// n per flavour, D per orbital, then four flavour-averaged Green bins.
type Values = [f64; 2 + BINS];

// Grand canonical ED in fixed (N_up,N_down) sectors, up to 4096 states.
// Build both non-diagonal elements directly in each spectator sector.
// No local-trace, interaction tensor or bath kernel code enters this reference.
fn ed(
    beta: f64,
    eps: f64,
    u: f64,
    j: f64,
    levels: &[(f64, f64)],
    exchange: bool,
    transfer: bool,
) -> Values {
    let modes = 4 * (levels.len() + 1);
    let stride = modes / 2 + 1;
    let mut states = vec![vec![]; stride * stride];
    let mut row = vec![0; 1 << modes];
    for (s, r) in row.iter_mut().enumerate() {
        let block =
            (s & 0x5555).count_ones() as usize * stride + (s & 0xaaaa).count_ones() as usize;
        *r = states[block].len();
        states[block].push(s);
    }
    let spectra: Vec<_> = states
        .iter()
        .map(|basis| {
            let mut h = DMatrix::<f64>::zeros(basis.len(), basis.len());
            for (i, &s) in basis.iter().enumerate() {
                let n = |bit: usize| ((s >> bit) & 1) as f64;
                let [a, b, c, d] = [n(0), n(1), n(2), n(3)];
                h[(i, i)] = eps * (a + b + c + d)
                    + u * (a * b + c * d)
                    + (u - 2. * j) * (a * d + b * c)
                    + (u - 3. * j) * (a * c + b * d);
                match s & 15 {
                    6 | 9 if exchange => h[(row[s ^ 15], i)] = -j,
                    3 | 12 if transfer => h[(row[s ^ 15], i)] = j,
                    _ => {}
                }
                for (l, &(energy, v)) in levels.iter().enumerate() {
                    let offset = 4 * (l + 1);
                    h[(i, i)] += energy * ((s >> offset) & 15).count_ones() as f64;
                    for f in 0..4 {
                        if n(f) != n(f + offset) {
                            let between = (s >> (f + 1)) & ((1 << (offset - 1)) - 1);
                            let dest = s ^ (1 << f) ^ (1 << (f + offset));
                            h[(row[dest], i)] = v * (-1_f64).powi(between.count_ones() as i32);
                        }
                    }
                }
            }
            SymmetricEigen::new(h)
        })
        .collect();
    let mut out = [0.; 6];
    let mut z = 0.;
    for (block, eig) in spectra.iter().enumerate() {
        let q = &eig.eigenvectors;
        for (i, &e) in eig.eigenvalues.iter().enumerate() {
            let w = (-beta * e).exp();
            z += w;
            for (r, s) in states[block].iter().enumerate() {
                if s & 1 == 0 {
                    continue;
                }
                let p = w * q[(r, i)].powi(2);
                out[0] += p;
                if s & 2 != 0 {
                    out[1] += p;
                }
            }
        }
        let Some(next) = spectra.get(block + stride) else {
            continue;
        };
        // Create the first impurity mode (no preceding parity string).
        let mut created = DMatrix::zeros(next.eigenvalues.len(), q.ncols());
        for (r, &s) in states[block].iter().enumerate() {
            if s & 1 == 0 {
                created.row_mut(row[s + 1]).copy_from(&q.row(r));
            }
        }
        let op = next.eigenvectors.transpose() * created;
        for (i, &e) in eig.eigenvalues.iter().enumerate() {
            for (k, &end) in next.eigenvalues.iter().enumerate() {
                let x = (e - end) * beta / BINS as f64;
                let integral = if x == 0. { 1. } else { x.exp_m1() / x };
                for (b, g) in out[2..].iter_mut().enumerate() {
                    *g -= op[(k, i)].powi(2) * (-beta * e + b as f64 * x).exp() * integral;
                }
            }
        }
    }
    out.map(|v| v / z)
}

// Independent chains are the jackknife units. Keep signed numerator and
// denominator together, including rejected proposals and Green-sector visits.
fn estimate(chains: &[(Values, f64)]) -> (Values, Values) {
    let ratio = |omit: usize| {
        let mut sums = [0.; 6];
        let mut norm = 0.;
        for (i, (v, d)) in chains.iter().enumerate() {
            if i == omit {
                continue;
            }
            norm += d;
            for (s, x) in sums.iter_mut().zip(v) {
                *s += x;
            }
        }
        assert!(norm > 0.);
        sums.map(|s| s / norm)
    };
    let n = chains.len() as f64;
    let reps: Vec<_> = (0..chains.len()).map(ratio).collect();
    let error = std::array::from_fn(|i| {
        let mean = reps.iter().map(|v| v[i]).sum::<f64>() / n;
        ((n - 1.) / n * reps.iter().map(|v| (v[i] - mean).powi(2)).sum::<f64>()).sqrt()
    });
    (ratio(usize::MAX), error)
}

fn outputs(model: MatrixCthyb, seed: u64, warmup: usize, steps: usize) -> Vec<carlo_rs::Results> {
    use carlo_rs::{Context, Run, RunConfig, RunId, TaskId};
    let mut results = Vec::new();
    assert_eq!(warmup % 4, 0);
    let cfg = RunConfig {
        thermalization_sweeps: (warmup / 4) as u64,
        measurement_sweeps: steps as u64,
        binsize: 100,
        ..Default::default()
    };
    assert_eq!(steps % cfg.binsize, 0);
    for run in 0..12 {
        let rng = Xoshiro256PlusPlus::seed_from_u64(seed + run);
        let ctx = Context::new_with_binsize(rng, cfg.thermalization_sweeps, cfg.binsize);
        let mut chain = Run::from_parts(ctx, model.clone(), TaskId(0), RunId(run), cfg.clone());
        chain.run(cfg.thermalization_sweeps + cfg.measurement_sweeps);
        assert_eq!(
            chain.context().attempted_updates(),
            (warmup + 4 * steps) as u64
        );
        assert_eq!(chain.mc().runtime_error(), None);
        results.push(chain.finalize(seed + run));
    }
    results
}

fn sample(model: MatrixCthyb, seed: u64, warmup: usize, steps: usize) -> (Values, Values) {
    use carlo_rs::evaluable::paired_ratio;
    let mut chains = Vec::new();
    let mut order = 0.;
    let mut sign = 0.;
    let mut visits = 0.;
    let start = std::time::Instant::now();
    for out in outputs(model, seed, warmup, steps) {
        let norm = out.get("MatrixDenominator").unwrap().mean;
        assert!(norm > 0.);
        visits += norm;
        sign += out.get("MatrixSign").unwrap().mean * steps as f64;
        order += out.get("MatrixOrder").unwrap().mean;
        let occ = &out.get_array("MatrixOccupations").unwrap().elements;
        let f = occ.len() * 2 / 3;
        let mut sums = [0.; 6];
        sums[0] = occ[..f].iter().map(|e| e.mean).sum::<f64>() / f as f64;
        sums[1] = occ[f..].iter().map(|e| e.mean).sum::<f64>() / (f / 2) as f64;
        let green = &out.get_array("MatrixGreen").unwrap().elements;
        assert_eq!(green.len(), f * BINS);
        for (i, g) in green.iter().enumerate() {
            sums[2 + i % BINS] += g.mean / f as f64;
        }
        chains.push((sums, norm));
    }
    eprintln!(
        "Carlo {:?} for {} attempts",
        start.elapsed(),
        12 * (warmup + 4 * steps)
    );
    let result = estimate(&chains);
    for i in 0..6 {
        let pairs: Vec<_> = chains.iter().map(|(v, d)| [v[i], 0., *d, 0.]).collect();
        let r = paired_ratio(&pairs, 1e-12).unwrap();
        assert!((r.mean[0] - result.0[i]).abs() < 1e-13);
        assert!((r.covariance[0][0].sqrt() - result.1[i]).abs() < 1e-13);
    }
    eprintln!(
        "seed={seed} order={} extended sign={} values={:?} stderr={:?}",
        order / visits,
        sign / (12 * steps) as f64,
        result.0,
        result.1
    );
    assert!(order / visits > 0.1);
    assert!(sign / (12 * steps) as f64 > 0.9);
    result
}

fn bath() -> Vec<Vec<BathLevel>> {
    vec![vec![BathLevel::new(LEVEL, V).unwrap()]; 2]
}
fn matrix(j: f64) -> MatrixCthyb {
    MatrixCthyb::kanamori(
        BETA,
        &[EPS; 2],
        KanamoriInteraction::new(U, U - 2. * j, j, j).unwrap(),
        bath(),
        BINS,
    )
    .unwrap()
}

#[test]
fn finite_bath_full_kanamori() {
    let j = 0.92;
    let reference = |flip, pair| ed(BETA, EPS, U, j, &[(LEVEL, V)], flip, pair);
    let exact = reference(true, true);
    let diagonal = reference(false, false);
    let no_exchange = reference(false, true);
    let no_transfer = reference(true, false);
    eprintln!("without exchange={no_exchange:?} without transfer={no_transfer:?}");
    eprintln!("ED={exact:?} projected={diagonal:?}");
    let (v, err) = sample(matrix(j), 7191, 2000, 12000);
    for i in 0..6 {
        assert!(err[i] > 0. && err[i] < 0.015);
        assert!((v[i] - exact[i]).abs() < 5. * err[i], "observable {i}");
    }
    assert!((v[0] - diagonal[0]).abs() > 5. * err[0]);
    assert!((v[0] - no_exchange[0]).abs() > 5. * err[0]);
    assert!((v[1] - no_transfer[1]).abs() > 5. * err[1]);
}

#[test]
#[ignore = "long TRIQS spin-resolved static density comparison"]
fn triqs_spin_density() {
    use qmc_rs::impurity::fermionic::LocalMatrixTrace;
    // TRIQS a6af3618 test/python/measure_static.py, orbitals interleaved by spin.
    let mut h = DMatrix::zeros(16, 16);
    for s in 0..16usize {
        let n = |i: usize| ((s >> i) & 1) as f64;
        h[(s, s)] = -0.95 * (n(0) + n(2)) - 1.05 * (n(1) + n(3)) + 2. * (n(0) * n(1) + n(2) * n(3));
        for f in 0..2 {
            if n(f) != n(f + 2) {
                h[(s ^ (5 << f), s)] = 0.1 * (1. - 2. * n(f + 1));
            }
        }
    }
    let bath = vec![
        BathLevel::new(-2.3, 1.).unwrap(),
        BathLevel::new(2.3, 1.).unwrap(),
    ];
    let model = MatrixCthyb::new(
        LocalMatrixTrace::new(10., 4, h).unwrap(),
        vec![bath; 2],
        BINS,
    )
    .unwrap();
    let outputs = outputs(model.with_spin_swaps(), 43120, 10000, 45000);
    let archived = [
        0.3636130779184979,
        0.6516427305627271,
        0.3183043884734249,
        0.6869105594400624,
    ];
    // Independent NumPy ED of 12 modes in (N_up, N_down) blocks.
    let ed = [0.3460329431400303, 0.65396705685997];
    for (f, reference) in archived.into_iter().enumerate() {
        let pairs: Vec<_> = outputs
            .iter()
            .map(|r| {
                [
                    r.get_array("MatrixOccupations").unwrap().elements[f].mean,
                    0.,
                    r.get("MatrixDenominator").unwrap().mean,
                    0.,
                ]
            })
            .collect();
        let r = carlo_rs::evaluable::paired_ratio(&pairs, 1e-12).unwrap();
        let error = r.covariance[0][0].sqrt();
        let x = r.mean[0];
        eprintln!(
            "flavour={f} density={x} stderr={error} ED={} MC-archive={}",
            ed[f % 2],
            x - reference
        );
        eprintln!("archive gap in local SE only: {}", (x - reference) / error);
        assert!(error > 0. && error < 0.02 && (x - ed[f % 2]).abs() < 5. * error);
    }
    // Orbital exchange and particle-hole combined with spin reversal.
    // Form contrasts within each chain to retain covariance between flavours.
    for (i, j, scale, target) in [
        (0, 2, -1., 0.),
        (1, 3, -1., 0.),
        (0, 1, 1., 1.),
        (2, 3, 1., 1.),
    ] {
        let pairs: Vec<_> = outputs
            .iter()
            .map(|r| {
                let n = &r.get_array("MatrixOccupations").unwrap().elements;
                [
                    n[i].mean + scale * n[j].mean,
                    0.,
                    r.get("MatrixDenominator").unwrap().mean,
                    0.,
                ]
            })
            .collect();
        let r = carlo_rs::evaluable::paired_ratio(&pairs, 1e-12).unwrap();
        let error = r.covariance[0][0].sqrt();
        let residual = r.mean[0] - target;
        let archive = archived[i] + scale * archived[j] - target;
        eprintln!("contrast {i},{j}: MC={residual} stderr={error} archive={archive}");
        assert!(error > 0. && error < 0.02 && residual.abs() < 5. * error);
    }
}

#[test]
#[ignore = "long TRIQS O_tau endpoint comparison"]
fn triqs_static_endpoint() {
    let model = MatrixCthyb::kanamori(
        2.1,
        &[-2.],
        KanamoriInteraction::new(5., 5., 0., 0.).unwrap(),
        vec![vec![
            BathLevel::new(0., 2.).unwrap(),
            BathLevel::new(4., 5.).unwrap(),
        ]],
        BINS,
    )
    .unwrap();
    let (v, err) = sample(model, 32901, 4000, 20000);
    // TRIQS a6af3618 test/python/O_tau_ins.ref.h5, O_tau/data[0,0].
    // No archived uncertainty. Use independent 64-state ED for acceptance.
    let archived = 0.30098177524027736;
    eprintln!("O_tau endpoint MC-archive={}", v[1] - archived);
    for (i, exact) in [0.5792817687114694, 0.3062537244608489]
        .into_iter()
        .enumerate()
    {
        assert!(err[i] > 0. && err[i] < 0.015);
        assert!((v[i] - exact).abs() < 5. * err[i]);
    }
}

#[test]
fn density_limit_matches_segments() {
    let model = MultiOrbitalSiam::new(vec![EPS; 2], vec![vec![U; 2]; 2], bath(), BETA)
        .unwrap()
        .with_interaction(KanamoriInteraction::new(U, U, 0., 0.).unwrap())
        .unwrap();
    let mut chains = Vec::new();
    for run in 0..12 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(8120 + run);
        let mut solver = MultiOrbitalCthyb::new(model.clone(), 8).unwrap();
        let mut sums = [0.; 6];
        let mut norm = 0.;
        for i in 0..6500 {
            solver.sweep(&mut rng);
            if i >= 500 {
                let sign = solver.sign();
                norm += sign;
                sums[0] += sign * solver.total_density() / 4.;
                sums[1] += sign * (solver.double_occupancy(0) + solver.double_occupancy(1)) / 2.;
            }
        }
        chains.push((sums, norm));
    }
    let (old, se) = estimate(&chains);
    eprintln!("segments={old:?} stderr={se:?}");
    let (v, err) = sample(matrix(0.), 10110, 1500, 6000);
    for i in 0..2 {
        assert!((old[i] - v[i]).abs() < 5. * se[i].hypot(err[i]));
    }
}

#[test]
#[ignore = "long TRIQS two-level reference run, use --release --ignored"]
fn triqs_two_level_green() {
    // TRIQS/cthyb a6af36188c test/c++/kanamori.cpp and kanamori.ref.h5.
    // Mean of G_{up,down}-{0,1}/data[625*b..625*(b+1),0,0,0]. The
    // 2500-point endpoint grid approximates uniform bins. This short archive
    // provides neither error bars nor occupations. Use the scatter across
    // equivalent flavours as a descriptive tolerance only, since these
    // channels share one chain. ED supplies the statistical check above it.
    let reference = [
        [-0.365392, -0.256579, -0.196898, -0.155581],
        [-0.346143, -0.169326, -0.126643, -0.185064],
        [-0.304022, -0.103554, -0.098351, -0.166004],
        [-0.388372, -0.138881, -0.092776, -0.141781],
    ];
    let levels = vec![
        BathLevel::new(-2.3, 1.).unwrap(),
        BathLevel::new(2.3, 1.).unwrap(),
    ];
    let model = MatrixCthyb::kanamori(
        10.,
        &[-1.; 2],
        KanamoriInteraction::new(2., 1.6, 0.2, 0.2).unwrap(),
        vec![levels; 2],
        BINS,
    )
    .unwrap();
    let exact = ed(10., -1., 2., 0.2, &[(-2.3, 1.), (2.3, 1.)], true, true);
    eprintln!("two-level ED={exact:?}");
    let (v, err) = sample(model, 21090, 10000, 45000);
    for i in 0..6 {
        assert!(
            (v[i] - exact[i]).abs() < 5. * err[i],
            "two-level observable {i}"
        );
    }
    for i in 0..4 {
        let mean = reference.iter().map(|g| g[i]).sum::<f64>() / 4.;
        let spread = (reference.iter().map(|g| (g[i] - mean).powi(2)).sum::<f64>() / 3.).sqrt();
        assert!(err[i + 2] < 0.02);
        assert!((v[i + 2] - mean).abs() < spread + 3. * err[i + 2]);
    }
}
