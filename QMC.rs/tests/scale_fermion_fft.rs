#![cfg(not(debug_assertions))]
//! F3-W1 post-warmup phase. N = 9 / |<s>|² assumes independent draws.
//! QMC_FFT_STRICT_TIMING=1 checks the original cost limits.

use qmc_rs::fermion::fft::{
    phase_amplification, samples_for_three_sigma, CoupledWorldlineSampler, FieldUpdate,
    FourierKernel, MomentumGrid, C64,
};
use qmc_rs::fermion::hubbard::HubbardModel;
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

const BLOCKS: usize = 20;
// Bonferroni rectangle, nominal joint coverage >= 99% for independent normal
// block means. Student t(19, 0.9975) rounded up. No axis independence needed.
const T: f64 = 3.174;

#[derive(Clone, Copy, Debug)]
struct Axis {
    mean: f64,
    se: f64,
}

fn axis(samples: &[f64], initial: f64, combined: f64, warmup: usize) -> Axis {
    let n = samples.len();
    assert!(n >= BLOCKS && n.is_multiple_of(BLOCKS));
    let mean = samples.iter().sum::<f64>() / n as f64;
    let reconstructed = (combined * (warmup + n) as f64 - initial * warmup as f64) / n as f64;
    assert!((mean - reconstructed).abs() < 1e-12);
    let size = n / BLOCKS;
    let ss = samples
        .chunks_exact(size)
        .map(|b| (b.iter().sum::<f64>() / size as f64 - mean).powi(2))
        .sum::<f64>();
    let se = (ss / (BLOCKS * (BLOCKS - 1)) as f64).sqrt();
    assert!(se.is_finite());
    Axis { mean, se }
}

#[derive(Clone, Copy, Debug)]
struct Phase {
    re: Axis,
    im: Axis,
}

impl Phase {
    fn contains(self, exact: C64) -> bool {
        [(self.re, exact.re), (self.im, exact.im)]
            .into_iter()
            .all(|(axis, value)| (axis.mean - value).abs() <= T * axis.se + 1e-12)
    }

    fn amplification_interval(self) -> [f64; 2] {
        let near = |a: Axis| (a.mean.abs() - T * a.se).max(0.0);
        let far = |a: Axis| a.mean.abs() + T * a.se;
        let lo = near(self.re).hypot(near(self.im));
        let hi = far(self.re).hypot(far(self.im)).min(1.0);
        [phase_amplification(hi), phase_amplification(lo)]
    }
}

fn measure(
    sites: usize,
    interaction: f64,
    beta: f64,
    slices: usize,
    sweeps: usize,
    seed: u64,
) -> (Phase, f64) {
    let thermalisation = 500;
    let model = HubbardModel::new(
        CsrGraph::chain(sites, true).unwrap(),
        1.0,
        interaction,
        0.0,
        beta,
        slices,
    )
    .unwrap();
    let grid = MomentumGrid::chain(sites).unwrap();
    let kernel = FourierKernel::from_hubbard(&model, grid).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler =
        CoupledWorldlineSampler::new(kernel, 2, FieldUpdate::Metropolis, &mut rng).unwrap();
    let start = std::time::Instant::now();
    for _ in 0..thermalisation {
        sampler.sweep(&mut rng);
    }
    let warmup = sampler.average_phase();
    assert_eq!(sampler.phase_samples(), thermalisation as u64);
    let mut real = Vec::with_capacity(sweeps);
    let mut imaginary = Vec::with_capacity(sweeps);
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
        let phase = sampler.configuration_weight().signed_phase();
        real.push(phase.re);
        imaginary.push(phase.im);
    }
    let total = thermalisation + sweeps;
    let ms = 1000.0 * start.elapsed().as_secs_f64() / total as f64;
    let all = sampler.average_phase();
    assert_eq!(sampler.phase_samples(), total as u64);
    let phase = Phase {
        re: axis(&real, warmup.re, all.re, thermalisation),
        im: axis(&imaginary, warmup.im, all.im, thermalisation),
    };
    (phase, ms)
}

// Three sites, two slices, beta=1/4, t=U=1. Direct plane-wave sum,
// independent of FourierKernel and the sampler's configuration weight.
fn links(bits: usize, spin: f64, slice: usize) -> [[C64; 3]; 3] {
    let dt = 0.125_f64;
    let lambda = (dt / 2.0).exp().acosh();
    let k = |i: usize| std::f64::consts::TAU * i as f64 / 3.0;
    std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            let kinetic = (dt * (k(a).cos() + k(b).cos())).exp();
            (0..3)
                .map(|r| {
                    let field = if bits & (1 << (3 * slice + r)) == 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    let angle = (k(b) - k(a)) * r as f64;
                    C64::new(angle.cos(), angle.sin())
                        .scale(kinetic * (spin * lambda * field).exp() / 3.0)
                })
                .sum()
        })
    })
}

fn spin_sum(bits: usize, spin: f64) -> (C64, f64) {
    let first = links(bits, spin, 0);
    let last = links(bits, spin, 1);
    let mut signed = C64::default();
    let mut absolute = 0.0;
    for path in 0..81 {
        let [a, b, c, d] = [path % 3, path / 3 % 3, path / 9 % 3, path / 27];
        let start = first[a][b] * first[c][d];
        let direct = start * last[b][a] * last[d][c];
        let exchange = start * last[b][c] * last[d][a];
        signed += direct - exchange;
        absolute += direct.abs() + exchange.abs();
    }
    (signed, absolute)
}

#[test]
fn metropolis_phase_matches_enumerated_paths() {
    let mut signed = C64::default();
    let mut absolute = 0.0;
    for bits in 0..64 {
        let (up, a) = spin_sum(bits, 1.0);
        let (down, b) = spin_sum(bits, -1.0);
        signed += up * down;
        absolute += a * b;
    }
    let exact = signed.scale(absolute.recip());
    let (sample, _) = measure(3, 1.0, 0.25, 2, 100_000, 0xFA31);
    println!("exact={exact:?} measured={sample:?}");
    assert!(exact.re > 0.0 && exact.re < 1.0 && exact.im.abs() < 1e-12);
    assert!(sample.contains(exact));
    assert!(!sample.contains(C64::default()));
    assert!(!sample.contains(exact.scale(-1.0)));
}

fn check_cost(modulus: f64) -> f64 {
    assert!((0.0..=1.0 + 1e-12).contains(&modulus));
    let amplification = phase_amplification(modulus);
    let n = samples_for_three_sigma(modulus);
    if modulus == 0.0 {
        assert_eq!(amplification, f64::INFINITY);
        assert_eq!(n, f64::INFINITY);
    } else {
        assert!((amplification * modulus.powi(2) - 1.0).abs() <= 1e-9);
        assert!((n * modulus.powi(2) / 9.0 - 1.0).abs() <= 1e-9);
    }
    n
}

#[test]
fn amplification_and_origin_limits() {
    for modulus in [0.0, 1e-6, 0.25, 0.5, 1.0] {
        check_cost(modulus);
    }
    let re = Axis {
        mean: 0.01,
        se: 0.01,
    };
    let im = Axis {
        mean: -0.02,
        se: 0.01,
    };
    assert_eq!(Phase { re, im }.amplification_interval()[1], f64::INFINITY);
    let im = Axis {
        mean: 0.5,
        se: 0.01,
    };
    let [low, high] = Phase { re, im }.amplification_interval();
    assert!(low < 4.0 && high > 4.0 && high.is_finite());
}

fn trend(a: [f64; 2], b: [f64; 2]) -> &'static str {
    if !a[1].is_finite() || !b[1].is_finite() {
        "insufficient phase precision"
    } else if b[0] > a[1] {
        "increase"
    } else if b[1] < a[0] {
        "decrease"
    } else {
        "overlap"
    }
}

#[test]
fn trend_requires_resolved_disjoint_intervals() {
    let low = [1.0, 2.0];
    let high = [3.0, 4.0];
    assert_eq!(trend(low, high), "increase");
    assert_eq!(trend(high, low), "decrease");
    assert_eq!(trend(low, low), "overlap");
    assert_eq!(
        trend(low, [3.0, f64::INFINITY]),
        "insufficient phase precision"
    );
}

#[test]
fn production_scale_cost_of_the_sign_problem() {
    let strict = std::env::var("QMC_FFT_STRICT_TIMING").as_deref() == Ok("1");
    let mut worst_cost = 0.0_f64;
    let mut worst_sweep = 0.0_f64;
    for sites in [6, 8] {
        for beta in [0.5, 1.0] {
            let [a, b] = [1.0, 2.0].map(|interaction| {
                let (phase, ms) = measure(sites, interaction, beta, 4, 20_000, 0x9A17);
                let modulus = phase.re.mean.hypot(phase.im.mean);
                let n = check_cost(modulus);
                let interval = phase.amplification_interval();
                let cost = n * ms * 1e-3;
                assert!(ms.is_finite() && ms > 0.0);
                assert!(interval[0] <= phase_amplification(modulus) && phase_amplification(modulus) <= interval[1]);
                let resolved = interval[1].is_finite();
                println!("sites {sites} beta {beta} U {interaction}: {phase:?} modulus={modulus:.6e} amplification={interval:?} resolved={resolved} N_3sigma_point={n:.3e} ms/sweep={ms:.3} cost_point_s={cost:.3}");
                worst_cost = worst_cost.max(cost);
                worst_sweep = worst_sweep.max(ms);
                interval
            });
            println!("sites {sites} beta {beta} U=1->2: {}", trend(a, b));
        }
    }
    if strict {
        assert!(worst_sweep < 5.0, "worst sweep {worst_sweep:.3} ms");
        assert!(worst_cost < 600.0, "worst point cost {worst_cost:.1} s");
    }
}
