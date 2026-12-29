//! Six-site periodic Ising ring and independent two-level sites, J = k_B = 1.
use cmc_rs::generalized::transition::{
    multi_histogram, multi_histogram_bootstrap, multi_histogram_bootstrap_auto,
    wham_block_diagnostics, windowed_multi_histogram, TransitionMatrix,
};
use cmc_rs::generalized::{
    canonical_reweight, DiscreteAxis, LogDensityOfStates, WangLandauConfig, WangLandauState,
    WangLandauTermination,
};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn energy(state: usize) -> i32 {
    (0..6)
        .map(|i| {
            if ((state >> i) ^ (state >> ((i + 1) % 6))) & 1 == 0 {
                -1
            } else {
                1
            }
        })
        .sum()
}

fn bin(state: usize) -> usize {
    ((energy(state) + 6) / 4) as usize
}

fn axis(offset: f64) -> DiscreteAxis {
    DiscreteAxis::new((0..4).map(|i| offset + (4 * i - 6) as f64).collect()).unwrap()
}

const HOLDOUT: f64 = 0.43;
fn exact_moments() -> (f64, f64) {
    let (mut z, mut first, mut second) = (0., 0., 0.);
    for state in 0..64 {
        let e = energy(state) as f64;
        let w = (-HOLDOUT * e).exp();
        z += w;
        first += w * e;
        second += w * e * e;
    }
    (
        first / z,
        HOLDOUT.powi(2) * (second / z - (first / z).powi(2)),
    )
}

fn check_ring(dos: &LogDensityOfStates) {
    let mut degeneracy = [0_u64; 4];
    for state in 0..64 {
        degeneracy[bin(state)] += 1;
    }
    assert_eq!(dos.visited_bins(), 4);
    assert_eq!(dos.value(0), 0.);
    for (i, count) in degeneracy.iter().enumerate() {
        assert!((dos.value(i) - (*count as f64 / degeneracy[0] as f64).ln()).abs() < 1e-10);
    }
    let (mean, cv) = exact_moments();
    let result = canonical_reweight(&axis(0.), dos, HOLDOUT).unwrap();
    assert!((result.mean_energy() - mean).abs() < 1e-10);
    assert!((result.heat_capacity() - cv).abs() < 1e-10);
}

#[test]
fn invalid_transition_attempts_leave_row_normalization_intact() {
    assert!(TransitionMatrix::new(0).is_err());
    assert!(TransitionMatrix::new(usize::MAX).is_err());
    let mut matrix = TransitionMatrix::new(2).unwrap();
    matrix.record_attempt(0, 0).unwrap();
    for (i, j) in [(0, 2), (usize::MAX, 0)] {
        assert!(matrix.record_attempt(i, j).is_err());
        assert!(matrix.probability(i, j).is_err());
    }
    assert!(matrix.probability(1, 0).is_err());
    matrix.record_attempt(0, 1).unwrap();
    assert_eq!(matrix.probability(0, 0).unwrap(), 0.5);
    assert_eq!(matrix.probability(0, 1).unwrap(), 0.5);
}

#[test]
fn all_single_flip_proposals_with_nonuniform_energy_sampling() {
    let mut matrix = TransitionMatrix::new(4).unwrap();
    for state in 0..64 {
        for _ in 0..=bin(state) {
            for site in 0..6 {
                matrix
                    .record_attempt(bin(state), bin(state ^ (1 << site)))
                    .unwrap();
            }
        }
    }
    assert_eq!(matrix.probability(0, 1).unwrap(), 1.);
    assert!((matrix.probability(1, 0).unwrap() - 1. / 15.).abs() < 1e-14);
    assert!(matrix.probability(1, 1).unwrap() > 0.);
    check_ring(&matrix.estimate_dos().unwrap());
    check_ring(&matrix.estimate_dos_weighted(1e-12, 100).unwrap());
}

#[test]
fn weighted_dos_solves_inconsistent_triangle_analytically() {
    let mut matrix = TransitionMatrix::new(3).unwrap();
    for (i, row) in [[9, 4, 3], [4, 4, 8], [1, 8, 7]].into_iter().enumerate() {
        for (j, count) in row.into_iter().enumerate() {
            for _ in 0..count {
                matrix.record_attempt(i, j).unwrap();
            }
        }
    }
    // Equal row totals. The tree drops 02. With x = ln g1, y = ln g2,
    // minimize 2x² + 4(y-x)² + (3/4)(y-ln 3)². Stationarity gives
    // 2x = 4(y-x) = (3/4)(ln 3-y).
    let tree = matrix.estimate_dos().unwrap();
    assert_eq!((tree.value(1), tree.value(2)), (0., 0.));
    let fit = matrix.estimate_dos_weighted(1e-12, 10).unwrap();
    assert_eq!(fit.visited_bins(), 3);
    assert_eq!(fit.value(0), 0.);
    assert!((fit.value(1) - 6. * 3_f64.ln() / 25.).abs() < 1e-12);
    assert!((fit.value(2) - 9. * 3_f64.ln() / 25.).abs() < 1e-12);
    assert!(matrix
        .estimate_dos_weighted(1e-12, 1)
        .unwrap_err()
        .detail()
        .contains("converge"));
    for tolerance in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(matrix.estimate_dos_weighted(tolerance, 10).is_err());
    }
    assert!(matrix.estimate_dos_weighted(1e-12, 0).is_err());
}

#[test]
fn weighted_dos_requires_reciprocal_connectivity_and_counts_one_way_trials() {
    let mut single = TransitionMatrix::new(1).unwrap();
    assert!(single.estimate_dos_weighted(1e-12, 10).is_err());
    single.record_attempt(0, 0).unwrap();
    assert_eq!(
        single.estimate_dos_weighted(1e-12, 10).unwrap().value(0),
        0.
    );

    let mut matrix = TransitionMatrix::new(3).unwrap();
    for (i, j) in [(0, 1), (1, 0), (0, 2), (2, 2)] {
        matrix.record_attempt(i, j).unwrap();
    }
    // Even a zero right-hand side cannot identify the isolated bin.
    matrix.record_attempt(1, 1).unwrap();
    assert!(matrix.estimate_dos_weighted(1e-12, 10).is_err());
    matrix.record_attempt(1, 2).unwrap();
    matrix.record_attempt(2, 1).unwrap();
    // Reciprocal counts are symmetric, so g is proportional to totals [2,3,2].
    let fit = matrix.estimate_dos_weighted(1e-12, 10).unwrap();
    assert!((fit.value(1) - 1.5_f64.ln()).abs() < 1e-12);
    assert!(fit.value(2).abs() < 1e-12);
}

#[test]
fn weighted_dos_handles_large_sparse_star_in_one_iteration() {
    const LEAVES: usize = 16_384;
    let mut matrix = TransitionMatrix::new(LEAVES + 1).unwrap();
    for i in 1..=LEAVES {
        matrix.record_attempt(0, i).unwrap();
        matrix.record_attempt(i, 0).unwrap();
    }
    // Grounding the hub leaves a diagonal system. A dense f64 matrix would
    // require 2 GiB even after removing the hub.
    let fit = matrix.estimate_dos_weighted(1e-12, 1).unwrap();
    assert_eq!(fit.visited_bins(), LEAVES + 1);
    assert_eq!(fit.value(0), 0.);
    for i in 1..=LEAVES {
        assert!((fit.value(i) + (LEAVES as f64).ln()).abs() < 1e-12);
    }
}

// Conditional likelihood of the run label given the energy. For two runs
// only one intercept is unknown. Bisect its score in ordinary arithmetic,
// then undo the Boltzmann factor on the fitted conditional counts.
fn label_fit(counts: [[u64; 4]; 2], masks: [[bool; 4]; 2]) -> [f64; 4] {
    let weight = |k: usize, i: usize| {
        if masks[k][i] {
            [0.5_f64, 0.25][k].powi(i as i32)
        } else {
            0.
        }
    };
    let total = counts[1].iter().sum::<u64>() as f64;
    let pooled = |i: usize| (counts[0][i] + counts[1][i]) as f64;
    let score = |odds: f64| {
        (0..4)
            .map(|i| {
                let b = odds * weight(1, i);
                pooled(i) * b / (weight(0, i) + b)
            })
            .sum::<f64>()
            - total
    };
    let (mut lo, mut hi) = (1e-6, 1e6);
    assert!(score(lo) < 0. && score(hi) > 0.);
    for _ in 0..96 {
        let mid = (lo + hi) / 2.;
        if score(mid) > 0. {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    assert!(score(lo).abs() < 1e-12);
    let mass = |i| pooled(i) / (weight(0, i) + lo * weight(1, i));
    std::array::from_fn(|i| (mass(i) / mass(0)).ln())
}

#[test]
fn wham_matches_conditional_likelihood_and_independent_site_holdout() {
    let a = DiscreteAxis::new(vec![0., 1., 2., 3.]).unwrap();
    let full = [[true; 4]; 2];
    let hard = [[true, true, true, false], [false, true, true, true]];
    let fit = |counts: [[u64; 4]; 2], masks: [[bool; 4]; 2]| {
        let runs = [
            (2_f64.ln(), counts[0].as_slice()),
            (4_f64.ln(), counts[1].as_slice()),
        ];
        let dos = if masks == full {
            multi_histogram(&a, &runs, 1e-14, 1000)
        } else {
            windowed_multi_histogram(&a, &runs, &[&masks[0], &masks[1]], 1e-14, 1000)
        }
        .unwrap();
        for (i, expected) in label_fit(counts, masks).into_iter().enumerate() {
            assert!((dos.value(i) - expected).abs() < 1e-12);
        }
        dos
    };
    // Inconsistent empirical ratios, including an allowed sampling zero.
    fit([[11, 17, 3, 4], [63, 42, 16, 2]], full);
    fit([[11, 17, 0, 0], [0, 42, 16, 2]], hard);

    // Three unit-gap sites. Count each flip and its reverse independently.
    let mut matrix = TransitionMatrix::new(4).unwrap();
    for state in 0_u32..8 {
        for bit in 0..3 {
            matrix
                .record_attempt(
                    state.count_ones() as usize,
                    (state ^ (1_u32 << bit)).count_ones() as usize,
                )
                .unwrap();
        }
    }
    let g = [1., 3., 3., 1.];
    for i in 0..4 {
        for j in 0..4 {
            let flux = g[i] * matrix.probability(i, j).unwrap();
            assert!((flux - g[j] * matrix.probability(j, i).unwrap()).abs() < 1e-12);
        }
    }
    for dos in [
        matrix.estimate_dos().unwrap(),
        matrix.estimate_dos_weighted(1e-14, 20).unwrap(),
        fit([[8, 12, 6, 1], [64, 48, 12, 1]], full),
        fit([[8, 12, 6, 0], [0, 48, 12, 1]], hard),
    ] {
        // Neither beta is fitted. The exact excitation law is Binomial(3,p).
        for beta in [0., 3_f64.ln()] {
            let p = 1. / (1. + beta.exp());
            let prediction = canonical_reweight(&a, &dos, beta).unwrap();
            assert!((prediction.mean_energy() - 3. * p).abs() < 1e-12);
            assert!((prediction.heat_capacity() - 3. * beta.powi(2) * p * (1. - p)).abs() < 1e-12);
            assert!((prediction.probabilities()[0] - (1. - p).powi(3)).abs() < 1e-12);
        }
    }
}

#[test]
fn wham_from_integer_boltzmann_weights_at_three_temperatures() {
    // exp(-4 beta) = 1/q. Different run lengths exercise the N_k factors.
    let mut counts = [[0_u64; 4]; 3];
    let q = [1_u64, 2, 8];
    for (k, row) in counts.iter_mut().enumerate() {
        for state in 0..64 {
            let i = bin(state);
            row[i] += (k + 1) as u64 * q[k].pow(3 - i as u32);
        }
    }
    let runs: Vec<_> = counts
        .iter()
        .zip(q)
        .map(|(row, q)| ((q as f64).ln() / 4., row.as_slice()))
        .collect();
    for offset in [0., 1e10, -1e10] {
        let a = axis(offset);
        let full = multi_histogram(&a, &runs, 1e-13, 1000).unwrap();
        check_ring(&full);
        let windows = [&[true; 4][..]; 3];
        let fit = windowed_multi_histogram(&a, &runs, &windows, 1e-13, 1000).unwrap();
        for i in 0..4 {
            assert_eq!(fit.value(i), full.value(i));
        }
        check_ring(&fit);
    }
    assert!(multi_histogram(&axis(0.), &runs, 1e-13, 1)
        .unwrap_err()
        .detail()
        .contains("converge"));
}

#[test]
fn wham_recovers_ring_from_three_overlapping_hard_windows() {
    // g = [2,30,30,2], with adjacent ratios multiplied by exp(-4 beta).
    // The end windows share no bins. Only the middle run fixes their relative scale.
    let runs: [(f64, &[u64]); 3] = [
        (2_f64.ln() / 4., &[4, 30, 0, 0]),
        (0., &[0, 30, 30, 0]),
        (4_f64.ln() / 4., &[0, 0, 120, 2]),
    ];
    let masks: [&[bool]; 3] = [
        &[true, true, false, false],
        &[false, true, true, false],
        &[false, false, true, true],
    ];
    check_ring(&windowed_multi_histogram(&axis(0.), &runs, &masks, 1e-13, 1000).unwrap());
    assert!(windowed_multi_histogram(&axis(0.), &runs, &masks, 1e-13, 1).is_err());
}

#[test]
fn wham_distinguishes_unobserved_and_forbidden_bins() {
    let a = axis(0.);
    let runs: [(f64, &[u64]); 2] = [(0., &[4, 0, 0, 0]), (0., &[2, 2, 0, 0])];
    let both: &[bool] = &[true, true, false, false];
    let left: &[bool] = &[true, false, false, false];
    let fit = |masks: &[&[bool]]| windowed_multi_histogram(&a, &runs, masks, 1e-13, 1000);
    // At beta zero pooling yields 2/6. Restricting run zero to the first
    // bin leaves only the second run informative about the ratio (2/2).
    let pooled = fit(&[both, both]).unwrap();
    assert!((pooled.value(1) + 3_f64.ln()).abs() < 1e-11);
    let restricted = fit(&[left, both]).unwrap();
    assert!(restricted.value(1).abs() < 1e-11);
    assert_eq!(restricted.visited_bins(), 2);
    assert!(fit(&[both, left]).is_err());
    assert!(fit(&[both]).is_err());
    assert!(fit(&[both, &[true, true]]).is_err());
    // Allowed overlap alone cannot connect two disjoint empirical supports.
    let split: [(f64, &[u64]); 2] = [runs[0], (0., &[0, 2, 0, 0])];
    assert!(
        windowed_multi_histogram(&a, &split, &[both, both], 1e-13, 1000)
            .unwrap_err()
            .detail()
            .contains("overlap")
    );
}

fn ring_samples(beta: f64, seed: u64) -> Vec<usize> {
    ring_trace(beta, seed, 24, 256)
}

fn ring_trace(beta: f64, seed: u64, stride: usize, burn: usize) -> Vec<usize> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut state = rng.random_range(0..64);
    let mut samples = Vec::with_capacity(8192);
    for step in 0..burn + 8192 {
        for _ in 0..stride {
            let trial = state ^ (1 << rng.random_range(0..6));
            let delta = f64::from(energy(trial) - energy(state));
            if rng.random::<f64>().ln() < -beta * delta {
                state = trial;
            }
        }
        if step >= burn {
            samples.push(bin(state));
        }
    }
    samples
}

#[test]
fn sampled_histograms_predict_holdout_energy_and_heat_capacity() {
    let betas = [0.10_f64, 0.32, 0.68];
    let (mean, cv) = exact_moments();
    let mut squared_errors = [0.0; 2];
    for replicate in 0..8 {
        let mut histograms = [[0_u64; 4]; 3];
        for (i, &beta) in betas.iter().enumerate() {
            for sample in ring_samples(beta, 73000 + 3 * replicate + i as u64) {
                histograms[i][sample] += 1;
            }
        }
        let runs = std::array::from_fn::<_, 3, _>(|i| (betas[i], histograms[i].as_slice()));
        let energies = axis(0.0);
        let dos = multi_histogram(&energies, &runs, 1e-12, 1000).unwrap();
        let prediction = canonical_reweight(&energies, &dos, HOLDOUT).unwrap();
        squared_errors[0] += (prediction.mean_energy() - mean).powi(2);
        squared_errors[1] += (prediction.heat_capacity() - cv).powi(2);
    }
    let rmse = squared_errors.map(|sum| (sum / 8.0).sqrt());
    eprintln!("WHAM beta={HOLDOUT} RMSE [E, C] = {rmse:?}");
    assert!(rmse[0] < 0.05 && rmse[1] < 0.04);
}

#[test]
fn wham_bootstrap_replays_independent_ring_blocks() {
    const BLOCK: usize = 128;
    const DRAWS: usize = 64;
    let a = axis(0.);
    let betas = [0.10, 0.32, 0.68];
    let samples = std::array::from_fn::<_, 3, _>(|i| ring_samples(betas[i], 73000 + i as u64));
    let runs = std::array::from_fn::<_, 3, _>(|i| (betas[i], &samples[i][..8192 - i * BLOCK]));
    let seeded = || Xoshiro256PlusPlus::seed_from_u64(811);
    let replay = || {
        multi_histogram_bootstrap(&a, &runs, HOLDOUT, BLOCK, DRAWS, 1e-12, 1000, &mut seeded())
            .unwrap()
    };
    let result = replay();
    assert_eq!(result, replay());
    assert_eq!(result.resamples, DRAWS);

    // Independently sum block histograms by multiplicity, then use two-pass sample SD.
    let mut rng = seeded();
    let mut predict = |resample: bool| {
        let mut counts = [[0_u64; 4]; 3];
        for (row, &(_, trace)) in counts.iter_mut().zip(&runs) {
            let n = trace.len() / BLOCK;
            let mut weights = vec![0_u64; n];
            for i in 0..n {
                let j = if resample { rng.random_range(0..n) } else { i };
                weights[j] += 1;
            }
            for (block, weight) in trace.as_chunks::<BLOCK>().0.iter().zip(weights) {
                for &bin in block {
                    row[bin] += weight;
                }
            }
        }
        let input = std::array::from_fn::<_, 3, _>(|i| (betas[i], counts[i].as_slice()));
        let dos = multi_histogram(&a, &input, 1e-12, 1000).unwrap();
        canonical_reweight(&a, &dos, HOLDOUT).unwrap()
    };
    assert_eq!(result.point, predict(false));
    let draws: Vec<_> = (0..DRAWS).map(|_| predict(true)).collect();
    for (se, values) in [
        (
            result.mean_energy_se,
            draws.iter().map(|x| x.mean_energy()).collect::<Vec<_>>(),
        ),
        (
            result.heat_capacity_se,
            draws.iter().map(|x| x.heat_capacity()).collect::<Vec<_>>(),
        ),
    ] {
        let mean = values.iter().sum::<f64>() / DRAWS as f64;
        let variance = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (DRAWS - 1) as f64;
        assert!(se > 0. && (se - variance.sqrt()).abs() < 1e-12);
    }
}

#[test]
#[ignore = "128 independent Ising experiments with 256 WHAM bootstrap fits each"]
fn wham_bootstrap_holdout_coverage_on_six_site_ring() {
    const REPEATS: usize = 128;
    const DRAWS: usize = 256;
    const BLOCK: usize = 64;
    const BETAS: [f64; 3] = [0.10, 0.32, 0.68];
    const SEED: u64 = 8_100_000;
    const Z95: f64 = 1.959963984540054;
    // Prespecified two-sided 1% score test per observable. The union bound
    // limits the nominal family error to 2% even for correlated E and C.
    const Z99: f64 = 2.5758293035489004;
    let a = axis(0.);
    let (mean, cv) = exact_moments();
    let mut hits = [0_usize; 2];
    eprintln!("Ising L=6 betas={BETAS:?} holdout={HOLDOUT} truth=[{mean}, {cv}] repeats={REPEATS} seed={SEED}+4*r+[0,1,2,3] burn=256 stride=24 samples=8192 block={BLOCK} draws={DRAWS} tol=1e-12 max_iter=1000");
    for r in 0..REPEATS {
        let base = SEED + 4 * r as u64;
        let samples = std::array::from_fn::<_, 3, _>(|i| ring_samples(BETAS[i], base + i as u64));
        let runs = std::array::from_fn::<_, 3, _>(|i| (BETAS[i], samples[i].as_slice()));
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(base + 3);
        let result =
            multi_histogram_bootstrap(&a, &runs, HOLDOUT, BLOCK, DRAWS, 1e-12, 1000, &mut rng)
                .unwrap_or_else(|err| panic!("repeat {r}, base seed {base}: {err}"));
        for (i, (point, se, truth)) in [
            (result.point.mean_energy(), result.mean_energy_se, mean),
            (result.point.heat_capacity(), result.heat_capacity_se, cv),
        ]
        .into_iter()
        .enumerate()
        {
            assert!(se.is_finite() && se > 0.);
            if (point - truth).abs() <= Z95 * se {
                hits[i] += 1;
            }
        }
    }
    let n = REPEATS as f64;
    let mut passed = true;
    for (name, count) in ["E", "C"].into_iter().zip(hits) {
        let p = count as f64 / n;
        let wilson = |z: f64| {
            let z2 = z * z;
            let center = (count as f64 + z2 / 2.) / (n + z2);
            let half = z * (n * p * (1. - p) + z2 / 4.).sqrt() / (n + z2);
            (center - half, center + half)
        };
        let (lo, hi) = wilson(Z99);
        let ok = (lo..=hi).contains(&0.95);
        eprintln!("{name} point +/- {Z95} bootstrap SE hits={count}/{REPEATS} coverage={p:.6} Wilson95={:?} Wilson99=[{lo:.6},{hi:.6}] contains 0.95={ok}", wilson(Z95));
        passed &= ok;
    }
    assert!(
        passed,
        "nominal 95% coverage outside a 99% Wilson interval: {hits:?}"
    );
}

#[test]
#[ignore = "128 paired unthinned ring experiments at three block lengths, 256 fits each"]
fn wham_bootstrap_correlated_ring_coverage_by_block_length() {
    const N: usize = 128;
    const DRAWS: usize = 256;
    const LONG: usize = 128;
    const BLOCKS: [usize; 3] = [1, 8, LONG];
    const BETAS: [f64; 3] = [0.10, 0.32, 0.68];
    const Z95: f64 = 1.959963984540054;
    // Prespecified only for LONG, separately for E and C. Inverting the
    // two-sided 1% score test gives the 99% Wilson interval for coverage.
    const Z99: f64 = 2.5758293035489004;
    let n = N as f64;
    let limit = Z99 * (n * 0.95 * 0.05).sqrt();
    let a = axis(0.);
    let (mean, cv) = exact_moments();
    let mut hits = [[0_usize; 2]; 3];
    let mut se_sum = [[0.; 2]; 3];
    let mut squared_error = [0.; 2];
    // One random single-spin Metropolis proposal per observation (1/6 sweep),
    // including rejections. Same burn in proposals as the stride-24 experiment.
    eprintln!("L=6 betas={BETAS:?} holdout={HOLDOUT} burn=6144 stride=1 samples=8192 draws={DRAWS} seed=9100000+6*r+[0..5]");
    for r in 0..N {
        let base = 9_100_000 + 6 * r as u64;
        let samples =
            std::array::from_fn::<_, 3, _>(|i| ring_trace(BETAS[i], base + i as u64, 1, 6144));
        let runs = std::array::from_fn::<_, 3, _>(|i| (BETAS[i], samples[i].as_slice()));
        for (k, block) in BLOCKS.into_iter().enumerate() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(base + 3 + k as u64);
            let fit =
                multi_histogram_bootstrap(&a, &runs, HOLDOUT, block, DRAWS, 1e-12, 1000, &mut rng)
                    .unwrap_or_else(|err| panic!("repeat {r} block {block}: {err}"));
            for (i, (error, se)) in [
                (fit.point.mean_energy() - mean, fit.mean_energy_se),
                (fit.point.heat_capacity() - cv, fit.heat_capacity_se),
            ]
            .into_iter()
            .enumerate()
            {
                assert!(se.is_finite() && se > 0.);
                if k == 0 {
                    squared_error[i] += error * error;
                }
                se_sum[k][i] += se;
                hits[k][i] += usize::from(error.abs() <= Z95 * se);
            }
        }
    }
    let mut passed = true;
    for (k, block) in BLOCKS.into_iter().enumerate() {
        for (i, name) in ["E", "C"].into_iter().enumerate() {
            let count = hits[k][i];
            eprintln!(
                "block={block} {name} hits={count}/{N} coverage={:.5} mean_SE={:.6} RMSE={:.6}",
                count as f64 / n,
                se_sum[k][i] / n,
                (squared_error[i] / n).sqrt()
            );
            if block == LONG {
                passed &= (count as f64 - n * 0.95).abs() <= limit;
            }
        }
    }
    assert!(
        passed,
        "long-block 99% Wilson interval excludes 0.95: {hits:?}"
    );
}

#[test]
fn wham_auto_tracks_slow_nonlinear_modes_and_uses_complete_blocks() {
    // Switch groups every 16 observations. The second pair of groups even
    // matches both E and E², so only bin indicators see the slow mode.
    let alternating =
        |a: [usize; 4], b: [usize; 4]| [a.repeat(4), b.repeat(4)].concat().repeat(256);
    let fast = [0, 1, 2, 3].repeat(2048);
    let cv = alternating([0, 3, 0, 3], [1, 2, 1, 2]);
    let occupation = alternating([0, 2, 2, 2], [3, 1, 1, 1]);
    let runs = [
        (0.1, fast.as_slice()),
        (0.32, &cv[..]),
        (0.68, &occupation[..]),
    ];
    let a = axis(0.);
    let d = wham_block_diagnostics(&a, &runs);
    assert!(d[1].heat_capacity_tau.unwrap() > d[1].energy_tau.unwrap());
    assert!(
        d[2].occupation_tau.unwrap()
            > d[2]
                .energy_tau
                .unwrap()
                .max(d[2].heat_capacity_tau.unwrap())
    );
    assert_eq!(d[0].block_len, Some(8));
    for (row, &(beta, trace)) in d.iter().zip(&runs) {
        assert_eq!(row.beta, beta);
        assert!(row.failure.is_none());
        let len = row.block_len.unwrap();
        assert_eq!(len * row.blocks, trace.len());
        assert!(row.blocks >= 16);
        let tau = row
            .energy_tau
            .unwrap()
            .max(row.heat_capacity_tau.unwrap())
            .max(row.occupation_tau.unwrap());
        let minimum = (16. * tau).ceil() as usize;
        assert_eq!(row.minimum_len, Some(minimum));
        assert_eq!((minimum..=len).find(|&b| trace.len() % b == 0), Some(len));
    }
    assert!(d[1].block_len > d[0].block_len && d[2].block_len > d[0].block_len);
    let seeded = || Xoshiro256PlusPlus::seed_from_u64(811);
    let mut rng = seeded();
    let (fit, used) =
        multi_histogram_bootstrap_auto(&a, &runs, HOLDOUT, 16, 1e-12, 1000, &mut rng).unwrap();
    assert_eq!(used, d);
    // Check the sampler actually draws the reported number of blocks per run.
    let mut replay = seeded();
    for _ in 0..16 {
        for row in &d {
            for _ in 0..row.blocks {
                let _ = replay.random_range(0..row.blocks);
            }
        }
    }
    assert_eq!(rng.random::<u64>(), replay.random::<u64>());
    // Each selected block has the same histogram within its run.
    assert_eq!([fit.mean_energy_se, fit.heat_capacity_se], [0., 0.]);
    let manual =
        multi_histogram_bootstrap(&a, &runs[..1], HOLDOUT, 8, 16, 1e-12, 1000, &mut seeded())
            .unwrap();
    assert_eq!(
        manual,
        multi_histogram_bootstrap_auto(&a, &runs[..1], HOLDOUT, 16, 1e-12, 1000, &mut seeded())
            .unwrap()
            .0
    );
}

#[test]
fn wham_auto_reports_unusable_runs_without_dropping_tails() {
    let a = axis(0.);
    let good = [0, 1].repeat(128);
    let slow = [[0; 128], [1; 128]].concat();
    let row = &wham_block_diagnostics(&a, &[(0.5, &slow)])[0];
    assert!(row.minimum_len.unwrap() > slow.len() / 16);
    assert!(row.failure.as_ref().unwrap().contains("full blocks"));
    let runs: &[(f64, &[usize])] = &[
        (0.1, &good),
        (0.2, &[]),
        (0.3, &[0, 1]),
        (0.4, &[1; 256]),
        (0.5, &[0, 4]),
        (-0.1, &good),
        (f64::NAN, &good),
        (0.6, &good[..251]), // prime length
    ];
    let d = wham_block_diagnostics(&a, runs);
    assert_eq!(d.len(), runs.len());
    assert_eq!(d[0].heat_capacity_tau, None); // constant centered square
    assert_eq!(d[0].blocks, 32);
    for row in &d[1..] {
        assert!(row.failure.is_some());
        assert!(row.block_len.is_none());
    }
    assert!(d[7].failure.as_ref().unwrap().contains("divisor"));
    let fail = |input: &[(f64, &[usize])], beta, draws, tol, budget| {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(812);
        multi_histogram_bootstrap_auto(&a, input, beta, draws, tol, budget, &mut rng).unwrap_err()
    };
    let err = fail(runs, HOLDOUT, 8, 1e-12, 1000);
    assert_eq!(err.diagnostics.len(), runs.len());
    assert!(err.diagnostics[3]
        .failure
        .as_ref()
        .unwrap()
        .contains("constant"));
    fail(&[], HOLDOUT, 8, 1e-12, 1000);
    fail(&runs[..1], f64::NAN, 8, 1e-12, 1000);
    fail(&runs[..1], HOLDOUT, 1, 1e-12, 1000);
    fail(&runs[..1], HOLDOUT, 8, 0., 1000);
    fail(&runs[..1], HOLDOUT, 8, 1e-12, 0);
    let disconnected = [2, 3].repeat(128);
    let err = fail(&[runs[0], (0.6, &disconnected)], HOLDOUT, 8, 1e-12, 1000);
    assert!(err.to_string().contains("overlap"));
    assert_eq!(err.diagnostics[1].blocks, 32);
}

#[test]
#[ignore = "128 independent unthinned Ising runs with automatic blocks and 256 refits"]
fn wham_auto_correlated_ring_coverage() {
    const N: usize = 128;
    const BETAS: [f64; 3] = [0.10, 0.32, 0.68];
    // Reserved validation seeds, disjoint from the manual block experiments.
    const SEED: u64 = 12_800_000;
    const Z95: f64 = 1.959963984540054;
    // Prespecified separately for E and C: Wilson99 must include 0.95.
    const Z99: f64 = 2.5758293035489004;
    let a = axis(0.);
    let (mean, cv) = exact_moments();
    let mut hits = [0_usize; 2];
    let mut lengths = std::array::from_fn::<_, 3, _>(|_| std::collections::BTreeMap::new());
    eprintln!("L=6 betas={BETAS:?} holdout={HOLDOUT} truth=[{mean},{cv}] burn=6144 stride=1 samples=8192 draws=256 seed={SEED}+4*r+[0..3]");
    for r in 0..N {
        let base = SEED + 4 * r as u64;
        let samples =
            std::array::from_fn::<_, 3, _>(|i| ring_trace(BETAS[i], base + i as u64, 1, 6144));
        let runs = std::array::from_fn::<_, 3, _>(|i| (BETAS[i], samples[i].as_slice()));
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(base + 3);
        let (fit, diagnostics) =
            multi_histogram_bootstrap_auto(&a, &runs, HOLDOUT, 256, 1e-12, 1000, &mut rng)
                .unwrap_or_else(|err| panic!("repeat {r} base={base}: {err:?}"));
        assert_eq!(diagnostics.len(), BETAS.len());
        for (counts, row) in lengths.iter_mut().zip(diagnostics) {
            let len = row.block_len.unwrap();
            assert_eq!(len * row.blocks, 8192);
            *counts.entry((len, row.blocks)).or_insert(0_usize) += 1;
        }
        for (i, (error, se)) in [
            (fit.point.mean_energy() - mean, fit.mean_energy_se),
            (fit.point.heat_capacity() - cv, fit.heat_capacity_se),
        ]
        .into_iter()
        .enumerate()
        {
            assert!(se.is_finite() && se > 0.);
            hits[i] += usize::from(error.abs() <= Z95 * se);
        }
    }
    for (beta, counts) in BETAS.into_iter().zip(lengths) {
        eprintln!("beta={beta} (length, blocks) frequencies={counts:?}");
    }
    let n = N as f64;
    let mut passed = true;
    for (name, count) in ["E", "C"].into_iter().zip(hits) {
        let p = count as f64 / n;
        let z2 = Z99 * Z99;
        let center = (count as f64 + z2 / 2.) / (n + z2);
        let half = Z99 * (n * p * (1. - p) + z2 / 4.).sqrt() / (n + z2);
        let interval = center - half..=center + half;
        eprintln!("{name} hits={count}/{N} coverage={p:.6} Wilson99={interval:?}");
        passed &= interval.contains(&0.95);
    }
    assert!(passed, "99% Wilson interval excludes 0.95: {hits:?}");
}

#[test]
fn wham_rejects_unrepresentable_relative_log_dos() {
    let beta = 2_f64.powi(56);
    let a = DiscreteAxis::new(vec![0., 1.]).unwrap();
    // The required log ratio beta + ln(2) rounds to beta, predicting 1/2
    // instead of 2/3. Equal counts at the same beta remain representable.
    let equal = multi_histogram(&a, &[(beta, &[1, 1])], 1e-12, 100).unwrap();
    assert_eq!(equal.value(1), beta);
    let b = DiscreteAxis::new(vec![0., 1., 2.]).unwrap();
    for result in [
        multi_histogram(&a, &[(beta, &[1, 2])], 1e-12, 100),
        windowed_multi_histogram(
            &b,
            &[(beta, &[1, 2, 0]), (0., &[1, 0, 1])],
            &[&[true, true, false], &[true, false, true]],
            1e-12,
            100,
        ),
    ] {
        assert!(result.unwrap_err().detail().contains("relative log DOS"));
    }
}

#[test]
fn bootstrap_preserves_representable_errors_when_their_squares_underflow() {
    const DRAWS: usize = 128;
    let seeded = || Xoshiro256PlusPlus::seed_from_u64(0x0c08_8001);
    let mut rng = seeded();
    let probabilities: Vec<_> = (0..DRAWS)
        .map(|_| {
            let high = rng.random_range(0..2_usize) + rng.random_range(0..2_usize);
            0.25 + high as f64 / 8.
        })
        .collect();
    let sd = |values: &[f64]| {
        let mean = values.iter().sum::<f64>() / DRAWS as f64;
        (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (DRAWS - 1) as f64).sqrt()
    };
    let fit = |gap, beta| {
        let axis = DiscreteAxis::with_tolerance(vec![0., gap], 0., 0.).unwrap();
        multi_histogram_bootstrap(
            &axis,
            &[(0., &[0, 0, 0, 1, 0, 0, 1, 1])],
            beta,
            4,
            DRAWS,
            1e-14,
            10,
            &mut seeded(),
        )
        .unwrap()
    };
    // At beta=1 the tiny gap leaves p unchanged to floating-point precision.
    let variances: Vec<_> = probabilities.iter().map(|&p| p * (1. - p)).collect();
    assert!(sd(&probabilities) > 0. && sd(&variances) > 0.);
    assert!((fit(1e-200, 0.).mean_energy_se / 1e-200 - sd(&probabilities)).abs() < 1e-12);
    assert!((fit(1e-100, 1.).heat_capacity_se / 1e-200 - sd(&variances)).abs() < 1e-12);
}

#[test]
fn bootstrap_resolves_sub_ulp_mean_shifts_and_rejects_overflowed_moments() {
    const DRAWS: usize = 128;
    let seeded = || Xoshiro256PlusPlus::seed_from_u64(0x0c08_7001);
    let trace = [0, 0, 0, 1, 0, 0, 1, 1];
    let fit = |a: &DiscreteAxis| {
        multi_histogram_bootstrap(a, &[(0., &trace)], 0., 4, DRAWS, 1e-14, 10, &mut seeded())
    };
    // The two blocks have relative means 0.5 and 1. At 2^53 all three
    // possible replicate means round to the same absolute f64 energy.
    let offset = 2_f64.powi(53);
    let a = DiscreteAxis::with_tolerance(vec![offset, offset + 2.], 0., 0.).unwrap();
    let mut rng = seeded();
    let draws: Vec<_> = (0..DRAWS)
        .map(|_| {
            let high = rng.random_range(0..2_usize) + rng.random_range(0..2_usize);
            0.5 + 0.25 * high as f64
        })
        .collect();
    let mean = draws.iter().sum::<f64>() / DRAWS as f64;
    let sd = (draws.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (DRAWS - 1) as f64).sqrt();
    let result = fit(&a).unwrap();
    assert!(sd > 0. && (result.mean_energy_se - sd).abs() < 1e-12);
    assert_eq!(result.heat_capacity_se, 0.);

    // A constant trace keeps the variance finite while E² overflows.
    let huge = DiscreteAxis::new(vec![1e160]).unwrap();
    assert!(
        multi_histogram_bootstrap(&huge, &[(0., &[0, 0])], 0., 1, 2, 1e-14, 10, &mut seeded())
            .is_err()
    );
}

#[test]
fn wham_bootstrap_rejects_invalid_blocks_and_propagates_failed_fits() {
    let a = axis(0.);
    let failure = |runs: &[(f64, &[usize])], block, draws, iterations| {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(812);
        multi_histogram_bootstrap(&a, runs, HOLDOUT, block, draws, 1e-12, iterations, &mut rng)
            .unwrap_err()
    };
    let good: (f64, &[usize]) = (0.1, &[0, 1, 1, 0]);
    for block in [0, 3, 4, 5] {
        failure(&[good], block, 8, 1000);
    }
    for bad in [&[][..], &[0, 1], &[0, 1, 0, 1, 0], &[0, 1, 4, 1]] {
        failure(&[good, (0.6, bad)], 2, 8, 1000);
    }
    failure(&[good], 2, 1, 1000);
    assert!(failure(&[good], 2, 8, 1).detail().contains("converge"));
    assert!(failure(&[good, (0.6, &[2, 2, 3, 3])], 2, 8, 1000)
        .detail()
        .contains("overlap"));
    // Only the second block bridges the runs. Losing it must abort the bootstrap.
    let error = failure(&[good, (0.6, &[2, 2, 1, 1])], 2, 128, 1000);
    assert!(error.detail().contains("resample") && error.detail().contains("overlap"));

    // At beta zero the first residual is ln(4/3) for the original histogram,
    // but ln(2) when both draws select the second block.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(813);
    let error = multi_histogram_bootstrap(
        &a,
        &[(0., &[0, 0, 0, 1])],
        HOLDOUT,
        2,
        128,
        0.4,
        1,
        &mut rng,
    )
    .unwrap_err();
    assert!(error.detail().contains("resample") && error.detail().contains("converge"));
}

#[test]
fn frozen_wang_landau_walks_count_even_rejected_proposals() {
    let mut squared_errors = [0.; 2];
    let (_, cv) = exact_moments();
    for seed in 218..226 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut state = 0;
        let mut wl = WangLandauState::new(
            4,
            WangLandauConfig {
                initial_log_f: 1.,
                final_log_f: 1. / 65536.,
                flatness: 0.85,
                flatness_check_interval: 100,
                discovery_sweeps: 0,
                one_over_t_threshold: 0.,
                max_adaptation_sweeps: 100_000,
                minimum_visited_fraction: 1.,
            },
        )
        .unwrap();
        let mut matrix = TransitionMatrix::new(4).unwrap();
        let mut sweep = |wl: &mut WangLandauState, collect: bool| {
            for _ in 0..6 {
                let trial = state ^ (1 << rng.random_range(0..6));
                if collect {
                    matrix.record_attempt(bin(state), bin(trial)).unwrap();
                }
                if rng.random::<f64>().ln() < wl.log_weight_ratio(bin(state), bin(trial)) {
                    state = trial;
                }
                wl.record_visit(bin(state));
            }
            wl.finish_sweep();
        };
        while wl.is_adaptive() {
            sweep(&mut wl, false);
        }
        assert_eq!(wl.termination(), Some(WangLandauTermination::Converged));
        for _ in 0..12_000 {
            sweep(&mut wl, true);
        }
        let measured = matrix.estimate_dos().unwrap();
        for (error, dos) in squared_errors.iter_mut().zip([&measured, wl.log_density()]) {
            let estimate = canonical_reweight(&axis(0.), dos, HOLDOUT).unwrap();
            *error += (estimate.heat_capacity() - cv).powi(2);
        }
    }
    let rmse = squared_errors.map(|sum| (sum / 8.).sqrt());
    eprintln!("beta={HOLDOUT} heat capacity RMSE [transition, WL] = {rmse:?}");
    assert!(
        rmse[0] < 0.1 && rmse[1] < 0.2,
        "heat capacity RMSE [transition, WL] = {rmse:?}"
    );
}

#[test]
fn missing_rows_and_disconnected_reciprocal_edges_are_unidentifiable() {
    assert!(TransitionMatrix::new(0).is_err());
    let mut m = TransitionMatrix::new(3).unwrap();
    assert!(m.record_attempt(0, 3).is_err());
    assert!(m.probability(0, 0).is_err());
    m.record_attempt(0, 1).unwrap();
    m.record_attempt(1, 0).unwrap();
    assert!(m.estimate_dos().is_err());
    m.record_attempt(2, 2).unwrap();
    m.record_attempt(1, 2).unwrap();
    assert!(m.estimate_dos().is_err());
    m.record_attempt(2, 1).unwrap();
    assert!(m.estimate_dos().is_ok());
}

#[test]
fn wham_rejects_impossible_dimensions_and_nonfinite_reduced_energies() {
    let huge = cmc_rs::generalized::BinnedAxis::new(0., 1., usize::MAX).unwrap();
    assert!(multi_histogram(&huge, &[(0., &[1])], 1e-12, 10).is_err());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x0c08_7002);
    assert!(
        multi_histogram_bootstrap(&huge, &[(0., &[0, 0])], 0., 1, 2, 1e-12, 10, &mut rng).is_err()
    );
    let a = DiscreteAxis::new(vec![0., 2.]).unwrap();
    for beta in [-1., f64::INFINITY, f64::MAX] {
        assert!(multi_histogram(&a, &[(beta, &[1, 1])], 1e-12, 10).is_err());
    }
    // The overflowing product belongs only to a forbidden bin in run zero.
    let fit = windowed_multi_histogram(
        &a,
        &[(f64::MAX, &[1, 0]), (0., &[1, 2])],
        &[&[true, false], &[true, true]],
        1e-14,
        1000,
    )
    .unwrap();
    assert!((fit.value(1) - 2_f64.ln()).abs() < 1e-12);
}

#[test]
fn wham_auto_minimum_partition_survives_large_offsets() {
    let offset = 2_f64.powi(53);
    let a = DiscreteAxis::with_tolerance(vec![offset, offset + 2.], 0., 0.).unwrap();
    let trace = [0, 1].repeat(64);
    let d = wham_block_diagnostics(&a, &[(0., &trace[..127]), (0., &trace)]);
    assert!(d[0].failure.is_some() && d[0].block_len.is_none());
    assert_eq!(
        (d[1].energy_tau, d[1].occupation_tau),
        (Some(0.5), Some(0.5))
    );
    assert_eq!(d[1].heat_capacity_tau, None);
    assert_eq!((d[1].block_len, d[1].blocks), (Some(8), 16));
}

#[test]
fn wham_requires_connected_support_and_valid_runs() {
    let a = axis(0.);
    let fit = |runs: &[(f64, &[u64])]| multi_histogram(&a, runs, 1e-11, 1000);
    let left: (f64, &[u64]) = (0.3, &[1, 2, 0, 0]);
    let right: (f64, &[u64]) = (0.1, &[0, 0, 3, 0]);
    assert!(fit(&[left, right])
        .unwrap_err()
        .detail()
        .contains("overlap"));
    let connected = fit(&[left, right, (0.2, &[0, 2, 1, 0])]).unwrap();
    assert!(!connected.is_visited(3));
    assert!(fit(&[]).is_err());
    assert!(fit(&[left, (0., &[0; 4])]).is_err());
    assert!(fit(&[left, (0., &[1; 3])]).is_err());
    assert!(fit(&[left, (f64::NAN, &[1; 4])]).is_err());
    assert!(multi_histogram(&a, &[left, right], 0., 100).is_err());
    assert!(multi_histogram(&a, &[left, right], 1e-8, 0).is_err());
}
