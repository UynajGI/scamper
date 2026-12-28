use cmc_rs::lattice::spin_glass::{
    cubic_ratios, disorder_average, CubicModes, EdwardsAnderson, OverlapMoments, TemperingConfig,
    ThermalEstimate,
};
use cmc_rs::{build_chain, build_hypercubic, Bond, BondType, CsrLattice};

use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

#[test]
fn finite_scales_do_not_corrupt_statistics() {
    for x in [f64::MAX, 1e200, 1e-200] {
        let a = ThermalEstimate { mean: x, stderr: x };
        let same = disorder_average(&[a, a]).unwrap();
        assert_eq!(same.mean, x);
        assert_eq!(same.disorder_stderr, 0.);
        assert!((same.thermal_stderr / x - 0.5_f64.sqrt()).abs() < 1e-12);
        let opposite = disorder_average(&[a, ThermalEstimate { mean: -x, ..a }]).unwrap();
        assert!((opposite.disorder_stderr / x - 0.5_f64.sqrt()).abs() < 1e-12);
    }
    let cfg = TemperingConfig {
        betas: vec![0., 0.2],
        blocks: 32,
        block_size: 8,
        ..config()
    };
    let reference = EdwardsAnderson::new(triangle(), 1.)
        .unwrap()
        .run(&cfg)
        .unwrap();
    for j in [1e200, 1e-200] {
        let scaled = TemperingConfig {
            betas: vec![0., 0.2 / j],
            ..cfg.clone()
        };
        let run = EdwardsAnderson::new(triangle(), j)
            .unwrap()
            .run(&scaled)
            .unwrap();
        for (t, r) in run.temperatures.iter().zip(&reference.temperatures) {
            assert_eq!(t.overlap_histogram, r.overlap_histogram);
            assert!((t.energy.mean / j - r.energy.mean).abs() < 1e-12);
            assert!((t.energy.stderr / j - r.energy.stderr).abs() < 1e-12);
        }
    }
    let tiny = OverlapMoments {
        q2: 1e-200,
        q4: 1e-200,
        sk: 1e-200,
    };
    let r = cubic_ratios(2, &[tiny, tiny]).unwrap();
    assert!((r.binder.mean.unwrap() / 1e200 + 0.5).abs() < 1e-12);
    let mixed = cubic_ratios(
        2,
        &[
            tiny,
            OverlapMoments {
                q2: 1.,
                q4: 1.,
                sk: 0.,
            },
        ],
    )
    .unwrap();
    // With two samples the jackknife error is half the deletion gap.
    assert!((mixed.binder.jackknife_stderr.unwrap() / 1e200 - 0.25).abs() < 1e-12);
    let small_sk = OverlapMoments {
        q2: 0.5,
        q4: 0.5,
        sk: f64::MIN_POSITIVE,
    };
    let xi = cubic_ratios(2, &[small_sk, small_sk]).unwrap().xi_over_l;
    assert!((xi.mean.unwrap() * f64::MIN_POSITIVE.sqrt() - 0.5).abs() < 1e-12);
}

#[test]
fn malformed_disorder_and_overflow_are_errors() {
    let mut graph = triangle();
    graph.edges[0].weight = f64::NAN;
    assert!(EdwardsAnderson::random(graph, J, 1).is_err());
    assert!(EdwardsAnderson::new(triangle(), f64::MAX).is_err());
    let sample = cubic_sample(2, 1);
    for cfg in [
        TemperingConfig {
            warmup: usize::MAX,
            ..config()
        },
        TemperingConfig {
            betas: vec![0., f64::MAX],
            ..config()
        },
    ] {
        assert!(sample.run(&cfg).is_err());
        assert!(sample.run_cubic(&cfg, 2).is_err());
    }
}

fn cubic_sample(l: usize, seed: u64) -> EdwardsAnderson {
    let graph = build_hypercubic(
        &[l; 3],
        &[BondType::CubicX, BondType::CubicY, BondType::CubicZ],
        true,
    );
    EdwardsAnderson::random(graph, 1.0, seed).unwrap()
}

#[test]
fn periodic_cubes_have_six_neighbors_and_three_signed_bonds_per_site() {
    for l in [3_usize, 4] {
        let sample = cubic_sample(l, 218);
        let graph = sample.lattice();
        let n = l.pow(3);
        assert_eq!(graph.n_sites, n);
        assert_eq!(graph.edges.len(), 3 * n);
        let mut neighbors = vec![Vec::new(); n];
        let mut signs = [0; 2];
        for edge in &graph.edges {
            assert_eq!(edge.weight.abs(), 1.0);
            signs[usize::from(edge.weight > 0.0)] += 1;
            neighbors[edge.source].push(edge.target);
            neighbors[edge.target].push(edge.source);
        }
        assert_eq!(signs.iter().sum::<usize>(), 3 * n);
        assert!(signs.iter().all(|&count| count > 0));
        for (site, actual) in neighbors.iter_mut().enumerate() {
            let mut expected = Vec::new();
            for stride in [1, l, l * l] {
                let coordinate = site / stride % l;
                let base = site - coordinate * stride;
                for offset in [1, l - 1] {
                    expected.push(base + (coordinate + offset) % l * stride);
                }
            }
            actual.sort_unstable();
            expected.sort_unstable();
            assert_eq!(*actual, expected, "L={l}, site={site}");
        }
    }
}

#[test]
fn periodic_cube_tempering_replays_both_seeds_and_counts_sweeps() {
    for l in [3_usize, 4] {
        let cfg = TemperingConfig {
            seed: 9001,
            warmup: 21,
            ..config()
        };
        let sample = cubic_sample(l, 218);
        let run = sample.run(&cfg).unwrap();
        let replay = cubic_sample(l, 218);
        assert_eq!(sample.lattice().edges, replay.lattice().edges);
        assert_eq!(run, replay.run(&cfg).unwrap());
        assert_ne!(sample.lattice().edges, cubic_sample(l, 219).lattice().edges);
        assert_ne!(
            run,
            sample
                .run(&TemperingConfig {
                    seed: 9002,
                    ..cfg.clone()
                })
                .unwrap()
        );
        let measurements = cfg.blocks * cfg.block_size;
        let n = l.pow(3);
        assert_eq!(run.temperatures.len(), cfg.betas.len());
        for (result, &beta) in run.temperatures.iter().zip(&cfg.betas) {
            assert_eq!(result.beta, beta);
            assert!(result.energy.mean.abs() <= (3 * n) as f64);
            assert_eq!(result.overlap_histogram.len(), n + 1);
            assert_eq!(result.overlap_histogram.iter().sum::<usize>(), measurements);
            let q2 = result
                .overlap_histogram
                .iter()
                .enumerate()
                .map(|(k, &count)| count as f64 * (2.0 * k as f64 / n as f64 - 1.0).powi(2))
                .sum::<f64>()
                / measurements as f64;
            assert!((q2 - result.overlap_squared.mean).abs() < 1e-12);
        }
        let sweeps = cfg.warmup + measurements;
        for ladder in run.ladders {
            assert_eq!(ladder.round_trips.len(), cfg.betas.len());
            assert_eq!(ladder.exchanges.len(), cfg.betas.len() - 1);
            for (i, edge) in ladder.exchanges.iter().enumerate() {
                assert_eq!(edge.attempts, (sweeps + 1 - i % 2) / 2);
                assert!(edge.accepted <= edge.attempts);
            }
        }
    }
}

#[test]
fn cancelling_planes_do_not_create_a_finite_correlation_length() {
    for l in [4usize, 9] {
        let sample = cubic_sample(l, 218);
        let mut modes = CubicModes::new(sample.lattice(), l).unwrap();
        let n = l.pow(3);
        let a = vec![1.; n];
        let mut b = a.clone();
        // Equally spaced diagonal defects give [14, 16, 14, 16] at L=4.
        let step = if l == 4 { 2 } else { 3 };
        for i in (0..l).step_by(step) {
            b[i * (1 + l + l * l)] = -1.;
        }
        let q = b.iter().sum::<f64>() / n as f64;
        let m = OverlapMoments {
            q2: q * q,
            q4: q.powi(4),
            sk: modes.structure_factor(&a, &b).unwrap(),
        };
        assert_eq!(m.sk, 0.);
        let xi = cubic_ratios(l, &[m, m]).unwrap().xi_over_l;
        assert_eq!(xi.mean, None);
        assert_eq!(xi.jackknife_stderr, None);

        // Move one defect along x. Only that axis gains Fourier power.
        b[0] = 1.;
        b[1] = -1.;
        let expected = 16. * (std::f64::consts::PI / l as f64).sin().powi(2) / (3 * n) as f64;
        assert!((modes.structure_factor(&a, &b).unwrap() / expected - 1.).abs() < 1e-12);
    }
}

#[test]
fn parseval_bounds_each_disorder_sample_and_counts_distinct_modes() {
    for (l, modes) in [(2usize, 3.), (3, 6.)] {
        let saturated = OverlapMoments {
            q2: 1.,
            q4: 1.,
            sk: 1.,
        };
        // Alternating planes at L=2, two positive and one negative at L=3.
        let q2 = if l == 2 { 0. } else { 1. / 9. };
        let boundary = OverlapMoments {
            q2,
            q4: q2 * q2,
            sk: (1. - q2) * l.pow(3) as f64 / modes,
        };
        let excess = OverlapMoments {
            sk: boundary.sk + 1e-6,
            ..boundary
        };
        let zero = OverlapMoments::default();
        assert!(cubic_ratios(l, &[zero, boundary]).is_ok());
        assert!(cubic_ratios(l, &[zero, saturated]).is_err());
        assert!(cubic_ratios(l, &[zero, excess]).is_err());
    }
}

#[test]
fn cubic_modes_match_exact_fields_and_pair_sum() {
    for l in [2usize, 3, 4, 10] {
        let n = l.pow(3);
        let sample = cubic_sample(l, 218);
        let mut modes = CubicModes::new(sample.lattice(), l).unwrap();
        let a = vec![1.0; n];
        assert_eq!(modes.structure_factor(&a, &a).unwrap(), 0.0);
        let mut b = a.clone();
        b[0] = -1.0;
        assert!((modes.structure_factor(&a, &b).unwrap() - 4.0 / n as f64).abs() < 1e-12);
        for stride in [1, l, l * l] {
            for (i, s) in b.iter_mut().enumerate() {
                *s = if i / stride % l == 1 { -1.0 } else { 1.0 };
            }
            assert!((modes.structure_factor(&a, &b).unwrap() - 4.0 * l as f64 / 3.0).abs() < 1e-12);
        }
        assert!(modes.structure_factor(&a[1..], &b).is_err());
        b[0] = f64::NAN;
        assert!(modes.structure_factor(&a, &b).is_err());
    }
    let mut modes = CubicModes::new(cubic_sample(2, 1).lattice(), 2).unwrap();
    for bits in 0..256 {
        let a = [1., -1., -1., 1., 1., -1., 1., -1.];
        let b: Vec<_> = (0..8)
            .map(|i| if bits & (1 << i) == 0 { 1. } else { -1. })
            .collect();
        let mut expected = 0.;
        for i in 0..8 {
            for j in 0..8 {
                for axis in [1, 2, 4] {
                    let sign = if (i ^ j) & axis == 0 { 1. } else { -1. };
                    expected += sign * a[i] * b[i] * a[j] * b[j];
                }
            }
        }
        assert!((modes.structure_factor(&a, &b).unwrap() - expected / 24.).abs() < 1e-12);
    }
    assert!(CubicModes::new(&build_chain(27, true), 3).is_err());
    assert!(CubicModes::new(cubic_sample(3, 1).lattice(), usize::MAX).is_err());
}

#[test]
fn extra_observables_preserve_random_stream_and_histogram_moments() {
    let sample = cubic_sample(3, 218);
    let cfg = config();
    let (run, extra) = sample.run_cubic(&cfg, 3).unwrap();
    assert_eq!(run, sample.run(&cfg).unwrap());
    assert_eq!(extra.len(), cfg.betas.len());
    for (t, m) in run.temperatures.iter().zip(extra) {
        let fourth = t
            .overlap_histogram
            .iter()
            .enumerate()
            .map(|(i, &count)| count as f64 * (2. * i as f64 / 27. - 1.).powi(4))
            .sum::<f64>()
            / (cfg.blocks * cfg.block_size) as f64;
        assert!((m.q4.mean - fourth).abs() < 1e-12);
        assert!((0.0..=27.0).contains(&m.sk.mean));
        assert!(m.sk.stderr.is_finite());
    }
    assert!(sample.run_cubic(&cfg, 4).is_err());
}

#[test]
fn cubic_heat_bath_replays_generic_energies_histograms_and_exchanges() {
    for l in [2, 4, 7] {
        let sample = cubic_sample(l, 724);
        let mut cfg = config();
        cfg.betas = (0..=12).map(|i| i as f64 / 10.).collect();
        cfg.block_size = 8;
        for j in [1., 0.37] {
            let model = EdwardsAnderson::new(sample.lattice().clone(), j).unwrap();
            assert_eq!(
                model.run_cubic(&cfg, l).unwrap().0,
                model.run(&cfg).unwrap()
            );
        }
    }
}

#[test]
fn ratios_use_paired_disorder_means_and_delete_one_errors() {
    let a = OverlapMoments {
        q2: 0.25,
        q4: 0.125,
        sk: 1.0,
    };
    let b = OverlapMoments {
        q2: 0.5,
        q4: 0.25,
        sk: 1.0,
    };
    let r = cubic_ratios(2, &[a, b]).unwrap();
    // N=8, full S(0)=3, leave-one-out S(0)=2 or 4.
    assert!((r.binder.mean.unwrap() - 5. / 6.).abs() < 1e-12);
    assert!((r.binder.jackknife_stderr.unwrap() - 0.25).abs() < 1e-12);
    assert!((r.xi_over_l.mean.unwrap() - 2_f64.sqrt() / 4.).abs() < 1e-12);
    assert!((r.xi_over_l.jackknife_stderr.unwrap() - (3_f64.sqrt() - 1.) / 8.).abs() < 1e-12);
    let zero = OverlapMoments {
        q2: 0.,
        q4: 0.,
        sk: 0.,
    };
    let invalid = cubic_ratios(2, &[zero, zero]).unwrap();
    assert_eq!(invalid.binder.mean, None);
    assert_eq!(invalid.xi_over_l.mean, None);
    // Negative radicand despite satisfying the spectral budget.
    let noisy = OverlapMoments {
        q2: 0.125,
        q4: 0.125,
        sk: 2.,
    };
    assert_eq!(
        cubic_ratios(2, &[noisy, noisy]).unwrap().xi_over_l.mean,
        None
    );
    let mixed = cubic_ratios(2, &[noisy, b]).unwrap();
    assert!(mixed.xi_over_l.mean.is_some());
    assert_eq!(mixed.xi_over_l.jackknife_stderr, None);
    assert!(mixed.binder.jackknife_stderr.is_some());
    assert!(cubic_ratios(2, &[a]).is_err());
    assert!(cubic_ratios(2, &[a, OverlapMoments { sk: f64::NAN, ..b }]).is_err());
}

// L=2 has two physical bonds per axis pair. Reverse both 0--1 bonds.
fn cube_energy(bits: u8) -> f64 {
    let s: [i32; 8] = std::array::from_fn(|i| if bits & (1 << i) == 0 { -1 } else { 1 });
    let [a, b, c, d, e, f, g, h] = s;
    -2. * (-a * b
        + c * d
        + e * f
        + g * h
        + a * c
        + b * d
        + e * g
        + f * h
        + a * e
        + b * f
        + c * g
        + d * h) as f64
}

fn pair_values(a: u8, b: u8) -> [f64; 4] {
    let diff = a ^ b;
    let q = 1. - diff.count_ones() as f64 / 4.;
    // At k_min the axial phases are real Walsh signs.
    let sk = [0b10101010_u8, 0b11001100, 0b11110000]
        .into_iter()
        .map(|mask| (8. - 2. * (diff ^ mask).count_ones() as f64).powi(2))
        .sum::<f64>()
        / 24.;
    [(cube_energy(a) + cube_energy(b)) / 2., q * q, q.powi(4), sk]
}

fn cube_exact(beta: f64) -> [f64; 4] {
    let mut z = 0.;
    let mut sums = [0.; 4];
    for a in 0..=u8::MAX {
        for b in 0..=u8::MAX {
            let values = pair_values(a, b);
            let w = (-2. * beta * values[0]).exp();
            z += w;
            for (sum, v) in sums.iter_mut().zip(values) {
                *sum += w * v;
            }
        }
    }
    sums.map(|v| v / z)
}

// Independent fixed-temperature, random-site Metropolis. Include a null
// proposal to break the deterministic parity cycle at infinite temperature.
fn metropolis_pair(beta: f64, seed: u64, mut states: [u8; 2]) -> [f64; 4] {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sums = [0.; 4];
    for step in 0..41_000 {
        for bits in &mut states {
            for _ in 0..16 {
                let site = rng.random::<u8>() & 15;
                if site >= 8 {
                    continue;
                }
                let next = *bits ^ (1 << site);
                let de = cube_energy(next) - cube_energy(*bits);
                if de <= 0. || rng.random::<f64>() < (-beta * de).exp() {
                    *bits = next;
                }
            }
        }
        if step >= 1000 {
            for (sum, v) in sums.iter_mut().zip(pair_values(states[0], states[1])) {
                *sum += v;
            }
        }
    }
    sums.map(|v| v / 40_000.)
}

#[test]
fn frustrated_cube_two_ladders_vs_all_pairs_and_local_metropolis() {
    let mut graph = cubic_sample(2, 218).lattice().clone();
    for edge in &mut graph.edges {
        edge.weight = if edge.source + edge.target == 1 {
            -1.
        } else {
            1.
        };
    }
    let sample = EdwardsAnderson::new(graph, 1.).unwrap();
    let cfg = TemperingConfig {
        betas: vec![0., 0.1, 0.22],
        warmup: 1000,
        blocks: 200,
        block_size: 200,
        seed: 707,
    };
    let (run, extra) = sample.run_cubic(&cfg, 2).unwrap();
    for ladder in &run.ladders {
        assert!(ladder.round_trips.iter().all(|&n| n > 0));
        for edge in &ladder.exchanges {
            assert!(edge.accepted > 0 && edge.accepted < edge.attempts);
        }
    }
    for (i, &beta) in cfg.betas.iter().enumerate() {
        let t = &run.temperatures[i];
        let m = &extra[i];
        let pt = [t.energy.mean, t.overlap_squared.mean, m.q4.mean, m.sk.mean];
        let exact = cube_exact(beta);
        if beta == 0. {
            for (v, limit) in exact.into_iter().zip([0., 1. / 8., 22. / 512., 1.]) {
                assert!((v - limit).abs() < 1e-12);
            }
        }
        let h = &t.overlap_histogram;
        assert!(h.iter().all(|&n| n > 0));
        assert!(
            (h[..4].iter().sum::<usize>() as f64 - h[5..].iter().sum::<usize>() as f64).abs()
                < 0.03 * 40_000.
        );
        for (seed, start) in [(701, [0, 0]), (711, [0x55, 0xaa])] {
            let local = metropolis_pair(beta, seed + i as u64, start);
            // Fixed absolute caps per 40k measurements, independent of fitted errors.
            for (k, tol) in [0.20, 0.015, 0.015, 0.045].into_iter().enumerate() {
                for diff in [pt[k] - exact[k], local[k] - exact[k], pt[k] - local[k]] {
                    assert!(diff.abs()<tol,"beta={beta} seed={seed} index={k} PT={pt:?} local={local:?} exact={exact:?}");
                }
            }
        }
    }
}

const J: f64 = 0.75;

fn triangle() -> CsrLattice {
    CsrLattice::try_from_edges(
        3,
        vec![
            Bond::new(0, 1, BondType::Generic, 1.0),
            Bond::new(1, 2, BondType::Generic, 1.0),
            Bond::new(2, 0, BondType::Generic, -1.0),
        ],
    )
    .unwrap()
}

fn config() -> TemperingConfig {
    TemperingConfig {
        betas: vec![0.0, 0.3, 0.8, 1.4],
        warmup: 20,
        blocks: 4,
        block_size: 10,
        seed: 218,
    }
}

// Independent of the lattice Hamiltonian, cached energies and sampler binning.
fn exact(beta: f64) -> (f64, [f64; 4]) {
    let energy = |bits: u32| {
        let spin = |mask: u32| if bits & mask == 0 { -1.0 } else { 1.0 };
        let (a, b, c) = (spin(1), spin(2), spin(4));
        -J * (a * b + b * c - c * a)
    };
    let mut z = 0.0;
    let mut e = 0.0;
    let mut p = [0.0; 4];
    for a in 0..8 {
        let weight = (-beta * energy(a)).exp();
        z += weight;
        e += weight * energy(a);
        for b in 0_u32..8 {
            p[3 - (a ^ b).count_ones() as usize] += weight * (-beta * energy(b)).exp();
        }
    }
    (e / z, p.map(|v| v / (z * z)))
}

#[test]
fn frustrated_triangle_matches_enumeration_at_each_temperature() {
    let sample = EdwardsAnderson::new(triangle(), J).unwrap();
    let cfg = TemperingConfig {
        warmup: 400,
        blocks: 200,
        block_size: 100,
        ..config()
    };
    let run = sample.run(&cfg).unwrap();
    let n = cfg.blocks * cfg.block_size;
    assert_eq!(run.temperatures.len(), cfg.betas.len());
    for (result, &beta) in run.temperatures.iter().zip(&cfg.betas) {
        assert_eq!(result.beta, beta);
        let (energy, probabilities) = exact(beta);
        let q2 = probabilities[0] + probabilities[3] + (probabilities[1] + probabilities[2]) / 9.0;
        for (estimate, target) in [(result.energy, energy), (result.overlap_squared, q2)] {
            eprintln!(
                "EA beta={beta} mean={} exact={target} stderr={}",
                estimate.mean, estimate.stderr
            );
            assert!(estimate.stderr > 0.0 && estimate.stderr < 0.02);
            assert!(
                (estimate.mean - target).abs() < 6.0 * estimate.stderr,
                "beta={beta}, {estimate:?}, exact={target}"
            );
        }
        assert_eq!(result.overlap_histogram.len(), 4);
        assert_eq!(result.overlap_histogram.iter().sum::<usize>(), n);
        for (&count, p) in result.overlap_histogram.iter().zip(probabilities) {
            let observed = count as f64 / n as f64;
            assert!(
                (observed - p).abs() < 0.02,
                "beta={beta}, measured={observed}, exact={p}"
            );
        }
    }
    for ladder in run.ladders {
        assert_eq!(ladder.exchanges.len(), cfg.betas.len() - 1);
        for (edge, pair) in ladder.exchanges.iter().zip(cfg.betas.windows(2)) {
            assert_eq!(edge.attempts, (n + cfg.warmup) / 2);
            // With only two levels separated by 4J, rejection equals the
            // difference in excited-state probabilities across this edge.
            let expected = 1.0 - (exact(pair[0]).0 - exact(pair[1]).0) / (4.0 * J);
            assert!((edge.acceptance_rate().unwrap() - expected).abs() < 0.025);
        }
        assert!(ladder.round_trips.iter().all(|&trips| trips > 0));
    }
}

#[test]
fn cancelling_parallel_bonds_give_exact_walker_trips() {
    let graph = CsrLattice::try_from_edges(
        2,
        vec![
            Bond::new(0, 1, BondType::Generic, 1.0),
            Bond::new(0, 1, BondType::Generic, -1.0),
        ],
    )
    .unwrap();
    let sample = EdwardsAnderson::new(graph, J).unwrap();
    let cfg = TemperingConfig {
        betas: vec![0.0, 1.0],
        warmup: 2,
        blocks: 2,
        block_size: 2,
        ..config()
    };
    for ladder in sample.run(&cfg).unwrap().ladders {
        assert_eq!(ladder.exchanges[0].attempts, 6);
        assert_eq!(ladder.exchanges[0].accepted, 6);
        assert_eq!(ladder.round_trips, [3, 2]);
    }
}

#[test]
fn disorder_and_thermal_randomness_are_separate() {
    let draw = |seed| EdwardsAnderson::random(build_chain(32, true), J, seed).unwrap();
    let sample = draw(218);
    let bonds = sample.lattice().edges.clone();
    assert_eq!(bonds, draw(218).lattice().edges);
    assert_ne!(bonds, draw(219).lattice().edges);
    let first = sample.run(&config()).unwrap();
    assert_eq!(first, sample.run(&config()).unwrap());
    assert_ne!(
        first,
        sample
            .run(&TemperingConfig {
                seed: 219,
                ..config()
            })
            .unwrap()
    );
    assert_eq!(bonds, sample.lattice().edges);
}

#[test]
fn disorder_variance_excludes_thermal_noise() {
    let a = ThermalEstimate {
        mean: 1.0,
        stderr: 1.0,
    };
    let b = ThermalEstimate {
        mean: 5.0,
        stderr: 1.0,
    };
    let result = disorder_average(&[a, b]).unwrap();
    assert_eq!(result.mean, 3.0);
    assert!((result.thermal_stderr.powi(2) - 0.5).abs() < 1e-12);
    assert!((result.disorder_stderr.powi(2) - 3.5).abs() < 1e-12);
    assert_eq!(disorder_average(&[a, a]).unwrap().disorder_stderr, 0.0);
    assert!(disorder_average(&[a]).is_err());
    assert!(disorder_average(&[a, ThermalEstimate { stderr: -0.1, ..b }]).is_err());
}

#[test]
fn invalid_samples_and_schedules_are_rejected() {
    let mut graph = triangle();
    graph.edges[0].weight = 0.5;
    assert!(EdwardsAnderson::new(graph, J).is_err());
    for j in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(EdwardsAnderson::new(triangle(), j).is_err());
    }
    let sample = EdwardsAnderson::new(triangle(), J).unwrap();
    for betas in [
        vec![],
        vec![0.2],
        vec![0.1, 0.1],
        vec![0.3, 0.2],
        vec![-0.1, 0.2],
        vec![0.0, f64::NAN],
        vec![0.0, f64::INFINITY],
    ] {
        assert!(sample.run(&TemperingConfig { betas, ..config() }).is_err());
    }
    for (blocks, block_size) in [(1, 10), (2, 0), (2, usize::MAX)] {
        assert!(sample
            .run(&TemperingConfig {
                blocks,
                block_size,
                ..config()
            })
            .is_err());
    }
}
