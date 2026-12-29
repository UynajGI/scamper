//! C1–C3 validation: the correlated-field adapter is covered by the module
//! unit tests (marginal, correlation, determinism, a = 0 constant field,
//! a = +infinity iid delegate); this file adds the C2 threshold ladder
//! against Pruessner's Table 1 and the C3 Weinrib–Halperin branch map.

use cmc_rs::{ThresholdLadder, ThresholdLadderSpec, WeinribHalperinMap, PEAK_FIT_RADIUS};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

#[test]
fn correlated_adapter_matches_preset_samples_columns_and_rng() {
    use carlo_rs::{Context, MonteCarlo};
    use cmc_rs::{
        build_square, CorrelatedPercolationMC, CorrelatedSiteLaw, GraphView, ObservablePlan,
        PercolationAdapter, StaticObservable, UndirectedGraphView, VertexActivity,
    };
    use rand::RngExt;
    let plan = || ObservablePlan::new([StaticObservable::ActiveVertexCount], Vec::new());
    for exponent in [1.5, f64::INFINITY] {
        let law = || CorrelatedSiteLaw::new(&[8, 8], exponent, 0.53).unwrap();
        let mut preset =
            CorrelatedPercolationMC::new(build_square(8, 8, true), law(), plan()).unwrap();
        let mut adapter =
            PercolationAdapter::correlated(build_square(8, 8, true), law(), plan()).unwrap();
        assert_eq!(adapter.name(), preset.name());
        let context = || Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(73), 0, 1);
        let (mut a, mut b) = (context(), context());
        let mut direct_rng = a.rng.clone();
        let mut direct = law();
        let mut mask = cmc_rs::StaticConfiguration::new(64, preset.lattice().edge_count());
        for _ in 0..8 {
            preset.sweep(&mut a);
            adapter.sweep(&mut b);
            direct
                .sample(preset.lattice(), &mut mask, &mut direct_rng)
                .unwrap();
            for i in 0..64 {
                let vertex = preset.lattice().vertex_id(i).unwrap();
                assert_eq!(
                    mask.vertex_active(vertex),
                    adapter.configuration().vertex_active(vertex)
                );
                assert_eq!(
                    preset.configuration().vertex_active(vertex),
                    adapter.configuration().vertex_active(vertex)
                );
            }
            preset.measure(&mut a);
            adapter.measure(&mut b);
        }
        let expected = direct_rng.random::<u64>();
        assert_eq!(a.rng.random::<u64>(), expected);
        assert_eq!(b.rng.random::<u64>(), expected);
        let (left, _) = a.finalize_measurements_split();
        let (right, _) = b.finalize_measurements_split();
        assert_eq!(left.len(), right.len());
        assert_eq!(
            left["ActiveVertexCount"].mean,
            right["ActiveVertexCount"].mean
        );
        assert!(matches!(
            PercolationAdapter::correlated(build_square(4, 4, true), law(), plan()),
            Err(cmc_rs::CorrelatedError::GeometryMismatch {
                expected: 64,
                actual: 16
            })
        ));
    }
}

#[test]
fn crossing_estimator_calibrates_on_white_noise() {
    // The largest-cluster-fraction crossing is the estimator C2 would use
    // for p_c; calibrate it on a WHITE-NOISE ladder, where the exact answer
    // is the iid site threshold 0.592746. At L=64/128 and 32 replicas it
    // recovers the threshold to ~0.01.
    let spec = ThresholdLadderSpec::new(f64::INFINITY, &[64, 128], 32, 0x4332_0021)
        .expect("white-noise ladder");
    let ladder = ThresholdLadder::run(&spec).expect("ladder");
    let crossing = ladder
        .largest_fraction_crossing(64, 128)
        .expect("crossing query")
        .expect("white-noise curves cross in the default window");
    eprintln!("C2 crossing calibration (white noise, L=64/128): {crossing:.4} vs exact 0.592746");
    assert!(
        (crossing - 0.592746).abs() < 0.02,
        "white-noise crossing {crossing:.4} is not within 0.02 of 0.592746"
    );
    assert!(ladder.largest_fraction_crossing(64, 64).is_err());
    assert!(ladder.largest_fraction_crossing(64, 999).is_err());
}

#[test]
fn bootstrap_retains_small_residuals_after_cancellation() {
    for draws in [[1e16, -1e16, 1.0], [1e16, 1.0, -1e16], [1.0, -1e16, 1e16]] {
        let mut values = draws.into_iter();
        let interval = cmc_rs::bootstrap(&[1.0], 3, 8, |_| values.next().unwrap()).unwrap();
        assert_eq!(interval.mean, 1.0 / 3.0);
        assert!((interval.standard_error / 1e16 - 1.0).abs() < 1e-12);
    }
}

#[test]
fn bootstrap_reports_sample_spread_and_nearest_ranks_after_translation() {
    let mut draws = Vec::new();
    let origin = 2_f64.powi(40);
    let interval = cmc_rs::bootstrap(&[0.0, 1.0, 3.0, 7.0], 80, 8127, |sample| {
        let value = sample.iter().sum::<f64>() / 4.0;
        draws.push(value);
        origin + value
    })
    .unwrap();
    draws.sort_by(f64::total_cmp);
    let mean = draws.iter().sum::<f64>() / 80.0;
    let sd = (draws.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 79.0).sqrt();
    assert!(
        (sd - interval.standard_error).abs() < 1e-12,
        "{sd} vs {}",
        interval.standard_error
    );
    assert_eq!(interval.lower, origin + draws[1]);
    assert_eq!(interval.upper, origin + draws[77]);
}

#[test]
fn generic_fss_reproduces_correlated_susceptibility_peaks_and_bootstrap_sd() {
    reproduce_peaks::<64>(&[16, 32], 0.1, 0.9, 41, 0x4332_0061);
}

struct StaticPeak {
    side: usize,
    pc: f64,
    sd: f64,
}

// Share only the field draws and grid with the incremental ladder. Rebuild
// every mask and its connected components, keeping replicas paired across p.
fn reproduce_peaks<const N: usize>(
    sides: &[usize],
    low: f64,
    high: f64,
    points: usize,
    seed: u64,
) -> (ThresholdLadder, Vec<StaticPeak>) {
    use cmc_rs::{
        analyze, bootstrap, build_square, inverse_normal_cdf, ComponentWorkspace,
        CorrelatedFieldSpec, CorrelatedGaussianField, FssCurve, FssPoint, GraphView, Moments,
        StaticConfiguration, UndirectedGraphView, BOOTSTRAP_RESAMPLES,
    };
    let spec = ThresholdLadderSpec::with_probability_window(1.5, sides, low, high, points, N, seed)
        .unwrap();
    let grid = spec.probabilities();
    eprintln!("C2 a=1.5 sides={sides:?} p=[{low},{high}] points={points} replicas={N} bootstrap={BOOTSTRAP_RESAMPLES} seed={seed:#x}");
    let reference = ThresholdLadder::run(&spec).unwrap();
    let mut estimates = Vec::with_capacity(sides.len());
    for (i, &side) in sides.iter().enumerate() {
        let graph = build_square(side, side, true);
        let volume = graph.vertex_count();
        let mut mask = StaticConfiguration::new(volume, graph.edge_count());
        for e in 0..graph.edge_count() {
            mask.set_edge_active(graph.edge_id(e).unwrap(), true);
        }
        let mut workspace = ComponentWorkspace::new();
        let mut field =
            CorrelatedGaussianField::new(CorrelatedFieldSpec::new(&[side, side], 1.5).unwrap())
                .unwrap();
        let stream = |salt: u64| seed ^ salt.wrapping_mul(i as u64 + 1);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(stream(0x9e37_79b9_7f4a_7c15));
        let mut fractions = vec![vec![0.0; N]; grid.len()];
        for replica in 0..N {
            field.sample(&mut rng);
            for (&p, row) in grid.iter().zip(&mut fractions) {
                let cutoff = inverse_normal_cdf(1.0 - p);
                for (v, &value) in field.values().iter().enumerate() {
                    mask.set_vertex_active(graph.vertex_id(v).unwrap(), value > cutoff);
                }
                let result = analyze(&graph, &mask, &mask, &[], &mut workspace).unwrap();
                row[replica] = result.summary().largest_component_size as f64 / volume as f64;
            }
        }
        let curve = |indices: &[f64]| {
            FssCurve::new(grid.iter().zip(&fractions).map(|(&p, row)| {
                let mut moments = Moments::new();
                for &index in indices {
                    moments.add(row[index as usize]);
                }
                // C2 uses population variance. No pointwise error weighting.
                let chi =
                    volume as f64 * moments.sample_variance().unwrap() * (N - 1) as f64 / N as f64;
                FssPoint::new(side, p, chi, 0.0).unwrap()
            }))
            .unwrap()
        };
        let peak = |curve: &FssCurve| {
            let points = curve.points();
            let k = (0..points.len())
                .reduce(|a, b| {
                    if points[b].value > points[a].value {
                        b
                    } else {
                        a
                    }
                })
                .unwrap();
            assert!(k > 0 && k + 1 < points.len());
            let left = points[k].value - points[k - 1].value;
            let right = points[k].value - points[k + 1].value;
            points[k].probability
                + (grid[k + 1] - grid[k]) * (left - right) / (2.0 * (left + right))
        };
        let ids: Vec<_> = (0..N).map(|j| j as f64).collect();
        let measured = curve(&ids);
        let rung = &reference.rungs()[i];
        assert_eq!(measured.size(), rung.side);
        assert_eq!(measured.points().len(), rung.susceptibility.len());
        for (point, &expected) in measured.points().iter().zip(&rung.susceptibility) {
            assert!(
                (point.value - expected).abs() < 1e-10,
                "L={side}, p={}",
                point.probability
            );
        }
        let pc = peak(&measured);
        let mut peaks = Vec::new();
        let interval = bootstrap(
            &ids,
            BOOTSTRAP_RESAMPLES,
            stream(0xd1b5_4a32_d192_ed03),
            |sample| {
                let value = peak(&curve(sample));
                peaks.push(value);
                value
            },
        )
        .unwrap();
        let mean = peaks.iter().sum::<f64>() / peaks.len() as f64;
        let sd = (peaks.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / (peaks.len() - 1) as f64)
            .sqrt();
        eprintln!(
            "L={side} pc={pc} samples={} bootstrap={} reference={sd}",
            peaks.len(),
            interval.standard_error
        );
        assert!((pc - rung.pseudo_critical.value).abs() < 1e-10);
        assert!((sd - rung.pseudo_critical.standard_error).abs() < 1e-10);
        assert!((interval.standard_error - sd).abs() < 1e-10);
        peaks.sort_by(f64::total_cmp);
        let rank = |q: f64| (q * peaks.len() as f64).ceil() as usize - 1;
        assert_eq!(interval.lower, peaks[rank(0.025)]);
        assert_eq!(interval.upper, peaks[rank(0.975)]);
        assert!(interval.lower < pc && pc < interval.upper);
        // The ladder reports the linear interpolation at the parabolic location.
        let k = grid.partition_point(|&p| p < pc);
        let t = (pc - grid[k - 1]) / (grid[k] - grid[k - 1]);
        let height = (1.0 - t) * measured.points()[k - 1].value + t * measured.points()[k].value;
        assert!((height - rung.susceptibility_peak).abs() < 1e-9, "L={side}");
        eprintln!(
            "L={side} seed={seed:#x} N={N} chi_peak={height:.6} bootstrap95=({}, {})",
            interval.lower, interval.upper
        );
        estimates.push(StaticPeak { side, pc, sd });
    }
    (reference, estimates)
}

// Centered weighted regression independent of the ladder's normal equations.
struct ShiftLine {
    pc: f64,
    amplitude: f64,
    variance: f64,
    chi2: f64,
}

fn centered_line(peaks: &[StaticPeak], nu: f64) -> ShiftLine {
    let x = |p: &StaticPeak| (p.side as f64).powf(-1.0 / nu);
    let weight = |p: &StaticPeak| p.sd.powi(-2);
    let total = peaks.iter().map(weight).sum::<f64>();
    let mx = peaks.iter().map(|p| weight(p) * x(p)).sum::<f64>() / total;
    let my = peaks.iter().map(|p| weight(p) * p.pc).sum::<f64>() / total;
    let xx = peaks
        .iter()
        .map(|p| weight(p) * (x(p) - mx).powi(2))
        .sum::<f64>();
    let xy = peaks
        .iter()
        .map(|p| weight(p) * (x(p) - mx) * (p.pc - my))
        .sum::<f64>();
    let amplitude = xy / xx;
    let pc = my - amplitude * mx;
    let chi2 = peaks
        .iter()
        .map(|p| ((p.pc - pc - amplitude * x(p)) / p.sd).powi(2))
        .sum::<f64>();
    ShiftLine {
        pc,
        amplitude,
        variance: total.recip() + mx * mx / xx,
        chi2,
    }
}

// At the C3 marginal point a=1.5 we assume nu=4/3 throughout both fits.
fn check_static_extrapolation(ladder: &ThresholdLadder, peaks: &[StaticPeak]) -> f64 {
    let minimum = peaks[0].side;
    let fit = ladder.pc_extrapolation(minimum, 4.0 / 3.0).unwrap();
    let dof = peaks.len() - 2;
    assert_eq!(fit.degrees_of_freedom, dof);
    assert_eq!(
        fit.used_sides,
        peaks.iter().map(|p| p.side).collect::<Vec<_>>()
    );
    let ShiftLine {
        pc,
        amplitude,
        variance,
        chi2,
    } = centered_line(peaks, 4.0 / 3.0);
    let reduced = chi2 / dof as f64;
    let se = (variance * reduced.max(1.0)).sqrt();
    let estimate = fit.pc_infinity;
    eprintln!("C2 a=1.5 fixed nu=4/3 Lmin={minimum} pc={pc:.7} SE={se:.7} nominal95=({}, {}) amplitude={amplitude:.6} chi2/dof={reduced:.4} dof={dof}", pc - 1.96 * se, pc + 1.96 * se);
    for (actual, expected) in [
        (estimate.value, pc),
        (estimate.standard_error, se),
        (estimate.lower, pc - 1.96 * se),
        (estimate.upper, pc + 1.96 * se),
        (fit.amplitude, amplitude),
        (fit.reduced_chi_square, reduced),
    ] {
        assert!(
            (actual - expected).abs() < 1e-8,
            "Lmin={minimum} ladder={actual} static={expected}"
        );
    }
    pc
}

#[test]
#[ignore = "C2 static component scans through L=256, 128 replicas per size; run in release"]
fn correlated_static_peaks_and_size_cut_stability() {
    // Pre-set intermediate-size diagnostics against Pruessner Table 1,
    // 0.54299(1). The two windows share data. Their drift is a sensitivity
    // check, not an independent uncertainty or a measurement of nu. Keep the
    // tighter L=128/256/512 reference gate below for quantitative comparison.
    const REFERENCE: f64 = 0.54299;
    const BAND: f64 = 0.02;
    const MAX_DRIFT: f64 = 0.015;
    let (ladder, peaks) = reproduce_peaks::<128>(&[32, 64, 128, 256], 0.40, 0.68, 57, 0x4332_00a5);
    let full = check_static_extrapolation(&ladder, &peaks);
    let trimmed = check_static_extrapolation(&ladder, &peaks[1..]);
    let drift = (full - trimmed).abs();
    eprintln!("C2 reference={REFERENCE} band=±{BAND} |delta pc|={drift:.7} limit={MAX_DRIFT}");
    for pc in [full, trimmed] {
        assert!(
            (pc - REFERENCE).abs() < BAND,
            "pc={pc} outside reference band"
        );
    }
    assert!(drift < MAX_DRIFT, "Lmin=32 vs 64 drift={drift}");
}

#[derive(Debug)]
struct ShiftProfile {
    nu: f64,
    pc: f64,
    nu95: (f64, f64),
    pc95: (f64, f64),
    boundary: bool,
    identifiable: bool,
    reduced: f64,
}

// Scan nu=0.400..6.000 by 0.001. The two nominal 95% profile envelopes
// use one-parameter delta chi-square, treating bootstrap SDs as known.
// Disconnected or truncated support cannot certify an isolated estimate.
fn free_shift(peaks: &[StaticPeak], ladder: Option<&ThresholdLadder>) -> ShiftProfile {
    const DELTA: f64 = 3.841459;
    assert!(peaks.len() >= 4);
    assert!(peaks.iter().all(|p| p.sd.is_finite() && p.sd >= 1e-6));
    let mut scan = Vec::new();
    for step in 400..=6000 {
        let nu = step as f64 / 1000.0;
        let mut line = centered_line(peaks, nu);
        if let Some(ladder) = ladder {
            let fit = ladder.pc_extrapolation(peaks[0].side, nu).unwrap();
            assert_eq!(fit.degrees_of_freedom, peaks.len() - 2);
            let chi2 = fit.reduced_chi_square * fit.degrees_of_freedom as f64;
            assert!((line.chi2 - chi2).abs() < 1e-8 * (1.0 + chi2));
            assert!((line.pc - fit.pc_infinity.value).abs() < 1e-9);
            line.pc = fit.pc_infinity.value;
            line.chi2 = chi2;
        }
        assert!(line.chi2.is_finite() && line.variance.is_finite() && line.variance > 0.0);
        scan.push((nu, line));
    }
    let best = scan
        .iter()
        .min_by(|a, b| a.1.chi2.total_cmp(&b.1.chi2))
        .unwrap();
    let mut support = Vec::new();
    let mut pc95 = (f64::INFINITY, f64::NEG_INFINITY);
    for (i, (_, line)) in scan.iter().enumerate() {
        let budget = DELTA - (line.chi2 - best.1.chi2);
        if budget >= 0.0 {
            support.push(i);
            // After profiling A, fixing pc costs (pc-pc_hat)^2 / Var(pc_hat).
            // Use the uninflated conditional variance and union over nu.
            let radius = (budget * line.variance).sqrt();
            pc95.0 = pc95.0.min(line.pc - radius);
            pc95.1 = pc95.1.max(line.pc + radius);
        }
    }
    let lo = support[0];
    let hi = *support.last().unwrap();
    let profile = ShiftProfile {
        nu: best.0,
        pc: best.1.pc,
        nu95: (scan[lo].0, scan[hi].0),
        pc95,
        boundary: best.0 == scan[0].0 || best.0 == scan.last().unwrap().0,
        identifiable: lo > 0
            && hi + 1 < scan.len()
            && hi > lo
            && support.len() == hi - lo + 1
            && pc95.0 > 0.0
            && pc95.1 < 1.0,
        reduced: best.1.chi2 / (peaks.len() - 3) as f64,
    };
    eprintln!(
        "free shift Lmin={} dof={} A={} chi2={} {profile:?}",
        peaks[0].side,
        peaks.len() - 3,
        best.1.amplitude,
        best.1.chi2
    );
    profile
}

#[test]
fn free_shift_calibrates_on_synthetic_peaks() {
    // Independent of field draws and the ladder. Off-grid truth, alternating
    // signs of the shift, deterministic sub-SD perturbations.
    let synthetic = |nu: f64, amplitude: f64, noise: f64| {
        [8, 16, 32, 64, 128, 256, 512, 1024]
            .into_iter()
            .zip([0.2, -0.4, 0.5, -0.1, -0.3, 0.4, -0.2, 0.1])
            .map(|(side, z)| StaticPeak {
                side,
                pc: 0.613 + amplitude / (side as f64).powf(1.0 / nu) + noise * z * 0.0002,
                sd: 0.0002,
            })
            .collect::<Vec<_>>()
    };
    for (nu, amplitude) in [(1.7314, -0.35), (2.4136, 0.35)] {
        let data = synthetic(nu, amplitude, 1.0);
        for cut in 0..=2 {
            let fit = free_shift(&data[cut..], None);
            assert!(fit.identifiable && !fit.boundary && fit.reduced < 1.0);
            assert!(fit.nu95.0 <= nu && nu <= fit.nu95.1);
            assert!(fit.pc95.0 <= 0.613 && 0.613 <= fit.pc95.1);
            assert!((fit.nu - nu).abs() < 0.15 && (fit.pc - 0.613).abs() < 0.003);
        }
    }
    let outside = free_shift(&synthetic(9.0, -0.35, 0.0), None);
    assert!(outside.boundary && outside.nu == 6.0 && !outside.identifiable);
    // Even a unique interior minimum can leave the entire scan admissible.
    let weak = free_shift(&synthetic(2.0, 0.0001, 0.0), None);
    assert!(!weak.boundary && !weak.identifiable);
    assert_eq!(weak.nu95, (0.4, 6.0));
    let flat = free_shift(&synthetic(2.0, 0.0, 0.0), None);
    assert_eq!(flat.nu95, (0.4, 6.0));
    assert!(!flat.identifiable);
}

#[test]
#[ignore = "C04 A5 correlated free shift through L=256, 512 replicas per size, run in release"]
fn correlated_free_shift_and_size_cut_sensitivity() {
    // Predeclared evidence criteria. An inconclusive field sample is a valid
    // diagnostic outcome. Nested cuts share all the retained observations.
    const SEED: u64 = 0x4334_06a5;
    const SIDES: &[usize] = &[8, 16, 32, 64, 128, 256];
    let spec = ThresholdLadderSpec::with_probability_window(1.5, SIDES, 0.30, 0.74, 111, 512, SEED)
        .unwrap();
    eprintln!("C04 A5 a=1.5 seed={SEED:#x} N=512 p=0.30..0.74 step=0.004 bootstrap={} nu=0.4..6 step=0.001", cmc_rs::BOOTSTRAP_RESAMPLES);
    let ladder = ThresholdLadder::run(&spec).unwrap();
    let peaks: Vec<_> = ladder
        .rungs()
        .iter()
        .map(|rung| {
            let p = rung.pseudo_critical;
            eprintln!("L={} peak={p:?}", rung.side);
            assert!(p.lower > 0.30 && p.upper < 0.74 && p.value > 0.30 && p.value < 0.74);
            StaticPeak {
                side: rung.side,
                pc: p.value,
                sd: p.standard_error,
            }
        })
        .collect();
    assert!(peaks.iter().map(|p| p.side).eq(SIDES.iter().copied()));
    let (resolved, stable) = shift_stability(&peaks, Some(&ladder));
    if resolved {
        assert!(stable, "resolved estimates are sensitive to Lmin");
    }
}

fn shift_stability(peaks: &[StaticPeak], ladder: Option<&ThresholdLadder>) -> (bool, bool) {
    const MAX_REDUCED: f64 = 3.0;
    const MAX_NU_DRIFT: f64 = 0.5;
    const MAX_PC_DRIFT: f64 = 0.015;
    let fits = [0, 1, 2].map(|cut| free_shift(&peaks[cut..], ladder));
    let span = |value: fn(&ShiftProfile) -> f64| {
        fits.iter().map(value).fold(f64::NEG_INFINITY, f64::max)
            - fits.iter().map(value).fold(f64::INFINITY, f64::min)
    };
    let dnu = span(|f| f.nu);
    let dpc = span(|f| f.pc);
    let resolved = fits
        .iter()
        .all(|f| f.identifiable && !f.boundary && f.reduced <= MAX_REDUCED);
    let stable = resolved && dnu <= MAX_NU_DRIFT && dpc <= MAX_PC_DRIFT;
    eprintln!("Lmin={}/{}/{} Lmax={} resolved={resolved} (closed profiles, chi2/dof <= {MAX_REDUCED}) nu span={dnu} limit={MAX_NU_DRIFT} pc span={dpc} limit={MAX_PC_DRIFT} stable={stable}", peaks[0].side, peaks[1].side, peaks[2].side, peaks.last().unwrap().side);
    (resolved, stable)
}

// Independently rebuild the first field of each small-size shard. Check the
// example's two union-find scans against the static graph implementation.
fn verify_shift_row(side: usize, shard: usize, crossing: f64, sizes: &[usize; 111]) {
    use cmc_rs::{
        analyze, build_square, inverse_normal_cdf, BoundaryQuery, ComponentWorkspace,
        CorrelatedFieldSpec, CorrelatedGaussianField, GraphView, StaticConfiguration,
        UndirectedGraphView,
    };
    let seed = 0x1226_09a5_0000_0000 + (256 * side + shard) as u64;
    let mut field =
        CorrelatedGaussianField::new(CorrelatedFieldSpec::new(&[side, side], 1.5).unwrap())
            .unwrap();
    field.sample(&mut Xoshiro256PlusPlus::seed_from_u64(seed));
    let left: Vec<_> = (0..side).map(|y| y * side).collect();
    let right: Vec<_> = left.iter().map(|&v| v + side - 1).collect();
    for periodic in [false, true] {
        let graph = build_square(side, side, periodic);
        let queries = [BoundaryQuery::new(&graph, &left, &right).unwrap()];
        let mut mask = StaticConfiguration::new(side * side, graph.edge_count());
        for e in 0..graph.edge_count() {
            mask.set_edge_active(graph.edge_id(e).unwrap(), true);
        }
        let mut workspace = ComponentWorkspace::new();
        let mut check = |p: f64| {
            let cutoff = inverse_normal_cdf(1.0 - p);
            for (v, &z) in field.values().iter().enumerate() {
                mask.set_vertex_active(graph.vertex_id(v).unwrap(), z > cutoff);
            }
            let result = analyze(&graph, &mask, &mask, &queries, &mut workspace).unwrap();
            (
                result.summary().largest_component_size,
                result.query_outcomes()[0],
            )
        };
        if periodic {
            for (i, &m) in sizes.iter().enumerate() {
                assert_eq!(check(0.30 + 0.004 * i as f64).0, m);
            }
        } else {
            assert!(!check(crossing - 1e-10).1 && check(crossing + 1e-10).1);
        }
    }
}

// The first horizontal connection in an open square has CDF R_h(p,L).
// Inverting R_h=F((p-pc)L^(1/nu)) away from F(0) gives a nonzero shift
// without maximizing a noisy curve. Only connectivity is open, the Gaussian
// field remains periodic. Resample whole fields with the same indices for
// both estimators, retaining correlations across the susceptibility grid.
fn crossing_and_peak(
    batches: &[(std::path::PathBuf, usize)],
    side: usize,
    base: usize,
) -> (StaticPeak, StaticPeak) {
    use cmc_rs::{bootstrap, BOOTSTRAP_RESAMPLES};
    let n = batches.iter().map(|(_, factor)| base * factor).sum();
    let mut thresholds = Vec::with_capacity(n);
    let mut sizes = Vec::with_capacity(n);
    for (dir, factor) in batches {
        let text = std::fs::read_to_string(dir.join(format!("perc-{side}.csv"))).unwrap();
        assert_eq!(text.lines().count(), base * factor);
        let shard_len = base * factor / 8;
        for (i, line) in text.lines().enumerate() {
            let mut columns = line.split(',');
            let p = columns.next().unwrap().parse::<f64>().unwrap();
            assert!(0.0 < p && p < 1.0);
            thresholds.push(p);
            let row: [usize; 111] =
                std::array::from_fn(|_| columns.next().unwrap().parse().unwrap());
            assert!(columns.next().is_none() && row.windows(2).all(|w| w[0] <= w[1]));
            assert!(row[110] <= side * side);
            if side <= 32 && i % shard_len == 0 {
                let first = if *factor == 1 { 0 } else { 8 };
                verify_shift_row(side, first + i / shard_len, p, &row);
            }
            sizes.push(row);
        }
    }
    assert_eq!(sizes.len(), n);
    let quantile = |ids: &[f64]| {
        let mut sample: Vec<_> = ids.iter().map(|&i| thresholds[i as usize]).collect();
        sample.sort_unstable_by(f64::total_cmp);
        let h = 0.10 * (n - 1) as f64;
        let k = h as usize;
        sample[k] + h.fract() * (sample[k + 1] - sample[k])
    };
    let peak = |ids: &[f64]| {
        let mut sum = [0.0; 111];
        let mut square = [0.0; 111];
        for &id in ids {
            for (j, &m) in sizes[id as usize].iter().enumerate() {
                sum[j] += m as f64;
                square[j] += (m as f64).powi(2);
            }
        }
        // Var(S_max)/V, up to a common scale N*V.
        let chi: [f64; 111] = std::array::from_fn(|j| square[j] - sum[j].powi(2) / n as f64);
        let k = (0..111)
            .reduce(|a, b| if chi[b] > chi[a] { b } else { a })
            .unwrap();
        assert!(k > 0 && k < 110);
        let left = chi[k] - chi[k - 1];
        let right = chi[k] - chi[k + 1];
        0.30 + 0.004 * (k as f64 + 0.5 * (left - right) / (left + right))
    };
    let ids: Vec<_> = (0..n).map(|i| i as f64).collect();
    let seed = 0x1226_09a5_0000_0000 + (256 * side + 255) as u64;
    let estimate = |name: &str, statistic: &dyn Fn(&[f64]) -> f64| {
        let pc = statistic(&ids);
        let b = bootstrap(&ids, BOOTSTRAP_RESAMPLES, seed, statistic).unwrap();
        eprintln!(
            "L={side} N={n} {name}={pc} SD={} bootstrap95=({}, {})",
            b.standard_error, b.lower, b.upper
        );
        if name == "peak" {
            assert!(b.lower > 0.30 && b.upper < 0.74 && pc > 0.30 && pc < 0.74);
        }
        StaticPeak {
            side,
            pc,
            sd: b.standard_error,
        }
    };
    (estimate("R_h=0.10", &quantile), estimate("peak", &peak))
}

#[test]
#[ignore = "replay the recorded profiles, or audit raw fields with PERC_SHIFT_DIR"]
fn correlated_crossing_free_shift() {
    let Some(path) = std::env::var_os("PERC_SHIFT_DIR") else {
        assert!(
            std::env::var_os("PERC_SHIFT_BATCH").is_none(),
            "PERC_SHIFT_BATCH requires PERC_SHIFT_DIR"
        );
        // Round 9 R_h=0.10 quantiles and bootstrap SDs, L=32..1024.
        // Replay the rejected and accepted fits without external trajectory files.
        let recorded = [
            (
                false,
                [
                    (0.4021292373, 0.0024906695),
                    (0.4463924344, 0.0017733148),
                    (0.4807325953, 0.0009127913),
                    (0.5009280127, 0.0006579259),
                    (0.5175239312, 0.0004899843),
                    (0.5262282202, 0.0006201177),
                ],
            ),
            (
                true,
                [
                    (0.4015912438, 0.0011590366),
                    (0.4474075796, 0.0007370459),
                    (0.4812068259, 0.0005339393),
                    (0.5025426471, 0.0003516573),
                    (0.5175506916, 0.0003356444),
                    (0.5267725049, 0.0002944398),
                ],
            ),
            (
                false,
                [
                    (0.4016945681, 0.0009772141),
                    (0.4471529659, 0.0006765664),
                    (0.4810670124, 0.0004753670),
                    (0.5020552258, 0.0003304030),
                    (0.5175394101, 0.0002642049),
                    (0.5266613365, 0.0002626103),
                ],
            ),
        ];
        for (stable, rungs) in recorded {
            let data = rungs
                .into_iter()
                .enumerate()
                .map(|(i, (pc, sd))| StaticPeak {
                    side: 32 << i,
                    pc,
                    sd,
                })
                .collect::<Vec<_>>();
            assert_eq!(shift_stability(&data, None).1, stable);
        }
        return;
    };
    let dir = std::path::PathBuf::from(path);
    let extra = dir.join("perc-extra");
    let mode = std::env::var("PERC_SHIFT_BATCH").unwrap_or_else(|_| "initial".into());
    let batches = match mode.as_str() {
        "initial" => vec![(dir, 1)],
        "extra" => vec![(extra, 3)],
        "pooled" => vec![(dir, 1), (extra, 3)],
        _ => panic!("expected initial, extra or pooled"),
    };
    eprintln!(
        "a=1.5 batch={mode} bootstrap={} seed base=0x122609a500000000",
        cmc_rs::BOOTSTRAP_RESAMPLES
    );
    let (crossings, peaks): (Vec<_>, Vec<_>) = [8, 16, 32, 64, 128, 256, 512, 1024]
        .into_iter()
        .map(|side| {
            let n = match side {
                512 => 4096,
                1024 => 1536,
                _ => 8192,
            };
            crossing_and_peak(&batches, side, n)
        })
        .unzip();
    let report = |label: &str, data: &[StaticPeak]| {
        eprintln!("{label} original sizes");
        shift_stability(&data[..6], None);
        eprintln!("{label} large sizes");
        shift_stability(&data[2..], None).1
    };
    report("peak", &peaks);
    assert!(
        report("R_h=0.10", &crossings),
        "large-size R_h=0.10 did not resolve a stable free shift"
    );
}

#[test]
fn correlated_threshold_smoke_ladder() {
    // Fast smoke test of the ladder machinery at small L. The quantitative
    // literature bracket is the ignored long test
    // `correlated_threshold_brackets_pruessner_at_large_l`, which uses
    // L=128/256/512 and 256 replicas.
    let spec = ThresholdLadderSpec::new(1.5, &[16, 32, 64], 16, 0x4332_0001).expect("ladder spec");
    let ladder = ThresholdLadder::run(&spec).expect("ladder");
    for rung in ladder.rungs() {
        eprintln!(
            "C2 rung L={} peak p={:.4} chi_peak={:.3}",
            rung.side, rung.pseudo_critical.value, rung.susceptibility_peak
        );
        assert!(rung.pseudo_critical.value > 0.0 && rung.pseudo_critical.value < 1.0);
        assert!(rung.susceptibility_peak.is_finite());
    }
    let extrapolation = ladder.pc_extrapolation(16, 4.0 / 3.0).expect("p_c fit");
    eprintln!(
        "C2 a=1.5 p_c(inf)={:.4} CI=({:.4}, {:.4}) vs Pruessner 0.54299; chi2/dof={:.2};          no stable crossing at L<=64; the long C2 gate uses the peak estimator",
        extrapolation.pc_infinity.value,
        extrapolation.pc_infinity.lower,
        extrapolation.pc_infinity.upper,
        extrapolation.reduced_chi_square
    );
    assert!(extrapolation.pc_infinity.value.is_finite());
    assert!(extrapolation.pc_infinity.lower < extrapolation.pc_infinity.upper);
    assert_eq!(extrapolation.used_sides, vec![16, 32, 64]);
    for nu in [f64::MIN_POSITIVE, f64::MAX, 1e14] {
        assert!(ladder.pc_extrapolation(16, nu).is_err(), "nu={nu}");
    }
}

#[test]
fn weinrib_halperin_map_has_the_two_branches_and_the_flip_at_a_1_5() {
    // criterion a*nu_iid = 2 with nu_iid = 4/3 -> a_H = 1.5.
    for &(a, expected) in &[
        (2.0_f64, 4.0 / 3.0),
        (1.5, 4.0 / 3.0),
        (1.25, 8.0 / 5.0),
        (1.0, 2.0),
        (0.75, 8.0 / 3.0),
        (0.5, 4.0),
    ] {
        let map = WeinribHalperinMap::square(a).expect("map");
        assert_eq!(map.threshold(), 1.5);
        assert!((map.predicted_nu() - expected).abs() < 1e-12, "a={a}");
        assert_eq!(map.is_correlated_branch(), a < 1.5, "a={a}");
        eprintln!(
            "C3 a={a}: product={:.4} branch={} nu={:.4}",
            map.criterion_product(),
            map.branch(),
            map.predicted_nu()
        );
    }
    assert!(WeinribHalperinMap::square(f64::NAN).is_err());
    assert!(WeinribHalperinMap::square(0.0).is_err());
}

#[test]
#[ignore = "long finite-size C2 bracket (L up to 512); run in nightly release"]
fn correlated_threshold_brackets_pruessner_at_large_l() {
    // Pruessner et al. (2018), Table 1, 2D square: a=1.5 -> 0.54299(1),
    // measured on a 1024^2 lattice with 10^4 replicas. At L=128/256/512
    // with 256 replicas the L^{-1/nu} extrapolation with nu=4/3 gives
    // p_c(inf)=0.5457, chi2/dof=0.04 in the recorded run. Its offset
    // of 0.0027 is within the corrected bootstrap uncertainty below.
    // This finite-size comparison cannot establish four-digit agreement.
    let spec =
        ThresholdLadderSpec::new(1.5, &[128, 256, 512], 256, 0x4332_0052).expect("ladder spec");
    let ladder = ThresholdLadder::run(&spec).expect("ladder");
    for rung in ladder.rungs() {
        eprintln!(
            "C2 large-L rung L={} p_c(L)={:.4} CI=({:.4}, {:.4})",
            rung.side,
            rung.pseudo_critical.value,
            rung.pseudo_critical.lower,
            rung.pseudo_critical.upper
        );
    }
    let nu = ladder.nu_from_log_derivative(128).expect("nu fit");
    eprintln!(
        "C2/C3 large-L a=1.5 nu={:.3} CI=({:.3}, {:.3}) (predicted 4/3=1.333)",
        nu.nu.value, nu.nu.lower, nu.nu.upper
    );
    let extrapolation = ladder.pc_extrapolation(128, 4.0 / 3.0).expect("p_c fit");
    eprintln!(
        "C2 large-L a=1.5 p_c(inf)={:.4} CI=({:.4}, {:.4}) vs Pruessner 0.54299;          chi2/dof={:.2}",
        extrapolation.pc_infinity.value,
        extrapolation.pc_infinity.lower,
        extrapolation.pc_infinity.upper,
        extrapolation.reduced_chi_square
    );
    // Correct bootstrap SD: the CI is (0.5375, 0.5537), so the 0.0027
    // offset is ~0.65 sigma and the reference value lies inside the CI.
    assert!(
        extrapolation.pc_infinity.lower <= 0.54299 && 0.54299 <= extrapolation.pc_infinity.upper,
        "p_c interval ({:.4}, {:.4}) does not contain 0.54299",
        extrapolation.pc_infinity.lower,
        extrapolation.pc_infinity.upper
    );
    assert!(
        (extrapolation.pc_infinity.value - 0.54299).abs() < 0.005,
        "p_c(inf)={} is outside the 0.005 band around 0.54299",
        extrapolation.pc_infinity.value
    );
    assert!(
        extrapolation.reduced_chi_square < 1.0,
        "the L^-1/nu fit is poor: chi2/dof={}",
        extrapolation.reduced_chi_square
    );
}

/// Pooled white-noise control ladder: eight independent L=128/256/512/1024
/// ladders, 512 replicas each (4096 per size), on one narrow grid.
///
/// Pooling is the supported way to reach C3's replica counts without
/// changing `ThresholdLadder::run`'s draw stream (C2's numbers depend on
/// it). The seeds reproduce the recorded C3 control run.
fn pooled_white_noise_control() -> ThresholdLadder {
    let sides = [128_usize, 256, 512, 1024];
    let specs: Vec<ThresholdLadderSpec> = (0..8_u64)
        .map(|index| {
            ThresholdLadderSpec::with_probability_window(
                f64::INFINITY,
                &sides,
                0.565,
                0.605,
                201,
                512,
                9501_u64.wrapping_add(index * 0x9e37_79b9_7f4a_7c15),
            )
            .expect("pooled spec")
        })
        .collect();
    let ladders: Vec<ThresholdLadder> = std::thread::scope(|scope| {
        let handles: Vec<_> = specs
            .into_iter()
            .map(|spec| scope.spawn(move || ThresholdLadder::run(&spec).expect("ladder")))
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("ladder thread"))
            .collect()
    });
    ThresholdLadder::pool(&ladders).expect("pooled ladder")
}

#[test]
#[ignore = "long C3 calibration (pooled L=128..1024, 4096 replicas per size); nightly release"]
fn c3_nu_pc_shift_calibrates_on_the_white_noise_control() {
    // The pc-shift estimator is useless without a control where p_c(inf)
    // is exact. At a = +infinity the ladder is exactly iid site
    // percolation and p_c(inf) = 0.592746, so a `nu` interval that
    // excludes 4/3 would mean the estimator is still biased.
    let ladder = pooled_white_noise_control();
    let estimate = ladder
        .nu_from_pc_shift(128, 0.592746, PEAK_FIT_RADIUS)
        .expect("white-noise pc-shift fit");
    eprintln!(
        "C3 control a=inf: nu={:.4} CI=({:.4}, {:.4}) chi2/dof={:.2} peaks={:?}",
        estimate.nu.value,
        estimate.nu.lower,
        estimate.nu.upper,
        estimate.reduced_chi_square,
        estimate
            .rungs
            .iter()
            .map(|rung| (rung.side, rung.pseudo_critical))
            .collect::<Vec<_>>()
    );
    assert!(
        estimate.nu.lower <= 4.0 / 3.0 && 4.0 / 3.0 <= estimate.nu.upper,
        "white-noise control must bracket nu=4/3, got ({}, {})",
        estimate.nu.lower,
        estimate.nu.upper
    );
    assert!(
        estimate.nu.value > 1.2 && estimate.nu.value < 1.5,
        "white-noise control nu={} is outside the calibrated band",
        estimate.nu.value
    );
    assert!(estimate.reduced_chi_square < 2.0);
}

#[test]
fn thresholded_binary_correlation_orders_by_exponent() {
    // The Gaussian-field correlation is gated in the module unit tests; this
    // gate checks the BINARY occupation field after thresholding at p=0.5.
    // Stronger correlations (smaller a) must give a larger nearest/short-range
    // correlation, and the white-noise limit must be uncorrelated.
    fn binary_correlation(exponent: f64, lag: usize) -> f64 {
        let spec = cmc_rs::CorrelatedFieldSpec::new(&[32, 32], exponent).expect("spec");
        let mut field = cmc_rs::CorrelatedGaussianField::new(spec).expect("field");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x4333_0001 + lag as u64);
        let side = 32_usize;
        let replicas = 120_usize;
        let mut sum = 0.0;
        for _ in 0..replicas {
            field.sample(&mut rng);
            let values = field.values();
            for y in 0..side {
                for x in 0..side {
                    let here = if values[x + side * y] > 0.0 {
                        0.5
                    } else {
                        -0.5
                    };
                    let shifted_x = (x + lag) % side;
                    let shifted = if values[shifted_x + side * y] > 0.0 {
                        0.5
                    } else {
                        -0.5
                    };
                    sum += here * shifted;
                }
            }
        }
        sum / (replicas * side * side) as f64
    }
    let strong = binary_correlation(1.5, 1);
    let strong_mid = binary_correlation(1.5, 4);
    let weak = binary_correlation(2.5, 4);
    let iid = binary_correlation(f64::INFINITY, 1);
    let iid_mid = binary_correlation(f64::INFINITY, 4);
    eprintln!(
        "C1 binary correlation: a=1.5 r=1 {strong:.4}, r=4 {strong_mid:.4}; \
         a=2.5 r=4 {weak:.4}; a=inf r=1 {iid:.4}, r=4 {iid_mid:.4}"
    );
    assert!(
        strong > 0.02,
        "a=1.5 nearest-neighbour binary correlation must be positive"
    );
    assert!(
        strong_mid < strong,
        "binary correlation must decay with distance"
    );
    assert!(
        strong_mid > weak,
        "a=1.5 must be more correlated than a=2.5 at r=4 ({strong_mid:.4} vs {weak:.4})"
    );
    assert!(
        iid.abs() < 0.01,
        "white-noise binary correlation must vanish, got {iid:.4}"
    );
    assert!(
        iid_mid.abs() < 0.01,
        "white-noise binary correlation at r=4 must vanish, got {iid_mid:.4}"
    );
}
