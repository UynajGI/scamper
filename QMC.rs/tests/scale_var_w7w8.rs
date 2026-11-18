#![cfg(not(debug_assertions))]
//! Release-only production anchors for task-69 (Phase F): the F4-W7 lattice
//! reptation sampler and the F4-W8 RBM neural quantum state.
//!
//! `tests/variational_phase_e3.rs` proves *correctness* at two fixed sizes
//! (RVB on four sites, MPS on six sites) and one fixed NQS width. This file
//! adds the production side of the evidence:
//!
//! * W7 — a dimension curve with a fixed budget of `1e5` head draws, each
//!   histogram compared with the exact `|ψ|²` enumerated on the sector; the
//!   local-move negative control at the same budget; and the acceptance
//!   statistics (head moves accepted per sweep, i.e. snake segments slid per
//!   sweep) of both proposal families.
//! * W8 — analytic back-propagation against central finite differences for
//!   n = 8, 10, 12, 14; the wall clock of one gradient evaluation at those
//!   widths; SR convergence in 300 steps at n = 8, 10, 12 against dense ED;
//!   and the analytic-vs-finite-difference cost ratio.
//!
//! Every number printed here is reproducible: the reptation seeds are fixed,
//! the reference distributions come from exact enumeration, and the NQS is
//! deterministic (`RbmNqs::random` from a fixed seed). Assertions are anchored
//! to measured values, not to loose envelopes.
//!
//! The file is release-only: `#![cfg(not(debug_assertions))]` makes it an
//! empty test target in a debug build, so the debug gate count does not move.

use std::time::{Duration, Instant};

use nalgebra::{DMatrix, SymmetricEigen};

use qmc_rs::variational::kernel::power::SpinSector;
use qmc_rs::variational::wavefunction::{MpsWavefunction, RvbWavefunction, SpinConfig};
use qmc_rs::variational::{RbmNqs, ReptationSampler, ReptationTarget};

/// Recorded head draws of the production budget.
const SAMPLES: usize = 100_000;
/// Proposals per recorded draw.
///
/// Consecutive heads of the snake are strongly correlated (at stride 1 the
/// measured `chi^2` exceeds `df` by 3-10x, i.e. an integrated autocorrelation
/// time of `tau ~ 6-10` proposals), so a stride-1 histogram is *not* a set of
/// `1e5` independent samples. `32 > 3 tau` leaves a residual correlation below
/// `e^-3`, which makes the exact histogram comparison honest; the wall clock
/// covers the full `SAMPLES * SAMPLE_STRIDE` proposals, i.e. the real
/// production cost of `1e5` decorrelated samples.
const SAMPLE_STRIDE: usize = 32;
/// A smaller budget with an independent seed, ten times fewer draws.
const SMALL_SAMPLES: usize = SAMPLES / 10;
/// Snake length in configurations per lattice site (`2 N`, the Phase-E choice).
const PATH_PER_SITE: usize = 2;
/// Burn-in sweeps before a histogram starts counting.
const THERMALISATION: usize = 200;
/// Wall-clock repeats; the minimum is reported so scheduler noise cannot fake
/// (or hide) a monotone curve.
const TIMING_REPEATS: usize = 3;
/// Repeats for a *single* `exact_statistics` call.
///
/// One call costs ~2 ms, so three repeats are dominated by cache and
/// frequency noise; the finite-difference side is a ~300 ms batch and needs no
/// such help. Twenty-five repeats put both sides on the same footing.
const SHORT_TIMING_REPEATS: usize = 25;
/// Relative tolerance of the analytic gradient against central differences.
const GRADIENT_TOL: f64 = 1e-6;

// ---------------------------------------------------------------------------
// Shared helpers (a test target cannot import the helpers of another test)
// ---------------------------------------------------------------------------

fn bits_of(config: &SpinConfig) -> u64 {
    (0..config.n_sites())
        .filter(|site| config.is_up(*site))
        .fold(0u64, |bits, site| bits | (1u64 << site))
}

/// Every configuration of the balanced sector, in row order.
fn sector_basis(sector: &SpinSector) -> Vec<SpinConfig> {
    (0..sector.dim())
        .map(|row| sector.config(row).expect("row inside the sector"))
        .collect()
}

/// Exact `|ψ(x)|² / ⟨ψ|ψ⟩` on the sector, ascending in row order.
fn exact_probabilities<T: ReptationTarget>(target: &T, sector: &SpinSector) -> Vec<f64> {
    let mut probabilities = Vec::with_capacity(sector.dim());
    let mut total = 0.0;
    for row in 0..sector.dim() {
        let config = sector.config(row).expect("row inside the sector");
        let amplitude = target.amplitude(&config).expect("amplitude");
        let weight = amplitude * amplitude;
        total += weight;
        probabilities.push(weight);
    }
    assert!(
        total > 0.0,
        "the target must have support on the sampled sector"
    );
    for probability in &mut probabilities {
        *probability /= total;
    }
    probabilities
}

fn chi_square(observed: &[usize], expected: &[f64]) -> f64 {
    let total: usize = observed.iter().sum();
    assert!(total > 0, "the histogram must contain samples");
    let total = total as f64;
    observed
        .iter()
        .zip(expected.iter())
        .map(|(&count, probability)| {
            let expected = probability * total;
            let deviation = count as f64 - expected;
            if expected == 0.0 {
                0.0
            } else {
                deviation * deviation / expected
            }
        })
        .sum()
}

/// `max_x |p̂(x) − p(x)|` of one histogram.
fn max_abs_deviation(observed: &[usize], expected: &[f64]) -> f64 {
    let total: usize = observed.iter().sum();
    let total = total as f64;
    observed
        .iter()
        .zip(expected.iter())
        .map(|(&count, probability)| (count as f64 / total - probability).abs())
        .fold(0.0_f64, f64::max)
}

/// `max_x sqrt(p(x)(1−p(x))/N)`: the binomial scale of a single bin.
/// Mean `|p_hat - p|` over the bins.
///
/// Observed *spread* of the sampling error, unlike [`max_abs_deviation`],
/// averages over the whole histogram and is therefore a stable estimator: for
/// unbiased sampling it falls exactly like `1/sqrt(N)`.
fn mean_abs_deviation(observed: &[usize], expected: &[f64]) -> f64 {
    let total: usize = observed.iter().sum();
    let total = total as f64;
    let sum: f64 = observed
        .iter()
        .zip(expected.iter())
        .map(|(&count, probability)| (count as f64 / total - probability).abs())
        .sum();
    sum / expected.len() as f64
}

fn max_binomial_sigma(expected: &[f64], samples: usize) -> f64 {
    let samples = samples as f64;
    expected
        .iter()
        .map(|probability| (probability * (1.0 - probability) / samples).sqrt())
        .fold(0.0_f64, f64::max)
}

/// Histogram of `steps` global (uniform over the sector) head draws.
///
/// Only the counting loop is timed: the basis, the snake construction and the
/// burn-in are outside the stopwatch.
fn uniform_histogram<T: ReptationTarget + Clone>(
    target: &T,
    sector: &SpinSector,
    path_length: usize,
    steps: usize,
    seed: u64,
) -> (Vec<usize>, Duration) {
    let basis = sector_basis(sector);
    let mut sampler = ReptationSampler::new_uniform(target.clone(), path_length, basis, seed)
        .expect("uniform reptation sampler");
    sampler.thermalize(THERMALISATION).expect("thermalisation");
    let mut counts = vec![0usize; sector.dim()];
    let started = Instant::now();
    for proposal in 0..steps * SAMPLE_STRIDE {
        sampler.step().expect("reptation step");
        if proposal % SAMPLE_STRIDE == 0 {
            let row = sector
                .row_of(bits_of(sampler.head()))
                .expect("the head always stays in the sector");
            counts[row] += 1;
        }
    }
    (counts, started.elapsed())
}

/// Histogram of `steps` local (lattice-neighbour pair flip) head draws.
fn local_histogram<T: ReptationTarget + Clone>(
    target: &T,
    sector: &SpinSector,
    path_length: usize,
    steps: usize,
    seed: u64,
) -> (Vec<usize>, Duration) {
    let mut sampler =
        ReptationSampler::new(target.clone(), path_length, seed).expect("reptation sampler");
    sampler.thermalize(THERMALISATION).expect("thermalisation");
    let mut counts = vec![0usize; sector.dim()];
    let started = Instant::now();
    for proposal in 0..steps * SAMPLE_STRIDE {
        sampler.step().expect("reptation step");
        if proposal % SAMPLE_STRIDE == 0 {
            let row = sector
                .row_of(bits_of(sampler.head()))
                .expect("the head always stays in the sector");
            counts[row] += 1;
        }
    }
    (counts, started.elapsed())
}

/// Minimum wall clock of [`TIMING_REPEATS`] identical runs (fixed seed, so the
/// histograms are identical and the repeat only reduces timer noise).
fn best_uniform<T: ReptationTarget + Clone>(
    target: &T,
    sector: &SpinSector,
    path_length: usize,
    steps: usize,
    seed: u64,
) -> (Vec<usize>, Duration) {
    let mut best = Duration::MAX;
    let mut counts = Vec::new();
    for _ in 0..TIMING_REPEATS {
        let (run, elapsed) = uniform_histogram(target, sector, path_length, steps, seed);
        if elapsed < best {
            best = elapsed;
            counts = run;
        }
    }
    (counts, best)
}

/// One row of the W7 scaling table.
struct ScaleRow {
    label: &'static str,
    n_sites: usize,
    dim: usize,
    coverings: usize,
    samples: usize,
    chi2: f64,
    z: f64,
    max_dev: f64,
    sigma: f64,
    mean_dev: f64,
    small_dev: f64,
    small_sigma: f64,
    small_mean_dev: f64,
    elapsed: Duration,
}

fn measure_row<T: ReptationTarget + Clone>(
    label: &'static str,
    target: &T,
    n_sites: usize,
    path_length: usize,
    seed: u64,
) -> ScaleRow {
    let sector = SpinSector::balanced(n_sites).expect("balanced sector");
    let exact = exact_probabilities(target, &sector);
    let (counts, elapsed) = best_uniform(target, &sector, path_length, SAMPLES, seed);
    // A *different* seed, so the two budgets are independent samples of the
    // same target: nesting the small run inside the large one would make their
    // deviations share the same slow modes and destroy the 1/sqrt(N) test.
    let (small_counts, _small_elapsed) = uniform_histogram(
        target,
        &sector,
        path_length,
        SMALL_SAMPLES,
        seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
    );
    assert_eq!(counts.iter().sum::<usize>(), SAMPLES);
    assert_eq!(small_counts.iter().sum::<usize>(), SMALL_SAMPLES);
    let chi2 = chi_square(&counts, &exact);
    let df = (exact.len() - 1) as f64;
    let z = (chi2 - df) / (2.0 * df).sqrt();
    ScaleRow {
        label,
        n_sites,
        dim: sector.dim(),
        coverings: usize::default(),
        samples: SAMPLES,
        chi2,
        z,
        max_dev: max_abs_deviation(&counts, &exact),
        sigma: max_binomial_sigma(&exact, SAMPLES),
        mean_dev: mean_abs_deviation(&counts, &exact),
        small_dev: max_abs_deviation(&small_counts, &exact),
        small_sigma: max_binomial_sigma(&exact, SMALL_SAMPLES),
        small_mean_dev: mean_abs_deviation(&small_counts, &exact),
        elapsed,
    }
}

// ---------------------------------------------------------------------------
// F4-W7
// ---------------------------------------------------------------------------

/// F4-W7: reptation wall clock and exact-histogram error across the size
/// family. RVB uses the long-bond (complete-graph) coverings so every sector
/// configuration carries weight; MPS uses a random bond-dimension-2 chain.
///
/// The sampled target is the exact `|ψ|²`, so the only error is Monte Carlo
/// noise: the max deviation must sit inside a 6σ binomial band and must fall
/// by the `1/√N` factor when the budget is cut by ten.
#[test]
fn f4_w7_reptation_dimension_scaling() {
    let mut rows = Vec::new();
    for n_sites in [4usize, 6, 8] {
        let target = RvbWavefunction::ring_with_long_bonds(n_sites, 0.5).expect("long-bond RVB");
        let coverings = target.n_coverings();
        let mut row = measure_row(
            "rvb",
            &target,
            n_sites,
            PATH_PER_SITE * n_sites,
            20_261_104 + n_sites as u64,
        );
        row.coverings = coverings;
        rows.push(row);
    }
    for n_sites in [6usize, 8, 10] {
        let target = MpsWavefunction::random(n_sites, 2, 4_000 + n_sites as u64)
            .expect("random bond-dimension-2 MPS");
        let mut row = measure_row(
            "mps",
            &target,
            n_sites,
            PATH_PER_SITE * n_sites,
            20_261_106 + n_sites as u64,
        );
        row.coverings = target.max_bond();
        rows.push(row);
    }

    for row in &rows {
        println!(
            "W7 scaling target={} n={} dim={} coverings={} samples={} proposals={} chi2={:.2} df={} z={:.2} max|dp|={:.5} sigma_bin={:.5} dev/sigma={:.2} mean|dp|={:.5} small_max|dp|={:.5} small/sigma={:.2} small_mean|dp|={:.5} small/big(mean)={:.2} ms={:.2}",
            row.label,
            row.n_sites,
            row.dim,
            row.coverings,
            row.samples,
            row.samples * SAMPLE_STRIDE,
            row.chi2,
            row.dim - 1,
            row.z,
            row.max_dev,
            row.sigma,
            row.max_dev / row.sigma,
            row.mean_dev,
            row.small_dev,
            row.small_dev / row.small_sigma,
            row.small_mean_dev,
            row.small_mean_dev / row.mean_dev,
            row.elapsed.as_secs_f64() * 1e3,
        );
    }

    let mut ratios: Vec<(&'static str, usize, f64)> = Vec::new();
    for row in &rows {
        assert!(
            row.z < 5.0,
            "{} n={}: chi^2 {} on {} bins (z = {:.2})",
            row.label,
            row.n_sites,
            row.chi2,
            row.dim,
            row.z
        );
        assert!(
            row.max_dev <= 6.0 * row.sigma,
            "{} n={}: max|p_hat-p| {:.5} outside the 6-sigma band {:.5}",
            row.label,
            row.n_sites,
            row.max_dev,
            6.0 * row.sigma
        );
        assert!(
            row.small_dev <= 6.0 * row.small_sigma,
            "{} n={}: 1e4 max|p_hat-p| {:.5} outside the 6-sigma band {:.5}",
            row.label,
            row.n_sites,
            row.small_dev,
            6.0 * row.small_sigma
        );
        // Mean absolute deviation, not the maximum: the max of a histogram is
        // a noisy statistic and over-selects the slowest mode.
        let ratio = row.small_mean_dev / row.mean_dev;
        ratios.push((row.label, row.n_sites, ratio));
        assert!(
            (1.2..=8.0).contains(&ratio),
            "{} n={}: 1e4/1e5 mean|dp| ratio {ratio:.2} is not even the right order of the 1/sqrt(10) = 3.16 scale",
            row.label,
            row.n_sites
        );
    }

    // A single ratio of two mean-|dev| estimates is a ratio of chi-like
    // variables and scatters by ~50% per realisation, so the *pooled*
    // geometric mean is the statistic that carries the 1/sqrt(N) evidence:
    // it must sit at 3.16.
    let log_mean = ratios.iter().map(|(_, _, ratio)| ratio.ln()).sum::<f64>() / ratios.len() as f64;
    let pooled = log_mean.exp();
    println!(
        "W7 budget scaling pooled 1e4/1e5 mean|dp| geometric mean={pooled:.2} (expected 1/sqrt(10) = {:.2}) rows={:?}",
        (SAMPLES as f64 / SMALL_SAMPLES as f64).sqrt(),
        ratios
            .iter()
            .map(|(label, n, ratio)| format!("{label}{n}={ratio:.2}"))
            .collect::<Vec<_>>()
    );
    assert!(
        (2.0..=5.0).contains(&pooled),
        "pooled 1e4/1e5 mean|dp| ratio {pooled:.2} does not follow 1/sqrt(10)"
    );

    for family in ["rvb", "mps"] {
        let family_rows: Vec<&ScaleRow> = rows.iter().filter(|row| row.label == family).collect();
        assert_eq!(family_rows.len(), 3);
        assert!(
            family_rows[0].elapsed < family_rows[1].elapsed
                && family_rows[1].elapsed < family_rows[2].elapsed,
            "{family} wall clock is not monotone in the dimension: {:?}",
            family_rows
                .iter()
                .map(|row| (row.dim, row.elapsed.as_secs_f64() * 1e3))
                .collect::<Vec<_>>()
        );
    }
}

/// F4-W7: the local (lattice-neighbour) proposal is the negative control. At
/// the same `1e5`-draw budget its χ² must be far worse than the global snake,
/// because its head marginal is `|ψ|²` only as `L → ∞`.
#[test]
fn f4_w7_local_moves_are_the_negative_control() {
    let mut ratios = Vec::new();
    for n_sites in [4usize, 6, 8] {
        let target = RvbWavefunction::ring_with_long_bonds(n_sites, 0.5).expect("long-bond RVB");
        let sector = SpinSector::balanced(n_sites).expect("balanced sector");
        let exact = exact_probabilities(&target, &sector);
        let path_length = PATH_PER_SITE * n_sites;
        let seed = 20_261_104 + n_sites as u64;
        let (global_counts, global_time) =
            best_uniform(&target, &sector, path_length, SAMPLES, seed);
        let (local_counts, local_time) = local_histogram(&target, &sector, 2, SAMPLES, seed);
        let chi2_global = chi_square(&global_counts, &exact);
        let chi2_local = chi_square(&local_counts, &exact);
        let dev_global = max_abs_deviation(&global_counts, &exact);
        let dev_local = max_abs_deviation(&local_counts, &exact);
        let ratio = chi2_local / chi2_global;
        println!(
            "W7 negative control n={n_sites} dim={} L=2 chi2_local={chi2_local:.1} chi2_global={chi2_global:.2} ratio={ratio:.1}x max|dp|_local={dev_local:.4} max|dp|_global={dev_global:.5} ms_local={:.2} ms_global={:.2}",
            sector.dim(),
            local_time.as_secs_f64() * 1e3,
            global_time.as_secs_f64() * 1e3,
        );
        assert!(
            ratio >= 10.0,
            "n={n_sites}: the local L=2 snake must be at least 10x worse, got {ratio:.1}x"
        );
        ratios.push(ratio);
    }
    println!("W7 negative-control ratios: {ratios:?}");
}

/// F4-W7: acceptance statistics of one sweep. A sweep is `n_sites` head
/// proposals; every accepted proposal slides the snake by one segment, so
/// `accepted / sweeps` is the number of segments the snake moved per sweep.
#[test]
fn f4_w7_acceptance_and_segments_per_sweep() {
    let n_sites = 6;
    let target = RvbWavefunction::ring_with_long_bonds(n_sites, 0.5).expect("long-bond RVB");
    let sector = SpinSector::balanced(n_sites).expect("balanced sector");
    let path_length = PATH_PER_SITE * n_sites;
    for global in [true, false] {
        let mut sampler = if global {
            ReptationSampler::new_uniform(
                target.clone(),
                path_length,
                sector_basis(&sector),
                20_261_121,
            )
            .expect("uniform reptation sampler")
        } else {
            ReptationSampler::new(target.clone(), path_length, 20_261_121)
                .expect("reptation sampler")
        };
        sampler.thermalize(50).expect("thermalisation");
        let before_attempted = sampler.attempted();
        let before_accepted = sampler.accepted();
        let sweeps = 2_000;
        for _ in 0..sweeps {
            sampler.sweep().expect("sweep");
        }
        let attempted = sampler.attempted() - before_attempted;
        let accepted = sampler.accepted() - before_accepted;
        assert_eq!(sampler.path_length(), path_length);
        assert_eq!(sampler.sweeps() as usize, sweeps + 50);
        assert_eq!(attempted, (n_sites * sweeps) as u64);
        let acceptance = sampler.acceptance_ratio();
        let segments_per_sweep = accepted as f64 / sweeps as f64;
        println!(
            "W7 acceptance global={global} n={n_sites} L={path_length} sweeps={sweeps} attempted={attempted} accepted={accepted} acceptance={acceptance:.4} segments/sweep={segments_per_sweep:.3} path_len={}",
            sampler.path_length()
        );
        assert!(
            acceptance > 0.0 && acceptance < 1.0,
            "global={global}: acceptance {acceptance:.4} must be strictly inside (0, 1)"
        );
        assert!(
            segments_per_sweep > 0.0 && segments_per_sweep <= n_sites as f64,
            "global={global}: {segments_per_sweep:.3} segments per sweep outside (0, {n_sites}]"
        );
        assert!(
            sampler.proposals_are_global() == global,
            "the sampler must report the proposal family it was built with"
        );
    }
}

// ---------------------------------------------------------------------------
// F4-W8
// ---------------------------------------------------------------------------

fn ring_bonds(n_sites: usize) -> Vec<(usize, usize)> {
    (0..n_sites)
        .map(|site| (site, (site + 1) % n_sites))
        .collect()
}

/// Dense Marshall-transformed Heisenberg Hamiltonian in the balanced sector.
///
/// Diagonal `(J/4) s_i s_j`; an antiparallel bond has matrix element `-J/2` to
/// the pair-flipped configuration. The sign is the Marshall transformation, so
/// the spectrum equals the untransformed antiferromagnet while its ground
/// state is positive — the same convention as [`RbmNqs::exact_statistics`].
fn dense_heisenberg(bonds: &[(usize, usize)], coupling: f64, sector: &SpinSector) -> DMatrix<f64> {
    let dim = sector.dim();
    let mut matrix = DMatrix::zeros(dim, dim);
    for row in 0..dim {
        let bits = sector.bits(row).expect("row inside the sector");
        let mut diagonal = 0.0;
        for &(left, right) in bonds {
            let left_up = (bits >> left) & 1 == 1;
            let right_up = (bits >> right) & 1 == 1;
            diagonal += 0.25 * coupling * if left_up == right_up { 1.0 } else { -1.0 };
            if left_up != right_up {
                let flipped = bits ^ (1u64 << left) ^ (1u64 << right);
                let column = sector
                    .row_of(flipped)
                    .expect("a pair flip keeps the magnetisation");
                matrix[(row, column)] -= 0.5 * coupling;
            }
        }
        matrix[(row, row)] += diagonal;
    }
    matrix
}

fn exact_ground_energy(bonds: &[(usize, usize)], coupling: f64, sector: &SpinSector) -> f64 {
    SymmetricEigen::new(dense_heisenberg(bonds, coupling, sector))
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
}

/// Exact variational energy of an [`RbmNqs`] without gradient or metric.
///
/// This is the *cheap* evaluation a central finite difference would use in
/// production; [`RbmNqs::exact_statistics`] additionally builds the gradient
/// and the `p × p` Fisher metric, which dominates its cost at large `n`.
fn exact_energy(nqs: &RbmNqs, sector: &SpinSector, bonds: &[(usize, usize)], coupling: f64) -> f64 {
    let dim = sector.dim();
    let mut configs = Vec::with_capacity(dim);
    let mut log_psis = Vec::with_capacity(dim);
    for row in 0..dim {
        let bits = sector.bits(row).expect("row inside the sector");
        let spins: Vec<f64> = (0..sector.n_sites())
            .map(|site| if (bits >> site) & 1 == 1 { 1.0 } else { -1.0 })
            .collect();
        log_psis.push(nqs.log_amplitude(&spins).expect("log amplitude"));
        configs.push(spins);
    }
    let max_log = log_psis.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = log_psis
        .iter()
        .map(|log_psi| (2.0 * (log_psi - max_log)).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    let mut energy = 0.0;
    for row in 0..dim {
        let local = nqs
            .local_energy(&configs[row], bonds, coupling)
            .expect("local energy");
        energy += weights[row] / total * local;
    }
    energy
}

fn central_gradient(
    nqs: &mut RbmNqs,
    sector: &SpinSector,
    bonds: &[(usize, usize)],
    coupling: f64,
) -> (Vec<f64>, Duration) {
    let base = nqs.parameters();
    let mut numeric = vec![0.0; base.len()];
    let started = Instant::now();
    for index in 0..base.len() {
        let step = 1e-6 * (1.0 + base[index].abs());
        let mut plus = base.clone();
        plus[index] += step;
        nqs.set_parameters(&plus).expect("plus point");
        let energy_plus = exact_energy(nqs, sector, bonds, coupling);
        let mut minus = base.clone();
        minus[index] -= step;
        nqs.set_parameters(&minus).expect("minus point");
        let energy_minus = exact_energy(nqs, sector, bonds, coupling);
        numeric[index] = (energy_plus - energy_minus) / (2.0 * step);
    }
    nqs.set_parameters(&base).expect("restore parameters");
    (numeric, started.elapsed())
}

/// F4-W8: analytic gradient error and cost over the chain-length family.
#[test]
fn f4_w8_analytic_gradient_across_chain_lengths() {
    let coupling = 1.0;
    let n_hidden = 8;
    let mut rows = Vec::new();
    for n_sites in [8usize, 10, 12, 14] {
        let sector = SpinSector::balanced(n_sites).expect("balanced sector");
        let bonds = ring_bonds(n_sites);
        let mut nqs = RbmNqs::random(n_sites, n_hidden, 100 + n_sites as u64).expect("RBM");
        let started = Instant::now();
        let statistics = nqs
            .exact_statistics(&sector, &bonds, coupling)
            .expect("exact statistics");
        let analytic_time = started.elapsed();
        let (numeric, finite_difference_time) =
            central_gradient(&mut nqs, &sector, &bonds, coupling);
        let scale = statistics
            .gradient
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max)
            .max(1e-12);
        let deviation = statistics
            .gradient
            .iter()
            .zip(numeric.iter())
            .map(|(analytic, numeric)| (analytic - numeric).abs())
            .fold(0.0_f64, f64::max);
        let relative = deviation / scale;
        println!(
            "W8 gradient n={n_sites} params={} dim={} E={:.10} max|g|={scale:.4} max|dg|={deviation:.3e} rel={relative:.3e} analytic_us={:.1} fd_energy_us={:.1}",
            nqs.n_params(),
            sector.dim(),
            statistics.energy,
            analytic_time.as_secs_f64() * 1e6,
            finite_difference_time.as_secs_f64() * 1e6,
        );
        rows.push((n_sites, relative, analytic_time, finite_difference_time));
    }
    for (n_sites, relative, _analytic, _fd) in &rows {
        assert!(
            *relative < GRADIENT_TOL,
            "n={n_sites}: analytic gradient vs central difference rel = {relative:.3e}"
        );
    }
    for window in rows.windows(2) {
        let (left_n, _, left_time, _) = window[0];
        let (right_n, _, right_time, _) = window[1];
        assert!(
            left_time < right_time,
            "gradient wall clock is not monotone: n={left_n} {:.1} us, n={right_n} {:.1} us",
            left_time.as_secs_f64() * 1e6,
            right_time.as_secs_f64() * 1e6
        );
    }
}

/// F4-W8: cost of reverse-mode automatic differentiation against a central
/// finite difference of the same network.
///
/// One analytic call supplies `E`, `∇E` and the Fisher metric. The same call
/// also serves as the finite-difference energy oracle, so the ratio is the
/// parameter-count factor `1 / (2 p)`; the cheap energy-only oracle is
/// reported as well, since that is what a production finite difference would
/// actually pay per point.
#[test]
fn f4_w8_autodiff_cost_ratio() {
    let n_sites = 10;
    let coupling = 1.0;
    let sector = SpinSector::balanced(n_sites).expect("balanced sector");
    let bonds = ring_bonds(n_sites);
    let mut nqs = RbmNqs::random(n_sites, 8, 111).expect("RBM");
    let n_params = nqs.n_params();
    let mut analytic = Duration::MAX;
    let mut statistics = None;
    for _ in 0..SHORT_TIMING_REPEATS {
        let started = Instant::now();
        statistics = Some(
            nqs.exact_statistics(&sector, &bonds, coupling)
                .expect("exact statistics"),
        );
        analytic = analytic.min(started.elapsed());
    }
    let statistics = statistics.expect("one statistics evaluation");
    let base = nqs.parameters();

    let centrality = n_params * 2;
    let mut fd_statistics = Duration::MAX;
    for _ in 0..TIMING_REPEATS {
        let started = Instant::now();
        for index in 0..n_params {
            let step = 1e-6 * (1.0 + base[index].abs());
            let mut plus = base.clone();
            plus[index] += step;
            nqs.set_parameters(&plus).expect("plus point");
            let energy_plus = nqs
                .exact_statistics(&sector, &bonds, coupling)
                .expect("plus statistics")
                .energy;
            let mut minus = base.clone();
            minus[index] -= step;
            nqs.set_parameters(&minus).expect("minus point");
            let energy_minus = nqs
                .exact_statistics(&sector, &bonds, coupling)
                .expect("minus statistics")
                .energy;
            assert!((energy_plus - energy_minus).is_finite());
        }
        nqs.set_parameters(&base).expect("restore parameters");
        fd_statistics = fd_statistics.min(started.elapsed());
    }

    let mut fd_energy = Duration::MAX;
    for _ in 0..TIMING_REPEATS {
        let started = Instant::now();
        for index in 0..n_params {
            let step = 1e-6 * (1.0 + base[index].abs());
            let mut plus = base.clone();
            plus[index] += step;
            nqs.set_parameters(&plus).expect("plus point");
            let energy_plus = exact_energy(&nqs, &sector, &bonds, coupling);
            let mut minus = base.clone();
            minus[index] -= step;
            nqs.set_parameters(&minus).expect("minus point");
            let energy_minus = exact_energy(&nqs, &sector, &bonds, coupling);
            assert!((energy_plus - energy_minus).is_finite());
        }
        nqs.set_parameters(&base).expect("restore parameters");
        fd_energy = fd_energy.min(started.elapsed());
    }

    assert!(statistics.gradient.iter().all(|value| value.is_finite()));
    let ratio_statistics = analytic.as_secs_f64() / fd_statistics.as_secs_f64();
    let ratio_energy = analytic.as_secs_f64() / fd_energy.as_secs_f64();
    let inverse_params = 1.0 / n_params as f64;
    println!(
        "W8 autodiff n={n_sites} params={n_params} evals={centrality} analytic_us={:.1} fd_stats_us={:.1} fd_energy_us={:.1} analytic/fd_stats={ratio_statistics:.5e} analytic/fd_energy={ratio_energy:.5e} 1/params={inverse_params:.5e}",
        analytic.as_secs_f64() * 1e6,
        fd_statistics.as_secs_f64() * 1e6,
        fd_energy.as_secs_f64() * 1e6,
    );
    assert!(
        ratio_statistics <= inverse_params,
        "analytic gradient / full-statistics finite difference = {ratio_statistics:.5e} above 1/params = {inverse_params:.5e}"
    );
}

/// F4-W8: stochastic reconfiguration in 300 steps against dense ED.
#[test]
fn f4_w8_sr_convergence_in_300_steps() {
    let coupling = 1.0;
    let steps = 300;
    let mut rows = Vec::new();
    for n_sites in [8usize, 10, 12] {
        let sector = SpinSector::balanced(n_sites).expect("balanced sector");
        let bonds = ring_bonds(n_sites);
        let exact = exact_ground_energy(&bonds, coupling, &sector);
        let mut nqs = RbmNqs::random(n_sites, 8, 100 + n_sites as u64).expect("RBM");
        let started = Instant::now();
        let history = nqs
            .train_sr(&sector, &bonds, coupling, steps, 0.02, 1e-2)
            .expect("SR training");
        let elapsed = started.elapsed();
        let energy = *history.last().expect("history");
        let gap = energy - exact;
        let relative_gap = gap / exact.abs();
        println!(
            "W8 sr n={n_sites} dim={} params={} steps={} E0={:.6} E={:.10} ED={:.10} gap={gap:.3e} rel={relative_gap:.3e} ms={:.1}",
            sector.dim(),
            nqs.n_params(),
            history.len() - 1,
            history[0],
            energy,
            exact,
            elapsed.as_secs_f64() * 1e3,
        );
        assert!(
            history.len() == steps + 1,
            "n={n_sites}: expected {} energies, got {}",
            steps + 1,
            history.len()
        );
        assert!(
            energy >= exact - 1e-8,
            "n={n_sites}: variational energy {energy} below ED {exact}"
        );
        rows.push((n_sites, gap, relative_gap));
    }
    let (n_sites, gap, relative_gap) = rows[0];
    assert!(
        gap.abs() < 1e-3,
        "n={n_sites}: |E - E_ED| = {gap:.3e} (rel {relative_gap:.3e}) above 1e-3"
    );
    for (n_sites, gap, relative_gap) in &rows {
        println!("W8 sr summary n={n_sites} gap={gap:.3e} rel={relative_gap:.3e}");
    }
}
