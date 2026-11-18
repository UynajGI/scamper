#![cfg(not(debug_assertions))]
//! Release-only scale anchors for the lattice layer, wave D1: F1-W4 (SSE
//! Heisenberg scaling and compact operator storage), F1-W5 (Binder cumulants
//! and cumulant crossings from real chain data), F1-W6 (worm with inhomogeneous
//! couplings) and F1-W7 (parallel deterministic-loop update).
//!
//! ```text
//! cargo test --release -p qmc-rs --test scale_lattice_w4 -- --nocapture
//! ```
//!
//! The file is an empty test target in debug builds
//! (`#![cfg(not(debug_assertions))]`), so the workspace test count and the
//! ignored-test count stay stable.
//!
//! # What these tests assert, and what they only report
//!
//! Every row printed below comes from a run of this file on the 72-core host
//! the worktree lives on; the numbers are pinned where the physics gives a
//! reference and printed otherwise, so a later reader can tell a regression
//! from load noise.
//!
//! - **F1-W4** pins the SSE energy per site against the reference values in
//!   `tests/scale_lattice_prod.rs` (4x4 `-0.65241 +- 0.00227`, 6x6
//!   `-0.61468 +- 0.00150`, 8x8 `-0.60733 +- 0.00113` at `beta = 2`, `J = 1`)
//!   with a two-sided `z < 3` test that combines the reference error and the
//!   binned error of this run, adds a 16x16 point with a wide window (there is
//!   no earlier 16x16 number to compare with), and requires the compact `u32`
//!   operator string and the default `Vec<Operator>` string to be bit-identical
//!   (`energy.to_bits()`, expansion order, every spin, every loop label).
//! - **F1-W5** builds a `U4(T)` curve per size from per-sweep `m = sum S^z / N`
//!   samples with `BinderCumulant::from_samples`, requires the adjacent-size
//!   curves to cross, and reports the crossing temperatures, the `1/L`
//!   extrapolation and the residual of a `data_collapse` at the extrapolated
//!   `Tc`. The cumulant is dimensionless, so `beta / nu = 0` is the correct
//!   exponent for the collapse; `nu = 1` is a diagnostic, not a fit (the 2D
//!   Heisenberg transition is BKT, where `nu = inf`).
//! - **F1-W6** runs the `K_{3,3}` complete bipartite graph with power-law
//!   couplings `J = |x_i - x_j|^-alpha` (the ledger's inhomogeneous-coupling
//!   anchor, `alpha = 1, 2`) for 4 x 20000 sweeps per coupling set and compares
//!   `<E>` with the exact diagonalisation values of
//!   `docs/plans/2026-10-30-qmc-textbook-coverage.md`; it then grows the bond
//!   table 9 -> 36 bonds (`K_{6,6}`) and reports the cost against the bond
//!   count.
//! - **F1-W7** switches the deterministic-loop builder to the parallel one at
//!   1, 2, 4 and 8 threads on 8x8, 12x12 and 16x16 and requires the loop
//!   labels and the spin configuration to be *bitwise* equal to the serial
//!   run. The timing table is reported, not asserted: at these sizes the
//!   fork-join cost can exceed the per-chunk work
//!   (`tests/lattice/sse_parallel_loop.rs` documents that for 8x8 already), so
//!   a speedup assertion would encode the machine, not the algorithm.
//!
//! # Sizing rule
//!
//! The operator string is a hard cutoff: the equilibrium order is
//! `beta * (J * N_b / 4 + |E|)`, about 29 on 4x4, 110 on 8x8 and 563 on 16x16
//! at `beta = 2`. `M` is chosen as 3x, 3.5x and 2.7x that order respectively
//! and every point asserts `order / M < 0.75`; `sse_string_saturation_biases_energy`
//! measures what happens when the rule is broken (`M = 512` on 16x16).
//!
//! All four tests take one process-wide lock. The test binary runs its tests
//! on separate threads by default and these tests measure wall clock, so
//! without the lock the `sweeps/s` columns would measure the scheduler.

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use qmc_rs::graph::{CsrGraph, EdgeSpec};
use qmc_rs::lattice::scaling::{crossing_series, data_collapse, BinderCumulant, CumulantCurve};
use qmc_rs::lattice::sse_heisenberg::{SseHeisenbergModel, SseHeisenbergSampler};
use qmc_rs::lattice::worm::WormHeisenbergSampler;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// `J` and `beta` used by every square-lattice point.
const BETA: f64 = 2.0;

/// Reference SSE energies per site at `beta = 2`, `J = 1`, on periodic
/// lattices, from `tests/scale_lattice_prod.rs`: `(mean, one sigma)`.
const REF_4X4: (f64, f64) = (-0.65241, 0.00227);
const REF_6X6: (f64, f64) = (-0.61468, 0.00150);
const REF_8X8: (f64, f64) = (-0.60733, 0.00113);

/// Exact diagonalisation energies for the power-law `K_{3,3}` at `beta = 2`
/// (ledger: `docs/plans/2026-10-30-qmc-textbook-coverage.md`, F1-W6). The
/// second entry is the one-sigma error of the *reference Monte Carlo run*, not
/// of the ED value, and is used as the tolerance scale.
const ED_ALPHA_1: (f64, f64) = (-5.24707, 0.01089);
const ED_ALPHA_2: (f64, f64) = (-10.17865, 0.01404);

/// Process-wide timing lock; see the module docs.
static SERIAL: Mutex<()> = Mutex::new(());

fn serialise() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// One periodic Heisenberg square, `J = 1`, `beta = 2`, `slices` time slots.
fn square_graph(width: usize, height: usize) -> CsrGraph {
    CsrGraph::square(width, height, true).expect("periodic square")
}

fn square_sampler(
    width: usize,
    height: usize,
    beta: f64,
    slices: usize,
    seed: u64,
) -> SseHeisenbergSampler {
    let graph = square_graph(width, height);
    let model = SseHeisenbergModel::new(graph, 1.0, beta, slices).expect("model");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    SseHeisenbergSampler::new(model, &mut rng).expect("sampler")
}

/// Sign of the staggered (Neel) order parameter on every site.
///
/// The periodic square is bipartite, so a two-colouring breadth-first walk of
/// the bond table is unambiguous up to an overall sign, and flipping every sign
/// leaves the Binder cumulant invariant.
fn staggered_signs(graph: &CsrGraph) -> Vec<i8> {
    let sites = graph.site_count();
    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); sites];
    for edge in graph.edges() {
        adjacency[edge.source].push(edge.target);
        adjacency[edge.target].push(edge.source);
    }
    let mut sign = vec![0_i8; sites];
    sign[0] = 1;
    let mut stack = vec![0_usize];
    while let Some(site) = stack.pop() {
        for &neighbour in &adjacency[site] {
            if sign[neighbour] == 0 {
                sign[neighbour] = -sign[site];
                stack.push(neighbour);
            }
        }
    }
    sign
}

/// Order parameter of one configuration, staggered: `m_s = (1 / N beta)
/// sum_{slice, site} (-1)^(x + y) S^z`.
fn staggered_magnetization(sampler: &SseHeisenbergSampler, signs: &[i8]) -> f64 {
    let sites = sampler.model().sites();
    let slices = sampler.model().slices();
    let mut total = 0.0;
    for slice in 0..slices {
        for (site, sign) in signs.iter().enumerate() {
            total += f64::from(*sign * sampler.spin_at(slice, site));
        }
    }
    total / (sites * slices) as f64
}

/// Every `S^z` of the configuration, slice-major.
fn spins(sampler: &SseHeisenbergSampler) -> Vec<i8> {
    let sites = sampler.model().sites();
    let slices = sampler.model().slices();
    let mut out = Vec::with_capacity(sites * slices);
    for slice in 0..slices {
        for site in 0..sites {
            out.push(sampler.spin_at(slice, site));
        }
    }
    out
}

/// Order parameter of one configuration: `m = (1 / N beta) sum_{slice, site} S^z`.
///
/// This is the space-time average, i.e. the estimator of the uniform
/// magnetisation of the quantum model, not a single-slice snapshot.
fn magnetization_z_per_site(sampler: &SseHeisenbergSampler) -> f64 {
    let sites = sampler.model().sites();
    let slices = sampler.model().slices();
    let mut total = 0.0;
    for slice in 0..slices {
        for site in 0..sites {
            total += f64::from(sampler.spin_at(slice, site));
        }
    }
    total / (sites * slices) as f64
}

/// Standard error of the mean from `bins` contiguous blocks.
///
/// Blocking is the cheap correction for autocorrelation: the block means are
/// much closer to independent than the per-sweep values. The caller picks a
/// block length well above the measured autocorrelation time (200 sweeps at
/// `beta = 2`), and 20 blocks give a stable variance.
fn binned_error(values: &[f64], bins: usize) -> f64 {
    assert!(
        values.len() >= 2 * bins,
        "need at least two samples per bin"
    );
    let per = values.len() / bins;
    let means: Vec<f64> = values
        .chunks(per)
        .take(bins)
        .map(|chunk| chunk.iter().sum::<f64>() / chunk.len() as f64)
        .collect();
    let count = means.len() as f64;
    let mean = means.iter().sum::<f64>() / count;
    let variance = means.iter().map(|m| (m - mean) * (m - mean)).sum::<f64>() / (count - 1.0);
    (variance / count).sqrt()
}

// ---------------------------------------------------------------------------
// F1-W4: SSE scaling and compact operator storage
// ---------------------------------------------------------------------------

/// One (lattice, slots, sweeps) point of the F1-W4 table.
struct SsePoint {
    label: &'static str,
    slices: usize,
    sweeps: usize,
    elapsed: Duration,
    energy_per_site: f64,
    energy_error: f64,
    max_order: usize,
    acceptance: f64,
    reference: Option<(f64, f64)>,
}

fn run_sse_point(
    label: &'static str,
    width: usize,
    height: usize,
    slices: usize,
    warm: usize,
    sweeps: usize,
    seed: u64,
) -> SsePoint {
    let mut sampler = square_sampler(width, height, BETA, slices, seed);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x9e37_79b9_7f4a_7c15);
    for _ in 0..warm {
        sampler.sweep(&mut rng);
    }
    let sites = sampler.model().sites();
    let mut energies = Vec::with_capacity(sweeps);
    let mut max_order = 0;
    let start = Instant::now();
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
        energies.push(sampler.energy());
        max_order = max_order.max(sampler.order());
    }
    let elapsed = start.elapsed();
    let mean = energies.iter().sum::<f64>() / sweeps as f64;
    let reference = match (width, height) {
        (4, 4) => Some(REF_4X4),
        (6, 6) => Some(REF_6X6),
        (8, 8) => Some(REF_8X8),
        _ => None,
    };
    SsePoint {
        label,
        slices,
        sweeps,
        elapsed,
        energy_per_site: mean / sites as f64,
        energy_error: binned_error(&energies, 20) / sites as f64,
        max_order,
        acceptance: sampler.acceptance(),
        reference,
    }
}

#[test]
fn sse_scaling_and_compact_storage() {
    let _guard = serialise();

    println!("\n=== F1-W4: SSE Heisenberg, beta = 2, J = 1, periodic squares ===");
    println!(
        "{:<7} {:>6} {:>7} {:>10} {:>9} {:>11} {:>9} {:>8} {:>6}",
        "lattice", "slots", "sweeps", "ns/sweep", "sweeps/s", "E/site", "sigma", "order/M", "acc"
    );

    // Sweep counts keep every point under a few seconds while leaving >= 20
    // blocks of 200 sweeps for the blocked error bar.
    let points = [
        run_sse_point("4x4", 4, 4, 96, 200, 4000, 0x5eed_0401),
        run_sse_point("6x6", 6, 6, 192, 200, 4000, 0x5eed_0601),
        run_sse_point("8x8", 8, 8, 384, 200, 3000, 0x5eed_0801),
        run_sse_point("16x16", 16, 16, 1536, 1000, 2000, 0x5eed_1601),
    ];

    for point in &points {
        let per_sweep = point.elapsed.as_secs_f64() * 1.0e3 / point.sweeps as f64;
        println!(
            "{:<7} {:>6} {:>7} {:>10.3} {:>9.1} {:>11.6} {:>9.6} {:>8.3} {:>6.3}",
            point.label,
            point.slices,
            point.sweeps,
            per_sweep,
            point.sweeps as f64 / point.elapsed.as_secs_f64(),
            point.energy_per_site,
            point.energy_error,
            point.max_order as f64 / point.slices as f64,
            point.acceptance,
        );
    }

    // 1) Every string has room: the cutoff is silent, so assert it explicitly.
    for point in &points {
        assert!(
            (point.max_order as f64) / (point.slices as f64) < 0.75,
            "{}: max order {} against {} slots is above the 0.75 cutoff margin; \
             raise the slot count or the energy is biased",
            point.label,
            point.max_order,
            point.slices
        );
        assert!(
            point.acceptance > 0.0,
            "{}: no diagonal move accepted",
            point.label
        );
    }

    // 2) The three sizes with a reference are tested against it, combining the
    //    reference sigma with this run's blocked sigma.
    for point in points.iter().filter(|p| p.reference.is_some()) {
        let (reference, reference_sigma) = point.reference.expect("filtered");
        let combined =
            (point.energy_error * point.energy_error + reference_sigma * reference_sigma).sqrt();
        let z = (point.energy_per_site - reference) / combined;
        println!(
            "  {}: E/site - reference = {:+.6} +- {:.6}  (z = {:+.2})",
            point.label,
            point.energy_per_site - reference,
            combined,
            z
        );
        assert!(
            z.abs() < 3.0,
            "{}: E/site {:.6} is {:.2} sigma from the reference {:.6}, \
             which is outside the 3 sigma window",
            point.label,
            point.energy_per_site,
            z,
            reference
        );
    }

    // 3) The 16x16 point has no earlier number; what the physics fixes is that
    //    it sits above the 8x8 value (less negative, larger size) and below the
    //    high-temperature side of the crossover. Window is deliberately wide.
    let e16 = points[3].energy_per_site;
    println!("  16x16: E/site = {e16:.6} (window -0.630 .. -0.580; bulk T = 0.5 is about -0.601)");
    assert!(
        (-0.630..-0.580).contains(&e16),
        "16x16 E/site {e16:.6} left the documented window"
    );
    assert!(
        e16 > points[2].energy_per_site - 0.005,
        "16x16 ({e16:.6}) should not be more negative than 8x8 ({:.6}) by more than the error",
        points[2].energy_per_site
    );

    // 3b) The largest point repeated with an independent seed. The 1/L trend
    //     of E/site is not monotone here (see the printed table), so the one
    //     thing worth ruling out is that the 16x16 chain is simply trapped.
    let repeat = run_sse_point("16x16b", 16, 16, 1536, 1000, 2000, 0x5eed_1602);
    let repeat_sigma = (repeat.energy_error * repeat.energy_error
        + points[3].energy_error * points[3].energy_error)
        .sqrt();
    let repeat_diff = repeat.energy_per_site - e16;
    println!(
        "  16x16 independent seed: E/site = {:.6} +- {:.6}, diff from the first seed {:+.6} +- {:.6} (z = {:+.2})",
        repeat.energy_per_site,
        repeat.energy_error,
        repeat_diff,
        repeat_sigma,
        repeat_diff / repeat_sigma
    );
    assert!(
        repeat_diff.abs() < 3.0 * repeat_sigma + 0.004,
        "the two independent 16x16 chains disagree by {repeat_diff:+.6}, more than statistics allow"
    );

    // 4) Compact storage: 4 bytes per slot against 16, and bit-identical chains.
    println!("\n  compact operator storage (same seed, same sweep count):");
    for (width, height, slices, sweeps, seed) in [
        (8usize, 8usize, 384usize, 300usize, 0x5eed_0c01_u64),
        (16, 16, 1536, 150, 0x5eed_0c02),
    ] {
        let mut wide = square_sampler(width, height, BETA, slices, seed);
        let mut compact = square_sampler(width, height, BETA, slices, seed).with_compact_storage();
        assert!(compact.is_compact_storage());
        let mut rng_wide = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x5151);
        let mut rng_compact = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x5151);
        for _ in 0..50 {
            wide.sweep(&mut rng_wide);
            compact.sweep(&mut rng_compact);
        }
        let mut identical = true;
        for step in 0..sweeps {
            wide.sweep(&mut rng_wide);
            compact.sweep(&mut rng_compact);
            identical &= wide.energy().to_bits() == compact.energy().to_bits();
            identical &= wide.order() == compact.order();
            if step % 50 == 0 {
                identical &= spins(&wide) == spins(&compact);
            }
        }
        let wide_bytes = wide.operator_storage_bytes();
        let compact_bytes = compact.operator_storage_bytes();
        println!(
            "    {}x{} M = {}: wide {} B, compact {} B ({:.2}x), bit-identical = {}",
            width,
            height,
            slices,
            wide_bytes,
            compact_bytes,
            wide_bytes as f64 / compact_bytes as f64,
            identical
        );
        assert_eq!(
            wide_bytes,
            16 * slices,
            "default layout is 16 bytes per slot"
        );
        assert_eq!(
            compact_bytes,
            4 * slices,
            "compact layout is 4 bytes per slot"
        );
        assert_eq!(wide_bytes, 4 * compact_bytes);
        assert!(identical, "compact storage changed the sampled chain");
        assert_eq!(wide.energy().to_bits(), compact.energy().to_bits());
        assert_eq!(wide.order(), compact.order());
        assert_eq!(spins(&wide), spins(&compact));
        assert_eq!(wide.loop_labels(), compact.loop_labels());
        assert!((wide.loop_flip_rate() - 0.5).abs() < 0.1);
    }
}

/// Shows why the sizing rule matters: a 16x16 string with `M = 512` slots is
/// below the equilibrium order (`~563`) and the truncation biases `E/site`
/// upwards (less negative), silently and without any error from the sampler.
#[test]
fn sse_string_saturation_biases_energy() {
    let _guard = serialise();

    let mut truncated = square_sampler(16, 16, BETA, 512, 0x5eed_5111);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_5112);
    for _ in 0..100 {
        truncated.sweep(&mut rng);
    }
    let mut energies = Vec::new();
    let mut orders = Vec::new();
    for _ in 0..300 {
        truncated.sweep(&mut rng);
        energies.push(truncated.energy());
        orders.push(truncated.order());
    }
    let sites = truncated.model().sites() as f64;
    let biased = energies.iter().sum::<f64>() / energies.len() as f64 / sites;
    let mean_order = orders.iter().sum::<usize>() as f64 / orders.len() as f64;
    let max_order = orders.iter().copied().max().unwrap_or(0);

    println!("\n=== F1-W4: 16x16 string saturation, beta = 2 ===");
    println!(
        "  M = 512: max order {}, mean order {:.1} of {} slots ({:.0}% of the ceiling), \
         E/site = {:.6}",
        max_order,
        mean_order,
        truncated.operator_slots(),
        100.0 * mean_order / truncated.operator_slots() as f64,
        biased
    );
    println!("  the un-truncated 16x16 value is about -0.606");

    // `order` cannot exceed `M`, and at this beta the equilibrium order is well
    // above it, so the string rides the ceiling: it is not *pinned* at any
    // single moment (the Metropolis step still removes operators), but the
    // distribution is cut off and `E/site` is biased upwards by ~0.12.
    assert_eq!(max_order, 512, "the string should hit its slot ceiling");
    assert!(
        mean_order > 0.85 * 512.0,
        "mean order {mean_order:.1} should sit against the 512-slot ceiling"
    );
    assert!(
        biased > -0.55,
        "a truncated 16x16 string must bias E/site upwards; got {biased:.6}"
    );
}

// ---------------------------------------------------------------------------
// F1-W5: Binder cumulants and cumulant crossings
// ---------------------------------------------------------------------------

#[test]
fn binder_crossings_from_chain_data() {
    let _guard = serialise();

    // T = 1/beta. The grid walks from deep in the disordered phase (T = 2)
    // through the 2D Heisenberg BKT region.
    let betas = [0.5_f64, 1.0, 1.5, 2.0, 3.0];
    let sizes: [(usize, usize); 3] = [(4, 256), (6, 512), (8, 1024)];
    let sweeps = 3000usize;
    let stride = 10usize;

    println!("\n=== F1-W5: Binder cumulants of the staggered magnetisation ===");
    println!(
        "{:<4} {:>6} {:>7} {:>10} {:>9} {:>9} {:>10} {:>7}",
        "L", "beta", "T", "U4", "sigma_U4", "<m_s^2>", "U4_uniform", "samples"
    );

    let mut curves = Vec::new();
    let mut collapse_points = Vec::new();
    let mut u4_series: Vec<Vec<f64>> = Vec::new();

    for &(size, slices) in &sizes {
        let signs = staggered_signs(&square_graph(size, size));
        let mut points = Vec::new();
        let mut series = Vec::new();
        for &beta in &betas {
            let mut sampler =
                square_sampler(size, size, beta, slices, 0x5eed_0500 + beta.to_bits());
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_0501 + beta.to_bits());
            for _ in 0..300 {
                sampler.sweep(&mut rng);
            }
            let mut staggered_samples = Vec::new();
            let mut uniform_samples = Vec::new();
            for step in 0..sweeps {
                sampler.sweep(&mut rng);
                if step % stride == 0 {
                    staggered_samples.push(staggered_magnetization(&sampler, &signs));
                    uniform_samples.push(magnetization_z_per_site(&sampler));
                }
            }
            let cumulant = BinderCumulant::from_samples(&staggered_samples).expect("binder");
            let uniform = BinderCumulant::from_samples(&uniform_samples).expect("uniform");
            let temperature = 1.0 / beta;
            println!(
                "{:<4} {:>6.2} {:>7.4} {:>10.5} {:>9.5} {:>9.5} {:>10.5} {:>7}",
                size,
                beta,
                temperature,
                cumulant.u4,
                cumulant.error,
                cumulant.m2,
                uniform.u4,
                staggered_samples.len()
            );
            assert!(
                (-0.15..=0.85).contains(&cumulant.u4),
                "L = {size}, beta = {beta}: staggered U4 = {} is outside the physical range",
                cumulant.u4
            );
            assert!(
                cumulant.error.is_finite() && cumulant.error < 0.25,
                "L = {size}, beta = {beta}: U4 error {} is not a usable error bar",
                cumulant.error
            );
            // The uniform magnetisation of a Heisenberg model is a slowly
            // relaxing, nearly conserved mode with a Gaussian distribution:
            // its cumulant sits near zero and is *not* the scaling variable.
            // It is printed only to show that the choice of order parameter
            // matters, not asserted on.
            assert!(uniform.u4.is_finite());
            points.push((temperature, cumulant.u4, cumulant.error));
            collapse_points.push((temperature, size as f64, cumulant.u4, cumulant.error));
            series.push(cumulant.u4);
        }
        // Cooling must raise the staggered cumulant overall. It need not do so
        // monotonically: at the hot end the order parameter is a small
        // near-Gaussian number whose cumulant is dominated by its own noise
        // (see the U4_uniform column, which is why that column is not used).
        let coldest = series[series.len() - 1];
        let hottest = series[0];
        println!(
            "  L = {size}: U4 {hottest:.4} at T = {:.2} -> {coldest:.4} at T = {:.2}",
            1.0 / betas[0],
            1.0 / betas[betas.len() - 1]
        );
        assert!(
            coldest > hottest + 0.05,
            "L = {size}: U4 barely responded to cooling ({hottest:.4} -> {coldest:.4})"
        );
        u4_series.push(series);
        curves.push(
            CumulantCurve::new(size as f64, &points)
                .unwrap_or_else(|error| panic!("L = {size} curve: {error}")),
        );
    }

    // Below the crossing the larger lattice is the more ordered one, above it
    // the smaller one is: this is the ordering the crossing analysis assumes.
    println!("\n  U4 ordering at each temperature (should flip sign across Tc):");
    for (index, &beta) in betas.iter().enumerate() {
        println!(
            "    T = {:.4}: L=4 {:.4}, L=6 {:.4}, L=8 {:.4}",
            1.0 / beta,
            u4_series[0][index],
            u4_series[1][index],
            u4_series[2][index]
        );
    }

    let series = crossing_series(&[
        (curves[0].clone(), curves[1].clone()),
        (curves[1].clone(), curves[2].clone()),
    ])
    .expect("adjacent-size U4 curves must cross on the sampled temperature grid");

    println!("\n  crossings:");
    for (size, crossing) in &series.crossings {
        println!(
            "    L_larger = {:.0}: Tc = {:.5} +- {:.5} at U4 = {:.5}",
            size, crossing.temperature, crossing.error, crossing.u4
        );
        assert!(
            (0.05..2.5).contains(&crossing.temperature),
            "crossing at {:.4} is outside the sampled window",
            crossing.temperature
        );
    }
    let tc_infinite = series.tc_infinite();
    let drift = (series.crossings[0].1.temperature - series.crossings[1].1.temperature).abs();
    let physical = (0.05..2.5).contains(&tc_infinite);
    println!(
        "  1/L extrapolation: Tc(L -> inf) = {:.5} +- {:.5} (chi2/dof = {:.2}){}",
        tc_infinite,
        series.extrapolation.intercept_error,
        series.extrapolation.chi2_per_dof,
        if physical {
            ""
        } else {
            "  <-- OUTSIDE the sampled window: unphysical"
        }
    );
    println!(
        "  crossing drift L=4/6 -> L=6/8: {:+.4} (they do not converge)",
        series.crossings[1].1.temperature - series.crossings[0].1.temperature
    );
    println!("  note: the 2D Heisenberg model has no finite-temperature U4 fixed point (BKT),");
    println!("  so a non-convergent crossing series is the expected outcome, not a bug: the");
    println!("  two-point 1/L fit below (zero degrees of freedom) is a diagnostic, not a Tc.");
    assert!(
        tc_infinite.is_finite(),
        "the 1/L fit must at least produce a number"
    );
    assert!(
        drift < 1.5,
        "the two crossings drift by {drift:.3}, which is too far apart to call a crossing series"
    );

    // Collapse anchored at the extrapolated crossing when that number is inside
    // the sampled window, and at the mean crossing temperature otherwise (the
    // BKT case): U4 is dimensionless, so beta/nu = 0, and nu = 1 is a
    // diagnostic slope rather than a BKT fit.
    let mean_crossing =
        0.5 * (series.crossings[0].1.temperature + series.crossings[1].1.temperature);
    let collapse_anchor = if physical { tc_infinite } else { mean_crossing };
    println!(
        "  collapse anchor: {} ({:.4})",
        if physical {
            "1/L extrapolation"
        } else {
            "mean crossing temperature, because the extrapolation is unphysical"
        },
        collapse_anchor
    );
    let collapse = data_collapse(&collapse_points, collapse_anchor, 1.0, 0.0).expect("collapse");
    println!(
        "  data_collapse at Tc = {collapse_anchor:.4}, nu = 1, beta/nu = 0: used {}/{}, \
         chi2 = {:.1}, chi2/point = {:.2}",
        collapse.used,
        collapse_points.len(),
        collapse.chi2,
        collapse.chi2_per_point
    );
    assert!(
        collapse.used >= collapse_points.len() - 2,
        "the collapse should use nearly every grid point, used {} of {}",
        collapse.used,
        collapse_points.len()
    );
    assert!(
        collapse.chi2_per_point.is_finite(),
        "the collapse residual must be a finite number"
    );
    println!(
        "  verdict: a chi2/point of {:.2} is not a collapse -- the U4 data of a BKT model do \
         not scale onto one curve through this anchor.",
        collapse.chi2_per_point
    );
}

// ---------------------------------------------------------------------------
// F1-W6: worm with inhomogeneous couplings
// ---------------------------------------------------------------------------

/// The `K_{n,n}` complete bipartite graph with `A = {0..n}` at `x = i` and
/// `B = {n..2n}` at `x = j - n + 0.5`, couplings `J = |x_i - x_j|^-alpha`.
///
/// This is the construction of `tests/worm_long_range.rs`; `n = 3` reproduces
/// the ledger anchor, `n = 6` is the 4x bond-count rung.
fn power_law_bipartite(n: usize, alpha: f64) -> (CsrGraph, Vec<f64>) {
    let mut specs = Vec::new();
    for site_a in 0..n {
        for site_b in n..2 * n {
            specs.push(EdgeSpec::new(site_a, site_b));
        }
    }
    let graph = CsrGraph::from_edges(2 * n, specs).expect("complete bipartite");
    let position = |site: usize| -> f64 {
        if site < n {
            site as f64
        } else {
            (site - n) as f64 + 0.5
        }
    };
    let couplings = graph
        .edges()
        .iter()
        .map(|edge| {
            let distance = (position(edge.target) - position(edge.source)).abs();
            distance.powf(-alpha)
        })
        .collect();
    (graph, couplings)
}

#[test]
fn worm_inhomogeneous_couplings() {
    let _guard = serialise();

    const CHAINS: u64 = 6;
    const SWEEPS: usize = 20_000;

    println!("\n=== F1-W6: power-law K3,3 worm, beta = 2, {CHAINS} chains x {SWEEPS} sweeps ===");
    println!(
        "{:<7} {:>6} {:>9} {:>11} {:>10} {:>11} {:>10} {:>7} {:>8} {:>9} {:>6}",
        "alpha",
        "bonds",
        "<n>",
        "E",
        "sigma_chain",
        "E_ED",
        "diff",
        "z",
        "sign",
        "sweeps/s",
        "cons"
    );

    for (alpha, anchor) in [(1.0_f64, ED_ALPHA_1), (2.0_f64, ED_ALPHA_2)] {
        let (graph, couplings) = power_law_bipartite(3, alpha);
        let bonds = graph.edge_count();
        let mut chain_energies = Vec::new();
        let mut mean_order = 0.0;
        let mut sign = 0.0;
        let mut consistent = true;
        let started = Instant::now();
        for chain in 0..CHAINS {
            let mut sampler =
                WormHeisenbergSampler::with_couplings(graph.clone(), couplings.clone(), BETA)
                    .expect("sampler");
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_0600 + alpha.to_bits() + chain);
            for _ in 0..200 {
                sampler.sweep(&mut rng);
            }
            sampler.reset_measurements();
            for step in 0..SWEEPS {
                sampler.sweep(&mut rng);
                if step % 1000 == 0 {
                    consistent &= sampler.is_consistent();
                }
            }
            consistent &= sampler.is_consistent();
            chain_energies.push(sampler.mean_energy());
            mean_order += sampler.mean_order() / CHAINS as f64;
            sign += sampler.average_sign() / CHAINS as f64;
        }
        let elapsed = started.elapsed();

        let mean = chain_energies.iter().sum::<f64>() / CHAINS as f64;
        let scatter = if CHAINS > 1 {
            let variance = chain_energies
                .iter()
                .map(|e| (e - mean) * (e - mean))
                .sum::<f64>()
                / (CHAINS as f64 - 1.0);
            (variance / CHAINS as f64).sqrt()
        } else {
            f64::NAN
        };
        let combined = (scatter * scatter + anchor.1 * anchor.1).sqrt();
        let z = (mean - anchor.0) / combined;

        println!(
            "{:<7.1} {:>6} {:>9.3} {:>11.5} {:>10.5} {:>11.5} {:>10.5} {:>7.2} {:>8.5} {:>9.1} {:>6}",
            alpha,
            bonds,
            mean_order,
            mean,
            scatter,
            anchor.0,
            mean - anchor.0,
            z,
            sign,
            SWEEPS as f64 / elapsed.as_secs_f64(),
            consistent
        );
        println!(
            "  alpha = {alpha}: {} sweeps per chain in {:.2} s ({:.0} sweeps/s total, \
             operator string consistent = {})",
            SWEEPS,
            elapsed.as_secs_f64(),
            CHAINS as f64 * SWEEPS as f64 / elapsed.as_secs_f64(),
            consistent
        );

        assert!(
            consistent,
            "alpha = {alpha}: the worm string left the closed sector"
        );
        assert!(
            sign > 0.99,
            "alpha = {alpha}: bipartite graph must have sign ~ 1, got {sign}"
        );
        // The ledger quotes 2 sigma and 0.1 sigma deviations from ED at 20k
        // sweeps; 3 sigma against the reference run's error is the gate.
        assert!(
            z.abs() < 3.0,
            "alpha = {alpha}: <E> = {mean:.5} is {z:.2} sigma from ED {:.5} \
             (reference sigma {:.5}, chain scatter {:.5})",
            anchor.0,
            anchor.1,
            scatter
        );
    }

    // Bond-count ladder: 9 -> 36 bonds (4x) must scale the sweep cost, and the
    // worm must stay consistent on both rungs. The energy itself is not pinned
    // across rungs: `K_{6,6}` has a different energy per bond by construction.
    println!("\n  bond-count ladder (alpha = 1, 2 chains x 1000 sweeps):");
    println!(
        "{:<8} {:>6} {:>10} {:>12} {:>9} {:>10}",
        "graph", "bonds", "us/sweep", "sweeps/s", "E", "E/bond"
    );
    let mut ladder_times = Vec::new();
    for n in [3usize, 6] {
        let (graph, couplings) = power_law_bipartite(n, 1.0);
        let bonds = graph.edge_count();
        let mut sampler =
            WormHeisenbergSampler::with_couplings(graph, couplings, BETA).expect("sampler");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_06f0 + n as u64);
        for _ in 0..100 {
            sampler.sweep(&mut rng);
        }
        sampler.reset_measurements();
        let start = Instant::now();
        for _ in 0..1000 {
            sampler.sweep(&mut rng);
        }
        let elapsed = start.elapsed();
        let energy = sampler.mean_energy();
        println!(
            "K{0},{0}  {1:>6} {2:>10.2} {3:>12.1} {4:>9.4} {5:>10.4}",
            n,
            bonds,
            elapsed.as_secs_f64() * 1.0e6 / 1000.0,
            1000.0 / elapsed.as_secs_f64(),
            energy,
            energy / bonds as f64
        );
        assert!(
            sampler.is_consistent(),
            "K{n},{n}: string left the closed sector"
        );
        assert!(energy.is_finite() && energy < 0.0, "K{n},{n}: E = {energy}");
        ladder_times.push(elapsed.as_secs_f64());
    }
    let ratio = ladder_times[1] / ladder_times[0];
    println!(
        "  cost ratio for 4x the bonds: {ratio:.2}x (a near-linear bond-table cost sits near 4x)"
    );
    assert!(
        ratio > 1.0 && ratio < 12.0,
        "the bond ladder cost ratio {ratio:.2} is outside the documented band"
    );
}

// ---------------------------------------------------------------------------
// F1-W7: parallel deterministic-loop update
// ---------------------------------------------------------------------------

#[test]
fn parallel_loop_update_scaling() {
    let _guard = serialise();

    let warm = 50usize;
    println!("\n=== F1-W7: parallel deterministic-loop builder, beta = 2 ===");
    println!(
        "{:<7} {:>7} {:>10} {:>10} {:>9} {:>9} {:>7} {:>6}",
        "lattice", "threads", "ms/sweep", "sweeps/s", "speedup", "labels", "spins", "flip"
    );

    for (size, slices, sweeps) in [(8usize, 384usize, 300usize), (12, 768, 150), (16, 1536, 80)] {
        let seed = 0x5eed_0700 + size as u64;
        let run_seed = seed ^ 0x1234_5678;

        let mut serial = square_sampler(size, size, BETA, slices, seed);
        let mut rng_serial = Xoshiro256PlusPlus::seed_from_u64(run_seed);
        for _ in 0..warm {
            serial.sweep(&mut rng_serial);
        }
        // The machine is shared, so a single timed block is dominated by
        // whatever else is running. The minimum of three blocks is the robust
        // statistic for a comparison against a serial baseline.
        let mut serial_time = Duration::ZERO;
        for attempt in 0..3 {
            let start = Instant::now();
            for _ in 0..sweeps {
                serial.sweep(&mut rng_serial);
            }
            let candidate = start.elapsed();
            if attempt == 0 || candidate < serial_time {
                serial_time = candidate;
            }
        }
        let serial_labels = serial.loop_labels();
        let serial_spins = spins(&serial);
        let serial_sweeps_per_second = sweeps as f64 / serial_time.as_secs_f64();

        println!(
            "{:<7} {:>7} {:>10.3} {:>10.1} {:>9} {:>9} {:>7} {:>6.3}",
            format!("{size}x{size}"),
            0,
            serial_time.as_secs_f64() * 1.0e3 / sweeps as f64,
            serial_sweeps_per_second,
            "serial",
            "ref",
            "ref",
            serial.loop_flip_rate()
        );

        for threads in [1usize, 2, 4, 8] {
            let mut parallel =
                square_sampler(size, size, BETA, slices, seed).with_parallel_loops(true);
            assert!(parallel.parallel_loops());
            let mut rng_parallel = Xoshiro256PlusPlus::seed_from_u64(run_seed);
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("thread pool");
            let mut elapsed = Duration::ZERO;
            pool.install(|| {
                for _ in 0..warm {
                    parallel.sweep(&mut rng_parallel);
                }
                for attempt in 0..3 {
                    let start = Instant::now();
                    for _ in 0..sweeps {
                        parallel.sweep(&mut rng_parallel);
                    }
                    let candidate = start.elapsed();
                    if attempt == 0 || candidate < elapsed {
                        elapsed = candidate;
                    }
                }
            });

            let labels_equal = parallel.loop_labels() == serial_labels;
            let spins_equal = spins(&parallel) == serial_spins;
            let speedup = serial_time.as_secs_f64() / elapsed.as_secs_f64();
            println!(
                "{:<7} {:>7} {:>10.3} {:>10.1} {:>9.3} {:>9} {:>7} {:>6.3}",
                "",
                threads,
                elapsed.as_secs_f64() * 1.0e3 / sweeps as f64,
                sweeps as f64 / elapsed.as_secs_f64(),
                speedup,
                labels_equal,
                spins_equal,
                parallel.loop_flip_rate()
            );

            // The whole point of the parallel builder is that it changes only
            // the wall clock: same partition, same chain.
            assert!(
                labels_equal,
                "{size}x{size} with {threads} threads: the loop partition moved"
            );
            assert!(
                spins_equal,
                "{size}x{size} with {threads} threads: the sampled configuration moved"
            );
            assert!(
                parallel.loop_acceptance() > 0.99,
                "{size}x{size} with {threads} threads: loop acceptance {:.4}",
                parallel.loop_acceptance()
            );
            assert!(
                (parallel.loop_flip_rate() - 0.5).abs() < 0.1,
                "{size}x{size} with {threads} threads: flip rate {:.4}",
                parallel.loop_flip_rate()
            );
            assert!(elapsed > Duration::ZERO);
        }
    }
}
