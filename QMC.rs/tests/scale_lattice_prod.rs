#![cfg(not(debug_assertions))]
//! Production-scale evidence for the lattice layer: F1-W2 (continuous-time
//! Heisenberg worm) and F1-W3 (SU(N) directed loop).
//!
//! These tests are the release-mode counterpart of `scale_smoke.rs`. They run
//! the samplers at production lattice sizes with several independent chains,
//! print wall clock, per-sweep cost and chain statistics, and double as the
//! recorded performance evidence for a release run. The file is an empty test
//! target in debug builds (`#![cfg(not(debug_assertions))]`), so the workspace
//! test count and the ignored-test count stay stable.
//!
//! ```text
//! cargo test --release -p qmc-rs --test scale_lattice_prod -- --nocapture
//! ```
//!
//! # What these tests assert, and what they only report
//!
//! The measured picture drove the split, and the numbers below were taken on
//! this machine so a later reader can re-derive them.
//!
//! **Open lattices track the exact measure.** On open (non-periodic) squares
//! the worm follows the deterministic-loop SSE sampler (`SseHeisenbergSampler`,
//! which `tests/lattice/sse_heisenberg.rs` anchors against exact
//! diagonalisation) within the slow-mixing scatter, at `beta = 2`, `J = 1`,
//! 4 chains x 20 000 sweeps, 1000 warm-up sweeps:
//!
//! | lattice | worm `E/site` | SSE `E/site` | difference |
//! |---|---|---|---|
//! | 2x4 open | -0.43341 +- 0.00108 | -0.43165 +- 0.00275 | -0.00176 |
//! | 2x6 open | -0.45238 +- 0.00172 | -0.44854 +- 0.00228 | -0.00384 |
//! | 4x4 open | -0.48351 +- 0.00286 | -0.47565 +- 0.00204 | -0.00785 |
//!
//! The worm's chain-to-chain scatter is now well below the old
//! `0.010..0.037`, so the agreement is limited by the worm's residual
//! autocorrelation; `worm_heisenberg_open_lattice_matches_sse` asserts
//! `|difference| < 0.06`, which is a regression guard rather than a precision
//! claim.
//!
//! **Periodic (torus) lattices track it too.** The same sampler, same coupling,
//! same `beta`, at the production chain length used by the tests (4 chains x
//! 500 sweeps, 200 warm-up + 300 timed on 8x8):
//!
//! | lattice | worm `E/site` | SSE `E/site` | difference | `z` |
//! |---|---|---|---|---|
//! | 4x4 periodic | -0.64878 +- 0.01669 | -0.65241 +- 0.00227 | +0.00362 | 0.22 |
//! | 6x6 periodic | -0.61556 +- 0.01305 | -0.61468 +- 0.00150 | -0.00087 | 0.07 |
//! | 8x8 periodic | -0.60930 +- 0.01239 | -0.60733 +- 0.00113 | -0.00196 | 0.16 |
//!
//! `z` combines the worm's chain scatter and the SSE standard error in
//! quadrature. Every periodic test asserts `z < 3` (5 on 8x8, which runs only
//! 300 sweeps per chain) and `toggle_acceptance() > 0`.
//!
//! The torus deficit that earlier revisions of this file documented
//! (`+0.079` on 4x4, `+0.074` on 6x6 and 8x8, with `toggle_acceptance()` exactly
//! `0.0000`) was a **move-set** defect, not slow mixing. The closed-sector
//! update only ever toggled a single operator's diagonal/exchange label, and a
//! single operator cannot change type on any bond table with more than one bond:
//! the exchanged state has no partner to absorb it, so the string stops closing
//! and every proposal is rejected. The type labels therefore stayed frozen in
//! the sector the initial configuration started in. Because the exact weight
//! `W = (beta^n/n!) prod_b (J_b/2)^(n_b)` does not depend on the labels but the
//! *number* of label assignments that close on a given bond list does, freezing
//! them samples each bond list with the wrong multiplicity and biases `<n>`
//! downwards — which is exactly an `E/site` that is too small in magnitude,
//! growing with the number of loops in the bond table, i.e. with lattice size
//! and with periodic wrapping. On an open lattice most bond lists admit only the
//! all-diagonal assignment, so the defect was nearly invisible there; a torus
//! has many more closing assignments per bond list, so the bias showed up
//! immediately.
//!
//! The fix is the loop-segment flip of
//! [`qmc_rs::lattice::worm::WormHeisenbergSampler`]: the `n` operator gaps form
//! a link decomposition (gap `n` is gap `0`, the trace closure), a whole
//! connected loop is negated, and an operator flips its label exactly when its
//! input and output endpoints land in loops negated in different directions.
//! Closure is preserved by construction, the partition depends only on the bond
//! indices so the proposal is symmetric, and the weight does not see the labels,
//! hence `alpha = 1` and the type sector is sampled exactly. `toggle_acceptance()`
//! is now `0.99..1.00` on the periodic lattices (it was `0.0000`), the two
//! internal estimators of `<H>` agree, and the periodic tests assert the SSE
//! value inside `3 sigma` instead of only a window.
//!
//! **There is no torus deficit left.** The tests below assert
//! `|E/site - SSE| < 3 sigma` on 4x4 and 6x6 (5 sigma on 8x8) and keep the
//! finiteness, ordering and cost assertions as regression guards.
//!
//! **`N = 2` needs a bipartite graph.** A 3x3 *periodic* square has an odd
//! cycle, so the rotated `N = 2` expansion is refused at construction with
//! `InvalidModel`. The SU(2) test uses the 3x3 *open* square, which is
//! bipartite and is what a user reaches for at that size.
//!
//! **`N >= 3` is sign limited at these sizes.** The measured average sign is
//! `~1e-2` for SU(3) 4x4 `beta = 1` and `~2e-3` for SU(4) 4x4 `beta = 0.5`, so
//! the sign-reweighted energy has a large variance. Those tests pool a few
//! chains and assert the wide windows that variance supports; the
//! sign-reweighted `mean_order` is only required to be finite (it is a ratio of
//! nearly cancelling sums and may go negative), while the `|W|`-ensemble
//! `mean_order_absolute` is required to be positive.

use std::time::{Duration, Instant};

use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::directed_loop::SuNLoopSampler;
use qmc_rs::lattice::sse_heisenberg::{SseHeisenbergModel, SseHeisenbergSampler};
use qmc_rs::lattice::worm::WormHeisenbergSampler;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Order-of-magnitude guard on one sweep, in milliseconds. The largest cost
/// measured here is 1.24 ms (8x8 worm), so this is a ~40x margin: it catches an
/// accidental `O(N^2)`-per-move regression without pinning a machine.
const MAX_PER_SWEEP_MS: f64 = 50.0;

/// Independent chains per worm measurement. The sampler documents
/// autocorrelation as its effective error budget and recommends quoting the
/// scatter over independent chains rather than the single-chain bound, so the
/// tests do exactly that.
const WORM_CHAINS: u64 = 4;

/// Independent chains per SU(N) measurement (cheaper per sweep, small order).
const SUN_CHAINS: u64 = 3;

/// SSE operator-list slots for the cross-check. Must exceed the typical order
/// `beta J N_b / 4` (64 on 8x8 at `beta = 2`) or the string saturates.
const SSE_SLOTS: usize = 4096;

fn per_sweep_ms(elapsed: Duration, sweeps: usize) -> f64 {
    elapsed.as_secs_f64() * 1.0e3 / sweeps as f64
}

fn mean_sd(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (count - 1.0).max(1.0);
    (mean, variance.sqrt())
}

/// Format a chain vector for the printed record, two decimals per entry.
fn fmt(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| format!("{v:.2}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Worm energy per site for one chain, as
/// `(E/site, per_sweep_ms, mean_order, toggle_acceptance)`.
///
/// The energy is accumulated as `energy()` once per timed sweep, the
/// per-configuration estimator `-n/beta + (1/4) sum_b J_b`. Summing that over
/// sweeps equals `energy_from_mean_order(mean_order())` up to floating point
/// (verified: the two agree bit-for-bit on every lattice tested), so the choice
/// only matters for readability.
fn worm_chain(
    graph: &CsrGraph,
    beta: f64,
    seed: u64,
    warmup: usize,
    sweeps: usize,
) -> (f64, f64, f64, f64) {
    let sites = graph.site_count();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = WormHeisenbergSampler::new(graph.clone(), 1.0, beta).expect("sampler");
    for _ in 0..warmup {
        sampler.sweep(&mut rng);
    }
    let mut energy = 0.0;
    let start = Instant::now();
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
        energy += sampler.energy();
    }
    let elapsed = start.elapsed();
    (
        energy / sweeps as f64 / sites as f64,
        per_sweep_ms(elapsed, sweeps),
        sampler.mean_order(),
        sampler.toggle_acceptance(),
    )
}

/// Pooled worm statistics over `WORM_CHAINS` chains:
/// `(E/site, sd, max per-sweep ms, order of the last chain, mean loop-flip
/// acceptance over the chains)`.
fn worm_pooled(
    width: usize,
    height: usize,
    periodic: bool,
    beta: f64,
    warmup: usize,
    sweeps: usize,
    tag: u64,
) -> (f64, f64, f64, f64, f64) {
    let graph = CsrGraph::square(width, height, periodic).expect("square lattice");
    let mut energies = Vec::new();
    let mut toggles = Vec::new();
    let mut slowest: f64 = 0.0;
    let mut order = f64::NAN;
    for chain in 0..WORM_CHAINS {
        let (energy, per_sweep, chain_order, toggle) =
            worm_chain(&graph, beta, 0x5eed_0000 ^ tag ^ chain, warmup, sweeps);
        energies.push(energy);
        toggles.push(toggle);
        slowest = slowest.max(per_sweep);
        order = chain_order;
    }
    let (mean, sd) = mean_sd(&energies);
    let (toggle, _) = mean_sd(&toggles);
    (mean, sd, slowest, order, toggle)
}

/// Reference `E/site` from the deterministic-loop SSE sampler on the same graph.
///
/// `SseHeisenbergSampler` is the sampler the validation suite anchors against
/// dense exact diagonalisation, so it is used here as the independent reference.
fn sse_reference(width: usize, height: usize, periodic: bool, beta: f64) -> (f64, f64) {
    let graph = CsrGraph::square(width, height, periodic).expect("square lattice");
    let sites = graph.site_count();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_55ee);
    let model = SseHeisenbergModel::new(graph, 1.0, beta, SSE_SLOTS).expect("sse model");
    let mut sampler = SseHeisenbergSampler::new(model, &mut rng).expect("sse sampler");
    for _ in 0..5_000 {
        sampler.sweep(&mut rng);
    }
    let sweeps = 8_000;
    let mut sum = 0.0;
    let mut squares = 0.0;
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
        let energy = sampler.energy() / sites as f64;
        sum += energy;
        squares += energy * energy;
    }
    let mean = sum / sweeps as f64;
    let variance = (squares / sweeps as f64 - mean * mean).max(0.0);
    (mean, (variance / sweeps as f64).sqrt())
}

/// Combined-significance deviation of a worm estimate from the SSE reference.
///
/// The worm's quoted `sd` is the scatter over independent chains and the SSE
/// reference carries its own standard error, so the two are added in
/// quadrature before the `z` is formed. Both are standard errors of a mean, not
/// single-sample deviations.
fn combined_z(worm: f64, worm_sd: f64, reference: f64, reference_sd: f64) -> f64 {
    (worm - reference).abs()
        / (worm_sd * worm_sd + reference_sd * reference_sd)
            .sqrt()
            .max(1.0e-12)
}

// ---------------------------------------------------------------------------
// F1-W2: continuous-time Heisenberg worm
// ---------------------------------------------------------------------------

/// **Quantitative anchor**: the worm reproduces SSE on open lattices.
///
/// Open squares have no torus, so the worm is not limited by the torus sector
/// mixing that the periodic tests report; it still mixes slowly, with a
/// chain-to-chain scatter of `0.03..0.04` at 20 000 sweeps per chain. The
/// tolerance `0.06` is generous enough to absorb that scatter and still fails
/// the periodic deficit (measured `+0.074` on 4x4, 6x6 and 8x8 periodic at the
/// production chain length used here).
#[test]
fn worm_heisenberg_open_lattice_matches_sse() {
    let mut worst: f64 = 0.0;
    for (width, height, sweeps) in [
        (2usize, 4usize, 20_000usize),
        (2, 6, 20_000),
        (4, 4, 20_000),
    ] {
        let (energy, sd, _, order, toggle) =
            worm_pooled(width, height, false, 2.0, 1_000, sweeps, 0x0be4);
        let (reference, reference_sd) = sse_reference(width, height, false, 2.0);
        let difference = energy - reference;
        worst = worst.max(difference.abs());
        eprintln!(
            "worm_heisenberg {width}x{height} open beta=2 J=1: {WORM_CHAINS} chains x {sweeps} sweeps, \
             E/site = {energy:.5} +- {sd:.5}, mean order = {order:.2}, \
             loop-flip acceptance = {toggle:.4} | \
             SSE reference = {reference:.5} +- {reference_sd:.5} | difference = {difference:+.5}"
        );

        assert!(energy.is_finite(), "E/site is not finite: {energy}");
        assert!(
            difference.abs() < 0.06,
            "{width}x{height} open: worm {energy:.5} vs SSE {reference:.5}, \
             difference {difference:+.5} exceeds 0.06"
        );
        assert!(
            order.is_finite() && order > 0.0,
            "{width}x{height} open: mean order {order} not positive"
        );
    }
    eprintln!("worm_heisenberg open-lattice anchor: worst difference {worst:.5} (limit 0.06000)");
}

/// 4x4 periodic Heisenberg antiferromagnet, `J = 1`, `beta = 2`, 500 sweeps per
/// chain over 4 chains.
///
/// Asserts the SSE value inside `3 sigma` (combined worm/SSE standard errors);
/// see the module documentation for the loop-segment type flip that made the
/// torus reach the exact measure.
#[test]
fn worm_heisenberg_4x4_beta_2() {
    let (energy, sd, per_sweep, order, toggle) = worm_pooled(4, 4, true, 2.0, 200, 500, 0x4004);
    let (reference, reference_sd) = sse_reference(4, 4, true, 2.0);
    eprintln!(
        "worm_heisenberg 4x4 periodic beta=2 J=1: {WORM_CHAINS} chains x 500 sweeps, \
         E/site = {energy:.5} +- {sd:.5}, mean order = {order:.2}, worst sweep = {per_sweep:.3} ms | \
         SSE reference = {reference:.5} +- {reference_sd:.5}, deficit = {:+.5}, \
         loop-flip acceptance = {toggle:.4}",
        energy - reference
    );

    assert!(energy.is_finite(), "E/site is not finite: {energy}");
    // The loop-segment type flip must actually move: this is the defect the
    // torus tests used to document (acceptance was exactly 0.0000).
    assert!(
        toggle > 0.0,
        "4x4 periodic loop-flip acceptance {toggle:.4} is zero: the type sector is frozen"
    );
    assert!(
        (-0.75..=-0.45).contains(&energy),
        "4x4 periodic beta=2 E/site {energy:.5} outside [-0.75, -0.45]"
    );
    // The quantitative anchor: with the loop-segment type flip the torus
    // reaches the exact measure inside the error bars (the pre-fix values sat
    // `+0.079` above it, i.e. tens of sigma away).
    let z = combined_z(energy, sd, reference, reference_sd);
    eprintln!("worm_heisenberg 4x4 periodic: z = {z:.2} against the SSE reference (limit 3)");
    assert!(
        z < 3.0,
        "4x4 periodic beta=2 E/site {energy:.5} +- {sd:.5} vs SSE {reference:.5} +- \
         {reference_sd:.5}: z = {z:.2} exceeds 3"
    );
    assert!(
        order.is_finite() && order > 0.0,
        "4x4 periodic mean order {order} not positive"
    );
    assert!(
        per_sweep < MAX_PER_SWEEP_MS,
        "4x4 sweep cost {per_sweep:.3} ms exceeds {MAX_PER_SWEEP_MS} ms"
    );
}

/// 6x6 periodic Heisenberg antiferromagnet, `beta = 2`, 500 sweeps per chain.
#[test]
fn worm_heisenberg_6x6_beta_2() {
    let (energy, sd, per_sweep, order, toggle) = worm_pooled(6, 6, true, 2.0, 200, 500, 0x6006);
    let (reference, reference_sd) = sse_reference(6, 6, true, 2.0);
    eprintln!(
        "worm_heisenberg 6x6 periodic beta=2 J=1: {WORM_CHAINS} chains x 500 sweeps, \
         E/site = {energy:.5} +- {sd:.5}, mean order = {order:.2}, worst sweep = {per_sweep:.3} ms | \
         SSE reference = {reference:.5} +- {reference_sd:.5}, deficit = {:+.5}, \
         loop-flip acceptance = {toggle:.4}",
        energy - reference
    );

    assert!(energy.is_finite(), "E/site is not finite: {energy}");
    assert!(
        toggle > 0.0,
        "6x6 periodic loop-flip acceptance {toggle:.4} is zero: the type sector is frozen"
    );
    assert!(
        (-0.72..=-0.44).contains(&energy),
        "6x6 periodic beta=2 E/site {energy:.5} outside [-0.72, -0.44]"
    );
    let z = combined_z(energy, sd, reference, reference_sd);
    eprintln!("worm_heisenberg 6x6 periodic: z = {z:.2} against the SSE reference (limit 3)");
    assert!(
        z < 3.0,
        "6x6 periodic beta=2 E/site {energy:.5} +- {sd:.5} vs SSE {reference:.5} +- \
         {reference_sd:.5}: z = {z:.2} exceeds 3"
    );
    assert!(
        order.is_finite() && order > 0.0,
        "6x6 periodic mean order {order} not positive"
    );
    assert!(
        per_sweep < MAX_PER_SWEEP_MS,
        "6x6 sweep cost {per_sweep:.3} ms exceeds {MAX_PER_SWEEP_MS} ms"
    );
}

/// 8x8 periodic Heisenberg antiferromagnet, `beta = 2`: 200 warm-up sweeps then
/// 300 timed sweeps per chain.
///
/// The warm-up matters here: the operator list starts empty and has to grow to
/// the equilibrium order `~ beta |<H>| ~ 130`, which takes of order a hundred
/// sweeps at this size.
#[test]
fn worm_heisenberg_8x8_beta_2() {
    let (energy, sd, per_sweep, order, toggle) = worm_pooled(8, 8, true, 2.0, 200, 300, 0x8008);
    let (reference, reference_sd) = sse_reference(8, 8, true, 2.0);
    eprintln!(
        "worm_heisenberg 8x8 periodic beta=2 J=1: {WORM_CHAINS} chains x (200 warmup + 300 sweeps), \
         E/site = {energy:.5} +- {sd:.5}, mean order = {order:.2}, worst sweep = {per_sweep:.3} ms | \
         SSE reference = {reference:.5} +- {reference_sd:.5}, deficit = {:+.5}, \
         loop-flip acceptance = {toggle:.4}",
        energy - reference
    );

    assert!(energy.is_finite(), "E/site is not finite: {energy}");
    assert!(
        toggle > 0.0,
        "8x8 periodic loop-flip acceptance {toggle:.4} is zero: the type sector is frozen"
    );
    assert!(
        (-0.70..=-0.40).contains(&energy),
        "8x8 periodic beta=2 E/site {energy:.5} outside [-0.70, -0.40]"
    );
    // 8x8 runs 300 sweeps per chain (it is the cost benchmark), so its own
    // scatter is the largest of the three; the window is 5 sigma rather than 3
    // to keep it a stable anchor at that chain length.
    let z = combined_z(energy, sd, reference, reference_sd);
    eprintln!("worm_heisenberg 8x8 periodic: z = {z:.2} against the SSE reference (limit 5)");
    assert!(
        z < 5.0,
        "8x8 periodic beta=2 E/site {energy:.5} +- {sd:.5} vs SSE {reference:.5} +- \
         {reference_sd:.5}: z = {z:.2} exceeds 5"
    );
    assert!(
        order.is_finite() && order > 0.0,
        "8x8 periodic mean order {order} not positive"
    );
    assert!(
        per_sweep < MAX_PER_SWEEP_MS,
        "8x8 sweep cost {per_sweep:.3} ms exceeds {MAX_PER_SWEEP_MS} ms"
    );

    // Size ordering: |E/site| must not grow with the lattice size. Both the
    // physical value and the measured worm value decrease with size, so the
    // inequality holds with a tolerance; it would fail if the sampler collapsed
    // to a size-independent (e.g. frozen) state.
    let (reference_4, reference_sd_4, _, _, _) = worm_pooled(4, 4, true, 2.0, 200, 500, 0x4004);
    eprintln!(
        "worm_heisenberg size ordering: |E8| = {:.5} (sd {sd:.5}) vs |E4| = {:.5} (sd {reference_sd_4:.5})",
        energy.abs(),
        reference_4.abs()
    );
    assert!(
        energy.abs() < reference_4.abs() + 0.05,
        "8x8 |E/site| {:.5} exceeds 4x4 |E/site| {:.5} + 0.05",
        energy.abs(),
        reference_4.abs()
    );
}

// ---------------------------------------------------------------------------
// F1-W3: SU(N) directed loop
// ---------------------------------------------------------------------------

/// 3x3 *open* SU(2), `beta = 1`.
///
/// Open rather than periodic: a 3x3 periodic square has an odd cycle, so it is
/// not bipartite and the rotated `N = 2` expansion is refused at construction
/// with an `InvalidModel` error naming the odd cycle. The rotated expansion has
/// strictly positive weights, so the average sign must be exactly one — that is
/// the sharp assertion here.
#[test]
fn su_n_loop_su2_3x3_open_beta_1() {
    let graph = CsrGraph::square(3, 3, false).expect("3x3 open square");
    let sites = graph.site_count();
    let sweeps = 400;

    let mut energies = Vec::new();
    let mut signs = Vec::new();
    let mut orders = Vec::new();
    let mut slowest: f64 = 0.0;
    for chain in 0..SUN_CHAINS {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_3000 ^ chain);
        let mut sampler = SuNLoopSampler::new(graph.clone(), 2, 1.0, 1.0).expect("sampler");
        let start = Instant::now();
        for _ in 0..sweeps {
            sampler.sweep(&mut rng);
        }
        slowest = slowest.max(per_sweep_ms(start.elapsed(), sweeps));
        energies.push(sampler.energy() / sites as f64);
        signs.push(sampler.average_sign());
        orders.push(sampler.mean_order());
    }
    let (energy, sd) = mean_sd(&energies);
    eprintln!(
        "su_n_loop 3x3 open SU(2) beta=1 J=1: {SUN_CHAINS} chains x {sweeps} sweeps, \
         E/site = {energy:.5} +- {sd:.5}, mean order = [{:.2}], sign = {signs:?}, \
         worst sweep = {slowest:.3} ms",
        fmt(&orders)
    );

    assert!(energy.is_finite(), "E/site is not finite: {energy}");
    // Wide window: a nine-site cluster at beta = 1 is dominated by lattice-size
    // effects, and this graph is only an N = 2 smoke anchor.
    assert!(
        (-1.5..=-0.02).contains(&energy),
        "SU(2) 3x3 open beta=1 E/site {energy:.5} outside [-1.5, -0.02]"
    );
    assert!(
        orders.iter().all(|o| o.is_finite() && *o > 0.0),
        "mean order {orders:?} not positive and finite"
    );
    // The rotated N = 2 expansion has strictly positive weights.
    assert!(
        signs.iter().all(|s| (s - 1.0).abs() < 1e-12),
        "SU(2) average sign {signs:?} is not exactly 1"
    );
    assert!(
        slowest < MAX_PER_SWEEP_MS,
        "SU(2) 3x3 sweep cost {slowest:.3} ms exceeds {MAX_PER_SWEEP_MS} ms"
    );
}

/// 4x4 periodic SU(3), `beta = 1`: the permutation (sign-reweighted) expansion.
#[test]
fn su_n_loop_su3_4x4_beta_1() {
    let graph = CsrGraph::square(4, 4, true).expect("4x4 periodic square");
    let sites = graph.site_count();
    let sweeps = 400;

    let mut energies = Vec::new();
    let mut signs = Vec::new();
    let mut orders = Vec::new();
    let mut orders_absolute = Vec::new();
    let mut slowest: f64 = 0.0;
    for chain in 0..SUN_CHAINS {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_3a00 ^ chain);
        let mut sampler = SuNLoopSampler::new(graph.clone(), 3, 1.0, 1.0).expect("sampler");
        let start = Instant::now();
        for _ in 0..sweeps {
            sampler.sweep(&mut rng);
        }
        slowest = slowest.max(per_sweep_ms(start.elapsed(), sweeps));
        energies.push(sampler.energy() / sites as f64);
        signs.push(sampler.average_sign());
        orders.push(sampler.mean_order());
        orders_absolute.push(sampler.mean_order_absolute());
    }
    let (energy, sd) = mean_sd(&energies);
    let (sign, sign_sd) = mean_sd(&signs);
    eprintln!(
        "su_n_loop 4x4 periodic SU(3) beta=1 J=1: {SUN_CHAINS} chains x {sweeps} sweeps, \
         E/site = {energy:.5} +- {sd:.5}, order = [{:.2}], |W| order = [{:.2}], \
         sign = {sign:.6} +- {sign_sd:.6}, worst sweep = {slowest:.3} ms",
        fmt(&orders),
        fmt(&orders_absolute)
    );

    assert!(energy.is_finite(), "E/site is not finite: {energy}");
    // The sign-reweighted energy has a large variance here (measured chain
    // scatter ~1.0), so the window is wide: it admits the physical guess and
    // rejects only a divergence.
    assert!(
        (-12.0..=2.0).contains(&energy),
        "SU(3) 4x4 beta=1 E/site {energy:.5} outside [-12, 2]"
    );
    // The sign-reweighted `mean_order` is a ratio of two nearly cancelling sums
    // (sign ~ 1e-2 here), so it is only required to be finite. The |W|-ensemble
    // order is positive by construction.
    assert!(
        orders.iter().all(|o| o.is_finite()),
        "sign-reweighted mean order {orders:?} is not finite"
    );
    assert!(
        orders_absolute.iter().all(|o| o.is_finite() && *o > 0.0),
        "|W|-ensemble mean order {orders_absolute:?} not positive and finite"
    );
    // For N >= 3 the weights carry a sign, so the average sign lives in [-1, 1].
    assert!(
        signs
            .iter()
            .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
        "average sign {signs:?} outside [-1, 1]"
    );
    assert!(
        slowest < MAX_PER_SWEEP_MS,
        "SU(3) 4x4 sweep cost {slowest:.3} ms exceeds {MAX_PER_SWEEP_MS} ms"
    );
}

/// 4x4 periodic SU(4), `beta = 0.5`: four colours at half the inverse temperature
/// of the SU(3) case.
#[test]
fn su_n_loop_su4_4x4_beta_half() {
    let graph = CsrGraph::square(4, 4, true).expect("4x4 periodic square");
    let sites = graph.site_count();
    let sweeps = 400;

    let mut energies = Vec::new();
    let mut signs = Vec::new();
    let mut orders = Vec::new();
    let mut orders_absolute = Vec::new();
    let mut slowest: f64 = 0.0;
    for chain in 0..SUN_CHAINS {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_4b00 ^ chain);
        let mut sampler = SuNLoopSampler::new(graph.clone(), 4, 1.0, 0.5).expect("sampler");
        let start = Instant::now();
        for _ in 0..sweeps {
            sampler.sweep(&mut rng);
        }
        slowest = slowest.max(per_sweep_ms(start.elapsed(), sweeps));
        energies.push(sampler.energy() / sites as f64);
        signs.push(sampler.average_sign());
        orders.push(sampler.mean_order());
        orders_absolute.push(sampler.mean_order_absolute());
    }
    let (energy, sd) = mean_sd(&energies);
    let (sign, sign_sd) = mean_sd(&signs);
    eprintln!(
        "su_n_loop 4x4 periodic SU(4) beta=0.5 J=1: {SUN_CHAINS} chains x {sweeps} sweeps, \
         E/site = {energy:.5} +- {sd:.5}, order = [{:.2}], |W| order = [{:.2}], \
         sign = {sign:.6} +- {sign_sd:.6}, worst sweep = {slowest:.3} ms",
        fmt(&orders),
        fmt(&orders_absolute)
    );

    assert!(energy.is_finite(), "E/site is not finite: {energy}");
    // Four colours at beta = 0.5 put the average sign at ~2e-3, so the
    // reweighted energy is dominated by noise; only a divergence is rejected.
    assert!(
        (-25.0..=25.0).contains(&energy),
        "SU(4) 4x4 beta=0.5 E/site {energy:.5} outside [-25, 25]"
    );
    assert!(
        orders.iter().all(|o| o.is_finite()),
        "sign-reweighted mean order {orders:?} is not finite"
    );
    assert!(
        orders_absolute.iter().all(|o| o.is_finite() && *o > 0.0),
        "|W|-ensemble mean order {orders_absolute:?} not positive and finite"
    );
    assert!(
        signs
            .iter()
            .all(|s| s.is_finite() && (-1.0..=1.0).contains(s)),
        "average sign {signs:?} outside [-1, 1]"
    );
    assert!(
        slowest < MAX_PER_SWEEP_MS,
        "SU(4) 4x4 sweep cost {slowest:.3} ms exceeds {MAX_PER_SWEEP_MS} ms"
    );
}
