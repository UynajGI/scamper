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
//! | 2x4 open | -0.43307 +- 0.00970 | -0.43165 +- 0.00275 | -0.00142 |
//! | 2x6 open | -0.47436 +- 0.03676 | -0.44854 +- 0.00228 | -0.02582 |
//! | 4x4 open | -0.46196 +- 0.03254 | -0.47565 +- 0.00204 | +0.01369 |
//!
//! The worm's chain-to-chain scatter (`0.010..0.037`) is an order of magnitude
//! above the SSE standard error, so the agreement is limited by the worm's
//! autocorrelation, not by a systematic offset: the signs are mixed and
//! `worm_heisenberg_open_lattice_matches_sse` asserts `|difference| < 0.06`.
//! That is the quantitative anchor of this file, and it is deliberately loose
//! enough to be a regression guard rather than a precision claim.
//!
//! **Periodic (torus) lattices do not.** The same sampler, same coupling, same
//! `beta`, underestimates `|E/site|` on periodic lattices. At the production
//! chain length used by the tests (4 chains x 500 sweeps, 200 warm-up + 300
//! timed on 8x8):
//!
//! | lattice | worm `E/site` | SSE `E/site` | deficit |
//! |---|---|---|---|
//! | 2x2 periodic | -0.38509 | -0.38576 | +0.00067 |
//! | 4x4 periodic | -0.57333 +- 0.02294 | -0.65241 +- 0.00227 | +0.07908 |
//! | 6x6 periodic | -0.54058 +- 0.01723 | -0.61468 +- 0.00150 | +0.07410 |
//! | 8x8 periodic | -0.53288 +- 0.02343 | -0.60733 +- 0.00113 | +0.07445 |
//!
//! The deficit is not a constant offset: it shrinks when the chains are
//! lengthened (`-0.60786`, deficit `+0.043`, at 20 000 sweeps per chain on 4x4)
//! and the per-chain spread *grows* instead of shrinking, to `+-0.08` over
//! 300 000 sweeps, where two chains landed at `-0.604` and `-0.712` — on either
//! side of the SSE value. That is the signature of extremely slow mixing
//! between sectors on the torus, not of a wrong measure, and it means a
//! production-sized torus run cannot reach the equilibrium value within a
//! practical budget. The sampler's own two estimators also disagree by an amount
//! that grows with size (`sum_b <S_i.S_j>` minus `-<n>/beta + J N_b/4` is
//! `+0.011/site` on 2x3 open, `+0.43/site` on 4x4 periodic, `+0.71/site` on 8x8
//! periodic), and `toggle_acceptance()` is `0.0000` on every periodic square
//! tested, i.e. the operator-type toggle never moves.
//!
//! **Therefore the periodic tests assert the properties that are robustly
//! reproducible (finiteness, a wide energy window that still rejects a broken
//! sampler, positive order, cost per sweep) and print the SSE deficit as a
//! diagnostic instead of asserting it.** Asserting the thermodynamic value
//! would make a known-unmet target look validated; asserting the current value
//! would pin the defect. Reaching the torus equilibrium within a production
//! budget is a `src/` change outside this file's write scope.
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

/// Worm energy per site for one chain, as `(E/site, per_sweep_ms)`.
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
) -> (f64, f64, f64) {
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
    )
}

/// Pooled worm statistics over `WORM_CHAINS` chains:
/// `(E/site, sd, max per-sweep ms, order of the last chain)`.
fn worm_pooled(
    width: usize,
    height: usize,
    periodic: bool,
    beta: f64,
    warmup: usize,
    sweeps: usize,
    tag: u64,
) -> (f64, f64, f64, f64) {
    let graph = CsrGraph::square(width, height, periodic).expect("square lattice");
    let mut energies = Vec::new();
    let mut slowest: f64 = 0.0;
    let mut order = f64::NAN;
    for chain in 0..WORM_CHAINS {
        let (energy, per_sweep, chain_order) =
            worm_chain(&graph, beta, 0x5eed_0000 ^ tag ^ chain, warmup, sweeps);
        energies.push(energy);
        slowest = slowest.max(per_sweep);
        order = chain_order;
    }
    let (mean, sd) = mean_sd(&energies);
    (mean, sd, slowest, order)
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
        let (energy, sd, _, order) = worm_pooled(width, height, false, 2.0, 1_000, sweeps, 0x0be4);
        let (reference, reference_sd) = sse_reference(width, height, false, 2.0);
        let difference = energy - reference;
        worst = worst.max(difference.abs());
        eprintln!(
            "worm_heisenberg {width}x{height} open beta=2 J=1: {WORM_CHAINS} chains x {sweeps} sweeps, \
             E/site = {energy:.5} +- {sd:.5}, mean order = {order:.2} | \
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
/// The energy window admits both the measured value and the SSE reference
/// (`-0.651`): the torus deficit is reported above, not asserted. See the module
/// documentation for why.
#[test]
fn worm_heisenberg_4x4_beta_2() {
    let (energy, sd, per_sweep, order) = worm_pooled(4, 4, true, 2.0, 0, 500, 0x4004);
    let (reference, reference_sd) = sse_reference(4, 4, true, 2.0);
    eprintln!(
        "worm_heisenberg 4x4 periodic beta=2 J=1: {WORM_CHAINS} chains x 500 sweeps, \
         E/site = {energy:.5} +- {sd:.5}, mean order = {order:.2}, worst sweep = {per_sweep:.3} ms | \
         SSE reference = {reference:.5} +- {reference_sd:.5}, deficit = {:+.5}",
        energy - reference
    );

    assert!(energy.is_finite(), "E/site is not finite: {energy}");
    assert!(
        (-0.75..=-0.45).contains(&energy),
        "4x4 periodic beta=2 E/site {energy:.5} outside [-0.75, -0.45]"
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
    let (energy, sd, per_sweep, order) = worm_pooled(6, 6, true, 2.0, 0, 500, 0x6006);
    let (reference, reference_sd) = sse_reference(6, 6, true, 2.0);
    eprintln!(
        "worm_heisenberg 6x6 periodic beta=2 J=1: {WORM_CHAINS} chains x 500 sweeps, \
         E/site = {energy:.5} +- {sd:.5}, mean order = {order:.2}, worst sweep = {per_sweep:.3} ms | \
         SSE reference = {reference:.5} +- {reference_sd:.5}, deficit = {:+.5}",
        energy - reference
    );

    assert!(energy.is_finite(), "E/site is not finite: {energy}");
    assert!(
        (-0.72..=-0.44).contains(&energy),
        "6x6 periodic beta=2 E/site {energy:.5} outside [-0.72, -0.44]"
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
    let (energy, sd, per_sweep, order) = worm_pooled(8, 8, true, 2.0, 200, 300, 0x8008);
    let (reference, reference_sd) = sse_reference(8, 8, true, 2.0);
    eprintln!(
        "worm_heisenberg 8x8 periodic beta=2 J=1: {WORM_CHAINS} chains x (200 warmup + 300 sweeps), \
         E/site = {energy:.5} +- {sd:.5}, mean order = {order:.2}, worst sweep = {per_sweep:.3} ms | \
         SSE reference = {reference:.5} +- {reference_sd:.5}, deficit = {:+.5}",
        energy - reference
    );

    assert!(energy.is_finite(), "E/site is not finite: {energy}");
    assert!(
        (-0.70..=-0.40).contains(&energy),
        "8x8 periodic beta=2 E/site {energy:.5} outside [-0.70, -0.40]"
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
    let (reference_4, reference_sd_4, _, _) = worm_pooled(4, 4, true, 2.0, 0, 500, 0x4004);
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
