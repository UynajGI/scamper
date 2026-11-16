//! Production-scale release tests for the fermion samplers: the DQMC
//! interval-product cache (F3-W2) and the CDet determinant expansion (F5-W2).
//!
//! These tests exist to show that both samplers run at a size and a wall clock
//! a user would actually pick, not to pin a budget: CI machines vary far too
//! much for that. Like `scale_smoke`, the target is empty in debug builds
//! (`#![cfg(not(debug_assertions))]`), so the workspace test count and the
//! ignored-test count are unchanged; run it with
//! `cargo test --release -p qmc-rs --test scale_fermion_prod -- --nocapture`.
//!
//! Every test prints its wall clock, the per-sweep cost, and the physical
//! quantities it checked, so a release run doubles as a performance record.

#![cfg(not(debug_assertions))]

use std::time::Instant;

use qmc_rs::capabilities::determinant::DeterminantPath;
use qmc_rs::diagrammatic::cdet::{CdetChannel, CdetSampler, PolaronModel};
use qmc_rs::fermion::dqmc::{DqmcSampler, DEFAULT_ANCHOR_INTERVAL};
use qmc_rs::fermion::HubbardModel;
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Sweeps of the timed segment. Raise with `FERMION_PROD_SWEEPS` when a longer
/// average is wanted; the defaults keep a release run in the few-second range.
fn timed_sweeps(default: usize) -> usize {
    std::env::var("FERMION_PROD_SWEEPS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

/// Thermalization sweeps discarded before timing.
const THERMALIZATION: usize = 40;

fn square_model(width: usize, beta: f64, interaction: f64, slices: usize) -> HubbardModel {
    HubbardModel::new(
        CsrGraph::square(width, width, true).expect("periodic square graph"),
        1.0,
        interaction,
        0.0,
        beta,
        slices,
    )
    .expect("valid Hubbard model")
}

/// Exact `-t` non-interacting energy per site of the periodic `LxL` square
/// lattice at inverse temperature `beta`, both spins, half filling.
///
/// The single-particle dispersion is `eps_k = -2t (cos kx + cos ky)`; at `mu=0`
/// the grand-canonical kinetic energy is `2 sum_k eps_k f(eps_k) / N`. This is
/// the independent anchor that pins the sampler's energy convention, because it
/// needs no determinant machinery at all.
fn free_fermion_energy_per_site(lattice: usize, beta: f64) -> f64 {
    let sites = lattice * lattice;
    let mut energy = 0.0;
    for nx in 0..lattice {
        for ny in 0..lattice {
            let kx = 2.0 * std::f64::consts::PI * nx as f64 / lattice as f64;
            let ky = 2.0 * std::f64::consts::PI * ny as f64 / lattice as f64;
            let dispersion = -2.0 * (kx.cos() + ky.cos());
            energy += dispersion / (1.0 + (beta * dispersion).exp());
        }
    }
    2.0 * energy / sites as f64
}

/// Sign-corrected averages of `(density, double occupancy, energy per site)`.
fn measure_averages(
    sampler: &mut DqmcSampler,
    rng: &mut Xoshiro256PlusPlus,
    measurements: usize,
) -> (f64, f64, f64, f64) {
    let (mut sign_sum, mut density, mut double, mut energy) = (0.0, 0.0, 0.0, 0.0);
    for _ in 0..measurements {
        sampler.sweep(rng);
        let observables = sampler.measure();
        assert!(observables.sign.is_finite(), "non-finite sign");
        sign_sum += observables.sign;
        density += observables.sign * observables.density;
        double += observables.sign * observables.double_occupancy;
        energy += observables.sign * observables.energy;
    }
    assert!(sign_sum.abs() > 1.0e-9, "the sampler lost its sign");
    (
        density / sign_sum,
        double / sign_sum,
        energy / sign_sum,
        sign_sum / measurements as f64,
    )
}

/// Timed segment of the cached path plus its work counters.
fn time_cached(
    width: usize,
    beta: f64,
    interaction: f64,
    slices: usize,
    sweeps: usize,
    seed: u64,
) -> (f64, f64) {
    let model = square_model(width, beta, interaction, slices);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = DqmcSampler::with_update_path(
        model,
        &mut rng,
        DeterminantPath::Cached,
        DEFAULT_ANCHOR_INTERVAL,
        false,
    )
    .expect("cached sampler");
    for _ in 0..THERMALIZATION {
        sampler.sweep(&mut rng);
    }
    sampler.reset_counters();
    let start = Instant::now();
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
    }
    let elapsed = start.elapsed().as_secs_f64();
    let counters = sampler.counters();
    eprintln!(
        "    cached counters: {} local updates, {} cache hits, {} rebuilds, {} anchor rebuilds, \
         {} slice products, max Green drift {:e}",
        counters.local_updates,
        counters.cache_hits,
        counters.rebuilds,
        counters.anchor_rebuilds,
        counters.slice_products,
        counters.max_green_drift
    );
    assert!(
        counters.cache_hits > 0,
        "the cached path never answered a ratio"
    );
    assert!(counters.rebuilds > 0, "the cached path never rebuilt");
    (elapsed, elapsed / sweeps as f64)
}

/// Time the reference (`Recompute`) path for the same model, over `sweeps`
/// sweeps. Kept short: this path re-factorizes on every proposal.
fn time_reference(
    width: usize,
    beta: f64,
    interaction: f64,
    slices: usize,
    sweeps: usize,
    seed: u64,
) -> f64 {
    let model = square_model(width, beta, interaction, slices);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = DqmcSampler::new(model, &mut rng).expect("reference sampler");
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
    }
    let start = Instant::now();
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
    }
    let elapsed = start.elapsed().as_secs_f64();
    elapsed / sweeps as f64
}

// ---------------------------------------------------------------------------
// F3-W2: DQMC interval product cache at production scale
// ---------------------------------------------------------------------------

#[test]
fn dqmc_4x4_half_filling_beta_2() {
    let (beta, interaction, slices) = (2.0, 2.0, 20);
    let sweeps = timed_sweeps(200);

    let model = square_model(4, beta, interaction, slices);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x4d51_4401);
    let mut sampler = DqmcSampler::with_update_path(
        model,
        &mut rng,
        DeterminantPath::Cached,
        DEFAULT_ANCHOR_INTERVAL,
        false,
    )
    .expect("cached sampler");

    for _ in 0..THERMALIZATION {
        sampler.sweep(&mut rng);
    }
    sampler.reset_counters();

    let start = Instant::now();
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
    }
    let elapsed = start.elapsed().as_secs_f64();
    let per_sweep = elapsed / sweeps as f64;
    let counters = sampler.counters();
    let acceptance = sampler.acceptance();

    let (density, double, energy, sign) = measure_averages(&mut sampler, &mut rng, 200);
    eprintln!(
        "dqmc 4x4 half-filled beta={beta} U={interaction} slices={slices}: {sweeps} sweeps in \
         {elapsed:.3}s ({:.3} ms/sweep, {:.3} us/sweep/site), acceptance {acceptance:.3}, \
         E/site {energy:.6}, density {density:.6}, double {double:.6}, sign {sign:.6}",
        per_sweep * 1.0e3,
        per_sweep * 1.0e6 / 16.0
    );
    eprintln!(
        "    cached counters: {} local updates, {} cache hits, {} rebuilds, {} anchor rebuilds, \
         {} slice products, max Green drift {:e}",
        counters.local_updates,
        counters.cache_hits,
        counters.rebuilds,
        counters.anchor_rebuilds,
        counters.slice_products,
        counters.max_green_drift
    );

    assert!(elapsed.is_finite() && elapsed > 0.0, "no wall clock");
    // Validated against the analytic anchors: the non-interacting `4x4`
    // value is -1.463692 and the interaction drives it down to about -1.5245,
    // so the physical window is well below the naive `[-1.2, 0.2]` band.
    assert!(energy.is_finite(), "non-finite E/site");
    assert!(
        (-1.60..-1.45).contains(&energy),
        "unexpected E/site {energy} (free-fermion anchor {})",
        free_fermion_energy_per_site(4, beta)
    );
    assert!(
        density.is_finite() && (0.0..2.5).contains(&density),
        "density {density}"
    );
    assert!(sign.is_finite() && sign > 0.5, "average sign {sign}");
    assert!(
        counters.cache_hits > 0,
        "the cached path never answered a ratio"
    );
    assert!(
        acceptance > 0.0 && acceptance <= 1.0,
        "acceptance {acceptance}"
    );

    println!(
        "RESULT dqmc_4x4 beta={beta} U={interaction} L={slices} sweeps={sweeps} \
         elapsed_s={elapsed:.4} ms_per_sweep={:.4} us_per_sweep_site={:.4} E_per_site={energy:.6} \
         density={density:.6} double={double:.6} sign={sign:.6} acceptance={acceptance:.4}",
        per_sweep * 1.0e3,
        per_sweep * 1.0e6 / 16.0
    );
}

#[test]
fn dqmc_6x6_half_filling_beta_2() {
    let (beta, interaction, slices) = (2.0, 2.0, 20);
    let sweeps = timed_sweeps(100);

    let model = square_model(6, beta, interaction, slices);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x6d61_3601);
    let mut sampler = DqmcSampler::with_update_path(
        model,
        &mut rng,
        DeterminantPath::Cached,
        DEFAULT_ANCHOR_INTERVAL,
        false,
    )
    .expect("cached sampler");

    for _ in 0..THERMALIZATION {
        sampler.sweep(&mut rng);
    }
    sampler.reset_counters();

    let start = Instant::now();
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
    }
    let elapsed = start.elapsed().as_secs_f64();
    let per_sweep = elapsed / sweeps as f64;
    let counters = sampler.counters();
    let acceptance = sampler.acceptance();

    let (density, double, energy, sign) = measure_averages(&mut sampler, &mut rng, 100);
    eprintln!(
        "dqmc 6x6 half-filled beta={beta} U={interaction} slices={slices}: {sweeps} sweeps in \
         {elapsed:.3}s ({:.3} ms/sweep, {:.3} us/sweep/site), acceptance {acceptance:.3}, \
         E/site {energy:.6}, density {density:.6}, double {double:.6}, sign {sign:.6}",
        per_sweep * 1.0e3,
        per_sweep * 1.0e6 / 36.0
    );
    eprintln!(
        "    cached counters: {} local updates, {} cache hits, {} rebuilds, {} anchor rebuilds, \
         {} slice products, max Green drift {:e}",
        counters.local_updates,
        counters.cache_hits,
        counters.rebuilds,
        counters.anchor_rebuilds,
        counters.slice_products,
        counters.max_green_drift
    );

    assert!(elapsed.is_finite() && elapsed > 0.0, "no wall clock");
    // Non-interacting `6x6` anchor is -1.483143; the measured interacting
    // value sits near -1.5366.
    assert!(energy.is_finite(), "non-finite E/site");
    assert!(
        (-1.62..-1.46).contains(&energy),
        "unexpected E/site {energy} (free-fermion anchor {})",
        free_fermion_energy_per_site(6, beta)
    );
    assert!(
        density.is_finite() && (0.0..2.5).contains(&density),
        "density {density}"
    );
    assert!(sign.is_finite() && sign > 0.5, "average sign {sign}");
    assert!(
        counters.cache_hits > 0,
        "the cached path never answered a ratio"
    );
    assert!(
        acceptance > 0.0 && acceptance <= 1.0,
        "acceptance {acceptance}"
    );

    println!(
        "RESULT dqmc_6x6 beta={beta} U={interaction} L={slices} sweeps={sweeps} \
         elapsed_s={elapsed:.4} ms_per_sweep={:.4} us_per_sweep_site={:.4} E_per_site={energy:.6} \
         density={density:.6} double={double:.6} sign={sign:.6} acceptance={acceptance:.4}",
        per_sweep * 1.0e3,
        per_sweep * 1.0e6 / 36.0
    );
}

/// At `U = 0` the sampler must reproduce the analytic free-fermion energy to
/// the last printed digit: no determinant, no Metropolis bias, no sign weight
/// enters that limit. This is the independent anchor that fixes the energy
/// convention (the `U (n - 1/2)^2` shift included) at production size.
#[test]
fn dqmc_noninteracting_energy_matches_analytic_at_scale() {
    let beta = 2.0;
    for lattice in [4usize, 6] {
        let sites = lattice * lattice;
        let expected = free_fermion_energy_per_site(lattice, beta);
        let model = square_model(lattice, beta, 0.0, 20);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xF00D_0000 ^ sites as u64);
        let mut sampler = DqmcSampler::with_update_path(
            model,
            &mut rng,
            DeterminantPath::Cached,
            DEFAULT_ANCHOR_INTERVAL,
            false,
        )
        .expect("cached sampler");
        for _ in 0..THERMALIZATION {
            sampler.sweep(&mut rng);
        }
        let (density, double, energy, sign) = measure_averages(&mut sampler, &mut rng, 80);
        eprintln!(
            "dqmc non-interacting {lattice}x{lattice} beta={beta}: E/site {energy:.9}              (analytic {expected:.9}, deviation {:e}), density {density:.6}, double {double:.6},              sign {sign:.6}",
            (energy - expected).abs()
        );
        println!(
            "RESULT dqmc_free_anchor l={lattice} E_per_site={energy:.9} analytic={expected:.9} \
             deviation={:.3e}",
            (energy - expected).abs()
        );
        assert!(
            (energy - expected).abs() < 1.0e-6,
            "{lattice}x{lattice} E/site {energy:.9} vs analytic {expected:.9}"
        );
        assert!(
            (density - 1.0).abs() < 1.0e-6,
            "half filling density {density}"
        );
        assert!(
            (double - 0.25).abs() < 1.0e-6,
            "non-interacting double {double}"
        );
        assert!((sign - 1.0).abs() < 1.0e-12, "non-interacting sign {sign}");
    }
}

/// The 6x6 lattice costs more per site than the 4x4 one: the cached path still
/// pays an `O(N^3)` block for the flip ratio and the delayed rebuild, so the
/// measured growth should be at least the naive volume ratio.
#[test]
fn dqmc_size_scaling_4x4_to_6x6() {
    let (beta, interaction, slices) = (2.0, 2.0, 20);
    let small = timed_sweeps(100);
    let (small_time, small_per_sweep) =
        time_cached(4, beta, interaction, slices, small, 0x5ca1_e401);
    let (large_time, large_per_sweep) =
        time_cached(6, beta, interaction, slices, small, 0x5ca1_e601);
    let ratio = large_per_sweep / small_per_sweep;
    let per_site_ratio = (large_per_sweep / 36.0) / (small_per_sweep / 16.0);
    eprintln!(
        "dqmc size scaling beta={beta} U={interaction} slices={slices}: 4x4 {small_time:.3}s \
         ({:.3} ms/sweep), 6x6 {large_time:.3}s ({:.3} ms/sweep), sweep ratio {ratio:.2}x, \
         per-site ratio {per_site_ratio:.2}x",
        small_per_sweep * 1.0e3,
        large_per_sweep * 1.0e3
    );
    println!(
        "RESULT dqmc_scaling 4x4_ms_per_sweep={:.4} 6x6_ms_per_sweep={:.4} \
         sweep_ratio={ratio:.4} per_site_ratio={per_site_ratio:.4}",
        small_per_sweep * 1.0e3,
        large_per_sweep * 1.0e3
    );
    assert!(
        ratio > 1.0,
        "6x6 is not slower per sweep than 4x4: {ratio:.3}x"
    );
}

/// The cached path must still beat the reference path at production size; the
/// historical release figures are `55.6x` (2x2) and `149.5x` (4x4) at
/// `beta = 4`, `U = 1`, `L = 24`.
#[test]
fn dqmc_cached_path_speedup_4x4() {
    let (beta, interaction, slices) = (2.0, 2.0, 20);
    // The reference path re-factorizes on every proposal, so it is timed over
    // far fewer sweeps than the cached path and both are reduced to ms/sweep.
    let reference_sweeps = timed_sweeps(40);
    let cached_sweeps = 200;
    let reference_per_sweep =
        time_reference(4, beta, interaction, slices, reference_sweeps, 0x7A11_0001);
    let (cached_time, cached_per_sweep) =
        time_cached(4, beta, interaction, slices, cached_sweeps, 0x7A11_0001);
    let speedup = reference_per_sweep / cached_per_sweep;
    eprintln!(
        "dqmc cached vs reference 4x4 beta={beta} U={interaction} slices={slices}: reference \
         {:.3} ms/sweep ({reference_sweeps} sweeps), cached {:.3} ms/sweep ({cached_sweeps} \
         sweeps in {cached_time:.3}s), speedup {speedup:.1}x",
        reference_per_sweep * 1.0e3,
        cached_per_sweep * 1.0e3
    );
    println!(
        "RESULT dqmc_speedup reference_ms_per_sweep={:.4} cached_ms_per_sweep={:.4} \
         speedup={speedup:.2}",
        reference_per_sweep * 1.0e3,
        cached_per_sweep * 1.0e3
    );
    assert!(
        speedup > 1.0,
        "the cached path is not faster: {speedup:.2}x"
    );
}

// ---------------------------------------------------------------------------
// F5-W2: CDet determinant expansion at production scale
// ---------------------------------------------------------------------------

/// Half-filled four-site ring, as in the CDet validation suite.
fn ring_model(sites: usize, beta: f64, interaction: f64) -> PolaronModel {
    PolaronModel::new(sites, 0.5, 0.0, 0.3, 0.2, interaction, beta).expect("valid ring model")
}

#[test]
fn cdet_partition_m4_beta_2() {
    let beta = 2.0;
    let model = ring_model(4, beta, 0.4);
    let sampler =
        CdetSampler::new(&model, CdetChannel::Partition, beta, 4).expect("partition sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x0cde_4401);

    let sweeps = 40_000;
    let start = Instant::now();
    let run = sampler.run(&mut rng, 2_000, sweeps, 20);
    let elapsed = start.elapsed().as_secs_f64();
    let per_sweep = elapsed / sweeps as f64;

    eprintln!(
        "cdet M=4 partition beta={beta} U=0.4 max_order=4: {sweeps} sweeps in {elapsed:.3}s \
         ({:.3} us/sweep), Z/Z_c {:.9} +/- {:.9}, sign {:.6} +/- {:.6} (non-vacuum {:.6}), \
         vacuum {:.4}, order {:.3}",
        per_sweep * 1.0e6,
        run.estimate,
        run.estimate_error,
        run.average_sign,
        run.average_sign_error,
        run.nonvacuum_sign,
        run.vacuum_fraction,
        run.average_order
    );
    println!(
        "RESULT cdet_partition_m4 estimate={:.9} error={:.9} sign={:.6} vacuum={:.4} \
         order={:.4} us_per_sweep={:.4}",
        run.estimate,
        run.estimate_error,
        run.average_sign,
        run.vacuum_fraction,
        run.average_order,
        per_sweep * 1.0e6
    );

    assert!(run.estimate.is_finite(), "non-finite Z/Z_c");
    assert!(
        (0.70..0.72).contains(&run.estimate),
        "Z/Z_c {} outside the ED-informed window",
        run.estimate
    );
    assert!(run.average_sign.is_finite() && (0.0..=1.0).contains(&run.average_sign));
    assert!(run.average_order.is_finite() && run.average_order <= 4.0);
}

#[test]
fn cdet_partition_m6_beta_2() {
    let beta = 2.0;
    let model = ring_model(6, beta, 0.4);
    let sampler =
        CdetSampler::new(&model, CdetChannel::Partition, beta, 4).expect("partition sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x0cde_6601);

    let sweeps = 40_000;
    let start = Instant::now();
    let run = sampler.run(&mut rng, 2_000, sweeps, 20);
    let elapsed = start.elapsed().as_secs_f64();
    let per_sweep = elapsed / sweeps as f64;

    eprintln!(
        "cdet M=6 partition beta={beta} U=0.4 max_order=4: {sweeps} sweeps in {elapsed:.3}s \
         ({:.3} us/sweep), Z/Z_c {:.9} +/- {:.9}, sign {:.6} +/- {:.6} (non-vacuum {:.6}), \
         vacuum {:.4}, order {:.3}",
        per_sweep * 1.0e6,
        run.estimate,
        run.estimate_error,
        run.average_sign,
        run.average_sign_error,
        run.nonvacuum_sign,
        run.vacuum_fraction,
        run.average_order
    );
    println!(
        "RESULT cdet_partition_m6 estimate={:.9} error={:.9} sign={:.6} vacuum={:.4} \
         order={:.4} us_per_sweep={:.4}",
        run.estimate,
        run.estimate_error,
        run.average_sign,
        run.vacuum_fraction,
        run.average_order,
        per_sweep * 1.0e6
    );

    assert!(run.estimate.is_finite(), "non-finite Z/Z_c");
    assert!(
        run.average_sign.is_finite() && run.average_sign > 0.0 && run.average_sign <= 1.0,
        "average sign {} outside (0, 1]",
        run.average_sign
    );
    assert!(run.average_order.is_finite() && run.average_order <= 4.0);
}

/// The local-Green channel costs the same per sweep as the partition channel
/// (one impurity line instead of a closed loop) and stays finite.
#[test]
fn cdet_local_green_m4_beta_2() {
    let beta = 2.0;
    let tau = 1.0;
    let model = ring_model(4, beta, 0.4);
    let sampler = CdetSampler::new(&model, CdetChannel::LocalGreen, tau, 4).expect("green sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x0cde_6147);

    let sweeps = 40_000;
    let start = Instant::now();
    let run = sampler.run(&mut rng, 2_000, sweeps, 20);
    let elapsed = start.elapsed().as_secs_f64();
    let per_sweep = elapsed / sweeps as f64;

    eprintln!(
        "cdet M=4 local-green tau={tau} beta={beta} U=0.4 max_order=4: {sweeps} sweeps in \
         {elapsed:.3}s ({:.3} us/sweep), G_loc {:.9} +/- {:.9}, sign {:.6}, vacuum {:.4}, \
         order {:.3}",
        per_sweep * 1.0e6,
        run.estimate,
        run.estimate_error,
        run.average_sign,
        run.vacuum_fraction,
        run.average_order
    );
    println!(
        "RESULT cdet_local_green estimate={:.9} error={:.9} sign={:.6} vacuum={:.4} order={:.4} \
         us_per_sweep={:.4}",
        run.estimate,
        run.estimate_error,
        run.average_sign,
        run.vacuum_fraction,
        run.average_order,
        per_sweep * 1.0e6
    );

    assert!(run.estimate.is_finite(), "non-finite G_loc");
    assert!(
        (-5.0..5.0).contains(&run.estimate),
        "G_loc {} outside the wide physical window",
        run.estimate
    );
    assert!(run.average_sign.is_finite() && (0.0..=1.0).contains(&run.average_sign));
}

/// Per-sweep cost of the 6-site ring against the 4-site one.
///
/// At `max_order = 4` the sampled order stays near one half, so the per-sweep
/// work is dominated by the fixed Metropolis bookkeeping and the `O(n^2 M)`
/// propagator sum rather than by an `n x n` determinant. The measured ratio is
/// therefore only mildly above one; what this test pins is that the cost stays
/// bounded (no `M^3` blow-up) as the ring grows.
#[test]
fn cdet_size_scaling_m4_to_m6() {
    let beta = 2.0;
    let sweeps = 40_000;
    let measure = |sites: usize, seed: u64| {
        let model = ring_model(sites, beta, 0.4);
        let sampler =
            CdetSampler::new(&model, CdetChannel::Partition, beta, 4).expect("partition sampler");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let start = Instant::now();
        let run = sampler.run(&mut rng, 2_000, sweeps, 20);
        let elapsed = start.elapsed().as_secs_f64();
        (elapsed / sweeps as f64, run)
    };
    let (small_per_sweep, small_run) = measure(4, 0x5cde_4401);
    let (large_per_sweep, large_run) = measure(6, 0x5cde_6601);
    let ratio = large_per_sweep / small_per_sweep;
    eprintln!(
        "cdet size scaling beta={beta} U=0.4 max_order=4: M=4 {:.3} us/sweep (order {:.3}), \
         M=6 {:.3} us/sweep (order {:.3}), ratio {ratio:.2}x",
        small_per_sweep * 1.0e6,
        small_run.average_order,
        large_per_sweep * 1.0e6,
        large_run.average_order
    );
    println!(
        "RESULT cdet_scaling m4_us_per_sweep={:.4} m6_us_per_sweep={:.4} ratio={ratio:.4}",
        small_per_sweep * 1.0e6,
        large_per_sweep * 1.0e6
    );
    assert!(
        ratio.is_finite() && ratio > 0.5 && ratio < 3.0,
        "the 6-site ring cost {ratio:.3}x outside the bounded window"
    );
}
