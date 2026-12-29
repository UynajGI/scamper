//! Release-mode scale smoke tests.
//!
//! These tests exist to show that the samplers run at a size where a
//! user would actually use them, not to assert a wall-clock budget (CI
//! machines vary far too much for that). They are compiled to an empty test
//! target in debug builds (`#![cfg(not(debug_assertions))]`) so that the
//! workspace test count and the ignored-test count stay stable; run them with
//! `cargo test --release -p qmc-rs --test scale_smoke -- --nocapture`.
//!
//! Each test prints its wall clock and the physical quantity it checked, so a
//! release run doubles as a coarse performance record.

use std::time::Instant;

use qmc_rs::graph::CsrGraph;
use qmc_rs::impurity::fermionic::{BathLevel, CtiSampler, SiamModel};
use qmc_rs::lattice::directed_loop::SuNLoopSampler;
use qmc_rs::lattice::sse_heisenberg::{SseHeisenbergModel, SseHeisenbergSampler};
use qmc_rs::lattice::worm::WormHeisenbergSampler;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Sweeps per smoke run. The default keeps the release smoke below a second;
/// raise it with `SMOKE_SWEEPS=5000` when you want a better-converged number.
fn sweeps() -> usize {
    std::env::var("SMOKE_SWEEPS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(200)
}

fn seed() -> Xoshiro256PlusPlus {
    Xoshiro256PlusPlus::seed_from_u64(0x5eed_5ca1e)
}

#[test]
fn sse_heisenberg_8x8_sweeps_at_beta_2() {
    let graph = CsrGraph::square(8, 8, true).expect("8x8 periodic square");
    // `M` must exceed the typical operator order `beta J N_b / 4 = 64`,
    // otherwise the string saturates and the energy estimator is biased.
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 256).expect("model");
    let mut rng = seed();
    let mut sampler = SseHeisenbergSampler::new(model, &mut rng).expect("sampler");

    // Thermalise before timing: the operator string starts empty, and at
    // `M = 256` the diagonal update needs a few hundred sweeps to reach the
    // equilibrium order `~ beta |<H>| ~ 150`.
    for _ in 0..400 {
        sampler.sweep(&mut rng);
    }
    let sweeps = sweeps();
    let start = Instant::now();
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
    }
    let elapsed = start.elapsed();
    let energy = sampler.energy();
    let per_site = energy / 64.0;
    eprintln!("sse_heisenberg 8x8 beta=2 slices=256: {sweeps} sweeps in {elapsed:?}, E/site = {per_site:.6}");
    assert!(per_site.is_finite());
    assert!(
        (-1.2..-0.1).contains(&per_site),
        "unexpected energy per site {per_site}"
    );
}

#[test]
fn worm_heisenberg_6x6_sweeps_at_beta_2() {
    let graph = CsrGraph::square(6, 6, true).expect("6x6 periodic square");
    let mut sampler = WormHeisenbergSampler::new(graph, 1.0, 2.0).expect("sampler");
    let mut rng = seed();

    let start = Instant::now();
    for _ in 0..500 {
        sampler.sweep(&mut rng);
    }
    let elapsed = start.elapsed();
    let per_site = sampler.energy() / 36.0;
    eprintln!("worm_heisenberg 6x6 beta=2: 500 sweeps in {elapsed:?}, E/site = {per_site:.6}");
    assert!(per_site.is_finite());
    assert!(
        (-1.2..-0.1).contains(&per_site),
        "unexpected energy per site {per_site}"
    );
}

#[test]
fn su_n_loop_su3_4x4_sweeps() {
    let graph = CsrGraph::square(4, 4, true).expect("4x4 periodic square");
    let mut sampler = SuNLoopSampler::new(graph, 3, 1.0, 1.0).expect("sampler");
    let mut rng = seed();

    let start = Instant::now();
    for _ in 0..200 {
        sampler.sweep(&mut rng);
    }
    let elapsed = start.elapsed();
    let per_site = sampler.energy() / 16.0;
    let order = sampler.mean_order();
    eprintln!(
        "su_n_loop 4x4 SU(3) beta=1: 200 sweeps in {elapsed:?}, E/site = {per_site:.6}, mean order = {order:.3}"
    );
    assert!(per_site.is_finite());
    assert!(
        (-3.0..1.0).contains(&per_site),
        "unexpected E/site {per_site}"
    );
    assert!(order > 0.0 && order.is_finite());
}

#[test]
fn ctint_siam_sweeps_at_beta_2() {
    let bath = vec![
        BathLevel::new(-0.5, 0.6).expect("bath level"),
        BathLevel::new(0.5, 0.6).expect("bath level"),
    ];
    let model = SiamModel::new(-0.5, 1.0, 2.0, bath).expect("model");
    let mut sampler = CtiSampler::new(model, 32).expect("sampler");
    let mut rng = seed();

    let start = Instant::now();
    for _ in 0..200 {
        let _report = sampler.sweep(&mut rng);
    }
    let elapsed = start.elapsed();
    let order = sampler.order();
    assert!(order < 10_000, "unexpected expansion order {order}");
    assert!(sampler.sign().is_finite());
    eprintln!("ctint_siam two-level beta=2 U=1: 200 sweeps x 32 proposals in {elapsed:?}");
    assert!(elapsed.as_secs() < 300, "smoke run took {elapsed:?}");
}
