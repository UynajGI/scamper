//! Sweep throughput of the two fermion samplers that back the F3-W2 and F5-W2
//! production claims.
//!
//! Both groups time one *sweep*, the natural unit of work:
//!
//! * `dqmc_4x4_sweep` -- one sweep of the Hubbard DQMC sampler on a `4x4`
//!   periodic lattice at half filling (`beta = 2`, `U = 2`, `L = 20` Trotter
//!   slices) through the opt-in interval product cache. One sweep attempts every
//!   HS field once, so the throughput is reported in field proposals; the
//!   cached path answers each ratio from slice matrices plus checkpoints
//!   instead of re-factorizing, which is what the `55.6x` / `149.5x` release
//!   speedups in `VALIDATION.md` measure against the reference path.
//! * `cdet_partition_m4_sweep` -- one sweep of the CDet Metropolis sampler on
//!   the four-site polaron ring (`beta = 2`, `U = 0.4`, `max_order = 4`) in the
//!   partition channel. One sweep is one insertion / deletion / displacement
//!   attempt, so the throughput is reported in attempts.
//!
//! Anchor coordinates (`beta`, `U`, `slices`, `max_order`) match
//! `tests/scale_fermion_prod.rs`, so a bench number and a test number describe
//! the same configuration.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use qmc_rs::capabilities::determinant::DeterminantPath;
use qmc_rs::diagrammatic::cdet::{CdetChannel, CdetSampler, PolaronModel};
use qmc_rs::fermion::dqmc::{DqmcSampler, DEFAULT_ANCHOR_INTERVAL};
use qmc_rs::fermion::HubbardModel;
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// One DQMC sweep: time every HS field once through the cached product path.
fn dqmc_sweep(c: &mut Criterion) {
    const SITES: usize = 16;
    let model = HubbardModel::new(
        CsrGraph::square(4, 4, true).expect("4x4 periodic square"),
        1.0,
        2.0,
        0.0,
        2.0,
        20,
    )
    .expect("valid Hubbard model");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x4d51_4401);
    let mut sampler = DqmcSampler::with_update_path(
        model,
        &mut rng,
        DeterminantPath::Cached,
        DEFAULT_ANCHOR_INTERVAL,
        false,
    )
    .expect("cached sampler");
    // Warm up the cache so the benchmark times the steady state, not the
    // initial random field draw.
    for _ in 0..40 {
        sampler.sweep(&mut rng);
    }

    let mut group = c.benchmark_group("dqmc_4x4_sweep");
    group.throughput(Throughput::Elements(SITES as u64));
    group.bench_function("half_filled_beta_2_U_2_L_20_cached", |b| {
        b.iter(|| black_box(sampler.sweep(black_box(&mut rng))));
    });
    group.finish();
}

/// One CDet sweep: a single insertion / deletion / displacement attempt on the
/// four-site ring in the partition channel.
fn cdet_sweep(c: &mut Criterion) {
    let model = PolaronModel::new(4, 0.5, 0.0, 0.3, 0.2, 0.4, 2.0).expect("valid ring model");
    let sampler =
        CdetSampler::new(&model, CdetChannel::Partition, 2.0, 4).expect("partition sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x0cde_4401);

    let mut group = c.benchmark_group("cdet_partition_m4_sweep");
    group.throughput(Throughput::Elements(1));
    group.bench_function("beta_2_U_0_4_max_order_4", |b| {
        b.iter(|| {
            let run = sampler.run(black_box(&mut rng), 0, 1, 1);
            black_box(run.estimate)
        });
    });
    group.finish();
}

criterion_group!(benches, dqmc_sweep, cdet_sweep);
criterion_main!(benches);
