//! Throughput benchmarks of the diagrammatic (DiagMC) self-energy path.
//!
//! This target needs `[[bench]] name = "impurity_diag_d1" harness = false` in
//! `QMC.rs/Cargo.toml`; without that entry Cargo compiles this file with the
//! libtest harness, which ignores `criterion_main!` and runs zero benchmarks.
//! The `cfg_attr` below keeps that compile free of dead-code warnings so
//! `cargo clippy --all-targets -D warnings` stays clean in either mode.
//!
//! Three groups are timed:
//!
//! * `ctint_sign_sweep` -- one CT-INT sweep at the sign-problem point of
//!   `tests/scale_sign_prod.rs` (`beta = 8`, `U = 0.25`), run with the
//!   per-update factorization (`interval 1`) and the production stabilization
//!   interval (`interval 128`), so the ratio of the two is the price of the
//!   schedule that keeps the determinant inverse stable;
//! * `diagmc_sweep` -- one Metropolis sweep of `TopologySampler` on the
//!   single-site Holstein model at `max_order` 2, 4 and 6, i.e. the cost of the
//!   update kernel as the word space grows;
//! * `diagmc_exact_order` -- the exact enumeration of the word space at orders
//!   1, 2 and 3, the reference the sampler's order distribution is checked
//!   against (orders above three are not enumerable and the exact entry points
//!   return zero there, so the group stops at three);
//! * `diagmc_self_energy` -- `expressible_self_energy`, the tadpole plus the
//!   irreducible word sum, at the three lowest Matsubara frequencies.
//!
//! The release scale test `tests/scale_diagmc_prod.rs` reports ms per sweep for
//! the same update kernel including the per-run diagnostics; this target times
//! one sweep in isolation so criterion can separate the two.

#![cfg_attr(test, allow(dead_code))]

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use qmc_rs::diagrammatic::diagmc::{
    exact_absolute_order_weight, expressible_self_energy, TopologySampler,
};
use qmc_rs::diagrammatic::HolsteinModel;
use qmc_rs::impurity::{CtiSampler, SiamModel};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// `beta = 4`, `Omega = 1`, `epsilon = 0`, and the coupling under test.
fn holstein(coupling: f64) -> HolsteinModel {
    HolsteinModel::new(0.0, 1.0, coupling, 4.0).expect("valid Holstein model")
}

/// One CT-INT sweep at the sign-problem point, production vs per-update
/// factorization.
fn ctint_sign_sweep(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("ctint_sign_sweep");
    let proposals = 16;
    group.throughput(Throughput::Elements(1));
    group.sample_size(30);
    for interval in [1_u64, 128] {
        // Half-filled atomic impurity with an empty bath: the model of
        // `tests/scale_sign_prod.rs`, whose `<sign>` at `beta U = 2` is 0.1218.
        let model = SiamModel::new(0.0, 0.25, 8.0, Vec::new()).expect("valid impurity model");
        let mut sampler = CtiSampler::new(model, proposals)
            .expect("valid sampler")
            .with_stabilization_interval(interval)
            .expect("a non-zero interval");
        group.bench_function(format!("interval_{interval}"), |bencher| {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5EA6_0000);
            bencher.iter(|| sampler.sweep(black_box(&mut rng)));
        });
    }
    group.finish();
}

/// One sweep of the topology sampler at each order cutoff.
fn sampler_sweep(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("diagmc_sweep");
    let sweeps = 64_usize;
    group.throughput(Throughput::Elements(sweeps as u64));
    group.sample_size(30);
    for max_order in [2_usize, 4, 6] {
        let model = holstein(0.5);
        let sampler = TopologySampler::new(&model, 1, 20, max_order).expect("valid sampler");
        group.bench_function(format!("max_order_{max_order}"), |bencher| {
            bencher.iter(|| {
                // A fresh seed per iteration keeps every timed run identical, so
                // the measurement is the cost of the kernel, not of the walk.
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x005E_EDD1);
                sampler.run(0, black_box(sweeps), &mut rng)
            });
        });
    }
    group.finish();
}

/// The exact word-space enumeration at the orders where it exists.
fn exact_order_enumeration(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("diagmc_exact_order");
    group.sample_size(20);
    let cutoff = 8_i64;
    let model = holstein(0.5);
    for order in [1_usize, 2, 3] {
        // One element per bosonic index tuple: (2 cutoff + 1)^order.
        let tuples = (2 * cutoff as u64 + 1).pow(order as u32);
        group.throughput(Throughput::Elements(tuples));
        group.bench_function(format!("order_{order}"), |bencher| {
            bencher.iter(|| exact_absolute_order_weight(&model, black_box(0), order, cutoff));
        });
    }
    group.finish();
}

/// The tadpole plus the irreducible word sum, at three Matsubara frequencies.
fn self_energy(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("diagmc_self_energy");
    group.sample_size(20);
    let cutoff = 12_i64;
    let max_order = 3_usize;
    let model = holstein(0.3);
    for frequency in 0..3 {
        group.bench_function(format!("frequency_{frequency}"), |bencher| {
            bencher
                .iter(|| expressible_self_energy(&model, black_box(frequency), max_order, cutoff));
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    ctint_sign_sweep,
    sampler_sweep,
    exact_order_enumeration,
    self_energy
);
criterion_main!(benches);
