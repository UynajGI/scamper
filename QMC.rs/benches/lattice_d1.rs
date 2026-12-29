//! Throughput anchors for the lattice wave-D1 packages.
//!
//! One `sweep` is one diagonal update (over the `M` time slots) plus one
//! deterministic-loop update (`SseHeisenbergSampler::sweep`); the worm benches
//! use `WormHeisenbergSampler::sweep`, which is a closed-sector Metropolis
//! sweep plus one worm walk in the open sector.
//!
//! Groups:
//!
//! - `lattice_d1_sse_scaling`: 4x4 / 8x8 / 16x16 periodic Heisenberg square at
//!   `beta = 2`, `J = 1`. Throughput is reported in lattice sites per second,
//!   so dividing by `width * height` gives sweeps per second.
//! - `lattice_d1_operator_storage`: the same 8x8 chain with the default
//!   `Vec<Operator>` string (16 bytes per slot) and with the compact `u32`
//!   encoding (4 bytes per slot). The two are bit-identical for a fixed seed,
//!   so any difference is pure storage traffic.
//! - `lattice_d1_loop_builder`: serial versus parallel deterministic-loop
//!   construction on 16x16. The parallel builder is a wall-clock switch only:
//!   the loop partition is identical, and at these sizes the fork-join cost
//!   can dominate (see `tests/lattice/sse_parallel_loop.rs`).
//! - `lattice_d1_worm_inhomogeneous`: the `K_{3,3}` complete-bipartite graph
//!   with power-law couplings `J = |x_i - x_j|^-alpha`, `alpha = 1, 2`. This is
//!   the F1-W6 benchmark shape: a bond table with a 5x and a 25x coupling
//!   spread, nine bonds, six sites.
//!
//! Every point is sized so the operator string cannot saturate: `M` is at
//! least twice the equilibrium order `beta * (J * N_b / 4 + |E|)`, which is
//! about 29 on 4x4, 110 on 8x8 and 563 on 16x16 at `beta = 2`.
//!
//! ```text
//! cargo bench -p qmc-rs --bench lattice_d1
//! ```

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use qmc_rs::graph::{CsrGraph, EdgeSpec};
use qmc_rs::lattice::sse_heisenberg::{SseHeisenbergModel, SseHeisenbergSampler};
use qmc_rs::lattice::worm::WormHeisenbergSampler;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Slots for 4x4: equilibrium order is about 29, so 96 leaves a 3x margin.
const SLOTS_4X4: usize = 96;
/// Slots for 8x8: equilibrium order is about 110.
const SLOTS_8X8: usize = 384;
/// Slots for 16x16: equilibrium order is about 563.
const SLOTS_16X16: usize = 1536;

fn square_sampler(
    width: usize,
    height: usize,
    slices: usize,
) -> (SseHeisenbergSampler, Xoshiro256PlusPlus) {
    let graph = CsrGraph::square(width, height, true).expect("periodic square");
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, slices).expect("model");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_d1be_0001);
    let sampler = SseHeisenbergSampler::new(model, &mut rng).expect("sampler");
    (sampler, rng)
}

/// The `K_{n,n}` complete bipartite graph with `A = {0..n}` at `x = i` and
/// `B = {n..2n}` at `x = j - n + 0.5`, couplings `J = |x_i - x_j|^-alpha`.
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

fn bench_sse_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("lattice_d1_sse_scaling");
    for (width, height, slices) in [
        (4usize, 4usize, SLOTS_4X4),
        (8, 8, SLOTS_8X8),
        (16, 16, SLOTS_16X16),
    ] {
        let sites = (width * height) as u64;
        let (mut sampler, mut rng) = square_sampler(width, height, slices);
        group.throughput(Throughput::Elements(sites));
        group.bench_function(format!("{width}x{height}_beta_2"), |b| {
            b.iter(|| sampler.sweep(black_box(&mut rng)));
        });
    }
    group.finish();
}

fn bench_operator_storage(c: &mut Criterion) {
    let mut group = c.benchmark_group("lattice_d1_operator_storage");
    group.throughput(Throughput::Elements(64));
    let (wide, mut rng) = square_sampler(8, 8, SLOTS_8X8);
    let mut wide = wide;
    let (compact, _) = square_sampler(8, 8, SLOTS_8X8);
    let mut compact = compact.with_compact_storage();
    assert!(compact.is_compact_storage());
    group.bench_function("8x8_wide_16_bytes", |b| {
        b.iter(|| wide.sweep(black_box(&mut rng)));
    });
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_d1be_0002);
    group.bench_function("8x8_compact_4_bytes", |b| {
        b.iter(|| compact.sweep(black_box(&mut rng)));
    });
    group.finish();
}

fn bench_loop_builder(c: &mut Criterion) {
    let mut group = c.benchmark_group("lattice_d1_loop_builder");
    group.throughput(Throughput::Elements(256));
    let (serial, mut rng) = square_sampler(16, 16, SLOTS_16X16);
    let mut serial = serial;
    let (parallel, mut rng_parallel) = square_sampler(16, 16, SLOTS_16X16);
    let mut parallel = parallel.with_parallel_loops(true);
    assert!(parallel.parallel_loops());
    group.bench_function("16x16_serial", |b| {
        b.iter(|| serial.sweep(black_box(&mut rng)));
    });
    group.bench_function("16x16_parallel", |b| {
        b.iter(|| parallel.sweep(black_box(&mut rng_parallel)));
    });
    group.finish();
}

fn bench_worm_inhomogeneous(c: &mut Criterion) {
    let mut group = c.benchmark_group("lattice_d1_worm_inhomogeneous");
    for alpha in [1.0_f64, 2.0_f64] {
        let (graph, couplings) = power_law_bipartite(3, alpha);
        let mut sampler =
            WormHeisenbergSampler::with_couplings(graph, couplings, 2.0).expect("sampler");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_d1be_0003);
        group.throughput(Throughput::Elements(6));
        group.bench_function(format!("k33_alpha_{alpha}"), |b| {
            b.iter(|| sampler.sweep(black_box(&mut rng)));
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_sse_scaling,
    bench_operator_storage,
    bench_loop_builder,
    bench_worm_inhomogeneous
);
criterion_main!(benches);
