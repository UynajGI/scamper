//! Throughput of the deterministic-loop SSE sweep.
//!
//! The benchmark samples a 4x4 periodic Heisenberg square at `beta = 2` with
//! `M = 64` time slices and times one `sweep`, i.e. one diagonal update
//! followed by one loop update (`SseHeisenbergSampler::sweep`). Reported
//! throughput is in lattice sites per second.

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::sse_heisenberg::{SseHeisenbergModel, SseHeisenbergSampler};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn bench(c: &mut Criterion) {
    let graph = CsrGraph::square(4, 4, true).expect("4x4 periodic square");
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 64).expect("model");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_0001);
    let mut sampler = SseHeisenbergSampler::new(model, &mut rng).expect("sampler");

    let mut group = c.benchmark_group("sse_heisenberg_sweep");
    group.throughput(Throughput::Elements(16));
    group.bench_function("4x4_beta_2_slices_64", |b| {
        b.iter(|| sampler.sweep(black_box(&mut rng)));
    });
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
