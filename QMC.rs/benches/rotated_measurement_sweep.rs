//! Throughput of the rotated-basis post-measurement sweep.
//!
//! Measures a single nearest-neighbour singlet bond `(0, 1)` on a 4x4
//! periodic Heisenberg square at `beta = 2` with `M = 64` slices and times one
//! `sweep` of the gauge sampler. Reported throughput is in lattice sites per
//! second.

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::sse_heisenberg::post_measurement::BondOperator;
use qmc_rs::lattice::sse_heisenberg::{RotatedPostMeasurementHeisenberg, SseHeisenbergModel};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn bench(c: &mut Criterion) {
    let graph = CsrGraph::square(4, 4, true).expect("4x4 periodic square");
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 64).expect("model");
    let measured = vec![((0usize, 1usize), vec![BondOperator::singlet()])];
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_0004);
    let mut sampler =
        RotatedPostMeasurementHeisenberg::new(model, measured, &mut rng).expect("sampler");

    let mut group = c.benchmark_group("rotated_measurement_sweep");
    group.throughput(Throughput::Elements(16));
    group.bench_function("4x4_beta_2_slices_64_one_singlet", |b| {
        b.iter(|| sampler.sweep(black_box(&mut rng)));
    });
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
