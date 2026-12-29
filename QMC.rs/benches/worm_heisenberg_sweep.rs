//! Throughput of the continuous-time Heisenberg worm sweep.
//!
//! Samples a 6x6 periodic Heisenberg square at `beta = 2` and times one
//! `sweep` (insert / delete / move / spin-flip moves of the operator-list
//! worm). Reported throughput is in lattice sites per second.

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::worm::WormHeisenbergSampler;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn bench(c: &mut Criterion) {
    let graph = CsrGraph::square(6, 6, true).expect("6x6 periodic square");
    let mut sampler = WormHeisenbergSampler::new(graph, 1.0, 2.0).expect("sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_0002);

    let mut group = c.benchmark_group("worm_heisenberg_sweep");
    group.throughput(Throughput::Elements(36));
    group.bench_function("6x6_beta_2", |b| {
        b.iter(|| sampler.sweep(black_box(&mut rng)));
    });
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
