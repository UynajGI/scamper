//! Throughput of the SU(N) continuous-time loop sweep.
//!
//! Samples the SU(3) antiferromagnet `H = J sum_b P_b` on a 4x4 periodic
//! square at `beta = 1` and times one `sweep` (order insert/delete plus the
//! weight-neutral loop relabelling). Reported throughput is in lattice sites
//! per second; the acceptance of the loop move is weight-one, so the cost per
//! sweep tracks the mean operator order rather than the number of colours.

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::directed_loop::SuNLoopSampler;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn bench(c: &mut Criterion) {
    let graph = CsrGraph::square(4, 4, true).expect("4x4 periodic square");
    let mut sampler = SuNLoopSampler::new(graph, 3, 1.0, 1.0).expect("sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_0003);

    let mut group = c.benchmark_group("su_n_loop_sweep");
    group.throughput(Throughput::Elements(16));
    group.bench_function("4x4_su3_beta_1", |b| {
        b.iter(|| sampler.sweep(black_box(&mut rng)));
    });
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
