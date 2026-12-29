//! Throughput of the continuous-time CT-INT impurity sweep.
//!
//! Samples a two-level SIAM at `beta = 2`, `U = 1` with 32 proposals per
//! sweep (the configuration's own order grows to `~U beta (bath size)`), and
//! times one `sweep`. Reported throughput is in proposals per second, which is
//! the natural unit for a continuous-time sampler: the cost per proposal is
//! dominated by the rank-one determinant ratio.

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use qmc_rs::impurity::fermionic::{BathLevel, CtiSampler, SiamModel};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn bench(c: &mut Criterion) {
    let bath = vec![
        BathLevel::new(-0.5, 0.6).expect("bath level"),
        BathLevel::new(0.5, 0.6).expect("bath level"),
    ];
    let model = SiamModel::new(-0.5, 1.0, 2.0, bath).expect("model");
    let mut sampler = CtiSampler::new(model, 32).expect("sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_0005);

    let mut group = c.benchmark_group("ctint_siam_sweep");
    group.throughput(Throughput::Elements(32));
    group.bench_function("two_level_beta_2_U_1", |b| {
        b.iter(|| black_box(sampler.sweep(black_box(&mut rng))));
    });
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
