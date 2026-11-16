//! Production-size throughput for the lattice layer (F1-W2 and F1-W3).
//!
//! The sibling benches (`worm_heisenberg_sweep`, `su_n_loop_sweep`) measure one
//! size each at validation scale. This bench sweeps the sizes the production
//! tests in `tests/scale_lattice_prod.rs` actually use, so the cost reported by
//! a release test run and the cost reported here can be compared directly.
//!
//! Two things are worth knowing when reading the numbers:
//!
//! * the worm sweep cost is proportional to the mean operator order
//!   `~ beta |<H>| ~ beta J N_b / 4`, i.e. it grows with the number of bonds,
//!   not with the number of sweeps; `closed_moves = 8 <n>` and
//!   `walk_steps = 2 <n>` are fixed at construction from that estimate;
//! * `beta` is held at 2 for the worm and at 1 (0.5 for SU(4)) for the loop,
//!   matching the production tests, so the sizes are compared at equal
//!   temperature rather than equal order.
//!
//! Throughput is reported in lattice sites per second. The sampler is warmed up
//! before timing: the operator list starts empty and has to reach its
//! equilibrium order before a sweep costs what it costs in production.

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::directed_loop::SuNLoopSampler;
use qmc_rs::lattice::worm::WormHeisenbergSampler;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Warm-up sweeps before timing. The order at `beta = 2` on 8x8 is `~130`, and
/// the string grows by a few operators per sweep, so a hundred sweeps is enough
/// to leave the transient without dominating the bench runtime.
const WARMUP: usize = 200;

fn worm_group(c: &mut Criterion) {
    let mut group = c.benchmark_group("lattice_prod/worm_heisenberg");
    for (width, height, sites) in [(4usize, 4usize, 16u64), (6, 6, 36), (8, 8, 64)] {
        let graph = CsrGraph::square(width, height, true).expect("periodic square");
        let mut sampler = WormHeisenbergSampler::new(graph, 1.0, 2.0).expect("sampler");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_1000 ^ sites);

        for _ in 0..WARMUP {
            sampler.sweep(&mut rng);
        }

        group.throughput(Throughput::Elements(sites));
        group.bench_function(format!("{width}x{height}_beta_2"), |b| {
            b.iter(|| sampler.sweep(black_box(&mut rng)));
        });
    }
    group.finish();
}

fn su_n_group(c: &mut Criterion) {
    let mut group = c.benchmark_group("lattice_prod/su_n_loop");
    // (width, height, periodic, colours, beta, sites)
    let cases = [
        (3usize, 3usize, false, 2usize, 1.0f64, 9u64),
        (4, 4, true, 3, 1.0, 16),
        (4, 4, true, 4, 0.5, 16),
    ];
    for (width, height, periodic, colors, beta, sites) in cases {
        let graph = CsrGraph::square(width, height, periodic).expect("square lattice");
        // N = 2 needs a bipartite graph, which is why the 3x3 case is open.
        let mut sampler = SuNLoopSampler::new(graph, colors, 1.0, beta).expect("sampler");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_2000 ^ sites ^ colors as u64);

        for _ in 0..WARMUP {
            sampler.sweep(&mut rng);
        }

        group.throughput(Throughput::Elements(sites));
        group.bench_function(
            format!("{width}x{height}_su{colors}_beta_{beta}"),
            |b| b.iter(|| sampler.sweep(black_box(&mut rng))),
        );
    }
    group.finish();
}

fn bench(c: &mut Criterion) {
    worm_group(c);
    su_n_group(c);
}

criterion_group!(benches, bench);
criterion_main!(benches);
