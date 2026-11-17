//! Throughput of the steady / post-measurement family at Phase-D scale.
//!
//! Four measurements, each in the unit its sampler charges for:
//!
//! * `inchworm_keldysh_solve` — one whole deterministic inchworm solve on the
//!   Keldysh contour, at two grid resolutions. This is the unit the solver
//!   charges for: the fixed-point iteration, not a single sweep.
//! * `weak_measurement_sweep` — one `WeakMeasurementHeisenberg::sweep` at the
//!   projective edge (`mu = 40`) and in the thermal limit (`mu = 0`).
//! * `nnn_triplet_sweep` — one `NonDiagonalPostMeasurementHeisenberg::sweep`
//!   of the sign-free next-nearest-neighbour triplet class.
//! * `energy_estimator` — one `energy()` read of the trace-state estimator,
//!   which sums `3 J <S^z_i S^z_j>` over every bond and is therefore cheap
//!   relative to the sweep.
//!
//! Run with `cargo bench -p qmc-rs --bench steady_d1`.

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::sse_heisenberg::{
    BondOutcome, NonDiagonalPostMeasurementHeisenberg, WeakMeasurementHeisenberg,
};
use qmc_rs::lattice::SseHeisenbergModel;
use qmc_rs::steady::inchworm_keldysh::{InchwormKeldysh, InchwormKeldyshConfig};
use qmc_rs::steady::keldysh::{BathLevel, KeldyshContour, KeldyshModel, KeldyshProbe};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn bath() -> Vec<BathLevel> {
    vec![BathLevel::new(-1.0, 0.8), BathLevel::new(1.0, 0.8)]
}

fn keldysh_model(interaction: f64) -> KeldyshModel {
    let contour = KeldyshContour::new(4.0, 5.0).expect("contour");
    KeldyshModel::new(-0.3, interaction, contour, &bath()).expect("model")
}

fn bench_inchworm(c: &mut Criterion) {
    let mut group = c.benchmark_group("inchworm_keldysh_solve");
    group.sample_size(10);
    for &steps in &[64_usize, 128] {
        let model = keldysh_model(0.2);
        let config = InchwormKeldyshConfig::new()
            .with_steps(steps)
            .with_rungs(1, false);
        let solver = InchwormKeldysh::new(&model, config).expect("solver");
        let origin = 0.75;
        let probe = KeldyshProbe::new(origin, vec![0.0, 0.3, 0.6]).expect("probe");
        group.throughput(Throughput::Elements(steps as u64));
        group.bench_with_input(
            criterion::BenchmarkId::from_parameter(steps),
            &steps,
            |bencher, _| {
                bencher.iter(|| {
                    let solution = solver.solve(black_box(&probe)).expect("solve");
                    black_box(solution.occupation());
                });
            },
        );
    }
    group.finish();
}

fn bench_post_measurement(c: &mut Criterion) {
    let mut group = c.benchmark_group("post_measurement_sweep");
    group.sample_size(20);
    let graph = CsrGraph::chain(6, true).expect("ring");

    for &mu in &[0.0_f64, 40.0] {
        let model = SseHeisenbergModel::new(graph.clone(), 1.0, 2.0, 128).expect("model");
        let bonds = vec![((0, 1), BondOutcome::Singlet)];
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
        let mut sampler =
            WeakMeasurementHeisenberg::new(model, bonds, mu, &mut rng).expect("sampler");
        group.bench_with_input(
            criterion::BenchmarkId::new("weak_mu", mu),
            &mu,
            |bencher, _| {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(12);
                bencher.iter(|| {
                    sampler.sweep(black_box(&mut rng));
                    black_box(sampler.energy());
                });
            },
        );
    }

    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 128).expect("model");
    let bonds = vec![((1, 3), BondOutcome::Triplet)];
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(13);
    let mut sampler =
        NonDiagonalPostMeasurementHeisenberg::new(model, bonds, &mut rng).expect("sampler");
    group.bench_function("nnn_triplet", |bencher| {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(14);
        bencher.iter(|| {
            sampler.sweep(black_box(&mut rng));
            black_box(sampler.energy());
        });
    });
    group.finish();
}

fn bench_energy_estimator(c: &mut Criterion) {
    let graph = CsrGraph::chain(6, true).expect("ring");
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 128).expect("model");
    let bonds = vec![((0, 1), BondOutcome::Singlet)];
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(21);
    let mut sampler =
        NonDiagonalPostMeasurementHeisenberg::new(model, bonds, &mut rng).expect("sampler");
    for _ in 0..400 {
        sampler.sweep(&mut rng);
    }
    let mut group = c.benchmark_group("energy_estimator");
    group.throughput(Throughput::Elements(1));
    group.bench_function("nnn_triplet_energy", |bencher| {
        bencher.iter(|| black_box(sampler.energy()));
    });
    group.finish();
}

fn bench(c: &mut Criterion) {
    bench_inchworm(c);
    bench_post_measurement(c);
    bench_energy_estimator(c);
}

criterion_group!(benches, bench);
criterion_main!(benches);
