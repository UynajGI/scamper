//! Throughput of the series-resummation estimators (`F5-W4`).
//!
//! Three measurements, each in the unit the estimator charges for:
//!
//! * `pade_build` — one diagonal Pade solve of a series of the given length,
//!   which is a linear system in `n + m` unknowns.
//! * `pade_evaluate` — one evaluation of a fitted approximant, which is a
//!   single rational-function read.
//! * `borel_evaluate` — one Borel-Pade evaluation, i.e. a Pade read inside a
//!   Gauss-Laguerre quadrature of the given order.
//!
//! Run with `cargo bench -p qmc-rs --bench resummation_d1`.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use qmc_rs::analysis::resummation::{BorelPade, Series};

fn exponential(terms: usize) -> Vec<f64> {
    let mut factorial = 1.0_f64;
    (0..terms)
        .map(|n| {
            if n > 0 {
                factorial *= n as f64;
            }
            1.0 / factorial
        })
        .collect()
}

fn alternating_euler(terms: usize) -> Vec<f64> {
    let mut factorial = 1.0_f64;
    (0..terms)
        .map(|n| {
            if n > 0 {
                factorial *= n as f64;
            }
            if n % 2 == 0 {
                factorial
            } else {
                -factorial
            }
        })
        .collect()
}

fn bench_pade(c: &mut Criterion) {
    let mut group = c.benchmark_group("pade");
    for &terms in &[12_usize, 16, 20] {
        let coefficients = exponential(terms);
        let order = (terms / 2).saturating_sub(1).max(1);
        let series = Series::new(coefficients).expect("series");
        group.throughput(Throughput::Elements(terms as u64));
        group.bench_with_input(BenchmarkId::new("build", terms), &terms, |bencher, _| {
            bencher.iter(|| {
                let pade = series
                    .pade(black_box((order, order)))
                    .expect("regular diagonal system");
                black_box(pade);
            });
        });
        let pade = series.pade((order, order)).expect("fit");
        group.bench_with_input(BenchmarkId::new("evaluate", terms), &terms, |bencher, _| {
            bencher.iter(|| black_box(pade.evaluate(black_box(1.0)).expect("value")));
        });
    }
    group.finish();
}

fn bench_borel(c: &mut Criterion) {
    let mut group = c.benchmark_group("borel");
    for &terms in &[10_usize, 20, 30] {
        let coefficients = alternating_euler(terms);
        group.throughput(Throughput::Elements(terms as u64));
        for &quadrature in &[16_usize, 32] {
            let borel = BorelPade::new(&coefficients, (0, 1), quadrature).expect("borel");
            group.bench_with_input(
                BenchmarkId::new(format!("evaluate_q{quadrature}"), terms),
                &terms,
                |bencher, _| {
                    bencher.iter(|| black_box(borel.evaluate(black_box(0.1)).expect("value")));
                },
            );
        }
    }
    group.finish();
}

fn bench(c: &mut Criterion) {
    bench_pade(c);
    bench_borel(c);
}

criterion_group!(benches, bench);
criterion_main!(benches);
