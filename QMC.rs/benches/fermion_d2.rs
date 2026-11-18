//! Criterion benchmarks for the two Phase F faces that survived Phase E with
//! smoke coverage only: the many-electron propagator (F3-W5) and the extended
//! Hubbard bond term (F3-W6).
//!
//! Both are *measurement-time* costs. There is no sampler in the crate that
//! carries the bond term in its weight (`DqmcSampler`, `AfqmcSampler` and
//! `CtintLatticeSampler` all take a `HubbardModel`; `ExtendedHubbardModel` only
//! owns estimators), so the DQMC group here measures the sweep *plus* the two
//! equal-time measurement paths a production run would pay for.
//!
//! This file is gated for the bench harness: the bench target is bootstrapped
//! before `harness = false` is declared in `Cargo.toml`, and in the meantime
//! the target is compiled with `cfg(test)` and the libtest harness. The
//! attribute keeps the criterion entry points out of that build while leaving
//! every measured closure type-checked and linted. Drop the two `cfg`
//! attributes below the moment the `[[bench]] name = "fermion_d2"
//! harness = false` entry lands.

#![cfg_attr(test, allow(dead_code))]

use std::hint::black_box;

#[cfg(not(test))]
use criterion::{criterion_group, criterion_main};
use criterion::{BenchmarkId, Criterion, Throughput};
use qmc_rs::capabilities::determinant::DenseMatrix;
use qmc_rs::fermion::dqmc::DqmcSampler;
use qmc_rs::fermion::{ExtendedHubbardModel, HubbardModel, ManyElectronPropagator};
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Slices in the propagator benchmarks; the cost is linear in this number.
const SLICES: usize = 8;

fn ring_graph(sites: usize) -> CsrGraph {
    CsrGraph::chain(sites, true).expect("periodic ring")
}

fn ring_model(sites: usize, interaction: f64, beta: f64, slices: usize) -> HubbardModel {
    HubbardModel::new(ring_graph(sites), 1.0, interaction, 0.0, beta, slices).expect("Hubbard ring")
}

/// `+1` on every third slot, `-1` elsewhere: the non-trivial configuration the
/// smoke tests anchor the dense inverse against.
fn alternating_fields(model: &HubbardModel) -> Vec<i8> {
    (0..model.field_count())
        .map(|slot| if slot % 3 == 0 { 1 } else { -1 })
        .collect()
}

/// `G_ij = delta_ij - P_ij`, the hole Green's function the bond estimators
/// consume.
fn hole(particle: &DenseMatrix) -> DenseMatrix {
    let mut green = DenseMatrix::zeros(particle.rows(), particle.columns());
    for row in 0..particle.rows() {
        for column in 0..particle.columns() {
            let diagonal = if row == column { 1.0 } else { 0.0 };
            green.set(row, column, diagonal - particle.get(row, column));
        }
    }
    green
}

/// `B <- B exp(-dt K)` for eight slices, the hot loop of a propagator build.
fn propagator_build(c: &mut Criterion) {
    let mut group = c.benchmark_group("many_electron_propagator_build");
    for sites in [4usize, 8, 16, 32, 64] {
        let model = ring_model(sites, 2.0, 0.4, SLICES);
        let fields = alternating_fields(&model);
        let slices: Vec<DenseMatrix> = (0..SLICES)
            .map(|slice| model.slice_matrix(1.0, slice, &fields))
            .collect();
        group.throughput(Throughput::Elements((sites * sites * SLICES) as u64));
        group.bench_with_input(BenchmarkId::from_parameter(sites), &sites, |bencher, _| {
            bencher.iter(|| {
                let mut propagator = ManyElectronPropagator::new(sites, 4).expect("propagator");
                for matrix in &slices {
                    propagator.push_right(matrix).expect("push_right");
                }
                black_box(propagator.product())
            });
        });
    }
    group.finish();
}

/// One stabilized `(I + B)^-1` from the stored QR product.
fn propagator_inverse(c: &mut Criterion) {
    let mut group = c.benchmark_group("many_electron_propagator_inverse");
    for sites in [4usize, 8, 16, 32, 64] {
        let model = ring_model(sites, 2.0, 0.4, SLICES);
        let fields = alternating_fields(&model);
        let mut propagator = ManyElectronPropagator::new(sites, 4).expect("propagator");
        for slice in 0..SLICES {
            propagator
                .push_right(&model.slice_matrix(1.0, slice, &fields))
                .expect("push_right");
        }
        group.throughput(Throughput::Elements((sites * sites) as u64));
        group.bench_with_input(BenchmarkId::from_parameter(sites), &sites, |bencher, _| {
            bencher.iter(|| black_box(propagator.green_function().expect("inverse")));
        });
    }
    group.finish();
}

/// The many-body weight `(sign, ln|det(I + B)|)` in the stabilized form.
fn propagator_weight(c: &mut Criterion) {
    let mut group = c.benchmark_group("many_electron_propagator_weight");
    for sites in [4usize, 8, 16, 32] {
        let model = ring_model(sites, 2.0, 2.0, SLICES);
        let fields = alternating_fields(&model);
        let mut propagator = ManyElectronPropagator::new(sites, 4).expect("propagator");
        for slice in 0..SLICES {
            propagator
                .push_right(&model.slice_matrix(1.0, slice, &fields))
                .expect("push_right");
        }
        group.bench_with_input(BenchmarkId::from_parameter(sites), &sites, |bencher, _| {
            bencher.iter(|| black_box(propagator.sign_and_log_abs_determinant_one_plus()));
        });
    }
    group.finish();
}

/// The equal-time bond estimator on a fixed pair of equal-time Green's
/// functions; the cost is one pass over the bond list.
fn extended_hubbard_bond_estimator(c: &mut Criterion) {
    let mut group = c.benchmark_group("extended_hubbard_bond_energy");
    for sites in [4usize, 8, 16, 32, 64] {
        let bonds = ring_graph(sites).edges().len();
        let model = ring_model(sites, 2.0, 2.0, 20);
        let fields = alternating_fields(&model);
        let up = model.green_function(1.0, &fields).expect("up green");
        let down = model.green_function(-1.0, &fields).expect("down green");
        let green_up = hole(up.inverse());
        let green_down = hole(down.inverse());
        let extended =
            ExtendedHubbardModel::new(ring_graph(sites), 1.0, 2.0, vec![1.0; bonds], 0.0, 2.0, 20)
                .expect("extended model");
        group.throughput(Throughput::Elements(bonds as u64));
        group.bench_with_input(BenchmarkId::from_parameter(sites), &sites, |bencher, _| {
            bencher.iter(|| {
                black_box(extended.bond_energy(&green_up, &green_down));
                black_box(extended.bond_correlation(&green_up, &green_down, 0));
            });
        });
    }
    group.finish();
}

/// A DQMC sweep against the two equal-time measurement paths: the scan itself,
/// the observables alone, and the observables plus the bond term.
fn extended_hubbard_measurement(c: &mut Criterion) {
    let mut group = c.benchmark_group("extended_hubbard_measurement");
    // A sweep is milliseconds; the default sample size would spend minutes.
    group.sample_size(10);
    for sites in [4usize, 8] {
        let slices = 20;
        let beta = 2.0;
        let model = ring_model(sites, 2.0, beta, slices);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x6730_0000 + sites as u64);
        let mut sampler = DqmcSampler::new(model, &mut rng).expect("sampler");
        for _ in 0..20 {
            sampler.sweep(&mut rng);
        }
        group.bench_with_input(BenchmarkId::new("sweep", sites), &sites, |bencher, _| {
            bencher.iter(|| black_box(sampler.sweep(&mut rng)));
        });
        let fields = sampler.fields().to_vec();
        let model = sampler.model();
        let up = model.green_function(1.0, &fields).expect("up green");
        let down = model.green_function(-1.0, &fields).expect("down green");
        let extended = ExtendedHubbardModel::new(
            ring_graph(sites),
            1.0,
            2.0,
            vec![1.0; sites],
            0.0,
            beta,
            slices,
        )
        .expect("extended model");
        group.bench_with_input(
            BenchmarkId::new("observables", sites),
            &sites,
            |bencher, _| {
                bencher.iter(|| black_box(model.observables_from_greens(&up, &down)));
            },
        );
        group.bench_with_input(
            BenchmarkId::new("observables_with_bond", sites),
            &sites,
            |bencher, _| {
                bencher.iter(|| {
                    let observables = model.observables_from_greens(&up, &down);
                    black_box(extended.bond_energy(up.inverse(), down.inverse()));
                    black_box(observables)
                });
            },
        );
    }
    group.finish();
}

#[cfg(not(test))]
criterion_group!(
    fermion_d2,
    propagator_build,
    propagator_inverse,
    propagator_weight,
    extended_hubbard_bond_estimator,
    extended_hubbard_measurement
);
#[cfg(not(test))]
criterion_main!(fermion_d2);
