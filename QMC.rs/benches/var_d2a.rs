//! Kernel-level bench for the Phase F (task-68) F4-W5 and F4-W6 anchors.
//!
//! Companion to `tests/scale_var_w5w6.rs`: the release test pins correctness
//! and records one-shot numbers, while this bench isolates the two kernels
//! that the test exercises end-to-end so a slowdown shows up as a throughput
//! drop instead of a stopwatch wobble on a shared box.
//!
//! Like the other benches in this crate the file is written for
//! `harness = false` (criterion) and must be registered as
//! `[[bench]] name = "var_d2a" harness = false` in `Cargo.toml`; without that
//! entry cargo auto-discovers it with the libtest harness, which compiles the
//! criterion main but never runs it.
//!
//! Groups:
//! * `block_power_iteration` - simultaneous block power (`project_subspace`)
//!   on the 6/8/10-site rings with a three-vector block; throughput is
//!   expressed in projection steps.
//! * `newton_iteration` - one damped Newton step (central-difference Hessian
//!   plus Armijo line search) on the one-parameter ring RVB surface and on a
//!   two-parameter decoupled 6-ring x 8-ring surface.
//! * `natural_gradient_iteration` - one natural-gradient step on the same two
//!   surfaces, the first-order baseline the Newton step is compared against.
//!
//! The RVB evaluators use the centred covariance estimator from the test file
//! (energy gradient = `2 * force`, metric = variance of `dlog|psi|`), so the
//! bench measures the same surface the production anchors validate.

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};

use nalgebra::{DMatrix, DVector};

use qmc_rs::variational::kernel::power::{PowerProjector, SpinSector};
use qmc_rs::variational::optimizer::newton::{
    natural_gradient_minimize, newton_minimize, NewtonOptions,
};
use qmc_rs::variational::wavefunction::{HeisenbergGraph, RvbWavefunction, SpinConfig};

/// Unit-coupling ring `0-1-...-(N-1)-0`.
fn ring(n_sites: usize) -> HeisenbergGraph {
    HeisenbergGraph::ring(n_sites, 1.0).expect("unit-coupling ring")
}

/// Deterministic three-vector block start (same construction as the test).
fn subspace_starts(sector: &SpinSector, count: usize) -> Vec<Vec<f64>> {
    (0..count)
        .map(|index| {
            (0..sector.dim())
                .map(|row| {
                    let x = row as f64 + 1.0;
                    let j = index as f64 + 1.0;
                    (x * j * 0.37).sin()
                        + (x * 0.71 + index as f64 * 1.3).cos()
                        + 0.03 * ((row + index) % 4) as f64
                })
                .collect()
        })
        .collect()
}

/// Exact energy, gradient and metric of the one-parameter ring RVB state.
///
/// Configurations sitting exactly on an amplitude node carry zero weight and
/// are skipped: their local energy is undefined by contract.
fn rvb_cost(n_sites: usize, theta: f64) -> (f64, f64, f64) {
    let graph = ring(n_sites);
    let state = RvbWavefunction::ring_with_long_bonds(n_sites, theta).expect("one-parameter RVB");
    let sector = SpinSector::balanced(n_sites).expect("balanced sector");
    let dim = sector.dim();
    let mut weights = Vec::with_capacity(dim);
    let mut energies = Vec::with_capacity(dim);
    let mut operators = Vec::with_capacity(dim);
    let mut total_weight = 0.0;
    for row in 0..dim {
        let config: SpinConfig = sector.config(row).expect("row inside the sector");
        let amplitude = state.amplitude(&config).expect("amplitude");
        let weight = amplitude * amplitude;
        weights.push(weight);
        total_weight += weight;
        if amplitude == 0.0 {
            energies.push(0.0);
            operators.push(0.0);
            continue;
        }
        energies.push(state.local_energy(&config, &graph).expect("local energy"));
        operators.push(state.dlog_dtheta(&config).expect("gradient log amplitude"));
    }
    assert!(total_weight > 0.0, "theta={theta}: the state has no weight");
    let mut energy = 0.0;
    let mut mean_operator = 0.0;
    for row in 0..dim {
        let probability = weights[row] / total_weight;
        energy += probability * energies[row];
        mean_operator += probability * operators[row];
    }
    let mut force = 0.0;
    let mut metric = 0.0;
    for row in 0..dim {
        let probability = weights[row] / total_weight;
        let centered = operators[row] - mean_operator;
        force += probability * centered * (energies[row] - energy);
        metric += probability * centered * centered;
    }
    (energy, 2.0 * force, metric)
}

/// Decoupled product of a 6-ring and an 8-ring RVB state (block-diagonal metric).
fn two_ring_cost(theta_a: f64, theta_b: f64) -> (f64, Vec<f64>, DMatrix<f64>) {
    let (energy_a, gradient_a, metric_a) = rvb_cost(6, theta_a);
    let (energy_b, gradient_b, metric_b) = rvb_cost(8, theta_b);
    (
        energy_a + energy_b,
        vec![gradient_a, gradient_b],
        DMatrix::from_diagonal(&DVector::from_vec(vec![metric_a, metric_b])),
    )
}

fn block_power_iteration(c: &mut Criterion) {
    const STEPS: usize = 32;
    let mut group = c.benchmark_group("block_power_iteration");
    group.sample_size(10);
    group.throughput(Throughput::Elements(STEPS as u64));
    for n_sites in [6usize, 8, 10] {
        let graph = ring(n_sites);
        let sector = SpinSector::balanced(n_sites).expect("balanced sector");
        let lambda = PowerProjector::safe_lambda(&graph, 0.5).expect("safe lambda");
        let projector = PowerProjector::new(&graph, &sector, lambda).expect("projector");
        let starts = subspace_starts(&sector, 3);
        group.bench_function(format!("ring{n_sites}_block3"), |b| {
            b.iter(|| {
                black_box(
                    projector
                        .project_subspace(black_box(&starts), STEPS)
                        .expect("block projection"),
                )
            });
        });
    }
    group.finish();
}

fn newton_iteration(c: &mut Criterion) {
    // One step only: gradient_tol = 0 disables the gradient stop, and the
    // default step tolerance never fires before a step is taken.
    let options = NewtonOptions {
        max_steps: 1,
        gradient_tol: 0.0,
        ..NewtonOptions::default()
    };
    let mut group = c.benchmark_group("newton_iteration");
    group.sample_size(20);
    group.throughput(Throughput::Elements(1));
    for n_sites in [6usize, 8] {
        let start = [0.4f64];
        group.bench_function(format!("ring{n_sites}_1param_step"), |b| {
            b.iter(|| {
                let mut evaluate = |x: &[f64]| {
                    let (energy, gradient, _metric) = rvb_cost(n_sites, x[0]);
                    Ok((energy, vec![gradient]))
                };
                black_box(
                    newton_minimize(black_box(&start), &mut evaluate, &options)
                        .expect("one Newton step"),
                )
            });
        });
    }
    let two_parameter_start = [0.4f64, 1.6];
    group.bench_function("two_ring_2param_step", |b| {
        b.iter(|| {
            let mut evaluate = |x: &[f64]| {
                let (energy, gradient, _metric) = two_ring_cost(x[0], x[1]);
                Ok((energy, gradient))
            };
            black_box(
                newton_minimize(black_box(&two_parameter_start), &mut evaluate, &options)
                    .expect("one Newton step"),
            )
        });
    });
    group.finish();
}

fn natural_gradient_iteration(c: &mut Criterion) {
    const LEARNING_RATE: f64 = 0.05;
    let mut group = c.benchmark_group("natural_gradient_iteration");
    group.sample_size(20);
    group.throughput(Throughput::Elements(1));
    for n_sites in [6usize, 8] {
        let start = [0.4f64];
        group.bench_function(format!("ring{n_sites}_1param_step"), |b| {
            b.iter(|| {
                let mut evaluate = |x: &[f64]| {
                    let (energy, gradient, metric) = rvb_cost(n_sites, x[0]);
                    Ok((
                        energy,
                        vec![gradient],
                        DMatrix::from_diagonal(&DVector::from_vec(vec![metric])),
                    ))
                };
                black_box(
                    natural_gradient_minimize(
                        black_box(&start),
                        &mut evaluate,
                        LEARNING_RATE,
                        1,
                        0.0,
                        1e-10,
                    )
                    .expect("one natural-gradient step"),
                )
            });
        });
    }
    let two_parameter_start = [0.4f64, 1.6];
    group.bench_function("two_ring_2param_step", |b| {
        b.iter(|| {
            let mut evaluate = |x: &[f64]| {
                let (energy, gradient, metric) = two_ring_cost(x[0], x[1]);
                Ok((energy, gradient, metric))
            };
            black_box(
                natural_gradient_minimize(
                    black_box(&two_parameter_start),
                    &mut evaluate,
                    LEARNING_RATE,
                    1,
                    0.0,
                    1e-10,
                )
                .expect("one natural-gradient step"),
            )
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    block_power_iteration,
    newton_iteration,
    natural_gradient_iteration,
);
criterion_main!(benches);
