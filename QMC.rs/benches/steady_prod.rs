//! Throughput of the steady-state family at production size.
//!
//! Three measurements, all in the units the samplers naturally charge in:
//!
//! * `keldysh_steady_sweep` — one `KeldyshSampler::sweep` is exactly four
//!   Monte-Carlo moves (one insert, one remove, two shifts), so the reported
//!   throughput is *moves* per second. `U = 0` is the cheap case (no vertex is
//!   ever accepted, so no determinant update is ever paid); `U = 0.2` is the
//!   edge of the validated sign window and the expensive case.
//! * `trajectory_steady_step` — one deterministic step of the unravelling,
//!   reported as density-matrix elements per second so the `2 x 2` and the
//!   `16 x 16` chains land on one axis.
//! * `trajectory_steady_trajectory` — one whole trajectory, 20 steps of
//!   `dt = 0.05`, which is the unit the sampler actually charges for
//!   (the per-step cost is measured separately).
//! * `trajectory_steady_entropy` — one `bipartite_entropy` evaluation, whose
//!   cost is a singular-value decomposition of the reshaped state and
//!   therefore grows with the bipartition, not with the step count.
//!
//! Run with `cargo bench -p qmc-rs --bench steady_prod`.

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use nalgebra::{Complex, DMatrix, DVector};
use qmc_rs::steady::keldysh::{BathLevel, KeldyshContour, KeldyshModel, KeldyshSampler};
use qmc_rs::steady::trajectory::{LindbladModel, TrajectorySampler};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

type C = Complex<f64>;

fn real(value: f64) -> C {
    C::new(value, 0.0)
}

fn scale(matrix: &DMatrix<C>, factor: f64) -> DMatrix<C> {
    matrix * real(factor)
}

fn identity() -> DMatrix<C> {
    DMatrix::from_row_slice(2, 2, &[real(1.0), real(0.0), real(0.0), real(1.0)])
}

fn pauli_z() -> DMatrix<C> {
    DMatrix::from_row_slice(2, 2, &[real(1.0), real(0.0), real(0.0), real(-1.0)])
}

/// `sigma_- = |g><e|`.
fn lowering() -> DMatrix<C> {
    DMatrix::from_row_slice(2, 2, &[real(0.0), real(1.0), real(0.0), real(0.0)])
}

fn bell_state() -> DVector<C> {
    let amplitude = std::f64::consts::FRAC_1_SQRT_2;
    DVector::from_column_slice(&[real(0.0), real(amplitude), real(amplitude), real(0.0)])
}

/// Two independent atoms with `H_i = (1/2) sigma_z`, `L_i = sqrt(gamma) sigma_-`.
fn pair_emission(decay: f64) -> LindbladModel {
    let half_z = scale(&pauli_z(), 0.5);
    let hamiltonian = half_z.kronecker(&identity()) + identity().kronecker(&half_z);
    let jump = decay.sqrt();
    let jumps = vec![
        scale(&lowering().kronecker(&identity()), jump),
        scale(&identity().kronecker(&lowering()), jump),
    ];
    LindbladModel::new(hamiltonian, jumps, 0.05).expect("pair emission model")
}

/// Spinless-fermion annihilation operator of `site` (site 0 the most
/// significant bit) with the Jordan-Wigner sign of the sites before it.
fn annihilation(sites: usize, site: usize) -> DMatrix<C> {
    let dimension = 1usize << sites;
    let mut operator = DMatrix::zeros(dimension, dimension);
    for state in 0..dimension {
        let bit = sites - 1 - site;
        if ((state >> bit) & 1) == 1 {
            let occupied_before = (state >> (bit + 1)).count_ones();
            let sign = if occupied_before.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            operator[(state & !(1 << bit), state)] = real(sign);
        }
    }
    operator
}

/// `H = -J sum_i (c_i^dag c_{i+1} + h.c.)` with loss `sqrt(gamma) c_i`.
fn fermion_chain(sites: usize, hopping: f64, loss: f64) -> LindbladModel {
    let dimension = 1usize << sites;
    let mut hamiltonian = DMatrix::zeros(dimension, dimension);
    let mut jumps = Vec::new();
    for site in 0..sites {
        let destroy = annihilation(sites, site);
        jumps.push(scale(&destroy, loss.sqrt()));
        let next = annihilation(sites, (site + 1) % sites);
        hamiltonian += &scale(&destroy.adjoint(), -hopping) * &next;
        hamiltonian += &scale(&next.adjoint(), -hopping) * &destroy;
    }
    LindbladModel::new(hamiltonian, jumps, 0.05).expect("fermion chain model")
}

fn keldysh_bench(c: &mut Criterion) {
    let bath = vec![BathLevel::new(-1.0, 0.8), BathLevel::new(1.0, 0.8)];
    let mut group = c.benchmark_group("keldysh_steady_sweep");
    // `sweep` performs four Monte-Carlo moves.
    group.throughput(Throughput::Elements(4));

    for (label, interaction, max_time) in [("u0_beta5_T4", 0.0, 4.0), ("u02_beta5_T2", 0.2, 2.0)] {
        let contour = KeldyshContour::new(max_time, 5.0).expect("contour");
        let model = KeldyshModel::new(-0.3, interaction, contour, &bath).expect("model");
        let mut sampler = KeldyshSampler::new(&model, 0x5eed_5001);
        group.bench_function(label, |b| {
            b.iter(|| sampler.sweep(black_box(64)));
        });
    }
    group.finish();
}

fn trajectory_bench(c: &mut Criterion) {
    let mut group = c.benchmark_group("trajectory_steady_step");

    // `2 x 2` and `16 x 16` on one axis: density-matrix elements per second.
    for (label, model, dimension) in [
        ("two_atom_emission_dim4", pair_emission(0.7), 4usize),
        ("chain4_sites16_dim16", fermion_chain(4, 1.0, 0.5), 16usize),
    ] {
        group.throughput(Throughput::Elements((dimension * dimension) as u64));
        let initial = if dimension == 4 {
            bell_state()
        } else {
            let mut state = DVector::zeros(dimension);
            state[0b1100] = real(std::f64::consts::FRAC_1_SQRT_2);
            state[0b1010] = real(std::f64::consts::FRAC_1_SQRT_2);
            state
        };
        let mut sampler = TrajectorySampler::with_initial_state(model, &initial).expect("sampler");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_5002);
        group.bench_function(label, |b| {
            b.iter(|| sampler.step(black_box(&mut rng)));
        });
    }
    group.finish();

    // One full trajectory, the unit the sampler actually charges for: `evolve`
    // advances 20 steps of `dt = 0.05` and pays for the jump test on every one.
    let mut group = c.benchmark_group("trajectory_steady_trajectory");
    group.throughput(Throughput::Elements(20));
    for (label, model, initial) in [
        (
            "pair_emission_dt005_steps20",
            pair_emission(0.7),
            bell_state(),
        ),
        ("chain4_dt005_steps20", fermion_chain(4, 1.0, 0.5), {
            let mut state = DVector::zeros(16);
            state[0b1100] = real(std::f64::consts::FRAC_1_SQRT_2);
            state[0b1010] = real(std::f64::consts::FRAC_1_SQRT_2);
            state
        }),
    ] {
        let mut sampler = TrajectorySampler::with_initial_state(model, &initial).expect("sampler");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_5003);
        group.bench_function(label, |b| {
            b.iter(|| sampler.evolve(black_box(20), black_box(&mut rng)));
        });
    }
    group.finish();

    let mut group = c.benchmark_group("trajectory_steady_entropy");
    for (label, model, initial, sites_a) in [
        ("pair_1x1", pair_emission(0.7), bell_state(), 1u32),
        (
            "chain4_2x2",
            fermion_chain(4, 1.0, 0.5),
            {
                let mut state = DVector::zeros(16);
                state[0b1100] = real(std::f64::consts::FRAC_1_SQRT_2);
                state[0b1010] = real(std::f64::consts::FRAC_1_SQRT_2);
                state
            },
            2u32,
        ),
    ] {
        let sampler = TrajectorySampler::with_initial_state(model, &initial).expect("sampler");
        group.bench_function(label, |b| {
            b.iter(|| {
                sampler
                    .bipartite_entropy(black_box(sites_a))
                    .expect("entropy")
            });
        });
    }
    group.finish();
}

fn bench(c: &mut Criterion) {
    keldysh_bench(c);
    trajectory_bench(c);
}

criterion_group!(benches, bench);
criterion_main!(benches);
