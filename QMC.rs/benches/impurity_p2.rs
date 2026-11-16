//! Throughput of the P2 impurity work items at scale.
//!
//! Three groups, one per solver, each timing the unit of work a production run
//! repeats -- one `sweep` -- on the same orbital counts and couplings anchored
//! by `tests/scale_impurity_p2.rs`, so a wall-clock number here can be read
//! against the correctness gate there.
//!
//! * `impurity_p2_ctint_sweep` -- one `CtiSampler::sweep`, reported as
//!   proposals per second. Both determinant paths are benched for the same
//!   point: `cached` is the rank-one/bordered path a production run uses,
//!   `recompute` is the reference that factorizes once per proposal. The ratio
//!   between the two is the speedup the fast path buys, and the release test
//!   asserts the two paths accept bitwise-identical configurations.
//! * `impurity_p2_ctaux_sweep` -- one `CauxSampler::sweep`, same two paths.
//!   CT-AUX proposals are insert/remove/move/spin-flip, so the same proposal
//!   count costs more than a CT-INT sweep at the same order; the numbers are
//!   not comparable across the two solvers, only within one.
//! * `impurity_p2_ctgeneral_sweep` -- one `CtiGeneral::sweep` on three bath
//!   representations of the same star bath: the `SiamModel` itself, an
//!   `impl Hybridization` that diagonalizes the single-particle problem here,
//!   and a `ClosureBath` wrapping that same `G0`. The three report the same
//!   statistics in the release test, so any cost difference is the cost of
//!   evaluating `G0`, which is what a user-supplied bath pays for generality.
//!
//! Every benchmark is seeded, and the sampler state is advanced by the
//! benchmark itself, so the run is reproducible sample for sample. The sample
//! size is kept small: a single sweep of the largest system here is tens of
//! microseconds, so a criterion-default run would spend minutes per point
//! without telling the reader anything the first twenty samples did not.
//!
//! This target needs `[[bench]] name = "impurity_p2" harness = false` in
//! `QMC.rs/Cargo.toml`; without that entry Cargo compiles it with the libtest
//! harness, which ignores `criterion_main!` and runs zero benchmarks.

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::capabilities::determinant::DeterminantPath;
use qmc_rs::impurity::{
    BathLevel, CauxSampler, ClosureBath, CtiGeneral, CtiSampler, Hybridization, SiamModel,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Proposals per sweep, matching the release test and the existing
/// `ctint_siam_sweep` benchmark.
const PROPOSALS: usize = 32;

/// Fermi function with the model's clipping, used by the test-local `G0`.
fn fermi(energy: f64, beta: f64) -> f64 {
    let x = beta * energy;
    if x > 40.0 {
        0.0
    } else if x < -40.0 {
        1.0
    } else {
        1.0 / (1.0 + x.exp())
    }
}

/// Three distinct bath levels on an 8-orbital star, half filled at `beta U = 1`
/// -- the smallest point of the release test.
fn small_point() -> (f64, f64, f64, Vec<(f64, f64)>) {
    (1.0, 0.5, -0.25, vec![(-0.5, 0.3), (0.0, 0.3), (0.5, 0.3)])
}

/// Seven bath levels on a 16-orbital star, two degenerate shells, half filled
/// at `beta U = 3` -- the largest half-filled point of the release test.
fn large_point() -> (f64, f64, f64, Vec<(f64, f64)>) {
    let mut bath = Vec::with_capacity(7);
    bath.extend(std::iter::repeat_n((-0.5, 0.3), 4));
    bath.extend(std::iter::repeat_n((0.5, 0.3), 3));
    (2.0, 1.0, -0.5, bath)
}

fn model(beta: f64, interaction: f64, impurity_energy: f64, bath: &[(f64, f64)]) -> SiamModel {
    SiamModel::new(
        impurity_energy,
        interaction,
        beta,
        bath.iter()
            .map(|&(energy, coupling)| BathLevel::new(energy, coupling).expect("valid bath level"))
            .collect(),
    )
    .expect("valid model")
}

/// A star bath whose `G0` is evaluated from this file's own diagonalization,
/// independently of `SiamModel`.
struct StarBath {
    beta: f64,
    slices: usize,
    eigenvalues: Vec<f64>,
    weights: Vec<f64>,
}

impl StarBath {
    fn new(beta: f64, slices: usize, impurity_energy: f64, bath: &[(f64, f64)]) -> Self {
        let size = 1 + bath.len();
        let mut single_particle = DMatrix::<f64>::zeros(size, size);
        single_particle[(0, 0)] = impurity_energy;
        for (index, &(energy, coupling)) in bath.iter().enumerate() {
            single_particle[(0, index + 1)] = coupling;
            single_particle[(index + 1, 0)] = coupling;
            single_particle[(index + 1, index + 1)] = energy;
        }
        let eigen = SymmetricEigen::new(single_particle);
        Self {
            beta,
            slices,
            eigenvalues: eigen.eigenvalues.iter().copied().collect(),
            weights: (0..size)
                .map(|level| eigen.eigenvectors[(0, level)].powi(2))
                .collect(),
        }
    }
}

impl Hybridization for StarBath {
    fn beta(&self) -> f64 {
        self.beta
    }

    fn slices(&self) -> usize {
        self.slices
    }

    fn green_function(&self, tau: f64) -> f64 {
        let shifts = (tau / self.beta).floor() as i64;
        let time = tau.rem_euclid(self.beta);
        let sign = if shifts.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        if time.abs() < 1e-12 {
            return sign
                * self
                    .eigenvalues
                    .iter()
                    .zip(&self.weights)
                    .map(|(&energy, &weight)| weight * fermi(energy, self.beta))
                    .sum::<f64>();
        }
        sign * -self
            .eigenvalues
            .iter()
            .zip(&self.weights)
            .map(|(&energy, &weight)| {
                weight * (-time * energy).exp() * (1.0 - fermi(energy, self.beta))
            })
            .sum::<f64>()
    }
}

fn ctint_sweep(c: &mut Criterion) {
    let (beta, interaction, impurity_energy, bath) = large_point();
    let mut group = c.benchmark_group("impurity_p2_ctint_sweep");
    group.sample_size(20);
    group.throughput(Throughput::Elements(PROPOSALS as u64));
    for path in [DeterminantPath::Cached, DeterminantPath::Recompute] {
        let sampler = CtiSampler::with_determinant_path(
            model(beta, interaction, impurity_energy, &bath),
            PROPOSALS,
            path,
        )
        .expect("valid CT-INT sampler");
        let mut sampler = sampler;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x51);
        let name = if path.is_cached() {
            "cached_16_orbitals"
        } else {
            "recompute_16_orbitals"
        };
        group.bench_function(name, |b| {
            b.iter(|| black_box(sampler.sweep(black_box(&mut rng))));
        });
    }
    group.finish();
}

fn caux_sweep(c: &mut Criterion) {
    let (beta, interaction, impurity_energy, bath) = large_point();
    let model = model(beta, interaction, impurity_energy, &bath);
    let mut group = c.benchmark_group("impurity_p2_ctaux_sweep");
    group.sample_size(20);
    group.throughput(Throughput::Elements(PROPOSALS as u64));
    for path in [DeterminantPath::Cached, DeterminantPath::Recompute] {
        let mut sampler =
            CauxSampler::with_determinant_path(&model, 0.5 * interaction * beta, PROPOSALS, path)
                .expect("valid CT-AUX sampler");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x52);
        let name = if path.is_cached() {
            "cached_16_orbitals"
        } else {
            "recompute_16_orbitals"
        };
        group.bench_function(name, |b| {
            b.iter(|| black_box(sampler.sweep(black_box(&mut rng))));
        });
    }
    group.finish();
}

fn ctgeneral_sweep(c: &mut Criterion) {
    let (beta, interaction, impurity_energy, bath) = small_point();
    let mut group = c.benchmark_group("impurity_p2_ctgeneral_sweep");
    group.sample_size(20);
    group.throughput(Throughput::Elements(PROPOSALS as u64));

    // The `SiamModel` path: a bath that is itself a `Hybridization`.
    {
        let mut sampler = CtiGeneral::new(
            model(beta, interaction, impurity_energy, &bath),
            interaction,
            PROPOSALS,
        )
        .expect("valid general sampler");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x1234);
        group.bench_function("siam_model_8_orbitals", |b| {
            b.iter(|| black_box(sampler.sweep(black_box(&mut rng))));
        });
    }

    // A user-supplied `impl Hybridization`.
    {
        let mut sampler = CtiGeneral::new(
            StarBath::new(beta, 1024, impurity_energy, &bath),
            interaction,
            PROPOSALS,
        )
        .expect("valid general sampler");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x1234);
        group.bench_function("impl_hybridization_8_orbitals", |b| {
            b.iter(|| black_box(sampler.sweep(black_box(&mut rng))));
        });
    }

    // The closure bath, which pays one indirect call per `G0` value.
    {
        let star = StarBath::new(beta, 1024, impurity_energy, &bath);
        let closure = ClosureBath::new(beta, 1024, move |tau: f64| star.green_function(tau))
            .expect("valid closure bath");
        let mut sampler = CtiGeneral::new(closure, interaction, PROPOSALS).expect("valid sampler");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x1234);
        group.bench_function("closure_bath_8_orbitals", |b| {
            b.iter(|| black_box(sampler.sweep(black_box(&mut rng))));
        });
    }

    group.finish();
}

criterion_group!(benches, ctint_sweep, caux_sweep, ctgeneral_sweep);
criterion_main!(benches);
