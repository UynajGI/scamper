//! Production-size cost of the two F2 impurity work items.
//!
//! One group per work item, each timing the unit of work that a production run
//! repeats, on exactly the configuration anchored by the release test file
//! (`tests/scale_impurity_prod.rs`):
//!
//! * `impurity_prod_inchworm` -- one `InchwormSolver::solve()` at `U = 1`,
//!   `beta = 2`, 256 slices, one rung (the documented default), on the
//!   particle-hole symmetric two-level SIAM `eps_d = -U/2`,
//!   bath `[(-0.5, 0.6), (0.5, 0.6)]`. The solver is rebuilt in the setup of
//!   every sample, so the reported time is the solve alone and not the
//!   construction of the bare propagator.
//! * `impurity_prod_dmft` -- one DMFT self-consistency `solve()` at `U = 1`,
//!   `beta = 8`, half bandwidth `1`, 128 Matsubara frequencies, mixing `0.5`,
//!   around `SecondOrderSolver` on 1024 imaginary-time intervals. This is the
//!   *whole loop* (all outer iterations to `1e-10`), which is the unit a
//!   user calls once per parameter point; the release test prints the
//!   per-iteration cost next to it.
//!
//! Both benchmarks are deterministic -- no random number generator is
//! involved -- so a criterion run reports the same work every time and the
//! numbers are directly comparable across runs.
//!
//! This target needs `[[bench]] name = "impurity_prod" harness = false` in
//! `QMC.rs/Cargo.toml`; without that entry Cargo compiles it with the libtest
//! harness, which ignores `criterion_main!` and runs zero benchmarks.

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use qmc_rs::impurity::fermionic::dmft::{solve, BetheLattice, DmftConfig, SecondOrderSolver};
use qmc_rs::impurity::fermionic::inchworm::{InchwormConfig, InchwormSolver};
use qmc_rs::impurity::{BathLevel, SiamModel};

/// Particle-hole symmetric two-level SIAM, `eps_d = -U/2`.
fn symmetric_model(interaction: f64, beta: f64) -> SiamModel {
    SiamModel::new(
        -0.5 * interaction,
        interaction,
        beta,
        vec![
            BathLevel::new(-0.5, 0.6).expect("valid bath level"),
            BathLevel::new(0.5, 0.6).expect("valid bath level"),
        ],
    )
    .expect("valid model")
}

fn inchworm_solve(c: &mut Criterion) {
    let (interaction, beta, slices, rungs) = (1.0, 2.0, 256usize, 1usize);
    let mut group = c.benchmark_group("impurity_prod_inchworm");
    group.throughput(Throughput::Elements(1));
    group.bench_function("u1_beta2_slices256_rungs1", |b| {
        b.iter_batched(
            || {
                InchwormSolver::new(
                    symmetric_model(interaction, beta),
                    interaction,
                    InchwormConfig::default()
                        .with_slices(slices)
                        .with_max_rungs(rungs),
                )
                .expect("solver")
            },
            |solver| black_box(solver.solve().expect("solution")),
            criterion::BatchSize::SmallInput,
        );
    });
    group.finish();
}

fn dmft_solve(c: &mut Criterion) {
    let (beta, half_bandwidth, interaction, mixing) = (8.0, 1.0, 1.0, 0.5);
    let lattice = BetheLattice::new(half_bandwidth).expect("lattice");
    let mut group = c.benchmark_group("impurity_prod_dmft");
    group.throughput(Throughput::Elements(1));
    group.bench_function("u1_beta8_nmax128_mixing0p5", |b| {
        b.iter_batched(
            || {
                let config = DmftConfig::new(beta, lattice.half_bandwidth(), interaction, 0.0)
                    .expect("config")
                    .half_filling()
                    .with_grid(128)
                    .with_tolerance(1e-10)
                    .expect("tolerance")
                    .with_mixing(mixing)
                    .expect("mixing");
                let solver = SecondOrderSolver::new(1024).expect("solver");
                (config, solver)
            },
            |(config, mut solver)| black_box(solve(&config, &mut solver).expect("dmft")),
            criterion::BatchSize::SmallInput,
        );
    });
    group.finish();
}

criterion_group!(benches, inchworm_solve, dmft_solve);
criterion_main!(benches);
