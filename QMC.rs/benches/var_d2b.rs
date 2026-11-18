//! Criterion benches for the two Phase F production chains:
//!
//! * `reptation_sweep` -- one full sweep (`n_sites` head proposals) of the
//!   F4-W7 snake sampler, global (uniform over the sector) and local
//!   (lattice-neighbour pair flips, the negative control of the W7 test);
//! * `nqs_gradient` -- one analytic `∂ln ψ` of the F4-W8 RBM ansatz;
//! * `nqs_exact_statistics` -- the exact `E`, `∇E` and Fisher metric on a
//!   sector, i.e. the deterministic gradient that W8 validates against finite
//!   differences.
//!
//! NOTE: this file is *not* registered in `QMC.rs/Cargo.toml`. Cargo picks it
//! up through bench auto-discovery, but without a
//! `[[bench]] name = "var_d2b", harness = false` entry the libtest harness
//! wraps it, so `cargo bench` runs it as a test binary (0 benches) instead of
//! invoking criterion. Registering the target is a one-line `Cargo.toml`
//! change that is outside this task's write scope; `cargo bench -p qmc-rs
//! --no-run` still compiles and links it.

use criterion::measurement::Measurement;
use criterion::{
    black_box, criterion_group, criterion_main, BenchmarkGroup, Criterion, Throughput,
};
use qmc_rs::variational::kernel::power::SpinSector;
use qmc_rs::variational::wavefunction::{MpsWavefunction, RvbWavefunction, SpinConfig};
use qmc_rs::variational::{RbmNqs, ReptationSampler, ReptationTarget};

/// Every sector configuration, the exact support of a global-proposal snake.
fn sector_basis(n_sites: usize) -> (SpinSector, Vec<SpinConfig>) {
    let sector = SpinSector::balanced(n_sites).expect("balanced sector");
    let basis = (0..sector.dim())
        .map(|row| sector.config(row).expect("row inside the sector"))
        .collect();
    (sector, basis)
}

/// One sweep of an already thermalized sampler.
fn bench_sweep<T: ReptationTarget, M: Measurement>(
    group: &mut BenchmarkGroup<'_, M>,
    label: &str,
    sampler: &mut ReptationSampler<T>,
) {
    group.throughput(Throughput::Elements(sampler.target().n_sites() as u64));
    group.bench_function(label, |bencher| {
        bencher.iter(|| {
            sampler.sweep().expect("reptation sweep");
            black_box(sampler.head());
        });
    });
}

fn reptation_sweep(c: &mut Criterion) {
    let mut group = c.benchmark_group("reptation_sweep");
    for n_sites in [6usize, 8, 10] {
        let path_length = 8 * n_sites;
        let (_, basis) = sector_basis(n_sites);

        let rvb = RvbWavefunction::ring_with_long_bonds(n_sites, 0.5).expect("long-bond RVB");
        let mut global = ReptationSampler::new_uniform(
            rvb.clone(),
            path_length,
            basis.clone(),
            7 + n_sites as u64,
        )
        .expect("global RVB snake");
        global.thermalize(20).expect("thermalize");
        bench_sweep(&mut group, &format!("rvb{n_sites}_global"), &mut global);

        let mut local =
            ReptationSampler::new(rvb, path_length, 11 + n_sites as u64).expect("local RVB snake");
        local.thermalize(20).expect("thermalize");
        bench_sweep(&mut group, &format!("rvb{n_sites}_local"), &mut local);

        let mps = MpsWavefunction::random(n_sites, 2, 4_000 + n_sites as u64).expect("bond-2 MPS");
        let mut global =
            ReptationSampler::new_uniform(mps, path_length, basis, 13 + n_sites as u64)
                .expect("global MPS snake");
        global.thermalize(20).expect("thermalize");
        bench_sweep(&mut group, &format!("mps{n_sites}_global"), &mut global);
    }
    group.finish();
}

fn nqs_gradient(c: &mut Criterion) {
    let mut group = c.benchmark_group("nqs_gradient");
    for n_sites in [8usize, 10, 12, 14] {
        let (sector, _basis) = sector_basis(n_sites);
        let nqs = RbmNqs::random(n_sites, 8, 100 + n_sites as u64).expect("RBM");
        let config = sector.config(0).expect("row 0");
        let spins: Vec<f64> = config.spins().to_vec();
        group.throughput(Throughput::Elements(nqs.n_params() as u64));
        group.bench_function(format!("n{n_sites}"), |bencher| {
            bencher.iter(|| {
                black_box(
                    nqs.log_amplitude_and_gradient(black_box(&spins))
                        .expect("log amplitude and gradient"),
                );
            });
        });
    }
    group.finish();
}

fn nqs_exact_statistics(c: &mut Criterion) {
    let mut group = c.benchmark_group("nqs_exact_statistics");
    for n_sites in [8usize, 10, 12] {
        let (sector, _basis) = sector_basis(n_sites);
        let nqs = RbmNqs::random(n_sites, 8, 200 + n_sites as u64).expect("RBM");
        let bonds = ring_bonds(n_sites);
        group.throughput(Throughput::Elements(sector.dim() as u64));
        group.bench_function(format!("n{n_sites}"), |bencher| {
            bencher.iter(|| {
                black_box(
                    nqs.exact_statistics(black_box(&sector), black_box(&bonds), 1.0)
                        .expect("exact statistics"),
                );
            });
        });
    }
    group.finish();
}

fn ring_bonds(n_sites: usize) -> Vec<(usize, usize)> {
    (0..n_sites)
        .map(|site| (site, (site + 1) % n_sites))
        .collect()
}

criterion_group!(reptation, reptation_sweep);
criterion_group!(nqs, nqs_gradient, nqs_exact_statistics);
criterion_main!(reptation, nqs);
