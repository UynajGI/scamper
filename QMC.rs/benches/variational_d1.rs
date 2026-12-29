//! Kernel-level scale anchors for the three variational work packages.
//!
//! Companion to `tests/scale_variational_w5.rs`: the release test records
//! one-shot end-to-end numbers plus the correctness invariants, while this
//! bench isolates the individual kernels so a regression shows up as a
//! throughput drop instead of a stopwatch wobble on a shared box. The file is
//! `harness = false` (criterion), like the other benches in this crate, and
//! must be registered as `[[bench]] name = "variational_d1"` in `Cargo.toml`.
//!
//! Groups: `rvb_construction`, `rvb_observables`, `rvb_norm_squared`,
//! `rvb_sr_block`, `mps_amplitude`, `mps_local_energy`, `power_matvec`,
//! `power_projection`. Throughput is expressed in the natural unit of each
//! kernel (coverings, spin configurations, tensor entries, contraction work,
//! projection steps) so the numbers can be compared across sizes.

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};

use qmc_rs::variational::kernel::power::{norm, PowerProjector, SpinSector};
use qmc_rs::variational::wavefunction::{
    HeisenbergGraph, MpsWavefunction, RvbWavefunction, SpinConfig,
};
use qmc_rs::variational::{BlockStats, Optimizer, StochasticReconfiguration, WaveFunction};

// ---------------------------------------------------------------------------
// Shared helpers (kept local: a bench target cannot import test helpers)
// ---------------------------------------------------------------------------

/// Unit-coupling ring `0-1-...-(N-1)-0`.
fn ring(n_sites: usize) -> HeisenbergGraph {
    HeisenbergGraph::ring(n_sites, 1.0).expect("unit-coupling ring")
}

/// Unit-coupling open chain `0-1-...-(N-1)`.
fn chain(n_sites: usize) -> HeisenbergGraph {
    let bonds: Vec<(usize, usize)> = (0..n_sites - 1).map(|site| (site, site + 1)).collect();
    HeisenbergGraph::new(n_sites, bonds, 1.0).expect("unit-coupling open chain")
}

/// Every bit mask with exactly `n_sites / 2` up spins, ascending.
fn balanced_masks(n_sites: usize) -> Vec<u64> {
    (0u64..(1u64 << n_sites))
        .filter(|mask| mask.count_ones() as usize == n_sites / 2)
        .collect()
}

/// The [`SpinConfig`] of a bit mask (`bit i` set = site `i` up).
fn spin_config(mask: u64, n_sites: usize) -> SpinConfig {
    let spins = (0..n_sites)
        .map(|site| if (mask >> site) & 1 == 1 { 1.0 } else { -1.0 })
        .collect();
    SpinConfig::new(spins).expect("balanced spin configuration")
}

/// `(n - 1)!!`: the number of perfect matchings of the complete graph on `n`.
fn double_factorial(n_sites: usize) -> u64 {
    (1..n_sites).step_by(2).map(|value| value as u64).product()
}

/// Unit-normalised start vector: RVB amplitudes with a deterministic tilt, so
/// the projection does not start on an eigenvector.
fn start_vector(sector: &SpinSector, trial: &RvbWavefunction) -> Vec<f64> {
    let mut vector: Vec<f64> = (0..sector.dim())
        .map(|row| {
            let config = sector.config(row).expect("row inside the sector");
            let amplitude = trial.amplitude(&config).unwrap_or(0.0);
            let tilt = 1.0 + 0.37 * ((row as f64) * 1.7 + 0.4).sin();
            amplitude * tilt
        })
        .collect();
    let length = norm(&vector);
    assert!(length > 0.0, "the start vector must not vanish");
    for value in vector.iter_mut() {
        *value /= length;
    }
    vector
}

/// A coordinate basis vector, used as an orthonormal deflation level.
fn basis_vector(dimension: usize, row: usize) -> Vec<f64> {
    let mut vector = vec![0.0; dimension];
    vector[row] = 1.0;
    vector
}

// ---------------------------------------------------------------------------
// F4-W1: RVB covering sum
// ---------------------------------------------------------------------------

/// Building the covering list is `(N-1)!!` work: the complete graph on `N`
/// sites is the matching graph of the long-bond wavefunction.
fn rvb_construction(c: &mut Criterion) {
    let mut group = c.benchmark_group("rvb_construction");
    for n_sites in [8usize, 10, 12] {
        group.throughput(Throughput::Elements(double_factorial(n_sites)));
        let name = format!("long_bonds_N{n_sites}");
        group.bench_function(name.as_str(), |b| {
            b.iter(|| {
                black_box(
                    RvbWavefunction::ring_with_long_bonds(n_sites, 0.8).expect("long-bond RVB"),
                )
            });
        });
    }
    group.finish();
}

/// Per-amplitude cost of the covering sum (this is the `O(coverings)` inner
/// loop that dominates an SR block at `N = 12`).
fn rvb_observables(c: &mut Criterion) {
    const SITES: usize = 12;
    let state = RvbWavefunction::ring_with_long_bonds(SITES, 0.8).expect("long-bond RVB");
    let config = spin_config(balanced_masks(SITES)[0], SITES);

    let mut group = c.benchmark_group("rvb_observables");
    group.throughput(Throughput::Elements(state.n_coverings() as u64));
    group.bench_function("amplitude_N12", |b| {
        b.iter(|| black_box(state.amplitude(black_box(&config)).expect("amplitude")));
    });
    group.finish();
}

/// `exact_norm_squared` walks every spin configuration against every covering,
/// so its work is `2^N * coverings`; `N = 12` (85 ms) is left to the test.
fn rvb_norm_squared(c: &mut Criterion) {
    let mut group = c.benchmark_group("rvb_norm_squared");
    group.sample_size(10);
    for n_sites in [8usize, 10] {
        let state = RvbWavefunction::ring_with_long_bonds(n_sites, 0.8).expect("long-bond RVB");
        let work = (1u64 << n_sites) * state.n_coverings() as u64;
        group.throughput(Throughput::Elements(work));
        let name = format!("exact_norm_squared_N{n_sites}");
        group.bench_function(name.as_str(), |b| {
            b.iter(|| black_box(state.exact_norm_squared()));
        });
    }
    group.finish();
}

/// One deterministic quadrature block over the whole `S^z = 0` sector plus the
/// SR solve: the unit of work an optimisation step costs at `N = 8`.
fn rvb_sr_block(c: &mut Criterion) {
    const SITES: usize = 8;
    let graph = ring(SITES);
    let configs: Vec<SpinConfig> = balanced_masks(SITES)
        .into_iter()
        .map(|mask| spin_config(mask, SITES))
        .collect();
    let state = RvbWavefunction::ring_with_long_bonds(SITES, 0.5).expect("long-bond RVB");
    let mut optimizer = StochasticReconfiguration::new(0.5, 1e-3, 1e-8, 4).expect("SR optimizer");

    let mut group = c.benchmark_group("rvb_sr_block");
    group.sample_size(10);
    group.throughput(Throughput::Elements(configs.len() as u64));
    group.bench_function("quadrature_N8", |b| {
        b.iter(|| {
            let mut stats = BlockStats::new(state.n_params());
            for config in &configs {
                let amplitude = state.amplitude(config).expect("amplitude");
                if amplitude == 0.0 {
                    continue;
                }
                let energy = state.local_energy(config, &graph).expect("local energy");
                let gradient = [state.dlog_dtheta(config).expect("theta gradient")];
                stats.push_weighted(energy, &gradient, amplitude * amplitude);
            }
            black_box(optimizer.propose(&stats).expect("SR update"))
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// F4-W2: matrix-product states
// ---------------------------------------------------------------------------

/// One amplitude evaluation: `O(sum_i d_i d_{i+1})` contraction work.
fn mps_amplitude(c: &mut Criterion) {
    let mut group = c.benchmark_group("mps_amplitude");
    for (n_sites, bond) in [(12usize, 64usize), (16, 64)] {
        let state = MpsWavefunction::random(n_sites, bond, 0x5EED_0101 ^ n_sites as u64)
            .expect("random MPS");
        let config = spin_config(balanced_masks(n_sites)[0], n_sites);
        group.throughput(Throughput::Elements(state.parameters().len() as u64));
        let name = format!("N{n_sites}_D{bond}");
        group.bench_function(name.as_str(), |b| {
            b.iter(|| black_box(state.amplitude(black_box(&config)).expect("amplitude")));
        });
    }
    group.finish();
}

/// One local energy: `n_bonds` amplitudes plus the bond ratios, the hot spot of
/// an MPS variational step.
fn mps_local_energy(c: &mut Criterion) {
    const SITES: usize = 16;
    const BOND: usize = 64;
    let graph = chain(SITES);
    let state = MpsWavefunction::random(SITES, BOND, 0x5EED_0202).expect("random MPS");
    let config = spin_config(balanced_masks(SITES)[0], SITES);
    let work: u64 = state
        .bond_dimensions()
        .windows(2)
        .map(|pair| (pair[0] * pair[1]) as u64)
        .sum::<u64>()
        * (SITES as u64 - 1);

    let mut group = c.benchmark_group("mps_local_energy");
    group.throughput(Throughput::Elements(work));
    group.bench_function("N16_D64", |b| {
        b.iter(|| {
            black_box(
                state
                    .local_energy(black_box(&config), &graph)
                    .expect("local energy"),
            )
        });
    });
    group.finish();
}

// ---------------------------------------------------------------------------
// F4-W3: shifted power projection
// ---------------------------------------------------------------------------

/// One matvec of `H` and of the shifted `(Lambda - H)`, in the `S^z = 0` sector
/// of the 8-ring (`dim = 70`).
fn power_matvec(c: &mut Criterion) {
    const SITES: usize = 8;
    let graph = ring(SITES);
    let sector = SpinSector::balanced(SITES).expect("balanced sector");
    let lambda = PowerProjector::safe_lambda(&graph, 0.1).expect("safe lambda");
    let projector = PowerProjector::new(&graph, &sector, lambda).expect("projector");
    let input = start_vector(&sector, &RvbWavefunction::ring(SITES).expect("ring RVB"));
    let mut output = vec![0.0; sector.dim()];
    let work = (sector.dim() * graph.bonds().len()) as u64;

    let mut group = c.benchmark_group("power_matvec");
    group.throughput(Throughput::Elements(work));
    group.bench_function("hamiltonian_N8", |b| {
        b.iter(|| {
            projector
                .hamiltonian(black_box(&input), black_box(&mut output))
                .expect("Hamiltonian matvec")
        });
    });
    group.bench_function("shifted_N8", |b| {
        b.iter(|| {
            projector
                .apply(black_box(&input), black_box(&mut output))
                .expect("shifted matvec")
        });
    });
    group.finish();
}

/// `steps` iteration steps with and without two retained levels, i.e. the price
/// of the Gram-Schmidt re-orthonormalisation per step.
fn power_projection(c: &mut Criterion) {
    const SITES: usize = 8;
    const STEPS: usize = 500;
    let graph = ring(SITES);
    let sector = SpinSector::balanced(SITES).expect("balanced sector");
    let lambda = PowerProjector::safe_lambda(&graph, 0.1).expect("safe lambda");
    let projector = PowerProjector::new(&graph, &sector, lambda).expect("projector");
    let start = start_vector(&sector, &RvbWavefunction::ring(SITES).expect("ring RVB"));
    let retained: Vec<Vec<f64>> = (0..2).map(|row| basis_vector(sector.dim(), row)).collect();

    let mut group = c.benchmark_group("power_projection");
    group.sample_size(10);
    group.throughput(Throughput::Elements(STEPS as u64));
    group.bench_function("N8_500_steps_no_deflation", |b| {
        b.iter(|| {
            black_box(
                projector
                    .project(black_box(&start), STEPS, &[])
                    .expect("projection"),
            )
        });
    });
    group.bench_function("N8_500_steps_2_deflated", |b| {
        b.iter(|| {
            black_box(
                projector
                    .project(black_box(&start), STEPS, &retained)
                    .expect("projection"),
            )
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    rvb_construction,
    rvb_observables,
    rvb_norm_squared,
    rvb_sr_block,
    mps_amplitude,
    mps_local_energy,
    power_matvec,
    power_projection,
);
criterion_main!(benches);
