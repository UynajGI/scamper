//! Throughput benchmarks of the D1 (impurity) critical paths.
//!
//! This target needs `[[bench]] name = "impurity_d1" harness = false` in
//! `QMC.rs/Cargo.toml`; without that entry Cargo compiles it with the libtest
//! harness, which ignores `criterion_main!` and runs zero benchmarks.
//!
//! Two paths are timed, both at the sizes the release scale tests use:
//!
//! * one Metropolis sweep of the multi-orbital CT-HYB solver, at the three- and
//!   four-orbital parameter points of F2-W3/F2-W4,
//! * one sweep of the constrained-path projector on the four- and six-site
//!   rings at `beta = 8`.
//!
//! Criterion reports the wall-clock time of a single sweep; the scale test file
//! `tests/scale_impurity_w6.rs` reports the same quantity as `sweeps/s`
//! (including the per-sweep measurement cost) for the full runs.

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use qmc_rs::fermion::{HubbardModel, ProjectorConfig, ProjectorQmc};
use qmc_rs::graph::CsrGraph;
use qmc_rs::impurity::fermionic::{
    BathLevel, KanamoriInteraction, MultiOrbitalCthyb, MultiOrbitalSiam,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Impurity level of orbital `orbital`, matching the scale tests.
fn epsilon(orbital: usize) -> f64 {
    [-0.35, -0.05, 0.25, 0.10][orbital]
}

/// One bath level per orbital, matching the scale tests.
fn bath_levels(orbital: usize) -> Vec<BathLevel> {
    let levels: &[(f64, f64)] = match orbital {
        0 => &[(0.30, 0.45)],
        1 => &[(-0.40, 0.35)],
        2 => &[(0.15, 0.25)],
        _ => &[(-0.10, 0.30)],
    };
    levels
        .iter()
        .map(|&(energy, coupling)| BathLevel::new(energy, coupling).expect("finite bath level"))
        .collect()
}

/// Impurity model with `orbitals` orbitals and the Kanamori coupling matrix.
fn orbital_model(orbitals: usize, interaction: KanamoriInteraction, beta: f64) -> MultiOrbitalSiam {
    let epsilon: Vec<f64> = (0..orbitals).map(epsilon).collect();
    let mut couplings = vec![vec![0.0; orbitals]; orbitals];
    for (first, row) in couplings.iter_mut().enumerate() {
        for (second, value) in row.iter_mut().enumerate() {
            *value = if first == second {
                interaction.u()
            } else {
                interaction.u_prime()
            };
        }
    }
    let baths: Vec<Vec<BathLevel>> = (0..orbitals).map(bath_levels).collect();
    MultiOrbitalSiam::new(epsilon, couplings, baths, beta).expect("valid impurity model")
}

/// One CT-HYB sweep at the F2-W3 and F2-W4 scale points.
fn cthyb_sweep(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("impurity_cthyb_sweep");
    group.throughput(Throughput::Elements(1));
    // (label, orbitals, beta, Hund coupling)
    let points: [(&str, usize, f64, f64); 2] = [
        ("three_orbital_beta2_kanamori_j025", 3, 2.0, 0.25),
        ("four_orbital_beta4_density_density", 4, 4.0, 0.0),
    ];
    for (label, orbitals, beta, j_hund) in points {
        let interaction = KanamoriInteraction::new(2.0, 2.0 - 2.0 * j_hund, j_hund, j_hund)
            .expect("valid Kanamori");
        let model = if j_hund > 0.0 {
            orbital_model(orbitals, interaction, beta).with_density_density_interaction(interaction)
        } else {
            orbital_model(orbitals, interaction, beta)
                .with_interaction(interaction)
                .expect("a J = 0 interaction has no non-diagonal terms")
        };
        let mut solver = MultiOrbitalCthyb::new(model, 32).expect("valid solver");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5EED_D100 + orbitals as u64);
        // Reach the equilibrium order before the chain is timed.
        for _ in 0..200 {
            solver.sweep(&mut rng);
        }
        group.bench_function(label, |bencher| {
            bencher.iter(|| solver.sweep(&mut rng));
        });
    }
    group.finish();
}

/// One projector sweep on the rings of F3-W4.
fn projector_sweep(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("projector_sweep");
    group.throughput(Throughput::Elements(1));
    let beta = 8.0;
    let delta_tau = 0.05;
    for &(label, sites) in &[("four_site_ring_beta8", 4usize), ("six_site_ring_beta8", 6)] {
        let config = ProjectorConfig {
            beta,
            delta_tau,
            sweeps: 1,
            thermalization: 0,
            bins: 1,
            seed: 0x5EED_D110 + sites as u64,
            forward_walking: None,
        };
        let slices = config.slices().expect("valid delta_tau");
        let model = HubbardModel::new(
            CsrGraph::chain(sites, true).expect("valid lattice"),
            1.0,
            2.0,
            0.0,
            beta,
            slices,
        )
        .expect("valid model");
        let mut sampler = ProjectorQmc::with_free_trial(model, config, sites / 2, sites / 2)
            .expect("supported lattice");
        for _ in 0..20 {
            sampler.sweep();
        }
        group.bench_function(label, |bencher| {
            bencher.iter(|| sampler.sweep());
        });
    }
    group.finish();
}

criterion_group!(benches, cthyb_sweep, projector_sweep);
criterion_main!(benches);
