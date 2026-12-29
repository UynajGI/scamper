//! Throughput of the three solvers of the mixed production-scale set:
//! electron-phonon CT-INT, the rotated-basis post-measurement sampler and
//! Green's-function Monte Carlo (lattice projector plus continuum kernel).
//!
//! Each benchmark times one unit of work and reports it in the natural unit of
//! the solver: one CT-INT proposal sweep, one rotated-basis sweep, one
//! projection step of the lattice walker and one continuum GFMC sweep.

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use qmc_rs::diagrammatic::{EpCtintSampler, HolsteinLattice};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::sse_heisenberg::post_measurement::BondOperator;
use qmc_rs::lattice::sse_heisenberg::{RotatedPostMeasurementHeisenberg, SseHeisenbergModel};
use qmc_rs::variational::kernel::power::{SpinSector, VectorState, WalkerOptions, WalkerProjector};
use qmc_rs::variational::wavefunction::HeisenbergGraph;
use qmc_rs::variational::{
    ContinuumHamiltonian, DmcKernel, GaussianTrap, GfmcKernel, HarmonicJastrow, HarmonicTrap,
    PairPotential, Product, DIM,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn bench_ep_ctint(c: &mut Criterion) {
    let model = HolsteinLattice::new(6, 2, 1.0, -0.35, 1.0, 0.3, 4.0).expect("holstein lattice");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x0E9);
    let mut sampler = EpCtintSampler::new(model, 16).expect("sampler");
    for _ in 0..500 {
        sampler.sweep(&mut rng);
    }
    let mut group = c.benchmark_group("mixed_p2_ep_ctint");
    group.throughput(Throughput::Elements(1));
    group.bench_function("6sites_2flavors_beta4_g0.3_one_sweep", |b| {
        b.iter(|| sampler.sweep(black_box(&mut rng)));
    });
    group.finish();
}

fn bench_rotated_measurement(c: &mut Criterion) {
    let graph = CsrGraph::square(4, 4, true).expect("4x4 periodic square");
    let model = SseHeisenbergModel::new(graph, 1.0, 1.0, 64).expect("model");
    let measured = vec![((0usize, 1usize), vec![BondOperator::singlet()])];
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5EED_0004);
    let mut sampler =
        RotatedPostMeasurementHeisenberg::new(model, measured, &mut rng).expect("sampler");
    let mut group = c.benchmark_group("mixed_p2_rotated_measurement");
    group.throughput(Throughput::Elements(16));
    group.bench_function("4x4_beta1_slices64_one_singlet_one_sweep", |b| {
        b.iter(|| sampler.sweep(black_box(&mut rng)));
    });
    group.finish();
}

fn bench_gfmc(c: &mut Criterion) {
    // Lattice projector: the GFMC counterpart of this codebase.
    let graph = HeisenbergGraph::ring(6, 1.0).expect("6-ring");
    let sector = SpinSector::balanced(6).expect("balanced sector");
    let amplitudes: Vec<f64> = (0..sector.dim())
        .map(|row| {
            let bits = sector.bits(row).expect("row");
            let mut ups = 0usize;
            for site in (0..6).step_by(2) {
                if (bits >> site) & 1 == 1 {
                    ups += 1;
                }
            }
            if ups.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
        })
        .collect();
    let trial = VectorState::new(sector.clone(), amplitudes).expect("trial");
    // `WalkerProjector` exposes the whole projection as `run` (there is no
    // single-step entry point), so the benchmark times one complete run and
    // reports throughput in projection steps: `replicas * (thermalization +
    // measurements)`.
    const WALKERS: usize = 96;
    const THERMALIZATION: usize = 100;
    const MEASUREMENTS: usize = 200;
    const REPLICAS: usize = 4;
    let options = WalkerOptions {
        time_step: 0.02,
        walkers: WALKERS,
        thermalization: THERMALIZATION,
        measurements: MEASUREMENTS,
        replicas: REPLICAS,
        seed: 0x5EED_9001,
        resample_threshold: 0.6,
    };
    let projector = WalkerProjector::new(&trial, &graph, &sector, options).expect("projector");

    // Continuum GFMC on the exact eigenstate of the harmonic pair trap.
    const OMEGA: f64 = 1.2;
    const SPRING: f64 = 0.6;
    const OMEGA_REL: f64 = 1.624_807_680_927_192;
    let exact = 1.5 * (OMEGA + OMEGA_REL);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x6F3C);
    let kernel = DmcKernel::new(
        Product::new(
            GaussianTrap::new(OMEGA / 2.0, [0.0; DIM]).expect("trap"),
            HarmonicJastrow::new((OMEGA_REL - OMEGA) / 4.0).expect("jastrow"),
        ),
        ContinuumHamiltonian::new(
            Some(HarmonicTrap::new(OMEGA, [0.0; DIM]).expect("trap")),
            Some(PairPotential::Harmonic {
                spring_constant: SPRING,
            }),
        )
        .expect("hamiltonian"),
        32,
        2,
        0.02,
        5,
        exact,
        1.2,
        &mut rng,
    )
    .expect("dmc kernel");
    let mut gfmc = GfmcKernel::from_dmc(kernel);

    let mut group = c.benchmark_group("mixed_p2_gfmc");
    group.throughput(Throughput::Elements(
        (REPLICAS * (THERMALIZATION + MEASUREMENTS)) as u64,
    ));
    group.bench_function("lattice_6ring_96walkers_4replicas_one_run", |b| {
        b.iter(|| projector.run().expect("run"));
    });
    group.throughput(Throughput::Elements(32));
    group.bench_function("continuum_pair_trap_32walkers_one_sweep", |b| {
        b.iter(|| gfmc.step(black_box(&mut rng)).expect("step"));
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_ep_ctint,
    bench_rotated_measurement,
    bench_gfmc
);
criterion_main!(benches);
