//! GFMC scheduler integration: the branching DMC propagator exposed as a
//! first-class Green's-function Monte Carlo task.

use carlo_rs::{Context, MonteCarlo, Run, RunConfig, RunId, TaskId};
use qmc_rs::variational::{
    ContinuumHamiltonian, DmcKernel, GaussianTrap, GfmcKernel, HarmonicJastrow, HarmonicTrap,
    PairPotential, Product, DIM, GFMC_NAME,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

type Rng = Xoshiro256PlusPlus;

const OMEGA: f64 = 1.2;
const SPRING: f64 = 0.6;
const OMEGA_REL: f64 = 1.624807680927192;
const EXACT_GROUND_STATE: f64 = 1.5 * (OMEGA + OMEGA_REL);

fn pair_trap_hamiltonian() -> ContinuumHamiltonian {
    ContinuumHamiltonian::new(
        Some(HarmonicTrap::new(OMEGA, [0.0; DIM]).unwrap()),
        Some(PairPotential::Harmonic {
            spring_constant: SPRING,
        }),
    )
    .unwrap()
}

fn exact_trial_state() -> Product<GaussianTrap, HarmonicJastrow> {
    Product::new(
        GaussianTrap::new(OMEGA / 2.0, [0.0; DIM]).unwrap(),
        HarmonicJastrow::new((OMEGA_REL - OMEGA) / 4.0).unwrap(),
    )
}

#[test]
fn exact_state_gfmc_task_reports_the_ground_state_energy() {
    let mut rng = Rng::seed_from_u64(0x6F3C);
    let kernel = DmcKernel::new(
        exact_trial_state(),
        pair_trap_hamiltonian(),
        32,
        2,
        0.02,
        5,
        EXACT_GROUND_STATE,
        1.2,
        &mut rng,
    )
    .expect("dmc kernel");
    let gfmc = GfmcKernel::from_dmc(kernel);
    assert_eq!(gfmc.name(), GFMC_NAME);

    let context = Context::new_with_binsize(Rng::seed_from_u64(0x6F3C ^ 0xBEEF), 20, 10);
    let config = RunConfig {
        thermalization_sweeps: 200,
        measurement_sweeps: 1_000,
        binsize: 20,
        ..RunConfig::default()
    };
    let mut run = Run::from_parts(context, gfmc, TaskId::new(0), RunId::new(0), config);
    run.run(1_200);
    let estimates = run.context_mut().finalize_measurements();

    let mixed = &estimates["GfmcMixedEnergy"];
    assert!(
        (mixed.mean - EXACT_GROUND_STATE).abs() < 1e-10,
        "mixed GFMC energy {} vs exact {EXACT_GROUND_STATE}",
        mixed.mean
    );
    let pure = &estimates["GfmcPureEnergy"];
    assert!(
        (pure.mean - EXACT_GROUND_STATE).abs() < 1e-10,
        "pure GFMC energy {} vs exact {EXACT_GROUND_STATE}",
        pure.mean
    );
    let population = &estimates["GfmcPopulation"];
    assert!(
        (population.mean - 32.0).abs() < 1e-10,
        "an exact eigenstate has unit branching growth, population {}",
        population.mean
    );
    assert!(estimates["GfmcAcceptance"].mean > 0.0);
    assert!(estimates.contains_key("GfmcBirths"));
    assert!(estimates.contains_key("GfmcDeaths"));
    assert_eq!(estimates["GfmcNodeRejections"].mean, 0.0);
}
