//! Lattice CT-AUX validation against exact diagonalization of the Hubbard
//! chain at half filling.
//!
//! Eq. (86) gives the interaction energy per site:
//! `(K - <k>) / (beta N) = U <n_up n_down - (n_up+n_down)/2>`.

use carlo_rs::{FromParams, Params, RayonBackend, Results, RunConfig, Scheduler};
use qmc_rs::fermion::CtauxHubbard;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::fermion_ctint::exact_hubbard;

fn params(sites: usize, beta: f64, interaction: f64) -> Params {
    let mut params = Params::new();
    params.set("beta", beta);
    params.set("U", interaction);
    params.set("t", 1.0);
    // Half filling for the physical H = ... + U n n is mu = U/2.
    params.set("mu", 0.5 * interaction);
    params.set("proposals_per_sweep", 16);
    params.set("topology", "chain");
    params.set("L", sites);
    params.set("pbc", false);
    params
}

fn run(params: &Params, seed: u64, measurements: u64) -> Results {
    let config = RunConfig {
        thermalization_sweeps: 2_000,
        measurement_sweeps: measurements,
        binsize: 100,
        base_seed: seed,
        ..Default::default()
    };
    Scheduler::new(RayonBackend::new(1), config).run_one::<CtauxHubbard>(params)
}

fn signed(results: &Results, name: &str) -> f64 {
    results.get(name).expect("signed observable").mean
        / results.get("CtauxAverageSign").expect("average sign").mean
}

fn exact_interaction_per_site(sites: usize, beta: f64, interaction: f64) -> f64 {
    let (density, double) = exact_hubbard(sites, beta, 1.0, interaction, 0.0);
    interaction * (double - 0.5 * density)
}

#[test]
fn two_site_half_filled_chain_matches_ed() {
    let (sites, beta, interaction) = (2, 1.0, 0.5);
    let exact = exact_interaction_per_site(sites, beta, interaction);
    let results = run(&params(sites, beta, interaction), 2026, 20_000);
    let measured = signed(&results, "CtauxInteractionEnergySigned");
    assert!(
        (measured - exact).abs() < 0.02,
        "interaction {measured} vs exact {exact}"
    );
    let sign = results.get("CtauxAverageSign").expect("sign").mean;
    assert!(sign > 0.5, "average sign {sign}");
}

#[test]
fn four_site_half_filled_chain_matches_ed() {
    let (sites, beta, interaction) = (4, 1.0, 0.5);
    let exact = exact_interaction_per_site(sites, beta, interaction);
    let results = run(&params(sites, beta, interaction), 0xCA4, 20_000);
    let measured = signed(&results, "CtauxInteractionEnergySigned");
    assert!(
        (measured - exact).abs() < 0.04,
        "interaction {measured} vs exact {exact}"
    );
    let sign = results.get("CtauxAverageSign").expect("sign").mean;
    assert!(sign > 0.1, "average sign {sign}");
}

#[test]
fn same_seed_is_bitwise_reproducible() {
    let params = params(2, 1.0, 0.5);
    let config = RunConfig {
        thermalization_sweeps: 100,
        measurement_sweeps: 500,
        binsize: 25,
        base_seed: 77,
        ..Default::default()
    };
    let first =
        Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<CtauxHubbard>(&params);
    let second = Scheduler::new(RayonBackend::new(1), config).run_one::<CtauxHubbard>(&params);
    for name in [
        "CtauxAverageSign",
        "CtauxExpansionOrder",
        "CtauxInteractionEnergySigned",
    ] {
        let left = first.get(name).expect("first run");
        let right = second.get(name).expect("second run");
        assert_eq!(
            left.mean.to_bits(),
            right.mean.to_bits(),
            "{name}: mean is not bitwise reproducible"
        );
        assert_eq!(
            left.stderr.to_bits(),
            right.stderr.to_bits(),
            "{name}: stderr is not bitwise reproducible"
        );
    }
}

#[test]
fn invalid_parameters_are_rejected() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    let mut bad = params(2, 1.0, 0.0);
    assert!(CtauxHubbard::from_params(&bad, &mut rng).is_err());
    bad = params(2, -1.0, 0.5);
    assert!(CtauxHubbard::from_params(&bad, &mut rng).is_err());
    bad = params(2, 1.0, 0.5);
    bad.set("K", 0.0);
    assert!(CtauxHubbard::from_params(&bad, &mut rng).is_err());
    bad = params(2, 1.0, 0.5);
    bad.set("proposals_per_sweep", 0);
    assert!(CtauxHubbard::from_params(&bad, &mut rng).is_err());
}
