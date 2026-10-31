//! Canonical Bose–Hubbard path-integral QMC against exact diagonalization.

use carlo_rs::{Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::{BoseHubbardModel, BosonGrandPimc, BosonPimc, BosonPimcSampler};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Exact `(<n_0>, <n_0 n_1>, <H>)` in the model's canonical sector.
fn exact(model: &BoseHubbardModel) -> (f64, f64, f64) {
    let dimension = model.dimension();
    let hamiltonian = DMatrix::from_row_slice(dimension, dimension, model.hamiltonian());
    let eigen = SymmetricEigen::new(hamiltonian);
    let beta = model.beta();
    let mut partition = 0.0;
    let mut density = 0.0;
    let mut pair = 0.0;
    let mut energy = 0.0;
    for level in 0..dimension {
        let weight = (-beta * eigen.eigenvalues[level]).exp();
        partition += weight;
        energy += weight * eigen.eigenvalues[level];
        for state in 0..dimension {
            let probability = eigen.eigenvectors[(state, level)].powi(2);
            let n0 = model.occupation(state, 0);
            let n1 = model.occupation(state, 1);
            density += weight * probability * n0;
            pair += weight * probability * n0 * n1;
        }
    }
    (density / partition, pair / partition, energy / partition)
}

fn sample(
    model: BoseHubbardModel,
    seed: u64,
    burn_in: usize,
    samples: usize,
) -> (f64, f64, f64, f64) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = BosonPimcSampler::new(model, &mut rng).expect("sampler");
    for _ in 0..burn_in {
        sampler.sweep(&mut rng);
    }
    let mut density = 0.0;
    let mut pair = 0.0;
    let mut energy = 0.0;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        density += sampler.density(0);
        pair += sampler.pair(0, 1);
        energy += sampler.energy();
    }
    (
        density / samples as f64,
        pair / samples as f64,
        energy / samples as f64,
        sampler.acceptance(),
    )
}

#[test]
fn two_site_canonical_matches_ed() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let model = BoseHubbardModel::new(graph, 1.0, 3.0, 0.5, 2, 2, 2.0, 32).expect("model");
    let (expected_density, expected_pair, expected_energy) = exact(&model);
    let (density, pair, energy, acceptance) = sample(model, 17, 2_000, 20_000);
    assert!((density - expected_density).abs() < 0.03);
    assert!((pair - expected_pair).abs() < 0.03);
    assert!(
        (energy - expected_energy).abs() < 0.05,
        "energy {energy} vs ED {expected_energy}"
    );
    assert!(acceptance > 0.0);
}

#[test]
fn hard_core_four_site_chain_matches_ed() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = BoseHubbardModel::new(graph, 1.0, 0.0, 0.0, 1, 2, 2.0, 4).expect("model");
    let (expected_density, expected_pair, expected_energy) = exact(&model);
    let (density, pair, energy, acceptance) = sample(model, 23, 5_000, 200_000);
    assert!((density - expected_density).abs() < 0.03);
    assert!((pair - expected_pair).abs() < 0.03);
    assert!(
        (energy - expected_energy).abs() < 0.05,
        "energy {energy} vs ED {expected_energy}"
    );
    assert!(acceptance > 0.0);
}

#[test]
fn adapter_is_bitwise_reproducible() {
    let mut params = Params::new();
    params.set("beta", 2.0);
    params.set("t", 1.0);
    params.set("U", 0.0);
    params.set("max_occupation", 1);
    params.set("particles", 2);
    params.set("slices", 32);
    params.set("topology", "chain");
    params.set("L", 4);
    params.set("pbc", false);
    let config = RunConfig {
        thermalization_sweeps: 500,
        measurement_sweeps: 4_000,
        binsize: 50,
        base_seed: 31,
        ..Default::default()
    };
    let first: Results =
        Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<BosonPimc>(&params);
    let second: Results =
        Scheduler::new(RayonBackend::new(1), config).run_one::<BosonPimc>(&params);
    assert_eq!(
        first.get("BosonEnergy").expect("energy").mean.to_bits(),
        second.get("BosonEnergy").expect("energy").mean.to_bits()
    );
}

#[test]
fn rejects_invalid_models() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    assert!(BoseHubbardModel::new(graph.clone(), -1.0, 1.0, 0.0, 1, 1, 2.0, 8).is_err());
    assert!(BoseHubbardModel::new(graph.clone(), 1.0, 1.0, 0.0, 0, 1, 2.0, 8).is_err());
    assert!(BoseHubbardModel::new(graph.clone(), 1.0, 1.0, 0.0, 1, 3, 2.0, 8).is_err());
    assert!(BoseHubbardModel::new(graph, 1.0, 1.0, 0.0, 1, 1, 2.0, 0).is_err());
}

#[test]
fn square_lattice_canonical_path_sampler_matches_ed() {
    let graph = CsrGraph::square(2, 2, false).expect("square");
    let model = BoseHubbardModel::new(graph, 1.0, 2.0, 0.5, 2, 2, 2.0, 32).expect("model");
    let (expected_density, expected_pair, expected_energy) = exact(&model);
    let (density, pair, energy, acceptance) = sample(model, 61, 5_000, 40_000);
    assert!((density - expected_density).abs() < 0.03, "density");
    assert!((pair - expected_pair).abs() < 0.03, "pair");
    assert!(
        (energy - expected_energy).abs() < 0.05,
        "energy {energy} vs ED {expected_energy}"
    );
    assert!(acceptance > 0.0);
}

#[test]
fn grand_canonical_two_site_matches_ed() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let model = BoseHubbardModel::grand_canonical(graph, 1.0, 3.0, 0.5, 2, 2.0, 32).expect("model");
    let (expected_density, expected_pair, expected_energy) = exact(&model);
    let (density, pair, energy, acceptance) = sample(model, 71, 2_000, 20_000);
    assert!(
        (density - expected_density).abs() < 0.03,
        "density {density} vs ED {expected_density}"
    );
    assert!(
        (pair - expected_pair).abs() < 0.03,
        "pair {pair} vs ED {expected_pair}"
    );
    assert!(
        (energy - expected_energy).abs() < 0.05,
        "energy {energy} vs ED {expected_energy}"
    );
    assert!(acceptance > 0.0);
}

#[test]
fn grand_canonical_four_site_chain_matches_ed() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = BoseHubbardModel::grand_canonical(graph, 1.0, 2.0, 0.3, 2, 2.0, 32).expect("model");
    let (expected_density, expected_pair, expected_energy) = exact(&model);
    let (density, pair, energy, acceptance) = sample(model, 73, 5_000, 40_000);
    assert!(
        (density - expected_density).abs() < 0.03,
        "density {density} vs ED {expected_density}"
    );
    assert!(
        (pair - expected_pair).abs() < 0.03,
        "pair {pair} vs ED {expected_pair}"
    );
    assert!(
        (energy - expected_energy).abs() < 0.06,
        "energy {energy} vs ED {expected_energy}"
    );
    assert!(acceptance > 0.0);
}

#[test]
fn grand_canonical_adapter_is_bitwise_reproducible() {
    let mut params = Params::new();
    params.set("beta", 2.0);
    params.set("t", 1.0);
    params.set("U", 2.0);
    params.set("mu", 0.4);
    params.set("max_occupation", 2);
    params.set("slices", 32);
    params.set("topology", "chain");
    params.set("L", 4);
    params.set("pbc", false);
    let config = RunConfig {
        thermalization_sweeps: 500,
        measurement_sweeps: 4_000,
        binsize: 50,
        base_seed: 37,
        ..Default::default()
    };
    let first: Results =
        Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<BosonGrandPimc>(&params);
    let second: Results =
        Scheduler::new(RayonBackend::new(1), config).run_one::<BosonGrandPimc>(&params);
    assert_eq!(
        first
            .get("BosonGrandEnergy")
            .expect("energy")
            .mean
            .to_bits(),
        second
            .get("BosonGrandEnergy")
            .expect("energy")
            .mean
            .to_bits()
    );
    let particles = first.get("BosonGrandParticles").expect("particles").mean;
    assert!(
        (0.0..=8.0).contains(&particles),
        "grand-canonical particle count {particles} outside [0, sites * cutoff]"
    );
}

#[test]
fn grand_canonical_kernel_path_reproduces_the_thermal_density() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let model = BoseHubbardModel::grand_canonical(graph, 1.0, 3.0, 0.5, 2, 2.0, 32).expect("model");
    let (thermal_density, thermal_pair, _) = exact(&model);
    let dimension = model.dimension();
    let mut kernel = DMatrix::zeros(dimension, dimension);
    for row in 0..dimension {
        for column in 0..dimension {
            kernel[(row, column)] = model.kernel(row, column);
        }
    }
    let mut power = DMatrix::identity(dimension, dimension);
    for _ in 0..model.slices() {
        power = &power * &kernel;
    }
    let partition = power.trace();
    let mut density = 0.0;
    let mut pair = 0.0;
    for state in 0..dimension {
        let weight = power[(state, state)];
        density += weight * model.occupation(state, 0);
        pair += weight * model.occupation(state, 0) * model.occupation(state, 1);
    }
    assert!((density / partition - thermal_density).abs() < 1e-10);
    assert!((pair / partition - thermal_pair).abs() < 1e-10);
}

#[test]
fn canonical_and_grand_canonical_adapters_reject_each_other() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let canonical =
        BoseHubbardModel::new(graph.clone(), 1.0, 2.0, 0.0, 2, 2, 2.0, 8).expect("canonical");
    let grand = BoseHubbardModel::grand_canonical(graph, 1.0, 2.0, 0.0, 2, 2.0, 8).expect("grand");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(97);
    assert!(BosonGrandPimc::new(canonical, &mut rng).is_err());
    assert!(BosonPimc::new(grand, &mut rng).is_err());
}

#[test]
fn nearest_neighbor_canonical_path_sampler_matches_its_kernel() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let model = BoseHubbardModel::with_nearest_neighbor(graph, 1.0, 2.0, 0.5, 0.7, 2, 2, 2.0, 32)
        .expect("model");
    let (expected_density, expected_pair, expected_energy) = exact(&model);
    let (density, pair, energy, acceptance) = sample(model, 67, 5_000, 40_000);
    assert!((density - expected_density).abs() < 0.03, "density");
    assert!((pair - expected_pair).abs() < 0.03, "pair");
    assert!(
        (energy - expected_energy).abs() < 0.05,
        "energy {energy} vs ED {expected_energy}"
    );
    assert!(acceptance > 0.0);
}

// ── Continuous-time worldline worm ───────────────────────────────────────

use qmc_rs::lattice::boson::{BoseWormModel, BoseWormSampler};

/// Worm averages with batch-means standard errors and acceptance diagnostics.
fn worm_sample(
    model: BoseWormModel,
    seed: u64,
    burn: usize,
    samples: usize,
    batches: usize,
    worm: bool,
) -> WormResult {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = BoseWormSampler::new(model, &mut rng).expect("sampler");
    sampler.set_worm_enabled(worm, &mut rng);
    for _ in 0..burn {
        sampler.sweep(&mut rng);
        if !sampler.is_closed() {
            sampler.close_worm(&mut rng);
        }
    }
    let batch = (samples / batches).max(1);
    let mut means = Vec::with_capacity(batches);
    for _ in 0..batches {
        let mut density = 0.0;
        let mut pair = 0.0;
        let mut double = 0.0;
        let mut energy = 0.0;
        for _ in 0..batch {
            sampler.sweep(&mut rng);
            if !sampler.is_closed() {
                sampler.close_worm(&mut rng);
            }
            density += sampler.density(0);
            pair += sampler.pair(0, 1);
            double += sampler.mean_double_occupancy();
            energy += sampler.energy();
        }
        means.push([
            density / batch as f64,
            pair / batch as f64,
            double / batch as f64,
            energy / batch as f64,
        ]);
    }
    let mut result = WormResult::default();
    let count = means.len() as f64;
    for column in 0..4 {
        let mean = means.iter().map(|row| row[column]).sum::<f64>() / count;
        let variance = means
            .iter()
            .map(|row| (row[column] - mean).powi(2))
            .sum::<f64>()
            / (count - 1.0).max(1.0);
        result.means[column] = mean;
        result.errors[column] = (variance / count).sqrt();
    }
    let stats = sampler.stats();
    result.head_acceptance = stats.worm_acceptance();
    result.base_acceptance = stats.base_acceptance();
    result.closed_fraction = stats.close_fraction();
    result.kinks = sampler.kink_count();
    result.average_sign = sampler.average_sign();
    result
}

#[derive(Default, Debug)]
struct WormResult {
    means: [f64; 4],
    errors: [f64; 4],
    head_acceptance: f64,
    base_acceptance: f64,
    closed_fraction: f64,
    kinks: usize,
    average_sign: f64,
}

/// The continuous-time worldline sector (base shifts, hopping-event birth and
/// death, hopping-event time relocation) samples the interaction-picture
/// expansion measure: it reproduces the exact diagonalization density, the
/// nearest-neighbour pair occupation and the total energy of the two-site
/// grand-canonical Bose-Hubbard model.
#[test]
fn worm_worldline_path_two_site_grand_canonical_matches_ed() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let reference = BoseHubbardModel::grand_canonical(graph.clone(), 1.0, 3.0, 0.5, 2, 2.0, 32)
        .expect("reference");
    let (expected_density, expected_pair, expected_energy) = exact(&reference);
    let model = BoseWormModel::new(graph, 1.0, 3.0, 0.5, 2, 2.0).expect("worm model");
    let result = worm_sample(model, 4_001, 2_000, 40_000, 20, false);
    println!("two-site worldline path: {result:?}");
    println!("ED: density {expected_density} pair {expected_pair} energy {expected_energy}");
    assert!(
        (result.means[0] - expected_density).abs() < 0.01,
        "density {} +- {} vs ED {expected_density}",
        result.means[0],
        result.errors[0]
    );
    assert!(
        (result.means[1] - expected_pair).abs() < 0.012,
        "pair {} +- {} vs ED {expected_pair}",
        result.means[1],
        result.errors[1]
    );
    assert!(
        (result.means[3] - expected_energy).abs() < 0.03,
        "energy {} +- {} vs ED {expected_energy}",
        result.means[3],
        result.errors[3]
    );
    assert_eq!(result.average_sign, 1.0);
    assert!(result.kinks > 0);
}

/// The same two-site reference with the head/tail worm phase enabled. The phase
/// splits a kink into an `a^dag`/`a` defect pair and recombines it; with the
/// closure-consistent extended weight of `worm.rs` it is accepted at finite rate
/// and must leave the closed-sector distribution untouched.
#[test]
fn worm_head_tail_phase_two_site_grand_canonical_matches_ed() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let reference = BoseHubbardModel::grand_canonical(graph.clone(), 1.0, 3.0, 0.5, 2, 2.0, 32)
        .expect("reference");
    let (expected_density, expected_pair, expected_energy) = exact(&reference);
    let model = BoseWormModel::new(graph, 1.0, 3.0, 0.5, 2, 2.0).expect("worm model");
    let result = worm_sample(model, 4_001, 2_000, 40_000, 20, true);
    println!("two-site worm phase: {result:?}");
    println!("ED: density {expected_density} pair {expected_pair} energy {expected_energy}");
    assert!(
        (result.means[0] - expected_density).abs() < 0.01,
        "density {} +- {} vs ED {expected_density}",
        result.means[0],
        result.errors[0]
    );
    assert!(
        (result.means[1] - expected_pair).abs() < 0.012,
        "pair {} +- {} vs ED {expected_pair}",
        result.means[1],
        result.errors[1]
    );
    assert!(
        (result.means[3] - expected_energy).abs() < 0.03,
        "energy {} +- {} vs ED {expected_energy}",
        result.means[3],
        result.errors[3]
    );
    assert!(result.head_acceptance > 0.0);
    assert!(result.closed_fraction > 0.0);
}

/// Four-site chain, grand-canonical ensemble, with the worm phase enabled. This
/// exercises multi-bond worldlines (birth/death pairs coexist on several bonds,
/// so the `1/m_e` and `1/m_rev` death multiplicities of `try_remove_pair`
/// differ from the two-site case in principle) against the exact diagonalization
/// of the same truncated model.
#[test]
fn worm_four_site_chain_grand_canonical_matches_ed() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let reference = BoseHubbardModel::grand_canonical(graph.clone(), 1.0, 3.0, 0.5, 2, 2.0, 32)
        .expect("reference");
    let (expected_density, expected_pair, expected_energy) = exact(&reference);
    let model = BoseWormModel::new(graph, 1.0, 3.0, 0.5, 2, 2.0).expect("worm model");
    let result = worm_sample(model, 20_117, 4_000, 80_000, 20, true);
    println!("four-site worm phase: {result:?}");
    println!("ED: density {expected_density} pair {expected_pair} energy {expected_energy}");
    assert!(
        (result.means[0] - expected_density).abs() < 0.012,
        "density {} +- {} vs ED {expected_density}",
        result.means[0],
        result.errors[0]
    );
    assert!(
        (result.means[1] - expected_pair).abs() < 0.015,
        "pair {} +- {} vs ED {expected_pair}",
        result.means[1],
        result.errors[1]
    );
    assert!(
        (result.means[3] - expected_energy).abs() < 0.08,
        "energy {} +- {} vs ED {expected_energy}",
        result.means[3],
        result.errors[3]
    );
}
