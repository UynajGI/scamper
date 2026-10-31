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

use qmc_rs::lattice::boson::{BoseWormModel, BoseWormSampler, BosonWorm};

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

// ── Winding numbers, superfluid density, circulation ─────────────────────

/// Column layout of [`worm_torus_sample`].
const DENSITY: usize = 0;
const PAIR: usize = 1;
const ENERGY: usize = 2;
const WINDING_X: usize = 3;
const WINDING_Y: usize = 4;
const WINDING_SQUARED: usize = 5;
const SUPERFLUID: usize = 6;
const WINDING_X_SQUARED: usize = 7;
const WINDING_Y_SQUARED: usize = 8;
const TORUS_COLUMNS: usize = 9;

/// Worm averages on a periodic lattice with batch-means standard errors.
///
/// The winding columns are NaN where the geometry carries no integer winding
/// (a missing or length-two periodic direction), so the batch means propagate
/// the "undefined" marker instead of inventing a number.
#[derive(Default, Debug)]
struct TorusResult {
    means: [f64; TORUS_COLUMNS],
    errors: [f64; TORUS_COLUMNS],
    circulation_acceptance: f64,
    kinks: usize,
}

fn worm_torus_sample(
    model: BoseWormModel,
    seed: u64,
    burn: usize,
    samples: usize,
    batches: usize,
) -> TorusResult {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = BoseWormSampler::new(model, &mut rng).expect("sampler");
    for _ in 0..burn {
        sampler.sweep(&mut rng);
        if !sampler.is_closed() {
            sampler.close_worm(&mut rng);
        }
    }
    let batch = (samples / batches).max(1);
    let mut rows = Vec::with_capacity(batches);
    for _ in 0..batches {
        let mut sums = [0.0f64; TORUS_COLUMNS];
        for _ in 0..batch {
            sampler.sweep(&mut rng);
            if !sampler.is_closed() {
                sampler.close_worm(&mut rng);
            }
            let winding_x = sampler.winding(0).map_or(f64::NAN, f64::from);
            let winding_y = sampler.winding(1).map_or(f64::NAN, f64::from);
            sums[DENSITY] += sampler.density(0);
            sums[PAIR] += sampler.pair(0, 1);
            sums[ENERGY] += sampler.energy();
            sums[WINDING_X] += winding_x;
            sums[WINDING_Y] += winding_y;
            sums[WINDING_SQUARED] += sampler.winding_squared().unwrap_or(f64::NAN);
            sums[SUPERFLUID] += sampler.superfluid_density().unwrap_or(f64::NAN);
            sums[WINDING_X_SQUARED] += winding_x * winding_x;
            sums[WINDING_Y_SQUARED] += winding_y * winding_y;
        }
        rows.push(sums.map(|sum| sum / batch as f64));
    }
    let mut result = TorusResult::default();
    let count = rows.len() as f64;
    for column in 0..TORUS_COLUMNS {
        let mean = rows.iter().map(|row| row[column]).sum::<f64>() / count;
        let variance = rows
            .iter()
            .map(|row| (row[column] - mean).powi(2))
            .sum::<f64>()
            / (count - 1.0).max(1.0);
        result.means[column] = mean;
        result.errors[column] = (variance / count).sqrt();
    }
    result.circulation_acceptance = sampler.stats().circulation_acceptance();
    result.kinks = sampler.kink_count();
    result
}

/// Displacement of a particle hopping `lose -> gain` along one periodic axis.
///
/// This mirrors the convention of `BoseWormSampler::winding` (the axis
/// coordinate is `(site / step) % length`); it is used only to build the
/// twisted Hamiltonian below, so it is an independent implementation of the
/// same geometry rather than a re-export.
fn axis_displacement(step: usize, length: usize, lose: usize, gain: usize) -> i8 {
    if length < 3 {
        return 0;
    }
    let coordinate = (lose / step) % length;
    let forward = if coordinate + 1 < length {
        lose + step
    } else {
        lose - (length - 1) * step
    };
    let backward = if coordinate > 0 {
        lose - step
    } else {
        lose + (length - 1) * step
    };
    if gain == forward {
        1
    } else if gain == backward {
        -1
    } else {
        0
    }
}

/// Exact `<-W^2>` from a twisted diagonalization.
///
/// A uniform Peierls phase `theta` on every `+axis` hop multiplies the weight of
/// a worldline configuration by `exp(i theta J)` with `J = L W` the total
/// displacement, so `-d^2 log Z / d theta^2 = L^2 <W^2>`. The twisted
/// Hamiltonian is `R + i I` with `R` real symmetric and `I` real antisymmetric;
/// its spectrum is obtained from the real symmetric block
/// `[[R, -I], [I, R]]`, whose eigenvalues are those of `R + i I`, each twice.
fn exact_winding_squared(model: &BoseHubbardModel, step: usize, length: usize) -> f64 {
    let dimension = model.dimension();
    let beta = model.beta();
    let hamiltonian = model.hamiltonian();
    let basis = model.basis();
    let log_partition = |theta: f64| {
        let mut block = DMatrix::zeros(2 * dimension, 2 * dimension);
        for state in 0..dimension {
            let diagonal = hamiltonian[state * dimension + state];
            block[(state, state)] = diagonal;
            block[(state + dimension, state + dimension)] = diagonal;
        }
        for first in 0..dimension {
            for second in (first + 1)..dimension {
                let value = hamiltonian[first * dimension + second];
                if value == 0.0 {
                    continue;
                }
                let mut lose = usize::MAX;
                let mut gain = usize::MAX;
                for (site, (before, after)) in
                    basis[first].iter().zip(basis[second].iter()).enumerate()
                {
                    match after.cmp(before) {
                        std::cmp::Ordering::Greater => gain = site,
                        std::cmp::Ordering::Less => lose = site,
                        std::cmp::Ordering::Equal => {}
                    }
                }
                if lose == usize::MAX || gain == usize::MAX {
                    continue;
                }
                let displacement = f64::from(axis_displacement(step, length, lose, gain));
                let real = value * (theta * displacement).cos();
                let imaginary = value * (theta * displacement).sin();
                block[(first, second)] = real;
                block[(second, first)] = real;
                block[(first + dimension, second + dimension)] = real;
                block[(second + dimension, first + dimension)] = real;
                block[(first, second + dimension)] = -imaginary;
                block[(second + dimension, first)] = -imaginary;
                block[(first + dimension, second)] = imaginary;
                block[(second, first + dimension)] = imaginary;
            }
        }
        let eigen = SymmetricEigen::new(block);
        let partition = eigen
            .eigenvalues
            .iter()
            .map(|value| (-beta * value).exp())
            .sum::<f64>();
        (0.5 * partition).ln()
    };
    let step_theta = 0.1;
    let second = (log_partition(step_theta) - 2.0 * log_partition(0.0)
        + log_partition(-step_theta))
        / (step_theta * step_theta);
    -second / (length * length) as f64
}

/// The mandated two-by-two torus reference: `t = 1, U = 3, mu = 0.5,
/// N_max = 2, beta = 2` against the dense grand-canonical kernel (dimension 81),
/// now with the circulation move active.
///
/// The circulation move is a new closed-sector update, so this is the
/// correctness test for it: it must leave the density, the nearest-neighbour
/// pair occupation and the energy at their exact values while actually being
/// accepted. The two-by-two torus itself cannot carry a winding estimate: each
/// periodic direction has length two, which `CsrGraph` stores as one doubled
/// bond of weight two, so a hop in `+x` and a hop in `-x` are the same directed
/// edge (see the `BoseWormSampler::winding` documentation).
#[test]
fn worm_two_by_two_torus_grand_canonical_matches_ed() {
    let graph = CsrGraph::square(2, 2, true).expect("square");
    let reference = BoseHubbardModel::grand_canonical(graph.clone(), 1.0, 3.0, 0.5, 2, 2.0, 32)
        .expect("reference");
    assert_eq!(reference.dimension(), 81);
    let (expected_density, expected_pair, expected_energy) = exact(&reference);
    let model = BoseWormModel::new(graph, 1.0, 3.0, 0.5, 2, 2.0).expect("worm model");
    assert!(model.is_cyclic());
    assert!(model.has_degenerate_periodic_axis());
    let result = worm_torus_sample(model, 6_007, 4_000, 80_000, 20);
    println!("two-by-two torus: {result:?}");
    println!("ED: density {expected_density} pair {expected_pair} energy {expected_energy}");
    assert!(
        (result.means[DENSITY] - expected_density).abs() < 0.012,
        "density {} +- {} vs ED {expected_density}",
        result.means[DENSITY],
        result.errors[DENSITY]
    );
    assert!(
        (result.means[PAIR] - expected_pair).abs() < 0.015,
        "pair {} +- {} vs ED {expected_pair}",
        result.means[PAIR],
        result.errors[PAIR]
    );
    // The energy estimator has a large variance in this regime (the expansion
    // order fluctuates strongly at U = 3, beta = 2 on four sites), so the
    // tolerance is three times the observed batch-means error.
    assert!(
        (result.means[ENERGY] - expected_energy).abs() < 3.0 * result.errors[ENERGY].max(0.03),
        "energy {} +- {} vs ED {expected_energy}",
        result.means[ENERGY],
        result.errors[ENERGY]
    );
    assert!(
        result.circulation_acceptance > 0.0,
        "the circulation move was never accepted"
    );
    // A length-two periodic direction has no integer winding: the columns are
    // reported as undefined rather than as a fabricated zero.
    assert!(result.means[WINDING_X].is_nan());
    assert!(result.means[WINDING_SQUARED].is_nan());
    assert!(result.means[SUPERFLUID].is_nan());
}

/// Exact winding validation in two dimensions. The `4 x 2` torus is bipartite
/// (so every worldline has an even number of hops and the pair birth/death
/// moves are ergodic in the expansion order) and its `x` direction has period
/// four, which carries an integer winding; the `y` direction has period two and
/// therefore no winding.
#[test]
fn worm_winding_along_x_matches_twisted_ed() {
    let graph = CsrGraph::hypercubic(&[4, 2], true).expect("torus");
    let reference = BoseHubbardModel::grand_canonical(graph.clone(), 1.0, 3.0, 0.5, 1, 2.0, 32)
        .expect("reference");
    assert_eq!(reference.dimension(), 256);
    let expected = exact_winding_squared(&reference, 1, 4);
    let model = BoseWormModel::new(graph, 1.0, 3.0, 0.5, 1, 2.0).expect("worm model");
    assert_eq!(model.winding_axis_length(0), Some(4));
    assert!(model.has_degenerate_periodic_axis());
    let result = worm_torus_sample(model, 8_009, 4_000, 60_000, 30);
    println!("four-by-two torus (x): {result:?}");
    println!("exact <W_x^2> = {expected}");
    let error = result.errors[WINDING_X_SQUARED].max(1e-3);
    assert!(
        (result.means[WINDING_X_SQUARED] - expected).abs() < 4.0 * error + 0.05 * expected,
        "<W_x^2> = {} +- {} vs exact {expected}",
        result.means[WINDING_X_SQUARED],
        result.errors[WINDING_X_SQUARED]
    );
    let mean_error = result.errors[WINDING_X].max(1e-3);
    assert!(
        result.means[WINDING_X].abs() < 4.0 * mean_error,
        "<W_x> = {} +- {} must vanish",
        result.means[WINDING_X],
        result.errors[WINDING_X]
    );
    assert!(result.circulation_acceptance > 0.0);
}

/// The transposed `2 x 4` torus: the non-degenerate direction is now `y`, with
/// site step two, which checks that the axis reconstruction is not hard-wired to
/// a unit site step.
#[test]
fn worm_winding_along_y_matches_twisted_ed() {
    let graph = CsrGraph::hypercubic(&[2, 4], true).expect("torus");
    // `slices = 128` only affects the reference kernel, which the winding
    // anchor does not use; the dense positivity check of the reference is
    // roundoff limited for this basis ordering at 32 slices.
    let reference = BoseHubbardModel::grand_canonical(graph.clone(), 1.0, 3.0, 0.5, 1, 2.0, 128)
        .expect("reference");
    assert_eq!(reference.dimension(), 256);
    let expected = exact_winding_squared(&reference, 2, 4);
    let model = BoseWormModel::new(graph, 1.0, 3.0, 0.5, 1, 2.0).expect("worm model");
    assert_eq!(model.winding_axis_length(1), Some(4));
    assert!(model.has_degenerate_periodic_axis());
    let result = worm_torus_sample(model, 9_011, 4_000, 60_000, 30);
    println!("two-by-four torus (y): {result:?}");
    println!("exact <W_y^2> = {expected}");
    let error = result.errors[WINDING_Y_SQUARED].max(1e-3);
    assert!(
        (result.means[WINDING_Y_SQUARED] - expected).abs() < 4.0 * error + 0.05 * expected,
        "<W_y^2> = {} +- {} vs exact {expected}",
        result.means[WINDING_Y_SQUARED],
        result.errors[WINDING_Y_SQUARED]
    );
    let mean_error = result.errors[WINDING_Y].max(1e-3);
    assert!(
        result.means[WINDING_Y].abs() < 4.0 * mean_error,
        "<W_y> = {} +- {} must vanish",
        result.means[WINDING_Y],
        result.errors[WINDING_Y]
    );
    assert!(result.circulation_acceptance > 0.0);
}

/// Winding sanity on a fully non-degenerate, bipartite two-dimensional torus:
/// both axes carry an integer winding number, `<W_mu> = 0` by time reversal, the
/// moments agree by the `x <-> y` symmetry of the square geometry, and the
/// circulation move keeps resampling the winding sector.
#[test]
fn worm_four_by_four_torus_winding_moments_are_sane() {
    let graph = CsrGraph::square(4, 4, true).expect("square");
    let model = BoseWormModel::new(graph, 1.0, 3.0, 0.5, 1, 2.0).expect("worm model");
    assert_eq!(model.winding_axis_count(), 2);
    assert!(!model.has_degenerate_periodic_axis());
    let result = worm_torus_sample(model, 13_013, 4_000, 80_000, 40);
    println!("four-by-four torus: {result:?}");
    for (column, name) in [(WINDING_X, "x"), (WINDING_Y, "y")] {
        let error = result.errors[column].max(1e-3);
        assert!(
            result.means[column].abs() < 4.0 * error,
            "<W_{name}> = {} +- {} must vanish",
            result.means[column],
            result.errors[column]
        );
    }
    assert!(
        result.means[WINDING_SQUARED] > 0.0,
        "<W^2> = {} must be positive",
        result.means[WINDING_SQUARED]
    );
    assert!(
        result.means[SUPERFLUID] > 0.0,
        "rho_s = {} must be positive",
        result.means[SUPERFLUID]
    );
    let scatter = (result.means[WINDING_X_SQUARED] - result.means[WINDING_Y_SQUARED]).abs();
    let error = (result.errors[WINDING_X_SQUARED].powi(2)
        + result.errors[WINDING_Y_SQUARED].powi(2))
    .sqrt()
    .max(1e-3);
    assert!(
        scatter < 4.0 * error,
        "<W_x^2> = {} +- {} and <W_y^2> = {} +- {} must agree by symmetry",
        result.means[WINDING_X_SQUARED],
        result.errors[WINDING_X_SQUARED],
        result.means[WINDING_Y_SQUARED],
        result.errors[WINDING_Y_SQUARED]
    );
    // <W^2> = <W_x^2> + <W_y^2> by construction, and the helicity density is
    // the L^2-weighted sum over the two axes.
    let expected_helicity = 16.0
        * (result.means[WINDING_X_SQUARED] + result.means[WINDING_Y_SQUARED])
        / (2.0 * 2.0 * 16.0);
    assert!(
        (result.means[SUPERFLUID] - expected_helicity).abs() < 1e-9,
        "rho_s must equal the winding combination"
    );
    assert!(result.circulation_acceptance > 0.0);
    assert!(result.kinks > 0);
}

/// The new observables are stable columns of the Carlo.rs adapter and are
/// bitwise reproducible for the same seed.
#[test]
fn worm_winding_observables_are_bitwise_reproducible() {
    let mut params = Params::new();
    params.set("beta", 2.0);
    params.set("t", 1.0);
    params.set("U", 3.0);
    params.set("mu", 0.5);
    params.set("max_occupation", 1);
    params.set("topology", "square");
    params.set("Lx", 4);
    params.set("Ly", 4);
    params.set("pbc", true);
    let config = RunConfig {
        thermalization_sweeps: 2_000,
        measurement_sweeps: 4_000,
        binsize: 50,
        base_seed: 43,
        ..Default::default()
    };
    let first: Results =
        Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<BosonWorm>(&params);
    let second: Results =
        Scheduler::new(RayonBackend::new(1), config).run_one::<BosonWorm>(&params);
    for name in [
        "BosonWormWindingX",
        "BosonWormWindingY",
        "BosonWormWindingSquared",
        "BosonWormSuperfluidDensity",
    ] {
        let left = first.get(name).expect(name).mean;
        let right = second.get(name).expect(name).mean;
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "{name} is not reproducible"
        );
    }
    let moment = first
        .get("BosonWormWindingSquared")
        .expect("winding moment")
        .mean;
    assert!(moment > 0.0, "<W^2> = {moment} must be positive");
    assert!(
        first
            .get("BosonWormCirculationAcceptance")
            .expect("circulation acceptance")
            .mean
            > 0.0
    );
}
