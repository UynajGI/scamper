//! CT-INT validation against exact diagonalization of the single-impurity
//! Anderson model.
//!
//! The estimator is sign-corrected in post-processing:
//! `<O> = <sign * O> / <sign>`, where `sign = (-1)^order`.
//!
//! The last section validates the general (hybridization-function) CT-INT
//! solver `CtiGeneral<H>` against the finite-bath `CtiSampler` and against
//! exact diagonalization.

use carlo_rs::{FromParams, Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::capabilities::determinant::DeterminantPath;
use qmc_rs::impurity::{
    BathLevel, ClosureBath, CtiGeneral, CtiSampler, CtiSiam, Hybridization, SiamModel,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn params(beta: f64, interaction: f64, impurity_energy: f64, bath: &[(f64, f64)]) -> Params {
    let mut params = Params::new();
    params.set("beta", beta);
    params.set("U", interaction);
    params.set("epsilon_d", impurity_energy);
    params.set("proposals_per_sweep", 16);
    if !bath.is_empty() {
        let energies = bath
            .iter()
            .map(|(energy, _)| energy.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let couplings = bath
            .iter()
            .map(|(_, coupling)| coupling.to_string())
            .collect::<Vec<_>>()
            .join(",");
        params.set("bath_energies", energies);
        params.set("bath_couplings", couplings);
    }
    params
}

fn run(params: &Params, seed: u64) -> Results {
    let config = RunConfig {
        thermalization_sweeps: 2_000,
        measurement_sweeps: 50_000,
        binsize: 100,
        base_seed: seed,
        ..Default::default()
    };
    Scheduler::new(RayonBackend::new(1), config).run_one::<CtiSiam>(params)
}

/// Exact thermal `<n_d up n_d down>` for a finite SIAM.
fn exact_double_occupancy(
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
) -> f64 {
    let hamiltonian = siam_hamiltonian(interaction, impurity_energy, bath);
    let dimension = hamiltonian.nrows();
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let eigen = SymmetricEigen::new(hamiltonian);
    let mut partition = 0.0;
    let mut double = 0.0;
    for level in 0..dimension {
        let weight = (-beta * eigen.eigenvalues[level]).exp();
        partition += weight;
        let mut probability = 0.0;
        for basis in 0..dimension {
            if occupied(basis, 0) == 1 && occupied(basis, 1) == 1 {
                probability += eigen.eigenvectors[(basis, level)].powi(2);
            }
        }
        double += weight * probability;
    }
    double / partition
}

/// Occupation-number Hamiltonian of a finite SIAM.
///
/// Orbital 0 is the impurity spin up, orbital 1 the impurity spin down, and
/// each bath level contributes an `(up, down)` pair after them.
fn siam_hamiltonian(interaction: f64, impurity_energy: f64, bath: &[(f64, f64)]) -> DMatrix<f64> {
    let orbitals = 2 * (1 + bath.len());
    let dimension = 1 << orbitals;
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    for basis in 0..dimension {
        let mut diagonal = impurity_energy * (occupied(basis, 0) + occupied(basis, 1)) as f64;
        for (index, (energy, _)) in bath.iter().enumerate() {
            let up = 2 + 2 * index;
            let down = up + 1;
            diagonal += energy * (occupied(basis, up) + occupied(basis, down)) as f64;
        }
        diagonal += interaction * (occupied(basis, 0) * occupied(basis, 1)) as f64;
        hamiltonian[(basis, basis)] = diagonal;

        for (index, (_, coupling)) in bath.iter().enumerate() {
            let bath_up = 2 + 2 * index;
            let bath_down = bath_up + 1;
            // d_up <-> bath_up
            if occupied(basis, 0) != occupied(basis, bath_up) {
                let flipped = basis ^ (1 << 0) ^ (1 << bath_up);
                let between = (1..bath_up)
                    .filter(|&orbital| occupied(basis, orbital) == 1)
                    .count();
                let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                hamiltonian[(basis, flipped)] += coupling * sign;
            }
            // d_down <-> bath_down
            if occupied(basis, 1) != occupied(basis, bath_down) {
                let flipped = basis ^ (1 << 1) ^ (1 << bath_down);
                let between = (2..bath_down)
                    .filter(|&orbital| occupied(basis, orbital) == 1)
                    .count();
                let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                hamiltonian[(basis, flipped)] += coupling * sign;
            }
        }
    }
    hamiltonian
}

/// Exact thermal `<n_d up>` and `<n_d up n_d down>` of a finite SIAM.
///
/// Both are diagonal in the occupation basis, so the cost is one
/// eigen-decomposition plus `O(2^N)` amplitudes.
fn exact_density_and_double_occupancy(
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
) -> (f64, f64) {
    let hamiltonian = siam_hamiltonian(interaction, impurity_energy, bath);
    let dimension = hamiltonian.nrows();
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let eigen = SymmetricEigen::new(hamiltonian);
    let mut partition = 0.0;
    let mut density = 0.0;
    let mut double = 0.0;
    for level in 0..dimension {
        let weight = (-beta * eigen.eigenvalues[level]).exp();
        partition += weight;
        let mut up = 0.0;
        let mut both = 0.0;
        for basis in 0..dimension {
            let amplitude = eigen.eigenvectors[(basis, level)].powi(2);
            up += amplitude * occupied(basis, 0) as f64;
            both += amplitude * (occupied(basis, 0) * occupied(basis, 1)) as f64;
        }
        density += weight * up;
        double += weight * both;
    }
    (density / partition, double / partition)
}

fn sign_corrected(results: &Results, name: &str) -> f64 {
    let value = results.get(name).expect("signed observable").mean;
    let sign = results.get("CtiAverageSign").expect("average sign").mean;
    value / sign
}

/// Exact impurity-up Green's function `-<T d(tau) d^dag(0)>`.
pub(crate) fn exact_green_function(
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
    taus: &[f64],
) -> Vec<f64> {
    let orbitals = 2 * (1 + bath.len());
    let dimension = 1 << orbitals;
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        let mut diagonal = impurity_energy * (occupied(basis, 0) + occupied(basis, 1)) as f64;
        for (index, (energy, _)) in bath.iter().enumerate() {
            let up = 2 + 2 * index;
            let down = up + 1;
            diagonal += energy * (occupied(basis, up) + occupied(basis, down)) as f64;
        }
        diagonal += interaction * (occupied(basis, 0) * occupied(basis, 1)) as f64;
        hamiltonian[(basis, basis)] = diagonal;
        for (index, (_, coupling)) in bath.iter().enumerate() {
            let bath_up = 2 + 2 * index;
            let bath_down = bath_up + 1;
            if occupied(basis, 0) != occupied(basis, bath_up) {
                let flipped = basis ^ (1 << 0) ^ (1 << bath_up);
                let between = (1..bath_up)
                    .filter(|&orbital| occupied(basis, orbital) == 1)
                    .count();
                let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                hamiltonian[(basis, flipped)] += coupling * sign;
            }
            if occupied(basis, 1) != occupied(basis, bath_down) {
                let flipped = basis ^ (1 << 1) ^ (1 << bath_down);
                let between = (2..bath_down)
                    .filter(|&orbital| occupied(basis, orbital) == 1)
                    .count();
                let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                hamiltonian[(basis, flipped)] += coupling * sign;
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let mut annihilation = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        if occupied(basis, 0) == 1 {
            annihilation[(basis ^ 1, basis)] = 1.0;
        }
    }
    let partition = (0..dimension)
        .map(|level| (-beta * eigen.eigenvalues[level]).exp())
        .sum::<f64>();
    let mut values = Vec::with_capacity(taus.len());
    for &tau in taus {
        let mut sum = 0.0;
        for level_m in 0..dimension {
            let weight = (-beta * eigen.eigenvalues[level_m]).exp();
            for level_n in 0..dimension {
                let mut element = 0.0;
                for row in 0..dimension {
                    let left = eigen.eigenvectors[(row, level_m)];
                    if left.abs() < 1e-14 {
                        continue;
                    }
                    for column in 0..dimension {
                        if annihilation[(row, column)] != 0.0 {
                            element += left
                                * annihilation[(row, column)]
                                * eigen.eigenvectors[(column, level_n)];
                        }
                    }
                }
                sum += weight
                    * element
                    * element
                    * (tau * (eigen.eigenvalues[level_m] - eigen.eigenvalues[level_n])).exp();
            }
        }
        values.push(-sum / partition);
    }
    values
}

#[test]
fn atomic_limit_double_occupancy_matches_exact_partition_function() {
    let (beta, interaction, impurity_energy) = (1.0, 0.5, -0.25);
    let exact = exact_double_occupancy(beta, interaction, impurity_energy, &[]);
    let results = run(&params(beta, interaction, impurity_energy, &[]), 2026);
    let measured = sign_corrected(&results, "CtiDoubleOccupancySigned");
    assert!(
        (measured - exact).abs() < 0.01,
        "measured {measured} vs exact {exact}"
    );
    let sign = results.get("CtiAverageSign").expect("sign").mean;
    assert!(sign > 0.5, "atomic-limit average sign {sign}");
}

#[test]
fn one_bath_level_double_occupancy_matches_ed() {
    let (beta, interaction, impurity_energy) = (1.0, 0.5, -0.25);
    let bath = [(0.0, 0.25)];
    let exact = exact_double_occupancy(beta, interaction, impurity_energy, &bath);
    let results = run(&params(beta, interaction, impurity_energy, &bath), 0xC71);
    let measured = sign_corrected(&results, "CtiDoubleOccupancySigned");
    assert!(
        (measured - exact).abs() < 0.02,
        "measured {measured} vs exact {exact}"
    );
    let sign = results.get("CtiAverageSign").expect("sign").mean;
    assert!(sign > 0.3, "bath average sign {sign}");
}

#[test]
fn green_function_matches_ed() {
    let (beta, interaction, impurity_energy) = (1.0, 0.5, -0.25);
    let bath = [(0.0, 0.25)];
    let points = 8;
    let taus: Vec<f64> = (0..points)
        .map(|index| (index as f64 + 0.5) * beta / points as f64)
        .collect();
    let exact = exact_green_function(beta, interaction, impurity_energy, &bath, &taus);
    let results = run(&params(beta, interaction, impurity_energy, &bath), 0x6EE);
    let array = results.get_array("CtiGreen").expect("CtiGreen");
    assert_eq!(array.elements.len(), points);
    let sign = results.get("CtiAverageSign").expect("sign").mean;
    for (index, &exact) in exact.iter().enumerate() {
        let measured = array.elements[index].mean / sign;
        assert!(
            (measured - exact).abs() < 0.02,
            "tau[{index}] measured {measured} vs exact {exact}"
        );
    }
}

#[test]
fn same_seed_is_bitwise_reproducible() {
    let params = params(2.0, 1.0, -0.5, &[(0.0, 0.5)]);
    let config = RunConfig {
        thermalization_sweeps: 100,
        measurement_sweeps: 500,
        binsize: 25,
        base_seed: 77,
        ..Default::default()
    };
    let first = Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<CtiSiam>(&params);
    let second = Scheduler::new(RayonBackend::new(1), config).run_one::<CtiSiam>(&params);
    for name in [
        "CtiAverageSign",
        "CtiExpansionOrder",
        "CtiSignedExpansionOrder",
        "CtiDoubleOccupancySigned",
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
    let mut bad = params(2.0, 0.0, -0.5, &[]);
    assert!(CtiSiam::from_params(&bad, &mut rng).is_err());
    bad = params(-1.0, 1.0, -0.5, &[]);
    assert!(CtiSiam::from_params(&bad, &mut rng).is_err());
    bad = params(2.0, 1.0, -0.5, &[]);
    bad.set("bath_energies", "0.0");
    bad.set("bath_couplings", "0.1,0.2");
    assert!(CtiSiam::from_params(&bad, &mut rng).is_err());
}

// ── Fast determinant updates ─────────────────────────────────────────────

fn siam_model(beta: f64, interaction: f64, impurity_energy: f64, bath: &[(f64, f64)]) -> SiamModel {
    SiamModel::new(
        impurity_energy,
        interaction,
        beta,
        bath.iter()
            .map(|&(energy, coupling)| BathLevel::new(energy, coupling).expect("bath"))
            .collect(),
    )
    .expect("model")
}

/// Drive a sampler directly with a fixed seed and return it.
///
/// The half-filled symmetric SIAM at `beta U = 16` has an expansion order of a
/// few vertices, large enough that the determinant updates carry weight.
fn run_sampler(
    path: DeterminantPath,
    sweeps: usize,
    seed: u64,
    interval: Option<u64>,
) -> CtiSampler {
    let model = siam_model(4.0, 4.0, -2.0, &[(0.0, 0.5)]);
    let mut sampler = CtiSampler::with_determinant_path(model, 16, path).expect("sampler");
    if let Some(interval) = interval {
        sampler = sampler
            .with_stabilization_interval(interval)
            .expect("interval");
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
    }
    sampler
}

/// The cached path draws the same random numbers in the same order and uses
/// algebraically identical ratios, so with an unchanged proposal order the two
/// paths must make the same acceptance decisions.
#[test]
fn fast_and_full_paths_make_the_same_decisions() {
    let fast = run_sampler(DeterminantPath::Cached, 200, 0xFA57, None);
    let full = run_sampler(DeterminantPath::Recompute, 200, 0xFA57, None);
    assert!(
        fast.order() > 3,
        "sampler did not build a configuration (order {})",
        fast.order()
    );
    assert_eq!(fast.order(), full.order(), "expansion order diverged");
    for (index, (left, right)) in fast.times().iter().zip(full.times()).enumerate() {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "vertex {index} time diverged"
        );
    }
    assert_eq!(fast.sign(), full.sign(), "configuration sign diverged");
}

/// The bordered updates must keep the cached inverse numerically equivalent to
/// a fresh factorization of the same determinant matrix.
#[test]
fn cached_inverse_tracks_the_full_factorization() {
    for interval in [16_u64, 64, 256] {
        let sampler = run_sampler(DeterminantPath::Cached, 300, 0xABCD, Some(interval));
        let deviation = sampler.inverse_deviation().expect("deviation");
        let stats = sampler.update_stats();
        eprintln!(
            "CT-INT interval {interval}: inverse drift {deviation:e} after {} accepted updates \
             ({} factorizations)",
            stats.insertions + stats.removals + stats.moves,
            stats.factorizations
        );
        assert!(
            deviation < 1e-10,
            "interval {interval}: cached inverse drifted by {deviation}"
        );
    }
}

/// The measured Green's function must agree between the cached inverse and a
/// fresh factorization of the same configuration, since the two paths produce
/// the same configuration for the same seed.
#[test]
fn green_function_agrees_between_paths() {
    let fast = run_sampler(DeterminantPath::Cached, 200, 0x6EE, Some(16));
    let full = run_sampler(DeterminantPath::Recompute, 200, 0x6EE, None);
    assert_eq!(fast.times(), full.times());
    let beta = fast.model().beta();
    let taus: Vec<f64> = (0..8)
        .map(|index| (index as f64 + 0.5) * beta / 8.0)
        .collect();
    let fast_green = fast.green_function_grid(&taus).expect("cached green");
    let full_green = full.green_function_grid(&taus).expect("reference green");
    for (index, (cached, reference)) in fast_green.iter().zip(&full_green).enumerate() {
        assert!(
            (cached - reference).abs() < 1e-10,
            "tau[{index}]: cached {cached} vs reference {reference}"
        );
    }
}

/// The cached path must replace `O(k^3)` factorizations by `O(k^2)` bordered
/// updates: factorizations are then bounded by the stabilization interval, and
/// insertions/removals/moves are all exercised.
#[test]
fn fast_path_uses_local_updates_instead_of_factorizations() {
    let interval = 32_u64;
    let sampler = run_sampler(DeterminantPath::Cached, 300, 0x5EED, Some(interval));
    let stats = sampler.update_stats();
    let updates = stats.insertions + stats.removals + stats.moves;
    assert!(updates > 500, "too few accepted updates: {updates}");
    assert!(
        stats.bordered_updates >= updates,
        "{} bordered updates for {updates} accepted updates",
        stats.bordered_updates
    );
    // A factorization-per-proposal reference path needs at least one
    // factorization per accepted update; the stabilization interval bounds it.
    assert!(
        stats.factorizations * 4 <= updates,
        "{} factorizations for {updates} accepted updates",
        stats.factorizations
    );
    let expected = updates / interval + 2;
    assert!(
        stats.factorizations <= expected,
        "{} factorizations, expected at most {expected} for {updates} updates",
        stats.factorizations
    );
    assert_eq!(stats.reference_fallbacks, 0);
    assert!(
        stats.insertions > 0 && stats.removals > 0 && stats.moves > 0,
        "every update kind should be exercised: {stats:?}"
    );
}

/// Speed reference: the assertion is on the factorization counters
/// (deterministic); wall-clock numbers are printed for the review record.
#[test]
fn fast_path_factorization_count_and_timing() {
    let sweeps = 800;
    let run = |path: DeterminantPath| {
        let start = std::time::Instant::now();
        let sampler = run_sampler(path, sweeps, 0x11CE, None);
        let elapsed = start.elapsed();
        (sampler, elapsed)
    };
    let (fast, fast_time) = run(DeterminantPath::Cached);
    let (full, full_time) = run(DeterminantPath::Recompute);
    let fast_stats = fast.update_stats();
    eprintln!(
        "CT-INT order {} | cached {:?} ({} factorizations, {} bordered) | \
         recompute {:?} ({} factorizations)",
        fast.order(),
        fast_time,
        fast_stats.factorizations,
        fast_stats.bordered_updates,
        full_time,
        full.update_stats().factorizations,
    );
    assert_eq!(fast.order(), full.order());
    assert!(fast_stats.factorizations > 0);
    assert!(
        fast_time < full_time,
        "cached path {fast_time:?} was not faster than the reference {full_time:?}"
    );
}

/// The fast path must keep the vertex list sorted, which is what makes the
/// bordered index arithmetic match the determinant matrix.
#[test]
fn vertex_ordering_is_preserved_by_moves() {
    let sampler = run_sampler(DeterminantPath::Cached, 200, 0x60D5, Some(8));
    for pair in sampler.times().windows(2) {
        assert!(
            pair[0] <= pair[1],
            "vertices are not time-ordered: {} > {}",
            pair[0],
            pair[1]
        );
    }
}

// ── General CT-INT with a continuous hybridization ───────────────────────
//
// `CtiGeneral<H>` takes `G0(tau)` from the family-local `Hybridization` trait
// instead of a finite `SiamModel`. The validation below covers:
//
// - exactness of the trait indirection: with a discrete bath the general
//   solver must follow the *same* Markov chain as `CtiSampler` (same seed,
//   same proposal count), bitwise;
// - a bath supplied only as a closure, compared with ED;
// - a discretized Lorentzian bath (three levels), compared with ED;
// - the atomic limit, compared with the exact trace;
// - the weak-coupling (near non-interacting) limit;
// - same-seed reproducibility and the reported average sign.

/// Number of blocks used for the scatter estimates below.
const GENERAL_BLOCKS: usize = 10;

/// Sign-corrected block statistics of one general CT-INT run.
struct GeneralStatistics {
    density: f64,
    density_stderr: f64,
    double_occupancy: f64,
    double_occupancy_stderr: f64,
    green: Vec<f64>,
    green_stderr: Vec<f64>,
    average_sign: f64,
    average_order: f64,
}

fn mean_and_stderr(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    if values.len() < 2 {
        return (mean, f64::NAN);
    }
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (count - 1.0);
    (mean, (variance / count).sqrt())
}

/// Thermalize, then measure in `GENERAL_BLOCKS` blocks.
///
/// Every observable is sign-weighted (`sign = (-1)^order` for `U > 0`) and
/// divided by the block-averaged sign, exactly as a Carlo.rs adapter would
/// post-process the raw estimators.
fn drive_general<H: Hybridization>(
    mut sampler: CtiGeneral<H>,
    seed: u64,
    thermalization: usize,
    measurement: usize,
    taus: &[f64],
) -> (CtiGeneral<H>, GeneralStatistics) {
    assert!(
        measurement >= 2 * GENERAL_BLOCKS,
        "measurement must fill at least two blocks"
    );
    let per_block = measurement / GENERAL_BLOCKS;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    for _ in 0..thermalization {
        sampler.sweep(&mut rng);
    }
    let mut signs = Vec::with_capacity(GENERAL_BLOCKS);
    let mut densities = Vec::with_capacity(GENERAL_BLOCKS);
    let mut doubles = Vec::with_capacity(GENERAL_BLOCKS);
    let mut orders = Vec::with_capacity(GENERAL_BLOCKS);
    let mut greens: Vec<Vec<f64>> = vec![Vec::with_capacity(GENERAL_BLOCKS); taus.len()];
    for _ in 0..GENERAL_BLOCKS {
        let mut sign_sum = 0.0;
        let mut density_sum = 0.0;
        let mut double_sum = 0.0;
        let mut order_sum = 0.0;
        let mut green_sum = vec![0.0; taus.len()];
        for _ in 0..per_block {
            sampler.sweep(&mut rng);
            let sign = sampler.sign();
            sign_sum += sign;
            order_sum += sampler.order() as f64;
            density_sum += sign * sampler.density().expect("general CT-INT density");
            // The CT-INT order is the derivative `-U d ln Z / dU`, so the
            // sign-weighted series of `k/(beta U)` carries the opposite sign
            // (see the `CtiDoubleOccupancySigned` observable in `mc.rs`).
            double_sum += -sign * sampler.double_occupancy();
            let green = sampler
                .green_function_grid(taus)
                .expect("general CT-INT Green's function");
            for (accumulated, value) in green_sum.iter_mut().zip(&green) {
                *accumulated += sign * value;
            }
        }
        signs.push(sign_sum / per_block as f64);
        orders.push(order_sum / per_block as f64);
        densities.push(density_sum / sign_sum);
        doubles.push(double_sum / sign_sum);
        for (index, accumulated) in green_sum.iter().enumerate() {
            greens[index].push(accumulated / sign_sum);
        }
    }
    let (density, density_stderr) = mean_and_stderr(&densities);
    let (double_occupancy, double_occupancy_stderr) = mean_and_stderr(&doubles);
    let (average_sign, _) = mean_and_stderr(&signs);
    let (average_order, _) = mean_and_stderr(&orders);
    let mut green = Vec::with_capacity(taus.len());
    let mut green_stderr = Vec::with_capacity(taus.len());
    for values in &greens {
        let (value, stderr) = mean_and_stderr(values);
        green.push(value);
        green_stderr.push(stderr);
    }
    (
        sampler,
        GeneralStatistics {
            density,
            density_stderr,
            double_occupancy,
            double_occupancy_stderr,
            green,
            green_stderr,
            average_sign,
            average_order,
        },
    )
}

/// Exact `G0(tau)` of the impurity plus one bath level, written out from the
/// 2x2 secular equation so the general solver is driven by a bath that never
/// passes through `SiamModel`.
fn two_level_green(
    impurity_energy: f64,
    bath_energy: f64,
    coupling: f64,
    beta: f64,
) -> impl Fn(f64) -> f64 {
    let center = 0.5 * (impurity_energy + bath_energy);
    let split = (0.25 * (impurity_energy - bath_energy).powi(2) + coupling * coupling).sqrt();
    let energies = [center - split, center + split];
    let weights = energies.map(|energy| {
        let amplitude = energy - impurity_energy;
        coupling * coupling / (coupling * coupling + amplitude * amplitude)
    });
    let fermi = move |energy: f64| {
        let exponent = beta * energy;
        if exponent > 40.0 {
            0.0
        } else if exponent < -40.0 {
            1.0
        } else {
            1.0 / (1.0 + exponent.exp())
        }
    };
    move |tau: f64| {
        let shifts = (tau / beta).floor() as i64;
        let time = tau.rem_euclid(beta);
        let sign = if shifts.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        if time.abs() < 1e-12 {
            return sign
                * energies
                    .iter()
                    .zip(&weights)
                    .map(|(&energy, &weight)| weight * fermi(energy))
                    .sum::<f64>();
        }
        sign * -energies
            .iter()
            .zip(&weights)
            .map(|(&energy, &weight)| weight * (-time * energy).exp() * (1.0 - fermi(energy)))
            .sum::<f64>()
    }
}

/// The general solver must reproduce the finite-bath sampler bitwise.
///
/// `SiamModel: Hybridization` delegates to `SiamModel::green_function`, and
/// `CtiGeneral` mirrors `CtiSampler`'s proposal order, ratio arithmetic, and
/// bordered updates, so with the same seed both chains must be identical — a
/// stronger statement than statistical agreement.
#[test]
fn general_solver_reproduces_the_discrete_bath_sampler() {
    let model = siam_model(2.0, 1.5, -0.6, &[(0.3, 0.45), (-0.7, 0.3)]);
    let mut reference = CtiSampler::new(model.clone(), 16).expect("sampler");
    let mut general = CtiGeneral::from_siam(model, 16).expect("general sampler");
    let mut reference_rng = Xoshiro256PlusPlus::seed_from_u64(0xB17);
    let mut general_rng = Xoshiro256PlusPlus::seed_from_u64(0xB17);
    for _ in 0..600 {
        reference.sweep(&mut reference_rng);
        general.sweep(&mut general_rng);
    }
    assert!(
        general.update_stats().insertions > 50,
        "general sampler accepted too few insertions: {:?}",
        general.update_stats()
    );
    assert_eq!(
        reference.order(),
        general.order(),
        "expansion order diverged"
    );
    for (index, (left, right)) in reference.times().iter().zip(general.times()).enumerate() {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "vertex {index} diverged: {left} vs {right}"
        );
    }
    assert_eq!(reference.sign(), general.sign());
    assert_eq!(
        reference.acceptance().to_bits(),
        general.acceptance().to_bits(),
        "acceptance rates diverged"
    );
    assert_eq!(
        reference.update_stats(),
        general.update_stats(),
        "determinant update counters diverged"
    );
    assert_eq!(
        reference
            .inverse_deviation()
            .expect("reference drift")
            .to_bits(),
        general
            .inverse_deviation()
            .expect("general drift")
            .to_bits(),
        "cached inverse diverged"
    );
    let beta = general.beta();
    let taus: Vec<f64> = (0..8)
        .map(|index| (index as f64 + 0.5) * beta / 8.0)
        .collect();
    let reference_green = reference.green_function_grid(&taus).expect("reference");
    let general_green = general.green_function_grid(&taus).expect("general");
    for (index, (left, right)) in reference_green.iter().zip(&general_green).enumerate() {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "G(tau[{index}]) diverged: {left} vs {right}"
        );
    }
    assert_eq!(
        reference
            .green_function_grid(&[0.0])
            .expect("reference density")[0]
            .to_bits(),
        general.density().expect("general density").to_bits(),
        "density estimator diverged from G(0^-)"
    );
}

/// A bath supplied only as a closure must reproduce ED.
///
/// The closure is an independent 2x2 solution for `G0`, so the solver never
/// sees a `SiamModel` or a level list; the bath level is asymmetric
/// (`eps_k = 0.3` against `eps_d = -0.25`), which is the configuration that
/// exposes branch-sign mistakes in a hybridization kernel.
#[test]
fn general_solver_with_a_closure_bath_matches_ed() {
    let (beta, interaction, impurity_energy) = (1.0, 0.5, -0.25);
    let bath_levels = [(0.3, 0.45)];
    let bath = ClosureBath::new(
        beta,
        64,
        two_level_green(impurity_energy, bath_levels[0].0, bath_levels[0].1, beta),
    )
    .expect("closure bath");
    let sampler = CtiGeneral::new(bath, interaction, 16).expect("general sampler");
    let taus: Vec<f64> = (0..8)
        .map(|index| (index as f64 + 0.5) * beta / 8.0)
        .collect();
    let (sampler, statistics) = drive_general(sampler, 0xCE11, 2_000, 40_000, &taus);
    let (exact_density, exact_double) =
        exact_density_and_double_occupancy(beta, interaction, impurity_energy, &bath_levels);
    let exact_green = exact_green_function(beta, interaction, impurity_energy, &bath_levels, &taus);
    eprintln!(
        "general CT-INT, closure bath: n = {:.4}({:.4}) vs ED {:.4}, D = {:.4}({:.4}) vs ED \
         {:.4}, <sign> = {:.3}, <k> = {:.2}, acceptance {:.3}",
        statistics.density,
        statistics.density_stderr,
        exact_density,
        statistics.double_occupancy,
        statistics.double_occupancy_stderr,
        exact_double,
        statistics.average_sign,
        statistics.average_order,
        sampler.acceptance(),
    );
    assert!(
        (statistics.density - exact_density).abs() < 0.01,
        "density {} vs ED {exact_density}",
        statistics.density
    );
    assert!(
        (statistics.double_occupancy - exact_double).abs() < 0.025,
        "double occupancy {} vs ED {exact_double}",
        statistics.double_occupancy
    );
    for (index, &expected) in exact_green.iter().enumerate() {
        eprintln!(
            "  tau[{index}]: G = {:.4}({:.4}) vs ED {expected:.4}",
            statistics.green[index], statistics.green_stderr[index]
        );
        assert!(
            (statistics.green[index] - expected).abs() < 0.02,
            "tau[{index}]: G = {} vs ED {expected}",
            statistics.green[index]
        );
    }
    assert!(
        statistics.average_sign > 0.5,
        "average sign {}",
        statistics.average_sign
    );
}

/// A discretized Lorentzian bath (three levels) must match ED.
///
/// The couplings are the midpoint discretization of
/// `rho(eps) = Gamma / (pi (eps^2 + Gamma^2))` with `Gamma = 1/2` on the grid
/// `eps = -1, 0, 1`, i.e.
/// `V_k^2 = (atan(2 (eps_k + 1/2)) - atan(2 (eps_k - 1/2))) / pi`. The bath
/// reaches the solver only through the `Hybridization` trait (a closure over
/// this exact discrete bath's `G0`), so the level list is never handed over.
#[test]
fn general_solver_matches_ed_for_a_discretized_lorentzian_bath() {
    let (beta, interaction, impurity_energy) = (1.5, 0.75, -0.375);
    let bath: Vec<(f64, f64)> = [-1.0_f64, 0.0, 1.0]
        .iter()
        .map(|&energy| {
            let weight = ((2.0 * (energy + 0.5)).atan() - (2.0 * (energy - 0.5)).atan())
                / std::f64::consts::PI;
            (energy, weight.sqrt())
        })
        .collect();
    let model = siam_model(beta, interaction, impurity_energy, &bath);
    let closure =
        ClosureBath::new(beta, 128, move |tau| model.green_function(tau)).expect("closure bath");
    let sampler = CtiGeneral::new(closure, interaction, 16).expect("general sampler");
    let taus: Vec<f64> = (0..8)
        .map(|index| (index as f64 + 0.5) * beta / 8.0)
        .collect();
    let (_, statistics) = drive_general(sampler, 0x10DE, 2_000, 40_000, &taus);
    let (exact_density, exact_double) =
        exact_density_and_double_occupancy(beta, interaction, impurity_energy, &bath);
    eprintln!(
        "general CT-INT, 3-level Lorentzian: n = {:.4}({:.4}) vs ED {:.4}, D = {:.4}({:.4}) vs \
         ED {:.4}, <sign> = {:.3}, <k> = {:.2}",
        statistics.density,
        statistics.density_stderr,
        exact_density,
        statistics.double_occupancy,
        statistics.double_occupancy_stderr,
        exact_double,
        statistics.average_sign,
        statistics.average_order,
    );
    assert!(
        (statistics.density - exact_density).abs() < 0.02,
        "density {} vs ED {exact_density}",
        statistics.density
    );
    assert!(
        (statistics.double_occupancy - exact_double).abs() < 0.05,
        "double occupancy {} vs ED {exact_double}",
        statistics.double_occupancy
    );
    assert!(
        statistics.average_sign > 0.3,
        "average sign {}",
        statistics.average_sign
    );
}

/// The atomic limit (`V_k = 0`) must match the exact trace.
///
/// With no bath the model is a single site, so the exact density and double
/// occupancy are the four-state trace; the general solver is driven by an
/// atomic `G0(tau)` closure only.
#[test]
fn general_solver_matches_the_atomic_limit() {
    let (beta, interaction, impurity_energy) = (1.0_f64, 0.5, -0.25);
    let occupation = 1.0 / (1.0 + (beta * impurity_energy).exp());
    let bath = ClosureBath::new(beta, 32, move |tau| {
        let shifts = (tau / beta).floor() as i64;
        let time = tau.rem_euclid(beta);
        let sign = if shifts.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        if time.abs() < 1e-12 {
            sign * occupation
        } else {
            sign * -(-time * impurity_energy).exp() * (1.0 - occupation)
        }
    })
    .expect("atomic bath");
    let sampler = CtiGeneral::new(bath, interaction, 16).expect("general sampler");
    let (_, statistics) = drive_general(sampler, 0xA70C, 2_000, 40_000, &[beta / 2.0]);
    let (exact_density, exact_double) =
        exact_density_and_double_occupancy(beta, interaction, impurity_energy, &[]);
    eprintln!(
        "general CT-INT, atomic limit: n = {:.4}({:.4}) vs ED {:.4}, D = {:.4}({:.4}) vs ED \
         {:.4}, <sign> = {:.3}",
        statistics.density,
        statistics.density_stderr,
        exact_density,
        statistics.double_occupancy,
        statistics.double_occupancy_stderr,
        exact_double,
        statistics.average_sign,
    );
    assert!(
        (statistics.density - exact_density).abs() < 0.01,
        "density {} vs exact {exact_density}",
        statistics.density
    );
    assert!(
        (statistics.double_occupancy - exact_double).abs() < 0.03,
        "double occupancy {} vs exact {exact_double}",
        statistics.double_occupancy
    );
    assert!(
        statistics.average_sign > 0.5,
        "atomic-limit average sign {}",
        statistics.average_sign
    );
}

/// At weak coupling the density approaches the non-interacting value
/// `G0(0^-) = <n_d>_0`, and the interacting result matches ED at the same `U`.
///
/// The deviation from the non-interacting density is `O(U)`; the assertion
/// records the size of that leading shift rather than pretending to be in the
/// `U -> 0` limit, which CT-INT cannot reach (it expands in `U > 0`).
#[test]
fn general_solver_approaches_the_noninteracting_density_at_weak_coupling() {
    let (beta, interaction, impurity_energy) = (2.0, 0.1, -0.6);
    let bath_levels = [(0.3, 0.45)];
    let model = siam_model(beta, interaction, impurity_energy, &bath_levels);
    let noninteracting = model.equal_time_less();
    let sampler = CtiGeneral::new(model, interaction, 16).expect("general sampler");
    let (_, statistics) = drive_general(sampler, 0xFEE, 2_000, 40_000, &[beta / 2.0]);
    let (exact_density, exact_double) =
        exact_density_and_double_occupancy(beta, interaction, impurity_energy, &bath_levels);
    eprintln!(
        "general CT-INT, U = {interaction}: n = {:.4}({:.4}) vs ED {exact_density:.4} \
         (non-interacting {noninteracting:.4}), D = {:.4}({:.4}) vs ED {exact_double:.4}, \
         <sign> = {:.3}",
        statistics.density,
        statistics.density_stderr,
        statistics.double_occupancy,
        statistics.double_occupancy_stderr,
        statistics.average_sign,
    );
    assert!(
        (statistics.density - exact_density).abs() < 0.01,
        "density {} vs ED {exact_density}",
        statistics.density
    );
    assert!(
        (exact_density - noninteracting).abs() < 0.04,
        "ED density {exact_density} is not close to the non-interacting {noninteracting}"
    );
    assert!(
        (statistics.double_occupancy - exact_double).abs() < 0.04,
        "double occupancy {} vs ED {exact_double}",
        statistics.double_occupancy
    );
    assert!(
        statistics.average_sign > 0.6,
        "weak-coupling average sign {}",
        statistics.average_sign
    );
}

/// The general solver must be bitwise reproducible for a fixed seed.
#[test]
fn general_solver_is_seed_reproducible() {
    let run = |seed: u64| {
        let model = siam_model(2.0, 1.5, -0.6, &[(0.3, 0.45)]);
        let sampler = CtiGeneral::new(model, 1.5, 16).expect("general sampler");
        drive_general(sampler, seed, 200, 400, &[0.5, 1.0])
    };
    let (first_sampler, first) = run(0x5EED);
    let (second_sampler, second) = run(0x5EED);
    assert_eq!(first_sampler.times(), second_sampler.times());
    for (name, left, right) in [
        ("density", first.density, second.density),
        (
            "double_occupancy",
            first.double_occupancy,
            second.double_occupancy,
        ),
        ("average_sign", first.average_sign, second.average_sign),
    ] {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "{name} is not bitwise reproducible"
        );
    }
    for (index, (left, right)) in first.green.iter().zip(&second.green).enumerate() {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "G(tau[{index}]) is not bitwise reproducible"
        );
    }
    let (other_sampler, _) = run(0x5EEE);
    assert_ne!(
        first_sampler.times(),
        other_sampler.times(),
        "a different seed produced the same configuration"
    );
}
