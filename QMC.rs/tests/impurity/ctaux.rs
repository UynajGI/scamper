//! CT-AUX validation against exact diagonalization of the single-impurity
//! Anderson model.
//!
//! Eq. (86) of Gull et al. (2011) makes the expansion order a physical
//! estimator:
//!
//! `K - <k> = beta U <n_up n_down - (n_up+n_down)/2>`.

use carlo_rs::{FromParams, Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::capabilities::determinant::DeterminantPath;
use qmc_rs::impurity::{BathLevel, CauxSampler, CauxSiam, CauxVertex, SiamModel};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::impurity_ctint::exact_green_function;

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

fn run(params: &Params, seed: u64, measurements: u64) -> Results {
    let config = RunConfig {
        thermalization_sweeps: 2_000,
        measurement_sweeps: measurements,
        binsize: 100,
        base_seed: seed,
        ..Default::default()
    };
    Scheduler::new(RayonBackend::new(1), config).run_one::<CauxSiam>(params)
}

fn signed(results: &Results, name: &str) -> f64 {
    results.get(name).expect("signed observable").mean
        / results.get("CauxAverageSign").expect("average sign").mean
}

/// Exact `<U (n_up n_down - (n_up+n_down)/2)>` on the impurity.
fn exact_interaction_energy(
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
) -> f64 {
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
    let mut partition = 0.0;
    let mut energy = 0.0;
    for level in 0..dimension {
        let weight = (-beta * eigen.eigenvalues[level]).exp();
        partition += weight;
        let mut impurity_density = 0.0;
        let mut double = 0.0;
        for basis in 0..dimension {
            let probability = eigen.eigenvectors[(basis, level)].powi(2);
            impurity_density += probability * (occupied(basis, 0) + occupied(basis, 1)) as f64;
            double += probability * (occupied(basis, 0) * occupied(basis, 1)) as f64;
        }
        energy += weight * interaction * (double - 0.5 * impurity_density);
    }
    energy / partition
}

fn assert_matches(exact: f64, measured: f64, label: &str) {
    assert!(
        (measured - exact).abs() < 0.02,
        "{label}: measured {measured} vs exact {exact}"
    );
}

#[test]
fn atomic_limit_interaction_energy_matches_ed() {
    let (beta, interaction, impurity_energy) = (1.0, 0.5, -0.25);
    let exact = exact_interaction_energy(beta, interaction, impurity_energy, &[]);
    let results = run(
        &params(beta, interaction, impurity_energy, &[]),
        2026,
        50_000,
    );
    assert_matches(
        exact,
        signed(&results, "CauxInteractionEnergySigned"),
        "atomic limit",
    );
    let sign = results.get("CauxAverageSign").expect("sign").mean;
    assert!(sign > 0.5, "atomic-limit average sign {sign}");
}

#[test]
fn one_bath_level_interaction_energy_matches_ed() {
    let (beta, interaction, impurity_energy) = (1.0, 0.5, -0.25);
    let bath = [(0.0, 0.25)];
    let exact = exact_interaction_energy(beta, interaction, impurity_energy, &bath);
    let results = run(
        &params(beta, interaction, impurity_energy, &bath),
        0xCA0,
        50_000,
    );
    assert_matches(
        exact,
        signed(&results, "CauxInteractionEnergySigned"),
        "one bath level",
    );
    let sign = results.get("CauxAverageSign").expect("sign").mean;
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
    let results = run(
        &params(beta, interaction, impurity_energy, &bath),
        0x6EE,
        50_000,
    );
    let array = results.get_array("CauxGreen").expect("CauxGreen");
    assert_eq!(array.elements.len(), points);
    let sign = results.get("CauxAverageSign").expect("sign").mean;
    for (index, &exact) in exact.iter().enumerate() {
        let measured = array.elements[index].mean / sign;
        // CT-AUX uses the paper convention G(0^+) = 1 - <n>, the negative of
        // the ED convention -<T d d^dag>.
        assert!(
            (measured + exact).abs() < 0.02,
            "tau[{index}] measured {measured} vs -ED {exact}"
        );
    }
}

#[test]
fn same_seed_is_bitwise_reproducible() {
    let params = params(1.0, 0.5, -0.25, &[(0.0, 0.25)]);
    let config = RunConfig {
        thermalization_sweeps: 100,
        measurement_sweeps: 500,
        binsize: 25,
        base_seed: 77,
        ..Default::default()
    };
    let first = Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<CauxSiam>(&params);
    let second = Scheduler::new(RayonBackend::new(1), config).run_one::<CauxSiam>(&params);
    for name in [
        "CauxAverageSign",
        "CauxExpansionOrder",
        "CauxInteractionEnergySigned",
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
    let mut bad = params(1.0, 0.5, -0.25, &[]);
    bad.set("U", 0.0);
    assert!(CauxSiam::from_params(&bad, &mut rng).is_err());
    bad = params(1.0, 0.5, -0.25, &[]);
    bad.set("K", 0.0);
    assert!(CauxSiam::from_params(&bad, &mut rng).is_err());
    bad = params(-1.0, 0.5, -0.25, &[]);
    assert!(CauxSiam::from_params(&bad, &mut rng).is_err());
    bad = params(1.0, 0.5, -0.25, &[]);
    bad.set("bath_energies", "0.0");
    bad.set("bath_couplings", "0.1,0.2");
    assert!(CauxSiam::from_params(&bad, &mut rng).is_err());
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
/// The parameters are the ones used by the CT-INT reproducibility test, where
/// the typical expansion order is large enough to make the determinant
/// updates carry weight.
fn run_sampler(
    path: DeterminantPath,
    sweeps: usize,
    seed: u64,
    interval: Option<u64>,
) -> CauxSampler {
    let model = siam_model(2.0, 1.0, -0.5, &[(0.0, 0.5)]);
    let mut sampler = CauxSampler::with_determinant_path(&model, 16.0, 8, path).expect("sampler");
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
    let fast = run_sampler(DeterminantPath::Cached, 400, 0xFA57, None);
    let full = run_sampler(DeterminantPath::Recompute, 400, 0xFA57, None);
    assert!(
        fast.order() > 4,
        "sampler did not build a configuration (order {})",
        fast.order()
    );
    assert_eq!(fast.order(), full.order(), "expansion order diverged");
    for (index, (left, right)) in fast
        .vertices()
        .iter()
        .zip(full.vertices().iter())
        .enumerate()
    {
        assert_eq!(
            left.time.to_bits(),
            right.time.to_bits(),
            "vertex {index} time diverged"
        );
        assert_eq!(left.spin, right.spin, "vertex {index} spin diverged");
    }
    assert_eq!(fast.sign(), full.sign(), "configuration sign diverged");
}

/// The cached inverse must stay numerically equivalent to a fresh
/// factorization of the same determinant matrix between stabilizations.
#[test]
fn cached_inverse_tracks_the_full_factorization() {
    for interval in [16_u64, 64, 256] {
        let sampler = run_sampler(DeterminantPath::Cached, 300, 0xABCD, Some(interval));
        let deviation = sampler.inverse_deviation().expect("deviation");
        let stats = sampler.update_stats();
        eprintln!(
            "CT-AUX interval {interval}: inverse drift {deviation:e} after {} accepted updates \
             ({} factorizations)",
            stats.insertions + stats.removals + stats.moves + stats.spin_flips,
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
    assert_eq!(fast.vertices(), full.vertices());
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

/// The cached path must replace `O(k^3)` factorizations by `O(k^2)` local
/// updates: factorizations are then bounded by the stabilization interval.
#[test]
fn fast_path_uses_local_updates_instead_of_factorizations() {
    let interval = 32_u64;
    let sampler = run_sampler(DeterminantPath::Cached, 300, 0x5EED, Some(interval));
    let stats = sampler.update_stats();
    let updates = stats.insertions + stats.removals + stats.moves + stats.spin_flips;
    let local = stats.bordered_updates + stats.rank_one_updates;
    assert!(updates > 500, "too few accepted updates: {updates}");
    // Every accepted move applies at least one `O(k^2)` update per spin.
    assert!(
        local >= updates,
        "{local} local updates for {updates} accepted updates"
    );
    // A factorization-per-proposal reference path needs at least one
    // factorization per accepted update; the stabilization interval bounds it.
    assert!(
        stats.factorizations * 4 <= updates,
        "{} factorizations for {updates} accepted updates",
        stats.factorizations
    );
    // Two factorizations per stabilization, one stabilization per `interval`
    // accepted updates (plus a couple of slack ones for singular pivots).
    let expected = 2 * (updates / interval + 2);
    assert!(
        stats.factorizations <= expected,
        "{} factorizations, expected at most {expected} for {updates} updates",
        stats.factorizations
    );
    assert_eq!(stats.reference_fallbacks, 0);
    assert!(
        stats.bordered_updates > 0 && stats.rank_one_updates > 0,
        "both update kinds should be exercised: {stats:?}"
    );
}

/// Speed reference for the two paths. The assertion is on the factorization
/// counters (deterministic); the wall-clock numbers are printed for the
/// review record only.
#[test]
fn fast_path_factorization_count_and_timing() {
    let sweeps = 600;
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
        "CT-AUX order {} | cached {:?} ({} factorizations, {} bordered, {} rank-one) | \
         recompute {:?} ({} factorizations)",
        fast.order(),
        fast_time,
        fast_stats.factorizations,
        fast_stats.bordered_updates,
        fast_stats.rank_one_updates,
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

/// Same seed through the production adapter must remain bitwise reproducible
/// on the cached path.
#[test]
fn adapter_fast_path_is_bitwise_reproducible() {
    let params = params(1.0, 0.5, -0.25, &[(0.0, 0.25)]);
    let config = RunConfig {
        thermalization_sweeps: 100,
        measurement_sweeps: 400,
        binsize: 20,
        base_seed: 0x515A,
        ..Default::default()
    };
    let first = Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<CauxSiam>(&params);
    let second = Scheduler::new(RayonBackend::new(1), config).run_one::<CauxSiam>(&params);
    for name in [
        "CauxAverageSign",
        "CauxExpansionOrder",
        "CauxInteractionEnergySigned",
    ] {
        assert_eq!(
            first.get(name).expect("first run").mean.to_bits(),
            second.get(name).expect("second run").mean.to_bits(),
            "{name}"
        );
    }
}

/// Insertions and moves must keep the vertex list time-ordered, which is what
/// makes the bordered index arithmetic match the determinant matrix.
#[test]
fn vertex_ordering_is_preserved_by_moves() {
    let sampler = run_sampler(DeterminantPath::Cached, 200, 0x60D5, Some(8));
    let vertices: &[CauxVertex] = sampler.vertices();
    for pair in vertices.windows(2) {
        assert!(
            pair[0].time <= pair[1].time,
            "vertices are not time-ordered: {} > {}",
            pair[0].time,
            pair[1].time
        );
    }
}
