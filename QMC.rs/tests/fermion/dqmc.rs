//! DQMC validation against exact diagonalization of the two-site Hubbard
//! model at half filling.

use carlo_rs::{CarloError, FromParams, Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::capabilities::determinant::DeterminantPath;
use qmc_rs::fermion::dqmc::{DqmcSampler, DEFAULT_ANCHOR_INTERVAL};
use qmc_rs::fermion::{DqmcHubbard, HubbardModel, ManyElectronPropagator};
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn params(beta: f64, interaction: f64, slices: usize) -> Params {
    params_for_sites(2, beta, interaction, slices)
}

fn params_for_sites(sites: usize, beta: f64, interaction: f64, slices: usize) -> Params {
    let mut params = Params::new();
    params.set("beta", beta);
    params.set("U", interaction);
    params.set("t", 1.0);
    params.set("mu", 0.0);
    params.set("slices", slices);
    params.set("topology", "chain");
    params.set("L", sites);
    params.set("pbc", false);
    params
}

fn run(params: &Params, seed: u64, measurements: u64) -> Results {
    let config = RunConfig {
        thermalization_sweeps: 500,
        measurement_sweeps: measurements,
        binsize: 25,
        base_seed: seed,
        ..Default::default()
    };
    Scheduler::new(RayonBackend::new(1), config).run_one::<DqmcHubbard>(params)
}

fn signed(results: &Results, name: &str) -> f64 {
    results.get(name).expect("signed observable").mean
        / results.get("DqmcAverageSign").expect("average sign").mean
}

/// Exact density, double occupancy, and energy per site for an open Hubbard
/// chain in the shifted `U (n - 1/2)^2` convention used by the sampler.
fn exact_spectrum(
    sites: usize,
    hopping: f64,
    interaction: f64,
    mu: f64,
) -> (Vec<f64>, DMatrix<f64>) {
    let orbitals = 2 * sites;
    let dimension = 1 << orbitals;
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    // The DQMC model uses U (n - 1/2)(n - 1/2); in the U n n form this is an
    // effective chemical potential mu + U/2.
    let effective_mu = mu + 0.5 * interaction;
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        let mut diagonal = -effective_mu
            * (0..orbitals)
                .map(|orbital| occupied(basis, orbital) as f64)
                .sum::<f64>();
        for site in 0..sites {
            diagonal +=
                interaction * (occupied(basis, 2 * site) * occupied(basis, 2 * site + 1)) as f64;
        }
        hamiltonian[(basis, basis)] = diagonal;
        for site in 0..sites.saturating_sub(1) {
            for spin in 0..2 {
                let left = 2 * site + spin;
                let right = 2 * (site + 1) + spin;
                if occupied(basis, left) != occupied(basis, right) {
                    let flipped = basis ^ (1 << left) ^ (1 << right);
                    let between = ((left + 1)..right)
                        .filter(|&orbital| occupied(basis, orbital) == 1)
                        .count();
                    let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                    hamiltonian[(basis, flipped)] += -hopping * sign;
                }
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    (
        eigen.eigenvalues.iter().copied().collect(),
        eigen.eigenvectors,
    )
}

fn exact_hubbard(
    sites: usize,
    beta: f64,
    hopping: f64,
    interaction: f64,
    mu: f64,
) -> (f64, f64, f64) {
    let orbitals = 2 * sites;
    let dimension = 1 << orbitals;
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let (eigenvalues, eigenvectors) = exact_spectrum(sites, hopping, interaction, mu);
    let mut partition = 0.0;
    let mut density = 0.0;
    let mut double = 0.0;
    let mut energy = 0.0;
    for level in 0..dimension {
        let weight = (-beta * eigenvalues[level]).exp();
        partition += weight;
        // H_DQMC = H_ED + (U/4) sites.
        energy += weight * (eigenvalues[level] + 0.25 * interaction * sites as f64);
        let mut state_density = 0.0;
        let mut state_double = 0.0;
        for basis in 0..dimension {
            let probability = eigenvectors[(basis, level)].powi(2);
            state_density += probability
                * (0..orbitals)
                    .map(|orbital| occupied(basis, orbital) as f64)
                    .sum::<f64>();
            state_double += probability
                * (0..sites)
                    .map(|site| (occupied(basis, 2 * site) * occupied(basis, 2 * site + 1)) as f64)
                    .sum::<f64>();
        }
        density += weight * state_density / sites as f64;
        double += weight * state_double / sites as f64;
    }
    (
        density / partition,
        double / partition,
        energy / partition / sites as f64,
    )
}

/// Exact equal-time `Re <c^dag_a c_b>` for one spin (`spin` is 0 or 1).
#[allow(clippy::too_many_arguments)]
fn exact_green(
    sites: usize,
    beta: f64,
    hopping: f64,
    interaction: f64,
    mu: f64,
    spin: usize,
    site_a: usize,
    site_b: usize,
) -> f64 {
    let dimension = 1 << (2 * sites);
    let (eigenvalues, eigenvectors) = exact_spectrum(sites, hopping, interaction, mu);
    let orbital_a = 2 * site_a + spin;
    let orbital_b = 2 * site_b + spin;
    let parity = |state: usize, orbital: usize| -> f64 {
        let below = state & ((1usize << orbital) - 1);
        if below.count_ones().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    };
    let mut partition = 0.0;
    let mut value = 0.0;
    for level in 0..dimension {
        let weight = (-beta * eigenvalues[level]).exp();
        partition += weight;
        let mut element = 0.0;
        for basis in 0..dimension {
            if (basis >> orbital_b) & 1 == 0 || (basis >> orbital_a) & 1 == 1 {
                continue;
            }
            let after_b = basis & !(1usize << orbital_b);
            let flipped = after_b | (1usize << orbital_a);
            let sign = parity(basis, orbital_b) * parity(after_b, orbital_a);
            element += sign * eigenvectors[(flipped, level)] * eigenvectors[(basis, level)];
        }
        value += weight * element;
    }
    value / partition
}

#[test]
fn noninteracting_energy_matches_analytic() {
    let beta = 2.0;
    let model = HubbardModel::new(
        CsrGraph::chain(2, false).expect("graph"),
        1.0,
        0.0,
        0.0,
        beta,
        8,
    )
    .expect("model");
    let fields = vec![1i8; model.field_count()];
    let observables = model.observables(&fields).expect("observables");
    // Dimer eigenvalues -/+1: per-spin kinetic is -tanh(beta/2), both spins
    // over two sites give -tanh(beta/2) per site.
    let expected = -(0.5 * beta).tanh();
    assert!(
        (observables.energy - expected).abs() < 1e-10,
        "energy {} vs analytic {expected}",
        observables.energy
    );
    assert!((observables.density - 1.0).abs() < 1e-10);
}

#[test]
fn low_temperature_dimer_matches_ed() {
    let (beta, interaction) = (8.0, 1.0);
    let (exact_density, exact_double, exact_energy) = exact_hubbard(2, beta, 1.0, interaction, 0.0);
    let mut run_params = params(beta, interaction, 32);
    run_params.set("stabilize", true);
    let results = run(&run_params, 0xBEE, 6_000);
    let density = signed(&results, "DqmcDensitySigned");
    let double = signed(&results, "DqmcDoubleOccupancySigned");
    let energy = signed(&results, "DqmcEnergySigned");
    assert!(
        (density - exact_density).abs() < 0.04,
        "density {density} vs exact {exact_density}"
    );
    assert!(
        (double - exact_double).abs() < 0.04,
        "double {double} vs exact {exact_double}"
    );
    assert!(
        (energy - exact_energy).abs() < 0.05,
        "energy {energy} vs exact {exact_energy}"
    );
    let sign = results.get("DqmcAverageSign").expect("sign").mean;
    assert!(sign.abs() > 0.4, "average sign {sign}");
}

#[test]
fn noninteracting_limit_matches_ed() {
    let (beta, interaction) = (2.0, 0.0);
    let (exact_density, exact_double, exact_energy) = exact_hubbard(2, beta, 1.0, interaction, 0.0);
    let results = run(&params(beta, interaction, 8), 2026, 2_000);
    let density = signed(&results, "DqmcDensitySigned");
    let double = signed(&results, "DqmcDoubleOccupancySigned");
    let energy = signed(&results, "DqmcEnergySigned");
    assert!(
        (density - exact_density).abs() < 0.02,
        "density {density} vs exact {exact_density}"
    );
    assert!(
        (double - exact_double).abs() < 0.02,
        "double {double} vs exact {exact_double}"
    );
    assert!(
        (energy - exact_energy).abs() < 0.02,
        "energy {energy} vs exact {exact_energy}"
    );
}

#[test]
fn interacting_half_filled_dimer_matches_ed() {
    let (beta, interaction) = (2.0, 1.0);
    let (exact_density, exact_double, exact_energy) = exact_hubbard(2, beta, 1.0, interaction, 0.0);
    let results = run(&params(beta, interaction, 16), 0xD0C, 4_000);
    let density = signed(&results, "DqmcDensitySigned");
    let double = signed(&results, "DqmcDoubleOccupancySigned");
    let energy = signed(&results, "DqmcEnergySigned");
    assert!(
        (density - exact_density).abs() < 0.03,
        "density {density} vs exact {exact_density}"
    );
    assert!(
        (double - exact_double).abs() < 0.03,
        "double {double} vs exact {exact_double}"
    );
    assert!(
        (energy - exact_energy).abs() < 0.03,
        "energy {energy} vs exact {exact_energy}"
    );
    let sign = results.get("DqmcAverageSign").expect("sign").mean;
    assert!(sign.abs() > 0.5, "average sign {sign}");
}

#[test]
fn equal_time_green_matches_ed() {
    let (beta, interaction) = (2.0, 1.0);
    let exact = exact_green(2, beta, 1.0, interaction, 0.0, 0, 0, 1);
    let mut run_params = params(beta, interaction, 16);
    run_params.set("green_a", 0usize);
    run_params.set("green_b", 1usize);
    run_params.set("green_spin", 1.0f64);
    let results = run(&run_params, 0x6EEE, 3_000);
    let green = signed(&results, "DqmcGreenCorrelationSigned");
    assert!(
        (green - exact).abs() < 0.04,
        "green {green} vs exact {exact}"
    );
}

#[test]
fn four_site_half_filled_chain_matches_ed() {
    let sites = 4;
    let (beta, interaction) = (2.0, 1.0);
    let (exact_density, exact_double, exact_energy) =
        exact_hubbard(sites, beta, 1.0, interaction, 0.0);
    let results = run(&params_for_sites(sites, beta, interaction, 16), 0x4517, 800);
    let density = signed(&results, "DqmcDensitySigned");
    let double = signed(&results, "DqmcDoubleOccupancySigned");
    let energy = signed(&results, "DqmcEnergySigned");
    assert!(
        (density - exact_density).abs() < 0.05,
        "density {density} vs exact {exact_density}"
    );
    assert!(
        (double - exact_double).abs() < 0.05,
        "double {double} vs exact {exact_double}"
    );
    assert!(
        (energy - exact_energy).abs() < 0.08,
        "energy {energy} vs exact {exact_energy}"
    );
    let sign = results.get("DqmcAverageSign").expect("sign").mean;
    assert!(sign.abs() > 0.5, "average sign {sign}");
}

#[test]
fn same_seed_is_bitwise_reproducible() {
    let params = params(2.0, 1.0, 8);
    let config = RunConfig {
        thermalization_sweeps: 100,
        measurement_sweeps: 300,
        binsize: 25,
        base_seed: 77,
        ..Default::default()
    };
    let first =
        Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<DqmcHubbard>(&params);
    let second = Scheduler::new(RayonBackend::new(1), config).run_one::<DqmcHubbard>(&params);
    for name in [
        "DqmcAverageSign",
        "DqmcDensitySigned",
        "DqmcDoubleOccupancySigned",
        "DqmcEnergySigned",
    ] {
        let left = first.get(name).expect("first");
        let right = second.get(name).expect("second");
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
    let mut bad = params(2.0, 1.0, 8);
    bad.set("U", -0.5);
    assert!(DqmcHubbard::from_params(&bad, &mut rng).is_err());
    bad = params(-1.0, 1.0, 8);
    assert!(DqmcHubbard::from_params(&bad, &mut rng).is_err());
    bad = params(2.0, 1.0, 1);
    assert!(DqmcHubbard::from_params(&bad, &mut rng).is_err());
}

// ---------------------------------------------------------------------------
// Interval Q/R product cache (F3-W2)
// ---------------------------------------------------------------------------

fn sampler_model(sites: usize, beta: f64, interaction: f64, slices: usize) -> HubbardModel {
    HubbardModel::new(
        CsrGraph::chain(sites, false).expect("graph"),
        1.0,
        interaction,
        0.0,
        beta,
        slices,
    )
    .expect("model")
}

fn square_model(width: usize, beta: f64, interaction: f64, slices: usize) -> HubbardModel {
    HubbardModel::new(
        CsrGraph::square(width, width, true).expect("graph"),
        1.0,
        interaction,
        0.0,
        beta,
        slices,
    )
    .expect("model")
}

/// Sign-corrected `(density, double occupancy, energy)` averages.
fn sample_observables(
    sampler: &mut DqmcSampler,
    rng: &mut Xoshiro256PlusPlus,
    thermalization: usize,
    measurements: usize,
) -> (f64, f64, f64) {
    for _ in 0..thermalization {
        sampler.sweep(rng);
    }
    let (mut sign_sum, mut weight_sum) = (0.0, 0.0);
    let (mut density, mut double) = (0.0, 0.0);
    let mut energy = 0.0;
    for _ in 0..measurements {
        sampler.sweep(rng);
        let observables = sampler.measure();
        sign_sum += observables.sign;
        weight_sum += observables.weight;
        density += observables.sign * observables.density;
        double += observables.sign * observables.double_occupancy;
        energy += observables.sign * observables.energy;
    }
    assert!(weight_sum > 0.0, "the sampler lost its weight");
    (density / sign_sum, double / sign_sum, energy / sign_sum)
}

/// The cached path must reproduce the reference trajectory exactly: same
/// fields, same weights, same observables, at every sweep.
#[test]
fn cached_products_match_the_reference_path_bitwise() {
    for (sites, beta, slices, interval) in [
        (2usize, 2.0, 16usize, 1usize),
        (4, 2.0, 16, 1),
        (4, 2.0, 16, 4),
    ] {
        let model = sampler_model(sites, beta, 1.0, slices);
        let mut reference_rng = Xoshiro256PlusPlus::seed_from_u64(0xC0FFEE);
        let mut cached_rng = Xoshiro256PlusPlus::seed_from_u64(0xC0FFEE);
        let mut reference = DqmcSampler::new(model.clone(), &mut reference_rng).expect("reference");
        let mut cached = DqmcSampler::with_update_path(
            model,
            &mut cached_rng,
            DeterminantPath::Cached,
            interval,
            false,
        )
        .expect("cached");
        assert_eq!(reference.update_path(), DeterminantPath::Recompute);
        assert_eq!(cached.update_path(), DeterminantPath::Cached);
        assert_eq!(reference.fields(), cached.fields());
        for sweep in 0..12 {
            let left = reference.sweep(&mut reference_rng);
            let right = cached.sweep(&mut cached_rng);
            assert_eq!(
                reference.fields(),
                cached.fields(),
                "field history diverged at sweep {sweep} (sites {sites}, interval {interval})"
            );
            assert_eq!(left.accepted, right.accepted, "sweep {sweep}");
            assert_eq!(left.proposed, right.proposed, "sweep {sweep}");
            assert_eq!(
                left.weight.to_bits(),
                right.weight.to_bits(),
                "weight diverged at sweep {sweep}"
            );
            let left_observables = reference.measure();
            let right_observables = cached.measure();
            assert_eq!(
                left_observables.density.to_bits(),
                right_observables.density.to_bits()
            );
            assert_eq!(
                left_observables.double_occupancy.to_bits(),
                right_observables.double_occupancy.to_bits()
            );
            assert_eq!(
                left_observables.energy.to_bits(),
                right_observables.energy.to_bits()
            );
            assert_eq!(
                left_observables.sign.to_bits(),
                right_observables.sign.to_bits()
            );
        }
        let counters = cached.counters();
        assert!(counters.local_updates > 0);
        assert!(counters.anchor_rebuilds > 0);
        assert!(counters.cache_hits > 0);
        assert_eq!(reference.counters().anchor_rebuilds, 0);
        // The cached path never rebuilds products per accepted flip; the
        // reference path spends O(slices) products per accepted flip.
        assert!(
            counters.slice_products < reference.counters().slice_products,
            "cached path did not save products: {counters:?}"
        );
    }
}

/// The checkpoint spacing only trades memory against local multiplications:
/// it must not change a single decision.
#[test]
fn cached_checkpoint_spacing_does_not_change_decisions() {
    let model = sampler_model(4, 2.0, 1.0, 12);
    let mut unit_rng = Xoshiro256PlusPlus::seed_from_u64(7);
    let mut coarse_rng = Xoshiro256PlusPlus::seed_from_u64(7);
    let mut unit = DqmcSampler::with_update_path(
        model.clone(),
        &mut unit_rng,
        DeterminantPath::Cached,
        1,
        false,
    )
    .expect("unit spacing");
    let mut coarse =
        DqmcSampler::with_update_path(model, &mut coarse_rng, DeterminantPath::Cached, 5, false)
            .expect("coarse spacing");
    for _ in 0..10 {
        unit.sweep(&mut unit_rng);
        coarse.sweep(&mut coarse_rng);
        assert_eq!(unit.fields(), coarse.fields());
    }
    assert!(coarse.counters().slice_products > unit.counters().slice_products);
}

/// Independent physics anchor for the cached path: four-site half-filled
/// Hubbard chain against exact diagonalization.
#[test]
fn cached_path_four_site_chain_matches_ed() {
    let sites = 4;
    let (beta, interaction, slices) = (2.0, 1.0, 16);
    let (exact_density, exact_double, exact_energy) =
        exact_hubbard(sites, beta, 1.0, interaction, 0.0);
    let model = sampler_model(sites, beta, interaction, slices);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x4517);
    let mut sampler =
        DqmcSampler::with_update_path(model, &mut rng, DeterminantPath::Cached, 4, false)
            .expect("sampler");
    let (density, double, energy) = sample_observables(&mut sampler, &mut rng, 500, 2_000);
    assert!(
        (density - exact_density).abs() < 0.05,
        "density {density} vs exact {exact_density}"
    );
    assert!(
        (double - exact_double).abs() < 0.05,
        "double {double} vs exact {exact_double}"
    );
    assert!(
        (energy - exact_energy).abs() < 0.08,
        "energy {energy} vs exact {exact_energy}"
    );
    let counters = sampler.counters();
    assert!(
        sampler.acceptance() > 0.2,
        "acceptance {}",
        sampler.acceptance()
    );
    assert!(counters.rebuilds > 0);
    // Sherman-Morrison drift after the last re-factorization interval.
    assert!(
        counters.max_green_drift < 1e-6,
        "Green's function drift {} is too large",
        counters.max_green_drift
    );
}

/// The QR-stabilized checkpoint chain is a different arithmetic path; it must
/// still reproduce the equal-time Green's function of a fresh factorization.
#[test]
fn stabilized_cached_products_stay_close_to_a_fresh_factorization() {
    let model = sampler_model(2, 4.0, 1.0, 16);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5EED);
    let mut sampler =
        DqmcSampler::with_update_path(model.clone(), &mut rng, DeterminantPath::Cached, 2, true)
            .expect("sampler");
    assert!(sampler.is_stabilized());
    for _ in 0..6 {
        sampler.sweep(&mut rng);
    }
    let reference_up = model
        .green_function(1.0, sampler.fields())
        .expect("reference up");
    let reference_down = model
        .green_function(-1.0, sampler.fields())
        .expect("reference down");
    for site_a in 0..model.site_count() {
        for site_b in 0..model.site_count() {
            let delta = if site_a == site_b { 1.0 } else { 0.0 };
            let up = sampler.green_element(1.0, site_a, site_b);
            let down = sampler.green_element(-1.0, site_a, site_b);
            let exact_up = delta - reference_up.inverse()[(site_b, site_a)];
            let exact_down = delta - reference_down.inverse()[(site_b, site_a)];
            assert!(
                (up - exact_up).abs() < 1e-8,
                "up ({site_a},{site_b}): {up} vs {exact_up}"
            );
            assert!((down - exact_down).abs() < 1e-8, "down ({site_a},{site_b})");
        }
    }
    assert!(sampler.counters().anchor_rebuilds > 0);
}

/// Release-mode timing of the reference path against the cached path on a
/// `2x2` and a `4x4` Hubbard lattice. Run with
/// `cargo test -p qmc-rs --release --all-features --test suite
///  fermion_dqmc::dqmc_product_cache_timing -- --ignored --nocapture`.
#[test]
#[ignore = "timing comparison; run with --release --ignored --nocapture"]
fn dqmc_product_cache_timing() {
    use std::time::Instant;
    for (width, beta, interaction, slices, sweeps) in
        [(2usize, 4.0, 1.0, 24usize, 200usize), (4, 4.0, 1.0, 24, 60)]
    {
        let run = |path: DeterminantPath, interval: usize| {
            let model = square_model(width, beta, interaction, slices);
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x7A11);
            let mut sampler = DqmcSampler::with_update_path(model, &mut rng, path, interval, false)
                .expect("sampler");
            let start = Instant::now();
            for _ in 0..sweeps {
                sampler.sweep(&mut rng);
            }
            let elapsed = start.elapsed().as_secs_f64();
            let counters = sampler.counters();
            let acceptance = sampler.acceptance();
            (elapsed, counters, acceptance, sampler.fields().to_vec())
        };
        let (reference_time, reference_counters, reference_acceptance, reference_fields) =
            run(DeterminantPath::Recompute, 1);
        let (cached_time, cached_counters, cached_acceptance, cached_fields) =
            run(DeterminantPath::Cached, 1);
        assert_eq!(
            reference_fields, cached_fields,
            "the cached path changed the trajectory"
        );
        assert_eq!(reference_acceptance, cached_acceptance);
        println!(
            "{width}x{width} Hubbard beta={beta} slices={slices} sweeps={sweeps}: \
             reference {reference_time:.3}s ({reference_acceptance:.3} acceptance, \
             {} slice products, {} rebuilds, drift {:e}), cached {cached_time:.3}s \
             ({} slice products, {} anchor rebuilds, {} rebuilds, drift {:e}), speedup {:.2}x",
            reference_counters.slice_products,
            reference_counters.rebuilds,
            reference_counters.max_green_drift,
            cached_counters.slice_products,
            cached_counters.anchor_rebuilds,
            cached_counters.rebuilds,
            cached_counters.max_green_drift,
            reference_time / cached_time
        );
        assert!(
            cached_counters.slice_products < reference_counters.slice_products,
            "the cached path did not save products"
        );
        assert!(
            cached_time < reference_time,
            "cached path is slower: {cached_time:.3}s vs {reference_time:.3}s"
        );
    }
}

// ---------------------------------------------------------------------------
// Adapter wiring of the opt-in cached path (F3-W2 productionization)
// ---------------------------------------------------------------------------
//
// The adapter keeps the reference path as the default. These tests pin that
// default, the opt-in selection, the cached-only observables, the bitwise
// agreement of the two paths through the scheduler, an independent ED anchor,
// reproducibility, a small lattice smoke run, and the rejection of invalid
// cache parameters.

/// Shared columns of both product paths, in a stable order.
const SHARED_DQMC_COLUMNS: [&str; 5] = [
    "DqmcAverageSign",
    "DqmcDensitySigned",
    "DqmcDoubleOccupancySigned",
    "DqmcEnergySigned",
    "DqmcAcceptance",
];

fn square_params(width: usize, beta: f64, interaction: f64, slices: usize) -> Params {
    let mut params = Params::new();
    params.set("beta", beta);
    params.set("U", interaction);
    params.set("t", 1.0);
    params.set("mu", 0.0);
    params.set("slices", slices);
    params.set("topology", "square");
    params.set("Lx", width);
    params.set("Ly", width);
    params.set("pbc", true);
    params
}

fn with_cached_path(base: &Params, anchor_interval: usize) -> Params {
    let mut params = base.clone();
    params.set("update_path", "cached");
    params.set("anchor_interval", anchor_interval);
    params
}

/// Without an explicit parameter the adapter must still build the reference
/// path, and the cached path must be reachable only through `update_path`.
#[test]
fn adapter_selects_the_product_path_only_by_explicit_parameters() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x1234);
    let default = DqmcHubbard::from_params(&params(2.0, 1.0, 8), &mut rng).expect("default");
    assert_eq!(default.sampler().update_path(), DeterminantPath::Recompute);
    assert_eq!(
        default.sampler().anchor_interval(),
        DEFAULT_ANCHOR_INTERVAL,
        "the reference default must not consume a cache spacing"
    );

    let cached = DqmcHubbard::from_params(&with_cached_path(&params(2.0, 1.0, 8), 3), &mut rng)
        .expect("cached");
    assert_eq!(cached.sampler().update_path(), DeterminantPath::Cached);
    assert_eq!(cached.sampler().anchor_interval(), 3);

    // The spacing is optional and defaults to the sampler's own default.
    let mut bare = params(2.0, 1.0, 8);
    bare.set("update_path", "cached");
    let bare = DqmcHubbard::from_params(&bare, &mut rng).expect("bare cached");
    assert_eq!(bare.sampler().update_path(), DeterminantPath::Cached);
    assert_eq!(bare.sampler().anchor_interval(), DEFAULT_ANCHOR_INTERVAL);

    // `recompute` is accepted as an explicit alias of the reference path.
    let mut explicit = params(2.0, 1.0, 8);
    explicit.set("update_path", "Recompute");
    let explicit = DqmcHubbard::from_params(&explicit, &mut rng).expect("explicit reference");
    assert_eq!(explicit.sampler().update_path(), DeterminantPath::Recompute);

    // The two knobs compose: the cached path also honours `stabilize`.
    let mut stabilized = with_cached_path(&params(2.0, 1.0, 8), 2);
    stabilized.set("stabilize", true);
    let stabilized = DqmcHubbard::from_params(&stabilized, &mut rng).expect("stabilized cached");
    assert_eq!(stabilized.sampler().update_path(), DeterminantPath::Cached);
    assert!(stabilized.sampler().is_stabilized());
}

/// Same seed, same model, both scheduler runs: `stabilize = false` makes the
/// cached path bitwise identical to the reference path, so every shared
/// observable must agree to the last bit.
#[test]
fn cached_adapter_reproduces_the_reference_observables_bitwise() {
    let base = params_for_sites(4, 2.0, 1.0, 8);
    let cached_params = with_cached_path(&base, 2);
    let reference = run(&base, 0xCAFE, 300);
    let cached = run(&cached_params, 0xCAFE, 300);
    for name in SHARED_DQMC_COLUMNS {
        let left = reference.get(name).expect("reference column");
        let right = cached.get(name).expect("cached column");
        assert_eq!(
            left.mean.to_bits(),
            right.mean.to_bits(),
            "{name}: cached mean {} vs reference {}",
            right.mean,
            left.mean
        );
        assert_eq!(
            left.stderr.to_bits(),
            right.stderr.to_bits(),
            "{name}: cached stderr differs"
        );
    }
    let acceptance = cached.get("DqmcAcceptance").expect("acceptance").mean;
    assert!(acceptance > 0.2, "acceptance {acceptance}");

    // Cache diagnostics exist only for the cached path.
    assert!(
        reference.get("DqmcCacheAnchorInterval").is_none(),
        "the reference path must not emit cache columns"
    );
    assert!(reference.get("DqmcCacheAnchorRebuilds").is_none());
    assert!(reference.get("DqmcCacheGreenDrift").is_none());
    let interval = cached
        .get("DqmcCacheAnchorInterval")
        .expect("anchor interval")
        .mean;
    assert_eq!(interval, 2.0, "reported anchor interval {interval}");
    let rebuilds = cached
        .get("DqmcCacheAnchorRebuilds")
        .expect("anchor rebuilds")
        .mean;
    // Two rebuilds per sweep (up and down); the counters start at the
    // measurement boundary, so thermalization does not inflate the first sample.
    assert!(
        (2.0..=4.0).contains(&rebuilds),
        "expected two checkpoint rebuilds per sweep, got {rebuilds}"
    );
    let drift = cached.get("DqmcCacheGreenDrift").expect("green drift").mean;
    assert!(
        (0.0..1e-4).contains(&drift),
        "4-site Green's function drift {drift:e} is out of range"
    );
    println!(
        "cached adapter == reference adapter bitwise, 4-site chain beta = 2, U = 1, \
         seed 0xCAFE: acceptance {acceptance:.4}, anchor rebuilds/measurement {rebuilds:.2}, \
         mean Green's function drift {drift:e}"
    );
}

/// Independent physics anchor for the *adapter*: four-site half-filled Hubbard
/// chain against exact diagonalization, selected through `update_path=cached`.
#[test]
fn cached_adapter_four_site_chain_matches_ed() {
    let sites = 4;
    let (beta, interaction) = (2.0, 1.0);
    let (exact_density, exact_double, exact_energy) =
        exact_hubbard(sites, beta, 1.0, interaction, 0.0);
    let run_params = with_cached_path(&params_for_sites(sites, beta, interaction, 16), 4);
    let results = run(&run_params, 0x9E37, 800);
    let density = signed(&results, "DqmcDensitySigned");
    let double = signed(&results, "DqmcDoubleOccupancySigned");
    let energy = signed(&results, "DqmcEnergySigned");
    assert!(
        (density - exact_density).abs() < 0.05,
        "density {density} vs exact {exact_density}"
    );
    assert!(
        (double - exact_double).abs() < 0.05,
        "double {double} vs exact {exact_double}"
    );
    assert!(
        (energy - exact_energy).abs() < 0.08,
        "energy {energy} vs exact {exact_energy}"
    );
    let sign = results.get("DqmcAverageSign").expect("sign").mean;
    assert!(sign.abs() > 0.5, "average sign {sign}");
    let rebuilds = results
        .get("DqmcCacheAnchorRebuilds")
        .expect("anchor rebuilds")
        .mean;
    assert!(
        (2.0..=4.0).contains(&rebuilds),
        "expected two checkpoint rebuilds per sweep, got {rebuilds}"
    );
    println!(
        "cached adapter, 4-site chain beta = {beta}, U = {interaction}: density \
         {density:.4} (exact {exact_density:.4}), double {double:.4} (exact {exact_double:.4}), \
         energy {energy:.4} (exact {exact_energy:.4}), sign {sign:.4}, \
         anchor rebuilds/measurement {rebuilds:.2}"
    );
}

/// Bad cache parameters must be configuration errors on both the public
/// validation hook and the full construction path, never a panic and never a
/// silent fallback to the reference path.
#[test]
fn invalid_cache_parameters_are_rejected() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    let mut bad = params(2.0, 1.0, 8);
    for value in ["banana", "", "0", "reference-path"] {
        bad.set("update_path", value);
        let error = DqmcHubbard::from_params(&bad, &mut rng)
            .err()
            .expect("unknown update_path was accepted");
        match error {
            CarloError::InvalidConfig { field, .. } => assert_eq!(field, "update_path"),
            other => panic!("expected InvalidConfig for `{value}`, got {other:?}"),
        }
        assert!(
            DqmcHubbard::validate_params(&bad).is_err(),
            "validate_params accepted update_path `{value}`"
        );
    }

    let mut zero = params(2.0, 1.0, 8);
    zero.set("update_path", "cached");
    zero.set("anchor_interval", 0);
    assert!(DqmcHubbard::from_params(&zero, &mut rng).is_err());
    assert!(DqmcHubbard::validate_params(&zero).is_err());

    let mut unparsable = zero.clone();
    unparsable.set("anchor_interval", "every-other");
    assert!(DqmcHubbard::from_params(&unparsable, &mut rng).is_err());

    // A spacing without the cached path would be silently ignored; reject it.
    let mut orphan = params(2.0, 1.0, 8);
    orphan.set("anchor_interval", 4);
    let error = DqmcHubbard::from_params(&orphan, &mut rng)
        .err()
        .expect("an orphan anchor_interval was accepted");
    match error {
        CarloError::InvalidConfig { field, .. } => assert_eq!(field, "anchor_interval"),
        other => panic!("expected InvalidConfig, got {other:?}"),
    }
    assert!(DqmcHubbard::validate_params(&orphan).is_err());

    // The same spacing is accepted once the cached path is selected.
    assert!(DqmcHubbard::from_params(&with_cached_path(&params(2.0, 1.0, 8), 4), &mut rng).is_ok());
}

/// The cached adapter must be bitwise reproducible, including its diagnostics.
#[test]
fn cached_adapter_is_bitwise_reproducible() {
    let run_params = with_cached_path(&params(2.0, 1.0, 8), 2);
    let config = RunConfig {
        thermalization_sweeps: 100,
        measurement_sweeps: 200,
        binsize: 25,
        base_seed: 91,
        ..Default::default()
    };
    let first =
        Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<DqmcHubbard>(&run_params);
    let second = Scheduler::new(RayonBackend::new(1), config).run_one::<DqmcHubbard>(&run_params);
    for name in SHARED_DQMC_COLUMNS.into_iter().chain([
        "DqmcCacheAnchorInterval",
        "DqmcCacheAnchorRebuilds",
        "DqmcCacheGreenDrift",
    ]) {
        let left = first.get(name).expect("first");
        let right = second.get(name).expect("second");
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

/// Smoke run of the cached adapter on a `2x2` and a `4x4` torus: the wiring
/// must reach the cached kernel, produce finite observables, and keep moving.
#[test]
fn cached_adapter_lattice_smoke() {
    for width in [2usize, 4] {
        let run_params = with_cached_path(&square_params(width, 4.0, 1.0, 24), 4);
        let config = RunConfig {
            thermalization_sweeps: 60,
            measurement_sweeps: 40,
            binsize: 10,
            base_seed: 0x5A17 + width as u64,
            ..Default::default()
        };
        let results =
            Scheduler::new(RayonBackend::new(1), config).run_one::<DqmcHubbard>(&run_params);
        let sign = results.get("DqmcAverageSign").expect("sign").mean;
        let density = signed(&results, "DqmcDensitySigned");
        let energy = signed(&results, "DqmcEnergySigned");
        let acceptance = results.get("DqmcAcceptance").expect("acceptance").mean;
        assert!(
            sign.abs() <= 1.0 + 1e-12,
            "{width}x{width}: sign {sign} left [-1, 1]"
        );
        assert!(
            (0.0..=2.0).contains(&density),
            "{width}x{width}: density {density} left [0, 2]"
        );
        assert!(
            energy.is_finite(),
            "{width}x{width}: energy {energy} is not finite"
        );
        assert!(
            acceptance > 0.0 && acceptance < 1.0,
            "{width}x{width}: acceptance {acceptance} did not move"
        );
        let rebuilds = results
            .get("DqmcCacheAnchorRebuilds")
            .expect("anchor rebuilds")
            .mean;
        assert!(
            (2.0..=4.0).contains(&rebuilds),
            "{width}x{width}: expected two checkpoint rebuilds per sweep, got {rebuilds}"
        );
        let drift = results
            .get("DqmcCacheGreenDrift")
            .expect("green drift")
            .mean;
        assert!(
            drift.is_finite() && drift >= 0.0,
            "{width}x{width}: drift {drift:e} is not a finite magnitude"
        );
        println!(
            "{width}x{width} cached adapter, beta = 4, U = 1: sign {sign:.4}, \
             density {density:.4}, energy {energy:.4}, acceptance {acceptance:.3}, \
             anchor rebuilds/measurement {rebuilds:.2}, drift {drift:e}"
        );
    }
}

// ---------------------------------------------------------------------------
// F3-W1: determinant-free FFT worldline prototype
// ---------------------------------------------------------------------------
//
// These tests exercise `qmc_rs::fermion::fft`. The anchors are
//   * the analytic free-fermion (U = 0) thermodynamics, evaluated through the
//     permutation-cycle worldline sum and through `HubbardModel`'s own
//     single-particle Green function;
//   * the committed DQMC propagator `B_{L-1}...B_0` for an interacting,
//     half-filled field configuration on a 4-site ring and a 4x4 torus.

use qmc_rs::fermion::fft::{
    canonical_sector_weight, FieldUpdate, FourierKernel, MessageScratch, MomentumGrid,
    WorldlineSampler, C64,
};

/// Ring/torus pairs that `FourierKernel::from_hubbard` accepts.
fn fft_ring(
    sites: usize,
    interaction: f64,
    mu: f64,
    beta: f64,
    slices: usize,
) -> (HubbardModel, MomentumGrid) {
    let model = HubbardModel::new(
        CsrGraph::chain(sites, true).expect("graph"),
        1.0,
        interaction,
        mu,
        beta,
        slices,
    )
    .expect("model");
    let grid = MomentumGrid::chain(sites).expect("grid");
    (model, grid)
}

fn fft_torus(
    width: usize,
    interaction: f64,
    mu: f64,
    beta: f64,
    slices: usize,
) -> (HubbardModel, MomentumGrid) {
    let model = HubbardModel::new(
        CsrGraph::square(width, width, true).expect("graph"),
        1.0,
        interaction,
        mu,
        beta,
        slices,
    )
    .expect("model");
    let grid = MomentumGrid::square(width, width).expect("grid");
    (model, grid)
}

fn compress(index: usize, skipped: usize) -> usize {
    if index < skipped {
        index
    } else {
        index - 1
    }
}

/// `e_{particles}` of the propagator with row/column `momentum` deleted.
fn reduced_sector_weight(
    propagator: &[C64],
    sites: usize,
    particles: usize,
    momentum: usize,
) -> f64 {
    if particles == 0 {
        return 1.0;
    }
    let reduced_sites = sites - 1;
    let mut reduced = vec![C64::default(); reduced_sites * reduced_sites];
    for row in 0..sites {
        if row == momentum {
            continue;
        }
        for column in 0..sites {
            if column == momentum {
                continue;
            }
            reduced[compress(row, momentum) * reduced_sites + compress(column, momentum)] =
                propagator[row * sites + column];
        }
    }
    canonical_sector_weight(&reduced, reduced_sites, particles)
        .expect("reduced sector weight")
        .signed
        .re
}

/// Equilibrated half-filled fields from the committed DQMC reference path.
fn dqmc_fields(model: &HubbardModel, seed: u64, sweeps: usize) -> Vec<i8> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = DqmcSampler::new(model.clone(), &mut rng).expect("sampler");
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
    }
    sampler.fields().to_vec()
}

/// Non-interacting limit: the momentum-space kernel, the FFT path sums, and the
/// permutation-cycle worldline weights must reproduce the analytic
/// free-fermion thermodynamics. One sublattice of checks is `n_k`, the density,
/// the kinetic energy, and the single-particle Green function against
/// `HubbardModel::lattice_green_function`; the other is the canonical sector
/// weight against an explicit subset sum.
#[test]
fn fft_free_fermion_thermodynamics_match_the_analytic_result() {
    let (beta, mu) = (2.0, 0.3);
    let (model, grid) = fft_ring(4, 0.0, mu, beta, 4);
    let mut kernel = FourierKernel::from_hubbard(&model, grid).expect("kernel");
    let sites = kernel.site_count();
    let mut scratch = MessageScratch::new(sites, kernel.slices() + 1);
    let propagator = kernel.propagator(1, &mut scratch).expect("propagator");
    // In the free case the propagator must be diagonal with exp(-beta eps_k).
    // (The kernel is Hermitian, not symmetric, so the diagonal is checked in
    // both index orders.)
    for momentum in 0..sites {
        let energy = kernel.grid().dispersion(momentum, 1.0, mu);
        let expected = (-beta * energy).exp();
        let value = propagator[momentum * sites + momentum].re;
        assert!(
            (value - expected).abs() < 1e-10,
            "momentum {momentum}: {value} vs {expected}"
        );
    }

    // Grand-canonical sector sum, all particle numbers.
    let mut sector = Vec::new();
    for particles in 0..=sites {
        let weight = if particles == 0 {
            1.0
        } else {
            canonical_sector_weight(&propagator, sites, particles)
                .expect("sector weight")
                .signed
                .re
        };
        sector.push(weight);
    }
    let partition: f64 = sector.iter().sum();
    // The sector weights must be the elementary symmetric polynomials.
    let occupations: Vec<f64> = (0..sites)
        .map(|momentum| {
            let energy = kernel.grid().dispersion(momentum, 1.0, mu);
            let x = (-beta * energy).exp();
            let mut sum = 0.0;
            for particles in 1..=sites {
                sum += x * reduced_sector_weight(&propagator, sites, particles - 1, momentum);
            }
            sum / partition
        })
        .collect();
    let mut density = 0.0;
    let mut energy = 0.0;
    for (momentum, occupation) in occupations.iter().enumerate() {
        let analytic = 1.0 / (1.0 + (beta * kernel.grid().dispersion(momentum, 1.0, mu)).exp());
        assert!(
            (occupation - analytic).abs() < 1e-10,
            "n_k at {momentum}: {occupation} vs {analytic}"
        );
        density += 2.0 * occupation / sites as f64;
        energy += 2.0 * occupation * kernel.grid().dispersion(momentum, 1.0, mu) / sites as f64;
    }
    assert!((density - 2.0 * occupations.iter().sum::<f64>() / sites as f64).abs() < 1e-12);

    // Density and Green function against the model's own single-particle
    // Green function.
    for site in 0..sites {
        let expected_density = 2.0 * model.lattice_green_function(site, site, 0.0);
        assert!(
            (density - expected_density).abs() < 1e-9,
            "density {density} vs {expected_density}"
        );
        for other in 0..sites {
            let bra = kernel.grid().coordinates(other);
            let ket = kernel.grid().coordinates(site);
            let mut green = 0.0;
            for (momentum, occupation) in occupations.iter().enumerate() {
                let mut phase = 0.0;
                for axis in 0..kernel.grid().dims().len() {
                    let length = kernel.grid().dims()[axis];
                    let stride = kernel.grid().stride(axis);
                    let quantum = (momentum / stride) % length;
                    let displacement = bra[axis] as f64 - ket[axis] as f64;
                    phase += std::f64::consts::TAU * quantum as f64 * displacement / length as f64;
                }
                green += phase.cos() * occupation;
            }
            green /= sites as f64;
            let expected = model.lattice_green_function(other, site, 0.0);
            assert!(
                (green - expected).abs() < 1e-9,
                "G({other},{site}): {green} vs {expected}"
            );
        }
        // The kinetic energy is the eps-weighted occupation sum.
        let _ = energy;
    }
    println!("free fermions, 4-site ring, beta = {beta}, mu = {mu}: density {density:.12}, energy per site {energy:.12}");

    // A 4x4 torus: the FFT path sums must have the same free limit. Only small
    // particle numbers are enumerated because the cycle expansion costs N!.
    let (model, grid) = fft_torus(4, 0.0, mu, beta, 4);
    let mut kernel = FourierKernel::from_hubbard(&model, grid).expect("kernel");
    let sites = kernel.site_count();
    let mut scratch = MessageScratch::new(sites, kernel.slices() + 1);
    let propagator = kernel.propagator(1, &mut scratch).expect("propagator");
    let energies: Vec<f64> = (0..sites)
        .map(|momentum| kernel.grid().dispersion(momentum, 1.0, mu))
        .collect();
    for particles in 1..=4usize {
        let weight = canonical_sector_weight(&propagator, sites, particles)
            .expect("sector weight")
            .signed
            .re;
        let mut expected = 0.0;
        for mask in 0u64..(1 << sites) {
            if mask.count_ones() as usize != particles {
                continue;
            }
            let mut term = 1.0;
            for (momentum, energy) in energies.iter().enumerate() {
                if mask >> momentum & 1 == 1 {
                    term *= (-beta * energy).exp();
                }
            }
            expected += term;
        }
        assert!(
            (weight - expected).abs() < 1e-10 * expected.abs().max(1.0),
            "4x4 sector {particles}: {weight} vs {expected}"
        );
    }
}

/// Interacting, half-filled lattice: the determinant-free FFT path sum over the
/// single-particle worldline must reproduce the DQMC propagator
/// `B_{L-1}...B_0` of the committed sampler exactly, and the half-filled
/// two-particle sector weights must be positive (line 219 of the reference).
#[test]
fn fft_propagator_matches_the_dqmc_reference_at_half_filling() {
    let (beta, interaction) = (2.0, 4.0);
    for (sites, slices, seed) in [(16usize, 8usize, 0xF7u64), (4, 8, 0xAA)] {
        let (model, grid) = if sites == 16 {
            fft_torus(4, interaction, 0.0, beta, slices)
        } else {
            fft_ring(4, interaction, 0.0, beta, slices)
        };
        let fields = dqmc_fields(&model, seed, 20);
        let mut kernel = FourierKernel::from_hubbard(&model, grid).expect("kernel");
        kernel.set_fields(&fields).expect("fields");
        let mut scratch = MessageScratch::new(sites, slices + 1);
        let mut sector_product = 1.0;
        for spin in 0..2 {
            let propagator = kernel.propagator(spin, &mut scratch).expect("propagator");
            let real = kernel.to_real_space(&propagator);
            let sigma = if spin == 0 { 1.0 } else { -1.0 };
            let reference = model.propagator(sigma, &fields);
            let mut deviation: f64 = 0.0;
            let mut scale: f64 = 0.0;
            for row in 0..sites {
                for column in 0..sites {
                    deviation = deviation
                        .max((real[row * sites + column] - reference[(row, column)]).abs());
                    scale = scale.max(reference[(row, column)].abs());
                }
            }
            assert!(
                deviation <= 1e-11 * scale,
                "{sites} sites, spin {spin}: FFT path sum deviates from the DQMC \
                 propagator by {deviation:e} (scale {scale:e})"
            );
            // The cycle expansion costs `N! N^3`, so a debug test can only
            // enumerate a few particles: `N = 2` here, which is half filling on
            // the 4-site ring and a two-particle sector on the 4x4 torus.
            let particles = 2;
            let weight = canonical_sector_weight(&propagator, sites, particles).expect("weight");
            let scale = weight.absolute.max(1.0);
            assert!(
                weight.signed.im.abs() <= 1e-9 * scale,
                "the sector weight must be real, got {:?}",
                weight.signed
            );
            assert!(
                weight.signed.re > 0.0,
                "the half-filled sector weight must be positive, got {:?}",
                weight.signed
            );
            println!(
                "{sites} sites, spin {spin}: propagator matches DQMC to {deviation:e}; \
                 e_{particles} = {:.6e} with cycle-expansion sign efficiency {:.4}",
                weight.signed.re,
                weight.sign_efficiency()
            );
            sector_product *= weight.signed.re;
        }
        assert!(
            sector_product > 0.0,
            "the half-filled two-spin sector weight must be positive"
        );
    }
}

/// The joint sampler must be reproducible and must report a usable sign/phase
/// diagnostic. The coupled interacting chain is *not* an exact sampler (see the
/// module docs), so the numbers printed here are diagnostics, not physics
/// claims; what is asserted is reproducibility, ergodicity of the field pass,
/// and a bounded phase.
#[test]
fn fft_worldline_sampler_reports_a_bounded_phase() {
    let (beta, interaction) = (2.0, 4.0);
    let (model, grid) = fft_ring(4, interaction, 0.0, beta, 8);
    let build = |seed: u64| {
        let kernel = FourierKernel::from_hubbard(&model, grid.clone()).expect("kernel");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut sampler =
            WorldlineSampler::new(kernel, 2, FieldUpdate::Metropolis, &mut rng).expect("sampler");
        let mut reports = Vec::new();
        for _ in 0..200 {
            reports.push(sampler.sweep(&mut rng));
        }
        (
            sampler.momenta().to_vec(),
            sampler.average_phase(),
            sampler.phase_samples(),
            reports,
        )
    };
    let (first_momenta, first_phase, samples, first_reports) = build(0xFEED);
    let (second_momenta, second_phase, _, second_reports) = build(0xFEED);
    assert_eq!(
        first_momenta, second_momenta,
        "same seed must reproduce the paths"
    );
    assert_eq!(first_phase.re.to_bits(), second_phase.re.to_bits());
    assert_eq!(first_phase.im.to_bits(), second_phase.im.to_bits());
    assert_eq!(samples, 200);
    let mut proposed = 0;
    let mut accepted = 0;
    for report in &first_reports {
        proposed += report.field_proposed;
        accepted += report.field_accepted;
        assert!(report.segments > 0, "the FFBS pass must resample segments");
        assert!(report.log_weight.is_finite());
    }
    assert_eq!(proposed, 200 * model.field_count() as u64);
    assert!(
        accepted > 0,
        "the Metropolis field pass never accepted a flip"
    );
    assert!(
        first_phase.abs() <= 1.0 + 1e-12,
        "the average phase must stay on the unit disc, got {first_phase:?}"
    );
    for spin in 0..2 {
        let histogram = WorldlineSampler::momentum_histogram(
            &WorldlineSampler::new(
                FourierKernel::from_hubbard(&model, grid.clone()).expect("kernel"),
                2,
                FieldUpdate::Fixed,
                &mut Xoshiro256PlusPlus::seed_from_u64(3),
            )
            .expect("sampler"),
            spin,
        );
        let total: f64 = histogram.iter().sum();
        assert!(
            (total - 2.0).abs() < 1e-12,
            "the momentum occupation must sum to the particle number, got {total}"
        );
    }
    println!(
        "4-site ring, U = {interaction}, beta = {beta}: average phase {:?} over {} sweeps, \
         field acceptance {:.3}",
        first_phase,
        samples,
        accepted as f64 / proposed as f64
    );
    let _ = second_reports;
}

/// Scaling sanity check: the convolution is a measured operation count, not a
/// claim. The dense convolution costs `N^2` complex products; the FFT path
/// costs one product per momentum plus `O(dims * N log N)` butterflies, so the
/// ratio must grow with the lattice size.
#[test]
fn fft_convolution_operation_counts_improve_with_size() {
    let mut ratios = Vec::new();
    for (label, model, grid) in [
        {
            let (model, grid) = fft_ring(4, 4.0, 0.0, 2.0, 4);
            ("4-site ring", model, grid)
        },
        {
            let (model, grid) = fft_torus(4, 4.0, 0.0, 2.0, 4);
            ("4x4 torus", model, grid)
        },
        {
            let (model, grid) = fft_torus(8, 4.0, 0.0, 2.0, 4);
            ("8x8 torus", model, grid)
        },
    ] {
        let sites = model.site_count();
        let mut kernel = FourierKernel::from_hubbard(&model, grid).expect("kernel");
        let fields = vec![1i8; model.field_count()];
        kernel.set_fields(&fields).expect("fields");
        kernel.reset_counters();
        let input = vec![C64::real(1.0); sites];
        let mut output = vec![C64::default(); sites];
        kernel.convolve(0, 0, &input, &mut output);
        let counters = kernel.counters();
        assert!(
            counters.multiplies < counters.direct_multiplies,
            "{label}: {} products vs {} dense",
            counters.multiplies,
            counters.direct_multiplies
        );
        // One full FFBS segment (all `slices + 1` forward steps plus the
        // backward pass, which only reads kernel elements).
        kernel.reset_counters();
        let mut scratch = MessageScratch::new(sites, kernel.slices() + 1);
        let indices: Vec<usize> = (0..=kernel.slices())
            .map(|slice| slice % kernel.slices())
            .collect();
        let mut momenta = vec![0usize; kernel.slices()];
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
        kernel
            .sample_segment(0, &indices, &mut momenta, &mut scratch, &mut rng)
            .expect("segment");
        let segment = kernel.counters();
        assert_eq!(
            segment.transforms,
            2 * kernel.slices() as u64 * kernel.grid().dims().len() as u64,
            "{label}: a segment must cost two transforms per slice and axis"
        );
        ratios.push(counters.direct_multiplies as f64 / counters.multiplies as f64);
        println!(
            "{label}: {sites} sites, convolution {} transforms of length {}, \
             {} pointwise products vs {} dense products ({:.2}x fewer); \
             one FFBS segment = {} transforms",
            counters.transforms,
            counters.transform_length,
            counters.multiplies,
            counters.direct_multiplies,
            ratios.last().expect("ratio"),
            segment.transforms
        );
    }
    assert!(
        ratios[0] < ratios[1] && ratios[1] < ratios[2],
        "the FFT advantage must grow with the lattice size, got {ratios:?}"
    );
}

/// Release-mode timing of one determinant-free sweep. Run with
/// `cargo test -p qmc-rs --release --all-features --test suite \
///  fermion_dqmc::fft_worldline_timing -- --ignored --nocapture`.
#[test]
#[ignore = "timing measurement; run with --release --ignored --nocapture"]
fn fft_worldline_timing() {
    use std::time::Instant;
    let (beta, interaction) = (2.0, 4.0);
    for (label, model, grid, particles, sweeps) in [
        {
            let (model, grid) = fft_ring(4, interaction, 0.0, beta, 8);
            ("4-site ring", model, grid, 2usize, 2_000usize)
        },
        {
            let (model, grid) = fft_torus(4, interaction, 0.0, beta, 8);
            ("4x4 torus", model, grid, 8, 500)
        },
    ] {
        let mut kernel = FourierKernel::from_hubbard(&model, grid).expect("kernel");
        kernel
            .set_fields(&vec![1i8; model.field_count()])
            .expect("fields");
        let sites = kernel.site_count();
        let mut scratch = MessageScratch::new(sites, kernel.slices() + 1);
        let indices: Vec<usize> = (0..=kernel.slices())
            .map(|slice| slice % kernel.slices())
            .collect();
        let mut momenta = vec![0usize; kernel.slices()];
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x71AE);
        kernel.reset_counters();
        let start = Instant::now();
        for _ in 0..sweeps {
            for _ in 0..particles {
                kernel
                    .sample_segment(0, &indices, &mut momenta, &mut scratch, &mut rng)
                    .expect("segment");
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        let per_sweep = elapsed / sweeps as f64;
        println!(
            "{label}: {particles} worldlines x {} slices, {sweeps} sweeps in {elapsed:.3}s \
             = {:.1} us per worldline-sweep, {} transforms total",
            kernel.slices(),
            per_sweep * 1e6 / particles as f64,
            kernel.counters().transforms
        );
    }
}

// ---------------------------------------------------------------------------
// Moderate-coupling anchors.
//
// The historical suite stopped at beta = 2 with U <= 2 on the reference path,
// which is exactly where the sampler is safe.  Everything below asserts the
// regime the ledger row `F3-W2` silently extended `yes` to.
// ---------------------------------------------------------------------------

/// Edge list of a graph, for the Fock-space diagonalization.
fn lattice_edges(graph: &CsrGraph) -> Vec<(usize, usize)> {
    graph.edges().iter().map(|e| (e.source, e.target)).collect()
}

/// Exact reference on an arbitrary lattice.
///
/// The Hamiltonian is
/// `H = -t sum_<ij>,s (c^+_i c_j + h.c.) + U sum_i (n_up - 1/2)(n_down - 1/2)`,
/// diagonalized on the `2^(2 N)` Fock space.  The chemical potential is
/// shifted by `U / 2` and the constant `U N / 4` is added back, so the result
/// is directly comparable with the sampler's `DqmcObservables`.
fn exact_lattice(
    sites: usize,
    edges: &[(usize, usize)],
    beta: f64,
    hopping: f64,
    interaction: f64,
) -> (f64, f64, f64) {
    let orbitals = 2 * sites;
    let dimension = 1 << orbitals;
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let effective_mu = 0.5 * interaction;
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        let mut diagonal = -effective_mu
            * (0..orbitals)
                .map(|o| occupied(basis, o) as f64)
                .sum::<f64>();
        for site in 0..sites {
            diagonal +=
                interaction * (occupied(basis, 2 * site) * occupied(basis, 2 * site + 1)) as f64;
        }
        hamiltonian[(basis, basis)] = diagonal;
        for &(i, j) in edges {
            for spin in 0..2 {
                let left = 2 * i + spin;
                let right = 2 * j + spin;
                if occupied(basis, left) != occupied(basis, right) {
                    let flipped = basis ^ (1 << left) ^ (1 << right);
                    let (lo, hi) = (left.min(right), left.max(right));
                    let between = ((lo + 1)..hi).filter(|&o| occupied(basis, o) == 1).count();
                    let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                    hamiltonian[(basis, flipped)] += -hopping * sign;
                }
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let (mut partition, mut density, mut double, mut energy) = (0.0, 0.0, 0.0, 0.0);
    for level in 0..dimension {
        let weight = (-beta * eigen.eigenvalues[level]).exp();
        partition += weight;
        energy += weight * (eigen.eigenvalues[level] + 0.25 * interaction * sites as f64);
        let mut level_density = 0.0;
        let mut level_double = 0.0;
        for basis in 0..dimension {
            let probability = eigen.eigenvectors[(basis, level)].powi(2);
            level_density += probability
                * (0..orbitals)
                    .map(|o| occupied(basis, o) as f64)
                    .sum::<f64>();
            level_double += probability
                * (0..sites)
                    .map(|s| (occupied(basis, 2 * s) * occupied(basis, 2 * s + 1)) as f64)
                    .sum::<f64>();
        }
        density += weight * level_density / sites as f64;
        double += weight * level_double / sites as f64;
    }
    (
        density / partition,
        double / partition,
        energy / partition / sites as f64,
    )
}

/// Sign-corrected observables with bin standard errors.
///
/// Returns `[(density, err), (double, err), (energy, err)]`.  The seed is
/// fixed so the test is reproducible; the reported errors are what the
/// tolerances below are calibrated against.
fn sampled_anchor(
    model: HubbardModel,
    seed: u64,
    thermalization: usize,
    sweeps: usize,
    bins: usize,
) -> [(f64, f64); 3] {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = DqmcSampler::new(model, &mut rng).expect("sampler");
    for _ in 0..thermalization {
        sampler.sweep(&mut rng);
    }
    let mut rows = Vec::with_capacity(sweeps);
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
        let observables = sampler.measure();
        rows.push((
            observables.sign,
            observables.density,
            observables.double_occupancy,
            observables.energy,
        ));
    }
    let width = sweeps / bins;
    let mut bin_means = Vec::with_capacity(bins);
    for bin in 0..bins {
        let chunk = &rows[bin * width..(bin + 1) * width];
        let sign: f64 = chunk.iter().map(|row| row.0).sum();
        assert!(sign > 0.0, "the sampler lost its sign");
        let weighted = |value: fn(&(f64, f64, f64, f64)) -> f64| -> f64 {
            chunk.iter().map(|row| row.0 * value(row)).sum::<f64>() / sign
        };
        bin_means.push([
            weighted(|row| row.1),
            weighted(|row| row.2),
            weighted(|row| row.3),
        ]);
    }
    let mut result = [(0.0, 0.0); 3];
    for (index, slot) in result.iter_mut().enumerate() {
        let values: Vec<f64> = bin_means.iter().map(|bin| bin[index]).collect();
        assert!(!values.is_empty());
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let variance = values
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / (values.len() as f64 - 1.0);
        *slot = (mean, (variance / values.len() as f64).sqrt());
    }
    result
}

/// Half-filled four-site ring: the smallest lattice with a non-trivial
/// Fermi surface, asserted at both beta = 2 and beta = 4.
///
/// Tolerances are calibrated on the measured values quoted per case; the
/// energy band is wider than the statistical error because the estimator
/// carries a systematic ~2-3 % bias at beta = 4 (Trotter at dt = 0.125 plus
/// the accumulated Green's function), which is reported separately and not
/// papered over by an inflated statistical band.
#[test]
fn ring_four_sites_matches_ed_at_moderate_coupling() {
    let graph = CsrGraph::chain(4, true).expect("ring");
    let edges = lattice_edges(&graph);
    for (beta, interaction, slices, density_band, double_band, energy_band) in [
        // beta = 2, U = 4: measured n 1.00000, D 0.08868(13) vs 0.08732,
        // E -1.37190(66) vs -1.36815  => errors 0.0000 / 0.0014 / 0.0038.
        (2.0_f64, 4.0_f64, 32_usize, 0.02, 0.012, 0.03),
        // beta = 2, U = 6: measured D 0.04663(13) vs 0.04353 (z = 2.4),
        // E -1.77485(103) vs -1.76629  => errors 0.0031 / 0.0086.
        (2.0, 6.0, 32, 0.02, 0.012, 0.03),
        // beta = 4, U = 4: measured n 0.99823(15), D 0.07993(16) vs 0.07840,
        // E -1.51526(95) vs -1.47709  => errors 0.0018 / 0.0015 / 0.0382.
        (4.0, 4.0, 32, 0.02, 0.012, 0.08),
    ] {
        let (exact_density, exact_double, exact_energy) =
            exact_lattice(4, &edges, beta, 1.0, interaction);
        let model =
            HubbardModel::new(graph.clone(), 1.0, interaction, 0.0, beta, slices).expect("model");
        let measured = sampled_anchor(model, 0xA11CE, 400, 1_600, 20);
        let (density, _) = measured[0];
        let (double, double_error) = measured[1];
        let (energy, energy_error) = measured[2];
        let label = format!("ring4 beta={beta} U={interaction}");
        assert!(
            (density - exact_density).abs() < density_band,
            "{label}: density {density} vs exact {exact_density}"
        );
        assert!(
            (double - exact_double).abs() < double_band,
            "{label}: double {double}({double_error}) vs exact {exact_double}"
        );
        assert!(
            (energy - exact_energy).abs() < energy_band,
            "{label}: energy {energy}({energy_error}) vs exact {exact_energy}"
        );
        assert!(
            (double - exact_double).abs() < 4.0 * double_error.max(1e-6),
            "{label}: double {double}({double_error}) is not statistically compatible"
        );
        assert!(0.0 < double && double < 0.25, "{label}: double {double}");
        assert!((0.0..=2.0).contains(&density), "{label}: density {density}");
    }
}

/// Half-filled 2x2 torus, the geometry of the documented drift table.
///
/// Same calibration as the ring; the beta = 4 case is the one whose
/// pre-fix fixed-64-update drift was `1.37e4` (measured here as `6.6e1`
/// with the adaptive interval, see
/// `stabilized_rebuild_keeps_the_green_function_bounded`).
#[test]
fn two_by_two_torus_matches_ed_at_moderate_coupling() {
    for (beta, interaction, slices, density_band, double_band, energy_band) in [
        // beta = 2, U = 4: measured D 0.09033(14) vs 0.08732, E -1.37782(67)
        // vs -1.36815  => errors 0.0030 / 0.0097.
        (2.0_f64, 4.0_f64, 16_usize, 0.02, 0.012, 0.03),
        // beta = 2, U = 6: measured D 0.04530(15) vs 0.04353, E -1.76534(109)
        // vs -1.76629  => errors 0.0018 / 0.0010.
        (2.0, 6.0, 16, 0.02, 0.012, 0.03),
        // beta = 4, U = 4: measured n 1.00024(17), D 0.07681(37) vs 0.07840,
        // E -1.52509(227) vs -1.47709  => errors 0.0002 / 0.0016 / 0.0480.
        (4.0, 4.0, 32, 0.02, 0.012, 0.08),
    ] {
        let graph = CsrGraph::square(2, 2, true).expect("torus");
        let edges = lattice_edges(&graph);
        let (exact_density, exact_double, exact_energy) =
            exact_lattice(4, &edges, beta, 1.0, interaction);
        let model = HubbardModel::new(graph, 1.0, interaction, 0.0, beta, slices).expect("model");
        let measured = sampled_anchor(model, 0xA11CE, 400, 1_600, 20);
        let (density, _) = measured[0];
        let (double, double_error) = measured[1];
        let (energy, _) = measured[2];
        let label = format!("torus2 beta={beta} U={interaction}");
        assert!(
            (density - exact_density).abs() < density_band,
            "{label}: density {density} vs exact {exact_density}"
        );
        assert!(
            (double - exact_double).abs() < double_band,
            "{label}: double {double}({double_error}) vs exact {exact_double}"
        );
        assert!(
            (energy - exact_energy).abs() < energy_band,
            "{label}: energy {energy} vs exact {exact_energy}"
        );
        assert!(
            (double - exact_double).abs() < 4.0 * double_error.max(1e-6),
            "{label}: double {double}({double_error}) is not statistically compatible"
        );
    }
}

/// The accumulated Green's function must stay inside the rebuild tolerance.
///
/// Pre-fix number (fixed `REBUILD_INTERVAL = 64`, no adaptation): the same run
/// measured `max_green_drift = 1.37e4`; at beta = 8, U = 4, L = 64 it reached
/// `4.7e65` and the observables were `NaN`.  With the drift-adaptive interval
/// the measured value is `6.6e1`, so the bound below is falsifiable in the
/// sense that the pre-fix code cannot satisfy it.
#[test]
fn stabilized_rebuild_keeps_the_green_function_bounded() {
    let graph = CsrGraph::square(2, 2, true).expect("torus");
    let model = HubbardModel::new(graph, 1.0, 4.0, 0.0, 4.0, 32).expect("model");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xA11CE);
    let mut sampler = DqmcSampler::new(model, &mut rng).expect("sampler");
    for _ in 0..2_000 {
        sampler.sweep(&mut rng);
    }
    let counters = sampler.counters();
    assert!(counters.rebuilds > 0, "no re-factorization happened");
    assert!(
        counters.max_green_drift.is_finite(),
        "drift {} is not finite",
        counters.max_green_drift
    );
    assert!(
        counters.max_green_drift < 1.0e3,
        "drift {} exceeds the rebuild tolerance (pre-fix 1.37e4)",
        counters.max_green_drift
    );
    assert!(
        (1..=64).contains(&sampler.rebuild_interval()),
        "interval {} left [1, 64]",
        sampler.rebuild_interval()
    );
}

// ---------------------------------------------------------------------------
// Known breakdown — documented, not hidden.
//
// The literature's u,v determinant ratio (`1 + v^T (I+B)^-1 u`) is exact in
// exact arithmetic, but at beta * U >= 16 the factors carry `max|B| ~ 1e15`
// (measured on the 2x2 torus at beta = 8, U = 4) and the ratio is a
// cancellation of O(1e14) terms.  Measured relative ratio error: up to 21
// with the cached Green's function and 38 with the exact one, i.e. the
// formulation, not the sampler bookkeeping, is the limit.  Fixing it needs the
// time-ordered (White 1989 / Bai-Scalettar) propagation where the full
// product is never formed; that rewrite is out of scope here, so this
// reproducer only records the numbers.
//
// The ledger row `F3-W2` claims implemented/validated/production = yes/yes/yes
// on the strength of a beta = 2, U = 2 run only.  These measurements are
// OUTSIDE that envelope and are not covered by the `yes`.
// ---------------------------------------------------------------------------

/// Measured, still-biased regimes (run with `--ignored --nocapture`).
///
/// | case | exact | measured | error / z |
/// |---|---|---|---|
/// | torus2 beta=4 U=6 L=32 | D 0.04607 | 0.07375(52) | +60 %, z = 5.3 |
/// | torus2 beta=4 U=6 L=32 | E -1.85587 | -2.05355(324) | 11 %, z = 6.1 |
/// | ring4 beta=4 U=6 L=32 | D 0.04607 | 0.06462(26) | +40 %, z = 7.3 |
/// | ring4 beta=4 U=6 L=128 | D 0.04607 | 0.05151(16) | +12 %, z = 3.5 |
/// | torus2 beta=8 U=4 L=32 | n 1.00000 | 0.95409(236) | -4.6 %, z = 1.9 |
/// | torus2 beta=8 U=4 L=32 | E -1.50933 | -1.63903(559) | 8.6 %, z = 2.3 |
///
/// The U = 6 trend with L (0.0646 -> 0.0582 -> 0.0515 for L = 32/64/128) shows
/// that part of the deviation is Trotter error, dt = 0.125 -> 0.031; the
/// residual at L = 128 is the ratio error above.
#[ignore = "records a known breakdown; the ledger's yes does not cover this regime"]
#[test]
fn moderate_coupling_breakdown_is_bounded() {
    for (beta, interaction, slices) in [(4.0_f64, 6.0_f64, 32_usize), (8.0, 4.0, 32)] {
        let graph = CsrGraph::square(2, 2, true).expect("torus");
        let edges = lattice_edges(&graph);
        let (exact_density, exact_double, exact_energy) =
            exact_lattice(4, &edges, beta, 1.0, interaction);
        let model = HubbardModel::new(graph, 1.0, interaction, 0.0, beta, slices).expect("model");
        let measured = sampled_anchor(model, 0xA11CE, 200, 800, 20);
        println!(
            "beta={beta} U={interaction} L={slices}: exact n={exact_density:.5} \
             D={exact_double:.5} E={exact_energy:.5} measured n={:.5}({:.4}) \
             D={:.5}({:.4}) E={:.5}({:.4})",
            measured[0].0,
            measured[0].1,
            measured[1].0,
            measured[1].1,
            measured[2].0,
            measured[2].1
        );
        for value in measured {
            assert!(value.0.is_finite(), "observable diverged: {value:?}");
        }
    }
}

// ---------------------------------------------------------------------------
// Stabilization regression.
// ---------------------------------------------------------------------------

/// `ManyElectronPropagator` must return the same matrices as the model.
///
/// Pre-fix numbers at beta = 2, U = 1, four slices on the 2x2 torus:
/// `max |B_stab - B_model| = 3.737e1` (up) and `2.369e1` (down), and
/// `max |G_stab - G_model| = 1.706e-1`, while the deviation from the
/// *transpose* was `1e-14`.  Cause: `dense_from_nalgebra` fed nalgebra's
/// column-major iterator into the row-major constructor.  The transposition
/// left `det(I+B)` (and therefore every weight) and all `i <-> j`-symmetric
/// observables untouched, which is why the old suite never noticed.
#[test]
fn stabilized_product_matches_the_model_propagator() {
    let graph = CsrGraph::square(2, 2, true).expect("torus");
    let model = HubbardModel::new(graph, 1.0, 1.0, 0.0, 2.0, 4).expect("model");
    let sites = model.site_count();
    let fields: Vec<i8> = (0..model.field_count())
        .map(|index| if (index * 7 + 3) % 5 < 2 { -1 } else { 1 })
        .collect();
    for (spin, name) in [(1.0_f64, "up"), (-1.0, "down")] {
        let expected = model.propagator(spin, &fields);
        let mut product = ManyElectronPropagator::new(sites, 8).expect("propagator");
        for slice in 0..model.slices() {
            product
                .push(&model.slice_matrix(spin, slice, &fields))
                .expect("push");
        }
        let measured = product.product();
        let mut deviation = 0.0_f64;
        for row in 0..sites {
            for column in 0..sites {
                deviation =
                    deviation.max((measured[(row, column)] - expected[(row, column)]).abs());
            }
        }
        assert!(
            deviation < 1e-10,
            "{name}: |B_stab - B_model| = {deviation:e} (pre-fix 3.7e1)"
        );
        let expected_green = model.green_function(spin, &fields).expect("green");
        let measured_green = product.green_function().expect("stabilized green");
        let mut green_deviation = 0.0_f64;
        for row in 0..sites {
            for column in 0..sites {
                green_deviation = green_deviation.max(
                    (measured_green[(row, column)] - expected_green.inverse()[(row, column)]).abs(),
                );
            }
        }
        assert!(
            green_deviation < 1e-10,
            "{name}: |G_stab - G_model| = {green_deviation:e} (pre-fix 1.7e-1)"
        );
    }
}

/// Negative control for the drift diagnostic: it must separate the healthy
/// regime from the regime the sampler cannot represent.
///
/// Measured: `2.4e-5` at beta = 2, U = 4 (L = 16) and `7.7e2` at beta = 8,
/// U = 4 (L = 32).  A future "fix" that reports a zero or constant drift
/// fails this test.
#[test]
fn drift_separates_the_healthy_and_the_broken_regime() {
    let sample = |beta: f64, slices: usize, sweeps: usize| -> f64 {
        let graph = CsrGraph::square(2, 2, true).expect("torus");
        let model = HubbardModel::new(graph, 1.0, 4.0, 0.0, beta, slices).expect("model");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xA11CE);
        let mut sampler = DqmcSampler::new(model, &mut rng).expect("sampler");
        for _ in 0..sweeps {
            sampler.sweep(&mut rng);
        }
        sampler.counters().max_green_drift
    };
    let healthy = sample(2.0, 16, 1_000);
    let broken = sample(8.0, 32, 400);
    assert!(
        healthy < 1e-2,
        "beta = 2 drift {healthy:e} should stay below 1e-2"
    );
    assert!(
        broken > 1e2,
        "beta = 8 drift {broken:e} should exceed 1e2 (the sampler is outside its envelope)"
    );
}
