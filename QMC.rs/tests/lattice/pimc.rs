//! Validation for the Trotterized TFIM path-integral solver.
//!
//! Three independent references:
//! - exact enumeration of the `2 x 2` space-time Ising model (validates the
//!   Wolff sampler against its own Boltzmann distribution);
//! - exact diagonalization of the two-site TFIM (validates the Trotter
//!   mapping and the `M -> infinity` limit);
//! - exact enumeration over a *non-uniform* bond table (validates that the
//!   per-bond couplings, not a single scalar, reach the Wolff measure and the
//!   energy estimator).

use carlo_rs::{FromParams, Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use qmc_rs::graph::{CsrGraph, EdgeSpec};
use qmc_rs::lattice::pimc::observables::measure_observables;
use qmc_rs::lattice::pimc::{PimcState, WolffUpdater};
use qmc_rs::lattice::{PimcTfim, PimcTfimModel};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

#[test]
fn layer_moments_and_space_time_moments_are_distinct() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let model = PimcTfimModel::new(graph, 1.0, 1.0, 2.0, 2).expect("model");
    let mut state = PimcState::all_up(&model);
    // Layer densities +1 and -1/2 give a space-time density of 1/4.
    state.flip_cluster(&[4, 5, 6]);
    let obs = measure_observables(&model, &state, 3);
    assert_eq!(obs.magnetization_z, 0.25);
    assert_eq!(obs.magnetization_z_squared, 1.0 / 16.0);
    assert_eq!(obs.magnetization_z_fourth, 1.0 / 256.0);
    assert_eq!(obs.equal_time_magnetization_squared, 5.0 / 8.0);
    assert_eq!(obs.equal_time_magnetization_fourth, 17.0 / 32.0);

    state.flip_cluster(&[7]);
    let obs = measure_observables(&model, &state, 1);
    assert_eq!(obs.magnetization_z_squared, 0.0);
    assert_eq!(obs.magnetization_z_fourth, 0.0);
    assert_eq!(obs.equal_time_magnetization_squared, 1.0);
    assert_eq!(obs.equal_time_magnetization_fourth, 1.0);
}

#[test]
fn carlo_records_both_moment_conventions() {
    use carlo_rs::{Context, MonteCarlo};

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut sim = PimcTfim::from_params(&params(8), &mut rng).expect("simulation");
    let obs = measure_observables(sim.model(), sim.state(), 0);
    let mut ctx = Context::new_with_binsize(rng, 0, 1);
    sim.measure(&mut ctx);
    let data = ctx.measurements().observables();
    for (name, value) in [
        ("PimcM2Z", obs.magnetization_z_squared),
        ("PimcM4Z", obs.magnetization_z_fourth),
        ("PimcEqualTimeM2", obs.equal_time_magnetization_squared),
        ("PimcEqualTimeM4", obs.equal_time_magnetization_fourth),
    ] {
        assert_eq!(data[name].bins()[0][0], value, "{name}");
    }
}

fn params(slices: usize) -> Params {
    let mut params = Params::new();
    params.set("beta", 2.0);
    params.set("J", 1.0);
    params.set("h", 1.0);
    params.set("slices", slices);
    params.set("clusters_per_sweep", 2);
    params.set("topology", "chain");
    params.set("L", 2);
    params.set("pbc", false);
    params
}

fn run(params: &Params, seed: u64) -> Results {
    let config = RunConfig {
        thermalization_sweeps: 2_000,
        measurement_sweeps: 20_000,
        binsize: 100,
        base_seed: seed,
        ..Default::default()
    };
    Scheduler::new(RayonBackend::new(1), config).run_one::<PimcTfim>(params)
}

/// Exact expectation values of a small `slices x sites` space-time Ising model.
///
/// Returns the squared magnetization, the unweighted nearest-neighbour
/// correlation and the exchange energy `-(1 / (M N)) sum_s sum_b J_b sz sz`.
/// The last one carries the bond table `J_b` explicitly, so it is the quantity
/// that a scalar-only model cannot get right once the bonds differ.
fn exact_two_by_two(model: &PimcTfimModel) -> (f64, f64, f64) {
    let slices = model.slices();
    let sites = model.site_count();
    let space = model.space_couplings();
    let time = model.time_coupling();
    let total = (slices * sites) as f64;
    let mut partition = 0.0;
    let mut m2 = 0.0;
    let mut nn = 0.0;
    let mut exchange = 0.0;
    for bits in 0..(1_u32 << (slices * sites)) {
        let spin = |slice: usize, site: usize| -> f64 {
            if (bits >> (slice * sites + site)) & 1 == 0 {
                1.0
            } else {
                -1.0
            }
        };
        let mut spatial = 0.0;
        for slice in 0..slices {
            for (bond, edge) in model.graph().edges().iter().enumerate() {
                spatial += space[bond] * spin(slice, edge.source) * spin(slice, edge.target);
            }
        }
        let mut temporal = 0.0;
        for slice in 0..slices {
            for site in 0..sites {
                temporal += spin(slice, site) * spin((slice + 1) % slices, site);
            }
        }
        let weight = (spatial + time * temporal).exp();
        let mut magnetization = 0.0;
        for slice in 0..slices {
            for site in 0..sites {
                magnetization += spin(slice, site);
            }
        }
        magnetization /= total;
        let mut correlation = 0.0;
        let mut bonds = 0;
        let mut bond_energy = 0.0;
        for slice in 0..slices {
            for (bond, edge) in model.graph().edges().iter().enumerate() {
                let product = spin(slice, edge.source) * spin(slice, edge.target);
                correlation += product;
                bond_energy += model.coupling_for(bond) * product;
                bonds += 1;
            }
        }
        let correlation = if bonds == 0 {
            0.0
        } else {
            correlation / bonds as f64
        };
        partition += weight;
        m2 += weight * magnetization * magnetization;
        nn += weight * correlation;
        exchange += weight * bond_energy;
    }
    (
        m2 / partition,
        nn / partition,
        -exchange / (partition * total),
    )
}

/// Exact equal-time `<sz_1 sz_2>` of `H = -J sz sz - h(sx + sx)`.
fn exact_two_site_correlation(beta: f64, coupling: f64, field: f64) -> f64 {
    let mut hamiltonian = DMatrix::<f64>::zeros(4, 4);
    let z = |basis: usize, site: usize| -> f64 {
        if (basis >> site) & 1 == 0 {
            1.0
        } else {
            -1.0
        }
    };
    for basis in 0..4 {
        hamiltonian[(basis, basis)] = -coupling * z(basis, 0) * z(basis, 1);
        hamiltonian[(basis, basis ^ 1)] += -field;
        hamiltonian[(basis, basis ^ 2)] += -field;
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let mut exp_h = DMatrix::<f64>::zeros(4, 4);
    for level in 0..4 {
        let weight = (-beta * eigen.eigenvalues[level]).exp();
        for row in 0..4 {
            for column in 0..4 {
                exp_h[(row, column)] +=
                    weight * eigen.eigenvectors[(row, level)] * eigen.eigenvectors[(column, level)];
            }
        }
    }
    let operator = DMatrix::from_diagonal(&DVector::from_vec(
        (0..4).map(|basis| z(basis, 0) * z(basis, 1)).collect(),
    ));
    let denominator = exp_h.trace();
    let numerator = (operator * exp_h).trace();
    numerator / denominator
}

#[test]
fn wolff_matches_exact_two_by_two_boltzmann_weights() {
    let model = PimcTfimModel::new(CsrGraph::chain(2, false).expect("graph"), 1.0, 1.0, 2.0, 2)
        .expect("model");
    let (exact_m2, exact_nn, exact_exchange) = exact_two_by_two(&model);
    let results = run(&params(2), 2026);
    let m2 = results.get("PimcM2Z").expect("PimcM2Z").mean;
    let nn = results
        .get("PimcNearestNeighborZ")
        .expect("PimcNearestNeighborZ")
        .mean;
    let exchange = results
        .get("PimcExchangeEnergy")
        .expect("PimcExchangeEnergy")
        .mean;
    assert!((m2 - exact_m2).abs() < 0.02, "m2 {m2} vs exact {exact_m2}");
    assert!((nn - exact_nn).abs() < 0.02, "nn {nn} vs exact {exact_nn}");
    assert!(
        (exchange - exact_exchange).abs() < 0.02,
        "exchange energy {exchange} vs exact {exact_exchange}"
    );
    let magnetization = results
        .get("PimcMagnetizationZ")
        .expect("PimcMagnetizationZ")
        .mean;
    assert!(magnetization.abs() < 0.05, "magnetization {magnetization}");
}

/// One bond of weight `0.3`, i.e. `J_b = 0.3`, sampled by the Wolff cluster
/// update directly and compared with the enumeration of the weighted
/// space-time model.
///
/// This is the regression anchor for the silent drop: the graph weight used to
/// be ignored, `K_s = Delta_tau * J` sampled the graph as if `J_b = 1`, and the
/// nearest-neighbour correlation and the exchange energy came out as the
/// unit-weight values (`nn` moves by about 0.4 between the two bond tables).
#[test]
fn wolff_matches_exact_weighted_boltzmann_weights() {
    let graph = CsrGraph::from_edges(2, [EdgeSpec::typed(0, 1, 0, 0.3)]).expect("graph");
    let model = PimcTfimModel::new(graph, 1.0, 1.0, 2.0, 2).expect("model");
    assert_eq!(model.couplings(), &[0.3][..]);
    let (exact_m2, exact_nn, exact_exchange) = exact_two_by_two(&model);
    let unit = PimcTfimModel::new(CsrGraph::chain(2, false).expect("graph"), 1.0, 1.0, 2.0, 2)
        .expect("model");
    let (_, unit_nn, unit_exchange) = exact_two_by_two(&unit);
    assert!(
        (unit_nn - exact_nn).abs() > 0.05 && (unit_exchange - exact_exchange).abs() > 0.05,
        "the bond table must move the target: weighted nn {exact_nn}, exchange {exact_exchange}; \
         unit nn {unit_nn}, exchange {unit_exchange}"
    );

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(4_242);
    let mut state = PimcState::random(&model, &mut rng);
    let mut updater = WolffUpdater::new(&model);
    for _ in 0..2_000 {
        updater.update(&model, &mut state, &mut rng);
    }
    let samples = 40_000;
    let mut m2 = 0.0;
    let mut nn = 0.0;
    let mut exchange = 0.0;
    for _ in 0..samples {
        let report = updater.update(&model, &mut state, &mut rng);
        let measured = measure_observables(&model, &state, report.cluster_size);
        m2 += measured.magnetization_z_squared;
        nn += measured.nearest_neighbor_z;
        exchange += measured.exchange_energy;
    }
    let count = samples as f64;
    let (m2, nn, exchange) = (m2 / count, nn / count, exchange / count);
    println!("weighted Wolff: m2 {m2:.4}, nn {nn:.4}, exchange {exchange:.4}");
    println!("weighted exact: m2 {exact_m2:.4}, nn {exact_nn:.4}, exchange {exact_exchange:.4}");
    assert!((m2 - exact_m2).abs() < 0.03, "m2 {m2} vs exact {exact_m2}");
    assert!((nn - exact_nn).abs() < 0.03, "nn {nn} vs exact {exact_nn}");
    assert!(
        (exchange - exact_exchange).abs() < 0.03,
        "exchange energy {exchange} vs exact {exact_exchange}"
    );
}

#[test]
fn two_site_correlation_matches_ed_at_fine_trotter() {
    let exact = exact_two_site_correlation(2.0, 1.0, 1.0);
    let results = run(&params(64), 0xED_2026);
    let measured = results
        .get("PimcNearestNeighborZ")
        .expect("PimcNearestNeighborZ")
        .mean;
    assert!(
        (measured - exact).abs() < 0.03,
        "measured {measured} vs exact {exact}"
    );
}

#[test]
fn same_seed_is_bitwise_reproducible() {
    let params = params(8);
    let config = RunConfig {
        thermalization_sweeps: 100,
        measurement_sweeps: 500,
        binsize: 25,
        base_seed: 77,
        ..Default::default()
    };
    let first = Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<PimcTfim>(&params);
    let second = Scheduler::new(RayonBackend::new(1), config).run_one::<PimcTfim>(&params);
    for name in [
        "PimcMagnetizationZ",
        "PimcM2Z",
        "PimcNearestNeighborZ",
        "PimcExchangeEnergy",
        "PimcClusterFraction",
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
    assert!(PimcTfimModel::validate_parameters(1.0, 1.0, -1.0, 32).is_err());
    assert!(PimcTfimModel::validate_parameters(1.0, 1.0, 0.0, 32).is_err());
    assert!(PimcTfimModel::validate_parameters(-0.1, 1.0, 2.0, 32).is_err());
    assert!(PimcTfimModel::validate_parameters(1.0, -0.1, 2.0, 32).is_err());
    assert!(PimcTfimModel::validate_parameters(1.0, 1.0, 2.0, 1).is_err());
    assert!(PimcTfimModel::validate_parameters(1.0, 1.0, 2.0, 32).is_ok());

    let mut params = params(32);
    params.set("slices", 1);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    assert!(PimcTfim::from_params(&params, &mut rng).is_err());
}

/// The bond table is the only way a non-uniform graph enters the model, so it
/// is validated where it is built: wrong length, a negative coupling (the
/// Trotterized kernel cannot sign it away) and a negative edge weight all have
/// to be rejected with a named parameter instead of being folded silently.
#[test]
fn invalid_bond_tables_are_rejected() {
    let graph = CsrGraph::chain(3, false).expect("graph");
    let error = PimcTfimModel::with_couplings(graph.clone(), vec![1.0], 1.0, 2.0, 8)
        .expect_err("wrong number of bonds");
    assert!(format!("{error}").contains("couplings"), "{error}");
    let error = PimcTfimModel::with_couplings(graph.clone(), vec![1.0, -0.1], 1.0, 2.0, 8)
        .expect_err("antiferromagnetic bond");
    assert!(format!("{error}").contains("couplings"), "{error}");

    let graph = CsrGraph::from_edges(
        3,
        [
            EdgeSpec::typed(0, 1, 0, 1.0),
            EdgeSpec::typed(1, 2, 0, -0.5),
        ],
    )
    .expect("graph");
    let error = PimcTfimModel::new(graph, 1.0, 1.0, 2.0, 8).expect_err("negative weight");
    assert!(format!("{error}").contains("topology"), "{error}");

    let graph = CsrGraph::from_edges(
        3,
        [EdgeSpec::typed(0, 1, 0, 1.0), EdgeSpec::typed(1, 2, 0, 0.5)],
    )
    .expect("graph");
    let model = PimcTfimModel::new(graph, 2.0, 1.0, 2.0, 8).expect("model");
    assert_eq!(model.couplings(), &[2.0, 1.0][..]);
    assert_eq!(model.coupling_for(0), 2.0);
    assert_eq!(model.coupling_for(1), 1.0);
    assert!(model.coupling().is_nan());
    assert!(model.space_coupling().is_nan());
    assert!(model.space_probability_for(0) > model.space_probability_for(1));
}
