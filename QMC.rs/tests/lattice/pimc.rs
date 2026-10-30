//! Validation for the Trotterized TFIM path-integral solver.
//!
//! Two independent references:
//! - exact enumeration of the `2 x 2` space-time Ising model (validates the
//!   Wolff sampler against its own Boltzmann distribution);
//! - exact diagonalization of the two-site TFIM (validates the Trotter
//!   mapping and the `M -> infinity` limit).

use carlo_rs::{FromParams, Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::{PimcTfim, PimcTfimModel};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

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

/// Exact expectation values of the `2 x 2` space-time Ising model.
fn exact_two_by_two(model: &PimcTfimModel) -> (f64, f64) {
    let slices = model.slices();
    let sites = model.site_count();
    let space = model.space_coupling();
    let time = model.time_coupling();
    let total = (slices * sites) as f64;
    let mut partition = 0.0;
    let mut m2 = 0.0;
    let mut nn = 0.0;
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
            for edge in model.graph().edges() {
                spatial += spin(slice, edge.source) * spin(slice, edge.target);
            }
        }
        let mut temporal = 0.0;
        for slice in 0..slices {
            for site in 0..sites {
                temporal += spin(slice, site) * spin((slice + 1) % slices, site);
            }
        }
        let weight = (space * spatial + time * temporal).exp();
        let mut magnetization = 0.0;
        for slice in 0..slices {
            for site in 0..sites {
                magnetization += spin(slice, site);
            }
        }
        magnetization /= total;
        let mut correlation = 0.0;
        let mut bonds = 0;
        for slice in 0..slices {
            for edge in model.graph().edges() {
                correlation += spin(slice, edge.source) * spin(slice, edge.target);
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
    }
    (m2 / partition, nn / partition)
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
    let (exact_m2, exact_nn) = exact_two_by_two(&model);
    let results = run(&params(2), 2026);
    let m2 = results.get("PimcM2Z").expect("PimcM2Z").mean;
    let nn = results
        .get("PimcNearestNeighborZ")
        .expect("PimcNearestNeighborZ")
        .mean;
    assert!((m2 - exact_m2).abs() < 0.02, "m2 {m2} vs exact {exact_m2}");
    assert!((nn - exact_nn).abs() < 0.02, "nn {nn} vs exact {exact_nn}");
    let magnetization = results
        .get("PimcMagnetizationZ")
        .expect("PimcMagnetizationZ")
        .mean;
    assert!(magnetization.abs() < 0.05, "magnetization {magnetization}");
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
