//! Continuous-time worldline TFIM validation against exact diagonalization.
//!
//! Two references are used, and neither one reads the sampler's coupling
//! table:
//!
//! * a dense exact-diagonalization solve of
//!   `H = -sum_b J_b s^z s^z - h sum_i s^x` on the same weighted graph
//!   ([`exact_weighted`]), fed a bond table written out by hand from the bond
//!   *endpoints* ([`weighted_table`]);
//! * the closed-form two-site spectrum, `+-sqrt(J^2 + 4 h^2)` and `+-J`
//!   ([`two_site_spectrum`]), checked against the diagonalization.
//!
//! `uniform_weights_are_bit_identical` pins the unit-weight trajectory to bit
//! patterns recorded before the per-bond table existed, so the rework is
//! provably behaviour-preserving on the inputs the old code already handled.

use carlo_rs::{Params, RayonBackend, Results, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::graph::{CsrGraph, EdgeSpec};
use qmc_rs::lattice::{CtTfim, CtTfimSampler};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// `sigma_z` eigenvalue of one basis state.
fn spin(basis: usize, site: usize) -> f64 {
    if (basis >> site) & 1 == 1 {
        1.0
    } else {
        -1.0
    }
}

/// Exact `(<H>, <sigma_z sigma_z> per bond)` for a per-bond table.
///
/// `couplings[b]` belongs to `graph.edges()[b]`.
fn exact_weighted(graph: &CsrGraph, couplings: &[f64], field: f64, beta: f64) -> (f64, Vec<f64>) {
    assert_eq!(couplings.len(), graph.edge_count());
    let sites = graph.site_count();
    let dimension = 1 << sites;
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        let mut diagonal = 0.0;
        for (edge, &coupling) in graph.edges().iter().zip(couplings) {
            diagonal -= coupling * spin(basis, edge.source) * spin(basis, edge.target);
        }
        hamiltonian[(basis, basis)] += diagonal;
        for site in 0..sites {
            hamiltonian[(basis, basis ^ (1 << site))] -= field;
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let mut partition = 0.0;
    let mut energy = 0.0;
    let mut correlations = vec![0.0; graph.edge_count()];
    for level in 0..dimension {
        let weight = (-beta * eigen.eigenvalues[level]).exp();
        partition += weight;
        energy += weight * eigen.eigenvalues[level];
        for basis in 0..dimension {
            let probability = eigen.eigenvectors[(basis, level)].powi(2);
            for (bond, edge) in graph.edges().iter().enumerate() {
                correlations[bond] +=
                    weight * probability * spin(basis, edge.source) * spin(basis, edge.target);
            }
        }
    }
    (
        energy / partition,
        correlations.iter().map(|value| value / partition).collect(),
    )
}

/// Exact `(<H>, <sigma_z sigma_z>_NN)` for a uniform coupling.
fn exact(graph: &CsrGraph, coupling: f64, field: f64, beta: f64) -> (f64, f64) {
    let couplings = vec![coupling; graph.edge_count()];
    let (energy, correlations) = exact_weighted(graph, &couplings, field, beta);
    (
        energy,
        correlations.iter().sum::<f64>() / graph.edge_count() as f64,
    )
}

/// Analytic spectrum of the two-site chain, `-J s^z s^z - h (s^x + s^x)`:
/// `+-sqrt(J^2 + 4 h^2)` and `+-J`.
fn two_site_spectrum(coupling: f64, field: f64) -> [f64; 4] {
    let split = (coupling * coupling + 4.0 * field * field).sqrt();
    [split, -split, coupling, -coupling]
}

/// Four-site chain whose bonds are `(0,1), (1,2), (2,3)` with weights
/// `1.0, 0.25, 2.0`.
fn weighted_chain() -> CsrGraph {
    CsrGraph::from_edges(
        4,
        [
            EdgeSpec::typed(0, 1, 0, 1.0),
            EdgeSpec::typed(1, 2, 0, 0.25),
            EdgeSpec::typed(2, 3, 0, 2.0),
        ],
    )
    .expect("weighted chain")
}

/// The bond table of [`weighted_chain`], keyed by endpoints so it does not
/// depend on the graph's (or the sampler's) edge order.
fn weighted_table(graph: &CsrGraph) -> Vec<f64> {
    graph
        .edges()
        .iter()
        .map(|edge| match (edge.source, edge.target) {
            (0, 1) => 1.0,
            (1, 2) => 0.25,
            (2, 3) => 2.0,
            pair => panic!("unexpected bond {pair:?}"),
        })
        .collect()
}

/// Mean of consecutive bins and the standard error of that mean.
#[derive(Clone, Copy)]
struct Estimate {
    mean: f64,
    error: f64,
}

/// Reduce a correlated time series to a mean and an error bar by binning.
fn estimate(values: &[f64]) -> Estimate {
    let bins = 32.min(values.len()).max(1);
    let width = (values.len() / bins).max(1);
    let means: Vec<f64> = values
        .chunks(width)
        .map(|chunk| chunk.iter().sum::<f64>() / chunk.len() as f64)
        .collect();
    let mean = means.iter().sum::<f64>() / means.len() as f64;
    let variance = means
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (means.len() as f64 - 1.0).max(1.0);
    Estimate {
        mean,
        error: (variance / means.len() as f64).sqrt(),
    }
}

/// One weighted run: energy, `J_b`-weighted bond average, per-bond
/// correlations.
struct Run {
    energy: Estimate,
    nearest_neighbor: Estimate,
    bonds: Vec<Estimate>,
}

/// Sample a per-bond table and reduce it to binned estimates.
fn sample_couplings(
    graph: CsrGraph,
    couplings: Vec<f64>,
    field: f64,
    beta: f64,
    seed: u64,
    burn_in: usize,
    samples: usize,
) -> Run {
    let bonds = graph.edge_count();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler =
        CtTfimSampler::with_couplings(graph, couplings, field, beta, &mut rng).expect("sampler");
    for _ in 0..burn_in {
        sampler.sweep(&mut rng);
    }
    let mut energy = Vec::with_capacity(samples);
    let mut nearest_neighbor = Vec::with_capacity(samples);
    let mut per_bond: Vec<Vec<f64>> = vec![Vec::with_capacity(samples); bonds];
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        energy.push(sampler.energy());
        nearest_neighbor.push(sampler.nearest_neighbor_z());
        for (bond, values) in per_bond.iter_mut().enumerate() {
            values.push(sampler.bond_correlation(bond));
        }
    }
    Run {
        energy: estimate(&energy),
        nearest_neighbor: estimate(&nearest_neighbor),
        bonds: per_bond.iter().map(|values| estimate(values)).collect(),
    }
}

fn sample(
    graph: CsrGraph,
    coupling: f64,
    field: f64,
    beta: f64,
    seed: u64,
    burn_in: usize,
    samples: usize,
) -> (f64, f64, f64, f64) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = CtTfimSampler::new(graph, coupling, field, beta, &mut rng).expect("sampler");
    for _ in 0..burn_in {
        sampler.sweep(&mut rng);
    }
    let mut energy = 0.0;
    let mut correlation = 0.0;
    let mut order = 0.0;
    let mut acceptance = 0.0;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        energy += sampler.energy();
        correlation += sampler.nearest_neighbor_z();
        order += sampler.order() as f64;
        acceptance += sampler.acceptance();
    }
    (
        energy / samples as f64,
        correlation / samples as f64,
        order / samples as f64,
        acceptance / samples as f64,
    )
}

/// Assert agreement within `sigmas` combined standard errors plus a fixed
/// tolerance for the reference's own rounding.
fn assert_agrees(what: &str, measured: Estimate, reference: f64, sigmas: f64) {
    let tolerance = sigmas * measured.error + 1e-3;
    let difference = (measured.mean - reference).abs();
    assert!(
        difference < tolerance,
        "{what}: sampled {} +/- {} vs reference {reference} (|diff| {difference}, tolerance {tolerance})",
        measured.mean,
        measured.error
    );
}

#[test]
fn two_site_chain_matches_ed() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let (expected_energy, expected_correlation) = exact(&graph, 1.0, 0.5, 2.0);
    let (energy, correlation, order, acceptance) = sample(graph, 1.0, 0.5, 2.0, 17, 2_000, 20_000);
    assert!(
        (energy - expected_energy).abs() < 0.06,
        "energy {energy} vs ED {expected_energy} (order {order}, acceptance {acceptance})"
    );
    assert!(
        (correlation - expected_correlation).abs() < 0.06,
        "NN {correlation} vs ED {expected_correlation}"
    );
    assert!(acceptance > 0.0);
}

#[test]
fn four_site_chain_matches_ed() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let (expected_energy, expected_correlation) = exact(&graph, 1.0, 0.8, 2.0);
    let (energy, correlation, order, acceptance) = sample(graph, 1.0, 0.8, 2.0, 23, 5_000, 30_000);
    assert!(
        (energy - expected_energy).abs() < 0.08,
        "energy {energy} vs ED {expected_energy} (order {order}, acceptance {acceptance})"
    );
    assert!(
        (correlation - expected_correlation).abs() < 0.08,
        "NN {correlation} vs ED {expected_correlation}"
    );
    assert!(acceptance > 0.0);
}

#[test]
fn two_site_weighted_bond_matches_analytic_and_ed() {
    // One bond of strength 2.5. The pre-fix sampler used J = 1 here, so this
    // is the smallest case in which the dropped weight changes the model.
    let graph = CsrGraph::from_edges(2, [EdgeSpec::typed(0, 1, 0, 2.5)]).expect("bond");
    let (field, beta, coupling) = (0.5, 2.0, 2.5);

    // The analytic spectrum must agree with the diagonalization before it is
    // used as a reference.
    let (ed_energy, ed_bonds) = exact_weighted(&graph, &[coupling], field, beta);
    let mut analytic = two_site_spectrum(coupling, field);
    analytic.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let eigenvalues = {
        let sites = 2;
        let dimension = 1 << sites;
        let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
        for basis in 0..dimension {
            hamiltonian[(basis, basis)] -= coupling * spin(basis, 0) * spin(basis, 1);
            for site in 0..sites {
                hamiltonian[(basis, basis ^ (1 << site))] -= field;
            }
        }
        let mut values = SymmetricEigen::new(hamiltonian)
            .eigenvalues
            .as_slice()
            .to_vec();
        values.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        values
    };
    for (analytic, numeric) in analytic.iter().zip(&eigenvalues) {
        assert!(
            (analytic - numeric).abs() < 1e-12,
            "analytic eigenvalue {analytic} vs diagonalization {numeric}"
        );
    }
    let partition: f64 = analytic.iter().map(|value| (-beta * value).exp()).sum();
    let analytic_energy: f64 = analytic
        .iter()
        .map(|value| (-beta * value).exp() * value)
        .sum::<f64>()
        / partition;
    assert!((analytic_energy - ed_energy).abs() < 1e-12);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(5);
    let sampler = CtTfimSampler::new(graph.clone(), 1.0, field, beta, &mut rng).expect("sampler");
    assert_eq!(sampler.coupling_for(0), 2.5);
    let run = sample_couplings(graph, vec![coupling], field, beta, 47, 2_000, 40_000);
    println!(
        "two-site J_b=2.5: E {} +/- {} (analytic {analytic_energy}), C {} +/- {} (ED {})",
        run.energy.mean, run.energy.error, run.bonds[0].mean, run.bonds[0].error, ed_bonds[0]
    );
    assert_agrees("energy", run.energy, analytic_energy, 5.0);
    assert_agrees("bond correlator", run.bonds[0], ed_bonds[0], 5.0);

    // The pre-fix model (J_b = 1 on the same bond) is a different Hamiltonian;
    // its energy is far outside the sampled error bar.
    let old_partition: f64 = two_site_spectrum(1.0, field)
        .iter()
        .map(|value| (-beta * value).exp())
        .sum();
    let old_energy: f64 = two_site_spectrum(1.0, field)
        .iter()
        .map(|value| (-beta * value).exp() * value)
        .sum::<f64>()
        / old_partition;
    assert!(
        (old_energy - run.energy.mean).abs() > 20.0 * run.energy.error,
        "old model energy {old_energy} is not distinguishable from {} +/- {}",
        run.energy.mean,
        run.energy.error
    );
}

#[test]
fn weighted_chain_matches_ed() {
    let graph = weighted_chain();
    let table = weighted_table(&graph);
    assert_eq!(table, vec![1.0, 0.25, 2.0]);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
    let sampler = CtTfimSampler::new(graph.clone(), 1.0, 0.8, 2.0, &mut rng).expect("sampler");
    // `new` derives J_b = J * w_b from the graph, and a table with three
    // different entries has no uniform coupling to report.
    assert!(sampler.coupling().is_nan());
    assert_eq!(sampler.couplings(), table.as_slice());
    assert_eq!(sampler.coupling_for(1), 0.25);
    assert_eq!(sampler.total_coupling(), 3.25);

    for (beta, seed) in [(2.0, 41u64), (4.0, 43)] {
        let (expected_energy, expected_bonds) = exact_weighted(&graph, &table, 0.8, beta);
        let run = sample_couplings(
            graph.clone(),
            table.clone(),
            0.8,
            beta,
            seed,
            5_000,
            120_000,
        );
        println!(
            "beta {beta}: E {} +/- {} (ED {expected_energy}), bonds {:?} (ED {expected_bonds:?})",
            run.energy.mean,
            run.energy.error,
            run.bonds
                .iter()
                .map(|bond| (bond.mean, bond.error))
                .collect::<Vec<_>>()
        );
        assert_agrees("energy", run.energy, expected_energy, 5.0);
        for (bond, (measured, expected)) in run.bonds.iter().zip(&expected_bonds).enumerate() {
            assert_agrees(
                &format!("bond {bond} correlation"),
                *measured,
                *expected,
                5.0,
            );
        }

        // `nearest_neighbor_z` must be the J_b-weighted bond average, not the
        // plain average; check it against the weights, not the sampler's table.
        let weights = [1.0, 0.25, 2.0];
        let weighted: f64 = expected_bonds
            .iter()
            .zip(weights)
            .map(|(correlation, weight)| correlation * weight)
            .sum::<f64>()
            / weights.iter().sum::<f64>();
        assert_agrees(
            "J_b-weighted bond average",
            run.nearest_neighbor,
            weighted,
            5.0,
        );

        // Non-vacuity: with the weights dropped, i.e. J_b = J = 1 on all three
        // bonds, the model and both observables move far outside the error
        // bars. The test cannot be satisfied by the pre-fix behaviour.
        let (uniform_energy, uniform_bonds) = exact_weighted(&graph, &[1.0; 3], 0.8, beta);
        assert!(
            (uniform_energy - run.energy.mean).abs() > 20.0 * run.energy.error,
            "beta {beta}: uniform reference {uniform_energy} is not distinguishable from {} +/- {}",
            run.energy.mean,
            run.energy.error
        );
        for (bond, uniform) in uniform_bonds.iter().enumerate() {
            assert!(
                (uniform - run.bonds[bond].mean).abs()
                    > 8.0 * (run.bonds[bond].error + 1e-3),
                "beta {beta} bond {bond}: uniform reference {uniform} is not distinguishable from {} +/- {}",
                run.bonds[bond].mean,
                run.bonds[bond].error
            );
        }
    }
}

#[test]
fn zero_weight_drops_the_bond() {
    let graph = CsrGraph::from_edges(
        4,
        [
            EdgeSpec::typed(0, 1, 0, 1.0),
            EdgeSpec::typed(1, 2, 0, 0.0),
            EdgeSpec::typed(2, 3, 0, 2.0),
        ],
    )
    .expect("graph");
    let table = vec![1.0, 0.0, 2.0];
    let (expected_energy, expected_bonds) = exact_weighted(&graph, &table, 0.8, 2.0);
    let run = sample_couplings(graph, table, 0.8, 2.0, 53, 3_000, 60_000);
    println!(
        "zero weight: E {} +/- {} (ED {expected_energy}), bonds {:?}",
        run.energy.mean,
        run.energy.error,
        run.bonds
            .iter()
            .map(|bond| (bond.mean, bond.error))
            .collect::<Vec<_>>()
    );
    assert_agrees("energy", run.energy, expected_energy, 5.0);
    assert_agrees("bond 0 correlation", run.bonds[0], expected_bonds[0], 5.0);
    assert_agrees("bond 2 correlation", run.bonds[2], expected_bonds[2], 5.0);
    // A zero coupling still has a well-defined correlation (it is a different
    // operator) and must not produce NaN anywhere.
    assert!(run.bonds[1].mean.is_finite());
    assert!(run.nearest_neighbor.mean.is_finite());
}

#[test]
fn uniform_weights_are_bit_identical() {
    // Recorded on the unit-weight sampler before the per-bond table existed
    // (2000 sweeps after construction). The rework must not move these bits.
    for (sites, field, seed, expected) in [
        (
            2usize,
            0.5,
            7u64,
            (
                0xbfe8_494c_ce74_3d42u64,
                0xbfce_dacc_c62f_0af8u64,
                2usize,
                0x3fc2_81b4_e81b_4e82u64,
                0x0000_0000_0000_0000u64,
            ),
        ),
        (
            4,
            0.8,
            11,
            (
                0xc011_489e_8039_74ee,
                0x3fe8_c1a6_ab43_e27b,
                4,
                0x3fd0_5cd7_b900_aec3,
                0x3fe0_0000_0000_0000,
            ),
        ),
    ] {
        let graph = CsrGraph::chain(sites, false).expect("chain");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut sampler = CtTfimSampler::new(graph, 1.0, field, 2.0, &mut rng).expect("sampler");
        // A unit-weight graph still reports one uniform coupling.
        assert_eq!(sampler.coupling().to_bits(), 1.0f64.to_bits());
        for _ in 0..2_000 {
            sampler.sweep(&mut rng);
        }
        let (energy, nearest, order, acceptance, magnetization) = expected;
        let label = format!("{sites} sites, seed {seed}");
        assert_eq!(sampler.energy().to_bits(), energy, "energy ({label})");
        assert_eq!(
            sampler.nearest_neighbor_z().to_bits(),
            nearest,
            "NN ({label})"
        );
        assert_eq!(sampler.order(), order, "order ({label})");
        assert_eq!(
            sampler.acceptance().to_bits(),
            acceptance,
            "acceptance ({label})"
        );
        assert_eq!(
            sampler.abs_magnetization_z().to_bits(),
            magnetization,
            "magnetization ({label})"
        );
    }
}

#[test]
fn uniform_table_matches_new_bitwise() {
    let graph = CsrGraph::chain(4, false).expect("chain");
    let mut results = Vec::new();
    for use_table in [false, true] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(13);
        let mut sampler = if use_table {
            CtTfimSampler::with_couplings(graph.clone(), vec![1.0; 3], 0.8, 2.0, &mut rng)
                .expect("sampler")
        } else {
            CtTfimSampler::new(graph.clone(), 1.0, 0.8, 2.0, &mut rng).expect("sampler")
        };
        for _ in 0..2_000 {
            sampler.sweep(&mut rng);
        }
        results.push((
            sampler.energy().to_bits(),
            sampler.nearest_neighbor_z().to_bits(),
            sampler.order(),
            sampler.acceptance().to_bits(),
        ));
    }
    assert_eq!(
        results[0], results[1],
        "an explicit unit table changed the trajectory"
    );
}

#[test]
fn rejects_invalid_bond_tables() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);

    // A negative edge weight would make J_b = J * w_b negative.
    let negative_weight = CsrGraph::from_edges(2, [EdgeSpec::typed(0, 1, 0, -2.0)]).expect("graph");
    let error = CtTfimSampler::new(negative_weight, 1.0, 0.5, 2.0, &mut rng)
        .expect_err("negative weight must be rejected");
    let message = error.to_string();
    assert!(message.contains("bond 0"), "{message}");
    assert!(message.contains("-2"), "{message}");

    let graph = CsrGraph::chain(4, false).expect("chain");

    // A sign-changing (antiferromagnetic) table is rejected, never folded to
    // |J| and never silently resampled.
    let error =
        CtTfimSampler::with_couplings(graph.clone(), vec![-1.0, -1.0, 1.0], 0.8, 2.0, &mut rng)
            .expect_err("sign-changing table must be rejected");
    let message = error.to_string();
    assert!(message.contains("couplings"), "{message}");
    assert!(message.contains("bond 0"), "{message}");
    assert!(message.contains("-1"), "{message}");

    // Non-finite entries are rejected as well.
    for bad in [f64::NAN, f64::INFINITY] {
        let error =
            CtTfimSampler::with_couplings(graph.clone(), vec![1.0, bad, 1.0], 0.8, 2.0, &mut rng)
                .expect_err("non-finite coupling must be rejected");
        assert!(error.to_string().contains("bond 1"), "{error}");
    }

    // Exactly one entry per bond.
    let error = CtTfimSampler::with_couplings(graph, vec![1.0, 1.0], 0.8, 2.0, &mut rng)
        .expect_err("short table must be rejected");
    assert!(error.to_string().contains("expected 3, got 2"), "{error}");
}

#[test]
fn adapter_is_bitwise_reproducible() {
    let mut params = Params::new();
    params.set("beta", 2.0);
    params.set("J", 1.0);
    params.set("h", 0.5);
    params.set("topology", "chain");
    params.set("L", 4);
    params.set("pbc", false);
    let config = RunConfig {
        thermalization_sweeps: 200,
        measurement_sweeps: 1_000,
        binsize: 20,
        base_seed: 31,
        ..Default::default()
    };
    let first: Results =
        Scheduler::new(RayonBackend::new(1), config.clone()).run_one::<CtTfim>(&params);
    let second: Results = Scheduler::new(RayonBackend::new(1), config).run_one::<CtTfim>(&params);
    assert_eq!(
        first.get("CtTfimEnergy").expect("energy").mean.to_bits(),
        second.get("CtTfimEnergy").expect("energy").mean.to_bits()
    );
}

#[test]
fn rejects_invalid_parameters() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    assert!(CtTfimSampler::new(graph.clone(), -1.0, 0.5, 2.0, &mut rng).is_err());
    assert!(CtTfimSampler::new(graph.clone(), 0.0, 0.0, 2.0, &mut rng).is_err());
    assert!(CtTfimSampler::new(graph, 1.0, 0.5, 0.0, &mut rng).is_err());
}
