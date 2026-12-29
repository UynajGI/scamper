//! P0 characterization: freeze the observable surface and same-seed
//! reproducibility of every scheduler-ready solver before the API/layout
//! refactor.
//!
//! These tests are a refactor detector, not a physics validation suite.
//! Physics correctness stays with the ED / analytic-limit / z-score tests.

use carlo_rs::{Params, RayonBackend, Results, RunConfig, Scheduler};
use qmc_rs::algorithm::{QmcKernel, UpdateSchedule};
use qmc_rs::graph::CsrGraph;
use qmc_rs::impurity::{ImpurityQmc, LongitudinalSpinBosonClusterQmc, OccupationWorldlineQmc};
use qmc_rs::lattice::{
    ContinuousLatticeEngine, LatticeConfiguration, LatticeQmc, SpinLatticeModel,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Default lattice output, in the emission order of `LatticeQmc::measure`.
///
/// `Results` stores scalars in a `BTreeMap`, so the serialized JSON lists these
/// keys in lexicographic name order, not in the emission order below; it is the
/// design contract that `BuiltinObservable::ALL` must preserve when the
/// measurement plan lands.
const LATTICE_SCALARS: [&str; 22] = [
    "MagnetizationZ",
    "AbsMagnetizationZ",
    "M2Z",
    "M4Z",
    "StaggeredMagnetizationZ",
    "StaggeredM2Z",
    "ChiZRaw",
    "StaggeredChiZRaw",
    "Energy",
    "EnergyPerSite",
    "ExpansionOrder",
    "DiagonalOrder",
    "OffDiagonalOrder",
    "VertexDensity",
    "NearestNeighborSzCorrelation",
    "EdgeVertexFraction",
    "AverageSign",
    "DiagonalAcceptance",
    "MeanLoopSteps",
    "BounceFraction",
    "SpatialExitFraction",
    "AbortedLoops",
];

/// Wormhole output for the identity-basis Jaynes-Cummings model.
const WORMHOLE_SCALARS: [&str; 38] = [
    "MagnetizationSigmaZ",
    "MagnetizationSz",
    "M2SigmaZ",
    "M2Sz",
    "M4SigmaZ",
    "ChiZ",
    "CorrelationSigmaZHalf",
    "CorrelationSzHalf",
    "SampledMagnetizationSigmaZ",
    "SampledMagnetizationSz",
    "SampledM2Sz",
    "ChiSampledZRaw",
    "SampledCorrelationSzHalf",
    "PhysicalMagnetizationSZ",
    "PhysicalM2SZ",
    "ChiPhysicalZRaw",
    "PhysicalCorrelationSZHalf",
    "SampledCorrelationSxHalf",
    "SampledCorrelationSyHalf",
    "ChiSampledXImproved",
    "ChiSampledYImproved",
    "PhysicalCorrelationSXHalf",
    "ChiPhysicalXImproved",
    "PhysicalCorrelationSYHalf",
    "ChiPhysicalYImproved",
    "TransverseEstimatorLoops",
    "MeanTransverseLoopLengthBeta",
    "ExpansionOrder",
    "DiagonalOrder",
    "OffDiagonalOrder",
    "ShiftedInteractionEnergy",
    "ExpansionOrderEnergy",
    "SpinCouplingEnergy",
    "DiagonalAcceptance",
    "MeanLoopSteps",
    "BounceFraction",
    "WormholeFraction",
    "LoopAbortFraction",
];

const WORMHOLE_ARRAYS: [&str; 6] = [
    "SampledCorrelationSx",
    "SampledCorrelationSy",
    "SampledCorrelationNormal",
    "SampledCorrelationAnomalous",
    "PhysicalCorrelationSX",
    "PhysicalCorrelationSY",
];

const CLUSTER_SCALARS: [&str; 22] = [
    "ClusterMagnetizationSigmaZ",
    "ClusterMagnetizationSz",
    "ClusterM2SigmaZ",
    "ClusterM2Sz",
    "ClusterM4SigmaZ",
    "ClusterChiSigmaZRaw",
    "ClusterChiSzRaw",
    "ClusterKinkCount",
    "ClusterTransverseFieldEnergy",
    "ClusterLongitudinalFieldEnergy",
    "ClusterInsertedCuts",
    "ClusterSegments",
    "ClusterSameSpinPairs",
    "ClusterRetardedBonds",
    "ClusterCount",
    "ClusterFinalKinks",
    "ClusterImprovedMagnetizationSigmaZ",
    "ClusterImprovedM2SigmaZ",
    "ClusterImprovedMagnetizationSz",
    "ClusterImprovedM2Sz",
    "ClusterImprovedChiSigmaZRaw",
    "ClusterImprovedChiSzRaw",
];

const CLUSTER_ARRAYS: [&str; 2] = ["ClusterCorrelationSigmaZ", "ClusterCorrelationSz"];

const OCCUPATION_SCALARS: [&str; 7] = [
    "OccupationEnergy",
    "OccupationSigmaZ",
    "OccupationSigmaX",
    "OccupationBosonNumber",
    "OccupationParity",
    "OccupationReducedSpinPurity",
    "OccupationWorldlineChangeFraction",
];

const OCCUPATION_ARRAYS: [&str; 6] = [
    "OccupationModeNumber",
    "OccupationModeNumberSquared",
    "OccupationModeFactorialMoment",
    "OccupationModeG2Zero",
    "OccupationModeNumberCorrelations",
    "OccupationSpinBosonCovarianceZn",
];

fn lattice_params() -> Params {
    let mut params = Params::new();
    params.set("beta", 2.0);
    params.set("model", "xxz");
    params.set("topology", "square");
    params.set("L", 3);
    params.set("pbc", true);
    params.set("two_s", 1);
    params.set("J_xy", -0.5);
    params.set("J_z", 0.2);
    params.set("adaptive_schedule", false);
    params
}

fn wormhole_params() -> Params {
    let mut params = Params::new();
    params.set("beta", 4.0);
    params.set("model", "jc");
    params.set("bath", "single");
    params.set("omega0", 1.0);
    params.set("g", 0.3);
    params.set("h_z", 0.2);
    params.set("adaptive_schedule", false);
    params
}

fn cluster_params() -> Params {
    let mut params = Params::new();
    params.set("beta", 4.0);
    params.set("bath", "single");
    params.set("omega0", 1.0);
    params.set("g", 0.3);
    params.set("tunnelling", 0.5);
    params.set("epsilon", 0.0);
    params
}

fn occupation_params() -> Params {
    let mut params = Params::new();
    params.set("beta", 4.0);
    params.set("kind", "rabi");
    params.set("spin_splitting", 1.0);
    params.set("g", 0.3);
    params.set("omega0", 1.0);
    params.set("cutoff", 10);
    params
}

fn short_run(seed: u64) -> RunConfig {
    RunConfig {
        thermalization_sweeps: 20,
        measurement_sweeps: 40,
        binsize: 4,
        base_seed: seed,
        ..Default::default()
    }
}

fn run<MC>(params: &Params, seed: u64) -> Results
where
    MC: carlo_rs::FromParams,
{
    Scheduler::new(RayonBackend::new(1), short_run(seed)).run_one::<MC>(params)
}

fn sorted(mut names: Vec<&str>) -> Vec<&str> {
    names.sort_unstable();
    names
}

fn assert_scalar_keys(results: &Results, expected: &[&str]) {
    let actual = sorted(results.estimates().keys().map(String::as_str).collect());
    let expected = sorted(expected.to_vec());
    assert_eq!(actual, expected, "scalar observable set changed");
}

/// The serialized column order is the lexicographic key order: `Results` keeps
/// scalars in a `BTreeMap`, so JSON output is name-sorted rather than in the
/// emission order of the observable plan.
fn assert_keys_are_lexicographic(results: &Results) {
    let keys: Vec<&str> = results.estimates().keys().map(String::as_str).collect();
    let mut expected = keys.clone();
    expected.sort_unstable();
    assert_eq!(
        keys, expected,
        "scalar keys are no longer stored in lexicographic order; JSON columns changed"
    );
}

fn assert_array_keys(results: &Results, expected: &[&str]) {
    let actual = sorted(
        results
            .array_estimates()
            .keys()
            .map(String::as_str)
            .collect(),
    );
    let expected = sorted(expected.to_vec());
    assert_eq!(actual, expected, "array observable set changed");
}

fn assert_bitwise_reproducible(a: &Results, b: &Results) {
    assert_eq!(a.estimates().len(), b.estimates().len());
    for (name, left) in a.estimates() {
        let right = b.get(name).unwrap_or_else(|| panic!("missing {name}"));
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
        assert_eq!(left.n_bins, right.n_bins, "{name}: bin count changed");
    }
    for (name, left) in a.array_estimates() {
        let right = b
            .get_array(name)
            .unwrap_or_else(|| panic!("missing array {name}"));
        assert_eq!(left.shape, right.shape, "{name}: shape changed");
        for (index, (l, r)) in left.elements.iter().zip(&right.elements).enumerate() {
            assert_eq!(
                l.mean.to_bits(),
                r.mean.to_bits(),
                "{name}[{index}]: mean is not bitwise reproducible"
            );
            assert_eq!(
                l.stderr.to_bits(),
                r.stderr.to_bits(),
                "{name}[{index}]: stderr is not bitwise reproducible"
            );
        }
    }
}

#[test]
fn lattice_observable_surface_and_reproducibility_are_frozen() {
    let params = lattice_params();
    let first = run::<LatticeQmc>(&params, 2026);
    let second = run::<LatticeQmc>(&params, 2026);
    assert_scalar_keys(&first, &LATTICE_SCALARS);
    assert_keys_are_lexicographic(&first);
    assert!(first.array_estimates().is_empty());
    assert_bitwise_reproducible(&first, &second);
}

#[test]
fn lattice_default_output_hash_is_frozen() {
    let results = run::<LatticeQmc>(&lattice_params(), 2026);
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for name in LATTICE_SCALARS {
        let estimate = results.get(name).expect("default observable missing");
        for byte in name
            .bytes()
            .chain(estimate.mean.to_bits().to_le_bytes())
            .chain(estimate.stderr.to_bits().to_le_bytes())
            .chain((estimate.n_bins as u64).to_le_bytes())
        {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    assert_eq!(
        hash, 5_154_827_227_384_069_223,
        "default lattice output changed; update this pin only for intentional physics changes"
    );
}

#[test]
fn wormhole_observable_surface_and_reproducibility_are_frozen() {
    let params = wormhole_params();
    let first = run::<ImpurityQmc>(&params, 2026);
    let second = run::<ImpurityQmc>(&params, 2026);
    assert_scalar_keys(&first, &WORMHOLE_SCALARS);
    assert_array_keys(&first, &WORMHOLE_ARRAYS);
    assert_bitwise_reproducible(&first, &second);
}

#[test]
fn cluster_observable_surface_and_reproducibility_are_frozen() {
    let params = cluster_params();
    let first = run::<LongitudinalSpinBosonClusterQmc>(&params, 2026);
    let second = run::<LongitudinalSpinBosonClusterQmc>(&params, 2026);
    assert_scalar_keys(&first, &CLUSTER_SCALARS);
    assert_array_keys(&first, &CLUSTER_ARRAYS);
    assert_bitwise_reproducible(&first, &second);
}

#[test]
fn occupation_observable_surface_and_reproducibility_are_frozen() {
    let params = occupation_params();
    let first = run::<OccupationWorldlineQmc>(&params, 2026);
    let second = run::<OccupationWorldlineQmc>(&params, 2026);
    assert_scalar_keys(&first, &OCCUPATION_SCALARS);
    assert_array_keys(&first, &OCCUPATION_ARRAYS);
    assert_bitwise_reproducible(&first, &second);
}

#[test]
fn lattice_update_stat_integers_are_frozen() {
    let graph = CsrGraph::chain(4, true).expect("graph");
    let model = SpinLatticeModel::xxz(graph, 1, -0.5, 0.2).expect("model");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5EED_1234);
    let mut configuration =
        LatticeConfiguration::random(2.0, &model, &mut rng).expect("configuration");
    let mut engine = ContinuousLatticeEngine::new(model, UpdateSchedule::new(4, 2, 32));
    for _ in 0..20 {
        engine.sweep(&mut configuration, &mut rng).expect("sweep");
    }
    let stats = engine.stats();
    assert_eq!(
        (
            stats.diagonal_add_proposals,
            stats.diagonal_add_accepts,
            stats.diagonal_remove_proposals,
            stats.diagonal_remove_accepts,
            stats.loops,
            stats.loop_steps,
            stats.bounces,
            stats.spatial_exits,
            stats.free_worldline_moves,
            stats.aborted_loops,
        ),
        (37, 12, 12, 12, 7, 24, 5, 19, 31, 5),
        "update-stat integers changed; RNG draw order or sweep work changed"
    );
}
