//! A6: explicit specs, parameter round-trip, and provenance.
//!
//! The spec path must reproduce the parameter preset bit for bit (same seed,
//! same draws), reach the non-schema laws through `Run::from_parts`, and
//! stamp a versioned provenance object that survives the Results JSON round
//! trip.

use carlo_rs::{
    Context, FromParams, Params, RayonBackend, Results, RngPhase, RngStreamKey, Run, RunConfig,
    RunId, Scheduler, TaskId,
};
use cmc_rs::percolation::{multiplex_from_edges, MultiplexCascadeMC, MultiplexCascadeSpec};
use cmc_rs::{
    BoundarySets, EstimatorSpec, GraphView, LatticeKind, MultilayerCascadeMC,
    MultilayerCascadeSpec, PercolationSpec, Probability, ProcessSpec, StaticLaw, StaticObservable,
    StaticPercolationMC, TopologySpec, UndirectedGraphView,
};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde_json::{json, Value};

fn params(entries: &[(&str, &str)]) -> Params {
    let mut params = Params::new();
    for (key, value) in entries {
        params.set(key, *value);
    }
    params
}

fn replay_spec(spec: &PercolationSpec, sweeps: u64, seed: u64) -> Results {
    let adapter = spec.build().expect("valid spec");
    let mut run = Run::from_parts(
        Context::new_with_binsize(
            RngStreamKey::new(seed)
                .with_phase(RngPhase::Initialization)
                .seeded(),
            0,
            1,
        ),
        adapter,
        TaskId::new(0),
        RunId::new(0),
        RunConfig {
            thermalization_sweeps: 0,
            measurement_sweeps: sweeps,
            binsize: 1,
            base_seed: seed,
            ..Default::default()
        },
    );
    run.run(sweeps);
    run.finalize(seed)
}

fn assert_same_results(expected: &Results, actual: &Results) {
    let names = |results: &Results| {
        results
            .estimates()
            .keys()
            .filter(|name| !name.starts_with("_ll_"))
            .cloned()
            .collect::<std::collections::BTreeSet<_>>()
    };
    assert_eq!(names(expected), names(actual), "estimate name sets differ");
    for (name, left) in expected.estimates() {
        let right = actual.get(name).unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(left.mean, right.mean, "mean of {name}");
        assert_eq!(left.stderr, right.stderr, "stderr of {name}");
        assert_eq!(left.n_bins, right.n_bins, "bins of {name}");
    }
    assert_eq!(
        expected.array_estimates().len(),
        actual.array_estimates().len()
    );
    for (name, left) in expected.array_estimates() {
        let right = actual
            .get_array(name)
            .unwrap_or_else(|| panic!("missing array {name}"));
        assert_eq!(left.shape, right.shape, "shape of {name}");
        for (index, (left, right)) in left.elements.iter().zip(&right.elements).enumerate() {
            assert_eq!(left.mean, right.mean, "{name}[{index}] mean");
            assert_eq!(left.stderr, right.stderr, "{name}[{index}] stderr");
        }
    }
}

#[test]
fn spec_replays_the_parameter_preset_bitwise() {
    let cases = [
        params(&[
            ("lattice_type", "square"),
            ("Lx", "4"),
            ("Ly", "4"),
            ("p", "0.5"),
        ]),
        params(&[
            ("lattice_type", "square"),
            ("Lx", "3"),
            ("Ly", "3"),
            ("pbc", "true"),
            ("p", "0.5"),
            ("observables", "wrapping,winding-rank"),
        ]),
    ];
    for case in cases {
        let seed = 0x4136_0001;
        let sweeps = 24;
        let expected = Scheduler::new(
            RayonBackend::new(1),
            RunConfig {
                thermalization_sweeps: 0,
                measurement_sweeps: sweeps,
                binsize: 1,
                base_seed: seed,
                ..Default::default()
            },
        )
        .run_one::<StaticPercolationMC>(&case);
        let spec = PercolationSpec::from_params(&case).expect("spec");
        let actual = replay_spec(&spec, sweeps, seed);
        assert_same_results(&expected, &actual);
    }
}

#[test]
fn stamped_provenance_survives_the_results_json_round_trip() {
    let case = params(&[
        ("lattice_type", "square"),
        ("Lx", "3"),
        ("Ly", "3"),
        ("pbc", "true"),
        ("p", "0.5"),
        ("observables", "wrapping,winding-rank"),
    ]);
    let spec = PercolationSpec::from_params(&case).expect("spec");
    let mut results = replay_spec(&spec, 8, 0x4136_0002);
    spec.stamp(&mut results);
    let provenance = spec.provenance().to_json();
    assert_eq!(
        results.metadata().attribute("percolation"),
        Some(&provenance)
    );

    let serialized: Value =
        serde_json::from_str(&results.to_json().expect("json")).expect("valid json");
    assert_eq!(
        serialized["metadata"]["attributes"]["percolation"],
        provenance
    );
    assert_eq!(
        serialized["metadata"]["attributes"]["percolation"],
        json!({
            "schema": "cmc.percolation.provenance",
            "version": 1,
            "topology": "square/3x3/pbc",
            "law": "site/p=0.5",
            "process": "independent-occupation/v1",
            "observables": ["Wrapping", "WindingRank"],
            "boundary_queries": 1,
            "estimator": "sample-moments/v1",
        })
    );
}

#[test]
fn non_schema_law_runs_through_from_parts_and_reports_its_spec() {
    let topology = TopologySpec::new(LatticeKind::Square { lx: 2, ly: 2 }, false);
    let law = StaticLaw::site_heterogeneous(
        [0.1, 0.9, 0.4, 0.65].map(|value| Probability::new(value).expect("p")),
    );
    let spec = PercolationSpec {
        topology,
        law,
        process: ProcessSpec::IndependentOccupation,
        observables: vec![StaticObservable::LargestSize],
        boundaries: Some(BoundarySets::new(vec![0], vec![1])),
        estimator: EstimatorSpec::SampleMoments,
    };
    assert_eq!(spec.provenance().law(), "site-heterogeneous/vertices=4");
    assert!(matches!(
        spec.to_params(),
        Err(cmc_rs::SpecError::LawNotParamsExpressible)
    ));

    let mut results = replay_spec(&spec, 8, 0x4136_0003);
    assert!(results.get("LargestSize").is_some());
    spec.stamp(&mut results);
    assert_eq!(
        results
            .metadata()
            .attribute("percolation")
            .expect("stamped")["law"],
        "site-heterogeneous/vertices=4"
    );
}

#[test]
fn spec_build_exposes_the_same_topology_as_the_preset() {
    let case = params(&[
        ("lattice_type", "square"),
        ("Lx", "5"),
        ("Ly", "3"),
        ("mode", "bond"),
        ("p", "0.4"),
    ]);
    let spec = PercolationSpec::from_params(&case).expect("spec");
    let built = spec.build().expect("adapter");
    let preset = StaticPercolationMC::from_params(&case, &mut Xoshiro256PlusPlus::seed_from_u64(1))
        .expect("preset");
    assert_eq!(built.lattice().vertex_count(), 15);
    assert_eq!(
        built.lattice().vertex_count(),
        preset.lattice().vertex_count()
    );
    assert_eq!(built.lattice().edge_count(), preset.lattice().edge_count());
    assert_eq!(built.law(), preset.law());
}

fn cascade_config() -> Value {
    json!({
        "schema": "cmc.percolation.multiplex-cascade", "version": 1,
        "layer_a": {"vertices": 5, "edges": [[0,1],[1,2],[2,3],[3,4]]},
        "layer_b": {"vertices": 5, "edges": [[0,2],[2,1],[1,4],[4,4],[0,2]]},
        "initial_activity": [true,true,true,false,true], "survival": 0.713,
        "observables": ["MultiplexCascadeIterations", "MultiplexMutualFraction", "MultiplexInitialVertices"]
    })
}

#[test]
fn multiplex_spec_replays_each_sweep_from_stamped_results() {
    use carlo_rs::MonteCarlo;
    let config = cascade_config();
    let spec = MultiplexCascadeSpec::from_json(&config).unwrap();
    let explicit = spec.to_params();
    assert_eq!(MultiplexCascadeSpec::from_params(&explicit).unwrap(), spec);
    MultiplexCascadeMC::validate_params(&explicit).unwrap();
    let seed = 41;
    let replay = |spec: &MultiplexCascadeSpec| {
        let mut run = Run::from_parts(
            Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(seed), 0, 1),
            spec.build().unwrap(),
            TaskId::new(0),
            RunId::new(0),
            RunConfig {
                thermalization_sweeps: 0,
                measurement_sweeps: 32,
                binsize: 1,
                base_seed: seed,
                ..Default::default()
            },
        );
        run.run(32);
        run.finalize(seed)
    };
    let mut results = replay(&spec);
    spec.stamp(&mut results);
    let saved: Value = serde_json::from_str(&results.to_json().unwrap()).unwrap();
    let provenance = &saved["metadata"]["attributes"]["percolation"];
    assert_eq!(provenance, &config);
    let restored = MultiplexCascadeSpec::from_json(provenance).unwrap();
    assert_eq!(restored, spec);
    let replayed = replay(&restored);
    for observable in config["observables"].as_array().unwrap() {
        let name = observable.as_str().unwrap();
        let left = results.get(name).unwrap();
        let right = replayed.get(name).unwrap();
        assert_eq!(left.mean, right.mean, "mean of {name}");
        assert_eq!(left.stderr, right.stderr, "stderr of {name}");
        assert_eq!(left.n_bins, right.n_bins, "bins of {name}");
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut draws = rng.clone();
    let mut adapter = MultiplexCascadeMC::from_params(&restored.to_params(), &mut rng).unwrap();
    let network = multiplex_from_edges(
        5,
        [(0, 1), (1, 2), (2, 3), (3, 4)],
        [(0, 2), (2, 1), (1, 4), (4, 4), (0, 2)],
    )
    .unwrap();
    for _ in 0..32 {
        let mask =
            [true, true, true, false, true].map(|active| draws.random::<f64>() < 0.713 && active);
        let expected = network.mutual_component_from(&mask).unwrap();
        let mut ctx = Context::new_with_binsize(rng, 0, 1);
        adapter.sweep(&mut ctx);
        assert_eq!(adapter.mutual_vertices(), expected.active_vertices());
        for _ in 0..2 {
            adapter.measure(&mut ctx);
        }
        let row = ctx.finalize_measurements();
        assert_eq!(
            row["MultiplexInitialVertices"].mean,
            mask.iter().filter(|&&x| x).count() as f64
        );
        assert_eq!(row["MultiplexMutualFraction"].mean, expected.fraction());
        assert_eq!(
            row["MultiplexCascadeIterations"].mean,
            expected.iterations() as f64
        );
        assert!(!row.contains_key("MultiplexMutualVertices"));
        rng = ctx.rng;
    }
    assert_eq!(rng.random::<u64>(), draws.random::<u64>());
}

#[test]
fn multiplex_spec_rejects_unknown_versions_and_inconsistent_inputs() {
    for (path, bad) in [
        ("/version", json!(2)),
        ("/schema", json!("other")),
        ("/layer_b/vertices", json!(6)),
        ("/layer_a/edges/0/0", json!(5)),
        ("/initial_activity", json!([true])),
        ("/survival", json!(1.1)),
        ("/observables", json!([])),
        ("/observables/0", json!("unknown")),
        ("/observables/0", json!("MultiplexInitialVertices")),
    ] {
        let mut config = cascade_config();
        *config.pointer_mut(path).unwrap() = bad;
        assert_invalid_multiplex(config);
    }
    for (path, key, value) in [
        ("", "layer_c", cascade_config()["layer_a"].clone()),
        ("", "cascade_order", json!([1, 0])),
        ("", "extra", Value::Null),
        ("/layer_a", "weights", json!([])),
        ("/layer_b", "version", json!(1)),
    ] {
        let mut config = cascade_config();
        config.pointer_mut(path).unwrap()[key] = value;
        assert_invalid_multiplex(config);
    }
}

fn assert_invalid_multiplex(config: Value) {
    assert!(
        MultiplexCascadeSpec::from_json(&config).is_err(),
        "{config}"
    );
    let input = params(&[("multiplex_cascade", &config.to_string())]);
    assert!(
        MultiplexCascadeSpec::from_params(&input).is_err(),
        "{config}"
    );
    assert!(
        MultiplexCascadeMC::validate_params(&input).is_err(),
        "{config}"
    );
    assert!(
        MultiplexCascadeMC::from_params(&input, &mut Xoshiro256PlusPlus::seed_from_u64(1)).is_err(),
        "{config}"
    );
}

fn multilayer_config() -> Value {
    json!({
        "schema": "cmc.percolation.multilayer-cascade", "version": 1,
        "layers": [
            {"vertices": 5, "edges": [[1,2],[2,3]]},
            {"vertices": 5, "edges": [[0,1],[2,1],[2,3],[2,1],[4,4]]},
            {"vertices": 5, "edges": [[0,1],[2,3],[1,4],[4,2]]}
        ],
        "cascade_order": [2,0,1], "tie_break": "smallest_vertex",
        "contraction": "sequential_largest_component_until_stable",
        "initial_activity": [true,true,true,true,false], "survival": 0.75,
        "observables": ["MultilayerCascadeIterations", "MultilayerMutualFraction", "MultilayerInitialVertices"]
    })
}

#[test]
fn cascade_params_reject_duplicate_keys_before_value_conversion() {
    for (key, config) in [
        ("multiplex_cascade", cascade_config()),
        ("multilayer_cascade", multilayer_config()),
    ] {
        let text = config.to_string();
        for malformed in [
            text.replacen('{', r#"{"version":2,"#, 1),
            text.replacen(r#""vertices":"#, r#""vert\u0069ces":0,"vertices":"#, 1),
        ] {
            let input = params(&[(key, &malformed)]);
            if key == "multiplex_cascade" {
                assert!(MultiplexCascadeSpec::from_params(&input).is_err());
            } else {
                assert!(MultilayerCascadeSpec::from_params(&input).is_err());
            }
        }
    }
}

#[test]
fn multilayer_scheduler_replays_three_layers_from_results() {
    let config = multilayer_config();
    let spec = MultilayerCascadeSpec::from_json(&config).unwrap();
    let input = spec.to_params();
    assert_eq!(MultilayerCascadeSpec::from_params(&input).unwrap(), spec);
    MultilayerCascadeMC::validate_params(&input).unwrap();
    let schedule = |input: &Params| {
        Scheduler::new(
            RayonBackend::new(1),
            RunConfig {
                thermalization_sweeps: 0,
                measurement_sweeps: 64,
                binsize: 1,
                base_seed: 41,
                ..Default::default()
            },
        )
        .run_one::<MultilayerCascadeMC>(input)
    };
    let mut results = schedule(&input);
    for name in config["observables"].as_array().unwrap() {
        assert!(results.get(name.as_str().unwrap()).unwrap().n_bins > 0);
    }
    assert!(results.get("MultilayerMutualVertices").is_none());
    spec.stamp(&mut results);
    let saved: Value = serde_json::from_str(&results.to_json().unwrap()).unwrap();
    let provenance = &saved["metadata"]["attributes"]["percolation"];
    assert_eq!(provenance, &config);
    let restored = MultilayerCascadeSpec::from_json(provenance).unwrap();
    assert_eq!(restored, spec);
    assert_same_results(&results, &schedule(&restored.to_params()));

    use carlo_rs::MonteCarlo;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(41);
    let mut reference = rng.clone();
    let mut adapter = MultilayerCascadeMC::from_params(&restored.to_params(), &mut rng).unwrap();
    let mut ctx = Context::new_with_binsize(rng, 0, 1);
    let network = spec.build().unwrap();
    for _ in 0..64 {
        let mask = [true, true, true, true, false]
            .map(|active| reference.random::<f64>() < 0.75 && active);
        let expected = network.network().mutual_component_from(&mask).unwrap();
        adapter.sweep(&mut ctx);
        let actual = adapter.last_component().unwrap();
        assert_eq!(actual.active(), expected.active());
        assert_eq!(actual.iterations(), expected.iterations());
        assert_eq!(
            actual.initial_vertices(),
            mask.iter().filter(|&&x| x).count()
        );
    }
    assert_eq!(ctx.rng.random::<u64>(), reference.random::<u64>());
}

#[test]
fn multilayer_order_and_smallest_vertex_ties_determine_survivors() {
    use carlo_rs::MonteCarlo;
    let mut config = multilayer_config();
    config["survival"] = json!(1.0);
    config["observables"] = json!(["MultilayerMutualVertices"]);
    // Disabled vertex 4 would bridge the two equal pairs in layer 2.
    for (order, mask) in [
        (json!([2, 0, 1]), [true, false, false, false, false]),
        (json!([0, 1, 2]), [false, false, true, true, false]),
    ] {
        config["cascade_order"] = order;
        let mut adapter = MultilayerCascadeSpec::from_json(&config)
            .unwrap()
            .build()
            .unwrap();
        let mut ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(1), 0, 1);
        adapter.sweep(&mut ctx);
        let component = adapter.last_component().unwrap();
        assert_eq!(component.active(), &mask);
        assert_eq!(component.initial_vertices(), 4);
        assert_eq!(component.iterations(), 2 * 3); // Two rounds of three layer visits.
        adapter.measure(&mut ctx);
        adapter.measure(&mut ctx);
        assert_eq!(
            ctx.finalize_measurements()["MultilayerMutualVertices"].mean,
            mask.iter().filter(|&&x| x).count() as f64
        );
    }
    config["layers"].as_array_mut().unwrap().pop();
    config["cascade_order"] = json!([1, 0]);
    let spec = MultilayerCascadeSpec::from_json(&config).unwrap();
    assert_eq!(spec.build().unwrap().network().layers().len(), 2);
}

#[test]
fn multilayer_rejects_unknown_fields_rules_and_inconsistent_inputs() {
    let reject = |config: Value| {
        let input = params(&[("multilayer_cascade", &config.to_string())]);
        assert!(
            MultilayerCascadeSpec::from_json(&config).is_err(),
            "{config}"
        );
        assert!(
            MultilayerCascadeSpec::from_params(&input).is_err(),
            "{config}"
        );
        assert!(
            MultilayerCascadeMC::validate_params(&input).is_err(),
            "{config}"
        );
        assert!(
            MultilayerCascadeMC::from_params(&input, &mut Xoshiro256PlusPlus::seed_from_u64(1))
                .is_err(),
            "{config}"
        );
    };
    for (path, bad) in [
        ("/version", json!(2)),
        ("/schema", json!("cmc.percolation.multiplex-cascade")),
        ("/cascade_order", json!([0, 1])),
        ("/cascade_order", json!([0, 1, 1])),
        ("/cascade_order", json!([0, 1, 3])),
        ("/tie_break", json!("random")),
        ("/contraction", json!("simultaneous")),
        ("/layers/2/vertices", json!(6)),
        ("/layers/2/edges/0", json!([0, 5])),
        ("/initial_activity", json!([true])),
        ("/survival", json!(-0.1)),
        ("/observables", json!([])),
        ("/observables/0", json!("MultiplexMutualFraction")),
        ("/observables/0", json!("MultilayerInitialVertices")),
    ] {
        let mut config = multilayer_config();
        *config.pointer_mut(path).unwrap() = bad;
        reject(config);
    }
    let mut single = multilayer_config();
    single["layers"].as_array_mut().unwrap().truncate(1);
    single["cascade_order"] = json!([0]);
    reject(single);
    let mut extra = multilayer_config();
    extra["layer_c"] = Value::Null;
    reject(extra);
    let mut nested = multilayer_config();
    nested["layers"][2]["directed"] = json!(false);
    reject(nested);
}
