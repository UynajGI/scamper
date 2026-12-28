//! Piecewise-constant contact dynamics on a common dense vertex domain.

use carlo_rs::{
    Context, FromParams, MonteCarlo, Params, RayonBackend, RngPhase, RngStreamKey, RunConfig,
    Scheduler,
};
use cmc_rs::percolation::temporal::schedule::{
    scheduled_contact_run, ContactScheduleSpec, ContactSegment, ScheduledContactMC,
};
use cmc_rs::{contact_process_run, Bond, BondType, ContactProcessModel, ContactState, CsrLattice};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde_json::json;

fn graph(n: usize, edges: &[(usize, usize)]) -> CsrLattice {
    CsrLattice::from_edges(
        n,
        edges
            .iter()
            .map(|&(a, b)| Bond::new(a, b, BondType::Generic, 1.0))
            .collect::<Vec<_>>(),
    )
}

#[test]
fn single_segment_matches_static_catalog_and_seeded_replay() {
    let g = graph(3, &[(0, 1), (1, 2)]);
    let model = ContactProcessModel::new(g.clone(), 2.0, 0.5).unwrap();
    let segments = [ContactSegment::new(3.0, g, 2.0, 0.5).unwrap()];
    let initial = ContactState::from_mask(&[false, true, false]);
    for seed in 0..32 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut reference = rng.clone();
        let run = scheduled_contact_run(&segments, &initial, &mut rng).unwrap();
        assert_eq!(
            run.summary,
            contact_process_run(&model, &initial, 3.0, &mut reference).unwrap()
        );
        assert_eq!(rng.random::<u64>(), reference.random::<u64>());
    }
}

#[test]
fn boundary_wins_exact_ties_including_at_horizon() {
    let initial = ContactState::from_mask(&[true, false]);
    let rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut probe = rng.clone();
    let _choice = probe.random::<f64>();
    let end = -probe.random::<f64>().max(f64::MIN_POSITIVE).ln();
    let segments = [
        ContactSegment::new(end, graph(2, &[(0, 1)]), 1.0, 0.0).unwrap(),
        ContactSegment::new(end + 1.0, graph(2, &[]), 1.0, 0.0).unwrap(),
    ];
    for len in 1..=2 {
        let run = scheduled_contact_run(&segments[..len], &initial, &mut rng.clone()).unwrap();
        assert_eq!(run.state, initial);
        assert_eq!(run.summary.events, 0);
        assert_eq!(run.summary.time, segments[len - 1].end());
    }
    let mut actual = rng.clone();
    scheduled_contact_run(&segments, &initial, &mut actual).unwrap();
    assert_eq!(actual.random::<u64>(), probe.random::<u64>());
}

#[test]
fn idle_intervals_preserve_vertex_identity_and_resume_without_reseeding() {
    let segments = [
        ContactSegment::new(2.0, graph(3, &[(1, 2)]), 1.0, 0.0).unwrap(),
        ContactSegment::new(3.0, graph(3, &[(0, 1)]), 1000.0, 0.0).unwrap(),
        ContactSegment::new(4.0, graph(3, &[]), 0.0, 0.0).unwrap(),
        ContactSegment::new(5.0, graph(3, &[(1, 2)]), 1000.0, 0.0).unwrap(),
    ];
    let initial = ContactState::from_mask(&[true, false, false]);
    let replay = || {
        scheduled_contact_run(
            &segments,
            &initial,
            &mut Xoshiro256PlusPlus::seed_from_u64(7),
        )
        .unwrap()
    };
    let run = replay();
    assert_eq!(run, replay());
    assert_eq!(initial.active(), &[true, false, false]);
    assert_eq!(run.state.active(), &[true, true, true]);
    assert_eq!(run.summary.events, 2);
    assert_eq!(run.summary.time, 5.0);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
    let mut untouched = rng.clone();
    let empty = scheduled_contact_run(&segments, &ContactState::new(3), &mut rng).unwrap();
    assert!(!empty.summary.survived);
    assert_eq!(empty.summary.time, 5.0);
    assert_eq!(rng.random::<u64>(), untouched.random::<u64>());
}

#[test]
fn rejects_bad_input_before_sampling() {
    for value in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(ContactSegment::new(value, graph(1, &[]), 1.0, 1.0).is_err());
        assert!(ContactSegment::new(1.0, graph(1, &[]), value, 1.0).is_err());
        assert!(ContactSegment::new(1.0, graph(1, &[]), 1.0, value).is_err());
    }
    assert!(ContactSegment::new(0.0, graph(1, &[]), 1.0, 1.0).is_err());
    let segment = |end, n| ContactSegment::new(end, graph(n, &[]), 1.0, 1.0).unwrap();
    let initial = ContactState::from_mask(&[true]);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
    let mut untouched = rng.clone();
    for invalid in [
        vec![],
        vec![segment(1.0, 2)],
        vec![segment(1.0, 1), segment(2.0, 2)],
        vec![segment(1.0, 1), segment(1.0, 1)],
        vec![segment(2.0, 1), segment(1.0, 1)],
    ] {
        assert!(scheduled_contact_run(&invalid, &initial, &mut rng).is_err());
        assert!(ScheduledContactMC::new(invalid, initial.clone()).is_err());
    }
    assert_eq!(rng.random::<u64>(), untouched.random::<u64>());
}

fn schedule_params() -> Params {
    let mut params = Params::new();
    params.set(
        "contact_schedule",
        json!({
            "initial_activity": [true, false],
            "segments": [
                {"end": 0.5, "edges": [[0,1]], "infection_rate": 2.0, "recovery_rate": 0.0},
                {"end": 2.0, "edges": [], "infection_rate": 0.0, "recovery_rate": 0.5}
            ]
        }),
    );
    params
}

fn schedule_document() -> serde_json::Value {
    json!({
        "schema": "cmc.percolation.contact-schedule", "version": 1,
        "initial_activity": [true, false, false, false],
        "segments": [
            {"vertices": 4, "edges": [[2,0],[0,1],[2,0]], "end": 0.375, "infection_rate": 1.7, "recovery_rate": 0.0},
            {"vertices": 4, "edges": [], "end": 1.0, "infection_rate": 0.0, "recovery_rate": 0.0},
            {"vertices": 4, "edges": [[1,3]], "end": 2.25, "infection_rate": 2.0, "recovery_rate": 0.6}
        ],
        "observables": ["ContactEvents", "ContactFinalDensity", "ContactTime"]
    })
}

#[test]
fn schedule_params_reject_duplicate_keys_before_value_conversion() {
    let text = schedule_document().to_string();
    for malformed in [
        text.replacen('{', r#"{"version":2,"#, 1),
        text.replacen(r#""end":"#, r#""end":-1,"end":"#, 1),
    ] {
        let mut input = Params::new();
        input.set("contact_schedule", malformed);
        assert!(ContactScheduleSpec::from_params(&input).is_err());
    }
}

#[test]
fn raw_schedule_rejects_integer_overflow_before_replay() {
    // Keep the literal out of Value until the production decoder sees it.
    let legacy = r#"{"initial_activity":[true],"segments":[{"end":2.25,"edges":[],"infection_rate":2.0,"recovery_rate":0.6}]}"#;
    let versioned = schedule_document().to_string();
    for text in [legacy, versioned.as_str()] {
        let mut params = Params::new();
        params.set("contact_schedule", text.to_owned());
        let expected = ContactScheduleSpec::from_params(&params).unwrap();
        for field in ["2.25", "2.0", "0.6"] {
            let raw = text.replace(field, "18446744073709551617");
            assert_ne!(raw, text);
            params.set("contact_schedule", raw);
            assert!(
                ContactScheduleSpec::from_params(&params).is_err(),
                "{field}"
            );
            assert!(ScheduledContactMC::validate_params(&params).is_err());
        }
        params.set("contact_schedule", text.replace("2.25", "225e-2"));
        let spec = ContactScheduleSpec::from_params(&params).unwrap();
        assert_eq!(spec, expected);
        assert_eq!(
            ContactScheduleSpec::from_params(&spec.to_params()).unwrap(),
            spec
        );
    }
}

#[test]
fn schedule_spec_replays_from_scheduler_results() {
    let document = schedule_document();
    let spec = ContactScheduleSpec::from_json(&document).unwrap();
    let params = spec.to_params();
    assert_eq!(ContactScheduleSpec::from_params(&params).unwrap(), spec);
    ScheduledContactMC::validate_params(&params).unwrap();
    let seed = 218;
    let scheduler = Scheduler::new(
        RayonBackend::new(1),
        RunConfig {
            base_seed: seed,
            thermalization_sweeps: 0,
            measurement_sweeps: 64,
            binsize: 1,
            ..Default::default()
        },
    );
    let mut results = scheduler
        .try_run_one::<ScheduledContactMC>(&params)
        .unwrap();
    spec.stamp(&mut results);
    let saved: serde_json::Value = serde_json::from_str(&results.to_json().unwrap()).unwrap();
    let provenance = &saved["metadata"]["attributes"]["percolation"];
    assert_eq!(provenance, &document);
    let restored = ContactScheduleSpec::from_json(provenance).unwrap();
    assert_eq!(restored, spec);
    let replay = scheduler
        .try_run_one::<ScheduledContactMC>(&restored.to_params())
        .unwrap();
    for name in ["ContactSurvived", "ContactFinalActive"] {
        assert!(results.get(name).is_none() && replay.get(name).is_none());
    }
    let segments = [
        ContactSegment::new(0.375, graph(4, &[(2, 0), (0, 1), (2, 0)]), 1.7, 0.0).unwrap(),
        ContactSegment::new(1.0, graph(4, &[]), 0.0, 0.0).unwrap(),
        ContactSegment::new(2.25, graph(4, &[(1, 3)]), 2.0, 0.6).unwrap(),
    ];
    let initial = ContactState::from_mask(&[true, false, false, false]);
    let mut direct: Xoshiro256PlusPlus = RngStreamKey::new(seed)
        .with_phase(RngPhase::Initialization)
        .seeded();
    let mut ctx = Context::new_with_binsize(direct.clone(), 0, 1);
    let mut adapter = restored.build().unwrap();
    let mut sums = [0.0; 3];
    for _ in 0..64 {
        let expected = scheduled_contact_run(&segments, &initial, &mut direct).unwrap();
        adapter.sweep(&mut ctx);
        assert_eq!(adapter.last_run(), Some(&expected));
        sums[0] += expected.summary.events as f64;
        sums[1] += expected.summary.final_density;
        sums[2] += expected.summary.time;
    }
    assert_eq!(ctx.rng.random::<u64>(), direct.random::<u64>());
    for (name, sum) in ["ContactEvents", "ContactFinalDensity", "ContactTime"]
        .into_iter()
        .zip(sums)
    {
        let a = results.get(name).unwrap();
        let b = replay.get(name).unwrap();
        assert_eq!((a.mean, a.stderr, a.n_bins), (b.mean, b.stderr, b.n_bins));
        assert_eq!(a.n_bins, 64);
        assert!((a.mean - sum / 64.0).abs() < 1e-12, "{name}");
    }
}

#[test]
fn schedule_spec_rejects_invalid_documents_without_legacy_fallback() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(17);
    let mut untouched = rng.clone();
    let mut reject = |config: serde_json::Value| {
        let mut params = Params::new();
        params.set("contact_schedule", &config);
        assert!(ContactScheduleSpec::from_json(&config).is_err(), "{config}");
        assert!(
            ContactScheduleSpec::from_params(&params).is_err(),
            "{config}"
        );
        assert!(
            ScheduledContactMC::validate_params(&params).is_err(),
            "{config}"
        );
        assert!(
            ScheduledContactMC::from_params(&params, &mut rng).is_err(),
            "{config}"
        );
    };
    for (path, bad) in [
        ("/version", json!(2)),
        ("/version", json!(1.0)),
        ("/schema", json!("other")),
        ("/initial_activity", json!([])),
        ("/initial_activity/0", json!(1)),
        ("/segments", json!([])),
        ("/segments/1/vertices", json!(3)),
        ("/segments/0/edges/0", json!([4, 0])),
        ("/segments/0/edges/0", json!([0, 1, 2])),
        ("/segments/0/end", json!(0)),
        // These integers change value if silently rounded during replay.
        ("/segments/2/end", json!(9_007_199_254_740_993_u64)),
        ("/segments/0/infection_rate", json!(u64::MAX)),
        (
            "/segments/2/recovery_rate",
            json!(9_007_199_254_740_995_u64),
        ),
        ("/segments/1/end", json!(0.375)),
        ("/segments/2/end", json!(0.5)),
        ("/segments/0/infection_rate", json!(-1)),
        ("/segments/2/recovery_rate", json!("NaN")),
        ("/observables", json!([])),
        ("/observables/0", json!("ContactTime")),
        ("/observables/0", json!("unknown")),
    ] {
        let mut config = schedule_document();
        *config.pointer_mut(path).unwrap() = bad;
        reject(config);
    }
    for key in ["schema", "version", "observables"] {
        let mut config = schedule_document();
        config.as_object_mut().unwrap().remove(key);
        reject(config);
        let mut legacy = schedule_params()
            .get::<serde_json::Value>("contact_schedule")
            .unwrap();
        legacy[key] = json!(null);
        reject(legacy);
    }
    let mut config = schedule_document();
    config["segments"][0]
        .as_object_mut()
        .unwrap()
        .remove("vertices");
    reject(config);
    assert_eq!(rng.random::<u64>(), untouched.random::<u64>());
}

#[test]
fn carlo_restarts_each_trajectory_and_matches_direct_draws_and_estimates() {
    let segments = [
        ContactSegment::new(0.5, graph(2, &[(0, 1)]), 2.0, 0.0).unwrap(),
        ContactSegment::new(2.0, graph(2, &[]), 0.0, 0.5).unwrap(),
    ];
    let initial = ContactState::from_mask(&[true, false]);
    let params = schedule_params();
    let upgraded = ContactScheduleSpec::from_params(&params).unwrap();
    let document = upgraded.provenance();
    assert_eq!(document["segments"][1]["vertices"], 2);
    assert_eq!(
        document["observables"],
        json!([
            "ContactSurvived",
            "ContactFinalActive",
            "ContactFinalDensity",
            "ContactEvents",
            "ContactTime"
        ])
    );
    assert_eq!(ContactScheduleSpec::from_json(&document).unwrap(), upgraded);
    ScheduledContactMC::validate_params(&params).unwrap();
    let seed = 218;
    let mut direct: Xoshiro256PlusPlus = RngStreamKey::new(seed)
        .with_phase(RngPhase::Initialization)
        .seeded();
    let mut ctx = Context::new_with_binsize(direct.clone(), 0, 1);
    let mut mc = ScheduledContactMC::from_params(&params, &mut ctx.rng).unwrap();
    assert!(mc.last_run().is_none());
    let mut sums = [0.0; 5];
    for _ in 0..64 {
        let expected = scheduled_contact_run(&segments, &initial, &mut direct).unwrap();
        mc.sweep(&mut ctx);
        mc.check_runtime().unwrap();
        mc.measure(&mut ctx);
        assert_eq!(mc.last_run(), Some(&expected));
        assert_eq!(
            ctx.rng.clone().random::<u64>(),
            direct.clone().random::<u64>()
        );
        let run = expected.summary;
        let values = [
            if run.survived { 1.0 } else { 0.0 },
            run.final_active as f64,
            run.final_density,
            run.events as f64,
            run.time,
        ];
        for (sum, value) in sums.iter_mut().zip(values) {
            *sum += value;
        }
    }
    assert!(sums[0] > 0.0 && sums[0] < 64.0);
    let scheduler = Scheduler::new(
        RayonBackend::new(1),
        RunConfig {
            base_seed: seed,
            thermalization_sweeps: 0,
            measurement_sweeps: 64,
            binsize: 1,
            ..Default::default()
        },
    );
    let results = scheduler
        .try_run_one::<ScheduledContactMC>(&params)
        .unwrap();
    for (name, sum) in [
        "ContactSurvived",
        "ContactFinalActive",
        "ContactFinalDensity",
        "ContactEvents",
        "ContactTime",
    ]
    .into_iter()
    .zip(sums)
    {
        let estimate = results.get(name).unwrap();
        assert_eq!(estimate.n_bins, 64);
        assert!((estimate.mean - sum / 64.0).abs() < 1e-12, "{name}");
    }
}

#[test]
fn carlo_rejects_malformed_schedules_without_sampling() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(13);
    let mut untouched = rng.clone();
    assert!(ScheduledContactMC::validate_params(&Params::new()).is_err());
    for (field, value) in [
        ("edges", json!([[0, 2]])),
        ("edges", json!([[0]])),
        ("end", json!(0.5)),
        ("end", json!(9_007_199_254_740_993_u64)),
        ("infection_rate", json!(-1)),
        ("recovery_rate", json!(null)),
    ] {
        let mut params = schedule_params();
        let mut config = params.get::<serde_json::Value>("contact_schedule").unwrap();
        config["segments"][1][field] = value;
        params.set("contact_schedule", config);
        assert!(ScheduledContactMC::validate_params(&params).is_err());
        assert!(ScheduledContactMC::from_params(&params, &mut rng).is_err());
    }
    assert_eq!(rng.random::<u64>(), untouched.random::<u64>());
}

fn overflowing_schedule() -> Params {
    let mut params = Params::new();
    params.set(
        "contact_schedule",
        json!({
            "initial_activity": [true, true],
            "segments": [{"end": 1, "edges": [], "infection_rate": 0, "recovery_rate": 1e308}]
        }),
    );
    ScheduledContactMC::validate_params(&params).unwrap();
    params
}

#[cfg(feature = "mpi")]
#[test]
#[ignore = "requires mpiexec and GNU timeout"]
fn mpi_rejects_overflow_on_every_rank() {
    use carlo_rs::{run_distributed, DistributedConfig, TaskSpec};
    use std::{env, fs, process};
    const JOB: &str = "CMC_OVERFLOW_TEST_DIR";
    if let Some(dir) = env::var_os(JOB) {
        let config = DistributedConfig {
            job_dir: dir.into(),
            ranks_per_run: env::var("CMC_OVERFLOW_WORKERS").unwrap().parse().unwrap(),
            run_config: RunConfig {
                binsize: 1,
                progress_interval: 1,
                ..Default::default()
            },
            tasks: vec![TaskSpec {
                id: 1,
                target_sweeps: 1,
                thermalization: 0,
                params: overflowing_schedule(),
            }],
            ..Default::default()
        };
        let error = run_distributed::<ScheduledContactMC, Xoshiro256PlusPlus>(config).unwrap_err();
        assert!(
            error.to_string().contains("total contact rate overflowed"),
            "{error}"
        );
        eprintln!("rank rejected contact overflow");
        return;
    }
    for workers in [1, 2] {
        let dir = env::temp_dir().join(format!("cmc-rate-{}-{workers}", process::id()));
        fs::create_dir(&dir).unwrap();
        let output = process::Command::new("timeout")
            .args([
                "-k",
                "5s",
                "25s",
                "mpiexec",
                "-n",
                &(workers + 1).to_string(),
            ])
            .arg(env::current_exe().unwrap())
            .args([
                "--exact",
                "temporal_schedule::mpi_rejects_overflow_on_every_rank",
                "--ignored",
                "--nocapture",
            ])
            .env(JOB, &dir)
            .env("CMC_OVERFLOW_WORKERS", workers.to_string())
            .output();
        let published = dir.join("task_0001/run0001/result.json").exists();
        fs::remove_dir_all(dir).unwrap();
        let output = output.unwrap();
        let diagnostic = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{} {diagnostic}", output.status);
        assert_eq!(
            diagnostic.matches("rank rejected contact overflow").count(),
            workers + 1,
            "{diagnostic}"
        );
        assert!(!published);
    }
}

#[test]
fn carlo_reports_rate_overflow_instead_of_publishing_a_sample() {
    let params = overflowing_schedule();
    let scheduler = Scheduler::new(
        RayonBackend::new(1),
        RunConfig {
            thermalization_sweeps: 0,
            measurement_sweeps: 1,
            binsize: 1,
            ..Default::default()
        },
    );
    assert!(scheduler
        .try_run_one::<ScheduledContactMC>(&params)
        .is_err());
}

#[test]
fn exactly_representable_large_integer_survives_params_replay() {
    let mut document = schedule_document();
    document["segments"][2]["end"] = json!(9_007_199_254_740_994_u64);
    let spec = ContactScheduleSpec::from_json(&document).unwrap();
    let restored = ContactScheduleSpec::from_params(&spec.to_params()).unwrap();
    assert_eq!(restored, spec);
    assert_eq!(
        restored.provenance()["segments"][2]["end"].as_f64(),
        Some(9_007_199_254_740_994.0)
    );
}

// Independent three-site reference. Build P = I + Q/nu by counting infected
// neighbours of each susceptible site, without the production event catalog.
// The Poisson mixture also integrates the number of real (off-diagonal) jumps.
fn uniformize(
    mut p: [f64; 8],
    dt: f64,
    edges: &[(usize, usize)],
    beta: f64,
    mu: f64,
) -> ([f64; 8], f64) {
    const NU: f64 = 8.0;
    let mut transition = [[0.0; 8]; 8];
    for (mask, row) in transition.iter_mut().enumerate() {
        row[mask] = 1.0;
        for site in 0..3 {
            let bit = 1 << site;
            let rate = if mask & bit != 0 {
                mu
            } else {
                let infected = edges
                    .iter()
                    .filter(|&&(a, b)| {
                        (site == a && mask & (1 << b) != 0) || (site == b && mask & (1 << a) != 0)
                    })
                    .count();
                beta * infected as f64
            };
            row[mask ^ bit] = rate / NU;
            row[mask] -= rate / NU;
        }
        assert!(row[mask] >= 0.0);
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
    assert_eq!(transition[0][0], 1.0);
    let mean = NU * dt;
    assert!((0.0..=8.0).contains(&mean));
    let mut weight = (-mean).exp();
    let mut result = [0.0; 8];
    let (mut jumps, mut expected) = (0.0, 0.0);
    // For mean <= 8 the omitted first moment beyond 64 is below 1e-30.
    for k in 0..=64 {
        let mut next = [0.0; 8];
        expected += weight * jumps;
        for (i, row) in transition.iter().enumerate() {
            result[i] += weight * p[i];
            jumps += p[i] * (1.0 - row[i]);
            for (dst, probability) in next.iter_mut().zip(row) {
                *dst += p[i] * probability;
            }
        }
        weight *= mean / f64::from(k + 1);
        p = next;
    }
    assert!((result.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    (result, expected)
}

#[test]
fn first_jump_respects_recovery_and_parallel_infection_weights() {
    // From 001 the three destinations have rates 1, 2 and 4. The total
    // rate after any jump is at most 3 + 3*2, so a horizon less than
    // -ln(U_next)/9 after the first jump excludes a second jump.
    let initial = ContactState::from_mask(&[true, false, false]);
    let mut seen = [false; 3];
    for seed in 0xc040_4400..0xc040_4440 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut probe = rng.clone();
        let draw = probe.random::<f64>() * 7.0;
        let wait = -probe.random::<f64>().max(f64::MIN_POSITIVE).ln() / 7.0;
        let mut next = probe.clone();
        let _ = next.random::<f64>();
        let end = wait - next.random::<f64>().max(f64::MIN_POSITIVE).ln() / 18.0;
        let segment =
            ContactSegment::new(end, graph(3, &[(0, 1), (0, 2), (2, 0)]), 2.0, 1.0).unwrap();
        let run = scheduled_contact_run(&[segment], &initial, &mut rng).unwrap();
        let site = if draw < 1.0 {
            0
        } else if draw < 3.0 {
            1
        } else {
            2
        };
        seen[site] = true;
        assert_eq!(run.summary.events, 1);
        assert_eq!(run.state.active(), &[site != 0, site == 1, site == 2]);
        // Extinction skips the pending draw pair entirely.
        let mut expected = if site == 0 { probe } else { next };
        assert_eq!(rng.random::<u64>(), expected.random::<u64>());
    }
    assert_eq!(seen, [true; 3]);
}

#[test]
fn pure_recovery_reference_and_extinction_across_switches() {
    let mut full = [0.0; 8];
    full[7] = 1.0;
    let (law, jumps) = uniformize(full, 0.75, &[(0, 1)], 0.0, 2.0);
    let q = (-1.5_f64).exp();
    for (mask, probability) in law.into_iter().enumerate() {
        let k = mask.count_ones() as i32;
        assert!((probability - q.powi(k) * (1.0 - q).powi(3 - k)).abs() < 1e-12);
    }
    assert!((jumps - 3.0 * (1.0 - q)).abs() < 1e-12);

    // The kernel clamps U to MIN_POSITIVE, hence -ln(U) < 709. All
    // initially active sites must recover before the second snapshot.
    let segments = [
        ContactSegment::new(1.0, graph(3, &[]), 0.0, 4096.0).unwrap(),
        ContactSegment::new(2.0, graph(3, &[(0, 1), (1, 2)]), 4.0, 1.0).unwrap(),
    ];
    for mask in 0_usize..8 {
        let initial = ContactState::from_mask(&[mask & 1 != 0, mask & 2 != 0, mask & 4 != 0]);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xc040_4300 + mask as u64);
        let mut expected = rng.clone();
        for _ in 0..2 * mask.count_ones() {
            let _ = expected.random::<f64>();
        }
        let run = scheduled_contact_run(&segments, &initial, &mut rng).unwrap();
        assert_eq!(run.state, ContactState::new(3));
        assert_eq!(run.summary.events, u64::from(mask.count_ones()));
        assert_eq!(run.summary.time, 2.0);
        assert!(!run.summary.survived);
        assert_eq!(run.summary.final_active, 0);
        assert_eq!(run.summary.final_density, 0.0);
        assert_eq!(rng.random::<u64>(), expected.random::<u64>());
    }
}

#[test]
fn switched_contact_matches_uniformization_at_every_boundary() {
    // Fixed before sampling. For normalized bounded observables the two-sided
    // Hoeffding bound is < 2e-9 per check. Total Poisson mean <= 16 bounds
    // E[events^2] by 272, giving an event tolerance of 6 worst-case SEs.
    const TRIALS: usize = 16_384;
    const EPS: f64 = 0.026;
    const EVENT_EPS: f64 = 0.78;
    type Snapshot<'a> = (f64, &'a [(usize, usize)], f64, f64);
    let snapshots: [Snapshot<'_>; 3] = [
        (0.5, &[(0, 1), (1, 0), (2, 2)], 1.5, 0.75),
        (1.25, &[(2, 1)], 2.25, 0.5),
        (2.0, &[(0, 2), (1, 2)], 0.625, 1.25),
    ];
    let segments: Vec<_> = snapshots
        .iter()
        .map(|&(end, edges, beta, mu)| ContactSegment::new(end, graph(3, edges), beta, mu).unwrap())
        .collect();
    for (mask, seed) in [(1_usize, 0xc040_4100_u64), (7, 0xc040_4200)] {
        let bits = [true, mask & 2 != 0, mask & 4 != 0];
        let initial = ContactState::from_mask(&bits);
        let mut p = [0.0; 8];
        p[mask] = 1.0;
        let (mut start, mut events) = (0.0, 0.0);
        for (i, &(end, edges, beta, mu)) in snapshots.iter().enumerate() {
            let (law, increment) = uniformize(p, end - start, edges, beta, mu);
            p = law;
            events += increment;
            start = end;
            let active = p
                .iter()
                .enumerate()
                .map(|(s, prob)| s.count_ones() as f64 * prob)
                .sum::<f64>();
            let target = p[4..].iter().sum::<f64>();
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed + i as u64);
            let mut sums = [0.0; 4];
            let mut counts = [0_usize; 8];
            for _ in 0..TRIALS {
                let run = scheduled_contact_run(&segments[..=i], &initial, &mut rng).unwrap();
                let s = run.summary;
                let outcome = run
                    .state
                    .active()
                    .iter()
                    .enumerate()
                    .fold(0_usize, |m, (j, &bit)| m | (usize::from(bit) << j));
                counts[outcome] += 1;
                assert_eq!(s.time, end);
                assert_eq!(s.survived, outcome != 0);
                assert_eq!(s.final_active, outcome.count_ones() as usize);
                assert!((s.final_density - s.final_active as f64 / 3.0).abs() < 1e-12);
                // Every accepted event flips exactly one bit.
                let distance = u64::from((mask ^ outcome).count_ones());
                assert!(s.events >= distance && (s.events - distance) % 2 == 0);
                sums[0] += f64::from(u8::from(s.survived));
                sums[1] += s.final_active as f64;
                sums[2] += f64::from(u8::from(run.state.is_active(2)));
                sums[3] += s.events as f64;
            }
            assert_eq!(initial.active(), &bits);
            for (state, count) in counts.into_iter().enumerate() {
                let observed = count as f64 / TRIALS as f64;
                assert!(
                    (observed - p[state]).abs() < EPS,
                    "mask={mask} end={end} state={state} observed={observed} exact={}",
                    p[state]
                );
                if p[state] == 0.0 {
                    assert_eq!(count, 0);
                }
            }
            for (sum, (name, exact, tolerance)) in sums.into_iter().zip([
                ("survival", 1.0 - p[0], EPS),
                ("active", active, 3.0 * EPS),
                ("site 2", target, EPS),
                ("events", events, EVENT_EPS),
            ]) {
                let observed = sum / TRIALS as f64;
                assert!((observed - exact).abs() < tolerance, "mask={mask} end={end} {name}: observed={observed} exact={exact} tolerance={tolerance}");
            }
        }
    }
}

#[test]
fn two_vertex_transmission_then_independent_recovery_matches_exact_probability() {
    let segments = [
        ContactSegment::new(0.5, graph(2, &[(0, 1)]), 2.0, 0.0).unwrap(),
        ContactSegment::new(1.5, graph(2, &[]), 2.0, 0.0).unwrap(),
        ContactSegment::new(2.0, graph(2, &[]), 0.0, 1.0).unwrap(),
    ];
    let initial = ContactState::from_mask(&[true, false]);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(218);
    let trials = 16000;
    let mut target_active = 0;
    for _ in 0..trials {
        let run = scheduled_contact_run(&segments, &initial, &mut rng).unwrap();
        target_active += usize::from(run.state.is_active(1));
    }
    let p = (1.0 - (-1.0_f64).exp()) * (-0.5_f64).exp();
    let observed = target_active as f64 / trials as f64;
    assert!(
        (observed - p).abs() < 6.0 * (p * (1.0 - p) / trials as f64).sqrt(),
        "observed {observed}, expected {p}"
    );
}
