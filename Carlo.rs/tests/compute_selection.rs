//! Use real batch timings. A slow candidate is not a failed calibration.
use carlo_rs::compute::{
    dense::DenseShape,
    fleet::DeviceSpec,
    selection::{calibrate_batch_dense, cpu_layout, SelectionTable, Workload},
    ComputeContext,
};

const SHAPE: DenseShape = DenseShape {
    rows: 1,
    inner: 2,
    cols: 1,
};
fn cpu(capacity: usize) -> DeviceSpec {
    DeviceSpec::Cpu {
        capacity,
        memory_limit_bytes: 32768,
    }
}
fn data() -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    (
        (0..17).map(|x| vec![x as f64, -2.]).collect(),
        vec![vec![3., 1.]; 17],
    )
}

#[test]
fn real_pairs_gate_exact_layout_environment_and_workload() {
    let ctx = ComputeContext::cpu(2, 1 << 20).unwrap();
    let (a, b) = data();
    let layouts = [vec![cpu(2), cpu(3)]];
    let workload = Workload::batch_dense(SHAPE, a.len());
    let m = calibrate_batch_dense(&ctx, SHAPE, &a, &b, &layouts, 12).unwrap();
    let r = &m[0];
    assert!(r.validated && r.cold.cpu_first && r.cold.error.is_none());
    assert_eq!((r.samples, r.pairs.len()), (17, 12));
    for (i, pair) in r.pairs.iter().enumerate() {
        assert_eq!(pair.cpu_first, i % 2 == 0);
        assert_eq!(pair.error, None);
        for run in [&pair.cpu, &pair.candidate] {
            assert_eq!((run.committed, run.retries), (17, 0));
            assert!(
                run.elapsed_ns > 0
                    && run.peak_reserved_bytes > 0
                    && run.peak_reserved_bytes <= ctx.memory_limit_bytes()
            );
            assert_eq!(run.lane_samples.iter().sum::<u64>(), 17);
            assert!(run.lane_samples.iter().all(|&x| x > 0));
        }
    }
    let mut timings: Vec<_> = r.pairs.iter().map(|p| p.candidate.elapsed_ns).collect();
    timings.sort_unstable();
    assert_eq!(
        r.candidate.as_ref().unwrap().median_ns,
        (timings[5] + timings[6]) as f64 / 2.
    );
    let mut table = SelectionTable::default();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("profiling data.json");
    assert!(SelectionTable::load(&file).unwrap().is_none());
    for _ in 0..2 {
        assert_eq!(table.record(&ctx, &workload, &m).unwrap(), 1);
        table.save(&file).unwrap();
        table = SelectionTable::load(&file).unwrap().unwrap();
    }
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    assert_eq!(
        serde_json::to_value(&table).unwrap()["entries"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let got = table
        .auto_batch_dense(&ctx, SHAPE, &a, &b, &layouts)
        .unwrap();
    assert_eq!(
        got.values,
        (0..17)
            .map(|i| vec![f64::from(3 * i - 2)])
            .collect::<Vec<_>>()
    );
    use carlo_rs::compute::selection::TimingBasis::{ColdStart, SteadyState};
    let steady = r.speedup_ci95.unwrap()[0] > 1.;
    let fast = steady && r.cold.candidate.elapsed_ns < r.cold.cpu.elapsed_ns;
    assert_eq!(
        r.score_for(SteadyState),
        steady.then_some(r.candidate.as_ref().unwrap().median_ns)
    );
    assert_eq!(got.selection.timing_basis, ColdStart);
    assert_eq!(
        got.selection.median_ns,
        fast.then_some(r.cold.candidate.elapsed_ns as f64)
    );
    assert_eq!(
        got.selection.devices,
        if fast {
            layouts[0].clone()
        } else {
            cpu_layout(&ctx, 17)
        }
    );
    for changed in [
        ComputeContext::cpu(1, 1 << 20).unwrap(),
        ComputeContext::cpu(2, 1 << 19).unwrap(),
    ] {
        let miss = table.select(&changed, &workload, &layouts);
        assert_eq!(miss.devices, cpu_layout(&changed, 17));
        assert_eq!(miss.median_ns, None);
        assert_eq!(miss.reason, "environment_mismatch_or_unavailable");
    }
    for alt in [vec![], vec![vec![cpu(3), cpu(2)]]] {
        assert_eq!(
            table.select(&ctx, &workload, &alt).reason,
            "no_matching_measurement"
        );
    }
    let mut different = workload.clone();
    different.dimensions.swap(0, 1);
    assert_eq!(
        table.select(&ctx, &different, &layouts).reason,
        "no_matching_measurement"
    );
    assert_eq!(ctx.reserved_bytes(), 0);
}

#[test]
fn session_reuploads_inputs_and_releases_displaced_workers() {
    use carlo_rs::compute::selection::{BatchDenseSession, TimingBasis};
    let host = ComputeContext::cpu(2, 1 << 20).unwrap();
    let (mut a, b) = data();
    let layouts = [vec![cpu(2), cpu(3)]];
    let work = Workload::batch_dense(SHAPE, a.len());
    let measured = calibrate_batch_dense(&host, SHAPE, &a, &b, &layouts, 12).unwrap();
    let mut table = SelectionTable::default();
    assert_eq!(table.record(&host, &work, &measured).unwrap(), 1);
    assert_eq!(host.reserved_bytes(), 0);
    let mut session = BatchDenseSession::new(&host);
    session.prepare(SHAPE, &a, &b, &layouts[0]).unwrap();
    assert!(host.reserved_bytes() > 0);
    a[0][0] = 17.;
    let run = session
        .auto_batch_dense(&table, SHAPE, &a, &b, &layouts)
        .unwrap();
    assert_eq!(run.values[0], [49.]);
    assert_eq!(run.selection.median_ns, measured[0].eligible_score());
    if run.selection.median_ns.is_some() {
        assert_eq!(run.selection.timing_basis, TimingBasis::SteadyState);
    }
    session.prepare(SHAPE, &a, &b, &layouts[0]).unwrap();
    let fallback = session
        .auto_batch_dense(&table, SHAPE, &a, &b, &[])
        .unwrap();
    assert_eq!(fallback.selection.devices, cpu_layout(&host, a.len()));
    assert_eq!(fallback.values, run.values);
    assert_eq!(host.reserved_bytes(), 0);
    session.prepare(SHAPE, &a, &b, &layouts[0]).unwrap();
    drop(session);
    assert_eq!(host.reserved_bytes(), 0);
}

#[test]
fn measurements_cannot_be_relabelled_with_a_different_sample_count() {
    let (a, b) = data();
    let ctx = ComputeContext::serial();
    let layouts = [vec![cpu(2)]];
    let m = calibrate_batch_dense(&ctx, SHAPE, &a, &b, &layouts, 12).unwrap();
    let mut table = SelectionTable::default();
    assert!(table
        .record(&ctx, &Workload::batch_dense(SHAPE, 18), &m)
        .is_err());
    table
        .record(&ctx, &Workload::batch_dense(SHAPE, 17), &m)
        .unwrap();
    let mut json = serde_json::to_value(&table).unwrap();
    json["entries"][0]["workload"]["samples"] = 18.into();
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), serde_json::to_vec(&json).unwrap()).unwrap();
    assert!(SelectionTable::load(file.path()).is_err());
}

#[test]
fn limits_failed_layout_and_malformed_input_do_not_leak_or_poison_next_trial() {
    let (mut a, b) = data();
    let ctx = ComputeContext::cpu(2, 1 << 20).unwrap();
    let layouts = [
        vec![DeviceSpec::Cpu {
            capacity: 2,
            memory_limit_bytes: 1,
        }],
        vec![cpu(4)],
    ];
    for count in [0, 11, 129] {
        assert!(calibrate_batch_dense(&ctx, SHAPE, &a, &b, &layouts, count).is_err());
    }
    let r = calibrate_batch_dense(&ctx, SHAPE, &a, &b, &layouts, 12).unwrap();
    assert!(r[0].cold.error.is_some() && !r[0].validated && r[0].pairs.is_empty());
    assert!(r[0].eligible_score().is_none() && r[1].validated);
    let mut incomplete = r[1].clone();
    incomplete.pairs.pop();
    assert!(incomplete.eligible_score().is_none());
    let tiny = ComputeContext::cpu(1, 16).unwrap();
    assert!(calibrate_batch_dense(&tiny, SHAPE, &a, &b, &layouts, 12).is_err());
    assert!(calibrate_batch_dense(&ctx, SHAPE, &a[1..], &b, &layouts, 12).is_err());
    a[16][1] = f64::NAN;
    assert!(calibrate_batch_dense(&ctx, SHAPE, &a, &b, &layouts, 12).is_err());
    assert_eq!((ctx.reserved_bytes(), tiny.reserved_bytes()), (0, 0));
}
