use carlo_rs::compute::{
    dense::DenseShape,
    fleet::DeviceSpec,
    selection::{calibrate_batch_dense, cpu_layout, SelectionTable, Workload},
    ComputeContext,
};

#[test]
fn fallback_reason_is_independent_of_candidate_order() {
    let ctx = ComputeContext::cpu(2, 1 << 20).unwrap();
    let shape = DenseShape {
        rows: 1,
        inner: 2,
        cols: 1,
    };
    let left: Vec<_> = (0..13).map(|i| vec![f64::from(i), -2.]).collect();
    let right = vec![vec![3., 1.]; left.len()];
    let workload = Workload::batch_dense(shape, left.len());
    let layouts = [2, 3].map(|capacity| {
        vec![DeviceSpec::Cpu {
            capacity,
            memory_limit_bytes: 4096,
        }]
    });
    let measurements = calibrate_batch_dense(&ctx, shape, &left, &right, &layouts, 12).unwrap();
    let mut table = SelectionTable::default();
    assert_eq!(table.record(&ctx, &workload, &measurements).unwrap(), 2);
    let mut profile = serde_json::to_value(table).unwrap();
    for entry in profile["entries"].as_array_mut().unwrap() {
        let fast = entry["measurement"]["devices"] == serde_json::to_value(&layouts[1]).unwrap();
        if fast {
            entry["environment"]["cpu_model"] = "different-cpu".into();
            entry["measurement"]["measured_environment"] = entry["environment"].clone();
        }
        let record = &mut entry["measurement"];
        let set_times = |pair: &mut serde_json::Value| {
            pair["cpu"]["elapsed_ns"] = 2000.into();
            pair["candidate"]["elapsed_ns"] = if fast { 1000 } else { 4000 }.into();
        };
        set_times(&mut record["cold"]);
        record["pairs"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .for_each(set_times);
    }
    let table: SelectionTable = serde_json::from_value(profile).unwrap();
    let check = |options: &[Vec<DeviceSpec>], reason: &str| {
        let selected = table.select(&ctx, &workload, options);
        assert_eq!(selected.devices, cpu_layout(&ctx, left.len()));
        assert_eq!(selected.median_ns, None);
        assert_eq!(selected.reason, reason);
    };
    check(&[], "no_matching_measurement");
    check(&layouts[..1], "no_validated_speedup");
    check(&layouts[1..], "environment_mismatch_or_unavailable");
    check(&layouts, "no_validated_speedup");
    let [a, b] = layouts;
    check(&[b, a], "no_validated_speedup");
}
