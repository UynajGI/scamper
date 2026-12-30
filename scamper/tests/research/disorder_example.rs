use scamper::cmc_rs::observables::disorder::{
    analyze, Bond, BondType, CsrLattice, DisorderError, EdwardsAnderson, TemperingConfig,
    ThermalRepeat,
};

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-12, "{actual} vs {expected}");
}

fn repeat(realization: u64, id: u64, mean: f64) -> ThermalRepeat {
    ThermalRepeat {
        realization,
        repeat: id,
        replicas: [2 * id, 2 * id + 1],
        measurements: 16,
        mean,
    }
}

pub fn run() -> crate::Fallible<()> {
    // Triangle with J = 1. Even bond parity gives E = -3 or 1, odd gives -1 or 3.
    // Each row is a paired energy mean. The middle values use both levels equally.
    let rows = [
        repeat(0, 0, -3.0),
        repeat(1, 1, -1.0),
        repeat(0, 2, -1.0),
        repeat(1, 3, 1.0),
        repeat(1, 4, 3.0),
    ];
    let report = analyze(&rows)?;
    assert_eq!(report.realizations.len(), 2);
    assert_eq!(report.repeats, 5);
    assert_eq!(report.replicas, 10);
    assert_eq!(report.measurements, 80);
    let a = &report.realizations[0];
    let b = &report.realizations[1];
    assert_eq!((a.id, a.repeats, a.replicas, a.measurements), (0, 2, 4, 32));
    assert_eq!((b.id, b.repeats, b.replicas, b.measurements), (1, 3, 6, 48));
    close(a.mean, -2.0);
    close(b.mean, 1.0);
    close(a.repeat_variance.unwrap(), 2.0);
    close(b.repeat_variance.unwrap(), 4.0);
    close(a.thermal_stderr.unwrap(), 1.0);
    close(b.thermal_stderr.unwrap(), (4.0_f64 / 3.0).sqrt());
    close(report.mean, -0.5);
    close(report.between_variance.unwrap(), 4.5);
    close(report.total_stderr.unwrap(), 1.5);
    // Thermal variance of grand mean = (1 + 4/3)/4. Residual = 9/4 - 7/12.
    close(report.thermal_stderr.unwrap().powi(2), 7.0 / 12.0);
    close(report.disorder_stderr.unwrap().powi(2), 5.0 / 3.0);
    assert!(!report.variance_clipped);

    let single = analyze(&rows[..1])?;
    assert!(single.total_stderr.is_none());
    assert!(single.realizations[0].repeat_variance.is_none());
    let one = analyze(&[rows[0], rows[2]])?;
    close(one.thermal_stderr.unwrap(), 1.0);
    assert!(one.between_variance.is_none() && one.disorder_stderr.is_none());
    let constant = analyze(&rows.map(|row| ThermalRepeat { mean: 0.0, ..row }))?;
    assert_eq!(constant.total_stderr, Some(0.0));
    assert_eq!(constant.thermal_stderr, Some(0.0));
    assert!(!constant.variance_clipped);
    let sparse = analyze(&rows[..3])?;
    assert!(sparse.total_stderr.is_some());
    assert!(sparse.thermal_stderr.is_none() && sparse.disorder_stderr.is_none());
    let mut tied = rows;
    tied[1].mean = -4.0;
    tied[3].mean = -2.0;
    tied[4].mean = 0.0;
    let clipped = analyze(&tied)?;
    assert!(clipped.variance_clipped);
    assert_eq!(clipped.disorder_stderr, Some(0.0));
    assert_eq!(clipped.between_variance, Some(0.0));

    assert_eq!(analyze(&[]).unwrap_err(), DisorderError::Empty);
    let huge = rows.map(|row| ThermalRepeat {
        measurements: usize::MAX,
        ..row
    });
    assert_eq!(analyze(&huge).unwrap_err(), DisorderError::CountOverflow);
    let extremes = [repeat(0, 0, f64::MAX), repeat(0, 1, -f64::MAX)];
    assert_eq!(
        analyze(&extremes).unwrap_err(),
        DisorderError::VarianceOverflow
    );
    let mut bad = rows;
    bad[2].measurements -= 1;
    assert_eq!(analyze(&bad).unwrap_err(), DisorderError::UnequalLengths);
    bad[2] = rows[2];
    bad[2].repeat = 0;
    assert_eq!(analyze(&bad).unwrap_err(), DisorderError::DuplicateRepeat);
    for pair in [[4, 4], [1, 5], [4, 2], [1, 0]] {
        bad[2] = rows[2];
        bad[2].replicas = pair;
        assert_eq!(analyze(&bad).unwrap_err(), DisorderError::SharedReplica);
    }
    bad[2] = rows[2];
    bad[2].measurements = 0;
    assert_eq!(analyze(&bad).unwrap_err(), DisorderError::EmptyRepeat);
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        bad[2] = repeat(0, 2, value);
        assert_eq!(analyze(&bad).unwrap_err(), DisorderError::NonFinite);
    }

    // Fixed-budget solver smoke check at beta = 0.5. No mixing claim.
    let mut sampled = rows;
    for row in &mut sampled {
        let sign = if row.realization == 0 { 1.0 } else { -1.0 };
        let edges = vec![
            Bond::new(0, 1, BondType::Generic, 1.0),
            Bond::new(1, 2, BondType::Generic, 1.0),
            Bond::new(2, 0, BondType::Generic, sign),
        ];
        let model = EdwardsAnderson::new(CsrLattice::try_from_edges(3, edges)?, 1.0)?;
        let result = model.run(&TemperingConfig {
            betas: vec![0.0, 0.5],
            warmup: 8,
            block_size: 4,
            blocks: 4,
            seed: 122930 + row.repeat,
        })?;
        row.mean = result.temperatures[1].energy.mean;
    }
    let measured = analyze(&sampled)?;
    let first = (sampled[0].mean + sampled[2].mean) / 2.0;
    let second = (sampled[1].mean + sampled[3].mean + sampled[4].mean) / 3.0;
    close(measured.mean, (first + second) / 2.0);
    close(measured.total_stderr.unwrap(), (first - second).abs() / 2.0);
    println!(
        "disorder realizations={} repeats={} replicas={} measurements={} energy={} se={}",
        measured.realizations.len(),
        measured.repeats,
        measured.replicas,
        measured.measurements,
        measured.mean,
        measured.total_stderr.unwrap()
    );
    Ok(())
}
