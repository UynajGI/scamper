//! Deterministic Hubbard double-occupancy records, not a solver accuracy test.
use scamper::qmc_rs::analysis::weights::{diagnose, Constraint, Sample, WeightError, C64};

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} vs {expected}");
}

pub fn run() -> crate::Fallible<()> {
    let i = C64::new(0.0, 1.0);
    let one = C64::real(1.0);
    let occupied = Sample {
        ancestor: 7,
        weight: 1.0,
        phase: i,
        observable: one,
    };
    let empty = Sample {
        observable: C64::real(0.0),
        ..occupied
    };
    let other = Sample {
        ancestor: 9,
        phase: one,
        ..empty
    };
    let rows = [
        occupied,
        other,
        Sample {
            weight: 2.0,
            ..empty
        },
    ];
    let report = diagnose(&rows, Some(Constraint::Phase), 1.0)?;
    // Family sums 3i and 1. Only the first descendant has n_up n_down = 1.
    assert_eq!(report.numerator, i);
    assert_eq!(report.denominator, C64::new(1.0, 3.0));
    assert_eq!(report.constraint, Some(Constraint::Phase));
    assert!(report.is_approximate());
    assert_eq!(report.ancestors, 2);
    close(report.max_weight_share, 0.5);
    close(report.effective_walkers, 16.0 / 6.0);
    close(report.effective_ancestors, 16.0 / 10.0);
    close(report.phase_se?, 3.0 * 2.0_f64.sqrt() / 8.0);
    close(report.phase_snr?, 20.0_f64.sqrt() / 3.0);
    let ratio = report.normalized?;
    close(ratio.re, 0.3);
    close(ratio.im, 0.1);
    let strict = diagnose(&rows, Some(Constraint::Path), 3.0)?;
    assert!(strict.is_approximate());
    assert_eq!(strict.normalized, Err(WeightError::LowSignal));

    let almost_opposite = Sample {
        phase: C64::new(0.0, -1.0),
        weight: 1.0 - 1e-10,
        ..other
    };
    let cancelled = diagnose(&[occupied, almost_opposite], None, 3.0)?;
    assert!(!cancelled.is_approximate());
    assert_eq!(cancelled.numerator, i);
    assert_eq!(cancelled.denominator.im, 1.0 - almost_opposite.weight);
    assert!(cancelled.phase_snr? < 1e-9);
    assert_eq!(cancelled.normalized, Err(WeightError::LowSignal));
    println!(
        "weights Hubbard double_occupancy={ratio:?} ancestors={} effective={} constraint={:?} near_zero={:?}",
        report.ancestors, report.effective_ancestors, report.constraint, cancelled.normalized
    );
    Ok(())
}
