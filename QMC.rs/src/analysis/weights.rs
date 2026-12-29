//! Phase reweighting and descendant concentration for a single population.

use std::collections::BTreeMap;

mod types;
pub use types::{Constraint, C64};

/// One descendant before reweighting. Use globally distinct IDs for independent roots.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub ancestor: u64,
    /// Nonnegative modulus, excluding the phase.
    pub weight: f64,
    /// Unit complex factor, including the sign for real weights.
    pub phase: C64,
    /// Local observable before multiplication by the complex weight.
    pub observable: C64,
}

/// Invalid inputs use zero-based record indices. Unavailable statistics carry their own error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum WeightError {
    #[error("empty population")]
    Empty,
    #[error("minimum signal-to-noise must be finite and positive")]
    InvalidThreshold,
    #[error("invalid weight at record {0}")]
    InvalidWeight(usize),
    #[error("expected a finite unit phase at record {0}")]
    InvalidPhase(usize),
    #[error("non-finite observable at record {0}")]
    InvalidObservable(usize),
    #[error("all weights are zero")]
    NoMass,
    #[error("only one positive-weight ancestor")]
    OneAncestor,
    #[error("zero estimated noise makes finite signal-to-noise unavailable")]
    ZeroNoise,
    #[error("phase denominator vanished")]
    ZeroDenominator,
    #[error("phase signal is too small to normalize")]
    LowSignal,
    #[error("non-finite arithmetic result")]
    Numerical,
}

/// Kish counts measure concentration only. They do not correct for temporal correlation.
#[derive(Clone, Copy, Debug)]
pub struct WeightReport {
    /// Sum of weight times phase times observable.
    pub numerator: C64,
    /// Sum of weight times phase.
    pub denominator: C64,
    pub total_weight: f64,
    pub max_weight_share: f64,
    pub effective_walkers: f64,
    /// Number of independent roots carrying positive mass.
    pub ancestors: usize,
    pub effective_ancestors: f64,
    pub mean_phase: C64,
    /// Root sum of the real and imaginary mean-phase variances.
    pub phase_se: Result<f64, WeightError>,
    pub phase_snr: Result<f64, WeightError>,
    pub normalized: Result<C64, WeightError>,
    /// Applied projection constraint. `None` explicitly denotes unconstrained sampling.
    pub constraint: Option<Constraint>,
}

impl WeightReport {
    /// Flags projection bias independently of the measured phase signal.
    pub fn is_approximate(&self) -> bool {
        self.constraint.is_some()
    }
}

fn finite(z: C64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

fn scale(z: C64, total: f64) -> C64 {
    C64::new(z.re / total, z.im / total)
}

fn validate_sample(row: &Sample, index: usize) -> Result<(), WeightError> {
    if !row.weight.is_finite() || row.weight < 0.0 {
        return Err(WeightError::InvalidWeight(index));
    }
    if !finite(row.phase) || (row.phase.abs() - 1.0).abs() > 1e-12 {
        return Err(WeightError::InvalidPhase(index));
    }
    if !finite(row.observable) {
        return Err(WeightError::InvalidObservable(index));
    }
    Ok(())
}

/// Estimate the denominator signal using independent ancestor clusters.
/// For G roots with masses W_g and complex sums D_g, the squared standard error
/// is G/(G-1) times sum |D_g - W_g mean_phase|² / total_weight².
/// A resolved signal must exceed `min_snr` standard errors and a numerical
/// floor of sqrt(machine epsilon) relative to total mass. A constant nonzero
/// phase above that floor needs no division by zero noise.
///
/// # Errors
/// Rejects invalid records, thresholds, absent mass and overflowing totals.
/// Statistical refusals preserve both raw sums in the returned report.
pub fn diagnose(
    rows: &[Sample],
    constraint: Option<Constraint>,
    min_snr: f64,
) -> Result<WeightReport, WeightError> {
    use WeightError::*;
    if rows.is_empty() {
        return Err(Empty);
    }
    if !min_snr.is_finite() || min_snr <= 0.0 {
        return Err(InvalidThreshold);
    }
    let mut families = BTreeMap::<u64, (f64, C64)>::new();
    let mut total = 0.0;
    let mut numerator = C64::default();
    let mut denominator = C64::default();
    let mut largest = 0.0_f64;
    for (index, row) in rows.iter().enumerate() {
        validate_sample(row, index)?;
        let w = row.weight;
        if w == 0.0 {
            continue;
        }
        let d = C64::real(w) * row.phase;
        let family = families.entry(row.ancestor).or_default();
        family.0 += w;
        family.1 += d;
        total += w;
        largest = largest.max(w);
        numerator += d * row.observable;
        denominator += d;
    }
    if total == 0.0 {
        return Err(NoMass);
    }
    if !total.is_finite() || !finite(numerator) || !finite(denominator) {
        return Err(Numerical);
    }
    let mean_phase = scale(denominator, total);
    let signal = mean_phase.re.hypot(mean_phase.im);
    let ancestors = families.len();
    let mut concentration = 0.0;
    let mut noise = 0.0_f64;
    for &(mass, sum) in families.values() {
        let share = mass / total;
        concentration += share * share;
        let residual = scale(sum, total) - C64::real(share) * mean_phase;
        noise = noise.hypot(residual.re).hypot(residual.im);
    }
    let phase_se = if ancestors < 2 {
        Err(OneAncestor)
    } else {
        Ok(noise * (ancestors as f64 / (ancestors - 1) as f64).sqrt())
    };
    let phase_snr = phase_se.and_then(|se| {
        if se == 0.0 {
            Err(ZeroNoise)
        } else if (signal / se).is_finite() {
            Ok(signal / se)
        } else {
            Err(Numerical)
        }
    });
    let normalized = if denominator == C64::default() {
        Err(ZeroDenominator)
    } else {
        phase_se.and_then(|se| {
            if signal <= f64::EPSILON.sqrt() || signal <= min_snr * se {
                return Err(LowSignal);
            }
            let ratio = scale(numerator, total) / mean_phase;
            finite(ratio).then_some(ratio).ok_or(Numerical)
        })
    };
    let walker_concentration: f64 = rows.iter().map(|r| (r.weight / total).powi(2)).sum();
    Ok(WeightReport {
        numerator,
        denominator,
        total_weight: total,
        max_weight_share: largest / total,
        effective_walkers: walker_concentration.recip(),
        ancestors,
        effective_ancestors: concentration.recip(),
        mean_phase,
        phase_se,
        phase_snr,
        normalized,
        constraint,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROW: Sample = Sample {
        ancestor: 1,
        weight: 1.0,
        phase: C64::real(1.0),
        observable: C64::new(0.0, 1.0),
    };

    #[test]
    fn copies_cannot_resolve_a_single_family() {
        let report = diagnose(&[ROW; 8], None, 3.0).unwrap();
        assert_eq!(report.effective_walkers, 8.0);
        assert_eq!(report.effective_ancestors, 1.0);
        assert_eq!(report.phase_se, Err(WeightError::OneAncestor));
        assert_eq!(report.normalized, Err(WeightError::OneAncestor));
        assert_eq!(report.numerator, C64::new(0.0, 8.0));
    }

    #[test]
    fn exact_cancellation_and_constant_phase_are_distinct() {
        let mut other = Sample { ancestor: 2, ..ROW };
        let report = diagnose(&[ROW, other], None, 3.0).unwrap();
        assert_eq!(report.phase_se, Ok(0.0));
        assert_eq!(report.phase_snr, Err(WeightError::ZeroNoise));
        assert_eq!(report.normalized, Ok(ROW.observable));
        other.phase = C64::real(-1.0);
        other.observable = C64::real(0.0);
        let report = diagnose(&[ROW, other], None, 3.0).unwrap();
        assert_eq!(report.numerator, ROW.observable);
        assert_eq!(report.denominator, C64::real(0.0));
        assert_eq!(report.phase_snr, Ok(0.0));
        assert_eq!(report.normalized, Err(WeightError::ZeroDenominator));
    }

    #[test]
    fn identical_cancelled_families_do_not_pass_on_zero_noise() {
        let opposite = Sample {
            weight: 1.0 - 1e-10,
            phase: C64::real(-1.0),
            observable: C64::real(0.0),
            ..ROW
        };
        let rows = [
            ROW,
            opposite,
            Sample { ancestor: 2, ..ROW },
            Sample {
                ancestor: 2,
                ..opposite
            },
        ];
        let report = diagnose(&rows, None, 1.0).unwrap();
        assert_eq!(report.phase_se, Ok(0.0));
        assert_eq!(report.numerator, C64::new(0.0, 2.0));
        assert_eq!(report.normalized, Err(WeightError::LowSignal));
    }

    #[test]
    fn rejects_malformed_records_and_policies() {
        use WeightError::*;
        assert_eq!(diagnose(&[], None, 1.0).unwrap_err(), Empty);
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(diagnose(&[ROW], None, value).unwrap_err(), InvalidThreshold);
        }
        let check = |row| diagnose(&[ROW, row], None, 1.0).unwrap_err();
        for weight in [-1.0, f64::INFINITY, f64::NAN] {
            assert_eq!(check(Sample { weight, ..ROW }), InvalidWeight(1));
        }
        let zero = Sample { weight: 0.0, ..ROW };
        assert_eq!(diagnose(&[zero], None, 1.0).unwrap_err(), NoMass);
        for phase in [C64::real(0.5), C64::new(0.0, f64::NAN)] {
            assert_eq!(check(Sample { phase, ..ROW }), InvalidPhase(1));
        }
        let observable = C64::new(f64::INFINITY, 0.0);
        assert_eq!(check(Sample { observable, ..ROW }), InvalidObservable(1));
    }
}
