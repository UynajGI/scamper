//! Statistical-efficiency estimates for benchmark time series.

/// Integrated autocorrelation and effective-sample summary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StatisticalEfficiency {
    /// Integrated autocorrelation time in units of recorded samples.
    pub integrated_autocorrelation_time: f64,
    /// Effective number of independent samples.
    pub effective_samples: f64,
    /// Effective samples produced per wall-clock second.
    pub effective_samples_per_second: f64,
}

/// Estimate efficiency with Geyer's initial positive sequence for reversible chains.
///
/// Autocovariances use the same divisor N at every lag. Sum complete pairs
/// (0, 1), (2, 3), ... up to but excluding the first nonpositive pair.
/// Pairs within eight machine epsilons of zero in lag-zero units count as zero.
/// Subtract 1/2 from the normalized sum to obtain τ_int. Negative correlation
/// cannot raise ESS above N here: τ_int is floored at 1/2 and ESS = N/(2 τ_int).
///
/// For compatibility, short or constant series yield ESS = N and zero elapsed
/// time yields zero throughput. Use [checked_statistical_efficiency] for ranking.
///
/// # Panics
/// Panics for nonfinite samples or nonfinite or negative elapsed time.
pub fn statistical_efficiency(samples: &[f64], elapsed_seconds: f64) -> StatisticalEfficiency {
    assert!(
        elapsed_seconds.is_finite() && elapsed_seconds >= 0.0,
        "elapsed time must be finite and non-negative"
    );
    assert!(
        samples.iter().all(|value| value.is_finite()),
        "statistical-efficiency samples must be finite"
    );
    let tau = integrated_time(samples).unwrap_or(0.5);
    summary(samples.len(), tau, elapsed_seconds)
}

/// Estimate efficiency using the same convention as [statistical_efficiency].
///
/// Returns None for fewer than two samples, constant or nonfinite data,
/// nonpositive or nonfinite elapsed time, or unrepresentable throughput.
pub fn checked_statistical_efficiency(
    samples: &[f64],
    elapsed_seconds: f64,
) -> Option<StatisticalEfficiency> {
    if !elapsed_seconds.is_finite()
        || elapsed_seconds <= 0.0
        || samples.iter().any(|x| !x.is_finite())
    {
        return None;
    }
    let result = summary(samples.len(), integrated_time(samples)?, elapsed_seconds);
    result
        .effective_samples_per_second
        .is_finite()
        .then_some(result)
}

pub(crate) fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum: f64 = 0.0;
    let mut correction = 0.0;
    for value in values {
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + correction
}

pub(crate) fn power_of_two_scale(samples: &[f64]) -> f64 {
    let largest = samples.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    f64::from_bits(largest.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE)
}

/// Geyer τ_int in recorded samples, with the same floor as
/// [`statistical_efficiency`]. Undefined for short, constant or nonfinite series.
pub fn checked_integrated_time(samples: &[f64]) -> Option<f64> {
    if samples.iter().any(|x| !x.is_finite()) {
        return None;
    }
    integrated_time(samples).filter(|tau| tau.is_finite())
}

/// Center after rescaling so the squared fluctuations used for variance
/// diagnostics remain representable even with large energy offsets.
pub(crate) fn scaled_fluctuations(samples: &[f64]) -> Vec<f64> {
    let scale = power_of_two_scale(samples);
    let origin = samples[0] / scale;
    let mut centered: Vec<_> = samples.iter().map(|x| x / scale - origin).collect();
    let mean = centered.iter().sum::<f64>() / samples.len() as f64;
    for x in &mut centered {
        *x -= mean;
    }
    centered
}

fn integrated_time(samples: &[f64]) -> Option<f64> {
    let n = samples.len();
    if n < 2 {
        return None;
    }
    if samples.iter().all(|&x| x == samples[0]) {
        return None;
    }
    // Keep N*x - sum(x) in scaled units. Dividing by N before centering
    // can move a zero covariance pair across the stopping boundary.
    let scale = power_of_two_scale(samples);
    let origin = samples[0] / scale;
    let mut centered: Vec<_> = samples.iter().map(|x| x / scale - origin).collect();
    let total = compensated_sum(centered.iter().copied());
    for x in &mut centered {
        *x = x.mul_add(n as f64, -total);
    }

    // The common divisor N cancels when normalizing by the lag-zero sum.
    let products = |lag: usize| centered.iter().zip(&centered[lag..]).map(|(x, y)| x * y);
    let zero = compensated_sum(products(0));
    let mut sum = 0.0;
    for lag in (0..n - 1).step_by(2) {
        let mut pair = products(lag).sum::<f64>() + products(lag + 1).sum::<f64>();
        if pair.abs() <= 4.0 * n as f64 * f64::EPSILON * zero {
            pair = compensated_sum(products(lag).chain(products(lag + 1)));
        }
        if pair <= 8.0 * f64::EPSILON * zero {
            break;
        }
        sum += pair;
    }
    Some((sum / zero - 0.5).max(0.5))
}

fn summary(n: usize, tau: f64, elapsed_seconds: f64) -> StatisticalEfficiency {
    let effective_samples = n as f64 / (2.0 * tau);
    StatisticalEfficiency {
        integrated_autocorrelation_time: tau,
        effective_samples,
        effective_samples_per_second: if elapsed_seconds > 0.0 {
            effective_samples / elapsed_seconds
        } else {
            0.0
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_series_is_well_defined() {
        let result = statistical_efficiency(&[3.0; 64], 2.0);
        assert_eq!(result.integrated_autocorrelation_time, 0.5);
        assert_eq!(result.effective_samples, 64.0);
        assert_eq!(result.effective_samples_per_second, 32.0);
    }

    #[test]
    fn positively_correlated_series_has_lower_ess() {
        let samples = (0..256)
            .scan(0.0, |state, index| {
                *state = 0.95 * *state + ((index * 17 % 23) as f64 - 11.0);
                Some(*state)
            })
            .collect::<Vec<_>>();
        let result = statistical_efficiency(&samples, 1.0);
        assert!(result.integrated_autocorrelation_time > 0.5);
        assert!(result.effective_samples < samples.len() as f64);
    }
}
