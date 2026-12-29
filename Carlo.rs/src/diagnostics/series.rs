//! Single-chain diagnostics for contiguous, equally spaced observations.

use thiserror::Error;

/// Outcome of automatic lag selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowRule {
    /// Stopped before the first nonpositive pair of autocovariances.
    InitialPositive,
    /// Positive pairs persisted to the lag budget. Long tails may be unresolved.
    LagLimit,
    /// A nonpositive truncated estimate required a triangular lag taper.
    Bartlett,
}

/// All input observations are used. No warmup is removed.
#[derive(Debug, Clone, Copy)]
pub struct SeriesDiagnostics {
    /// Number of samples.
    pub n: usize,
    /// Last included lag in sample intervals.
    pub window: usize,
    /// How the window ended.
    pub rule: WindowRule,
    /// Statistical inefficiency, twice the integrated autocorrelation time.
    pub g: f64,
    /// Effective sample size `n / g`, possibly larger than `n`.
    pub ess: f64,
    /// Sample standard deviation divided by the square root of ESS.
    pub stderr: f64,
    /// Mean of the last floor(n/2) values minus that of the first floor(n/2).
    /// Only this contrast omits the middle observation for odd lengths.
    pub drift: f64,
    /// Effective samples per second when elapsed time was supplied.
    pub ess_per_second: Option<f64>,
}

/// Reasons that no usable estimate could be returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum SeriesError {
    #[error("need at least {minimum} samples, received {n}")]
    TooShort { n: usize, minimum: usize },
    #[error("nonfinite observation at zero-based index {index}")]
    NonFinite { index: usize },
    #[error("constant series has undefined autocorrelation")]
    Constant,
    #[error("elapsed seconds must be finite and strictly positive")]
    InvalidElapsed,
    #[error("series diagnostics exceed the available floating-point range")]
    Numerical,
}

/// Estimate `g = 1 + 2 sum rho(k)` using biased sample autocovariances.
/// Geyer's initial positive sequence groups lags (0, 1), (2, 3), ... so
/// negative odd lags do not by themselves terminate the sum. The pair
/// positivity criterion assumes a stationary reversible chain. At most
/// floor(sqrt(n)) pairs and half the chain are scanned, costing O(n sqrt(n))
/// time and O(n) space. Check `rule` before interpreting a short run.
///
/// # Errors
/// Requires eight or more finite, nonconstant values and positive finite
/// elapsed time if given. Unrepresentable results return `SeriesError::Numerical`.
pub fn diagnose(
    values: &[f64],
    elapsed_seconds: Option<f64>,
) -> Result<SeriesDiagnostics, SeriesError> {
    const MINIMUM: usize = 8;
    let n = values.len();
    if n < MINIMUM {
        return Err(SeriesError::TooShort {
            n,
            minimum: MINIMUM,
        });
    }
    if elapsed_seconds.is_some_and(|t| !t.is_finite() || t <= 0.0) {
        return Err(SeriesError::InvalidElapsed);
    }
    let mut peak = 0.0_f64;
    for (index, &x) in values.iter().enumerate() {
        if !x.is_finite() {
            return Err(SeriesError::NonFinite { index });
        }
        peak = peak.max(x.abs());
    }
    if values.iter().all(|&x| x == values[0]) {
        return Err(SeriesError::Constant);
    }

    // Scale by a power of two to preserve small differences at large offsets.
    // Using the smallest normal divisor also brings subnormal data into range.
    let scale = f64::from_bits(peak.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE);
    let origin = values[0] / scale;
    let mut centered: Vec<_> = values.iter().map(|x| x / scale - origin).collect();
    let half = n / 2;
    let drift = centered[n - half..]
        .iter()
        .zip(&centered[..half])
        .map(|(late, early)| late - early)
        .sum::<f64>()
        / half as f64
        * scale;
    let mean = centered.iter().sum::<f64>() / n as f64;
    for x in &mut centered {
        *x -= mean;
    }

    let cross = |lag: usize| {
        centered[lag..]
            .iter()
            .zip(&centered)
            .map(|(a, b)| a * b)
            .sum::<f64>()
    };
    let energy = cross(0);
    let pairs = ((n as f64).sqrt() as usize).min(n / 4);
    let mut rule = WindowRule::LagLimit;
    let mut window = 1;
    let mut total = energy + cross(1);
    for i in 1..pairs {
        let pair = cross(2 * i) + cross(2 * i + 1);
        if pair <= 0.0 {
            rule = WindowRule::InitialPositive;
            break;
        }
        total += pair;
        window = 2 * i + 1;
    }
    let mut g = 2.0 * total / energy - 1.0;
    if g <= 0.0 {
        // Strong anticorrelation can make a hard cutoff nonpositive. The
        // squared zero-padded moving sums give Bartlett weights 1-k/width.
        rule = WindowRule::Bartlett;
        let width = 2 * pairs;
        window = width - 1;
        let mut sum = 0.0;
        let mut squares = 0.0;
        for i in 0..n + window {
            if i >= width {
                sum -= centered[i - width];
            }
            if i < n {
                sum += centered[i];
            }
            squares += sum * sum;
        }
        g = squares / (width as f64 * energy);
    }
    let ess = n as f64 / g;
    let stderr = (energy / (n - 1) as f64 / ess).sqrt() * scale;
    let ess_per_second = elapsed_seconds.map(|seconds| ess / seconds);
    let invalid = |x: f64| !x.is_finite() || x <= 0.0;
    if !drift.is_finite()
        || invalid(g)
        || invalid(ess)
        || invalid(stderr)
        || ess_per_second.is_some_and(invalid)
    {
        return Err(SeriesError::Numerical);
    }
    Ok(SeriesDiagnostics {
        n,
        window,
        rule,
        g,
        ess,
        stderr,
        drift,
        ess_per_second,
    })
}
