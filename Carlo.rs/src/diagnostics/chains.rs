//! Rank-normalized split-chain diagnostics (Vehtari et al., 2021).
//! Supply independent post-warmup chains for one target and observable.
//! Thresholds and stopping decisions belong to the caller.

use crate::compute::{fft::summed_autocorrelation, ComputeContext, ComputeError};
use rayon::prelude::*;
use std::collections::HashSet;

#[derive(Debug, thiserror::Error)]
pub enum ChainError {
    #[error("need at least two independent chains and four draws per chain")]
    Insufficient,
    #[error("non-finite draw at chain {chain}, index {draw}")]
    NonFinite { chain: usize, draw: usize },
    #[error("zero within-split variance")]
    Degenerate,
    #[error("non-finite intermediate statistic")]
    Numerical,
    #[error("expected one nonempty target label and stream id per chain")]
    MissingOrigin,
    #[error("different target distributions at chain {0}")]
    MixedTargets(usize),
    #[error("replica exchange temperatures are not independent chains")]
    ReplicaExchange,
    #[error("repeated independent stream {0}")]
    DuplicateStream(u64),
    #[error("expected nonempty fixed-width vector draws")]
    Shape,
    #[error("component {0}: {1}")]
    Component(usize, #[source] Box<ChainError>),
    #[error("chain computation failed: {0}")]
    Compute(#[from] ComputeError),
}

#[derive(Debug, Clone, Copy)]
pub enum Origin<'a> {
    /// Target identity includes physical parameters and temperature.
    Independent {
        target: &'a str,
        stream: u64,
    },
    ReplicaExchange,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TailError {
    CoincidentQuantiles,
    ConstantIndicator,
    DegenerateSplits,
}

#[derive(Debug)]
pub struct Trend {
    /// First supplied observation, which may already follow warmup.
    pub first: f64,
    pub first_half_mean: f64,
    pub second_half_mean: f64,
    pub discarded: usize,
}

#[derive(Debug)]
pub struct Diagnostics {
    pub split_rhat: f64,
    pub folded_rhat: f64,
    pub bulk_ess: f64,
    /// Minimum ESS of the two empirical CDF indicators, if identifiable.
    pub tail_ess: Option<f64>,
    pub tail_error: Option<TailError>,
    pub used_per_chain: usize,
    pub trends: Vec<Trend>,
}

/// Worst indices are zero-based. A missing tail estimate in any component
/// leaves the global worst tail unknown. Individual reasons remain available.
#[derive(Debug)]
pub struct VectorDiagnostics {
    pub components: Vec<Diagnostics>,
    pub worst_rhat: usize,
    pub worst_bulk_ess: usize,
    pub worst_tail_ess: Option<usize>,
}

/// Check declared provenance before pooling draws.
pub fn diagnose_tagged(
    chains: &[Vec<f64>],
    origins: &[Origin<'_>],
) -> Result<Diagnostics, ChainError> {
    if origins.len() != chains.len() {
        return Err(ChainError::MissingOrigin);
    }
    let mut streams = HashSet::new();
    let mut common = None;
    for (i, &origin) in origins.iter().enumerate() {
        let Origin::Independent { target, stream } = origin else {
            return Err(ChainError::ReplicaExchange);
        };
        if target.trim().is_empty() {
            return Err(ChainError::MissingOrigin);
        }
        if common.replace(target).is_some_and(|prev| prev != target) {
            return Err(ChainError::MixedTargets(i));
        }
        if !streams.insert(stream) {
            return Err(ChainError::DuplicateStream(stream));
        }
    }
    diagnose(chains)
}

/// Input order is chain, draw, component. Same provenance contract as [`diagnose`].
pub fn diagnose_vector(chains: &[Vec<Vec<f64>>]) -> Result<VectorDiagnostics, ChainError> {
    diagnose_vector_with_context(&ComputeContext::serial(), chains)
}

/// Like [`diagnose_vector`], using the caller's CPU and memory budget.
/// Process components in order so only one component needs scratch space;
/// the independent chains within each component can run concurrently.
pub fn diagnose_vector_with_context(
    context: &ComputeContext,
    chains: &[Vec<Vec<f64>>],
) -> Result<VectorDiagnostics, ChainError> {
    let width = chains.first().and_then(|c| c.first()).map_or(0, Vec::len);
    if width == 0 || chains.iter().flatten().any(|row| row.len() != width) {
        return Err(ChainError::Shape);
    }
    let n = split_length(chains).map_err(|e| ChainError::Component(0, Box::new(e)))?;
    let _components = context.reserve::<Diagnostics>(width)?;
    let _trends = context.reserve::<Trend>(
        width
            .checked_mul(chains.len())
            .ok_or(ComputeError::ShapeOverflow)?,
    )?;
    let mut components = Vec::with_capacity(width);
    for i in 0..width {
        let component = diagnose_component(context, chains, n, |row| row[i])
            .map_err(|e| ChainError::Component(i, Box::new(e)))?;
        components.push(component);
    }
    let worst = |score: fn(&Diagnostics) -> f64| {
        (1..width).fold(0, |a, b| {
            if score(&components[b]) > score(&components[a]) {
                b
            } else {
                a
            }
        })
    };
    Ok(VectorDiagnostics {
        worst_rhat: worst(|d| d.split_rhat.max(d.folded_rhat)),
        worst_bulk_ess: worst(|d| -d.bulk_ess),
        worst_tail_ess: components
            .iter()
            .all(|d| d.tail_ess.is_some())
            .then(|| worst(|d| -d.tail_ess.unwrap_or_default())),
        components,
    })
}

/// Calling this asserts a common target and independent streams. Values alone
/// cannot establish either condition. Use [`diagnose_tagged`] with metadata.
/// Keep the longest common even prefix so split boundaries agree across chains.
pub fn diagnose(chains: &[Vec<f64>]) -> Result<Diagnostics, ChainError> {
    diagnose_with_context(&ComputeContext::serial(), chains)
}

/// Like [`diagnose`], using the caller's CPU and memory budget for chain
/// preparation, pooled statistics and zero-padded split autocorrelations.
pub fn diagnose_with_context(
    context: &ComputeContext,
    chains: &[Vec<f64>],
) -> Result<Diagnostics, ChainError> {
    let n = split_length(chains)?;
    let _trends = context.reserve::<Trend>(chains.len())?;
    diagnose_component(context, chains, n, |&x| x)
}

fn split_length<T>(chains: &[Vec<T>]) -> Result<usize, ChainError> {
    let n = chains.iter().map(Vec::len).min().unwrap_or(0) / 2;
    if chains.len() < 2 || n < 2 {
        return Err(ChainError::Insufficient);
    }
    Ok(n)
}

fn prepare_chains<T: Sync>(
    context: &ComputeContext,
    chains: &[Vec<T>],
    n: usize,
    value: impl Fn(&T) -> f64 + Sync,
    raw: &mut [f64],
) -> Result<Vec<Trend>, ChainError> {
    let prepare = |(chain, kept): (usize, &mut [f64])| {
        let values = &chains[chain];
        // Check discarded draws too, without materializing a vector column.
        for (draw, x) in values.iter().map(&value).enumerate() {
            if !x.is_finite() {
                return Err(ChainError::NonFinite { chain, draw });
            }
            if draw < kept.len() {
                kept[draw] = x;
            }
        }
        Ok(Trend {
            first: kept[0],
            first_half_mean: finite(mean(&kept[..n]))?,
            second_half_mean: finite(mean(&kept[n..]))?,
            discarded: values.len() - kept.len(),
        })
    };
    let mut trends = Vec::with_capacity(chains.len());
    if context.threads() == 1 {
        for row in raw.chunks_exact_mut(2 * n).enumerate() {
            trends.push(prepare(row)?);
        }
    } else {
        // Collect before inspecting errors: the first failing chain in input
        // order must win, regardless of when its worker finishes.
        let _results = context.reserve::<Result<Trend, ChainError>>(chains.len())?;
        let results: Vec<_> = context.install(|| {
            raw.par_chunks_exact_mut(2 * n)
                .enumerate()
                .map(prepare)
                .collect()
        });
        for result in results {
            trends.push(result?);
        }
    }
    Ok(trends)
}

fn diagnose_component<T: Sync>(
    context: &ComputeContext,
    chains: &[Vec<T>],
    n: usize,
    value: impl Fn(&T) -> f64 + Sync,
) -> Result<Diagnostics, ChainError> {
    let len = chains
        .len()
        .checked_mul(2 * n)
        .ok_or(ComputeError::ShapeOverflow)?;
    let _raw = context.reserve::<f64>(len)?;
    let mut raw = vec![0.; len];
    let trends = prepare_chains(context, chains, n, &value, &mut raw)?;
    // Bulk scores, each tail indicator and folded scores live one at a time.
    let _scores = context.reserve::<f64>(len)?;
    let rank = |x: &[f64]| -> Result<_, ChainError> {
        let _order = context.reserve::<usize>(x.len())?;
        Ok(normalize(x))
    };
    let (ranked, [low, median, high]) = rank(&raw)?;
    let bulk = Splits::new(context, ranked, n)?;
    let split_rhat = bulk.rhat();
    let bulk_ess = bulk.ess(context)?;
    drop(bulk);
    let (tail_ess, tail_error) = match tails(context, &raw, n, low, high)? {
        Ok(ess) => (Some(ess), None),
        Err(reason) => (None, Some(reason)),
    };
    for x in &mut raw {
        *x = finite((*x - median).abs())?;
    }
    let folded_rhat = Splits::new(context, rank(&raw)?.0, n)?.rhat();
    Ok(Diagnostics {
        split_rhat,
        folded_rhat,
        bulk_ess,
        tail_ess,
        tail_error,
        used_per_chain: 2 * n,
        trends,
    })
}

fn finite(x: f64) -> Result<f64, ChainError> {
    x.is_finite().then_some(x).ok_or(ChainError::Numerical)
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

fn tails(
    context: &ComputeContext,
    raw: &[f64],
    n: usize,
    low: f64,
    high: f64,
) -> Result<Result<f64, TailError>, ChainError> {
    if low == high {
        return Ok(Err(TailError::CoincidentQuantiles));
    }
    if raw.iter().all(|&x| x <= high) {
        return Ok(Err(TailError::ConstantIndicator));
    }
    let mut minimum = f64::INFINITY;
    for q in [low, high] {
        let indicator = raw.iter().map(|&x| (x <= q) as u8 as f64).collect();
        match Splits::new(context, indicator, n) {
            Ok(s) => minimum = minimum.min(s.ess(context)?),
            Err(ChainError::Degenerate) => return Ok(Err(TailError::DegenerateSplits)),
            Err(e) => return Err(e),
        }
    }
    Ok(Ok(minimum))
}

/// One pooled sort for Blom scores with midranks and type-7 quantiles.
fn normalize(x: &[f64]) -> (Vec<f64>, [f64; 3]) {
    let mut order: Vec<_> = (0..x.len()).collect();
    order.sort_unstable_by(|&a, &b| x[a].total_cmp(&x[b]));
    let mut scores = vec![0.; x.len()];
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && x[order[end]] == x[order[start]] {
            end += 1;
        }
        let rank = (start + 1 + end) as f64 / 2.;
        let z = probit((rank - 0.375) / (x.len() as f64 + 0.25));
        for &i in &order[start..end] {
            scores[i] = z;
        }
        start = end;
    }
    let quantiles = [0.05, 0.5, 0.95].map(|p| {
        let t = p * (x.len() - 1) as f64;
        let a = x[order[t.floor() as usize]];
        let b = x[order[t.ceil() as usize]];
        if a == b {
            a
        } else {
            a * (1. - t.fract()) + b * t.fract()
        }
    });
    (scores, quantiles)
}

// Acklam's inverse normal approximation, relative error below 1.2e-9.
fn probit(p: f64) -> f64 {
    fn poly(x: f64, c: &[f64]) -> f64 {
        c.iter().fold(0., |v, a| v * x + a)
    }
    let tail = p.min(1. - p);
    if tail < 0.02425 {
        let q = (-2. * tail.ln()).sqrt();
        let c = [
            -0.007784894002430293,
            -0.3223964580411365,
            -2.400758277161838,
            -2.549732539343734,
            4.374664141464968,
            2.938163982698783,
        ];
        let d = [
            0.007784695709041462,
            0.3224671290700398,
            2.445134137142996,
            3.754408661907416,
            1.,
        ];
        return (poly(q, &c) / poly(q, &d)).copysign(p - 0.5);
    }
    let a = [
        -39.69683028665376,
        220.9460984245205,
        -275.9285104469687,
        138.357751867269,
        -30.66479806614716,
        2.506628277459239,
    ];
    let b = [
        -54.47609879822406,
        161.5858368580409,
        -155.6989798598866,
        66.80131188771972,
        -13.28068155288572,
        1.,
    ];
    let q = p - 0.5;
    q * poly(q * q, &a) / poly(q * q, &b)
}

struct Splits {
    centered: Vec<f64>,
    n: usize,
    within: f64,
    pooled: f64,
}

impl Splits {
    fn new(context: &ComputeContext, mut x: Vec<f64>, n: usize) -> Result<Self, ChainError> {
        let _means = context.reserve::<f64>(x.len() / n)?;
        let mut means = Vec::with_capacity(x.len() / n);
        for row in x.chunks_exact_mut(n) {
            let mu = if row.iter().all(|&v| v == row[0]) {
                row[0]
            } else {
                mean(row)
            };
            means.push(mu);
            for v in row {
                *v -= mu;
            }
        }
        let m = means.len();
        let ss = x.iter().map(|v| v * v).sum::<f64>();
        if ss == 0. {
            return Err(ChainError::Degenerate);
        }
        let grand = mean(&means);
        let between = means.iter().map(|v| (v - grand).powi(2)).sum::<f64>();
        Ok(Self {
            within: ss / (m * (n - 1)) as f64,
            pooled: finite(ss / x.len() as f64 + between / (m - 1) as f64)?,
            centered: x,
            n,
        })
    }

    fn rhat(&self) -> f64 {
        (self.pooled / self.within).sqrt()
    }

    fn ess(&self, context: &ComputeContext) -> Result<f64, ChainError> {
        let total = self.centered.len() as f64;
        let mut products = Vec::new();
        let mut rho = |lag: usize| -> Result<f64, ChainError> {
            if lag == 0 {
                return Ok(1.);
            }
            // Most well-mixed chains stop after a few direct dot products.
            let sum = if lag < 8 {
                self.centered
                    .chunks_exact(self.n)
                    .map(|row| dot(row, lag))
                    .sum::<f64>()
            } else {
                if products.is_empty() {
                    products = lag_products_with_context(context, &self.centered, self.n)?;
                }
                products[lag]
            };
            Ok(1. - (self.within - sum / total) / self.pooled)
        };
        // Geyer initial positive and initial monotone sequences on complete
        // pairs (0,1), (2,3), ... . Bound antithetic ESS by S log10(S).
        let mut previous = f64::INFINITY;
        let mut sum = 0.;
        for k in 0..self.n / 2 {
            let pair = finite(rho(2 * k)? + rho(2 * k + 1)?)?;
            if pair <= 0. {
                break;
            }
            previous = previous.min(pair);
            sum += previous;
        }
        finite(total / (2. * sum - 1.).max(1. / total.log10()))
    }
}

fn dot(row: &[f64], lag: usize) -> f64 {
    row.iter().zip(&row[lag..]).map(|(a, b)| a * b).sum()
}

/// Zero padding prevents wraparound. Sum power spectra in split order before
/// inversion so no product ever spans two splits.
fn lag_products_with_context(
    context: &ComputeContext,
    x: &[f64],
    n: usize,
) -> Result<Vec<f64>, ChainError> {
    let size = (2 * n)
        .checked_next_power_of_two()
        .ok_or(ComputeError::ShapeOverflow)?;
    summed_autocorrelation(context, x.len() / n, n, size, |row, i| x[row * n + i]).map_err(
        |error| match error {
            ComputeError::NonFinite(_) => ChainError::Numerical,
            other => ChainError::Compute(other),
        },
    )
}

#[cfg(test)]
fn lag_products(x: &[f64], n: usize) -> Vec<f64> {
    lag_products_with_context(&ComputeContext::serial(), x, n)
        .expect("valid serial autocorrelation")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_matches_linear_products_on_unequal_endpoints() {
        let x: Vec<_> = (0..51).map(|i| (i as f64).sin()).collect();
        for (lag, sum) in lag_products(&x, 17).into_iter().enumerate() {
            let expected: f64 = x.as_chunks::<17>().0.iter().map(|row| dot(row, lag)).sum();
            assert!((sum - expected).abs() < 1e-11);
        }
    }

    #[test]
    fn tied_scores_use_average_rank() {
        let (z, _) = normalize(&[2., -0., 1., 0., 2.]);
        assert_eq!(z[1], z[3]);
        assert_eq!(z[0], z[4]);
        assert_eq!(z[2], 0.);
        assert!((z[1] - probit(1.125 / 5.25)).abs() < 1e-12);
        assert!((probit(0.975) - 1.95996398454).abs() < 1e-8);
        assert!((probit(0.01) + 2.32634787404).abs() < 1e-8);
    }
}
