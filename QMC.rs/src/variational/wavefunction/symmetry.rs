//! Real one-dimensional character projection and exact independent draws.
use super::{RbmNqs, VariationalError};
use crate::variational::kernel::SpinSector;
use rand::RngExt;
use std::collections::HashMap;

/// Finite permutation group with a real character χ(g) = ±1.
#[derive(Clone, Debug)]
pub struct SpinProjector {
    elements: Vec<(Vec<usize>, i8)>,
}

impl SpinProjector {
    /// Each permutation acts as `out[i] = spins[permutation[i]]`.
    /// Checks closure and the character multiplication law once at construction.
    pub fn new(elements: Vec<(Vec<usize>, i8)>) -> Result<Self, VariationalError> {
        let n = elements.first().map_or(0, |e| e.0.len());
        if n == 0 {
            return Err(VariationalError::invalid(
                "group",
                "empty group or permutation",
            ));
        }
        let mut table = HashMap::new();
        for (p, c) in &elements {
            let mut sorted = p.clone();
            sorted.sort_unstable();
            if sorted.into_iter().ne(0..n)
                || !matches!(c, 1 | -1)
                || table.insert(p.as_slice(), *c).is_some()
            {
                return Err(VariationalError::invalid(
                    "group",
                    "need distinct permutations with characters ±1",
                ));
            }
        }
        let mut product = vec![0; n];
        for (p, a) in &elements {
            for (q, b) in &elements {
                for (i, &j) in q.iter().enumerate() {
                    product[i] = p[j];
                }
                if table.get(product.as_slice()) != Some(&(a * b)) {
                    return Err(VariationalError::invalid(
                        "group",
                        "missing product or inconsistent character",
                    ));
                }
            }
        }
        Ok(Self { elements })
    }

    /// Translation sector k=0 or (for even rings) k=π.
    pub fn ring(n: usize, staggered: bool) -> Result<Self, VariationalError> {
        if n < 2 || (staggered && !n.is_multiple_of(2)) {
            return Err(VariationalError::invalid(
                "ring",
                "need at least two sites and even size for π",
            ));
        }
        let elements = (0..n)
            .map(|k| {
                (
                    (0..n).map(|i| (i + k) % n).collect(),
                    if staggered && k % 2 == 1 { -1 } else { 1 },
                )
            })
            .collect();
        Ok(Self { elements })
    }

    /// `(sign, ln|ψ|)` of the character-weighted group average. Nodes have (0, −∞).
    pub fn project(
        &self,
        spins: &[f64],
        mut log_amplitude: impl FnMut(&[f64]) -> Result<f64, VariationalError>,
    ) -> Result<(f64, f64), VariationalError> {
        let (sign, log, _) = self.evaluate(spins, |s| Ok((log_amplitude(s)?, Vec::new())))?;
        Ok((sign, log))
    }

    /// Sign, log magnitude and derivatives in the original RBM parameter order.
    pub fn rbm_gradient(
        &self,
        rbm: &RbmNqs,
        spins: &[f64],
    ) -> Result<(f64, f64, Vec<f64>), VariationalError> {
        let result = self.evaluate(spins, |s| rbm.log_amplitude_and_gradient(s))?;
        if result.0 == 0. {
            return Err(VariationalError::invalid(
                "projection",
                "undefined logarithmic derivative at a node",
            ));
        }
        Ok(result)
    }

    fn evaluate(
        &self,
        spins: &[f64],
        mut evaluate: impl FnMut(&[f64]) -> Result<(f64, Vec<f64>), VariationalError>,
    ) -> Result<(f64, f64, Vec<f64>), VariationalError> {
        if spins.len() != self.elements[0].0.len() || spins.iter().any(|s| s.abs() != 1.) {
            return Err(VariationalError::invalid(
                "spins",
                "expected one ±1 spin per site",
            ));
        }
        let mut transformed = vec![0.; spins.len()];
        let mut maximum = f64::NEG_INFINITY;
        let mut terms = Vec::with_capacity(self.elements.len());
        for (p, c) in &self.elements {
            for (v, &j) in transformed.iter_mut().zip(p) {
                *v = spins[j];
            }
            let (log, grad) = evaluate(&transformed)?;
            if log.is_nan() || log == f64::INFINITY {
                return Err(VariationalError::invalid("amplitude", "invalid log weight"));
            }
            maximum = maximum.max(log);
            terms.push((log, f64::from(*c), grad));
        }
        if maximum == f64::NEG_INFINITY {
            return Ok((0., maximum, Vec::new()));
        }
        let mut gradient = vec![0.; terms[0].2.len()];
        let mut positive = 0.;
        let mut negative = 0.;
        for (log, c, g) in terms {
            let weight = (log - maximum).exp();
            if c > 0. {
                positive += weight;
            } else {
                negative += weight;
            }
            for (a, b) in gradient.iter_mut().zip(g) {
                *a += c * weight * b;
            }
        }
        let sum = positive - negative;
        if sum == 0. {
            return Ok((0., f64::NEG_INFINITY, Vec::new()));
        }
        if sum.abs() <= 8. * f64::EPSILON * (positive + negative) {
            return Err(VariationalError::invalid(
                "projection",
                "unresolved cancellation",
            ));
        }
        for v in &mut gradient {
            *v /= sum;
        }
        Ok((
            sum.signum(),
            maximum + (sum.abs() / self.elements.len() as f64).ln(),
            gradient,
        ))
    }
}

/// Immutable snapshot in caller basis order. Rebuild after parameter changes.
#[derive(Debug)]
pub struct DirectSampler {
    probabilities: Vec<f64>,
    cdf: Vec<f64>,
}
impl DirectSampler {
    /// Evaluate a user state once per fixed-magnetization basis vector.
    pub fn sector(
        sector: &SpinSector,
        mut log_abs: impl FnMut(&[f64]) -> Result<f64, VariationalError>,
    ) -> Result<Self, VariationalError> {
        let mut logs = Vec::with_capacity(sector.dim());
        for i in 0..sector.dim() {
            let cfg = sector
                .config(i)
                .ok_or_else(|| VariationalError::invalid("sector", "missing configuration"))?;
            logs.push(log_abs(cfg.spins())?);
        }
        Self::from_logs(logs)
    }
    /// Normalize exp(2 log|ψ|) after subtracting the largest log amplitude.
    pub fn from_logs(mut logs: Vec<f64>) -> Result<Self, VariationalError> {
        let max = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !max.is_finite() || logs.iter().any(|x| x.is_nan()) {
            return Err(VariationalError::invalid(
                "amplitudes",
                "invalid or zero total mass",
            ));
        }
        let mut cdf = Vec::with_capacity(logs.len());
        let mut total = 0.;
        for x in &mut logs {
            *x = (2. * (*x - max)).exp();
            total += *x;
            cdf.push(total);
        }
        for x in logs.iter_mut().chain(&mut cdf) {
            *x /= total;
        }
        Ok(Self {
            probabilities: logs,
            cdf,
        })
    }
    /// Normalized Born weights, including zeros at nodes.
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }
    /// One independent basis index, O(log dimension).
    pub fn sample(&self, rng: &mut impl RngExt) -> usize {
        let u = rng.random::<f64>();
        self.cdf.partition_point(|&x| x <= u)
    }
}
