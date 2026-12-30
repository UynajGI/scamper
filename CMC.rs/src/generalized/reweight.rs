//! Stable canonical reweighting from a logarithmic density of states.

use crate::generalized::{GeneralizedError, LogDensityOfStates, MacrostateAxis};
use carlo_rs::ComputeContext;

mod backend;
pub use backend::{
    canonical_reweight_many_with_backend, canonical_reweight_observables_with_backend,
    histogram_observables_with_backend, ObservableMeans, ReweightedObservables,
};

/// Canonical thermodynamic estimate reconstructed from `ln g(E)`.
#[derive(Debug, Clone, PartialEq)]
pub struct CanonicalReweighting {
    beta: f64,
    log_partition_function: f64,
    mean_energy: f64,
    mean_energy_squared: f64,
    heat_capacity: f64,
    probabilities: Vec<f64>,
}

impl CanonicalReweighting {
    #[inline]
    pub const fn beta(&self) -> f64 {
        self.beta
    }

    #[inline]
    pub const fn log_partition_function(&self) -> f64 {
        self.log_partition_function
    }

    #[inline]
    pub const fn mean_energy(&self) -> f64 {
        self.mean_energy
    }

    #[inline]
    pub const fn mean_energy_squared(&self) -> f64 {
        self.mean_energy_squared
    }

    #[inline]
    pub const fn heat_capacity(&self) -> f64 {
        self.heat_capacity
    }

    #[inline]
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    /// Reweight a scalar observable tabulated in the same bins as the DOS.
    pub fn mean_observable(&self, values: &[f64]) -> Result<f64, GeneralizedError> {
        validate_observable(values, self.probabilities.len())?;
        Ok(values
            .iter()
            .zip(&self.probabilities)
            .map(|(&value, &probability)| value * probability)
            .sum())
    }
}

fn validate_observable(values: &[f64], bins: usize) -> Result<(), GeneralizedError> {
    if values.len() != bins {
        return Err(GeneralizedError::new(
            "observable and reweighting buffers have different lengths",
        ));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(GeneralizedError::new(
            "observable buffer contains a non-finite value",
        ));
    }
    Ok(())
}

/// Apply [`canonical_reweight`] independently in input order, including repeated betas.
/// An empty batch returns no estimates. For multiple failures, report the first
/// failing beta index in input order, regardless of worker completion order.
pub fn canonical_reweight_many_with_context<A: MacrostateAxis>(
    ctx: &ComputeContext,
    axis: &A,
    log_density: &LogDensityOfStates,
    betas: &[f64],
) -> Result<Vec<CanonicalReweighting>, GeneralizedError> {
    // One probability vector per result plus a log-weight buffer per active worker.
    let elements = betas
        .len()
        .checked_add(betas.len().min(ctx.threads()))
        .and_then(|vectors| vectors.checked_mul(log_density.bins()))
        .ok_or_else(|| GeneralizedError::new("reweighting batch size overflow"))?;
    let _buffers = ctx
        .reserve::<f64>(elements)
        .map_err(|error| GeneralizedError::new(error.to_string()))?;
    ctx.map_indexed(betas.len(), |i| {
        canonical_reweight(axis, log_density, betas[i])
            .map_err(|error| GeneralizedError::new(format!("beta[{i}]: {error}")))
    })
    .into_iter()
    .collect()
}

/// Canonically reweight a one-dimensional energy DOS at inverse temperature `beta`.
pub fn canonical_reweight<A: MacrostateAxis>(
    axis: &A,
    log_density: &LogDensityOfStates,
    beta: f64,
) -> Result<CanonicalReweighting, GeneralizedError> {
    let weights = canonical_weights(axis, log_density, beta)?;
    let relative_mean = weights
        .probabilities
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, p)| p > 0.0)
        .map(|(bin, p)| p * (axis.center(bin) - weights.reference))
        .sum();
    finish_reweighting(axis, beta, weights, relative_mean)
}

struct CanonicalWeights {
    reference: f64,
    log_partition_function: f64,
    probabilities: Vec<f64>,
}

fn canonical_weights<A: MacrostateAxis>(
    axis: &A,
    log_density: &LogDensityOfStates,
    beta: f64,
) -> Result<CanonicalWeights, GeneralizedError> {
    if !beta.is_finite() || beta < 0.0 {
        return Err(GeneralizedError::new(
            "reweighting beta must be finite and non-negative",
        ));
    }
    if axis.bins() != log_density.bins() {
        return Err(GeneralizedError::new(
            "axis and density of states have different bin counts",
        ));
    }
    // Remove both arbitrary offsets before combining ln g and βE.
    let first = (0..axis.bins())
        .find(|&bin| log_density.is_visited(bin))
        .ok_or_else(|| {
            GeneralizedError::new("cannot reweight a density of states with no visited bins")
        })?;
    let reference = axis.center(first);
    let gauge = log_density.value(first);
    let relative_energy = |bin| axis.center(bin) - reference;
    let mut log_terms = vec![f64::NEG_INFINITY; axis.bins()];
    let mut maximum = f64::NEG_INFINITY;
    for (bin, term) in log_terms.iter_mut().enumerate() {
        if log_density.is_visited(bin) {
            *term = (-beta).mul_add(relative_energy(bin), log_density.value(bin) - gauge);
            if !term.is_finite() {
                return Err(GeneralizedError::new("non-finite canonical log weight"));
            }
            maximum = maximum.max(*term);
        }
    }

    let mut probabilities = vec![0.0; axis.bins()];
    let normalization: f64 = log_terms
        .iter()
        .filter(|term| term.is_finite())
        .map(|term| (*term - maximum).exp())
        .sum();
    if !normalization.is_finite() || normalization <= 0.0 {
        return Err(GeneralizedError::new(
            "canonical reweighting normalization is invalid",
        ));
    }
    for (probability, &term) in probabilities.iter_mut().zip(&log_terms) {
        if term.is_finite() {
            *probability = (term - maximum).exp() / normalization;
        }
    }

    Ok(CanonicalWeights {
        reference,
        log_partition_function: ((-beta).mul_add(reference, gauge) + maximum) + normalization.ln(),
        probabilities,
    })
}

fn finish_reweighting<A: MacrostateAxis>(
    axis: &A,
    beta: f64,
    weights: CanonicalWeights,
    relative_mean: f64,
) -> Result<CanonicalReweighting, GeneralizedError> {
    let CanonicalWeights {
        reference,
        log_partition_function,
        probabilities,
    } = weights;
    // Center in relative coordinates before restoring the raw moments.
    let relative_energy = |bin| axis.center(bin) - reference;
    let occupied = probabilities
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, p)| p > 0.0);
    let mut variance = 0.0;
    let mut heat_capacity = 0.0;
    for (bin, p) in occupied {
        let deviation = p.sqrt() * (relative_energy(bin) - relative_mean);
        variance += deviation * deviation;
        heat_capacity += (beta * deviation).powi(2);
    }
    let mean_energy = reference + relative_mean;
    let mean_energy_squared = mean_energy.mul_add(mean_energy, variance);
    if !log_partition_function.is_finite()
        || !mean_energy_squared.is_finite()
        || !heat_capacity.is_finite()
    {
        return Err(GeneralizedError::new(
            "non-finite canonical thermodynamic estimate",
        ));
    }
    Ok(CanonicalReweighting {
        beta,
        log_partition_function,
        mean_energy,
        mean_energy_squared,
        heat_capacity,
        probabilities,
    })
}
