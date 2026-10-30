//! Correlated sampling for energy differences (Gubernatis et al. 2016,
//! Appendix N).
//!
//! Configurations are sampled from `|psi_A|^2`; the target energy is
//! reweighted by `|psi_B/psi_A|^2` on the *same* configurations, and the
//! reference energy is measured without reweighting. The difference inherits
//! the strong cancellation of the reference fluctuations, so its variance is
//! much smaller than the variance of two independent energy estimates.

use crate::variational::error::VariationalError;
use crate::variational::hamiltonian::ContinuumHamiltonian;
use crate::variational::wavefunction::{GradBuffer, Positions, WaveFunction};

use super::local_energy;

/// Correlated energy estimates for two trial states.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorrelatedEnergy {
    /// Reference energy `E_A` on the sampled configurations.
    pub reference: f64,
    /// Reweighted target energy `E_B`.
    pub target: f64,
    /// `E_B - E_A`.
    pub difference: f64,
    /// Batch-means standard error of `difference`.
    pub difference_stderr: f64,
    /// Kish effective sample size of the reweighting.
    pub effective_samples: f64,
}

/// Estimate `E_B - E_A` on configurations drawn from `|psi_A|^2`.
pub fn correlated_energy<A, B>(
    reference: &A,
    target: &B,
    hamiltonian: &ContinuumHamiltonian,
    configurations: &[Positions],
) -> Result<CorrelatedEnergy, VariationalError>
where
    A: WaveFunction<Config = Positions>,
    B: WaveFunction<Config = Positions>,
{
    if configurations.len() < 2 {
        return Err(VariationalError::invalid(
            "configurations",
            "at least two configurations are required",
        ));
    }
    let mut grad = GradBuffer::new(configurations[0].n_particles());
    let mut weights = Vec::with_capacity(configurations.len());
    let mut reference_energies = Vec::with_capacity(configurations.len());
    let mut target_energies = Vec::with_capacity(configurations.len());
    for configuration in configurations {
        let log_reference = reference.log_psi(configuration);
        let log_target = target.log_psi(configuration);
        if !log_reference.is_finite() || !log_target.is_finite() {
            continue;
        }
        let weight = (2.0 * (log_target - log_reference)).exp();
        if !weight.is_finite() || weight <= 0.0 {
            continue;
        }
        let reference_energy = local_energy(reference, hamiltonian, configuration, &mut grad).value;
        let target_energy = local_energy(target, hamiltonian, configuration, &mut grad).value;
        if !reference_energy.is_finite() || !target_energy.is_finite() {
            continue;
        }
        weights.push(weight);
        reference_energies.push(reference_energy);
        target_energies.push(target_energy);
    }
    let samples = weights.len();
    if samples < 2 {
        return Err(VariationalError::invalid(
            "configurations",
            "fewer than two finite, nonzero-weight samples",
        ));
    }

    let mut batch_differences = Vec::new();
    let batches = 16.min(samples);
    for batch in 0..batches {
        let start = batch * samples / batches;
        let end = (batch + 1) * samples / batches;
        if end <= start {
            continue;
        }
        let weight_sum: f64 = weights[start..end].iter().sum();
        if weight_sum <= 0.0 {
            continue;
        }
        let target_mean: f64 = weights[start..end]
            .iter()
            .zip(&target_energies[start..end])
            .map(|(weight, energy)| weight * energy)
            .sum::<f64>()
            / weight_sum;
        let reference_mean: f64 =
            reference_energies[start..end].iter().sum::<f64>() / (end - start) as f64;
        batch_differences.push(target_mean - reference_mean);
    }
    let batch_count = batch_differences.len();
    if batch_count < 2 {
        return Err(VariationalError::invalid(
            "configurations",
            "not enough non-empty batches",
        ));
    }
    let mean_difference = batch_differences.iter().sum::<f64>() / batch_count as f64;
    let variance = batch_differences
        .iter()
        .map(|difference| (difference - mean_difference).powi(2))
        .sum::<f64>()
        / (batch_count - 1) as f64;
    let difference_stderr = (variance / batch_count as f64).sqrt();

    let weight_sum: f64 = weights.iter().sum();
    let reference = reference_energies.iter().sum::<f64>() / samples as f64;
    let target = weights
        .iter()
        .zip(&target_energies)
        .map(|(weight, energy)| weight * energy)
        .sum::<f64>()
        / weight_sum;
    let weight_squared: f64 = weights.iter().map(|weight| weight * weight).sum();
    let effective_samples = weight_sum * weight_sum / weight_squared;
    Ok(CorrelatedEnergy {
        reference,
        target,
        difference: target - reference,
        difference_stderr,
        effective_samples,
    })
}
