//! Diagonal estimators on the periodic SSE operator string.

use rand::{Rng, RngExt};

use crate::lattice::{
    BasisState, LatticeConfiguration, LatticeQmcError, PositiveOperatorModel, Vertex,
};

use super::SseConfiguration;

/// Scalar measurement on a sampled operator string.
///
/// Implement this trait to register a custom observable with the Carlo SSE
/// adapter. The view supplies the local basis interpretation and estimators
/// for diagonal observables at equal or shifted imaginary time.
pub trait SseObservable<M: PositiveOperatorModel>: Send + Sync {
    /// Stable Carlo observable name.
    fn name(&self) -> &'static str;
    /// One sample value in the observable's physical normalization.
    fn measure(&mut self, view: &SseMeasureView<'_, M>) -> Result<f64, LatticeQmcError>;

    /// Opt into strict Carlo checkpoints with a stable, versioned state format.
    /// Implement both state methods below. The default disables checkpoints
    /// even for zero-sized observers, since state can live outside the object.
    fn checkpoint_schema(&self) -> Option<&'static str> {
        None
    }

    /// Encode all state affecting future samples, including configuration.
    /// Explicitly stateless observers can return an empty vector.
    fn checkpoint_state(&self) -> Result<Vec<u8>, LatticeQmcError> {
        Err(LatticeQmcError::InvalidObservablePlan(format!(
            "SSE observable `{}` cannot save state",
            self.name()
        )))
    }

    /// Validate the payload and configuration and construct a replacement.
    /// Leave the current observer and any shared state untouched so a later
    /// error can reject the entire checkpoint without partial updates.
    fn restored(&self, _state: &[u8]) -> Result<Box<dyn SseObservable<M>>, LatticeQmcError> {
        Err(LatticeQmcError::InvalidObservablePlan(format!(
            "SSE observable `{}` cannot restore state",
            self.name()
        )))
    }
}

/// Read-only access to a model and one of its validated SSE configurations.
pub struct SseMeasureView<'a, M> {
    model: &'a M,
    configuration: &'a SseConfiguration,
}

impl<'a, M: PositiveOperatorModel> SseMeasureView<'a, M> {
    /// Construct a view after validating the string against the given model.
    pub fn new(model: &'a M, configuration: &'a SseConfiguration) -> Result<Self, LatticeQmcError> {
        configuration.validate(model)?;
        Ok(Self::from_sample(model, configuration))
    }

    pub(super) fn from_sample(model: &'a M, configuration: &'a SseConfiguration) -> Self {
        Self {
            model,
            configuration,
        }
    }

    /// Hamiltonian and local basis.
    pub fn model(&self) -> &'a M {
        self.model
    }

    /// Padded discrete operator string.
    pub fn configuration(&self) -> &'a SseConfiguration {
        self.configuration
    }

    /// Visit the product state after `k` nonidentity operators for `k=0..=n`.
    /// The last and first states coincide by trace closure.
    pub fn visit_slices(&self, mut visit: impl FnMut(usize, &[BasisState])) {
        let mut states = self.configuration.initial_states().to_vec();
        visit(0, &states);
        for (k, operator) in self.configuration.slots().iter().flatten().enumerate() {
            let term = self.model.term(operator.term);
            let vertex = term.kind(operator.kind);
            for (local, &site) in term.sites().iter().enumerate() {
                states[site] = vertex.state(2 * local + 1);
            }
            visit(k + 1, &states);
        }
    }

    /// Cyclic mean of a diagonal quantity over nonidentity slices. For an
    /// empty string this evaluates the initial state once.
    pub fn diagonal_mean(&self, mut observable: impl FnMut(&[BasisState]) -> f64) -> f64 {
        let count = self.configuration.order().max(1);
        let mut mean = 0.0;
        self.visit_slices(|k, states| {
            if k < count {
                mean += observable(states) / count as f64;
            }
        });
        mean
    }

    /// Estimate `⟨A(τ) B(0)⟩` with diagonal functions in the sampled basis.
    ///
    /// Conditional on order `n`, integrating the ordered event times gives a
    /// `Binomial(n, τ/β)` distribution for how many operators precede `τ`.
    /// The endpoints `τ=0` and `τ=β` both give the equal-time product.
    pub fn diagonal_time_correlation(
        &self,
        tau: f64,
        mut a: impl FnMut(&[BasisState]) -> f64,
        mut b: impl FnMut(&[BasisState]) -> f64,
    ) -> Result<f64, LatticeQmcError> {
        let beta = self.configuration.beta();
        if !tau.is_finite() || !(0.0..=beta).contains(&tau) {
            return Err(LatticeQmcError::parameter(
                "tau",
                format!("must be in [0, {beta}]"),
            ));
        }
        let initial = self.configuration.initial_states();
        let n = self.configuration.order();
        let p = tau / beta;
        if n == 0 || p == 0.0 || p == 1.0 {
            return Ok(a(initial) * b(initial));
        }

        let weights = relative_binomial_weights(n, p);
        let normalization = weights.iter().sum::<f64>();
        let mut interpolated = 0.0;
        self.visit_slices(|k, states| {
            if weights[k] > 0.0 {
                interpolated += (weights[k] / normalization) * a(states);
            }
        });
        Ok(interpolated * b(initial))
    }

    /// Sample the ordered imaginary times conditional on the SSE string for
    /// reuse by observables defined on `LatticeMeasureView`.
    pub fn sample_worldlines<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
    ) -> Result<LatticeConfiguration, LatticeQmcError> {
        let beta = self.configuration.beta();
        let mut times: Vec<_> = (0..self.configuration.order())
            .map(|_| (rng.random::<f64>() * beta).min(beta.next_down()))
            .collect();
        times.sort_unstable_by(f64::total_cmp);
        let mut worldlines = LatticeConfiguration::new(
            beta,
            self.configuration.initial_states().to_vec(),
            self.model,
        )?;
        worldlines.vertices_mut().extend(
            self.configuration
                .slots()
                .iter()
                .flatten()
                .zip(times)
                .map(|(operator, tau)| Vertex {
                    tau,
                    term: operator.term,
                    kind: operator.kind,
                }),
        );
        Ok(worldlines)
    }
}

/// Recurrence away from the mode keeps the largest relative weight equal to
/// one even when the probabilities at k=0 and k=n underflow.
fn relative_binomial_weights(n: usize, p: f64) -> Vec<f64> {
    let mode = (((n as f64 + 1.0) * p) as usize).min(n);
    let mut weights = vec![0.0; n + 1];
    weights[mode] = 1.0;
    let q = 1.0 - p;
    for k in (1..=mode).rev() {
        weights[k - 1] = weights[k] * ((k as f64 * q) / ((n - k + 1) as f64 * p));
    }
    for k in mode..n {
        weights[k + 1] = weights[k] * (((n - k) as f64 * p) / ((k + 1) as f64 * q));
    }
    weights
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_order_binomial_recurrence_keeps_both_normalization_and_mean() {
        let n = 2000;
        for p in [1.0e-8, 0.37, 1.0 - 1.0e-8] {
            let weights = relative_binomial_weights(n, p);
            let total = weights.iter().sum::<f64>();
            let mean = weights
                .iter()
                .enumerate()
                .map(|(k, w)| k as f64 * w / total)
                .sum::<f64>();
            assert!(total.is_finite());
            assert!((mean - n as f64 * p).abs() < 1.0e-10);
        }
    }
}
