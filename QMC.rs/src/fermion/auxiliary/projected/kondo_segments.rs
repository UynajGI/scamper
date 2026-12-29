use super::{FieldError, ProjectedChain, RngExt, Sector, Xoshiro256PlusPlus};

impl ProjectedChain {
    /// Kondo only. In `step` and Carlo sweeps, use the original refresh
    /// with probability 3/4 and a periodic single-site sign flip with 1/4.
    /// Select before collecting bins, exclusively of other update modes.
    pub fn with_kondo_segments(mut self) -> Result<Self, FieldError> {
        self.check_bath_selection()?;
        if !matches!(self.model.sector, Sector::Kondo { .. }) {
            return Err(FieldError::Invalid);
        }
        self.kondo_segments = true;
        Ok(self)
    }

    pub(super) fn kondo_segment_step(
        &mut self,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<bool, FieldError> {
        let mut trial = self.fields.clone();
        let n = trial.len();
        let start = rng.random_range(0..n);
        let len = rng.random_range(1..=self.model.base.slices());
        // Each fixed mask is an involution, including wraps and zero fields.
        for j in 0..len {
            trial[(start + j * self.model.base.site_count()) % n] *= -1;
        }
        let (trace, scale) = self.model.scaled_trace(&trial)?;
        // Match the probe's grouping and draw even for unchanged paths.
        let delta = trace.weight.abs().ln() + scale - self.log_abs_weight();
        if rng.random::<f64>().ln() < delta {
            self.fields = trial;
            self.trace = trace;
            self.scale = scale;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}
