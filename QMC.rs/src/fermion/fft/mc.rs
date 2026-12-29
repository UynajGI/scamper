use super::{CoupledWorldlineSampler, FftError, FieldUpdate, C64};
use carlo_rs::{Context, MonteCarlo};
use rand_xoshiro::Xoshiro256PlusPlus;

/// Ratio and complex standard error from independent, equally sized replica
/// means `[signed denominator, signed numerator]`. Never pass individual
/// correlated sweeps. This signal test cannot establish equilibration.
pub fn resolved_ratio(rows: &[[C64; 2]]) -> Option<(C64, f64)> {
    try_resolved_ratio(rows).ok()
}

/// Failure to resolve a signed ratio from independent replica means.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RatioError {
    #[error("at least two replicas required, got {count}")]
    TooFewReplicas { count: usize },
    #[error("non-finite denominator in replica {index}")]
    NonFiniteDenominator { index: usize },
    #[error("non-finite numerator in replica {index}")]
    NonFiniteNumerator { index: usize },
    #[error("non-finite denominator magnitude or standard error")]
    NonFiniteDenominatorStats,
    #[error("mean denominator magnitude at or below machine epsilon")]
    VanishingDenominator,
    #[error("mean denominator magnitude below three standard errors")]
    UnresolvedDenominator,
    #[error("non-finite ratio")]
    NonFiniteRatio,
    #[error("non-finite ratio standard error")]
    NonFiniteStandardError,
}

/// Compute [`resolved_ratio`] with diagnostics. Replica indices are zero-based.
///
/// # Errors
/// Returns [`RatioError`] for invalid inputs, an unresolved denominator or
/// non-finite statistics. A denominator exactly at three SE passes the noise test.
pub fn try_resolved_ratio(rows: &[[C64; 2]]) -> Result<(C64, f64), RatioError> {
    if rows.len() < 2 {
        return Err(RatioError::TooFewReplicas { count: rows.len() });
    }
    for (index, [den, num]) in rows.iter().enumerate() {
        if !den.re.is_finite() || !den.im.is_finite() {
            return Err(RatioError::NonFiniteDenominator { index });
        }
        if !num.re.is_finite() || !num.im.is_finite() {
            return Err(RatioError::NonFiniteNumerator { index });
        }
    }
    let n = rows.len() as f64;
    let mean = |i: usize| rows.iter().map(|x| x[i]).sum::<C64>().scale(n.recip());
    let d = mean(0);
    let se = |f: &dyn Fn(&[C64; 2]) -> C64| {
        rows.iter().map(f).fold(0.0_f64, |s, x| s.hypot(x.abs())) / (n * (n - 1.0)).sqrt()
    };
    let noise = se(&|x| x[0] - d);
    let magnitude = d.abs();
    if !magnitude.is_finite() || !noise.is_finite() {
        return Err(RatioError::NonFiniteDenominatorStats);
    }
    if magnitude <= f64::EPSILON {
        return Err(RatioError::VanishingDenominator);
    }
    if magnitude < 3.0 * noise {
        return Err(RatioError::UnresolvedDenominator);
    }
    let ratio = mean(1) / d;
    if !ratio.abs().is_finite() {
        return Err(RatioError::NonFiniteRatio);
    }
    let error = se(&|x| x[1] - ratio * x[0]) / magnitude;
    if !error.is_finite() {
        return Err(RatioError::NonFiniteStandardError);
    }
    Ok((ratio, error))
}

/// Carlo adapter for even interacting rings with Gibbs field updates.
/// Only raw complex means are recorded. Combine independent runs with
/// [`resolved_ratio`] before reporting either observable.
pub struct RingRun(CoupledWorldlineSampler);

impl RingRun {
    /// Validate the ring and the Hirsch spin estimator before running.
    pub fn new(sampler: CoupledWorldlineSampler) -> Result<Self, FftError> {
        let v = sampler.kernel.site_count();
        if sampler.kernel.grid().dims() != [v]
            || !v.is_multiple_of(2)
            || !matches!(sampler.field_update, FieldUpdate::Gibbs)
        {
            return Err(FftError::InvalidParameter {
                reason: "expected an even Gibbs ring".into(),
            });
        }
        sampler.spin_structure_factor_z(v / 2)?;
        Ok(Self(sampler))
    }

    /// Live state for diagnostics and replay checks.
    pub fn sampler(&self) -> &CoupledWorldlineSampler {
        &self.0
    }

    #[cfg(feature = "hdf5")]
    fn parameters(&self) -> Vec<u64> {
        let k = &self.0.kernel;
        let mut params = vec![
            k.site_count() as u64,
            k.slices() as u64,
            self.0.particles as u64,
            self.0.block_links.unwrap_or(0) as u64,
            k.hopping().to_bits(),
            k.interaction().to_bits(),
            k.chemical_potential().to_bits(),
            k.beta().to_bits(),
        ];
        // Keep the eight-word legacy encoding exclusive to the original measure.
        if k.support.is_some() {
            params.push(1);
        }
        params
    }
}

impl MonteCarlo for RingRun {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.0.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let s = &self.0;
        let pi = s.kernel.site_count() / 2;
        let d = s.configuration_weight().signed_phase();
        let step = (0..2)
            .map(|spin| {
                let h = s.momentum_histogram(spin);
                h[0] - h[pi]
            })
            .sum();
        let spin = s.spin_structure_factor_z(pi).expect("validated ring");
        for (key, value) in [
            ("fft_phase", d),
            ("fft_signed_step", d.scale(step)),
            ("fft_signed_szz", d.scale(spin)),
        ] {
            ctx.measure_complex(key, value.re, value.im);
        }
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some("qmc.fft.gibbs-ring.v1")
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, carlo_rs::CarloError> {
        let s = &self.0;
        serde_json::to_vec(&(
            self.parameters(),
            &s.fields,
            &s.momenta,
            &s.image,
            s.sweeps,
            s.phase_count,
            [s.phase_sum.re.to_bits(), s.phase_sum.im.to_bits()],
        ))
        .map_err(|e| carlo_rs::CarloError::CheckpointCorrupted {
            detail: e.to_string(),
        })
    }

    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), carlo_rs::CarloError> {
        type State = (
            Vec<u64>,
            Vec<i8>,
            Vec<Vec<usize>>,
            Vec<usize>,
            u64,
            u64,
            [u64; 2],
        );
        let bad = |detail| carlo_rs::CarloError::CheckpointCorrupted { detail };
        let (params, fields, paths, image, sweep, count, phase): State =
            serde_json::from_slice(bytes).map_err(|e| bad(e.to_string()))?;
        let sum = C64::new(f64::from_bits(phase[0]), f64::from_bits(phase[1]));
        if params != self.parameters()
            || count > sweep
            || (self.0.kernel.support.is_none() && sweep != count)
            || (count == 0 && sum.abs() != 0.)
            || !sum.abs().is_finite()
            || fields.iter().any(|&x| !matches!(x, -1 | 1))
        {
            return Err(bad("FFT parameter or state mismatch".into()));
        }
        self.0
            .set_configuration(&fields, &paths, &image)
            .map_err(|e| bad(e.to_string()))?;
        self.0.sweeps = sweep;
        self.0.phase_count = count;
        self.0.phase_sum = sum;
        Ok(())
    }
}
