use super::{FieldError, ProjectedChain, ProjectedModel, Sector, Xoshiro256PlusPlus};
use rand::RngExt;

#[derive(Clone, Copy)]
pub(super) struct AtomicHeatBath {
    components: [f64; 5],
    slices: [[f64; 3]; 5],
    log_double: f64,
    pub(super) omit_double: bool,
    pub(super) bridge: bool,
}

fn normalize<const N: usize>(weights: [f64; N]) -> [f64; N] {
    let total = weights.iter().sum::<f64>();
    weights.map(|w| w / total)
}

fn draw(weights: &[f64], rng: &mut Xoshiro256PlusPlus) -> usize {
    let mut r = rng.random::<f64>();
    for (i, &weight) in weights.iter().enumerate() {
        if r < weight {
            return i;
        }
        r -= weight;
    }
    weights.len() - 1
}

impl AtomicHeatBath {
    pub(super) fn new(model: &ProjectedModel) -> Result<Self, FieldError> {
        let Sector::Kondo {
            u,
            probability: p,
            cosh,
            ..
        } = model.sector
        else {
            return Err(FieldError::Invalid);
        };
        if !model.is_atomic_kondo() {
            return Err(FieldError::Invalid);
        }
        // Expand (2 cosh(a S/2))^4 / 2. Each tilted slice sums to exp(u m²).
        // Divide the five masses by exp(3h) before normalizing, h = beta J/4.
        let h = model.base.slices() as f64 * u;
        let triplet = 3. * (-4. * h).exp();
        let single = 2. * (-3. * h).exp();
        let components = normalize([0.5, single, triplet, single, 0.5]);
        let log_double = std::f64::consts::LN_2 - 3. * h - (2. * single + triplet).ln_1p();
        let a = cosh.acosh();
        let slices = [-2., -1., 0., 1., 2.].map(|m| {
            let tilt = a * m;
            let shift = tilt.abs();
            normalize([
                p / 2. * (-tilt - shift).exp(),
                (1. - p) * (-shift).exp(),
                p / 2. * (tilt - shift).exp(),
            ])
        });
        Ok(Self {
            components,
            bridge: false,
            slices,
            log_double,
            // Guard q = exp(-a |S|) in atomic_kondo for the entire ensemble.
            omit_double: log_double.min(-a * model.base.slices() as f64) < f64::MIN_POSITIVE.ln(),
        })
    }
}

impl ProjectedChain {
    pub(super) fn is_bridge(&self) -> bool {
        self.heat_bath.is_some_and(|b| b.bridge)
    }

    /// Pass pooled AtomicBridgeNumerator and AtomicBridgeDenominator to each jackknife replicate.
    pub fn bridge_log_double(&self, numerator: f64, denominator: f64) -> Result<f64, FieldError> {
        let Sector::Kondo { u, .. } = self.model.sector else {
            return Err(FieldError::Invalid);
        };
        if !self.is_bridge()
            || ![numerator, denominator]
                .iter()
                .all(|&x| x.is_finite() && x > 0.)
        {
            return Err(FieldError::Invalid);
        }
        Ok(numerator.ln() - denominator.ln() - 3. * (u * self.model.base.slices() as f64))
    }

    pub(super) fn bridge_weights(&self) -> Result<[f64; 2], FieldError> {
        let Sector::Kondo { u, cosh, .. } = self.model.sector else {
            return Err(FieldError::Invalid);
        };
        let h = u * self.model.base.slices() as f64;
        let a = cosh.acosh();
        let n = self.model.base.site_count();
        let mut sums = [0_i64; 8];
        for row in self.fields.chunks_exact(n) {
            for (sum, &field) in sums.iter_mut().zip(row) {
                *sum += i64::from(field);
            }
        }
        let mut weights = [0.; 2];
        for &s in &sums[..n] {
            let z = a * (s as f64).abs();
            // Mix the four normalized tilts separately per atom to avoid products of rare weights.
            let single = z - h;
            let pair = 2. * z - 4. * h;
            let peak = single.max(pair);
            let first = (single - peak).exp() * (1. + (-2. * z).exp());
            let second = (pair - peak).exp() * (1. + (-4. * z).exp());
            let mix = (first + second) / 4.;
            weights[0] += first / mix;
            weights[1] += 0.5 * (pair - peak).exp() * (1. + (-z).exp()).powi(4) / mix;
        }
        if weights.iter().any(|v| !v.is_finite()) {
            return Err(FieldError::Numerical);
        }
        Ok(weights.map(|w| w / n as f64))
    }

    /// Exact equilibrium ln D per atom, including when D underflows in a trace.
    pub fn atomic_log_double(&self) -> Result<f64, FieldError> {
        Ok(AtomicHeatBath::new(&self.model)?.log_double)
    }

    /// Draw an independent full path for zero hopping and mu=0 Kondo atoms.
    /// Every draw is accepted, including a repeat of the previous path.
    /// A zero path double occupancy can be underflow. Use `atomic_log_double`
    /// for the equilibrium value, especially when rare paths dominate the mean.
    pub fn atomic_heat_bath_step(
        &mut self,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<bool, FieldError> {
        if self.is_bridge() || self.kondo_segments {
            return Err(FieldError::Invalid);
        }
        self.draw_atomic(rng)
    }

    pub(super) fn draw_atomic(&mut self, rng: &mut Xoshiro256PlusPlus) -> Result<bool, FieldError> {
        self.status()?;
        let bath = match self.heat_bath {
            Some(bath) => bath,
            None => AtomicHeatBath::new(&self.model)?,
        };
        let sites = self.model.base.site_count();
        let mut fields = vec![0; self.fields.len()];
        for site in 0..sites {
            let component = if bath.bridge {
                [0, 1, 3, 4][rng.random_range(0..4usize)]
            } else {
                draw(&bath.components, rng)
            };
            let probabilities = &bath.slices[component];
            for s in fields[site..].iter_mut().step_by(sites) {
                *s = draw(probabilities, rng) as i8 - 1;
            }
        }
        let (trace, scale) = self.model.scaled_trace(&fields)?;
        self.fields = fields;
        self.trace = trace;
        self.scale = scale;
        Ok(true)
    }
}
