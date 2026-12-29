//! Quantum Wang–Landau on expansion orders 0..=M. See ALPS qwl_sse.h:329–419.
use super::{SseBondMatrixSampler, SseDiagnostics, SseSettings};
use crate::lattice::{LatticeQmcError, LocalHilbertSpace, PositiveOperatorModel};
use rand::Rng;

pub(super) struct OrderBias {
    log_g: Vec<f64>,
    histogram: Vec<u64>,
    log_f: f64,
}
impl OrderBias {
    pub(super) fn ratio(&self, n: usize, proposed: usize, log_ratio: f64) -> f64 {
        (log_ratio + (self.log_g[n] - self.log_g[proposed])).exp()
    }
    pub(super) fn visit(&mut self, n: usize) {
        self.histogram[n] += 1;
        self.log_g[n] += self.log_f;
    }
    fn flat(&self) -> bool {
        let mean = self.histogram.iter().sum::<u64>() as f64 / self.histogram.len() as f64;
        self.histogram
            .iter()
            .all(|&h| h >= 32 && h as f64 >= 0.8 * mean)
    }
}

/// A truncated series for `exp(β C) Z(β)`, where `C` is the model shift.
/// The last order is a deliberate window boundary, not a convergence claim.
#[derive(Debug)]
pub struct WangLandauSeries {
    /// `ln(Tr[(C I-H)^n]/n!)`, anchored at the full product-space dimension.
    pub log_coefficients: Vec<f64>,
    /// Visits per order during frozen-bias production only.
    pub visits: Vec<u64>,
    /// Number of adaptive sweeps before freezing the bias.
    pub training_sweeps: usize,
    /// Diagnostics including training. Visits to the cutoff are expected here.
    pub diagnostics: SseDiagnostics,
}

/// Fit a flat order histogram at β=1, then correct the fitted weights using
/// a frozen run. Each stage requires every bin to reach 80% of the mean and
/// at least 32 visits. Halve log(f) from 1 after each of 16 stages. Returns
/// an error if training exceeds its budget or production misses any order.
/// Requires a positive diagonal seed for every order and an ergodic catalog.
pub fn wang_landau<M: PositiveOperatorModel, R: Rng + ?Sized>(
    model: M,
    settings: SseSettings,
    max_training_sweeps: usize,
    production_sweeps: usize,
    rng: &mut R,
) -> Result<WangLandauSeries, LatticeQmcError> {
    if production_sweeps == 0 || max_training_sweeps == 0 || model.terms().is_empty() {
        return Err(LatticeQmcError::parameter(
            "wang_landau",
            "positive budgets and nonempty operator catalog required",
        ));
    }
    let log_dim = (0..model.graph().site_count())
        .map(|site| (model.space().dimension(site) as f64).ln())
        .sum::<f64>();
    let mut sampler = SseBondMatrixSampler::new(model, 1., settings, rng)?;
    let mut bias = OrderBias {
        log_g: vec![0.; settings.cutoff + 1],
        histogram: vec![0; settings.cutoff + 1],
        log_f: 1.,
    };
    let mut training_sweeps = 0;
    for stage in 0..16 {
        loop {
            if training_sweeps >= max_training_sweeps {
                return Err(LatticeQmcError::InvalidConfiguration(format!(
                    "Wang-Landau training budget exhausted at stage {stage}"
                )));
            }
            sampler.sweep_with_bias(rng, Some(&mut bias));
            training_sweeps += 1;
            if bias.flat() {
                break;
            }
        }
        bias.histogram.fill(0);
        bias.log_f *= 0.5;
    }
    bias.log_f = 0.;
    for _ in 0..production_sweeps {
        sampler.sweep_with_bias(rng, Some(&mut bias));
    }
    if bias.histogram.contains(&0) {
        return Err(LatticeQmcError::InvalidConfiguration(
            "Wang-Landau production did not cover every order".into(),
        ));
    }
    let log_coefficients = bias
        .log_g
        .iter()
        .zip(&bias.histogram)
        .map(|(&g, &h)| log_dim + (g - bias.log_g[0]) + (h as f64 / bias.histogram[0] as f64).ln())
        .collect();
    Ok(WangLandauSeries {
        log_coefficients,
        visits: bias.histogram,
        training_sweeps,
        diagnostics: sampler.diagnostics(),
    })
}
