//! Small-system real, two-flavour auxiliary-field DQMC. Each proposal rebuilds
//! the stabilized products. Fields are slice-major unless the model says otherwise.
//! The Markov chain samples absolute weights. Divide signed observables by the
//! mean sign with a joint error analysis before interpreting them.

use super::dqmc::{StabilizedDqmcConfiguration, StabilizedSpin};
use super::stabilization::LogScaleProduct;
use crate::capabilities::determinant::MatrixError;
mod mc;
use nalgebra::DMatrix;
use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;

mod models;
mod projected;
pub use models::*;
pub use projected::{ProjectedChain, ProjectedModel, ProjectedTrace};

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum FieldError {
    #[error("invalid auxiliary model, fields or time index")]
    Invalid,
    #[error("singular or nonfinite auxiliary-field product")]
    Numerical,
    #[error("incompatible auxiliary-field checkpoint")]
    Checkpoint,
}
impl From<MatrixError> for FieldError {
    fn from(_: MatrixError) -> Self {
        Self::Numerical
    }
}

/// An external model supplies the non-fermionic action and ordered spin blocks.
/// `action` must validate field shape and domain before any slice is requested.
pub trait AuxiliaryModel {
    fn sites(&self) -> usize;
    fn steps(&self) -> usize;
    fn action(&self, fields: &[f64]) -> Result<f64, FieldError>;
    /// Called with validated fields and `l < steps()`.
    fn blocks(&self, fields: &[f64], l: usize) -> [DMatrix<f64>; 2];
    /// Mutate a scratch copy and return log q(old|new) - log q(new|old).
    fn propose(&self, fields: &mut [f64], rng: &mut Xoshiro256PlusPlus) -> f64;
    /// Stable model identity including geometry, couplings and proposal convention.
    fn identity(&self) -> String;
}

#[derive(Debug, Clone)]
pub struct Configuration {
    pub spins: StabilizedDqmcConfiguration,
    pub sign: f64,
    /// Includes the classical action. Field-independent constants are omitted.
    pub log_abs_weight: f64,
}

fn validate<M: AuxiliaryModel>(model: &M, x: &[f64]) -> Result<f64, FieldError> {
    if model.sites() == 0 || model.steps() == 0 || !x.iter().all(|v| v.is_finite()) {
        return Err(FieldError::Invalid);
    }
    let a = model.action(x)?;
    if !a.is_finite() {
        return Err(FieldError::Numerical);
    }
    Ok(a)
}

// For a time cut, start with J=[0 I; -I 0] and left multiply by
// diag(suffix,prefix). The lower left block of (I+diag(S,P)J)^-1
// is P(I+SP)^-1. This avoids multiplying an exponentially large prefix by G.
fn solve<M: AuxiliaryModel>(
    model: &M,
    x: &[f64],
    cut: Option<usize>,
) -> Result<StabilizedDqmcConfiguration, FieldError> {
    let n = model.sites();
    let size = if cut.is_some() { 2 * n } else { n };
    let mut products = [LogScaleProduct::new(size), LogScaleProduct::new(size)];
    if cut.is_some() {
        let mut j = DMatrix::zeros(size, size);
        for i in 0..n {
            j[(i, n + i)] = 1.;
            j[(n + i, i)] = -1.;
        }
        for p in &mut products {
            p.push(&j)?;
        }
    }
    for l in 0..model.steps() {
        let [up, down] = model.blocks(x, l);
        for (p, b) in products.iter_mut().zip([up, down]) {
            if b.shape() != (n, n) || !b.iter().all(|v| v.is_finite()) {
                return Err(FieldError::Numerical);
            }
            if let Some(k) = cut {
                let i = if l < k { n } else { 0 };
                let mut block = DMatrix::identity(size, size);
                block.view_mut((i, i), (n, n)).copy_from(&b);
                p.push(&block)?;
            } else {
                p.push(&b)?;
            }
        }
    }
    let finish = |p: LogScaleProduct| {
        let (green, sign, log_abs_det) = p.equal_time()?;
        if !log_abs_det.is_finite()
            || sign.abs() != 1.
            || !green.data().iter().all(|v| v.is_finite())
        {
            return Err(FieldError::Numerical);
        }
        Ok(StabilizedSpin {
            green,
            sign,
            log_abs_det,
        })
    };
    let [a, b] = products;
    Ok(StabilizedDqmcConfiguration {
        up: finish(a)?,
        down: finish(b)?,
    })
}

pub fn evaluate<M: AuxiliaryModel>(model: &M, x: &[f64]) -> Result<Configuration, FieldError> {
    let action = validate(model, x)?;
    let spins = solve(model, x, None)?;
    let (sign, log) = spins.sign_and_log_abs_weight();
    let log_abs_weight = log - action;
    if !log_abs_weight.is_finite() {
        return Err(FieldError::Numerical);
    }
    Ok(Configuration {
        spins,
        sign,
        log_abs_weight,
    })
}

/// Spin up/down <c_i(k dt) c†_j(0)> without a leading minus, including
/// 0+ and β−. The two endpoint matrices sum to the identity per spin.
pub fn displaced<M: AuxiliaryModel>(
    model: &M,
    x: &[f64],
    k: usize,
) -> Result<[DMatrix<f64>; 2], FieldError> {
    validate(model, x)?;
    if k > model.steps() {
        return Err(FieldError::Invalid);
    }
    let g = solve(model, x, Some(k))?;
    let n = model.sites();
    Ok([g.up, g.down].map(|s| DMatrix::from_fn(n, n, |i, j| s.green[(n + i, j)])))
}

/// One Carlo sweep makes `attempts` Metropolis proposals with replacement.
pub struct FieldSampler<M> {
    model: M,
    fields: Vec<f64>,
    config: Configuration,
    attempts: usize,
    error: Option<FieldError>,
}
impl<M: AuxiliaryModel> FieldSampler<M> {
    pub fn new(model: M, fields: Vec<f64>, attempts: usize) -> Result<Self, FieldError> {
        if attempts == 0 {
            return Err(FieldError::Invalid);
        }
        let config = evaluate(&model, &fields)?;
        Ok(Self {
            model,
            fields,
            config,
            attempts,
            error: None,
        })
    }
    pub fn fields(&self) -> &[f64] {
        &self.fields
    }
    pub fn model(&self) -> &M {
        &self.model
    }
    pub fn configuration(&self) -> &Configuration {
        &self.config
    }
    pub fn status(&self) -> Result<(), FieldError> {
        self.error.clone().map_or(Ok(()), Err)
    }
    pub fn step(&mut self, rng: &mut Xoshiro256PlusPlus) -> Result<bool, FieldError> {
        self.status()?;
        let mut trial = self.fields.clone();
        let correction = self.model.propose(&mut trial, rng);
        let next = evaluate(&self.model, &trial)?;
        let ratio = next.log_abs_weight - self.config.log_abs_weight + correction;
        if !ratio.is_finite() {
            return Err(FieldError::Numerical);
        }
        let accept = rng.random::<f64>().ln() < ratio;
        if accept {
            self.fields = trial;
            self.config = next;
        }
        Ok(accept)
    }
    /// Model state only. Save the Carlo context (including RNG) alongside it.
    pub fn checkpoint(&self) -> Result<serde_json::Value, FieldError> {
        self.status()?;
        let bits: Vec<_> = self.fields.iter().map(|x| x.to_bits()).collect();
        Ok(serde_json::json!([
            1,
            self.model.identity(),
            self.attempts,
            bits
        ]))
    }
    pub fn restore(&mut self, value: serde_json::Value) -> Result<(), FieldError> {
        let (version, id, attempts, bits): (u32, String, usize, Vec<u64>) =
            serde_json::from_value(value).map_err(|_| FieldError::Checkpoint)?;
        if version != 1 || id != self.model.identity() || attempts != self.attempts {
            return Err(FieldError::Checkpoint);
        }
        let fields: Vec<_> = bits.into_iter().map(f64::from_bits).collect();
        let config = evaluate(&self.model, &fields)?;
        self.config = config;
        self.fields = fields;
        self.error = None;
        Ok(())
    }
}
