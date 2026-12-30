//! Precision stopping for one scalar observed once per production sweep.
//! Each row contains simultaneous draws from independent streams for one target.
//! Repeated looks do not provide a calibrated confidence interval.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};

use super::{chains, series};
use crate::{
    AdaptiveRunControl, Backend, CarloError, Context, FromParams, MonteCarlo, Params, Results,
    RunDecision, RunPhase, Scheduler,
};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Target {
    Absolute(f64),
    /// At or below `near_zero` in magnitude, use only `absolute`.
    Relative {
        fraction: f64,
        near_zero: f64,
        absolute: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Config {
    /// Identity of the original task, including the observable and target.
    pub parent: String,
    /// Ordered, distinct independent stream identifiers. Replicas are not chains.
    pub streams: Vec<u64>,
    pub warmup: usize,
    pub target: Target,
    /// All counts are per chain. Warmup is excluded from the budget.
    pub min_samples: usize,
    /// Series ESS for one chain, rank-normalized bulk ESS for several.
    pub min_ess: Option<f64>,
    /// Both split and folded R-hat must pass. Unavailable for one chain.
    pub max_rhat: Option<f64>,
    pub interval: usize,
    pub budget: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Reason {
    Precision,
    Budget,
    User,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Check {
    pub samples: usize,
    pub mean: f64,
    pub limit: f64,
    pub stderr: Option<f64>,
    pub ess: Option<f64>,
    pub rhat: Option<f64>,
    pub unavailable: Option<String>,
}

/// Separate, serializable proposal. The original budget and observations stay intact.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Refinement {
    pub child: String,
    pub parent_config: Config,
    pub evidence: Check,
    pub reason: Reason,
    pub additional_sweeps: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(&'static str),
    #[error(transparent)]
    Encoding(#[from] serde_json::Error),
    #[error(transparent)]
    Runtime(#[from] CarloError),
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Record {
    version: u32,
    config: Config,
    warmed: usize,
    chains: Vec<Vec<f64>>,
    checks: Vec<Check>,
    reason: Option<Reason>,
    failure: Option<String>,
}

#[derive(Debug)]
pub struct State(Record);

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

impl State {
    pub fn new(config: Config) -> Result<Self, Error> {
        let count = config.streams.len();
        if config.parent.trim().is_empty()
            || count == 0
            || config.streams.iter().collect::<HashSet<_>>().len() != count
        {
            return Err(Error::Invalid("expected a parent and distinct streams"));
        }
        let valid = match config.target {
            Target::Absolute(x) => positive(x),
            Target::Relative {
                fraction,
                near_zero,
                absolute,
            } => positive(fraction) && positive(near_zero) && positive(absolute),
        };
        if !valid
            || config.min_samples == 0
            || config.interval == 0
            || config.budget == 0
            || config.min_ess.is_some_and(|x| !positive(x))
            || config.max_rhat.is_some_and(|x| !x.is_finite() || x < 1.0)
        {
            return Err(Error::Invalid(
                "invalid target, counts or diagnostic thresholds",
            ));
        }
        Ok(Self(Record {
            version: 1,
            config,
            warmed: 0,
            chains: vec![Vec::new(); count],
            checks: Vec::new(),
            reason: None,
            failure: None,
        }))
    }

    pub fn samples(&self) -> usize {
        self.0.chains[0].len()
    }

    pub fn checks(&self) -> &[Check] {
        &self.0.checks
    }

    pub fn reason(&self) -> Option<Reason> {
        self.0.reason
    }

    pub fn failure(&self) -> Option<&str> {
        self.0.failure.as_deref()
    }

    fn fail(&mut self, error: &Error) {
        self.0.reason = Some(Reason::Failed);
        self.0.failure = Some(error.to_string());
    }

    fn evaluate(&self) -> Result<Check, Error> {
        let cfg = &self.0.config;
        let samples = self.samples();
        let count = self.0.chains.len() as f64;
        let mut mean = 0.0;
        let mut stderr = 0.0_f64;
        let mut ess = None;
        let mut rhat = None;
        let mut unavailable = None;
        for (i, chain) in self.0.chains.iter().enumerate() {
            mean += chain.iter().sum::<f64>() / samples as f64 / count;
            match series::diagnose(chain, None) {
                Ok(d) => {
                    // Independent chain means have additive variances.
                    stderr = stderr.hypot(d.stderr / count);
                    if count == 1.0 {
                        ess = Some(d.ess);
                    }
                }
                Err(series::SeriesError::Numerical) => {
                    return Err(Error::Invalid("series overflow"))
                }
                Err(e) => unavailable = Some(format!("chain {i}: {e}")),
            }
        }
        let stderr = unavailable.is_none().then_some(stderr);
        if count > 1.0 {
            match chains::diagnose(&self.0.chains) {
                Ok(d) => {
                    if !positive(d.split_rhat) || !positive(d.folded_rhat) || !positive(d.bulk_ess)
                    {
                        return Err(Error::Invalid("invalid chain diagnostics"));
                    }
                    rhat = Some(d.split_rhat.max(d.folded_rhat));
                    ess = Some(d.bulk_ess);
                }
                Err(chains::ChainError::Numerical) => return Err(Error::Invalid("chain overflow")),
                Err(e) => unavailable = Some(e.to_string()),
            }
        } else if cfg.max_rhat.is_some() {
            unavailable = Some("R-hat requires independent chains".into());
        }
        let limit = match cfg.target {
            Target::Absolute(x) => x,
            Target::Relative {
                fraction,
                near_zero,
                absolute,
            } => {
                if mean.abs() <= near_zero {
                    absolute
                } else {
                    fraction * mean.abs()
                }
            }
        };
        if !mean.is_finite() || !positive(limit) || stderr.is_some_and(|x| !positive(x)) {
            return Err(Error::Invalid(
                "unrepresentable mean, limit or standard error",
            ));
        }
        Ok(Check {
            samples,
            mean,
            limit,
            stderr,
            ess,
            rhat,
            unavailable,
        })
    }

    /// Feed a synchronized production row. A final look is made at the budget
    /// even off cadence. Precision takes precedence on that final look.
    pub fn push(&mut self, row: &[f64]) -> Result<(), Error> {
        if self.reason().is_some() || self.0.warmed != self.0.config.warmup {
            return Err(Error::Invalid("not in active production"));
        }
        if row.len() != self.0.chains.len() || row.iter().any(|x| !x.is_finite()) {
            let error = Error::Invalid("missing or nonfinite draw");
            self.fail(&error);
            return Err(error);
        }
        for (chain, &x) in self.0.chains.iter_mut().zip(row) {
            chain.push(x);
        }
        let cfg = &self.0.config;
        let n = self.samples();
        if n == cfg.budget || n.is_multiple_of(cfg.interval) {
            let check = match self.evaluate() {
                Ok(check) => check,
                Err(e) => {
                    self.fail(&e);
                    return Err(e);
                }
            };
            let reached = n >= cfg.min_samples
                && check.stderr.is_some_and(|x| x <= check.limit)
                && cfg
                    .min_ess
                    .is_none_or(|min| check.ess.is_some_and(|x| x >= min))
                && cfg
                    .max_rhat
                    .is_none_or(|max| check.rhat.is_some_and(|x| x <= max));
            self.0.checks.push(check);
            if reached {
                self.0.reason = Some(Reason::Precision);
            } else if n == cfg.budget {
                self.0.reason = Some(Reason::Budget);
            }
        }
        Ok(())
    }

    /// Recommend one more interval for a new task. No extrapolation of ESS.
    pub fn refinement(&self, child: &str) -> Result<Refinement, Error> {
        if self.reason() != Some(Reason::Budget)
            || child.trim().is_empty()
            || child.trim() == self.0.config.parent.trim()
        {
            return Err(Error::Invalid(
                "expected exhausted budget and distinct child",
            ));
        }
        Ok(Refinement {
            child: child.into(),
            parent_config: self.0.config.clone(),
            evidence: self
                .0
                .checks
                .last()
                .ok_or(Error::Invalid("missing check"))?
                .clone(),
            reason: Reason::Budget,
            additional_sweeps: self.0.config.interval,
        })
    }

    /// Store alongside the corresponding model, context and RNG checkpoint.
    pub fn save(&self) -> Result<Vec<u8>, Error> {
        Ok(serde_json::to_vec(&self.0)?)
    }

    /// Replay decisions against the requested task before accepting a checkpoint.
    pub fn restore(config: &Config, bytes: &[u8]) -> Result<Self, Error> {
        let saved: Record = serde_json::from_slice(bytes)?;
        let mut state = Self::new(config.clone())?;
        if saved.version != 1
            || saved.config != *config
            || saved.warmed > config.warmup
            || saved.chains.len() != config.streams.len()
            || saved
                .chains
                .iter()
                .any(|c| c.len() != saved.chains[0].len())
        {
            return Err(Error::Invalid("incompatible precision checkpoint"));
        }
        state.0.warmed = saved.warmed;
        let mut row = Vec::with_capacity(saved.chains.len());
        for i in 0..saved.chains[0].len() {
            row.clear();
            row.extend(saved.chains.iter().map(|c| c[i]));
            if state.push(&row).is_err() && state.reason() != Some(Reason::Failed) {
                return Err(Error::Invalid("draw outside active production"));
            }
        }
        match saved.reason {
            Some(Reason::User)
                if state.reason().is_none() && (saved.warmed > 0 || state.samples() > 0) =>
            {
                state.0.reason = Some(Reason::User);
            }
            Some(Reason::Failed) if saved.failure.is_some() => {
                state.0.reason = Some(Reason::Failed);
                state.0.failure.clone_from(&saved.failure);
            }
            _ => {}
        }
        if state.0 != saved {
            return Err(Error::Invalid("inconsistent precision history"));
        }
        Ok(state)
    }

    /// Explicitly reopen only a manual interruption. Clear the stop flag
    /// before attaching the control to the restored model.
    pub fn resume_user(&mut self) -> Result<(), Error> {
        if self.reason() != Some(Reason::User) {
            return Err(Error::Invalid("expected a user interruption"));
        }
        self.0.reason = None;
        Ok(())
    }

    /// Attach to an active model at the same sweep boundary. The caller must
    /// restore the model, context and RNG separately when resuming.
    pub fn control<'a, M: MonteCarlo, F: FnMut(&M) -> Vec<f64>>(
        &'a mut self,
        stop: &'a AtomicBool,
        observe: F,
    ) -> Result<Control<'a, F>, Error> {
        if self.reason().is_some() {
            return Err(Error::Invalid("already stopped"));
        }
        Ok(Control {
            state: self,
            stop,
            observe,
        })
    }

    /// Fresh run only. The scheduler initializes a new model and random stream.
    pub fn run<M: FromParams, B: Backend>(
        &mut self,
        scheduler: &Scheduler<B>,
        params: &Params,
        stop: &AtomicBool,
        observe: impl FnMut(&M) -> Vec<f64>,
    ) -> Result<Results, Error> {
        if self.samples() != 0 || self.0.warmed != 0 {
            return Err(Error::Invalid("fresh model cannot continue a checkpoint"));
        }
        let control = self.control::<M, _>(stop, observe)?;
        match scheduler.run_controlled::<M, _>(params, control) {
            Err(e) => {
                let error = Error::Runtime(e);
                self.fail(&error);
                Err(error)
            }
            Ok(_) if self.failure().is_some() => Err(Error::Invalid("precision control failed")),
            Ok(results) => Ok(results),
        }
    }
}

pub struct Control<'a, F> {
    state: &'a mut State,
    stop: &'a AtomicBool,
    observe: F,
}

impl<M: MonteCarlo, F: FnMut(&M) -> Vec<f64>> AdaptiveRunControl<M> for Control<'_, F> {
    fn initial_phase(&self) -> RunPhase {
        if self.state.0.warmed < self.state.0.config.warmup {
            RunPhase::Thermalization
        } else {
            RunPhase::Measurement
        }
    }

    fn after_sweep(&mut self, mc: &M, ctx: &Context<M::Rng>) -> RunDecision {
        if self.state.reason().is_some() {
            return RunDecision::Stop;
        }
        let completed = self.state.0.warmed as u64 + self.state.samples() as u64;
        if ctx.sweep_count().checked_sub(1) != Some(completed)
            || ctx.phase() != <Self as AdaptiveRunControl<M>>::initial_phase(self)
        {
            self.state
                .fail(&Error::Invalid("unexpected sweep count or phase"));
            return RunDecision::Stop;
        }
        let next = if ctx.phase() == RunPhase::Thermalization {
            self.state.0.warmed += 1;
            if self.state.0.warmed == self.state.0.config.warmup {
                RunDecision::BeginProduction
            } else {
                RunDecision::ContinueAdaptation
            }
        } else {
            if self.state.push(&(self.observe)(mc)).is_err() {
                return RunDecision::Stop;
            }
            RunDecision::ContinueProduction
        };
        if self.state.reason().is_none() && self.stop.load(Ordering::Acquire) {
            self.state.0.reason = Some(Reason::User);
        }
        if self.state.reason().is_some() {
            RunDecision::Stop
        } else {
            next
        }
    }
}
