use crate::diagnostics::{chains, series};
use crate::CarloError;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Goal {
    Fixed,
    Absolute {
        error: f64,
    },
    Relative {
        fraction: f64,
        near_zero: f64,
        absolute: f64,
    },
    Custom {
        version: String,
        parameters: Value,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Exploration,
    Confirmation,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    pub phase: Phase,
    pub goal: Goal,
    pub budget: u64,
    pub min_samples: u64,
    pub interval: u64,
    pub min_ess: Option<f64>,
    pub min_tail_ess: Option<f64>,
    pub max_rhat: Option<f64>,
    pub max_chains: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Evidence {
    pub point_id: String,
    pub observable: String,
    pub chains: u64,
    pub samples_per_chain: u64,
    pub mean: f64,
    pub stderr: Option<f64>,
    pub ess: Option<f64>,
    pub tail_ess: Option<f64>,
    pub tail_error: Option<String>,
    pub rhat: Option<f64>,
    pub diagnostic_error: Option<String>,
    pub sources: Value,
}

fn invalid(reason: &str) -> CarloError {
    CarloError::InvalidConfig {
        field: "allocation".into(),
        reason: reason.into(),
    }
}

impl Evidence {
    pub fn measure(
        point_id: String,
        observable: String,
        draws: &[Vec<f64>],
        sources: Value,
    ) -> Result<Self, CarloError> {
        let n = draws.first().map_or(0, Vec::len);
        if n == 0
            || draws
                .iter()
                .any(|xs| xs.len() != n || xs.iter().any(|x| !x.is_finite()))
        {
            return Err(invalid("expected finite complete equally long chains"));
        }
        let count = draws.len();
        let mean = draws
            .iter()
            .flatten()
            .map(|x| x / n as f64 / count as f64)
            .sum();
        let mut evidence = Self {
            point_id,
            observable,
            chains: count as u64,
            samples_per_chain: n as u64,
            mean,
            stderr: None,
            ess: None,
            tail_ess: None,
            tail_error: None,
            rhat: None,
            diagnostic_error: None,
            sources,
        };
        let estimates = draws
            .iter()
            .map(|xs| series::diagnose(xs, None))
            .collect::<Result<Vec<_>, _>>();
        match estimates {
            Ok(items) => {
                evidence.stderr =
                    Some(items.iter().fold(0.0_f64, |s, x| s.hypot(x.stderr)) / count as f64);
                if count == 1 {
                    evidence.ess = Some(items[0].ess);
                }
            }
            Err(e) => evidence.diagnostic_error = Some(e.to_string()),
        }
        if count > 1 {
            match chains::diagnose(draws) {
                Ok(d) => {
                    evidence.ess = Some(d.bulk_ess);
                    evidence.rhat = Some(d.split_rhat.max(d.folded_rhat));
                    evidence.tail_ess = d.tail_ess;
                    evidence.tail_error = d.tail_error.map(|e| format!("{e:?}"));
                }
                Err(e) => evidence.diagnostic_error = Some(e.to_string()),
            }
        }
        if evidence.tail_ess.is_none() && evidence.tail_error.is_none() {
            evidence.tail_error = Some(
                evidence
                    .diagnostic_error
                    .clone()
                    .unwrap_or_else(|| "multiple independent chains required".into()),
            );
        }
        Ok(evidence)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    Fixed,
    InsufficientData,
    NotConverged,
    TargetReached,
    PrecisionPending,
    BudgetExhausted,
    CustomStop,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Request {
    Extend,
    AddChain,
    Stop,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Decision {
    pub evidence: Evidence,
    pub limit: Option<f64>,
    pub diagnostic: Reason,
    pub request: Request,
    pub reason: Reason,
    pub target: u64,
    pub chains: u64,
    pub cost: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Allocation {
    pub version: u32,
    pub policy: Policy,
    pub used: u64,
    pub planned: u64,
    pub remaining: u64,
    pub decisions: Vec<Decision>,
    pub interpretation: String,
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

impl Policy {
    pub fn validate(&self) -> Result<(), CarloError> {
        let valid = match &self.goal {
            Goal::Fixed => true,
            Goal::Absolute { error } => positive(*error),
            Goal::Relative {
                fraction,
                near_zero,
                absolute,
            } => {
                positive(*fraction)
                    && near_zero.is_finite()
                    && *near_zero >= 0.0
                    && positive(*absolute)
            }
            Goal::Custom { version, .. } => !version.trim().is_empty(),
        };
        if !valid
            || self.interval == 0
            || self.budget == 0
            || self.min_samples == 0
            || self.max_chains == 0
            || self.min_ess.is_some_and(|x| !positive(x))
            || self.min_tail_ess.is_some_and(|x| !positive(x))
            || self.max_rhat.is_some_and(|x| !x.is_finite() || x < 1.0)
        {
            return Err(invalid("invalid stopping policy"));
        }
        if self.phase == Phase::Confirmation && self.goal != Goal::Fixed {
            return Err(invalid("independent confirmation requires a fixed budget"));
        }
        Ok(())
    }

    fn assess(&self, e: &Evidence) -> Result<(Reason, Option<f64>), CarloError> {
        let limit = match self.goal {
            Goal::Fixed => return Ok((Reason::Fixed, None)),
            Goal::Absolute { error } => Some(error),
            Goal::Relative {
                fraction,
                near_zero,
                absolute,
            } => Some(if e.mean.abs() <= near_zero {
                absolute
            } else {
                fraction * e.mean.abs()
            }),
            Goal::Custom { .. } => None,
        };
        if limit.is_some_and(|x| !positive(x)) {
            return Err(invalid("relative tolerance out of range"));
        }
        let checks = [(self.min_ess, e.ess), (self.min_tail_ess, e.tail_ess)];
        let reason = if e.samples_per_chain < self.min_samples
            || e.stderr.is_none()
            || (self.max_rhat.is_some() && e.rhat.is_none())
            || checks
                .iter()
                .any(|(threshold, value)| threshold.is_some() && value.is_none())
        {
            Reason::InsufficientData
        } else if checks
            .iter()
            .any(|(threshold, value)| threshold.zip(*value).is_some_and(|(min, x)| x < min))
            || self.max_rhat.zip(e.rhat).is_some_and(|(max, x)| x > max)
        {
            Reason::NotConverged
        } else if e.stderr.zip(limit).is_some_and(|(x, max)| x <= max) {
            Reason::TargetReached
        } else {
            Reason::PrecisionPending
        };
        Ok((reason, limit))
    }

    fn committed_samples(&self, rows: &[Evidence]) -> Result<u64, CarloError> {
        let mut seen = BTreeSet::new();
        let mut used = 0_u64;
        for e in rows {
            if e.point_id.is_empty()
                || !seen.insert(&e.point_id)
                || e.observable.is_empty()
                || e.chains == 0
                || e.chains > self.max_chains
                || e.samples_per_chain == 0
                || !e.mean.is_finite()
                || e.stderr.is_some_and(|x| !x.is_finite() || x < 0.0)
                || [e.ess, e.tail_ess, e.rhat]
                    .into_iter()
                    .flatten()
                    .any(|x| !positive(x))
            {
                return Err(invalid("invalid or duplicate evidence"));
            }
            used = e
                .chains
                .checked_mul(e.samples_per_chain)
                .and_then(|cost| used.checked_add(cost))
                .ok_or_else(|| invalid("sample count overflow"))?;
        }
        if rows.is_empty() {
            return Err(invalid("no parameter points"));
        }
        Ok(used)
    }

    fn decide(
        &self,
        e: Evidence,
        remaining: u64,
        strategy: &impl Fn(&Evidence, Reason) -> Request,
    ) -> Result<Decision, CarloError> {
        let (diagnostic, limit) = self.assess(&e)?;
        let request = match self.goal {
            Goal::Fixed => Request::Extend,
            Goal::Custom { .. } => strategy(&e, diagnostic),
            _ if diagnostic == Reason::TargetReached => Request::Stop,
            _ if e.chains == 1
                && (self.max_rhat.is_some() || self.min_tail_ess.is_some())
                && self.max_chains > 1 =>
            {
                Request::AddChain
            }
            _ => Request::Extend,
        };
        let mut reason = diagnostic;
        let mut target = e.samples_per_chain;
        let mut chains = e.chains;
        let cost = match request {
            Request::Stop => {
                if diagnostic != Reason::TargetReached {
                    reason = Reason::CustomStop;
                }
                0
            }
            Request::AddChain => {
                if chains >= self.max_chains {
                    return Err(invalid("chain limit exceeded"));
                }
                if target <= remaining {
                    chains += 1;
                    target
                } else {
                    0
                }
            }
            Request::Extend => {
                let delta = self.interval.min(remaining / chains);
                target = target
                    .checked_add(delta)
                    .ok_or_else(|| invalid("target overflow"))?;
                delta * chains
            }
        };
        if cost == 0 && request != Request::Stop {
            reason = Reason::BudgetExhausted;
        }
        Ok(Decision {
            evidence: e,
            limit,
            diagnostic,
            request,
            reason,
            target,
            chains,
            cost,
        })
    }

    pub fn allocate(
        &self,
        mut rows: Vec<Evidence>,
        strategy: impl Fn(&Evidence, Reason) -> Request,
    ) -> Result<Allocation, CarloError> {
        self.validate()?;
        rows.sort_by(|a, b| a.point_id.cmp(&b.point_id));
        let used = self.committed_samples(&rows)?;
        let mut remaining = self
            .budget
            .checked_sub(used)
            .ok_or_else(|| invalid("committed samples exceed budget"))?;
        let mut decisions = Vec::new();
        for e in rows {
            let decision = self.decide(e, remaining, &strategy)?;
            remaining -= decision.cost;
            decisions.push(decision);
        }
        let interpretation=match self.phase {
            Phase::Exploration=>"Exploratory standard errors use correlated chains and repeated checks. Use independent fixed-budget confirmation for interval inference.",
            Phase::Confirmation=>"Fixed-budget independent confirmation. Keep the exploratory sample separate.",
        };
        Ok(Allocation {
            version: 1,
            policy: self.clone(),
            used,
            planned: self.budget - used - remaining,
            remaining,
            decisions,
            interpretation: interpretation.into(),
        })
    }
}

impl Allocation {
    pub fn replay(&self) -> Result<BTreeMap<String, Value>, CarloError> {
        let requests: BTreeMap<_, _> = self
            .decisions
            .iter()
            .map(|d| (&d.evidence.point_id, d.request))
            .collect();
        let rebuilt = self.policy.allocate(
            self.decisions.iter().map(|d| d.evidence.clone()).collect(),
            |e, _| requests[&e.point_id],
        )?;
        if rebuilt != *self {
            return Err(invalid("inconsistent allocation record"));
        }
        Ok(self
            .decisions
            .iter()
            .map(|d| {
                (
                    d.evidence.point_id.clone(),
                    serde_json::json!({"chains":d.chains,"target":d.target}),
                )
            })
            .collect())
    }
}
