use carlo_rs::job::record::{input_digest, Record, Sampling};
use cmc_rs::{critical, geometry_analysis, histogram};
use qmc_rs::{controlled_limits, sampling_analysis, spectral_analysis};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;

mod archive;
pub use archive::{Sign, SignedArchive};
mod continuation;
pub use continuation::{Continuation, Input};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metadata {
    pub observable: String,
    pub unit: String,
    pub normalization: String,
    pub lattice: Vec<usize>,
    pub beta: Vec<f64>,
    pub sampling: Sampling,
    pub components: Vec<String>,
    pub source: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub metadata: Metadata,
    pub analysis: Analysis,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "request",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum Analysis {
    Histogram(histogram::Request),
    Critical(critical::Request),
    Geometry(geometry_analysis::Request),
    Sampling(sampling_analysis::Request),
    SignedArchive(SignedArchive),
    Limits(controlled_limits::Request),
    Spectral(spectral_analysis::Request),
    Continuation(Box<Continuation>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", content = "result", rename_all = "snake_case")]
pub enum Outcome {
    Histogram(Box<histogram::Report>),
    Critical(Box<critical::Report>),
    Geometry(Box<geometry_analysis::Report>),
    Sampling(Box<sampling_analysis::Report>),
    Limits(Box<controlled_limits::Report>),
    Spectral(Box<spectral_analysis::Report>),
    Continuation {
        sampling: Box<sampling_analysis::Report>,
        spectral: Option<Box<spectral_analysis::Report>>,
        failure: Option<String>,
    },
    Unavailable {
        missing: Vec<String>,
        reason: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub format: String,
    pub analysis_version: String,
    pub input_digest: String,
    pub metadata: Metadata,
    pub records: Vec<Record>,
    pub outcome: Outcome,
}

impl Analysis {
    pub fn components(&self) -> Vec<String> {
        match self {
            Self::Histogram(r) => r.components(),
            Self::Critical(r) => r.components(),
            Self::Geometry(r) => r.components(),
            Self::Sampling(r) => r.components(),
            Self::SignedArchive(r) => r.components(),
            Self::Continuation(r) => r.input.components(),
            Self::Limits(r) => r.components(),
            Self::Spectral(r) => r.components(),
        }
    }
}

impl Metadata {
    fn validate_fields(&self) -> Result<(), String> {
        let mut missing = Vec::new();
        for (name, field) in [
            ("observable", &self.observable),
            ("unit", &self.unit),
            ("normalization", &self.normalization),
        ] {
            if field.trim().is_empty() {
                missing.push(name);
            }
        }
        if self.lattice.is_empty() || self.lattice.contains(&0) {
            missing.push("lattice");
        }
        if self.beta.is_empty() || self.beta.iter().any(|b| !b.is_finite() || *b < 0.0) {
            missing.push("beta");
        }
        if !(self.source.as_object().is_some_and(|o| !o.is_empty())
            || self.source.as_str().is_some_and(|s| !s.trim().is_empty()))
        {
            missing.push("source");
        }
        if self.sampling == Sampling::Unknown {
            missing.push("sampling");
        }
        if self.components.is_empty()
            || self.components.iter().any(|c| c.trim().is_empty())
            || self.components.iter().collect::<BTreeSet<_>>().len() != self.components.len()
        {
            missing.push("components");
        }
        if !missing.is_empty() {
            return Err(format!(
                "missing or invalid metadata: {}",
                missing.join(", ")
            ));
        }
        Ok(())
    }

    fn validate(&self, analysis: &Analysis) -> Result<(), String> {
        self.validate_fields()?;
        let expected = analysis.components();
        if self.components != expected {
            return Err(format!("component order mismatch, expected {expected:?}"));
        }
        match analysis {
            Analysis::Geometry(r) if self.lattice != r.dims => {
                Err("lattice does not match geometry".into())
            }
            Analysis::Critical(r) if self.observable != r.observable => {
                Err("critical observable mismatch".into())
            }
            Analysis::Histogram(r) if self.beta != r.target_betas => {
                Err("beta must list histogram targets in order".into())
            }
            Analysis::Limits(r) => match &r.axis {
                controlled_limits::Axis::ContinuousTime { beta, .. } if self.beta != [*beta] => {
                    Err("continuous-time extrapolation requires the fixed beta in metadata".into())
                }
                _ => Ok(()),
            },
            Analysis::Sampling(r) => self.validate_sampling(r),
            Analysis::Spectral(r)
                if matches!(r.data, spectral_analysis::Data::Bins { .. })
                    && matches!(self.sampling, Sampling::FixedBatch | Sampling::Summary) =>
            {
                Err("independent sampling blocks required for spectral bins".into())
            }
            _ => Ok(()),
        }
    }

    fn validate_sampling(&self, request: &sampling_analysis::Request) -> Result<(), String> {
        use carlo_rs::diagnostics::analysis::Sampling as Design;
        use sampling_analysis::Source;
        if request
            .kernel
            .as_ref()
            .is_some_and(|k| self.beta != [k.beta])
        {
            return Err("kernel beta mismatch".into());
        }
        match &request.source {
            Source::Live { simulation }
                if self.sampling != Sampling::IndependentChain
                    || self.beta != [simulation.beta]
                    || self.lattice != [simulation.sites] =>
            {
                Err("live chain design, beta or lattice mismatch".into())
            }
            Source::Signed { sampling, .. }
            | Source::Replay {
                state: sampling_analysis::ReplayState { sampling, .. },
                ..
            } if !matches!(
                (sampling, self.sampling),
                (Design::IndependentChain, Sampling::IndependentChain)
                    | (Design::Correlated, Sampling::Correlated)
            ) =>
            {
                Err("signed samples require matching chain design".into())
            }
            _ => Ok(()),
        }
    }
}

pub fn analyze(request: Request) -> Result<Report, String> {
    let mut digest = input_digest(&serde_json::to_value(&request).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let Request { metadata, analysis } = request;
    metadata.validate(&analysis)?;
    let mut records = Vec::new();
    let outcome = match &analysis {
        Analysis::Histogram(r) => Outcome::Histogram(Box::new(histogram::run(r)?)),
        Analysis::Critical(r) => Outcome::Critical(Box::new(critical::run(r)?)),
        Analysis::Geometry(r) => Outcome::Geometry(Box::new(geometry_analysis::run(r)?)),
        Analysis::Sampling(r) => Outcome::Sampling(Box::new(sampling_analysis::run(r)?)),
        Analysis::SignedArchive(r) => r.run(&metadata, &mut records, &mut digest)?,
        Analysis::Continuation(r) => r.run(&metadata, &mut records, &mut digest)?,
        Analysis::Limits(r) => Outcome::Limits(Box::new(controlled_limits::run(r)?)),
        Analysis::Spectral(r) => Outcome::Spectral(Box::new(spectral_analysis::run(r)?)),
    };
    Ok(Report {
        format: "scamper.physics/1".into(),
        analysis_version: env!("CARGO_PKG_VERSION").into(),
        input_digest: digest,
        metadata,
        records,
        outcome,
    })
}
