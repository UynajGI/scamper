use super::{Metadata, Outcome, SignedArchive};
use carlo_rs::job::record::Record;
use qmc_rs::{sampling_analysis as sampling, spectral_analysis as spectral};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Continuation {
    pub input: Input,
    pub priors: Vec<Vec<f64>>,
    pub alphas: Vec<f64>,
    pub covariance_rcond: f64,
    pub kernel_rcond: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "request",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum Input {
    Sampling(sampling::Request),
    SignedArchive(SignedArchive),
}

impl Input {
    pub fn components(&self) -> Vec<String> {
        match self {
            Self::Sampling(r) => r.components(),
            Self::SignedArchive(r) => r.components(),
        }
    }
}

impl Continuation {
    pub(super) fn run(
        &self,
        metadata: &Metadata,
        records: &mut Vec<Record>,
        digest: &mut String,
    ) -> Result<Outcome, String> {
        let sampling = match &self.input {
            Input::Sampling(request) => {
                metadata.validate_sampling(request)?;
                Box::new(sampling::run(request)?)
            }
            Input::SignedArchive(request) => match request.run(metadata, records, digest)? {
                Outcome::Sampling(report) => report,
                other => return Ok(other),
            },
        };
        let (spectral, failure) = match self.reconstruct(&sampling) {
            Ok(result) => (Some(Box::new(result)), None),
            Err(reason) => (None, Some(reason)),
        };
        Ok(Outcome::Continuation {
            sampling,
            spectral,
            failure,
        })
    }

    fn reconstruct(&self, report: &sampling::Report) -> Result<spectral::Report, String> {
        if let Some(reason) = &report.failure {
            return Err(reason.clone());
        }
        let transform = report
            .kernel
            .as_ref()
            .ok_or("missing imaginary-time kernel")?;
        let grid = &transform.grid;
        let scale = match grid.frequency {
            sampling::Frequency::Angular => 1.0,
            sampling::Frequency::Cycles => std::f64::consts::TAU,
        };
        spectral::run(&spectral::Request {
            components: report.components.clone(),
            data: spectral::Data::Summary {
                values: report.estimate.clone().ok_or("missing paired estimate")?,
                covariance: report
                    .covariance
                    .clone()
                    .ok_or("missing paired covariance")?,
                delete_one: report.delete_one.clone(),
            },
            omega: grid.omega.clone(),
            weights: grid.widths.iter().map(|w| w * scale).collect(),
            kernel: transform.matrix.clone(),
            priors: self.priors.clone(),
            alphas: self.alphas.clone(),
            covariance_rcond: self.covariance_rcond,
            kernel_rcond: self.kernel_rcond,
        })
    }
}
