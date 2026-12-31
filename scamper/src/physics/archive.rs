use super::{Metadata, Outcome};
use carlo_rs::diagnostics::analysis::{Chain, Sampling as Design};
use carlo_rs::job::record::{Record, SampleIndex, Sampling, SeriesId};
use carlo_rs::job::stored::read_records;
use carlo_rs::output::archive::Retention;
use qmc_rs::sampling_analysis::{self, Bootstrap, Grid, Request, Source};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignedArchive {
    pub path: PathBuf,
    pub experiment: String,
    pub point: String,
    pub chain: u64,
    pub replica: u64,
    pub numerators: Vec<String>,
    pub sign: String,
    pub block_size: usize,
    pub sign_floor: f64,
    pub bootstrap: Option<Bootstrap>,
    pub kernel: Option<Grid>,
}

impl SignedArchive {
    fn id(&self, name: &str) -> SeriesId {
        SeriesId {
            experiment: self.experiment.clone(),
            point: self.point.clone(),
            chain: self.chain,
            replica: self.replica,
            observable: name.into(),
        }
    }

    pub(super) fn run(
        &self,
        metadata: &Metadata,
        records: &mut Vec<Record>,
    ) -> Result<Outcome, String> {
        if self.sign.trim().is_empty()
            || self.numerators.contains(&self.sign)
            || self.experiment.trim().is_empty()
            || self.point.trim().is_empty()
        {
            return Err("require experiment, point and distinct sign column".into());
        }
        let names: Vec<_> = self.numerators.iter().chain([&self.sign]).collect();
        let ids: Vec<_> = names.iter().map(|name| self.id(name)).collect();
        let mut index = SampleIndex::default();
        let mut missing = Vec::new();
        for row in read_records(&self.path).map_err(|e| e.to_string())? {
            let record = row.record;
            if !names.contains(&&row.observable) {
                continue;
            }
            if let Some(id) = &record.id {
                if *id != self.id(&row.observable) {
                    continue;
                }
            }
            let raw = row
                .samples
                .as_deref()
                .filter(|_| row.retention == Retention::Series);
            if record.id.is_none()
                || raw.is_none()
                || record.stride.is_none()
                || !matches!(
                    record.sampling,
                    Sampling::IndependentChain | Sampling::Correlated
                )
            {
                missing.push(format!(
                    "{}: {}",
                    row.observable,
                    record.missing_reason.as_deref().unwrap_or(
                        "missing series coordinates, sampling design, raw samples or stride"
                    )
                ));
                records.push(record);
                continue;
            }
            if record.sampling != metadata.sampling
                || (row.observable != self.sign
                    && (record.unit.as_ref() != Some(&metadata.unit)
                        || row.normalization.as_ref() != Some(&metadata.normalization)))
            {
                return Err(format!(
                    "archive sampling, unit or normalization mismatch for {}",
                    row.observable
                ));
            }
            if records.first().is_some_and(|prior| {
                prior.id.is_some()
                    && (prior.stride != record.stride
                        || prior.stream != record.stream
                        || prior.parameters != record.parameters
                        || prior.thermalization != record.thermalization
                        || prior.derived_seed != record.derived_seed
                        || prior.versions != record.versions)
            }) {
                return Err("incompatible paired archive streams".into());
            }
            if let Some(values) = raw {
                index.insert(&record, values).map_err(|e| e.to_string())?;
            }
            records.push(record);
        }
        let mut columns = Vec::new();
        for id in &ids {
            match index.samples(id) {
                Some(values) if !values.is_empty() => columns.push(values),
                _ => missing.push(id.observable.clone()),
            }
        }
        if !missing.is_empty() {
            return Ok(Outcome::Unavailable {
                missing,
                reason: "paired scalar raw series required for the selected chain and replica"
                    .into(),
            });
        }
        let first = columns[0];
        let start = *first.keys().next().ok_or("empty archive series")?;
        if first.keys().copied().ne(start
            ..start
                .checked_add(first.len() as u64)
                .ok_or("sample interval overflow")?)
            || columns
                .iter()
                .skip(1)
                .any(|col| col.keys().ne(first.keys()))
        {
            return Ok(Outcome::Unavailable {
                missing: self
                    .numerators
                    .iter()
                    .chain([&self.sign])
                    .cloned()
                    .collect(),
                reason: "gap or unmatched measurement coordinates in paired archive".into(),
            });
        }
        let stride = records
            .first()
            .and_then(|r| r.stride)
            .ok_or("missing stride")?;
        let sampling = match metadata.sampling {
            Sampling::IndependentChain => Design::IndependentChain,
            Sampling::Correlated => Design::Correlated,
            _ => return Err("archive requires sampled chains".into()),
        };
        let chain = Chain {
            id: format!(
                "{}:{}:{}:{}",
                self.experiment, self.point, self.chain, self.replica
            ),
            start,
            stride,
            weights: None,
            values: first
                .keys()
                .map(|i| columns.iter().map(|col| col[i]).collect())
                .collect(),
        };
        let request = Request {
            source: Source::Signed {
                components: metadata.components.clone(),
                sampling,
                chains: vec![chain],
            },
            block_size: self.block_size,
            sign_floor: self.sign_floor,
            bootstrap: self.bootstrap.clone(),
            kernel: self.kernel.clone(),
        };
        metadata.validate_sampling(&request)?;
        Ok(Outcome::Sampling(Box::new(sampling_analysis::run(
            &request,
        )?)))
    }
}
