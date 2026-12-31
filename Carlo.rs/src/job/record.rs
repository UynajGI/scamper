use crate::CarloError;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub const FORMAT: &str = "scamper.record/1";

pub fn input_digest(value: &Value) -> Result<String, CarloError> {
    use sha2::{Digest, Sha256};
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(value)?)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sampling {
    IndependentChain,
    Correlated,
    FixedBatch,
    Summary,
    /// Retained data without a declared sampling design.
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SeriesId {
    pub experiment: String,
    pub point: String,
    pub chain: u64,
    pub replica: u64,
    pub observable: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub format: String,
    pub id: Option<SeriesId>,
    pub sampling: Sampling,
    pub start: Option<u64>,
    pub end: Option<u64>,
    pub stride: Option<u64>,
    pub cumulative: bool,
    pub parameters: Value,
    pub units: BTreeMap<String, String>,
    pub unit: Option<String>,
    pub stream: Value,
    pub derived_seed: Option<u64>,
    pub thermalization: Option<u64>,
    pub versions: Value,
    pub environment: Value,
    pub source: Value,
    pub analysis_version: Option<String>,
    pub missing_reason: Option<String>,
    pub unavailable: Vec<String>,
}

fn invalid(reason: &str) -> CarloError {
    CarloError::InvalidConfig {
        field: "record".into(),
        reason: reason.into(),
    }
}

impl Record {
    pub fn from_generation(row: &Value, sampling: Sampling) -> Result<Self, CarloError> {
        if let Some(value) = row.get("record") {
            let record: Self = serde_json::from_value(value.clone())?;
            if record.format != FORMAT {
                return Err(invalid("unsupported record format"));
            }
            return Ok(record);
        }
        let stream = &row["stream"];
        let id = match (
            stream["task_id"].as_u64(),
            stream["chain"].as_u64(),
            stream["replica"].as_u64(),
            row["name"].as_str(),
            row["experiment"].as_str().map(str::to_owned).or_else(|| {
                let model = row["model"].as_str()?;
                let seed = stream["base_seed"].as_u64()?;
                Some(format!("{model}:{seed}"))
            }),
        ) {
            (Some(point), Some(chain), Some(replica), Some(name), Some(experiment)) => {
                Some(SeriesId {
                    experiment,
                    point: point.to_string(),
                    chain,
                    replica,
                    observable: name.into(),
                })
            }
            _ => None,
        };
        let count = row["samples"].as_array().map_or(0, Vec::len) as u64;
        let end = row["measurements"].as_u64();
        let start = end.and_then(|n| n.checked_sub(count));
        if end.is_some() && start.is_none() {
            return Err(invalid("sample count exceeds measurement boundary"));
        }
        let reason = if sampling == Sampling::Summary || count == 0 {
            Some("raw_samples_missing")
        } else if sampling == Sampling::FixedBatch {
            Some("fixed_configuration_batch")
        } else if start.is_none() || id.is_none() {
            Some("unknown_coordinates")
        } else {
            None
        };
        let unavailable = match reason {
            Some("raw_samples_missing") => vec![
                "autocorrelation",
                "rhat",
                "ess",
                "jackknife",
                "bootstrap",
                "covariance",
            ],
            Some("fixed_configuration_batch") => vec!["autocorrelation", "rhat", "ess"],
            Some(_) => vec!["merge", "rhat", "ess"],
            None => vec![],
        };
        Ok(Self {
            format: FORMAT.into(),
            id,
            sampling,
            start,
            end,
            stride: row["stride"].as_u64(),
            cumulative: row["cumulative"].as_bool().unwrap_or(false),
            parameters: row["parameters"].clone(),
            units: BTreeMap::new(),
            unit: row["unit"].as_str().map(str::to_owned),
            stream: stream.clone(),
            derived_seed: row["derived_seed"].as_u64(),
            thermalization: row["thermalization"].as_u64(),
            versions: row["versions"].clone(),
            environment: row["compute_execution_plan"].clone(),
            source: json!({"archive":row["archive"],"generation":row["generation"],"range":row["range"]}),
            analysis_version: row["analysis_version"].as_str().map(str::to_owned),
            missing_reason: reason.map(str::to_owned),
            unavailable: unavailable.into_iter().map(str::to_owned).collect(),
        })
    }
}

#[derive(Default)]
pub struct SampleIndex {
    series: BTreeMap<SeriesId, (Record, BTreeMap<u64, f64>)>,
}

fn check_metadata(prior: &Record, record: &Record) -> Result<(), CarloError> {
    if prior.parameters != record.parameters
        || prior.units != record.units
        || prior.unit != record.unit
        || prior.stream != record.stream
        || prior.derived_seed != record.derived_seed
        || prior.stride != record.stride
        || prior.thermalization != record.thermalization
        || prior.sampling != record.sampling
        || prior.versions != record.versions
    {
        return Err(invalid("incompatible series metadata"));
    }
    Ok(())
}

impl SampleIndex {
    pub fn samples(&self, id: &SeriesId) -> Option<&BTreeMap<u64, f64>> {
        self.series.get(id).map(|(_, values)| values)
    }

    pub fn insert(&mut self, record: &Record, samples: &[f64]) -> Result<usize, CarloError> {
        let id = record
            .id
            .as_ref()
            .ok_or_else(|| invalid("unknown series"))?;
        let (Some(start), Some(end)) = (record.start, record.end) else {
            return Err(invalid("unknown interval"));
        };
        if record.format != FORMAT
            || record.sampling == Sampling::Summary
            || record.stride == Some(0)
            || (record.cumulative && start != 0)
            || end.checked_sub(start) != Some(samples.len() as u64)
            || samples.iter().any(|x| !x.is_finite())
        {
            return Err(invalid("invalid sample interval or values"));
        }
        if let Some((prior, values)) = self.series.get(id) {
            check_metadata(prior, record)?;
            for (i, value) in (start..end).zip(samples) {
                if values.get(&i).is_some_and(|old| old != value) {
                    return Err(invalid(&format!("conflict {id:?} [{i},{})", i + 1)));
                }
            }
        }
        let (_, values) = self
            .series
            .entry(id.clone())
            .or_insert_with(|| (record.clone(), BTreeMap::new()));
        let before = values.len();
        values.extend((start..end).zip(samples.iter().copied()));
        Ok(values.len() - before)
    }
}
