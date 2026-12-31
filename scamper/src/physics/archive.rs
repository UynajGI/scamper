use super::{Metadata, Outcome};
use carlo_rs::diagnostics::analysis::{Chain, Sampling as Design};
use carlo_rs::job::record::{input_digest, Record, SampleIndex, Sampling, SeriesId};
use carlo_rs::job::stored::read_records;
use carlo_rs::output::archive::Retention;
use qmc_rs::sampling_analysis::{self, Bootstrap, Grid, Request, Source};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum Sign {
    Column(String),
    Constant { constant: f64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignedArchive {
    pub path: PathBuf,
    pub experiment: String,
    pub point: String,
    pub chain: u64,
    pub replica: u64,
    pub numerators: Vec<String>,
    #[serde(default)]
    pub complex_coordinates: BTreeMap<String, String>,
    pub sign: Sign,
    pub block_size: usize,
    pub sign_floor: f64,
    pub bootstrap: Option<Bootstrap>,
    pub kernel: Option<Grid>,
}

struct SeriesSelection<'a> {
    names: BTreeSet<&'a String>,
    ids: Vec<SeriesId>,
    sign_name: Option<&'a String>,
}

fn check_stream(reference: &Record, record: &Record) -> Result<(), String> {
    if reference.stride != record.stride
        || reference.stream != record.stream
        || reference.parameters != record.parameters
        || reference.thermalization != record.thermalization
        || reference.derived_seed != record.derived_seed
        || reference.versions != record.versions
    {
        return Err("incompatible paired archive streams".into());
    }
    Ok(())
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

    fn labels(&self, name: &str) -> Vec<String> {
        match self.complex_coordinates.get(name) {
            Some(coord) => vec![format!("{name}[{coord}].re"), format!("{name}[{coord}].im")],
            None => vec![name.to_owned()],
        }
    }

    pub fn components(&self) -> Vec<String> {
        self.numerators
            .iter()
            .flat_map(|name| self.labels(name))
            .collect()
    }

    fn select_series(&self, metadata: &Metadata) -> Result<SeriesSelection<'_>, String> {
        let mut names: BTreeSet<_> = self.numerators.iter().collect();
        if self.experiment.trim().is_empty()
            || self.point.trim().is_empty()
            || names.iter().any(|s| s.trim().is_empty())
            || self
                .complex_coordinates
                .iter()
                .any(|(key, value)| !names.contains(key) || value.trim().is_empty())
        {
            return Err(
                "require experiment, point, observable names and complex coordinates".into(),
            );
        }
        let mut ids: Vec<_> = metadata
            .components
            .iter()
            .map(|name| self.id(name))
            .collect();
        let sign_name = match &self.sign {
            Sign::Column(name)
                if !name.trim().is_empty()
                    && !metadata.components.contains(name)
                    && names.insert(name) =>
            {
                ids.push(self.id(name));
                Some(name)
            }
            Sign::Constant { constant } if *constant == 1.0 => None,
            _ => return Err("require distinct sign column or explicit constant +1".into()),
        };
        Ok(SeriesSelection {
            names,
            ids,
            sign_name,
        })
    }

    fn read_index(
        &self,
        metadata: &Metadata,
        records: &mut Vec<Record>,
        selection: &SeriesSelection<'_>,
    ) -> Result<(SampleIndex, Vec<String>), String> {
        let mut index = SampleIndex::default();
        let mut missing = Vec::new();
        let mut prior: Option<Record> = None;
        for row in read_records(&self.path).map_err(|e| e.to_string())? {
            let record = row.record;
            if !selection.names.contains(&row.observable)
                || record
                    .id
                    .as_ref()
                    .is_some_and(|id| *id != self.id(&row.observable))
            {
                continue;
            }
            let raw = row
                .samples
                .as_deref()
                .filter(|_| row.retention == Retention::Series);
            let Some(values) = raw.filter(|_| {
                record.id.is_some()
                    && record.stride.is_some()
                    && matches!(
                        record.sampling,
                        Sampling::IndependentChain | Sampling::Correlated
                    )
            }) else {
                missing.push(format!(
                    "{}: {}",
                    row.observable,
                    record.missing_reason.as_deref().unwrap_or(
                        "missing series coordinates, sampling design, raw samples or stride"
                    )
                ));
                records.push(record);
                continue;
            };
            if record.sampling != metadata.sampling
                || (Some(&row.observable) != selection.sign_name
                    && (record.unit.as_ref() != Some(&metadata.unit)
                        || row.normalization.as_ref() != Some(&metadata.normalization)))
            {
                return Err(format!(
                    "archive sampling, unit or normalization mismatch for {}",
                    row.observable
                ));
            }
            check_stream(prior.get_or_insert_with(|| record.clone()), &record)?;
            let labels = self.labels(&row.observable);
            let complex = row.statistics.get("re").is_some() && row.statistics.get("im").is_some();
            if complex != (labels.len() == 2) || row.statistics.get("shape").is_some() {
                return Err(format!(
                    "{}: scalar/complex coordinate declaration mismatch",
                    row.observable
                ));
            }
            for (k, label) in labels.iter().enumerate() {
                let mut component = record.clone();
                component.id = Some(self.id(label));
                let column: Vec<_> = values
                    .iter()
                    .skip(k)
                    .step_by(labels.len())
                    .copied()
                    .collect();
                index
                    .insert(&component, &column)
                    .map_err(|e| e.to_string())?;
            }
            records.push(record);
        }
        Ok((index, missing))
    }

    pub(super) fn run(
        &self,
        metadata: &Metadata,
        records: &mut Vec<Record>,
        digest: &mut String,
    ) -> Result<Outcome, String> {
        let selection = self.select_series(metadata)?;
        let (index, mut missing) = self.read_index(metadata, records, &selection)?;
        let SeriesSelection { ids, sign_name, .. } = selection;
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
                reason: "paired raw series required for the selected chain and replica".into(),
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
                missing: ids.into_iter().map(|id| id.observable).collect(),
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
                .map(|i| {
                    columns
                        .iter()
                        .map(|col| col[i])
                        .chain(sign_name.is_none().then_some(1.0))
                        .collect()
                })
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
        let resolved =
            serde_json::to_value((&*digest, &request, records)).map_err(|e| e.to_string())?;
        *digest = input_digest(&resolved).map_err(|e| e.to_string())?;
        Ok(Outcome::Sampling(Box::new(sampling_analysis::run(
            &request,
        )?)))
    }
}
