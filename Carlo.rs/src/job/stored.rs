//! Read-only `scamper.record/1` views of committed archives and legacy results.
//! Archive compatibility and validation belong to `output::archive`. Never
//! deserialize a legacy summary as Results: its defaults include today's clock.

use super::record::{Record, Sampling, SeriesId, FORMAT};
use crate::output::archive::{self, Format, Retention, Segment};
use crate::CarloError;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

/// One observable per segment. `start..end` uses original archive indices.
/// Coverage, retained rows and flat value length are different for bins,
/// arrays and complex observations. Legacy estimates have unknown coverage.
#[derive(Debug, Serialize)]
pub struct StoredRecord {
    #[serde(flatten)]
    pub record: Record,
    pub observable: String,
    /// Legacy base seeds need not imply a complete stream.
    pub base_seed: Option<u64>,
    pub normalization: Option<String>,
    pub retention: Retention,
    pub sample_count: Option<u64>,
    pub retained_rows: u64,
    pub statistics: Value,
    /// Sample-major, row-major array elements or consecutive re/im pairs.
    pub samples: Option<Vec<f64>>,
    pub missing: BTreeMap<String, String>,
}

fn invalid(reason: &str) -> CarloError {
    CarloError::InvalidConfig {
        field: "archive record".into(),
        reason: reason.into(),
    }
}

/// Read a directory of manifests or a legacy JSON/HDF5 results file. Preserve
/// manifest order and sort observables by name. A damaged archive is never
/// retried as a legacy file. No file is created, repaired or migrated.
pub fn read_records(path: &Path) -> Result<Vec<StoredRecord>, CarloError> {
    if path.is_dir() {
        let segments = archive::read(path)?;
        if segments.is_empty() {
            return Err(invalid("no committed archive segments"));
        }
        let mut rows = Vec::new();
        for (index, segment) in segments.into_iter().enumerate() {
            append_segment(&mut rows, path, index, segment)?;
        }
        return Ok(rows);
    }
    let extension = path.extension().and_then(|ext| ext.to_str()).unwrap_or("");
    let format = match extension.to_ascii_lowercase().as_str() {
        #[cfg(feature = "hdf5")]
        "h5" | "hdf5" => Format::Hdf5,
        #[cfg(not(feature = "hdf5"))]
        "h5" | "hdf5" => return Err(invalid("legacy HDF5 requires the hdf5 feature")),
        _ => Format::Json,
    };
    read_legacy_records(path, format)
}

fn text(value: &Value) -> Option<String> {
    value
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(String::from)
}

fn base_record(attrs: &Value, source: Value) -> Result<Record, CarloError> {
    let units = attrs.get("parameter_units").or_else(|| attrs.get("units"));
    let stride: Option<u64> = serde_json::from_value(attrs["stride"].clone())?;
    if stride == Some(0) {
        return Err(invalid("zero measurement stride"));
    }
    Ok(Record {
        format: FORMAT.into(),
        id: None,
        sampling: Sampling::Summary,
        start: None,
        end: None,
        stride,
        cumulative: false,
        parameters: attrs["parameters"].clone(),
        units: units
            .filter(|v| !v.is_null())
            .cloned()
            .map(serde_json::from_value)
            .transpose()?
            .unwrap_or_default(),
        unit: None,
        stream: Value::Null,
        derived_seed: attrs["derived_seed"].as_u64(),
        thermalization: None,
        versions: Value::Null,
        environment: attrs
            .get("environment")
            .unwrap_or(&attrs["compute_execution_plan"])
            .clone(),
        source,
        analysis_version: text(&attrs["analysis_version"]),
        missing_reason: None,
        unavailable: Vec::new(),
    })
}

impl StoredRecord {
    fn describe(mut self) -> Self {
        let r = &mut self.record;
        for (key, missing) in [
            ("experiment", r.id.is_none()),
            ("stream", r.stream.is_null()),
            ("base_seed", self.base_seed.is_none()),
            ("range", r.start.is_none()),
            ("parameters", r.parameters.is_null()),
            ("parameter_units", r.units.is_empty()),
            ("unit", r.unit.is_none()),
            ("normalization", self.normalization.is_none()),
            ("derived_seed", r.derived_seed.is_none()),
            ("thermalization", r.thermalization.is_none()),
            ("stride", r.stride.is_none()),
            ("solver", r.versions["solver"].is_null()),
            ("environment", r.environment.is_null()),
            ("analysis_version", r.analysis_version.is_none()),
            ("sample_count", self.sample_count.is_none()),
        ] {
            if missing {
                self.missing.insert(key.into(), "not_recorded".into());
            }
        }
        let (reason, methods): (&str, &[&str]) = match &self.retention {
            Retention::Summary => (
                "raw_samples_missing",
                &[
                    "autocorrelation",
                    "rhat",
                    "ess",
                    "blocking",
                    "jackknife",
                    "bootstrap",
                    "covariance",
                ],
            ),
            Retention::Bins { .. } => ("only_bins_retained", &["autocorrelation", "rhat", "ess"]),
            _ if r.sampling == Sampling::FixedBatch => (
                "fixed_configuration_batch",
                &["autocorrelation", "rhat", "ess"],
            ),
            _ if r.sampling == Sampling::Unknown => {
                ("sampling_not_recorded", &["autocorrelation", "rhat", "ess"])
            }
            _ if r.id.is_none() => ("unknown_coordinates", &["rhat"]),
            _ if r.sampling == Sampling::Correlated => {
                ("independent_chains_not_established", &["rhat"])
            }
            _ => return self,
        };
        if self.retention != Retention::Series {
            self.missing.insert("raw_samples".into(), reason.into());
        }
        r.missing_reason = Some(reason.into());
        r.unavailable = methods.iter().map(|s| (*s).into()).collect();
        if r.id.is_none() {
            r.unavailable.push("merge".into());
        }
        self
    }
}

fn append_segment(
    rows: &mut Vec<StoredRecord>,
    path: &Path,
    index: usize,
    mut segment: Segment,
) -> Result<(), CarloError> {
    let results = &segment.results;
    let attrs = serde_json::to_value(&results.metadata().attributes)?;
    let source =
        json!({"archive":path,"manifest_index":index,"range":segment.range,"attributes":attrs});
    let mut base = base_record(&attrs, source)?;
    let experiment = text(&attrs["experiment_id"]).or_else(|| text(&attrs["experiment"]));
    // A stream key does not establish the sampling design.
    let mut missing = BTreeMap::new();
    base.sampling = match (&segment.retention, attrs.get("sampling")) {
        (Retention::Summary, _) => Sampling::Summary,
        (_, None | Some(Value::Null)) => {
            missing.insert("sampling".into(), "not_recorded".into());
            Sampling::Unknown
        }
        (_, Some(value)) => match serde_json::from_value(value.clone())? {
            Sampling::Summary => return Err(invalid("summary cannot contain retained rows")),
            sampling => sampling,
        },
    };
    let stream = segment.stream;
    base.start = Some(segment.range.start);
    base.end = Some(segment.range.end);
    base.stream = serde_json::to_value(stream)?;
    base.thermalization = segment.thermalization_end;
    base.parameters = serde_json::to_value(&segment.parameters)?;
    base.versions = serde_json::to_value(&segment.versions)?;
    if base.analysis_version.is_none() {
        base.analysis_version = segment.versions.get("analysis").cloned();
    }
    let count = segment.range.end - segment.range.start;
    let retained_rows = match &segment.retention {
        Retention::Series => count,
        Retention::Bins { counts, .. } => counts.len() as u64,
        Retention::Summary => 0,
    };
    for (name, description) in segment.observables {
        let statistics = if let Some(array) = results.get_array(&name) {
            serde_json::to_value(array)?
        } else if let Some(complex) = results.get_complex(&name) {
            serde_json::to_value(complex)?
        } else {
            serde_json::to_value(results.get(&name))?
        };
        let mut record = base.clone();
        record.id = experiment.as_ref().map(|experiment| SeriesId {
            experiment: experiment.clone(),
            point: stream.task_id.to_string(),
            chain: stream.chain,
            replica: stream.replica,
            observable: name.clone(),
        });
        record.unit = Some(description.unit);
        rows.push(
            StoredRecord {
                record,
                samples: segment.samples.remove(&name),
                observable: name,
                base_seed: Some(stream.base_seed),
                normalization: Some(description.normalization),
                retention: segment.retention.clone(),
                sample_count: Some(count),
                retained_rows,
                statistics,
                missing: missing.clone(),
            }
            .describe(),
        );
    }
    Ok(())
}

/// Explicit format for extensionless legacy files. Never synthesize streams,
/// intervals or sample counts from n_bins or measurement_sweeps.
pub fn read_legacy_records(path: &Path, format: Format) -> Result<Vec<StoredRecord>, CarloError> {
    let raw = archive::read_legacy(path, format)?;
    let meta = &raw["metadata"];
    let attrs = &meta["attributes"];
    let source = json!({"legacy":path,"format":format,"metadata":meta});
    let mut base = base_record(attrs, source)?;
    base.thermalization = meta["thermalization_sweeps"].as_u64();
    if let Some(version) = meta.get("version") {
        base.versions = json!({"carlo-rs":version});
    }
    let mut rows = BTreeMap::new();
    for key in ["observables", "array_observables", "complex_observables"] {
        let Some(map) = raw[key].as_object() else {
            continue;
        };
        for (name, statistics) in map {
            let mut record = base.clone();
            record.source["group"] = key.into();
            record.unit = text(&attrs["observables"][name]["unit"]);
            let row = StoredRecord {
                record,
                observable: name.clone(),
                base_seed: meta["base_seed"].as_u64(),
                normalization: text(&attrs["observables"][name]["normalization"]),
                retention: Retention::Summary,
                sample_count: None,
                retained_rows: 0,
                statistics: statistics.clone(),
                samples: None,
                missing: BTreeMap::new(),
            };
            if rows.insert(name, row.describe()).is_some() {
                return Err(invalid("duplicate legacy observable"));
            }
        }
    }
    Ok(rows.into_values().collect())
}
