//! Selection from paired end-to-end measurements. A profile never grants device access.
mod environment;
mod measure;
mod session;
mod store;
pub(super) use store::write_atomic;

use std::path::Path;

use serde::{Deserialize, Serialize};

use super::adaptive::AdaptiveReport;
use super::dense::DenseShape;
use super::fleet::DeviceSpec;
use super::{ComputeContext, ComputeError};

pub use environment::Environment;
pub use measure::*;
pub use session::BatchDenseSession;

const SCHEMA: u32 = 1;
const BATCH_DENSE: &str = "carlo.batch_dense.row_major";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Workload {
    pub operator: String,
    pub version: u32,
    pub precision: String,
    pub dimensions: Vec<usize>,
    pub samples: usize,
}

impl Workload {
    pub fn batch_dense(shape: DenseShape, len: usize) -> Self {
        Self {
            operator: BATCH_DENSE.into(),
            version: 1,
            precision: "f64".into(),
            dimensions: vec![shape.rows, shape.inner, shape.cols],
            samples: len,
        }
    }

    fn validate(&self) -> Result<(), ComputeError> {
        if self.operator.trim().is_empty()
            || self.precision.trim().is_empty()
            || self.version == 0
            || self.samples == 0
            || self.dimensions.contains(&0)
        {
            return Err(ComputeError::InvalidInput("invalid selection workload"));
        }
        Ok(())
    }
}

impl LayoutMeasurement {
    fn matches_workload(&self, workload: &Workload) -> bool {
        self.samples == workload.samples
            && self.measured_devices.as_ref() == Some(&self.devices)
            && match &self.measured_workload {
                Some(measured) => measured == workload,
                // Generic callbacks cannot certify the built-in dense operator.
                None => workload.operator != BATCH_DENSE,
            }
    }

    fn matches_environment(&self, environment: &Environment) -> bool {
        self.measured_environment.as_ref() == Some(environment)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    workload: Workload,
    environment: Environment,
    measurement: LayoutMeasurement,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectionTable {
    schema: u32,
    entries: Vec<Entry>,
}

impl Default for SelectionTable {
    fn default() -> Self {
        Self {
            schema: SCHEMA,
            entries: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TimingBasis {
    ColdStart,
    SteadyState,
}

#[derive(Debug, Clone, Serialize)]
pub struct Selection {
    pub devices: Vec<DeviceSpec>,
    pub reason: String,
    pub timing_basis: TimingBasis,
    /// Score in nanoseconds: the single cold observation or the paired median.
    pub median_ns: Option<f64>,
}

// Break exact timing ties independently of both candidate and profile order.
fn layout_key(devices: &[DeviceSpec]) -> impl Iterator<Item = (Option<usize>, usize, usize)> + '_ {
    devices.iter().map(|device| {
        let ordinal = match *device {
            DeviceSpec::Cpu { .. } => None,
            DeviceSpec::CudaNative { ordinal, .. } => Some(ordinal),
        };
        (ordinal, device.capacity(), device.memory_limit_bytes())
    })
}

impl Selection {
    fn cpu(host: &ComputeContext, len: usize, reason: &str) -> Self {
        Self {
            devices: cpu_layout(host, len),
            reason: reason.into(),
            timing_basis: TimingBasis::ColdStart,
            median_ns: None,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct SelectedProducts {
    pub selection: Selection,
    pub values: Vec<Vec<f64>>,
    pub report: AdaptiveReport,
}

impl SelectionTable {
    pub fn load(path: &Path) -> Result<Option<Self>, ComputeError> {
        let table = store::load::<Self>(path)?;
        if let Some(t) = &table {
            if t.schema != SCHEMA {
                return Err(ComputeError::Unsupported("selection table format"));
            }
            for (index, entry) in t.entries.iter().enumerate() {
                let mismatch = |field: &str| {
                    ComputeError::Execution(format!(
                        "selection entries[{index}].{field} inconsistent with declaration"
                    ))
                };
                entry
                    .workload
                    .validate()
                    .map_err(|_| mismatch("workload"))?;
                let m = &entry.measurement;
                if m.samples != entry.workload.samples {
                    return Err(mismatch("measurement.samples"));
                }
                if m.measured_devices.as_ref().is_some_and(|d| d != &m.devices) {
                    return Err(mismatch("measurement.measured_devices"));
                }
                if m.measured_environment
                    .as_ref()
                    .is_some_and(|e| e != &entry.environment)
                {
                    return Err(mismatch("measurement.measured_environment"));
                }
                if m.measured_workload
                    .as_ref()
                    .is_some_and(|w| w != &entry.workload)
                {
                    return Err(mismatch("measurement.measured_workload"));
                }
            }
        }
        Ok(table)
    }

    pub fn save(&self, path: &Path) -> Result<(), ComputeError> {
        store::save(path, self)
    }

    /// Record local measurements only. Do not import reports from another host.
    pub fn record(
        &mut self,
        host: &ComputeContext,
        workload: &Workload,
        measurements: &[LayoutMeasurement],
    ) -> Result<usize, ComputeError> {
        workload.validate()?;
        if measurements.iter().any(|m| !m.matches_workload(workload)) {
            return Err(ComputeError::InvalidInput("selection workload mismatch"));
        }
        let mut identities = std::collections::BTreeMap::new();
        let mut recorded = 0;
        for measurement in measurements {
            let devices = &measurement.devices;
            let Ok(environment) =
                Environment::capture_cached(host, std::slice::from_ref(devices), &mut identities)
            else {
                continue;
            };
            if !measurement.matches_environment(&environment) {
                continue;
            }
            self.entries.retain(|old| {
                old.workload != *workload
                    || old.environment != environment
                    || old.measurement.devices != *devices
            });
            self.entries.push(Entry {
                workload: workload.clone(),
                environment,
                measurement: measurement.clone(),
            });
            recorded += 1;
        }
        Ok(recorded)
    }

    pub fn recorded_layouts<'a>(
        &'a self,
        workload: &'a Workload,
    ) -> impl Iterator<Item = &'a [DeviceSpec]> {
        self.entries
            .iter()
            .filter(move |entry| &entry.workload == workload)
            .map(|entry| entry.measurement.devices.as_slice())
    }

    pub fn select(
        &self,
        host: &ComputeContext,
        workload: &Workload,
        candidates: &[Vec<DeviceSpec>],
    ) -> Selection {
        self.select_with_timing(host, workload, candidates, |_, _| TimingBasis::ColdStart)
    }

    /// Advisory selection for custom executors. Return `SteadyState` only for
    /// a live layout that will reuse all its initialized lanes for this workload
    /// in the supplied environment. This does not warm or execute any layout.
    /// Use `BatchDenseSession` for managed row-major product execution.
    pub fn select_with_timing(
        &self,
        host: &ComputeContext,
        workload: &Workload,
        candidates: &[Vec<DeviceSpec>],
        timing: impl Fn(&[DeviceSpec], &Environment) -> TimingBasis,
    ) -> Selection {
        self.select_entry(host, workload, candidates, timing).0
    }

    fn select_entry(
        &self,
        host: &ComputeContext,
        workload: &Workload,
        candidates: &[Vec<DeviceSpec>],
        timing: impl Fn(&[DeviceSpec], &Environment) -> TimingBasis,
    ) -> (Selection, Option<&Environment>) {
        let cpu = |reason| (Selection::cpu(host, workload.samples, reason), None);
        if self.schema != SCHEMA || workload.validate().is_err() {
            return cpu("invalid_profile_or_workload");
        }
        let mut identities = std::collections::BTreeMap::new();
        let (mut best, mut environment) = cpu("no_matching_measurement");
        let mut relevant = false;
        let mut matched = false;
        for devices in candidates {
            let mut entries = self
                .entries
                .iter()
                .filter(|entry| {
                    entry.workload == *workload && entry.measurement.devices == *devices
                })
                .peekable();
            if entries.peek().is_none() {
                continue;
            }
            relevant = true;
            let Ok(current) =
                Environment::capture_cached(host, std::slice::from_ref(devices), &mut identities)
            else {
                continue;
            };
            for entry in entries {
                let m = &entry.measurement;
                if entry.environment != current || !m.matches_environment(&current) {
                    continue;
                }
                matched = true;
                if !m.matches_workload(workload) {
                    continue;
                }
                let basis = timing(devices, &current);
                let Some(ns) = m.score_for(basis) else {
                    continue;
                };
                if best.median_ns.is_none_or(|prior| {
                    ns.total_cmp(&prior)
                        .then_with(|| layout_key(devices).cmp(layout_key(&best.devices)))
                        .is_lt()
                }) {
                    environment = Some(&entry.environment);
                    best = Selection {
                        devices: devices.clone(),
                        reason: "validated_speedup".into(),
                        timing_basis: basis,
                        median_ns: Some(ns),
                    };
                }
            }
        }
        if best.median_ns.is_none() && relevant {
            return cpu(if matched {
                "no_validated_speedup"
            } else {
                "environment_mismatch_or_unavailable"
            });
        }
        (best, environment)
    }

    /// Strict loading for calibration; automatic execution fails closed to CPU.
    pub fn auto_batch_dense_from_path(
        path: &Path,
        host: &ComputeContext,
        shape: DenseShape,
        left: &[Vec<f64>],
        right: &[Vec<f64>],
        candidates: &[Vec<DeviceSpec>],
    ) -> Result<SelectedProducts, ComputeError> {
        let reason = match Self::load(path) {
            Ok(Some(table)) => return table.auto_batch_dense(host, shape, left, right, candidates),
            Ok(None) => "profile_missing",
            Err(_) => "profile_unreadable",
        };
        let selection = Selection::cpu(host, left.len(), reason);
        session::run_cpu(host, shape, left, right, selection)
    }

    pub fn auto_batch_dense(
        &self,
        host: &ComputeContext,
        shape: DenseShape,
        left: &[Vec<f64>],
        right: &[Vec<f64>],
        candidates: &[Vec<DeviceSpec>],
    ) -> Result<SelectedProducts, ComputeError> {
        BatchDenseSession::new(host).auto_batch_dense(self, shape, left, right, candidates)
    }
}
