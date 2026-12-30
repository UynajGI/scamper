use serde::{Deserialize, Serialize};

use crate::compute::calibration::{check_pair_count, median, speedup_stats, DenseTimingPair};
use crate::compute::fleet::DeviceSpec;
use crate::compute::selection::{Environment, TimingBasis, Workload};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayoutRun {
    pub elapsed_ns: u128,
    pub peak_reserved_bytes: usize,
    pub committed: u64,
    pub lane_samples: Vec<u64>,
    pub retries: u64,
    pub failed_slots: Vec<usize>,
}

impl LayoutRun {
    pub(super) fn complete(&self, len: usize, lanes: usize) -> bool {
        self.elapsed_ns > 0
            && self.peak_reserved_bytes > 0
            && self.retries == 0
            && self.failed_slots.is_empty()
            && self.committed == len as u64
            && self.lane_samples.len() == lanes
            && !self.lane_samples.contains(&0)
            && self
                .lane_samples
                .iter()
                .copied()
                .try_fold(0, u64::checked_add)
                == Some(self.committed)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayoutPair {
    pub cpu_first: bool,
    pub cpu: LayoutRun,
    pub candidate: LayoutRun,
    pub validated: bool,
    pub error: Option<String>,
}

impl LayoutPair {
    fn complete(&self, len: usize, lanes: usize) -> bool {
        self.validated
            && self.error.is_none()
            && self.cpu.complete(len, 1)
            && self.candidate.complete(len, lanes)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayoutStats {
    pub median_ns: f64,
    pub p95_ns: u128,
    pub p99_ns: u128,
    pub samples_per_second: f64,
    pub peak_reserved_bytes: usize,
}

impl LayoutStats {
    fn new<'a>(len: usize, runs: impl Iterator<Item = &'a LayoutRun>) -> Self {
        let mut peak_reserved_bytes = 0;
        let mut times = Vec::new();
        for run in runs {
            times.push(run.elapsed_ns);
            peak_reserved_bytes = peak_reserved_bytes.max(run.peak_reserved_bytes);
        }
        times.sort_unstable();
        let percentile = |p: usize| times[(p * times.len()).div_ceil(100) - 1];
        let median_ns = median(&times.iter().map(|&ns| ns as f64).collect::<Vec<_>>());
        Self {
            median_ns,
            p95_ns: percentile(95),
            p99_ns: percentile(99),
            samples_per_second: len as f64 * 1e9 / median_ns,
            peak_reserved_bytes,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayoutMeasurement {
    // Absent on legacy reports, which remain readable but cannot authorize dispatch.
    #[serde(default)]
    pub(in crate::compute::selection) measured_devices: Option<Vec<DeviceSpec>>,
    pub(in crate::compute::selection) measured_environment: Option<Environment>,
    pub(in crate::compute::selection) measured_workload: Option<Workload>,
    pub devices: Vec<DeviceSpec>,
    pub samples: usize,
    pub requested_pairs: usize,
    #[serde(default)]
    pub cold: LayoutPair,
    pub pairs: Vec<LayoutPair>,
    pub validated: bool,
    pub reason: String,
    pub cpu: Option<LayoutStats>,
    pub candidate: Option<LayoutStats>,
    pub median_speedup: Option<f64>,
    pub speedup_ci95: Option<[f64; 2]>,
}

impl LayoutMeasurement {
    pub(super) fn new(
        devices: &[DeviceSpec],
        samples: usize,
        requested_pairs: usize,
        cold: LayoutPair,
        pairs: Vec<LayoutPair>,
    ) -> Self {
        let mut report = Self {
            measured_devices: Some(devices.to_vec()),
            measured_environment: None,
            measured_workload: None,
            devices: devices.to_vec(),
            samples,
            requested_pairs,
            cold,
            pairs,
            validated: false,
            reason: String::new(),
            cpu: None,
            candidate: None,
            median_speedup: None,
            speedup_ci95: None,
        };
        if let Some(error) = &report.cold.error {
            report.reason = format!("cold start: {error}");
        } else if let Some((index, error)) = report
            .pairs
            .iter()
            .enumerate()
            .find_map(|(i, pair)| pair.error.as_ref().map(|error| (i, error)))
        {
            report.reason = format!("pair {index}: {error}");
        } else if let Some((speedup, interval)) = report.recompute() {
            report.validated = true;
            report.median_speedup = Some(speedup);
            report.speedup_ci95 = Some(interval);
            report.cpu = Some(LayoutStats::new(
                samples,
                report.pairs.iter().map(|p| &p.cpu),
            ));
            report.candidate = Some(report.candidate_stats());
            report.reason = if interval[0] > 1.0 {
                "validated speedup".into()
            } else {
                "speedup lower bound does not exceed 1".into()
            };
        } else {
            report.reason = "incomplete calibration".into();
        }
        report
    }

    fn candidate_stats(&self) -> LayoutStats {
        LayoutStats::new(self.samples, self.pairs.iter().map(|p| &p.candidate))
    }

    fn recompute(&self) -> Option<(f64, [f64; 2])> {
        check_pair_count(self.requested_pairs).ok()?;
        let lanes = self.devices.len();
        if self.samples == 0
            || lanes == 0
            || self
                .devices
                .iter()
                .any(|d| d.capacity() == 0 || d.memory_limit_bytes() == 0)
            || self.pairs.len() != self.requested_pairs
            || !self.cold.cpu_first
            || !self.cold.complete(self.samples, lanes)
        {
            return None;
        }
        let mut timings = Vec::with_capacity(self.requested_pairs);
        for (index, pair) in self.pairs.iter().enumerate() {
            if pair.cpu_first != (index % 2 == 0) || !pair.complete(self.samples, lanes) {
                return None;
            }
            timings.push(DenseTimingPair {
                cpu_first: pair.cpu_first,
                cpu_ns: pair.cpu.elapsed_ns,
                candidate_ns: pair.candidate.elapsed_ns,
            });
        }
        Some(speedup_stats(&timings))
    }

    /// A score is evidence only; dispatch determines the actual session lifetime.
    pub fn score_for(&self, basis: TimingBasis) -> Option<f64> {
        let steady = self.eligible_score()?;
        match basis {
            TimingBasis::ColdStart => {
                let elapsed = self.cold.candidate.elapsed_ns;
                (elapsed < self.cold.cpu.elapsed_ns).then_some(elapsed as f64)
            }
            TimingBasis::SteadyState => Some(steady),
        }
    }

    /// Validated paired steady-state median, not permission to open a new session.
    pub fn eligible_score(&self) -> Option<f64> {
        if !self.validated || self.recompute()?.1[0] <= 1.0 {
            return None;
        }
        Some(self.candidate_stats().median_ns)
    }
}
