//! Per-instance calibration only. Reports are diagnostics, not dispatch policy.

use serde::Serialize;

use super::dense::{DenseBackend, DenseMatrix, DenseShape};
use super::{ComputeContext, ComputeError};

#[derive(Debug, Clone, Copy, Serialize)]
pub struct DenseTimingPair {
    pub cpu_first: bool,
    pub cpu_ns: u128,
    pub candidate_ns: u128,
}

#[derive(Debug, Clone, Serialize)]
pub struct DenseCalibration {
    pub selected: DenseBackend,
    pub candidate: DenseBackend,
    pub shape: DenseShape,
    /// Name of the returned resident executor.
    pub name: String,
    pub candidate_name: Option<String>,
    pub threads: usize,
    pub reason: String,
    pub requested_pairs: usize,
    /// Completed pairs in execution order, excluding warm-up.
    pub pairs: Vec<DenseTimingPair>,
    pub validated: bool,
    /// Median of CPU time divided by candidate time within each pair.
    pub median_speedup: Option<f64>,
    pub speedup_ci95: Option<[f64; 2]>,
}

impl DenseCalibration {
    fn fallback(mut self, cpu: DenseMatrix, reason: String) -> (DenseMatrix, Self) {
        self.reason = reason;
        (cpu, self)
    }
}

pub(super) fn check_pair_count(pairs: usize) -> Result<(), ComputeError> {
    if !(12..=128).contains(&pairs) {
        return Err(ComputeError::InvalidInput(
            "dense calibration needs 12..=128 pairs",
        ));
    }
    Ok(())
}

pub(super) fn median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    (sorted[(n - 1) / 2] + sorted[n / 2]) / 2.0
}

// For X ~ Bin(n, 1/2), take the largest k with P(X < k) <= 1/40.
// The one-based ranks [k, n+1-k] cover the median with probability >= 0.95
// for independent pairs from a common distribution. Pascal's triangle avoids
// intermediate products; each coefficient fits u128 even for n = 128.
pub(super) fn speedup_stats(pairs: &[DenseTimingPair]) -> (f64, [f64; 2]) {
    let mut ratios: Vec<_> = pairs
        .iter()
        .map(|p| p.cpu_ns as f64 / p.candidate_ns as f64)
        .collect();
    ratios.sort_unstable_by(f64::total_cmp);
    let n = ratios.len();
    let median = median(&ratios);
    let mut counts = vec![0u128; n / 2 + 1];
    counts[0] = 1;
    for row in 1..=n {
        for j in (1..=row.min(n / 2)).rev() {
            let previous = counts[j - 1];
            counts[j] += previous;
        }
    }
    // floor(2^n / 40), without forming 2^128. n >= 12 guarantees k >= 1.
    let mut remaining = (1u128 << (n - 1)) / 20;
    let mut k = 0;
    for count in counts {
        if count > remaining {
            break;
        }
        remaining -= count;
        k += 1;
    }
    (median, [ratios[k - 1], ratios[n - k]])
}

// Use the absolute dot-product scale, not the (possibly cancelled) result.
// Both executors can round products and sums. Dense preparation bounds inner
// by u32::MAX, so inner * epsilon is small even for the largest valid shape.
pub(super) fn tolerances(shape: DenseShape, left: &[f64], right: &[f64]) -> Vec<f64> {
    let DenseShape { rows, inner, cols } = shape;
    let factor = 4.0 * inner as f64 * f64::EPSILON;
    let mut bounds = Vec::with_capacity(rows * cols);
    for row in left.chunks_exact(inner) {
        for col in 0..cols {
            let scale: f64 = row
                .iter()
                .enumerate()
                .map(|(k, a)| (a * right[k * cols + col]).abs())
                .sum();
            bounds.push(factor * scale);
        }
    }
    bounds
}

pub(super) fn mismatch(cpu: &[f64], candidate: &[f64], bounds: &[f64]) -> Option<usize> {
    if cpu.len() != bounds.len() || candidate.len() != bounds.len() {
        return Some(cpu.len().min(candidate.len()).min(bounds.len()));
    }
    cpu.iter()
        .zip(candidate)
        .zip(bounds)
        .position(|((&a, &b), &limit)| {
            let error = (a - b).abs();
            !error.is_finite() || !limit.is_finite() || error > limit
        })
}

impl ComputeContext {
    /// Compare two resident executors on this workload and return the winner.
    /// Preparation is excluded; each timed apply includes upload and readback.
    /// Invalid inputs and CPU failures are errors, not evidence for a GPU.
    pub fn calibrate_dense(
        &self,
        candidate: DenseBackend,
        shape: DenseShape,
        left: &[f64],
        right: &[f64],
        pairs: usize,
    ) -> Result<(DenseMatrix, DenseCalibration), ComputeError> {
        if !matches!(
            candidate,
            DenseBackend::VulkanGpu | DenseBackend::CudaNative | DenseBackend::CudaCupy
        ) {
            return Err(ComputeError::InvalidInput("expected a physical dense GPU"));
        }
        check_pair_count(pairs)?;

        let mut cpu = self.prepare_dense(DenseBackend::Cpu, shape, left)?;
        let reference = cpu.apply(right)?;
        let mut report = DenseCalibration {
            selected: DenseBackend::Cpu,
            candidate,
            shape,
            name: cpu.name().to_owned(),
            candidate_name: None,
            threads: self.threads(),
            reason: String::new(),
            requested_pairs: pairs,
            pairs: Vec::with_capacity(pairs),
            validated: false,
            median_speedup: None,
            speedup_ci95: None,
        };
        let mut gpu = match self.prepare_dense(candidate, shape, left) {
            Ok(matrix) => matrix,
            Err(e) => return Ok(report.fallback(cpu, format!("candidate unavailable: {e}"))),
        };
        report.candidate_name = Some(gpu.name().to_owned());
        let _scratch = match self.reserve::<f64>(reference.len()) {
            Ok(reservation) => reservation,
            Err(e) => return Ok(report.fallback(cpu, format!("validation workspace: {e}"))),
        };
        let bounds = tolerances(shape, left, right);
        let warm = match gpu.apply(right) {
            Ok(values) => values,
            Err(e) => return Ok(report.fallback(cpu, format!("candidate warm-up failed: {e}"))),
        };
        if let Some(i) = mismatch(&reference, &warm, &bounds) {
            return Ok(report.fallback(cpu, format!("warm-up validation failed at output {i}")));
        }
        drop(warm);
        drop(reference);

        for index in 0..pairs {
            let cpu_first = index % 2 == 0;
            let (baseline, trial) = if cpu_first {
                (cpu.apply_profiled(right)?, gpu.apply_profiled(right))
            } else {
                let trial = gpu.apply_profiled(right);
                (cpu.apply_profiled(right)?, trial)
            };
            let trial = match trial {
                Ok(run) => run,
                Err(e) => {
                    return Ok(
                        report.fallback(cpu, format!("candidate failed in pair {index}: {e}"))
                    );
                }
            };
            report.pairs.push(DenseTimingPair {
                cpu_first,
                cpu_ns: baseline.elapsed_ns,
                candidate_ns: trial.elapsed_ns,
            });
            if let Some(i) = mismatch(&baseline.values, &trial.values, &bounds) {
                let reason = format!("pair {index} validation failed at output {i}");
                return Ok(report.fallback(cpu, reason));
            }
            if baseline.elapsed_ns == 0 || trial.elapsed_ns == 0 {
                return Ok(report.fallback(cpu, format!("zero-duration timing in pair {index}")));
            }
        }

        report.validated = true;
        let (median, interval) = speedup_stats(&report.pairs);
        report.median_speedup = Some(median);
        report.speedup_ci95 = Some(interval);
        if interval[0] > 1.0 {
            report.selected = candidate;
            report.name = gpu.name().to_owned();
            report.reason = "validated candidate: speedup lower bound exceeds 1".into();
            Ok((gpu, report))
        } else {
            Ok(report.fallback(cpu, "speedup lower bound does not exceed 1".into()))
        }
    }
}
