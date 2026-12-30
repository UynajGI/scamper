mod records;

use std::sync::Arc;
use std::time::Instant;

use crate::compute::adaptive::{AdaptiveReport, RetryPolicy};
use crate::compute::calibration::{check_pair_count, mismatch, tolerances};
use crate::compute::dense::DenseShape;
use crate::compute::fleet::{DevicePool, DeviceSpec};
use crate::compute::{ComputeContext, ComputeError, Usage};

pub use records::{LayoutMeasurement, LayoutPair, LayoutRun, LayoutStats};

pub fn cpu_layout(host: &ComputeContext, len: usize) -> Vec<DeviceSpec> {
    // The CPU resident executor parallelizes the entire output on the host pool.
    vec![DeviceSpec::Cpu {
        capacity: len.max(1),
        memory_limit_bytes: host.memory_limit_bytes(),
    }]
}

// One private accounting scope per side of a paired comparison. Initialization
// belongs to the cold clock; subsequent pairs keep the worker and its charges.
struct Trial<W> {
    scope: ComputeContext,
    worker: Option<W>,
}

impl<W> Trial<W> {
    fn new(host: &ComputeContext) -> Self {
        let mut scope = host.clone();
        scope.usage = Arc::new(Usage {
            parent: Some((Arc::clone(&host.usage), host.memory_limit_bytes())),
            ..Usage::default()
        });
        Self {
            scope,
            worker: None,
        }
    }
}

fn timed<T, W>(
    trial: &mut Trial<W>,
    devices: &[DeviceSpec],
    len: usize,
    init: &impl Fn(DevicePool) -> Result<W, ComputeError>,
    execute: &impl Fn(&mut W) -> Result<(Vec<T>, AdaptiveReport), ComputeError>,
) -> (LayoutRun, Result<Vec<T>, ComputeError>) {
    let scope = &trial.scope;
    // Reset only this private peak, never the live count or any ancestor.
    scope
        .usage
        .peak
        .store(scope.reserved_bytes(), std::sync::atomic::Ordering::Relaxed);
    let start = Instant::now();
    let result = match &mut trial.worker {
        Some(worker) => execute(worker),
        None => DevicePool::new(scope, devices)
            .and_then(init)
            .and_then(|worker| execute(trial.worker.insert(worker))),
    };
    let mut run = LayoutRun {
        elapsed_ns: start.elapsed().as_nanos(),
        peak_reserved_bytes: scope.peak_reserved_bytes(),
        ..LayoutRun::default()
    };
    let values = result.and_then(|(values, report)| {
        run.committed = report.committed;
        run.retries = report.retries;
        run.failed_slots = report.failed_slots;
        run.lane_samples = report.slots.iter().map(|slot| slot.committed).collect();
        if run.elapsed_ns == 0 {
            return Err(ComputeError::Execution("zero-duration batch".into()));
        }
        if run.peak_reserved_bytes == 0 {
            return Err(ComputeError::Execution(
                "no measured pool reservation".into(),
            ));
        }
        if run.lane_samples.contains(&0) {
            return Err(ComputeError::Execution("untested device in layout".into()));
        }
        if report.stopped
            || values.len() != len
            || !run.complete(len, devices.len())
            || report
                .slots
                .iter()
                .any(|s| s.assigned != s.committed || s.evaluated != s.committed)
        {
            return Err(ComputeError::Execution(
                "incomplete or reassigned batch".into(),
            ));
        }
        Ok(values)
    });
    if values.is_err() {
        trial.worker = None;
    }
    (run, values)
}

fn check_request(
    len: usize,
    layouts: &[Vec<DeviceSpec>],
    pairs: usize,
) -> Result<(), ComputeError> {
    check_pair_count(pairs)?;
    if len == 0 || layouts.is_empty() {
        return Err(ComputeError::InvalidInput(
            "empty calibration workload or layouts",
        ));
    }
    Ok(())
}

/// Reuses each pool's lane contexts. Resources created inside the callback
/// are the callback's responsibility; use `calibrate_batch_dense` for GEMM.
pub fn calibrate_layouts<T>(
    host: &ComputeContext,
    len: usize,
    candidates: &[Vec<DeviceSpec>],
    pairs: usize,
    execute: impl Fn(&DevicePool) -> Result<(Vec<T>, AdaptiveReport), ComputeError>,
    validate: impl Fn(&[T], &[T]) -> Result<(), ComputeError>,
) -> Result<Vec<LayoutMeasurement>, ComputeError> {
    calibrate_with(
        host,
        len,
        candidates,
        pairs,
        Ok,
        |pool| execute(pool),
        validate,
    )
}

fn calibrate_with<T, W>(
    host: &ComputeContext,
    len: usize,
    candidates: &[Vec<DeviceSpec>],
    pairs: usize,
    init: impl Fn(DevicePool) -> Result<W, ComputeError>,
    execute: impl Fn(&mut W) -> Result<(Vec<T>, AdaptiveReport), ComputeError>,
    validate: impl Fn(&[T], &[T]) -> Result<(), ComputeError>,
) -> Result<Vec<LayoutMeasurement>, ComputeError> {
    check_request(len, candidates, pairs)?;
    let baseline = cpu_layout(host, len);
    let mut identities = std::collections::BTreeMap::new();
    let mut reports = Vec::with_capacity(candidates.len());
    for devices in candidates {
        let mut cpu_trial = Trial::new(host);
        let mut candidate_trial = Trial::new(host);
        let mut cpu_run = || {
            let (record, result) = timed(&mut cpu_trial, &baseline, len, &init, &execute);
            result.map(|values| (record, values))
        };
        let mut run = || timed(&mut candidate_trial, devices, len, &init, &execute);
        let mut compare = |cpu_first| {
            let ((cpu, reference), (candidate, trial)) = if cpu_first {
                (cpu_run()?, run())
            } else {
                let trial = run();
                (cpu_run()?, trial)
            };
            let result = trial.and_then(|values| validate(&reference, &values));
            Ok::<_, ComputeError>(LayoutPair {
                cpu_first,
                cpu,
                candidate,
                validated: result.is_ok(),
                error: result.err().map(|e| e.to_string()),
            })
        };
        let cold = compare(true)?;
        let mut samples = Vec::with_capacity(pairs);
        if cold.error.is_none() {
            for index in 0..pairs {
                let pair = compare(index % 2 == 0)?;
                let failed = pair.error.is_some();
                samples.push(pair);
                if failed {
                    break;
                }
            }
        }
        let mut report = LayoutMeasurement::new(devices, len, pairs, cold, samples);
        // Probe after the pairs so identity lookup cannot warm the cold run.
        report.measured_environment = super::Environment::capture_cached(
            host,
            std::slice::from_ref(devices),
            &mut identities,
        )
        .ok();
        reports.push(report);
    }
    Ok(reports)
}

pub fn calibrate_batch_dense(
    host: &ComputeContext,
    shape: DenseShape,
    left: &[Vec<f64>],
    right: &[Vec<f64>],
    candidates: &[Vec<DeviceSpec>],
    pairs: usize,
) -> Result<Vec<LayoutMeasurement>, ComputeError> {
    check_request(left.len(), candidates, pairs)?;
    let DenseShape { rows, inner, cols } = shape;
    if rows == 0 || inner == 0 || cols == 0 || left.len() != right.len() {
        return Err(ComputeError::InvalidInput("invalid batch dimensions"));
    }
    let a = rows.checked_mul(inner).ok_or(ComputeError::ShapeOverflow)?;
    let b = inner.checked_mul(cols).ok_or(ComputeError::ShapeOverflow)?;
    let out = rows.checked_mul(cols).ok_or(ComputeError::ShapeOverflow)?;
    for (items, width) in [(left, a), (right, b)] {
        if items.iter().any(|item| item.len() != width) {
            return Err(ComputeError::InvalidInput("invalid batch matrix length"));
        }
        if items.iter().flatten().any(|x| !x.is_finite()) {
            return Err(ComputeError::NonFinite("batch input"));
        }
    }
    // Check the baseline's whole-batch resident arena before allocating bounds.
    a.checked_add(b)
        .and_then(|n| n.checked_add(out))
        .and_then(|n| n.checked_mul(left.len()))
        .filter(|&n| n <= i32::MAX as usize)
        .ok_or(ComputeError::ShapeOverflow)?;
    let _scratch = host.reserve::<f64>(out * left.len())?;
    let bounds: Vec<_> = left
        .iter()
        .zip(right)
        .map(|(a, b)| tolerances(shape, a, b))
        .collect();
    if bounds.iter().flatten().any(|v| !v.is_finite()) {
        return Err(ComputeError::NonFinite("batch validation bound"));
    }
    let mut reports = calibrate_with(
        host,
        left.len(),
        candidates,
        pairs,
        |pool| pool.dense_workers(shape, left.len()),
        |workers| workers.execute(left, right, RetryPolicy::FailFast),
        |cpu, trial| {
            let products = cpu.iter().zip(trial).zip(&bounds);
            for (id, ((expected, actual), limits)) in products.enumerate() {
                if let Some(i) = mismatch(expected, actual, limits) {
                    return Err(ComputeError::Execution(format!(
                        "batch validation failed at sample {id}, output {i}"
                    )));
                }
            }
            Ok(())
        },
    )?;
    for report in &mut reports {
        report.measured_workload = Some(super::Workload::batch_dense(shape, left.len()));
    }
    Ok(reports)
}
