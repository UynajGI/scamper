use super::{increasing, scaling, Curve, Outcome, Point};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrossingRequest {
    pub request_id: String,
    /// Source IDs correspond positionally to curves, without sorting by size.
    pub sources: [String; 2],
    pub curves: [Curve; 2],
    pub requested_interval: [f64; 2],
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CrossingStatus {
    Ok,
    InvalidInput,
    InsufficientPoints,
    NoCommonCoverage,
    OutsideRequest,
    CalculationFailed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossingRow {
    pub request_id: String,
    pub sizes: [usize; 2],
    pub sources: [String; 2],
    pub requested_interval: [f64; 2],
    pub common_interval: Option<[f64; 2]>,
    pub effective_interval: Option<[f64; 2]>,
    pub tolerance: f64,
    pub status: CrossingStatus,
    pub reason: Option<String>,
    /// Isolated roots only, in ascending beta order. None denotes failure.
    pub crossings: Option<Vec<f64>>,
    /// Maximal closed coincident intervals, excluding singleton contacts.
    pub coincident_intervals: Option<Vec<[f64; 2]>>,
}

pub(super) fn default_tolerance() -> f64 {
    1e-14
}

pub(super) fn analyze(requests: &[CrossingRequest], tolerance: f64) -> Result<Outcome, String> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err("tolerance must be finite and nonnegative".into());
    }
    let mut ids = HashSet::new();
    for item in requests {
        if item.request_id.trim().is_empty() || !ids.insert(&item.request_id) {
            return Err(format!(
                "expected unique nonblank request_id, got {:?}",
                item.request_id
            ));
        }
    }
    let rows = requests
        .iter()
        .map(|item| analyze_pair(item, tolerance))
        .collect();
    Ok(Outcome::BatchCrossings { rows, tolerance })
}

impl CrossingRow {
    fn failed(mut self, status: CrossingStatus, reason: impl Into<String>) -> Self {
        self.status = status;
        self.reason = Some(reason.into());
        self
    }
}

fn analyze_pair(item: &CrossingRequest, tolerance: f64) -> CrossingRow {
    use CrossingStatus::{
        CalculationFailed, InsufficientPoints, InvalidInput, NoCommonCoverage, OutsideRequest,
    };
    let [a, b] = &item.curves;
    let [start, end] = item.requested_interval;
    let mut row = CrossingRow {
        request_id: item.request_id.clone(),
        sizes: [a.size, b.size],
        sources: item.sources.clone(),
        requested_interval: item.requested_interval,
        common_interval: None,
        effective_interval: None,
        tolerance,
        status: CrossingStatus::Ok,
        reason: None,
        crossings: None,
        coincident_intervals: None,
    };
    if !start.is_finite() || !end.is_finite() || start > end {
        return row.failed(
            InvalidInput,
            "expected a finite closed interval with start <= end",
        );
    }
    if a.size == 0 || b.size == 0 || a.size == b.size {
        return row.failed(InvalidInput, "expected two distinct positive sizes");
    }
    for (source, curve) in item.sources.iter().zip(&item.curves) {
        if source.trim().is_empty() {
            return row.failed(InvalidInput, format!("missing source for L={}", curve.size));
        }
        if curve.beta.len() != curve.values.len()
            || !increasing(&curve.beta)
            || curve.values.iter().any(|v| !v.is_finite())
        {
            return row.failed(
                InvalidInput,
                format!(
                    "{source}: expected strictly increasing finite beta and matching finite values"
                ),
            );
        }
        if curve.beta.len() < 2 {
            return row.failed(
                InsufficientPoints,
                format!("{source}: need at least two points for interpolation"),
            );
        }
    }
    let left = a.beta[0].max(b.beta[0]);
    let right = a.beta[a.beta.len() - 1].min(b.beta[b.beta.len() - 1]);
    if left > right {
        return row.failed(NoCommonCoverage, "curves have no common beta coverage");
    }
    row.common_interval = Some([left, right]);
    let lo = left.max(start);
    let hi = right.min(end);
    if lo > hi {
        return row.failed(
            OutsideRequest,
            "requested interval does not intersect common coverage",
        );
    }
    row.effective_interval = Some([lo, hi]);
    match search(a, b, lo, hi, tolerance) {
        Err(reason) => row.failed(CalculationFailed, reason),
        Ok(found) => {
            row.crossings = Some(found.points);
            row.coincident_intervals = Some(found.segments);
            row
        }
    }
}

/// Called only inside the closed measured domain of a validated curve.
fn interpolate(curve: &Curve, x: f64) -> Result<f64, String> {
    let i = curve.beta.partition_point(|&beta| beta < x);
    if curve.beta[i] == x {
        return Ok(curve.values[i]);
    }
    let width = curve.beta[i] - curve.beta[i - 1];
    if !width.is_finite() {
        return Err(format!(
            "beta span overflow for L={} at beta={x}",
            curve.size
        ));
    }
    let t = (x - curve.beta[i - 1]) / width;
    Ok((1.0 - t) * curve.values[i - 1] + t * curve.values[i])
}

#[derive(Default)]
struct Intersections {
    points: Vec<f64>,
    segments: Vec<[f64; 2]>,
}

fn search(a: &Curve, b: &Curve, lo: f64, hi: f64, tolerance: f64) -> Result<Intersections, String> {
    // The difference is linear between consecutive knots of the union.
    let mut knots = vec![lo, hi];
    for curve in [a, b] {
        knots.extend(curve.beta.iter().copied().filter(|&x| lo < x && x < hi));
    }
    knots.sort_unstable_by(f64::total_cmp);
    knots.dedup();
    let mut first = Vec::with_capacity(knots.len());
    let mut second = Vec::with_capacity(knots.len());
    for beta in knots {
        let y = interpolate(a, beta)?;
        let z = interpolate(b, beta)?;
        let delta = y - z;
        if !delta.is_finite() {
            return Err(format!("nonfinite interpolated difference at beta={beta}"));
        }
        // Snap only ordinate differences, never nearby beta coordinates.
        first.push(Point {
            l: a.size,
            beta,
            value: if delta.abs() <= tolerance { z } else { y },
        });
        second.push(Point {
            l: b.size,
            beta,
            value: z,
        });
    }
    let mut found = Intersections::default();
    if lo == hi {
        if first[0].value == second[0].value {
            found.points.push(lo);
        }
        return Ok(found);
    }
    for root in scaling::crossings(&first, &second).map_err(|e| e.to_string())? {
        if let Some(x) = root.beta {
            if !x.is_finite() {
                return Err("nonfinite interpolated crossing".into());
            }
            found.points.push(x.clamp(root.bracket[0], root.bracket[1]));
        } else {
            found.segments.push(root.bracket);
        }
    }
    Ok(found)
}
