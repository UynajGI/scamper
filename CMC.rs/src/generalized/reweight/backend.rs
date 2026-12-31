//! Joint reductions over normalized bin probabilities.

use carlo_rs::compute::dense::DenseShape;
use carlo_rs::compute::resident::ResidentBackend;
use carlo_rs::compute::{ComputeContext, ComputeError};

use super::{
    canonical_weights, finish_reweighting, validate_observable, CanonicalReweighting,
    GeneralizedError, LogDensityOfStates, MacrostateAxis,
};
use crate::generalized::Histogram;

/// One mean or validation error per observable, in input order.
pub type ObservableMeans = Vec<Result<f64, GeneralizedError>>;

/// The canonical probability histogram and thermodynamics, plus tabulated means.
#[derive(Debug, Clone, PartialEq)]
pub struct ReweightedObservables {
    pub estimate: CanonicalReweighting,
    pub means: ObservableMeans,
}

/// Reweight in beta order, including duplicates. Unlike the first-error context
/// API, retain each beta's error. Only workspace and backend errors abort the batch.
pub fn canonical_reweight_many_with_backend<A: MacrostateAxis>(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    axis: &A,
    log_density: &LogDensityOfStates,
    betas: &[f64],
) -> Result<Vec<Result<CanonicalReweighting, GeneralizedError>>, ComputeError> {
    let rows =
        canonical_reweight_observables_with_backend(ctx, backend, axis, log_density, betas, &[])?;
    Ok(rows
        .into_iter()
        .map(|row| row.map(|r| r.estimate))
        .collect())
}

/// Reduce relative energy and all bin-aligned observables in one resident GEMM.
/// Log weights, normalization and centered fluctuations use the scalar host path.
/// A malformed observable fails only its own column, even at zero-probability bins.
pub fn canonical_reweight_observables_with_backend<A: MacrostateAxis>(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    axis: &A,
    log_density: &LogDensityOfStates,
    betas: &[f64],
    observables: &[&[f64]],
) -> Result<Vec<Result<ReweightedObservables, GeneralizedError>>, ComputeError> {
    if betas.is_empty() {
        return Ok(Vec::new());
    }
    let bins = log_density.bins();
    let count = product(betas.len(), bins)?;
    let _probabilities = ctx.reserve::<f64>(count)?;
    let _rows = ctx.reserve::<Result<ReweightedObservables, GeneralizedError>>(betas.len())?;
    let weights = {
        let _logs = ctx.reserve::<f64>(product(betas.len().min(ctx.threads()), bins)?)?;
        ctx.map_indexed(betas.len(), |i| {
            canonical_weights(axis, log_density, betas[i])
        })
    };
    let Some(first) = weights.iter().flatten().next() else {
        return Ok(weights
            .into_iter()
            .enumerate()
            .map(|(i, row)| Err(beta_error(i, row.err().expect("no valid weights"))))
            .collect());
    };

    let _packed = ctx.reserve::<f64>(count)?;
    let mut packed = vec![0.0; count];
    for (row, weights) in packed.chunks_exact_mut(bins).zip(&weights) {
        if let Ok(weights) = weights {
            row.copy_from_slice(&weights.probabilities);
        }
    }
    let _energy = ctx.reserve::<f64>(bins)?;
    let mut energy = vec![0.0; bins];
    for (bin, value) in energy.iter_mut().enumerate() {
        if log_density.is_visited(bin) {
            *value = axis.center(bin) - first.reference;
        }
    }
    let cols = observables
        .len()
        .checked_add(1)
        .ok_or(ComputeError::ShapeOverflow)?;
    let _columns = ctx.reserve::<&[f64]>(cols)?;
    let mut columns = Vec::with_capacity(cols);
    columns.extend_from_slice(observables);
    columns.push(&energy);
    let reduced = reduce(ctx, backend, &packed, bins, &columns)?;
    Ok(weights
        .into_iter()
        .zip(reduced)
        .enumerate()
        .map(|(i, (weights, mut means))| {
            weights
                .and_then(|weights| {
                    let relative_mean = means.pop().expect("energy column")?;
                    let estimate = finish_reweighting(axis, betas[i], weights, relative_mean)?;
                    Ok(ReweightedObservables { estimate, means })
                })
                .map_err(|error| beta_error(i, error))
        })
        .collect())
}

fn beta_error(index: usize, error: GeneralizedError) -> GeneralizedError {
    GeneralizedError::new(format!("beta[{index}]: {error}"))
}

/// Compute `sum(count_i * value_i) / total` for each histogram and observable.
/// The first histogram sets the common bin count. Empty or mismatched histograms
/// fail in place; invalid observable columns do not discard the other means.
pub fn histogram_observables_with_backend(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    histograms: &[Histogram],
    observables: &[&[f64]],
) -> Result<Vec<Result<ObservableMeans, GeneralizedError>>, ComputeError> {
    let Some(first) = histograms.first() else {
        return Ok(Vec::new());
    };
    let bins = first.bins();
    let _rows = ctx.reserve::<Result<ObservableMeans, GeneralizedError>>(histograms.len())?;
    let count = product(histograms.len(), bins)?;
    let _packed = ctx.reserve::<f64>(count)?;
    let mut packed = vec![0.0; count];
    let mut rows = Vec::with_capacity(histograms.len());
    for (i, (row, histogram)) in packed.chunks_exact_mut(bins).zip(histograms).enumerate() {
        if histogram.bins() != bins || histogram.total() == 0 {
            rows.push(Err(GeneralizedError::new(format!(
                "histogram[{i}]: empty histogram or different bin count"
            ))));
            continue;
        }
        for (weight, &count) in row.iter_mut().zip(histogram.counts()) {
            *weight = count as f64 / histogram.total() as f64;
        }
        rows.push(Ok(Vec::new()));
    }
    if !observables.is_empty() && rows.iter().any(Result::is_ok) {
        let reduced = reduce(ctx, backend, &packed, bins, observables)?;
        for (row, means) in rows.iter_mut().zip(reduced) {
            if let Ok(values) = row {
                *values = means;
            }
        }
    }
    Ok(rows)
}

fn product(a: usize, b: usize) -> Result<usize, ComputeError> {
    a.checked_mul(b).ok_or(ComputeError::ShapeOverflow)
}

// [distribution, bin] × [observable, bin]^T. Invalid inputs occupy zero
// rows/columns so neither a failed upload nor compaction can disturb ordering.
fn reduce(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    probabilities: &[f64],
    bins: usize,
    observables: &[&[f64]],
) -> Result<Vec<ObservableMeans>, ComputeError> {
    let shape = DenseShape {
        rows: probabilities.len() / bins,
        inner: bins,
        cols: observables.len(),
    };
    let table_len = product(shape.cols, bins)?;
    let output_len = product(shape.rows, shape.cols)?;
    let capacity = probabilities
        .len()
        .checked_add(table_len)
        .and_then(|len| len.checked_add(output_len))
        .ok_or(ComputeError::ShapeOverflow)?;
    let _table = ctx.reserve::<f64>(table_len)?;
    let _scales = ctx.reserve::<Result<f64, GeneralizedError>>(shape.cols)?;
    let _readback = ctx.reserve::<f64>(output_len)?;
    let _means = ctx.reserve::<Result<f64, GeneralizedError>>(output_len)?;
    let _rows = ctx.reserve::<ObservableMeans>(shape.rows)?;
    let mut session = ctx.resident(backend, capacity)?;
    let left = session.allocate(probabilities.len())?;
    let right = session.allocate(table_len)?;
    let output = session.allocate(output_len)?;
    let mut table = vec![0.0; table_len];
    let scales = fill_observable_table(&mut table, bins, observables);
    session.upload(left, probabilities)?;
    session.upload(right, &table)?;
    session.gemm(output, left, right, shape, false, true)?;
    let products = session.download(output)?;
    Ok(products
        .chunks_exact(shape.cols)
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .zip(&scales)
                .enumerate()
                .map(|(j, (&value, scale))| {
                    let mean = value / scale.clone()?;
                    if !mean.is_finite() {
                        return Err(GeneralizedError::new(format!(
                            "row[{i}] observable[{j}]: non-finite weighted mean"
                        )));
                    }
                    Ok(mean)
                })
                .collect()
        })
        .collect())
}

fn fill_observable_table(
    table: &mut [f64],
    bins: usize,
    observables: &[&[f64]],
) -> Vec<Result<f64, GeneralizedError>> {
    let mut scales = Vec::with_capacity(observables.len());
    for (j, (column, &values)) in table.chunks_exact_mut(bins).zip(observables).enumerate() {
        if let Err(error) = validate_observable(values, bins) {
            scales.push(Err(GeneralizedError::new(format!(
                "observable[{j}]: {error}"
            ))));
            continue;
        }
        // Give the normalized dot product headroom near MAX: the resident
        // download rejects the entire matrix if even one cell overflows.
        let scale = if values.iter().any(|v| v.abs() > f64::MAX / 2.0) {
            0.5
        } else {
            1.0
        };
        for (dst, &value) in column.iter_mut().zip(values) {
            *dst = value * scale;
        }
        scales.push(Ok(scale));
    }
    scales
}
