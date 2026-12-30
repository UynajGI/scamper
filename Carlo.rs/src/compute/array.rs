//! Deterministic CPU array operations. Floating inputs (including masked-out
//! values) and results must be finite. User functions should be pure: the order
//! of calls is unspecified, but result order never depends on the worker count.

use std::cmp::Ordering;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use rayon::prelude::*;

use super::buffer::{Buffer, BufferView};
use super::{ComputeContext, ComputeError};

const BLOCK: usize = 2048;

/// Neumaier summation. Keep both parts when combining fixed logical blocks.
#[derive(Clone, Copy, Default)]
struct Accumulator {
    sum: f64,
    correction: f64,
}

impl Accumulator {
    fn add(&mut self, x: f64) {
        let next = self.sum + x;
        self.correction += if self.sum.abs() >= x.abs() {
            (self.sum - next) + x
        } else {
            (x - next) + self.sum
        };
        self.sum = next;
    }

    fn merge(&mut self, other: Self) {
        self.add(other.sum);
        self.add(other.correction);
    }

    fn value(self) -> f64 {
        self.sum + self.correction
    }
}

fn accumulate(values: impl Iterator<Item = f64>) -> Accumulator {
    let mut total = Accumulator::default();
    for value in values {
        total.add(value);
    }
    total
}

pub(super) fn compensated(values: impl Iterator<Item = f64>) -> f64 {
    accumulate(values).value()
}

pub(super) fn finite(values: &[f64], name: &'static str) -> Result<(), ComputeError> {
    if values.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(ComputeError::NonFinite(name))
    }
}

pub(super) fn validate_offsets(offsets: &[usize], len: usize) -> Result<(), ComputeError> {
    if offsets.first() != Some(&0) || offsets.last() != Some(&len) || !offsets.is_sorted() {
        return Err(ComputeError::InvalidInput("invalid segment offsets"));
    }
    Ok(())
}

pub(super) fn map_finite(
    ctx: &ComputeContext,
    n: usize,
    name: &'static str,
    f: impl Fn(usize) -> f64 + Sync + Send,
) -> Result<Vec<f64>, ComputeError> {
    let _output = ctx.reserve::<f64>(n)?;
    let result = ctx.map_indexed(n, f);
    finite(&result, name)?;
    Ok(result)
}

// An explicit original-position tie break gives stable order without a merge buffer.
pub(super) fn stable_order(
    ctx: &ComputeContext,
    len: usize,
    compare: impl Fn(usize, usize) -> Ordering + Sync,
) -> Result<Buffer<usize>, ComputeError> {
    let mut order = ctx.filled_buffer(&[len], 0usize)?;
    for (i, slot) in order.as_mut_slice().iter_mut().enumerate() {
        *slot = i;
    }
    let cmp = |&i: &usize, &j: &usize| compare(i, j).then(i.cmp(&j));
    if ctx.threads() == 1 {
        order.as_mut_slice().sort_unstable_by(cmp);
    } else {
        ctx.install(|| order.as_mut_slice().par_sort_unstable_by(cmp));
    }
    Ok(order)
}

impl ComputeContext {
    fn reduce_terms(
        &self,
        n: usize,
        term: impl Fn(usize) -> f64 + Sync,
        name: &'static str,
    ) -> Result<f64, ComputeError> {
        let value = if n <= BLOCK {
            compensated((0..n).map(term))
        } else {
            let blocks = n.div_ceil(BLOCK);
            let _scratch = self.reserve::<Accumulator>(blocks)?;
            let partials = self.map_indexed(blocks, |b| {
                let start = b * BLOCK;
                accumulate((start..n.min(start + BLOCK)).map(&term))
            });
            let mut total = Accumulator::default();
            for part in partials {
                total.merge(part);
            }
            total.value()
        };
        finite(&[value], name)?;
        Ok(value)
    }

    /// Compensated sum in fixed block order. The empty sum is zero.
    pub fn sum(&self, x: &[f64]) -> Result<f64, ComputeError> {
        self.reduce_terms(x.len(), |i| x[i], "sum")
    }

    /// Sum of pairwise products. Empty vectors yield zero; overflow is an error.
    pub fn dot(&self, x: &[f64], y: &[f64]) -> Result<f64, ComputeError> {
        if x.len() != y.len() {
            return Err(ComputeError::InvalidInput("dot length mismatch"));
        }
        self.reduce_terms(x.len(), |i| x[i] * y[i], "dot")
    }

    /// Apply a unary operation, preserving length and order.
    pub fn elementwise(
        &self,
        x: &[f64],
        op: impl Fn(f64) -> f64 + Sync,
    ) -> Result<Vec<f64>, ComputeError> {
        finite(x, "elementwise input")?;
        map_finite(self, x.len(), "elementwise result", |i| op(x[i]))
    }

    /// Apply a binary operation to two equal-length vectors.
    pub fn zip_map(
        &self,
        x: &[f64],
        y: &[f64],
        op: impl Fn(f64, f64) -> f64 + Sync,
    ) -> Result<Vec<f64>, ComputeError> {
        if x.len() != y.len() {
            return Err(ComputeError::InvalidInput("zip length mismatch"));
        }
        finite(x, "zip input")?;
        finite(y, "zip input")?;
        map_finite(self, x.len(), "zip result", |i| op(x[i], y[i]))
    }

    /// Broadcast two views to an explicit row-major output shape. Missing leading
    /// axes and singleton axes expand without materializing either operand.
    /// An empty output reads neither input and never invokes `op`.
    pub fn broadcast(
        &self,
        x: BufferView<'_, f64>,
        y: BufferView<'_, f64>,
        shape: &[usize],
        op: impl Fn(f64, f64) -> f64 + Sync,
    ) -> Result<Vec<f64>, ComputeError> {
        for view in [&x, &y] {
            if view.shape().len() > shape.len()
                || view
                    .shape()
                    .iter()
                    .rev()
                    .zip(shape.iter().rev())
                    .any(|(&dim, &out)| dim != 1 && dim != out)
            {
                return Err(ComputeError::InvalidInput("incompatible broadcast axes"));
            }
        }
        let mut result = self.filled_buffer(shape, 0.0)?;
        let apply = |(i, slot): (usize, &mut f64)| {
            let a = *x.broadcast_at(shape, i);
            let b = *y.broadcast_at(shape, i);
            *slot = if a.is_finite() && b.is_finite() {
                op(a, b)
            } else {
                f64::NAN
            };
        };
        if self.threads() == 1 {
            result.as_mut_slice().iter_mut().enumerate().for_each(apply);
        } else {
            self.install(|| {
                result
                    .as_mut_slice()
                    .par_iter_mut()
                    .enumerate()
                    .for_each(apply)
            });
        }
        finite(result.as_slice(), "broadcast")?;
        Ok(result.into_vec())
    }

    /// Select true positions in input order; no matches produce an empty vector.
    pub fn mask(&self, x: &[f64], mask: &[bool]) -> Result<Vec<f64>, ComputeError> {
        if x.len() != mask.len() {
            return Err(ComputeError::InvalidInput("mask length mismatch"));
        }
        finite(x, "mask input")?;
        let count = |bits: &[bool]| bits.iter().filter(|&&keep| keep).count();
        let selected = |i: usize| mask[i].then_some(x[i]);
        if self.threads() == 1 || x.len() <= BLOCK {
            let len = count(mask);
            let _output = self.reserve::<f64>(len)?;
            let mut result = Vec::with_capacity(len);
            result.extend((0..x.len()).filter_map(selected));
            return Ok(result);
        }

        // Split by the number of matches, not the input length. Each worker
        // then owns a disjoint slice of the final result in logical order.
        let blocks = x.len().div_ceil(BLOCK);
        let _counts = self.reserve::<usize>(blocks)?;
        let counts = self.map_indexed(blocks, |b| {
            let start = b * BLOCK;
            count(&mask[start..x.len().min(start + BLOCK)])
        });
        let mut output = self.filled_buffer(&[counts.iter().sum()], 0.0)?;
        let _slices = self.reserve::<&mut [f64]>(blocks)?;
        let mut slices = Vec::with_capacity(blocks);
        let mut rest = output.as_mut_slice();
        for n in counts {
            let (chunk, tail) = rest.split_at_mut(n);
            slices.push(chunk);
            rest = tail;
        }
        self.install(|| {
            slices.into_par_iter().enumerate().for_each(|(b, chunk)| {
                let start = b * BLOCK;
                let values = (start..x.len().min(start + BLOCK)).filter_map(selected);
                for (slot, value) in chunk.iter_mut().zip(values) {
                    *slot = value;
                }
            })
        });
        Ok(output.into_vec())
    }

    /// Offsets start at zero, end at `x.len()` and may repeat for empty sums.
    pub fn segmented_sum(&self, x: &[f64], offsets: &[usize]) -> Result<Vec<f64>, ComputeError> {
        validate_offsets(offsets, x.len())?;
        map_finite(self, offsets.len() - 1, "segmented sum", |i| {
            compensated(x[offsets[i]..offsets[i + 1]].iter().copied())
        })
    }

    /// Inclusive scan. Compute block carries in logical order, then replay each
    /// block from its compensated carry, using the same partition in both modes.
    pub fn prefix_sum(&self, x: &[f64]) -> Result<Vec<f64>, ComputeError> {
        let mut output = self.filled_buffer(&[x.len()], 0.0)?;
        let blocks = x.len().div_ceil(BLOCK);
        let _scratch = self.reserve::<Accumulator>(blocks)?;
        let mut carries = self.map_indexed(blocks, |b| {
            let start = b * BLOCK;
            accumulate(x[start..x.len().min(start + BLOCK)].iter().copied())
        });
        let mut total = Accumulator::default();
        for carry in &mut carries {
            let part = *carry;
            *carry = total;
            total.merge(part);
        }
        let scan = |(b, chunk): (usize, &mut [f64])| {
            let mut acc = carries[b];
            for (slot, &value) in chunk.iter_mut().zip(&x[b * BLOCK..]) {
                acc.add(value);
                *slot = acc.value();
            }
        };
        if self.threads() == 1 {
            output
                .as_mut_slice()
                .chunks_mut(BLOCK)
                .enumerate()
                .for_each(scan);
        } else {
            self.install(|| {
                output
                    .as_mut_slice()
                    .par_chunks_mut(BLOCK)
                    .enumerate()
                    .for_each(scan)
            });
        }
        finite(output.as_slice(), "prefix sum")?;
        Ok(output.into_vec())
    }

    /// Count discrete labels in `0..bins`. Zero bins require empty input.
    pub fn histogram(&self, labels: &[usize], bins: usize) -> Result<Vec<usize>, ComputeError> {
        if labels.iter().any(|&i| i >= bins) {
            return Err(ComputeError::InvalidInput("histogram label out of range"));
        }
        let mut counts = self.filled_buffer(&[bins], 0usize)?;
        if self.threads() == 1 || labels.is_empty() {
            for &i in labels {
                counts.as_mut_slice()[i] += 1;
            }
        } else {
            let _scratch = self.reserve::<AtomicUsize>(bins)?;
            let bins = self.map_indexed(bins, |_| AtomicUsize::new(0));
            self.install(|| {
                labels.par_iter().for_each(|&i| {
                    bins[i].fetch_add(1, Relaxed);
                })
            });
            for (slot, bin) in counts.as_mut_slice().iter_mut().zip(bins) {
                *slot = bin.into_inner();
            }
        }
        Ok(counts.into_vec())
    }

    fn sort_order(&self, x: &[f64]) -> Result<Buffer<usize>, ComputeError> {
        finite(x, "sort input")?;
        stable_order(self, x.len(), |i, j| {
            x[i].partial_cmp(&x[j]).unwrap_or(Ordering::Equal)
        })
    }

    /// Ascending permutation. Equal values, including signed zeros, retain order.
    pub fn stable_argsort(&self, x: &[f64]) -> Result<Vec<usize>, ComputeError> {
        Ok(self.sort_order(x)?.into_vec())
    }

    /// Ascending values in stable order; empty input yields empty output.
    pub fn stable_sort(&self, x: &[f64]) -> Result<Vec<f64>, ComputeError> {
        let order = self.sort_order(x)?;
        let _output = self.reserve::<f64>(x.len())?;
        Ok(self.map_indexed(order.len(), |i| x[order.as_slice()[i]]))
    }

    /// Inverse-CDF sampling from finite nonnegative weights with positive total.
    /// Each draw in `[0, 1)` selects the first strictly larger cumulative mass.
    /// Zero draws need no distribution (empty weights are then permitted).
    pub fn resample_indices(
        &self,
        weights: &[f64],
        draws: &[f64],
    ) -> Result<Vec<usize>, ComputeError> {
        finite(weights, "weights")?;
        finite(draws, "draws")?;
        if weights.iter().any(|&w| w < 0.0) || draws.iter().any(|u| !(0.0..1.0).contains(u)) {
            return Err(ComputeError::InvalidInput("invalid weights or draws"));
        }
        if draws.is_empty() {
            return Ok(Vec::new());
        }
        let first_positive = weights
            .iter()
            .position(|&w| w > 0.0)
            .ok_or(ComputeError::InvalidInput("positive weight required"))?;
        // Scale before summation so even multiple f64::MAX weights are valid.
        let scale = weights.iter().copied().fold(0.0, f64::max);
        let _cdf = self.reserve::<f64>(weights.len())?;
        let mut acc = Accumulator::default();
        let mut cdf = Vec::with_capacity(weights.len());
        for &w in weights {
            acc.add(w / scale);
            cdf.push(acc.value());
        }
        let total = acc.value();
        // Preserve the lower endpoint even when the first positive ratio
        // underflows. A zero draw must never skip the first positive weight.
        let mut previous = f64::from_bits(1);
        for mass in &mut cdf[first_positive..] {
            previous = previous.max(*mass / total);
            *mass = previous;
        }
        let _output = self.reserve::<usize>(draws.len())?;
        Ok(self.map_indexed(draws.len(), |i| cdf.partition_point(|&p| p <= draws[i])))
    }
}
