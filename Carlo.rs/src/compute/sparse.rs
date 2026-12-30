//! Borrowed CSR and indexed operations. All indices are zero-based `usize`.
//! Rows are independent; contributions within a row retain their input order.

use super::array::{compensated, finite, map_finite, stable_order, validate_offsets};
use super::{ComputeContext, ComputeError};

fn validate_indices(indices: &[usize], bound: usize) -> Result<(), ComputeError> {
    if indices.iter().any(|&i| i >= bound) {
        return Err(ComputeError::InvalidInput("index out of range"));
    }
    Ok(())
}

/// Validated real CSR matrix. Empty rows, unsorted columns and repeated entries
/// are valid. Each stored entry contributes once, even for repeated columns.
#[derive(Debug, Clone, Copy)]
pub struct CsrView<'a> {
    cols: usize,
    offsets: &'a [usize],
    indices: &'a [usize],
    values: &'a [f64],
}

impl<'a> CsrView<'a> {
    /// Offsets must span all entries monotonically; a zero-row matrix uses `[0]`.
    pub fn new(
        rows: usize,
        cols: usize,
        offsets: &'a [usize],
        indices: &'a [usize],
        values: &'a [f64],
    ) -> Result<Self, ComputeError> {
        if rows.checked_add(1).ok_or(ComputeError::ShapeOverflow)? != offsets.len()
            || indices.len() != values.len()
        {
            return Err(ComputeError::InvalidInput("inconsistent CSR dimensions"));
        }
        validate_offsets(offsets, indices.len())?;
        validate_indices(indices, cols)?;
        finite(values, "CSR values")?;
        Ok(Self {
            cols,
            offsets,
            indices,
            values,
        })
    }

    pub(super) fn parts(&self) -> (&[usize], &[usize], &[f64]) {
        (self.offsets, self.indices, self.values)
    }

    pub fn rows(&self) -> usize {
        self.offsets.len() - 1
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Borrow the column indices and coefficients of a row without copying.
    pub fn row(&self, row: usize) -> Option<(&'a [usize], &'a [f64])> {
        if row >= self.rows() {
            return None;
        }
        let range = self.offsets[row]..self.offsets[row + 1];
        Some((&self.indices[range.clone()], &self.values[range]))
    }
}

/// How to resolve multiple scatter writes to the same destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScatterPolicy {
    /// Return an error rather than publishing a partial result.
    Reject,
    /// The last occurrence in input order wins.
    Last,
    /// Compensated addition in input order.
    Sum,
}

impl ComputeContext {
    /// Real CSR matrix-vector product. Empty rows yield zero.
    pub fn spmv(&self, matrix: &CsrView<'_>, x: &[f64]) -> Result<Vec<f64>, ComputeError> {
        if matrix.cols() != x.len() {
            return Err(ComputeError::InvalidInput("SpMV dimension mismatch"));
        }
        finite(x, "SpMV input")?;
        map_finite(self, matrix.rows(), "SpMV result", |row| {
            let range = matrix.offsets[row]..matrix.offsets[row + 1];
            compensated(range.map(|i| matrix.values[i] * x[matrix.indices[i]]))
        })
    }

    /// Unweighted CSR adjacency reduction without allocating unit coefficients.
    /// Each neighbor occurrence counts, and an isolated site contributes zero.
    pub fn neighbor_sum(
        &self,
        offsets: &[usize],
        neighbors: &[usize],
        values: &[f64],
    ) -> Result<Vec<f64>, ComputeError> {
        validate_offsets(offsets, neighbors.len())?;
        validate_indices(neighbors, values.len())?;
        finite(values, "neighbor values")?;
        map_finite(self, offsets.len() - 1, "neighbor sum", |row| {
            let indices = &neighbors[offsets[row]..offsets[row + 1]];
            compensated(indices.iter().map(|&i| values[i]))
        })
    }

    /// Collect in request order, retaining repeated indices.
    pub fn gather(&self, values: &[f64], indices: &[usize]) -> Result<Vec<f64>, ComputeError> {
        validate_indices(indices, values.len())?;
        finite(values, "gather input")?;
        let _output = self.reserve::<f64>(indices.len())?;
        Ok(self.map_indexed(indices.len(), |i| values[indices[i]]))
    }

    /// Scatter into a new zero-filled vector. Group by destination before writing
    /// so conflict resolution never depends on the winning thread.
    pub fn scatter(
        &self,
        len: usize,
        indices: &[usize],
        values: &[f64],
        policy: ScatterPolicy,
    ) -> Result<Vec<f64>, ComputeError> {
        if indices.len() != values.len() {
            return Err(ComputeError::InvalidInput("scatter length mismatch"));
        }
        validate_indices(indices, len)?;
        finite(values, "scatter input")?;
        let mut output = self.filled_buffer(&[len], 0.0)?;
        if policy == ScatterPolicy::Last {
            for (&i, &value) in indices.iter().zip(values) {
                output.as_mut_slice()[i] = value;
            }
        } else {
            let order = stable_order(self, indices.len(), |i, j| indices[i].cmp(&indices[j]))?;
            for group in order.as_slice().chunk_by(|&i, &j| indices[i] == indices[j]) {
                let i = group[0];
                let value = if group.len() == 1 {
                    values[i]
                } else if policy == ScatterPolicy::Reject {
                    return Err(ComputeError::InvalidInput("duplicate scatter index"));
                } else {
                    let sum = compensated(group.iter().map(|&j| values[j]));
                    finite(&[sum], "scatter sum")?;
                    sum
                };
                output.as_mut_slice()[indices[i]] = value;
            }
        }
        Ok(output.into_vec())
    }
}
