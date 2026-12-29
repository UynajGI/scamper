//! Dense linear algebra for determinant QMC.
//!
//! This is the shared capability behind CT-INT, CT-AUX, DQMC, and future
//! determinantal families. It provides:
//!
//! - row-major dense matrices;
//! - LU with partial pivoting (`determinant`, `sign`, `log|det|`, `solve`);
//! - a cached inverse with a Sherman-Morrison rank-one update;
//! - bordered (Schur-complement) inverse updates that append, delete, or
//!   replace one row and column in `O(n^2)`.
//!
//! # Determinant ratios
//!
//! A Cayley-Sherman-Morrison rank-one change `D -> D + u v^T` gives
//!
//! ```text
//! det(D + u v^T) / det(D) = 1 + v^T D^-1 u .
//! ```
//!
//! Appending one row and one column
//!
//! ```text
//! D' = [ D   b ]        b (k x 1), c^T (1 x k), s (1 x 1)
//!      [ c^T s ]
//! ```
//!
//! is a bordered inverse problem. With the Schur complement
//! `sigma = s - c^T D^-1 b`,
//!
//! ```text
//! det(D') / det(D) = sigma,
//! D'^-1 = [ D^-1 + (D^-1 b)(c^T D^-1)/sigma   -(D^-1 b)/sigma ]
//!         [ -(c^T D^-1)/sigma                 1/sigma           ]
//! ```
//!
//! and deleting the last row and column of `D` is the inverse operation with
//! `det(D_without)/det(D) = (D^-1)_{last,last}`. These are Eqs. (173)-(177) of
//! Gull, Millis, Lichtenstein, Troyer, and Werner, *Continuous-time Monte
//! Carlo methods for quantum impurity models*, Rev. Mod. Phys. 83, 349 (2011),
//! Sec. X A, applied to the CT-AUX matrix `N^-1` of their Eq. (74) and to the
//! CT-INT matrix `D^sigma` of their Eq. (50).
//!
//! Because deleting an interior row/column of `D` is the same as moving it to
//! the last position and then deleting it (`det` is invariant under a
//! simultaneous row/column permutation), all four operations are implemented
//! for an arbitrary index.

use thiserror::Error;

const PIVOT_TOLERANCE: f64 = 1e-14;

/// How a solver evaluates determinant ratios.
///
/// The cached path maintains the inverse and `ln|det|` incrementally and is
/// algebraically identical to the reference path, which factorizes the
/// determinant matrix from scratch for every proposal. The reference path is
/// kept so the fast path can be checked term by term.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeterminantPath {
    /// Maintain the inverse with rank-one / bordered updates.
    Cached,
    /// Rebuild and factorize the determinant matrix for every proposal.
    Recompute,
}

impl DeterminantPath {
    /// Whether the cached-inverse path is selected.
    pub const fn is_cached(self) -> bool {
        matches!(self, Self::Cached)
    }
}

/// Linear-algebra error.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum MatrixError {
    /// Matrix dimensions do not match the operation.
    #[error("matrix dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Required size.
        expected: usize,
        /// Supplied size.
        actual: usize,
    },
    /// A square matrix was required.
    #[error("matrix must be square, got {rows}x{columns}")]
    NonSquare {
        /// Rows.
        rows: usize,
        /// Columns.
        columns: usize,
    },
    /// The absolute weight cannot be represented as a positive finite f64.
    #[error("absolute determinant weight out of range (log weight {log_abs_weight})")]
    WeightOutOfRange {
        /// Logarithmic weight computed by the current factorization.
        log_abs_weight: f64,
    },
    /// The pivoted LU factorization hit a zero pivot.
    #[error("matrix is singular")]
    Singular,
    /// The Sherman-Morrison denominator vanished.
    #[error("rank-one update is singular (denominator {denominator})")]
    SingularUpdate {
        /// Denominator `1 + v^T A^-1 u`.
        denominator: f64,
    },
}

/// Row-major dense matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseMatrix {
    rows: usize,
    columns: usize,
    data: Vec<f64>,
}

impl DenseMatrix {
    /// Zero matrix.
    pub fn zeros(rows: usize, columns: usize) -> Self {
        Self {
            rows,
            columns,
            data: vec![0.0; rows * columns],
        }
    }

    /// Identity matrix.
    pub fn identity(size: usize) -> Self {
        let mut matrix = Self::zeros(size, size);
        for index in 0..size {
            matrix[(index, index)] = 1.0;
        }
        matrix
    }

    /// Construct from row-major data.
    pub fn from_row_major(
        rows: usize,
        columns: usize,
        data: Vec<f64>,
    ) -> Result<Self, MatrixError> {
        if data.len() != rows * columns {
            return Err(MatrixError::DimensionMismatch {
                expected: rows * columns,
                actual: data.len(),
            });
        }
        Ok(Self {
            rows,
            columns,
            data,
        })
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// Raw row-major data.
    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// Read one element.
    pub fn get(&self, row: usize, column: usize) -> f64 {
        self.data[row * self.columns + column]
    }

    /// Write one element.
    pub fn set(&mut self, row: usize, column: usize, value: f64) {
        self.data[row * self.columns + column] = value;
    }

    /// Determinant via pivoted LU.
    pub fn determinant(&self) -> Result<f64, MatrixError> {
        let lu = self.lu()?;
        let mut determinant = lu.sign;
        for index in 0..self.rows {
            determinant *= lu.factors[index * self.rows + index];
        }
        Ok(determinant)
    }

    /// Sign and `ln|det|` via pivoted LU.
    pub fn sign_and_log_abs_determinant(&self) -> Result<(f64, f64), MatrixError> {
        let lu = self.lu()?;
        let mut sign = lu.sign;
        let mut log_abs = 0.0;
        for index in 0..self.rows {
            let pivot = lu.factors[index * self.rows + index];
            if pivot == 0.0 {
                return Err(MatrixError::Singular);
            }
            sign *= pivot.signum();
            log_abs += pivot.abs().ln();
        }
        Ok((sign, log_abs))
    }

    /// Solve `A x = rhs`.
    pub fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, MatrixError> {
        if rhs.len() != self.rows {
            return Err(MatrixError::DimensionMismatch {
                expected: self.rows,
                actual: rhs.len(),
            });
        }
        let lu = self.lu()?;
        lu.solve(rhs)
    }

    /// Full inverse via LU.
    pub fn inverse(&self) -> Result<Self, MatrixError> {
        if self.rows != self.columns {
            return Err(MatrixError::NonSquare {
                rows: self.rows,
                columns: self.columns,
            });
        }
        let lu = self.lu()?;
        let mut inverse = Self::zeros(self.rows, self.columns);
        for column in 0..self.columns {
            let mut unit = vec![0.0; self.rows];
            unit[column] = 1.0;
            let solution = lu.solve(&unit)?;
            for row in 0..self.rows {
                inverse[(row, column)] = solution[row];
            }
        }
        Ok(inverse)
    }

    /// Matrix multiplication `self * other`.
    pub fn multiply(&self, other: &Self) -> Result<Self, MatrixError> {
        if self.columns != other.rows {
            return Err(MatrixError::DimensionMismatch {
                expected: self.columns,
                actual: other.rows,
            });
        }
        let mut product = Self::zeros(self.rows, other.columns);
        for row in 0..self.rows {
            for inner in 0..self.columns {
                let factor = self[(row, inner)];
                if factor == 0.0 {
                    continue;
                }
                for column in 0..other.columns {
                    product[(row, column)] += factor * other[(inner, column)];
                }
            }
        }
        Ok(product)
    }

    /// Matrix-vector product.
    pub fn matvec(&self, vector: &[f64]) -> Vec<f64> {
        assert_eq!(vector.len(), self.columns, "matvec dimension");
        let mut result = vec![0.0; self.rows];
        for (row, value) in result.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (column, &entry) in vector.iter().enumerate() {
                sum += self[(row, column)] * entry;
            }
            *value = sum;
        }
        result
    }

    /// Transposed matrix-vector product `self^T vector`.
    pub fn transpose_matvec(&self, vector: &[f64]) -> Vec<f64> {
        assert_eq!(vector.len(), self.rows, "transpose_matvec dimension");
        let mut result = vec![0.0; self.columns];
        for (row, &entry) in vector.iter().enumerate() {
            for (column, value) in result.iter_mut().enumerate() {
                *value += self[(row, column)] * entry;
            }
        }
        result
    }

    /// Scalar multiple.
    pub fn scaled(&self, factor: f64) -> Self {
        Self {
            rows: self.rows,
            columns: self.columns,
            data: self.data.iter().map(|value| value * factor).collect(),
        }
    }

    /// Insert an all-zero row and column before `index`, growing the matrix.
    ///
    /// Entries are moved in place with overlapping range copies, so the
    /// `O(n^2)` shuffle does not allocate once `data` has spare capacity.
    fn insert_zero_row_column(&mut self, index: usize) {
        let size = self.rows;
        debug_assert_eq!(self.rows, self.columns);
        debug_assert!(index <= size);
        let width = size + 1;
        self.data.resize(width * width, 0.0);
        for row in (0..size).rev() {
            let target_row = if row < index { row } else { row + 1 };
            let source = row * size;
            let target = target_row * width;
            // The target row starts at or after the source row (`width >
            // size`), so walking upwards never clobbers an unread row.
            self.data.copy_within(source..source + size, target);
            self.data
                .copy_within(target + index..target + size, target + index + 1);
            self.data[target + index] = 0.0;
        }
        self.rows = width;
        self.columns = width;
    }

    /// Remove the `index`-th row and column, shrinking the matrix.
    fn remove_row_column(&mut self, index: usize) {
        let size = self.rows;
        debug_assert_eq!(self.rows, self.columns);
        debug_assert!(index < size);
        let width = size - 1;
        for row in 0..size {
            if row == index {
                continue;
            }
            let target_row = if row < index { row } else { row - 1 };
            let source = row * size;
            let target = target_row * width;
            // Drop column `index` inside the source row first; the copy that
            // follows always moves data downwards, so unread rows survive.
            self.data
                .copy_within(source + index + 1..source + size, source + index);
            self.data.copy_within(source..source + width, target);
        }
        self.data.truncate(width * width);
        self.rows = width;
        self.columns = width;
    }

    fn lu(&self) -> Result<LuFactors, MatrixError> {
        if self.rows != self.columns {
            return Err(MatrixError::NonSquare {
                rows: self.rows,
                columns: self.columns,
            });
        }
        let size = self.rows;
        let mut factors = self.data.clone();
        let mut permutation: Vec<usize> = (0..size).collect();
        let mut sign = 1.0;
        for column in 0..size {
            let mut pivot = column;
            let mut pivot_magnitude = factors[column * size + column].abs();
            for row in (column + 1)..size {
                let magnitude = factors[row * size + column].abs();
                if magnitude > pivot_magnitude {
                    pivot_magnitude = magnitude;
                    pivot = row;
                }
            }
            if pivot_magnitude < PIVOT_TOLERANCE {
                return Err(MatrixError::Singular);
            }
            if pivot != column {
                for entry in 0..size {
                    factors.swap(column * size + entry, pivot * size + entry);
                }
                permutation.swap(column, pivot);
                sign = -sign;
            }
            let diagonal = factors[column * size + column];
            for row in (column + 1)..size {
                let factor = factors[row * size + column] / diagonal;
                factors[row * size + column] = factor;
                for entry in (column + 1)..size {
                    factors[row * size + entry] -= factor * factors[column * size + entry];
                }
            }
        }
        Ok(LuFactors {
            factors,
            permutation,
            sign,
            size,
        })
    }
}

impl std::ops::Index<(usize, usize)> for DenseMatrix {
    type Output = f64;

    fn index(&self, (row, column): (usize, usize)) -> &Self::Output {
        &self.data[row * self.columns + column]
    }
}

impl std::ops::IndexMut<(usize, usize)> for DenseMatrix {
    fn index_mut(&mut self, (row, column): (usize, usize)) -> &mut Self::Output {
        &mut self.data[row * self.columns + column]
    }
}

struct LuFactors {
    factors: Vec<f64>,
    permutation: Vec<usize>,
    sign: f64,
    size: usize,
}

impl LuFactors {
    fn solve(&self, rhs: &[f64]) -> Result<Vec<f64>, MatrixError> {
        let size = self.size;
        let mut solution = vec![0.0; size];
        for row in 0..size {
            solution[row] = rhs[self.permutation[row]];
        }
        for row in 0..size {
            for column in 0..row {
                solution[row] -= self.factors[row * size + column] * solution[column];
            }
        }
        for row in (0..size).rev() {
            for column in (row + 1)..size {
                solution[row] -= self.factors[row * size + column] * solution[column];
            }
            let diagonal = self.factors[row * size + row];
            if diagonal.abs() < PIVOT_TOLERANCE {
                return Err(MatrixError::Singular);
            }
            solution[row] /= diagonal;
        }
        Ok(solution)
    }
}

/// Cached inverse with Sherman-Morrison and bordered updates.
///
/// The cache stores `D^-1` together with `sign(det D)` and `ln|det D|`. Every
/// update keeps all three consistent, so a ratio computed from the cache is
/// algebraically the same as the ratio of two freshly factorized
/// determinants. Only floating-point rounding accumulates, which is why
/// production solvers re-factorize periodically.
#[derive(Debug, Clone)]
pub struct InverseMatrix {
    inverse: DenseMatrix,
    log_abs_det: f64,
    sign: f64,
    /// Scratch space for `D^-1 b`, reused across updates.
    column_scratch: Vec<f64>,
    /// Scratch space for `c^T D^-1`, reused across updates.
    row_scratch: Vec<f64>,
}

#[cfg(feature = "hdf5")]
mod checkpoint {
    use super::*;
    use crate::capabilities::snapshot::State;

    // Product matrices have fixed shapes supplied by the candidate model.
    impl State for DenseMatrix {
        fn put(&self, out: &mut Vec<u8>) {
            self.data.as_slice().put(out);
        }
        fn read_state(&mut self, input: &mut &[u8]) -> Option<()> {
            self.data.as_mut_slice().read_state(input)
        }
    }
    impl State for InverseMatrix {
        fn put(&self, out: &mut Vec<u8>) {
            self.size().put(out);
            self.inverse.put(out);
            self.log_abs_det.put(out);
            self.sign.put(out);
            self.column_scratch.put(out);
            self.row_scratch.put(out);
        }
        fn read_state(&mut self, input: &mut &[u8]) -> Option<()> {
            let mut n = 0usize;
            n.read_state(input)?;
            if n.checked_mul(n)? > input.len() / 8 {
                return None;
            }
            self.inverse = DenseMatrix::zeros(n, n);
            self.inverse.read_state(input)?;
            self.log_abs_det.read_state(input)?;
            self.sign.read_state(input)?;
            self.column_scratch.read_state(input)?;
            self.row_scratch.read_state(input)?;
            (self.sign.abs() == 1.0).then_some(())
        }
    }
}

impl Default for InverseMatrix {
    fn default() -> Self {
        Self::empty()
    }
}

impl InverseMatrix {
    /// Build the inverse and cache `sign * exp(log_abs_det)`.
    pub fn new(matrix: &DenseMatrix) -> Result<Self, MatrixError> {
        let (sign, log_abs_det) = matrix.sign_and_log_abs_determinant()?;
        Ok(Self {
            inverse: matrix.inverse()?,
            log_abs_det,
            sign,
            column_scratch: Vec::new(),
            row_scratch: Vec::new(),
        })
    }

    /// Empty (zero-order) cache: `D^-1 = []`, `det = 1`.
    pub fn empty() -> Self {
        Self {
            inverse: DenseMatrix::zeros(0, 0),
            log_abs_det: 0.0,
            sign: 1.0,
            column_scratch: Vec::new(),
            row_scratch: Vec::new(),
        }
    }

    /// Matrix order of the cached inverse.
    pub fn size(&self) -> usize {
        self.inverse.rows
    }

    /// Cached inverse.
    pub fn inverse(&self) -> &DenseMatrix {
        &self.inverse
    }

    /// Cached determinant sign.
    pub fn sign(&self) -> f64 {
        self.sign
    }

    /// Cached `ln|det|`.
    pub fn log_abs_det(&self) -> f64 {
        self.log_abs_det
    }

    /// Apply the inverse to a vector.
    pub fn apply(&self, vector: &[f64]) -> Result<Vec<f64>, MatrixError> {
        if vector.len() != self.inverse.rows {
            return Err(MatrixError::DimensionMismatch {
                expected: self.inverse.rows,
                actual: vector.len(),
            });
        }
        let size = self.inverse.rows;
        let mut result = vec![0.0; size];
        for (row, result_value) in result.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (column, &value) in vector.iter().enumerate() {
                sum += self.inverse[(row, column)] * value;
            }
            *result_value = sum;
        }
        Ok(result)
    }

    /// Apply `A^-1 + u v^T` and return the determinant ratio
    /// `det(A + u v^T) / det(A) = 1 + v^T A^-1 u`.
    pub fn rank_one_update(&mut self, u: &[f64], v: &[f64]) -> Result<f64, MatrixError> {
        let size = self.inverse.rows;
        if u.len() != size || v.len() != size {
            return Err(MatrixError::DimensionMismatch {
                expected: size,
                actual: u.len().min(v.len()),
            });
        }
        self.matvec_into(u)?;
        let denominator = 1.0 + dot(v, &self.column_scratch);
        if denominator.abs() < PIVOT_TOLERANCE {
            return Err(MatrixError::SingularUpdate { denominator });
        }
        self.transpose_matvec_into(v)?;
        let size = self.inverse.rows;
        for row in 0..size {
            let z_value = self.column_scratch[row];
            for column in 0..size {
                self.inverse[(row, column)] -= z_value * self.row_scratch[column] / denominator;
            }
        }
        self.log_abs_det += denominator.abs().ln();
        self.sign *= denominator.signum();
        Ok(denominator)
    }

    /// Determinant ratio `det(A + u v^T) / det(A) = 1 + v^T A^-1 u` without
    /// modifying the cache. Takes `&mut self` only so the internal scratch
    /// vector can be reused.
    pub fn rank_one_ratio(&mut self, u: &[f64], v: &[f64]) -> Result<f64, MatrixError> {
        let size = self.inverse.rows;
        if u.len() != size || v.len() != size {
            return Err(MatrixError::DimensionMismatch {
                expected: size,
                actual: u.len().min(v.len()),
            });
        }
        self.matvec_into(u)?;
        let denominator = 1.0 + dot(v, &self.column_scratch);
        if denominator.abs() < PIVOT_TOLERANCE {
            return Err(MatrixError::SingularUpdate { denominator });
        }
        Ok(denominator)
    }

    /// Determinant ratio `det(D') / det(D)` for appending one row and one
    /// column at `index`, without modifying the cache.
    ///
    /// `column` and `row` hold the new entries in the current row/column
    /// order (length `size`); `corner` is the new diagonal element. The ratio
    /// is the Schur complement `corner - row @ D^-1 @ column`
    /// (Gull et al. 2011, Eq. 177).
    pub fn bordered_append_ratio(
        &mut self,
        index: usize,
        column: &[f64],
        row: &[f64],
        corner: f64,
    ) -> Result<f64, MatrixError> {
        self.bordered_append_schur(index, column, row, corner)
    }

    /// Append one row and column at `index`, updating the cached inverse.
    ///
    /// Returns the determinant ratio `det(D') / det(D)`.
    pub fn bordered_append(
        &mut self,
        index: usize,
        column: &[f64],
        row: &[f64],
        corner: f64,
    ) -> Result<f64, MatrixError> {
        let size = self.inverse.rows;
        let sigma = self.bordered_append_schur(index, column, row, corner)?;
        // w = row @ D^-1, evaluated on the pre-growth matrix. `column_scratch`
        // still holds z = D^-1 column.
        self.transpose_matvec_into(row)?;
        self.inverse.insert_zero_row_column(index);
        for old in 0..size {
            let mapped = if old < index { old } else { old + 1 };
            let z_value = self.column_scratch[old];
            for old_column in 0..size {
                let mapped_column = if old_column < index {
                    old_column
                } else {
                    old_column + 1
                };
                self.inverse[(mapped, mapped_column)] +=
                    z_value * self.row_scratch[old_column] / sigma;
            }
            self.inverse[(mapped, index)] = -z_value / sigma;
            self.inverse[(index, mapped)] = -self.row_scratch[old] / sigma;
        }
        self.inverse[(index, index)] = 1.0 / sigma;
        self.log_abs_det += sigma.abs().ln();
        self.sign *= sigma.signum();
        Ok(sigma)
    }

    /// Delete row and column `index`, updating the cached inverse.
    ///
    /// Returns the determinant ratio `det(D_without) / det(D)`, which equals
    /// the deleted diagonal element of the cached inverse
    /// (Gull et al. 2011, Sec. X A).
    pub fn bordered_remove(&mut self, index: usize) -> Result<f64, MatrixError> {
        let size = self.inverse.rows;
        if index >= size {
            return Err(MatrixError::DimensionMismatch {
                expected: size,
                actual: index,
            });
        }
        let pivot = self.inverse[(index, index)];
        if !pivot.is_finite() || pivot.abs() < PIVOT_TOLERANCE {
            return Err(MatrixError::SingularUpdate { denominator: pivot });
        }
        for row in 0..size {
            if row == index {
                continue;
            }
            let factor = self.inverse[(row, index)] / pivot;
            for column in 0..size {
                if column == index {
                    continue;
                }
                self.inverse[(row, column)] -= factor * self.inverse[(index, column)];
            }
        }
        self.inverse.remove_row_column(index);
        self.log_abs_det += pivot.abs().ln();
        self.sign *= pivot.signum();
        Ok(pivot)
    }

    /// Determinant ratio for replacing row and column `index` in place
    /// (matrix order unchanged), without modifying the cache.
    ///
    /// `column`/`row` hold the new off-diagonal entries for the remaining
    /// rows/columns in their original order (length `size - 1`); `corner`
    /// replaces `D[index][index]`. Deleting row/column `index`, changing it,
    /// and re-inserting it is equivalent, so the ratio is
    /// `(D^-1)_{ii} * (corner - row @ A^-1 @ column)` with `A` the matrix
    /// without row/column `index`.
    pub fn bordered_replace_ratio(
        &mut self,
        index: usize,
        column: &[f64],
        row: &[f64],
        corner: f64,
    ) -> Result<f64, MatrixError> {
        let size = self.inverse.rows;
        if index >= size {
            return Err(MatrixError::DimensionMismatch {
                expected: size,
                actual: index,
            });
        }
        if column.len() != size - 1 || row.len() != size - 1 {
            return Err(MatrixError::DimensionMismatch {
                expected: size - 1,
                actual: column.len().min(row.len()),
            });
        }
        let pivot = self.inverse[(index, index)];
        if !pivot.is_finite() || pivot.abs() < PIVOT_TOLERANCE {
            return Err(MatrixError::SingularUpdate { denominator: pivot });
        }
        // y = D^-1 b, with b the new column embedded at slot `index` as 0.
        self.column_scratch.clear();
        self.column_scratch.resize(size, 0.0);
        for (compressed, &value) in column.iter().enumerate() {
            self.column_scratch[compressed_index(compressed, index)] = value;
        }
        self.row_scratch.clear();
        self.row_scratch.resize(size, 0.0);
        for row_index in 0..size {
            let mut sum = 0.0;
            for (column_index, &entry) in self.column_scratch.iter().enumerate() {
                sum += self.inverse[(row_index, column_index)] * entry;
            }
            self.row_scratch[row_index] = sum;
        }
        // z = A^-1 b = y - (D^-1 e_i) (e_i^T D^-1 b) / (D^-1)_{ii}.
        let scaled = self.row_scratch[index] / pivot;
        let mut sigma = corner;
        for (compressed, &row_value) in row.iter().enumerate() {
            let row_index = compressed_index(compressed, index);
            let z_value = self.row_scratch[row_index] - self.inverse[(row_index, index)] * scaled;
            sigma -= row_value * z_value;
        }
        let ratio = pivot * sigma;
        if !ratio.is_finite() || ratio.abs() < PIVOT_TOLERANCE {
            return Err(MatrixError::SingularUpdate { denominator: ratio });
        }
        Ok(ratio)
    }

    /// Schur complement of the bordered matrix, `corner - row @ D^-1 @ column`.
    fn bordered_append_schur(
        &mut self,
        index: usize,
        column: &[f64],
        row: &[f64],
        corner: f64,
    ) -> Result<f64, MatrixError> {
        let size = self.inverse.rows;
        if index > size || column.len() != size || row.len() != size {
            return Err(MatrixError::DimensionMismatch {
                expected: size,
                actual: column.len().min(row.len()),
            });
        }
        self.matvec_into(column)?;
        let sigma = corner - dot(row, &self.column_scratch);
        if !sigma.is_finite() || sigma.abs() < PIVOT_TOLERANCE {
            return Err(MatrixError::SingularUpdate { denominator: sigma });
        }
        Ok(sigma)
    }

    /// `column_scratch <- D^-1 vector`.
    fn matvec_into(&mut self, vector: &[f64]) -> Result<(), MatrixError> {
        let size = self.inverse.rows;
        if vector.len() != size {
            return Err(MatrixError::DimensionMismatch {
                expected: size,
                actual: vector.len(),
            });
        }
        self.column_scratch.clear();
        self.column_scratch.resize(size, 0.0);
        for (row, value) in self.column_scratch.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (column, &entry) in vector.iter().enumerate() {
                sum += self.inverse[(row, column)] * entry;
            }
            *value = sum;
        }
        Ok(())
    }

    /// `row_scratch <- vector @ D^-1`.
    fn transpose_matvec_into(&mut self, vector: &[f64]) -> Result<(), MatrixError> {
        let size = self.inverse.rows;
        if vector.len() != size {
            return Err(MatrixError::DimensionMismatch {
                expected: size,
                actual: vector.len(),
            });
        }
        self.row_scratch.clear();
        self.row_scratch.resize(size, 0.0);
        for (column, value) in self.row_scratch.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (row, &entry) in vector.iter().enumerate() {
                sum += entry * self.inverse[(row, column)];
            }
            *value = sum;
        }
        Ok(())
    }
}

/// Map a compressed index (with `skipped` removed) back to the full index.
fn compressed_index(compressed: usize, skipped: usize) -> usize {
    if compressed < skipped {
        compressed
    } else {
        compressed + 1
    }
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DMatrix;

    fn sample_matrix() -> DenseMatrix {
        DenseMatrix::from_row_major(3, 3, vec![2.0, -1.0, 0.5, 0.0, 3.0, 1.0, -0.5, 2.0, 4.0])
            .expect("matrix")
    }

    #[test]
    fn determinant_matches_nalgebra() {
        let matrix = sample_matrix();
        let reference =
            DMatrix::from_row_slice(3, 3, &[2.0, -1.0, 0.5, 0.0, 3.0, 1.0, -0.5, 2.0, 4.0])
                .determinant();
        assert!((matrix.determinant().expect("det") - reference).abs() < 1e-12);
        let (sign, log_abs) = matrix.sign_and_log_abs_determinant().expect("sign and log");
        assert_eq!(sign, reference.signum());
        assert!((log_abs - reference.abs().ln()).abs() < 1e-12);
    }

    #[test]
    fn inverse_and_solve_match_nalgebra() {
        let matrix = sample_matrix();
        let inverse = matrix.inverse().expect("inverse");
        let reference =
            DMatrix::from_row_slice(3, 3, &[2.0, -1.0, 0.5, 0.0, 3.0, 1.0, -0.5, 2.0, 4.0])
                .try_inverse()
                .expect("nalgebra inverse");
        for row in 0..3 {
            for column in 0..3 {
                assert!((inverse[(row, column)] - reference[(row, column)]).abs() < 1e-12);
            }
        }
        let rhs = [1.0, -2.0, 0.5];
        let solution = matrix.solve(&rhs).expect("solve");
        let expected = &reference * nalgebra::DVector::from_row_slice(&rhs);
        for index in 0..3 {
            assert!((solution[index] - expected[index]).abs() < 1e-12);
        }
    }

    #[test]
    fn rank_one_update_matches_recompute() {
        let matrix = sample_matrix();
        let mut cached = InverseMatrix::new(&matrix).expect("inverse");
        let u = [0.0, 1.0, 0.5];
        let v = [1.0, 0.0, -1.0];
        let ratio = cached.rank_one_update(&u, &v).expect("update");
        let mut updated = matrix.clone();
        for row in 0..3 {
            for column in 0..3 {
                updated[(row, column)] += u[row] * v[column];
            }
        }
        let expected_ratio =
            updated.determinant().expect("det") / matrix.determinant().expect("det");
        assert!((ratio - expected_ratio).abs() < 1e-10);
        let reference = updated.inverse().expect("inverse");
        for row in 0..3 {
            for column in 0..3 {
                assert!((cached.inverse()[(row, column)] - reference[(row, column)]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn singular_matrix_is_rejected() {
        let matrix = DenseMatrix::from_row_major(2, 2, vec![1.0, 2.0, 2.0, 4.0]).expect("matrix");
        assert!(matches!(matrix.determinant(), Err(MatrixError::Singular)));
    }

    /// A 5x5 reference matrix that is far from singular.
    fn reference_entries() -> Vec<f64> {
        let mut data = Vec::with_capacity(25);
        for row in 0..5 {
            for column in 0..5 {
                let value = ((row * 5 + column) as f64 * 0.37).sin()
                    + if row == column { 3.0 } else { 0.0 };
                data.push(value);
            }
        }
        data
    }

    fn insert_row_column(
        matrix: &DenseMatrix,
        index: usize,
        column: &[f64],
        row: &[f64],
        corner: f64,
    ) -> DenseMatrix {
        let size = matrix.rows();
        let mut enlarged = DenseMatrix::zeros(size + 1, size + 1);
        for old_row in 0..size {
            let mapped_row = compressed_index(old_row, index);
            enlarged[(mapped_row, index)] = column[old_row];
            enlarged[(index, mapped_row)] = row[old_row];
            for old_column in 0..size {
                let mapped_column = compressed_index(old_column, index);
                enlarged[(mapped_row, mapped_column)] = matrix[(old_row, old_column)];
            }
        }
        enlarged[(index, index)] = corner;
        enlarged
    }

    /// Index of an old row/column inside the matrix with row/column `skipped`
    /// deleted.
    fn reduced_index(old: usize, skipped: usize) -> usize {
        if old < skipped {
            old
        } else {
            old - 1
        }
    }

    #[test]
    fn bordered_append_matches_recompute() {
        let matrix = DenseMatrix::from_row_major(5, 5, reference_entries()).expect("matrix");
        let size = matrix.rows();
        for index in 0..=size {
            let column: Vec<f64> = (0..size).map(|row| 0.1 * row as f64 - 0.3).collect();
            let row: Vec<f64> = (0..size).map(|column| 0.2 - 0.05 * column as f64).collect();
            let corner = 1.7;
            let enlarged = insert_row_column(&matrix, index, &column, &row, corner);
            let expected_ratio =
                enlarged.determinant().expect("det") / matrix.determinant().expect("det");
            let mut cached = InverseMatrix::new(&matrix).expect("inverse");
            let ratio = cached
                .bordered_append_ratio(index, &column, &row, corner)
                .expect("ratio");
            assert!(
                (ratio - expected_ratio).abs() < 1e-10,
                "ratio at {index}: {ratio} vs {expected_ratio}"
            );
            let applied = cached
                .bordered_append(index, &column, &row, corner)
                .expect("append");
            assert!((applied - ratio).abs() < 1e-12);
            let reference = InverseMatrix::new(&enlarged).expect("enlarged inverse");
            for row_index in 0..=size {
                for column_index in 0..=size {
                    let value = cached.inverse()[(row_index, column_index)];
                    let expected = reference.inverse()[(row_index, column_index)];
                    assert!(
                        (value - expected).abs() < 1e-10,
                        "inverse at {index}: ({row_index},{column_index}) {value} vs {expected}"
                    );
                }
            }
            assert!((cached.log_abs_det() - reference.log_abs_det()).abs() < 1e-10);
            assert_eq!(cached.sign(), reference.sign());
        }
    }

    #[test]
    fn bordered_remove_matches_recompute() {
        let matrix = DenseMatrix::from_row_major(5, 5, reference_entries()).expect("matrix");
        let size = matrix.rows();
        for index in 0..size {
            let mut reduced = DenseMatrix::zeros(size - 1, size - 1);
            for old_row in 0..size {
                if old_row == index {
                    continue;
                }
                for old_column in 0..size {
                    if old_column == index {
                        continue;
                    }
                    reduced[(
                        reduced_index(old_row, index),
                        reduced_index(old_column, index),
                    )] = matrix[(old_row, old_column)];
                }
            }
            let expected_ratio =
                reduced.determinant().expect("det") / matrix.determinant().expect("det");
            let mut cached = InverseMatrix::new(&matrix).expect("inverse");
            let removed = cached.bordered_remove(index).expect("remove");
            assert!((removed - expected_ratio).abs() < 1e-10);
            let reference = InverseMatrix::new(&reduced).expect("reduced inverse");
            for row_index in 0..size - 1 {
                for column_index in 0..size - 1 {
                    let value = cached.inverse()[(row_index, column_index)];
                    let expected = reference.inverse()[(row_index, column_index)];
                    assert!((value - expected).abs() < 1e-10);
                }
            }
            assert_eq!(cached.size(), size - 1);
        }
    }

    #[test]
    fn bordered_append_then_remove_restores_the_inverse() {
        let matrix = DenseMatrix::from_row_major(5, 5, reference_entries()).expect("matrix");
        let mut cached = InverseMatrix::new(&matrix).expect("inverse");
        let size = matrix.rows();
        let column: Vec<f64> = (0..size).map(|row| 0.3 + 0.11 * row as f64).collect();
        let row: Vec<f64> = (0..size)
            .map(|column| -0.2 + 0.07 * column as f64)
            .collect();
        cached
            .bordered_append(2, &column, &row, 2.5)
            .expect("append");
        cached.bordered_remove(2).expect("remove");
        for row_index in 0..size {
            for column_index in 0..size {
                assert!(
                    (cached.inverse()[(row_index, column_index)]
                        - matrix.inverse().expect("inverse")[(row_index, column_index)])
                        .abs()
                        < 1e-10
                );
            }
        }
        assert!(
            (cached.log_abs_det() - matrix.determinant().expect("det").abs().ln()).abs() < 1e-10
        );
    }

    #[test]
    fn bordered_replace_matches_recompute() {
        let matrix = DenseMatrix::from_row_major(5, 5, reference_entries()).expect("matrix");
        let size = matrix.rows();
        for index in 0..size {
            let column: Vec<f64> = (0..size - 1).map(|row| 0.25 * row as f64 - 0.4).collect();
            let row: Vec<f64> = (0..size - 1)
                .map(|column| 0.6 - 0.15 * column as f64)
                .collect();
            let corner = 2.2;
            let mut updated = matrix.clone();
            for compressed in 0..size - 1 {
                let original = compressed_index(compressed, index);
                updated[(original, index)] = column[compressed];
                updated[(index, original)] = row[compressed];
            }
            updated[(index, index)] = corner;
            let expected = updated.determinant().expect("det") / matrix.determinant().expect("det");
            let mut cached = InverseMatrix::new(&matrix).expect("inverse");
            let ratio = cached
                .bordered_replace_ratio(index, &column, &row, corner)
                .expect("ratio");
            assert!(
                (ratio - expected).abs() < 1e-10,
                "{index}: {ratio} vs {expected}"
            );
        }
    }

    #[test]
    fn rank_one_ratio_leaves_the_cache_untouched() {
        let matrix = sample_matrix();
        let mut cached = InverseMatrix::new(&matrix).expect("inverse");
        let u = [0.0, 1.0, 0.5];
        let v = [1.0, 0.0, -1.0];
        let ratio = cached.rank_one_ratio(&u, &v).expect("ratio");
        let mut reference = InverseMatrix::new(&matrix).expect("inverse");
        let applied = reference.rank_one_update(&u, &v).expect("update");
        assert!((ratio - applied).abs() < 1e-12);
        for row in 0..3 {
            for column in 0..3 {
                assert_eq!(
                    cached.inverse()[(row, column)].to_bits(),
                    matrix.inverse().expect("inverse")[(row, column)].to_bits()
                );
            }
        }
    }

    #[test]
    fn empty_cache_behaves_like_the_unit_determinant() {
        let mut cached = InverseMatrix::empty();
        assert_eq!(cached.size(), 0);
        assert_eq!(cached.sign(), 1.0);
        assert_eq!(cached.log_abs_det(), 0.0);
        let ratio = cached.bordered_append(0, &[], &[], -2.5).expect("append");
        assert_eq!(ratio, -2.5);
        assert_eq!(cached.inverse()[(0, 0)], -0.4);
        assert_eq!(cached.sign(), -1.0);
        assert_eq!(cached.bordered_remove(0).expect("remove"), -0.4);
        assert_eq!(cached.size(), 0);
    }
}
