//! Dense linear algebra for determinant QMC.
//!
//! This is the shared capability behind CT-INT, DQMC, and future
//! determinantal families. It provides:
//!
//! - row-major dense matrices;
//! - LU with partial pivoting (`determinant`, `sign`, `log|det|`, `solve`);
//! - a cached inverse with a Sherman-Morrison rank-one update.
//!
//! The rank-one update is the building block for local HS-field flips and
//! vertex updates. The current CT-INT solver still recomputes determinants
//! per proposal; it uses this module as the reference implementation.

use thiserror::Error;

const PIVOT_TOLERANCE: f64 = 1e-14;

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

/// Cached inverse with a Sherman-Morrison rank-one update.
#[derive(Debug, Clone)]
pub struct InverseMatrix {
    inverse: DenseMatrix,
    log_abs_det: f64,
    sign: f64,
}

impl InverseMatrix {
    /// Build the inverse and cache `sign * exp(log_abs_det)`.
    pub fn new(matrix: &DenseMatrix) -> Result<Self, MatrixError> {
        let (sign, log_abs_det) = matrix.sign_and_log_abs_determinant()?;
        Ok(Self {
            inverse: matrix.inverse()?,
            log_abs_det,
            sign,
        })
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
        let z = self.apply(u)?;
        let denominator = 1.0 + dot(v, &z);
        if denominator.abs() < PIVOT_TOLERANCE {
            return Err(MatrixError::SingularUpdate { denominator });
        }
        // w = v^T A^-1
        let mut w = vec![0.0; size];
        for (column, w_value) in w.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (row, &v_value) in v.iter().enumerate() {
                sum += v_value * self.inverse[(row, column)];
            }
            *w_value = sum;
        }
        for (row, &z_value) in z.iter().enumerate() {
            for (column, &w_value) in w.iter().enumerate() {
                self.inverse[(row, column)] -= z_value * w_value / denominator;
            }
        }
        self.log_abs_det += denominator.abs().ln();
        self.sign *= denominator.signum();
        Ok(denominator)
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
}
