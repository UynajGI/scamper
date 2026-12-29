//! Free fermions on a finite one-body Hamiltonian.
//!
//! A real symmetric one-body matrix `h` -- hopping, on-site energies, and the
//! chemical potential already folded onto the diagonal -- defines a free Fermi
//! gas. Diagonalising it gives the single-particle levels `xi_k` and the site
//! amplitudes `phi_k(i)`; every free observable then follows from the Fermi
//! occupation of those levels.
//!
//! Diagrammatic references and lattice propagators share the checked
//! one-body eigendecomposition.
//!
//! # Conventions
//!
//! - The matrix *is* the one-body Hamiltonian in the site basis. No factor and
//!   no sign is applied here, so the caller owns the sign convention.
//! - The basis is ordered: `energies()[k] <= energies()[k + 1]`, and column `k`
//!   of `eigenvectors()` belongs to `energies()[k]`.
//! - Eigenvectors are defined up to a sign, and up to a rotation inside a
//!   degenerate subspace, so physical results must not depend on individual
//!   amplitudes.
//!
//! # Validation
//!
//! [`FreeFermionBasis::from_one_body`] rejects empty, non-square, non-finite,
//! and asymmetric matrices. Asymmetry is measured relative to the entries,
//! `|h_ij - h_ji| <= SYMMETRY_TOLERANCE * max(1, |h_ij|, |h_ji|)`, and a matrix
//! that passes is symmetrised as `(h + h^T)/2` before diagonalisation; for an
//! exactly symmetric matrix that is a bitwise no-op.

use nalgebra::{DMatrix, SymmetricEigen};
use thiserror::Error;

/// Relative tolerance used to accept a one-body matrix as symmetric.
pub const SYMMETRY_TOLERANCE: f64 = 1.0e-12;

/// A matrix that cannot serve as a free-fermion one-body Hamiltonian.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum FreeFermionError {
    /// The eigensolver did not return a consistent orthonormal basis.
    #[error("one-body eigendecomposition failed residual or orthogonality checks")]
    Decomposition,
    /// The matrix has no rows or no columns.
    #[error("the one-body matrix is empty")]
    Empty,
    /// The matrix is not square.
    #[error("the one-body matrix must be square, got {rows} x {columns}")]
    NotSquare {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        columns: usize,
    },
    /// An entry is NaN or infinite.
    #[error("the one-body matrix entry ({row}, {column}) is not finite: {value}")]
    NonFinite {
        /// Row of the offending entry.
        row: usize,
        /// Column of the offending entry.
        column: usize,
        /// The offending value.
        value: f64,
    },
    /// The matrix differs from its transpose by more than
    /// [`SYMMETRY_TOLERANCE`].
    #[error(
        "the one-body matrix is not symmetric: h[{row}, {column}] = {forward} \
         but h[{column}, {row}] = {backward}"
    )]
    NotSymmetric {
        /// Row of the largest violation.
        row: usize,
        /// Column of the largest violation.
        column: usize,
        /// The entry `h[row, column]`.
        forward: f64,
        /// The entry `h[column, row]`.
        backward: f64,
    },
}

pub(crate) fn one_body_eigen(
    h: &DMatrix<f64>,
) -> Result<SymmetricEigen<f64, nalgebra::Dyn>, FreeFermionError> {
    let n = h.nrows();
    let tol = 64. * n as f64 * f64::EPSILON;
    let scale = h.amax();
    // Near a repeated level, QR can return the correct spectrum with incorrect
    // orbitals. Retry with earlier deflation only when the original basis fails.
    for eps in [f64::EPSILON, 16. * f64::EPSILON] {
        let Some(eigen) = SymmetricEigen::try_new(h.clone(), eps, 100 * n) else {
            continue;
        };
        let q = &eigen.eigenvectors;
        let mut residual = h * q;
        for (i, mut col) in residual.column_iter_mut().enumerate() {
            col.axpy(-eigen.eigenvalues[i], &q.column(i), 1.);
        }
        if !residual.iter().all(|x| x.abs() <= tol * scale) {
            continue;
        }
        let gram = q.tr_mul(q) - DMatrix::identity(n, n);
        if gram.iter().all(|x| x.abs() <= tol) {
            return Ok(eigen);
        }
    }
    Err(FreeFermionError::Decomposition)
}

/// Ordered eigenbasis of a real symmetric one-body Hamiltonian.
///
/// See the [module documentation](self) for the conventions and for what is
/// validated.
#[derive(Debug, Clone, PartialEq)]
pub struct FreeFermionBasis {
    one_body: DMatrix<f64>,
    energies: Vec<f64>,
    eigenvectors: DMatrix<f64>,
}

impl FreeFermionBasis {
    /// Symmetrise and diagonalise `one_body`, sorting the levels ascending.
    ///
    /// # Errors
    ///
    /// Returns [`FreeFermionError`] when the matrix is empty, not square, has a
    /// non-finite entry, violates [`SYMMETRY_TOLERANCE`], or fails to yield
    /// an orthonormal eigenbasis within numerical tolerance.
    pub fn from_one_body(one_body: &DMatrix<f64>) -> Result<Self, FreeFermionError> {
        let dimension = validate(one_body)?;
        let symmetric = symmetrise(one_body);
        let eigen = one_body_eigen(&symmetric)?;
        let mut order: Vec<usize> = (0..dimension).collect();
        order.sort_by(|left, right| eigen.eigenvalues[*left].total_cmp(&eigen.eigenvalues[*right]));
        let mut energies = Vec::with_capacity(dimension);
        let mut eigenvectors = DMatrix::<f64>::zeros(dimension, dimension);
        for (column, &level) in order.iter().enumerate() {
            energies.push(eigen.eigenvalues[level]);
            for row in 0..dimension {
                eigenvectors[(row, column)] = eigen.eigenvectors[(row, level)];
            }
        }
        Ok(Self {
            one_body: symmetric,
            energies,
            eigenvectors,
        })
    }

    /// Side length of the one-body matrix.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.energies.len()
    }

    /// The symmetrised one-body matrix that was diagonalised.
    #[must_use]
    pub fn one_body(&self) -> &DMatrix<f64> {
        &self.one_body
    }

    /// Single-particle levels, ascending.
    #[must_use]
    pub fn energies(&self) -> &[f64] {
        &self.energies
    }

    /// Level `level`.
    ///
    /// # Panics
    ///
    /// Panics when `level >= dimension()`.
    #[must_use]
    pub fn energy(&self, level: usize) -> f64 {
        self.energies[level]
    }

    /// Eigenvector matrix; column `level` holds the site amplitudes
    /// `phi_level(i)`.
    #[must_use]
    pub fn eigenvectors(&self) -> &DMatrix<f64> {
        &self.eigenvectors
    }

    /// Amplitude `phi_level(site)`.
    ///
    /// # Panics
    ///
    /// Panics when `level` or `site` is out of range.
    #[must_use]
    pub fn amplitude(&self, level: usize, site: usize) -> f64 {
        self.eigenvectors[(site, level)]
    }

    /// Mode amplitudes in mode-major order, `modes()[level][site]`.
    #[must_use]
    pub fn modes(&self) -> Vec<Vec<f64>> {
        (0..self.dimension())
            .map(|level| {
                (0..self.dimension())
                    .map(|site| self.eigenvectors[(site, level)])
                    .collect()
            })
            .collect()
    }
}

/// Check that `one_body` is a finite square matrix (nearly) symmetric, and
/// return its dimension.
fn validate(one_body: &DMatrix<f64>) -> Result<usize, FreeFermionError> {
    let rows = one_body.nrows();
    let columns = one_body.ncols();
    if rows == 0 || columns == 0 {
        return Err(FreeFermionError::Empty);
    }
    if rows != columns {
        return Err(FreeFermionError::NotSquare { rows, columns });
    }
    for row in 0..rows {
        for column in 0..rows {
            let value = one_body[(row, column)];
            if !value.is_finite() {
                return Err(FreeFermionError::NonFinite { row, column, value });
            }
        }
    }
    for row in 0..rows {
        for column in (row + 1)..rows {
            let forward = one_body[(row, column)];
            let backward = one_body[(column, row)];
            let scale = 1.0_f64.max(forward.abs()).max(backward.abs());
            if (forward - backward).abs() > SYMMETRY_TOLERANCE * scale {
                return Err(FreeFermionError::NotSymmetric {
                    row,
                    column,
                    forward,
                    backward,
                });
            }
        }
    }
    Ok(rows)
}

/// Return `one_body` with every off-diagonal pair replaced by its mean when the
/// two halves differ. Exactly symmetric input is copied bit for bit.
fn symmetrise(one_body: &DMatrix<f64>) -> DMatrix<f64> {
    let dimension = one_body.nrows();
    let mut symmetric = one_body.clone();
    for row in 0..dimension {
        for column in (row + 1)..dimension {
            let forward = one_body[(row, column)];
            let backward = one_body[(column, row)];
            if forward != backward {
                let average = 0.5 * (forward + backward);
                symmetric[(row, column)] = average;
                symmetric[(column, row)] = average;
            }
        }
    }
    symmetric
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_dispersion_is_recovered() {
        let sites = 6;
        let hopping = 0.7;
        let mut matrix = DMatrix::<f64>::zeros(sites, sites);
        for site in 0..sites {
            let neighbour = (site + 1) % sites;
            matrix[(site, neighbour)] = -hopping;
            matrix[(neighbour, site)] = -hopping;
        }
        let basis = FreeFermionBasis::from_one_body(&matrix).expect("ring");
        assert_eq!(basis.dimension(), sites);
        // The basis sorts its levels, so compare against the sorted dispersion.
        let mut expected: Vec<f64> = (0..sites)
            .map(|level| {
                let momentum = core::f64::consts::TAU * level as f64 / sites as f64;
                -2.0 * hopping * momentum.cos()
            })
            .collect();
        expected.sort_by(f64::total_cmp);
        for (level, &energy) in basis.energies().iter().enumerate() {
            assert!(
                (energy - expected[level]).abs() < 1.0e-13,
                "{energy} vs {}",
                expected[level]
            );
        }
        for level in 1..sites {
            assert!(basis.energies()[level - 1] <= basis.energies()[level]);
        }
    }

    #[test]
    fn symmetric_input_is_a_bitwise_no_op() {
        let matrix = DMatrix::from_row_slice(2, 2, &[1.0, -0.25, -0.25, 2.0]);
        let basis = FreeFermionBasis::from_one_body(&matrix).expect("matrix");
        for row in 0..2 {
            for column in 0..2 {
                assert_eq!(
                    basis.one_body()[(row, column)].to_bits(),
                    matrix[(row, column)].to_bits()
                );
            }
        }
    }

    #[test]
    fn invalid_matrices_are_rejected() {
        assert_eq!(
            FreeFermionBasis::from_one_body(&DMatrix::<f64>::zeros(0, 0)),
            Err(FreeFermionError::Empty)
        );
        assert_eq!(
            FreeFermionBasis::from_one_body(&DMatrix::<f64>::zeros(2, 3)),
            Err(FreeFermionError::NotSquare {
                rows: 2,
                columns: 3
            })
        );
        assert!(matches!(
            FreeFermionBasis::from_one_body(&DMatrix::from_row_slice(
                2,
                2,
                &[0.0, 1.0, 1.0, f64::NAN]
            )),
            Err(FreeFermionError::NonFinite {
                row: 1,
                column: 1,
                ..
            })
        ));
        assert!(matches!(
            FreeFermionBasis::from_one_body(&DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 0.5, 0.0])),
            Err(FreeFermionError::NotSymmetric {
                row: 0,
                column: 1,
                forward: 1.0,
                backward: 0.5
            })
        ));
    }
}
