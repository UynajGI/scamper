//! Shared numerical capabilities.
//!
//! A capability lives here only after the rule of two is satisfied: at least
//! two independent consumers need the same mathematical machinery. The first
//! entry is dense determinant linear algebra, shared by CT-INT/CT-AUX and
//! Hubbard DQMC.

pub mod determinant;

pub use determinant::{DenseMatrix, InverseMatrix, MatrixError};
