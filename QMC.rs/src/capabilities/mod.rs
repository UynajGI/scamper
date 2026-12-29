//! Shared numerical capabilities.
//!
//! A capability lives here only after the rule of two is satisfied: at least
//! two independent consumers need the same mathematical machinery. The entries
//! are dense determinant linear algebra, shared by CT-INT/CT-AUX and Hubbard
//! DQMC, and the free-fermion one-body basis, shared by the CDet polaron and
//! the electron-phonon CT-INT lattice reference.

pub mod determinant;
pub mod free_fermion;
#[cfg(feature = "hdf5")]
pub(crate) mod snapshot;

pub use determinant::{DenseMatrix, InverseMatrix, MatrixError};
pub use free_fermion::{FreeFermionBasis, FreeFermionError, SYMMETRY_TOLERANCE};
