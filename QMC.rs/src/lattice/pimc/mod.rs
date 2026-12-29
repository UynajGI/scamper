//! Path-integral QMC for the transverse-field Ising model and, in
//! [`continuum`], finite-temperature continuum bosons.
//!
//! The Hamiltonian-limit Trotter decomposition of Blote and Deng, with
//! `exp(-2 K_t) = tanh(Delta_tau h)`, maps the quantum model onto a
//! ferromagnetic Ising model on the `slices x sites` space-time lattice;
//! [`updates::WolffUpdater`] samples it with cluster updates. The solver is a
//! sibling representation inside the lattice family: it shares
//! [`crate::graph::CsrGraph`] and the Carlo.rs hosting contract, not the
//! continuous-time worldline state.

pub mod continuum;
pub mod mc;
pub mod model;
pub mod observables;
pub mod state;
pub mod updates;

pub use mc::PimcTfim;
pub use model::PimcTfimModel;
pub use observables::PimcObservables;
pub use state::PimcState;
pub use updates::{WolffReport, WolffUpdater};
