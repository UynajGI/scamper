//! Fermionic impurity solvers.
//!
//! The first production entry is CT-INT for the single-impurity Anderson
//! model with a finite bath. It shares the Carlo.rs hosting contract with the
//! spin-boson solvers but has its own model, determinant weights, and
//! estimators.
//!
//! [`hybridization::Hybridization`] is the family-local seam for a bath that
//! is known only through its non-interacting impurity Green's function — the
//! form a DMFT self-consistency loop produces. [`ctint_general::CtiGeneral`]
//! is the CT-INT solver built on that seam; the finite-bath solvers
//! ([`CtiSiam`], [`CauxSiam`], [`CthybSiam`]) are unchanged and remain the
//! production paths for an explicit level list.

pub mod ctaux;
pub mod cthyb;
pub mod ctint;
pub mod ctint_general;
pub mod dmft;
pub mod dressed_second_order;
pub mod hybridization;
pub mod inchworm;
pub mod interaction;
pub mod local_matrix_trace;
pub mod matrix_cthyb;
pub mod mc;
pub mod multiorbital;
pub mod siam;
pub mod sign_stabilization;

pub use ctaux::{CauxSampler, CauxSweepReport, CauxVertex};
pub use cthyb::{CthybSampler, CthybSweepReport, CthybUpdateStats};
pub use ctint::{CtiSampler, CtiSweepReport, CtiUpdateStats};
pub use ctint_general::CtiGeneral;
pub use dmft::{
    BetheLattice, BoxLattice, CtiDmftSolver, DmftConfig, DmftReport, HubbardAtomSolver,
    ImpuritySolver, LatticeModel, MatsubaraGrid, SecondOrderSolver, TabulatedGreen,
};
pub use dressed_second_order::{
    equal_time_density, DressedSecondOrderConfig, DressedSecondOrderSolution,
    DressedSecondOrderSolver,
};
pub use hybridization::{ClosureBath, Hybridization, ANALYTIC_BATH_SLICES};
pub use inchworm::{InchwormConfig, InchwormSolution, InchwormSolver, InchwormWindow};
pub use interaction::KanamoriInteraction;
pub use local_matrix_trace::LocalMatrixTrace;
pub use matrix_cthyb::{MatrixCthyb, MatrixMeasurement};
pub use mc::{CauxSiam, CthybSiam, CtiSiam, DmftBethe, InchwormSiam};
pub use multiorbital::{
    MultiOrbitalCthyb, MultiOrbitalSiam, MultiOrbitalSweepReport, MultiOrbitalUpdateStats,
};
pub use siam::{BathLevel, SiamModel};
