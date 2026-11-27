//! Carlo.rs adapters for the impurity estimators.
//!
//! The physics modules compute plain `f64` observables and never name the
//! host contract. Everything that has to touch `Evaluator` or `CarloError`
//! lives here, so an impurity family can be exercised without Carlo.rs in
//! scope (architecture rule R5) while the registration helpers still ship as
//! part of the public impurity surface.

pub(crate) mod carlo;

pub use carlo::{
    register_cluster_evaluables, register_connected_susceptibility, register_impurity_evaluables,
};
