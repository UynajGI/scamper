//! Ferromagnetic transverse-field Ising model for a restricted Boltzmann
//! machine wavefunction, `H = -J sum_b sigma_z sigma_z - h sum_i sigma_x`.

use crate::graph::CsrGraph;
use crate::lattice::error::LatticeQmcError;

/// Validated TFIM parameters and RBM width.
#[derive(Debug, Clone)]
pub struct RbmTfimModel {
    graph: CsrGraph,
    coupling: f64,
    field: f64,
    hidden: usize,
}

impl RbmTfimModel {
    /// Build the model. `hidden` is the number of RBM hidden units.
    pub fn new(
        graph: CsrGraph,
        coupling: f64,
        field: f64,
        hidden: usize,
    ) -> Result<Self, LatticeQmcError> {
        if !coupling.is_finite() || coupling < 0.0 {
            return Err(LatticeQmcError::parameter(
                "J",
                "must be finite and non-negative",
            ));
        }
        if !field.is_finite() || field < 0.0 {
            return Err(LatticeQmcError::parameter(
                "h",
                "must be finite and non-negative",
            ));
        }
        if coupling == 0.0 && field == 0.0 {
            return Err(LatticeQmcError::parameter(
                "J/h",
                "at least one of J and h must be positive",
            ));
        }
        if hidden == 0 {
            return Err(LatticeQmcError::parameter("hidden", "must be at least 1"));
        }
        if graph.site_count() < 2 {
            return Err(LatticeQmcError::parameter(
                "topology",
                "the RBM needs at least two sites",
            ));
        }
        if graph.edge_count() == 0 {
            return Err(LatticeQmcError::parameter(
                "topology",
                "the TFIM needs at least one bond",
            ));
        }
        Ok(Self {
            graph,
            coupling,
            field,
            hidden,
        })
    }

    /// Underlying lattice geometry.
    pub const fn graph(&self) -> &CsrGraph {
        &self.graph
    }

    /// Coupling `J`.
    pub const fn coupling(&self) -> f64 {
        self.coupling
    }

    /// Transverse field `h`.
    pub const fn field(&self) -> f64 {
        self.field
    }

    /// Number of hidden units.
    pub const fn hidden(&self) -> usize {
        self.hidden
    }

    /// Number of visible sites.
    pub fn sites(&self) -> usize {
        self.graph.site_count()
    }

    /// Number of bonds.
    pub fn bonds(&self) -> usize {
        self.graph.edge_count()
    }
}
