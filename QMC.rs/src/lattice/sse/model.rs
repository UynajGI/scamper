//! Transverse-field Ising model for the stochastic-series-expansion solver.
//!
//! The simulated operator sum is the negative ferromagnetic TFIM plus a
//! constant,
//!
//! `H_sim = sum_b J (sigma_z_i sigma_z_j + 1) + sum_i h (sigma_x_i + 1)`
//! `      = -H_F + (J N_b + h N)`,  `H_F = -J sum_b sigma_z sigma_z - h sum_i sigma_x`,
//!
//! so the expansion has positive matrix elements `2J` (parallel bond) and `h`
//! (site). The physical ferromagnetic TFIM energy is
//! `E_F = -<n>/beta + (J N_b + h N)`; the on-site spin correlations are in the
//! rotated (positive-weight) basis, i.e. the negative of the antiferromagnetic
//! correlation.

use crate::graph::CsrGraph;
use crate::lattice::error::LatticeQmcError;

/// Validated TFIM parameters for the SSE representation.
#[derive(Debug, Clone)]
pub struct SseTfimModel {
    graph: CsrGraph,
    coupling: f64,
    field: f64,
    beta: f64,
    slices: usize,
}

impl SseTfimModel {
    /// Build a model. `slices` is the fixed number of operator slots `M`.
    pub fn new(
        graph: CsrGraph,
        coupling: f64,
        field: f64,
        beta: f64,
        slices: usize,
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
        if !beta.is_finite() || beta <= 0.0 {
            return Err(LatticeQmcError::parameter("beta", "must be positive"));
        }
        if slices < 2 {
            return Err(LatticeQmcError::parameter("slices", "must be at least 2"));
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
            beta,
            slices,
        })
    }

    /// Underlying lattice geometry.
    pub const fn graph(&self) -> &CsrGraph {
        &self.graph
    }

    /// Bond coupling `J`.
    pub const fn coupling(&self) -> f64 {
        self.coupling
    }

    /// Transverse field `h`.
    pub const fn field(&self) -> f64 {
        self.field
    }

    /// Inverse temperature.
    pub const fn beta(&self) -> f64 {
        self.beta
    }

    /// Number of operator slots `M`.
    pub const fn slices(&self) -> usize {
        self.slices
    }

    /// Number of sites.
    pub fn sites(&self) -> usize {
        self.graph.site_count()
    }

    /// Number of bonds.
    pub fn bonds(&self) -> usize {
        self.graph.edge_count()
    }

    /// Constant `J N_b + h N` relating `H_sim` to the physical TFIM.
    pub fn energy_shift(&self) -> f64 {
        self.coupling * self.bonds() as f64 + self.field * self.sites() as f64
    }

    /// Sum of diagonal matrix-element weights `h N + 2 J N_b`.
    pub fn diagonal_weight_sum(&self) -> f64 {
        self.field * self.sites() as f64 + 2.0 * self.coupling * self.bonds() as f64
    }
}
