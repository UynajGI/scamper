//! Trotterized transverse-field Ising model for path-integral QMC.
//!
//! Following the Hamiltonian limit of Blote and Deng [PRE 66, 066110 (2002)],
//! `H = -J sum_<ij> sz_i sz_j - h sum_i sx_i` is Trotterized in one step as
//! `exp(Delta_tau J sum sz sz) exp(Delta_tau h sum sx)`, which is a classical
//! Ising model on the space-time lattice:
//!
//! - spatial coupling `K_s = Delta_tau * J` (bonds inside a time slice);
//! - temporal coupling `K_t = -1/2 ln(tanh(Delta_tau * h))`, i.e. the exact
//!   relation `exp(-2 K_t) = tanh(Delta_tau h)` of the two-dimensional Ising
//!   representation of the transfer matrix.
//!
//! The leading bias of equal-time correlations is `O(Delta_tau^2)`: for the
//! four-site ring at `J = h = 1, beta = 2` the measured deviation from dense
//! diagonalisation is 8.4e-2, 2.4e-2, 6.3e-3 and 1.6e-3 at
//! `Delta_tau = 0.5, 0.25, 0.125, 0.0625`.
//!
//! Both are ferromagnetic for `J, h >= 0`, so a Wolff cluster update is
//! sign-free and ergodic.

use crate::graph::CsrGraph;
use crate::lattice::error::LatticeQmcError;

/// Validated PIMC model parameters.
#[derive(Debug, Clone)]
pub struct PimcTfimModel {
    graph: CsrGraph,
    coupling: f64,
    field: f64,
    beta: f64,
    slices: usize,
    delta_tau: f64,
    space_coupling: f64,
    time_coupling: f64,
}

impl PimcTfimModel {
    /// Construct and validate a model.
    pub fn new(
        graph: CsrGraph,
        coupling: f64,
        field: f64,
        beta: f64,
        slices: usize,
    ) -> Result<Self, LatticeQmcError> {
        Self::validate_parameters(coupling, field, beta, slices)?;
        if graph.site_count() == 0 {
            return Err(LatticeQmcError::InvalidModel(
                "PIMC model requires at least one site".into(),
            ));
        }
        let delta_tau = beta / slices as f64;
        let space_coupling = delta_tau * coupling;
        let time_coupling = if field == 0.0 {
            f64::INFINITY
        } else {
            -0.5 * (delta_tau * field).tanh().ln()
        };
        Ok(Self {
            graph,
            coupling,
            field,
            beta,
            slices,
            delta_tau,
            space_coupling,
            time_coupling,
        })
    }

    /// Validate scalar parameters without building a graph.
    pub fn validate_parameters(
        coupling: f64,
        field: f64,
        beta: f64,
        slices: usize,
    ) -> Result<(), LatticeQmcError> {
        if !beta.is_finite() || beta <= 0.0 {
            return Err(LatticeQmcError::parameter(
                "beta",
                format!("must be finite and positive, got {beta}"),
            ));
        }
        if !coupling.is_finite() || coupling < 0.0 {
            return Err(LatticeQmcError::parameter(
                "J",
                format!("must be finite and non-negative, got {coupling}"),
            ));
        }
        if !field.is_finite() || field < 0.0 {
            return Err(LatticeQmcError::parameter(
                "h",
                format!("must be finite and non-negative, got {field}"),
            ));
        }
        if slices < 2 {
            return Err(LatticeQmcError::parameter(
                "slices",
                format!("Trotter slices must be at least 2, got {slices}"),
            ));
        }
        Ok(())
    }

    /// Topology.
    pub fn graph(&self) -> &CsrGraph {
        &self.graph
    }

    /// Spatial coupling `J`.
    pub fn coupling(&self) -> f64 {
        self.coupling
    }

    /// Transverse field `h`.
    pub fn field(&self) -> f64 {
        self.field
    }

    /// Inverse temperature.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Number of Trotter slices.
    pub fn slices(&self) -> usize {
        self.slices
    }

    /// Trotter step `beta / slices`.
    pub fn delta_tau(&self) -> f64 {
        self.delta_tau
    }

    /// Number of spatial sites.
    pub fn site_count(&self) -> usize {
        self.graph.site_count()
    }

    /// Spatial Ising coupling `Delta_tau * J`.
    pub fn space_coupling(&self) -> f64 {
        self.space_coupling
    }

    /// Temporal Ising coupling; infinite when `h = 0`.
    pub fn time_coupling(&self) -> f64 {
        self.time_coupling
    }

    /// Wolff bond activation probability for a spatial bond.
    pub fn space_probability(&self) -> f64 {
        bond_probability(self.space_coupling)
    }

    /// Wolff bond activation probability for a temporal bond.
    pub fn time_probability(&self) -> f64 {
        bond_probability(self.time_coupling)
    }
}

fn bond_probability(coupling: f64) -> f64 {
    if coupling.is_infinite() {
        1.0
    } else {
        1.0 - (-2.0 * coupling).exp()
    }
}
