//! Gutzwiller-projected Slater-determinant trial state for the Hubbard model.
//!
//! The variational state is `|psi_G> = prod_i [1 - (1 - g) n_i^up n_i^down]
//! |FS>`, where `|FS>` is the half-filled non-interacting Fermi sea of the
//! hopping matrix on the graph. `g = 1` leaves the Slater determinant
//! unchanged, `g = 0` removes all double occupancies. The amplitude is
//! `det(phi_k(i))_up det(phi_k(i))_down prod_i [1 - (1-g) n_i n_i]`, so the
//! Metropolis weight is a product of two determinants and a local factor.

use nalgebra::{DMatrix, SymmetricEigen};

use crate::graph::CsrGraph;
use crate::lattice::error::LatticeQmcError;

/// Validated Gutzwiller trial state and half-filled Hubbard parameters.
#[derive(Debug, Clone)]
pub struct GutzwillerHubbardModel {
    graph: CsrGraph,
    hopping: f64,
    interaction: f64,
    chemical_potential: f64,
    gutzwiller: f64,
    n_up: usize,
    n_down: usize,
    orbitals: Vec<Vec<f64>>,
    kinetic_ground_energy: f64,
}

impl GutzwillerHubbardModel {
    /// Build the trial state. The graph must have an even number of sites;
    /// the state is at half filling with `n_up = n_down = N / 2`.
    pub fn new(
        graph: CsrGraph,
        hopping: f64,
        interaction: f64,
        chemical_potential: f64,
        gutzwiller: f64,
    ) -> Result<Self, LatticeQmcError> {
        if !hopping.is_finite() || hopping <= 0.0 {
            return Err(LatticeQmcError::parameter(
                "t",
                "must be finite and positive",
            ));
        }
        if !interaction.is_finite() || interaction < 0.0 {
            return Err(LatticeQmcError::parameter(
                "U",
                "must be finite and non-negative",
            ));
        }
        if !chemical_potential.is_finite() {
            return Err(LatticeQmcError::parameter("mu", "must be finite"));
        }
        if !gutzwiller.is_finite() || !(0.0..=1.0).contains(&gutzwiller) {
            return Err(LatticeQmcError::parameter("g", "must be in [0, 1]"));
        }
        let sites = graph.site_count();
        if sites < 2 || !sites.is_multiple_of(2) {
            return Err(LatticeQmcError::parameter(
                "topology",
                "half filling needs an even number of sites",
            ));
        }
        if graph.edge_count() == 0 {
            return Err(LatticeQmcError::parameter(
                "topology",
                "the Hubbard model needs at least one bond",
            ));
        }
        let mut matrix = DMatrix::<f64>::zeros(sites, sites);
        for edge in graph.edges() {
            let value = -hopping * edge.weight;
            matrix[(edge.source, edge.target)] = value;
            matrix[(edge.target, edge.source)] = value;
        }
        let eigen = SymmetricEigen::new(matrix);
        if eigen.eigenvalues.iter().any(|value| !value.is_finite()) {
            return Err(LatticeQmcError::parameter(
                "topology",
                "the hopping matrix has non-finite eigenvalues",
            ));
        }
        let mut order: Vec<usize> = (0..sites).collect();
        order.sort_by(|&left, &right| eigen.eigenvalues[left].total_cmp(&eigen.eigenvalues[right]));
        let n_up = sites / 2;
        let n_down = sites / 2;
        let orbitals: Vec<Vec<f64>> = order[..n_up]
            .iter()
            .map(|&orbital| {
                (0..sites)
                    .map(|site| eigen.eigenvectors[(site, orbital)])
                    .collect()
            })
            .collect();
        let kinetic_ground_energy = 2.0
            * order[..n_up]
                .iter()
                .map(|&orbital| eigen.eigenvalues[orbital])
                .sum::<f64>();
        Ok(Self {
            graph,
            hopping,
            interaction,
            chemical_potential,
            gutzwiller,
            n_up,
            n_down,
            orbitals,
            kinetic_ground_energy,
        })
    }

    /// Underlying lattice geometry.
    pub const fn graph(&self) -> &CsrGraph {
        &self.graph
    }

    /// Hopping amplitude `t`.
    pub const fn hopping(&self) -> f64 {
        self.hopping
    }

    /// Hubbard repulsion `U`.
    pub const fn interaction(&self) -> f64 {
        self.interaction
    }

    /// Chemical potential `mu`.
    pub const fn chemical_potential(&self) -> f64 {
        self.chemical_potential
    }

    /// Gutzwiller parameter: `1` is the bare Slater determinant, `0` removes
    /// every double occupancy.
    pub const fn gutzwiller(&self) -> f64 {
        self.gutzwiller
    }

    /// Number of sites.
    pub fn sites(&self) -> usize {
        self.graph.site_count()
    }

    /// Number of bonds.
    pub fn bonds(&self) -> usize {
        self.graph.edge_count()
    }

    /// Number of up electrons.
    pub const fn n_up(&self) -> usize {
        self.n_up
    }

    /// Number of down electrons.
    pub const fn n_down(&self) -> usize {
        self.n_down
    }

    /// Non-interacting ground-state energy of the half-filled Fermi sea.
    pub const fn kinetic_ground_energy(&self) -> f64 {
        self.kinetic_ground_energy
    }

    /// One-body orbital `orbital` evaluated at `site`.
    pub fn orbital(&self, orbital: usize, site: usize) -> f64 {
        self.orbitals[orbital][site]
    }
}
