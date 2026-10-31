//! Finite-temperature Hubbard model for determinant QMC.
//!
//! `H = -t sum_<ij>,s (c^dag c + h.c.) - mu sum n + U sum (n_up-1/2)(n_down-1/2)`.
//!
//! The Hirsch-Hubbard-Stratonovich decomposition
//!
//! `exp(-dt U (n_up-1/2)(n_down-1/2))`
//! `  = 1/2 exp(-dt U/4) sum_{s=+-1} exp(lambda s (n_up - n_down))`,
//! `cosh(lambda) = exp(dt U/2)`,
//!
//! turns the interacting problem into two free-fermion determinants coupled
//! to an Ising field on the `slices x sites` space-time lattice.

use nalgebra::{DMatrix, SymmetricEigen};

use crate::capabilities::determinant::{DenseMatrix, InverseMatrix, MatrixError};
use crate::graph::CsrGraph;

const FERMI_CLIP: f64 = 40.0;

/// Validated Hubbard parameters and cached single-particle propagator.
#[derive(Debug, Clone)]
pub struct HubbardModel {
    graph: CsrGraph,
    hopping: f64,
    interaction: f64,
    chemical_potential: f64,
    beta: f64,
    slices: usize,
    delta_tau: f64,
    lambda: f64,
    half_hop: DenseMatrix,
    eigenvalues: Vec<f64>,
    eigenvectors: DenseMatrix,
}

impl HubbardModel {
    /// Construct a model on an arbitrary CSR graph.
    pub fn new(
        graph: CsrGraph,
        hopping: f64,
        interaction: f64,
        chemical_potential: f64,
        beta: f64,
        slices: usize,
    ) -> Result<Self, String> {
        if !hopping.is_finite() {
            return Err("hopping must be finite".into());
        }
        if !interaction.is_finite() || interaction < 0.0 {
            return Err("interaction must be finite and non-negative".into());
        }
        if !chemical_potential.is_finite() {
            return Err("chemical potential must be finite".into());
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err("beta must be finite and positive".into());
        }
        if slices < 2 {
            return Err("Trotter slices must be at least 2".into());
        }
        if graph.site_count() == 0 {
            return Err("Hubbard model requires at least one site".into());
        }
        let sites = graph.site_count();
        let delta_tau = beta / slices as f64;
        let lambda = if interaction == 0.0 {
            0.0
        } else {
            (0.5 * delta_tau * interaction).exp().acosh()
        };
        // Single-particle K = -t adjacency - mu I.
        let mut hopping_matrix = DenseMatrix::zeros(sites, sites);
        for edge in graph.edges() {
            hopping_matrix[(edge.source, edge.target)] = -hopping;
            hopping_matrix[(edge.target, edge.source)] = -hopping;
        }
        for site in 0..sites {
            hopping_matrix[(site, site)] = -chemical_potential;
        }
        let nalgebra_h = DMatrix::from_row_slice(sites, sites, hopping_matrix.data());
        let eigen = SymmetricEigen::new(nalgebra_h);
        let mut half_hop = DMatrix::<f64>::zeros(sites, sites);
        for row in 0..sites {
            for column in 0..sites {
                let mut sum = 0.0;
                for level in 0..sites {
                    sum += eigen.eigenvectors[(row, level)]
                        * (-0.5 * delta_tau * eigen.eigenvalues[level]).exp()
                        * eigen.eigenvectors[(column, level)];
                }
                half_hop[(row, column)] = sum;
            }
        }
        let half_hop =
            DenseMatrix::from_row_major(sites, sites, half_hop.iter().copied().collect())
                .map_err(|error| error.to_string())?;
        let eigenvalues = eigen.eigenvalues.iter().copied().collect::<Vec<_>>();
        let mut eigenvector_data = Vec::with_capacity(sites * sites);
        for row in 0..sites {
            for column in 0..sites {
                eigenvector_data.push(eigen.eigenvectors[(row, column)]);
            }
        }
        let eigenvectors = DenseMatrix::from_row_major(sites, sites, eigenvector_data)
            .map_err(|error| error.to_string())?;
        Ok(Self {
            graph,
            hopping,
            interaction,
            chemical_potential,
            beta,
            slices,
            delta_tau,
            lambda,
            half_hop,
            eigenvalues,
            eigenvectors,
        })
    }

    /// Topology.
    pub fn graph(&self) -> &CsrGraph {
        &self.graph
    }

    /// Hopping amplitude.
    pub fn hopping(&self) -> f64 {
        self.hopping
    }

    /// Hubbard interaction.
    pub fn interaction(&self) -> f64 {
        self.interaction
    }

    /// Chemical potential.
    pub fn chemical_potential(&self) -> f64 {
        self.chemical_potential
    }

    /// Inverse temperature.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Number of Trotter slices.
    pub fn slices(&self) -> usize {
        self.slices
    }

    /// Trotter step.
    pub fn delta_tau(&self) -> f64 {
        self.delta_tau
    }

    /// HS coupling.
    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Number of spatial sites.
    pub fn site_count(&self) -> usize {
        self.graph.site_count()
    }

    /// Number of HS fields.
    pub fn field_count(&self) -> usize {
        self.slices * self.site_count()
    }

    /// Column `site` of the half-hop matrix `e^{-dt K/2}`.
    pub fn half_hop_column(&self, site: usize) -> Vec<f64> {
        (0..self.site_count())
            .map(|row| self.half_hop[(row, site)])
            .collect()
    }

    /// Finite-temperature non-interacting lattice Green's function
    /// `G0(i, tau; j, 0)` with the antiperiodic convention.
    ///
    /// `G(i, 0; j, 0)` returns the equal-time `G(0^-) = <c_i c_j^dag>`.
    pub fn lattice_green_function(&self, site_i: usize, site_j: usize, tau: f64) -> f64 {
        let shifts = (tau / self.beta).floor() as i64;
        let time = tau.rem_euclid(self.beta);
        let sign = if shifts.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let sites = self.site_count();
        if time.abs() < 1e-12 {
            let value = (0..sites)
                .map(|level| {
                    self.eigenvectors[(site_i, level)]
                        * self.eigenvectors[(site_j, level)]
                        * fermi(self.eigenvalues[level], self.beta)
                })
                .sum::<f64>();
            return sign * value;
        }
        let value = -(0..sites)
            .map(|level| {
                self.eigenvectors[(site_i, level)]
                    * self.eigenvectors[(site_j, level)]
                    * (-time * self.eigenvalues[level]).exp()
                    * (1.0 - fermi(self.eigenvalues[level], self.beta))
            })
            .sum::<f64>();
        sign * value
    }

    /// One slice propagator `B_l = e^{-dt K/2} e^{sigma lambda s_l} e^{-dt K/2}`.
    pub fn slice_matrix(&self, spin: f64, slice: usize, fields: &[i8]) -> DenseMatrix {
        let sites = self.site_count();
        let mut diagonal = DenseMatrix::identity(sites);
        for site in 0..sites {
            let field = f64::from(fields[slice * sites + site]);
            diagonal[(site, site)] = (spin * self.lambda * field).exp();
        }
        self.half_hop
            .multiply(&diagonal)
            .expect("square slice factor")
            .multiply(&self.half_hop)
            .expect("square half-hop")
    }

    /// Full propagator `B_{L-1} ... B_0`.
    pub fn propagator(&self, spin: f64, fields: &[i8]) -> DenseMatrix {
        let sites = self.site_count();
        let mut product = DenseMatrix::identity(sites);
        for slice in 0..self.slices {
            product = self
                .slice_matrix(spin, slice, fields)
                .multiply(&product)
                .expect("square propagators");
        }
        product
    }

    /// `(I + B_sigma)^-1` for one spin.
    pub fn green_function(&self, spin: f64, fields: &[i8]) -> Result<InverseMatrix, MatrixError> {
        let mut matrix = self.propagator(spin, fields);
        for site in 0..self.site_count() {
            matrix[(site, site)] += 1.0;
        }
        InverseMatrix::new(&matrix)
    }

    /// Absolute determinant weight and sign for a field configuration.
    pub fn weight_and_sign(&self, fields: &[i8]) -> Result<(f64, f64), MatrixError> {
        let up = self.green_function(1.0, fields)?;
        let down = self.green_function(-1.0, fields)?;
        let weight = (up.log_abs_det() + down.log_abs_det()).exp();
        Ok((weight, up.sign() * down.sign()))
    }

    /// Observables for one field configuration.
    ///
    /// The HS field decouples the spins, so the double occupancy is the
    /// product of the two spin densities at the same site.
    pub fn observables(&self, fields: &[i8]) -> Result<DqmcObservables, MatrixError> {
        let up = self.green_function(1.0, fields)?;
        let down = self.green_function(-1.0, fields)?;
        Ok(self.observables_from_greens(&up, &down))
    }

    /// Observables from cached equal-time Green's functions.
    ///
    /// The energy is the Hirsch estimator: the kinetic trace
    /// `Tr K - Tr(K G_sigma)` for each spin plus the decoupled interaction
    /// `U (n_up n_down - (n_up + n_down)/2 + 1/4)` summed over sites.
    pub fn observables_from_greens(
        &self,
        up: &InverseMatrix,
        down: &InverseMatrix,
    ) -> DqmcObservables {
        let up_green = up.inverse();
        let down_green = down.inverse();
        let sites = self.site_count();
        let mut density = 0.0;
        let mut double_occupancy = 0.0;
        let mut interaction = 0.0;
        for site in 0..sites {
            let up_density = 1.0 - up_green[(site, site)];
            let down_density = 1.0 - down_green[(site, site)];
            density += up_density + down_density;
            double_occupancy += up_density * down_density;
            interaction += self.interaction
                * (up_density * down_density - 0.5 * (up_density + down_density) + 0.25);
        }
        let kinetic = self.kinetic_energy(up_green) + self.kinetic_energy(down_green);
        let weight = (up.log_abs_det() + down.log_abs_det()).exp();
        DqmcObservables {
            density: density / sites as f64,
            double_occupancy: double_occupancy / sites as f64,
            energy: (kinetic + interaction) / sites as f64,
            sign: up.sign() * down.sign(),
            weight,
        }
    }

    /// `Tr K - Tr(K G)` for one spin, with `K = -t A - mu I`.
    fn kinetic_energy(&self, green: &DenseMatrix) -> f64 {
        let sites = self.site_count();
        let mut energy = -self.chemical_potential * sites as f64;
        for site in 0..sites {
            energy += self.chemical_potential * green[(site, site)];
        }
        for edge in self.graph.edges() {
            energy += self.hopping
                * (green[(edge.target, edge.source)] + green[(edge.source, edge.target)]);
        }
        energy
    }
}

/// Configuration-resolved estimators.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DqmcObservables {
    /// Total density per site (both spins).
    pub density: f64,
    /// Double occupancy per site.
    pub double_occupancy: f64,
    /// Total energy per site (kinetic plus interaction).
    pub energy: f64,
    /// Determinant sign.
    pub sign: f64,
    /// Absolute determinant weight.
    pub weight: f64,
}

fn fermi(energy: f64, beta: f64) -> f64 {
    let x = beta * energy;
    if x > FERMI_CLIP {
        0.0
    } else if x < -FERMI_CLIP {
        1.0
    } else {
        1.0 / (1.0 + x.exp())
    }
}
