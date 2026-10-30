//! Canonical Bose–Hubbard model and its exact imaginary-time kernel.
//!
//! The Hamiltonian on a [`CsrGraph`] is
//!
//! `H = -t sum_<ij> (b_i^dag b_j + h.c.) + U/2 sum_i n_i (n_i - 1)
//!      - mu sum_i n_i`,
//!
//! restricted to a fixed total particle number and a per-site occupation
//! cutoff. For small systems the exact kernel `K = exp(-tau H)` is dense and
//! positive (the bosonic hopping is stoquastic), so the path integral
//! `Tr K^M` can be sampled without a Trotter splitting. This is the
//! small-system reference implementation; a worm/worldline representation
//! is the production follow-up for larger lattices.

use std::collections::HashMap;

use nalgebra::{DMatrix, SymmetricEigen};

use crate::graph::CsrGraph;
use crate::lattice::error::LatticeQmcError;

/// Largest supported truncated Hilbert-space dimension for the dense
/// kernel (the dense eigendecomposition is cubic in this number).
pub const MAX_KERNEL_DIMENSION: usize = 512;

/// Validated canonical Bose–Hubbard model with an exact kernel.
#[derive(Debug, Clone)]
pub struct BoseHubbardModel {
    graph: CsrGraph,
    hopping: f64,
    interaction: f64,
    chemical_potential: f64,
    max_occupation: usize,
    particles: usize,
    beta: f64,
    slices: usize,
    basis: Vec<Vec<u8>>,
    hamiltonian: Vec<f64>,
    kernel: Vec<f64>,
    energy_kernel: Vec<f64>,
}

impl BoseHubbardModel {
    /// Build a model in the canonical sector with `particles` bosons.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        graph: CsrGraph,
        hopping: f64,
        interaction: f64,
        chemical_potential: f64,
        max_occupation: usize,
        particles: usize,
        beta: f64,
        slices: usize,
    ) -> Result<Self, LatticeQmcError> {
        if !hopping.is_finite() || hopping < 0.0 {
            return Err(LatticeQmcError::parameter(
                "t",
                "must be finite and non-negative",
            ));
        }
        if !interaction.is_finite() {
            return Err(LatticeQmcError::parameter("U", "must be finite"));
        }
        if !chemical_potential.is_finite() {
            return Err(LatticeQmcError::parameter("mu", "must be finite"));
        }
        if !(1..=3).contains(&max_occupation) {
            return Err(LatticeQmcError::parameter(
                "max_occupation",
                "must be between 1 and 3",
            ));
        }
        if particles > graph.site_count() * max_occupation {
            return Err(LatticeQmcError::parameter(
                "particles",
                "exceeds sites * max_occupation",
            ));
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(LatticeQmcError::parameter("beta", "must be positive"));
        }
        if slices == 0 {
            return Err(LatticeQmcError::parameter("slices", "must be at least 1"));
        }
        if graph.edge_count() == 0 {
            return Err(LatticeQmcError::parameter(
                "topology",
                "the Bose-Hubbard model needs at least one bond",
            ));
        }
        let base = max_occupation + 1;
        let basis = enumerate_sector(graph.site_count(), max_occupation, particles);
        let dimension = basis.len();
        if dimension == 0 {
            return Err(LatticeQmcError::parameter(
                "particles",
                "the canonical sector is empty",
            ));
        }
        if dimension > MAX_KERNEL_DIMENSION {
            return Err(LatticeQmcError::parameter(
                "particles",
                format!(
                    "canonical dimension {dimension} exceeds the dense-kernel limit \
                     {MAX_KERNEL_DIMENSION}"
                ),
            ));
        }
        let encoded = basis
            .iter()
            .enumerate()
            .map(|(index, state)| (encode(state, base), index))
            .collect::<HashMap<_, _>>();

        let mut hamiltonian = vec![0.0; dimension * dimension];
        for (index, state) in basis.iter().enumerate() {
            let mut diagonal = 0.0;
            for &occupation in state {
                let n = occupation as f64;
                diagonal += 0.5 * interaction * n * (n - 1.0) - chemical_potential * n;
            }
            hamiltonian[index * dimension + index] += diagonal;

            for edge in graph.edges() {
                let i = edge.source;
                let j = edge.target;
                let i_occupation = state[i] as usize;
                let j_occupation = state[j] as usize;
                if i_occupation >= max_occupation || j_occupation == 0 {
                    continue;
                }
                let mut flipped = state.clone();
                flipped[i] += 1;
                flipped[j] -= 1;
                let target = encoded[&encode(&flipped, base)];
                if target <= index {
                    continue;
                }
                let amplitude = -hopping
                    * edge.weight
                    * ((i_occupation + 1) as f64).sqrt()
                    * (j_occupation as f64).sqrt();
                hamiltonian[index * dimension + target] = amplitude;
                hamiltonian[target * dimension + index] = amplitude;
            }
        }

        let matrix = DMatrix::from_row_slice(dimension, dimension, &hamiltonian);
        let eigen = SymmetricEigen::new(matrix);
        let delta_tau = beta / slices as f64;
        let mut kernel = vec![0.0; dimension * dimension];
        let mut energy_kernel = vec![0.0; dimension * dimension];
        for row in 0..dimension {
            for column in 0..dimension {
                let mut value = 0.0;
                let mut energy = 0.0;
                for level in 0..dimension {
                    let weight = (-delta_tau * eigen.eigenvalues[level]).exp();
                    let overlap =
                        eigen.eigenvectors[(row, level)] * eigen.eigenvectors[(column, level)];
                    value += overlap * weight;
                    energy += overlap * eigen.eigenvalues[level] * weight;
                }
                if value < -1e-10 {
                    return Err(LatticeQmcError::parameter(
                        "topology",
                        "the exact kernel has a negative entry (non-stoquastic \
                         coupling); this solver requires t >= 0 and positive edge weights",
                    ));
                }
                kernel[row * dimension + column] = value.max(0.0);
                energy_kernel[row * dimension + column] = energy;
            }
        }

        Ok(Self {
            graph,
            hopping,
            interaction,
            chemical_potential,
            max_occupation,
            particles,
            beta,
            slices,
            basis,
            hamiltonian,
            kernel,
            energy_kernel,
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

    /// On-site interaction `U`.
    pub const fn interaction(&self) -> f64 {
        self.interaction
    }

    /// Chemical potential `mu` (a constant in the canonical sector).
    pub const fn chemical_potential(&self) -> f64 {
        self.chemical_potential
    }

    /// Per-site occupation cutoff.
    pub const fn max_occupation(&self) -> usize {
        self.max_occupation
    }

    /// Fixed total particle number.
    pub const fn particles(&self) -> usize {
        self.particles
    }

    /// Inverse temperature.
    pub const fn beta(&self) -> f64 {
        self.beta
    }

    /// Number of imaginary-time slices.
    pub const fn slices(&self) -> usize {
        self.slices
    }

    /// Imaginary-time spacing.
    pub fn delta_tau(&self) -> f64 {
        self.beta / self.slices as f64
    }

    /// Truncated canonical Hilbert-space dimension.
    pub fn dimension(&self) -> usize {
        self.basis.len()
    }

    /// Occupation basis of the canonical sector.
    pub fn basis(&self) -> &[Vec<u8>] {
        &self.basis
    }

    /// Row-major Hamiltonian in the canonical basis (the exact reference).
    pub fn hamiltonian(&self) -> &[f64] {
        &self.hamiltonian
    }

    /// Exact kernel element `K[a, b]`.
    pub fn kernel(&self, a: usize, b: usize) -> f64 {
        self.kernel[a * self.basis.len() + b]
    }

    /// Exact local energy estimator for the link `a -> b`,
    /// `(H K)[a, b] / K[a, b]`; `None` when the link has zero weight.
    pub fn link_energy(&self, a: usize, b: usize) -> Option<f64> {
        let dimension = self.basis.len();
        let weight = self.kernel[a * dimension + b];
        if weight <= 0.0 {
            None
        } else {
            Some(self.energy_kernel[a * dimension + b] / weight)
        }
    }

    /// Occupation of `site` in basis state `state`.
    pub fn occupation(&self, state: usize, site: usize) -> f64 {
        self.basis[state][site] as f64
    }
}

fn enumerate_sector(sites: usize, max_occupation: usize, particles: usize) -> Vec<Vec<u8>> {
    fn recurse(
        position: usize,
        remaining: usize,
        sites: usize,
        max_occupation: usize,
        state: &mut Vec<u8>,
        output: &mut Vec<Vec<u8>>,
    ) {
        if position == sites {
            if remaining == 0 {
                output.push(state.clone());
            }
            return;
        }
        for occupation in 0..=max_occupation.min(remaining) {
            state[position] = occupation as u8;
            recurse(
                position + 1,
                remaining - occupation,
                sites,
                max_occupation,
                state,
                output,
            );
        }
        state[position] = 0;
    }

    let mut output = Vec::new();
    let mut state = vec![0u8; sites];
    recurse(0, particles, sites, max_occupation, &mut state, &mut output);
    output
}

fn encode(state: &[u8], base: usize) -> u64 {
    state
        .iter()
        .fold(0u64, |code, &n| code * base as u64 + n as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_site_sector_has_three_states_and_a_symmetric_kernel() {
        let graph = CsrGraph::chain(2, false).expect("chain");
        let model = BoseHubbardModel::new(graph, 1.0, 3.0, 0.0, 2, 2, 2.0, 8).expect("model");
        assert_eq!(model.dimension(), 3);
        let dimension = model.dimension();
        for a in 0..dimension {
            for b in 0..dimension {
                let forward = model.kernel(a, b);
                let backward = model.kernel(b, a);
                assert!((forward - backward).abs() < 1e-12);
                assert!(forward >= 0.0);
            }
        }
        // The Hamiltonian is symmetric and conserves the particle number.
        for a in 0..dimension {
            for b in 0..dimension {
                let forward = model.hamiltonian()[a * dimension + b];
                let backward = model.hamiltonian()[b * dimension + a];
                assert!((forward - backward).abs() < 1e-12);
            }
            assert!(model.basis()[a].iter().map(|&n| n as usize).sum::<usize>() == 2);
        }
    }
}
