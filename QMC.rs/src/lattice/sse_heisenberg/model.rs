//! Antiferromagnetic spin-1/2 Heisenberg model for the SSE solver.
//!
//! The sampled operator sum is the positive decomposition of `-H + J N_b/4`,
//!
//! `H_sim = sum_b J (1/4 - S_i^z S_j^z) - (J/2) (S_i^+ S_j^- + S_i^- S_j^+)`,
//!
//! in the sublattice-rotated basis. Every non-zero matrix element is `J/2`,
//! so both the diagonal and the off-diagonal weights are positive and equal.
//! The physical energy is `E = -<n>/beta + J N_b/4`.
//!
//! The rotation that makes the exchange matrix element positive requires a
//! bipartition, so non-bipartite graphs are rejected at construction.

use std::collections::VecDeque;

use crate::graph::CsrGraph;
use crate::lattice::error::LatticeQmcError;

/// Validated Heisenberg parameters for the SSE representation.
#[derive(Debug, Clone)]
pub struct SseHeisenbergModel {
    graph: CsrGraph,
    coupling: f64,
    beta: f64,
    slices: usize,
    colors: Vec<bool>,
}

impl SseHeisenbergModel {
    /// Build a model. `slices` is the fixed number of operator slots `M`.
    pub fn new(
        graph: CsrGraph,
        coupling: f64,
        beta: f64,
        slices: usize,
    ) -> Result<Self, LatticeQmcError> {
        if !coupling.is_finite() || coupling <= 0.0 {
            return Err(LatticeQmcError::parameter(
                "J",
                "must be finite and positive",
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
                "the Heisenberg model needs at least one bond",
            ));
        }
        let Some(colors) = bipartite_colors(&graph) else {
            return Err(LatticeQmcError::parameter(
                "topology",
                "the positive-weight Heisenberg decomposition needs a bipartite graph",
            ));
        };
        Ok(Self {
            graph,
            coupling,
            beta,
            slices,
            colors,
        })
    }

    /// Underlying lattice geometry.
    pub const fn graph(&self) -> &CsrGraph {
        &self.graph
    }

    /// Exchange coupling `J`.
    pub const fn coupling(&self) -> f64 {
        self.coupling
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

    /// Bipartite color of a site (`false`/`true` on the two sublattices).
    pub fn color(&self, site: usize) -> bool {
        self.colors[site]
    }

    /// Number of bonds.
    pub fn bonds(&self) -> usize {
        self.graph.edge_count()
    }

    /// Constant `J N_b / 4` relating the sampled operator sum to the energy.
    pub fn energy_shift(&self) -> f64 {
        self.coupling * self.bonds() as f64 / 4.0
    }

    /// Sum of the diagonal matrix-element weights, `J N_b / 2`.
    pub fn diagonal_weight_sum(&self) -> f64 {
        self.coupling * self.bonds() as f64 / 2.0
    }
}

fn bipartite_colors(graph: &CsrGraph) -> Option<Vec<bool>> {
    let mut color = vec![None::<bool>; graph.site_count()];
    for start in 0..graph.site_count() {
        if color[start].is_some() {
            continue;
        }
        color[start] = Some(false);
        let mut queue = VecDeque::from([start]);
        while let Some(site) = queue.pop_front() {
            let next_color = !color[site].expect("colored");
            for neighbor in graph.neighbors(site) {
                match color[neighbor.site] {
                    None => {
                        color[neighbor.site] = Some(next_color);
                        queue.push_back(neighbor.site);
                    }
                    Some(existing) if existing != next_color => return None,
                    Some(_) => {}
                }
            }
        }
    }
    Some(
        color
            .into_iter()
            .map(|value| value.expect("colored"))
            .collect(),
    )
}
