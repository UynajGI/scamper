//! Worm algorithm in the high-temperature bond expansion of the space-time
//! Ising model.
//!
//! The Trotterized TFIM maps onto the classical Ising model with spatial
//! coupling `K_s = Delta_tau * J` and temporal coupling
//! `K_t = -1/2 ln(tanh(Delta_tau * h))`. Expanding
//! `exp(K sigma sigma) = cosh K (1 + v sigma sigma)` with `v = tanh K` turns
//! the partition function into a sum over occupied-bond graphs with weight
//! `prod_b v_b` and even degree at every vertex. A worm carries two odd
//! vertices: a fixed tail and a moving head. Toggling a bond at the head moves
//! it; when the head returns to the tail the graph closes.
//!
//! Because the closed sector is the `G = 1` reference, the ratio of open to
//! closed visits estimates the spin-spin correlation exactly:
//! `G(tail, head) = <sigma_tail sigma_head>`.

use rand::{Rng, RngExt};

use crate::lattice::error::LatticeQmcError;
use crate::lattice::pimc::model::PimcTfimModel;

struct Bond {
    neighbor: usize,
    id: usize,
    activation: f64,
}

/// Fixed-tail worm sampler for the space-time Ising model.
pub struct WormTfimSampler {
    model: PimcTfimModel,
    incidence: Vec<Vec<Bond>>,
    occupied: Vec<bool>,
    head: usize,
    tail: usize,
    closed_visits: u64,
    open_visits: Vec<u64>,
    moves_per_sweep: usize,
    proposed: u64,
    accepted: u64,
}

impl WormTfimSampler {
    /// Build the bond lattice and start from the empty (closed) graph.
    pub fn new(
        model: PimcTfimModel,
        tail_slice: usize,
        tail_site: usize,
    ) -> Result<Self, LatticeQmcError> {
        let slices = model.slices();
        let sites = model.site_count();
        if tail_slice >= slices || tail_site >= sites {
            return Err(LatticeQmcError::parameter(
                "worm_tail",
                format!(
                    "tail ({tail_slice}, {tail_site}) is outside the {slices}x{sites} space-time lattice"
                ),
            ));
        }
        let vertices = slices * sites;
        let mut incidence: Vec<Vec<Bond>> = (0..vertices).map(|_| Vec::new()).collect();
        let temporal_activation = model.time_coupling().tanh();
        for slice in 0..slices {
            for site in 0..sites {
                let vertex = slice * sites + site;
                let next = ((slice + 1) % slices) * sites + site;
                let id = slice * sites + site;
                incidence[vertex].push(Bond {
                    neighbor: next,
                    id,
                    activation: temporal_activation,
                });
                incidence[next].push(Bond {
                    neighbor: vertex,
                    id,
                    activation: temporal_activation,
                });
            }
        }
        let temporal_bonds = vertices;
        let spatial_activations: Vec<f64> = model
            .space_couplings()
            .iter()
            .map(|coupling| coupling.tanh())
            .collect();
        let edges = model.graph().edge_count();
        for slice in 0..slices {
            for (edge_index, edge) in model.graph().edges().iter().enumerate() {
                let id = temporal_bonds + slice * edges + edge_index;
                let activation = spatial_activations[edge_index];
                let source = slice * sites + edge.source;
                let target = slice * sites + edge.target;
                incidence[source].push(Bond {
                    neighbor: target,
                    id,
                    activation,
                });
                incidence[target].push(Bond {
                    neighbor: source,
                    id,
                    activation,
                });
            }
        }
        let tail = tail_slice * sites + tail_site;
        Ok(Self {
            model,
            incidence,
            occupied: vec![false; temporal_bonds + slices * edges],
            head: tail,
            tail,
            closed_visits: 0,
            open_visits: vec![0; vertices],
            moves_per_sweep: (16 * vertices).max(1),
            proposed: 0,
            accepted: 0,
        })
    }

    /// Model parameters.
    pub fn model(&self) -> &PimcTfimModel {
        &self.model
    }

    /// Current head vertex.
    pub fn head(&self) -> usize {
        self.head
    }

    /// Fixed tail vertex.
    pub fn tail(&self) -> usize {
        self.tail
    }

    /// One sweep of head moves.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        for _ in 0..self.moves_per_sweep {
            self.step(rng);
        }
    }

    /// Clear the correlation histogram without touching the configuration.
    pub fn reset_measurements(&mut self) {
        self.closed_visits = 0;
        self.open_visits.fill(0);
    }

    /// `G(tail, (slice, site)) = <sigma_tail sigma_slice,site>`.
    ///
    /// The tail itself is the `G = 1` reference. Returns `NaN` before any
    /// closed visit has been recorded.
    pub fn green(&self, slice: usize, site: usize) -> f64 {
        let vertex = slice * self.model.site_count() + site;
        if vertex == self.tail {
            return 1.0;
        }
        if self.closed_visits == 0 {
            return f64::NAN;
        }
        self.open_visits[vertex] as f64 / self.closed_visits as f64
    }

    /// Mean of `green` over the space-time lattice.
    pub fn average_green(&self) -> f64 {
        if self.closed_visits == 0 {
            return f64::NAN;
        }
        let vertices = self.open_visits.len();
        let open: u64 = self.open_visits.iter().sum();
        (open as f64 / self.closed_visits as f64 + 1.0) / vertices as f64
    }

    /// Fraction of recorded states in the closed sector.
    pub fn closed_fraction(&self) -> f64 {
        let open: u64 = self.open_visits.iter().sum();
        let total = self.closed_visits + open;
        if total == 0 {
            0.0
        } else {
            self.closed_visits as f64 / total as f64
        }
    }

    /// Fraction of occupied bonds.
    pub fn bond_density(&self) -> f64 {
        if self.occupied.is_empty() {
            return 0.0;
        }
        let occupied = self.occupied.iter().filter(|&&value| value).count();
        occupied as f64 / self.occupied.len() as f64
    }

    /// Fraction of accepted head moves.
    pub fn acceptance(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    fn step(&mut self, rng: &mut impl Rng) {
        self.proposed += 1;
        let head = self.head;
        let degree = self.incidence[head].len();
        if degree == 0 {
            return;
        }
        let slot = rng.random_range(0..degree);
        let (neighbor, id, activation) = {
            let bond = &self.incidence[head][slot];
            (bond.neighbor, bond.id, bond.activation)
        };
        let neighbor_degree = self.incidence[neighbor].len() as f64;
        let occupied = self.occupied[id];
        let ratio = if occupied {
            let remove = if activation > 0.0 {
                1.0 / activation
            } else {
                f64::INFINITY
            };
            remove * degree as f64 / neighbor_degree
        } else {
            activation * degree as f64 / neighbor_degree
        };
        if rng.random::<f64>() < ratio.min(1.0) {
            self.occupied[id] = !occupied;
            self.head = neighbor;
            self.accepted += 1;
        }
        if self.head == self.tail {
            self.closed_visits += 1;
        } else {
            self.open_visits[self.head] += 1;
        }
    }
}
