//! SSE sampler for the antiferromagnetic transverse-field Ising model.
//!
//! The fixed-`M` operator string uses the Avella–Melko decomposition:
//! `H_1 = J (sigma_z sigma_z + 1)` (bond, matrix element `2J` for parallel
//! spins), `H_0 = h` (diagonal site), and `H_-1 = h (sigma^+ + sigma^-)`
//! (off-diagonal site). The diagonal update samples `H_0`/`H_1`; the cluster
//! update groups spins through null time links and `H_1` bonds, terminates on
//! site operators, flips each cluster with probability 1/2, and toggles the
//! site operators on the cluster boundary. Both site operator types carry the
//! same weight `h`, so the cluster flip is weight-neutral.

use rand::{Rng, RngExt};

use crate::lattice::error::LatticeQmcError;

use super::model::SseTfimModel;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Operator {
    Null,
    Site { site: usize, diagonal: bool },
    Bond { bond: usize },
}

/// SSE sampler state and updates.
#[derive(Debug, Clone)]
pub struct SseTfimSampler {
    model: SseTfimModel,
    operators: Vec<Operator>,
    /// Spin at each time slice (`slices` rows); slice 0 is the trace state.
    spins: Vec<Vec<i8>>,
    initial: Vec<i8>,
    diagonal_proposed: u64,
    diagonal_accepted: u64,
    cluster_proposed: u64,
    cluster_accepted: u64,
}

impl SseTfimSampler {
    /// Initialize a random spin state with an empty operator string.
    pub fn new(model: SseTfimModel, rng: &mut impl Rng) -> Result<Self, LatticeQmcError> {
        let sites = model.sites();
        let initial: Vec<i8> = (0..sites)
            .map(|_| if rng.random::<bool>() { 1 } else { -1 })
            .collect();
        let slices = model.slices();
        let spins = vec![initial.clone(); slices];
        let mut sampler = Self {
            operators: vec![Operator::Null; slices],
            model,
            spins,
            initial,
            diagonal_proposed: 0,
            diagonal_accepted: 0,
            cluster_proposed: 0,
            cluster_accepted: 0,
        };
        if !sampler.recompute_spins() {
            return Err(LatticeQmcError::parameter(
                "initial_state",
                "the initial SSE trace is inconsistent",
            ));
        }
        Ok(sampler)
    }

    /// Model parameters.
    pub const fn model(&self) -> &SseTfimModel {
        &self.model
    }

    /// Expansion order `n` (non-null operators).
    pub fn order(&self) -> usize {
        self.operators
            .iter()
            .filter(|operator| !matches!(operator, Operator::Null))
            .count()
    }

    /// Acceptance rate of the diagonal update.
    pub fn acceptance(&self) -> f64 {
        if self.diagonal_proposed == 0 {
            0.0
        } else {
            self.diagonal_accepted as f64 / self.diagonal_proposed as f64
        }
    }

    /// Fraction of valid cluster flips (should be close to 1).
    pub fn cluster_acceptance(&self) -> f64 {
        if self.cluster_proposed == 0 {
            0.0
        } else {
            self.cluster_accepted as f64 / self.cluster_proposed as f64
        }
    }

    /// One sweep: diagonal update followed by one cluster update.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        self.diagonal_update(rng);
        self.cluster_update(rng);
    }

    /// Physical ferromagnetic TFIM energy
    /// `-<n>/beta + (J N_b + h N)`; spin correlations are in the
    /// positive-weight (rotated) basis.
    pub fn energy(&self) -> f64 {
        -(self.order() as f64) / self.model.beta() + self.model.energy_shift()
    }

    /// Slice-averaged nearest-neighbor `sigma_z sigma_z`.
    pub fn nearest_neighbor_z(&self) -> f64 {
        let mut sum = 0.0;
        for spins in &self.spins {
            for edge in self.model.graph().edges() {
                sum += (spins[edge.source] * spins[edge.target]) as f64;
            }
        }
        sum / (self.spins.len() * self.model.bonds()) as f64
    }

    /// Slice-averaged absolute uniform magnetization.
    pub fn abs_magnetization_z(&self) -> f64 {
        let sites = self.model.sites();
        let mut sum = 0.0;
        for spins in &self.spins {
            let total: i32 = spins.iter().map(|&spin| spin as i32).sum();
            sum += (total as f64 / sites as f64).abs();
        }
        sum / self.spins.len() as f64
    }

    fn diagonal_update(&mut self, rng: &mut impl Rng) {
        let slices = self.model.slices();
        let sites = self.model.sites();
        let bonds = self.model.bonds();
        let beta = self.model.beta();
        let field = self.model.field();
        let weight_sum = self.model.diagonal_weight_sum();
        let site_weight = field * sites as f64;
        let mut order = self.order();
        for slot in 0..slices {
            match self.operators[slot] {
                Operator::Null => {
                    self.diagonal_proposed += 1;
                    let insertion = (beta * weight_sum / (slices - order) as f64).min(1.0);
                    if rng.random::<f64>() >= insertion {
                        continue;
                    }
                    if rng.random::<f64>() * weight_sum < site_weight {
                        let site = rng.random_range(0..sites);
                        self.operators[slot] = Operator::Site {
                            site,
                            diagonal: true,
                        };
                        order += 1;
                        self.diagonal_accepted += 1;
                    } else {
                        let bond = rng.random_range(0..bonds);
                        let edge = self.model.graph().edge(bond);
                        if self.spins[slot][edge.source] == self.spins[slot][edge.target] {
                            self.operators[slot] = Operator::Bond { bond };
                            order += 1;
                            self.diagonal_accepted += 1;
                        }
                    }
                }
                Operator::Site { diagonal: true, .. } | Operator::Bond { .. } => {
                    self.diagonal_proposed += 1;
                    let removal = ((slices - order + 1) as f64 / (beta * weight_sum)).min(1.0);
                    if rng.random::<f64>() < removal {
                        self.operators[slot] = Operator::Null;
                        order -= 1;
                        self.diagonal_accepted += 1;
                    }
                }
                Operator::Site {
                    diagonal: false, ..
                } => {}
            }
        }
    }

    fn cluster_update(&mut self, rng: &mut impl Rng) {
        let slices = self.model.slices();
        let sites = self.model.sites();
        let nodes = slices * sites;
        let mut parent: Vec<usize> = (0..nodes).collect();
        for slot in 0..slices {
            match self.operators[slot] {
                Operator::Site { site, .. } => {
                    for other in 0..sites {
                        if other == site {
                            continue;
                        }
                        union(
                            &mut parent,
                            slot * sites + other,
                            ((slot + 1) % slices) * sites + other,
                        );
                    }
                }
                Operator::Bond { bond } => {
                    let edge = self.model.graph().edge(bond);
                    for site in 0..sites {
                        union(
                            &mut parent,
                            slot * sites + site,
                            ((slot + 1) % slices) * sites + site,
                        );
                    }
                    union(
                        &mut parent,
                        slot * sites + edge.source,
                        slot * sites + edge.target,
                    );
                }
                Operator::Null => {
                    for site in 0..sites {
                        union(
                            &mut parent,
                            slot * sites + site,
                            ((slot + 1) % slices) * sites + site,
                        );
                    }
                }
            }
        }
        let mut root = vec![0; nodes];
        for (node, root_slot) in root.iter_mut().enumerate() {
            *root_slot = find(&mut parent, node);
        }
        let mut flip = vec![false; nodes];
        let mut decided = vec![false; nodes];
        for &root_node in &root {
            if !decided[root_node] {
                decided[root_node] = true;
                flip[root_node] = rng.random::<bool>();
            }
        }
        let old_spins = self.spins.clone();
        let old_operators = self.operators.clone();
        let old_initial = self.initial.clone();
        let mut new_spins = self.spins.clone();
        for slot in 0..slices {
            for site in 0..sites {
                if flip[root[slot * sites + site]] {
                    new_spins[slot][site] = -new_spins[slot][site];
                }
            }
        }
        let mut new_operators = self.operators.clone();
        for (slot, &operator) in self.operators.iter().enumerate() {
            if let Operator::Site { site, diagonal } = operator {
                let input = slot * sites + site;
                let output = ((slot + 1) % slices) * sites + site;
                if flip[root[input]] ^ flip[root[output]] {
                    new_operators[slot] = Operator::Site {
                        site,
                        diagonal: !diagonal,
                    };
                }
            }
        }
        self.operators = new_operators;
        self.spins = new_spins.clone();
        self.initial = new_spins[0].clone();
        self.cluster_proposed += 1;
        let trace_ok = self.recompute_spins();
        let consistent = trace_ok && self.spins == new_spins && self.bonds_valid();
        if consistent {
            self.cluster_accepted += 1;
        } else {
            self.spins = old_spins;
            self.operators = old_operators;
            self.initial = old_initial;
        }
    }

    fn recompute_spins(&mut self) -> bool {
        let sites = self.model.sites();
        let mut state = self.initial.clone();
        for slot in 0..self.spins.len() {
            self.spins[slot].copy_from_slice(&state);
            if let Operator::Site {
                site,
                diagonal: false,
            } = self.operators[slot]
            {
                state[site] = -state[site];
            }
        }
        state == self.initial && state.len() == sites
    }

    fn bonds_valid(&self) -> bool {
        for (slot, operator) in self.operators.iter().enumerate() {
            if let Operator::Bond { bond } = operator {
                let edge = self.model.graph().edge(*bond);
                if self.spins[slot][edge.source] != self.spins[slot][edge.target] {
                    return false;
                }
            }
        }
        true
    }

    /// Diagnostic map of the current operator string (for tests).
    pub fn operator_kinds(&self) -> Vec<(u8, usize)> {
        self.operators
            .iter()
            .map(|operator| match operator {
                Operator::Null => (0, 0),
                Operator::Site { site, diagonal } => (if *diagonal { 1 } else { 2 }, *site),
                Operator::Bond { bond } => (3, *bond),
            })
            .collect()
    }
}

fn find(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
}

fn union(parent: &mut [usize], first: usize, second: usize) {
    let first_root = find(parent, first);
    let second_root = find(parent, second);
    if first_root != second_root {
        parent[second_root] = first_root;
    }
}
