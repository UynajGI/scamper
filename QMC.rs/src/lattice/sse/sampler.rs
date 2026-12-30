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

use carlo_rs::compute::resident::ResidentBackend;
use carlo_rs::{ComputeContext, ComputeError};
use rand::{Rng, RngExt};

use crate::lattice::error::LatticeQmcError;

use super::model::SseTfimModel;
use super::resident::SpinDots;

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
        let sampler = Self {
            operators: vec![Operator::Null; slices],
            model,
            spins,
            initial,
            diagonal_proposed: 0,
            diagonal_accepted: 0,
            cluster_proposed: 0,
            cluster_accepted: 0,
        };
        if !sampler.trace_valid() {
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

    /// Sweep each sampler once with its own RNG, paired by index. Unequal
    /// lengths are rejected before any chain or RNG advances.
    pub fn sweep_independent<R: Rng + Send>(
        ctx: &ComputeContext,
        samplers: &mut [Self],
        rngs: &mut [R],
    ) -> Result<(), ComputeError> {
        ctx.for_each_pair_mut(samplers, rngs, |_, sampler, rng| sampler.sweep(rng))
    }

    /// Physical ferromagnetic TFIM energy
    /// `-<n>/beta + (J N_b + h N)`; spin correlations are in the
    /// positive-weight (rotated) basis.
    pub fn energy(&self) -> f64 {
        -(self.order() as f64) / self.model.beta() + self.model.energy_shift()
    }

    /// Slice-averaged nearest-neighbor `sigma_z sigma_z`.
    pub fn nearest_neighbor_z(&self) -> f64 {
        let sum = self.sum_over_slices(|spins| self.neighbor_sum(spins));
        sum / (self.spins.len() * self.model.bonds()) as f64
    }

    fn neighbor_sum(&self, spins: &[i8]) -> f64 {
        let mut total = 0.0;
        for edge in self.model.graph().edges() {
            total += (spins[edge.source] * spins[edge.target]) as f64;
        }
        total
    }

    /// Slice-averaged absolute uniform magnetization.
    pub fn abs_magnetization_z(&self) -> f64 {
        let sum = self.sum_over_slices(|spins| self.abs_magnetization(spins));
        sum / self.spins.len() as f64
    }

    fn abs_magnetization(&self, spins: &[i8]) -> f64 {
        let total: i32 = spins.iter().map(|&spin| spin as i32).sum();
        (total as f64 / self.model.sites() as f64).abs()
    }

    /// Measure `(nearest_neighbor_z, abs_magnetization_z)` on independent
    /// runs of identical slices. The last operator closes the trace and
    /// does not introduce another measured row.
    pub fn spin_observables_with_context(&self, ctx: &ComputeContext) -> (f64, f64) {
        if ctx.threads() == 1 {
            return (self.nearest_neighbor_z(), self.abs_magnetization_z());
        }
        let slices = self.spins.len();
        let mut starts: Vec<_> = self.spin_run_starts().collect();
        let values = ctx.map_indexed(starts.len(), |i| {
            let spins = &self.spins[starts[i]];
            (self.neighbor_sum(spins), self.abs_magnetization(spins))
        });
        starts.push(slices);
        let mut neighbors = 0.0;
        let mut magnetization = 0.0;
        for (range, (z, m)) in starts.windows(2).zip(values) {
            // Multiplication by the run length would change rounding.
            for _ in range[0]..range[1] {
                neighbors += z;
                magnetization += m;
            }
        }
        (
            neighbors / (slices * self.model.bonds()) as f64,
            magnetization / slices as f64,
        )
    }

    fn spin_run_starts(&self) -> impl Iterator<Item = usize> + '_ {
        let changes = self.operators[..self.spins.len() - 1]
            .iter()
            .enumerate()
            .filter_map(|(slot, op)| {
                matches!(
                    op,
                    Operator::Site {
                        diagonal: false,
                        ..
                    }
                )
                .then_some(slot + 1)
            });
        std::iter::once(0).chain(changes)
    }

    /// Slice-averaged `(nearest_neighbor_z, abs_magnetization_z)` on the selected backend.
    pub fn spin_observables_with_backend(
        &self,
        ctx: &ComputeContext,
        backend: ResidentBackend,
    ) -> Result<(f64, f64), ComputeError> {
        let slices = self.spins.len();
        let sites = self.model.sites();
        let edges = self.model.graph().edges();
        let run_count = self.spin_run_starts().count();
        let mut dots = SpinDots::new(ctx, backend, run_count, sites.max(edges.len()))?;
        let rows = dots.rows();
        let _scratch = ctx.reserve::<(usize, f64, f64)>(rows)?;
        let mut starts = Vec::with_capacity(rows);
        let mut bonds = vec![0.0; rows];
        let mut spins = vec![0.0; rows];
        let mut runs = self.spin_run_starts().peekable();
        let mut neighbors = 0.0;
        let mut magnetization = 0.0;
        while runs.peek().is_some() {
            starts.clear();
            starts.extend(runs.by_ref().take(rows));
            let n = starts.len();
            bonds[..n].fill(0.0);
            spins[..n].fill(0.0);
            dots.accumulate(&mut bonds[..n], edges.len(), |row, bond| {
                let state = &self.spins[starts[row]];
                let edge = &edges[bond];
                (state[edge.source], state[edge.target])
            })?;
            dots.accumulate(&mut spins[..n], sites, |row, site| {
                (self.spins[starts[row]][site], 1)
            })?;
            let next = runs.peek().copied().unwrap_or(slices);
            for (i, &start) in starts.iter().enumerate() {
                let end = starts.get(i + 1).copied().unwrap_or(next);
                let m = (spins[i] / sites as f64).abs();
                for _ in start..end {
                    neighbors += bonds[i];
                    magnetization += m;
                }
            }
        }
        Ok((
            neighbors / (slices as f64 * edges.len() as f64),
            magnetization / slices as f64,
        ))
    }

    // Only off-diagonal site operators change the next row. Keep one
    // addition per slice to preserve the magnetization's rounding order.
    fn sum_over_slices(&self, measure: impl Fn(&[i8]) -> f64) -> f64 {
        let mut value = measure(&self.spins[0]);
        let mut sum = value;
        for (operator, row) in self.operators.iter().zip(&self.spins[1..]) {
            if let Operator::Site {
                diagonal: false, ..
            } = operator
            {
                value = measure(row);
            }
            sum += value;
        }
        sum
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
        let sites = self.model.sites();
        // Only site operators cut worldlines. Number segments in first-visit
        // order (slice zero, then each cut) to preserve the order of RNG draws.
        let mut current: Vec<_> = (0..sites).collect();
        let mut parent = current.clone();
        for &operator in &self.operators {
            match operator {
                Operator::Site { site, .. } => {
                    current[site] = parent.len();
                    parent.push(parent.len());
                }
                Operator::Bond { bond } => {
                    let edge = self.model.graph().edge(bond);
                    union(&mut parent, current[edge.source], current[edge.target]);
                }
                Operator::Null => {}
            }
        }
        // Close the trace. A cut at the last slot starts a segment already
        // represented at slice zero, so it never needs another draw.
        for (site, &last) in current.iter().enumerate() {
            union(&mut parent, last, site);
        }
        let mut flip = vec![0i8; parent.len()];
        for segment in 0..parent.len() {
            let root = find(&mut parent, segment);
            if flip[root] == 0 {
                flip[root] = if rng.random::<bool>() { -1 } else { 1 };
            }
            flip[segment] = flip[root];
        }

        self.cluster_proposed += 1;
        self.apply_flips(&flip);
        if self.trace_valid() && self.bonds_valid() {
            self.cluster_accepted += 1;
        } else {
            // Applying the same signs twice restores spins and site operators.
            self.apply_flips(&flip);
        }
    }

    fn apply_flips(&mut self, flip: &[i8]) {
        let (first, rest) = flip.split_at(self.model.sites());
        let mut signs = first.to_vec();
        let mut outputs = rest.iter();
        for (row, operator) in self.spins.iter_mut().zip(&mut self.operators) {
            for (spin, sign) in row.iter_mut().zip(&signs) {
                *spin *= sign;
            }
            if let Operator::Site { site, diagonal } = operator {
                let output = *outputs.next().expect("one segment per site operator");
                *diagonal ^= signs[*site] != output;
                signs[*site] = output;
            }
        }
        self.initial.copy_from_slice(&self.spins[0]);
    }

    fn trace_valid(&self) -> bool {
        let mut state = self.initial.clone();
        for (row, operator) in self.spins.iter().zip(&self.operators) {
            if *row != state {
                return false;
            }
            if let Operator::Site {
                site,
                diagonal: false,
            } = *operator
            {
                state[site] = -state[site];
            }
        }
        state == self.initial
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
