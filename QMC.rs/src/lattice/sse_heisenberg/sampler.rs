//! Deterministic-loop SSE sampler for the antiferromagnetic Heisenberg model.
//!
//! The operator string alternates diagonal `H_1 = J(1/4 - S_i^z S_j^z)` and
//! off-diagonal `H_2 = -(J/2)(S_i^+ S_j^- + S_i^- S_j^+)` bond operators. In
//! the rotated basis both have the positive matrix element `J/2`, so the loop
//! flip is weight-neutral. A loop follows the propagation direction and turns
//! back onto the other site at every bond operator; flipping a loop flips its
//! spins and toggles each crossed operator between the two types. All loops
//! are flipped independently with probability 1/2 (Swendsen-Wang).

use rand::{Rng, RngExt};

use crate::lattice::error::LatticeQmcError;

use super::model::SseHeisenbergModel;
use super::on_the_fly::{OnTheFlyOperators, Operator};

/// How the operator string is stored.
///
/// [`Self::Wide`] is the original `Vec<Operator>` layout (16 bytes per slot on
/// a 64-bit target); [`Self::Compact`] packs every slot into a `u32` (4 bytes)
/// and decodes vertices on demand. Both variants answer the same queries with
/// the same values, and neither draws a random number, so the two modes are
/// bit-for-bit equivalent for the same seed. The variant is fixed for the
/// lifetime of a sampler, so the dispatch below is perfectly predictable.
#[derive(Debug, Clone)]
enum OperatorStorage {
    /// One [`Operator`] per time slot.
    Wide(Vec<Operator>),
    /// One packed `u32` per time slot.
    Compact(OnTheFlyOperators),
}

impl OperatorStorage {
    /// Empty string of `slots` null operators.
    fn wide(slots: usize) -> Self {
        Self::Wide(vec![Operator::Null; slots])
    }

    /// Number of time slots.
    fn len(&self) -> usize {
        match self {
            Self::Wide(operators) => operators.len(),
            Self::Compact(packed) => packed.len(),
        }
    }

    /// Decode one slot.
    fn get(&self, slot: usize) -> Operator {
        match self {
            Self::Wide(operators) => operators[slot],
            Self::Compact(packed) => packed.get(slot),
        }
    }

    /// Encode one slot.
    fn set(&mut self, slot: usize, operator: Operator) {
        match self {
            Self::Wide(operators) => operators[slot] = operator,
            Self::Compact(packed) => packed.set(slot, operator),
        }
    }

    /// Expansion order (non-null slots).
    fn order(&self) -> usize {
        match self {
            Self::Wide(operators) => operators.iter().filter(|op| !op.is_null()).count(),
            Self::Compact(packed) => packed.order(),
        }
    }

    /// Whether the compact encoding is in use.
    const fn is_compact(&self) -> bool {
        matches!(self, Self::Compact(_))
    }

    /// Payload bytes of the slot array, excluding the `Vec` header.
    fn storage_bytes(&self) -> usize {
        match self {
            Self::Wide(operators) => operators.len() * std::mem::size_of::<Operator>(),
            Self::Compact(packed) => packed.storage_bytes(),
        }
    }
}

/// SSE sampler state and updates.
#[derive(Debug, Clone)]
pub struct SseHeisenbergSampler {
    model: SseHeisenbergModel,
    /// Operator string; either wide (`Operator`) or packed (`u32`) slots.
    operators: OperatorStorage,
    /// Spin at each time slice (`slices` rows); slice 0 is the trace state.
    spins: Vec<Vec<i8>>,
    initial: Vec<i8>,
    /// Sites whose trace state is fixed by a diagonal measurement.
    frozen: Vec<(usize, i8)>,
    diagonal_proposed: u64,
    diagonal_accepted: u64,
    loop_proposed: u64,
    loop_accepted: u64,
    loops_visited: u64,
    loops_flipped: u64,
}

impl SseHeisenbergSampler {
    /// Initialize a random spin state with an empty operator string.
    pub fn new(model: SseHeisenbergModel, rng: &mut impl Rng) -> Result<Self, LatticeQmcError> {
        let sites = model.sites();
        let initial: Vec<i8> = (0..sites)
            .map(|_| if rng.random::<bool>() { 1 } else { -1 })
            .collect();
        let slices = model.slices();
        let spins = vec![initial.clone(); slices];
        let mut sampler = Self {
            operators: OperatorStorage::wide(slices),
            model,
            spins,
            initial,
            frozen: Vec::new(),
            diagonal_proposed: 0,
            diagonal_accepted: 0,
            loop_proposed: 0,
            loop_accepted: 0,
            loops_visited: 0,
            loops_flipped: 0,
        };
        if !sampler.recompute_spins() {
            return Err(LatticeQmcError::parameter(
                "initial_state",
                "the initial SSE trace is inconsistent",
            ));
        }
        Ok(sampler)
    }

    /// Initialize with a fixed trace state on the measured sites.
    ///
    /// This is the diagonal-projector post-measurement ensemble
    /// `P_m e^{-beta H} P_m`: the frozen sites are the measured sites at the
    /// `tau = 0` trace slice, while all other sites keep their thermal
    /// fluctuations. The deterministic-loop update rejects any loop flip
    /// that would change a frozen trace spin (the freezing construction of
    /// Baweja, Luitz & Garratt 2025, Fig. 15).
    pub fn with_frozen(
        model: SseHeisenbergModel,
        frozen: Vec<(usize, i8)>,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        let sites = model.sites();
        let mut seen = vec![false; sites];
        for &(site, outcome) in &frozen {
            if site >= sites {
                return Err(LatticeQmcError::parameter(
                    "frozen",
                    "site is outside the lattice",
                ));
            }
            if seen[site] {
                return Err(LatticeQmcError::parameter(
                    "frozen",
                    "a site is frozen more than once",
                ));
            }
            if outcome != 1 && outcome != -1 {
                return Err(LatticeQmcError::parameter(
                    "frozen",
                    "outcome must be +1 or -1",
                ));
            }
            seen[site] = true;
        }
        let mut sampler = Self::new(model, rng)?;
        for &(site, outcome) in &frozen {
            sampler.initial[site] = outcome;
        }
        let initial = sampler.initial.clone();
        for spins in &mut sampler.spins {
            spins.copy_from_slice(&initial);
        }
        sampler.frozen = frozen;
        if !sampler.recompute_spins() {
            return Err(LatticeQmcError::parameter(
                "frozen",
                "the frozen trace state is inconsistent",
            ));
        }
        Ok(sampler)
    }

    /// Model parameters.
    pub const fn model(&self) -> &SseHeisenbergModel {
        &self.model
    }

    /// Frozen trace-state sites and outcomes.
    pub fn frozen(&self) -> &[(usize, i8)] {
        &self.frozen
    }

    /// Expansion order `n` (non-null operators).
    pub fn order(&self) -> usize {
        self.operators.order()
    }

    /// Switch the operator string to the compact `u32` encoding.
    ///
    /// The packed layout stores one `u32` per time slot (0 = null,
    /// `2*bond+1` = diagonal, `2*bond+2` = off-diagonal) instead of a 16-byte
    /// [`Operator`], i.e. a 4x smaller operator string at `M = 1024`
    /// (16 KiB -> 4 KiB). The change is a pure storage choice: reads decode
    /// back to [`Operator`], writes encode from it, and no random number is
    /// drawn by the encoding, so the diagonal update, the loop construction
    /// and the loop flip consume the RNG stream in exactly the same order.
    /// A sampler built with `new`/`with_frozen` and one built with
    /// `new(...).with_compact_storage()` therefore produce bit-identical
    /// configurations, energies and orders for the same seed.
    ///
    /// Calling it twice is a no-op.
    pub fn with_compact_storage(mut self) -> Self {
        if !self.operators.is_compact() {
            let mut packed = OnTheFlyOperators::new(self.model.bonds(), self.operators.len());
            for slot in 0..self.operators.len() {
                packed.set(slot, self.operators.get(slot));
            }
            self.operators = OperatorStorage::Compact(packed);
        }
        self
    }

    /// Whether the compact `u32` operator-string encoding is in use.
    pub const fn is_compact_storage(&self) -> bool {
        self.operators.is_compact()
    }

    /// Number of operator-string time slots `M`.
    pub fn operator_slots(&self) -> usize {
        self.operators.len()
    }

    /// Payload bytes of the operator string, excluding the `Vec` header.
    ///
    /// `16 * M` for the default `Vec<Operator>` layout and `4 * M` for the
    /// compact encoding, so it is a direct measurement of the storage
    /// reduction.
    pub fn operator_storage_bytes(&self) -> usize {
        self.operators.storage_bytes()
    }

    /// Acceptance rate of the diagonal update.
    pub fn acceptance(&self) -> f64 {
        if self.diagonal_proposed == 0 {
            0.0
        } else {
            self.diagonal_accepted as f64 / self.diagonal_proposed as f64
        }
    }

    /// Fraction of loop updates that left a consistent configuration
    /// (should be close to 1).
    pub fn loop_acceptance(&self) -> f64 {
        if self.loop_proposed == 0 {
            0.0
        } else {
            self.loop_accepted as f64 / self.loop_proposed as f64
        }
    }

    /// Fraction of constructed loops that were flipped (should be 1/2).
    pub fn loop_flip_rate(&self) -> f64 {
        if self.loops_visited == 0 {
            0.0
        } else {
            self.loops_flipped as f64 / self.loops_visited as f64
        }
    }

    /// One sweep: diagonal update followed by the deterministic loop update.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        self.diagonal_update(rng);
        self.loop_update(rng);
    }

    /// Physical Heisenberg energy `-<n>/beta + J N_b/4`.
    pub fn energy(&self) -> f64 {
        -(self.order() as f64) / self.model.beta() + self.model.energy_shift()
    }

    /// Spin at one time slice and site (`+1` or `-1`, i.e. `S^z = ±1/2`).
    pub fn spin_at(&self, slice: usize, site: usize) -> i8 {
        self.spins[slice][site]
    }

    /// Slice-averaged equal-time `S_a^z S_b^z` (units of `1/4`).
    pub fn z_correlation(&self, site_a: usize, site_b: usize) -> f64 {
        let mut sum = 0.0;
        for spins in &self.spins {
            sum += (spins[site_a] * spins[site_b]) as f64;
        }
        sum / (4.0 * self.spins.len() as f64)
    }

    /// Static structure factor `S(q) = (1/N) <|sum_j e^{iqj} S_j^z|^2>`.
    pub fn static_structure_factor_z(&self, wave_vector: f64) -> f64 {
        let sites = self.model.sites();
        let mut sum = 0.0;
        for spins in &self.spins {
            let mut real = 0.0;
            let mut imaginary = 0.0;
            for (site, &spin) in spins.iter().enumerate() {
                let phase = wave_vector * site as f64;
                real += 0.5 * f64::from(spin) * phase.cos();
                imaginary += 0.5 * f64::from(spin) * phase.sin();
            }
            sum += real * real + imaginary * imaginary;
        }
        sum / (self.spins.len() as f64 * sites as f64)
    }

    /// Slice-averaged nearest-neighbor `S_i^z S_j^z`.
    pub fn nearest_neighbor_z(&self) -> f64 {
        let mut sum = 0.0;
        for spins in &self.spins {
            for edge in self.model.graph().edges() {
                sum += (spins[edge.source] * spins[edge.target]) as f64;
            }
        }
        sum / (4.0 * (self.spins.len() * self.model.bonds()) as f64)
    }

    /// Slice-averaged absolute uniform magnetization `|sum_i S_i^z| / N`.
    pub fn abs_magnetization_z(&self) -> f64 {
        let sites = self.model.sites();
        let mut sum = 0.0;
        for spins in &self.spins {
            let total: i32 = spins.iter().map(|&spin| spin as i32).sum();
            sum += (total as f64 / (2.0 * sites as f64)).abs();
        }
        sum / self.spins.len() as f64
    }

    /// Slice-averaged square of the total magnetization `(sum_i S_i^z)^2`.
    ///
    /// The uniform susceptibility is `beta * <M_z^2> / N` (the thermal mean
    /// of `M_z` vanishes without a field).
    pub fn magnetization_squared_z(&self) -> f64 {
        let mut sum = 0.0;
        for spins in &self.spins {
            let total: i32 = spins.iter().map(|&spin| spin as i32).sum();
            sum += (total * total) as f64 / 4.0;
        }
        sum / self.spins.len() as f64
    }

    fn diagonal_update(&mut self, rng: &mut impl Rng) {
        let slices = self.model.slices();
        let bonds = self.model.bonds();
        let beta = self.model.beta();
        let weight_sum = self.model.diagonal_weight_sum();
        let mut order = self.order();
        for slot in 0..slices {
            match self.operators.get(slot) {
                Operator::Null => {
                    self.diagonal_proposed += 1;
                    let insertion = (beta * weight_sum / (slices - order) as f64).min(1.0);
                    if rng.random::<f64>() >= insertion {
                        continue;
                    }
                    let bond = rng.random_range(0..bonds);
                    let edge = self.model.graph().edge(bond);
                    if self.spins[slot][edge.source] != self.spins[slot][edge.target] {
                        self.operators.set(slot, Operator::Diagonal { bond });
                        order += 1;
                        self.diagonal_accepted += 1;
                    }
                }
                Operator::Diagonal { .. } => {
                    self.diagonal_proposed += 1;
                    let removal = ((slices - order + 1) as f64 / (beta * weight_sum)).min(1.0);
                    if rng.random::<f64>() < removal {
                        self.operators.set(slot, Operator::Null);
                        order -= 1;
                        self.diagonal_accepted += 1;
                    }
                }
                Operator::OffDiagonal { .. } => {}
            }
        }
    }

    /// Root label of every space-time node in the current deterministic-loop
    /// decomposition (identical labels mean "same loop").
    fn loop_root(&self) -> Vec<usize> {
        let slices = self.model.slices();
        let sites = self.model.sites();
        let nodes = slices * sites;
        let mut parent: Vec<usize> = (0..nodes).collect();
        for slot in 0..slices {
            let next = (slot + 1) % slices;
            match self.operators.get(slot) {
                Operator::Null => {
                    for site in 0..sites {
                        union(&mut parent, slot * sites + site, next * sites + site);
                    }
                }
                Operator::Diagonal { bond } | Operator::OffDiagonal { bond } => {
                    let edge = self.model.graph().edge(bond);
                    for site in 0..sites {
                        if site != edge.source && site != edge.target {
                            union(&mut parent, slot * sites + site, next * sites + site);
                        }
                    }
                    union(
                        &mut parent,
                        slot * sites + edge.source,
                        slot * sites + edge.target,
                    );
                    union(
                        &mut parent,
                        next * sites + edge.source,
                        next * sites + edge.target,
                    );
                }
            }
        }
        let mut root = vec![0; nodes];
        for (node, root_slot) in root.iter_mut().enumerate() {
            *root_slot = find(&mut parent, node);
        }
        root
    }

    /// Slice- and bond-averaged transverse correlation `(1/2) P(same loop)`
    /// in the rotated basis. For a nearest-neighbor bond on a bipartite
    /// lattice the physical `S_i^x S_j^x + S_i^y S_j^y` carries an extra
    /// minus sign.
    pub fn loop_off_diagonal_average(&self) -> f64 {
        let root = self.loop_root();
        let slices = self.model.slices();
        let sites = self.model.sites();
        let bonds = self.model.graph().edge_count();
        let mut sum = 0.0;
        for slice in 0..slices {
            for edge in self.model.graph().edges() {
                if root[slice * sites + edge.source] == root[slice * sites + edge.target] {
                    sum += 0.5;
                }
            }
        }
        sum / (slices * bonds) as f64
    }

    fn loop_update(&mut self, rng: &mut impl Rng) {
        let slices = self.model.slices();
        let sites = self.model.sites();
        let nodes = slices * sites;
        let root = self.loop_root();
        let mut flip = vec![false; nodes];
        let mut decided = vec![false; nodes];
        for &root_node in &root {
            if !decided[root_node] {
                decided[root_node] = true;
                flip[root_node] = rng.random::<bool>();
                self.loops_visited += 1;
                if flip[root_node] {
                    self.loops_flipped += 1;
                }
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
        if self
            .frozen
            .iter()
            .any(|&(site, outcome)| new_spins[0][site] != outcome)
        {
            self.loop_proposed += 1;
            return;
        }
        let mut new_operators = self.operators.clone();
        for slot in 0..slices {
            let Some(bond) = self.operators.get(slot).bond() else {
                continue;
            };
            let next = (slot + 1) % slices;
            let edge = self.model.graph().edge(bond);
            let input_flipped = flip[root[slot * sites + edge.source]];
            let output_flipped = flip[root[next * sites + edge.source]];
            if input_flipped ^ output_flipped {
                let toggled = match self.operators.get(slot) {
                    Operator::Diagonal { bond } => Operator::OffDiagonal { bond },
                    Operator::OffDiagonal { bond } => Operator::Diagonal { bond },
                    Operator::Null => unreachable!("bond() returned for null"),
                };
                new_operators.set(slot, toggled);
            }
        }
        self.operators = new_operators;
        self.spins = new_spins.clone();
        self.initial = new_spins[0].clone();
        self.loop_proposed += 1;
        let trace_ok = self.recompute_spins();
        let consistent = trace_ok && self.spins == new_spins && self.operators_valid();
        if consistent {
            self.loop_accepted += 1;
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
            if let Operator::OffDiagonal { bond } = self.operators.get(slot) {
                let edge = self.model.graph().edge(bond);
                state.swap(edge.source, edge.target);
            }
        }
        state == self.initial && state.len() == sites
    }

    fn operators_valid(&self) -> bool {
        for slot in 0..self.operators.len() {
            let Some(bond) = self.operators.get(slot).bond() else {
                continue;
            };
            let edge = self.model.graph().edge(bond);
            if self.spins[slot][edge.source] == self.spins[slot][edge.target] {
                return false;
            }
        }
        true
    }

    /// Diagnostic map of the current operator string (for tests).
    pub fn operator_kinds(&self) -> Vec<(u8, usize)> {
        (0..self.operators.len())
            .map(|slot| match self.operators.get(slot) {
                Operator::Null => (0, 0),
                Operator::Diagonal { bond } => (1, bond),
                Operator::OffDiagonal { bond } => (2, bond),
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
