//! Deterministic-loop SSE sampler for the antiferromagnetic Heisenberg model.
//!
//! The operator string alternates diagonal `H_1 = J(1/4 - S_i^z S_j^z)` and
//! off-diagonal `H_2 = -(J/2)(S_i^+ S_j^- + S_i^- S_j^+)` bond operators. In
//! the rotated basis both have the positive matrix element `J/2`, so the loop
//! flip is weight-neutral. A loop follows the propagation direction and turns
//! back onto the other site at every bond operator; flipping a loop flips its
//! spins and toggles each crossed operator between the two types. All loops
//! are flipped independently with probability 1/2 (Swendsen-Wang).
//!
//! The loop decomposition (the union-find over the `slices * sites`
//! space-time nodes) can be built either serially, the default and the
//! reference path, or in parallel with
//! [`SseHeisenbergSampler::with_parallel_loops`]. The two builders process the
//! same edge set and only the *representative* node of a component can differ,
//! so the induced partition is identical. Because the loop flip draws one
//! random bit per component in the order in which the components first appear
//! in the node scan, the random-number consumption is a function of that
//! partition alone: the parallel builder leaves the sampled chain bit for bit
//! equal to the serial one.

use carlo_rs::compute::dense::DenseShape;
use carlo_rs::compute::resident::ResidentBackend;
use carlo_rs::{ComputeContext, ComputeError};
use rand::{Rng, RngExt};
use rayon::prelude::*;

use crate::lattice::error::LatticeQmcError;
use crate::lattice::sse::resident::{tile_rows, SpinDots};

use super::directed_loop::ScatteringMatrix;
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
    /// Build the loop decomposition with the parallel union-find.
    parallel_loops: bool,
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
            parallel_loops: false,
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

    /// Select the parallel deterministic-loop builder (default: serial).
    ///
    /// Both builders return the same loop partition, so the sampled chain is
    /// unchanged; only the wall-clock cost of the loop construction differs.
    /// See [`Self::loop_labels`] for the diagnostic that exposes the labels.
    pub fn with_parallel_loops(mut self, parallel: bool) -> Self {
        self.parallel_loops = parallel;
        self
    }

    /// Whether the parallel loop builder is selected.
    pub const fn parallel_loops(&self) -> bool {
        self.parallel_loops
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
        self.sweep_impl(rng, true);
    }

    /// Sweep each sampler once with its own RNG, paired by index. Unequal
    /// lengths are rejected before any chain or RNG advances.
    pub fn sweep_independent<R: Rng + Send>(
        ctx: &ComputeContext,
        samplers: &mut [Self],
        rngs: &mut [R],
    ) -> Result<(), ComputeError> {
        // Nested parallel loops inherit the private pool. A serial context
        // has no pool, so never let those loops fall back to global Rayon.
        let allow_parallel = ctx.threads() > 1;
        ctx.for_each_pair_mut(samplers, rngs, |_, sampler, rng| {
            sampler.sweep_impl(rng, allow_parallel);
        })
    }

    fn sweep_impl(&mut self, rng: &mut impl Rng, allow_parallel: bool) {
        self.diagonal_update(rng);
        let root = if allow_parallel {
            self.loop_root()
        } else {
            self.loop_root_serial()
        };
        self.loop_update(rng, &root);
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

    /// Equal-time correlations in request order, including duplicate and
    /// same-site pairs. Check the entire list before dispatching any work.
    pub fn z_correlations_with_context(
        &self,
        ctx: &ComputeContext,
        pairs: &[(usize, usize)],
    ) -> Result<Vec<f64>, ComputeError> {
        self.validate_pairs(pairs)?;
        Ok(ctx.map_indexed(pairs.len(), |i| {
            let (a, b) = pairs[i];
            self.z_correlation(a, b)
        }))
    }

    fn validate_pairs(&self, pairs: &[(usize, usize)]) -> Result<(), ComputeError> {
        let sites = self.model.sites();
        if pairs.iter().any(|&(a, b)| a >= sites || b >= sites) {
            return Err(ComputeError::InvalidInput(
                "correlation site outside lattice",
            ));
        }
        Ok(())
    }

    /// Equal-time `S_a^z S_b^z` in request order, without a full site-by-site Gram matrix.
    pub fn z_correlations_with_backend(
        &self,
        ctx: &ComputeContext,
        backend: ResidentBackend,
        pairs: &[(usize, usize)],
    ) -> Result<Vec<f64>, ComputeError> {
        self.validate_pairs(pairs)?;
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let slices = self.spins.len();
        let _output = ctx.reserve::<f64>(pairs.len())?;
        let mut dots = SpinDots::new(ctx, backend, pairs.len(), slices)?;
        let rows = dots.rows();
        let mut values = vec![0.0; pairs.len()];
        for (block, sums) in pairs.chunks(rows).zip(values.chunks_mut(rows)) {
            dots.accumulate(sums, slices, |row, slice| {
                let (a, b) = block[row];
                let spins = &self.spins[slice];
                (spins[a], spins[b])
            })?;
            for sum in sums {
                *sum /= 4.0 * slices as f64;
            }
        }
        Ok(values)
    }

    /// Static structure factor `S(q) = (1/N) <|sum_j e^{iqj} S_j^z|^2>`.
    pub fn static_structure_factor_z(&self, wave_vector: f64) -> f64 {
        self.average_structure_factor(
            self.spins
                .iter()
                .map(|spins| Self::slice_structure_factor(spins, wave_vector)),
        )
    }

    /// Evaluate the Fourier amplitudes on independent slices, retaining
    /// both site order within a slice and slice order in the final sum.
    pub fn static_structure_factor_z_with_context(
        &self,
        ctx: &ComputeContext,
        wave_vector: f64,
    ) -> f64 {
        if ctx.threads() == 1 {
            return self.static_structure_factor_z(wave_vector);
        }
        let values = ctx.map_indexed(self.spins.len(), |slice| {
            Self::slice_structure_factor(&self.spins[slice], wave_vector)
        });
        self.average_structure_factor(values)
    }

    /// Static `S(q)` from resident Fourier projections and their squared norms.
    pub fn static_structure_factor_z_with_backend(
        &self,
        ctx: &ComputeContext,
        backend: ResidentBackend,
        wave_vector: f64,
    ) -> Result<f64, ComputeError> {
        let sites = self.model.sites();
        if !wave_vector.is_finite() || !(wave_vector * (sites - 1) as f64).is_finite() {
            return Err(ComputeError::NonFinite("structure factor phase"));
        }
        let rows = tile_rows(self.spins.len(), sites);
        let (basis_len, panel_len, capacity) = Self::structure_factor_layout(sites, rows)?;
        let mut session = ctx.resident(backend, capacity)?;
        let packed_len = basis_len.max(panel_len);
        let _scratch = ctx.reserve::<f64>(packed_len + 1)?;
        let mut packed = Vec::with_capacity(packed_len);
        // Row-major [site, cos/sin]. Keep the spin-1/2 scale in the basis.
        for site in 0..sites {
            let phase = wave_vector * site as f64;
            packed.extend([0.5 * phase.cos(), 0.5 * phase.sin()]);
        }
        let basis = session.allocate(basis_len)?;
        session.upload(basis, &packed)?;
        let norm = session.allocate(1)?;
        let mut sum = 0.0;
        for block in self.spins.chunks(rows) {
            packed.clear();
            packed.extend(block.iter().flatten().copied().map(f64::from));
            let spins = session.allocate(packed.len())?;
            let amplitudes = session.allocate(2 * block.len())?;
            session.upload(spins, &packed)?;
            let shape = DenseShape {
                rows: block.len(),
                inner: sites,
                cols: 2,
            };
            session.gemm(amplitudes, spins, basis, shape, false, false)?;
            // Sum |A_slice|², not |sum A_slice|². Read one scalar per block.
            session.dot(norm, amplitudes, amplitudes)?;
            sum += session.download(norm)?[0];
            session.release(amplitudes)?;
            session.release(spins)?;
        }
        Ok(sum / (self.spins.len() as f64 * sites as f64))
    }

    fn structure_factor_layout(
        sites: usize,
        rows: usize,
    ) -> Result<(usize, usize, usize), ComputeError> {
        let basis_len = sites.checked_mul(2).ok_or(ComputeError::ShapeOverflow)?;
        let panel_len = rows.checked_mul(sites).ok_or(ComputeError::ShapeOverflow)?;
        let capacity = basis_len
            .checked_add(panel_len)
            .and_then(|n| n.checked_add(2 * rows + 1))
            .ok_or(ComputeError::ShapeOverflow)?;
        Ok((basis_len, panel_len, capacity))
    }

    fn slice_structure_factor(spins: &[i8], wave_vector: f64) -> f64 {
        let mut real = 0.0;
        let mut imaginary = 0.0;
        for (site, &spin) in spins.iter().enumerate() {
            let phase = wave_vector * site as f64;
            real += 0.5 * f64::from(spin) * phase.cos();
            imaginary += 0.5 * f64::from(spin) * phase.sin();
        }
        real * real + imaginary * imaginary
    }

    fn average_structure_factor(&self, values: impl IntoIterator<Item = f64>) -> f64 {
        let mut sum = 0.0;
        for value in values {
            sum += value;
        }
        sum / (self.spins.len() as f64 * self.model.sites() as f64)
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
    ///
    /// A label is always an index in `0..slices * sites` that names the loop:
    /// two nodes share a loop exactly when their labels are equal. The label
    /// *values* themselves are not part of the contract -- both builders
    /// report a union-find root, and which node represents a component depends
    /// on the union order -- only the induced partition is. Use
    /// [`Self::loop_labels`] when a canonical labelling is wanted.
    fn loop_root(&self) -> Vec<usize> {
        if self.parallel_loops {
            self.loop_root_parallel()
        } else {
            self.loop_root_serial()
        }
    }

    /// Reference loop decomposition: one serial union-find over every
    /// space-time edge, slot by slot. This is the default path.
    ///
    /// The edge set below is the closed-loop limit of the generalized directed
    /// loop of Alet, Wessel & Troyer 2005. At this model's parameter point
    /// (`Delta = +-J`, `h = 0`, `epsilon = 0`) the scattering table of
    /// [`ScatteringMatrix`] is bounce-free and turn-only, so its two turn
    /// pairs are exactly the **bond-in** and **bond-out** segments unioned
    /// here (AWT Sec. VII A and Fig. 15).
    fn loop_root_serial(&self) -> Vec<usize> {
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

    /// Deterministic parallel loop decomposition.
    ///
    /// The decomposition is induced by three families of space-time edges,
    /// written with `node(slot, site) = slot * sites + site`:
    ///
    /// * **propagation** `node(s, j) -- node(s+1, j)` for every site `j` that
    ///   is not carried by a bond operator in slot `s` (all sites in a null
    ///   slot), with `s+1` taken modulo `slices`;
    /// * **bond-in** `node(s, source) -- node(s, target)` for a bond operator
    ///   in slot `s`;
    /// * **bond-out** `node(s+1, source) -- node(s+1, target)` for the same
    ///   operator (both endpoints in slot `s+1`).
    ///
    /// Connectivity is the transitive closure of that edge set, and a
    /// union-find is order independent, so the loop partition is identical to
    /// the serial one no matter how the edges are distributed over workers.
    ///
    /// The slots are cut into chunks of [`Self::chunk_slots`] slots, a value
    /// fixed before any work starts and independent of the operator string.
    /// Each chunk owns a contiguous node range, so its union-find runs in
    /// place on the global `parent` array through `par_chunks_mut`: no
    /// per-chunk renumbering, no merge of chunk-local component tables. Only
    /// the propagation edges that leave a chunk are recorded, and at most
    /// `sites` of them cross each boundary, so one short serial union-find
    /// closes the chunks together afterwards.
    fn loop_root_parallel(&self) -> Vec<usize> {
        let slices = self.model.slices();
        let sites = self.model.sites();
        let nodes = slices * sites;
        let chunk_slots = self.chunk_slots();
        let chunk_len = chunk_slots * sites;
        let mut parent: Vec<u32> = (0..nodes as u32).collect();

        // Parallel phase: disjoint node ranges, in place in `parent`. A chunk
        // reports `(local root, global node)` for each edge that leaves it.
        let deferred: Vec<Vec<(u32, usize)>> = parent
            .par_chunks_mut(chunk_len)
            .enumerate()
            .map(|(chunk, block)| {
                // The chunk's union-find indexes `block` from zero, so start
                // from the local identity permutation and rebase the finished
                // roots onto global node numbers afterwards; the serial phase
                // and the final labelling both work in global indices.
                let base = chunk * chunk_len;
                for (local, entry) in block.iter_mut().enumerate() {
                    *entry = local as u32;
                }
                let start = chunk * chunk_slots;
                let end = (start + chunk_slots).min(slices);
                let mut deferred = build_loop_chunk(self, block, start, end);
                for entry in block.iter_mut() {
                    *entry += base as u32;
                }
                for edge in deferred.iter_mut() {
                    edge.0 += base as u32;
                }
                deferred
            })
            .collect();

        // Serial phase: at most `sites` cross-chunk edges per boundary.
        for edges in &deferred {
            for &(root, target) in edges {
                union_u32(&mut parent, root as usize, target);
            }
        }

        // Labels: one path-halving pass, exactly like the serial builder.
        // `loop_update` only compares labels, so no canonicalization is
        // needed here; `loop_labels` canonicalizes when an exact vector
        // comparison is wanted.
        let mut labels: Vec<usize> = (0..nodes).collect();
        for (node, label) in labels.iter_mut().enumerate() {
            *label = find_u32(&mut parent, node) as usize;
        }
        labels
    }

    /// Slots per chunk in the parallel builder.
    ///
    /// Aiming at about `2 * n_threads` chunks keeps every worker busy without
    /// fragmenting the work; the floor of 4 slots keeps the per-chunk
    /// bookkeeping amortized over at least a few hundred nodes. The value
    /// depends on the machine and `slices` only, never on the sampled
    /// configuration, so the partition cannot depend on it.
    fn chunk_slots(&self) -> usize {
        let slices = self.model.slices();
        let target = (slices / (2 * rayon::current_num_threads().max(1))).max(4);
        target.min(slices)
    }

    /// Canonical loop labels of every space-time node.
    ///
    /// The label of a node is the smallest node index of its deterministic
    /// loop, so two configurations have the same loop decomposition exactly
    /// when their label vectors are equal. This is the comparison the
    /// serial and parallel builders are held to.
    pub fn loop_labels(&self) -> Vec<usize> {
        canonical_labels(&self.loop_root())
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

    fn loop_update(&mut self, rng: &mut impl Rng, root: &[usize]) {
        let slices = self.model.slices();
        let sites = self.model.sites();
        let nodes = slices * sites;
        let mut flip = vec![false; nodes];
        let mut decided = vec![false; nodes];
        for &root_node in root {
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

    /// Directed-loop scattering matrix of the vertex in `slot` (AWT Eqs. 7-9
    /// and Sec. IV), or `None` for a unit slot.
    ///
    /// The four legs are read off the current configuration in AWT's order:
    /// legs 1, 2 carry `(source, target)` of the bond at this propagation
    /// level, legs 3, 4 the same two sites one level later. This is a
    /// diagnostic for tests and analysis; the loop update itself works on the
    /// space-time connectivity, whose bond-in and bond-out segments are the
    /// turn pairs of this table.
    pub fn directed_loop_table(&self, slot: usize) -> Option<ScatteringMatrix> {
        let bond = self.operators.get(slot).bond()?;
        let next = (slot + 1) % self.model.slices();
        let edge = self.model.graph().edge(bond);
        Some(ScatteringMatrix::build(
            self.model.coupling(),
            [
                self.spins[slot][edge.source],
                self.spins[slot][edge.target],
                self.spins[next][edge.source],
                self.spins[next][edge.target],
            ],
        ))
    }
}

/// Map every loop to the smallest node index it contains.
fn canonical_labels(root: &[usize]) -> Vec<usize> {
    let mut smallest: Vec<usize> = vec![usize::MAX; root.len()];
    for (node, &label) in root.iter().enumerate() {
        smallest[label] = smallest[label].min(node);
    }
    root.iter().map(|&label| smallest[label]).collect()
}

/// Apply every space-time edge owned by the slots `start..end`.
///
/// `block` holds the nodes `start * sites .. end * sites`, so the global node
/// number of a block index is that index plus `start * sites`. The returned
/// pairs are `(root, global target)` for the propagation edges that leave the
/// chunk; the roots are still block-local, and the caller rebases them.
fn build_loop_chunk(
    sampler: &SseHeisenbergSampler,
    block: &mut [u32],
    start: usize,
    end: usize,
) -> Vec<(u32, usize)> {
    let slices = sampler.model.slices();
    let sites = sampler.model.sites();
    let base = start * sites;
    let mut deferred: Vec<(u32, usize)> = Vec::new();
    for slot in start..end {
        let offset = slot * sites - base;
        let next = slot + 1;
        let leaves_chunk = next >= end;
        let global_next = if next == slices { 0 } else { next } * sites;

        // Bond-out of the predecessor: both endpoints sit in this slice, so
        // the edge belongs to whichever chunk owns this slot.
        let predecessor = (slot + slices - 1) % slices;
        if let Some(bond) = sampler.operators.get(predecessor).bond() {
            let edge = sampler.model.graph().edge(bond);
            union_u32(block, offset + edge.source, offset + edge.target);
        }

        match sampler.operators.get(slot) {
            Operator::Null => {
                for site in 0..sites {
                    let here = offset + site;
                    if leaves_chunk {
                        deferred.push((find_u32(block, here), global_next + site));
                    } else {
                        union_u32(block, here, offset + sites + site);
                    }
                }
            }
            Operator::Diagonal { bond } | Operator::OffDiagonal { bond } => {
                let edge = sampler.model.graph().edge(bond);
                for site in 0..sites {
                    if site == edge.source || site == edge.target {
                        continue;
                    }
                    let here = offset + site;
                    if leaves_chunk {
                        deferred.push((find_u32(block, here), global_next + site));
                    } else {
                        union_u32(block, here, offset + sites + site);
                    }
                }
                union_u32(block, offset + edge.source, offset + edge.target);
            }
        }
    }
    deferred
}

fn find_u32(parent: &mut [u32], mut node: usize) -> u32 {
    while parent[node] != node as u32 {
        parent[node] = parent[parent[node] as usize];
        node = parent[node] as usize;
    }
    node as u32
}

fn union_u32(parent: &mut [u32], first: usize, second: usize) {
    let first_root = find_u32(parent, first);
    let second_root = find_u32(parent, second);
    if first_root != second_root {
        parent[second_root as usize] = first_root;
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
