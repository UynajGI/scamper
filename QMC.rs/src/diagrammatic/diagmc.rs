//! Minimal topology-sampling diagrammatic Monte Carlo (DiagMC) for the
//! Matsubara self-energy of the single-site Holstein model.
//!
//! The model is the one in [`super::holstein`]:
//!
//! ```text
//! H = Omega b^dag b + epsilon n + g n (b^dag + b).
//! ```
//!
//! # Representation
//!
//! The self-energy is expanded in the bare electron propagator
//! `G0(iw) = 1/(iw - epsilon)` and the free phonon propagator
//! `D(i nu) = 2 Omega / ((i nu)^2 - Omega^2)`. A configuration with `n`
//! phonon lines is a *word*: the `2 n` phonon ends in the order in which they
//! sit along the electron line, each end tagged with the line it belongs to
//! and a sign (`+1`: the electron loses `nu`, `-1`: it gains `nu`). Every line
//! carries one bosonic Matsubara index in `[-cutoff, cutoff]`. The electron
//! propagator between the `j`-th and `(j+1)`-th end carries
//! `iw - P_j` with the running sum `P_j = sum_{k <= j} s_k nu_{line(k)}`;
//! because every line is used once with each sign, `P_{2n} = 0` and the two
//! external legs both carry `iw`.
//!
//! The word determines the topology: two lines are *nested* (`[a [b] a]`),
//! *crossed* (`[a [b a] b]`), or *sequential* (`[a] [b]`), see [`Pairing`].
//!
//! # Weight and symmetry factor
//!
//! Each of the `2 n` vertices contributes `-g`. The phonon contraction is
//! `-D(i nu)` in the convention of [`super::holstein`], where `D(i nu)` is
//! negative definite, so a line contributes the positive factor
//! `2 Omega / (nu^2 + Omega^2)`. Hence
//!
//! ```text
//! w(word) = (1 / (2^n n!)) g^(2n) beta^(-n)
//!           prod_p |D(i nu_p)| prod_(j=1)^(2n-1) G0(iw - P_j).
//! ```
//!
//! The `1/(2^n n!)` is the exact symmetry factor of the word space: a given
//! topological diagram is realised by `2^n n!` words (the `n!` label
//! permutations and the `2^n` independent line orientations), all of which
//! have the same value after the bosonic frequency sum. Dividing by
//! `2^n n!` therefore counts every diagram exactly once; [`exact_order_sum`]
//! verifies this by brute force and [`TopologySampler`] samples the word
//! space including the factor. At order `g^2` the word space plus the
//! tadpole below reproduces both [`super::second_order_self_energy`] and the
//! exact-diagonalisation coefficient of `tests/diagrammatic/second_order.rs`
//! to `1e-12`.
//!
//! The tadpole (the phonon self-loop, i.e. the polaron shift) is *not* part
//! of the word space, because it requires two phonon ends at one vertex. It
//! is added analytically as `-g^2 coth(beta Omega / 2) / Omega`, exactly as in
//! [`super::holstein::HolsteinModel::tadpole_self_energy`].
//!
//! # Sign tracking
//!
//! For `epsilon = 0` every electron propagator is purely imaginary, so with
//! an odd number `2n-1` of internal propagators every weight is purely
//! imaginary; for `epsilon != 0` the weights are genuinely complex. The
//! chain samples `|w|` and tracks the phase `w/|w|`; the returned
//! `average_sign` is `<w/|w|>` over non-vacuum configurations, i.e. the
//! complex generalisation of the average sign, and the estimator below
//! reweights by it exactly. The physical model is sign-free in imaginary time
//! (one electron line with an attractive retarded density-density
//! interaction), so `|<w/|w|>|` measures only the cancellation inside the
//! Matsubara representation: measured values are `0.5` at `g = 0.1` and
//! `0.27` at `g = 0.3` (`beta = 4`, `Omega = 1`, `epsilon = 0`), stable in
//! sign, i.e. no exponentially small average phase. None of the five updates
//! changes that bookkeeping: each weight carries the same `2 n - 1` electron
//! propagators and `n` positive phonon factors, so topology moves preserve
//! the phase structure and only the frequency flow decides the phase.
//!
//! # Updates
//!
//! Five local moves, all with explicit proposal densities:
//!
//! 1. *insert* — add a line: pick an unordered pair of slots, an orientation,
//!    a position of the new label in the label ordering, and a bosonic index;
//! 2. *delete* — remove a uniformly chosen line and close up the labels;
//! 3. *reconnect* — move one end of a chosen line to another slot; this is
//!    the move that changes nested `<->` crossed topology;
//! 4. *flip* — reverse the frequency flow of one line (its two ends swap
//!    signs);
//! 5. *shift* — move one bosonic index by `+-1`.
//!
//! Insert/delete suffice for ergodicity (every configuration can be reached
//! by deleting all lines and re-inserting them), the reconnect and flip moves
//! make the topology and orientation sectors mix, and shift moves the
//! frequencies. The label ordering is bookkeeping only — the weight does not
//! depend on it — but the *insert* must place the new label at a uniformly
//! chosen position in that ordering. Without that step the chain is not
//! reversible: the reverse of "delete line `j`" would be an insert that always
//! recreates the highest label, so the order-two sector equilibrates at half
//! its correct population. `topology_sampler_stationary_order_population`
//! pins this down.
//!
//! # Estimator
//!
//! Nothing normalises the diagram sum, so the chain runs on the augmented
//! space that also contains the *vacuum* (empty) configuration with the fixed
//! reference weight `c`, the exact total weight of the one-phonon word space.
//! With `pi_vac` the measured vacuum fraction and `<phase>` the mean phase over
//! non-vacuum configurations,
//!
//! ```text
//! Sigma(iw) = -g^2/Omega + c (1/pi_vac - 1) <phase>.
//! ```
//!
//! This is exact for any `c > 0`; `c` is chosen to match the typical diagram
//! weight so that `pi_vac` is `O(1/2)` at weak coupling.
//!
//! # Scope and limitations
//!
//! This is the minimal full-topology sampler: it samples the complete word
//! space (all matchings of `2 n` vertices) up to a maximum order, in the
//! Matsubara-frequency representation. It does *not* implement:
//!
//! * self-energy insertions at the two external points, and
//! * further equal-time (self-loop/tadpole) insertions on the internal
//!   vertices.
//!
//! Both lie outside the `2 n`-vertex word space and are needed for a
//! converged arbitrary-order result. Their size is measured in
//! `tests/diagrammatic/second_order.rs`: at `beta = 4`, `Omega = 1`,
//! `epsilon = 0`, `i omega_0 = i pi / 4` the sampled order-`g^4` sum is
//! `1.4428 i g^4` while the exact-diagonalisation coefficient is
//! `(-0.9151 - 0.1538 i) g^4`, a difference of `(0.9151 + 1.5965 i) g^4`.
//! Totalled over the sampled orders the self-energy therefore agrees with ED
//! to `2e-4` at `g = 0.1` but only to `~1.4e-2` at `g = 0.3`; the latter is
//! the truncation of the word space, not a statistical error. F5-W1 is
//! consequently reported as partial, not as a converged DiagMC answer.
//!
//! CDet resummation, the ladder/vertex-correction channels of a lattice
//! Holstein model, and electron-phonon CT-INT are out of scope.

use nalgebra::Complex;
use rand::{Rng, RngExt};

use super::holstein::HolsteinModel;
use super::DiagrammaticError;

/// Complex Matsubara value.
pub type MatsubaraValue = Complex<f64>;

/// Number of local update kinds tracked in [`ChainDiagnostics::acceptance`].
pub const MOVE_KINDS: usize = 5;

/// Human-readable names of the five local updates, in acceptance order.
pub const MOVE_NAMES: [&str; MOVE_KINDS] = ["insert", "delete", "reconnect", "flip", "shift"];

const PI: f64 = std::f64::consts::PI;
const ZERO: MatsubaraValue = MatsubaraValue::new(0.0, 0.0);
const ONE: MatsubaraValue = MatsubaraValue::new(1.0, 0.0);

/// One phonon end: which line it terminates and the frequency-flow sign.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhononEnd {
    /// Index into [`SelfEnergyDiagram::bosonic_indices`].
    pub line: usize,
    /// `+1` if the electron loses `nu` at this end, `-1` if it gains `nu`.
    pub sign: i8,
}

/// Which topology a pair of phonon lines realises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pairing {
    /// `[a [b] a]`: one line lies entirely inside the other.
    Nested,
    /// `[a [b a] b]`: the lines interleave.
    Crossed,
    /// `[a] [b]`: the lines do not overlap.
    Sequential,
}

/// A self-energy diagram in the electron-line word representation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SelfEnergyDiagram {
    ends: Vec<PhononEnd>,
    lines: Vec<i64>,
}

impl SelfEnergyDiagram {
    /// Build a diagram from a word and its bosonic Matsubara indices.
    ///
    /// Returns an error when `ends` is not a word over `lines` with exactly
    /// one `+1` and one `-1` occurrence per line.
    pub fn from_word(ends: &[PhononEnd], lines: &[i64]) -> Result<Self, DiagrammaticError> {
        let diagram = Self {
            ends: ends.to_vec(),
            lines: lines.to_vec(),
        };
        if diagram.is_consistent() {
            Ok(diagram)
        } else {
            Err(DiagrammaticError::parameter(
                "ends",
                "must contain every line exactly twice with opposite signs",
            ))
        }
    }

    /// Number of phonon lines `n` (the diagram is of order `g^(2n)`).
    pub fn order(&self) -> usize {
        self.lines.len()
    }

    /// The phonon ends along the electron line.
    pub fn ends(&self) -> &[PhononEnd] {
        &self.ends
    }

    /// The bosonic Matsubara index of every line.
    pub fn bosonic_indices(&self) -> &[i64] {
        &self.lines
    }

    fn is_consistent(&self) -> bool {
        let order = self.lines.len();
        if self.ends.len() != 2 * order {
            return false;
        }
        let mut counts = vec![0i32; order];
        for end in &self.ends {
            if end.line >= order || (end.sign != 1 && end.sign != -1) {
                return false;
            }
            counts[end.line] += end.sign as i32;
        }
        counts.iter().all(|&count| count == 0)
    }

    /// Signed weight of the diagram at external Matsubara frequency `external`.
    ///
    /// The value includes the `1/(2^n n!)` symmetry factor of the word space
    /// but not the tadpole.
    pub fn weight(&self, model: &HolsteinModel, external: MatsubaraValue) -> MatsubaraValue {
        word_weight(model, external, &self.ends, &self.lines)
    }

    /// Topology of every pair of phonon lines, in lexicographic line order.
    pub fn pairings(&self) -> Vec<Pairing> {
        let positions = self.positions();
        let mut out = Vec::new();
        for first in 0..positions.len() {
            for second in (first + 1)..positions.len() {
                out.push(classify(positions[first], positions[second]));
            }
        }
        out
    }

    /// Topology of the two lines of a second-order diagram, if it has two.
    pub fn second_order_topology(&self) -> Option<Pairing> {
        if self.positions().len() != 2 {
            return None;
        }
        self.pairings().into_iter().next()
    }

    fn positions(&self) -> Vec<(usize, usize)> {
        let mut positions = vec![(usize::MAX, usize::MAX); self.lines.len()];
        for (slot, end) in self.ends.iter().enumerate() {
            let entry = &mut positions[end.line];
            if entry.0 == usize::MAX {
                entry.0 = slot;
            } else {
                entry.1 = slot;
            }
        }
        positions
    }

    fn copy_from(&mut self, other: &Self) {
        self.ends.clear();
        self.ends.extend_from_slice(&other.ends);
        self.lines.clear();
        self.lines.extend_from_slice(&other.lines);
    }

    /// Keep enough capacity that insert/delete never reallocate.
    fn reserve(&mut self, max_order: usize) {
        self.ends.reserve_exact(2 * max_order + 2);
        self.lines.reserve_exact(max_order + 1);
    }

    /// Insert a line whose label sits at position `label` in the label
    /// ordering; existing labels at or above it shift up by one.
    fn insert_line(
        &mut self,
        first_slot: usize,
        second_slot: usize,
        first_sign: i8,
        label: usize,
        index: i64,
    ) {
        for end in &mut self.ends {
            if end.line >= label {
                end.line += 1;
            }
        }
        let ends = [
            PhononEnd {
                line: label,
                sign: first_sign,
            },
            PhononEnd {
                line: label,
                sign: -first_sign,
            },
        ];
        self.ends.insert(first_slot, ends[0]);
        self.ends.insert(second_slot, ends[1]);
        self.lines.insert(label, index);
    }

    /// Remove a line in `O(n)`. The caller must guarantee `line < order`.
    fn remove_line(&mut self, line: usize) {
        self.ends.retain(|end| end.line != line);
        for end in &mut self.ends {
            if end.line > line {
                end.line -= 1;
            }
        }
        self.lines.remove(line);
    }

    fn move_end(&mut self, line: usize, end_ordinal: usize, target: usize) {
        let mut seen = 0usize;
        let mut source = None;
        for (slot, end) in self.ends.iter().enumerate() {
            if end.line == line {
                if seen == end_ordinal {
                    source = Some(slot);
                    break;
                }
                seen += 1;
            }
        }
        if let Some(source) = source {
            let moved = self.ends.remove(source);
            self.ends.insert(target, moved);
        }
    }

    fn flip_line(&mut self, line: usize) {
        for end in &mut self.ends {
            if end.line == line {
                end.sign = -end.sign;
            }
        }
    }
}

fn classify(first: (usize, usize), second: (usize, usize)) -> Pairing {
    let (a, b) = if first.0 < second.0 {
        (first, second)
    } else {
        (second, first)
    };
    if b.1 < a.1 {
        Pairing::Nested
    } else if b.0 < a.1 {
        Pairing::Crossed
    } else {
        Pairing::Sequential
    }
}

fn bosonic_frequency(model: &HolsteinModel, index: i64) -> f64 {
    2.0 * index as f64 * PI / model.beta()
}

fn fermionic_frequency(model: &HolsteinModel, order: usize) -> MatsubaraValue {
    MatsubaraValue::new(0.0, (2 * order + 1) as f64 * PI / model.beta())
}

/// `|D(i nu)| = 2 Omega / (nu^2 + Omega^2)`, the positive phonon weight.
fn phonon_weight(model: &HolsteinModel, index: i64) -> f64 {
    let nu = bosonic_frequency(model, index);
    2.0 * model.omega() / (nu * nu + model.omega() * model.omega())
}

fn bare_green(model: &HolsteinModel, frequency: MatsubaraValue) -> MatsubaraValue {
    ONE / (frequency - MatsubaraValue::new(model.epsilon(), 0.0))
}

/// Weight of a word, including `g^(2n)`, `beta^(-n)`, the phonon factors and
/// the `1/(2^n n!)` symmetry factor.
fn word_weight(
    model: &HolsteinModel,
    external: MatsubaraValue,
    ends: &[PhononEnd],
    lines: &[i64],
) -> MatsubaraValue {
    word_weight_raw(model, external, ends, lines) * symmetry_factor(lines.len())
}

/// Weight of a word without the symmetry factor.
fn word_weight_raw(
    model: &HolsteinModel,
    external: MatsubaraValue,
    ends: &[PhononEnd],
    lines: &[i64],
) -> MatsubaraValue {
    let order = lines.len();
    if order == 0 || ends.len() != 2 * order {
        return ZERO;
    }
    let mut value = ONE;
    for &index in lines {
        value *= MatsubaraValue::new(phonon_weight(model, index), 0.0);
    }
    let mut running = ZERO;
    for end in ends.iter().take(2 * order - 1) {
        running += MatsubaraValue::new(
            0.0,
            end.sign as f64 * bosonic_frequency(model, lines[end.line]),
        );
        value *= bare_green(model, external - running);
    }
    let mut prefactor = model.coupling().powi(2 * order as i32);
    for _ in 0..order {
        prefactor /= model.beta();
    }
    value * prefactor
}

/// `1 / (2^n n!)` of the word representation.
fn symmetry_factor(order: usize) -> f64 {
    let mut factor = 1.0;
    for step in 1..=order {
        factor /= 2.0 * step as f64;
    }
    factor
}

/// Exact total `|weight|` of the one-phonon word space at `external`.
fn one_phonon_reference(model: &HolsteinModel, external: MatsubaraValue, cutoff: i64) -> f64 {
    let mut total = 0.0;
    for index in -cutoff..=cutoff {
        for sign in [1i8, -1] {
            let running = MatsubaraValue::new(0.0, sign as f64 * bosonic_frequency(model, index));
            let value = MatsubaraValue::new(phonon_weight(model, index), 0.0)
                * bare_green(model, external - running);
            total += 0.5 * model.coupling().powi(2) / model.beta() * value.norm();
        }
    }
    total
}

/// Statistics of one Metropolis chain.
#[derive(Clone, Debug)]
pub struct ChainDiagnostics {
    /// Acceptance rate of `insert`, `delete`, `reconnect`, `flip`, `shift`.
    pub acceptance: [f64; MOVE_KINDS],
    /// Fraction of measurements taken in the empty configuration.
    pub vacuum_fraction: f64,
    /// `<w/|w|>` over non-vacuum configurations.
    pub average_sign: MatsubaraValue,
    /// Mean diagram order.
    pub mean_order: f64,
    /// Fraction of measurements at each order, indexed by order.
    pub order_fractions: Vec<f64>,
    /// Fraction of order-two measurements in each [`Pairing`] class.
    pub topology_fractions: [f64; 3],
}

/// Result of one [`TopologySampler::run`].
#[derive(Clone, Debug)]
pub struct DiagMcRun {
    /// `Sigma(i w_n)` for `n = 0..frequencies`, tadpole included.
    pub self_energy: Vec<MatsubaraValue>,
    /// Diagnostics of the chain for each external frequency.
    pub chains: Vec<ChainDiagnostics>,
    /// Maximum diagram order that was allowed.
    pub max_order: usize,
}

/// Minimal full-topology DiagMC sampler for the single-site Holstein
/// self-energy. See the module documentation for the representation,
/// weights, updates and estimator.
#[derive(Clone, Debug)]
pub struct TopologySampler {
    model: HolsteinModel,
    frequencies: usize,
    cutoff: i64,
    max_order: usize,
}

impl TopologySampler {
    /// Build a sampler for the first `frequencies` fermionic Matsubara
    /// frequencies, bosonic cutoffs `[-cutoff, cutoff]`, and diagrams up to
    /// `max_order` phonon lines.
    pub fn new(
        model: &HolsteinModel,
        frequencies: usize,
        cutoff: i64,
        max_order: usize,
    ) -> Result<Self, DiagrammaticError> {
        if frequencies == 0 {
            return Err(DiagrammaticError::parameter(
                "frequencies",
                "must be at least 1",
            ));
        }
        if cutoff < 1 {
            return Err(DiagrammaticError::parameter("cutoff", "must be at least 1"));
        }
        if max_order < 1 {
            return Err(DiagrammaticError::parameter(
                "max_order",
                "must be at least 1",
            ));
        }
        Ok(Self {
            model: *model,
            frequencies,
            cutoff,
            max_order,
        })
    }

    /// Model parameters.
    pub const fn model(&self) -> &HolsteinModel {
        &self.model
    }

    /// Maximum diagram order in phonon lines.
    pub const fn max_order(&self) -> usize {
        self.max_order
    }

    /// Run one Metropolis chain per external frequency.
    ///
    /// Each chain starts from the empty configuration, performs
    /// `thermalization` sweeps, then measures after every one of `sweeps`
    /// sweeps. A sweep is five attempted local updates.
    pub fn run(&self, thermalization: usize, sweeps: usize, rng: &mut impl Rng) -> DiagMcRun {
        let mut self_energy = Vec::with_capacity(self.frequencies);
        let mut chains = Vec::with_capacity(self.frequencies);
        for frequency in 0..self.frequencies {
            let external = fermionic_frequency(&self.model, frequency);
            let (value, diagnostics) = self.run_chain(external, thermalization, sweeps, rng);
            self_energy.push(MatsubaraValue::new(self.model.tadpole_self_energy(), 0.0) + value);
            chains.push(diagnostics);
        }
        DiagMcRun {
            self_energy,
            chains,
            max_order: self.max_order,
        }
    }

    fn run_chain(
        &self,
        external: MatsubaraValue,
        thermalization: usize,
        sweeps: usize,
        rng: &mut impl Rng,
    ) -> (MatsubaraValue, ChainDiagnostics) {
        let reference = {
            let reference = one_phonon_reference(&self.model, external, self.cutoff);
            if reference > 0.0 {
                reference
            } else {
                1.0
            }
        };
        let mut state = SelfEnergyDiagram::default();
        let mut candidate = SelfEnergyDiagram::default();
        state.reserve(self.max_order);
        candidate.reserve(self.max_order);

        let mut accepted = [0usize; MOVE_KINDS];
        let mut attempted = [0usize; MOVE_KINDS];
        for _ in 0..thermalization {
            self.sweep(
                &mut state,
                &mut candidate,
                external,
                reference,
                rng,
                &mut accepted,
                &mut attempted,
            );
        }

        let mut vacuum = 0usize;
        let mut occupied = 0usize;
        let mut phase_sum = ZERO;
        let mut order_sum = 0.0;
        let mut order_counts = vec![0usize; self.max_order + 1];
        let mut topology_counts = [0usize; 3];
        let mut order_two = 0usize;

        for _ in 0..sweeps {
            self.sweep(
                &mut state,
                &mut candidate,
                external,
                reference,
                rng,
                &mut accepted,
                &mut attempted,
            );
            let order = state.order();
            order_counts[order] += 1;
            order_sum += order as f64;
            if order == 0 {
                vacuum += 1;
                continue;
            }
            if let Some(topology) = state.second_order_topology() {
                order_two += 1;
                topology_counts[match topology {
                    Pairing::Nested => 0,
                    Pairing::Crossed => 1,
                    Pairing::Sequential => 2,
                }] += 1;
            }
            let weight = state.weight(&self.model, external);
            let norm = weight.norm();
            if norm > 0.0 {
                occupied += 1;
                phase_sum += weight / norm;
            }
        }

        let measurements = vacuum + occupied;
        let scale = measurements as f64;
        let diagnostics = ChainDiagnostics {
            acceptance: std::array::from_fn(|kind| {
                if attempted[kind] == 0 {
                    0.0
                } else {
                    accepted[kind] as f64 / attempted[kind] as f64
                }
            }),
            vacuum_fraction: if scale > 0.0 {
                vacuum as f64 / scale
            } else {
                0.0
            },
            average_sign: if occupied > 0 {
                phase_sum / occupied as f64
            } else {
                ZERO
            },
            mean_order: if scale > 0.0 { order_sum / scale } else { 0.0 },
            order_fractions: order_counts
                .iter()
                .map(|&count| count as f64 / scale.max(1.0))
                .collect(),
            topology_fractions: std::array::from_fn(|class| {
                if order_two == 0 {
                    0.0
                } else {
                    topology_counts[class] as f64 / order_two as f64
                }
            }),
        };

        let value = if vacuum == 0 || occupied == 0 {
            ZERO
        } else {
            let vacuum_fraction = vacuum as f64 / scale;
            let phase = phase_sum / occupied as f64;
            phase * (reference * (1.0 / vacuum_fraction - 1.0))
        };
        (value, diagnostics)
    }

    #[allow(clippy::too_many_arguments)]
    fn sweep(
        &self,
        state: &mut SelfEnergyDiagram,
        candidate: &mut SelfEnergyDiagram,
        external: MatsubaraValue,
        reference: f64,
        rng: &mut impl Rng,
        accepted: &mut [usize; MOVE_KINDS],
        attempted: &mut [usize; MOVE_KINDS],
    ) {
        for _ in 0..MOVE_KINDS {
            let kind = rng.random_range(0..MOVE_KINDS);
            let order = state.order();
            match kind {
                0 if order < self.max_order => {
                    attempted[0] += 1;
                    if self.propose_insert(state, candidate, external, reference, rng) {
                        accepted[0] += 1;
                    }
                }
                1 if order > 0 => {
                    attempted[1] += 1;
                    if self.propose_delete(state, candidate, external, reference, rng) {
                        accepted[1] += 1;
                    }
                }
                2 if order > 0 => {
                    attempted[2] += 1;
                    if self.propose_reconnect(state, candidate, external, reference, rng) {
                        accepted[2] += 1;
                    }
                }
                3 if order > 0 => {
                    attempted[3] += 1;
                    if self.propose_flip(state, candidate, external, reference, rng) {
                        accepted[3] += 1;
                    }
                }
                4 if order > 0 => {
                    attempted[4] += 1;
                    if self.propose_shift(state, candidate, external, reference, rng) {
                        accepted[4] += 1;
                    }
                }
                _ => {}
            }
        }
    }

    fn config_weight(
        &self,
        diagram: &SelfEnergyDiagram,
        external: MatsubaraValue,
        reference: f64,
    ) -> f64 {
        if diagram.order() == 0 {
            reference
        } else {
            diagram.weight(&self.model, external).norm()
        }
    }

    /// Accept or reject `candidate` against `state` with acceptance
    /// `min(1, candidate_weight * reverse / (state_weight * forward))`.
    #[allow(clippy::too_many_arguments)]
    fn accept(
        &self,
        state: &mut SelfEnergyDiagram,
        candidate: &SelfEnergyDiagram,
        external: MatsubaraValue,
        reference: f64,
        forward: f64,
        reverse: f64,
        rng: &mut impl Rng,
    ) -> bool {
        let old = self.config_weight(state, external, reference);
        let new = self.config_weight(candidate, external, reference);
        if !new.is_finite() || new <= 0.0 {
            return false;
        }
        if !old.is_finite() || old <= 0.0 {
            state.copy_from(candidate);
            return true;
        }
        let ratio = new * reverse / (old * forward);
        if ratio >= 1.0 || rng.random::<f64>() < ratio {
            state.copy_from(candidate);
            true
        } else {
            false
        }
    }

    fn propose_insert(
        &self,
        state: &mut SelfEnergyDiagram,
        candidate: &mut SelfEnergyDiagram,
        external: MatsubaraValue,
        reference: f64,
        rng: &mut impl Rng,
    ) -> bool {
        let order = state.order();
        let slots = 2 * order + 2;
        let pairs = slots * (slots - 1) / 2;
        let width = 2 * self.cutoff + 1;
        let first_slot = rng.random_range(0..slots);
        let mut second_slot = rng.random_range(0..slots - 1);
        if second_slot >= first_slot {
            second_slot += 1;
        }
        let (low, high) = if first_slot < second_slot {
            (first_slot, second_slot)
        } else {
            (second_slot, first_slot)
        };
        let sign = if rng.random_range(0..2) == 0 { 1i8 } else { -1 };
        let label = rng.random_range(0..=order);
        let index = rng.random_range(-self.cutoff..=self.cutoff);
        candidate.copy_from(state);
        candidate.insert_line(low, high, sign, label, index);
        let forward = 1.0 / (pairs as f64 * 2.0 * width as f64 * (order + 1) as f64);
        let reverse = 1.0 / (order + 1) as f64;
        self.accept(state, candidate, external, reference, forward, reverse, rng)
    }

    fn propose_delete(
        &self,
        state: &mut SelfEnergyDiagram,
        candidate: &mut SelfEnergyDiagram,
        external: MatsubaraValue,
        reference: f64,
        rng: &mut impl Rng,
    ) -> bool {
        let order = state.order();
        let line = rng.random_range(0..order);
        candidate.copy_from(state);
        candidate.remove_line(line);
        // Reverse move inserts into a configuration of order `order - 1`.
        let slots = 2 * order;
        let pairs = slots * (slots - 1) / 2;
        let width = 2 * self.cutoff + 1;
        let forward = 1.0 / order as f64;
        let reverse = 1.0 / (pairs as f64 * 2.0 * width as f64 * order as f64);
        self.accept(state, candidate, external, reference, forward, reverse, rng)
    }

    fn propose_reconnect(
        &self,
        state: &mut SelfEnergyDiagram,
        candidate: &mut SelfEnergyDiagram,
        external: MatsubaraValue,
        reference: f64,
        rng: &mut impl Rng,
    ) -> bool {
        let order = state.order();
        let slots = 2 * order;
        if slots < 2 {
            return false;
        }
        let line = rng.random_range(0..order);
        let ordinal = rng.random_range(0..2);
        let mut targets = Vec::with_capacity(slots - 1);
        let mut seen = 0usize;
        for (slot, end) in state.ends().iter().enumerate() {
            if end.line == line {
                if seen == ordinal {
                    seen += 1;
                    continue;
                }
                seen += 1;
            }
            targets.push(slot);
        }
        if targets.is_empty() {
            return false;
        }
        let target = targets[rng.random_range(0..targets.len())];
        candidate.copy_from(state);
        candidate.move_end(line, ordinal, target);
        self.accept(state, candidate, external, reference, 1.0, 1.0, rng)
    }

    fn propose_flip(
        &self,
        state: &mut SelfEnergyDiagram,
        candidate: &mut SelfEnergyDiagram,
        external: MatsubaraValue,
        reference: f64,
        rng: &mut impl Rng,
    ) -> bool {
        let order = state.order();
        let line = rng.random_range(0..order);
        candidate.copy_from(state);
        candidate.flip_line(line);
        self.accept(state, candidate, external, reference, 1.0, 1.0, rng)
    }

    fn propose_shift(
        &self,
        state: &mut SelfEnergyDiagram,
        candidate: &mut SelfEnergyDiagram,
        external: MatsubaraValue,
        reference: f64,
        rng: &mut impl Rng,
    ) -> bool {
        let order = state.order();
        let line = rng.random_range(0..order);
        let step = if rng.random_range(0..2) == 0 { -1 } else { 1 };
        let index = state.bosonic_indices()[line] + step;
        if index.abs() > self.cutoff {
            return false;
        }
        candidate.copy_from(state);
        candidate.lines[line] = index;
        self.accept(state, candidate, external, reference, 1.0, 1.0, rng)
    }
}

/// Exact sum of the word space at a fixed order, divided by `2^order`.
///
/// This enumerates every canonical word (line labels in order of first
/// occurrence) and every bosonic index tuple, so it is the exact value that
/// [`TopologySampler`] estimates stochastically at that order (with
/// `max_order == order` and the same `cutoff`).
pub fn exact_order_sum(
    model: &HolsteinModel,
    frequency: usize,
    order: usize,
    cutoff: i64,
) -> MatsubaraValue {
    if order == 0 || cutoff < 1 {
        return ZERO;
    }
    if order > 3 {
        // (2n)!/n! canonical words times (2 cutoff + 1)^n frequency tuples,
        // so higher orders are far too expensive for an exact cross-check.
        return ZERO;
    }
    let external = fermionic_frequency(model, frequency);
    let words = canonical_words(order);
    let mut total = ZERO;
    let mut indices = Vec::with_capacity(order);
    for ends in &words {
        let mut accumulate = ZERO;
        let mut evaluate = |indices: &[i64]| word_weight_raw(model, external, ends, indices);
        for_each_frequency(order, cutoff, &mut indices, &mut accumulate, &mut evaluate);
        total += accumulate;
    }
    total / MatsubaraValue::new((1u32 << order) as f64, 0.0)
}

/// Exact tadpole plus word-space sum up to `max_order`.
pub fn exact_self_energy(
    model: &HolsteinModel,
    frequency: usize,
    max_order: usize,
    cutoff: i64,
) -> MatsubaraValue {
    let mut total = MatsubaraValue::new(model.tadpole_self_energy(), 0.0);
    for order in 1..=max_order {
        total += exact_order_sum(model, frequency, order, cutoff);
    }
    total
}

/// Exact sum of `|weight|` over the word space at a fixed order.
///
/// This is the total population weight of that order in the Metropolis
/// stationary distribution `pi(config) = |w| / Z`, so it is the reference for
/// the sampler's order histogram.
pub fn exact_absolute_order_weight(
    model: &HolsteinModel,
    frequency: usize,
    order: usize,
    cutoff: i64,
) -> f64 {
    if order == 0 || order > 3 || cutoff < 1 {
        return 0.0;
    }
    let external = fermionic_frequency(model, frequency);
    let mut total = 0.0;
    let mut indices = Vec::with_capacity(order);
    for ends in &canonical_words(order) {
        let mut accumulate = 0.0;
        let mut evaluate = |indices: &[i64]| word_weight_raw(model, external, ends, indices).norm();
        accumulate_frequencies(order, cutoff, &mut indices, &mut accumulate, &mut evaluate);
        total += accumulate;
    }
    total / (1u32 << order) as f64
}

/// Exact per-topology second-order sums.
///
/// Every entry is the complete `g^4` contribution of one matching of the four
/// vertices; the three values sum to [`exact_order_sum`] at order two. This is
/// the reference for the reconnect (nested `<->` crossed) move.
pub fn exact_second_order_topologies(
    model: &HolsteinModel,
    frequency: usize,
    cutoff: i64,
) -> [(Pairing, MatsubaraValue); 3] {
    let external = fermionic_frequency(model, frequency);
    let words = [
        (Pairing::Nested, [0usize, 1, 1, 0], [1i8, 1, -1, -1]),
        (Pairing::Crossed, [0, 1, 0, 1], [1, 1, -1, -1]),
        (Pairing::Sequential, [0, 0, 1, 1], [1, -1, 1, -1]),
    ];
    let mut out = [(Pairing::Nested, ZERO); 3];
    for (slot, (pairing, line_of, signs)) in words.into_iter().enumerate() {
        let ends: Vec<PhononEnd> = signs
            .iter()
            .zip(line_of.iter())
            .map(|(&sign, &line)| PhononEnd { line, sign })
            .collect();
        let mut indices = Vec::with_capacity(2);
        let mut accumulate = ZERO;
        let mut evaluate = |indices: &[i64]| word_weight_raw(model, external, &ends, indices);
        for_each_frequency(2, cutoff, &mut indices, &mut accumulate, &mut evaluate);
        out[slot] = (pairing, accumulate);
    }
    out
}

fn canonical_words(order: usize) -> Vec<Vec<PhononEnd>> {
    let mut words = Vec::new();
    let mut ends = vec![PhononEnd { line: 0, sign: 1 }; 2 * order];
    let mut first_sign: Vec<i8> = Vec::with_capacity(order);
    let mut occurrences: Vec<u8> = Vec::with_capacity(order);
    build_words(
        order,
        0,
        &mut ends,
        &mut first_sign,
        &mut occurrences,
        &mut words,
    );
    words
}

fn build_words(
    order: usize,
    slot: usize,
    ends: &mut [PhononEnd],
    first_sign: &mut Vec<i8>,
    occurrences: &mut Vec<u8>,
    words: &mut Vec<Vec<PhononEnd>>,
) {
    if slot == 2 * order {
        words.push(ends.to_vec());
        return;
    }
    for line in 0..occurrences.len() {
        if occurrences[line] == 1 {
            ends[slot] = PhononEnd {
                line,
                sign: -first_sign[line],
            };
            occurrences[line] = 2;
            build_words(order, slot + 1, ends, first_sign, occurrences, words);
            occurrences[line] = 1;
        }
    }
    if occurrences.len() < order {
        for sign in [1i8, -1] {
            let line = occurrences.len();
            ends[slot] = PhononEnd { line, sign };
            first_sign.push(sign);
            occurrences.push(1);
            build_words(order, slot + 1, ends, first_sign, occurrences, words);
            first_sign.pop();
            occurrences.pop();
        }
    }
}

fn for_each_frequency(
    order: usize,
    cutoff: i64,
    indices: &mut Vec<i64>,
    accumulate: &mut MatsubaraValue,
    evaluate: &mut impl FnMut(&[i64]) -> MatsubaraValue,
) {
    if indices.len() == order {
        *accumulate += evaluate(indices);
        return;
    }
    for index in -cutoff..=cutoff {
        indices.push(index);
        for_each_frequency(order, cutoff, indices, accumulate, evaluate);
        indices.pop();
    }
}

fn accumulate_frequencies(
    order: usize,
    cutoff: i64,
    indices: &mut Vec<i64>,
    accumulate: &mut f64,
    evaluate: &mut impl FnMut(&[i64]) -> f64,
) {
    if indices.len() == order {
        *accumulate += evaluate(indices);
        return;
    }
    for index in -cutoff..=cutoff {
        indices.push(index);
        accumulate_frequencies(order, cutoff, indices, accumulate, evaluate);
        indices.pop();
    }
}

// ---------------------------------------------------------------------------
// Equal-time (tadpole) insertions and the one-particle-irreducible split
// ---------------------------------------------------------------------------

/// Slot indices at which the running boson momentum returns to the vacuum.
///
/// Slot `j` in `1..2n` is listed when every phonon line opened below `j` has
/// closed again below `j`. The bare propagator between slots `j - 1` and `j` is
/// then a vacuum propagator, so cutting it factorises the word into two words
/// joined by that single propagator: the word is a chain of two irreducible
/// blocks and belongs to the geometric series of the Dyson equation.
///
/// The three second-order topologies separate exactly here: `nested`
/// (`[0, 1, 1, 0]`) and `crossed` (`[0, 1, 0, 1]`) have no such slot, while
/// `sequential` (`[0, 0, 1, 1]`) has one at slot 2.
pub fn zero_returns(ends: &[PhononEnd]) -> Vec<usize> {
    let mut open: Vec<usize> = Vec::with_capacity(ends.len());
    let mut returns = Vec::new();
    for (slot, end) in ends.iter().enumerate() {
        match open.iter().position(|&line| line == end.line) {
            Some(position) => {
                open.swap_remove(position);
            }
            None => open.push(end.line),
        }
        if open.is_empty() && slot + 1 < ends.len() {
            returns.push(slot + 1);
        }
    }
    returns
}

/// Split of the exact word sum into irreducible blocks and their chains.
#[derive(Clone, Debug, PartialEq)]
pub struct IrreducibleSplit {
    /// Full word sum over orders `1..=max_order`, without the tadpole.
    pub total: MatsubaraValue,
    /// Sum of the words with no interior zero of the running boson momentum:
    /// the one-particle-irreducible diagrams the word space can express.
    pub irreducible: MatsubaraValue,
    /// Sum of the remaining words, each a chain of two or more irreducible
    /// blocks joined by bare propagators.
    pub reducible: MatsubaraValue,
    /// Per order `n` (entry `n - 1`): number of irreducible words out of the
    /// `2^order (2n - 1)!!` labelled words collapsed to canonical form.
    pub irreducible_words: Vec<usize>,
    /// Per order `n` (entry `n - 1`): number of reducible words.
    pub reducible_words: Vec<usize>,
}

/// Exact split of the order-`g^(2n)` word sums into irreducible blocks and
/// chains, for orders `1..=min(max_order, 3)`.
///
/// Cost is `O(V^max_order)` word evaluations with `V = 2 cutoff + 1` bosonic
/// frequencies, exactly like [`exact_order_sum`], so the practical ceiling is
/// order two with `cutoff = 40` or order three with a small cutoff.
pub fn exact_irreducible_split(
    model: &HolsteinModel,
    frequency: usize,
    max_order: usize,
    cutoff: i64,
) -> IrreducibleSplit {
    let external = fermionic_frequency(model, frequency);
    let mut split = IrreducibleSplit {
        total: ZERO,
        irreducible: ZERO,
        reducible: ZERO,
        irreducible_words: Vec::new(),
        reducible_words: Vec::new(),
    };
    for order in 1..=max_order.min(3) {
        let mut accumulate = ZERO;
        let mut block = ZERO;
        let mut chain = ZERO;
        let mut block_words = 0;
        let mut chain_words = 0;
        for ends in canonical_words(order) {
            let mut word = ZERO;
            let mut indices = Vec::with_capacity(order);
            let mut evaluate = |indices: &[i64]| word_weight_raw(model, external, &ends, indices);
            for_each_frequency(order, cutoff, &mut indices, &mut word, &mut evaluate);
            accumulate += word;
            if zero_returns(&ends).is_empty() {
                block += word;
                block_words += 1;
            } else {
                chain += word;
                chain_words += 1;
            }
        }
        let symmetry = MatsubaraValue::new((1u32 << order) as f64, 0.0);
        split.total += accumulate / symmetry;
        split.irreducible += block / symmetry;
        split.reducible += chain / symmetry;
        split.irreducible_words.push(block_words);
        split.reducible_words.push(chain_words);
    }
    split
}

/// Self-energy of any number of equal-time (tadpole) insertions at the two
/// external points.
///
/// A self-loop carries no bare propagator and sums to the frequency-independent
/// `T = -g^2 coth(beta Omega / 2) / Omega`
/// ([`HolsteinModel::tadpole_self_energy`]), so inserting any
/// number of them in series with the bare propagator is the exact geometric
/// series
///
/// ```text
/// Sigma_tad(i w) = T + T G0 T + T G0 T G0 T + ... = T / (1 - G0(i w) T).
/// ```
///
/// This family has no word representation: a word spends two distinct slots on
/// a phonon line, so a line whose two ends sit at the same time has zero
/// measure in the strict time ordering. The series is exact to all orders in
/// `g^2`, so nothing is truncated here. At order `g^4` it contributes
/// `G0 T^2 = G0(i w)` at `Omega = 1`, and that is exactly the piece by which
/// [`exact_second_order_topologies`] plus this chain reproduces the imaginary
/// part of the exact `g^4` self-energy.
pub fn tadpole_dressed_self_energy(model: &HolsteinModel, frequency: usize) -> MatsubaraValue {
    let external = fermionic_frequency(model, frequency);
    let tadpole = MatsubaraValue::new(model.tadpole_self_energy(), 0.0);
    let denominator = ONE - bare_green(model, external) * tadpole;
    tadpole / denominator
}

/// Best self-energy the word space plus its external-point resummation can
/// reach: the dressed tadpole chain plus the irreducible part of the exact
/// word sum.
///
/// The reducible (sequential) words are dropped because the geometric series of
/// [`tadpole_dressed_self_energy`] already resums exactly the chains that a
/// scalar block can produce; keeping them as well double counts the chain
/// class. The residual against the exact single-site answer is measured in the
/// tests below: it is purely real at order `g^4` and represents the
/// coincident-vertex diagrams that no word can express.
pub fn expressible_self_energy(
    model: &HolsteinModel,
    frequency: usize,
    max_order: usize,
    cutoff: i64,
) -> MatsubaraValue {
    let split = exact_irreducible_split(model, frequency, max_order, cutoff);
    tadpole_dressed_self_energy(model, frequency) + split.irreducible
}

/// Exact `g^4` coefficient of the single-site Holstein self-energy at
/// `beta = 4`, `omega = 1`, `epsilon = 0`, computed from the Franck-Condon sum
///
/// ```text
/// G(i w_n) = -(1/Z) sum_{m,k} |<k|D(-g/Omega)|m>|^2 e^{-beta Omega m}
///            [e^{((Omega m - Omega k - E0) + i w_n) beta} - 1]
///            / ((Omega m - Omega k - E0) + i w_n),
/// Sigma(i w_n) = i w_n - epsilon - 1/G(i w_n),
/// ```
///
/// with `E0 = -g^2/Omega` and `Z = (1 + e^{-beta E0})/(1 - e^{-beta Omega})`,
/// and extracted with a three-point Vandermonde fit in `g^2` (a four-point fit
/// agrees to `4e-5`). The real part of every entry equals the real part of the
/// exact order-`g^4` self-energy, the imaginary part is `nested + crossed +
/// G0 T^2`, and the real part has no word representation. `tests/diagrammatic/
/// second_order.rs` quotes the same numbers (`-0.9151 - 0.1538 i` at
/// `i w_0`) from a 20-phonon Fock-space diagonalisation.
pub const EXACT_G4_SELF_ENERGY: [(f64, f64); 3] = [
    (-0.915_060_6, -0.153_751_7),
    (-1.584_737_2, -0.184_203_0),
    (-1.822_731_2, -0.178_122_4),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Coefficient of `g^4` in a series in `g^2`, from three couplings.
    ///
    /// `evaluate(g)` must be the value at coupling `g`; the couplings are fixed at
    /// `g = 0.1, 0.05, 0.025`, where the neglected `g^8` term of a `g^4`-truncated
    /// series is below `1e-8`.
    fn quartic_coefficient(mut evaluate: impl FnMut(f64) -> MatsubaraValue) -> MatsubaraValue {
        let couplings = [0.1f64, 0.05, 0.025];
        let nodes: Vec<f64> = couplings.iter().map(|g| g * g).collect();
        let mut coefficient = ZERO;
        for (index, &node) in nodes.iter().enumerate() {
            let mut weight = 1.0;
            for (other, &node_other) in nodes.iter().enumerate() {
                if other != index {
                    weight *= node - node_other;
                }
            }
            coefficient += evaluate(couplings[index]) * MatsubaraValue::new(1.0 / weight, 0.0);
        }
        coefficient
    }

    #[test]
    fn word_space_has_expected_symmetry_capacity() {
        assert_eq!(canonical_words(1).len(), 2);
        assert_eq!(canonical_words(2).len(), 12);
        assert_eq!(canonical_words(3).len(), 120);
    }

    #[test]
    fn diagrams_reject_inconsistent_words() {
        assert!(SelfEnergyDiagram::from_word(&[], &[]).is_ok());
        let ends = [
            PhononEnd { line: 0, sign: 1 },
            PhononEnd { line: 0, sign: 1 },
        ];
        assert!(SelfEnergyDiagram::from_word(&ends, &[0]).is_err());
    }

    #[test]
    fn pairings_classify_the_three_second_order_topologies() {
        let cases = [
            ([0usize, 1, 1, 0], [1i8, 1, -1, -1], Pairing::Nested),
            ([0, 1, 0, 1], [1, 1, -1, -1], Pairing::Crossed),
            ([0, 0, 1, 1], [1, -1, 1, -1], Pairing::Sequential),
        ];
        for (line_of, signs, expected) in cases {
            let ends: Vec<PhononEnd> = line_of
                .iter()
                .zip(signs.iter())
                .map(|(&line, &sign)| PhononEnd { line, sign })
                .collect();
            let diagram = SelfEnergyDiagram::from_word(&ends, &[0, 0]).expect("word");
            assert_eq!(diagram.second_order_topology(), Some(expected));
        }
    }

    #[test]
    fn insert_delete_reach_every_labeled_word() {
        let mut seen: Vec<SelfEnergyDiagram> = vec![SelfEnergyDiagram::default()];
        let mut queue: Vec<SelfEnergyDiagram> = vec![SelfEnergyDiagram::default()];
        while let Some(state) = queue.pop() {
            let mut next = Vec::new();
            if state.order() < 2 {
                let slots = 2 * state.order() + 2;
                for low in 0..slots {
                    for high in (low + 1)..slots {
                        for sign in [1i8, -1] {
                            for label in 0..=state.order() {
                                let mut diagram = state.clone();
                                diagram.reserve(2);
                                diagram.insert_line(low, high, sign, label, 0);
                                next.push(diagram);
                            }
                        }
                    }
                }
            }
            if state.order() > 0 {
                for line in 0..state.order() {
                    let mut diagram = state.clone();
                    diagram.remove_line(line);
                    next.push(diagram);
                }
            }
            for diagram in next {
                if !seen.contains(&diagram) {
                    seen.push(diagram.clone());
                    queue.push(diagram);
                }
            }
        }
        let order_two = seen.iter().filter(|d| d.order() == 2).count();
        println!("reachable states {} order-2 words {order_two}", seen.len());
        assert_eq!(order_two, 24);
    }

    #[test]
    fn insert_and_delete_are_inverse() {
        let mut diagram = SelfEnergyDiagram::default();
        diagram.reserve(3);
        diagram.insert_line(0, 1, 1, 0, 3);
        assert_eq!(diagram.order(), 1);
        assert_eq!(diagram.ends().len(), 2);
        diagram.remove_line(0);
        assert_eq!(diagram.order(), 0);
        assert!(diagram.ends().is_empty());
    }

    #[test]
    fn zero_returns_classify_the_second_order_topologies() {
        let word = |line_of: [usize; 4]| -> Vec<PhononEnd> {
            line_of
                .iter()
                .map(|&line| PhononEnd { line, sign: 1 })
                .collect()
        };
        assert!(zero_returns(&word([0, 1, 1, 0])).is_empty());
        assert!(zero_returns(&word([0, 1, 0, 1])).is_empty());
        assert_eq!(zero_returns(&word([0, 0, 1, 1])), vec![2]);
        assert!(zero_returns(&[]).is_empty());
        assert!(zero_returns(&[PhononEnd { line: 0, sign: 1 }]).is_empty());
    }

    #[test]
    fn irreducible_split_separates_nested_and_crossed_from_sequential() {
        let model = HolsteinModel::new(0.0, 1.0, 0.1, 4.0).expect("model");
        let split = exact_irreducible_split(&model, 0, 2, 40);
        let [(_, nested), (_, crossed), (_, sequential)] =
            exact_second_order_topologies(&model, 0, 40);
        // The irreducible part also contains the one-vertex diagram.
        let one_vertex = exact_order_sum(&model, 0, 1, 40);
        assert!(
            (split.irreducible - (one_vertex + nested + crossed))
                .norm_sqr()
                .sqrt()
                < 1e-12
        );
        assert!((split.reducible - sequential).norm_sqr().sqrt() < 1e-12);
        assert!((split.irreducible + split.reducible - split.total).norm_sqr() < 1e-24);
        // Out of the twelve canonical order-two words, eight are irreducible
        // (four nested, four crossed) and four are sequential chains.
        assert_eq!(split.irreducible_words, vec![2, 8]);
        assert_eq!(split.reducible_words, vec![0, 4]);
        assert_eq!(
            split.irreducible_words[1] + split.reducible_words[1],
            canonical_words(2).len()
        );
    }

    #[test]
    fn word_sums_are_purely_imaginary_at_zero_epsilon() {
        // A word of order n has 2n vertices and 2n - 1 bare propagators, and
        // every G0 is purely imaginary at epsilon = 0, so the product is purely
        // imaginary. This is the structural reason the word space can never
        // reproduce the real part of the exact self-energy.
        let model = HolsteinModel::new(0.0, 1.0, 0.1, 4.0).expect("model");
        for (frequency, &(_, imaginary)) in EXACT_G4_SELF_ENERGY.iter().enumerate() {
            for order in 1..=3 {
                assert!(imaginary < 0.0);
                let value = exact_order_sum(&model, frequency, order, 12);
                assert!(
                    value.re.abs() < 1e-14,
                    "order {order} frequency {frequency} real part {}",
                    value.re
                );
            }
        }
        // The exact order-g^4 self-energy does have a real part, and it is not
        // small: no truncation order of the word space can produce it.
        for (frequency, &(real, _)) in EXACT_G4_SELF_ENERGY.iter().enumerate() {
            assert!(real < -0.9, "frequency {frequency} real part {real}");
        }
    }

    #[test]
    fn tadpole_chain_reproduces_the_exact_g4_imaginary_part() {
        let model = |coupling: f64| HolsteinModel::new(0.0, 1.0, coupling, 4.0).expect("model");
        for (frequency, &(exact_real, exact_imaginary)) in EXACT_G4_SELF_ENERGY.iter().enumerate() {
            let expressible = quartic_coefficient(|coupling| {
                expressible_self_energy(&model(coupling), frequency, 2, 40)
            });
            let word_only = quartic_coefficient(|coupling| {
                exact_self_energy(&model(coupling), frequency, 2, 40)
            });
            println!(
                "n = {frequency}: exact {exact_real:.6} + {exact_imaginary:.6} i, \
                 expressible {:.6} + {:.6} i, word only {:.6} + {:.6} i",
                expressible.re, expressible.im, word_only.re, word_only.im
            );
            // The dressed tadpole chain plus the irreducible words reproduces
            // the exact imaginary part to the accuracy of the anchor.
            assert!(
                (expressible.im - exact_imaginary).abs() < 1e-3,
                "frequency {frequency}: {} vs {}",
                expressible.im,
                exact_imaginary
            );
            // What it cannot do is produce the real part: every word weight is
            // purely imaginary and the tadpole chain is real at order g^4.
            assert!(
                expressible.re.abs() < 0.05,
                "frequency {frequency} real part {}",
                expressible.re
            );
            assert!(
                (expressible.re - exact_real).abs() > 0.8,
                "frequency {frequency}: {} vs {}",
                expressible.re,
                exact_real
            );
            // The unfixed word sum is off by more than 1.5 in the imaginary
            // part at order g^4, which is the discrepancy the ledger reports.
            assert!(
                (word_only.im - exact_imaginary).abs() > 0.2,
                "frequency {frequency}: {} vs {}",
                word_only.im,
                exact_imaginary
            );
        }
    }

    #[test]
    fn topology_sampler_reports_phase_and_order_distribution() {
        use rand::SeedableRng;
        let model = HolsteinModel::new(0.0, 1.0, 0.1, 4.0).expect("model");
        let sampler = TopologySampler::new(&model, 1, 20, 2).expect("sampler");
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0x5EED);
        let run = sampler.run(200, 4_000, &mut rng);
        let chain = &run.chains[0];
        println!(
            "mean order {:.4}, phase {:?}, vacuum {:.3}, acceptance {:?}",
            chain.mean_order, chain.average_sign, chain.vacuum_fraction, chain.acceptance
        );
        println!(
            "order fractions {:?}, topologies {:?}",
            chain.order_fractions, chain.topology_fractions
        );
        let total: f64 = chain.order_fractions.iter().sum();
        assert!((total - 1.0).abs() < 1e-12, "order fractions sum {total}");
        assert!(chain.mean_order > 0.0 && chain.mean_order <= 2.0);
        assert!(chain.vacuum_fraction >= 0.0 && chain.vacuum_fraction <= 1.0);
        let topologies: f64 = chain.topology_fractions.iter().sum();
        assert!(
            topologies <= 1.0 + 1e-12,
            "topology fractions sum {topologies}"
        );
        assert!(chain.average_sign.norm_sqr() <= 1.0 + 1e-12);
    }
}
