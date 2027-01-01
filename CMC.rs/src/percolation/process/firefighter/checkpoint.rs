//! Round-boundary persistence for the classic firefighter model.

use super::{Firefighter, FirefighterError, FirefighterRound, FirefighterState};
use crate::{EdgeId, UndirectedGraphView, VertexId};
use serde::{Deserialize, Serialize};

use FirefighterError::InvalidCheckpoint;

/// The only online component allowed to inspect future budgets. Keep the source's
/// generator, RNG and any buffered input here, not in the strategy. `position`
/// counts values consumed, not attempts. The first `None` is permanent.
pub trait FirefighterBudgetSource<G: UndirectedGraphView> {
    fn next_budget(&mut self, model: &Firefighter<'_, G>, position: usize) -> Option<usize>;

    /// Stage one poll for a fallible round. Return the offer and the replacement
    /// state (including changes on exhaustion). Immutable schedules can avoid
    /// copying their data by returning no replacement.
    fn stage_budget(
        &self,
        model: &Firefighter<'_, G>,
        position: usize,
    ) -> (Option<usize>, Option<Self>)
    where
        Self: Clone,
    {
        let mut staged = self.clone();
        let offer = staged.next_budget(model, position);
        (offer, Some(staged))
    }

    /// Check source-specific invariants without polling or advancing the source.
    fn validate(&self, _consumed: &[usize], _exhausted: bool) -> Result<(), &'static str> {
        Ok(())
    }
}

/// A constant, inexhaustible online budget (including zero).
impl<G: UndirectedGraphView> FirefighterBudgetSource<G> for usize {
    fn next_budget(&mut self, _: &Firefighter<'_, G>, _: usize) -> Option<usize> {
        Some(*self)
    }

    fn validate(&self, consumed: &[usize], exhausted: bool) -> Result<(), &'static str> {
        if exhausted || consumed.iter().any(|budget| budget != self) {
            return Err("budget history does not match constant source");
        }
        Ok(())
    }
}

/// A finite schedule. The driver owns its cursor; no lookahead is needed.
impl<G: UndirectedGraphView> FirefighterBudgetSource<G> for Vec<usize> {
    fn next_budget(&mut self, _: &Firefighter<'_, G>, position: usize) -> Option<usize> {
        self.get(position).copied()
    }

    fn stage_budget(
        &self,
        _: &Firefighter<'_, G>,
        position: usize,
    ) -> (Option<usize>, Option<Self>) {
        (self.get(position).copied(), None)
    }

    fn validate(&self, consumed: &[usize], exhausted: bool) -> Result<(), &'static str> {
        if !self.starts_with(consumed) || (exhausted && self.len() != consumed.len()) {
            return Err("budget history does not match schedule");
        }
        Ok(())
    }
}

/// Decision state, including its own random stream. `revealed` is the nonempty
/// prefix through the current offer (`revealed[model.current().round]`).
/// `preset` is `None` online, even for a vector source. Only an explicitly
/// offline driver exposes the entire preset schedule. Neither mode exposes
/// a live source or its RNG.
pub trait FirefighterStrategy<G: UndirectedGraphView> {
    fn protect(
        &mut self,
        model: &Firefighter<'_, G>,
        revealed: &[usize],
        preset: Option<&[usize]>,
    ) -> Vec<usize>;

    /// Incorporate the result of a successful decision before observation.
    fn synchronize(&mut self, _model: &Firefighter<'_, G>) {}

    /// Check private state against the committed model and past offers only.
    fn validate(
        &self,
        _model: &Firefighter<'_, G>,
        _consumed: &[usize],
    ) -> Result<(), &'static str> {
        Ok(())
    }
}

/// Accumulator and any independent observation RNG. Observes round zero once,
/// then each committed round (including automatic spread and the terminal round).
/// `consumed` is the offer history through this boundary. If its length is less
/// than `model.current().round`, this round was automatic, not an offer of zero.
pub trait FirefighterStatistics<G: UndirectedGraphView> {
    fn observe(&mut self, model: &Firefighter<'_, G>, consumed: &[usize]);

    /// Check private state on restore without recording another observation.
    fn validate(
        &self,
        _model: &Firefighter<'_, G>,
        _consumed: &[usize],
    ) -> Result<(), &'static str> {
        Ok(())
    }
}

impl<G: UndirectedGraphView> FirefighterStatistics<G> for () {
    fn observe(&mut self, _: &Firefighter<'_, G>, _: &[usize]) {}
}

/// A committed round, independent of graph lifetimes and the archive format.
/// `S`, `B` and `T` must contain **all** mutable strategy, source and statistics
/// state, including the full state (not just seeds) of their respective RNGs.
/// Use independent, losslessly serializable values; do not share mutable state
/// across components. Keep this privileged snapshot out of online decisions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FirefighterCheckpoint<S, B, T> {
    pub graph_fingerprint: u64,
    pub states: Vec<FirefighterState>,
    pub frontier: Vec<usize>,
    pub newly_protected: Vec<usize>,
    pub burning: usize,
    pub protected: usize,
    pub round: usize,
    /// Offers consumed, including zero and unused capacity. Automatic rounds
    /// start at `budget_position + 1` and have no entry here.
    pub budget_history: Vec<usize>,
    pub budget_position: usize,
    /// Set only after actually receiving `None`, never inferred by lookahead.
    pub budget_exhausted: bool,
    /// An offline snapshot must not silently resume as an online experiment.
    pub offline: bool,
    pub strategy: S,
    pub budget_source: B,
    pub statistics: T,
    /// Witness for validating reachability and exact frontier order. Each
    /// vertex occurs at most once across the seeds and protection lists.
    pub seeds: Vec<usize>,
    pub protections: Vec<Vec<usize>>,
}

// Only the Vec specialization can install this capability.
pub(super) type PresetView<B> = fn(&B) -> &[usize];

/// Stateful online driver. Use [`Self::new`] only at ignition, [`Self::restore`]
/// for a saved boundary, and [`Self::step`] once per additional round. Call
/// [`Self::checkpoint`] between steps; it never requests the next budget.
///
/// Strategy and source clones must be independent snapshots: they are staged
/// for each decision so a rejected action cannot consume input or randomness.
#[derive(Debug)]
pub struct FirefighterDriver<'g, G, S, B, T> {
    model: Firefighter<'g, G>,
    graph_fingerprint: u64,
    seeds: Vec<usize>,
    protections: Vec<Vec<usize>>,
    budget_history: Vec<usize>,
    budget_exhausted: bool,
    preset: Option<PresetView<B>>,
    strategy: S,
    budget_source: B,
    statistics: T,
}

impl<'g, G, S, B, T> FirefighterDriver<'g, G, S, B, T>
where
    G: UndirectedGraphView,
    S: FirefighterStrategy<G> + Clone,
    B: FirefighterBudgetSource<G> + Clone,
    T: FirefighterStatistics<G>,
{
    /// Record ignition without consulting the source or strategy.
    pub fn new(
        graph: &'g G,
        seeds: &[usize],
        strategy: S,
        budget_source: B,
        mut statistics: T,
    ) -> Result<Self, FirefighterError> {
        let model = Firefighter::new(graph, seeds)?;
        let graph_fingerprint = fingerprint(graph);
        statistics.observe(&model, &[]);
        Ok(Self {
            model,
            graph_fingerprint,
            seeds: seeds.to_vec(),
            protections: Vec::new(),
            budget_history: Vec::new(),
            budget_exhausted: false,
            preset: None,
            strategy,
            budget_source,
            statistics,
        })
    }

    pub fn model(&self) -> &Firefighter<'g, G> {
        &self.model
    }

    pub fn strategy(&self) -> &S {
        &self.strategy
    }

    pub fn statistics(&self) -> &T {
        &self.statistics
    }

    pub fn budget_position(&self) -> usize {
        self.budget_history.len()
    }

    pub fn budget_history(&self) -> &[usize] {
        &self.budget_history
    }

    pub fn budget_exhausted(&self) -> bool {
        self.budget_exhausted
    }

    /// Commit at most one round. `Ok(None)` means already terminal. `Some(0)`
    /// from the source still invokes the strategy; `None` retires both callbacks
    /// starting with this round. No observation is made on failure.
    pub fn step(&mut self) -> Result<Option<FirefighterRound<'_>>, FirefighterError> {
        if self.model.current().terminated {
            return Ok(None);
        }
        if self.budget_exhausted {
            self.model.step(0, &[])?;
        } else {
            let (offer, replacement) = self
                .budget_source
                .stage_budget(&self.model, self.budget_history.len());
            if let Some(budget) = offer {
                self.budget_history.try_reserve(1)?;
                self.protections.try_reserve(1)?;
                let mut strategy = self.strategy.clone();
                let preset = self.preset.map(|view| view(&self.budget_source));
                self.budget_history.push(budget);
                let protect = strategy.protect(&self.model, &self.budget_history, preset);
                if let Err(error) = self.model.step(budget, &protect) {
                    self.budget_history.pop();
                    return Err(error);
                }
                self.protections.push(protect);
                strategy.synchronize(&self.model);
                self.strategy = strategy;
            } else {
                self.model.step(0, &[])?;
                self.budget_exhausted = true;
            }
            // A source may also change its internal state on the first None.
            if let Some(source) = replacement {
                self.budget_source = source;
            }
        }
        self.statistics.observe(&self.model, &self.budget_history);
        Ok(Some(self.model.current()))
    }

    /// Finish from the next uncommitted round without re-observing entry.
    pub fn run(&mut self) -> Result<FirefighterRound<'_>, FirefighterError> {
        while self.step()?.is_some() {}
        Ok(self.model.current())
    }

    /// Copy the last synchronized, observed boundary. No graph or scratch
    /// buffers are serialized and no component is advanced.
    pub fn checkpoint(&self) -> FirefighterCheckpoint<S, B, T>
    where
        T: Clone,
    {
        FirefighterCheckpoint {
            graph_fingerprint: self.graph_fingerprint,
            states: self.model.states.clone(),
            frontier: self.model.frontier.clone(),
            newly_protected: self.model.newly_protected.clone(),
            burning: self.model.burning,
            protected: self.model.protected,
            round: self.model.round,
            budget_history: self.budget_history.clone(),
            budget_position: self.budget_history.len(),
            budget_exhausted: self.budget_exhausted,
            offline: self.preset.is_some(),
            strategy: self.strategy.clone(),
            budget_source: self.budget_source.clone(),
            statistics: self.statistics.clone(),
            seeds: self.seeds.clone(),
            protections: self.protections.clone(),
        }
    }

    /// Publish this round and all observations staged in the same archive generation.
    /// Call after recording the last observation of the round.
    pub fn commit_checkpoint(
        &self,
        archive: &mut carlo_rs::archive::StatisticsArchive,
    ) -> Result<u64, carlo_rs::CarloError>
    where
        S: Serialize,
        B: Serialize,
        T: Clone + Serialize,
    {
        archive.commit(&self.checkpoint())
    }

    /// Validate graph identity and the entire committed state before resuming.
    /// Only deterministic propagation is reconstructed, in O(V + E); no source,
    /// decision, synchronization or observation is replayed. Private component
    /// invariants are checked by their read-only `validate` hooks.
    pub fn restore(
        graph: &'g G,
        saved: FirefighterCheckpoint<S, B, T>,
    ) -> Result<Self, FirefighterError> {
        Self::restore_mode(graph, saved, None)
    }

    fn validate_boundary(
        graph: &G,
        saved: &FirefighterCheckpoint<S, B, T>,
        offline: bool,
    ) -> Result<(), FirefighterError> {
        if saved.offline != offline {
            return Err(InvalidCheckpoint("online/offline mode mismatch"));
        }
        if saved.states.len() != graph.vertex_count()
            || fingerprint(graph) != saved.graph_fingerprint
        {
            return Err(InvalidCheckpoint("graph mismatch"));
        }
        if saved.round > saved.states.len()
            || saved.budget_position != saved.budget_history.len()
            || saved.protections.len() != saved.budget_position
            || saved.budget_position > saved.round
            || saved.budget_exhausted != (saved.budget_position < saved.round)
        {
            return Err(InvalidCheckpoint("inconsistent round or budget cursor"));
        }
        Ok(())
    }

    fn replay_rounds(
        graph: &'g G,
        saved: &FirefighterCheckpoint<S, B, T>,
    ) -> Result<Firefighter<'g, G>, FirefighterError> {
        // Reuse the model's legality checks and synchronous spread rather than
        // accepting locally plausible but unreachable states or reordered deltas.
        let mut model = Firefighter::new(graph, &saved.seeds)?;
        for (&budget, protect) in saved.budget_history.iter().zip(&saved.protections) {
            model.step(budget, protect)?;
        }
        for _ in saved.budget_position..saved.round {
            model.step(0, &[])?;
        }
        if model.states != saved.states
            || model.frontier != saved.frontier
            || model.newly_protected != saved.newly_protected
            || model.burning != saved.burning
            || model.protected != saved.protected
        {
            return Err(InvalidCheckpoint("model does not match committed rounds"));
        }
        Ok(model)
    }

    pub(super) fn restore_mode(
        graph: &'g G,
        saved: FirefighterCheckpoint<S, B, T>,
        preset: Option<PresetView<B>>,
    ) -> Result<Self, FirefighterError> {
        Self::validate_boundary(graph, &saved, preset.is_some())?;
        let model = Self::replay_rounds(graph, &saved)?;
        saved
            .budget_source
            .validate(&saved.budget_history, saved.budget_exhausted)
            .map_err(InvalidCheckpoint)?;
        saved
            .strategy
            .validate(&model, &saved.budget_history)
            .map_err(InvalidCheckpoint)?;
        saved
            .statistics
            .validate(&model, &saved.budget_history)
            .map_err(InvalidCheckpoint)?;
        Ok(Self {
            model,
            graph_fingerprint: saved.graph_fingerprint,
            seeds: saved.seeds,
            protections: saved.protections,
            budget_history: saved.budget_history,
            budget_exhausted: saved.budget_exhausted,
            preset,
            strategy: saved.strategy,
            budget_source: saved.budget_source,
            statistics: saved.statistics,
        })
    }
}

impl<'g, G, S, T> FirefighterDriver<'g, G, S, Vec<usize>, T>
where
    G: UndirectedGraphView,
    S: FirefighterStrategy<G> + Clone,
    T: FirefighterStatistics<G>,
{
    /// Allow the strategy to inspect the entire fixed schedule, including the
    /// unread suffix. This opt-in is unavailable for generated budget streams.
    pub fn new_offline(
        graph: &'g G,
        seeds: &[usize],
        strategy: S,
        schedule: Vec<usize>,
        statistics: T,
    ) -> Result<Self, FirefighterError> {
        let mut driver = Self::new(graph, seeds, strategy, schedule, statistics)?;
        driver.preset = Some(Vec::as_slice);
        Ok(driver)
    }

    /// Restore only a checkpoint taken in offline mode.
    pub fn restore_offline(
        graph: &'g G,
        saved: FirefighterCheckpoint<S, Vec<usize>, T>,
    ) -> Result<Self, FirefighterError> {
        Self::restore_mode(graph, saved, Some(Vec::as_slice))
    }
}

// Stable FNV-1a over fixed-width words. Incidence order affects the frontier
// seen by the strategy. This identifies the graph view, not archive integrity.
pub(super) fn fingerprint(graph: &impl UndirectedGraphView) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut add = |word: usize| {
        for byte in (word as u64).to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    add(graph.vertex_count());
    add(graph.edge_count());
    for index in 0..graph.edge_count() {
        let [a, b] = graph.edge_endpoints(EdgeId::from_valid_index(index));
        add(a.index());
        add(b.index());
    }
    for index in 0..graph.vertex_count() {
        for incidence in graph.incidences(VertexId::from_valid_index(index)) {
            add(index);
            add(incidence.neighbor.index());
            add(incidence.edge.index());
        }
    }
    hash
}
