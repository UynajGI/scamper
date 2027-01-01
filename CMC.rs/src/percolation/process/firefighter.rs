use super::{ProcessError, StampFlags};
use crate::{UndirectedGraphView, VertexId};
use std::borrow::Borrow;
use std::collections::TryReserveError;

mod checkpoint;
mod recording;

pub use checkpoint::{
    FirefighterBudgetSource, FirefighterCheckpoint, FirefighterDriver, FirefighterStatistics,
    FirefighterStrategy,
};
pub use recording::{
    FirefighterFrame, FirefighterRecorder, FirefighterRecordingCheckpoint,
    FirefighterRecordingConfig,
};

/// Dynamics for [`drive_firefighter`]. The model owns its state and defines legality,
/// propagation and termination. The decision view may expose just part of that state.
pub trait FirefighterModel {
    type View: ?Sized;
    type Action: ?Sized;
    type Error;

    fn view(&self) -> &Self::View;
    fn is_terminated(&self) -> bool;

    /// Commit one round or return an error without changing observable state.
    /// `None` means the budget stream has ended. The model must then make progress
    /// toward termination or report an error.
    fn advance(&mut self, decision: Option<(usize, &Self::Action)>) -> Result<(), Self::Error>;
}

/// Drive a model with sequential budgets using [`drive_firefighter_with_budget`].
/// Observe the full model at entry and after each successful round, including the last.
/// Termination leaves remaining budgets unread.
pub fn drive_firefighter<M, I, F, A, O>(
    model: &mut M,
    budgets: I,
    strategy: F,
    observe: O,
) -> Result<(), M::Error>
where
    M: FirefighterModel,
    I: IntoIterator<Item = usize>,
    F: FnMut(&M::View, usize) -> A,
    A: Borrow<M::Action>,
    O: FnMut(&M),
{
    let mut budgets = budgets.into_iter();
    drive_firefighter_with_budget(model, |_| budgets.next(), strategy, observe)
}

/// Request a budget from the current decision view only when a round is needed.
/// `Some(0)` still calls the strategy. The first `None` retires both callbacks and
/// subsequent rounds use `advance(None)`, starting with that same round.
/// `observe` receives the full model once at entry and once per successful round,
/// including the terminal round. Copy any desired deltas or snapshots there.
pub fn drive_firefighter_with_budget<M, B, F, A, O>(
    model: &mut M,
    mut next_budget: B,
    mut strategy: F,
    mut observe: O,
) -> Result<(), M::Error>
where
    M: FirefighterModel,
    B: FnMut(&M::View) -> Option<usize>,
    F: FnMut(&M::View, usize) -> A,
    A: Borrow<M::Action>,
    O: FnMut(&M),
{
    observe(model);
    while !model.is_terminated() {
        let Some(budget) = next_budget(model.view()) else {
            break;
        };
        let action = strategy(model.view(), budget);
        model.advance(Some((budget, action.borrow())))?;
        observe(model);
    }
    while !model.is_terminated() {
        model.advance(None)?;
        observe(model);
    }
    Ok(())
}

/// Current state of a dense vertex. Burning and protected states are permanent.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum FirefighterState {
    Unburned,
    Burning,
    Protected,
}

/// Changes and cumulative counts at the end of a round. Survivors include protected vertices.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FirefighterRound<'a> {
    pub round: usize,
    /// Budget offered, including unused capacity. Zero at round zero and during
    /// automatic spread after the plan or budget source is exhausted.
    pub budget: usize,
    pub newly_burning: &'a [usize],
    pub newly_protected: &'a [usize],
    pub burning: usize,
    pub protected: usize,
    pub surviving: usize,
    pub terminated: bool,
}

/// Classic firefighter process on a fixed undirected graph. Round zero records the fires.
/// The first spread with no new fires is recorded as the terminal round.
/// Each burning vertex expands once, for O(V + E) propagation and O(V) storage.
///
/// ```
/// use cmc_rs::{build_chain, Firefighter};
///
/// let graph = build_chain(6, false);
/// let mut fire = Firefighter::new(&graph, &[0, 5])?;
/// let result = fire.run(&[(1, &[2])])?;
/// let survivors = result.surviving;
/// # Ok::<(), cmc_rs::FirefighterError>(())
/// ```
#[derive(Debug)]
pub struct Firefighter<'g, G> {
    graph: &'g G,
    states: Vec<FirefighterState>,
    selected: StampFlags,
    frontier: Vec<usize>,
    next: Vec<usize>,
    newly_protected: Vec<usize>,
    round: usize,
    budget: usize,
    burning: usize,
    protected: usize,
}

impl<'g, G: UndirectedGraphView> Firefighter<'g, G> {
    /// Start with one or more distinct dense vertex indices.
    pub fn new(graph: &'g G, seeds: &[usize]) -> Result<Self, FirefighterError> {
        let vertices = graph.vertex_count();
        if vertices == 0 {
            return Err(FirefighterError::EmptyGraph);
        }
        if seeds.is_empty() {
            return Err(FirefighterError::EmptySeeds);
        }
        let mut states = Vec::new();
        states.try_reserve_exact(vertices)?;
        states.resize(vertices, FirefighterState::Unburned);
        for &vertex in seeds {
            let state = states
                .get_mut(vertex)
                .ok_or(FirefighterError::VertexDomain { vertex, vertices })?;
            if *state == FirefighterState::Burning {
                return Err(FirefighterError::Duplicate { vertex });
            }
            *state = FirefighterState::Burning;
        }
        let mut selected = StampFlags::default();
        selected
            .prepare(vertices)
            .map_err(FirefighterError::Capacity)?;
        let mut frontier = Vec::new();
        frontier.try_reserve_exact(seeds.len())?;
        frontier.extend_from_slice(seeds);
        Ok(Self {
            graph,
            states,
            selected,
            frontier,
            next: Vec::new(),
            newly_protected: Vec::new(),
            round: 0,
            budget: 0,
            burning: seeds.len(),
            protected: 0,
        })
    }

    pub fn graph(&self) -> &'g G {
        self.graph
    }

    /// State by dense vertex index, including the final configuration after termination.
    pub fn states(&self) -> &[FirefighterState] {
        &self.states
    }

    /// Borrow the latest changes and totals. Use [`drive_firefighter`] to record rounds.
    pub fn current(&self) -> FirefighterRound<'_> {
        FirefighterRound {
            round: self.round,
            budget: self.budget,
            newly_burning: &self.frontier,
            newly_protected: &self.newly_protected,
            burning: self.burning,
            protected: self.protected,
            surviving: self.states.len() - self.burning,
            terminated: self.frontier.is_empty(),
        }
    }

    /// Permanently protect up to `budget` distinct unburned, unprotected vertices anywhere
    /// in the graph, then spread one synchronous hop. An error leaves the round uncommitted.
    pub fn step(
        &mut self,
        budget: usize,
        protect: &[usize],
    ) -> Result<FirefighterRound<'_>, FirefighterError> {
        if self.is_terminated() {
            return Err(FirefighterError::Terminated { round: self.round });
        }
        self.validate(budget, protect)?;
        // Validation marked this round's protections. Stage distinct ignitions in
        // scratch space so a failed reservation leaves the prior view intact.
        self.next.clear();
        for &source in &self.frontier {
            for incidence in self.graph.incidences(VertexId::from_valid_index(source)) {
                let vertex = incidence.neighbor.index();
                if self.states[vertex] == FirefighterState::Unburned
                    && !self.selected.is_marked(vertex)
                {
                    self.next.try_reserve(1)?;
                    self.next.push(vertex);
                    self.selected.mark(vertex);
                }
            }
        }
        self.newly_protected
            .try_reserve(protect.len().saturating_sub(self.newly_protected.len()))?;
        self.newly_protected.clear();
        self.newly_protected.extend_from_slice(protect);
        for &vertex in protect {
            self.states[vertex] = FirefighterState::Protected;
        }
        for &vertex in &self.next {
            self.states[vertex] = FirefighterState::Burning;
        }
        self.protected += protect.len();
        self.burning += self.next.len();
        self.round += 1;
        self.budget = budget;
        core::mem::swap(&mut self.frontier, &mut self.next);
        Ok(self.current())
    }

    fn validate(&mut self, budget: usize, protect: &[usize]) -> Result<(), FirefighterError> {
        if protect.len() > budget {
            return Err(FirefighterError::OverBudget {
                budget,
                requested: protect.len(),
            });
        }
        self.selected.new_generation();
        for &vertex in protect {
            match self.states.get(vertex) {
                None => {
                    return Err(FirefighterError::VertexDomain {
                        vertex,
                        vertices: self.states.len(),
                    });
                }
                Some(FirefighterState::Burning) => {
                    return Err(FirefighterError::AlreadyBurning { vertex });
                }
                Some(FirefighterState::Protected) => {
                    return Err(FirefighterError::AlreadyProtected { vertex });
                }
                Some(FirefighterState::Unburned) => {}
            }
            if self.selected.is_marked(vertex) {
                return Err(FirefighterError::Duplicate { vertex });
            }
            self.selected.mark(vertex);
        }
        Ok(())
    }

    /// Apply explicit `(budget, protections)` rounds, then spread without intervention.
    /// Any extra round (even empty) after termination is an error. Earlier rounds stand.
    pub fn run(
        &mut self,
        plan: &[(usize, &[usize])],
    ) -> Result<FirefighterRound<'_>, FirefighterError> {
        self.run_observed(plan, |_| {})
    }

    /// Run an explicit plan as in [`Self::run`]. Observe the current model once at entry
    /// and once after each successful round, including automatic spread and termination.
    /// Failed rounds produce no notification. To replay from round zero, start with
    /// the initial `newly_burning` seeds and pass each later `budget` and `newly_protected`
    /// to [`Self::step`] on the same graph.
    ///
    /// ```
    /// use cmc_rs::{build_chain, Firefighter};
    ///
    /// let graph = build_chain(6, false);
    /// let mut fire = Firefighter::new(&graph, &[0, 5])?;
    /// let mut log = Vec::new();
    /// fire.run_observed(&[(2, &[2])], |model| {
    ///     let r = model.current();
    ///     log.push((r.budget, r.newly_protected.to_vec(), r.newly_burning.to_vec()));
    /// })?;
    /// # Ok::<(), cmc_rs::FirefighterError>(())
    /// ```
    pub fn run_observed<O>(
        &mut self,
        plan: &[(usize, &[usize])],
        mut observe: O,
    ) -> Result<FirefighterRound<'_>, FirefighterError>
    where
        O: FnMut(&Self),
    {
        observe(self);
        for &(budget, protect) in plan {
            self.step(budget, protect)?;
            observe(self);
        }
        while !self.is_terminated() {
            self.step(0, &[])?;
            observe(self);
        }
        Ok(self.current())
    }

    /// Ask the strategy about one budget at a time. Ignore unused budgets at termination.
    /// After exhaustion spread without intervention. Earlier successful rounds stand.
    ///
    /// ```
    /// use cmc_rs::{build_chain, Firefighter, FirefighterState};
    ///
    /// let graph = build_chain(6, false);
    /// let mut fire = Firefighter::new(&graph, &[0])?;
    /// fire.run_with([0, 1], |view, budget| {
    ///     view.states().iter().enumerate()
    ///         .filter_map(|(id, &state)| (state == FirefighterState::Unburned).then_some(id))
    ///         .take(budget)
    ///         .collect::<Vec<_>>()
    /// })?;
    /// # Ok::<(), cmc_rs::FirefighterError>(())
    /// ```
    pub fn run_with<I, F, P>(
        &mut self,
        budgets: I,
        strategy: F,
    ) -> Result<FirefighterRound<'_>, FirefighterError>
    where
        I: IntoIterator<Item = usize>,
        F: FnMut(&Self, usize) -> P,
        P: Borrow<[usize]>,
    {
        drive_firefighter(self, budgets, strategy, |_| {})?;
        Ok(self.current())
    }
}

impl<G: UndirectedGraphView> FirefighterModel for Firefighter<'_, G> {
    type View = Self;
    type Action = [usize];
    type Error = FirefighterError;

    fn view(&self) -> &Self {
        self
    }

    fn is_terminated(&self) -> bool {
        self.frontier.is_empty()
    }

    fn advance(&mut self, decision: Option<(usize, &[usize])>) -> Result<(), Self::Error> {
        let (budget, protect) = decision.unwrap_or((0, &[]));
        self.step(budget, protect).map(|_| ())
    }
}

/// Invalid firefighter input, operation or buffer reservation.
#[derive(Debug)]
pub enum FirefighterError {
    EmptyGraph,
    EmptySeeds,
    VertexDomain { vertex: usize, vertices: usize },
    Duplicate { vertex: usize },
    AlreadyBurning { vertex: usize },
    AlreadyProtected { vertex: usize },
    OverBudget { budget: usize, requested: usize },
    Terminated { round: usize },
    InvalidCheckpoint(&'static str),
    Capacity(ProcessError),
}

impl From<TryReserveError> for FirefighterError {
    fn from(source: TryReserveError) -> Self {
        Self::Capacity(source.into())
    }
}

impl core::fmt::Display for FirefighterError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyGraph => write!(formatter, "firefighter needs at least one vertex"),
            Self::EmptySeeds => write!(formatter, "at least one initial fire is required"),
            Self::VertexDomain { vertex, vertices } => {
                write!(
                    formatter,
                    "vertex {vertex} outside the graph (0..{vertices})"
                )
            }
            Self::Duplicate { vertex } => write!(formatter, "duplicate vertex {vertex}"),
            Self::AlreadyBurning { vertex } => write!(formatter, "vertex {vertex} already burns"),
            Self::AlreadyProtected { vertex } => {
                write!(formatter, "vertex {vertex} already protected")
            }
            Self::OverBudget { budget, requested } => {
                write!(
                    formatter,
                    "requested {requested} protections with budget {budget}"
                )
            }
            Self::Terminated { round } => {
                write!(formatter, "fire stopped spreading in round {round}")
            }
            Self::InvalidCheckpoint(reason) => {
                write!(formatter, "invalid firefighter checkpoint: {reason}")
            }
            Self::Capacity(source) => source.fmt(formatter),
        }
    }
}

impl std::error::Error for FirefighterError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Capacity(source) => Some(source),
            _ => None,
        }
    }
}
