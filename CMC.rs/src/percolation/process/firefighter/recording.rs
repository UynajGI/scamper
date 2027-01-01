//! Round-synchronous observations, trajectory frames and restart state.

use super::{
    checkpoint::{fingerprint, PresetView},
    FirefighterBudgetSource, FirefighterCheckpoint, FirefighterDriver, FirefighterRound,
    FirefighterState, FirefighterStatistics, FirefighterStrategy,
};
use crate::UndirectedGraphView;
use carlo_rs::archive::{StatisticsArchive, TrajectoryMode};
use carlo_rs::CarloError;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{collections::BTreeMap, fmt::Debug, path::Path};

type Result<T> = std::result::Result<T, CarloError>;

fn invalid(reason: impl ToString) -> CarloError {
    CarloError::InvalidConfig {
        field: "firefighter recording".into(),
        reason: reason.to_string(),
    }
}

fn check<T: Debug + PartialEq>(field: &str, archived: T, current: T) -> Result<()> {
    if archived != current {
        return Err(CarloError::InvalidConfig {
            field: format!("firefighter.{field}"),
            reason: format!("archived={archived:?}, current={current:?}"),
        });
    }
    Ok(())
}

/// Recording policy, independent of whether the archive retains sample blocks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirefighterRecordingConfig {
    pub trajectory_mode: TrajectoryMode,
    /// Positive number of rounds between commits. Ignition and termination always commit.
    pub checkpoint_interval: usize,
    /// Immutable experiment identity, e.g. strategy revision, RNG seed and sampler settings.
    /// Each named value is compared separately on restart.
    pub parameters: BTreeMap<String, serde_json::Value>,
}

impl FirefighterRecordingConfig {
    pub fn new(trajectory_mode: TrajectoryMode, checkpoint_interval: usize) -> Self {
        Self {
            trajectory_mode,
            checkpoint_interval,
            parameters: BTreeMap::new(),
        }
    }

    fn validate(&self) -> Result<()> {
        if self.checkpoint_interval == 0 {
            return Err(invalid("checkpoint_interval must be positive"));
        }
        Ok(())
    }

    fn compare(&self, current: &Self) -> Result<()> {
        check(
            "trajectory_mode",
            self.trajectory_mode,
            current.trajectory_mode,
        )?;
        check(
            "checkpoint_interval",
            self.checkpoint_interval,
            current.checkpoint_interval,
        )?;
        for name in self.parameters.keys().chain(current.parameters.keys()) {
            check(
                name,
                self.parameters.get(name),
                current.parameters.get(name),
            )?;
        }
        Ok(())
    }
}

/// One public trajectory record. Frame index equals round, including ignition
/// (zero), automatic spread and the final round with no new fires.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FirefighterFrame {
    pub round: usize,
    /// None at ignition and after exhaustion, distinct from an offer of zero.
    pub budget: Option<usize>,
    pub newly_burning: Vec<usize>,
    pub newly_protected: Vec<usize>,
    pub burning: usize,
    pub protected: usize,
    pub surviving: usize,
    pub terminated: bool,
    /// Present at ignition and in every full frame. Subsequent deltas only
    /// carry changes and counts, never the strategy, source or their RNGs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub states: Option<Vec<FirefighterState>>,
}

impl FirefighterFrame {
    /// Apply this round's changes to the previous dense state (all unburned
    /// before ignition). No graph, budget source or strategy is needed.
    /// Invalid or repeated changes leave the input state unchanged.
    pub fn apply_delta(&self, states: &mut [FirefighterState]) -> Result<()> {
        if self.burning.checked_add(self.surviving) != Some(states.len()) {
            return Err(invalid("trajectory vertex count mismatch"));
        }
        let changes = self.newly_protected.iter().chain(&self.newly_burning);
        for (i, &vertex) in changes.clone().enumerate() {
            if states.get(vertex) != Some(&FirefighterState::Unburned) {
                // Every earlier change was from Unburned, so undo needs no scratch space.
                for &changed in changes.take(i) {
                    states[changed] = FirefighterState::Unburned;
                }
                return Err(invalid(format!(
                    "invalid vertex {vertex} in round {}",
                    self.round
                )));
            }
            states[vertex] = if i < self.newly_protected.len() {
                FirefighterState::Protected
            } else {
                FirefighterState::Burning
            };
        }
        Ok(())
    }

    /// Read a committed frame with its complete vertex state in either recording
    /// mode. For sequential replay, read each frame once and use `apply_delta`.
    pub fn reconstruct(archive: &StatisticsArchive, index: u64) -> Result<Self> {
        if archive.trajectory_mode() == TrajectoryMode::Off || index >= archive.committed_frames() {
            return Err(invalid(format!("no committed firefighter frame {index}")));
        }
        let read = |i: u64| -> Result<Self> {
            let frame: Self = archive.read_frame(i)?;
            check("frame.round", frame.round as u64, i)?;
            Ok(frame)
        };
        let mut frame = read(index)?;
        if archive.trajectory_mode() == TrajectoryMode::Full || index == 0 {
            if frame.states.is_none() {
                return Err(invalid("missing full firefighter state"));
            }
            return Ok(frame);
        }
        let mut states = read(0)?
            .states
            .ok_or_else(|| invalid("missing ignition state"))?;
        for i in 1..index {
            read(i)?.apply_delta(&mut states)?;
        }
        frame.apply_delta(&mut states)?;
        frame.states = Some(states);
        Ok(frame)
    }
}

/// State type for directly opening a recorded [`StatisticsArchive`]. The
/// driver checkpoint remains sufficient for continuation even without frames.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FirefighterRecordingCheckpoint<S, B, T> {
    pub config: FirefighterRecordingConfig,
    pub driver: FirefighterCheckpoint<S, B, T>,
    pub samples: u64,
}

/// Owns the only writer so a frame, an optional statistics row and the driver
/// snapshot are always published together. Use a disk-backed `create_online`
/// or `create` archive. Dropping discards progress since the last commit.
///
/// The sampler runs after the driver's observer. Return a flattened row in
/// archive schema order, or `None` to skip that sample without skipping a frame.
/// Keep mutable sampling state in the driver's statistics, not in the closure.
pub struct FirefighterRecorder<'g, G, S, B, T, F> {
    driver: FirefighterDriver<'g, G, S, B, T>,
    archive: StatisticsArchive,
    config: FirefighterRecordingConfig,
    sample: F,
    restored_round: Option<usize>,
    committed_round: Option<usize>,
    failed: bool,
}

impl<'g, G, S, B, T, F> FirefighterRecorder<'g, G, S, B, T, F>
where
    G: UndirectedGraphView,
    S: FirefighterStrategy<G> + Clone + Serialize,
    B: FirefighterBudgetSource<G> + Clone + Serialize,
    T: FirefighterStatistics<G> + Clone + Serialize,
    F: FnMut(&FirefighterDriver<'g, G, S, B, T>) -> Option<Vec<f64>>,
{
    /// Start from a newly initialized online or offline driver and an unused
    /// archive. Publish round zero without polling or observing a second time.
    pub fn new(
        driver: FirefighterDriver<'g, G, S, B, T>,
        mut archive: StatisticsArchive,
        config: FirefighterRecordingConfig,
        sample: F,
    ) -> Result<Self> {
        config.validate()?;
        if driver.model().current().round != 0
            || archive.generation() != 0
            || archive.samples() != 0
            || archive.batches() != 0
        {
            return Err(invalid("expected ignition and an unused archive"));
        }
        archive.set_trajectory_mode(config.trajectory_mode)?;
        let mut recorder = Self {
            driver,
            archive,
            config,
            sample,
            restored_round: None,
            committed_round: None,
            failed: false,
        };
        recorder.record()?;
        Ok(recorder)
    }

    pub fn driver(&self) -> &FirefighterDriver<'g, G, S, B, T> {
        &self.driver
    }

    pub fn archive(&self) -> &StatisticsArchive {
        &self.archive
    }

    /// The actual restart boundary, independent of sample count, frame count,
    /// later progress or any uncommitted tail discarded during open.
    pub fn restored_round(&self) -> Option<usize> {
        self.restored_round
    }

    fn writable(&self) -> Result<()> {
        if self.failed {
            return Err(invalid("reopen after a recording failure"));
        }
        Ok(())
    }

    fn record(&mut self) -> Result<()> {
        // Once the driver has advanced, never retry a partially staged round.
        self.failed = true;
        if let Some(row) = (self.sample)(&self.driver) {
            self.archive.push_flat(&row)?;
        }
        let model = self.driver.model();
        let r = model.current();
        let mode = self.config.trajectory_mode;
        if mode != TrajectoryMode::Off {
            self.archive.push_frame(&FirefighterFrame {
                round: r.round,
                budget: (r.round != 0 && !self.driver.budget_exhausted()).then_some(r.budget),
                newly_burning: r.newly_burning.to_vec(),
                newly_protected: r.newly_protected.to_vec(),
                burning: r.burning,
                protected: r.protected,
                surviving: r.surviving,
                terminated: r.terminated,
                states: (r.round == 0 || mode == TrajectoryMode::Full)
                    .then(|| model.states().to_vec()),
            })?;
        }
        self.failed = false;
        if r.terminated || r.round.is_multiple_of(self.config.checkpoint_interval) {
            self.commit()?;
        }
        Ok(())
    }

    /// Force a round-boundary commit. Repeated commits of the same boundary
    /// return its generation without writing anything.
    pub fn commit(&mut self) -> Result<u64> {
        self.writable()?;
        let round = self.driver.model().current().round;
        if self.committed_round == Some(round) {
            return Ok(self.archive.generation());
        }
        self.failed = true;
        let checkpoint = FirefighterRecordingCheckpoint {
            config: self.config.clone(),
            driver: self.driver.checkpoint(),
            samples: self.archive.samples(),
        };
        let generation = self.archive.commit(&checkpoint)?;
        self.committed_round = Some(round);
        self.failed = false;
        Ok(generation)
    }

    /// Advance at most one round. A terminal driver never writes or samples.
    pub fn step(&mut self) -> Result<Option<FirefighterRound<'_>>> {
        self.writable()?;
        if self.driver.step().map_err(invalid)?.is_none() {
            return Ok(None);
        }
        self.record()?;
        Ok(Some(self.driver.model().current()))
    }

    pub fn run(&mut self) -> Result<FirefighterRound<'_>> {
        while self.step()?.is_some() {}
        Ok(self.driver.model().current())
    }

    /// Restart an online driver. Never re-extract the committed sample or
    /// consult the budget source until the next nonterminal step.
    pub fn open(
        graph: &'g G,
        seeds: &[usize],
        root: impl AsRef<Path>,
        config: FirefighterRecordingConfig,
        sample: F,
    ) -> Result<Self>
    where
        S: DeserializeOwned,
        B: DeserializeOwned,
        T: DeserializeOwned,
    {
        Self::open_with(graph, seeds, root, config, sample, None)
    }

    fn open_with(
        graph: &'g G,
        seeds: &[usize],
        root: impl AsRef<Path>,
        config: FirefighterRecordingConfig,
        sample: F,
        preset: Option<PresetView<B>>,
    ) -> Result<Self>
    where
        S: DeserializeOwned,
        B: DeserializeOwned,
        T: DeserializeOwned,
    {
        let (mut archive, saved) =
            StatisticsArchive::open::<FirefighterRecordingCheckpoint<S, B, T>>(root)?;
        let saved = saved.ok_or_else(|| invalid("no committed firefighter checkpoint"))?;
        saved.config.compare(&config)?;
        config.validate()?;
        archive.set_trajectory_mode(config.trajectory_mode)?;
        let cp = saved.driver;
        check("offline", cp.offline, preset.is_some())?;
        check("seeds", cp.seeds.as_slice(), seeds)?;
        check("vertex_count", cp.states.len(), graph.vertex_count())?;
        check("samples", saved.samples, archive.samples())?;
        let round = cp.round;
        let expected = match config.trajectory_mode {
            TrajectoryMode::Off => 0,
            _ => (round as u64)
                .checked_add(1)
                .ok_or_else(|| invalid("frame count overflow"))?,
        };
        check("committed_frames", archive.committed_frames(), expected)?;
        let archived_graph = cp.graph_fingerprint;
        let driver = match FirefighterDriver::restore_mode(graph, cp, preset) {
            Ok(driver) => driver,
            Err(error) => {
                // The driver already checks graph identity. Only walk the graph
                // a second time if we need the actual value for diagnostics.
                check("graph_fingerprint", archived_graph, fingerprint(graph))?;
                return Err(invalid(error));
            }
        };
        Ok(Self {
            driver,
            archive,
            config,
            sample,
            restored_round: Some(round),
            committed_round: Some(round),
            failed: false,
        })
    }
}

impl<'g, G, S, T, F> FirefighterRecorder<'g, G, S, Vec<usize>, T, F>
where
    G: UndirectedGraphView,
    S: FirefighterStrategy<G> + Clone + Serialize + DeserializeOwned,
    T: FirefighterStatistics<G> + Clone + Serialize + DeserializeOwned,
    F: FnMut(&FirefighterDriver<'g, G, S, Vec<usize>, T>) -> Option<Vec<f64>>,
{
    /// Restore an explicitly offline driver, preserving access to its fixed schedule.
    pub fn open_offline(
        graph: &'g G,
        seeds: &[usize],
        root: impl AsRef<Path>,
        config: FirefighterRecordingConfig,
        sample: F,
    ) -> Result<Self> {
        Self::open_with(graph, seeds, root, config, sample, Some(Vec::as_slice))
    }
}
