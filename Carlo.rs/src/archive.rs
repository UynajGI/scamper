//! Single-writer, restartable statistics for synchronous named observations.
//!
//! Each row contains one finite, row-major f64 array per observable. By default
//! full blocks are synced immediately; only [`StatisticsArchive::commit`] publishes
//! them. [`StatisticsArchive::online`] and [`StatisticsArchive::create_online`]
//! retain only a bounded hierarchy of running statistics, never raw blocks.
//! A checkpoint covers the exact block prefix, the remaining rows, the completed
//! batch count and the caller's state (including any RNG and job identity).
//! On restart discard any external progress newer than that state. Never infer
//! progress from the length of the block file or fall back to an older commit.
//!
//! For a persistent archive, select a [`TrajectoryMode`] before recording the
//! initial state with [`StatisticsArchive::push_frame`]. The first push is frame
//! zero; frames need not coincide with rows, blocks, or batches. A single commit
//! publishes the trajectory, statistics and caller state together.
//!
//! ```no_run
//! use carlo_rs::archive::{Observable, StatisticsArchive};
//! # fn run() -> Result<(), carlo_rs::CarloError> {
//! let mut a = StatisticsArchive::create("run", 64, vec![
//!     Observable::new("energy", []), Observable::new("tensor", [2, 2]),
//! ])?;
//! a.push(&[("energy", &[3.0]), ("tensor", &[1., 2., 3., 4.])])?;
//! a.finish_batch()?;
//! a.commit(&42_u64)?;
//! drop(a);
//! let (mut a, state) = StatisticsArchive::open::<u64>("run")?;
//! assert_eq!(state, Some(42));
//! assert_eq!(a.statistics("energy")?.mean, Some(vec![3.0]));
//! for _ in 1..64 {
//!     a.push_flat(&[3., 1., 2., 3., 4.])?;
//! }
//! a.finish_batch()?;
//! a.commit(&43_u64)?;
//! let block = a.read_block(0, "tensor")?;
//! assert_eq!(block.sample_range, 0..64);
//! assert_eq!(block.samples.len(), 64 * 4);
//! # Ok(()) }
//! ```

mod estimate;
mod storage;

pub use crate::output::reanalyze::Tail;
pub use estimate::BlockEstimate;
mod trajectory;

use trajectory::Cursor;
pub use trajectory::TrajectoryMode;

use std::path::Path;

use serde::{de::DeserializeOwned, Deserialize, Serialize};

use crate::CarloError;
use storage::Storage;

type Result<T> = std::result::Result<T, CarloError>;

fn invalid(reason: impl ToString) -> CarloError {
    CarloError::InvalidConfig {
        field: "statistics archive".into(),
        reason: reason.to_string(),
    }
}

fn corrupt(detail: impl ToString) -> CarloError {
    CarloError::CheckpointCorrupted {
        detail: detail.to_string(),
    }
}

/// Fixed shape of a named field. An empty shape denotes a scalar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Observable {
    pub name: String,
    pub shape: Vec<usize>,
}

impl Observable {
    pub fn new(name: impl Into<String>, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            name: name.into(),
            shape: shape.into(),
        }
    }

    fn width(&self) -> usize {
        // Only called after layout validation.
        self.shape.iter().product()
    }
}

/// Elementwise statistics in the observable's original row-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct Statistics {
    pub samples: u64,
    pub blocks: u64,
    /// All rows, including the current incomplete block. None before the first row.
    pub mean: Option<Vec<f64>>,
    /// Equal-weight mean of complete blocks only.
    pub block_mean: Option<Vec<f64>>,
    /// Standard error of the complete-block mean, undefined below two blocks.
    pub stderr: Option<Vec<f64>>,
}

/// One named field reread from a full block, with sample as the leading axis.
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    /// Zero-based block number.
    pub index: u64,
    /// Zero-based, half-open range of global sample rows (not scalar offsets).
    pub sample_range: std::ops::Range<u64>,
    /// Generation publishing the last row of this block.
    pub generation: u64,
    /// Number of batches already finished when this block filled.
    pub batches: u64,
    pub samples: Vec<f64>,
    pub mean: Vec<f64>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    version: u32,
    observables: Vec<Observable>,
    block_size: usize,
    generation: u64,
    batches: u64,
    blocks: u64,
    chain: [u8; 32],
    retain_blocks: bool,
    #[serde(default)] // Version 1 archives written before trajectory support.
    trajectory: Cursor,
    levels: Vec<Level>,
    partial_len: usize,
    partial_mean: Vec<f64>,
    partial: Vec<f64>,
    // Keep typed JSON intact, including integer widths and a top-level null.
    state: Option<String>,
}

impl Checkpoint {
    fn layout(&self) -> Result<(usize, usize)> {
        if self.block_size == 0 || self.observables.is_empty() {
            return Err(invalid("expected positive block size and nonempty schema"));
        }
        let mut width = 0usize;
        for (i, field) in self.observables.iter().enumerate() {
            if field.name.trim().is_empty()
                || self.observables[..i].iter().any(|f| f.name == field.name)
            {
                return Err(invalid("observable names must be nonempty and unique"));
            }
            let len = field
                .shape
                .iter()
                .copied()
                .try_fold(1usize, usize::checked_mul)
                .filter(|&n| n != 0)
                .ok_or_else(|| invalid("invalid observable shape"))?;
            width = width
                .checked_add(len)
                .ok_or_else(|| invalid("row too large"))?;
        }
        let size = width
            .checked_mul(self.block_size)
            .filter(|&n| n <= (isize::MAX as usize - storage::OVERHEAD) / 8)
            .ok_or_else(|| invalid("block too large"))?;
        Ok((width, size))
    }

    fn valid_generation(&self) -> bool {
        if self.generation == 0 {
            self.state.is_none()
                && self.blocks == 0
                && self.batches == 0
                && self.partial_len == 0
                && self.trajectory.len == 0
        } else {
            self.state.is_some()
        }
    }

    fn valid_levels(&self, width: usize) -> bool {
        let depth = self.levels.len();
        (1..=64).contains(&depth)
            && self.levels.iter().enumerate().all(|(i, level)| {
                let pending = i + 1 < depth && (self.blocks >> i) & 1 != 0;
                level.valid(width, pending)
            })
    }

    fn valid_partial(&self, width: usize) -> bool {
        if self.partial_len >= self.block_size {
            return false;
        }
        let expected = if self.retain_blocks {
            self.partial_len * width
        } else {
            0
        };
        self.partial_mean.len() == width
            && self.partial_mean.iter().all(|x| x.is_finite())
            && self.partial.len() == expected
            && self.partial.iter().all(|x| x.is_finite())
    }

    fn range(&self, name: &str) -> Result<std::ops::Range<usize>> {
        let mut start = 0;
        for field in &self.observables {
            let end = start + field.width();
            if field.name == name {
                return Ok(start..end);
            }
            start = end;
        }
        Err(CarloError::MeasurementNotFound { name: name.into() })
    }
}

// Each level sees pairs of adjacent blocks from the preceding level. Its
// sample count is implicit in the base block count, including across restarts.
#[derive(Serialize, Deserialize)]
struct Level {
    mean: Vec<f64>,
    m2: Vec<f64>,
    pending: Option<Vec<f64>>,
}

impl Level {
    fn new(width: usize) -> Self {
        Self {
            mean: vec![0.; width],
            m2: vec![0.; width],
            pending: None,
        }
    }

    fn valid(&self, width: usize, pending: bool) -> bool {
        let valid = |xs: &[f64]| xs.len() == width && xs.iter().all(|x| x.is_finite());
        valid(&self.mean)
            && valid(&self.m2)
            && self.m2.iter().all(|&v| v >= 0.)
            && self.pending.is_some() == pending
            && self.pending.as_deref().is_none_or(valid)
    }

    fn add(&mut self, block: &[f64], count: u64) -> Result<()> {
        for ((mean, m2), &x) in self.mean.iter_mut().zip(&mut self.m2).zip(block) {
            let delta = x - *mean;
            *mean += delta / count as f64;
            *m2 += delta * (x - *mean);
            if !m2.is_finite() {
                return Err(invalid("block variance overflow"));
            }
        }
        Ok(())
    }
}

fn add_block(levels: &mut [Level], mut block: Vec<f64>, mut count: u64) -> Result<()> {
    let depth = levels.len();
    for (i, level) in levels.iter_mut().enumerate() {
        level.add(&block, count)?;
        if i + 1 == depth {
            break;
        }
        let Some(previous) = level.pending.take() else {
            level.pending = Some(block);
            break;
        };
        for (x, y) in block.iter_mut().zip(previous) {
            *x = weighted_mean(y, *x, 0.5);
        }
        count /= 2;
    }
    Ok(())
}

fn means(values: &[f64], width: usize) -> Vec<f64> {
    let mut result = vec![0.; width];
    for (i, row) in values.chunks_exact(width).enumerate() {
        for (mean, &x) in result.iter_mut().zip(row) {
            *mean = weighted_mean(*mean, x, 1. / (i + 1) as f64);
        }
    }
    result
}

fn weighted_mean(a: f64, b: f64, weight: f64) -> f64 {
    if a.is_sign_positive() == b.is_sign_positive() {
        a + (b - a) * weight
    } else {
        a * (1. - weight) + b * weight
    }
}

/// An exclusively locked archive. Memory is bounded by the schema, one block
/// and a constant number of serialized states, independent of the number of
/// blocks or frames.
/// Dropping the handle does **not** commit. After a storage failure reopen
/// before continuing; a failed final directory sync may have published the head.
pub struct StatisticsArchive {
    storage: Option<Storage>,
    checkpoint: Checkpoint,
    width: usize,
    committed: u64,
    committed_frames: u64,
    reopened: bool,
    failed: bool,
}

impl StatisticsArchive {
    /// Initialize a new or empty directory. Generation zero has no caller state.
    pub fn create(
        root: impl AsRef<Path>,
        block_size: usize,
        observables: Vec<Observable>,
    ) -> Result<Self> {
        Self::create_with_levels(root, block_size, observables, 1)
    }

    /// Retain full blocks as well as a fixed number (1..=64) of blocking levels.
    pub fn create_with_levels(
        root: impl AsRef<Path>,
        block_size: usize,
        observables: Vec<Observable>,
        levels: usize,
    ) -> Result<Self> {
        Self::new(Some(root.as_ref()), block_size, observables, levels, true)
    }

    /// In-memory statistics without files. Memory is O(row width * levels),
    /// independent of both block size and run length. No commit or block reread.
    pub fn online(block_size: usize, observables: Vec<Observable>, levels: usize) -> Result<Self> {
        Self::new(None, block_size, observables, levels, false)
    }

    /// Checkpoint-only online mode. Saves all levels and the partial mean, but
    /// writes no block file. Use the usual open/commit API to restart.
    pub fn create_online(
        root: impl AsRef<Path>,
        block_size: usize,
        observables: Vec<Observable>,
        levels: usize,
    ) -> Result<Self> {
        Self::new(Some(root.as_ref()), block_size, observables, levels, false)
    }

    fn new(
        root: Option<&Path>,
        block_size: usize,
        observables: Vec<Observable>,
        levels: usize,
        retain_blocks: bool,
    ) -> Result<Self> {
        if !(1..=64).contains(&levels) {
            return Err(invalid("expected 1 to 64 blocking levels"));
        }
        let mut checkpoint = Checkpoint {
            version: 1,
            observables,
            block_size,
            generation: 0,
            batches: 0,
            blocks: 0,
            chain: [0; 32],
            retain_blocks,
            trajectory: Cursor::default(),
            levels: Vec::new(),
            partial_len: 0,
            partial_mean: Vec::new(),
            partial: Vec::new(),
            state: None,
        };
        let (width, _) = checkpoint.layout()?;
        checkpoint.partial_mean = vec![0.; width];
        checkpoint.levels = (0..levels).map(|_| Level::new(width)).collect();
        let storage = root
            .map(|path| Storage::create(path, &checkpoint))
            .transpose()?;
        Ok(Self {
            storage,
            checkpoint,
            width,
            committed: 0,
            committed_frames: 0,
            reopened: false,
            failed: false,
        })
    }

    /// Verify the current checkpoint and every referenced block before isolating
    /// any uncommitted tail. `None` means no commit, even if blocks reached disk.
    pub fn open<S: DeserializeOwned>(root: impl AsRef<Path>) -> Result<(Self, Option<S>)> {
        let (mut storage, mut checkpoint) = Storage::open(root.as_ref())?;
        let (width, size) = checkpoint.layout().map_err(corrupt)?;
        let committed = checkpoint.blocks;
        if checkpoint.version != 1
            || !checkpoint.valid_generation()
            || !checkpoint.valid_levels(width)
            || !checkpoint.valid_partial(width)
            || committed
                .checked_mul(checkpoint.block_size as u64)
                .and_then(|n| n.checked_add(checkpoint.partial_len as u64))
                .is_none()
        {
            return Err(corrupt("invalid statistics checkpoint"));
        }
        let state = checkpoint
            .state
            .take()
            .map(|json| serde_json::from_str(&json))
            .transpose()?;
        storage.recover(&checkpoint, size)?;
        Ok((
            Self {
                storage: Some(storage),
                committed_frames: checkpoint.trajectory.len,
                reopened: true,
                checkpoint,
                width,
                committed,
                failed: false,
            },
            state,
        ))
    }

    /// Bytes quarantined by this open across both logs and checkpoint staging
    /// files. Excludes orphan files left by earlier recovery attempts.
    pub fn isolated_bytes(&self) -> u64 {
        self.storage
            .as_ref()
            .map_or(0, |storage| storage.isolated_bytes)
    }

    pub fn observables(&self) -> &[Observable] {
        &self.checkpoint.observables
    }
    pub fn block_size(&self) -> usize {
        self.checkpoint.block_size
    }
    pub fn generation(&self) -> u64 {
        self.checkpoint.generation
    }
    pub fn batches(&self) -> u64 {
        self.checkpoint.batches
    }
    pub fn blocks(&self) -> u64 {
        self.checkpoint.blocks
    }
    pub fn committed_blocks(&self) -> u64 {
        self.committed
    }
    pub fn partial_len(&self) -> usize {
        self.checkpoint.partial_len
    }
    pub fn levels(&self) -> usize {
        self.checkpoint.levels.len()
    }
    pub fn retains_blocks(&self) -> bool {
        self.checkpoint.retain_blocks
    }
    pub fn samples(&self) -> u64 {
        self.blocks() * self.block_size() as u64 + self.partial_len() as u64
    }

    fn writable(&self) -> Result<()> {
        if self.failed {
            return Err(invalid("reopen archive after failed write"));
        }
        Ok(())
    }

    /// Append one complete measurement, in any name order. Missing, duplicate,
    /// incorrectly sized or nonfinite fields leave the archive unchanged.
    pub fn push(&mut self, fields: &[(&str, &[f64])]) -> Result<()> {
        if fields.len() != self.observables().len() {
            return Err(invalid("expected exactly one value per observable"));
        }
        let mut row = Vec::with_capacity(self.width);
        for field in self.observables() {
            let &(_, values) = fields
                .iter()
                .find(|(name, _)| *name == field.name)
                .ok_or_else(|| CarloError::MeasurementNotFound {
                    name: field.name.clone(),
                })?;
            if values.len() != field.width() {
                return Err(CarloError::ShapeMismatch {
                    observable: field.name.clone(),
                    expected_len: field.width(),
                    got_len: values.len(),
                });
            }
            row.extend_from_slice(values);
        }
        self.push_flat(&row)
    }

    /// Append a row flattened in schema order without a temporary field map.
    pub fn push_flat(&mut self, row: &[f64]) -> Result<()> {
        self.writable()?;
        if row.len() != self.width
            || !row.iter().all(|x| x.is_finite())
            || self.samples() == u64::MAX
        {
            return Err(invalid("invalid statistics row or sample count overflow"));
        }
        let cp = &mut self.checkpoint;
        cp.partial_len += 1;
        for (mean, &x) in cp.partial_mean.iter_mut().zip(row) {
            *mean = weighted_mean(*mean, x, 1. / cp.partial_len as f64);
        }
        if cp.retain_blocks {
            cp.partial.extend_from_slice(row);
        }
        if cp.partial_len == cp.block_size {
            self.failed = true;
            add_block(&mut cp.levels, cp.partial_mean.clone(), cp.blocks + 1)?;
            if cp.retain_blocks {
                cp.chain = self
                    .storage
                    .as_mut()
                    .ok_or_else(|| invalid("missing storage"))?
                    .append(cp)?;
            }
            cp.blocks += 1;
            cp.partial.clear();
            cp.partial_mean.fill(0.);
            cp.partial_len = 0;
            self.failed = false;
        }
        Ok(())
    }

    /// Count a completed caller batch. Batch and block boundaries are independent.
    pub fn finish_batch(&mut self) -> Result<()> {
        self.writable()?;
        self.checkpoint.batches = self
            .batches()
            .checked_add(1)
            .ok_or_else(|| invalid("batch overflow"))?;
        Ok(())
    }

    /// Publish a new generation, even for a state-only or partial-block update.
    /// `state` must round-trip through serde_json. Returns the new generation.
    pub fn commit<S: Serialize>(&mut self, state: &S) -> Result<u64> {
        self.writable()?;
        let next = self
            .generation()
            .checked_add(1)
            .ok_or_else(|| invalid("generation overflow"))?;
        let storage = self
            .storage
            .as_mut()
            .ok_or_else(|| invalid("in-memory archive has no checkpoint storage"))?;
        let json = serde_json::to_string(state)?;
        self.failed = true;
        self.checkpoint.state = Some(json);
        self.checkpoint.generation = next;
        let result = storage.publish(&self.checkpoint);
        self.checkpoint.state = None;
        if let Err(error) = result {
            // Do not advertise a generation we have not confirmed as durable.
            // Keep the handle poisoned: a rename may already have succeeded.
            self.checkpoint.generation -= 1;
            return Err(error);
        }
        self.committed = self.blocks();
        self.committed_frames = self.trajectory_len();
        self.failed = false;
        Ok(next)
    }

    /// Current statistics, including any writes not yet committed.
    pub fn statistics(&self, name: &str) -> Result<Statistics> {
        self.statistics_at(name, 0)
    }

    /// At level k, blocks cover 2^k consecutive base blocks. The all-sample
    /// mean is unchanged; block_mean and stderr exclude any incomplete group.
    pub fn statistics_at(&self, name: &str, level: usize) -> Result<Statistics> {
        self.writable()?;
        let cp = &self.checkpoint;
        let moments = cp
            .levels
            .get(level)
            .ok_or_else(|| invalid("unknown blocking level"))?;
        let range = cp.range(name)?;
        let blocks = self.blocks() >> level;
        let samples = self.samples();
        let mean = (samples > 0).then(|| {
            let weight = self.partial_len() as f64 / samples as f64;
            cp.levels[0].mean[range.clone()]
                .iter()
                .zip(&cp.partial_mean[range.clone()])
                .map(|(&a, &b)| weighted_mean(a, b, weight))
                .collect()
        });
        let full = &moments.mean[range.clone()];
        let stderr = (blocks >= 2).then(|| {
            moments.m2[range]
                .iter()
                .map(|v| (v / (blocks - 1) as f64 / blocks as f64).sqrt())
                .collect()
        });
        Ok(Statistics {
            samples,
            blocks,
            mean,
            block_mean: (blocks > 0).then(|| full.to_vec()),
            stderr,
        })
    }

    /// Reread a published block by zero-based index. No uncommitted rows are exposed.
    pub fn read_block(&self, index: u64, name: &str) -> Result<Block> {
        if !self.retains_blocks() {
            return Err(invalid("online mode does not retain blocks"));
        }
        if index >= self.committed {
            return Err(invalid("block outside committed prefix"));
        }
        let range = self.checkpoint.range(name)?;
        let size = self.width * self.block_size();
        let frame = self
            .storage
            .as_ref()
            .ok_or_else(|| invalid("missing storage"))?
            .read(index, size, self.block_size() as u64)?;
        let samples: Vec<_> = frame
            .values
            .chunks_exact(self.width)
            .flat_map(|row| row[range.clone()].iter().copied())
            .collect();
        let mean = means(&samples, range.len());
        let rows = self.block_size() as u64;
        Ok(Block {
            index,
            sample_range: index * rows..(index + 1) * rows,
            generation: frame.generation,
            batches: frame.batches,
            samples,
            mean,
        })
    }
}
