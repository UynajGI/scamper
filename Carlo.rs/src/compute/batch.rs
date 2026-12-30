//! Ordered CPU delivery. Physical windows are disposable; only the first
//! uncommitted logical ID and its job identity belong in the progress record.

use std::mem::size_of;
use std::ops::{ControlFlow, Range};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{de::DeserializeOwned, Deserialize, Serialize};

use super::random::RngEvent;
use super::{ComputeContext, ComputeError};
use crate::job::resume::checksum;
use crate::CarloError;

/// Save atomically with the application state, including partial measurement
/// bins, pending controls and any continuous RNG state. Not a device snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchCheckpoint {
    pub version: u32,
    pub rng_version: u32,
    pub fingerprint: String,
    pub range: Range<u64>,
    /// All IDs in `range.start..next` have been committed exactly once.
    pub next: u64,
}

/// Byte totals for a full window of independent, equally sized workspaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct WorkerPlan {
    pub workers: usize,
    pub workspace_bytes: usize,
    pub staging_bytes: usize,
}

/// How to open a logical batch and its application snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointMode {
    /// Reject any existing directory entry.
    New,
    /// Restore an existing snapshot; start fresh only if absent.
    Auto,
    /// Require a valid, matching snapshot.
    Required,
}

/// Validated progress for an independent interval or one sequential chain.
/// Deserialized records must pass through [`Batch::resume`] before execution.
#[derive(Debug)]
pub struct Batch(BatchCheckpoint, Option<FirstSave>);

#[derive(Debug)]
struct FirstSave {
    path: PathBuf,
    pending: AtomicBool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot<P, S> {
    generation: u64,
    progress: P,
    state: S,
}

impl Batch {
    const VERSION: u32 = 1;

    /// Return `None` for a fresh batch. Its first save to this same path
    /// publishes without replacement, even if another writer wins the race.
    /// Subsequent saves retain the single-writer contract.
    pub fn open_checkpoint<S: DeserializeOwned>(
        path: &Path,
        fingerprint: &str,
        range: Range<u64>,
        generation: u64,
        mode: CheckpointMode,
    ) -> Result<(Self, Option<S>), CarloError> {
        use std::io::{Error, ErrorKind};

        let io_error = |source| CarloError::IoError {
            path: path.to_owned(),
            source,
        };
        // Do not interpret a dangling symlink or a failed read as absence.
        match std::fs::symlink_metadata(path) {
            Err(e) if e.kind() == ErrorKind::NotFound && mode != CheckpointMode::Required => {
                let mut batch =
                    Self::new(fingerprint, range).map_err(|e| CarloError::InvalidConfig {
                        field: "batch".into(),
                        reason: e.to_string(),
                    })?;
                batch.1 = Some(FirstSave {
                    path: path.to_owned(),
                    pending: AtomicBool::new(true),
                });
                Ok((batch, None))
            }
            Err(e) => Err(io_error(e)),
            Ok(_) if mode == CheckpointMode::New => Err(io_error(ErrorKind::AlreadyExists.into())),
            Ok(metadata) => {
                let metadata = if metadata.is_symlink() {
                    std::fs::metadata(path).map_err(io_error)?
                } else {
                    metadata
                };
                if !metadata.is_file() {
                    return Err(io_error(Error::new(
                        ErrorKind::InvalidInput,
                        "expected a file",
                    )));
                }
                let (batch, state) = Self::load_checkpoint(path, fingerprint, range, generation)?;
                Ok((batch, Some(state)))
            }
        }
    }

    /// Atomically replace a single-writer checkpoint after execution returns.
    /// Supply JSON-roundtrippable state for exactly `range.start..next`:
    /// committed aggregates for independent work; for a chain include model,
    /// continuous RNG, partial bins and pending controls. Exclude staged work.
    /// Use a distinct generation even for state changes at the same cursor.
    /// A directory sync error can occur after publication.
    pub fn save_checkpoint<S: Serialize + ?Sized>(
        &self,
        path: &Path,
        generation: u64,
        state: &S,
    ) -> Result<(), CarloError> {
        let mut bytes = serde_json::to_vec(&Snapshot {
            generation,
            progress: self.checkpoint(),
            state,
        })?;
        // Cover the exact serialized pair, independent of map iteration order.
        let digest = checksum(&bytes);
        bytes.extend_from_slice(&digest.to_le_bytes());
        let first = self
            .1
            .as_ref()
            .filter(|save| save.path == path && save.pending.load(Ordering::Relaxed));
        super::selection::write_atomic(path, &bytes, first.is_some()).map_err(|source| {
            CarloError::IoError {
                path: path.to_owned(),
                source,
            }
        })?;
        if let Some(save) = first {
            save.pending.store(false, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Restore both parts or neither. Supply the expected generation from
    /// outside the file. The checksum detects accidental damage, not forgery.
    /// Validate application-specific invariants before installing the returned
    /// state; this method never mutates live state.
    pub fn load_checkpoint<S: DeserializeOwned>(
        path: &Path,
        fingerprint: &str,
        range: Range<u64>,
        generation: u64,
    ) -> Result<(Self, S), CarloError> {
        let bytes = std::fs::read(path).map_err(|source| CarloError::IoError {
            path: path.to_owned(),
            source,
        })?;
        let (payload, digest) = bytes.split_at(bytes.len().saturating_sub(8));
        if digest != checksum(payload).to_le_bytes() {
            return Err(CarloError::CheckpointCorrupted {
                detail: "batch checkpoint checksum mismatch".into(),
            });
        }
        let saved: Snapshot<BatchCheckpoint, S> = serde_json::from_slice(payload)?;
        if saved.generation != generation {
            return Err(CarloError::CheckpointCorrupted {
                detail: "batch checkpoint generation mismatch".into(),
            });
        }
        let batch = Self::resume(fingerprint, range, saved.progress).map_err(|error| {
            CarloError::CheckpointCorrupted {
                detail: error.to_string(),
            }
        })?;
        Ok((batch, saved.state))
    }

    /// `fingerprint` must identify the logical job (model, parameters, stream
    /// key, algorithm and observation schema), not the worker or window size.
    pub fn new(fingerprint: impl Into<String>, range: Range<u64>) -> Result<Self, ComputeError> {
        let fingerprint = fingerprint.into();
        if fingerprint.trim().is_empty() || range.start > range.end {
            return Err(ComputeError::InvalidInput(
                "invalid batch fingerprint or range",
            ));
        }
        Ok(Self(
            BatchCheckpoint {
                version: Self::VERSION,
                rng_version: RngEvent::VERSION,
                fingerprint,
                next: range.start,
                range,
            },
            None,
        ))
    }

    /// Compare with the *requested* job, not just the record's own bounds.
    /// A completed or empty interval has `next == range.end`.
    pub fn resume(
        fingerprint: &str,
        range: Range<u64>,
        saved: BatchCheckpoint,
    ) -> Result<Self, ComputeError> {
        if saved.version != Self::VERSION || saved.rng_version != RngEvent::VERSION {
            return Err(ComputeError::Unsupported("batch checkpoint or RNG version"));
        }
        if fingerprint.trim().is_empty() || saved.fingerprint != fingerprint || saved.range != range
        {
            return Err(ComputeError::InvalidInput("batch checkpoint job mismatch"));
        }
        if saved.next < range.start || saved.next > range.end {
            return Err(ComputeError::InvalidInput(
                "invalid batch checkpoint cursor",
            ));
        }
        Ok(Self(saved, None))
    }

    /// Available after any return, including failure or an early stop.
    pub fn checkpoint(&self) -> &BatchCheckpoint {
        &self.0
    }

    /// Preview before preparing the workers. Include any nested operator scratch
    /// in `bytes_per_worker`; the result slots are counted separately. Other
    /// users of this context may change the available budget before execution.
    pub fn plan_workers<T>(
        &self,
        ctx: &ComputeContext,
        bytes_per_worker: usize,
    ) -> Result<WorkerPlan, ComputeError> {
        let remaining = self.0.range.end - self.0.next;
        let limit = remaining.min(ctx.threads() as u64) as usize;
        if limit == 0 {
            return Ok(WorkerPlan {
                workers: 0,
                workspace_bytes: 0,
                staging_bytes: 0,
            });
        }
        let slot = size_of::<Result<T, ComputeError>>();
        let bytes = bytes_per_worker
            .checked_add(slot)
            .filter(|_| bytes_per_worker <= isize::MAX as usize)
            .ok_or(ComputeError::ShapeOverflow)?;
        let available = ctx.memory_limit_bytes() - ctx.reserved_bytes();
        let workers = limit.min(available / bytes).min(isize::MAX as usize / slot);
        if workers == 0 {
            return Err(ComputeError::BudgetExceeded {
                requested: bytes,
                available,
            });
        }
        Ok(WorkerPlan {
            workers,
            workspace_bytes: workers * bytes_per_worker,
            staging_bytes: workers * slot,
        })
    }

    /// Evaluate at most `window` IDs at a time, then deliver in ascending order.
    /// `evaluate` is speculative: it must not mutate shared model or measurement
    /// state. Only `commit` may publish effects, and it must leave state intact
    /// on error. Break accepts this item but discards all later staged values.
    /// On either error the cursor points at the first uncommitted ID.
    pub fn run_independent<T: Send>(
        &mut self,
        ctx: &ComputeContext,
        window: usize,
        evaluate: impl Fn(u64) -> Result<T, ComputeError> + Sync + Send,
        commit: impl FnMut(u64, T) -> Result<ControlFlow<()>, ComputeError>,
    ) -> Result<(), ComputeError> {
        self.run_windows(
            ctx,
            window,
            |start, len| ctx.map_indexed(len, |i| evaluate(start + i as u64)),
            commit,
        )
    }

    /// Use one reusable workspace per slot, with the same ordered commit and
    /// retry rules as `run_independent`. Slots can be reassigned on resume;
    /// their state must not determine sample values or random stream identity.
    pub fn run_with_workers<W: Send, T: Send>(
        &mut self,
        ctx: &ComputeContext,
        workers: &mut [W],
        evaluate: impl Fn(u64, &mut W) -> Result<T, ComputeError> + Sync + Send,
        commit: impl FnMut(u64, T) -> Result<ControlFlow<()>, ComputeError>,
    ) -> Result<(), ComputeError> {
        if self.0.next == self.0.range.end {
            return Ok(());
        }
        self.run_windows(
            ctx,
            workers.len(),
            |start, len| {
                ctx.map_indexed_mut(&mut workers[..len], |i, worker| {
                    evaluate(start + i as u64, worker)
                })
            },
            commit,
        )
    }

    fn run_windows<T>(
        &mut self,
        ctx: &ComputeContext,
        window: usize,
        mut evaluate: impl FnMut(u64, usize) -> Vec<Result<T, ComputeError>>,
        mut commit: impl FnMut(u64, T) -> Result<ControlFlow<()>, ComputeError>,
    ) -> Result<(), ComputeError> {
        if window == 0 {
            return Err(ComputeError::InvalidInput("zero batch window"));
        }
        while self.0.next < self.0.range.end {
            let start = self.0.next;
            let len = (self.0.range.end - start).min(window as u64) as usize;
            let _reservation = ctx.reserve::<Result<T, ComputeError>>(len)?;
            let results = evaluate(start, len);
            for result in results {
                let decision = commit(self.0.next, result?)?;
                self.0.next += 1;
                if decision.is_break() {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// Advance one chain serially, returning the actual half-open step interval.
    /// `step(i)` commits the transition from i to i+1, including any observations;
    /// on error it must leave the state at i. Break hands control back immediately
    /// after a successful step (e.g. adaptive stopping). A per-sweep controller
    /// can also set `max_steps` to one. No step at a pending boundary is started.
    pub fn advance_chain(
        &mut self,
        max_steps: u64,
        boundaries: &ChainBoundaries,
        mut step: impl FnMut(u64) -> Result<ControlFlow<()>, ComputeError>,
    ) -> Result<Range<u64>, ComputeError> {
        if max_steps == 0 {
            return Err(ComputeError::InvalidInput("zero chain segment length"));
        }
        let start = self.0.next;
        let end = self
            .0
            .range
            .end
            .min(boundaries.earliest().unwrap_or(u64::MAX));
        if end < start {
            return Err(ComputeError::InvalidInput("missed chain boundary"));
        }
        let limit = start + max_steps.min(end - start);
        while self.0.next < limit {
            let decision = step(self.0.next)?;
            self.0.next += 1;
            if decision.is_break() {
                break;
            }
        }
        Ok(start..self.0.next)
    }
}

/// Pending synchronization points expressed as absolute completed-step counts.
/// `None` means unscheduled. The host must process **all** controls due at the
/// returned cursor before clearing or advancing them, including on recovery.
/// A point at the current cursor yields an empty segment until handled.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChainBoundaries {
    pub thermalization: Option<u64>,
    pub measurement: Option<u64>,
    pub exchange: Option<u64>,
    pub population: Option<u64>,
    pub reduction: Option<u64>,
    pub precision: Option<u64>,
    pub stop: Option<u64>,
    pub checkpoint: Option<u64>,
}

impl ChainBoundaries {
    /// First completed-step count at which control must return to the host.
    pub fn earliest(&self) -> Option<u64> {
        [
            self.thermalization,
            self.measurement,
            self.exchange,
            self.population,
            self.reduction,
            self.precision,
            self.stop,
            self.checkpoint,
        ]
        .into_iter()
        .flatten()
        .min()
    }
}
