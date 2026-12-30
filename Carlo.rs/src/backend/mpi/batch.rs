use std::ops::{ControlFlow, Range};

use mpi::topology::SimpleCommunicator;
use mpi::traits::*;
use mpi::Count;

use super::ordered::callback;
use super::{MpiBackend, MpiError};
use crate::compute::resident::ResidentBackend;
use crate::compute::{Batch, BatchCheckpoint, ChainBoundaries, CheckpointMode};
use crate::run::agree_result;
use crate::{CarloError, ComputeContext, ComputeError};

mod restore;
mod serialized;

// Shared by checkpoint scatter and result gather. Bound the wire buffer before
// growing it, even when a single serialized value exceeds the window budget.
struct Window {
    bytes: Vec<u8>,
    counts: Vec<Count>,
    offsets: Vec<Count>,
    limit: usize,
}

impl Window {
    fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::new(),
            counts: Vec::new(),
            offsets: Vec::new(),
            limit: limit.min(Count::MAX as usize),
        }
    }
}

impl std::io::Write for Window {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.len() > self.limit - self.bytes.len() {
            let reason = if self.limit == Count::MAX as usize {
                "encoded window exceeds MPI Count"
            } else {
                "encoded window exceeds compute memory budget"
            };
            return Err(std::io::Error::other(reason));
        }
        self.bytes
            .try_reserve(buf.len())
            .map_err(std::io::Error::other)?;
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

// Start at the current cursor, not the original batch origin. Both restore
// and execution use the same agreed, nonzero window size.
fn windows(checkpoint: &BatchCheckpoint, window: usize) -> impl Iterator<Item = Range<u64>> {
    let end = checkpoint.range.end;
    (checkpoint.next..end)
        .step_by(window)
        .map(move |start| start..start + (end - start).min(window as u64))
}

fn compute_error(error: ComputeError) -> CarloError {
    // Application diagnostics also travel in a single MPI broadcast.
    let reason = error.to_string();
    MpiError::Worker(format!("{reason:.4096}")).into()
}

fn agree_checkpoint(
    world: &SimpleCommunicator,
    generation: u64,
    mode: Option<CheckpointMode>,
) -> Result<(), CarloError> {
    let request = [generation, mode.map_or(0, |mode| mode as u64 + 1)];
    let mut expected = request;
    world.process_at_rank(0).broadcast_into(&mut expected[..]);
    let result = if request == expected {
        Ok(())
    } else {
        Err(MpiError::Worker("inconsistent MPI checkpoint generation or mode".into()).into())
    };
    agree_result(world, result)
}

// Compare the actual fingerprint, not a process-dependent hash. Agree on the
// length before the chunk loop so even a malformed request follows one protocol.
fn agree_batch(
    world: &SimpleCommunicator,
    checkpoint: &BatchCheckpoint,
    window: Option<usize>,
) -> Result<(), CarloError> {
    let root = world.process_at_rank(0);
    let header = [
        u64::from(checkpoint.version),
        u64::from(checkpoint.rng_version),
        checkpoint.range.start,
        checkpoint.range.end,
        checkpoint.next,
        checkpoint.fingerprint.len() as u64,
        window.unwrap_or_default() as u64,
    ];
    let mut expected = header;
    root.broadcast_into(&mut expected[..]);
    // agree_result relays Worker messages verbatim, including on the source rank.
    let valid = if header != expected {
        Err(MpiError::Worker("inconsistent MPI batch or window".into()).into())
    } else if window.is_some_and(|n| n == 0 || n > Count::MAX as usize) {
        Err(MpiError::Worker("MPI batch window outside 1..=Count::MAX".into()).into())
    } else {
        Ok(())
    };
    agree_result(world, valid)?;

    let mut bytes = [0u8; 4096];
    let mut matches = true;
    for chunk in checkpoint.fingerprint.as_bytes().chunks(bytes.len()) {
        let part = &mut bytes[..chunk.len()];
        part.copy_from_slice(chunk);
        root.broadcast_into(part);
        matches &= part == chunk;
    }
    let identity = if matches {
        Ok(())
    } else {
        Err(MpiError::Worker("inconsistent MPI batch fingerprint".into()).into())
    };
    agree_result(world, identity)
}

fn commit_window<T>(
    batch: &mut Batch,
    values: Vec<T>,
    commit: &mut impl FnMut(u64, T) -> Result<ControlFlow<()>, ComputeError>,
) -> Result<ControlFlow<()>, CarloError> {
    let mut values = values.into_iter();
    let mut decision = ControlFlow::Continue(());
    batch
        .advance_chain(values.len() as u64, &ChainBoundaries::default(), |id| {
            let value = values
                .next()
                .ok_or(ComputeError::InvalidInput("missing gathered MPI value"))?;
            decision = commit(id, value)?;
            Ok(decision)
        })
        .map_err(compute_error)?;
    Ok(decision)
}

// Publish the accepted prefix even when the next commit failed. Workers never
// replay the root's commit closure or apply an unvalidated cursor.
fn sync_prefix(
    world: &SimpleCommunicator,
    batch: &mut Batch,
    local: Result<ControlFlow<()>, CarloError>,
) -> Result<ControlFlow<()>, CarloError> {
    let checkpoint = batch.checkpoint();
    let stopped = matches!(local, Ok(ControlFlow::Break(())));
    let mut status = [checkpoint.next, u64::from(stopped)];
    world.process_at_rank(0).broadcast_into(&mut status[..]);
    let update = if checkpoint.next != status[0] {
        let mut saved = checkpoint.clone();
        saved.next = status[0];
        Batch::resume(&checkpoint.fingerprint, checkpoint.range.clone(), saved)
            .map(|resumed| *batch = resumed)
            .map_err(compute_error)
    } else {
        Ok(())
    };
    agree_result(world, local.and(update))?;
    Ok(if status[1] != 0 {
        ControlFlow::Break(())
    } else {
        ControlFlow::Continue(())
    })
}

impl MpiBackend {
    /// Collective after ordered delivery. All ranks supply the same generation.
    /// Only the controller supplies the path and committed state.
    pub fn save_logical_batch<S: serde::Serialize + ?Sized>(
        &self,
        path: &std::path::Path,
        batch: &Batch,
        generation: u64,
        state: Option<&S>,
    ) -> Result<(), CarloError> {
        self.runtime.with_world(|world| {
            agree_checkpoint(world, generation, None)?;
            agree_batch(world, batch.checkpoint(), None)?;
            let result = if self.is_controller() {
                callback("checkpoint save", || {
                    let state = state.ok_or_else(|| {
                        MpiError::InvalidTransition("missing controller snapshot".into())
                    })?;
                    batch.save_checkpoint(path, generation, state)
                })
            } else {
                Ok(())
            };
            agree_result(world, result)
        })
    }

    /// Collective equivalent of `Batch::open_checkpoint`. All ranks agree on
    /// the job, generation and mode. Only the controller accesses the path
    /// and receives the application state, including at an empty prefix.
    pub fn open_logical_batch<S: serde::de::DeserializeOwned>(
        &self,
        path: &std::path::Path,
        fingerprint: &str,
        range: Range<u64>,
        generation: u64,
        mode: CheckpointMode,
    ) -> Result<(Batch, Option<S>), CarloError> {
        self.runtime.with_world(|world| {
            agree_checkpoint(world, generation, Some(mode))?;
            let fresh = Batch::new(fingerprint, range.clone()).map_err(compute_error);
            let mut batch = agree_result(world, fresh)?;
            agree_batch(world, batch.checkpoint(), None)?;
            let mut state = None;
            let opened = if self.is_controller() {
                callback("checkpoint open", || {
                    // Retain the controller's first-save guard, not just its cursor.
                    (batch, state) =
                        Batch::open_checkpoint(path, fingerprint, range, generation, mode)?;
                    Ok(ControlFlow::Continue(()))
                })
                .map_err(|error| CarloError::from(MpiError::Worker(error.to_string())))
            } else {
                Ok(ControlFlow::Continue(()))
            };
            let _ = sync_prefix(world, &mut batch, opened)?;
            Ok((batch, state))
        })
    }

    /// Collective required restore. Only the controller receives application state.
    pub fn load_logical_batch<S: serde::de::DeserializeOwned>(
        &self,
        path: &std::path::Path,
        fingerprint: &str,
        range: Range<u64>,
        generation: u64,
    ) -> Result<(Batch, Option<S>), CarloError> {
        self.open_logical_batch(
            path,
            fingerprint,
            range,
            generation,
            CheckpointMode::Required,
        )
    }

    // Collective. Only rank zero reads persistent state; None starts a new job.
    pub fn prepare_logical_batch(
        &self,
        fingerprint: &str,
        range: Range<u64>,
        load: impl FnOnce() -> Result<Option<BatchCheckpoint>, CarloError>,
    ) -> Result<Batch, CarloError> {
        self.runtime.with_world(|world| {
            let fresh = Batch::new(fingerprint, range.clone()).map_err(compute_error);
            let mut batch = agree_result(world, fresh)?;
            agree_batch(world, batch.checkpoint(), None)?;
            let loaded = if self.is_controller() {
                callback("checkpoint load", || {
                    if let Some(saved) = load()? {
                        batch = Batch::resume(fingerprint, range, saved).map_err(compute_error)?;
                    }
                    Ok(ControlFlow::Continue(()))
                })
            } else {
                Ok(ControlFlow::Continue(()))
            };
            let _ = sync_prefix(world, &mut batch, loaded)?;
            Ok(batch)
        })
    }

    /// Collectively report rank-local preparation errors before entering a batch.
    /// Every rank must call this, including ranks with no local work.
    pub fn agree_logical_result(&self, result: Result<(), ComputeError>) -> Result<(), CarloError> {
        self.runtime
            .with_world(|world| agree_result(world, result.map_err(compute_error)))
    }

    // Pass the context from bind_compute_context or bind_slurm_context. The
    // evaluator must finish device work and return one value per ID in order.
    // Only commit may publish effects; it must be atomic on error. No callback
    // may call MPI, including from a different thread.
    pub fn run_logical_batch<T: Equivalence + Copy + Default>(
        &self,
        context: &ComputeContext,
        batch: &mut Batch,
        window: usize,
        mut evaluate: impl FnMut(
            &ComputeContext,
            ResidentBackend,
            Range<u64>,
        ) -> Result<Vec<T>, ComputeError>,
        commit: impl FnMut(u64, T) -> Result<ControlFlow<()>, ComputeError>,
    ) -> Result<ControlFlow<()>, CarloError> {
        self.run_windows(
            context,
            batch,
            window,
            |world, backend, range| {
                self.gather_window(world, range, |shard| {
                    evaluate(context, backend, shard).map_err(compute_error)
                })
            },
            commit,
        )
    }

    /// Like [`Self::run_logical_batch`], but results must round-trip through JSON.
    /// Use the same cursor and window as [`Self::restore_shards`]. Return one
    /// result per ID in order. Only the controller commits, after decoding the
    /// whole window. Its aggregate wire size must fit MPI Count. Neither callback
    /// may call MPI; a failed commit must not publish effects.
    pub fn run_serialized_logical_batch<T: serde::Serialize + serde::de::DeserializeOwned>(
        &self,
        context: &ComputeContext,
        batch: &mut Batch,
        window: usize,
        mut evaluate: impl FnMut(
            &ComputeContext,
            ResidentBackend,
            Range<u64>,
        ) -> Result<Vec<T>, ComputeError>,
        commit: impl FnMut(u64, T) -> Result<ControlFlow<()>, ComputeError>,
    ) -> Result<ControlFlow<()>, CarloError> {
        self.run_windows(
            context,
            batch,
            window,
            |world, backend, range| {
                self.gather_serialized(world, context, range, |shard| {
                    evaluate(context, backend, shard).map_err(compute_error)
                })
            },
            commit,
        )
    }

    fn run_windows<T>(
        &self,
        context: &ComputeContext,
        batch: &mut Batch,
        window: usize,
        mut gather: impl FnMut(
            &SimpleCommunicator,
            ResidentBackend,
            Range<u64>,
        ) -> Result<Option<Vec<T>>, CarloError>,
        mut commit: impl FnMut(u64, T) -> Result<ControlFlow<()>, ComputeError>,
    ) -> Result<ControlFlow<()>, CarloError> {
        self.runtime.with_world(|world| {
            agree_batch(world, batch.checkpoint(), Some(window))?;
            let backend = match context.cuda_ordinal() {
                Some(_) => ResidentBackend::CudaNative,
                None => ResidentBackend::Cpu,
            };
            for range in windows(batch.checkpoint(), window) {
                let len = range.end - range.start;
                let staging = context
                    .reserve::<T>(self.staging_slots(len))
                    .map_err(compute_error);
                let _reservation = agree_result(world, staging)?;
                let output = gather(world, backend, range)?;
                let local = match output {
                    Some(values) => callback("ordered commit", || {
                        commit_window(batch, values, &mut commit)
                    }),
                    None => Ok(ControlFlow::Continue(())),
                };
                if sync_prefix(world, batch, local)?.is_break() {
                    return Ok(ControlFlow::Break(()));
                }
            }
            Ok(ControlFlow::Continue(()))
        })
    }
}
