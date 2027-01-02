use std::ops::Range;

use mpi::datatype::Partition;
use mpi::topology::SimpleCommunicator;
use mpi::traits::*;
use mpi::Count;
use serde::{de::DeserializeOwned, Serialize};

use super::super::ordered::window_shard;
use super::{
    agree_batch, agree_checkpoint, callback, compute_error, windows, MpiBackend, MpiError, Window,
};
use crate::compute::Batch;
use crate::run::agree_result;
use crate::{CarloError, ComputeError};

// Worker messages are relayed verbatim by agree_result, including on the
// originating rank. Keep even application-supplied diagnostics MPI-sized.
fn failure(generation: u64, id: u64, reason: impl std::fmt::Display) -> CarloError {
    let reason = reason.to_string();
    MpiError::Worker(format!(
        "restore generation {generation}, logical ID {id}: {reason:.4096}"
    ))
    .into()
}

fn validate<S>(
    generation: u64,
    pending: Range<u64>,
    rows: &mut [(u64, S)],
) -> Result<(), CarloError> {
    rows.sort_unstable_by_key(|row| row.0);
    let mut previous = None;
    let mut next = pending.start;
    for &(id, _) in rows.iter() {
        if !pending.contains(&id) {
            return Err(failure(generation, id, format!("out of range {pending:?}")));
        }
        if previous == Some(id) {
            return Err(failure(generation, id, "duplicate state"));
        }
        previous = Some(id);
        if id == next {
            next += 1;
        }
    }
    if next != pending.end {
        return Err(failure(generation, next, "missing state"));
    }
    Ok(())
}

// The controller's sorted rows are already in rank order within each window.
// Send a stream of self-delimiting JSON tuples, not a copy of the whole
// checkpoint to every worker. Idle ranks participate with zero bytes.
impl Window {
    fn pack<S: Serialize>(
        generation: u64,
        range: &Range<u64>,
        size: i32,
        rows: &mut impl Iterator<Item = (u64, S)>,
    ) -> Result<Self, CarloError> {
        let mut send = Self::new(Count::MAX as usize);
        let allocation = |e| failure(generation, range.start, e);
        send.counts
            .try_reserve_exact(size as usize)
            .map_err(allocation)?;
        send.offsets
            .try_reserve_exact(size as usize)
            .map_err(allocation)?;
        for rank in 0..size {
            let offset = send.bytes.len();
            for id in window_shard(range, rank, size) {
                callback("restore encode", || {
                    let row = rows
                        .next()
                        .ok_or_else(|| MpiError::Worker("missing state".into()))?;
                    serde_json::to_writer(&mut send, &(generation, row.0, row.1))?;
                    Ok(())
                })
                .map_err(|e| failure(generation, id, e))?;
            }
            send.offsets.push(offset as Count);
            send.counts.push((send.bytes.len() - offset) as Count);
        }
        Ok(send)
    }

    fn scatter<T>(
        &self,
        world: &SimpleCommunicator,
        generation: u64,
        shard: &Range<u64>,
        staged: &mut Vec<(u64, T)>,
    ) -> Result<Vec<u8>, CarloError> {
        let root = world.process_at_rank(0);
        let mut count: Count = 0;
        if world.rank() == 0 {
            root.scatter_into_root(&self.counts[..], &mut count);
        } else {
            root.scatter_into(&mut count);
        }
        let mut bytes = Vec::new();
        let ready = callback("restore receive preparation", || {
            if count < 0 || (count == 0) != shard.is_empty() {
                return Err(MpiError::Worker("invalid receive size".into()).into());
            }
            let allocation = |e| MpiError::Worker(format!("receive allocation: {e}"));
            staged
                .try_reserve((shard.end - shard.start) as usize)
                .map_err(allocation)?;
            // An unallocated Vec<u8> can alias Open MPI's MPI_IN_PLACE even at count zero.
            bytes
                .try_reserve_exact(count.max(1) as usize)
                .map_err(allocation)?;
            bytes.resize(count as usize, 0);
            Ok(())
        });
        agree_result(
            world,
            ready.map_err(|e| failure(generation, shard.start, e)),
        )?;
        if world.rank() == 0 {
            let send = Partition::new(&self.bytes[..], &self.counts[..], &self.offsets[..]);
            root.scatter_varcount_into_root(&send, &mut bytes[..]);
        } else {
            root.scatter_varcount_into(&mut bytes[..]);
        }
        Ok(bytes)
    }
}

impl MpiBackend {
    /// Collectively stage the pending suffix for either logical batch runner.
    /// Only rank zero calls `source`: return (snapshot generation, (ID, state)
    /// pairs) from `open_logical_batch`, or construct fresh states there.
    /// Supply exactly `next..range.end` in any order, even for an empty suffix.
    /// State must round-trip through JSON; each encoded window must fit MPI Count.
    ///
    /// `prepare` validates and builds temporary local state, without publishing
    /// effects. Neither callback may call MPI. Only on collective success use
    /// the returned pairs in ascending ID order in the evaluator, with the same
    /// cursor and window. Redistribute again after a partial stop or layout change.
    pub fn restore_shards<S: Serialize + DeserializeOwned, T>(
        &self,
        batch: &Batch,
        generation: u64,
        window: usize,
        source: impl FnOnce() -> Result<(u64, Vec<(u64, S)>), ComputeError>,
        mut prepare: impl FnMut(u64, S) -> Result<T, ComputeError>,
    ) -> Result<Vec<(u64, T)>, CarloError> {
        self.runtime.with_world(|world| {
            let checkpoint = batch.checkpoint();
            let start = checkpoint.next;
            let request = agree_checkpoint(world, generation, None)
                .and_then(|()| agree_batch(world, checkpoint, Some(window)));
            if let Err(error) = request {
                // All ranks failed; use the controller's generation and cursor
                // even when it was precisely those arguments that disagreed.
                return agree_result(world, Err(failure(generation, start, error)));
            }
            let rows = if self.is_controller() {
                callback("restore source", || source().map_err(compute_error))
                    .map_err(|e| failure(generation, start, e))
                    .and_then(|(saved, mut rows)| {
                        if saved != generation {
                            return Err(failure(
                                generation,
                                start,
                                format!("snapshot generation {saved} mismatch"),
                            ));
                        }
                        validate(generation, start..checkpoint.range.end, &mut rows)?;
                        Ok(rows)
                    })
            } else {
                Ok(Vec::new())
            };
            let mut rows = agree_result(world, rows)?.into_iter();
            let mut staged = Vec::new();
            for range in windows(checkpoint, window) {
                let send = if self.is_controller() {
                    Window::pack(generation, &range, self.size(), &mut rows)
                } else {
                    Ok(Window::new(0))
                };
                let send = agree_result(world, send)?;
                let shard = window_shard(&range, self.rank(), self.size());
                let bytes = send.scatter(world, generation, &shard, &mut staged)?;
                let mut stream =
                    serde_json::Deserializer::from_slice(&bytes).into_iter::<(u64, u64, S)>();
                let local = shard.clone().try_for_each(|id| {
                    callback("restore decode/prepare", || {
                        let (saved, received, state) = stream
                            .next()
                            .transpose()?
                            .ok_or_else(|| MpiError::Worker("missing received state".into()))?;
                        if (saved, received) != (generation, id) {
                            return Err(MpiError::Worker(format!(
                                "unexpected generation {saved}, logical ID {received}"
                            ))
                            .into());
                        }
                        staged.push((id, prepare(id, state).map_err(compute_error)?));
                        Ok(())
                    })
                    .map_err(|e| failure(generation, id, e))
                });
                let local = local.and_then(|()| {
                    if stream.byte_offset() != bytes.len() {
                        return Err(failure(generation, shard.end, "extra received data"));
                    }
                    Ok(())
                });
                agree_result(world, local)?;
            }
            Ok(staged)
        })
    }
}
