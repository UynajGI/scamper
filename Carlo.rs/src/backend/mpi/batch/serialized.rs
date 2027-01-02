use std::ops::Range;

use mpi::datatype::PartitionMut;
use mpi::topology::SimpleCommunicator;
use mpi::traits::*;
use mpi::Count;
use serde::{de::DeserializeOwned, Serialize};

use super::super::ordered::window_shard;
use super::{callback, compute_error, MpiBackend, MpiError, Window};
use crate::compute::MemoryReservation;
use crate::run::agree_result;
use crate::{CarloError, ComputeContext};

fn allocation(error: std::collections::TryReserveError) -> MpiError {
    MpiError::Worker(format!("MPI serialized gather allocation: {error}"))
}

fn codec_error(id: u64, error: serde_json::Error) -> MpiError {
    let reason = error.to_string();
    MpiError::Worker(format!("MPI result for logical ID {id}: {reason:.4096}"))
}

impl Window {
    // Counts are bytes, not IDs. Check the entire partition before any rank
    // enters Gatherv, including offsets for trailing zero-length shards.
    fn prepare_receive(
        &mut self,
        context: &ComputeContext,
        range: &Range<u64>,
        size: i32,
    ) -> Result<MemoryReservation, CarloError> {
        let mut total: Count = 0;
        self.offsets
            .try_reserve_exact(self.counts.len())
            .map_err(allocation)?;
        for (rank, &count) in self.counts.iter().enumerate() {
            let shard = window_shard(range, rank as i32, size);
            if count < 0 || (count == 0) != shard.is_empty() {
                return Err(MpiError::Worker("invalid MPI result byte count".into()).into());
            }
            self.offsets.push(total);
            total = total.checked_add(count).ok_or_else(|| {
                MpiError::Worker("encoded result window exceeds MPI Count".into())
            })?;
        }
        let reservation = context
            .reserve_bytes(total as usize)
            .map_err(compute_error)?;
        self.bytes
            .try_reserve_exact(total as usize)
            .map_err(allocation)?;
        self.bytes.resize(total as usize, 0);
        Ok(reservation)
    }

    fn decode<T: DeserializeOwned>(&self, range: Range<u64>) -> Result<Vec<T>, CarloError> {
        let mut values = Vec::new();
        values
            .try_reserve_exact((range.end - range.start) as usize)
            .map_err(allocation)?;
        let mut stream = serde_json::Deserializer::from_slice(&self.bytes).into_iter::<(u64, T)>();
        for id in range {
            let (received, value) = stream
                .next()
                .ok_or_else(|| MpiError::Worker(format!("missing MPI result for logical ID {id}")))?
                .map_err(|e| codec_error(id, e))?;
            if received != id {
                return Err(MpiError::Worker(format!(
                    "expected MPI logical ID {id}, received {received}"
                ))
                .into());
            }
            values.push(value);
        }
        if stream.byte_offset() != self.bytes.len() {
            return Err(MpiError::Worker("extra MPI result data".into()).into());
        }
        Ok(values)
    }
}

impl MpiBackend {
    pub(super) fn gather_serialized<T: Serialize + DeserializeOwned>(
        &self,
        world: &SimpleCommunicator,
        context: &ComputeContext,
        range: Range<u64>,
        evaluate: impl FnOnce(Range<u64>) -> Result<Vec<T>, CarloError>,
    ) -> Result<Option<Vec<T>>, CarloError> {
        let shard = window_shard(&range, self.rank(), self.size());
        let mut receive = Window::new(Count::MAX as usize);
        let local = callback("shard evaluation/encode", || {
            if self.is_controller() {
                receive
                    .counts
                    .try_reserve_exact(self.size() as usize)
                    .map_err(allocation)?;
                receive.counts.resize(self.size() as usize, 0);
            }
            let values = if shard.is_empty() {
                Vec::new()
            } else {
                evaluate(shard.clone())?
            };
            if values.len() != (shard.end - shard.start) as usize {
                return Err(MpiError::Worker("MPI shard length mismatch".into()).into());
            }
            // Self-delimiting tuples also frame adjacent scalar results.
            let mut send = Window::new(context.memory_limit_bytes() - context.reserved_bytes());
            for (id, value) in shard.zip(values) {
                serde_json::to_writer(&mut send, &(id, value)).map_err(|e| codec_error(id, e))?;
            }
            // Open MPI checks MPI_IN_PLACE even for an idle sender with count zero.
            if send.bytes.is_empty() {
                send.bytes.try_reserve_exact(1).map_err(allocation)?;
            }
            let reservation = context
                .reserve_bytes(send.bytes.len())
                .map_err(compute_error)?;
            Ok((send.bytes, reservation))
        });
        let (send, _send_reservation) = agree_result(world, local)?;
        let count = send.len() as Count; // Window::write caps each sender at Count::MAX.
        let root = world.process_at_rank(0);
        if self.is_controller() {
            root.gather_into_root(&count, &mut receive.counts[..]);
        } else {
            root.gather_into(&count);
        }
        let ready = receive.prepare_receive(context, &range, self.size());
        let _receive_reservation = agree_result(world, ready)?;
        let decoded = if self.is_controller() {
            let mut partition = PartitionMut::new(
                &mut receive.bytes[..],
                &receive.counts[..],
                &receive.offsets[..],
            );
            root.gather_varcount_into_root(&send[..], &mut partition);
            callback("result decode", || receive.decode(range).map(Some))
        } else {
            root.gather_varcount_into(&send[..]);
            Ok(None)
        };
        agree_result(world, decoded)
    }
}
