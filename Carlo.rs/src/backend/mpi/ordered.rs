use std::ops::Range;
use std::panic::{catch_unwind, AssertUnwindSafe};

use mpi::datatype::PartitionMut;
use mpi::topology::SimpleCommunicator;
use mpi::traits::*;
use mpi::Count;

use super::{MpiBackend, MpiError};
use crate::run::agree_result;
use crate::CarloError;

// Prefix length of `rank` balanced shards. Both terms together are at most len.
fn offset(len: u64, rank: i32, size: i32) -> u64 {
    let rank = rank as u64;
    let size = size as u64;
    rank * (len / size) + rank.min(len % size)
}

// Every window rebalances independently, including a short final window.
pub(super) fn window_shard(range: &Range<u64>, rank: i32, size: i32) -> Range<u64> {
    let len = range.end - range.start;
    range.start + offset(len, rank, size)..range.start + offset(len, rank + 1, size)
}

// No MPI inside the callback. An unwind must not strand peers in a collective.
pub(super) fn callback<T>(
    phase: &str,
    call: impl FnOnce() -> Result<T, CarloError>,
) -> Result<T, CarloError> {
    catch_unwind(AssertUnwindSafe(call))
        .map_err(|_| MpiError::Worker(format!("MPI {phase} panicked")))?
}

impl MpiBackend {
    // Collective, including rank zero. Evaluate one contiguous shard in ID order
    // without re-entering MPI. Only rank zero receives the ordered window.
    pub fn map_logical_range<T: Equivalence + Copy + Default>(
        &self,
        range: Range<u64>,
        evaluate: impl FnOnce(Range<u64>) -> Result<Vec<T>, CarloError>,
    ) -> Result<Option<Vec<T>>, CarloError> {
        self.runtime.with_world(|world| {
            let bounds = [range.start, range.end];
            let mut expected = bounds;
            world.process_at_rank(0).broadcast_into(&mut expected[..]);
            let length = range
                .end
                .checked_sub(range.start)
                .filter(|&n| n <= Count::MAX as u64 && bounds == expected)
                .ok_or_else(|| {
                    MpiError::InvalidTopology("inconsistent or invalid MPI gather range".into())
                        .into()
                });
            let len = agree_result(world, length)?;
            if len == 0 {
                return Ok(self.is_controller().then(Vec::new));
            }
            self.gather_window(world, range, evaluate)
        })
    }

    pub(super) fn staging_slots(&self, len: u64) -> usize {
        let local =
            offset(len, self.rank() + 1, self.size()) - offset(len, self.rank(), self.size());
        // The controller also receives the whole window while its shard is live.
        (local + if self.is_controller() { len } else { 0 }) as usize
    }

    // Caller holds the runtime lock and has agreed on a nonempty, Count-sized window.
    pub(super) fn gather_window<T: Equivalence + Copy + Default>(
        &self,
        world: &SimpleCommunicator,
        range: Range<u64>,
        evaluate: impl FnOnce(Range<u64>) -> Result<Vec<T>, CarloError>,
    ) -> Result<Option<Vec<T>>, CarloError> {
        let len = range.end - range.start;
        let shard = window_shard(&range, self.rank(), self.size());
        let local_len = (shard.end - shard.start) as usize;
        let mut output = Vec::new();
        let mut counts = Vec::new();
        let mut displacements = Vec::new();
        let local = callback("shard evaluation", || {
            let allocation = |e| MpiError::Worker(format!("MPI gather allocation: {e}"));
            let values = if shard.is_empty() {
                // For byte-sized types an unallocated buffer can alias MPI_IN_PLACE.
                let mut empty = Vec::new();
                empty.try_reserve_exact(1).map_err(allocation)?;
                empty
            } else {
                evaluate(shard)?
            };
            if values.len() != local_len {
                return Err(MpiError::InvalidTopology("MPI shard length mismatch".into()).into());
            }
            if self.is_controller() {
                output.try_reserve_exact(len as usize).map_err(allocation)?;
                counts
                    .try_reserve_exact(self.size() as usize)
                    .map_err(allocation)?;
                displacements
                    .try_reserve_exact(self.size() as usize)
                    .map_err(allocation)?;
                output.resize(len as usize, T::default());
                for rank in 0..self.size() {
                    let start = offset(len, rank, self.size());
                    let end = offset(len, rank + 1, self.size());
                    counts.push((end - start) as Count);
                    displacements.push(start as Count);
                }
            }
            Ok(values)
        });
        // Even idle ranks participate. Finish all fallible work before Gatherv.
        let send = agree_result(world, local)?;
        let root = world.process_at_rank(0);
        if !self.is_controller() {
            root.gather_varcount_into(&send[..]);
            return Ok(None);
        }
        let mut receive = PartitionMut::new(&mut output[..], counts, displacements);
        root.gather_varcount_into_root(&send[..], &mut receive);
        Ok(Some(output))
    }
}
