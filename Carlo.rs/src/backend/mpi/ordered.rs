use std::ops::Range;

use mpi::datatype::PartitionMut;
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

impl MpiBackend {
    // Collective, including rank zero. Evaluate one contiguous shard in ID order
    // without re-entering MPI. Only rank zero receives the ordered window.
    pub fn map_logical_range<T: Equivalence + Copy + Default>(
        &self,
        range: Range<u64>,
        evaluate: impl FnOnce(Range<u64>) -> Result<Vec<T>, CarloError>,
    ) -> Result<Option<Vec<T>>, CarloError> {
        let _guard = self
            .runtime
            .call_lock
            .lock()
            .expect("MPI backend call lock was poisoned");
        let world = self.runtime.universe.world();
        let root = world.process_at_rank(0);
        let bounds = [range.start, range.end];
        let mut expected = bounds;
        root.broadcast_into(&mut expected[..]);
        let length = range
            .end
            .checked_sub(range.start)
            .filter(|&n| n <= Count::MAX as u64 && bounds == expected)
            .ok_or_else(|| {
                MpiError::InvalidTopology("inconsistent or invalid MPI gather range".into()).into()
            });
        let len = agree_result(&world, length)?;
        if len == 0 {
            return Ok(self.is_controller().then(Vec::new));
        }
        let start = offset(len, self.rank(), self.size());
        let end = offset(len, self.rank() + 1, self.size());
        let mut output = Vec::new();
        let local = if start == end {
            Ok(Vec::new())
        } else {
            evaluate(range.start + start..range.start + end)
        };
        // No rank may enter Gatherv if a peer failed or would send a different count.
        let send = local.and_then(|values| {
            if values.len() != (end - start) as usize {
                return Err(MpiError::InvalidTopology("MPI shard length mismatch".into()).into());
            }
            if self.is_controller() {
                output
                    .try_reserve_exact(len as usize)
                    .map_err(|e| MpiError::Worker(format!("MPI gather allocation: {e}")))?;
            }
            Ok(values)
        });
        let send = agree_result(&world, send)?;
        if !self.is_controller() {
            root.gather_varcount_into(&send[..]);
            return Ok(None);
        }
        output.resize(len as usize, T::default());
        let (counts, displacements): (Vec<Count>, Vec<Count>) = (0..self.size())
            .map(|rank| {
                let start = offset(len, rank, self.size());
                let end = offset(len, rank + 1, self.size());
                ((end - start) as Count, start as Count)
            })
            .unzip();
        let mut receive = PartitionMut::new(&mut output[..], counts, displacements);
        root.gather_varcount_into_root(&send[..], &mut receive);
        Ok(Some(output))
    }
}
