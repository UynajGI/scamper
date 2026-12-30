//! Bounded, ordered delivery of independent samples from heterogeneous workers.
//! A slot can own CPU scratch or a resident device executor (e.g. variants of
//! one application enum). Placement and capacity are not checkpoint state.

use std::ops::{ControlFlow, Range};
use std::time::Instant;

use serde::Serialize;

use super::{Batch, ChainBoundaries, ComputeContext, ComputeError};

/// A staged sample can fail independently of its enclosing dispatch.
pub type SampleResult<T> = Result<T, ComputeError>;

/// One contiguous dispatch. Only `range` identifies the logical work.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HybridShard {
    pub slot: usize,
    pub capacity: usize,
    pub range: Range<u64>,
}

/// Compact preview from the current cursor, not a list of all future samples.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HybridPlan {
    pub remaining: Range<u64>,
    /// Maximum samples in flight (sum of all slot capacities).
    pub window: usize,
    pub windows: u64,
    /// Active slots of the next window, in commit order. Full windows repeat
    /// this split; the last one is clipped and omits idle slots.
    pub shards: Vec<HybridShard>,
}

/// Physical work in the most recent run, including speculative dispatches.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SlotStats {
    pub shards: u64,
    /// Actual lengths dispatched, not nominal capacity times dispatch count.
    pub assigned: u64,
    /// Successful sample results, including those later discarded.
    pub evaluated: u64,
    pub committed: u64,
    /// Wall time inside the evaluator, excluding queueing and ordered commit.
    pub elapsed_ns: u128,
}

/// Exclusive reusable worker. No cloning, thread affinity or `Sync` required.
#[derive(Debug)]
pub struct HybridSlot<W> {
    capacity: usize,
    pub worker: W,
    pub stats: SlotStats,
}

impl<W> HybridSlot<W> {
    pub fn new(capacity: usize, worker: W) -> Result<Self, ComputeError> {
        Ok(Self {
            capacity: add_capacity(0, capacity)?,
            worker,
            stats: SlotStats::default(),
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

fn add_capacity(total: usize, capacity: usize) -> Result<usize, ComputeError> {
    if capacity == 0 {
        return Err(ComputeError::InvalidInput("zero hybrid slot capacity"));
    }
    total
        .checked_add(capacity)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(ComputeError::ShapeOverflow)
}

fn take_range(remaining: &mut Range<u64>, capacity: usize) -> Range<u64> {
    let start = remaining.start;
    remaining.start += (remaining.end - start).min(capacity as u64);
    start..remaining.start
}

impl Batch {
    /// Preview a layout before constructing workers. All capacities are checked,
    /// even those beyond the tail of a short or already completed batch.
    pub fn plan_hybrid(&self, capacities: &[usize]) -> Result<HybridPlan, ComputeError> {
        self.hybrid_layout(capacities.iter().copied())
    }

    fn hybrid_layout(
        &self,
        capacities: impl Iterator<Item = usize>,
    ) -> Result<HybridPlan, ComputeError> {
        let checkpoint = self.checkpoint();
        let remaining = checkpoint.next..checkpoint.range.end;
        let mut rest = remaining.clone();
        let mut window = 0;
        let mut shards = Vec::new();
        for (slot, capacity) in capacities.enumerate() {
            window = add_capacity(window, capacity)?;
            if !rest.is_empty() {
                shards.push(HybridShard {
                    slot,
                    capacity,
                    range: take_range(&mut rest, capacity),
                });
            }
        }
        if window == 0 {
            return Err(ComputeError::InvalidInput("no hybrid slots"));
        }
        Ok(HybridPlan {
            windows: (remaining.end - remaining.start).div_ceil(window as u64),
            remaining,
            window,
            shards,
        })
    }

    /// Dispatch one shard per active slot on the context's shared pool. Each
    /// evaluator fills `out[i]` for `shard.range.start + i` and must finish
    /// device work before returning. An unwritten result fails at that ID;
    /// returning `Err` rejects the entire shard at its first ID instead.
    ///
    /// Only `commit` may publish effects; it must be atomic on error. Break
    /// accepts that sample and ignores all later results, including failures.
    /// Slot scratch is speculative and is not rolled back. Use logical IDs for
    /// RNG and resume via [`Batch::resume`] with any valid layout. Stats reset
    /// on entry and remain available on error. The context budgets the staged
    /// result slots; worker scratch and heap payloads are caller-managed.
    pub fn run_hybrid<W: Send, T: Send>(
        &mut self,
        ctx: &ComputeContext,
        slots: &mut [HybridSlot<W>],
        evaluate: impl Fn(&HybridShard, &mut W, &mut [SampleResult<T>]) -> Result<(), ComputeError>
            + Sync
            + Send,
        mut commit: impl FnMut(u64, T) -> Result<ControlFlow<()>, ComputeError>,
    ) -> Result<(), ComputeError> {
        for slot in &mut *slots {
            slot.stats = SlotStats::default();
        }
        let plan = self.hybrid_layout(slots.iter().map(HybridSlot::capacity))?;
        let len = (plan.remaining.end - plan.remaining.start).min(plan.window as u64) as usize;
        let _reservation = ctx.reserve::<SampleResult<T>>(len)?;
        let mut shards = plan.shards;
        let mut staged = Vec::with_capacity(shards.len());
        for shard in &shards {
            let mut out = Vec::new();
            out.try_reserve_exact((shard.range.end - shard.range.start) as usize)
                .map_err(|_| ComputeError::ShapeOverflow)?;
            staged.push(out);
        }

        while !shards.is_empty() {
            let active = shards.len();
            ctx.for_each_pair_mut(
                &mut slots[..active],
                &mut staged[..active],
                |i, slot, out| {
                    let shard = &shards[i];
                    let count = shard.range.end - shard.range.start;
                    out.resize_with(count as usize, || {
                        Err(ComputeError::InvalidInput("missing hybrid sample"))
                    });
                    let start = Instant::now();
                    let result = evaluate(shard, &mut slot.worker, out);
                    slot.stats.elapsed_ns += start.elapsed().as_nanos();
                    slot.stats.shards += 1;
                    slot.stats.assigned += count;
                    match result {
                        Ok(()) => {
                            slot.stats.evaluated += out.iter().filter(|r| r.is_ok()).count() as u64;
                        }
                        Err(error) => out[0] = Err(error),
                    }
                },
            )?;

            for (slot, out) in slots.iter_mut().zip(&mut staged[..active]) {
                let count = out.len() as u64;
                let mut values = out.drain(..);
                let mut stop = false;
                self.advance_chain(count, &ChainBoundaries::default(), |id| {
                    let value = values.next().expect("one staged result per ID")?;
                    let decision = commit(id, value)?;
                    slot.stats.committed += 1;
                    stop = decision.is_break();
                    Ok(decision)
                })?;
                if stop {
                    return Ok(());
                }
            }

            // Remaining work only shrinks, so no new slots or buffers are needed.
            let mut rest = self.checkpoint().next..plan.remaining.end;
            shards.retain_mut(|shard| {
                shard.range = take_range(&mut rest, shard.capacity);
                !shard.range.is_empty()
            });
        }
        Ok(())
    }
}
