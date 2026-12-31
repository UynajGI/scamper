use std::mem::size_of;
use std::ops::ControlFlow;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::hybrid::{HybridPlan, HybridShard, HybridSlot, SlotStats};
use super::{Batch, ChainBoundaries, ComputeContext, ComputeError};

#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetryPolicy {
    FailFast,
    Reassign,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdaptiveReport {
    pub slots: Vec<SlotStats>,
    pub windows: u64,
    pub retries: u64,
    pub failed_slots: Vec<usize>,
    pub committed: u64,
    pub stopped: bool,
}

struct Lane<T> {
    shard: HybridShard,
    rate: Option<f64>,
    credit: f64,
    disabled: bool,
    output: Option<Result<Vec<T>, ComputeError>>,
}

impl<T> Lane<T> {
    fn dispatch<W>(
        &mut self,
        slot: &mut HybridSlot<W>,
        evaluate: &impl Fn(&HybridShard, &mut W) -> Result<Vec<T>, ComputeError>,
    ) {
        let count = self.shard.range.end - self.shard.range.start;
        if count == 0 {
            return;
        }
        let start = Instant::now();
        let result = evaluate(&self.shard, &mut slot.worker);
        let elapsed = start.elapsed().as_nanos();
        slot.stats.elapsed_ns = slot.stats.elapsed_ns.saturating_add(elapsed);
        slot.stats.shards += 1;
        slot.stats.assigned += count;
        self.output = Some(match result {
            Ok(values) if values.len() as u64 == count => {
                slot.stats.evaluated += count;
                let rate = count as f64 / elapsed.max(1) as f64;
                self.rate = Some(self.rate.map_or(rate, |old| (old + rate) * 0.5));
                Ok(values)
            }
            Ok(_) => Err(ComputeError::InvalidInput("adaptive shard length mismatch")),
            Err(error) => Err(error),
        });
    }
}

// Use the time to fill the fastest worker as the dispatch horizon. Filling
// every capacity unconditionally would leave no room for feedback to act.
fn plan<T>(
    lanes: &mut [Lane<T>],
    active: &mut Vec<usize>,
    start: u64,
    limit: usize,
    allow_idle: bool,
) -> usize {
    active.clear();
    active.extend(lanes.iter().filter(|l| !l.disabled).map(|l| l.shard.slot));
    if active.len() > limit {
        // Probe unused workers first, then prefer measured throughput.
        active.sort_unstable_by(|&a, &b| {
            let rate = |i: usize| lanes[i].rate.unwrap_or(f64::INFINITY);
            rate(b).total_cmp(&rate(a)).then(a.cmp(&b))
        });
        active.truncate(limit);
    }
    let fastest = active
        .iter()
        .filter_map(|&i| lanes[i].rate.map(|rate| (rate, lanes[i].shard.capacity)))
        .max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let target = |lane: &Lane<T>| match (fastest, lane.rate) {
        (Some((peak, capacity)), Some(rate)) => (rate / peak) * capacity as f64,
        _ => lane.shard.capacity as f64,
    };
    if allow_idle {
        // A slow device can cost several windows even for one ID. Accumulate
        // fractional work and probe at least once per 16 eligible windows.
        active.retain(|&i| {
            let lane = &mut lanes[i];
            let share = target(lane);
            if share >= 1.0 {
                lane.credit = 0.0;
                return true;
            }
            lane.credit += share.max(1.0 / 16.0);
            if lane.credit < 1.0 {
                return false;
            }
            lane.credit -= 1.0;
            true
        });
    }
    let quota = |lane: &Lane<T>| (target(lane).round() as usize).clamp(1, lane.shard.capacity);

    // Give each selected worker one ID before apportioning the remainder.
    // Only relative weights use floating point, never IDs or window bounds.
    let mut weight: usize = active.iter().map(|&i| quota(&lanes[i]) - 1).sum();
    let mut extra = weight.min(limit - active.len());
    let mut next = start;
    for &i in active.iter() {
        let lane = &mut lanes[i];
        let share = quota(lane) - 1;
        let take = if extra == weight {
            share
        } else {
            ((extra as u128 * share as u128 + (weight / 2) as u128) / weight as u128) as usize
        };
        extra -= take;
        weight -= share;
        let end = next + (1 + take) as u64;
        lane.shard.range = next..end;
        next = end;
    }
    (next - start) as usize
}

impl AdaptiveReport {
    fn quarantine_failures<T>(
        &mut self,
        lanes: &mut [Lane<T>],
        active: &[usize],
        policy: RetryPolicy,
    ) {
        // Quarantine all execution failures before assigning any holes.
        for &i in active {
            let lane = &mut lanes[i];
            if policy == RetryPolicy::Reassign
                && matches!(lane.output, Some(Err(ComputeError::Execution(_))))
            {
                lane.disabled = true;
                self.failed_slots.push(i);
            }
        }
    }
}

impl Batch {
    pub fn run_adaptive<W: Send, T: Send>(
        &mut self,
        ctx: &ComputeContext,
        slots: &mut [HybridSlot<W>],
        policy: RetryPolicy,
        evaluate: impl Fn(&HybridShard, &mut W) -> Result<Vec<T>, ComputeError> + Sync + Send,
        mut commit: impl FnMut(u64, T) -> Result<ControlFlow<()>, ComputeError>,
    ) -> Result<AdaptiveReport, ComputeError> {
        for slot in &mut *slots {
            slot.stats = SlotStats::default();
        }
        let capacities: Vec<_> = slots.iter().map(HybridSlot::capacity).collect();
        let HybridPlan {
            remaining, window, ..
        } = self.plan_hybrid(&capacities)?;
        let mut lanes: Vec<_> = capacities
            .into_iter()
            .enumerate()
            .map(|(slot, capacity)| Lane {
                shard: HybridShard {
                    slot,
                    capacity,
                    range: 0..0,
                },
                rate: None,
                credit: 0.0,
                disabled: false,
                output: None,
            })
            .collect();
        let mut active = Vec::with_capacity(slots.len());
        let mut report = AdaptiveReport {
            slots: Vec::new(),
            windows: 0,
            retries: 0,
            failed_slots: Vec::new(),
            committed: 0,
            stopped: false,
        };
        // Pending values must drop before the reservation on an early exit.
        let mut reservation;
        let mut pending = Vec::with_capacity(slots.len());
        'windows: while self.checkpoint().next < remaining.end {
            let start = self.checkpoint().next;
            let available = ctx.memory_limit_bytes() - ctx.reserved_bytes();
            let budget = available
                .min(isize::MAX as usize)
                .checked_div(size_of::<T>())
                .unwrap_or(window);
            let limit = (remaining.end - start).min(window.min(budget) as u64);
            if limit == 0 {
                return Err(ComputeError::BudgetExceeded {
                    requested: size_of::<T>(),
                    available,
                });
            }
            let allow_idle = remaining.end - start > limit;
            let len = plan(&mut lanes, &mut active, start, limit as usize, allow_idle);
            reservation = ctx.reserve::<T>(len)?;
            let end = start + len as u64;
            report.windows += 1;

            loop {
                ctx.for_each_pair_mut(slots, &mut lanes, |_, slot, lane| {
                    lane.dispatch(slot, &evaluate);
                })?;

                report.quarantine_failures(&mut lanes, &active, policy);
                // Retain successful suffixes and errors in logical order.
                for &i in active.iter().rev() {
                    let lane = &mut lanes[i];
                    let result = lane.output.take().expect("one result per active shard");
                    pending.push((lane.shard.range.start, i, result));
                    lane.shard.range = 0..0;
                }

                while let Some(&(first, _, _)) = pending.last() {
                    if first != self.checkpoint().next {
                        break;
                    }
                    let (_, i, result) = pending.pop().expect("pending shard");
                    if policy == RetryPolicy::Reassign
                        && matches!(result, Err(ComputeError::Execution(_)))
                        && report.failed_slots.len() < slots.len()
                    {
                        report.retries += 1;
                        break;
                    }
                    let values = result?;
                    let count = values.len() as u64;
                    let mut values = values.into_iter();
                    self.advance_chain(count, &ChainBoundaries::default(), |id| {
                        let decision = commit(id, values.next().expect("validated shard length"))?;
                        slots[i].stats.committed += 1;
                        report.stopped = decision.is_break();
                        Ok(decision)
                    })?;
                    if report.stopped {
                        break 'windows;
                    }
                }

                let next = self.checkpoint().next;
                if next == end {
                    break;
                }
                // Only the gap before the next retained shard is free to reuse
                // the window's reservation. A retry may itself span many waves.
                let until = pending.last().map_or(end, |&(first, _, _)| first);
                plan(
                    &mut lanes,
                    &mut active,
                    next,
                    (until - next) as usize,
                    false,
                );
            }
            drop(reservation);
        }
        report.committed = self.checkpoint().next - remaining.start;
        report.slots = slots.iter().map(|slot| slot.stats).collect();
        Ok(report)
    }
}
