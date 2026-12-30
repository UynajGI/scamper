//! Shards may change owners. IDs, RNG draws and the published prefix may not.
use carlo_rs::compute::{
    adaptive::RetryPolicy::{FailFast, Reassign},
    fleet::{DevicePool, DeviceSpec},
    hybrid::HybridSlot,
    resident::ResidentBackend,
    Batch, ComputeContext, ComputeError, RngEvent,
};
use carlo_rs::RngStreamKey;
use std::ops::ControlFlow::{Break, Continue};

fn cpu(capacity: usize, memory_limit_bytes: usize) -> DeviceSpec {
    DeviceSpec::Cpu {
        capacity,
        memory_limit_bytes,
    }
}
fn gpu(ordinal: usize) -> DeviceSpec {
    DeviceSpec::CudaNative {
        ordinal,
        capacity: 3,
        memory_limit_bytes: 32 << 20,
    }
}
fn draw(sample: u64) -> u64 {
    RngEvent {
        key: RngStreamKey::new(73),
        step: 5,
        sample,
        purpose: 1,
        draw: 7,
    }
    .u64()
}

#[test]
fn repeated_cpu_lanes_have_private_limits_and_charge_all_ancestors() {
    let ctx = ComputeContext::cpu(3, 128).unwrap();
    for bad in [
        vec![],
        vec![cpu(0, 1)],
        vec![cpu(1, 0)],
        vec![gpu(0), gpu(0)],
        vec![cpu(isize::MAX as usize, 1), cpu(1, 2)],
    ] {
        assert!(DevicePool::new(&ctx, &bad).is_err());
    }
    let pool = DevicePool::new(&ctx, &[cpu(2, 96); 2]).unwrap();
    let lanes: Vec<_> = pool.lanes().map(|(_, c)| c).collect();
    let nested = DevicePool::new(lanes[1], &[cpu(1, 80)]).unwrap();
    let (_, leaf) = nested.lanes().next().unwrap();
    let hold = lanes[0].reserve_bytes(96).unwrap();
    assert!(lanes[0].reserve_bytes(1).is_err());
    assert!(matches!(
        leaf.reserve_bytes(33),
        Err(ComputeError::BudgetExceeded { available: 32, .. })
    ));
    assert_eq!((leaf.reserved_bytes(), lanes[1].reserved_bytes()), (0, 0));
    let end = leaf.reserve_bytes(32).unwrap();
    assert_eq!(ctx.reserved_bytes(), 128);
    drop(hold);
    assert_eq!(ctx.reserved_bytes(), 32);
    assert!(leaf.reserve_bytes(49).is_err());
    drop(end);
    assert_eq!(ctx.reserved_bytes(), 0);
    assert_eq!(ctx.peak_reserved_bytes(), 128);
}

#[test]
fn quarantine_multiple_holes_retain_suffix_then_resume_on_one_lane() {
    let range = u64::MAX - 37..u64::MAX;
    let base = range.start;
    let mut batch = Batch::new("fleet", range.clone()).unwrap();
    let ctx = ComputeContext::cpu(4, 1024).unwrap();
    let mut slots: Vec<_> = [6, 2, 4, 1]
        .map(|n| HybridSlot::new(n, Vec::new()).unwrap())
        .into();
    let mut values = Vec::new();
    let report = batch
        .run_adaptive(
            &ctx,
            &mut slots,
            Reassign,
            |shard, ids| {
                assert!(shard.range.end - shard.range.start <= shard.capacity as u64);
                ids.extend(shard.range.clone());
                if shard.slot % 2 == 0 {
                    return Err(ComputeError::Execution("discard entire shard".into()));
                }
                Ok(shard.range.clone().map(draw).collect())
            },
            |id, x| {
                values.push((id, x));
                Ok(if id == base + 14 {
                    Break(())
                } else {
                    Continue(())
                })
            },
        )
        .unwrap();
    assert_eq!(report.failed_slots, [0, 2]);
    assert_eq!(
        (report.retries, report.committed, report.stopped),
        (2, 15, true)
    );
    assert!(report.windows >= 2);
    assert_eq!(report.slots.iter().map(|s| s.committed).sum::<u64>(), 15);
    for i in [0, 2] {
        assert_eq!((report.slots[i].shards, report.slots[i].committed), (1, 0));
    }
    for suffix in [6, 7, 12] {
        assert_eq!(
            slots
                .iter()
                .flat_map(|s| &s.worker)
                .filter(|&&id| id == base + suffix)
                .count(),
            1
        );
    }
    let checkpoint =
        serde_json::from_slice(&serde_json::to_vec(batch.checkpoint()).unwrap()).unwrap();
    let mut batch = Batch::resume("fleet", range.clone(), checkpoint).unwrap();
    let small = ComputeContext::cpu(1, 16).unwrap();
    let report = batch
        .run_adaptive(
            &small,
            &mut [HybridSlot::new(7, ()).unwrap()],
            FailFast,
            |s, _| Ok(s.range.clone().map(draw).collect()),
            |id, x| {
                values.push((id, x));
                Ok(Continue(()))
            },
        )
        .unwrap();
    assert_eq!(
        (report.committed, report.windows, report.stopped),
        (22, 11, false)
    );
    assert_eq!(values, range.map(|i| (i, draw(i))).collect::<Vec<_>>());
    assert_eq!((small.reserved_bytes(), ctx.reserved_bytes()), (0, 0));
}

#[test]
fn invalid_length_bad_input_and_publication_failures_never_retry() {
    let ctx = ComputeContext::cpu(2, 4096).unwrap();
    for mode in 0..5 {
        let mut batch = Batch::new("errors", 7..16).unwrap();
        let mut slots = [
            HybridSlot::new(2, ()).unwrap(),
            HybridSlot::new(3, ()).unwrap(),
        ];
        let mut published = vec![];
        let e = batch
            .run_adaptive(
                &ctx,
                &mut slots,
                if mode == 2 { FailFast } else { Reassign },
                |s, _| match (mode, s.slot) {
                    (0, 1) => Ok(vec![]),
                    (1, 1) => Err(ComputeError::NonFinite("bad input")),
                    (2, 1) | (4, _) => Err(ComputeError::Execution("unavailable".into())),
                    _ => Ok(s.range.clone().collect()),
                },
                |id, x| {
                    if mode == 3 && id == 10 {
                        return Err(ComputeError::Execution("publication".into()));
                    }
                    published.push(x);
                    Ok(Continue(()))
                },
            )
            .unwrap_err();
        let next = [9, 9, 9, 10, 7][mode];
        assert_eq!(batch.checkpoint().next, next);
        assert_eq!(published, (7..next).collect::<Vec<_>>());
        assert!(slots.iter().all(|s| s.stats.shards == 1));
        assert_eq!(ctx.reserved_bytes(), 0);
        assert!(match mode {
            0 => matches!(e, ComputeError::InvalidInput(_)),
            1 => matches!(e, ComputeError::NonFinite(_)),
            _ => matches!(e, ComputeError::Execution(_)),
        });
    }
}

fn products(specs: &[DeviceSpec]) {
    let host = ComputeContext::cpu(3, 128 << 20).unwrap();
    let pool = DevicePool::new(&host, specs).unwrap();
    let (empty, report) = pool
        .map::<usize>(0, FailFast, |_, _, _| unreachable!())
        .unwrap();
    assert!(empty.is_empty());
    assert_eq!(report.windows, 0);
    let (values, report) = pool
        .map(13, FailFast, |ctx, backend, range| {
            let mut session = ctx.resident(backend, 16)?;
            if backend == ResidentBackend::CudaNative {
                assert!(session
                    .name()
                    .contains(&format!("visible {}", ctx.cuda_ordinal().unwrap())));
            } else {
                assert_eq!(ctx.cuda_ordinal(), None);
            }
            let a = session.allocate(2)?;
            let b = session.allocate(2)?;
            let out = session.allocate(1)?;
            session.upload(b, &[3., -2.])?;
            range
                .map(|i| {
                    session.upload(a, &[i as f64, 1.])?;
                    session.dot(out, a, b)?;
                    Ok(session.download(out)?[0])
                })
                .collect()
        })
        .unwrap();
    assert_eq!(
        values,
        (0..13).map(|i| 3. * i as f64 - 2.).collect::<Vec<_>>()
    );
    assert_eq!((report.committed, report.retries), (13, 0));
    assert!(report
        .slots
        .iter()
        .all(|s| s.committed > 0 && s.evaluated == s.committed));
    assert_eq!(host.reserved_bytes(), 0);
}
#[test]
fn repeated_cpu_targets_publish_in_input_order() {
    products(&[cpu(4, 4096), cpu(2, 4096)]);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires two explicitly selected idle GPUs"]
fn fleet_dual_device() {
    let host = ComputeContext::serial()
        .with_cuda_device(0, 32 << 20)
        .unwrap();
    assert!(DevicePool::new(&host, &[gpu(1)]).is_err());
    assert!(DevicePool::new(&ComputeContext::serial(), &[gpu(2)]).is_err());
    products(&[gpu(1), cpu(3, 4096), gpu(0)]);
    // A tighter explicit binding shares live reservations with its parent.
    let parent = ComputeContext::cpu(1, 4096).unwrap();
    let bound = parent.with_cuda_device(1, 256).unwrap();
    let pool = DevicePool::new(&bound, &[gpu(1)]).unwrap();
    let held = parent.reserve_bytes(512).unwrap();
    assert!(matches!(
        pool.map::<usize>(1, Reassign, |_, _, r| Ok(r.collect())),
        Err(ComputeError::BudgetExceeded { available: 0, .. })
    ));
    drop(held);
    assert_eq!(
        pool.map(1, FailFast, |_, _, r| Ok(r.collect())).unwrap().0,
        [0]
    );
}

#[test]
fn throughput_feedback_reduces_slow_lane_work_without_losing_ids() {
    let host = ComputeContext::cpu(2, 1 << 20).unwrap();
    let pool = DevicePool::new(&host, &[cpu(4, 512), cpu(4, 1024)]).unwrap();
    let (out, report) = pool
        .map(192, FailFast, |ctx, _, ids| {
            if ctx.memory_limit_bytes() == 512 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Ok(ids.collect())
        })
        .unwrap();
    assert_eq!(out, (0..192).collect::<Vec<_>>());
    assert!(report.slots[0].committed < report.slots[1].committed);
    assert!(report.slots[0].shards >= 2);
    assert_eq!(report.slots.iter().map(|s| s.assigned).sum::<u64>(), 192);
}
