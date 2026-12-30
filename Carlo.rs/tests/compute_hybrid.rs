//! Logical checkpoints must survive changes in placement, window and thread count.
use carlo_rs::compute::dense::{DenseBackend, DenseShape};
use carlo_rs::compute::hybrid::HybridSlot;
use carlo_rs::compute::{Batch, RngEvent};
use carlo_rs::{ComputeContext, ComputeError, RngStreamKey};
use std::ops::ControlFlow::{Break, Continue};

fn input(sample: u64) -> f64 {
    let draw = RngEvent {
        key: RngStreamKey::new(313),
        step: 4,
        sample,
        purpose: 1,
        draw: 0,
    };
    (draw.u64() % 1024) as f64
}

fn replay(second: DenseBackend) {
    let mut batch = Batch::new("dense", 17..36).unwrap();
    let plan = batch.plan_hybrid(&[2, 5]).unwrap();
    assert_eq!((plan.window, plan.windows), (7, 3));
    assert_eq!(plan.shards[0].range, 17..19);
    assert_eq!(plan.shards[1].range, 19..24);
    let mut observed = Vec::new();
    for (threads, capacities, backend) in [(3, [2, 5], second), (1, [3, 1], DenseBackend::Cpu)] {
        let ctx = ComputeContext::cpu(threads, 1 << 18).unwrap();
        let shape = DenseShape {
            rows: 1,
            inner: 2,
            cols: 1,
        };
        let mut slots: Vec<_> = capacities
            .into_iter()
            .zip([DenseBackend::Cpu, backend])
            .map(|(cap, target)| {
                HybridSlot::new(cap, ctx.prepare_dense(target, shape, &[2., -1.]).unwrap()).unwrap()
            })
            .collect();
        let resident = ctx.reserved_bytes();
        batch
            .run_hybrid(
                &ctx,
                &mut slots,
                |shard, matrix, results| {
                    for (id, out) in shard.range.clone().zip(results) {
                        *out = matrix.apply(&[input(id), id as f64]).map(|v| v[0]);
                    }
                    Ok(())
                },
                |id, value| {
                    observed.push((id, value));
                    Ok(if id == 20 { Break(()) } else { Continue(()) })
                },
            )
            .unwrap();
        if threads == 3 {
            assert_eq!(batch.checkpoint().next, 21);
            assert_eq!(slots[1].stats.evaluated, 5);
            assert_eq!(slots[1].stats.committed, 2);
            let bytes = serde_json::to_vec(batch.checkpoint()).unwrap();
            batch =
                Batch::resume("dense", 17..36, serde_json::from_slice(&bytes).unwrap()).unwrap();
        } else {
            assert_eq!(batch.checkpoint().next, 36);
            assert_eq!((slots[0].stats.assigned, slots[1].stats.assigned), (12, 3));
            assert_eq!(batch.plan_hybrid(&capacities).unwrap().windows, 0);
        }
        assert_eq!(ctx.reserved_bytes(), resident);
        drop(slots);
        assert_eq!(ctx.reserved_bytes(), 0);
    }
    assert_eq!(
        observed,
        (17..36)
            .map(|id| (id, 2. * input(id) - id as f64))
            .collect::<Vec<_>>()
    );
}

#[test]
fn cpu_workers_replay_with_new_layout() {
    replay(DenseBackend::Cpu);
}

#[cfg(feature = "gpu-wgpu")]
#[test]
#[ignore = "requires VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json"]
fn cpu_and_lavapipe_share_one_ordered_cursor() {
    replay(DenseBackend::VulkanSoftware);
}

#[test]
fn slot_errors_and_rejected_commit_leave_first_unpublished_id() {
    let mut batch = Batch::new("partial", 5..15).unwrap();
    let mut slots = [
        HybridSlot::new(2, ()).unwrap(),
        HybridSlot::new(3, ()).unwrap(),
    ];
    let ctx = ComputeContext::cpu(3, 4096).unwrap();
    for (attempt, next) in [(0, 8), (1, 10), (2, 11)] {
        let err = batch
            .run_hybrid(
                &ctx,
                &mut slots,
                |shard, _, out| {
                    if attempt == 1 && shard.slot == 1 {
                        return Err(ComputeError::InvalidInput("shard"));
                    }
                    for (id, result) in shard.range.clone().zip(out) {
                        if id != 8 || attempt != 0 {
                            *result = Ok(id);
                        }
                    }
                    Ok(())
                },
                |id, result| {
                    assert_eq!(result, id);
                    if attempt == 2 && id == 11 {
                        return Err(ComputeError::InvalidInput("commit"));
                    }
                    Ok(Continue(()))
                },
            )
            .unwrap_err();
        assert!(matches!(err, ComputeError::InvalidInput(_)));
        assert_eq!(batch.checkpoint().next, next);
        assert_eq!(slots[0].stats.committed, [2, 2, 1][attempt]);
        assert_eq!(ctx.reserved_bytes(), 0);
    }
}

#[test]
fn hybrid_validates_idle_slots_and_reserves_only_the_tail() {
    let mut batch = Batch::new("tail", u64::MAX - 1..u64::MAX).unwrap();
    for bad in [&[][..], &[1, 0], &[isize::MAX as usize, 1]] {
        assert!(batch.plan_hybrid(bad).is_err());
    }
    let bytes = size_of::<Result<u64, ComputeError>>();
    let ctx = ComputeContext::cpu(1, bytes).unwrap();
    let mut slots = [HybridSlot::new(9, ()).unwrap()];
    let hold = ctx.reserve_bytes(1).unwrap();
    let run = |batch: &mut Batch, slots: &mut [HybridSlot<()>]| {
        batch.run_hybrid(
            &ctx,
            slots,
            |s, _, out| {
                assert_eq!(out.len(), 1);
                out[0] = Ok(s.range.start);
                Ok(())
            },
            |id, x| {
                assert_eq!(id, x);
                Ok(Continue(()))
            },
        )
    };
    assert!(matches!(
        run(&mut batch, &mut slots),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert_eq!(slots[0].stats.assigned, 0);
    drop(hold);
    run(&mut batch, &mut slots).unwrap();
    assert_eq!(batch.checkpoint().next, u64::MAX);
    assert_eq!(ctx.reserved_bytes(), 0);
}
