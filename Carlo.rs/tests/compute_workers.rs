//! Reusable operator scratch, speculative delivery and logical replay.
use carlo_rs::compute::{
    Batch, ComputeContext, ComputeError, Operator, OperatorRegistry, RngEvent,
};
use carlo_rs::RngStreamKey;
use std::mem::size_of;
use std::ops::ControlFlow::{Break, Continue};

struct SumSquares;

impl Operator for SumSquares {
    type Input = [f64];
    type Output = f64;
    type Scratch = f64;

    fn scratch_len(&self, input: &[f64]) -> Result<usize, ComputeError> {
        if input.is_empty() {
            return Err(ComputeError::InvalidInput("empty vector"));
        }
        Ok(input.len())
    }

    fn execute(
        &self,
        _: &ComputeContext,
        input: &[f64],
        scratch: &mut [f64],
    ) -> Result<f64, ComputeError> {
        assert_eq!(scratch.len(), input.len());
        for (s, x) in scratch.iter_mut().zip(input) {
            *s += x * x;
            if !s.is_finite() {
                return Err(ComputeError::NonFinite("square"));
            }
        }
        Ok(scratch.iter().sum())
    }
}

#[test]
fn prepared_calls_reset_exact_scratch_even_after_partial_failure() {
    let ctx = ComputeContext::cpu(2, 24).unwrap();
    let mut registry = OperatorRegistry::default();
    registry.register("norm2", SumSquares).unwrap();
    assert!(matches!(
        registry.prepare("missing", &ctx, &[1.]),
        Err(ComputeError::Unsupported(_))
    ));
    for direct in [true, false] {
        let mut kernel = if direct {
            ctx.prepare_operator(&SumSquares, &[0.; 3])
        } else {
            registry.prepare("norm2", &ctx, &[0.; 3])
        }
        .unwrap();
        assert_eq!(kernel.plan().scratch_bytes, 24);
        assert_eq!(ctx.reserved_bytes(), 24);
        assert!(matches!(
            ctx.prepare_operator(&SumSquares, &[1.]),
            Err(ComputeError::BudgetExceeded { .. })
        ));
        assert_eq!(kernel.execute(&[1., 2., 3.]), Ok(14.));
        assert_eq!(
            kernel.execute(&[1., f64::NAN]),
            Err(ComputeError::NonFinite("square"))
        );
        assert_eq!(
            kernel.execute(&[]),
            Err(ComputeError::InvalidInput("empty vector"))
        );
        assert!(matches!(
            kernel.execute(&[1.; 4]),
            Err(ComputeError::InvalidInput(_))
        ));
        assert_eq!(kernel.execute(&[3.]), Ok(9.));
        assert_eq!(kernel.execute(&[0.; 3]), Ok(0.));
        assert_eq!(ctx.reserved_bytes(), 24);
    }
    assert_eq!(ctx.reserved_bytes(), 0);
}

fn draws(sample: u64) -> [f64; 2] {
    [0, 1].map(|draw| {
        RngEvent {
            key: RngStreamKey::new(413),
            step: 7,
            sample,
            purpose: 1,
            draw,
        }
        .uniform()
    })
}

#[test]
fn checkpoint_replays_across_workspace_counts_after_break_and_both_failures() {
    let mut batch = Batch::new("norm2/v1", 13..32).unwrap();
    let mut delivered = vec![];
    let bytes = 16 + size_of::<Result<f64, ComputeError>>();
    for (threads, slots, next) in [(4, 3, 15), (2, 2, 18), (4, 4, 20), (1, 1, 32)] {
        let ctx = ComputeContext::cpu(threads, bytes * slots).unwrap();
        let plan = batch.plan_workers::<f64>(&ctx, 16).unwrap();
        assert_eq!(plan.workers, slots);
        assert_eq!(plan.workspace_bytes, slots * 16);
        assert_eq!(plan.staging_bytes + plan.workspace_bytes, bytes * slots);
        let mut workers: Vec<_> = (0..slots)
            .map(|_| ctx.prepare_operator(&SumSquares, &[0.; 2]).unwrap())
            .collect();
        let result = batch.run_with_workers(
            &ctx,
            &mut workers,
            |id, worker| {
                // A failure *after* the stopping sample must not poison the prefix.
                if (slots == 3 && id == 15) || (slots == 2 && id == 18) {
                    worker.execute(&[f64::NAN])
                } else {
                    worker.execute(&draws(id))
                }
            },
            |id, value| {
                if slots == 4 && id == 20 {
                    return Err(ComputeError::Execution("commit".into()));
                }
                delivered.push((id, value));
                Ok(if id == 14 { Break(()) } else { Continue(()) })
            },
        );
        match slots {
            2 => assert_eq!(result, Err(ComputeError::NonFinite("square"))),
            4 => assert_eq!(result, Err(ComputeError::Execution("commit".into()))),
            _ => result.unwrap(),
        }
        assert_eq!(ctx.peak_reserved_bytes(), bytes * slots);
        drop(workers);
        assert_eq!(ctx.reserved_bytes(), 0);
        assert_eq!(batch.checkpoint().next, next);
        let saved = serde_json::to_vec(batch.checkpoint()).unwrap();
        batch = Batch::resume("norm2/v1", 13..32, serde_json::from_slice(&saved).unwrap()).unwrap();
    }
    let reference: Vec<_> = (13..32)
        .map(|id| {
            let [x, y] = draws(id);
            (id, x * x + y * y)
        })
        .collect();
    assert_eq!(delivered, reference);
    assert_eq!(
        batch
            .plan_workers::<f64>(&ComputeContext::serial(), 16)
            .unwrap()
            .workers,
        0
    );
}

#[test]
fn failed_staging_neither_touches_workers_nor_advances_progress() {
    let mut batch = Batch::new("test", 1..4).unwrap();
    let slot = size_of::<Result<u64, ComputeError>>();
    let wide = ComputeContext::cpu(4, 4 * slot).unwrap();
    assert_eq!(batch.plan_workers::<u64>(&wide, 0).unwrap().workers, 3);
    let busy = wide.reserve_bytes(2 * slot).unwrap();
    assert_eq!(batch.plan_workers::<u64>(&wide, 0).unwrap().workers, 2);
    drop(busy);
    let ctx = ComputeContext::cpu(2, slot).unwrap();
    assert_eq!(
        batch.plan_workers::<u64>(&ctx, usize::MAX),
        Err(ComputeError::ShapeOverflow)
    );
    assert!(matches!(
        batch.plan_workers::<u64>(&ctx, 1),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    let mut workers = [0; 2];
    for len in [0, 2] {
        let result = batch.run_with_workers(
            &ctx,
            &mut workers[..len],
            |id, w| {
                *w += 1;
                Ok(id)
            },
            |_, _| Ok(Continue(())),
        );
        assert!(result.is_err());
        assert_eq!(workers, [0; 2]);
        assert_eq!(batch.checkpoint().next, 1);
        assert_eq!(ctx.reserved_bytes(), 0);
    }
}
