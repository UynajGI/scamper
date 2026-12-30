use carlo_rs::compute::{
    Batch, ComputeContext, ComputeError, Operator, OperatorRegistry, RngEvent,
};
use carlo_rs::RngStreamKey;
use std::ops::ControlFlow;

struct QuarticWeight {
    coupling: f64,
    draws: usize,
}

impl Operator for QuarticWeight {
    type Input = RngEvent;
    type Output = f64;
    type Scratch = f64;

    fn scratch_len(&self, _: &RngEvent) -> Result<usize, ComputeError> {
        if self.draws == 0 || !self.coupling.is_finite() || self.coupling < 0.0 {
            return Err(ComputeError::InvalidInput(
                "invalid quartic reweighting parameters",
            ));
        }
        Ok(self.draws)
    }

    fn execute(
        &self,
        ctx: &ComputeContext,
        event: &RngEvent,
        weights: &mut [f64],
    ) -> Result<f64, ComputeError> {
        for (draw, weight) in weights.iter_mut().enumerate() {
            let x = RngEvent {
                draw: draw as u64,
                ..*event
            }
            .normal();
            *weight = (-self.coupling * x.powi(4)).exp();
        }
        Ok(ctx.sum(weights)? / weights.len() as f64)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let threads = std::env::args()
        .nth(1)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(1);
    let ctx = ComputeContext::cpu(threads, 64 << 20)?;
    let mut registry = OperatorRegistry::default();
    registry.register(
        "quartic",
        QuarticWeight {
            coupling: 0.25,
            draws: 1024,
        },
    )?;
    let mut batch = Batch::new("quartic/v1/0.25/1024/4701", 0..128)?;
    let event = RngEvent {
        key: RngStreamKey::new(4701),
        step: 0,
        sample: 0,
        purpose: 1,
        draw: 0,
    };
    let scratch = registry.plan("quartic", &ctx, &event)?.scratch_bytes;
    let plan = batch.plan_workers::<f64>(&ctx, scratch)?;
    let mut workers = (0..plan.workers)
        .map(|_| registry.prepare("quartic", &ctx, &event))
        .collect::<Result<Vec<_>, _>>()?;
    let mut bins = Vec::new();
    batch.run_with_workers(
        &ctx,
        &mut workers,
        |sample, worker| worker.execute(&RngEvent { sample, ..event }),
        |_, value| {
            bins.push(value);
            Ok(ControlFlow::Continue(()))
        },
    )?;
    let estimate = carlo_rs::Estimate::from_bins(&bins);
    println!("Z(0.25)/Z(0) = {estimate:?}");
    Ok(())
}
