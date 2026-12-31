use crate::thermal::{chain::Chain, text, Outcome, Plan, Sample, Sampling};
use carlo_rs::{Context, MonteCarlo, RngPhase, RngStreamKey, Run, RunConfig, RunId, TaskId};
use rand_xoshiro::Xoshiro256PlusPlus as Rng;

struct Walker<'a> {
    chain: Chain,
    plan: &'a Plan,
    integration_rng: Rng,
    updates: (u64, u64),
    sample: Option<Outcome<Sample>>,
}

impl MonteCarlo for Walker<'_> {
    type Rng = Rng;
    fn sweep(&mut self, ctx: &mut Context<Rng>) {
        self.updates = self.chain.sweep(&mut ctx.rng);
    }
    fn measure(&mut self, _ctx: &mut Context<Rng>) {
        self.sample = Some(self.chain.measure(self.plan, &mut self.integration_rng));
    }
}

pub(in crate::thermal) fn production(
    plan: &Plan,
    sampling: Sampling,
    count: usize,
) -> Outcome<impl Iterator<Item = Outcome<(u64, u64, Sample)>> + '_> {
    let key = RngStreamKey::new(sampling.seed);
    let mut rng: Rng = key.seeded();
    let walker = Walker {
        chain: Chain::new(plan, &mut rng)?,
        plan,
        integration_rng: key.with_phase(RngPhase::Measurement).seeded(),
        updates: (0, 0),
        sample: None,
    };
    let config = RunConfig {
        thermalization_sweeps: sampling.warmup as u64,
        measurement_sweeps: count as u64,
        binsize: sampling.bin_size,
        base_seed: sampling.seed,
        ..RunConfig::default()
    };
    let ctx = Context::new_with_binsize(rng, config.thermalization_sweeps, config.binsize);
    let mut run = Run::from_parts(ctx, walker, TaskId::new(0), RunId::new(0), config);
    run.try_run(sampling.warmup as u64).map_err(text)?;

    Ok((0..count).map(move |index| {
        let sweep = sampling.warmup + index + 1;
        run.try_step().map_err(text)?;
        let (accepted, proposed) = run.mc().updates;
        let sample = run
            .mc_mut()
            .sample
            .take()
            .ok_or("missing Carlo measurement")?
            .map_err(|reason| format!("sweep {sweep}: {reason}"))?;
        Ok((accepted, proposed, sample))
    }))
}
