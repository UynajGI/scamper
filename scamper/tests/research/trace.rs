use crate::Fallible;
use scamper::carlo_rs::diagnostics::{chains, series};
use scamper::carlo_rs::{
    FromParams, Params, Results, RngPhase, RngStreamKey, Run, RunConfig, RunId, TaskId,
};

pub fn collect<M: FromParams>(
    config: RunConfig,
    params: &Params,
    name: &str,
    energy: fn(&M) -> f64,
) -> Fallible<(Results, Vec<f64>)> {
    let seed = RngStreamKey::new(config.base_seed)
        .with_phase(RngPhase::Initialization)
        .seed();
    let mut run = Run::<M, M::Rng>::new(params, TaskId::new(0), RunId::new(0), &config, seed)?;
    run.try_run(config.thermalization_sweeps)?;
    let mut values = Vec::with_capacity(config.measurement_sweeps as usize);
    for _ in 0..config.measurement_sweeps {
        if run.try_step()? != 1 {
            return Err(format!("missing {name} at sweep {}", run.sweep_count()).into());
        }
        values.push(energy(run.mc()));
    }
    let bins = run
        .context()
        .measurements()
        .observables()
        .get(name)
        .ok_or_else(|| format!("missing {name}"))?
        .rebin_means();
    let blocks = values.chunks_exact(config.binsize);
    if !blocks.remainder().is_empty()
        || blocks.len() != bins.len()
        || blocks.zip(bins).any(|(block, recorded)| {
            let mean = block.iter().sum::<f64>() / block.len() as f64;
            !mean.is_finite() || mean != recorded
        })
    {
        return Err(format!("{name} trace differs from recorded bins").into());
    }
    Ok((run.try_finalize(config.base_seed)?, values))
}

pub fn check(
    solver: &str,
    values: &[Vec<f64>],
    origins: &[chains::Origin<'_>],
    draws: usize,
) -> Fallible<()> {
    let mut min_ess = f64::INFINITY;
    let mut max_drift: f64 = 0.0;
    for row in values {
        let d = series::diagnose(row, None)?;
        min_ess = min_ess.min(d.ess);
        max_drift = max_drift.max(d.drift.abs());
    }
    let d = chains::diagnose_tagged(values, origins)?;
    let discarded: usize = d.trends.iter().map(|t| t.discarded).sum();
    println!(
        "mixing solver={solver} chains={} draws={} discarded={discarded} split_rhat={} folded_rhat={} bulk_ess={} tail_ess={:?} tail_error={:?} min_chain_ess={min_ess} max_abs_drift={max_drift}",
        values.len(), d.used_per_chain, d.split_rhat, d.folded_rhat, d.bulk_ess, d.tail_ess, d.tail_error
    );
    if !(discarded == 0
        && d.used_per_chain == draws
        && d.bulk_ess >= 400.0
        && d.split_rhat <= 1.01
        && d.folded_rhat <= 1.01)
    {
        return Err(format!("{solver} failed chain diagnostics").into());
    }
    Ok(())
}
