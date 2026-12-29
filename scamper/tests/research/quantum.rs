use crate::{Fallible, BETA, EDGES, J, SITES};
use scamper::carlo_rs::{Estimate, FromParams, Params, RngPhase, RngStreamKey, RunConfig};
use scamper::qmc_rs::lattice::sse::SseTfim;

pub const SLICES: usize = 64;

fn check_total(energy: f64, order: f64, bonds: usize) -> Fallible<()> {
    let expected = -order / BETA + J * bonds as f64;
    if !(0.0..=SLICES as f64).contains(&order)
        || (energy - expected).abs() > 1e-12
        || !energy.is_finite()
    {
        return Err(format!(
            "SseEnergy={energy}, SseOrder={order}, bonds={bonds}, expected={expected}"
        )
        .into());
    }
    Ok(())
}

pub fn run(config: RunConfig) -> Fallible<(Estimate, Vec<f64>)> {
    let mut params = Params::new();
    params.set("topology", "chain");
    params.set("L", SITES);
    params.set("pbc", true);
    params.set("beta", BETA);
    params.set("J", J);
    params.set("h", 0.0);
    params.set("slices", SLICES);

    let seed = config.base_seed;
    let mut rng = RngStreamKey::new(seed)
        .with_phase(RngPhase::Initialization)
        .seeded();
    let initial = SseTfim::from_params(&params, &mut rng)?;
    let sampler = initial.sampler();
    let model = sampler.model();
    let edges = model.graph().edges();
    if model.sites() != SITES
        || edges.len() != EDGES.len()
        || !EDGES.iter().all(|&(a, b)| {
            edges
                .iter()
                .any(|e| (e.source, e.target) == (a, b) || (e.source, e.target) == (b, a))
        })
    {
        return Err(format!("unexpected SSE ring: {edges:?}, expected {EDGES:?}").into());
    }
    let energy = sampler.energy();
    check_total(energy, 0.0, EDGES.len())?;
    if check_total(energy, 0.0, EDGES.len() - 1).is_ok()
        || check_total(energy / SITES as f64, 0.0, EDGES.len()).is_ok()
    {
        return Err("SSE accepted a missing bond or per-site energy as total".into());
    }
    println!(
        "SSE seed={seed} phase=Initialization sigma_z=±1 initial_order={} initial_abs_mz={} initial_zz={} slices={} sweep=diagonal+cluster",
        sampler.order(), sampler.abs_magnetization_z(), sampler.nearest_neighbor_z(), model.slices()
    );

    let (results, values) =
        crate::trace::collect::<SseTfim>(config, &params, "SseEnergy", |mc| mc.sampler().energy())?;
    let energy = results.get("SseEnergy").ok_or("missing SseEnergy")?;
    let order = results.get("SseOrder").ok_or("missing SseOrder")?;
    check_total(energy.mean, order.mean, EDGES.len())?;
    if energy.n_bins == 0
        || energy.n_bins != order.n_bins
        || !energy.stderr.is_finite()
        || !order.stderr.is_finite()
    {
        return Err(format!("invalid SSE estimates: {energy:?}, {order:?}").into());
    }
    Ok((energy.clone(), values))
}
