use scamper::carlo_rs::{
    CarloError, Context, Estimate, FromParams, MonteCarlo, Params, RunConfig, RunPhase,
};
use scamper::cmc_rs::{ClassicalMC, EnergyPerSite, Hamiltonian, HeatBathCore, IsingModel};

use crate::{Fallible, BETA, EDGES, J, SITES};

type Chain = ClassicalMC<IsingModel, HeatBathCore>;

struct Ring(Chain);

impl FromParams for Ring {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let mut chain = Chain::from_params(params, rng)?;
        let edges = &chain.system.lattice.edges;
        let matches_ring = edges.len() == EDGES.len()
            && EDGES.iter().all(|&(a, b)| {
                edges.iter().any(|edge| {
                    let pair = (edge.source, edge.target);
                    (pair == (a, b) || pair == (b, a)) && edge.weight == 1.0
                })
            });
        if !matches_ring
            || chain.model.coupling() != J
            || chain.system.beta != BETA
            || chain.system.spins != [1.0; SITES]
            || chain.system.energy != -J * EDGES.len() as f64
        {
            return Err(CarloError::InvalidConfig {
                field: "classical ring".into(),
                reason: "expected the ordered periodic Ising chain with unit bond weights".into(),
            });
        }
        chain.observables.add(Box::new(EnergyPerSite));
        Ok(Self(chain))
    }
}

impl MonteCarlo for Ring {
    type Rng = <Chain as MonteCarlo>::Rng;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.0.sweep(ctx);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        self.0.measure(ctx);
    }

    fn on_phase_start(&mut self, phase: RunPhase, ctx: &mut Context<Self::Rng>) {
        self.0.on_phase_start(phase, ctx);
    }
}

pub fn run(config: RunConfig) -> Fallible<(Estimate, Vec<f64>)> {
    let mut params = Params::new();
    params.set("lattice_type", "chain");
    params.set("L", SITES);
    params.set("pbc", true);
    params.set("J", J);
    params.set("beta", BETA);
    params.set("initial_state", "cold");

    let model = IsingModel::new(J);
    if model.validate_configuration(&[0.0; SITES], SITES).is_ok() {
        return Err("Ising model accepted zero spins".into());
    }
    let (results, values) =
        crate::trace::collect::<Ring>(config, &params, "Energy", |ring| ring.0.system.energy)?;
    let total = results.get("Energy").ok_or("missing Energy")?;
    let site = results
        .get("EnergyPerSite")
        .ok_or("missing EnergyPerSite")?;
    if total.n_bins == 0
        || total.n_bins != site.n_bins
        || total.stderr < 0.0
        || site.stderr < 0.0
        || !((total.mean / SITES as f64 - site.mean).abs() <= 1e-12
            && (total.stderr / SITES as f64 - site.stderr).abs() <= 1e-12)
    {
        return Err(format!("inconsistent Energy {total:?} and EnergyPerSite {site:?}").into());
    }
    Ok((total.clone(), values))
}
