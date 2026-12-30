//! Ordered canonical Metropolis updates for independent Ising sublattices.

use crate::core::acceptance::{AcceptanceRule, MetropolisHastingsAcceptance};
use crate::core::ensemble::ThermodynamicDelta;
use crate::core::trial::TrialOutcome;
use crate::lattice::ising::IsingBatch;
use crate::lattice::models::IsingModel;
use crate::lattice::state::System;
use carlo_rs::accept_log_probability;
use carlo_rs::compute::resident::ResidentBackend;
use carlo_rs::compute::{ComputeContext, ComputeError};
use rand::Rng;

/// Attempt one symmetric flip per site of a nonempty independent set, in input order.
/// Initialize the energy cache for `model` first. On error neither state nor RNG
/// advances; `Clone` must snapshot the RNG stream, not share its mutable state.
pub fn ising_sublattice_with_backend(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    system: &mut System,
    model: &IsingModel,
    sites: &[usize],
    rng: &mut (impl Rng + Clone),
) -> Result<Vec<TrialOutcome<ThermodynamicDelta>>, ComputeError> {
    update(ctx, backend, system, model, &[sites], false, rng)
}

/// Visit a complete partition into nonempty independent sets. Each color sees
/// previous colors' accepted spins. Outcomes follow the flattened visit order.
/// Use `CsrLattice::bipartite_sublattices` for a deterministic two-color order.
///
/// Initialize the energy cache for `model` first. The whole sweep is transactional
/// on error, provided cloning the RNG makes an independent snapshot of its stream.
pub fn ising_colored_sweep_with_backend(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    system: &mut System,
    model: &IsingModel,
    groups: &[impl AsRef<[usize]>],
    rng: &mut (impl Rng + Clone),
) -> Result<Vec<TrialOutcome<ThermodynamicDelta>>, ComputeError> {
    let _groups = ctx.reserve::<&[usize]>(groups.len())?;
    let sites: Vec<_> = groups.iter().map(AsRef::as_ref).collect();
    update(ctx, backend, system, model, &sites, true, rng)
}

fn update(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    system: &mut System,
    model: &IsingModel,
    groups: &[&[usize]],
    full_sweep: bool,
    rng: &mut (impl Rng + Clone),
) -> Result<Vec<TrialOutcome<ThermodynamicDelta>>, ComputeError> {
    let mut batch = IsingBatch::new(ctx, backend, system, model, groups, full_sweep)?;
    let attempts = groups.iter().map(|sites| sites.len()).sum();
    let _outcomes = ctx.reserve::<TrialOutcome<ThermodynamicDelta>>(attempts)?;
    let _spins = ctx.reserve::<f64>(system.n_sites())?;
    let mut outcomes = Vec::with_capacity(attempts);
    let mut spins = system.spins.clone();
    let mut energy = system.energy;
    let mut next_rng = rng.clone();
    let ensemble = system.canonical_ensemble();
    for &sites in groups {
        let patches = batch.evaluate(&spins, sites)?;
        for (&site, patch) in sites.iter().zip(patches) {
            let delta = ThermodynamicDelta::energy(patch.delta_energy);
            let log_acceptance =
                MetropolisHastingsAcceptance.log_acceptance(&ensemble, &delta, 0.0);
            let accepted = accept_log_probability(log_acceptance, &mut next_rng);
            if accepted {
                energy += patch.delta_energy;
                if !energy.is_finite() {
                    return Err(ComputeError::NonFinite("accepted Ising energy"));
                }
                spins[site] = -spins[site];
            }
            outcomes.push(TrialOutcome {
                accepted,
                delta,
                log_acceptance,
            });
        }
    }
    system.spins.copy_from_slice(&spins);
    system.energy = energy;
    *rng = next_rng;
    Ok(outcomes)
}
