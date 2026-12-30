//! Ordered canonical Metropolis updates for independent Ising sublattices.

use crate::core::acceptance::{AcceptanceRule, MetropolisHastingsAcceptance};
use crate::core::ensemble::ThermodynamicDelta;
use crate::core::trial::TrialOutcome;
use crate::lattice::graph::{Bond, CsrLattice};
use crate::lattice::interaction::Hamiltonian;
use crate::lattice::ising::IsingBatch;
use crate::lattice::models::IsingModel;
use crate::lattice::state::System;
use carlo_rs::accept_log_probability;
use carlo_rs::compute::resident::{ResidentBackend, ResidentStats};
use carlo_rs::compute::{Buffer, ComputeContext, ComputeError, MemoryReservation};
use rand::Rng;

#[derive(Debug)]
pub struct IsingColoredPlan {
    ctx: ComputeContext,
    batch: IsingBatch,
    lattice: CsrLattice,
    j: f64,
    spins: Buffer<f64>,
    energy: f64,
    _graph: [MemoryReservation; 3],
}

impl IsingColoredPlan {
    pub fn new(
        ctx: &ComputeContext,
        backend: ResidentBackend,
        system: &System,
        model: &IsingModel,
        groups: &[impl AsRef<[usize]>],
    ) -> Result<Self, ComputeError> {
        let batch = colored_batch(ctx, backend, system, model, groups)?;
        check_energy(system, model)?;
        let lattice = &system.lattice;
        let _graph = [
            ctx.reserve::<usize>(lattice.offsets.len())?,
            ctx.reserve::<[usize; 2]>(lattice.n_bonds)?,
            ctx.reserve::<Bond>(lattice.edges.len())?,
        ];
        let mut spins = ctx.filled_buffer(&[system.n_sites()], 0.0)?;
        spins.as_mut_slice().copy_from_slice(&system.spins);
        Ok(Self {
            ctx: ctx.clone(),
            batch,
            lattice: lattice.clone(),
            j: model.j,
            spins,
            energy: system.energy,
            _graph,
        })
    }

    pub fn stats(&self) -> ResidentStats {
        self.batch.stats()
    }

    pub fn sweep(
        &mut self,
        system: &mut System,
        model: &IsingModel,
        rng: &mut (impl Rng + Clone),
    ) -> Result<Vec<TrialOutcome<ThermodynamicDelta>>, ComputeError> {
        let graph = &system.lattice;
        if model.j.to_bits() != self.j.to_bits() {
            return Err(ComputeError::InvalidInput("Ising plan coupling changed"));
        }
        // Public CSR arrays can be edited in place, even without changing shape.
        if graph.n_sites != self.lattice.n_sites
            || graph.n_bonds != self.lattice.n_bonds
            || graph.offsets != self.lattice.offsets
            || graph.neighbors != self.lattice.neighbors
            || graph.edge_ids != self.lattice.edge_ids
            || graph.edges != self.lattice.edges
        {
            return Err(ComputeError::InvalidInput("Ising plan lattice changed"));
        }
        if !system.beta.is_finite() || system.beta < 0.0 {
            return Err(ComputeError::InvalidInput(
                "invalid Ising inverse temperature",
            ));
        }
        let spins = self.spins.as_mut_slice();
        if spins != system.spins.as_slice() || self.energy != system.energy {
            model
                .validate_configuration(&system.spins, graph.n_sites)
                .map_err(ComputeError::Execution)?;
            check_energy(system, model)?;
            spins.copy_from_slice(&system.spins);
        }
        let attempts = graph.n_sites;
        let result = update(&self.ctx, &mut self.batch, system, spins, attempts, rng);
        if result.is_err() {
            spins.copy_from_slice(&system.spins);
        }
        self.energy = system.energy;
        result
    }
}

fn check_energy(system: &System, model: &IsingModel) -> Result<(), ComputeError> {
    let exact = model.compute_total_energy(&system.spins, &system.lattice, system.beta);
    if !exact.is_finite() || !system.energy.is_finite() {
        return Err(ComputeError::NonFinite("Ising energy"));
    }
    if (system.energy - exact).abs() > 1e-10 * (1.0 + exact.abs()) {
        return Err(ComputeError::InvalidInput("stale Ising energy cache"));
    }
    Ok(())
}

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
    let mut batch = IsingBatch::new(ctx, backend, system, model, &[sites], false)?;
    let _spins = ctx.reserve::<f64>(system.n_sites())?;
    let mut spins = system.spins.clone();
    update(ctx, &mut batch, system, &mut spins, sites.len(), rng)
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
    let mut batch = colored_batch(ctx, backend, system, model, groups)?;
    let attempts = system.n_sites();
    let _spins = ctx.reserve::<f64>(attempts)?;
    let mut spins = system.spins.clone();
    update(ctx, &mut batch, system, &mut spins, attempts, rng)
}

fn colored_batch(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    system: &System,
    model: &IsingModel,
    groups: &[impl AsRef<[usize]>],
) -> Result<IsingBatch, ComputeError> {
    let _groups = ctx.reserve::<&[usize]>(groups.len())?;
    let sites: Vec<_> = groups.iter().map(AsRef::as_ref).collect();
    IsingBatch::new(ctx, backend, system, model, &sites, true)
}

fn update(
    ctx: &ComputeContext,
    batch: &mut IsingBatch,
    system: &mut System,
    spins: &mut [f64],
    attempts: usize,
    rng: &mut (impl Rng + Clone),
) -> Result<Vec<TrialOutcome<ThermodynamicDelta>>, ComputeError> {
    let _outcomes = ctx.reserve::<TrialOutcome<ThermodynamicDelta>>(attempts)?;
    let mut outcomes = Vec::with_capacity(attempts);
    let mut energy = system.energy;
    let mut next_rng = rng.clone();
    let ensemble = system.canonical_ensemble();
    for color in 0..batch.color_count() {
        let (sites, patches) = batch.evaluate(color, spins)?;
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
    system.spins.copy_from_slice(spins);
    system.energy = energy;
    *rng = next_rng;
    Ok(outcomes)
}
