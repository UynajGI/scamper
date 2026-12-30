//! Ordered canonical Metropolis updates for independent Ising sublattices.

use crate::core::acceptance::{AcceptanceRule, MetropolisHastingsAcceptance};
use crate::core::ensemble::{CanonicalEnsemble, ThermodynamicDelta};
use crate::core::trial::TrialOutcome;
use crate::lattice::graph::{Bond, CsrLattice};
use crate::lattice::interaction::Hamiltonian;
use crate::lattice::ising::IsingBatch;
use crate::lattice::models::IsingModel;
use crate::lattice::state::System;
use carlo_rs::accept_log_probability;
use carlo_rs::compute::adaptive::{AdaptiveReport, RetryPolicy};
use carlo_rs::compute::fleet::DevicePool;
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
        if model.j.to_bits() != self.j.to_bits() {
            return Err(ComputeError::InvalidInput("Ising plan coupling changed"));
        }
        if !self.matches_lattice(&system.lattice) {
            return Err(ComputeError::InvalidInput("Ising plan lattice changed"));
        }
        self.load_state(system, model)?;
        let spins = self.spins.as_mut_slice();
        let attempts = system.n_sites();
        let result = update(&self.ctx, &mut self.batch, system, spins, attempts, rng);
        if result.is_err() {
            spins.copy_from_slice(&system.spins);
        }
        self.energy = system.energy;
        result
    }

    fn matches_lattice(&self, graph: &CsrLattice) -> bool {
        // Public CSR arrays can be edited in place, even without changing shape.
        graph.n_sites == self.lattice.n_sites
            && graph.n_bonds == self.lattice.n_bonds
            && graph.offsets == self.lattice.offsets
            && graph.neighbors == self.lattice.neighbors
            && graph.edge_ids == self.lattice.edge_ids
            && graph.edges == self.lattice.edges
    }

    fn load_state(&mut self, system: &System, model: &IsingModel) -> Result<(), ComputeError> {
        if !system.beta.is_finite() || system.beta < 0.0 {
            return Err(ComputeError::InvalidInput(
                "invalid Ising inverse temperature",
            ));
        }
        let spins = self.spins.as_mut_slice();
        if spins != system.spins.as_slice() || self.energy != system.energy {
            model
                .validate_configuration(&system.spins, self.lattice.n_sites)
                .map_err(|_| ComputeError::InvalidInput("invalid Ising configuration"))?;
            check_energy(system, model)?;
            spins.copy_from_slice(&system.spins);
            self.energy = system.energy;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct IsingChainReport {
    pub attempted: usize,
    pub accepted: usize,
    pub reused_plan: bool,
    // Occupancy of the plan, but operations and transfers for this chain only.
    // The first user of a plan accounts for the CSR upload.
    pub resident: ResidentStats,
}

// Whole independent chains only: no domain splitting or replica exchanges.
// Each system has its own beta, weighted graph, model and initialized energy.
// The common ordered coloring must be a complete independent partition on each.
// Resident SpMV computes fields; the host visits colors and draws in order.
// RNG clones must be independent snapshots, including on whole-shard replay.
pub fn ising_colored_sweeps_with_pool<R: Rng + Clone + Send + Sync>(
    pool: &DevicePool,
    policy: RetryPolicy,
    systems: &mut [System],
    models: &[IsingModel],
    groups: &[impl AsRef<[usize]> + Sync],
    rngs: &mut [R],
    sweeps: usize,
) -> Result<(Vec<IsingChainReport>, AdaptiveReport), ComputeError> {
    if systems.is_empty() || sweeps == 0 {
        return Err(ComputeError::InvalidInput("empty Ising batch or no sweeps"));
    }
    if systems.len() != models.len() || systems.len() != rngs.len() {
        return Err(ComputeError::InvalidInput("Ising chain counts differ"));
    }

    let (staged, report) = pool.map(systems.len(), policy, |ctx, backend, range| {
        let mut results = Vec::with_capacity(range.len());
        let mut cached: Option<IsingColoredPlan> = None;
        for i in range {
            let system = &systems[i];
            let model = &models[i];
            let attempted = system
                .n_sites()
                .checked_mul(sweeps)
                .ok_or(ComputeError::ShapeOverflow)?;
            let (mut plan, previous) = match cached {
                Some(mut plan)
                    if plan.j.to_bits() == model.j.to_bits()
                        && plan.matches_lattice(&system.lattice) =>
                {
                    plan.load_state(system, model)?;
                    let stats = plan.stats();
                    (plan, Some(stats))
                }
                old => {
                    // Release the previous disorder realization before reserving another.
                    drop(old);
                    (
                        IsingColoredPlan::new(ctx, backend, system, model, groups)?,
                        None,
                    )
                }
            };
            let _staging = ctx.reserve::<f64>(system.n_sites())?;
            let mut spins = plan.spins.as_slice().to_vec();
            let mut energy = system.energy;
            let mut rng = rngs[i].clone();
            let ensemble = system.canonical_ensemble();
            let mut accepted = 0;
            for _ in 0..sweeps {
                energy = visit_colors(
                    &mut plan.batch,
                    &mut spins,
                    energy,
                    ensemble,
                    &mut rng,
                    |t| {
                        accepted += usize::from(t.accepted);
                    },
                )?;
            }
            let mut resident = plan.stats();
            if let Some(before) = previous {
                resident.operations -= before.operations;
                resident.upload_bytes -= before.upload_bytes;
                resident.readback_bytes -= before.readback_bytes;
            }
            let summary = IsingChainReport {
                attempted,
                accepted,
                reused_plan: previous.is_some(),
                resident,
            };
            results.push((spins, energy, rng, summary));
            cached = Some(plan);
        }
        Ok(results)
    })?;

    // No externally visible writes until every shard (including retries) succeeded.
    let mut summaries = Vec::with_capacity(staged.len());
    for (i, (spins, energy, rng, summary)) in staged.into_iter().enumerate() {
        systems[i].spins = spins;
        systems[i].energy = energy;
        rngs[i] = rng;
        summaries.push(summary);
    }
    Ok((summaries, report))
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
    let mut next_rng = rng.clone();
    let energy = visit_colors(
        batch,
        spins,
        system.energy,
        system.canonical_ensemble(),
        &mut next_rng,
        |outcome| outcomes.push(outcome),
    )?;
    system.spins.copy_from_slice(spins);
    system.energy = energy;
    *rng = next_rng;
    Ok(outcomes)
}

// Mutates only private scratch state. Pooled sweeps count acceptances without
// allocating a vector of trial outcomes or copying the lattice on each round.
fn visit_colors(
    batch: &mut IsingBatch,
    spins: &mut [f64],
    mut energy: f64,
    ensemble: CanonicalEnsemble,
    rng: &mut impl Rng,
    mut record: impl FnMut(TrialOutcome<ThermodynamicDelta>),
) -> Result<f64, ComputeError> {
    for color in 0..batch.color_count() {
        let (sites, patches) = batch.evaluate(color, spins)?;
        for (&site, patch) in sites.iter().zip(patches) {
            let delta = ThermodynamicDelta::energy(patch.delta_energy);
            let log_acceptance =
                MetropolisHastingsAcceptance.log_acceptance(&ensemble, &delta, 0.0);
            let accepted = accept_log_probability(log_acceptance, rng);
            if accepted {
                energy += patch.delta_energy;
                if !energy.is_finite() {
                    return Err(ComputeError::NonFinite("accepted Ising energy"));
                }
                spins[site] = -spins[site];
            }
            record(TrialOutcome {
                accepted,
                delta,
                log_acceptance,
            });
        }
    }
    Ok(energy)
}
