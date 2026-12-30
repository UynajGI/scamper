//! Persistence for ordered, independent whole-chain commits.

use super::{
    run_chains, AdaptiveReport, Batch, ChainResult, ComputeError, DevicePool, Hamiltonian,
    IsingChainReport, IsingModel, ResidentStats, RetryPolicy, Rng, System,
};
use carlo_rs::compute::CheckpointMode;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::path::Path;

/// Single-writer checkpoint for one invocation of the colored Ising ensemble.
pub struct IsingCheckpoint<'a> {
    pub path: &'a Path,
    pub generation: u64,
    pub mode: CheckpointMode,
}

// Carlo's resident counters are output-only; no resident session is restored.
#[derive(Serialize, Deserialize)]
#[serde(remote = "ResidentStats")]
pub(super) struct ResidentSnapshot {
    capacity: usize,
    used: usize,
    peak: usize,
    upload_bytes: u64,
    readback_bytes: u64,
    operations: u64,
}

/// Like [`super::ising_colored_sweeps_with_pool`], saving each ordered chain
/// after all its sweeps. Resume with the original systems, models, coloring and
/// initial RNGs. RNG snapshots must have a deterministic, lossless JSON encoding.
/// Chain reports cover the full batch; adaptive scheduling stats are for this
/// invocation only. An interrupted or speculative chain starts from scratch.
#[allow(clippy::too_many_arguments)]
pub fn ising_colored_sweeps_with_pool_checkpoint<R>(
    pool: &DevicePool,
    policy: RetryPolicy,
    systems: &mut [System],
    models: &[IsingModel],
    groups: &[impl AsRef<[usize]> + Sync],
    rngs: &mut [R],
    sweeps: usize,
    checkpoint: IsingCheckpoint<'_>,
) -> Result<(Vec<IsingChainReport>, AdaptiveReport), ComputeError>
where
    R: Rng + Clone + Send + Sync + Serialize + DeserializeOwned,
{
    let IsingCheckpoint {
        path,
        generation,
        mode,
    } = checkpoint;
    super::validate_batch(systems, models, rngs, sweeps)?;
    let fingerprint = fingerprint(systems, models, groups, rngs, sweeps)?;
    let range = 0..systems.len() as u64;
    let (mut batch, saved) = Batch::open_checkpoint::<Vec<ChainResult<R>>>(
        path,
        &fingerprint,
        range.clone(),
        generation,
        mode,
    )
    .map_err(|e| ComputeError::Execution(e.to_string()))?;
    let staged = saved.unwrap_or_default();
    if staged.len() as u64 != batch.checkpoint().next {
        return Err(ComputeError::InvalidInput(
            "Ising checkpoint prefix mismatch",
        ));
    }
    for (id, result) in staged.iter().enumerate() {
        validate_result(id, result, &systems[id], &models[id], sweeps)?;
    }

    // Only the opened batch carries the first-save no-replace guard. Give
    // the pool a separate cursor: it advances only after publication succeeds.
    let mut scheduling = Batch::resume(&fingerprint, range, batch.checkpoint().clone())?;
    run_chains(
        pool,
        policy,
        systems,
        models,
        groups,
        rngs,
        sweeps,
        &mut scheduling,
        staged,
        |prefix| {
            batch.advance_chain(1, &Default::default(), |_| {
                Ok(std::ops::ControlFlow::Continue(()))
            })?;
            batch
                .save_checkpoint(path, generation, prefix)
                .map_err(|e| ComputeError::Execution(e.to_string()))
        },
    )
}

pub(super) fn validate_result<R>(
    id: usize,
    result: &ChainResult<R>,
    system: &System,
    model: &IsingModel,
    sweeps: usize,
) -> Result<(), ComputeError> {
    let invalid = ComputeError::InvalidInput("invalid Ising checkpoint chain");
    let stats = result.summary;
    if result.id != id
        || system.n_sites().checked_mul(sweeps) != Some(stats.attempted)
        || stats.accepted > stats.attempted
        || stats.resident.used > stats.resident.peak
        || stats.resident.peak > stats.resident.capacity
        || model
            .validate_configuration(&result.spins, system.n_sites())
            .is_err()
    {
        return Err(invalid);
    }
    system.lattice.validate().map_err(ComputeError::Execution)?;
    let exact = model.compute_total_energy(&result.spins, &system.lattice, system.beta);
    super::check_cached_energy(result.energy, exact)
}

// Stable FNV-1a over ordered inputs, not device assignment or shard sizes.
// Float bit patterns distinguish even signed zero; the algorithm/schema tag
// must change if the update order or interpretation of RNG state changes.
pub(super) fn fingerprint<R: Serialize>(
    systems: &[System],
    models: &[IsingModel],
    groups: &[impl AsRef<[usize]>],
    rngs: &[R],
    sweeps: usize,
) -> Result<String, ComputeError> {
    let mut hash = 0xcbf29ce484222325_u64;
    let mut append = |bytes: &[u8]| {
        for &byte in bytes {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
    };
    let colors: Vec<_> = groups.iter().map(AsRef::as_ref).collect();
    append(
        &serde_json::to_vec(&(std::any::type_name::<R>(), sweeps, colors))
            .map_err(|e| ComputeError::Execution(e.to_string()))?,
    );
    for ((system, model), rng) in systems.iter().zip(models).zip(rngs) {
        let graph = &system.lattice;
        let edges: Vec<_> = graph
            .edges
            .iter()
            .map(|b| (b.source, b.target, b.kind.as_label(), b.weight.to_bits()))
            .collect();
        let spins: Vec<_> = system.spins.iter().map(|s| s.to_bits()).collect();
        let input = (
            graph.n_sites,
            graph.n_bonds,
            &graph.offsets,
            &graph.neighbors,
            &graph.edge_ids,
            edges,
            model.j.to_bits(),
            system.beta.to_bits(),
            system.energy.to_bits(),
            spins,
            rng,
        );
        append(&serde_json::to_vec(&input).map_err(|e| ComputeError::Execution(e.to_string()))?);
    }
    Ok(format!("ising-colored-v1:{hash:016x}"))
}
