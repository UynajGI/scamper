//! Collective restart at whole-chain boundaries, independent of the MPI layout.

use super::checkpoint::{fingerprint, validate_result};
use super::{
    check_energy, run_chain, validate_batch, ChainResult, ComputeContext, ComputeError, IsingBatch,
    IsingChainReport, IsingCheckpoint, IsingModel, Rng, System,
};
use carlo_rs::{CarloError, MpiBackend};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::collections::VecDeque;
use std::ops::ControlFlow;
use std::panic::{catch_unwind, AssertUnwindSafe};

#[derive(Clone, Serialize, Deserialize)]
struct Initial<R> {
    spins: Vec<f64>,
    energy: f64,
    rng: R,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot<R> {
    committed: Vec<ChainResult<R>>,
    pending: VecDeque<(u64, Initial<R>)>,
}

/// Progress after collective publication of the checkpoint.
#[derive(Debug)]
pub struct IsingMpiReport {
    /// First uncommitted chain, identical on all ranks.
    pub next: u64,
    /// Full ordered prefix on rank zero; empty elsewhere.
    pub reports: Vec<IsingChainReport>,
}

/// Collectively run at most `max_new` additional whole-chain commits (nonzero).
/// All ranks supply the original ordered inputs, generation, mode, window and
/// limit. Only rank zero accesses the path. Use a rank-bound compute context.
/// As for the local checkpoint, RNG clones must be independent, with deterministic
/// lossless JSON snapshots. Use a separate file for this MPI snapshot format.
///
/// Save once per successful call, including a bounded stop. A speculative tail
/// is discarded. Reopen with the original inputs, possibly on a different layout
/// or window. Only a complete, successfully saved batch updates rank zero's
/// systems and RNGs. Device counters and plan reuse can depend on the layout.
#[allow(clippy::too_many_arguments)]
pub fn ising_colored_sweeps_with_mpi_checkpoint<R>(
    backend: &MpiBackend,
    context: &ComputeContext,
    systems: &mut [System],
    models: &[IsingModel],
    groups: &[impl AsRef<[usize]>],
    rngs: &mut [R],
    sweeps: usize,
    checkpoint: IsingCheckpoint<'_>,
    window: usize,
    max_new: u64,
) -> Result<IsingMpiReport, CarloError>
where
    R: Rng + Clone + Serialize + DeserializeOwned,
{
    let identity = prepare_mpi_batch(backend, systems, models, groups, rngs, sweeps, max_new)?;

    let IsingCheckpoint {
        path,
        generation,
        mode,
    } = checkpoint;
    let end = systems.len() as u64;
    let (mut batch, saved) =
        backend.open_logical_batch::<Snapshot<R>>(path, &identity, 0..end, generation, mode)?;
    let start = batch.checkpoint().next;
    let stop = start.saturating_add(max_new).min(end);
    let fresh = saved.is_none();
    let mut snapshot = saved.unwrap_or_else(|| Snapshot {
        committed: Vec::new(),
        pending: VecDeque::new(),
    });
    let mut local = backend
        .restore_shards(
            &batch,
            generation,
            window,
            || {
                snapshot.prepare_pending(systems, models, rngs, sweeps, fresh, start..stop)?;
                Ok((generation, snapshot.pending.iter().cloned().collect()))
            },
            |id, initial: Initial<R>| {
                validate_pending(
                    context,
                    systems,
                    models,
                    groups,
                    rngs,
                    sweeps,
                    (id, initial),
                )
            },
        )?
        .into_iter();

    let mut cached = None;
    let _ = backend.run_serialized_logical_batch::<ChainResult<R>>(
        context,
        &mut batch,
        window,
        |ctx, device, range| {
            range
                .map(|id| {
                    let (_, initial) = local
                        .next()
                        .filter(|row| row.0 == id)
                        .ok_or(ComputeError::InvalidInput("missing Ising shard state"))?;
                    let i = id as usize;
                    let system = System {
                        lattice: systems[i].lattice.clone(),
                        beta: systems[i].beta,
                        spins: initial.spins,
                        energy: initial.energy,
                    };
                    run_chain(
                        ctx,
                        device,
                        &mut cached,
                        i,
                        &system,
                        &models[i],
                        groups,
                        initial.rng,
                        sweeps,
                    )
                })
                .collect()
        },
        |id, result| {
            if id != snapshot.committed.len() as u64 || id >= stop {
                return Err(ComputeError::InvalidInput("out-of-order Ising chain"));
            }
            let i = id as usize;
            validate_result(i, &result, &systems[i], &models[i], sweeps)?;
            snapshot.committed.push(result);
            snapshot.pending.pop_front();
            Ok(if id + 1 == stop && stop < end {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            })
        },
    )?;
    let next = batch.checkpoint().next;
    snapshot.check_progress(backend, next, stop, end)?;
    backend.save_logical_batch(
        path,
        &batch,
        generation,
        backend.is_controller().then_some(&snapshot),
    )?;

    let mut reports = Vec::with_capacity(snapshot.committed.len());
    for (i, result) in snapshot.committed.into_iter().enumerate() {
        reports.push(result.summary);
        if next == end {
            systems[i].spins = result.spins;
            systems[i].energy = result.energy;
            rngs[i] = result.rng;
        }
    }
    Ok(IsingMpiReport { next, reports })
}

fn prepare_mpi_batch<R: Serialize>(
    backend: &MpiBackend,
    systems: &[System],
    models: &[IsingModel],
    groups: &[impl AsRef<[usize]>],
    rngs: &[R],
    sweeps: usize,
    max_new: u64,
) -> Result<String, CarloError> {
    // Fingerprinting invokes user serialization outside Carlo's callback guards.
    let mut identity = String::new();
    let ready = catch_unwind(AssertUnwindSafe(|| {
        validate_batch(systems, models, rngs, sweeps)?;
        if max_new == 0 {
            return Err(ComputeError::InvalidInput("zero Ising commit limit"));
        }
        identity = format!(
            "mpi-v1:{}",
            fingerprint(systems, models, groups, rngs, sweeps)?
        );
        Ok(())
    }))
    .unwrap_or(Err(ComputeError::InvalidInput(
        "Ising preparation panicked",
    )));
    backend.agree_logical_result(ready)?;
    // Agree on this invocation's budget without making it part of job identity.
    backend.prepare_logical_batch("ising-commit-limit", 0..max_new, || Ok(None))?;
    Ok(identity)
}

impl<R: Clone> Snapshot<R> {
    fn prepare_pending(
        &mut self,
        systems: &[System],
        models: &[IsingModel],
        rngs: &[R],
        sweeps: usize,
        fresh: bool,
        commits: std::ops::Range<u64>,
    ) -> Result<(), ComputeError> {
        let start = commits.start;
        let stop = commits.end;
        let end = systems.len() as u64;
        if self.committed.len() as u64 != start {
            return Err(ComputeError::InvalidInput(
                "Ising checkpoint prefix mismatch",
            ));
        }
        for (i, result) in self.committed.iter().enumerate() {
            validate_result(i, result, &systems[i], &models[i], sweeps)?;
        }
        if fresh {
            for (i, (system, rng)) in systems.iter().zip(rngs.iter()).enumerate() {
                let initial = Initial {
                    spins: system.spins.clone(),
                    energy: system.energy,
                    rng: rng.clone(),
                };
                self.pending.push_back((i as u64, initial));
            }
        }
        if !self.pending.iter().map(|row| row.0).eq(start..end) {
            return Err(ComputeError::InvalidInput(
                "Ising checkpoint suffix mismatch",
            ));
        }
        self.committed
            .try_reserve_exact((stop - start) as usize)
            .map_err(|_| ComputeError::ShapeOverflow)?;
        Ok(())
    }

    fn check_progress(
        &self,
        backend: &MpiBackend,
        next: u64,
        stop: u64,
        end: u64,
    ) -> Result<(), CarloError> {
        let ready = if next != stop
            || (backend.is_controller()
                && (self.committed.len() as u64 != stop || self.pending.len() as u64 != end - stop))
        {
            Err(ComputeError::InvalidInput("Ising progress mismatch"))
        } else {
            Ok(())
        };
        backend.agree_logical_result(ready)
    }
}

fn validate_pending<R: Serialize>(
    context: &ComputeContext,
    systems: &[System],
    models: &[IsingModel],
    groups: &[impl AsRef<[usize]>],
    rngs: &[R],
    sweeps: usize,
    (id, initial): (u64, Initial<R>),
) -> Result<Initial<R>, ComputeError> {
    let i = id as usize;
    let system = &systems[i];
    let encode =
        |rng: &R| serde_json::to_vec(rng).map_err(|e| ComputeError::Execution(e.to_string()));
    if initial.spins != system.spins
        || initial.energy.to_bits() != system.energy.to_bits()
        || encode(&initial.rng)? != encode(&rngs[i])?
    {
        return Err(ComputeError::InvalidInput("invalid pending Ising chain"));
    }
    system
        .n_sites()
        .checked_mul(sweeps)
        .ok_or(ComputeError::ShapeOverflow)?;
    let _groups = context.reserve::<&[usize]>(groups.len())?;
    let sites: Vec<_> = groups.iter().map(AsRef::as_ref).collect();
    IsingBatch::validate_inputs(context, system, &models[i], &sites, true)?;
    check_energy(system, &models[i])?;
    Ok(initial)
}
