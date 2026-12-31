use std::ops::ControlFlow;
use std::panic::{catch_unwind, AssertUnwindSafe};

use carlo_rs::{CarloError, ComputeContext, MpiBackend};

use super::super::DqmcBatchExecutor;
use super::{
    encode_entry, fingerprint, restore_entry, restore_prefix, ComputeError, ConfigurationResult,
    DqmcCheckpoint, Entry, HubbardModel,
};

/// Collectively extend a fixed-HS checkpoint using a rank-bound compute context.
/// All ranks supply the same model, ordered inputs, generation, mode, positive
/// `max_new` and window. Only the controller accesses the path and returns
/// `Some` with the entire committed prefix, including configuration-local errors.
///
/// The format is shared with the pool checkpoint. Rank count, placement, window
/// and `max_new` may change between calls. Each call redistributes the pending
/// suffix and rejects any field length mismatch before solving. Work beyond
/// the commit limit in the last window is discarded. Each encoded window must
/// fit MPI Count. A successful call saves once, after execution. Stored results
/// retain their exact bits; newly computed CPU and CUDA results need not be
/// bitwise identical.
pub fn stabilized_configuration_batch_with_mpi_checkpoint(
    backend: &MpiBackend,
    context: &ComputeContext,
    window: usize,
    model: &HubbardModel,
    configurations: &[impl AsRef<[i8]>],
    checkpoint: DqmcCheckpoint<'_>,
) -> Result<Option<Vec<ConfigurationResult>>, CarloError> {
    let identity = agree_input(backend, model, configurations, &checkpoint)?;
    let total = configurations.len() as u64;
    let (mut batch, saved) = backend.open_logical_batch::<Vec<Entry>>(
        checkpoint.path,
        &identity,
        0..total,
        checkpoint.generation,
        checkpoint.mode,
    )?;
    let start = batch.checkpoint().next;
    let stop = start.saturating_add(checkpoint.max_new).min(total);
    let mut state = saved.unwrap_or_default();
    let mut values = Vec::new();
    let mut staged = backend
        .restore_shards(
            &batch,
            checkpoint.generation,
            window,
            || {
                // Carlo coordinates source failures before any rank starts solving.
                values = restore_prefix(model, configurations, start, &state)
                    .map_err(|e| ComputeError::Execution(e.to_string()))?;
                let rows = (start..total)
                    .map(|id| (id, configurations[id as usize].as_ref().to_vec()))
                    .collect();
                Ok((checkpoint.generation, rows))
            },
            |id, fields: Vec<i8>| validate_shard(model, configurations, id, fields),
        )?
        .into_iter();

    let mut executor = None;
    let _ = backend.run_serialized_logical_batch::<Entry>(
        context,
        &mut batch,
        window,
        |ctx, device, range| {
            let fields = range
                .clone()
                .map(|id| match staged.next() {
                    Some((received, fields)) if received == id => Ok(fields),
                    _ => Err(ComputeError::InvalidInput("misaligned DQMC shard")),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let solver = executor.get_or_insert_with(|| DqmcBatchExecutor::new(ctx, device, model));
            let results = solver.evaluate_batch(&fields)?;
            range
                .zip(&fields)
                .zip(&results)
                .map(|((id, fields), value)| encode_entry(id, model, fields, value))
                .collect()
        },
        |id, entry| {
            if id != state.len() as u64 {
                return Err(ComputeError::InvalidInput("noncontiguous DQMC result"));
            }
            let value = restore_entry(id, model, configurations[id as usize].as_ref(), &entry)
                .map_err(|e| ComputeError::Execution(e.to_string()))?;
            state.push(entry);
            values.push(value);
            Ok(if id + 1 == stop && stop < total {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            })
        },
    )?;
    // Even a worker with no shard must agree with the published cursor.
    backend.agree_logical_result(if batch.checkpoint().next == stop {
        Ok(())
    } else {
        Err(ComputeError::InvalidInput("inconsistent DQMC commit limit"))
    })?;
    let root = backend.is_controller();
    backend.save_logical_batch(
        checkpoint.path,
        &batch,
        checkpoint.generation,
        root.then_some(&state),
    )?;
    Ok(root.then_some(values))
}

fn agree_input(
    backend: &MpiBackend,
    model: &HubbardModel,
    configurations: &[impl AsRef<[i8]>],
    checkpoint: &DqmcCheckpoint<'_>,
) -> Result<String, CarloError> {
    // Fingerprinting invokes caller-provided AsRef outside Carlo's callbacks.
    // A panic on one rank must not strand peers in open_logical_batch.
    let mut identity = String::new();
    backend.agree_logical_result(if checkpoint.max_new == 0 {
        Err(ComputeError::InvalidInput("zero DQMC commit limit"))
    } else {
        catch_unwind(AssertUnwindSafe(|| {
            identity = fingerprint(model, configurations);
        }))
        .map_err(|_| ComputeError::InvalidInput("DQMC input fingerprint panicked"))
    })?;
    // Compare the exact per-call limit before clipping it to the pending suffix.
    // Keep it out of the persistent identity so a restart can use a new limit.
    backend.prepare_logical_batch("dqmc-commit-limit", 0..checkpoint.max_new, || Ok(None))?;
    Ok(identity)
}

fn validate_shard(
    model: &HubbardModel,
    configurations: &[impl AsRef<[i8]>],
    id: u64,
    fields: Vec<i8>,
) -> Result<Vec<i8>, ComputeError> {
    if fields.len() != model.field_count() {
        return Err(ComputeError::InvalidInput("invalid DQMC field count"));
    }
    if fields != configurations[id as usize].as_ref() {
        return Err(ComputeError::InvalidInput("inconsistent DQMC fields"));
    }
    Ok(fields)
}
