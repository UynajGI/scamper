use std::path::Path;

use carlo_rs::compute::CheckpointMode;
use carlo_rs::CarloError;
use thiserror::Error;

use super::{
    run_pool, Batch, ComputeError, ConfigurationResult, DevicePool, DqmcPoolReport, HubbardModel,
    MatrixError, RetryPolicy, StabilizedDqmcConfiguration, StabilizedSpin, BLOCK_SLICES,
};
use crate::capabilities::determinant::DenseMatrix;

#[cfg(feature = "mpi")]
mod mpi {
    use std::ops::ControlFlow;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use carlo_rs::{CarloError, ComputeContext, MpiBackend};

    use super::super::DqmcBatchExecutor;
    use super::{
        encode_entry, fingerprint, restore_entry, restore_prefix, ComputeError,
        ConfigurationResult, DqmcCheckpoint, Entry, HubbardModel,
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
                let solver =
                    executor.get_or_insert_with(|| DqmcBatchExecutor::new(ctx, device, model));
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
}
#[cfg(feature = "mpi")]
pub use mpi::stabilized_configuration_batch_with_mpi_checkpoint;

/// Single-writer checkpoint for an ordered batch of independent HS fields.
pub struct DqmcCheckpoint<'a> {
    pub path: &'a Path,
    pub generation: u64,
    pub mode: CheckpointMode,
    /// Positive number of additional configurations to commit; use u64::MAX to finish.
    pub max_new: u64,
}

#[derive(Debug, Error)]
pub enum DqmcCheckpointError {
    #[error(transparent)]
    Compute(#[from] ComputeError),
    #[error(transparent)]
    Checkpoint(#[from] CarloError),
}

// Integer words avoid JSON decimal rounding. Each entry binds its logical ID to
// both spin sectors (sign, log weight, row-major Green matrix) or a local error.
type SpinBits = (u64, u64, Vec<u64>);
type Entry = (u64, Result<[SpinBits; 2], String>);

/// Return the entire committed prefix and physical work for this invocation only.
/// Reopen with the same generation, model and ordered inputs to extend the prefix.
/// A successful call saves once, after the pool stops. Unpublished work is replayed.
/// These fixed fields have no evolving sampler, continuous RNG or measurement bins.
pub fn stabilized_configuration_batch_with_pool_checkpoint(
    pool: &DevicePool,
    policy: RetryPolicy,
    model: &HubbardModel,
    configurations: &[impl AsRef<[i8]> + Sync],
    checkpoint: DqmcCheckpoint<'_>,
) -> Result<(Vec<ConfigurationResult>, DqmcPoolReport), DqmcCheckpointError> {
    if checkpoint.max_new == 0 {
        return Err(ComputeError::InvalidInput("zero DQMC commit limit").into());
    }
    let (mut batch, saved) = Batch::open_checkpoint::<Vec<Entry>>(
        checkpoint.path,
        &fingerprint(model, configurations),
        0..configurations.len() as u64,
        checkpoint.generation,
        checkpoint.mode,
    )?;
    let saved = saved.unwrap_or_default();
    let mut values = restore_prefix(model, configurations, batch.checkpoint().next, &saved)?;
    drop(saved);
    let report = run_pool(
        pool,
        policy,
        model,
        configurations,
        &mut batch,
        &mut values,
        checkpoint.max_new,
    )?;
    let mut state: Vec<Entry> = Vec::with_capacity(values.len());
    for (id, value) in values.iter().enumerate() {
        let fields = configurations[id].as_ref();
        state.push(encode_entry(id as u64, model, fields, value)?);
    }
    batch.save_checkpoint(checkpoint.path, checkpoint.generation, &state)?;
    Ok((values, report))
}

fn encode_entry(
    id: u64,
    model: &HubbardModel,
    fields: &[i8],
    value: &ConfigurationResult,
) -> Result<Entry, ComputeError> {
    let result = match value {
        Ok(value) => Ok([spin_bits(&value.up), spin_bits(&value.down)]),
        Err(MatrixError::Singular) => Err("singular".into()),
        Err(MatrixError::DimensionMismatch { expected, actual })
            if *expected == model.field_count()
                && *actual == fields.len()
                && actual != expected =>
        {
            Err("length".into())
        }
        Err(_) => return Err(ComputeError::Unsupported("DQMC checkpoint error variant")),
    };
    Ok((id, result))
}

fn restore_prefix(
    model: &HubbardModel,
    configurations: &[impl AsRef<[i8]>],
    next: u64,
    saved: &[Entry],
) -> Result<Vec<ConfigurationResult>, CarloError> {
    if saved.len() as u64 != next || saved.len() > configurations.len() {
        return Err(invalid_prefix());
    }
    saved
        .iter()
        .enumerate()
        .map(|(id, entry)| restore_entry(id as u64, model, configurations[id].as_ref(), entry))
        .collect()
}

fn restore_entry(
    id: u64,
    model: &HubbardModel,
    fields: &[i8],
    entry: &Entry,
) -> Result<ConfigurationResult, CarloError> {
    if entry.0 != id {
        return Err(invalid_prefix());
    }
    let expected = model.field_count();
    let actual = fields.len();
    Ok(match &entry.1 {
        Err(tag) if tag == "length" && actual != expected => {
            Err(MatrixError::DimensionMismatch { expected, actual })
        }
        Err(tag) if tag == "singular" && actual == expected => Err(MatrixError::Singular),
        Ok([up, down]) if actual == expected => Ok(StabilizedDqmcConfiguration {
            up: restore_spin(model.site_count(), up)?,
            down: restore_spin(model.site_count(), down)?,
        }),
        _ => return Err(invalid_prefix()),
    })
}

fn invalid_prefix() -> CarloError {
    CarloError::CheckpointCorrupted {
        detail: "invalid DQMC configuration prefix".into(),
    }
}

fn spin_bits(spin: &StabilizedSpin) -> SpinBits {
    (
        spin.sign.to_bits(),
        spin.log_abs_det.to_bits(),
        spin.green.data().iter().map(|x| x.to_bits()).collect(),
    )
}

fn restore_spin(n: usize, (sign, log, data): &SpinBits) -> Result<StabilizedSpin, CarloError> {
    let sign = f64::from_bits(*sign);
    let log_abs_det = f64::from_bits(*log);
    let data = data.iter().copied().map(f64::from_bits).collect::<Vec<_>>();
    if sign.abs() != 1.0 || !log_abs_det.is_finite() || data.iter().any(|x| !x.is_finite()) {
        return Err(invalid_prefix());
    }
    Ok(StabilizedSpin {
        green: DenseMatrix::from_row_major(n, n, data).map_err(|_| invalid_prefix())?,
        sign,
        log_abs_det,
    })
}

fn fingerprint(model: &HubbardModel, configurations: &[impl AsRef<[i8]>]) -> String {
    // Stable FNV-1a over framed inputs, independent of placement and shard sizes.
    let mut hash = 0xcbf29ce484222325_u64;
    let mut feed = |byte: u8| {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    };
    for word in [
        BLOCK_SLICES as u64,
        model.site_count() as u64,
        model.slices() as u64,
        model.hopping().to_bits(),
        model.interaction().to_bits(),
        model.chemical_potential().to_bits(),
        model.beta().to_bits(),
        model.lambda().to_bits(),
        model.graph().edge_count() as u64,
    ] {
        word.to_le_bytes().into_iter().for_each(&mut feed);
    }
    for edge in model.graph().edges() {
        for word in [
            edge.source as u64,
            edge.target as u64,
            u64::from(edge.kind),
            edge.weight.to_bits(),
        ] {
            word.to_le_bytes().into_iter().for_each(&mut feed);
        }
    }
    for value in model.half_hop().data() {
        value.to_le_bytes().into_iter().for_each(&mut feed);
    }
    for configuration in configurations {
        let fields = configuration.as_ref();
        (fields.len() as u64)
            .to_le_bytes()
            .into_iter()
            .for_each(&mut feed);
        for &field in fields {
            feed(field as u8);
        }
    }
    format!("dqmc-stabilized-v1:{hash:016x}")
}
