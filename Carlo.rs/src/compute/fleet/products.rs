use super::{
    AdaptiveReport, Batch, ComputeContext, ComputeError, DevicePool, DeviceSpec, HybridSlot,
    RetryPolicy,
};
use crate::compute::dense::DenseShape;
use crate::compute::resident::ResidentSession;
use std::ops::ControlFlow;
use ComputeError::{InvalidInput, NonFinite, ShapeOverflow};

struct Products {
    spec: DeviceSpec,
    context: ComputeContext,
    session: Option<ResidentSession>,
}

impl Products {
    fn execute(
        &mut self,
        shape: DenseShape,
        left: &[Vec<f64>],
        right: &[Vec<f64>],
        total: usize,
    ) -> Result<Vec<Vec<f64>>, ComputeError> {
        let n = left.len();
        let output = shape.rows * shape.cols;
        let a_len = shape.rows * shape.inner;
        let b_len = shape.inner * shape.cols;
        let stride = a_len
            .checked_add(b_len)
            .and_then(|s| s.checked_add(output))
            .ok_or(ShapeOverflow)?;
        let capacity = stride
            .checked_mul(self.spec.capacity().min(total))
            .ok_or(ShapeOverflow)?;
        let session = match &mut self.session {
            Some(session) => session,
            None => self
                .session
                .insert(self.context.resident(self.spec.backend(), capacity)?),
        };
        let a = session.allocate(a_len * n)?;
        let b = session.allocate(b_len * n)?;
        let c = session.allocate(output * n)?;
        let _staging = self
            .context
            .reserve::<f64>(n * a_len.max(b_len).max(output))?;
        session.upload(a, &left.concat())?;
        session.upload(b, &right.concat())?;
        // Row-major AB has the column-major bytes of B^T A^T.
        let transposed = DenseShape {
            rows: shape.cols,
            inner: shape.inner,
            cols: shape.rows,
        };
        session.gemm_batch(c, b, a, transposed, n)?;
        let values = session.download(c)?;
        for slot in [c, b, a] {
            session.release(slot)?;
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(NonFinite("batched matrix product"));
        }
        Ok(values.chunks_exact(output).map(<[f64]>::to_vec).collect())
    }
}

impl DevicePool {
    /// Paired row-major products. One lazily opened resident session per active lane.
    pub fn batch_dense(
        &self,
        shape: DenseShape,
        left: &[Vec<f64>],
        right: &[Vec<f64>],
        policy: RetryPolicy,
    ) -> Result<(Vec<Vec<f64>>, AdaptiveReport), ComputeError> {
        self.dense_workers(shape, left.len())?
            .execute(left, right, policy)
    }

    pub(in crate::compute) fn dense_workers(
        &self,
        shape: DenseShape,
        len: usize,
    ) -> Result<DenseWorkers, ComputeError> {
        let slots = self
            .lanes()
            .map(|(spec, ctx)| {
                HybridSlot::new(
                    spec.capacity(),
                    Products {
                        spec,
                        context: ctx.clone(),
                        session: None,
                    },
                )
            })
            .collect::<Result<_, _>>()?;
        Ok(DenseWorkers {
            host: self.host.clone(),
            shape,
            len,
            slots,
        })
    }
}

/// Keep lane contexts and their arenas, not inputs, results or scheduling statistics.
pub(in crate::compute) struct DenseWorkers {
    host: ComputeContext,
    shape: DenseShape,
    len: usize,
    slots: Vec<HybridSlot<Products>>,
}

impl DenseWorkers {
    pub(in crate::compute) fn initialized(&self) -> bool {
        self.slots.iter().all(|slot| slot.worker.session.is_some())
    }

    pub(in crate::compute) fn matches(
        &self,
        shape: DenseShape,
        len: usize,
        devices: &[DeviceSpec],
    ) -> bool {
        self.shape == shape
            && self.len == len
            && self
                .slots
                .iter()
                .map(|s| s.worker.spec)
                .eq(devices.iter().copied())
    }

    pub(in crate::compute) fn execute(
        &mut self,
        left: &[Vec<f64>],
        right: &[Vec<f64>],
        policy: RetryPolicy,
    ) -> Result<(Vec<Vec<f64>>, AdaptiveReport), ComputeError> {
        let shape = self.shape;
        let DenseShape { rows, inner, cols } = shape;
        if rows == 0
            || inner == 0
            || cols == 0
            || left.len() != right.len()
            || left.len() != self.len
        {
            return Err(InvalidInput("invalid batch dimensions"));
        }
        rows.checked_mul(cols).ok_or(ShapeOverflow)?;
        for (items, width) in [
            (left, rows.checked_mul(inner)),
            (right, inner.checked_mul(cols)),
        ] {
            let width = width.ok_or(ShapeOverflow)?;
            if items.iter().any(|item| item.len() != width) {
                return Err(InvalidInput("invalid batch matrix length"));
            }
            if items.iter().flatten().any(|x| !x.is_finite()) {
                return Err(NonFinite("batch input"));
            }
        }
        let mut batch = Batch::new("fleet-dense", 0..left.len() as u64)?;
        let mut values = Vec::with_capacity(left.len());
        let report = batch.run_adaptive(
            &self.host,
            &mut self.slots,
            policy,
            |shard, worker| {
                let ids = shard.range.start as usize..shard.range.end as usize;
                let result = worker.execute(shape, &left[ids.clone()], &right[ids], left.len());
                if result.is_err() {
                    // Drop partial allocations before a retry needs the shared budget.
                    worker.session = None;
                }
                result
            },
            |_, value| {
                values.push(value);
                Ok(ControlFlow::Continue(()))
            },
        )?;
        Ok((values, report))
    }
}
