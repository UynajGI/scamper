//! Independently budgeted CPU and native CUDA lanes sharing one host pool.
mod products;
pub(super) use products::DenseWorkers;

use std::collections::BTreeSet;
use std::ops::{ControlFlow, Range};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::adaptive::{AdaptiveReport, RetryPolicy};
use super::hybrid::HybridSlot;
use super::resident::ResidentBackend;
use super::{Batch, ComputeContext, ComputeError, Usage};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "backend", rename_all = "snake_case", deny_unknown_fields)]
pub enum DeviceSpec {
    Cpu {
        capacity: usize,
        memory_limit_bytes: usize,
    },
    CudaNative {
        ordinal: usize,
        capacity: usize,
        memory_limit_bytes: usize,
    },
}

impl DeviceSpec {
    pub fn capacity(self) -> usize {
        match self {
            Self::Cpu { capacity, .. } | Self::CudaNative { capacity, .. } => capacity,
        }
    }

    pub fn memory_limit_bytes(self) -> usize {
        match self {
            Self::Cpu {
                memory_limit_bytes, ..
            }
            | Self::CudaNative {
                memory_limit_bytes, ..
            } => memory_limit_bytes,
        }
    }

    pub fn backend(self) -> ResidentBackend {
        match self {
            Self::Cpu { .. } => ResidentBackend::Cpu,
            Self::CudaNative { .. } => ResidentBackend::CudaNative,
        }
    }
}

#[derive(Debug)]
pub struct DevicePool {
    host: ComputeContext,
    lanes: Vec<(DeviceSpec, ComputeContext)>,
}

impl DevicePool {
    pub fn new(host: &ComputeContext, devices: &[DeviceSpec]) -> Result<Self, ComputeError> {
        if devices.is_empty() {
            return Err(ComputeError::InvalidInput("empty device pool"));
        }
        let mut ordinals = BTreeSet::new();
        let mut window = 0usize;
        for &spec in devices {
            if spec.capacity() == 0 || spec.memory_limit_bytes() == 0 {
                return Err(ComputeError::InvalidInput("zero device capacity or budget"));
            }
            window = window
                .checked_add(spec.capacity())
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or(ComputeError::ShapeOverflow)?;
            if let DeviceSpec::CudaNative { ordinal, .. } = spec {
                if !ordinals.insert(ordinal) {
                    return Err(ComputeError::InvalidInput("duplicate CUDA ordinal"));
                }
                if host.cuda_ordinal().is_some_and(|bound| bound != ordinal) {
                    return Err(ComputeError::InvalidInput(
                        "pool conflicts with bound CUDA device",
                    ));
                }
            }
        }
        if !ordinals.is_empty() {
            if !cfg!(feature = "cuda") {
                return Err(ComputeError::Unsupported("native CUDA requires cuda"));
            }
            let inventory = super::device::devices()?;
            for ordinal in ordinals {
                if !inventory.iter().any(|d| d.ordinal == Some(ordinal)) {
                    return Err(ComputeError::Execution(format!(
                        "CUDA ordinal {ordinal} unavailable"
                    )));
                }
            }
        }
        let lanes = devices
            .iter()
            .map(|&spec| {
                let mut ctx = host.clone();
                ctx.cuda_ordinal = match spec {
                    DeviceSpec::Cpu { .. } => None,
                    DeviceSpec::CudaNative { ordinal, .. } => Some(ordinal),
                };
                ctx.plan.memory_limit_bytes =
                    host.memory_limit_bytes().min(spec.memory_limit_bytes());
                ctx.usage = Arc::new(Usage {
                    parent: Some((Arc::clone(&host.usage), host.memory_limit_bytes())),
                    ..Usage::default()
                });
                (spec, ctx)
            })
            .collect();
        Ok(Self {
            host: host.clone(),
            lanes,
        })
    }

    pub fn lanes(&self) -> impl ExactSizeIterator<Item = (DeviceSpec, &ComputeContext)> {
        self.lanes.iter().map(|(spec, ctx)| (*spec, ctx))
    }

    /// Worker state is exclusive to one lane. Only the commit closure may publish results.
    pub fn run<W: Send, T: Send>(
        &self,
        batch: &mut Batch,
        policy: RetryPolicy,
        mut init: impl FnMut(DeviceSpec, &ComputeContext) -> Result<W, ComputeError>,
        evaluate: impl Fn(&mut W, Range<u64>) -> Result<Vec<T>, ComputeError> + Sync + Send,
        commit: impl FnMut(u64, T) -> Result<ControlFlow<()>, ComputeError>,
    ) -> Result<AdaptiveReport, ComputeError> {
        let mut slots = self
            .lanes()
            .map(|(spec, ctx)| HybridSlot::new(spec.capacity(), Some(init(spec, ctx)?)))
            .collect::<Result<Vec<_>, _>>()?;
        batch.run_adaptive(
            &self.host,
            &mut slots,
            policy,
            |shard, worker| {
                let state = worker
                    .as_mut()
                    .ok_or(ComputeError::InvalidInput("retired pool worker"))?;
                let result = evaluate(state, shard.range.clone());
                if matches!(result, Err(ComputeError::Execution(_))) {
                    // Release resident sessions before another lane needs the shared budget.
                    *worker = None;
                }
                result
            },
            commit,
        )
    }

    /// The evaluator must return exactly one value per input ID and tolerate replay.
    pub fn map<T: Send>(
        &self,
        len: usize,
        policy: RetryPolicy,
        evaluate: impl Fn(&ComputeContext, ResidentBackend, Range<usize>) -> Result<Vec<T>, ComputeError>
            + Sync
            + Send,
    ) -> Result<(Vec<T>, AdaptiveReport), ComputeError> {
        let mut batch = Batch::new("fleet-map", 0..len as u64)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(len)
            .map_err(|_| ComputeError::ShapeOverflow)?;
        let report = self.run(
            &mut batch,
            policy,
            |spec, ctx| Ok((ctx.clone(), spec.backend())),
            |(ctx, backend), range| {
                evaluate(ctx, *backend, range.start as usize..range.end as usize)
            },
            |_, value| {
                values.push(value);
                Ok(ControlFlow::Continue(()))
            },
        )?;
        Ok((values, report))
    }
}
