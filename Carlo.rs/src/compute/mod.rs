use std::mem::size_of;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use serde::{Deserialize, Serialize};

pub mod adaptive;
pub mod array;
pub mod batch;
pub mod buffer;
pub mod calibration;
#[cfg(feature = "cuda")]
mod cuda_dense;
pub mod dense;
pub mod device;
pub mod device_fft;
mod event;
pub mod fft;
pub mod fleet;
pub mod graph;
pub mod hybrid;
pub mod linalg;
pub mod operator;
pub mod pool;
pub mod random;
pub mod resident;
pub mod selection;
pub mod solver;
pub mod sparse;
#[cfg(feature = "gpu-wgpu")]
mod vulkan;
#[cfg(feature = "gpu-wgpu")]
mod vulkan_dense;
pub mod words;

pub use batch::{Batch, BatchCheckpoint, ChainBoundaries, CheckpointMode, WorkerPlan};
pub use buffer::{Buffer, BufferView, BufferViewMut};
pub use event::Event;
pub use nalgebra::DMatrix;
pub use operator::{Operator, OperatorPlan, OperatorRegistry, PreparedOperator};
pub use random::RngEvent;
pub type Complex64 = nalgebra::Complex<f64>;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ComputeError {
    #[error("invalid compute input: {0}")]
    InvalidInput(&'static str),
    #[error("shape, index or byte count exceeds addressable memory")]
    ShapeOverflow,
    #[error("non-finite value in {0}")]
    NonFinite(&'static str),
    #[error("unsupported compute capability: {0}")]
    Unsupported(&'static str),
    #[error("compute allocation needs {requested} bytes, {available} bytes available")]
    BudgetExceeded { requested: usize, available: usize },
    #[error("compute execution failed: {0}")]
    Execution(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Device {
    Cpu,
    Gpu,
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ComputeConfig {
    pub device: Device,
    pub threads: usize,
    pub memory_limit_bytes: usize,
}

impl Default for ComputeConfig {
    fn default() -> Self {
        Self {
            device: Device::Cpu,
            threads: 1,
            memory_limit_bytes: usize::MAX,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ExecutionPlan {
    pub requested: Device,
    pub device: Device,
    pub threads: usize,
    pub memory_limit_bytes: usize,
    pub reason: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Capabilities {
    pub device: Device,
    pub max_threads: usize,
    pub available_parallelism: usize,
    pub f64: bool,
    pub complex64: bool,
}

impl Capabilities {
    pub fn cpu() -> Self {
        Self {
            device: Device::Cpu,
            max_threads: rayon::max_num_threads(),
            available_parallelism: std::thread::available_parallelism().map_or(1, usize::from),
            f64: true,
            complex64: true,
        }
    }
}

impl ComputeConfig {
    pub fn plan(self) -> Result<ExecutionPlan, ComputeError> {
        if self.threads == 0 || self.threads > rayon::max_num_threads() {
            return Err(ComputeError::InvalidInput("unsupported CPU thread count"));
        }
        if self.memory_limit_bytes == 0 {
            return Err(ComputeError::InvalidInput("zero compute memory limit"));
        }
        let reason = match self.device {
            Device::Cpu => "requested_cpu",
            Device::Auto => "only_cpu_available",
            Device::Gpu => return Err(ComputeError::Unsupported("GPU backend not enabled")),
        };
        Ok(ExecutionPlan {
            requested: self.device,
            device: Device::Cpu,
            threads: self.threads,
            memory_limit_bytes: self.memory_limit_bytes,
            reason,
        })
    }

    pub fn build(self) -> Result<ComputeContext, ComputeError> {
        let plan = self.plan()?;
        let pool = if plan.threads == 1 {
            None
        } else {
            let pool = ThreadPoolBuilder::new()
                .num_threads(plan.threads)
                .thread_name(|i| format!("carlo-compute-{i}"))
                .build()
                .map_err(|e| ComputeError::Execution(e.to_string()))?;
            Some(Arc::new(pool))
        };
        Ok(ComputeContext::new(plan, pool))
    }
}

#[derive(Debug, Default)]
struct Usage {
    live: AtomicUsize,
    peak: AtomicUsize,
    parent: Option<(Arc<Usage>, usize)>,
}

impl Usage {
    fn reserve(&self, bytes: usize, limit: usize) -> Result<(), ComputeError> {
        let previous = self
            .live
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |live| {
                live.checked_add(bytes).filter(|&total| total <= limit)
            })
            .map_err(|live| ComputeError::BudgetExceeded {
                requested: bytes,
                available: limit.saturating_sub(live),
            })?;
        if let Some((parent, cap)) = &self.parent {
            if let Err(error) = parent.reserve(bytes, *cap) {
                self.live.fetch_sub(bytes, Ordering::Relaxed);
                return Err(error);
            }
        }
        self.peak.fetch_max(previous + bytes, Ordering::Relaxed);
        Ok(())
    }

    fn release(&self, bytes: usize) {
        self.live.fetch_sub(bytes, Ordering::Relaxed);
        if let Some((parent, _)) = &self.parent {
            parent.release(bytes);
        }
    }
}

#[must_use = "hold the reservation for the lifetime of the allocation"]
#[derive(Debug)]
pub struct MemoryReservation {
    usage: Arc<Usage>,
    bytes: usize,
}

impl MemoryReservation {
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        self.usage.release(self.bytes);
    }
}

#[derive(Debug, Clone)]
pub struct ComputeContext {
    plan: ExecutionPlan,
    pool: Option<Arc<ThreadPool>>,
    usage: Arc<Usage>,
    cuda_ordinal: Option<usize>,
}

impl ComputeContext {
    fn new(plan: ExecutionPlan, pool: Option<Arc<ThreadPool>>) -> Self {
        Self {
            plan,
            pool,
            usage: Arc::default(),
            cuda_ordinal: None,
        }
    }

    pub fn serial() -> Self {
        Self::new(
            ExecutionPlan {
                requested: Device::Cpu,
                device: Device::Cpu,
                threads: 1,
                memory_limit_bytes: usize::MAX,
                reason: "requested_cpu",
            },
            None,
        )
    }

    pub fn cpu(threads: usize, memory_limit_bytes: usize) -> Result<Self, ComputeError> {
        ComputeConfig {
            device: Device::Cpu,
            threads,
            memory_limit_bytes,
        }
        .build()
    }

    pub fn plan(&self) -> ExecutionPlan {
        self.plan
    }

    pub fn threads(&self) -> usize {
        self.plan.threads
    }

    pub fn memory_limit_bytes(&self) -> usize {
        self.plan.memory_limit_bytes
    }

    pub fn reserved_bytes(&self) -> usize {
        // A sibling with a wider budget may have exhausted this view's entire limit.
        let live = self.usage.live.load(Ordering::Relaxed);
        live.min(self.memory_limit_bytes())
    }

    pub fn peak_reserved_bytes(&self) -> usize {
        let peak = self.usage.peak.load(Ordering::Relaxed);
        peak.min(self.memory_limit_bytes())
    }

    pub fn reserve<T>(&self, len: usize) -> Result<MemoryReservation, ComputeError> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or(ComputeError::ShapeOverflow)?;
        self.reserve_bytes(bytes)
    }

    pub fn reserve_bytes(&self, bytes: usize) -> Result<MemoryReservation, ComputeError> {
        if bytes > isize::MAX as usize {
            return Err(ComputeError::ShapeOverflow);
        }
        self.usage.reserve(bytes, self.memory_limit_bytes())?;
        Ok(MemoryReservation {
            usage: Arc::clone(&self.usage),
            bytes,
        })
    }

    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.pool {
            Some(pool) => pool.install(f),
            None => f(),
        }
    }

    pub fn for_each_mut<T: Send>(&self, items: &mut [T], f: impl Fn(usize, &mut T) + Sync + Send) {
        match &self.pool {
            Some(pool) => pool.install(|| {
                items
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(i, item)| f(i, item));
            }),
            None => items
                .iter_mut()
                .enumerate()
                .for_each(|(i, item)| f(i, item)),
        }
    }

    pub fn for_each_pair_mut<T: Send, U: Send>(
        &self,
        left: &mut [T],
        right: &mut [U],
        f: impl Fn(usize, &mut T, &mut U) + Sync + Send,
    ) -> Result<(), ComputeError> {
        if left.len() != right.len() {
            return Err(ComputeError::InvalidInput("unequal paired slice lengths"));
        }
        match &self.pool {
            Some(pool) => pool.install(|| {
                left.par_iter_mut()
                    .zip(right.par_iter_mut())
                    .enumerate()
                    .for_each(|(i, (x, y))| f(i, x, y));
            }),
            None => {
                for (i, (x, y)) in left.iter_mut().zip(right).enumerate() {
                    f(i, x, y);
                }
            }
        }
        Ok(())
    }

    pub fn map_indexed_mut<T: Send, U: Send>(
        &self,
        items: &mut [T],
        f: impl Fn(usize, &mut T) -> U + Sync + Send,
    ) -> Vec<U> {
        match &self.pool {
            Some(pool) => pool.install(|| {
                items
                    .par_iter_mut()
                    .enumerate()
                    .map(|(i, item)| f(i, item))
                    .collect()
            }),
            None => items
                .iter_mut()
                .enumerate()
                .map(|(i, item)| f(i, item))
                .collect(),
        }
    }

    pub fn map_indexed<T: Send>(&self, len: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
        match &self.pool {
            Some(pool) => pool.install(|| (0..len).into_par_iter().map(f).collect()),
            None => (0..len).map(f).collect(),
        }
    }
}
