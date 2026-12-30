//! Exact u32 operations. Model execution and integer-kernel placement are independent.

use std::mem::size_of;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::{ComputeContext, ComputeError};

pub const MAX_WORD_OPS: usize = 64;
const WORKSPACE_PER_INSTRUCTION: usize = 2 * size_of::<u32>();
const WORKSPACE_PER_WORD: usize = 6 * size_of::<u32>();

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WordBackend {
    Cpu,
    VulkanSoftware,
    VulkanGpu,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WordDevice {
    pub backend: WordBackend,
    pub name: String,
    pub driver: String,
    pub max_elements: usize,
}

impl WordDevice {
    fn cpu() -> Self {
        Self {
            backend: WordBackend::Cpu,
            name: std::env::consts::ARCH.into(),
            driver: "carlo-cpu".into(),
            max_elements: isize::MAX as usize / size_of::<u32>(),
        }
    }
}

pub fn word_devices() -> Result<Vec<WordDevice>, ComputeError> {
    let cpu = WordDevice::cpu();
    #[cfg(feature = "gpu-wgpu")]
    {
        let mut devices = vec![cpu];
        devices.extend(super::vulkan::devices()?);
        Ok(devices)
    }
    #[cfg(not(feature = "gpu-wgpu"))]
    Ok(vec![cpu])
}

/// The discriminants are also the instruction codes in the WGSL kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u32)]
pub enum WordOp {
    And = 0,
    Or = 1,
    Xor = 2,
    WrappingAdd = 3,
    WrappingSub = 4,
    HammingDistance = 5,
}

impl WordOp {
    fn apply(self, x: u32, y: u32) -> u32 {
        match self {
            Self::And => x & y,
            Self::Or => x | y,
            Self::Xor => x ^ y,
            Self::WrappingAdd => x.wrapping_add(y),
            Self::WrappingSub => x.wrapping_sub(y),
            Self::HammingDistance => (x ^ y).count_ones(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct WordPlan {
    pub backend: WordBackend,
    pub elements: usize,
    pub operations: usize,
    pub chunk_elements: usize,
    pub chunks: usize,
    pub output_bytes: usize,
    pub workspace_bytes: usize,
    /// Logical payload across all dispatches, independent of driver staging.
    pub upload_bytes: usize,
    pub readback_bytes: usize,
}

#[derive(Debug, Serialize)]
pub struct WordRun {
    pub plan: WordPlan,
    pub elapsed_ns: u128,
    pub values: Vec<u32>,
}

enum Engine {
    Cpu(WordDevice),
    #[cfg(feature = "gpu-wgpu")]
    Vulkan(Box<super::vulkan::Vulkan>),
}

pub struct WordExecutor {
    context: ComputeContext,
    engine: Engine,
}

impl ComputeContext {
    pub fn words(&self, backend: WordBackend) -> Result<WordExecutor, ComputeError> {
        let engine = match backend {
            WordBackend::Cpu => Engine::Cpu(WordDevice::cpu()),
            WordBackend::VulkanSoftware | WordBackend::VulkanGpu => {
                #[cfg(feature = "gpu-wgpu")]
                {
                    Engine::Vulkan(Box::new(super::vulkan::Vulkan::open(backend)?))
                }
                #[cfg(not(feature = "gpu-wgpu"))]
                return Err(ComputeError::Unsupported(
                    "enable gpu-wgpu for Vulkan word operations",
                ));
            }
        };
        Ok(WordExecutor {
            context: self.clone(),
            engine,
        })
    }
}

impl WordExecutor {
    pub fn info(&self) -> &WordDevice {
        match &self.engine {
            Engine::Cpu(info) => info,
            #[cfg(feature = "gpu-wgpu")]
            Engine::Vulkan(engine) => engine.info(),
        }
    }

    pub fn plan(&self, elements: usize, ops: &[WordOp]) -> Result<WordPlan, ComputeError> {
        if ops.is_empty() || ops.len() > MAX_WORD_OPS {
            return Err(ComputeError::InvalidInput(
                "expected 1 to 64 word operations",
            ));
        }
        let output_bytes = elements
            .checked_mul(size_of::<u32>())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(ComputeError::ShapeOverflow)?;
        let available = self.context.memory_limit_bytes() - self.context.reserved_bytes();
        let remaining =
            available
                .checked_sub(output_bytes)
                .ok_or(ComputeError::BudgetExceeded {
                    requested: output_bytes,
                    available,
                })?;
        let device = self.info();
        let (chunk_elements, workspace_bytes) = if elements == 0
            || device.backend == WordBackend::Cpu
        {
            (elements, 0)
        } else {
            // Bound the device buffers, staging, host conversion and one returned
            // chunk. The caller's inputs and driver-private memory are external.
            let fixed = ops.len() * WORKSPACE_PER_INSTRUCTION;
            let per_element = WORKSPACE_PER_WORD;
            let capacity = remaining.min(isize::MAX as usize).saturating_sub(fixed) / per_element;
            if capacity == 0 {
                return Err(ComputeError::BudgetExceeded {
                    requested: fixed + per_element,
                    available: remaining,
                });
            }
            let width = capacity.min(device.max_elements).min(elements);
            if width == 0 {
                return Err(ComputeError::Unsupported(
                    "device has no word dispatch capacity",
                ));
            }
            (width, fixed + width * per_element)
        };
        let chunks = elements.div_ceil(chunk_elements.max(1));
        let (upload_bytes, readback_bytes) = if device.backend == WordBackend::Cpu {
            (0, 0)
        } else {
            let upload = chunks
                .checked_mul(std::mem::size_of_val(ops))
                .and_then(|programs| programs.checked_add(2 * output_bytes))
                .ok_or(ComputeError::ShapeOverflow)?;
            (upload, output_bytes)
        };
        Ok(WordPlan {
            backend: device.backend,
            elements,
            operations: ops.len(),
            chunk_elements,
            chunks,
            upload_bytes,
            readback_bytes,
            output_bytes,
            workspace_bytes,
        })
    }

    /// Stream packed pairs through the same u32 instruction set. The reducer
    /// receives one exact distance per u64 pair in input order, even across chunks.
    pub fn fold_hamming_u64<T>(
        &self,
        count: usize,
        pair: impl Fn(usize) -> (u64, u64),
        mut state: T,
        mut reduce: impl FnMut(T, usize, u32) -> T,
    ) -> Result<T, ComputeError> {
        if count == 0 {
            return Ok(state);
        }
        let available = self.context.memory_limit_bytes() - self.context.reserved_bytes();
        let (fixed, scratch) = match self.info().backend {
            WordBackend::Cpu => (0, 0),
            _ => (WORKSPACE_PER_INSTRUCTION, WORKSPACE_PER_WORD),
        };
        let bytes_per_pair = 2 * (3 * size_of::<u32>() + scratch);
        let width = count
            .min(available.saturating_sub(fixed) / bytes_per_pair)
            .min(self.info().max_elements / 2)
            .min(1 << 18);
        if width == 0 {
            return Err(ComputeError::BudgetExceeded {
                requested: fixed + bytes_per_pair,
                available,
            });
        }
        let mut left = self.context.filled_buffer(&[width, 2], 0u32)?;
        let mut right = self.context.filled_buffer(&[width, 2], 0u32)?;
        for start in (0..count).step_by(width) {
            let n = width.min(count - start);
            let x = &mut left.as_mut_slice()[..2 * n];
            let y = &mut right.as_mut_slice()[..2 * n];
            for i in 0..n {
                let (a, b) = pair(start + i);
                x[2 * i] = a as u32;
                x[2 * i + 1] = (a >> 32) as u32;
                y[2 * i] = b as u32;
                y[2 * i + 1] = (b >> 32) as u32;
            }
            let distances = self.run(x, y, &[WordOp::HammingDistance])?;
            for (i, &[low, high]) in distances.as_chunks::<2>().0.iter().enumerate() {
                state = reduce(state, start + i, low + high);
            }
        }
        Ok(state)
    }

    /// At each index the accumulator starts at `left[i]`. Every operation
    /// uses the current accumulator and the original `right[i]` in that order.
    pub fn run(
        &self,
        left: &[u32],
        right: &[u32],
        ops: &[WordOp],
    ) -> Result<Vec<u32>, ComputeError> {
        Ok(self.run_profiled(left, right, ops)?.values)
    }

    /// End-to-end wall time from planning to readback, excluding device creation.
    pub fn run_profiled(
        &self,
        left: &[u32],
        right: &[u32],
        ops: &[WordOp],
    ) -> Result<WordRun, ComputeError> {
        let start = Instant::now();
        if left.len() != right.len() {
            return Err(ComputeError::InvalidInput("unequal word array lengths"));
        }
        let plan = self.plan(left.len(), ops)?;
        let _output = self.context.reserve_bytes(plan.output_bytes)?;
        let _scratch = self.context.reserve_bytes(plan.workspace_bytes)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(plan.elements)
            .map_err(|e| ComputeError::Execution(e.to_string()))?;
        match &self.engine {
            Engine::Cpu(_) => {
                values.extend_from_slice(left);
                self.context.for_each_mut(&mut values, |i, word| {
                    *word = ops.iter().fold(*word, |x, op| op.apply(x, right[i]));
                });
            }
            #[cfg(feature = "gpu-wgpu")]
            Engine::Vulkan(engine) => {
                let width = plan.chunk_elements.max(1);
                for (a, b) in left.chunks(width).zip(right.chunks(width)) {
                    let result = engine.run(a, b, ops)?;
                    if result.len() != a.len() {
                        return Err(ComputeError::Execution(
                            "Vulkan readback length mismatch".into(),
                        ));
                    }
                    values.extend_from_slice(&result);
                }
            }
        }
        Ok(WordRun {
            plan,
            elapsed_ns: start.elapsed().as_nanos(),
            values,
        })
    }
}
