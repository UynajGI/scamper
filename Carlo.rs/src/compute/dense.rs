use super::{ComputeContext, ComputeError, MemoryReservation};
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenseBackend {
    Cpu,
    VulkanSoftware,
    VulkanGpu,
    CudaCupy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DenseShape {
    pub rows: usize,
    pub inner: usize,
    pub cols: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DensePlan {
    pub backend: DenseBackend,
    pub shape: DenseShape,
    pub workspace_bytes: usize,
    pub initial_upload_bytes: usize,
    pub upload_bytes: usize,
    pub readback_bytes: usize,
}

#[derive(Debug, Serialize)]
pub struct DenseRun {
    pub elapsed_ns: u128,
    pub values: Vec<f64>,
}

enum Engine {
    Cpu(ComputeContext, Vec<f64>),
    #[cfg(feature = "gpu-wgpu")]
    Vulkan(Box<super::vulkan_dense::VulkanDense>),
    #[cfg(feature = "cuda")]
    Cuda(Box<super::cuda_dense::CudaDense>),
}

/// Fixed row-major left operand. Applications may replace the right operand
/// without changing its shape or uploading the left operand again.
pub struct DenseMatrix {
    plan: DensePlan,
    engine: Engine,
    _reservation: MemoryReservation,
}

impl std::fmt::Debug for DenseMatrix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DenseMatrix")
            .field("plan", &self.plan)
            .field("device", &self.name())
            .finish_non_exhaustive()
    }
}

fn matrix_bytes(rows: usize, cols: usize) -> Result<usize, ComputeError> {
    rows.checked_mul(cols)
        .filter(|&len| u32::try_from(len).is_ok())
        .and_then(|len| len.checked_mul(size_of::<f64>()))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(ComputeError::ShapeOverflow)
}

fn validate(values: &[f64], expected: usize, operand: &'static str) -> Result<(), ComputeError> {
    if values.len() != expected {
        return Err(ComputeError::InvalidInput(operand));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(ComputeError::NonFinite(operand));
    }
    Ok(())
}

impl ComputeContext {
    /// Static resource preview. No driver or worker is started here.
    pub fn plan_dense(
        &self,
        backend: DenseBackend,
        shape: DenseShape,
    ) -> Result<DensePlan, ComputeError> {
        let DenseShape { rows, inner, cols } = shape;
        if rows == 0 || inner == 0 || cols == 0 {
            return Err(ComputeError::InvalidInput("empty dense dimension"));
        }
        let left = matrix_bytes(rows, inner)?;
        let right = matrix_bytes(inner, cols)?;
        let out = matrix_bytes(rows, cols)?;
        match backend {
            DenseBackend::VulkanSoftware | DenseBackend::VulkanGpu
                if !cfg!(feature = "gpu-wgpu") =>
            {
                return Err(ComputeError::Unsupported("Vulkan dense requires gpu-wgpu"));
            }
            DenseBackend::CudaCupy if !cfg!(feature = "cuda") => {
                return Err(ComputeError::Unsupported("CUDA CuPy requires cuda"));
            }
            _ => {}
        }
        // The initial upload can still be queued when the first right operand arrives.
        let buffers = if backend == DenseBackend::Cpu {
            [left, out, 0, 0, 0, 0, 0]
        } else {
            [left, right, out, left, right, out, out]
        };
        let workspace_bytes = buffers
            .into_iter()
            .try_fold(0usize, usize::checked_add)
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(ComputeError::ShapeOverflow)?;
        let available = self.memory_limit_bytes() - self.reserved_bytes();
        if workspace_bytes > available {
            return Err(ComputeError::BudgetExceeded {
                requested: workspace_bytes,
                available,
            });
        }
        let (initial_upload_bytes, upload_bytes, readback_bytes) = match backend {
            DenseBackend::Cpu => (0, 0, 0),
            _ => (left, right, out),
        };
        Ok(DensePlan {
            backend,
            shape,
            workspace_bytes,
            initial_upload_bytes,
            upload_bytes,
            readback_bytes,
        })
    }

    pub fn prepare_dense(
        &self,
        backend: DenseBackend,
        shape: DenseShape,
        left: &[f64],
    ) -> Result<DenseMatrix, ComputeError> {
        let plan = self.plan_dense(backend, shape)?;
        validate(left, shape.rows * shape.inner, "dense left")?;
        let reservation = self.reserve_bytes(plan.workspace_bytes)?;
        let engine =
            match backend {
                DenseBackend::Cpu => Engine::Cpu(self.clone(), left.to_vec()),
                #[cfg(feature = "gpu-wgpu")]
                DenseBackend::VulkanSoftware | DenseBackend::VulkanGpu => {
                    Engine::Vulkan(Box::new(super::vulkan_dense::VulkanDense::new(
                        backend == DenseBackend::VulkanSoftware,
                        shape.rows,
                        shape.inner,
                        shape.cols,
                        left,
                    )?))
                }
                #[cfg(feature = "cuda")]
                DenseBackend::CudaCupy => Engine::Cuda(Box::new(
                    super::cuda_dense::CudaDense::new(shape.rows, shape.inner, shape.cols, left)?,
                )),
                #[cfg(not(all(feature = "gpu-wgpu", feature = "cuda")))]
                _ => return Err(ComputeError::Unsupported("dense backend disabled")),
            };
        Ok(DenseMatrix {
            plan,
            engine,
            _reservation: reservation,
        })
    }
}

impl DenseMatrix {
    pub fn plan(&self) -> DensePlan {
        self.plan
    }

    pub fn name(&self) -> &str {
        match &self.engine {
            Engine::Cpu(..) => "carlo-cpu",
            #[cfg(feature = "gpu-wgpu")]
            Engine::Vulkan(engine) => engine.name(),
            #[cfg(feature = "cuda")]
            Engine::Cuda(engine) => engine.name(),
        }
    }

    pub fn apply(&mut self, right: &[f64]) -> Result<Vec<f64>, ComputeError> {
        let DenseShape { rows, inner, cols } = self.plan.shape;
        validate(right, inner * cols, "dense right")?;
        let result = match &mut self.engine {
            Engine::Cpu(context, left) => context.map_indexed(rows * cols, |i| {
                let offset = (i / cols) * inner;
                let mut sum = 0.0;
                let mut correction = 0.0;
                for k in 0..inner {
                    let term = left[offset + k] * right[k * cols + i % cols] - correction;
                    let next = sum + term;
                    correction = (next - sum) - term;
                    sum = next;
                }
                sum
            }),
            #[cfg(feature = "gpu-wgpu")]
            Engine::Vulkan(engine) => engine.apply(right)?,
            #[cfg(feature = "cuda")]
            Engine::Cuda(engine) => engine.apply(right)?,
        };
        validate(&result, rows * cols, "dense output")?;
        Ok(result)
    }

    pub fn apply_profiled(&mut self, right: &[f64]) -> Result<DenseRun, ComputeError> {
        let start = Instant::now();
        let values = self.apply(right)?;
        Ok(DenseRun {
            elapsed_ns: start.elapsed().as_nanos(),
            values,
        })
    }
}
