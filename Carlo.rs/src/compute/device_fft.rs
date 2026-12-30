//! Reusable full-axis FFTs over consecutive row-major tensors.

use serde::{Deserialize, Serialize};

use super::fft::{FftDirection, FftNormalization, FftPlan};
use super::{Complex64, ComputeContext, ComputeError, MemoryReservation};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FftBackend {
    Cpu,
    CudaNative,
}

#[derive(Debug)]
enum Engine {
    Cpu(FftPlan),
    #[cfg(feature = "cuda")]
    Cuda {
        plan: Box<super::cuda_dense::CudaDense>,
        _workspace: MemoryReservation,
    },
}

/// A fixed number of independent tensors sharing one transform plan.
#[derive(Debug)]
pub struct BatchedFft {
    shape: Vec<usize>,
    batch: usize,
    elements: usize,
    engine: Engine,
    _buffers: MemoryReservation,
}

impl ComputeContext {
    /// Prepare a one-, two- or three-dimensional FFT without transforming the batch axis.
    pub fn prepare_fft(
        &self,
        backend: FftBackend,
        shape: &[usize],
        batch: usize,
    ) -> Result<BatchedFft, ComputeError> {
        if !(1..=3).contains(&shape.len()) || shape.contains(&0) || batch == 0 {
            return Err(ComputeError::InvalidInput("invalid FFT shape or batch"));
        }
        // All factors are positive, so this also bounds each dimension and batch.
        let elements = shape.iter().try_fold(batch, |n, &length| {
            n.checked_mul(length)
                .filter(|&count| i32::try_from(count).is_ok())
                .ok_or(ComputeError::ShapeOverflow)
        })?;
        let (engine, buffers) = match backend {
            FftBackend::Cpu => {
                // FftPlan accounts for its own tables and per-call scratch.
                let output = self.reserve::<Complex64>(elements)?;
                let plan = FftPlan::new(self, shape, &[0, 1, 2][..shape.len()])?;
                (Engine::Cpu(plan), output)
            }
            #[cfg(feature = "cuda")]
            FftBackend::CudaNative => {
                // In-place device buffer, host staging buffer and Rust output.
                let slots = elements.checked_mul(3).ok_or(ComputeError::ShapeOverflow)?;
                let buffers = self.reserve::<Complex64>(slots)?;
                let limit = self.memory_limit_bytes() - self.reserved_bytes();
                let ordinal = self.cuda_ordinal();
                let plan = super::cuda_dense::CudaDense::fft(shape, batch, limit, ordinal)?;
                let workspace = self.reserve_bytes(plan.workspace_bytes())?;
                let engine = Engine::Cuda {
                    plan: Box::new(plan),
                    _workspace: workspace,
                };
                (engine, buffers)
            }
            #[cfg(not(feature = "cuda"))]
            FftBackend::CudaNative => {
                return Err(ComputeError::Unsupported("CUDA FFT requires cuda"));
            }
        };
        Ok(BatchedFft {
            shape: shape.to_vec(),
            batch,
            elements,
            engine,
            _buffers: buffers,
        })
    }
}

impl BatchedFft {
    pub fn name(&self) -> &str {
        match &self.engine {
            Engine::Cpu(_) => "carlo-cpu",
            #[cfg(feature = "cuda")]
            Engine::Cuda { plan, .. } => plan.name(),
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn batch(&self) -> usize {
        self.batch
    }

    /// Transform exactly the prepared batch, leaving the input unchanged.
    pub fn transform(
        &mut self,
        values: &[Complex64],
        direction: FftDirection,
        normalization: FftNormalization,
    ) -> Result<Vec<Complex64>, ComputeError> {
        if values.len() != self.elements {
            return Err(ComputeError::InvalidInput("incorrect FFT batch length"));
        }
        match &mut self.engine {
            Engine::Cpu(plan) => {
                let mut output = Vec::new();
                output
                    .try_reserve_exact(self.elements)
                    .map_err(|e| ComputeError::Execution(e.to_string()))?;
                output.extend_from_slice(values);
                // The checked CPU transform validates both input and output.
                plan.transform(&mut output, direction, normalization)?;
                Ok(output)
            }
            #[cfg(feature = "cuda")]
            Engine::Cuda { plan, .. } => {
                if values
                    .iter()
                    .any(|z| !z.re.is_finite() || !z.im.is_finite())
                {
                    return Err(ComputeError::NonFinite("FFT"));
                }
                let mut output = plan.transform(values, direction == FftDirection::Inverse)?;
                if output.len() != self.elements {
                    return Err(ComputeError::Execution(
                        "incorrect CUDA FFT output length".into(),
                    ));
                }
                let scale = normalization.scale(direction, self.elements / self.batch);
                for z in &mut output {
                    *z *= scale;
                    if !z.re.is_finite() || !z.im.is_finite() {
                        return Err(ComputeError::NonFinite("FFT"));
                    }
                }
                Ok(output)
            }
        }
    }
}
