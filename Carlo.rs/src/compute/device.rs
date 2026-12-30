use serde::{Deserialize, Serialize};

#[cfg(feature = "cuda")]
use super::cuda_dense::CudaDense;
use super::{Capabilities, ComputeContext, ComputeError, Device};

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceInfo {
    pub device: Device,
    pub ordinal: Option<usize>,
    pub name: String,
    pub f64: bool,
    pub complex64: bool,
    pub max_threads: Option<usize>,
    pub available_parallelism: Option<usize>,
    pub total_memory_bytes: Option<u64>,
    pub cuda: Option<CudaCapabilities>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CudaCapabilities {
    pub compute_capability: [u32; 2],
    pub multiprocessors: u32,
    pub max_threads_per_block: u32,
    pub warp_size: u32,
    pub resident: bool,
    pub solver: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CudaMemory {
    pub ordinal: usize,
    pub free_memory_bytes: u64,
    pub total_memory_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct CudaIdentity {
    pub ordinal: usize,
    pub uuid: [u8; 16],
    pub name: String,
    pub driver_version: u32,
    pub runtime_version: u32,
    pub worker_version: u32,
    pub toolkit_version: u32,
    pub worker_features: u32,
}

pub(super) fn cuda_identity(ordinal: usize) -> Result<CudaIdentity, ComputeError> {
    #[cfg(feature = "cuda")]
    {
        CudaDense::identity(ordinal)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = ordinal;
        Err(ComputeError::Unsupported("native CUDA requires cuda"))
    }
}

pub fn devices() -> Result<Vec<DeviceInfo>, ComputeError> {
    let cpu = Capabilities::cpu();
    let devices = vec![DeviceInfo {
        device: cpu.device,
        ordinal: None,
        name: "carlo-cpu".into(),
        f64: cpu.f64,
        complex64: cpu.complex64,
        max_threads: Some(cpu.max_threads),
        available_parallelism: Some(cpu.available_parallelism),
        total_memory_bytes: None,
        cuda: None,
    }];
    #[cfg(feature = "cuda")]
    if std::env::var_os("CARLO_CUDA_WORKER").is_some() {
        let mut devices = devices;
        devices.extend(CudaDense::devices()?);
        return Ok(devices);
    }
    Ok(devices)
}

// cudaMemGetInfo requires a context. Only open one on explicit request, never during enumeration.
pub fn cuda_memory(ordinal: usize) -> Result<CudaMemory, ComputeError> {
    #[cfg(feature = "cuda")]
    {
        CudaDense::memory(ordinal)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = ordinal;
        Err(ComputeError::Unsupported("native CUDA requires cuda"))
    }
}

impl ComputeContext {
    pub fn cuda_ordinal(&self) -> Option<usize> {
        self.cuda_ordinal
    }

    pub fn with_cuda_device(
        &self,
        ordinal: usize,
        memory_limit_bytes: usize,
    ) -> Result<Self, ComputeError> {
        if memory_limit_bytes == 0 {
            return Err(ComputeError::InvalidInput("zero CUDA memory limit"));
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = ordinal;
            Err(ComputeError::Unsupported("native CUDA requires cuda"))
        }
        #[cfg(feature = "cuda")]
        {
            let count = CudaDense::devices()?.len();
            if ordinal >= count {
                return Err(ComputeError::Execution(format!(
                    "CUDA ordinal {ordinal} unavailable: {count} visible devices"
                )));
            }
            // Keep the host pool and shared accounting. This limit is not a VRAM reservation.
            let mut bound = self.clone();
            bound.cuda_ordinal = Some(ordinal);
            bound.plan.memory_limit_bytes = self.memory_limit_bytes().min(memory_limit_bytes);
            Ok(bound)
        }
    }
}
