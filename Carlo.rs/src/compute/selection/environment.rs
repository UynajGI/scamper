use std::collections::{BTreeMap, BTreeSet};
use std::env::consts::{ARCH, OS};
use std::fs::File;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::compute::device::{cuda_identity, CudaIdentity};
use crate::compute::fleet::DeviceSpec;
use crate::compute::{Capabilities, ComputeContext, ComputeError};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Environment {
    cpu_model: String,
    architecture: String,
    os: String,
    available_parallelism: usize,
    threads: usize,
    memory_limit_bytes: usize,
    debug_assertions: bool,
    carlo_version: String,
    #[serde(default)]
    build_sha256: Option<String>,
    #[serde(default)]
    cuda_worker_sha256: Option<String>,
    cuda: Vec<CudaIdentity>,
    nvidia_driver: Option<String>,
}

impl Environment {
    pub fn capture(
        host: &ComputeContext,
        layouts: &[Vec<DeviceSpec>],
    ) -> Result<Self, ComputeError> {
        Self::capture_cached(host, layouts, &mut BTreeMap::new())
    }

    pub(super) fn capture_cached(
        host: &ComputeContext,
        layouts: &[Vec<DeviceSpec>],
        identities: &mut BTreeMap<usize, CudaIdentity>,
    ) -> Result<Self, ComputeError> {
        let ordinals: BTreeSet<_> = layouts
            .iter()
            .flatten()
            .filter_map(|spec| match *spec {
                DeviceSpec::CudaNative { ordinal, .. } => Some(ordinal),
                DeviceSpec::Cpu { .. } => None,
            })
            .collect();
        if let Some(bound) = host.cuda_ordinal() {
            if ordinals.iter().any(|&id| id != bound) {
                return Err(ComputeError::InvalidInput(
                    "layout conflicts with bound CUDA device",
                ));
            }
        }
        // The executable can be replaced even when device identities are cached.
        let cuda_worker_sha256 = (!ordinals.is_empty()).then(worker_sha256).transpose()?;

        let mut cuda = Vec::with_capacity(ordinals.len());
        for ordinal in ordinals {
            let identity = match identities.entry(ordinal) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(cuda_identity(ordinal)?)
                }
            };
            cuda.push(identity.clone());
        }
        // cudaDriverGetVersion reports API compatibility, not the Linux driver patch level.
        let nvidia_driver = if !cuda.is_empty() && cfg!(target_os = "linux") {
            std::fs::read_to_string("/sys/module/nvidia/version")
                .ok()
                .map(|version| version.trim().to_owned())
        } else {
            None
        };
        Ok(Self {
            cpu_model: cpu_model().filter(|name| !name.is_empty()).ok_or(
                ComputeError::Unsupported("CPU model unavailable for calibration"),
            )?,
            architecture: ARCH.into(),
            os: OS.into(),
            available_parallelism: Capabilities::cpu().available_parallelism,
            threads: host.threads(),
            memory_limit_bytes: host.memory_limit_bytes(),
            debug_assertions: cfg!(debug_assertions),
            carlo_version: env!("CARGO_PKG_VERSION").into(),
            build_sha256: Some(env!("CARLO_BUILD_SHA256").into()),
            cuda_worker_sha256,
            cuda,
            nvidia_driver,
        })
    }
}

fn worker_sha256() -> Result<String, ComputeError> {
    let path = std::env::var_os("CARLO_CUDA_WORKER")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute() && path.is_file())
        .ok_or(ComputeError::Unsupported(
            "set CARLO_CUDA_WORKER to an absolute executable path",
        ))?;
    let mut hash = Sha256::new();
    File::open(path)
        .and_then(|mut file| std::io::copy(&mut file, &mut hash))
        .map_err(|_| ComputeError::Unsupported("cannot hash CUDA worker"))?;
    Ok(format!("{:x}", hash.finalize()))
}

fn cpu_model() -> Option<String> {
    if cfg!(target_os = "macos") {
        let output = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()?;
        return output
            .status
            .success()
            .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned());
    }
    if cfg!(windows) {
        return std::env::var("PROCESSOR_IDENTIFIER").ok();
    }
    let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let models: BTreeSet<_> = info
        .lines()
        .filter_map(|line| line.split_once(':'))
        .filter_map(|(key, value)| match key.trim() {
            "model name" | "uarch" | "Hardware" | "CPU implementer" | "CPU part" => {
                Some(value.trim())
            }
            _ => None,
        })
        .collect();
    Some(models.into_iter().collect::<Vec<_>>().join("; "))
}
