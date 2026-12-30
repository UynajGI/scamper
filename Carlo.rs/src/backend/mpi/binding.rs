use mpi::topology::{Color, SimpleCommunicator};
use mpi::traits::*;

use super::{broadcast_json, MpiBackend, MpiError};
use crate::job::slurm::{MpiResources, RankBinding};
use crate::run::agree_result;
use crate::{CarloError, ComputeContext};

enum Placement {
    Rank(RankBinding),
    Slurm(MpiResources),
}

impl Placement {
    fn resolve(
        self,
        world: &SimpleCommunicator,
        node: &SimpleCommunicator,
    ) -> Result<RankBinding, CarloError> {
        let layout = match self {
            Self::Rank(_) => None,
            Self::Slurm(request) => Some(request),
        };
        if broadcast_json(world, 0, Some(&layout))? != layout {
            return Err(MpiError::InvalidTopology("inconsistent MPI allocation".into()).into());
        }
        match self {
            Self::Rank(binding) => Ok(binding),
            Self::Slurm(request) => {
                if request.world_size()? != world.size() as u32 {
                    return Err(
                        MpiError::InvalidTopology("Slurm world size mismatch".into()).into(),
                    );
                }
                request.rank_binding(node.rank(), node.size())
            }
        }
    }
}

impl MpiBackend {
    // Collective on the world, like both binding methods below. Call before spawn_tasks.
    pub fn local_rank_size(&self) -> (i32, i32) {
        let _guard = self
            .runtime
            .call_lock
            .lock()
            .expect("MPI backend call lock was poisoned");
        let node = self.runtime.universe.world().split_shared(self.rank());
        (node.rank(), node.size())
    }

    // Each rank chooses a role. CPU ranks participate but take no CUDA slot.
    pub fn bind_compute_context(
        &self,
        host: &ComputeContext,
        binding: RankBinding,
        cuda_memory_limit_bytes: usize,
    ) -> Result<ComputeContext, CarloError> {
        self.bind_context(host, cuda_memory_limit_bytes, Placement::Rank(binding))
    }

    // Use the same layout as preview_mpi, including any CPU tail on each node.
    pub fn bind_slurm_context(
        &self,
        host: &ComputeContext,
        layout: MpiResources,
        cuda_memory_limit_bytes: usize,
    ) -> Result<ComputeContext, CarloError> {
        self.bind_context(host, cuda_memory_limit_bytes, Placement::Slurm(layout))
    }

    fn bind_context(
        &self,
        host: &ComputeContext,
        cuda_memory_limit_bytes: usize,
        placement: Placement,
    ) -> Result<ComputeContext, CarloError> {
        let _guard = self
            .runtime
            .call_lock
            .lock()
            .expect("MPI backend call lock was poisoned");
        let world = self.runtime.universe.world();
        let node = world.split_shared(world.rank());
        let binding = agree_result(&world, placement.resolve(&world, &node))?;
        let color = if binding == RankBinding::Cpu {
            Color::undefined()
        } else {
            Color::with_value(0)
        };
        let gpu = node.split_by_color_with_key(color, node.rank());
        let result = match gpu {
            Some(ref ranks) => bind_gpu(ranks, binding, host, cuda_memory_limit_bytes),
            None if binding != RankBinding::Cpu => {
                Err(MpiError::InvalidTopology("missing GPU communicator".into()).into())
            }
            None if host.cuda_ordinal().is_some() => {
                Err(MpiError::InvalidTopology("CPU rank has a CUDA-bound host".into()).into())
            }
            None => Ok(host.clone()),
        };
        agree_result(&world, result)
    }
}

fn bind_gpu(
    ranks: &SimpleCommunicator,
    binding: RankBinding,
    host: &ComputeContext,
    limit: usize,
) -> Result<ComputeContext, CarloError> {
    // An isolated task trusts the launcher's exclusivity contract. A singleton
    // device list alone is NOT evidence of isolation on a shared node.
    let view = match binding {
        RankBinding::PerTaskGpu => None,
        RankBinding::SharedGpus { gpus_per_node } => Some((
            gpus_per_node,
            std::env::var_os("CUDA_VISIBLE_DEVICES").map(|v| v.into_encoded_bytes()),
            std::env::var_os("CUDA_DEVICE_ORDER").map(|v| v.into_encoded_bytes()),
        )),
        RankBinding::Cpu => unreachable!("CPU ranks are excluded from the GPU communicator"),
    };
    // All GPU ranks enter the same broadcast before any local fallible work.
    let first = broadcast_json(ranks, 0, Some(&view))?;
    if view != first {
        return Err(MpiError::InvalidTopology("inconsistent node CUDA placement".into()).into());
    }
    let visible = crate::compute::device::devices()
        .map_err(|e| MpiError::Worker(format!("CUDA enumeration: {e}")))?
        .iter()
        .filter(|device| device.cuda.is_some())
        .count();
    let ordinal = cuda_ordinal(binding, ranks.rank(), ranks.size(), visible)?;
    if host.cuda_ordinal().is_some_and(|bound| bound != ordinal) {
        return Err(MpiError::InvalidTopology("conflicting CUDA host binding".into()).into());
    }
    host.with_cuda_device(ordinal, limit)
        .map_err(|e| MpiError::Worker(format!("binding CUDA ordinal {ordinal}: {e}")).into())
}

fn cuda_ordinal(
    binding: RankBinding,
    gpu_rank: i32,
    gpu_size: i32,
    visible: usize,
) -> Result<usize, MpiError> {
    if (0..gpu_size).contains(&gpu_rank) {
        match binding {
            RankBinding::PerTaskGpu if visible == 1 => return Ok(0),
            RankBinding::SharedGpus { gpus_per_node }
                if visible == gpus_per_node as usize && gpu_size as usize <= visible =>
            {
                return Ok(gpu_rank as usize);
            }
            _ => {}
        }
    }
    Err(MpiError::InvalidTopology(format!(
        "cannot bind local GPU rank {gpu_rank}/{gpu_size} with {binding:?}: {visible} visible CUDA devices"
    )))
}
