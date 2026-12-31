//! Slurm array previews. No filesystem access or submission.

use super::grid::GridTask;
use super::resume::{Action, Failure};
use crate::CarloError;
use std::collections::HashMap;
use std::fmt::Write;

/// Per-element limits and the maximum number of concurrent elements.
#[derive(Debug, Clone, Copy)]
pub struct Resources {
    pub cpus: u32,
    pub memory_mib: u64,
    pub minutes: u32,
    pub parallelism: usize,
}

impl Resources {
    pub fn for_compute(
        config: crate::ComputeConfig,
        host_overhead_mib: u64,
        minutes: u32,
        parallelism: usize,
    ) -> Result<Self, CarloError> {
        let plan = config.plan().map_err(|e| invalid(&e.to_string()))?;
        if plan.memory_limit_bytes == usize::MAX {
            return Err(invalid("Slurm requires an explicit compute memory budget"));
        }
        let memory_mib = u64::try_from(plan.memory_limit_bytes.div_ceil(1 << 20))
            .ok()
            .and_then(|compute| compute.checked_add(host_overhead_mib))
            .ok_or_else(|| invalid("Slurm memory allocation overflow"))?;
        let cpus = u32::try_from(plan.threads).map_err(|_| invalid("CPU count out of range"))?;
        if minutes == 0 || parallelism == 0 {
            return Err(invalid("minutes and parallelism must be positive"));
        }
        Ok(Self {
            cpus,
            memory_mib,
            minutes,
            parallelism,
        })
    }
}

#[derive(Debug)]
pub struct Preview {
    /// Original zero-based indices, including for sparse resubmissions.
    pub indices: Vec<usize>,
    /// Failures requiring operator intervention. See the input list for reasons.
    pub blocked: Vec<usize>,
    pub remaining_sweeps: u64,
    /// Sum of the longest element in each consecutive parallel group, in ms.
    /// Excludes queue time, replay overhead and blocked tasks.
    pub estimated_ms: u64,
    /// No script when no element can run.
    pub script: Option<String>,
}

fn invalid(reason: &str) -> CarloError {
    CarloError::InvalidConfig {
        field: "slurm".into(),
        reason: reason.into(),
    }
}

fn progress(task: &GridTask, failure: &Failure) -> Result<u64, CarloError> {
    let budget = task.budget;
    match (failure.action, failure.last) {
        (Some(Action::Retry | Action::AppendChain { .. }), None) => Ok(0),
        (Some(action), Some(b))
            if b.generation > 0
                && b.sweeps > 0
                && b.target > 0
                && b.measurements == b.sweeps.saturating_sub(budget.thermalization) =>
        {
            match action {
                Action::Resume if b.target == budget.sweeps && b.measurements < b.target => {
                    Ok(b.sweeps)
                }
                Action::Extend if b.target < budget.sweeps && b.measurements == b.target => {
                    Ok(b.sweeps)
                }
                _ => Err(invalid("checkpoint conflicts with requested action")),
            }
        }
        _ => Err(invalid("invalid checkpoint or action")),
    }
}

fn command(script: &mut String, args: Vec<String>) -> Result<(), CarloError> {
    if args.is_empty() || args[0].trim().is_empty() || args[0].starts_with('-') {
        return Err(invalid("missing program or unsafe exec option"));
    }
    for arg in args {
        if arg.contains(['\0', '\r', '\n']) {
            return Err(invalid("invalid character in command argument"));
        }
        write!(script, " '{}'", arg.replace('\'', "'\\''")).unwrap();
    }
    script.push_str(" ;;\n");
    Ok(())
}

fn check_resources(r: Resources, ms_per_sweep: u64) -> Result<(), CarloError> {
    if r.cpus == 0 || r.memory_mib == 0 || r.minutes == 0 || r.parallelism == 0 || ms_per_sweep == 0
    {
        return Err(invalid("resources and sweep duration must be positive"));
    }
    Ok(())
}

fn index_failures<'a>(
    tasks: &[GridTask],
    failures: &'a [Failure],
) -> Result<Vec<Option<&'a Failure>>, CarloError> {
    let mut positions = HashMap::new();
    for (i, task) in tasks.iter().enumerate() {
        // Spec::directory excludes the seed, so these coordinates must be unique.
        let key = (task.task_id, task.chain, task.replica);
        if positions.insert(key, i).is_some() {
            return Err(invalid("duplicate task directory"));
        }
    }
    let mut pending = vec![None; tasks.len()];
    for f in failures {
        let s = f.stream;
        let i = *positions
            .get(&(s.task_id, s.chain, s.replica))
            .ok_or_else(|| invalid("unknown failed stream"))?;
        if tasks[i].base_seed != s.base_seed || pending[i].replace(f).is_some() {
            return Err(invalid("stale or duplicate failure"));
        }
    }
    Ok(pending)
}

/// Pass `None` for a fresh array, or `Some(resume::failures(...))` by
/// reference for only the unfinished elements of the same manifest.
/// `argv` supplies the trusted executable and literal arguments per element,
/// e.g. `[research, run_or_resume, input_path, output_root]`. Paths must be
/// valid from the job's working directory. No shell interpolation is needed.
/// `ms_per_sweep` is a user estimate for one element at the requested resources.
pub fn preview(
    tasks: &[GridTask],
    failures: Option<&[Failure]>,
    resources: Resources,
    ms_per_sweep: u64,
    argv: impl FnMut(usize, &GridTask, Action) -> Vec<String>,
) -> Result<Preview, CarloError> {
    render(
        tasks,
        failures,
        resources,
        ms_per_sweep,
        Allocation::Cpu,
        argv,
    )
}

/// Like [`preview`], but request one GPU per element and let Slurm bind it.
/// The array and time estimate use parallelism one regardless of the supplied
/// positive limit. CPU, host memory and time requests are unchanged.
/// `partition` must be a single name matching `[A-Za-z0-9][A-Za-z0-9_-]*`.
pub fn preview_single_gpu(
    tasks: &[GridTask],
    failures: Option<&[Failure]>,
    resources: Resources,
    ms_per_sweep: u64,
    partition: Option<&str>,
    argv: impl FnMut(usize, &GridTask, Action) -> Vec<String>,
) -> Result<Preview, CarloError> {
    render(
        tasks,
        failures,
        resources,
        ms_per_sweep,
        Allocation::SingleGpu { partition },
        argv,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RankBinding {
    Cpu,
    // The launcher isolates one GPU per task; CUDA renumbers it to zero.
    PerTaskGpu,
    // GPU ranks see the same ordered device list, including on mixed CPU/GPU nodes.
    SharedGpus { gpus_per_node: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MpiResources {
    pub nodes: u32,
    pub ranks_per_node: u32,
    pub binding: RankBinding,
}

impl MpiResources {
    pub fn world_size(self) -> Result<u32, CarloError> {
        let ranks = self
            .nodes
            .checked_mul(self.ranks_per_node)
            .filter(|&n| n > 0 && n <= i32::MAX as u32)
            .ok_or_else(|| invalid("invalid MPI node or rank count"))?;
        if let RankBinding::SharedGpus { gpus_per_node } = self.binding {
            if gpus_per_node == 0 || gpus_per_node > self.ranks_per_node {
                return Err(invalid(
                    "shared GPUs per node must be in 1..=ranks_per_node",
                ));
            }
        }
        Ok(ranks)
    }

    // In a shared allocation the first G local ranks take GPUs, the rest run on CPU.
    pub fn rank_binding(self, local_rank: i32, local_size: i32) -> Result<RankBinding, CarloError> {
        self.world_size()?;
        if local_size != self.ranks_per_node as i32 || !(0..local_size).contains(&local_rank) {
            return Err(invalid("MPI node layout differs from Slurm request"));
        }
        match self.binding {
            RankBinding::SharedGpus { gpus_per_node } if local_rank as u32 >= gpus_per_node => {
                Ok(RankBinding::Cpu)
            }
            binding => Ok(binding),
        }
    }

    fn launch(
        self,
        resources: &mut Resources,
        directives: &mut String,
    ) -> Result<String, CarloError> {
        let ranks = self.world_size()?;
        let Self {
            nodes,
            ranks_per_node,
            binding,
        } = self;
        // Resources is per rank here. Slurm --mem, unlike --cpus-per-task, is per node.
        resources.parallelism = 1;
        resources.memory_mib = resources
            .memory_mib
            .checked_mul(u64::from(ranks_per_node))
            .ok_or_else(|| invalid("MPI node memory overflow"))?;
        let cpus = resources.cpus;
        cpus.checked_mul(ranks_per_node)
            .ok_or_else(|| invalid("MPI node CPU count overflow"))?;
        writeln!(directives, "#SBATCH --nodes={nodes}").unwrap();
        writeln!(directives, "#SBATCH --ntasks={ranks}").unwrap();
        writeln!(directives, "#SBATCH --ntasks-per-node={ranks_per_node}").unwrap();
        let mut launch = format!(
            " srun --kill-on-bad-exit=1 --nodes={nodes} --ntasks={ranks} \
             --ntasks-per-node={ranks_per_node} --cpus-per-task={cpus}"
        );
        match binding {
            RankBinding::Cpu => {}
            RankBinding::PerTaskGpu => {
                directives.push_str("#SBATCH --gpus-per-task=1\n");
                launch.push_str(" --gpus-per-task=1 --gpu-bind=single:1");
            }
            RankBinding::SharedGpus { gpus_per_node } => {
                writeln!(directives, "#SBATCH --gpus-per-node={gpus_per_node}").unwrap();
                write!(launch, " --gpus-per-node={gpus_per_node} --gpu-bind=none").unwrap();
            }
        }
        Ok(launch)
    }
}

// One MPI world per array element, with per-rank CPU and host memory budgets.
// Serialize worlds so array parallelism cannot multiply the requested node/GPU footprint.
pub fn preview_mpi(
    tasks: &[GridTask],
    failures: Option<&[Failure]>,
    resources: Resources,
    ms_per_sweep: u64,
    layout: MpiResources,
    partition: Option<&str>,
    argv: impl FnMut(usize, &GridTask, Action) -> Vec<String>,
) -> Result<Preview, CarloError> {
    render(
        tasks,
        failures,
        resources,
        ms_per_sweep,
        Allocation::Mpi { layout, partition },
        argv,
    )
}

enum Allocation<'a> {
    Cpu,
    SingleGpu {
        partition: Option<&'a str>,
    },
    Mpi {
        layout: MpiResources,
        partition: Option<&'a str>,
    },
}

fn allocation_directives(
    resources: &mut Resources,
    allocation: Allocation<'_>,
) -> Result<(String, String), CarloError> {
    let mut directives = String::new();
    let mut launch = String::new();
    let partition = match allocation {
        Allocation::Cpu => None,
        Allocation::SingleGpu { partition } => {
            resources.parallelism = 1;
            directives.push_str("#SBATCH --gres=gpu:1\n");
            partition
        }
        Allocation::Mpi { layout, partition } => {
            launch = layout.launch(resources, &mut directives)?;
            partition
        }
    };
    if let Some(name) = partition {
        let mut bytes = name.bytes();
        if !bytes.next().is_some_and(|b| b.is_ascii_alphanumeric())
            || !bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return Err(invalid("invalid Slurm partition name"));
        }
        writeln!(directives, "#SBATCH --partition={name}").unwrap();
    }
    Ok((directives, launch))
}

fn render(
    tasks: &[GridTask],
    failures: Option<&[Failure]>,
    mut resources: Resources,
    ms_per_sweep: u64,
    allocation: Allocation<'_>,
    mut argv: impl FnMut(usize, &GridTask, Action) -> Vec<String>,
) -> Result<Preview, CarloError> {
    check_resources(resources, ms_per_sweep)?;
    let (directives, launch) = allocation_directives(&mut resources, allocation)?;
    let pending = index_failures(tasks, failures.unwrap_or_default())?;
    let Resources {
        cpus,
        memory_mib,
        minutes,
        parallelism,
    } = resources;
    let mut indices = Vec::new();
    let mut blocked = Vec::new();
    let mut body = String::new();
    let mut remaining_sweeps = 0u64;
    let mut group = 0;
    let mut elapsed = 0u64;
    let overflow = || invalid("remaining work or time overflow");
    for (i, task) in tasks.iter().enumerate() {
        let (action, done) = match pending[i] {
            None if failures.is_none() => (Action::Retry, 0),
            None => continue,
            Some(f) => match f.action {
                None => {
                    blocked.push(i);
                    continue;
                }
                Some(action) => (action, progress(task, f)?),
            },
        };
        let left = task
            .budget
            .thermalization
            .checked_add(task.budget.sweeps)
            .and_then(|total| total.checked_sub(done))
            .ok_or_else(overflow)?;
        remaining_sweeps = remaining_sweeps.checked_add(left).ok_or_else(overflow)?;
        indices.push(i);
        group = group.max(left);
        if indices.len().is_multiple_of(parallelism) {
            elapsed = elapsed.checked_add(group).ok_or_else(overflow)?;
            group = 0;
        }
        write!(body, "  {i}) exec{launch}").unwrap();
        command(&mut body, argv(i, task, action))?;
    }
    let estimated_ms = elapsed
        .checked_add(group)
        .and_then(|n| n.checked_mul(ms_per_sweep))
        .ok_or_else(overflow)?;
    let script = (!indices.is_empty()).then(|| {
        let array = if indices.len() == tasks.len() && tasks.len() > 1 {
            format!("0-{}", tasks.len() - 1)
        } else {
            indices
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",")
        };
        format!(
            "#!/bin/sh\n\
             #SBATCH --array={array}%{parallelism}\n\
             #SBATCH --cpus-per-task={cpus}\n\
             #SBATCH --mem={memory_mib}M\n\
             #SBATCH --time={minutes}\n\
             {directives}set -eu\n\
             case \"${{SLURM_ARRAY_TASK_ID}}\" in\n\
             {body}  *) exit 64 ;;\n\
             esac\n"
        )
    });
    Ok(Preview {
        indices,
        blocked,
        remaining_sweeps,
        estimated_ms,
        script,
    })
}
