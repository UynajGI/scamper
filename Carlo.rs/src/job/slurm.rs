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
        (Some(Action::Retry), None) => Ok(0),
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

enum Allocation<'a> {
    Cpu,
    SingleGpu { partition: Option<&'a str> },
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
    let mut directives = String::new();
    if let Allocation::SingleGpu { partition } = allocation {
        resources.parallelism = 1;
        directives.push_str("#SBATCH --gres=gpu:1\n");
        if let Some(name) = partition {
            let mut bytes = name.bytes();
            if !bytes.next().is_some_and(|b| b.is_ascii_alphanumeric())
                || !bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
            {
                return Err(invalid("invalid Slurm partition name"));
            }
            directives.push_str("#SBATCH --partition=");
            directives.push_str(name);
            directives.push('\n');
        }
    }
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
        write!(body, "  {i}) exec").unwrap();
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
