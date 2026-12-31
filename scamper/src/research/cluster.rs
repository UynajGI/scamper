use super::{Config, Fallible, Options};
use carlo_rs::compute::{ComputeConfig, Device};
use carlo_rs::job::grid::{Budget, GridTask};
use carlo_rs::job::resume::{Failure, Recovery, Spec};
use carlo_rs::job::slurm::{self, Preview, Resources};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct SlurmOptions {
    pub host_overhead_mib: u64,
    pub minutes: u32,
    pub parallelism: usize,
    pub ms_per_sweep: Option<u64>,
    pub partition: Option<String>,
    pub binary: String,
}

impl Default for SlurmOptions {
    fn default() -> Self {
        Self {
            host_overhead_mib: 0,
            minutes: 60,
            parallelism: 1,
            ms_per_sweep: None,
            partition: None,
            binary: "research".into(),
        }
    }
}

fn path(root: &Path) -> Fallible<String> {
    Ok(std::path::absolute(root)?
        .into_os_string()
        .into_string()
        .map_err(|_| "Slurm requires a UTF-8 path")?)
}

pub(super) fn chains(
    command: &str,
    config: &Config,
    root: &Path,
    opts: &Options,
    specs: &[Spec],
    plan: &[Recovery],
) -> Fallible<Value> {
    chain_script(
        command,
        config,
        root,
        opts,
        specs,
        plan,
        serde_json::to_value(config)?,
    )
}

pub(super) fn chain_script(
    command: &str,
    config: &Config,
    root: &Path,
    opts: &Options,
    specs: &[Spec],
    plan: &[Recovery],
    snapshot: Value,
) -> Fallible<Value> {
    let defaults = SlurmOptions::default();
    let settings = opts.slurm.as_ref().unwrap_or(&defaults);
    let compute = config.compute.unwrap_or_default();
    let resources = Resources::for_compute(
        compute,
        settings.host_overhead_mib,
        settings.minutes,
        settings.parallelism,
    )?;
    let tasks: Vec<_> = specs
        .iter()
        .map(|s| GridTask {
            params: Default::default(),
            solver: s.schema.clone(),
            task_id: s.stream.task_id,
            chain: s.stream.chain,
            replica: s.stream.replica,
            base_seed: s.stream.base_seed,
            budget: Budget {
                sweeps: s.target,
                thermalization: s.thermalization,
                binsize: 1,
            },
        })
        .collect();
    let failures: Vec<_> = plan
        .iter()
        .filter(|r| !r.complete)
        .map(|r| Failure {
            stream: r.stream,
            last: r.last,
            action: r.action,
            reason: r.reason.clone(),
        })
        .collect();
    let dest = path(root)?;
    let preview = slurm::preview(
        &tasks,
        Some(&failures),
        resources,
        settings.ms_per_sweep.unwrap_or(1),
        |_, task, _| {
            let mut args = vec![
                settings.binary.clone(),
                "resume".into(),
                "-".into(),
                dest.clone(),
                "--chain".into(),
                task.chain.to_string(),
            ];
            if opts.strict {
                args.push("--strict".into());
            }
            if let Some(parent) = opts.append_from {
                args.extend(["--append-from".into(), parent.to_string()]);
            }
            args.push("--json-errors".into());
            args
        },
    )?;
    let mut report = json!({"recovery":plan,"compute":compute.plan()?,"remaining_sweeps":preview.remaining_sweeps,
        "estimated_ms":settings.ms_per_sweep.map(|_|preview.estimated_ms)});
    finish(command, settings, resources, preview, snapshot, &mut report)
}

fn batch_uses_gpu(
    input: &Value,
    root: &Path,
    compute: ComputeConfig,
    pending: bool,
    report: &mut Value,
) -> Fallible<bool> {
    let mut gpu = compute.device == Device::Gpu;
    if compute.device == Device::Auto && pending {
        let preview = crate::research_batch::execute("preview", input.clone(), root)?;
        gpu = preview["compute"]["device"] == "gpu";
        report["compute"] = preview["compute"].clone();
    }
    if gpu && input.get("cuda_ordinal").is_some_and(|id| id != 0) {
        return Err("Slurm exposes a single GPU at local ordinal zero".into());
    }
    if !gpu && compute.device == Device::Cpu && input.get("cuda_ordinal").is_some() {
        return Err("CPU jobs do not take a CUDA ordinal".into());
    }
    Ok(gpu)
}

pub(super) fn batch(command: &str, input: Value, root: &Path, opts: &Options) -> Fallible<Value> {
    let defaults = SlurmOptions::default();
    let settings = opts.slurm.as_ref().unwrap_or(&defaults);
    let compute: ComputeConfig = input
        .get("compute")
        .cloned()
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();
    let mut report = crate::research_batch::execute("status", input.clone(), root)?;
    let pending = report["action"] != "complete";
    let gpu = batch_uses_gpu(&input, root, compute, pending, &mut report)?;
    let host = ComputeConfig {
        device: Device::Cpu,
        ..compute
    };
    let resources = Resources::for_compute(host, settings.host_overhead_mib, settings.minutes, 1)?;
    let task = GridTask {
        params: Default::default(),
        solver: report["solver"].as_str().ok_or("missing solver")?.into(),
        task_id: input["task_id"].as_u64().ok_or("missing task_id")?,
        chain: 0,
        replica: 0,
        base_seed: input["seed"].as_u64().unwrap_or(0),
        budget: Budget {
            sweeps: 1,
            thermalization: 0,
            binsize: 1,
        },
    };
    let dest = path(root)?;
    let action = report["action"]
        .as_str()
        .ok_or("missing batch action")?
        .to_owned();
    let argv = |_: usize, _: &GridTask, _| {
        vec![
            settings.binary.clone(),
            action.clone(),
            "-".into(),
            dest.clone(),
            "--json-errors".into(),
        ]
    };
    let tasks = if pending { vec![task] } else { Vec::new() };
    let preview = if gpu {
        slurm::preview_single_gpu(&tasks, None, resources, 1, None, argv)?
    } else {
        slurm::preview(&tasks, None, resources, 1, argv)?
    };
    report["requested"] = json!(compute);
    report["gpus_per_task"] = json!(u32::from(gpu));
    let mut snapshot = input;
    if compute.device == Device::Auto && !gpu {
        snapshot["compute"] = json!(host);
        snapshot
            .as_object_mut()
            .ok_or("expected batch object")?
            .remove("cuda_ordinal");
    }
    finish(command, settings, resources, preview, snapshot, &mut report)
}

fn finish(
    command: &str,
    settings: &SlurmOptions,
    resources: Resources,
    preview: Preview,
    snapshot: Value,
    report: &mut Value,
) -> Fallible<Value> {
    let mut partition = String::new();
    if let Some(name) = &settings.partition {
        if !name
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
        {
            return Err("invalid Slurm partition name".into());
        }
        partition = format!("#SBATCH --partition={name}\n");
    }
    let script = preview.script.map(|body| {
        // Redirect the entire case statement so a queued job consumes the frozen input.
        let body = body.replacen("#!/bin/sh\n", &format!("#!/bin/sh\n{partition}"), 1);
        format!(
            "{} <<'SCAMPER_INPUT'\n{snapshot}\nSCAMPER_INPUT\n",
            body.trim_end()
        )
    });
    report["resources"] = json!({"cpus":resources.cpus,"memory_mib":resources.memory_mib,"minutes":resources.minutes,
        "parallelism":resources.parallelism,"partition":settings.partition});
    report["indices"] = json!(preview.indices);
    report["blocked"] = json!(preview.blocked);
    if command == "slurm-submit" {
        if !preview.blocked.is_empty() {
            return Err(format!(
                "blocked chains {:?}; inspect slurm-preview",
                preview.blocked
            )
            .into());
        }
        if let Some(body) = &script {
            report["job_id"] = json!(submit(body)?);
        } else {
            report["job_id"] = Value::Null;
        }
    }
    report["script"] = script.into();
    Ok(report.take())
}

fn output(name: &str, result: Output) -> Fallible<String> {
    if !result.status.success() {
        return Err(format!(
            "{name} {}: {}",
            result.status,
            String::from_utf8_lossy(&result.stderr).trim()
        )
        .into());
    }
    Ok(String::from_utf8(result.stdout)?)
}

fn valid_id(id: &str) -> Fallible<&str> {
    if id.is_empty() || !id.bytes().all(|c| c.is_ascii_digit()) {
        return Err("expected numeric Slurm job ID".into());
    }
    Ok(id)
}

fn submit(script: &str) -> Fallible<String> {
    submit_reserved(script, || Ok(()))
}

// A failed spawn or explicit rejection allows another attempt. On an ambiguous
// response (lost pipe, invalid ID, interrupted wait), keep the reservation.
pub(super) fn submit_reserved(
    script: &str,
    rejected: impl FnOnce() -> Fallible<()>,
) -> Fallible<String> {
    let child = Command::new("sbatch")
        .arg("--parsable")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match child {
        Ok(child) => child,
        Err(error) => {
            rejected()?;
            return Err(error.into());
        }
    };
    let written = child
        .stdin
        .take()
        .ok_or("missing sbatch stdin")?
        .write_all(script.as_bytes());
    let result = child.wait_with_output()?;
    if result.status.code().is_some_and(|code| code != 0) && result.stdout.is_empty() {
        rejected()?;
    }
    let response = output("sbatch", result)?;
    written?;
    Ok(valid_id(response.trim().split(';').next().unwrap_or_default())?.to_owned())
}

pub fn scheduler_status(id: &str) -> Fallible<Value> {
    let id = valid_id(id)?;
    let queue = Command::new("squeue")
        .args(["--noheader", "--array", "--jobs", id, "--format=%i|%T"])
        .output()?;
    let (source, text) = if queue.status.success() && !queue.stdout.is_empty() {
        ("squeue", output("squeue", queue)?)
    } else {
        let history = Command::new("sacct")
            .args([
                "--noheader",
                "--parsable2",
                "--allocations",
                "--jobs",
                id,
                "--format=JobID,State",
            ])
            .output()?;
        ("sacct", output("sacct", history)?)
    };
    let mut rows = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (job, state) = line
            .trim()
            .split_once('|')
            .ok_or("invalid Slurm state record")?;
        rows.push(json!({"job_id":job.trim(),"state":state.trim()}));
    }
    Ok(json!({"job_id":id,"source":source,"scheduler":rows}))
}
