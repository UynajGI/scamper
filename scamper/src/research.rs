use carlo_rs::compute::{ComputeConfig, ComputeContext, ComputeError};
use carlo_rs::job::resume::{
    execution_metadata, recovery_plan, result_report, Action, Measurements, Recovery,
    RecoveryPolicy, Session, Spec,
};
use carlo_rs::output::archive::{Observable, Stream};
use carlo_rs::{FromParams, MonteCarlo, Params};
use cmc_rs::{ClassicalMC, HeatBathCore, IsingModel};
use qmc_rs::lattice::sse::SseTfim;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::error::Error;
use std::io;
use std::path::Path;
mod adaptive;
mod cluster;
pub(crate) mod native;
mod scan;
pub use cluster::{scheduler_status, SlurmOptions};
pub type Fallible<T> = Result<T, Box<dyn Error>>;
type Chain = ClassicalMC<IsingModel, HeatBathCore>;

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Model {
    Cmc,
    Sse,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model: Model,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    parameters: Option<ModelParameters>,
    task_id: u64,
    seed: u64,
    thermalization: u64,
    target: u64,
    interval: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    chains: Option<std::num::NonZeroUsize>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "compute_config"
    )]
    compute: Option<ComputeConfig>,
}

#[derive(Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ModelParameters {
    #[serde(rename = "L", skip_serializing_if = "Option::is_none")]
    length: Option<usize>,
    #[serde(rename = "J", skip_serializing_if = "Option::is_none")]
    coupling: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    beta: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    h: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    slices: Option<usize>,
}

fn compute_config<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<ComputeConfig>, D::Error> {
    ComputeConfig::deserialize(deserializer).map(Some)
}

impl Config {
    fn spec(&self) -> Fallible<Spec> {
        if self.interval == 0 {
            return Err("interval must be positive".into());
        }
        if self.target == 0 || self.thermalization.checked_add(self.target).is_none() {
            return Err("target must be positive and fit with thermalization in u64".into());
        }
        usize::try_from(self.task_id).map_err(|_| "task_id exceeds platform limit")?;

        let defaults = ModelParameters::default();
        let point = self.parameters.as_ref().unwrap_or(&defaults);
        if matches!(self.model, Model::Cmc) && (point.h.is_some() || point.slices.is_some()) {
            return Err("h and slices require the SSE model".into());
        }
        let mut params = Params::new();
        params.set("L", point.length.unwrap_or(4));
        params.set("pbc", true);
        params.set("J", point.coupling.unwrap_or(1.0));
        params.set("beta", point.beta.unwrap_or(0.5));
        let (schema, name) = match self.model {
            Model::Cmc => {
                params.set("lattice_type", "chain");
                params.set("initial_state", "cold");
                Chain::validate_params(&params)?;
                ("ising-ring/heat-bath/v1", "Energy")
            }
            Model::Sse => {
                params.set("topology", "chain");
                params.set("h", point.h.unwrap_or(0.0));
                params.set("slices", point.slices.unwrap_or(64));
                SseTfim::validate_params(&params)?;
                ("tfim-ring/sse/v1", "SseEnergy")
            }
        };
        Ok(Spec {
            stream: Stream {
                task_id: self.task_id,
                chain: 0,
                replica: 0,
                base_seed: self.seed,
            },
            params,
            schema: schema.into(),
            thermalization: self.thermalization,
            target: self.target,
            name: name.into(),
            observable: Observable {
                unit: "J".into(),
                normalization: "total".into(),
            },
        })
    }
}

pub fn simulate<M: FromParams<Rng = <SseTfim as MonteCarlo>::Rng>>(
    root: &Path,
    spec: &Spec,
    action: Action,
    interval: u64,
    compute: &ComputeContext,
    mut pause: bool,
    measurements: Measurements<M>,
) -> Fallible<()> {
    if interval == 0 {
        return Err("checkpoint interval must be positive".into());
    }
    let mut job = Session::open_many(root, spec, action, measurements, compute.clone())?;
    while !job.run().is_complete() {
        if job.step()?.is_none() {
            continue;
        }
        let complete = job.run().is_complete();
        if complete || job.run().sweeps_done().is_multiple_of(interval) {
            job.commit()?;
            if pause && !complete {
                let mut line = String::new();
                if io::stdin().read_line(&mut line)? == 0 {
                    return Err("stdin closed while paused after commit".into());
                }
                pause = false;
            }
        }
    }
    Ok(())
}

impl Config {
    fn run_chain(
        &self,
        root: &Path,
        spec: &Spec,
        action: Action,
        compute: &ComputeContext,
        pause: bool,
    ) -> Fallible<()> {
        match self.model {
            Model::Cmc => simulate::<Chain>(
                root,
                spec,
                action,
                self.interval,
                compute,
                pause,
                Measurements::new(|mc| mc.system.energy),
            ),
            Model::Sse => simulate::<SseTfim>(
                root,
                spec,
                action,
                self.interval,
                compute,
                pause,
                Measurements::new(|mc| mc.sampler().energy()),
            ),
        }
    }
}

#[derive(Default, Debug)]
pub struct Options {
    pub strict: bool,
    pub append_from: Option<u64>,
    pub pause_after_commit: bool,
    pub chain: Option<usize>,
    pub slurm: Option<SlurmOptions>,
}

#[derive(Debug)]
struct ChainError {
    stream: Stream,
    code: &'static str,
    message: String,
    recovery: Value,
}

impl std::fmt::Display for ChainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "chain {}: {}", self.stream.chain, self.message)
    }
}
impl Error for ChainError {}

pub fn diagnostic(stage: &str, error: &(dyn Error + 'static)) -> Value {
    if let Some(e) = error.downcast_ref::<ChainError>() {
        return json!({"stage":stage,"code":e.code,"stream":e.stream,"message":e.message,
            "action":"preview","recovery":e.recovery});
    }
    let (code, action) = match error.downcast_ref::<ComputeError>() {
        Some(ComputeError::Unsupported(_)) => ("unsupported_device", "devices"),
        Some(ComputeError::BudgetExceeded { .. }) => ("budget_exceeded", "preview"),
        Some(ComputeError::NonFinite(_)) => ("non_finite", "validate"),
        Some(ComputeError::Execution(_)) => ("execution_failed", "status"),
        Some(_) => ("invalid_compute", "validate"),
        None if error.is::<serde_json::Error>() => ("invalid_input", "validate"),
        None if stage.starts_with("slurm-") => ("scheduler_error", "slurm-preview"),
        None if error.is::<io::Error>() => ("io_error", "status"),
        None if error.is::<carlo_rs::CarloError>() => ("job_error", "preview"),
        None => ("invalid_request", "validate"),
    };
    json!({"code":code,"stage":stage,"stream":null,"message":error.to_string(),"action":action})
}

impl Config {
    fn specs(&self, chain: Option<usize>) -> Fallible<Vec<Spec>> {
        let spec = self.spec()?;
        let count = self.chains.map_or(1, std::num::NonZeroUsize::get);
        if chain.is_some_and(|i| i >= count) {
            return Err("chain index outside configured range".into());
        }
        let range = chain.map_or(0..count, |i| i..i + 1);
        let mut specs = Vec::new();
        specs.try_reserve_exact(range.len())?;
        for index in range {
            let mut next = spec.clone();
            next.stream.chain = index as u64;
            specs.push(next);
        }
        Ok(specs)
    }

    fn run_pending(
        &self,
        root: &Path,
        specs: &[Spec],
        plan: &[Recovery],
        pause: bool,
    ) -> Fallible<()> {
        if let Some(item) = plan.iter().find(|item| item.blocked) {
            return Err(Box::new(ChainError {
                stream: item.stream,
                code: "recovery_blocked",
                message: item.reason.clone(),
                recovery: json!(plan),
            }));
        }
        let tasks: Vec<_> = specs
            .iter()
            .zip(plan)
            .filter_map(|(spec, item)| item.action.map(|a| (spec, a)))
            .collect();
        if tasks.is_empty() {
            return Ok(());
        }
        let ctx = self.compute.unwrap_or_default().build()?;
        let outcomes = ctx.map_indexed(tasks.len(), |index| {
            let (spec, action) = tasks[index];
            self.run_chain(root, spec, action, &ctx, pause)
                .map_err(|error| ChainError {
                    stream: spec.stream,
                    code: "execution_failed",
                    message: error.to_string(),
                    recovery: Value::Null,
                })
        });
        for result in outcomes {
            result?;
        }
        Ok(())
    }
}

fn validate_options(
    command: &str,
    options: &Options,
    cluster: bool,
    writing: bool,
) -> Fallible<()> {
    if !cluster
        && !writing
        && !matches!(
            command,
            "preview" | "validate" | "status" | "results" | "calibrate"
        )
    {
        return Err(format!("unknown command {command}").into());
    }
    if options.slurm.is_some() && !cluster {
        return Err("--slurm requires slurm-preview or slurm-submit".into());
    }
    if options.pause_after_commit && !writing {
        return Err("pause requires run or resume".into());
    }
    if options.chain.is_some() && command != "resume" {
        return Err("--chain requires resume".into());
    }
    if (options.strict || options.append_from.is_some())
        && !cluster
        && !matches!(command, "resume" | "preview")
    {
        return Err("recovery options require resume or preview".into());
    }
    Ok(())
}

pub fn execute(command: &str, input: Value, root: &Path, options: &Options) -> Fallible<Value> {
    if matches!(command, "allocate-preview" | "allocate-apply") {
        if options.strict
            || options.append_from.is_some()
            || options.pause_after_commit
            || options.chain.is_some()
            || options.slurm.is_some()
        {
            return Err("invalid allocation options".into());
        }
        return adaptive::execute(command, input, root);
    }
    if input.get("experiment").is_some() {
        return scan::execute(command, input, root, options);
    }
    let cluster = matches!(command, "slurm-preview" | "slurm-submit");
    let writing = matches!(command, "run" | "resume");
    validate_options(command, options, cluster, writing)?;
    if matches!(input["model"].as_str(), Some("ising_batch" | "dqmc_batch")) {
        if options.chain.is_some()
            || options.strict
            || options.append_from.is_some()
            || options.pause_after_commit
        {
            return Err("chain options cannot be applied to batch workloads".into());
        }
        if cluster {
            return cluster::batch(command, input, root, options);
        }
        return crate::research_batch::execute(command, input, root);
    }
    if command == "calibrate" {
        return Err("calibrate requires ising_batch or dqmc_batch".into());
    }
    execute_chains(
        command,
        serde_json::from_value(input)?,
        root,
        options,
        cluster,
        writing,
    )
}

fn execute_chains(
    command: &str,
    config: Config,
    root: &Path,
    options: &Options,
    cluster: bool,
    writing: bool,
) -> Fallible<Value> {
    let compute = config.compute.unwrap_or_default();
    if command == "validate" {
        config.spec()?;
        compute.plan()?;
        return Ok(serde_json::to_value(config)?);
    }
    let specs = config.specs(options.chain)?;
    if options.pause_after_commit && specs.len() > 1 {
        return Err("--pause-after-commit requires a single chain".into());
    }
    if options
        .append_from
        .is_some_and(|p| p >= config.chains.map_or(1, std::num::NonZeroUsize::get) as u64)
    {
        return Err("parent outside configured chain range".into());
    }
    let mut plan = recovery_plan(root, &specs, options.append_from);
    let policy = if command == "run" {
        RecoveryPolicy::New
    } else if options.strict {
        RecoveryPolicy::RequireExisting
    } else {
        RecoveryPolicy::Automatic
    };
    for item in &mut plan {
        item.apply_policy(policy);
    }
    if cluster {
        return cluster::chains(command, &config, root, options, &specs, &plan);
    }
    if command == "preview" {
        return preview_chains(&config, compute, &specs, &plan);
    }
    if writing {
        compute.plan()?;
        config.run_pending(root, &specs, &plan, options.pause_after_commit)?;
        plan = recovery_plan(root, &specs, None);
    }
    chain_report(command, root, &config, &specs, &plan)
}

fn preview_chains(
    config: &Config,
    compute: ComputeConfig,
    specs: &[Spec],
    plan: &[Recovery],
) -> Fallible<Value> {
    let execution = compute.plan()?;
    let count = specs.len();
    let pending = plan.iter().filter(|r| r.action.is_some()).count();
    let mut preview = json!({"model":config.model,"workload":"chain","compute":execution_metadata(execution)?,
            "requested":compute,"available":[carlo_rs::compute::Capabilities::cpu()],"precision":"f64",
            "chains":count,"recovery":plan,"pending":pending,"blocked":plan.iter().any(|r|r.blocked),
            "operator_threads":execution.threads,"thermalization":config.thermalization,"target":config.target,
            "observable":{"name":specs[0].name,"unit":specs[0].observable.unit,"normalization":specs[0].observable.normalization},
            "streams":specs.iter().map(|s|json!({"stream":s.stream,"derived_seed":s.seed()})).collect::<Vec<_>>()});
    if count > 1 {
        preview["thread_scope"] = json!("chains_and_operators");
        preview["max_concurrent_chains"] = json!(count.min(execution.threads));
    }
    Ok(preview)
}

fn chain_report(
    command: &str,
    root: &Path,
    config: &Config,
    specs: &[Spec],
    plan: &[Recovery],
) -> Fallible<Value> {
    let mut states = Vec::with_capacity(specs.len());
    for (spec, item) in specs.iter().zip(plan) {
        states.push(
            read_chain(command, root, spec, config.model, item).map_err(|error| ChainError {
                stream: spec.stream,
                code: "read_failed",
                message: error.to_string(),
                recovery: json!(plan),
            })?,
        );
    }
    if states.len() == 1 {
        return Ok(states.remove(0));
    }
    let complete = states.iter().all(|s| s["complete"] == true);
    let mut report = json!({"model":config.model,"complete":complete,"thread_scope":"chains_and_operators",
        "blocked":plan.iter().any(|r|r.blocked)});
    if command == "results" {
        report["archives"] = Value::Array(
            states
                .iter()
                .filter_map(|s| s["archives"].as_array())
                .flatten()
                .cloned()
                .collect(),
        );
    }
    report["chains"] = Value::Array(states);
    Ok(report)
}

fn read_chain(
    command: &str,
    root: &Path,
    spec: &Spec,
    model: Model,
    item: &Recovery,
) -> Fallible<Value> {
    let mut state = json!({"model":model,"chain":spec.stream.chain,"complete":item.complete,
        "target":spec.target,"generation":0,"measurements":0,"sweeps":0,"recovery":item,
        "requested_target":spec.target,"stored_target":item.stored_target,"blocked":item.blocked,"compute":null});
    if let Some(b) = item.last {
        state["generation"] = json!(b.generation);
        state["measurements"] = json!(b.measurements);
        state["sweeps"] = json!(b.sweeps);
        state["target"] = json!(b.target);
        state["compute"] = json!(item.last_compute);
    }
    if command == "results" {
        let Value::Object(details) = result_report(root, spec)? else {
            return Err("invalid result report".into());
        };
        if details.get("last") != Some(&json!(item.last)) {
            return Err("checkpoint changed during read; retry results".into());
        }
        for (key, value) in details {
            if state.get(&key).is_none() {
                state[key] = value;
            }
        }
    }
    Ok(state)
}
