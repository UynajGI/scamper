//! Ordered research batches. The Carlo snapshot commits observables and the
//! actual pool plan together. A cursor counts whole chains or fixed fields.

use std::fs::{self, File};
use std::num::NonZeroUsize;
use std::ops::{ControlFlow, Range};
use std::path::{Path, PathBuf};

use carlo_rs::compute::adaptive::{AdaptiveReport, RetryPolicy};
use carlo_rs::compute::device::{devices, DeviceInfo};
use carlo_rs::compute::fleet::{DevicePool, DeviceSpec};
use carlo_rs::compute::selection::{calibrate_layouts, cpu_layout, SelectionTable, Workload};
use carlo_rs::compute::{
    Batch, CheckpointMode, ComputeConfig, ComputeContext, ComputeError, Device,
};
use carlo_rs::{MonteCarlo, RngPhase, RngStreamKey};
use cmc_rs::algorithms::ising::ising_colored_sweeps_with_pool;
use cmc_rs::{build_chain, ClassicalMC, Hamiltonian, IsingModel, MetropolisCore, System};
use qmc_rs::fermion::dqmc::stabilized_configuration_batch_with_pool_stats;
use qmc_rs::fermion::HubbardModel;
use qmc_rs::graph::CsrGraph;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const COMMIT_ITEMS: usize = 64;
type ChainRng = <ClassicalMC<IsingModel, MetropolisCore> as MonteCarlo>::Rng;

#[derive(Serialize, Deserialize)]
#[serde(tag = "model", rename_all = "snake_case", deny_unknown_fields)]
enum Job {
    IsingBatch {
        task_id: u64,
        seed: u64,
        beta: f64,
        j: f64,
        sweeps: NonZeroUsize,
        spins: Vec<Vec<i8>>,
    },
    DqmcBatch {
        task_id: u64,
        sites: usize,
        slices: usize,
        beta: f64,
        hopping: f64,
        interaction: f64,
        chemical_potential: f64,
        configurations: Vec<Vec<i8>>,
    },
}

impl Job {
    fn validate(&self) -> Result<usize> {
        let (rows, width) = match self {
            Self::IsingBatch {
                spins,
                beta,
                j,
                sweeps,
                ..
            } => {
                let n = spins.first().map_or(0, Vec::len);
                if n < 4 || !n.is_multiple_of(2) || *beta < 0.0 || !(*j * n as f64).is_finite() {
                    return Err("Ising requires an even ring of at least four sites, finite energy and beta >= 0".into());
                }
                n.checked_mul(sweeps.get())
                    .ok_or("Ising attempt count overflow")?;
                (spins, n)
            }
            Self::DqmcBatch {
                sites,
                slices,
                beta,
                interaction,
                configurations,
                ..
            } => {
                if *sites < 3 || *slices < 2 || *beta <= 0.0 || *interaction < 0.0 {
                    return Err(
                        "DQMC requires sites >= 3, slices >= 2, beta > 0 and interaction >= 0"
                            .into(),
                    );
                }
                let width = sites
                    .checked_mul(*slices)
                    .ok_or("DQMC field count overflow")?;
                (configurations, width)
            }
        };
        if rows.is_empty()
            || rows
                .iter()
                .any(|row| row.len() != width || row.iter().any(|&s| s != -1 && s != 1))
        {
            return Err(format!(
                "expected a nonempty ordered batch of {width} values (+1 or -1) per item"
            )
            .into());
        }
        Ok(rows.len())
    }

    fn solver(&self) -> &'static str {
        match self {
            Self::IsingBatch { .. } => "cmc/ising-ring/even-odd-metropolis/v1",
            Self::DqmcBatch { .. } => "qmc/hubbard-ring/stabilized-fixed-hs/v1",
        }
    }

    fn prepare(&self) -> Result<Option<HubbardModel>> {
        if let Self::DqmcBatch {
            sites,
            slices,
            beta,
            hopping,
            interaction,
            chemical_potential,
            ..
        } = self
        {
            let model = HubbardModel::new(
                CsrGraph::chain(*sites, true)?,
                *hopping,
                *interaction,
                *chemical_potential,
                *beta,
                *slices,
            )?;
            if !model.lambda().exp().is_finite() {
                return Err("nonfinite DQMC field factor".into());
            }
            Ok(Some(model))
        } else {
            Ok(None)
        }
    }

    fn evaluate(
        &self,
        pool: &DevicePool,
        hubbard: Option<&HubbardModel>,
        ids: Range<usize>,
    ) -> Result<(Vec<Value>, AdaptiveReport, Value)> {
        let policy = RetryPolicy::FailFast;
        match self {
            Self::IsingBatch {
                task_id,
                seed,
                beta,
                j,
                sweeps,
                spins,
            } => {
                let sites = spins[0].len();
                let lattice = build_chain(sites, true);
                let groups = [
                    (0..sites).step_by(2).collect::<Vec<_>>(),
                    (1..sites).step_by(2).collect(),
                ];
                let model = IsingModel::new(*j);
                let models = vec![model.clone(); ids.len()];
                let key = |id: usize| {
                    RngStreamKey::new(*seed)
                        .with_task(*task_id)
                        .with_chain(id as u64)
                        .with_phase(RngPhase::Measurement)
                };
                let mut rngs: Vec<ChainRng> = ids.clone().map(|id| key(id).seeded()).collect();
                let mut systems: Vec<System> = spins[ids.clone()]
                    .iter()
                    .map(|row| {
                        let spins: Vec<_> = row.iter().copied().map(f64::from).collect();
                        let energy = model.compute_total_energy(&spins, &lattice, *beta);
                        System {
                            lattice: lattice.clone(),
                            spins,
                            energy,
                            beta: *beta,
                        }
                    })
                    .collect();
                let (reports, schedule) = ising_colored_sweeps_with_pool(
                    pool,
                    policy,
                    &mut systems,
                    &models,
                    &groups,
                    &mut rngs,
                    sweeps.get(),
                )?;
                let rows = ids.zip(systems).zip(reports).map(|((id, system), report)| {
                    json!({"id":id, "derived_seed":key(id).seed(), "rng":std::any::type_name::<ChainRng>(),
                        "phase":"measurement", "energy_total":system.energy,
                        "magnetization_per_site":system.spins.iter().sum::<f64>() / sites as f64,
                        "spins":system.spins, "report":report})
                }).collect();
                Ok((rows, schedule, json!({})))
            }
            Self::DqmcBatch { configurations, .. } => {
                let model = hubbard.ok_or("missing Hubbard model")?;
                let (values, report) = stabilized_configuration_batch_with_pool_stats(
                    pool,
                    policy,
                    model,
                    &configurations[ids.clone()],
                )?;
                let rows = ids.zip(values).map(|(id, value)| -> Result<Value> {
                    let value = match value {
                        Ok(value) => value,
                        Err(error) => return Ok(json!({"id":id, "error":error.to_string()})),
                    };
                    let (sign, log) = value.sign_and_log_abs_weight();
                    let (density, double) = value.density_and_double_occupancy();
                    if ![sign, log, density, double].iter().all(|x| x.is_finite()) {
                        return Err(format!("nonfinite DQMC observables at configuration {id}").into());
                    }
                    Ok(json!({"id":id,"sign":sign,"log_abs_weight":log,"density_per_site":density,
                        "double_occupancy_per_site":double}))
                }).collect::<Result<Vec<_>>>()?;
                let lanes: Vec<_> = report.lanes.iter().map(|s| json!({"preparations":s.preparations,
                    "batches":s.batches,"half_hop_uploads":s.half_hop_uploads,"operations":s.operations,
                    "upload_bytes":s.upload_bytes,"readback_bytes":s.readback_bytes})).collect();
                Ok((rows, report.schedule, json!({"lanes":lanes})))
            }
        }
    }
}

struct Planner<'a> {
    job: &'a Job,
    host: ComputeContext,
    compute: ComputeConfig,
    profile: PathBuf,
    table: SelectionTable,
    fallback: Option<&'static str>,
    gpus: Vec<DeviceInfo>,
    ordinal: Option<usize>,
}

impl<'a> Planner<'a> {
    fn compatible_gpus(job: &Job, ordinal: Option<usize>) -> Vec<DeviceInfo> {
        devices()
            .unwrap_or_default()
            .into_iter()
            .filter(|info| {
                info.f64
                    && info.ordinal.is_some()
                    && (ordinal.is_none() || info.ordinal == ordinal)
                    && info.cuda.as_ref().is_some_and(|cuda| {
                        cuda.resident && (matches!(job, Job::IsingBatch { .. }) || cuda.solver)
                    })
            })
            .collect()
    }

    fn check_workspace(job: &Job, memory_limit_bytes: usize) -> Result<()> {
        // Reject an impossible workspace before constructing dense Hubbard matrices.
        // Carlo enforces the full shared budget during actual resident allocations.
        if let Job::DqmcBatch { sites, .. } = job {
            let scratch = sites
                .checked_mul(*sites)
                .and_then(|n| n.checked_mul(std::mem::size_of::<[f64; 18]>()))
                .ok_or("DQMC scratch size overflow")?;
            if scratch > memory_limit_bytes {
                return Err(ComputeError::BudgetExceeded {
                    requested: scratch,
                    available: memory_limit_bytes,
                }
                .into());
            }
        }
        Ok(())
    }

    fn new(
        job: &'a Job,
        compute: ComputeConfig,
        ordinal: Option<usize>,
        profile: PathBuf,
        calibrating: bool,
    ) -> Result<Self> {
        if compute.device == Device::Cpu && ordinal.is_some() {
            return Err("cuda_ordinal requires compute.device gpu or auto".into());
        }
        let (table, fallback) = if !calibrating && compute.device == Device::Auto {
            match SelectionTable::load(&profile) {
                Ok(Some(table)) => (table, None),
                Ok(None) => (SelectionTable::default(), Some("profile_missing")),
                Err(_) => (SelectionTable::default(), Some("profile_unreadable")),
            }
        } else {
            (SelectionTable::default(), None)
        };
        let mut gpus = Vec::new();
        if compute.device != Device::Cpu && fallback.is_none() {
            gpus = Self::compatible_gpus(job, ordinal);
        }
        if compute.device == Device::Gpu && gpus.is_empty() {
            return Err(ComputeError::Unsupported(
                "no compatible f64 native CUDA device for research batch",
            )
            .into());
        }
        let table = if calibrating {
            SelectionTable::load(&profile)?.unwrap_or_default()
        } else {
            table
        };
        Self::check_workspace(job, compute.memory_limit_bytes)?;

        let host = ComputeConfig {
            device: Device::Cpu,
            ..compute
        }
        .build()?;
        Ok(Self {
            job,
            host,
            compute,
            profile,
            table,
            fallback,
            gpus,
            ordinal,
        })
    }

    fn workload(&self, count: usize) -> Workload {
        Workload {
            operator: self.job.solver().into(),
            version: 1,
            precision: "f64".into(),
            dimensions: match self.job {
                Job::IsingBatch { spins, sweeps, .. } => vec![spins[0].len(), sweeps.get()],
                Job::DqmcBatch { sites, slices, .. } => vec![*sites, *slices],
            },
            samples: count.clamp(1, COMMIT_ITEMS),
        }
    }

    fn layouts(&self, samples: usize) -> Vec<Vec<DeviceSpec>> {
        if self.gpus.is_empty() {
            return vec![vec![
                DeviceSpec::Cpu {
                    capacity: 1,
                    memory_limit_bytes: self.compute.memory_limit_bytes
                };
                self.compute.threads.min(samples)
            ]];
        }
        self.gpus
            .iter()
            .filter_map(|gpu| {
                Some(vec![DeviceSpec::CudaNative {
                    ordinal: gpu.ordinal?,
                    capacity: samples.min(8),
                    memory_limit_bytes: self.compute.memory_limit_bytes,
                }])
            })
            .collect()
    }

    fn select(&self, count: usize) -> (Vec<DeviceSpec>, Value) {
        let workload = self.workload(count);
        let layouts = self.layouts(workload.samples);
        let mut selection = self.table.select(&self.host, &workload, &layouts);
        match self.compute.device {
            Device::Auto => {
                if let Some(reason) = self.fallback {
                    selection.reason = reason.into();
                } else if selection.reason=="no_matching_measurement" && self.table.recorded_layouts(&workload).any(|layout| matches!(layout,
                    [DeviceSpec::CudaNative{ordinal,capacity,memory_limit_bytes}] if self.ordinal.is_none_or(|id| id==*ordinal) && *capacity==workload.samples.min(8) && *memory_limit_bytes==self.compute.memory_limit_bytes
                )) {
                    selection.reason="environment_mismatch_or_unavailable".into();
                }
            }
            Device::Cpu | Device::Gpu => {
                selection.devices = layouts[0].clone();
                selection.reason = if self.compute.device == Device::Cpu {
                    "requested_cpu"
                } else {
                    "requested_gpu"
                }
                .into();
                selection.median_ns = None;
            }
        }
        let hardware = match selection.devices[0] {
            DeviceSpec::CudaNative { ordinal, .. } => {
                self.gpus.iter().find(|gpu| gpu.ordinal == Some(ordinal))
            }
            DeviceSpec::Cpu { .. } => None,
        };
        let plan = json!({"requested":self.compute,"device":if hardware.is_some(){"gpu"}else{"cpu"},
            "hardware":hardware,"candidates":layouts,"lanes":selection.devices,"reason":selection.reason,"timing_basis":selection.timing_basis,
            "median_ns":selection.median_ns,"workload":workload,"profile":self.profile});
        (selection.devices, plan)
    }

    fn calibrate(&mut self, count: usize, pairs: usize, output: &mut Value) -> Result<()> {
        let workload = self.workload(count);
        let len = workload.samples;
        let layouts = self.layouts(len);
        let model = self.job.prepare()?;
        let measurements = calibrate_layouts(
            &self.host,
            len,
            &layouts,
            pairs,
            |pool| {
                let (rows, schedule, _) = self
                    .job
                    .evaluate(pool, model.as_ref(), 0..len)
                    .map_err(|e| ComputeError::Execution(e.to_string()))?;
                if rows.iter().any(|row| row.get("error").is_some()) {
                    return Err(ComputeError::Execution(
                        "failed configuration during calibration".into(),
                    ));
                }
                Ok((rows, schedule))
            },
            validate_rows,
        )?;
        if self.compute.device == Device::Gpu && !measurements[0].cold.validated {
            return Err(
                ComputeError::Unsupported("requested GPU layout failed cold validation").into(),
            );
        }
        let recorded = self.table.record(&self.host, &workload, &measurements)?;
        if recorded != 0 {
            if let Some(parent) = self.profile.parent() {
                fs::create_dir_all(parent)?;
            }
            self.table.save(&self.profile)?;
        }
        output["profile"] = json!(self.profile);
        output["workload"] = json!(workload);
        output["measurements"] = json!(measurements);
        output["recorded"] = json!(recorded);
        output["selection"] = json!(self.table.select(&self.host, &workload, &layouts));
        output["compute"] = self.select(count).1;
        Ok(())
    }
}

// Compare scientific results only. Upload counters and plan reuse vary by lane.
fn validate_rows(cpu: &[Value], trial: &[Value]) -> std::result::Result<(), ComputeError> {
    for (a, b) in cpu.iter().zip(trial) {
        let close = |key: &str| match (a[key].as_f64(), b[key].as_f64()) {
            (Some(x), Some(y)) => (x - y).abs() <= 1e-10 + 1e-8 * x.abs().max(y.abs()),
            _ => false,
        };
        let valid = if a.get("spins").is_some() {
            a["spins"] == b["spins"]
                && a["report"]["attempted"] == b["report"]["attempted"]
                && a["report"]["accepted"] == b["report"]["accepted"]
                && close("energy_total")
                && close("magnetization_per_site")
        } else {
            a["sign"] == b["sign"]
                && close("log_abs_weight")
                && close("density_per_site")
                && close("double_occupancy_per_site")
        };
        if !valid || a["id"] != b["id"] {
            return Err(ComputeError::Execution(format!(
                "batch calibration mismatch at item {}",
                a["id"]
            )));
        }
    }
    Ok(())
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Committed {
    rows: Vec<Value>,
    executions: Vec<Value>,
}

impl Committed {
    fn check(&self, next: usize) -> Result<()> {
        let mut cursor = 0;
        for segment in &self.executions {
            let end = segment["end"].as_u64().ok_or("missing batch boundary")?;
            if segment["start"] != cursor
                || end <= cursor
                || segment["work"]["schedule"]["committed"] != end - cursor
                || segment["compute"].is_null()
            {
                return Err("inconsistent batch execution history".into());
            }
            cursor = end;
        }
        if cursor != next as u64
            || self.rows.len() != next
            || self
                .rows
                .iter()
                .enumerate()
                .any(|(id, row)| row["id"] != id as u64)
        {
            return Err("inconsistent committed batch prefix".into());
        }
        Ok(())
    }
}

struct BatchRequest {
    compute: ComputeConfig,
    ordinal: Option<usize>,
    profile: PathBuf,
    pairs: usize,
    generation: u64,
    max_new: Option<NonZeroUsize>,
    job: Job,
}

fn parse_request(mut input: Value, root: &Path) -> Result<BatchRequest> {
    let fields = input.as_object_mut().ok_or("expected a batch object")?;
    let compute: ComputeConfig = fields
        .remove("compute")
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();
    let ordinal: Option<usize> = fields
        .remove("cuda_ordinal")
        .map(serde_json::from_value)
        .transpose()?;
    let profile: PathBuf = fields
        .remove("profile")
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_else(|| root.join("research_batch.profile.json"));
    let pairs: usize = fields
        .remove("pairs")
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or(12);
    let generation: u64 = fields
        .remove("generation")
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or(1);
    let max_new: Option<NonZeroUsize> = fields
        .remove("max_new")
        .map(serde_json::from_value)
        .transpose()?;
    let job: Job = serde_json::from_value(input)?;
    Ok(BatchRequest {
        compute,
        ordinal,
        profile,
        pairs,
        generation,
        max_new,
        job,
    })
}

struct BatchCheckpoint<'a> {
    root: &'a Path,
    path: PathBuf,
    identity: String,
    total: usize,
    generation: u64,
    mode: CheckpointMode,
}

impl BatchCheckpoint<'_> {
    fn open(&self) -> Result<(Batch, Option<Committed>)> {
        Ok(Batch::open_checkpoint::<Committed>(
            &self.path,
            &self.identity,
            0..self.total as u64,
            self.generation,
            self.mode,
        )?)
    }

    fn lock(&self, next: usize) -> Result<File> {
        if self.mode == CheckpointMode::New {
            fs::create_dir_all(self.root)?;
        }
        let file = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(self.root.join("research_batch.lock"))?;
        file.try_lock()
            .map_err(|e| format!("cannot lock research batch: {e}"))?;
        let (current, _) = self.open()?;
        if current.checkpoint().next != next as u64 {
            return Err("batch changed during preparation".into());
        }
        Ok(file)
    }

    fn run(
        &self,
        planner: &Planner<'_>,
        batch: &mut Batch,
        state: &mut Committed,
        range: Range<usize>,
        writing: bool,
        output: &mut Value,
    ) -> Result<usize> {
        let mut next = range.start;
        let stop = range.end;
        let (mut lanes, mut plan) = planner.select(stop - next);
        output["compute"] = plan.clone();
        output["planned_items"] = json!(stop - next);
        if writing && next < stop {
            let hubbard = planner.job.prepare()?;
            let batch_start = next;
            let mut writer = None;
            while next < stop {
                let end = next.saturating_add(COMMIT_ITEMS).min(stop);
                let (rows, schedule, mut work) = planner.evaluate_chunk(
                    hubbard.as_ref(),
                    next..end,
                    &mut lanes,
                    &mut plan,
                    (next == batch_start).then_some(&mut *output),
                )?;
                let count = (end - next) as u64;
                if rows.len() != end - next || schedule.committed != count {
                    return Err("incomplete device pool batch".into());
                }
                work["schedule"] = json!(schedule);
                // Even lazy GPU initialization must succeed before creating anything.
                // Recheck the optimistic read under the stable lock before publishing.
                if writer.is_none() {
                    writer = Some(self.lock(next)?);
                }
                state.rows.extend(rows);
                state
                    .executions
                    .push(json!({"start":next,"end":end,"compute":plan,"work":work,
                    "scamper_version":env!("CARGO_PKG_VERSION")}));
                batch.advance_chain(count, &Default::default(), |_| {
                    Ok(ControlFlow::Continue(()))
                })?;
                batch.save_checkpoint(&self.path, self.generation, state)?;
                next = end;
                if next < stop && stop - next < COMMIT_ITEMS {
                    (lanes, plan) = planner.select(stop - next);
                }
            }
        }
        Ok(next)
    }
}

impl Planner<'_> {
    fn evaluate_chunk(
        &self,
        hubbard: Option<&HubbardModel>,
        ids: Range<usize>,
        lanes: &mut Vec<DeviceSpec>,
        plan: &mut Value,
        first_output: Option<&mut Value>,
    ) -> Result<(Vec<Value>, AdaptiveReport, Value)> {
        let evaluate = |layout: &[DeviceSpec]| {
            let pool = DevicePool::new(&self.host, layout)?;
            self.job.evaluate(&pool, hubbard, ids.clone())
        };
        match evaluate(lanes) {
            Err(error) if self.compute.device == Device::Auto && plan["device"] == "gpu" => {
                *lanes = cpu_layout(&self.host, ids.len());
                plan["failed_layout"] = plan["lanes"].take();
                plan["failure"] = json!(error.to_string());
                plan["device"] = json!("cpu");
                plan["lanes"] = json!(lanes);
                plan["hardware"] = Value::Null;
                plan["median_ns"] = Value::Null;
                plan["reason"] = json!("selected_layout_failed");
                if let Some(output) = first_output {
                    output["compute"] = plan.clone();
                }
                evaluate(lanes)
            }
            result => result,
        }
    }
}

fn item_unit(job: &Job) -> &'static str {
    match job {
        Job::IsingBatch { .. } => "chain",
        Job::DqmcBatch { .. } => "configuration",
    }
}

/// Execute an ordered batch in a dedicated job root. Only execution controls
/// may change on resume. Reads never require the original accelerator.
pub fn execute(command: &str, input: Value, root: &Path) -> Result<Value> {
    let BatchRequest {
        compute,
        ordinal,
        profile,
        pairs,
        generation,
        max_new,
        job,
    } = parse_request(input, root)?;
    let total = job.validate()?;
    let host = ComputeConfig {
        device: Device::Cpu,
        ..compute
    };
    host.plan()?;
    let solver = job.solver();
    let parameters = serde_json::to_value(&job)?;
    let mut output = json!({"model":parameters["model"], "solver":solver, "generation":generation,
        "total_items":total,"item_unit":item_unit(&job)});
    let limit = max_new.map_or(total, |n| n.get().min(total));
    let planner = || Planner::new(&job, compute, ordinal, profile, command == "calibrate");
    if command == "calibrate" {
        planner()?.calibrate(limit, pairs, &mut output)?;
        return Ok(output);
    }
    if command == "validate" {
        output["compute"] = planner()?.select(limit).1;
        output["valid"] = json!(true);
        return Ok(output);
    }
    let mode = checkpoint_mode(command)?;
    let writing = matches!(command, "run" | "resume");
    let path = root.join("research_batch.chk");
    let planner = matches!(command, "run" | "resume" | "preview")
        .then(planner)
        .transpose()?;
    // The canonical typed request preserves parameter order and signed zero.
    // Keep placement and per-invocation limits outside the logical identity.
    let identity = serde_json::to_string(&(solver, &job))?;
    let checkpoint = BatchCheckpoint {
        root,
        path,
        identity,
        total,
        generation,
        mode,
    };
    let (mut batch, saved) = checkpoint.open()?;
    let existed = saved.is_some();
    let mut state = saved.unwrap_or_default();
    let mut next = batch.checkpoint().next as usize;
    state.check(next)?;
    let stop = next + max_new.map_or(total - next, |n| n.get().min(total - next));
    if let Some(planner) = planner {
        next = checkpoint.run(
            &planner,
            &mut batch,
            &mut state,
            next..stop,
            writing,
            &mut output,
        )?;
    }
    add_progress(&mut output, next, total, existed, writing, &state);
    output["executions"] = Value::Array(state.executions);
    if command == "results" {
        add_results(
            &mut output,
            &job,
            solver,
            parameters,
            state.rows,
            &checkpoint.path,
        )?;
    }
    Ok(output)
}

fn checkpoint_mode(command: &str) -> Result<CheckpointMode> {
    Ok(match command {
        "run" => CheckpointMode::New,
        "resume" | "results" => CheckpointMode::Required,
        "status" | "preview" => CheckpointMode::Auto,
        _ => return Err(format!("unknown batch command {command}").into()),
    })
}

fn add_progress(
    output: &mut Value,
    next: usize,
    total: usize,
    existed: bool,
    writing: bool,
    state: &Committed,
) {
    output["completed_items"] = json!(next);
    output["complete"] = json!(next == total);
    output["action"] = json!(if next == total {
        "complete"
    } else if existed || writing {
        "resume"
    } else {
        "run"
    });
    output["failed_items"] = json!(state
        .rows
        .iter()
        .filter(|row| row.get("error").is_some())
        .count());
}

fn add_results(
    output: &mut Value,
    job: &Job,
    solver: &str,
    parameters: Value,
    rows: Vec<Value>,
    path: &Path,
) -> Result<()> {
    output["versions"] = json!({"solver":solver,"scamper":env!("CARGO_PKG_VERSION")});
    output["observables"] = match job {
        Job::IsingBatch { .. } => {
            json!({"energy_total":{"unit":"energy","normalization":"total"},"magnetization_per_site":{"unit":"1","normalization":"per_site"}})
        }
        Job::DqmcBatch { .. } => {
            json!({"sign":{"unit":"1","normalization":"configuration"},"log_abs_weight":{"unit":"1","normalization":"configuration"},"density_per_site":{"unit":"1","normalization":"per_site"},"double_occupancy_per_site":{"unit":"1","normalization":"per_site"}})
        }
    };
    output["parameters"] = parameters;
    output["results"] = Value::Array(rows);
    output["checkpoint"] = json!(path);
    output["archives"] = json!([]);
    if matches!(job, Job::DqmcBatch { .. }) {
        output["sampling"] = json!(carlo_rs::job::record::Sampling::FixedBatch);
        output["records"] = fixed_records(output)?;
    } else {
        output["sampling"] = json!(carlo_rs::job::record::Sampling::IndependentChain);
    }
    Ok(())
}

// Configuration indices address `results`, including failed items. They are
// neither Markov time nor chain IDs. Keep the large fields in the report once.
fn fixed_records(report: &Value) -> Result<Value> {
    use carlo_rs::job::record::{Record, Sampling, FORMAT};

    let mut parameters = report["parameters"].clone();
    parameters
        .as_object_mut()
        .ok_or("missing batch parameters")?
        .remove("configurations");
    let observables = report["observables"]
        .as_object()
        .ok_or("missing batch observables")?;
    let executions = report["executions"]
        .as_array()
        .ok_or("missing batch executions")?;
    let results = report["results"]
        .as_array()
        .ok_or("missing batch results")?;
    let mut records = Vec::new();
    for execution in executions {
        let start = execution["start"].as_u64().ok_or("missing batch start")?;
        let end = execution["end"].as_u64().ok_or("missing batch end")?;
        let rows = &results[start as usize..end as usize]; // checked by Committed::check
        let failures: Vec<_> = rows
            .iter()
            .filter(|row| row.get("error").is_some())
            .map(|row| &row["id"])
            .collect();
        let mut versions = json!({"solver":report["solver"]});
        if let Some(version) = execution.get("scamper_version") {
            versions["scamper"] = version.clone();
        }
        for (name, description) in observables {
            records.push(Record {
                format: FORMAT.into(),
                id: None,
                sampling: Sampling::FixedBatch,
                start: Some(start),
                end: Some(end),
                stride: None,
                cumulative: false,
                parameters: parameters.clone(),
                units: Default::default(),
                unit: description["unit"].as_str().map(str::to_owned),
                stream: Value::Null,
                derived_seed: None,
                thermalization: None,
                versions: versions.clone(),
                environment: execution["compute"].clone(),
                source: json!({"checkpoint":report["checkpoint"],"generation":report["generation"],
                    "observable":name,"normalization":description["normalization"],
                    "item_unit":"configuration","failed_ids":failures,
                    "retained_rows":rows.len() - failures.len()}),
                analysis_version: None,
                missing_reason: Some("fixed_configuration_batch".into()),
                unavailable: vec!["autocorrelation".into(), "rhat".into(), "ess".into()],
            });
        }
    }
    Ok(serde_json::to_value(records)?)
}
