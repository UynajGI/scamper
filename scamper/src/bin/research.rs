//! Independent research chains with one checkpoint history per chain.

use std::env;
use std::error::Error;
use std::fs;
use std::io;
use std::path::Path;
use std::process::ExitCode;

use scamper::carlo_rs::compute::{ComputeConfig, ComputeContext};
use scamper::carlo_rs::job::resume::{
    execution_metadata, failures, inspect, Action, Session, Spec,
};
use scamper::carlo_rs::output::archive::{self, Observable, Stream};
use scamper::carlo_rs::{FromParams, MonteCarlo, Params};
use scamper::cmc_rs::{ClassicalMC, HeatBathCore, IsingModel};
use scamper::compute::{Complex64, DMatrix};
use scamper::qmc_rs::lattice::sse::SseTfim;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

type Fallible<T> = Result<T, Box<dyn Error>>;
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

// Only omission selects the legacy path; an explicit null is not a compute policy.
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

        // Both reference kernels measure total energy on the same four-site ring.
        let mut params = Params::new();
        params.set("L", 4_usize);
        params.set("pbc", true);
        params.set("J", 1.0);
        params.set("beta", 0.5);
        let (schema, name) = match self.model {
            Model::Cmc => {
                params.set("lattice_type", "chain");
                params.set("initial_state", "cold");
                Chain::validate_params(&params)?;
                ("ising-ring/heat-bath/v1", "Energy")
            }
            Model::Sse => {
                params.set("topology", "chain");
                params.set("h", 0.0);
                params.set("slices", 64_usize);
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

fn simulate<M: FromParams<Rng = <SseTfim as MonteCarlo>::Rng>>(
    root: &Path,
    spec: &Spec,
    action: Action,
    interval: u64,
    compute: Option<&ComputeContext>,
    mut pause: bool,
    observe: fn(&M) -> f64,
) -> Fallible<()> {
    let mut job = match compute {
        Some(ctx) => Session::open_with_compute(root, spec, action, observe, ctx.clone())?,
        None => Session::open(root, spec, action, observe)?,
    };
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

const USAGE: &str = "usage: research <validate|preview|run|status|resume|results> INPUT ROOT \
                     [--compute JSON] [--pause-after-commit]\n       research devices | compute-devices | word-devices | <words|dense|batch-dense|calibrate-batch-dense|auto-batch-dense|factor|complex-factor|qr|resident|complex-dense|calibrate-dense|fft> <INPUT|->";

fn execute(
    command: &str,
    input: &Path,
    root: &Path,
    flags: &[std::ffi::OsString],
) -> Fallible<Value> {
    let mut config: Config = serde_json::from_slice(&fs::read(input)?)?;
    let mut pause = false;
    let mut flags = flags.iter();
    while let Some(flag) = flags.next() {
        match flag.to_str() {
            Some("--compute") => {
                if config.compute.is_some() {
                    return Err("specify compute only once, in the input or via --compute".into());
                }
                let value = flags.next().and_then(|arg| arg.to_str()).ok_or(USAGE)?;
                config.compute = Some(serde_json::from_str(value)?);
            }
            Some("--pause-after-commit") if !pause && matches!(command, "run" | "resume") => {
                pause = true;
            }
            _ => return Err(USAGE.into()),
        }
    }
    let spec = config.spec()?;
    let count = config.chains.map_or(1, std::num::NonZeroUsize::get);
    if pause && count > 1 {
        return Err("--pause-after-commit requires a single chain".into());
    }
    match command {
        "validate" => {
            if let Some(cfg) = config.compute {
                cfg.plan()?;
            }
            return Ok(serde_json::to_value(config)?);
        }
        "preview" => {
            let plan = config.compute.unwrap_or_default().plan()?;
            let metadata = execution_metadata(plan)?;
            let mut preview = json!({"model": config.model, "compute": metadata, "chains": count});
            if count > 1 {
                preview["thread_scope"] = json!("chains_and_operators");
                preview["max_concurrent_chains"] = json!(count.min(plan.threads));
            }
            return Ok(preview);
        }
        "run" | "resume" | "status" | "results" => {}
        _ => return Err(format!("unknown command {command}").into()),
    }
    let writing = matches!(command, "run" | "resume");
    if count == 1 {
        if writing {
            let compute = config.compute.map(ComputeConfig::build).transpose()?;
            let action = if command == "run" {
                Action::Retry
            } else {
                Action::Resume
            };
            config.run_chain(root, &spec, action, compute.as_ref(), pause)?;
        }
        return read_chain(command, root, &spec, config.model, false);
    }

    let mut specs = Vec::new();
    specs.try_reserve_exact(count)?;
    for chain in 0..count {
        let mut next = spec.clone();
        next.stream.chain = chain as u64;
        specs.push(next);
    }
    if writing {
        config.run_chains(command, root, &specs)?;
    }
    let mut states = Vec::with_capacity(count);
    let mut archives = Vec::new();
    for spec in &specs {
        let mut state = read_chain(command, root, spec, config.model, true)?;
        state["chain"] = json!(spec.stream.chain);
        if let Some(paths) = state.get("archives").and_then(Value::as_array) {
            archives.extend_from_slice(paths);
        }
        states.push(state);
    }
    let complete = states.iter().all(|state| state["complete"] == true);
    let mut report = json!({"model": config.model, "chains": states, "complete": complete,
        "thread_scope": "chains_and_operators"});
    if command == "results" {
        report["archives"] = Value::Array(archives);
    }
    Ok(report)
}

impl Config {
    fn run_chain(
        &self,
        root: &Path,
        spec: &Spec,
        action: Action,
        compute: Option<&ComputeContext>,
        pause: bool,
    ) -> Fallible<()> {
        match self.model {
            Model::Cmc => {
                simulate::<Chain>(root, spec, action, self.interval, compute, pause, |mc| {
                    mc.system.energy
                })
            }
            Model::Sse => {
                simulate::<SseTfim>(root, spec, action, self.interval, compute, pause, |mc| {
                    mc.sampler().energy()
                })
            }
        }
    }

    fn run_chains(&self, command: &str, root: &Path, specs: &[Spec]) -> Fallible<()> {
        let pending = failures(root, specs);
        if command == "run" && pending.len() != specs.len() {
            return Err("a chain already exists; use resume".into());
        }
        let mut tasks = Vec::with_capacity(pending.len());
        for item in pending {
            let chain = item.stream.chain;
            let action = match item.action {
                Some(Action::Retry) => Action::Retry,
                Some(Action::Resume) if command == "resume" => Action::Resume,
                _ => return Err(format!("chain {chain}: {}", item.reason).into()),
            };
            tasks.push((chain, action));
        }
        let ctx = self.compute.unwrap_or_default().build()?;
        let outcomes = ctx.map_indexed(tasks.len(), |index| {
            let (chain, action) = tasks[index];
            self.run_chain(root, &specs[chain as usize], action, Some(&ctx), false)
                .map_err(|error| format!("chain {chain}: {error}"))
        });
        for result in outcomes {
            result?;
        }
        Ok(())
    }
}

fn read_chain(
    command: &str,
    root: &Path,
    spec: &Spec,
    model: Model,
    multi_chain: bool,
) -> Fallible<Value> {
    // inspect verifies the full chain but permits a different target for extensions.
    let boundary = if command == "status" && multi_chain {
        match scamper::carlo_rs::job::resume::inspect_optional(root, spec)? {
            Some(boundary) => boundary,
            None => {
                return Ok(json!({"model": model, "complete": false, "generation": 0,
                "sweeps": 0, "measurements": 0, "target": spec.target}))
            }
        }
    } else {
        inspect(root, spec)?
    };
    if boundary.target != spec.target {
        return Err("resume target differs from committed target".into());
    }
    let mut state = serde_json::to_value(boundary)?;
    state["model"] = json!(model);
    state["complete"] = json!(boundary.measurements == boundary.target);
    let directory = spec.directory(root);
    // Report the last committed budget, never the policy in a possibly edited input.
    // Earlier generations retain their own plans in the archive attributes.
    if boundary.measurements > 0 {
        let latest = directory.join(format!("{:020}", boundary.generation));
        let segments = archive::read(&latest)?;
        if let Some(plan) = segments.last().and_then(|segment| {
            segment
                .results
                .metadata()
                .attributes
                .get("compute_execution_plan")
        }) {
            state["compute"] = plan.clone();
        }
    }
    if command == "results" {
        let mut archives = Vec::new();
        for generation in 1..=boundary.generation {
            let path = directory.join(format!("{generation:020}"));
            // Carlo also supports checkpoints containing only warmup sweeps.
            if path.join("0.manifest.json").try_exists()? {
                archives.push(path);
            }
        }
        state["archives"] = serde_json::to_value(archives)?;
    }
    Ok(state)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WordInput {
    backend: scamper::compute::words::WordBackend,
    left: Vec<u32>,
    right: Vec<u32>,
    ops: Vec<scamper::compute::words::WordOp>,
    #[serde(default)]
    compute: ComputeConfig,
}

fn kernel_input<T: serde::de::DeserializeOwned>(input: &Path) -> Fallible<T> {
    if input == Path::new("-") {
        Ok(serde_json::from_reader(io::stdin().lock())?)
    } else {
        Ok(serde_json::from_reader(io::BufReader::new(
            fs::File::open(input)?,
        ))?)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CudaBinding {
    ordinal: usize,
    memory_limit_bytes: usize,
}

fn kernel_context(
    compute: ComputeConfig,
    cuda: Option<CudaBinding>,
    native: bool,
) -> Fallible<ComputeContext> {
    let ctx = compute.build()?;
    let Some(binding) = cuda else { return Ok(ctx) };
    if !native {
        return Err("cuda binding requires the cuda_native backend".into());
    }
    Ok(ctx.with_cuda_device(binding.ordinal, binding.memory_limit_bytes)?)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DenseInput {
    cuda: Option<CudaBinding>,
    backend: scamper::compute::dense::DenseBackend,
    rows: usize,
    inner: usize,
    cols: usize,
    left: Vec<f64>,
    right: Vec<f64>,
    #[serde(default)]
    compute: ComputeConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BatchDenseInput {
    devices: Vec<scamper::compute::fleet::DeviceSpec>,
    policy: scamper::compute::adaptive::RetryPolicy,
    rows: usize,
    inner: usize,
    cols: usize,
    left: Vec<Vec<f64>>,
    right: Vec<Vec<f64>>,
    #[serde(default)]
    compute: ComputeConfig,
}

fn batch_dense(input: &Path) -> Fallible<Value> {
    let BatchDenseInput {
        devices,
        policy,
        rows,
        inner,
        cols,
        left,
        right,
        compute,
    } = kernel_input(input)?;
    let host = compute.build()?;
    let pool = scamper::compute::fleet::DevicePool::new(&host, &devices)?;
    let shape = scamper::compute::dense::DenseShape { rows, inner, cols };
    let (values, report) = pool.batch_dense(shape, &left, &right, policy)?;
    let peaks: Vec<_> = pool
        .lanes()
        .map(|(_, ctx)| ctx.peak_reserved_bytes())
        .collect();
    Ok(json!({"devices":devices,"values":values,"report":report,"peak_reserved_bytes":peaks}))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SelectionInput {
    candidates: Vec<Vec<scamper::compute::fleet::DeviceSpec>>,
    profile: std::path::PathBuf,
    pairs: Option<usize>,
    rows: usize,
    inner: usize,
    cols: usize,
    left: Vec<Vec<f64>>,
    right: Vec<Vec<f64>>,
    #[serde(default)]
    compute: ComputeConfig,
}

fn selected_products(input: &Path, calibrate: bool) -> Fallible<Value> {
    use scamper::compute::selection::{calibrate_batch_dense, SelectionTable, Workload};
    let SelectionInput {
        candidates,
        profile,
        pairs,
        rows,
        inner,
        cols,
        left,
        right,
        compute,
    } = kernel_input(input)?;
    let host = compute.build()?;
    let shape = scamper::compute::dense::DenseShape { rows, inner, cols };
    if calibrate {
        let mut table = SelectionTable::load(&profile)?.unwrap_or_default();
        let pairs = pairs.ok_or("calibration requires pairs")?;
        let workload = Workload::batch_dense(shape, left.len());
        let measurements = calibrate_batch_dense(&host, shape, &left, &right, &candidates, pairs)?;
        let recorded = table.record(&host, &workload, &measurements)?;
        if recorded != 0 {
            table.save(&profile)?;
        }
        let selection = table.select(&host, &workload, &candidates);
        return Ok(
            json!({"workload": workload, "measurements": measurements, "selection": selection, "recorded": recorded}),
        );
    }
    if pairs.is_some() {
        return Err("automatic execution does not take calibration pairs".into());
    }
    let run = SelectionTable::auto_batch_dense_from_path(
        &profile,
        &host,
        shape,
        &left,
        &right,
        &candidates,
    )?;
    Ok(serde_json::to_value(run)?)
}

fn dense(input: &Path) -> Fallible<Value> {
    let DenseInput {
        cuda,
        backend,
        rows,
        inner,
        cols,
        left,
        right,
        compute,
    } = kernel_input(input)?;
    let ctx = kernel_context(
        compute,
        cuda,
        backend == scamper::compute::dense::DenseBackend::CudaNative,
    )?;
    let shape = scamper::compute::dense::DenseShape { rows, inner, cols };
    ctx.plan_dense(backend, shape)?;
    if right.len() != inner * cols {
        return Err("invalid dense right length".into());
    }
    let start = std::time::Instant::now();
    let mut matrix = ctx.prepare_dense(backend, shape, &left)?;
    let prepare_ns = start.elapsed().as_nanos();
    let run = matrix.apply_profiled(&right)?;
    Ok(
        json!({"device": matrix.name(), "plan": matrix.plan(), "prepare_ns": prepare_ns,
        "elapsed_ns": run.elapsed_ns, "values": run.values}),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FactorInput {
    cuda: Option<CudaBinding>,
    backend: scamper::compute::resident::ResidentBackend,
    order: usize,
    rhs_cols: usize,
    items: Vec<Value>,
    #[serde(default)]
    compute: ComputeConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QrInput {
    cuda: Option<CudaBinding>,
    backend: scamper::compute::resident::ResidentBackend,
    rows: usize,
    cols: usize,
    #[serde(default)]
    complex_values: bool,
    matrices: Vec<Value>,
    #[serde(default)]
    compute: ComputeConfig,
}

trait MatrixEntry: Copy + PartialEq + std::fmt::Debug + 'static {
    type Output: Serialize;
    fn parse(value: &Value) -> Option<Self>;
    fn output(self) -> Option<Self::Output>;
}

impl MatrixEntry for f64 {
    type Output = f64;

    fn parse(value: &Value) -> Option<Self> {
        value.as_f64()
    }

    fn output(self) -> Option<Self::Output> {
        self.is_finite().then_some(self)
    }
}

impl MatrixEntry for Complex64 {
    type Output = [f64; 2];

    fn parse(value: &Value) -> Option<Self> {
        let [re, im] = value.as_array()?.as_slice() else {
            return None;
        };
        Some(Self::new(re.as_f64()?, im.as_f64()?))
    }

    fn output(self) -> Option<Self::Output> {
        Some([self.re.output()?, self.im.output()?])
    }
}

fn factor_len<T: MatrixEntry>(rows: usize, cols: usize) -> Fallible<usize> {
    rows.checked_mul(cols)
        .filter(|&len| len > 0 && len <= isize::MAX as usize / std::mem::size_of::<T>())
        .ok_or_else(|| "invalid or overflowing factor dimensions".into())
}

fn factor_matrix<T: MatrixEntry>(
    value: &Value,
    key: &str,
    rows: usize,
    cols: usize,
) -> Fallible<DMatrix<T>> {
    let len = factor_len::<T>(rows, cols)?;
    let values = value
        .as_array()
        .filter(|values| values.len() == len)
        .ok_or_else(|| format!("expected {len} row-major values in {key}"))?;
    let data = values
        .iter()
        .map(|v| T::parse(v).ok_or_else(|| format!("invalid number in {key}")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(DMatrix::from_row_slice(rows, cols, &data))
}

fn row_major<T: MatrixEntry>(matrix: &DMatrix<T>) -> Fallible<Vec<T::Output>> {
    let mut values = Vec::with_capacity(matrix.len());
    for row in matrix.row_iter() {
        for entry in row.iter() {
            values.push(entry.output().ok_or("non-finite factor result")?);
        }
    }
    Ok(values)
}

fn batch_response(device: &str, workspace_bytes: usize, results: Vec<Value>) -> Value {
    let mut response = json!({"device": device, "workspace_bytes": workspace_bytes});
    response["results"] = Value::Array(results);
    response
}

fn factor(input: &Path, complex_values: bool) -> Fallible<Value> {
    let FactorInput {
        cuda,
        backend,
        order,
        rhs_cols,
        items,
        compute,
    } = kernel_input(input)?;
    macro_rules! run {
        ($entry:ty, $prepare:ident) => {{
            factor_len::<$entry>(order, order)?;
            factor_len::<$entry>(order, rhs_cols)?;
            let ctx = kernel_context(compute, cuda, backend == scamper::compute::resident::ResidentBackend::CudaNative)?;
            let mut plan = ctx.$prepare(backend, order, rhs_cols)?;
            let mut results = Vec::with_capacity(items.len());
            for item in items {
                let op = item["op"].as_str().unwrap_or_default();
                let result = (|| -> Fallible<Value> {
                    let a = factor_matrix::<$entry>(&item["matrix"], "matrix", order, order)?;
                    match op {
                        "solve" => {
                            let b = factor_matrix(&item["rhs"], "rhs", order, rhs_cols)?;
                            let run = plan.solve(&a, &b)?;
                            if !run.relative_residual.is_finite() {
                                return Err("non-finite relative residual".into());
                            }
                            Ok(json!({"op": op, "solution": row_major(&run.solution)?,
                                      "relative_residual": run.relative_residual}))
                        }
                        "lu" => {
                            let lu = plan.lu(&a)?;
                            Ok(
                                json!({"op": op, "l": row_major(&lu.l)?, "u": row_major(&lu.u)?,
                                      "permutation": lu.permutation}),
                            )
                        }
                        "qr" => {
                            let qr = plan.qr(&a)?;
                            Ok(json!({"op": op, "q": row_major(&qr.q)?, "r": row_major(&qr.r)?}))
                        }
                        "cholesky" => Ok(json!({"op": op, "l": row_major(&plan.cholesky(&a)?)?})),
                        _ => Err("invalid factor operation".into()),
                    }
                })();
                results.push(result.unwrap_or_else(|e| json!({"op": op, "error": e.to_string()})));
            }
            batch_response(plan.name(), plan.workspace_bytes(), results)
        }};
    }
    Ok(if complex_values {
        run!(Complex64, prepare_complex_solver)
    } else {
        run!(f64, prepare_solver)
    })
}

fn qr(input: &Path) -> Fallible<Value> {
    let QrInput {
        cuda,
        backend,
        rows,
        cols,
        complex_values,
        matrices,
        compute,
    } = kernel_input(input)?;
    macro_rules! run {
        ($entry:ty, $prepare:ident) => {{
            factor_len::<$entry>(rows, cols)?;
            let ctx = kernel_context(compute, cuda, backend == scamper::compute::resident::ResidentBackend::CudaNative)?;
            let mut plan = ctx.$prepare(backend, rows, cols)?;
            let mut results = Vec::with_capacity(matrices.len());
            for matrix in matrices {
                let result = (|| -> Fallible<Value> {
                    let a = factor_matrix::<$entry>(&matrix, "matrix", rows, cols)?;
                    let qr = plan.qr(&a)?;
                    Ok(json!({"q": row_major(&qr.q)?, "r": row_major(&qr.r)?}))
                })();
                results.push(result.unwrap_or_else(|e| json!({"error": e.to_string()})));
            }
            batch_response(plan.name(), plan.workspace_bytes(), results)
        }};
    }
    Ok(if complex_values {
        run!(Complex64, prepare_complex_qr)
    } else {
        run!(f64, prepare_qr)
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResidentInput {
    cuda: Option<CudaBinding>,
    backend: scamper::compute::resident::ResidentBackend,
    buffers: Vec<ResidentBuffer>,
    ops: Vec<ResidentOp>,
    outputs: Vec<usize>,
    #[serde(default)]
    compute: ComputeConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResidentBuffer {
    len: usize,
    values: Option<Vec<f64>>,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum ResidentOp {
    Gemm {
        dst: usize,
        a: usize,
        b: usize,
        rows: usize,
        inner: usize,
        cols: usize,
        #[serde(default)]
        transpose_a: bool,
        #[serde(default)]
        transpose_b: bool,
    },
    Multiply {
        dst: usize,
        a: usize,
        b: usize,
    },
    Dot {
        dst: usize,
        a: usize,
        b: usize,
    },
    Axpy {
        dst: usize,
        a: usize,
        b: usize,
        alpha: f64,
    },
    Uniform {
        dst: usize,
        seed: u64,
        step: u64,
        sample: u64,
        purpose: u64,
        draw: u64,
    },
}

struct ResidentSlot {
    slot: scamper::compute::resident::Slot,
    initialized: bool,
}

fn resident_source(
    slots: &[ResidentSlot],
    index: usize,
) -> Fallible<scamper::compute::resident::Slot> {
    let buffer = slots
        .get(index)
        .ok_or("resident buffer index out of bounds")?;
    if !buffer.initialized {
        return Err(format!("resident buffer {index} is uninitialized").into());
    }
    Ok(buffer.slot)
}

fn resident(input: &Path) -> Fallible<Value> {
    use ResidentOp::*;

    let request: ResidentInput = kernel_input(input)?;
    let mut capacity = 0usize;
    for buffer in &request.buffers {
        if buffer.len == 0
            || buffer
                .values
                .as_ref()
                .is_some_and(|v| v.len() != buffer.len)
        {
            return Err("invalid resident buffer length".into());
        }
        capacity = capacity
            .checked_add(buffer.len)
            .ok_or("resident capacity overflow")?;
    }
    std::alloc::Layout::array::<f64>(capacity)?;
    let ctx = kernel_context(
        request.compute,
        request.cuda,
        request.backend == scamper::compute::resident::ResidentBackend::CudaNative,
    )?;
    let mut session = ctx.resident(request.backend, capacity)?;
    let mut slots = Vec::with_capacity(request.buffers.len());
    for buffer in request.buffers {
        let slot = session.allocate(buffer.len)?;
        if let Some(values) = &buffer.values {
            session.upload(slot, values)?;
        }
        slots.push(ResidentSlot {
            slot,
            initialized: buffer.values.is_some(),
        });
    }
    for op in request.ops {
        let index = match op {
            Gemm { dst, .. }
            | Multiply { dst, .. }
            | Dot { dst, .. }
            | Axpy { dst, .. }
            | Uniform { dst, .. } => dst,
        };
        let dst = slots
            .get(index)
            .ok_or("resident destination out of bounds")?
            .slot;
        let src = |i| resident_source(&slots, i);
        match op {
            Gemm {
                a,
                b,
                rows,
                inner,
                cols,
                transpose_a,
                transpose_b,
                ..
            } => {
                for (m, n) in [(rows, inner), (inner, cols), (rows, cols)] {
                    let len = m.checked_mul(n).ok_or("resident gemm shape overflow")?;
                    if len == 0 || len > capacity {
                        return Err("invalid resident gemm shape".into());
                    }
                }
                let shape = scamper::compute::dense::DenseShape { rows, inner, cols };
                session.gemm(dst, src(a)?, src(b)?, shape, transpose_a, transpose_b)?;
            }
            Multiply { a, b, .. } => session.multiply(dst, src(a)?, src(b)?)?,
            Dot { a, b, .. } => session.dot(dst, src(a)?, src(b)?)?,
            Axpy { a, b, alpha, .. } => session.axpy(dst, src(a)?, src(b)?, alpha)?,
            Uniform {
                seed,
                step,
                sample,
                purpose,
                draw,
                ..
            } => {
                let event = scamper::compute::RngEvent {
                    key: scamper::carlo_rs::RngStreamKey::new(seed),
                    step,
                    sample,
                    purpose,
                    draw,
                };
                session.uniform(dst, event)?;
            }
        }
        slots[index].initialized = true;
    }
    let mut values = Vec::with_capacity(request.outputs.len());
    for index in request.outputs {
        values.push(session.download(resident_source(&slots, index)?)?);
    }
    Ok(json!({"device": session.name(), "stats": session.stats(), "values": values}))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ComplexInput {
    cuda: Option<CudaBinding>,
    backend: scamper::compute::dense::DenseBackend,
    rows: usize,
    inner: usize,
    cols: usize,
    left: Vec<[f64; 2]>,
    right: Vec<[f64; 2]>,
    #[serde(default)]
    compute: ComputeConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FftInput {
    cuda: Option<CudaBinding>,
    backend: scamper::compute::device_fft::FftBackend,
    shape: Vec<usize>,
    batch: usize,
    direction: scamper::compute::fft::FftDirection,
    normalization: scamper::compute::fft::FftNormalization,
    values: Vec<[f64; 2]>,
    #[serde(default)]
    compute: ComputeConfig,
}

fn complex(values: Vec<[f64; 2]>) -> Vec<scamper::compute::Complex64> {
    values
        .into_iter()
        .map(|[re, im]| scamper::compute::Complex64::new(re, im))
        .collect()
}

fn components(values: Vec<scamper::compute::Complex64>) -> Vec<[f64; 2]> {
    values.into_iter().map(|z| [z.re, z.im]).collect()
}

fn complex_dense(input: &Path) -> Fallible<Value> {
    let ComplexInput {
        cuda,
        backend,
        rows,
        inner,
        cols,
        left,
        right,
        compute,
    } = kernel_input(input)?;
    let ctx = kernel_context(
        compute,
        cuda,
        backend == scamper::compute::dense::DenseBackend::CudaNative,
    )?;
    let shape = scamper::compute::dense::DenseShape { rows, inner, cols };
    ctx.plan_complex_dense(backend, shape)?;
    if right.len() != inner * cols {
        return Err("invalid complex dense right length".into());
    }
    let (left, right) = (complex(left), complex(right));
    let start = std::time::Instant::now();
    let mut matrix = ctx.prepare_complex_dense(backend, shape, &left)?;
    let prepare_ns = start.elapsed().as_nanos();
    let start = std::time::Instant::now();
    let output = matrix.apply(&right)?;
    let elapsed_ns = start.elapsed().as_nanos();
    Ok(
        json!({"device": matrix.name(), "plan": matrix.plan(), "prepare_ns": prepare_ns,
              "elapsed_ns": elapsed_ns, "values": components(output)}),
    )
}

fn fft(input: &Path) -> Fallible<Value> {
    let FftInput {
        cuda,
        backend,
        shape,
        batch,
        direction,
        normalization,
        values,
        compute,
    } = kernel_input(input)?;
    if shape.iter().copied().try_fold(batch, usize::checked_mul) != Some(values.len()) {
        return Err("invalid FFT batch length".into());
    }
    let ctx = kernel_context(
        compute,
        cuda,
        backend == scamper::compute::device_fft::FftBackend::CudaNative,
    )?;
    let data = complex(values);
    let start = std::time::Instant::now();
    let mut plan = ctx.prepare_fft(backend, &shape, batch)?;
    let prepare_ns = start.elapsed().as_nanos();
    let start = std::time::Instant::now();
    let output = plan.transform(&data, direction, normalization)?;
    let elapsed_ns = start.elapsed().as_nanos();
    Ok(
        json!({"device": plan.name(), "backend": backend, "shape": shape, "batch": batch,
              "direction": direction, "normalization": normalization, "prepare_ns": prepare_ns,
              "elapsed_ns": elapsed_ns, "values": components(output)}),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CalibrationInput {
    cuda: Option<CudaBinding>,
    backend: scamper::compute::dense::DenseBackend,
    rows: usize,
    inner: usize,
    cols: usize,
    left: Vec<f64>,
    right: Vec<f64>,
    pairs: usize,
    #[serde(default)]
    compute: ComputeConfig,
}

fn calibrate_dense(input: &Path) -> Fallible<Value> {
    let CalibrationInput {
        cuda,
        backend,
        rows,
        inner,
        cols,
        left,
        right,
        pairs,
        compute,
    } = kernel_input(input)?;
    let ctx = kernel_context(
        compute,
        cuda,
        backend == scamper::compute::dense::DenseBackend::CudaNative,
    )?;
    let shape = scamper::compute::dense::DenseShape { rows, inner, cols };
    let (mut executor, report) = ctx.calibrate_dense(backend, shape, &left, &right, pairs)?;
    let values = executor.apply(&right)?;
    Ok(
        json!({"device": executor.name(), "plan": executor.plan(), "calibration": report, "values": values}),
    )
}

fn words(input: &Path) -> Fallible<Value> {
    let request: WordInput = kernel_input(input)?;
    let ctx = request.compute.build()?;
    let executor = ctx.words(request.backend)?;
    let run = executor.run_profiled(&request.left, &request.right, &request.ops)?;
    Ok(json!({"device": executor.info(), "plan": run.plan,
        "elapsed_ns": run.elapsed_ns, "values": run.values}))
}

fn dispatch(args: &[std::ffi::OsString]) -> Fallible<Value> {
    match args {
        [command] if command == "devices" => Ok(json!([scamper::compute::Capabilities::cpu()])),
        [command] if command == "compute-devices" => {
            Ok(json!(scamper::compute::device::devices()?))
        }
        [command] if command == "word-devices" => {
            Ok(json!(scamper::compute::words::word_devices()?))
        }
        [command, input] if command == "words" => words(Path::new(input)),
        [command, input] if command == "dense" => dense(Path::new(input)),
        [command, input] if command == "batch-dense" => batch_dense(Path::new(input)),
        [command, input] if command == "calibrate-batch-dense" => {
            selected_products(Path::new(input), true)
        }
        [command, input] if command == "auto-batch-dense" => {
            selected_products(Path::new(input), false)
        }
        [command, input] if command == "factor" => factor(Path::new(input), false),
        [command, input] if command == "complex-factor" => factor(Path::new(input), true),
        [command, input] if command == "qr" => qr(Path::new(input)),
        [command, input] if command == "resident" => resident(Path::new(input)),
        [command, input] if command == "complex-dense" => complex_dense(Path::new(input)),
        [command, input] if command == "calibrate-dense" => calibrate_dense(Path::new(input)),
        [command, input] if command == "fft" => fft(Path::new(input)),
        [command, input, root, flags @ ..] => {
            let command = command.to_str().unwrap_or_default();
            execute(command, Path::new(input), Path::new(root), flags)
        }
        _ => Err(USAGE.into()),
    }
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match dispatch(&args) {
        Ok(value) => {
            println!("{value}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            if let Some(input) = args.get(1) {
                eprint!("{}: ", Path::new(input).display());
            }
            eprintln!("{error}");
            ExitCode::from(2)
        }
    }
}
