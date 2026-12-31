//! Independent research chains with one checkpoint history per chain.

use std::env;
use std::error::Error;
use std::fs;
use std::io;
use std::path::Path;
use std::process::ExitCode;

use scamper::carlo_rs::compute::{ComputeConfig, ComputeContext};
use scamper::compute::{Complex64, DMatrix};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

type Fallible<T> = Result<T, Box<dyn Error>>;
const USAGE: &str = "usage: research --version\n       research <analyze|fit|physics> <INPUT|-> [--json-errors]\n       research <allocate-preview|allocate-apply> <INPUT|-> ROOT [--json-errors]\n       research <validate|preview|run|status|resume|results|calibrate|slurm-preview|slurm-submit> INPUT ROOT \
                     [--compute JSON] [--pause-after-commit] [--strict] [--append-from CHAIN] [--slurm JSON] [--json-errors]\n       research records ARCHIVE_DIR|LEGACY_FILE [--json-errors]\n       research slurm-status JOB_ID\n       research devices | compute-devices | word-devices | <words|dense|batch-dense|calibrate-batch-dense|auto-batch-dense|factor|complex-factor|qr|resident|complex-dense|calibrate-dense|fft> <INPUT|->";

use scamper::research::{self, Options};
fn parse_flags(flags: &[std::ffi::OsString]) -> Fallible<(Options, Option<ComputeConfig>)> {
    let mut opts = Options::default();
    let mut compute = None;
    let mut flags = flags.iter();
    while let Some(flag) = flags.next() {
        match flag.to_str() {
            Some("--pause-after-commit") if !opts.pause_after_commit => {
                opts.pause_after_commit = true
            }
            Some("--strict") if !opts.strict => opts.strict = true,
            other => parse_value_flag(other, &mut opts, &mut compute, &mut flags)?,
        }
    }
    Ok((opts, compute))
}

fn parse_value_flag(
    flag: Option<&str>,
    opts: &mut Options,
    compute: &mut Option<ComputeConfig>,
    flags: &mut std::slice::Iter<'_, std::ffi::OsString>,
) -> Fallible<()> {
    let mut arg = || flags.next().and_then(|arg| arg.to_str()).ok_or(USAGE);
    match flag {
        Some("--compute") if compute.is_none() => {
            *compute = Some(serde_json::from_str::<ComputeConfig>(arg()?)?)
        }
        Some("--append-from") if opts.append_from.is_none() => {
            opts.append_from = Some(arg()?.parse()?)
        }
        Some("--slurm") if opts.slurm.is_none() => opts.slurm = Some(serde_json::from_str(arg()?)?),
        Some("--chain") if opts.chain.is_none() => opts.chain = Some(arg()?.parse()?),
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn execute(
    command: &str,
    input: &Path,
    root: &Path,
    flags: &[std::ffi::OsString],
) -> Fallible<Value> {
    let (opts, compute) = parse_flags(flags)?;
    let mut request: Value = kernel_input(input)?;
    if let Some(policy) = compute {
        let object = request.as_object_mut().ok_or("expected job object")?;
        if object.contains_key("compute") {
            return Err("specify compute only once, in the input or via --compute".into());
        }
        object.insert("compute".to_owned(), json!(policy));
    }
    research::execute(command, request, root, &opts)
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
    let request = kernel_input(input)?;
    if complex_values {
        factor_batch(request, ComputeContext::prepare_complex_solver)
    } else {
        factor_batch(request, ComputeContext::prepare_solver)
    }
}

fn factor_batch<T: MatrixEntry + scamper::compute::linalg::LinalgScalar>(
    request: FactorInput,
    prepare: impl FnOnce(
        &ComputeContext,
        scamper::compute::resident::ResidentBackend,
        usize,
        usize,
    ) -> Result<
        scamper::compute::solver::SolverPlan<T>,
        scamper::compute::ComputeError,
    >,
) -> Fallible<Value> {
    let FactorInput {
        cuda,
        backend,
        order,
        rhs_cols,
        items,
        compute,
    } = request;
    factor_len::<T>(order, order)?;
    factor_len::<T>(order, rhs_cols)?;
    let ctx = kernel_context(
        compute,
        cuda,
        backend == scamper::compute::resident::ResidentBackend::CudaNative,
    )?;
    let mut plan = prepare(&ctx, backend, order, rhs_cols)?;
    let mut results = Vec::with_capacity(items.len());
    for item in items {
        let op = item["op"].as_str().unwrap_or_default();
        let result = factor_item(&mut plan, &item, op, order, rhs_cols);
        results.push(result.unwrap_or_else(|e| json!({"op": op, "error": e.to_string()})));
    }
    Ok(batch_response(plan.name(), plan.workspace_bytes(), results))
}

fn factor_item<T: MatrixEntry + scamper::compute::linalg::LinalgScalar>(
    plan: &mut scamper::compute::solver::SolverPlan<T>,
    item: &Value,
    op: &str,
    order: usize,
    rhs_cols: usize,
) -> Fallible<Value> {
    let a = factor_matrix::<T>(&item["matrix"], "matrix", order, order)?;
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

fn resident_capacity(buffers: &[ResidentBuffer]) -> Fallible<usize> {
    let mut capacity = 0usize;
    for buffer in buffers {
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
    Ok(capacity)
}

fn resident_shape(
    rows: usize,
    inner: usize,
    cols: usize,
    capacity: usize,
) -> Fallible<scamper::compute::dense::DenseShape> {
    for (m, n) in [(rows, inner), (inner, cols), (rows, cols)] {
        let len = m.checked_mul(n).ok_or("resident gemm shape overflow")?;
        if len == 0 || len > capacity {
            return Err("invalid resident gemm shape".into());
        }
    }
    Ok(scamper::compute::dense::DenseShape { rows, inner, cols })
}

impl ResidentOp {
    fn destination(&self) -> usize {
        use ResidentOp::*;
        match self {
            Gemm { dst, .. }
            | Multiply { dst, .. }
            | Dot { dst, .. }
            | Axpy { dst, .. }
            | Uniform { dst, .. } => *dst,
        }
    }
}

fn apply_resident_op(
    session: &mut scamper::compute::resident::ResidentSession,
    slots: &mut [ResidentSlot],
    capacity: usize,
    op: ResidentOp,
) -> Fallible<()> {
    use ResidentOp::*;
    let index = op.destination();
    let dst = slots
        .get(index)
        .ok_or("resident destination out of bounds")?
        .slot;
    let src = |i| resident_source(slots, i);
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
            let shape = resident_shape(rows, inner, cols, capacity)?;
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
    Ok(())
}

fn resident(input: &Path) -> Fallible<Value> {
    let request: ResidentInput = kernel_input(input)?;
    let capacity = resident_capacity(&request.buffers)?;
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
        apply_resident_op(&mut session, &mut slots, capacity, op)?;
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

fn dispatch_kernel(command: &str, input: &Path) -> Fallible<Value> {
    match command {
        "words" => words(input),
        "dense" => dense(input),
        "batch-dense" => batch_dense(input),
        "calibrate-batch-dense" => selected_products(input, true),
        "auto-batch-dense" => selected_products(input, false),
        "factor" => factor(input, false),
        "complex-factor" => factor(input, true),
        "qr" => qr(input),
        "resident" => resident(input),
        "complex-dense" => complex_dense(input),
        "calibrate-dense" => calibrate_dense(input),
        "fft" => fft(input),
        _ => Err(USAGE.into()),
    }
}

fn dispatch_info(command: &str) -> Fallible<Value> {
    match command {
        "--version" => Ok(json!({"version":env!("CARGO_PKG_VERSION")})),
        "devices" => Ok(json!([scamper::compute::Capabilities::cpu()])),
        "compute-devices" => Ok(json!(scamper::compute::device::devices()?)),
        "word-devices" => Ok(json!(scamper::compute::words::word_devices()?)),
        _ => Err(USAGE.into()),
    }
}

fn dispatch_analysis(command: &std::ffi::OsStr, input: &Path) -> Fallible<Value> {
    let data: Value = kernel_input(input)?;
    let digest = scamper::carlo_rs::job::record::input_digest(&data)?;
    let mut result = if command == "fit" {
        scamper::carlo_rs::diagnostics::analysis::fit_json(data)?
    } else {
        scamper::carlo_rs::diagnostics::analysis::analyze(data)?
    };
    result["input_digest"] = digest.into();
    result["analysis_version"] = env!("CARGO_PKG_VERSION").into();
    Ok(result)
}

fn dispatch_single_input(command: &str, input: &std::ffi::OsStr) -> Fallible<Value> {
    match command {
        "physics" => {
            let data = kernel_input(Path::new(input))?;
            Ok(serde_json::to_value(scamper::physics::analyze(data)?)?)
        }
        "records" => {
            let records = scamper::carlo_rs::job::stored::read_records(Path::new(input))?;
            Ok(serde_json::to_value(records)?)
        }
        "slurm-status" => research::scheduler_status(input.to_str().ok_or(USAGE)?),
        _ => dispatch_kernel(command, Path::new(input)),
    }
}

fn dispatch(args: &[std::ffi::OsString]) -> Fallible<Value> {
    match args {
        [command] => dispatch_info(command.to_str().ok_or(USAGE)?),
        [command, input] | [command, input, _] if command == "analyze" || command == "fit" => {
            dispatch_analysis(command, Path::new(input))
        }
        [command, input] => dispatch_single_input(command.to_str().ok_or(USAGE)?, input),
        [command, input, root, flags @ ..] => {
            let command = command.to_str().unwrap_or_default();
            execute(command, Path::new(input), Path::new(root), flags)
        }
        _ => Err(USAGE.into()),
    }
}

fn main() -> ExitCode {
    let mut args: Vec<_> = env::args_os().skip(1).collect();
    let structured = args.last().is_some_and(|arg| arg == "--json-errors");
    if structured {
        args.pop();
    }
    if args.first().is_some_and(|arg| arg == "extensions") {
        return match scamper::extensions() {
            Ok(registry) => scamper::carlo_rs::extension::cli(&registry, &args),
            Err(error) => {
                println!("{}", json!({"error":error}));
                ExitCode::from(2)
            }
        };
    }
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
            if structured {
                let stage = args.first().and_then(|s| s.to_str()).unwrap_or("arguments");
                eprintln!("{}", research::diagnostic(stage, error.as_ref()));
            }
            ExitCode::from(2)
        }
    }
}
