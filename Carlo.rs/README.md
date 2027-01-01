# Carlo.rs

A Rust implementation of the [Carlo.jl](https://github.com/lukas-weber/Carlo.jl) Monte Carlo simulation framework with **100% core feature parity**.

## Research runs in this checkout

`job::grid::TaskGrid` assigns logical streams independently of execution order. `output::archive` stores summaries, bins or series. Use `output::reanalyze` for paired resampling and `diagnostics::{series, chains, precision}` for correlation, convergence and stopping decisions. `evaluable::multistate` accepts positive frequencies and reports free-energy differences only within connected components.

`job::resume::Session` supports deterministic single-stream replay with Xoshiro256++ and one scalar per production sweep. A restart must reproduce the committed prefix. `job::slurm` generates a preview. Submission remains with the caller.

```bash
cargo test --locked -p carlo-rs --test upgrade_b01 --test upgrade_b02 --test upgrade_c01 --test upgrade_c02 --test upgrade_c03
cargo test --locked -p carlo-rs --test upgrade_e01 --test upgrade_e02 --test upgrade_f01 --test upgrade_h01 --test upgrade_h02
```

## CPU compute in this checkout

`carlo_rs::compute` ships inside Carlo. Use `ComputeContext::serial()` or `ComputeContext::cpu(threads, memory_limit_bytes)?`. Clones share the private Rayon pool and memory budget. The budget accounts for registered buffers and explicitly reserved workspace, not total process RSS, the stack, or application-owned allocations. Use `reserved_bytes()` and `peak_reserved_bytes()` to inspect it. Serial submissions complete inline; `submit` on a parallel context returns an `Event` whose `wait()` returns the operation result. Dropping the event discards the result without cancelling work.

`Scheduler<RayonBackend>::try_run_parallel_with_compute` shares this pool across independent chains and returns results in task order. A model can use `ctx.compute_context()` during a sweep. Rebind the compute context when opening a checkpoint with `job::resume::Session::open_with_compute`; no thread or pool identity is persisted. `Batch::checkpoint()` stores only logical progress: save it together with the application state and any partial bins. Use `job::slurm::Resources::for_compute` to add host overhead in MiB to an explicit compute budget for each array task.

For repeated calls, `ComputeContext::prepare_operator` and `OperatorRegistry::prepare` reserve one scratch allocation sized by a prototype. Each `PreparedOperator::execute` initializes the requested slice afresh and rejects inputs above capacity. The reservation ends when the prepared operator is dropped. `Batch::plan_workers::<T>` estimates how many workspaces and `Result<T, ComputeError>` slots fit before allocation. Include nested scratch in the per-worker estimate. `Batch::run_with_workers` reuses those workspaces and commits results by sample ID. Only the committed prefix survives an interruption; workspace indices must never determine the random stream.

`compute::fft::FftPlan` uses radix-2 for power-of-two axes and Bluestein convolution otherwise. Query `scratch_lengths()` for the gather and convolution buffers when using `transform_blocks`. The higher-level `transform` manages its own scratch budget.

`examples/quartic.rs` estimates the ratio of partition functions for a quartic perturbation of a Gaussian using a registered operator, reusable workspaces and reproducible independent bins. It uses only `carlo-rs` and the Rust standard library. From the workspace root, run `cargo run --locked -p carlo-rs --example quartic -- 4`. For a separate application copy the source into `src/main.rs` and use a path dependency on this checkout's `Carlo.rs`.

`compute::pool::BufferPool::new(&ctx, max_cached_bytes)` caches host buffers by exact shape. `acquire(&shape, value)` initializes a lease, and dropping the lease returns eligible storage. Idle buffers still count toward the context budget. Inspect `stats()` or release idle storage with `trim()` before reserving unrelated workspaces.

`compute::graph::ComputeGraph::<T>::new()` accepts named operations through `add_node(name, dependencies, operation)`. Refer to earlier nodes by the IDs returned from `add_node`. Each closure receives `(&ComputeContext, &[&T])` with inputs in dependency order. `execute(&ctx)` consumes the graph, runs one dependency level at a time and returns results in submission order. Failures block dependent nodes only. Serialize `report.stats` independently of the values. `total_wall_ns` measures the whole graph; concurrent node times overlap.

## Double-precision operators in this checkout

`compute::dense` multiplies flat row-major `f64` matrices. Set `shape = DenseShape { rows, inner, cols }`. `ctx.plan_dense(backend, shape)` checks the build, dimensions and workspace without opening a device. `let mut matrix = ctx.prepare_dense(backend, shape, &left)?;` binds the device and fixes the left operand. Call `matrix.apply(&right)?` with different right operands of the same shape. `apply_profiled` times validation through readback; `matrix.plan()` separates initial upload from per-call transfer. Returned vectors are caller-owned. For matrix byte lengths A, B, C, the reservation covers A+C on CPU and 2A+2B+3C for device buffers, staging and one returned product. It excludes driver and interpreter overhead.

`DenseBackend::Cpu` uses compensated inner products. `VulkanSoftware` and `VulkanGpu` require `gpu-wgpu` and `SHADER_F64`. `CudaCupy` requires `cuda`, an isolated `python3 -I` environment with NumPy and CUDA CuPy, and exactly one visible NVIDIA device. The subprocess starts on explicit preparation, retains device arrays across calls and exits when the matrix is dropped. Each exchange has a 300-second timeout. No backend silently substitutes another or changes precision. `shifted_gram_with_backend` offloads the forward projection only; `apply_reference` recomputes the full product on CPU.

`Batch::plan_hybrid(&capacities)` previews the next contiguous sample ranges. Put a prepared executor in each `compute::hybrid::HybridSlot::new(capacity, executor)?`. `run_hybrid` dispatches independent shards through the shared pool and commits by logical ID. After an error, resume from the committed prefix with any valid slot layout. Only commit may publish results. Use each slot's `stats` for evaluated and committed counts and elapsed time. Capacities are explicit, not inferred from hardware.

`job::slurm::preview_single_gpu` requests one GPU per array element and limits the array to one active element. Slurm controls device visibility. The caller is responsible for coordinating across separate submissions and hosts.

### Native CUDA and batched transforms

Enable the `cuda` Cargo feature and build the optional native worker once on a little-endian CUDA host. From the `carlo-rs` package directory, use the CUDA toolkit to build both fixed-shape operations and resident sessions:

```sh
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
mkdir -p target
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -x cu -DCARLO_RESIDENT -DCARLO_SOLVER \
  src/compute/cuda_worker.cpp -lcusolver -lcublas -lcufft -o target/carlo-cuda-worker
export CARLO_CUDA_WORKER="$PWD/target/carlo-cuda-worker"
```

Use a trusted absolute executable path. Without explicit binding, expose exactly one allocated GPU. With multiple visible devices, bind a context or specify a device pool. The child inherits the scheduler's device mask. `DenseBackend::CudaNative` uses cuBLAS with a persistent left operand; `prepare_complex_dense` accepts `Complex64` and supports CPU and native CUDA, without conjugation. Native execution needs neither Python nor CuPy. Each prepared CUDA object owns a separate process and stream. Transfers are asynchronous on the stream; the public call returns after readback. Driver, library-private allocations and process overhead are outside the explicit workspace budget.

`ctx.prepare_fft(FftBackend::CudaNative, &[3, 5], 4)?` prepares four row-major 3×5 transforms. Pass `FftBackend::Cpu` to use the same interface on a CPU. `plan.transform(&data, direction, normalization)?` returns a new array. The last axis varies fastest; normalization uses 15, not 60. CUDA reserves one device array, staging, one output and the work area reported by cuFFT. Plans support one to three axes. CPU `FftPlan` remains available for partial-axis transforms.

For repeated real products, `let (mut matrix, report) = ctx.calibrate_dense(candidate, shape, &left, &right, 20)?;` prepares CPU and one physical candidate together. The report covers alternating pairs of warm calls including transfers, excluding preparation. A numerically valid candidate wins only if the lower bound of the two-sided median speedup interval exceeds one. The interval assumes independent timing pairs under comparable load. An unavailable or slower candidate leaves the CPU matrix active and records the reason. Use `matrix.apply(&right)?` to reuse the selected instance. No policy is persisted across jobs.

### Real and complex solvers

`ctx.prepare_solver(backend, order, rhs_cols)?` prepares a plan for square `DMatrix<f64>` inputs and `order × rhs_cols` right-hand sides. Choose `compute::resident::ResidentBackend::Cpu` or `CudaNative`. Native plans require `CARLO_SOLVER` and cuSOLVER. Reuse the same plan for `lu`, `qr`, `cholesky` and `solve`. LU returns a zero-based row permutation with `A[permutation, :] = L U`. QR returns explicit Q and R. Cholesky expects symmetric positive definite input and returns L. Solve uses pivoted LU and reports the relative residual computed on the host.

`ctx.prepare_complex_solver(backend, order, rhs_cols)?` offers the same operations on `DMatrix<Complex64>`. Complex Cholesky requires Hermitian positive definite input and returns L such that `A = L Lᴴ`. For a rectangular matrix, call `ctx.prepare_qr(backend, rows, cols)?` or `ctx.prepare_complex_qr(backend, rows, cols)?`, then `plan.qr(&matrix)?`. For `r = min(rows, cols)`, Q has shape `rows × r` and R has shape `r × cols`. Native complex and rectangular plans require the updated CS02 worker.

The `_batch` methods preserve input order, with one result per item. Native factorization requests run sequentially in a dedicated worker and reuse its workspace. A singular pivot or non-positive leading minor fails that item; a failed connection closes the worker. `workspace_bytes()` reports plan storage. Returned matrices belong to the caller.

### Adaptive CPU and multi-GPU batches

Build `compute::fleet::DevicePool::new(&host, &specs)` from `DeviceSpec::Cpu { capacity, memory_limit_bytes }` and/or `DeviceSpec::CudaNative { ordinal, capacity, memory_limit_bytes }`. Each CUDA ordinal must be visible and unique. `capacity` is the maximum number of samples per dispatch. Use at least as many host threads as lanes for concurrent dispatch. A one-thread context serializes their work. CPU-only pools do not query CUDA.

Managed allocations charge both the lane and the parent context. Clones of a lane share its limit; sibling allocations count toward the parent limit only. Set the parent budget high enough for simultaneous workspaces and staged results. These limits exclude driver allocations, arbitrary application heap payloads and the returned collection. Read `pool.lanes()` in specification order for context counters.

`pool.map(len, policy, |ctx, backend, range| ...)` collects one result per ID. `pool.run(&mut batch, policy, init, evaluate, commit)` retains one worker per lane for the run. `Batch::run_adaptive` also accepts user-owned `HybridSlot`s directly. Measured samples per unit time adjust subsequent shard sizes within the capacity limits. `AdaptiveReport` records per-slot assignments, evaluations, commits and elapsed time, retries and failed slots. This is per-run feedback, not a persistent performance profile.

Use `compute::adaptive::RetryPolicy::FailFast` to propagate a dispatch failure. `Reassign` retires a lane on `ComputeError::Execution` from the evaluator and redistributes missing IDs among the remaining lanes. Invalid inputs, numerical errors, budget refusals, setup and commit errors propagate. Evaluation must be replayable, with random streams indexed by logical ID. Publish effects only in `commit`, atomically on success. `Break` accepts that ID and discards subsequent results. Save `batch.checkpoint()` together with the application state; `Batch::resume` can continue under a different device layout. `map` and `batch_dense` return in-memory results; use `run` for application checkpoints.

### MPI rank placement and Slurm

Use `job::slurm::preview_mpi` with `MpiResources { nodes, ranks_per_node, binding }` and per-rank CPU and memory limits. The generated array runs one MPI world at a time. Use an MPI-aware executable. All ranks call `MpiBackend::bind_slurm_context` with the same layout. For manual launches use `bind_compute_context`. With `RankBinding::PerTaskGpu` each process must have a single GPU isolated by the launcher. With `SharedGpus { gpus_per_node: g }` the first g local ranks take distinct ordinals from the common visible list; remaining ranks use CPU.

Call `map_logical_range` collectively with identical bounds. Each nonempty rank evaluates one contiguous interval without re-entering MPI. Rank zero receives the ordered host vector; other ranks receive `None`. Limit each window to the MPI count range and available root memory. All participating ranks must remain alive throughout the collective.

### Explicit native device selection

`compute::device::devices()?` lists the CPU and, with `cuda` and an updated `CARLO_CUDA_WORKER`, visible CUDA ordinals, total memory, hardware properties and worker capabilities. `device::cuda_memory(ordinal)?` queries free and total memory on one selected device. This opens a CUDA context and returns a snapshot. `let bound = ctx.with_cuda_device(ordinal, memory_limit_bytes)?;` keeps the CPU pool and shared accounting, caps tracked allocations at the smaller of the two limits, and directs native CUDA workers to that visible ordinal. This does not reserve VRAM. Select the native backend explicitly when preparing each operator. A binding does not change process-wide visibility or move CPU tasks.

### Resident real and complex operations

`ctx.resident(ResidentBackend::Cpu, capacity)?` and `ctx.resident(ResidentBackend::CudaNative, capacity)?` use the same `compute::resident` API. One native session owns one process, a primary stream, a cuBLAS handle and a contiguous device allocation. Large transfers alternate between two halves of the pinned host page so pipe I/O can overlap device copies. Events guard reuse of each half. The fixed-shape CD01 worker built with plain C++ still supports `dense`, `complex-dense` and `fft`. Rebuild with `CARLO_RESIDENT` above for CR01 sessions and native CUDA `shifted_gram_with_backend`.

Capacity is in `f64` elements. CUDA also reserves one pinned host page of `min(capacity, 8192)` elements. The budget excludes caller-owned arrays, including downloaded results. `allocate(len)` takes a contiguous range; `release(slot)` invalidates all copies of that handle. Reused storage needs a fresh write. `upload` and `uniform` initialize inputs. `gemm`, `multiply`, `axpy` and `dot` write separate destinations; inputs may coincide. `uniform(dst, event)` increments only `event.sample`. Check `download` for numerical errors before committing a result. `stats()` counts logical upload/readback bytes on either backend, peak and live elements, and arithmetic or random operations. Counts exclude command traffic.

Use `compute::resident::kernel::{KernelOp::*, KernelRegistry}` for custom elementwise `f64` functions. For `tanh(0.5*x + y)`, call `registry.register("activation", &[X, Const(0.5), Mul, Y, Add, Tanh])?` on a default registry. `let kernel = registry.prepare("activation", &mut session)?;` uploads the validated postfix program once. Repeat `session.run_kernel(&kernel, dst, x, y)?`, then `session.release_kernel(kernel)?`. Supply three equal-length slots with a distinct destination. Programs use two arena words per instruction, at most 128 instructions and 16 stack entries. One execution takes one CPU pass or one CUDA launch. Rebuild the CR01 worker for `KERN` and `STRM`.

`compute::resident::streams::StreamGraph::new(stream_count)?` supports 1–8 streams and 1–4096 calls to `multiply`, `axpy`, `dot` or `copy`, with the stream index as the first argument. It tracks conflicting reads and writes automatically. `depends_on(node, earlier)?` adds an explicit dependency. Reuse `let plan = graph.finish()?;` with `plan.execute(&mut session)?` while the original slots remain live. CUDA runs independent branches on nonblocking streams, joining them with events before returning. CPU execution follows topological order. For asynchronous submission, `let done = plan.submit(session).wait()?;` returns ownership in `done.session`; check `done.result?` for execution errors. Keep the event before calling `wait()` to do other work first. A serial context runs inline.

`gemm(dst, a, b, shape, transpose_a, transpose_b)` takes one row-major product. `gemm_batch(dst, a, b, shape, batch)` takes consecutive **column-major** real matrices to match `DMatrix::as_slice()` and the QR plans. Each of the `batch` products uses `rows × inner`, `inner × cols` and `rows × cols` elements, respectively, for the two inputs and output. No matrix is broadcast or transposed. Rebuild the CR01 worker to use the `DGMB` command, which submits one strided cuBLAS product for the batch.

`allocate_complex(len)` takes a complex element count and returns a typed slot. Each element occupies two `f64` words starting at an even offset. Mixing real and complex slots can leave one alignment word between them. Use `upload_complex`, `complex_gemm`, `download_complex` and `release_complex` with these slots. For `complex_gemm_batch(dst, a, b, product)`, `ComplexProduct` specifies the batch count, the output and contraction dimensions (`DenseShape`), and `MatrixOp::{Normal, Transpose, Adjoint}` for each input. Each slot holds consecutive row-major matrices, one per batch item. The native session submits the entire batch as one cuBLAS strided product. Rebuild the worker after upgrading from a real-only CR01 build.

`session.scale_complex(dst, src, factors)?` multiplies the real and imaginary parts of each `src` element by the same real factor. Use distinct complex slots of equal length and one real slot with one factor per complex element. Rebuild the CR01 worker for `ZSCM`. Factors and intermediate amplitudes stay resident between transforms.

`session.fft(slot, &shape, batch, direction, normalization, workspace_limit_bytes)?` transforms a `ComplexSlot` in place on one to three axes. The last axis varies fastest. Scaling uses the volume of one tensor. CPU workspace includes the plan, contiguous complex staging and scratch. On CUDA the last shape and batch reuse a cuFFT plan. The session reserves the largest explicit CUDA work area required so far until drop. The per-call limit applies even when a plan is cached. A rejected workspace request leaves the input unchanged. A CUDA transform does not transfer the signal back to the host.

`session.upload_csr(&view)?` stores a validated `sparse::CsrView`. For unweighted adjacency use `session.upload_neighbors(&offsets, &indices, cols)?`. Both require positive dimensions, allow empty rows and retain repeated entries. The packed matrix uses `rows + 1 + nnz` words plus `nnz` more words for weights when supplied. Packing temporarily reserves that many host words as well. `session.spmv(dst, &matrix, x)?` writes a distinct destination and keeps the input and matrix resident. Call `session.release_csr(matrix)?` to reuse its range. Rebuild the CR01 worker for these operations.

`session.power_spectrum(dst, src)?` writes `|z|² + 0i` elementwise into a separate, equally sized complex slot. It applies no FFT or normalization. A forward FFT, power spectrum and inverse FFT can run without a host round trip.

`ctx.connected_components(backend, vertices, &edges, &sites, &bonds)?` labels an undirected graph under independent masks. Supply zero-based edge pairs and configuration-major Boolean masks of lengths `batch * vertices` and `batch * edges.len()`. Only active edges with two active endpoints connect sites. Each active site's label is its component's smallest vertex; inactive sites get `vertices`. Graphs with positive vertex count accept isolated sites, repeated edges, self-loops and empty batches. CUDA uses a shared endpoint list, the two masks and two words per vertex per configuration for parents and output. Rebuild the CR01 worker for `ZPWR` and `CCMP`.

For a Jacobian of shape `M × P`, native CUDA keeps the Jacobian and diagonal resident for the lifetime of a shifted Gram operator. Each application uploads and downloads `P` doubles each; the `M` projections stay on the device. The solver still checks convergence using the host reference operator.

## Integer kernels in this checkout

`compute::words::word_devices()` lists the CPU and, with `gpu-wgpu`, Vulkan adapters for 32-bit word operations. Choose `ctx.words(WordBackend::Cpu)`, `VulkanSoftware` (CPU adapter) or `VulkanGpu` (integrated/discrete adapter). Opening a requested backend never substitutes another class. Reuse the executor across calls. `info()` reports the selected adapter. The word adapter list does not establish double-precision support. `ComputeConfig` describes host resources.

`executor.run(&left, &right, &ops)` starts with `left[i]` and applies 1–64 instructions against the same `right[i]`: `And`, `Or`, `Xor`, `WrappingAdd`, `WrappingSub` or `HammingDistance`. The last computes `popcount(accumulator ^ right[i])`. `plan(len, &ops)` sizes the full output and a bounded working chunk, and `run_profiled` includes all chunks and readback in its wall time. For `n` words and `k` instructions in one Vulkan chunk, the planned workspace is `24n + 8k` bytes, excluding the final output, caller inputs and driver-private memory. The logical upload is `8n + 4k` bytes and the readback is `4n` bytes. Transfer fields sum the payload across chunks; they are zero on the CPU backend. The returned vector belongs to the caller. `fold_hamming_u64` accepts indexed pairs of packed 64-bit words and runs a reducer in original order, without materializing every pair at once. CMC uses this to sum physical bond energies over 64 replicas.

## Overview

Carlo.rs is a framework for developing high-performance, distributed Monte Carlo simulations. It handles model-independent tasks:

- **Autocorrelation and error analysis** - Automatic binning, jackknife resampling, and decorrelated autocorrelation time estimation
- **MPI scheduling** - Monte Carlo-aware distributed execution with controller-worker architecture
- **Checkpointing** - Resume simulations from saved HDF5 state
- **Complex observables** - Native support for complex number measurements
- **Performance monitoring** - Sweep rate tracking and elapsed time display

while leaving all flexibility of implementing Monte Carlo updates and estimators to you.

## Quick Start

Add to your `Cargo.toml`:

```toml
[dependencies]
carlo-rs = "=0.1.0-dev10.1"
rand_xoshiro = "0.8"
```

Implement the `MonteCarlo` trait for your model:

```rust
use carlo_rs::{accept_log_probability, MonteCarlo, Context, CarloError, FromParams, Params, Scheduler, RunConfig, RayonBackend};
use rand_xoshiro::Xoshiro256PlusPlus;

struct IsingMC {
    spins: Vec<i8>,
    beta: f64,
}

impl MonteCarlo for IsingMC {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        for i in 0..self.spins.len() {
            // Metropolis update
            let neighbor_sum = self.spins[(i + 1) % self.spins.len()]
                + self.spins[(i - 1 + self.spins.len()) % self.spins.len()];
            let dE = 2.0 * self.spins[i] as f64 * neighbor_sum as f64;
            if accept_log_probability(-dE * self.beta, &mut ctx.rng) {
                self.spins[i] *= -1;
            }
        }
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let m = self.spins.iter().sum::<i8>() as f64 / self.spins.len() as f64;
        ctx.measure("Magnetization", m.abs());
        // Complex observables are also supported:
        // ctx.measure_complex("OrderParameter", re, im);
    }
}

impl FromParams for IsingMC {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Ok(Self {
            spins: vec![1; params.get::<usize>("L").unwrap_or(100)],
            beta: params.get::<f64>("beta").unwrap_or(1.0),
        })
    }
}
```

## Explicit run lifecycle

`Context` exposes the scheduler-owned `RunPhase`:

```text
Initialization -> Thermalization -> Measurement -> Finished
```

`Scheduler`, incremental `Run`, and parallel tempering invoke the default-compatible `MonteCarlo::on_phase_start` and `on_phase_end` hooks. Adaptive kernels can therefore change parameters during thermalization and freeze them before the first production sweep without inferring state from counters.

```rust,ignore
fn on_phase_start(&mut self, phase: RunPhase, _ctx: &mut Context<Self::Rng>) {
    if phase == RunPhase::Measurement {
        self.freeze_adaptation();
    }
}
```

Existing `MonteCarlo` implementations do not need to define these hooks.

Dynamic kernels can additionally report distinct clocks through `Context`:

```text
Sweeps | Attempts | AcceptedMoves | EventTime
```

Use `record_attempts`, `record_accepted_moves`, and `advance_event_time` rather
than interpreting a scheduler sweep as physical time. `simulation_clocks()`
returns typed `SimulationClock` readings, and checkpoint state preserves the
new counters while older checkpoints default them to zero.

For convergence-driven warmup, `Scheduler::run_controlled` accepts an `AdaptiveRunControl`. The controller returns `ContinueAdaptation`, `BeginProduction`, `ContinueProduction`, or `Stop` after each completed sweep. This adds adaptive scheduling without changing the fixed-count `run_one` API or putting physics into the scheduler.

## Array observables and provenance

`Context::try_measure_array(name, &values)` records one vector sample per sweep (correlation
profiles, robustness curves, survival probabilities). A later sample whose length disagrees
returns `CarloError::ShapeMismatch` naming the observable. The original `measure_array`
method returns `()` and panics on a length mismatch.
At finalize time the `Run`/`Scheduler`/PT chains split measurements so that:

- scalar observables land in `Results::estimates` (unchanged semantics);
- array observables land in `Results::array_estimates` as `ArrayEstimate { shape, elements }`
  with one independent `Estimate` (mean, stderr, per-element autocorrelation time) per
  element.

`Results::to_json` writes arrays under `array_observables` (omitted when empty, so
scalar-only output is unchanged); `Results::from_json` round-trips the format and accepts
legacy files. `Results::merge` combines arrays element-wise with the scalar weighting and
skips observables whose shapes disagree across runs rather than flattening them.

`Metadata::attributes` is a generic `BTreeMap<String, serde_json::Value>` for domain
adapters to attach provenance (process policy, curve coordinates). Carlo.rs stores, merges,
and round-trips these values without interpreting them; JSON omits the map when empty.

## Features

| Feature | Description | Dependencies |
|---------|-------------|--------------|
| `hdf5` | HDF5 checkpoint and measurement files | `libhdf5-dev` |
| `mpi` | MPI distributed backend | `libopenmpi-dev` |

Random streams are derived from logical task/run/chain/replica/phase identities through `RngStreamKey`.

## Installation

### System Dependencies (Ubuntu/Debian)

```bash
sudo apt-get install libhdf5-dev openmpi-bin libopenmpi-dev
```

### Build

```bash
# Basic build
cargo build --release

# With HDF5 support
cargo build --release --features hdf5

# With MPI support
cargo build --release --features mpi

# Full feature set
cargo build --release --features "hdf5 mpi"
```

## Migrating from 0.1.0-dev2

- Replace `carlo-rs --job-dir my_job run` with `carlo-rs --job-dir my_job plan`.
  The old spelling exits with code 2. `plan` prepares directories. Your application
  runs the simulation, including any MPI work. The Rust entry point `cli_run()`
  keeps its name.
- `plan` reads an optional sibling `my_job.json` and creates `my_job/.data/`.
  Use single file names for the job and its tasks. The CLI rejects paths in these names
  and stops if a task lacks `sweeps`, `thermalization`, or `binsize` in `params`.
  Check where older runs wrote their output before using `delete` or `plan --restart`.
  Older versions could resolve a nested job relative to the working directory, or use
  `./.data` when a configuration was present. Existing files are not moved.
- `Results::estimates()` and `Results::complex_estimates()` now return references to
  `BTreeMap` instead of `HashMap`. Update explicit types or use `get(name)` and
  `get_complex(name)`. The new `array_estimates()` also returns a `BTreeMap`
  reference and `get_array(name)` looks up one array.
- `Results::to_json()` sorts names within each observable map lexicographically
  (`Energy10` precedes `Energy2`). Read by key, for example
  `data["observables"]["Energy"]["mean"]`. For a table, select columns by a
  list of names in the desired order. Array elements keep their original order.
  Identical bytes require identical metadata, including the timestamp.

## CLI Usage

```bash
# `plan` creates job infrastructure; it does not run sweeps. Application code
# owns the model and its simulation loop.
carlo-rs plan --job-dir my_job/

# Check progress (with sweep rate and elapsed time)
carlo-rs status --job-dir my_job/

# Merge results
carlo-rs merge --job-dir my_job/

# Clean data
carlo-rs delete --job-dir my_job/
```

## Development

```bash
# Quick check (format + lint + test)
just check

# Run tests
just test

# Run MPI tests
just mpi-test

# Generate docs
just doc

# Run benchmarks
just bench
```

## Architecture

- **`MonteCarlo` trait**: Core abstraction - implement `sweep()` for your algorithm
- **`Backend`**: Parallel execution (`RayonBackend` for threads, `MpiBackend` for distributed)
- **`Scheduler`**: Orchestrates thermalization → measurement phases
- **`Context`**: Runtime state (RNG, measurements, lifecycle and distinct sweep/attempt/accepted/event-time clocks)
- **`Merge`**: Rebinning, autocorrelation time estimation, covariance matrices
- **`Evaluator`**: Jackknife resampling for derived observables
- **`MultiplexEvaluator`**: Parallel tempering chain evaluations

## Carlo.jl Parity

| Feature | Carlo.jl | Carlo.rs |
|---------|----------|----------|
| Abstract MC trait | `AbstractMC` | `MonteCarlo` |
| Binning accumulator | `Accumulator` | `Accumulator` |
| Autocorrelation time | ✓ | ✓ |
| Decorrelated mode | ✓ | ✓ |
| Covariance estimation | ✓ | ✓ |
| MPI backend | ✓ | ✓ |
| Parallel tempering | ✓ | ✓ |
| HDF5 checkpoint | ✓ | ✓ |
| Jackknife resampling | ✓ | ✓ |
| ResultTools (dataframe, read-back) | ✓ | ✓ |
| Array observables (element-preserving) | ✓ | ✓ |
| Complex observables | (via ResultTools) | Native support |
| Progress bars | ✗ | ✓ |
| Performance monitoring | ✗ | ✓ |

## Documentation

Generate and view documentation:

```bash
cargo doc --workspace --no-deps --open
```

## License

Apache-2.0