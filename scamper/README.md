# scamper

Scamper is a Rust Monte Carlo simulation stack. This facade crate re-exports
the registry-published parts of the workspace so applications can depend on a
single package while retaining access to each layer.

## Status

`0.1.0-dev10.1` is a prerelease. It has no API or behavioral stability guarantee.

## Install

```bash
cargo add scamper@=0.1.0-dev10.1
```

The facade re-exports these crates:

- `scamper::carlo_rs`: scheduling, deterministic random-number setup,
  measurement, error analysis, checkpointing, Rayon, and MPI backends.
- `scamper::cmc_rs`: classical lattice, particle, generalized-ensemble, worm,
  and dynamics kernels.
- `scamper::qmc_rs`: continuous-time lattice QMC, impurity QMC, and
  variational Monte Carlo kernels.

Each crate can also be added directly when an application needs only one
layer.

## Features

`hdf5` forwards HDF5 support to every re-exported crate. `mpi` similarly
forwards MPI support and requires a usable native MPI installation.

```bash
cargo add scamper@=0.1.0-dev10.1 --features hdf5,mpi
```

`statmc-rs` remains repository-only while it is under development.

## Extending Scamper from Rust

Run these examples from the workspace root. The `sampler` command creates a new directory under an existing parent. Choose a different path for each run.

```bash
cargo run --locked -p scamper --example extensions -- classical
cargo run --locked -p scamper --example extensions -- quantum
cargo run --locked -p scamper --example extensions -- sampler target/two-level
```

- `classical` implements nonuniform bonds, local fields and a domain wall observable. `SpinTrial` evaluates the energy and magnetization changes for the same move. `FixedMagnetization` rejects any change of sector. The example also implements a particle pair potential.
- `quantum` constructs the open three-site XY model and measures the difference between adjacent bond correlations. It samples the full trace over all four sectors. A request for fixed up-spin count fails before sampling.
- `sampler` implements a two-level Metropolis chain with Carlo's `MonteCarlo` and `FromParams`. It writes 4,096 paired occupation and spin measurements to `custom-sampler-raw/` and a block jackknife analysis to `custom-sampler-analysis.json` under the specified directory. The output includes the two paths. This sampler rejects checkpoint requests.

To use the examples in a separate Rust 2021 project, copy `tests/research/extensions.rs` as `src/main.rs` and its six sibling modules named by `mod` into `src/`. Add `scamper` as the only direct dependency. Run `cargo run -- classical`, `cargo run -- quantum` or `cargo run -- sampler two-level` in that project.

## CPU execution in this checkout

`scamper::compute` re-exports `carlo_rs::compute`. The published dev3 release predates this interface. `research devices` lists available backends. Use `research preview INPUT ROOT` or `Job.preview()` to resolve a configuration without creating a run. `Job.devices()` does not require an input file. The following input assigns four independent chains to one two-thread pool with a 256 MiB compute workspace budget:

```json
{"model":"cmc","task_id":1,"seed":122901,"thermalization":2048,"target":16384,"interval":1024,"chains":4,"compute":{"device":"cpu","threads":2,"memory_limit_bytes":268435456}}
```

Each chain has its own stream and checkpoint directory. `target` counts production sweeps per chain. The chain's sweeps stay sequential. `run` requires fresh directories; multi-chain `resume` skips finished chains, verifies and continues partial ones, and starts missing ones. `status` reports each chain; `results` orders archives by chain and then generation. Preserve chain identities when analyzing the data. `--pause-after-commit` is single-chain only.

Alternatively, omit `compute` in the file and pass the object once as `--compute JSON` or `Job(binary, input_file, root, compute={"device":"auto", "threads":2})`. The current backend resolves `auto` to CPU and rejects `gpu`. The default is one thread. The memory budget covers Carlo-managed workspace, not total process memory.

## Double-precision matrix multiplication in this checkout

`research dense INPUT` or `research dense -` accepts flat row-major arrays:

```json
{"backend":"cpu","rows":2,"inner":3,"cols":1,"left":[1,2,3,4,5,6],"right":[1,0,-1]}
```

`job.dense([1,2,3,4,5,6], [1,0,-1], rows=2, inner=3, cols=1, backend="cpu")` returns the same `values` (`[-2,-2]`), `device`, `plan`, `prepare_ns` and `elapsed_ns`. The optional `compute` object controls the host pool and managed workspace. The backend selects the operator independently of model execution. With `gpu-wgpu`, `vulkan_software` and `vulkan_gpu` require a matching adapter with double precision. With `cuda`, `cuda_cupy` starts a separate `python3 -I` process with NumPy and CUDA CuPy; restrict visibility to one allocated GPU before invoking it. Rust callers can reuse a prepared left operand via `scamper::compute::ComputeContext::prepare_dense`. Each CLI invocation prepares a new matrix.

`cuda_native` uses the native worker built as described in the Carlo README. Enable `cuda`, set `CARLO_CUDA_WORKER` to the trusted absolute executable path, and expose one allocated GPU. Neither Python nor CuPy is required by the native Rust or CLI path.

`research factor -` accepts square real matrices of a common order and a fixed number of right-hand sides. Use flat row-major arrays throughout. For native CUDA, build the worker with `CARLO_SOLVER` and link cuSOLVER as in the Carlo README.

```json
{"backend":"cpu","order":2,"rhs_cols":1,"items":[{"op":"solve","matrix":[0,2,1,3],"rhs":[4,7]},{"op":"cholesky","matrix":[4,2,2,5]}]}
```

`job.factor(items, order=2, rhs_cols=1, backend="cpu")` uses the same plan for all items. The example returns `solution` `[1,2]` with `relative_residual` and the Cholesky factor `l` `[2,0,1,2]`. `lu` returns `l`, `u`, and a zero-based row `permutation`; `qr` returns `q` and `r`. Inspect each entry in `results` for `error` before consuming it. The response also includes `workspace_bytes` and `device`.

`research complex-factor -` and `job.complex_factor(items, order=2)` take the same fields, encoding each matrix entry as `[real, imaginary]`. Permutations remain integer arrays; residuals are real. Native complex factorization and rectangular QR require a worker rebuilt with CS02 support.

`research qr -` or `job.qr(matrices, rows=3, cols=2, complex_values=False, backend="cpu")` computes reduced QR for a batch of tall or wide matrices. For example:

```json
{"backend":"cpu","rows":3,"cols":2,"complex_values":false,"matrices":[[1,0,0,1,1,1]]}
```

Each result contains flat row-major `q` and `r` arrays (here 3 × 2 and 2 × 2) or an `error`. With `complex_values` enabled, encode each entry as a real/imaginary pair.

`research resident -` sends an entire sequence to one CPU or native CUDA session. For CUDA, build the worker with `CARLO_RESIDENT`. For example, compute `y = 2a + b` and return only `yᵀy`:

```json
{"backend":"cpu","buffers":[{"len":2,"values":[1,2]},{"len":2,"values":[3,-1]},{"len":2},{"len":1}],"ops":[{"op":"axpy","dst":2,"a":0,"b":1,"alpha":2},{"op":"dot","dst":3,"a":2,"b":2}],"outputs":[3]}
```

`job.resident(buffers, ops, outputs, backend="cpu")` returns the same `values` (`[[34.0]]`), `device` and `stats`. Indices start at zero. This example uploads 32 bytes and reads 8 bytes of logical data. Each destination must be distinct from its inputs. `multiply` is elementwise; `gemm` adds `rows`, `inner`, `cols` and optional `transpose_a`, `transpose_b` for row-major inputs. `uniform` takes `dst`, `seed`, `step`, `sample`, `purpose`, `draw` and advances the sample ID by one per element. Only the buffers listed in `outputs` are read back, in that order.

`research complex-dense -` accepts the same matrix fields as `dense`, using `[real, imaginary]` for each value. `research fft -` accepts one to three dimensions and independent contiguous batches. Both support `cpu` and `cuda_native`. The following input transforms two length-three signals:

```json
{"backend":"cpu","shape":[3],"batch":2,"direction":"forward","normalization":"inverse","values":[[1,0],[0,0],[0,0],[1,0],[1,0],[1,0]]}
```

Use `forward` or `inverse` for direction and `none`, `forward`, `inverse` or `ortho` for normalization. `research calibrate-dense -` takes the real `dense` fields plus `pairs` (12–128), with `backend` naming the physical candidate. It returns the selected product, plan and `calibration` report. Python exposes `job.complex_dense`, `job.fft` and `job.calibrate_dense` with the same field names. Selection applies only to the calibrated executor; CLI invocations do not share device state.

## Ordered batch products

`research batch-dense -` reads pairs of flat row-major matrices. For example, the following CPU-only request computes two dot products and returns `values: [[17.0],[53.0]]` in input order:

```json
{"rows":1,"inner":2,"cols":1,"left":[[1,2],[3,4]],"right":[[5,6],[7,8]],"devices":[{"backend":"cpu","capacity":2,"memory_limit_bytes":1048576}],"policy":"fail_fast"}
```

For two visible native GPUs, set `compute.threads` to at least two and pass two devices with `backend: "cuda_native"`, distinct `ordinal` values, `capacity` and `memory_limit_bytes`. A CPU entry can share the batch. The equivalent Python call is `job.batch_dense(left, right, rows=m, inner=k, cols=n, devices=devices, policy='fail_fast')`. Set `policy` to `reassign` to retry execution failures on surviving devices. Each active lane retains a resident arena sized for its maximum shard, capped by the input count. `report.slots` and `peak_reserved_bytes` follow device order. This command runs independent matrix products, not model trajectories.

## Native device selection

Run `research compute-devices` or `job.compute_devices()` to list the CPU and visible native CUDA devices. Native discovery needs the `cuda` feature and an updated `CARLO_CUDA_WORKER`. Check the worker's `resident` and `solver` flags before using the corresponding operations. Ordinals are relative to CUDA visibility in this process.

For `dense`, `complex-dense`, `calibrate-dense`, `factor`, `complex-factor`, `qr`, `fft` and `resident`, add `"backend":"cuda_native", "cuda":{"ordinal":0,"memory_limit_bytes":268435456}` to the request to bind the native operator to visible device 0. The positive limit caps explicitly tracked allocations within the existing compute budget. Other backends reject this binding. Python accepts the same `cuda` object, for example:

```python
binding = {"ordinal": 0, "memory_limit_bytes": 2**28}
result = job.dense([1, 2], [3, 4], rows=1, inner=2, cols=1,
                   backend="cuda_native", cuda=binding)
```

This selection applies to the numerical request only. Model execution and `research devices` keep their original semantics.

## Word operations in this checkout

`research devices` lists model execution devices. `research word-devices` separately identifies adapters for the integer kernels in `scamper::compute::words`. The default build provides `cpu`. Add `--features gpu-wgpu` when building `scamper` to enable `vulkan_software` and `vulkan_gpu` on compatible systems. An unavailable backend fails explicitly. Vulkan word support does not move a sampling job or its double-precision operators onto a GPU.

`research words INPUT` reads a JSON file; `research words -` reads the same JSON from standard input. Example:

```json
{"backend":"cpu","compute":{"threads":2,"memory_limit_bytes":1048576},"left":[0,7,4294967295],"right":[1,4,0],"ops":["hamming_distance"]}
```

The output contains `values` (`[1,2,32]` here), the selected `device`, the chunk `plan` and `elapsed_ns` from planning through readback. `compute` is optional and sets the host budget. Each instruction combines the current value with the original right operand. Use 1–64 of `and`, `or`, `xor`, `wrapping_add`, `wrapping_sub`, `hamming_distance` on equal-length u32 arrays.

Python exposes `job.word_devices()` and `job.words(left, right, ops, backend="cpu")`. These calls do not open a chain or modify its checkpoint. `Job(..., compute=...)` supplies the optional host budget for word operations; the model input file is not read.

## Research workflow in this checkout

Run the following commands from the workspace root. The integration test creates an independent project with `scamper` as its only direct dependency. It needs the locked dependencies in the Cargo cache.

```bash
cargo test --locked -p scamper --test research_e2e -- --nocapture
cargo test --locked --release -p scamper --test research_e2e -- --ignored --nocapture
cargo build --locked -p scamper --bin research
```

For a persistent single-chain run, save this JSON as `ring.json`. Use a new output directory for each independent task. The reference system is a periodic four-site Ising ring with J = 1, beta = 0.5 and zero field. Both `cmc` and `sse` report total energy.

```json
{"model":"cmc","task_id":1,"seed":122901,"thermalization":2048,"target":16384,"interval":1024}
```

```bash
target/debug/research validate ring.json target/ring
target/debug/research run ring.json target/ring
target/debug/research status ring.json target/ring
target/debug/research results ring.json target/ring
```

`interval` counts production sweeps between commits. If interrupted after a commit, replace `run` with `resume` and use the original input, binary and directory. Recovery replays the committed prefix, verifies the RNG and measurements, then advances the chain. `run` requires a fresh directory. `resume` starts missing chains and skips completed chains at the same target. Use `preview --strict` and `resume --strict` with the flags after the input and output paths to require existing checkpoints. Increase `target` on completed chains to extend them. To add independent chains, increase `chains` and pass `--append-from 0` to use chain 0 as the parent. Preserve the original directory on validation failure.

From the checkout, install `./python` for the standard-library reader and process wrapper. The `hdf5`, `array`, `table` and `xarray` extras are optional. After the run above, the following reads the committed segments in order.

```python
from scamper_io import read_archive
from scamper_io.jobs import Job

job = Job('target/debug/research', 'ring.json', 'target/ring')
segments = [segment for path in job.results() for segment in read_archive(path)]
assert sum(len(s['samples']['Energy']) for s in segments) == 16384
```

## License

Apache-2.0
