# QMC.rs

## Research analysis in this checkout

`analysis::weights` retains the raw complex sums, reports denominator strength and distinguishes walkers from independent ancestors. Check the normalization status before reading an estimate. `analysis::extrapolation` provides a covariance-aware imaginary-time fit and residuals, SSE order reweighting with an overlap threshold, and a separate finite-slice extrapolation. Use the latter only for a discretized imaginary-time calculation.

```bash
cargo test --locked -p qmc-rs --test upgrade_f03
```

QMC.rs is the physics layer of the Scamper Monte Carlo workspace. Carlo.rs
provides scheduling, deterministic RNG setup, thermalization/measurement
phases, accumulation, parallel backends, and result analysis. QMC.rs provides
representations, model catalogs, update kernels, invariants, and estimators.

The module boundary and extension rules are documented in the workspace
`AGENTS.md`.

## CPU and multi-GPU batches

Use [Carlo's device pool](../Carlo.rs/README.md#adaptive-cpu-and-multi-gpu-batches) for `fermion::stabilized_configuration_batch_with_pool(pool, policy, model, configurations)` or `AfqmcSampler::sweep_with_pool(pool, policy, rng)`. DQMC partitions whole configurations and preserves per-configuration errors in input order. AFQMC distributes walker proposals within a sweep, with fields drawn from a private RNG snapshot and population control performed once on the host. The sampler and RNG advance together only after successful evaluation. Supply an RNG whose clone has independent state. Both paths return an `AdaptiveReport` with per-device statistics. Use the single-device numerical tolerances when comparing trajectories across backends.

## Explicit CPU and single-GPU execution

Use `carlo_rs::compute::resident::ResidentBackend::{Cpu, CudaNative}` with a `ComputeContext`. For CUDA enable `qmc-rs/cuda`, expose one GPU and rebuild the [native Carlo worker](../Carlo.rs/README.md) with resident and solver support. Real batch products use `DGMB`; scaling complex amplitudes by a real diagonal uses `ZSCM`. Existing serial and CPU-context entry points keep their original behavior.

- `lattice::matsubara_z_with_backend(&ctx, backend, &model, &configurations, &modes)` accepts signed bosonic mode indices and equally weighted configurations at one β. For `a_i(n) = ∫ Sz_i(τ) exp(−2πinτ/β) dτ / β`, the flat output contains `β mean(conj(a_i) a_j)` in `[mode][i][j]` order. The host integrates the continuous worldlines at their event times. The backend forms one complex Gram matrix per mode. The zero mode uses the original site time averages; summing that matrix and dividing by the number of sites gives the batch mean raw uniform susceptibility. No disconnected contribution is subtracted.
- `lattice::SseTfimSampler::spin_observables_with_backend(&ctx, backend)` weights repeated spin states by their slice counts. `lattice::SseHeisenbergSampler` exposes `z_correlations_with_backend(&ctx, backend, &pairs)` in request order and `static_structure_factor_z_with_backend(&ctx, backend, wave_vector)` for a single wave vector. Both samplers keep operator updates on the host.
- For complex momentum amplitudes, call `kernel.prepare_resident_forward(&ctx, backend, batch, workspace_limit_bytes)` on a `fermion::FourierKernel`, then `kernel.forward_batch_resident(&mut plan, spin, &slices, &mut amplitudes)`. Each slice index specifies one propagation, with no terminal marker. The layout is `[batch][momentum]`, axis 0 fastest, on a one- to three-dimensional grid. The plan reads amplitudes back once at the end of the sequence. This path propagates complex amplitudes, not the modulus used in sampling.
- `fermion::AfqmcSampler::sweep_with_backend(&ctx, backend, &mut rng)` handles real paths including free projection, constrained and released complex phases, and complex norm guidance. Absorbing real paths use thin QR with a nonnegative diagonal in R. Complex propagation combines both spins in two batched products; the host handles norm QR, phase and weight corrections, and ordered population control. The separate real paired norm guide is unsupported here. Use an RNG whose clone is an independent state snapshot so a failed device operation leaves the original stream untouched.
- `CthybSampler::green_function_grid_batch_with_backend(&ctx, backend, &samplers, &taus)` groups the connected estimator by expansion order, sharing a solver per order. Orders below three use only the host insertion estimator. `MatrixCthyb::measure_batch_with_backend(&ctx, backend, &samplers)` recomputes nonempty bath determinant signs by LU, combines them with the local trace and time-ordering sign, and rejects a mismatch with the sampled sign. Both return one result per sampler, in input order. Local traces, insertion terms and binning remain on the host.
- `fermion::stabilized_configuration_batch_with_backend(&ctx, backend, &model, &configurations)` reuses one session and one solver plan across configurations. Each product batches the two spins. The host stabilizes blocks of up to four time slices in logarithmic scale and computes determinant signs and log magnitudes. The backend solves the scaled systems for the equal-time Green matrices. Inspect each result in input order; a malformed field length affects only its own item. Local field flips remain on the existing sampler path.
- `variational::optimizer::matrix_free::MatrixFreeSr::solve_resident((&ctx, backend), convention, rate, lambda, tolerance, max_iterations)` returns `(SrStep, ResidentStats)`. Ordinary conjugate-gradient iterations read back only curvature and squared residual. Each convergence check downloads the candidate step for a CPU residual check. A restart uploads the corrected residual. For a nonzero right-hand side with `M` samples, `P` parameters and `K` iterations without restarts, logical transfers are `8(MP + 2P)` bytes up and `8(2K + P)` bytes down.

## Continuous-time lattice QMC

`qmc_rs::lattice` is a general continuous-time interaction-expansion
directed-loop engine for sign-problem-free quantum spin models on arbitrary
CSR adjacency graphs with arbitrary quantum spin `S`.

### Architecture

```text
CsrGraph (shared CSR adjacency-list topology)
  → LocalHilbertSpace → PositiveOperatorModel (sparse K=C-H catalog)
  → LatticeConfiguration + WorldlineIndex
  → diagonal add/remove + low-bounce directed loops
  → LatticeObservablePlan (selectable built-ins + custom observables)
  → LatticeQmc<M = SpinLatticeModel> (Carlo.rs adapter)
```

`CsrGraph` is the shared topology type across the lattice and fermionic
solvers (SSE, lattice bosons, Hubbard DQMC). `LatticeQmc<M>` is generic over
`PositiveOperatorModel`: the built-in `SpinLatticeModel` is the default, and
external models plug in through the same engine and observable plan.

### Implemented models

Set parameter `model` to:

- `heisenberg` — isotropic XXZ with `J`
- `xy` — `J_xy` only
- `xxz` — `J_xy` + `J_z`
- `xyz` — `J_x` + `J_y` + `J_z`
- `tfim` — transverse-field Ising (`J_z` + `h_x`)

### Topologies

Set parameter `topology` to: `chain`, `square`, `hypercubic`, `edges` (edge list), `adjacency`.

### Carlo.rs usage

```rust
use carlo_rs::RayonBackend;
use qmc_rs::prelude::*;

let mut params = Params::new();
params.set("beta", 8.0);
params.set("model", "heisenberg");
params.set("topology", "square");
params.set("Lx", 4);
params.set("Ly", 4);
params.set("spin", 0.5);
params.set("J", 1.0);
params.set("observables", "energy,m2z,chi_z_raw"); // optional subset

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .run_one::<LatticeQmc>(&params);
```

A complete runnable example is in
[`examples/lattice_continuous.rs`](examples/lattice_continuous.rs).

### Observable selection

`observables` is optional:

```text
observables=default|all       historical 22-column output (default)
observables=none              run updates without measuring
observables=Energy,M2Z        emit only the requested columns, in order
```

Built-in names (the default order):

```text
MagnetizationZ, AbsMagnetizationZ, M2Z, M4Z, StaggeredMagnetizationZ,
StaggeredM2Z, ChiZRaw, StaggeredChiZRaw, Energy, EnergyPerSite,
ExpansionOrder, DiagonalOrder, OffDiagonalOrder, VertexDensity,
NearestNeighborSzCorrelation, EdgeVertexFraction, AverageSign,
DiagonalAcceptance, MeanLoopSteps, BounceFraction, SpatialExitFraction,
AbortedLoops
```

Custom observables implement `LatticeObservable<M>` and are appended with
`LatticeObservablePlan::with_custom`; they are available through the builder
path, not through `FromParams` (a string map cannot name a Rust type).

### Custom Hamiltonians

Implement `PositiveOperatorModel` (graph, local space, sparse operator
catalog, diagonal magnetization) and run the generic adapter:

```rust
use carlo_rs::{Context, Run, RunConfig, RunId, TaskId};
use qmc_rs::lattice::{LatticeQmc, LatticeObservablePlan, PositiveOperatorModel};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

impl PositiveOperatorModel for MyModel { /* ... */ }

let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
let simulation = LatticeQmc::new(my_model, beta, schedule, &mut rng)?;
let plan = LatticeObservablePlan::from_names(&["Energy", "MagnetizationZ"])?;
let config = RunConfig {
    thermalization_sweeps: 100,
    measurement_sweeps: 1_000,
    binsize: 10,
    ..Default::default()
};
let mut run = Run::from_parts(
    Context::new_with_binsize(rng, 100, 10),
    simulation.with_observables(plan),
    TaskId::new(0),
    RunId::new(0),
    config,
);
run.run(1_100);
let results = run.finalize(seed);
```

A lower-friction path is `CustomSpinModel::builder(graph, space).terms(...)`,
which compiles public `OperatorTerm` values without a hand-written trait
implementation.

A complete external-style example is the `lattice_custom_model` test in
[`tests/lattice/custom_model.rs`](tests/lattice/custom_model.rs).

### Common parameters

```text
beta                    required inverse temperature
model                   heisenberg | xy | xxz | xyz | tfim
topology                chain | square | hypercubic | edges | adjacency
spin / two_s            quantum spin magnitude
J / J_xy / J_z / J_x…   exchange couplings
h_x / h_z               transverse/longitudinal fields
D                       single-ion anisotropy
gauge                   auto (Marshall Z2) | identity
scattering              low_bounce | metropolis
observables             default | all | none | comma-separated names
adaptive_schedule       warmup-only work adaptation
diagonal_proposals      per measured sweep
directed_loops          per measured sweep
```

### Validated domain and known limitations

The lattice solver has been validated against exact diagonalization and
analytic limits for **S = 1/2** sign-problem-free models on bipartite
graphs (Heisenberg, XXZ, XYZ, TFIM).

**Spin-S > 1/2 caveat:** the directed-loop bounce fallback (used when
the scattering table has no residual flow for a given entrance channel)
preserves the worm charge by reflecting it. For S = 1/2 this is always
a legal spin-flip, but for S > 1/2 it can create an illegal
raising/lowering operation at the linked leg. Until per-level scattering
tables replace the bounce fallback, **S > 1/2 results should not be
trusted** without independent verification.

**Sign-problem-free requirement:** the solver auto-detects and rejects
frustrated (non-stoquastic) models via the Marshall Z2 gauge solver.
Fermionic statistics are reserved but not implemented *in this directed-loop
engine*; the fermionic solvers live in their own modules below.

## Path-integral TFIM (PIMC)

`qmc_rs::lattice::pimc` provides a Trotterized transverse-field Ising solver:

```text
H = -J sum_<ij> sz_i sz_j - h sum_i sx_i
```

The symmetric decomposition maps it onto a ferromagnetic Ising model on the
`slices x sites` space-time lattice; `PimcTfim` samples it with Wolff cluster
updates. It shares `CsrGraph` with the directed-loop solver but keeps its own
state representation and estimators.

```rust
use carlo_rs::RayonBackend;
use qmc_rs::prelude::*;

let mut params = Params::new();
params.set("beta", 2.0);
params.set("J", 1.0);
params.set("h", 1.0);
params.set("slices", 64);
params.set("topology", "chain");
params.set("L", 8);
params.set("pbc", true);
params.set("clusters_per_sweep", 2);

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .run_one::<PimcTfim>(&params);
```

Parameters: `beta` (required), `J`, `h`, `slices` (at least 2),
`clusters_per_sweep`, plus the shared topology keys (`topology`,
`L`/`Lx`/`Ly`, `pbc`, `edges`, `adjacency`).

Observables: `PimcMagnetizationZ`, `PimcAbsMagnetizationZ`, `PimcM2Z`,
`PimcNearestNeighborZ`, `PimcExchangeEnergy`, `PimcClusterFraction`,
`PimcSlices`, `PimcDeltaTau`.

### Per-bond couplings (Phase H)

The model is `H = -sum_b J_b sz_i sz_j - h sum_i sx_i` with one `J_b` per bond.
`CsrGraph`'s `weight` is the multiplicative coupling scale used everywhere else
in the crate, so `PimcTfimModel::new(graph, J, h, beta, slices)` now takes
`J_b = J * w_b`, which is bit-identical on unit-weight graphs, and
`PimcTfimModel::with_couplings(graph, couplings, h, beta, slices)` accepts an
explicit table the way `WormHeisenberg::with_couplings` already did. The Wolff
probability is per bond, `p_b = 1 - exp(-2 K_s,b)` with `K_s,b = Delta_tau J_b`;
the worm's spatial-bond activation is `tanh(K_s,b)`; and the energy estimator is
`-(1/(M N)) sum_s sum_b J_b sigma sigma`. A non-finite or negative `J_b` is
rejected with the bond index in the message rather than taken in absolute
value, and `coupling()` / `space_coupling()` return `NaN` on a non-uniform table
so a caller cannot silently average the bonds away.

Measured on the geometry that exposed the old behaviour (three-site chain,
weights `1, 1, 2^-3.5`, `beta = 4`, `h = 1`, `M = 32`): the worm returned
`G(0,1) = 0.700062`, bit-identical to the unit-weight graph, against the
weighted ED value `0.516036`; it now returns `0.519553`, and `G(0,2)` moves from
`0.701450` to `0.360281` against ED `0.359329`. A two-site bond of weight `0.3`
(`J_b = 0.3`, `beta = 2`, `M = 2`) gives `m^2 0.4404`, `nn 0.3132` and exchange
energy `-0.0470` against ED `0.4377 / 0.3100 / -0.0465`, where the old code
produced `0.6439 / 0.7833 / -0.3917` by sampling `J_b = 1`. On `K_{3,3}` with
`J_ij = |i-j|^-alpha` the worst correlation deviation is `0.0107` (`alpha = 1`)
and `0.0063` (`alpha = 2`); before the fix `alpha = 1` and `alpha = 2` gave the
same result because both were sampled at unit weight.

Validated against exact Boltzmann enumeration of the `2 x 2` space-time model
and exact diagonalization of the two-site TFIM at fine Trotter step, plus the
weighted-ED anchors above.
Limitations: ferromagnetic `J_b >= 0`, `h >= 0` (an antiferromagnetic bond
changes the sign of the bond-expansion weight and is rejected with an
`#[ignore]` reproducer recording the ferromagnetic reference values);
Trotter error is controlled by `slices`; there is no transverse-energy estimator
yet.

## TFIM worm (bond-expansion worldline)

`qmc_rs::lattice::worm` implements the worm algorithm in the high-temperature
bond expansion of the same `slices x sites` Ising model. Each bond carries
`v = tanh K`; the worm holds two odd vertices (a fixed tail and a moving
head) and toggles incident bonds at the head. The closed sector is the
`G = 1` reference, so `G(tail, head) = <sigma_tail sigma_head>` is exactly the
ratio of open to closed visits — no external normalization is needed.

```rust
use qmc_rs::prelude::*;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

let graph = CsrGraph::chain(2, false)?;
let model = PimcTfimModel::new(graph, 1.0, 1.0, 2.0, 8)?;
let mut rng = Xoshiro256PlusPlus::seed_from_u64(19);
let mut worm = WormTfimSampler::new(model, 0, 0)?;
for _ in 0..200 {
    worm.sweep(&mut rng);
}
worm.reset_measurements();
for _ in 0..5_000 {
    worm.sweep(&mut rng);
}
let g = worm.green(0, 1);
```

Validated against exhaustive enumeration of the `8 x 2` and `4 x 4`
space-time Ising models at every lattice separation, including the
degree-ratio acceptance on an open chain. The `WormTfim` adapter reports
`WormTfimAverageGreen`, `WormTfimClosedFraction`, `WormTfimBondDensity`, and
`WormTfimAcceptance`.

### Blote & Deng (2002) conformance (Phase H)

The corpus papers for this package are Blote & Deng (PRE **66**, 066110), the
cluster algorithm for the transverse Ising model, Koziol et al. (PRB **103**,
245135), the long-range TFIM, and De Oliveira & Chiappin (1997), the
zero-temperature transfer-matrix Metropolis. Clause by clause:

| Paper clause | Implementation | Verdict |
| --- | --- | --- |
| Blote-Deng Eqs. (1)/(7): TIM maps to a `(d+1)`-dimensional anisotropic Ising model | `pimc/model.rs`: `K_s = Delta tau J`, `K_t = -ln tanh(Delta tau h)/2` | consistent |
| Blote-Deng Eq. (3) Hamiltonian limit `exp(-2 K_y) = eps` | same two lines | consistent; a new test pins `exp(-2K_t) = tanh(Delta tau h)` to `1e-13` |
| Blote-Deng Eq. (2): self-dual line `sinh 2K_x sinh 2K_y = 1` at `h = J` | follows from the same split for any `Delta tau` | consistent to `< 1e-12` on `slices = 2/4/8/16/64`; `h = 0.5` deviates by `> 0.1`, so the check is not vacuous |
| Blote-Deng Eq. (6): transfer matrix `W^{1/2} B W^{1/2}` | `tests/lattice/worm.rs` `TransferMatrix` | elementwise `< 1e-9` against brute-force `2^V` enumeration |
| Blote-Deng Eq. (9): `M = beta t / eps` | `slices = beta / Delta tau` | consistent |
| Blote-Deng Eq. (12): `K^(n) = K/n`, `tanh K_z^(n) = [tanh K_z]^{1/n}` | the same `Delta tau = beta/n` split | consistent |
| Blote-Deng Sec. III: bond probability `p = 1 - exp(-2K)` (FK/Wolff) | `pimc/model.rs` `space_probability`/`time_probability` + `WolffUpdater` | consistent, but that is a different updater from the worm |
| Koziol Eq. (1): long-range `J/|i-j|^{d+sigma}` couplings | only nearest-neighbour with a single scalar `J`; `Edge::weight` is ignored | **not implemented**; `#[ignore]` reproducer |
| Koziol Eq. (1): the sign of `J` (ferro/antiferro) | `pimc/model.rs` rejects `J < 0` | **deviation**: the antiferromagnetic branch is unreachable; `#[ignore]` reproducer |
| Koziol Eq. (17): multi-bond quantum cluster update | the worm here is a single-bond directed move | deviation (different algorithm family) |
| Koziol Eqs. (18)/(20) Ewald sums, Eq. (21) structure factor, Eq. (22) Binder cumulant, Eqs. (4)/(5) exponents | -- | not implemented |
| De Oliveira & Chiappin Eqs. (2)-(17): zero-temperature transfer-matrix product with Metropolis | -- | not implemented (algorithm family) |

The corrected module docs now say the split is the Blote-Deng Hamiltonian-limit
one (`exp(-2K_t) = tanh(Delta tau h)`), not a symmetric Trotter form; the
resulting `O(Delta tau^2)` bias is measured, not assumed: `8.383e-2 / 2.415e-2 /
6.283e-3 / 1.590e-3` at `Delta tau = 0.5 / 0.25 / 0.125 / 0.0625` (ratios
`3.47 / 3.85 / 3.95`).

Anchors: equal-time worm correlations `[1, 0.716513, 0.673542, 0.713380]`
against ED `[1, 0.713190, 0.677423, 0.713190]` (max deviation `3.9e-3`), with
the old `0.06` tolerance now tightened to `0.015` rather than left loose; the
ring energy matches the Jordan-Wigner free-fermion solution at all nine
`N in {4,6,8} x h in {0.5,1,2}` points to `12` digits (`< 1e-9`, and
`E0(8, h=J)/N = -1.281457724` against `-4/pi = -1.273239545`, a 0.64 % finite-size
correction in the right direction); the correlation length falls
monotonically through the critical field (`389.5 / 28.73 / 2.716` at
`h = 0.5 / 1 / 2` on the six-ring at `beta = 4`). The two `#[ignore]`
reproducers record real gaps rather than tolerance problems: with one long-range
edge of weight `0.0884` the worm returns `G(0,1) = 0.7001`, bit-identical to the
all-unit-weight graph and against the weighted ED value `0.5160`, i.e. the edge
weight is silently dropped; and `J = -1` is rejected with
`invalid parameter J: must be finite and non-negative, got -1`.

Scope note: the `yes` on this row covers the nearest-neighbour ferromagnetic
TFIM bond-expansion worm. Long-range couplings live in the Heisenberg worm of
F1-W6, which does carry a per-edge `J_b`; the antiferromagnetic TFIM would need
a gauge transform, not a sign flip in `v = tanh(Delta tau J)`.

## Continuous-time TFIM worldline QMC

`qmc_rs::lattice::tfim_ct` is the continuous-time sibling of the PIMC and
SSE TFIM solvers. The transverse field is expanded at continuous flip times:

```text
H = -J sum_b sigma_z sigma_z - h sum_i sigma_x,
W = h^n exp(J integral sum_b s_i(tau) s_j(tau) dtau).
```

A configuration is the initial spin plus an even set of field flips per
site; updates are pair insertion/removal/move of flips and single-site
initial-spin flips (the even count preserves the trace). There is **no
Trotter discretization**.

```rust
use qmc_rs::prelude::*;

let mut params = Params::new();
params.set("beta", 2.0);
params.set("J", 1.0);
params.set("h", 0.5);
params.set("topology", "chain");
params.set("L", 4);
params.set("pbc", false);

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .run_one::<CtTfim>(&params);
```

Observables: `CtTfimEnergy`, `CtTfimNearestNeighborZ`, `CtTfimOrder`,
`CtTfimAcceptance`, `CtTfimAbsMagnetizationZ`. Validated against exact
diagonalization for two- and four-site chains; same-seed runs are bitwise
reproducible.

#### Per-bond couplings (Phase H)

The sampler used to take a single scalar `J`, and it read `edge.weight` and
then threw it away, so a graph with non-unit weights produced exactly the
uniform result.  Every existing test used `CsrGraph::chain`, whose edges have
weight 1, and the in-repo exact references were built from the same scalar, so
sampler and reference shared the same wrong Hamiltonian and nothing failed.

`new(graph, J, h, beta)` keeps its signature and now means `J_b = J * w_b`;
`CtTfim::with_couplings(graph, couplings, h, beta)` takes an explicit table with
one entry per edge (periodic images already folded, as Koziol et al. (2021)
Eqs. (18)-(20) prescribe), `coupling()` returns `NaN` when the table is not
uniform, and `coupling_for(bond)` / `couplings()` / `total_coupling()` expose
the table.  Negative or non-finite couplings are rejected by name instead of
being folded to `|J|`, because the estimator reports signed correlations in the
ferromagnetic convention.  `nearest_neighbor_z` now normalises by `sum_b J_b`
instead of `J * bonds`, which is identical on a uniform table and wrong before.

| case | quantity | sampler | weighted ED | old code |
| --- | --- | --- | --- | --- |
| two sites, `J_b = 2.5, h = 0.5, beta = 2` | `E` | `-2.61402 +- 0.00391` | `-2.614449` (`0.11 sigma`) | `-1.269144` (`344 sigma`) |
| chain 4, `J_b = [1, 0.25, 2], h = 0.8, beta = 2` | `E` | `-4.21636 +- 0.00627` | `-4.220881` (`0.72 sigma`) | `-3.956146` (`41.5 sigma`) |
| same | `C(1,2)` | `0.281376 +- 0.007691` | `0.281581` (`0.03 sigma`) | `0.710538` (`55.8 sigma`) |
| same table, `beta = 4` | `E` | `-4.40835 +- 0.01249` | `-4.403862` (`0.36 sigma`) | `-4.076805` (`26 sigma`) |
| `J_b = [1, 0, 2], beta = 2` | `C(1,2)` | `0.012342 +- 0.014268` | decoupled | `0.710538` |

A zero coupling is legal and means "delete the bond without changing the
topology", which is how a long-range study truncates a tail.  The uniform case
is still bit-identical to the pre-change trajectory (recorded before the fix
and reproduced after), so the existing fingerprints did not have to move.

## SSE for the transverse-field Ising model

`qmc_rs::lattice::sse` implements a finite-`M` stochastic-series-expansion
solver. The operator string is sampled by a diagonal update
(`H_0 = h`, `H_1 = J(sigma_z sigma_z + 1)`) and a space-time cluster update:
clusters form through null time links and `H_1` bonds, terminate on site
operators, are flipped with probability 1/2, and toggle the site operators
(`H_0`/`H_-1`) on the boundary. The positive-weight basis is the rotated
ferromagnetic TFIM; the physical energy is

```text
E_F = -<n> / beta + (J N_b + h N),
```

and the on-site correlations are the negative of the antiferromagnetic
correlations.

```rust
use qmc_rs::prelude::*;

let mut params = Params::new();
params.set("beta", 2.0);
params.set("J", 1.0);
params.set("h", 0.5);
params.set("slices", 64);
params.set("topology", "chain");
params.set("L", 4);
params.set("pbc", false);

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .run_one::<SseTfim>(&params);
```

Observables: `SseEnergy`, `SseOrder`, `SseAcceptance`,
`SseClusterAcceptance`, `SseNearestNeighborZ`, `SseAbsMagnetizationZ`.
Validated against exact diagonalization for two- and four-site chains
(energy and rotated correlation); the cluster flips are always valid and
same-seed runs are bitwise reproducible. Limitations: loop-improved
estimators are not implemented yet.

## SSE for the antiferromagnetic Heisenberg model

`qmc_rs::lattice::sse_heisenberg` adds the deterministic-loop SSE solver for
`H = J sum_b S_i . S_j`. The operator string mixes the diagonal
`J(1/4 - S_i^z S_j^z)` and exchange `-(J/2)(S_i^+ S_j^- + S_i^- S_j^+)` bond
operators; in the sublattice-rotated basis both have the positive matrix
element `J/2`. A diagonal update samples the operator positions, then every
deterministic loop is flipped with probability 1/2 and each crossed operator
toggles between the two types. The physical energy is

```text
E = -<n> / beta + J N_b / 4.
```

Only bipartite graphs are accepted, because the rotation that makes the
exchange weight positive needs a bipartition.

```rust
let mut params = Params::new();
params.set("beta", 3.0);
params.set("J", 1.0);
params.set("slices", 128);
params.set("topology", "chain");
params.set("L", 4);
params.set("pbc", false);

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .run_one::<SseHeisenberg>(&params);
```

Observables: `SseHeisenbergEnergy`, `SseHeisenbergOrder`,
`SseHeisenbergOrderSquared`, `SseHeisenbergAcceptance`,
`SseHeisenbergLoopAcceptance`, `SseHeisenbergNearestNeighborZ`,
`SseHeisenbergAbsMagnetizationZ`, `SseHeisenbergSusceptibilityZ`,
`SseHeisenbergStructureFactorZ`. The specific heat follows from the order
fluctuations, `C_v = (<n^2> - <n>^2 - <n>) / N`; the uniform
susceptibility is `beta <M_z^2> / N`. The wave vector of the static
structure factor `S(q) = (1/N) <|sum_j e^{iqj} S_j^z|^2>` is set by the
optional `structure_factor_q` parameter (default `pi`); `z_correlation(a, b)`
returns the equal-time `S_a^z S_b^z`; `magnetization_squared_z()` returns
`<M_z^2>`. The deterministic-loop connectivity also gives
the loop-improved estimator `loop_off_diagonal_average`, the slice-averaged
transverse bond correlation `(1/2) P(i, j same loop)` in the rotated basis;
a nearest-neighbor bipartite bond carries an extra minus sign. Validated
against exact diagonalization for the two-site dimer and the four-site chain
(energy, `S_i^z S_j^z`, the structure factor at `pi` and `pi/2`, the specific
heat, the uniform susceptibility, and the loop off-diagonal bond
correlation); every loop update is valid, the loop flip rate is 1/2, and
same-seed runs are bitwise reproducible.

### Compact operator storage (F1-W4)

`SseHeisenbergSampler` stores the operator string in one of two layouts:

```rust
use qmc_rs::lattice::sse_heisenberg::{SseHeisenbergModel, SseHeisenbergSampler};

let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 256)?;
let mut sampler = SseHeisenbergSampler::new(model, &mut rng)?;
sampler = sampler.with_compact_storage(); // opt-in, default is the wide layout
assert!(sampler.is_compact_storage());
```

The compact layout packs one `u32` per time slot: `0` is null, `2*bond+1` is a
diagonal operator and `2*bond+2` is an exchange operator, so decoding is
`bond = (code - 1) / 2` plus an odd/even test. It is a storage change only:
the diagonal update, the deterministic loop update and the measurement path
consume exactly the same random numbers in the same order, so the two layouts
produce identical trajectories.

Validated (`tests/lattice/sse_on_the_fly.rs`, 5 tests): on a 4x4 periodic
square lattice with `J = 1`, `beta = 2`, `M = 256` and seed `0x5eed_0f1a`, 300
sweeps agree at every sweep on the expansion order, all `256 x 16` spin
values, `energy().to_bits()` and the full operator string, and the counters
(`acceptance`, `loop_acceptance`, `loop_flip_rate`, `nearest_neighbor_z`)
agree bit for bit at the end. Memory at `M = 1024` drops from 16384 B to
4096 B (**4.00x**); wall clock is unchanged within noise (release
81.056 -> 79.687 us/sweep). The gain is in the operator string itself, not in
the union-find buffers, so end-to-end memory falls by less than 4x. Bond
indices are limited to `2^31 - 1` by the `u32` encoding.

### Parallel loop construction (F1-W7)

`with_parallel_loops(true)` builds the deterministic-loop decomposition with
rayon. The space-time nodes are cut into a fixed number of contiguous chunks
(a function of the slice count and the thread pool only, never of the
configuration), each chunk unions its local edges in order, and the few edges
that cross a chunk boundary are deferred and unioned once at the end. The loop
flip itself stays serial, so the random-number consumption order - and hence
the trajectory - is identical to the sequential path.

Validated (`tests/lattice/sse_parallel_loop.rs`, 3 tests): 200 random
configurations produce identical canonical loop labels, and the per-sweep
`spin_at` arrays of the sequential and parallel samplers agree bit for bit.
Measured performance is honest but modest: on 8x8 at `beta = 2`, `M = 256`,
8 threads and 1000 sweeps, the whole sweep runs at **0.875x** (0.2434 s
sequential vs 0.2780 s parallel); at 16x16 with `M = 512` over 60 sweeps it
reaches **1.263x** (0.1066 s vs 0.0844 s). Isolating the loop builder shows
0.615x at 8x8 and 0.839x at 16x16: at 256 nodes the serial cross-chunk
reduction and the rayon scheduling cost outweigh the parallel work, and only
larger lattices turn the whole sweep positive. The switch therefore defaults
to off, and the numbers are pinned as a characterisation test rather than a
speed-up claim.

### Alet, Wessel & Troyer (2005) conformance (Phase H)

`qmc_rs::lattice::sse_heisenberg::directed_loop` maps the directed-loop paper
onto the deterministic-loop update that the sampler already uses, and exposes
the quantities the paper defines so that they can be checked instead of
asserted:

| AWT clause | item | check |
|---|---|---|
| Eq. (8)-(9) | `vertex_weight` on the four-leg vertex | `directed_loop_vertex_weight_matches_equation_8` |
| Eq. (12) | local detailed balance `W(S) P(S,l->k) = W(S') P(S',k->l)` | residual exactly `0` on every vertex with `W != 0` |
| Eq. (22) | `P_insert = (1 - delta_{m,+-S})/2 = 1` for `S = 1/2` | `INSERTION_PROBABILITY_SPIN_HALF`, exact |
| Eq. (24) | ladder weight `sqrt(S(S+1) - m(m+-1))` | `{1, 0}` to `1e-15` |
| Eqs. (26)-(29) | `0 <= P <= 1`, column sums `1`, equal-leg equiprobability, minimal bounce trace | residuals `< 1e-15` over all 16 vertices |
| Fig. 15 | bounce/straight/jump/turn classification | `LoopPath::classify` |
| Sec. V.A | bounce-free region `|Delta| + h/(2dS) <= J`; at `Delta = +-J` the `eps = 0` solution is bounce free | the sampler's parameter point is exactly this boundary |

One deviation was found and corrected while writing the table: an early
version distributed the outgoing probability equally over every non-bounce
leg, which violates Eq. (12) by `0.5` on vertices with two competing exits.
The deterministic turn solution that AWT identify at `Delta = +-J` is
reversible, has zero bounce trace, and agrees leg for leg with the sampler's
bond-in/bond-out pairing, so Eq. (12)/(26)/(27)/(29) now hold exactly.

Sampling against dense ED (`J = 1`, `beta = 3`):

| model | quantity | ED | sampler | deviation |
|---|---|---|---|---|
| 4-site ring, `M = 128` | `<H>` | `-1.840735` | `-1.815933` | `0.0248` (tolerance `0.06`) |
| 4-site ring | `<S^z_i S^z_j>` NN | `-0.153395` | `-0.152996` | `0.0004` |
| 4-site ring | `<S^z_0 S^z_2>` | `0.080502` | `0.079492` | `0.0010` |
| 2x2 torus, `M = 256` | `<H>` | `-3.985067` | `-3.976522` | `0.0085` (tolerance `0.08`) |
| 2x2 torus | `<S^z_i S^z_j>` NN | `-0.166044` | `-0.166850` | `0.0008` |
| 2x2 torus | `<S^z_0 S^z_3>` | `0.083325` | `0.082915` | `0.0004` |

Loop acceptance is `1.000000` and the flip rate `0.499204` on the ring, i.e.
the update is ergodic in the sense the paper requires, and the diagonal
`<S^z_i S^z_i> = 0.25` is exact.

The paper's TABLE I (autocorrelation times for an `S = 3/2` XY chain in a
field) cannot be reproduced: this model has `S = 1/2`, `Delta = J`, `h = 0`
and no XY anisotropy, so the comparison would be invented. It is recorded as
out of reach, not approximated. The same applies to the six-leg `a/b`
parameterisation: AWT do not print it, they cite Syljuasen-Sandvik (2002),
which is not in the corpus.

Structural gaps: the worm sector of Secs. II.B/III.B (head and tail, `A0
A0^dag` insertion, `T = A^dag` versus `A` propagation, the Green's-function
estimator) is absent -- `loop_root_serial` is its closed-loop limit, which is
now stated in the doc comment rather than left implicit; the general XXZ
parameterisation of Eq. (30) (`Delta`, `h`, `eps`) is not implemented, so the
scattering table covers only the `Delta = J`, `h = 0`, `eps = 0` point; and
the linear program of Eq. (29) with the six optimisation strategies of
Sec. VII.A is unnecessary at that point but would have to be added with a
general `Delta`.

### Evertz (2003) loop-algorithm conformance (Phase H)

`docs/ref/md/monte-carlo/Evertz - 2003 - The loop algorithm.md` is the canonical
description of the fixed-length SSE loop algorithm, and the sampler follows it
clause by clause. Eq. (3.18) (fixed `L`, empty unit operators, weight
`beta^n (L-n)!/L!`): the operator string is exactly `slices` slots of
`Operator::{Null, Diagonal, OffDiagonal}`, so `L - n` is `slices - order()`.
Eq. (3.19) is `diagonal_update`, including the asymmetric denominators
`(L - n)` for insertion and `(L - n + 1)` for removal, and the acceptance it
reports is `acceptance()`. Eq. (3.22) `E = n/beta` is the sampler's `energy()`
(`-<n>/beta + J N_b/4` with the constant shift), and the heat-capacity
identity `C_V = <n^2> - <n>^2 - <n>` is the formula
`specific_heat_and_susceptibility_match_ed` asserts against ED. The loop step
follows Secs. 2.2 and 3.6: each loop is flipped with probability `1/2`
(`rng.random::<bool>()` per root), which `loop_flip_rate()` reports and
`four_site_chain_matches_ed` pins to `0.3..0.7`; the decomposition itself is
`loop_root_serial`, the deterministic operator-loop construction of Sec. 2.6;
ergodicity (Sec. 2.9) shows up as the ensemble averages of
`two_by_two_heisenberg_torus_matches_ed` and
`z_correlations_and_structure_factor_match_ed`; and the general directed-loop
generalisation of Sec. 5.3 is the AWT conformance block above.

Structural gaps, stated rather than approximated: the single-cluster variant
of Sec. 2.11 (construction starts at a random leg and stops when the loop
closes) is not implemented -- `loop_root` always builds the multi-cluster
decomposition; the continuous-time limit of Sec. 2.13 is a separate module,
not a mode of this sampler; the heat-bath breakup probabilities Eqs. (3.20)
and (3.21) only matter away from `Delta = +-J`, where the deterministic
turn-only table is exact, so the general `Delta` anisotropy of Sec. 3.3 is
absent; and Sec. 4.2 bond disorder is not reachable because
`SseHeisenbergModel::new` takes one coupling for every bond -- the diagonal
update draws the bond uniformly after `beta * sum_b w_b / (L - n)`, which is
only detailed-balance-correct while the `w_b` are equal.

## Heisenberg worm sampler

`qmc_rs::lattice::worm::WormHeisenbergSampler` is an independent (single
worm) sampler for the same antiferromagnetic Heisenberg model. A
configuration is a continuous-time operator string in the sublattice-rotated
basis, where every bond operator carries the positive matrix element `J/2`,
so the weight of an order-`n` string is

```text
W(n) = (beta^n / n!) (J/2)^n
```

and the energy estimator is the closed-string one,

```text
E = -<n> / beta + J N_b / 4.
```

The worm is a directed pair of ends (tail and head) that diffuses through
the operator string; the update set combines insertion, deletion, type
toggle, trace-spin flip, subset toggle, flip-and-retoggle, and
exchanging-pair insert/delete moves. Green's functions come from the gap
between the worm ends (`green_open(tail, head)`); `correlation_z(a, b)`
returns `<S_a^z S_b^z>`, `correlation(a, b)` returns the SU(2)-rotated
`<S_a . S_b> = 3 <S_a^z S_b^z>`, and `correlation_matrix()` returns the full
`N x N` matrix.

```rust
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::worm::WormHeisenbergSampler;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

let graph = CsrGraph::chain(4, true)?;                          // four-site ring
let mut sampler = WormHeisenbergSampler::new(graph, 1.0, 2.0)?; // J = 1, beta = 2
let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
for _ in 0..200 {
    sampler.sweep(&mut rng);
    sampler.worm(&mut rng);
}
let energy = sampler.energy();
let dot = sampler.correlation(0, 1);   // <S_0 . S_1>
let z = sampler.correlation_z(0, 1);   // <S_0^z S_1^z>
let matrix = sampler.correlation_matrix();
```

The correlator is reduced **once per configuration**: the average over the
`n + 1` operator gaps is taken first, then the configurations are averaged.
Reducing per gap instead weights each configuration by its operator count and
biases the correlator towards Néel order (an earlier revision returned
`-0.4612` against the exact `-0.6347` on the two-site dimer at `beta = 2`;
that normalisation bug is why its correlator tests were once `#[ignore]`d).

Validated against dense `2^N` diagonalisation: the two-site dimer at
`beta = 2` and `4` (`<S_0 . S_1>`, the exact on-site `3/4`, the energy and
the total-spin sum rule), and the full `4 x 4` correlation matrix of the
four-site periodic ring at `beta = 2` and `4`, element by element. The matrix
anchor runs four independent chains with fixed seeds and quotes the standard
error over chains; on the ring that error is about five times larger than the
crude per-sample bound, and it is the error quoted. The ring energy also
agrees with the deterministic-loop SSE sampler, and same-seed runs are
bitwise reproducible.

Limitations: bipartite nearest-neighbour graphs and `J > 0` only (the
rotation needs a bipartition); there is no spin-flip or cluster move, so the
autocorrelation time dominates the error budget and the naive
`sqrt(3/(16 N_samples))` bound underestimates the seed scatter at `beta = 4`
— quote multi-chain errors. Each proposal pays an `O(nN)` re-propagation of
the operator string, and `head_visits` at `tau != 0` is not validated.

### Per-bond couplings and long-range bond tables (F1-W6)

`WormHeisenbergSampler::with_couplings(graph, couplings, beta)` accepts one
`J_b` per graph edge, which is how nearest-neighbour, next-nearest-neighbour,
diagonal and power-law bond tables are all expressed: build the `CsrGraph`
with every bond you want, pass one coupling per edge (a `0.0` entry simply
removes that bond), and the sampler works in the same continuous-time
operator-string representation. The weight becomes

```text
W(configuration) = (beta^n / n!) * prod_b (J_b / 2)^{n_b},
E = -<n>/beta + (1/4) sum_b J_b,
```

with `n_b` the number of operators on bond `b`; the Metropolis ratios are the
per-bond versions of the uniform ones (insert `beta J_b N_b/(n+1)`, delete
`n/(beta J_b N_b)`, and the analogous paired-insert/delete ratios). The
uniform constructor is preserved bit for bit — `WormHeisenbergSampler::new(graph, J, beta)`
is `with_couplings(graph, vec![J; E], beta)` and every existing anchor is
unchanged.

```rust
use qmc_rs::lattice::worm::WormHeisenbergSampler;
use qmc_rs::prelude::*;

// 4-site ring, only the next-nearest-neighbour bonds (J1 = 0, J2 = 1).
let graph = CsrGraph::from_edges(4, &[
    EdgeSpec::new(0, 1), EdgeSpec::new(1, 2),
    EdgeSpec::new(2, 3), EdgeSpec::new(3, 0),
    EdgeSpec::new(0, 2), EdgeSpec::new(1, 3),
]).unwrap();
let sampler = WormHeisenbergSampler::with_couplings(
    graph, vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0], 4.0,
).unwrap();
```

Validated against dense ED on bipartite bond tables: the dimer
(`E = -0.74870(117)` vs `-0.75`), the 4-site ring with only `J2` and the
dimerised 6-site ring (couplings `1.0` and `0.35`, a factor 2.9), and
`K_{3,3}` power-law tables `J(r) ~ r^{-alpha}` with `alpha = 1` and `2`
(spreads 5x and 25x) — energies and correlations at three distance scales,
all `|z| < 2.8`. The finite-beta identity `E - sum_b J_b <S_i.S_j> = 0` holds
to `z = 0.48` on the dimerised ring. Same-seed reruns are bitwise identical,
and `coupling()` reports the uniform value only when all `J_b` agree.

**Frustrated bond tables are refused.** On a non-bipartite graph the exchange
matrix element of a bond keeps the opposite sign to its diagonal element, so
the expansion is not a sum of positive terms *and* the closed-string ensemble
sampled by the current move set departs from the exact `|W|` ensemble: on the
triangle at `beta = 1, J = 1` the sampler gives `<n> = 1.318(4)` against
`1.404` from an exact enumeration of the same strings, while a bipartite
three-site chain agrees (`0.931(3)` vs `0.928`). `with_couplings` therefore
rejects such a table with `LatticeQmcError::InvalidParameter { field: "topology" }`
naming the offending bonds, rather than sampling the wrong measure; fixing the
move set (or using the SSE/loop representation) is a separate work package.
The same boundary already applied to `new`, which requires a bipartite graph.

## SU(N) directed-loop sampler (F1-W3)

`qmc_rs::lattice::directed_loop` samples the SU(N) symmetric exchange
Hamiltonian `H = J sum_<ij> P_ij` with `P_ij = sum_{a,b} |a_i b_j><b_i a_j|`
on a bipartite lattice, in the continuous-time operator-string representation:
a configuration is an ordered list of bond operators between two trace states
with weight `(beta J)^n / n!`, and the loop move relabels colours along a
closed path of the configuration, which is weight-neutral because the weight
does not depend on the labels. Two expansions coexist:

- **permutation expansion** (any `N`): `Z = sum_{bond lists} (-1)^n (beta J)^n/n! N^c`,
  where `c` counts the closed colour-permutation cycles. The sampler samples
  `|W|` — the ferromagnetic ensemble at `J -> -J` — and reweights by `(-1)^n`,
  reporting `average_sign()` as the degradation measure.
- **sublattice-rotation expansion** (`N = 2` only): with
  `P_ij = 2 S_i.S_j + 1/2` and a pi rotation of one sublattice,
  `H = -2J sum_b (H_1b + H_2b) + J N_b`, `H_1b = 1/4 - S^z_i S^z_j`,
  `H_2b = (S^+_i S^-_j + S^-_i S^+_j)/2`, so every weight is positive and
  `average_sign == 1`.

Updates are insert, delete, paired insert, paired delete and the loop move;
the vertex constraints are enforced by re-propagating and rolling back when
the string fails to close, so no hand-written vertex table is needed. A sweep
makes `8 <n> + 16` proposals by default.

```rust
use qmc_rs::lattice::directed_loop::SuNLoopSampler;
use qmc_rs::graph::CsrGraph;

let ring = CsrGraph::ring(4)?;
let mut sampler = SuNLoopSampler::new(ring, 3, 1.0, 1.0)?;   // 4 sites, N = 3, J = 1, beta = 1
let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(0x5EED_0030);
for _ in 0..300 { sampler.sweep(&mut rng); }
sampler.reset_measurements();
for _ in 0..12_000 { sampler.sweep(&mut rng); }
println!("{} {}", sampler.energy(), sampler.average_sign());
```

Validated against a dense ED of `H = J sum_b P_b` in the colour basis
(`dim 81` for `N = 3`, `dim 256` for `N = 4`) on a four-site periodic ring:
`N = 2, beta = 2`: `E = -1.86658 +- 0.03097` vs `-1.887006` (`z = 0.66`) and
four bond correlators at `z <= 0.83`; `N = 2, beta = 4`:
`E = -1.99822 +- 0.02343` vs `-1.997986` (`z = 0.01`); `N = 3, beta = 1`:
`E = -1.41182 +- 0.08167` vs `-1.489009` (`z = 0.95`); `N = 4, beta = 1`:
`E = -1.82271 +- 0.04870` vs `-1.851480` (`z = 0.59`). The mean sign matches
the exact `Z_AFM / Z_FM`: `0.10064 +- 0.00344` vs `0.101227` (`N = 3`) and
`0.17763 +- 0.00286` vs `0.179027` (`N = 4`). The sum rule
`sum_b <P_b> = <H>` holds at `z < 1.5`, `<P_ii> = 1` exactly, and same-seed
runs are bitwise reproducible in both expansions.

Limitations: energies use the unnormalised `H = J sum P` convention (the
`H = (J/N) sum P` variant differs by an overall factor `1/N` and leaves
`<P_ij>` unchanged). The `N >= 3` sign problem is structural rather than an
implementation gap: curing it needs a product basis with
`M_kk M_ll <= 0` for every `k != l`, which no unitary `M` admits for
`N >= 3`, so the cost grows as `sign^-2` — on the same ring `average_sign`
falls from `0.101` (`beta = 1`) to `0.0144` (`beta = 2`) and `2.7e-4`
(`beta = 4`) for `N = 3`, and from `0.179` to `0.0523` and `0.0290` for
`N = 4`. `N = 2` requires a bipartite graph (the rotation needs a pi
rotation); `N >= 3` on frustrated graphs is accepted but unvalidated.
Single-bond correlators are ratios of two signed sums and can leave
`[-1, 1]` when the sign is small, so bond averages are quoted instead. No
field, chemical potential, general spin `S`, bond-dependent `J`, worm sector
or improved estimator.

## Diagrammatic self-energy (single-site Holstein)

`qmc_rs::diagrammatic` starts the F5 diagrammatic family with the
single-site Holstein model. At `g^2` the self-energy is the polaron
shift `-g^2/Omega` plus the sunset diagram

```text
Sigma_sunset(iw_n) = -g^2 (1/beta) sum_m D(i nu_m) G0(iw_n - i nu_m),
D(i nu) = 2 Omega / ((i nu)^2 - Omega^2),  G0(z) = 1/(z - epsilon).
```

```rust
use qmc_rs::diagrammatic::{fourth_order_self_energy, second_order_self_energy, HolsteinModel};

let model = HolsteinModel::new(0.0, 1.0, 0.3, 4.0)?;
let sigma2 = second_order_self_energy(&model, 3, 200);
let sigma4 = fourth_order_self_energy(&model, 3, 200);
```

`fourth_order_self_energy` adds the two `g^4` diagrams: the nested rainbow
and the crossed vertex correction,

```text
Sigma_rainbow^(2) =  g^4 (1/beta^2) sum D1 G0(w-nu1) D2 G0(w-nu1-nu2),
Sigma_crossed^(2) =  g^4 (1/beta^2) sum D1 G0(w-nu1) D2 G0(w-nu2).
```

Validated against exact diagonalization of the phonon Fock space at
`g = 0.1, 0.3` for the second-order truncation (norm error `< 0.02`) and at
`g = 0.3, 0.4` for the fourth-order truncation (norm error `< 0.05`); the
crossed diagram improves the real part over the second-order result. The
self-consistent rainbow (Migdal/SCBA) resummation
`Sigma = tadpole + g^2 G D` is also available via
`self_consistent_self_energy`; it matches ED at `g = 0.1`. The frequency-space
rainbow DiagMC (`rainbow_diagmc_self_energy`) sums the nested rainbow
diagrams to a chosen order and samples the internal bosonic frequencies;
it matches ED at `g = 0.1`. At this order the `g^4` diagrams are purely real;
the imaginary part is dominated by the sunset.

`qmc_rs::diagrammatic::diagmc` adds a minimal full-topology sampler: a
configuration is a word of `2n` phonon ends; insert/delete/reconnect moves
sample nested, crossed and sequential pairings with the exact `1/(2^n n!)`
symmetry factor and phase tracking. It reproduces the `g^2` diagram to
`1e-12`, reproduces the exact configuration-space sum, visits all topologies
in a short run, and matches phonon-Fock ED at weak coupling (`g = 0.1, 0.3`).
Limitations: the external-point and equal-time insertions needed for a
converged arbitrary-order result are not implemented; the reported
`average_sign` is the complex phase average of the word-space
representation (`0.5` at `g = 0.1`, `0.27` at `g = 0.3`), not an
exponential sign problem of the physical model. CDet is
implemented; see the next section.

## CDet — determinant resummation for the Fermi polaron

`qmc_rs::diagrammatic::cdet` closes the diagrammatic family with CDet: the
determinant resummation of the impurity-bath diagrams for a single Fermi
polaron. A configuration is a set of `U` vertices `x_a = (i_a, tau_a)` (site
and imaginary time on the circle); the bath is traced out by Wick's theorem,
so a whole class of diagrams is summed by one determinant instead of being
sampled topology by topology. With one spin-up impurity (`d`) and a spinless
bath (`c`) on an `M`-site ring,

```text
H = -t_c sum_<ij> c_i^dag c_j - mu sum_i n^c_i
    -t_d sum_<ij> d_i^dag d_j + eps_d sum_i n^d_i + U sum_i n^d_i n^c_i,
w(x_1..x_n) = (-U)^n [impurity world line] det[ g^c(x_a, x_b) ].
```

The determinant sums every exchange ("bubble") topology of the `n` vertices
at once — connected, disconnected and self-contracted — so the cost grows as
`n^3` instead of factorially in the number of topologies. Two evaluators
exist:

- `PolaronModel::series_partition` / `series_green` evaluate the truncated
  `U`-expansion deterministically on ordered simplices. The cells are
  non-decreasing multisets of slab labels, each carrying its exact ordered
  volume `h^n / prod_j c_j!` and placed at its centroid (at coincident times
  two rows of the determinant coincide, which biases a slab-midpoint rule at
  `O(h)`); the cost is `C(slices + n - 1, n) M^n` configurations at order
  `n`, and the routine refuses to start above `MAX_CONFIGURATIONS` instead of
  hanging. `MAX_SERIES_ORDER` is 8 and `MAX_SERIES_SLICES` is 64.
- `CdetSampler` samples the same expansion in the vacuum reference sector:
  `Z_1/(Z_c Z_d) = <sgn>/pi_vac` and
  `G_loc(tau) = |K_loc(tau)| <sgn>/pi_vac`, with
  `CdetChannel::Partition` / `CdetChannel::LocalGreen` selecting the
  observable and `MAX_SAMPLING_ORDER = 64`.

```rust
use qmc_rs::diagrammatic::cdet::{CdetChannel, CdetSampler, PolaronModel};

let model = PolaronModel::new(4, 0.5, 0.0, 0.3, 0.2, 1.0, 2.0)?;
let series = model.series_partition(6, 32)?;
let green = model.series_green(1.0, 6, 32)?;
let sampler = CdetSampler::new(&model, CdetChannel::Partition, 2.0, 8)?;
let run = sampler.run(&mut rng, 2_000, 40_000, 20);
```

Validated: the one-site (`M = 1`) weights match the hand calculation to
`1e-13` and the series reproduces the closed form order by order (`2e-8`,
the total to `1e-12`); the ring weights match explicitly built determinants.
At `M = 4`, the fourth-order partition ratio on the `slices = 24` grid is
`0.709193477` against exact diagonalisation `0.708381491` (gap `8.1e-4`;
third order `0.702958405`, gap `5.4e-3`; Richardson `0.711271835`), the
fourth order improves monotonically with the grid, and the worst
fourth-order Green's function error is `7.649e-4`. The Monte Carlo
reproduces the ED partition ratio, `0.712120126 +- 0.005936572` (0.63 sigma)
and `G_loc(tau = 1)` at 1.1 sigma, with mean sign
`0.456200 +- 0.005968` matching the analytic `0.708/1.552`. Same-seed runs
are bitwise reproducible, and raising `beta` grows the sampled order. The
sweep draws insertion, deletion and displacement with probability `1/3` each;
attempting an insertion and a deletion in every sweep would make the empty
configuration absorbing, because the deletion that mirrors an accepted
insertion is then always accepted.

Custom geometries: `PolaronModel::from_matrices(bath_one_body,
impurity_one_body, interaction, beta)` accepts any symmetric one-body matrices
on a common site set (the chemical potential and the impurity level sit on the
diagonals), so the ring geometry is no longer hard-coded; the parameter
constructor delegates to it and reproduces the matrix path bit-for-bit in the
deterministic layer (when `mu != 0` the eigenvalue path differs at most
`1.5e-15`, because `eig(A - mu I) != eig(A) - mu` in the last bits). A
dimerised four-site ring (bath hoppings `0.7/0.7/0.25/0.25`, impurity
`0.4/0.4/0.15/0.15` plus `0.1` on the diagonal, `U = 0.6`, `beta = 1.8`)
against a direct `16 x 64` ED gives the fourth-order partition ratio
`0.648182946` vs `0.644683462` (third order `0.627272628`) and `G(0.4)` to
`1.9e-6`. The shared matrix handling lives in
`qmc_rs::capabilities::free_fermion`.

Limitations: one impurity only with a finite non-interacting bath (no
thermodynamic limit, no impurity self-energy insertions); a contact,
instantaneous interaction (no retardation or finite range); the `U`-series is
asymptotic — truncated at order 8 deterministically, and bounded by
`max_order` plus the sign problem in the sampler; the ring needs `sites >= 3`
for a genuine two-directional hopping; imaginary time only (no real-frequency
continuation).

## Electron-phonon CT-INT (Holstein, phonons integrated out)

`qmc_rs::diagrammatic::ep_ctint` adds the retarded, density-density branch of
the diagrammatic family: the Holstein coupling is integrated out analytically,
so a configuration is a set of phonon lines joining two density vertices
instead of a bosonic vertex expansion. On a one-dimensional open chain,

```text
H = -t sum_<ij>f (c^dag_if c_jf + h.c.) + eps sum_i n_if
    + omega0 sum_i b^dag_i b_i + g sum_i (b^dag_i + b_i) n_i,
D(tau) = g^2 cosh[(tau - beta/2) omega0] / sinh(beta omega0 / 2),
Z/Z0 = sum_m (1/m!) prod_a int_{0 < tau < tau' < beta} D(tau' - tau) det M_up det M_dn,
sgn(C) = sgn det M_up * sgn det M_dn.
```

`D(tau)` is the Gull 2011 Eq. (131) kernel with `W''(omega) = pi g^2 delta(omega - omega0)`,
and the resulting diagrammatic structure is the Assaad-Lang retarded-interaction
CT-INT of Eqs. (143)-(148): one phonon line is one propagator connecting two
density endpoints. Expanding the `(b^dag + b) n` vertices directly instead
would require the bosonic trace of a time-ordered `X` string, which is a
Hafnian-type pairing sum rather than a determinant — so the phonon-integrated
route is the one that reuses the fermionic determinant kernel.

```rust
use qmc_rs::diagrammatic::ep_ctint::{EpCtintSampler, HolsteinLattice};

let model = HolsteinLattice::new(1, 2, 1.0, 0.0, 1.0, 0.3, 4.0)?;
let mut sampler = EpCtintSampler::new(&model, 20);
let run = sampler.run(2_000, 20_000, 0x5EED_0010);
println!("{} {} {}", run.density, run.energy, run.average_sign);
```

`EpCtintSampler::new(model, proposals_per_sweep)` exposes `.sweep()`,
`.run(warmup, sweeps, rng)`, `.measure(rng)`, `.sign()` and `.acceptance()`,
returning an `EpCtintRun` with `density`, `double_occupancy`,
`kinetic_energy`, `phonon_number`, `electron_phonon_energy`, `energy` and
their blocking errors. `SingleSiteExact` gives the closed-form one-site
answer used by the tests.

Validated: at `g = 0` the empty configuration dominates and the answer is
exact to machine precision rather than by sampling (`1.131404255723` and
`-1.462030825391` against the closed form, `< 1e-12`); three single-site
parameter sets match `Z/Z_ph = sum_n C(2,n) exp[-beta (n eps - g^2 n^2/omega0)]`
with `|z| <= 0.73` over density, double occupancy, energy and phonon number;
a 12-state phonon Fock diagonalisation reproduces that closed form to
`8.6e-11` (the 6-state truncation errs by `4e-5`); the two-site, two-flavour
run matches Fock ED on five observables with `|z| <= 1.26`; and the
second-order coefficients are `dn/dg^2 = 4.000008` (`beta/omega0 = 4`),
`dd/dg^2 = 2.500008` (`0.625 beta/omega0`) and `dE/dg^2 = -1.500009`
(`-<n^2>_0/omega0`) against analytic values, the `8e-6` being the
finite-difference truncation. Same-seed runs are bitwise reproducible.

Custom geometries: `HolsteinLattice::from_matrix(fermion_one_body, flavors,
omega, coupling, beta)` takes any symmetric one-body fermion matrix (the phonon
remains a local Einstein mode, so there is no phonon dispersion); the open-chain
constructor delegates to it. A periodic four-site ring at `g = 0` reproduces the
analytic free spectrum (level gaps `<= 1.7e-17`) and its `g^2` coefficient
matches the closed-chain value (`0.027500` measured vs `0.030000` theoretical
at `beta = 2`, tolerance `1e-2`).

Limitations: there is no fast update — every proposal rebuilds and factorises
two `m x m` matrices at `O(m^3)`; the expansion is the weak-coupling `g^2 D`
series, with mean order `~ beta g^2 <n^2> / omega0`; one or two flavours only;
pure Holstein coupling (no Hubbard `U`, no bond charge, no long range); a
single Einstein mode (a general `W''` only replaces the kernel `D`); and no
sign-curing transformation — `average_sign` was `1.000000` at every measured
point and is reported only as a diagnostic, not as a claim of sign freedom.

#### Otsuki (2013) and Gull et al. (2011) electron-phonon conformance (Phase H)

The local corpus paper for this package is
`docs/ref/md/monte-carlo/Otsuki - 2013 - Spin-boson coupling in continuous-time quantum monte carlo.md`
(spin-boson rather than charge Holstein, so the mapping is methodological); the
kernel itself is checked against Gull et al. Sec. VI-VIII.

| Paper clause | Implementation | Verdict |
| --- | --- | --- |
| Gull Eqs. (131)/(143) retarded kernel | `diagrammatic/ep_ctint.rs` phonon propagator | `int e^{i nu Delta} D(Delta) = g^2 2 w/(nu^2 + w^2)` to `< 1e-7` |
| `1/m!` symmetry factor | order distribution `p_m = x^m/(m!(1+e^x))` | exact order by order |
| `det_up det_dn` weight, sign reweighting | `measure()` | sign `1.00000` at every measured point |
| Otsuki Sec. II coupling placement | `-g (a + a^dag) n` enters the weight as `g^m` | consistent |
| Hubbard `U` | -- | **absent** (U = 0 only), so Gull Eq. (148)'s `delta(tau - tau')` term has no partner |
| second Einstein mode, `flavors > 2`, rank-one updates, `chi` estimator | -- | not implemented |

The module documentation carried concrete wrong formulas
(`electron_phonon_energy = -2 m/(beta g sites)`, `d ln Z/dg = 2<m>/g`) that
contradicted `measure()`'s `-2m/(beta sites)` and the Pfaffian identity
`g d ln Z/dg = 2<m> = -beta <H_eph>`; both were corrected to the
implementation's form.

Anchors: single site, two flavors, `w0 = 1`, cutoff 16. At `g = 0.5, beta = 2`
the sampler gives `n = 1.552743 +- 0.005367`, `D = 0.636173`, `E = -0.559152`
against Fock ED `1.546704 / 0.632273 / -0.546295`; at `g = 1, beta = 2`
`n = 1.995347` vs `1.994394` and `E = -3.827201` vs `-3.829319`; worst
`|z| = 1.71`. A release-only strong-coupling grid of eight points stays inside
`|z| = 2.36`.

The Fock cutoff is part of the measurement: ED has to resolve the displaced
oscillator, `langle N rangle = n_B + (g n/w0)^2`. At `g = 2, n = 2` a cutoff of
24 truncates `N_ph` to `14.42` against the true `16.15` and fabricates an
MC/ED disagreement; cutoff 40 removes it.

The equal-time tadpole is the one place where this module and
`diagrammatic::holstein` deliberately differ, and the difference is real rather
than a stale convention. Here the expansion is around free phonons plus free
electrons, so the vertex carries the free contraction
`D(0^+) = g^2 coth(beta omega0/2)` and `int_0^beta D dDelta = 2 g^2/omega0`.
`diagrammatic::holstein` instead quotes the *polaron shift* `-g^2/Omega`, which
is exact at every temperature because completing the square,
`Omega b^dag b + g n (b^dag + b) -> Omega b^dag b - g^2 n^2/Omega`, moves the
`n = 1` sector by exactly `g^2/Omega` for all `beta`. Substituting the free
contraction there breaks the dressed-tadpole identity checked by
`diagrammatic::diagmc::tests::tadpole_chain_reproduces_the_exact_g4_imaginary_part`:
measured, the `g^4` imaginary part moves from `-0.15375` to `-0.25021` at
`Omega = 1, beta = 4`, far outside the `1e-3` anchor. A `2e-3` tolerance at
`g = 0.1, beta = 4` hides the `3.7e-4` difference between the two forms, so that
comparison alone cannot arbitrate; the `g^4` anchor can.

## Zero-temperature projector QMC (F3-W4, partial)

`fermion::projector` filters a free-electron Slater determinant with
`e^{-beta H}` inside a fixed `(N_up, N_down)` sector, with the interaction
decoupled in the particle-hole symmetric Hubbard-Stratonovich form
`exp(-dt U (n_up-1/2)(n_down-1/2))` and `cosh(lambda) = exp(dt U / 2)`.
`beta` is a projection time, not a temperature.

```rust
use qmc_rs::fermion::hubbard::HubbardModel;
use qmc_rs::fermion::projector::{ProjectorConfig, ProjectorQmc};
use qmc_rs::graph::CsrGraph;

let graph = CsrGraph::chain(4, true).unwrap();
let model = HubbardModel::new(graph, 1.0, 2.0, 0.0, 8.0, 160).unwrap();
let config = ProjectorConfig { beta: 8.0, delta_tau: 0.05, sweeps: 2000,
                               thermalization: 1000, bins: 20, seed: 7 };
let mut sampler = ProjectorQmc::with_free_trial(model, config, 2, 2).unwrap();
let estimate = sampler.run().unwrap();
```

Validated parts (half-filled four-site ring, `t = 1`, `U = 2`): average sign
`+1.000000`, density `1.000000 +- 0.000000`, acceptance `0.792`. The energy tracks
the exact mixed curve `sum_n |c_n|^2 e^{-beta E_n} E_n / Z` at every projection
time: `-0.613237 +- 0.003827` (`beta = 0.5`, `z = +0.53`), `-0.649268 +- 0.005334`
(`1`, `z = -0.57`), `-0.679661 +- 0.005973` (`2`, `z = -0.54`), `-0.698129 +-
0.006485` (`4`, `z = +0.36`), `-0.704879 +- 0.005568` (`8`, `z = +0.36`), with
`|E - E_0| = 2.2e-3` at `beta = 8`. The double occupancy follows its exact mixed
values (`0.176708 +- 0.001517` at `beta = 1`, `0.163671 +- 0.001427` at `2`,
`0.151877 +- 0.002332` at `4`), and the dimer reproduces `Tr[P^T e^{-beta H} P]`
by exact enumeration of its `2^4` field configurations.

**Short projection times: resolved.** An earlier revision reported a monotone
short-`beta` gap (`-0.065` at `beta = 0.5` down to `-0.008` at `beta = 8`) and
attributed it to the two-body contraction `<n_up n_down> ~ <n_up> <n_down>`
being valid only for a pure Slater determinant. That diagnosis was wrong: the
contraction is exact for the two-sided matrix element `measure()` builds (a
brute-force many-body evaluation of `<L|H|R>/<L|R>` reproduces `<K>` and `<D>`
to `1e-15`). The real defect was in `ProjectorEstimate::from_measurements`,
which multiplied every measurement by `|det|` again although the Metropolis
chain already samples proportional to `|det|`, giving an effective `|det|^2`
measure. Dimer enumeration separates the two measures cleanly — `sum w E / sum w
= -1.096594325` (correct), `sum w^2 E / sum w^2 = -1.143212618`, and the chain
returned `-1.141508333`. Restoring the single weight closed the gap at every
`beta` at once, with the sampler untouched.

`forward_walking: Option<usize>` now selects the insertion point
(`split = L / 2 + k`, clamped to `1..=L`); the sampler's trajectory is
bit-identical to the previous revision (FNV fingerprint `0xbf104dc9b1dc9cf3`).
It is the identity on the energy — `H` commutes with `e^{-beta H}` — and the
`k = 0..20` table confirms it (all points within `1.6 sigma`), while the double
occupancy drifts from `0.1245` at `k = 0` to `0.1629` at `k = L/2`, which is the
only place forward walking carries information. The ignored test
`short_projection_energy_tracks_the_exact_mixed_curve` keeps the pre-fix numbers
reproducible.

Limitations: fixed particle-number sector and free-electron trial determinant;
forward walking is implemented but carries no energy information at finite
`beta`; the Trotter error of the dimer anchor is `4.1e-3`.

## Series resummation: Padé, Borel–Padé and Shanks (F5-W4)

`analysis::resummation` turns a truncated power series into a resummed value —
useful for the CDet order expansion, the diagrammatic self-energy series and any
asymptotic expansion produced by the solvers.

```rust
use qmc_rs::analysis::{Shanks, Series};

let series = Series::new(vec![1.0, -1.0, 1.0, -1.0, 1.0]); // 1/(1+z)
let pade = series.pade_diagonal()?;                        // [2/2]
assert!((pade.evaluate(0.5) - 2.0 / 3.0).abs() < 1e-12);
```

| resummation | construction | validated anchor |
|---|---|---|
| `Pade` | solves `sum_{j<=m} q_j c_{n-j} = 0` for the denominator, `P/Q` normalised at `q0 = 1` | `1/(1-z)` from four coefficients at `z=0.5` → **exact**, error 0.0 |
| `BorelPade` | Borel transform `B(t) = sum a_n t^n / n!`, Padé on `B`, Laplace `int_0^inf e^{-t} B(xt) dt` by Gauss–Laguerre | `sum (-1)^n n! z^n` at `z=0.1` → relative error **4.4e-13** where the bare sum diverges |
| `Shanks` | Wynn epsilon on the partial sums | `sum (-1)^n z^n` at `z=0.9` → **2.1e-16** (bare 25-term sum is off by 7.2%) |

Applied to CDet (M=4 ring, four coefficients, ED = 0.708381491): the bare
truncation is 0.709097 (error 7.16e-4), `[2/2]` Padé gives **6.61e-5** (10.8×)
and Borel `[2/2]` gives 2.11e-4 (3.4×). The two resummations straddle the exact
value, which is the honest uncertainty of a four-coefficient fit.

**Limitations.** The gain depends on the number of Trotter slices — at
`slices=4` both resummations are *worse* than the bare truncation, so no
unconditional improvement is claimed; CDet's `MAX_SERIES_ORDER = 8` caps the
practical order at four or five coefficients (`[2/2]`); Borel–Padé refuses
same-sign factorial series whose Borel pole lies on the positive axis
(`AnalysisError::SingularSystem`) instead of returning a fantasy value. The
Gauss–Laguerre nodes are generated by the implicit-QL algorithm because
`nalgebra::SymmetricEigen` fails to converge for order ≥ 32 on the Jacobi matrix
(residual 1.9e-1 at order 32).

## Quantum quasi-Monte Carlo path integral

`qmc_rs::diagrammatic::quasi_mc` evaluates the Trotterized
harmonic-plus-quartic path integral with a Halton sequence in the bead
coordinates. The Gaussian part is integrated exactly through the Cholesky
factor of `A^-1`; the quartic weight is averaged over
inverse-normal-transformed Halton points.

```rust
use qmc_rs::diagrammatic::PathIntegralModel;

let model = PathIntegralModel::new(1.0, 1.0, 0.1, 4.0, 8)?;
let z = model.quasi_monte_carlo_partition(200_000)?;
```

Validated against the analytic Gaussian partition (10-digit agreement), a
dense-grid two-bead anharmonic reference (relative error `< 0.5%`), and a
plain pseudo-random Monte Carlo with the same Gaussian transform.

## Post-measurement conditioning (Heisenberg SSE)

`qmc_rs::lattice::sse_heisenberg::post_measurement` conditions the thermal
Heisenberg SSE on local `S^z` measurement outcomes at a fixed time slice.
For diagonal measurements the post-measurement density matrix is
`P_m rho P_m / Tr(P_m rho)`, so the thermal SSE samples it by reweighting:
the conditional `S_a^z S_b^z` is the thermal average restricted to
configurations whose measured spins match the outcomes.

```rust
use qmc_rs::prelude::*;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

let graph = CsrGraph::chain(4, false)?;
let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 128)?;
let mut rng = Xoshiro256PlusPlus::seed_from_u64(37);
let mut post =
    PostMeasurementHeisenberg::new(model, 42, vec![(0, 1), (1, -1)], &mut rng)?;
let probability = post.outcome_probability(2_000, 20_000, &mut rng);
let correlation = post
    .conditioned_correlation(2, 3, 100, 40_000, &mut rng)?
    .expect("matching samples");
```

The same diagonal ensemble can be sampled directly with
`FrozenPostMeasurementHeisenberg`. The measured trace spins are frozen and
the deterministic-loop update rejects flips that would change them
(Baweja, Luitz & Garratt 2025, Fig. 15), avoiding the post-selection loss
of the reweighting estimator:

```rust
let mut frozen =
    FrozenPostMeasurementHeisenberg::new(model, vec![(0, 1), (1, -1)], &mut rng)?;
let correlation = frozen.conditioned_correlation(2, 3, 2_000, 40_000, &mut rng)?;
```

Both estimators are validated against exact diagonalization for the
four-site Heisenberg chain; the frozen sampler also agrees with the
reweighting estimator and keeps the measured trace spins fixed.

### Non-diagonal total-spin measurements

`NonDiagonalPostMeasurementHeisenberg` samples the post-measurement density
matrix generated by a projective measurement of the total spin on a bond,

```text
P^0_(jk) = 1/4 - S_j . S_k     (singlet, s = 0)
P^1_(jk) = 3/4 + S_j . S_k     (triplet, s = 1)
rho^s ∝ P^s e^{-beta H} P^s,   Z^s = Tr[P^s e^{-beta H} P^s]
```

(Baweja, Luitz & Garratt 2025, Eqs. (7)-(9), (18)-(19)). Each projector is
expanded in the local operators `O_1 = 1/2 - 2 S_j^z S_k^z` and
`O_2 = S_j^+ S_k^- + S_j^- S_k^+` (Eqs. (20)-(22)), and the two copies of the
measurement string sandwich the Hamiltonian string at the `tau = 0` slice:
`|alpha> -> P_c -> H string -> P_b -> |alpha>`. Diagonal observables are
measured in the trace state `|alpha>` (Eq. (26)). The sampled classes are the
two sign-free ones of Sec. III C: singlet outcomes on non-overlapping
nearest-neighbour bonds, and triplet outcomes on non-overlapping
same-sublattice (next-nearest-neighbour) pairs. In both cases the parity of
type-2 operators in `P_b H P_c` is even and every weight is positive;
`average_sign()` records that parity and equals `1`.

```rust
use qmc_rs::lattice::sse_heisenberg::{
    BondOutcome, NonDiagonalPostMeasurementHeisenberg,
};
use qmc_rs::prelude::*;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

let graph = CsrGraph::chain(4, false)?;
let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 128)?;
let mut rng = Xoshiro256PlusPlus::seed_from_u64(71);
let measured = vec![((0, 1), BondOutcome::Singlet)];
let mut post =
    NonDiagonalPostMeasurementHeisenberg::new(model, measured, &mut rng)?;
// Post-measurement <S_2^z S_3^z>^0 in the unmeasured pair. The SU(2)
// symmetry of rho^0 gives <S_2 . S_3>^0 = 3 <S_2^z S_3^z>^0, which
// `conditioned_spin_correlation` returns directly.
let z_correlation = post.conditioned_correlation(2, 3, 2_000, 40_000, &mut rng)?;
let dot = 3.0 * z_correlation;
```

Validated against ED for the four-site chain (`beta = 2`, `slices = 128`,
seeds 101-113): `<S_2^z S_3^z>^0 = -0.1424(5)` vs ED `-0.1427`, i.e. within
`3e-4` of the exact value with a per-run statistical error of `1.2e-3`; and
for the six-site chain with singlets on `(0,1), (2,3)` at `beta = 8`, the
unmeasured pair reaches `<S_4 . S_5>^0 = -0.7345` vs ED `-0.7365`
(the nonlocal singlet of Baweja Fig. 6, exact value `-3/4`). The average
sign is exactly `+1`, loop acceptance `1.0`, and the same seed reproduces
bitwise.

The triplet class is validated on a four-site periodic ring (`beta = 2, 4`,
`slices = 128`) with the triplet on `(1,3)` and the probe pair `(0,2)`:
at `beta = 2`, `<S_0^z S_2^z> = 0.07105` vs ED `0.07090`,
`<S_0.S_2> = 0.21315` vs `0.21271`, `<H> = -1.63105` vs `-1.62461`,
and the measured parallel fraction `0.66753` vs the exact `2/3`; the
average sign is `1`, loop acceptance `1`, and the flip rate `1/2`.

Limitations: only the two sign-free classes are sampled (NN singlets and
same-sublattice/NNN triplets); the triplet check uses sublattice color, so
"triplet" is slightly broader than graph distance two. Mixed
singlet+triplet measurement sets are accepted but have no dedicated
benchmark. Generic outcomes, NN triplets and NNN singlets are
sign-problematic in any site-local basis and remain out of scope. There is
no Carlo adapter for this post-measurement solver; it is a library API used
through tests. The implementation does not fake the sign problem. A general
bond-operator kernel that accepts arbitrary real `S^z`-conserving bond
operators exists but is **partial**; it is described in the next
subsection.

### General non-diagonal bond operators (partial)

`GeneralPostMeasurementHeisenberg` generalises the two sign-free classes
above to an arbitrary real, `S^z`-conserving two-site operator. A measurement
is specified per bond by a `BondOperator`, a real symmetric `4 x 4` matrix in
the pair basis `{|up up>, |up down>, |down up>, |down down>}`: `diagonal`
holds the four `S^z S^z` entries and `exchange` the `S^+ S^- + S^- S^+`
coefficient. Constructors build the standard singlet (`diag = [0, 0.5, 0.5,
0]`, `exchange = -0.5`) and triplet operators, but any finite, non-vanishing
operator is accepted; overlapping measured bonds and zero operators are
rejected. The observable is the sign-reweighted average
`sum(sign A) / sum(sign)`; `sample_outcome_probabilities` returns the
normalised POVM histogram `Tr[P_m rho P_m]` per outcome.

```rust
use qmc_rs::lattice::sse_heisenberg::{BondOperator, GeneralPostMeasurementHeisenberg};
use qmc_rs::prelude::*;

let graph = CsrGraph::chain(4, true)?;
let model = SseHeisenbergModel::new(graph, 1.0, 3.0, 64)?;
let measured = vec![((0usize, 1usize), vec![BondOperator::singlet()])];
let mut post = GeneralPostMeasurementHeisenberg::new(model, measured, &mut rng)?;
// Observe <S_2^z S_3^z> after the measurement on bond (0, 1).
let estimate = post.sample(2, 3, 5_000, 40_000, 20, &mut rng)?;
let z_correlation = estimate.correlation;
let mean_sign = post.average_sign();
```

The kernel is **partial**. One bookkeeping defect and one connection-class
error were found and fixed; one anchor is still open.

*Defect 1 (fixed): the propagation row was never synchronised.* `recompute()`
propagated the right-hand and Hamiltonian strings into the scratch row `check`
but never wrote the result back into `spins`, the row that `diagonal_update`
and every estimator read. Diagonal vertices were therefore inserted against a
stale pair and produced non-closing configurations: with seed 99 the recompute
step reported a non-closing string in 59 of 500 snapshots (identity kernel) and
the two rows disagreed in 392 of 500 snapshots (25 466 rows). After the sync
both counters are zero and the identity-kernel correlation moved from
`+0.0472 +- 0.0078` to `-0.1340 +- 0.0040` (exact `-0.1290`).

*Defect 2 (fixed): the connection class of a flip vertex.* The lattice model
already lives in the `sigma^z` rotated basis (`SseHeisenbergModel`'s
Hamiltonian entries are all `+J/2`). Rotating once more by
`R = prod_{j in B} sigma_j^x` turns a mixed-sublattice bond's exchange matrix
element into a *flip* (`|up up> <-> |down down>`), so the measured vertex
channels are `{Diagonal (out == in), Flip (out == -in)}`, not
`{Diagonal, Swap, Triplet}`. A flip vertex has both incoming legs on one loop
and both outgoing legs on the other: a *horizontal* connection. The old code
connected `BondOutcome::Triplet` vertices with `Crossed`, which is
incompatible with that channel set; almost every loop flip was then rejected
by `recompute` and the chain was not ergodic. That single mistake is the
`37.7 sigma` bias of the mixed kernel. With `general_connection()` returning
`Vertical` for `Identity` and `Horizontal` for `Diagonal | Swap`, the anchors
are (four-site ring, `beta = 2`, 64 slices, measured bond `(0, 1)`, 5 000
burn-in + 200 000 samples in 20 blocks):

| kernel | observable | sampled | exact |
| --- | --- | --- | --- |
| identity `[1,1,1,1]`, exchange 0 | `E` | `-1.5476 +- 0.0145` | `-1.5477` (0.00 sigma) |
| identity | `<S_0^z S_1^z>` | `-0.1274 +- 0.0025` | `-0.1290` (0.66 sigma) |
| diagonal `[1, .5, .5, .25]` | `<S_0^z S_1^z>` | `-0.0467 +- 0.0057` | `-0.0479` (0.19 sigma) |
| singlet | `<S_0^z S_1^z>` | `-0.2186 +- 0.0012` | `-0.2185` (0.08 sigma) |
| non-SU(2) `[1, .3, .2, .7]`, exchange `0.4` | `<S_0^z S_1^z>` | `0.1086 +- 0.0070` | `0.1140` (0.78 sigma) |
| single-bond POVM | `P([0])` | `0.6311` | `0.6369` (tolerance `0.03`) |
| two-bond POVM | `P([0,0])` | `0.4883` | `0.4879` (tolerance `0.03`) |

*Still open: the same-colour NNN triplet.* On the four-site ring with bond
`(0, 2)` measured (a second-neighbour bond, so both legs sit on the same
sublattice), `beta = 3`, 64 slices, the triplet POVM gives
`<S_1^z S_3^z> = 0.1458 +- 0.0061` against `0.0812` (10.7 sigma; a
diagonal-only reference on the same geometry gives `0.1695`). The weight
formula is *not* the problem: `W = M[alpha, psi_c] M[gamma, alpha]
<psi_c|string|gamma>` is exactly one term of
`Tr[P e^{-beta H} P] = sum M[alpha, psi] M[gamma, alpha] <psi|e^{-beta H}|gamma>`,
the four moves are symmetric Metropolis, and the ratio of the `alpha`
marginals to their exact values is constant per measurement orientation
(`1.236` when the pair is parallel, `0.528` when it is anti-parallel — the
`1/2` plus `1.2` rescaling expected from two missing attachment products).
The defect is a **missing family**: the class histogram `[right][left]` only
ever contains `(D, D)` and `(S, S)` (the mixed entries never appear in 40 000
samples; class acceptance is `5e-4`), because flipping the class alone moves
the measured pair on row 1 and annihilates every surviving diagonal
Hamiltonian vertex. The missing attachments halve the anti-parallel sector
and rescale the rest, predicting `0.1441` against `0.1458` measured. No choice
of connection fixes this: diagonal `0.1695`, all-horizontal `0.1458`,
crossed `0.1270`, same-colour-swap-crossed `0.2113`. A follow-up round tested the `O_0 / O_1` split directly. Giving the diagonal
element half its weight to the identity class and half to the diagonal class
(so that the two connections together reproduce it once) is correct: in the
exact small-`beta` limit (`beta = 0.05`, empty string on the four-site ring,
24 states enumerated by hand) it gives `<S_0^z S_2^z> = 0.0817 +- 0.0035`
against `0.0833` (`z = 0.46`). The same split with an explicit class degree of
freedom on *both* strings also passes that check (`0.0857 +- 0.0044`,
`z = 0.55`) and keeps all six anchors green, but at `beta = 1` and `beta = 3`
it still sits `7-8 sigma` high, and the class histogram shows why: of the four
relations `(gamma, psi) in {alpha, swap alpha}^2` that appear in the exact
contraction, only `(alpha, alpha)` and `(swap alpha, swap alpha)` are ever
sampled — the two mixed entries stay empty at every `beta` (`[502, 435, 0,
463, 482, 0, 0, 0, 118]` for `I/D/S` at `beta = 3`). A class change at one end
alone always fails the full-row closure, and the Hamiltonian string at
`beta = 3` is too short to flip the measured pair on its own. The next move
therefore has to change a class *and* rearrange the Hamiltonian string at that
end together (a joint endpoint move), or treat the string endpoints as
explicit Gibbs degrees of freedom; the two routes above are both instances of
this requirement, and the sign-free sibling class gives `0.0814` on the same
geometry as a reference. A later round quantified the obstruction three
ways on the unmodified sampler (seed 920, `beta = 3`): 40 000 sweeps visit
only `(D,D)` (n = 36 519, `<S^z_1 S^z_3> = 0.17709`) and `(S,S)` (n = 3 481,
`-0.18249`); the pair-exchanging permutation `(0 2)(1 3)` occurs 2 816 times
and always with a *parallel* measured pair while all 3 799 antiparallel pairs
live in permutation families that do not exchange the pair; and for each of
the 5 440 pair-exchanging parallel configurations, flipping one trace site and
calling `recompute` fails 5 440 / 5 440 times, so the mixed family lies
outside the closure of the state space the derived seam admits. That is why
the anchor moved to the rotated sampler rather than staying open here.

Limitations: real symmetric `S^z`-conserving operators on non-overlapping
bonds only (no complex or spin-flip operators); no Carlo adapter; sign
reweighting is mandatory and the sampled mean sign can be far below one
(`0.4280` in the two-bond POVM check); the same-colour NNN triplet stays out
of reach of this derived-seam sampler -- it is a missing attachment family,
not a sign problem (mean sign `1.0000`) and not a tolerance issue (the
reachable even sector is bounded below by `0.133809`, 5.3 times the `0.01`
tolerance). The anchor that used to be `#[ignore]`d for this case now runs
against `RotatedPostMeasurementHeisenberg` (see below) at the same fixed
`0.01` tolerance and passes: `<S^z_1 S^z_3> = 0.0761 +- 0.0037` against the
exact `0.0812` (`z = 1.36`), mean sign `1.0000`.

### Rotated-basis gauge sampler (experimental)

`RotatedPostMeasurementHeisenberg` closes the parity obstruction described
above by changing the gauge instead of adding another move. With
`chi(s) = (-1)^(#down spins on sublattice B)` the operator

```text
K = -chi H chi + J N_b / 4 = sum_b (J/2) [ D_b + X_b ]
```

has non-negative matrix elements, so every vertex of the string carries the
same positive weight `J/2` and the two attachment families of the exact
contraction are reachable. This is *not* the `sigma^x` rotation of the model
frame: on an antiparallel pair `sigma^x` leaves the off-diagonal element of `H`
at `-J/2`, so `-H_rot` is not elementwise positive. `chi` is diagonal, keeps
the `S^z` basis, and requires gauging the measurement as well,
`M~[out, in] = chi(out) M[out, in] chi(in)`: diagonal entries are unchanged,
the exchange element is negated on a mixed (A-B) bond and unchanged on a
same-colour bond, and no `|up up> <-> |down down>` channel ever appears.

```rust
use qmc_rs::lattice::sse_heisenberg::{BondOperator, RotatedPostMeasurementHeisenberg};
use qmc_rs::prelude::*;

let graph = CsrGraph::chain(4, true)?;
let model = SseHeisenbergModel::new(graph, 1.0, 3.0, 64)?;
let measured = vec![((0usize, 2usize), vec![BondOperator::triplet()])];
let mut post = RotatedPostMeasurementHeisenberg::new(model, measured, &mut rng)?;
// <S_1^z S_3^z> after measuring the next-nearest-neighbour bond (0, 2).
let estimate = post.sample(1, 3, 5_000, 40_000, 20, &mut rng)?;
let z_correlation = estimate.correlation;
```

A configuration is the trace state `alpha`, one channel per measured bond
(`Diagonal` attaches `phi = alpha`, `Exchange` attaches `phi = swap(alpha)`),
one outcome per bond and an ordered vertex list; the left channel is derived
from `alpha` and `psi`. Moves are insert/remove vertex, relabel vertex, flip a
trace spin, toggle a channel, change an outcome, relocate a vertex across
slices, and a loop update whose connection rule depends on the bonds alone
(toggling a random subset of a loop between the two channels is weight-neutral
up to the measured attachments). The weight is exact well past the three-vertex
truncation: exhaustive enumeration at `beta = 2, 3` reproduces the dense series
order by order up to five vertices (`ratio 1.000000`, relative `1e-14`).

| anchor (four-site ring, `J = 1`, 64 slices) | sampled | exact | `z` |
| --- | --- | --- | --- |
| NNN triplet `(0, 2)`, `beta = 3`, seed 920 | `0.0761 +- 0.0037` | `0.0812` | 1.4 |
| NNN triplet `(0, 2)`, `beta = 3`, seed 921 | `0.0797 +- 0.0030` | `0.0812` | 0.5 |
| identity kernel `E` | `-1.4108 +- 0.0410` | `-1.5477` | 3.3 |
| identity kernel `<S_0^z S_1^z>` | `-0.1296 +- 0.0049` | `-0.1290` | 0.1 |
| diagonal kernel `<S_0^z S_1^z>` | `-0.0419 +- 0.0048` | `-0.0479` | 1.2 |
| singlet `<S_2^z S_3^z>` | `-0.2120 +- 0.0033` | `-0.2185` | 2.0 |
| non-SU(2) `<S_0^z S_1^z>` | `0.0960 +- 0.0048` | `0.1140` | 3.8 |
| single-bond POVM `P([0])` | `0.6183` | `0.6369` | tolerance `0.03` |
| two-bond POVM | `[0.4965, 0.1476, 0.1529, 0.2030]` | `[0.4879, 0.1490, 0.1490, 0.2141]` | tolerance `0.03` |
| short-`beta` limit `(0.05)` | `0.0850 +- 0.0010` | `0.0833` | 1.6 |

The sampler is **experimental**. A replay of the configuration space at
`slices = 3`, `beta = 3` now visits **all 43** configurations with non-zero
weight; the joint exchange-pair move samples removals uniformly over
*eligible* sites with the exact Hastings factor `E / ((n - 1) K)`, which takes
the sweep-level acceptance from `0.007` to `0.039` and the replay from `29/43`
to `43/43`. That closes the string-length bottleneck: `<n> = 8.61` (seed 920)
and `8.62` (seed 921) against `8.5703`, and the NNN anchor drops to
`z = 1.4 / 0.5`. The two weakest anchors left are the identity-kernel energy
(`z = 3.3`, driven by the sub-percent `<n>` surplus) and the non-SU(2)
correlation (`z = 3.8`, mean sign `0.59`). The sampler is bipartite-only and
has no `Carlo` adapter yet.

### Weak measurements

`WeakMeasurementHeisenberg` replaces the projective bond projectors by the
finite-strength Kraus operators of Baweja et al. Sec. III B (Eqs. 27-32):

```text
W^0 = N (P^0 + y P^1),   W^1 = N (y P^0 + P^1),
y = exp(-mu/2),         N = 1/sqrt(1 + y^2)
```

The expansion of each Kraus operator in the paper's `O_0/O_1/O_2` basis is
exactly three terms per bond, so the same two-copy operator string is used
at any `mu`; no variable-length measurement string is needed. The kernel
adds a state-preserving local vertex resample and reuses the deterministic
loop flip for `O_1 <-> O_2`.

Validated on a four-site chain: `mu=0` reproduces the unmeasured thermal ED;
`mu -> infinity` reproduces the projective singlet ED and the committed
projective sampler; finite `mu=0.5,2` matches the explicit Kraus-operator ED
for `<S^z S^z>`, `<S_0.S_1>` and the parallel fraction; the triplet class at
`mu=2` matches ED on a four-site ring; POVM completeness holds to `1e-12`;
average sign is exactly `+1`, loop acceptance `>0.99`, and the same seed is
bitwise reproducible.

Limitations: uniform `mu` and a single measured bond class; no Carlo.rs
adapter. The singlet `energy()` estimator has a pre-existing order-
distribution bias (F6-W7; `mu=0` and triplets are unbiased), so use the
correlation observables rather than `energy()` for singlet weak
measurements.

#### Baweja, Luitz & Garratt (2025) weak-measurement conformance (Phase H)

Every numbered clause of the paper that this package implements was re-checked
against the source text, and no physics deviation was found -- the source was
left untouched and the work landed as test-side evidence plus five stale
comments.

| Paper clause | Implementation | Verdict |
| --- | --- | --- |
| Eq. (27): `W^s = w_s exp[(s-1/2) mu S_j.S_k]` with the POVM fixing `w_s` | `weak_measurement.rs` module doc and the closed form `W^0 = N(P^0 + y P^1)`, `y = e^{-mu/2}` | consistent: `mu` enters the Kraus matrix elements only, never a Born prefactor |
| Eq. (28)-(29): `rho^s_mu ∝ W^s e^{-beta H} W^s`, `Z^s_mu = Tr[W^2 e^{-beta H}]` | `WeakMeasurementHeisenberg` sampling path | consistent; new test shows `sum_s Z^s_mu = Z_thermal` to `1e-12` on both the ring and the torus |
| Eq. (30)-(32): three-term coefficients and the ratios `2/(e^{mu/2}-1)` (singlet), `coth(mu/4)` (triplet) | `measurement_diagonal_update` and `loop_update` | consistent; the ED law `p^0 = (P_0 + y^2(1-P_0))/(1+y^2)` is matched to `1e-12` |
| Eqs. (25)-(26): operator string `alpha -> W -> H string -> W -> alpha` | `energy`, `measurement_slice_correlation`, `conditioned_correlation` | consistent |
| Eq. (4): no-signalling `sum_s p^s rho^s = rho` | -- | partial: verified at trace level only (`sum_s Z^s = Z_thermal`) |
| Sec. III A: sequential Born sampling `p(s|s') = Z^{s,s'}/Z^{s'}` | -- | not implemented: outcome strings are caller-supplied |
| Appendix B: non-uniform imaginary-time scheme | deliberately absent | the three-term expansion is finite and exact, so the ensemble is the same at different cost |
| Fig. 5-6 (2x6 ladder) | -- | figures only, no tabulated numbers |

Measured anchors (`beta = 2`, `J = 1`, ED): four-site ring `mu = 0` gives
`<H> = -1.547652`, `<S^2> = 0.715218`, `p^0 = 0.500000`; `mu = 0.5` gives the
energy minimum `-1.583800` (below both the thermal and the projective values,
the intermediate-strength effect the paper highlights); `mu = 40` gives
`<H> = -1.266027`, `<S^2> = 0.467946`, `p^0 = 0.636913`,
`<S^z_0 S^z_1> = -0.250000`. The 2x2 torus (`H = 2J sum` over four bond pairs,
eight unit edges) gives `<H> = -3.887006` at `mu = 0` and `-2.928086` at
`mu = 40` with the singlet factorisation `1.5 + 6*(-0.238014) = 0.071916`
against `<S^2> = 0.071914`. `p^0` rises monotonically and `<S^2>` falls
monotonically in `mu` while the energy is **not** monotone; the largest single
step is `0.140` (ring) and `0.355` (torus) for `Delta mu = 2`, inside the
Lipschitz bound `0.5 Delta mu`. A QMC check on the torus (`mu = 1`, seed 181,
40 000 sweeps) gives `-0.21013 / -0.20339` against ED `-0.21112 / -0.20443`
for the two bond correlations, sign `+1`, loop acceptance `1.0000`.

Structural gaps: the sampler does not draw outcomes (they are inputs), there is
no multi-bond or bond-dependent `mu`, no continuous/multi-outcome POVM, no
`<S^2>` estimator, and no Carlo.rs adapter. `CsrGraph::square(2,2,true)`
collapses the double-periodic edges into one edge of weight 2 and is therefore
physically a four-ring; a faithful 2x2 torus must be built from eight unit
edges, which is what the new anchor does.

## Gutzwiller VMC for the half-filled Hubbard model

`qmc_rs::lattice::gutzwiller` samples the projected state
`prod_i [1 - (1-g) n_i^up n_i^down] |FS>` on a `CsrGraph`. `|FS>` is the
half-filled non-interacting Fermi sea of the hopping matrix; `g = 1` is the
bare Slater determinant and `g = 0` removes every double occupancy. Moves
hop one electron between sites of the same spin; the local energy uses the
determinant ratios of the hopping terms and `U N_double`.

```rust
use qmc_rs::prelude::*;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

let graph = CsrGraph::chain(4, false)?;
let model = GutzwillerHubbardModel::new(graph, 1.0, 4.0, 0.0, 0.5)?;
let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
let mut sampler = GutzwillerHubbardSampler::new(model, 8, &mut rng)?;
for _ in 0..2_000 {
    sampler.sweep(&mut rng);
}
let mut energy = 0.0;
for _ in 0..10_000 {
    sampler.sweep(&mut rng);
    energy += sampler.local_energy();
}
let variational = energy / 10_000.0;
```

The `GutzwillerHubbard` adapter reports `GutzwillerEnergy`,
`GutzwillerAcceptance`, `GutzwillerDoubleOccupancy`, and
`GutzwillerDensity`. Validated at `U = 0` (zero variance, exact
non-interacting energy) and against half-filled ED for the two-site dimer
and the four-site chain; the variational energy stays above the exact
ground state. Limitations: half filling only, and the sweep length is
randomized by one move to avoid a double-occupancy parity alias on dimers.

## Neural quantum states (RBM + stochastic reconfiguration)

`qmc_rs::lattice::nqs` provides a restricted Boltzmann machine wavefunction
for the ferromagnetic TFIM,

```text
psi(s) = exp(sum_i a_i s_i) prod_j 2 cosh(b_j + sum_i W_ji s_i),
```

sampled by single-spin Metropolis. Training uses the natural-gradient step
`theta <- theta - eta (S + lambda I)^-1 g`, with the quantum geometric
metric `S` and the energy gradient estimated on the same samples.

```rust
use qmc_rs::prelude::*;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

let graph = CsrGraph::chain(4, false)?;
let model = RbmTfimModel::new(graph, 1.0, 0.8, 4)?;
let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
let mut sampler = RbmTfimSampler::new(model, 8, &mut rng)?;
for _ in 0..250 {
    sampler.train_step(&mut rng, 400, 0.05, 1e-3)?;
}
let variational = sampler.exact_energy();
```

The `RbmTfim` adapter trains once at construction and then reports
`RbmEnergy`, `RbmAcceptance`, `RbmNearestNeighborZ`, and
`RbmAbsMagnetizationZ`. Validated against TFIM ED for the two-site dimer and
the four-site chain (the four-site variational energy is within `1e-4` of
ED); an untrained RBM is checked to stay above the ground state. The exact
energy enumeration makes the validation independent of Monte Carlo noise.
Limitations: real RBM and ferromagnetic TFIM only for the ground state.

`qmc_rs::lattice::nqs::tvmc` evolves a complex RBM in real time with the
Dirac–Frenkel variational principle,
`i S dtheta/dt = g`, `S_ij = <O_i^* O_j> - <O_i^*><O_j>`,
`g_i = <O_i^* E_L> - <O_i^*><E_L>`. Start from a trained real RBM, quench
the field, and call `step` at each time step.

```rust
let mut tvmc = TvmcTfimSampler::from_real(model_evolved, &sampler, 8, 0.01, &mut rng)?;
for _ in 0..100 {
    tvmc.step(&mut rng, 400, 1e-3)?; // dt = 0.01
}
let correlation = tvmc.measure_correlation_z(0, 1, 1_000, &mut rng);
```

The `TvmcTfim` adapter exposes the quench as a Carlo run: `h_initial` and
`h` set the preparation and evolution fields, `time_step` sets `dt`, and
each scheduler sweep is one t-VMC step. It reports `TvmcCorrelation` (the
trajectory average over the measurement sweeps) and `TvmcAcceptance`.

Validated on the two-site TFIM quench (`h: 0.5 -> 1.0`): `⟨sigma_z0
sigma_z1⟩(t)` at `t = 0.1, 0.3, 0.5, 0.8` matches exact time evolution
within `0.05`, and the adapter's trajectory average matches the exact time
average. The integrator is first-order Euler; higher-order integrators and
larger systems are the next steps.

## Resonant valence-bond trial wavefunction (VMC)

`qmc_rs::variational::wavefunction::valence_bond` adds the first
strongly-correlated lattice wavefunction to the variational family. The state
is a superposition over perfect matchings (dimer coverings) `C`,

```text
|C> = prod_(a,b) in C (|up_a dn_b> - |dn_a up_b>) / sqrt(2),
|psi> = sum_C f_C |C>,          f_C = exp(theta (L(C) - L_max)),
<s|psi> = 2^(-N/4) sum_{C compatible with s} f_C (-1)^{k_C(s)},
E_L(s) = sum_b J [ s_i s_j / 4 + psi(s^ij) / (2 psi(s)) ],
```

where `L(C)` counts long (non-nearest-neighbour) dimers, `k_C(s)` counts down
heads, and `theta` is the single variational parameter (`|theta| <= 20`).
The relative sign between coverings is physical: orienting every dimer `i < j`
puts the equal-weight four-site superposition in the `E = 0` excited state,
while the Marshall-consistent even-site -> odd-site (A -> B) orientation makes
the equal-weight nearest-neighbour RVB the exact four-site ground state.
Coverings are enumerated exactly by depth-first search (`MAX_COVERINGS = 200_000`,
`N <= 16`), so amplitudes and gradients are deterministic sums.

```rust
use qmc_rs::variational::wavefunction::{RvbSampler, RvbWavefunction};

let state = RvbWavefunction::ring(4)?;                    // nearest-neighbour RVB
let weighted = RvbWavefunction::ring_with_long_bonds(6, -2.0)?;
let mut sampler = RvbSampler::new(&weighted, 16, 0x5EED);
println!("{} {}", state.energy(), sampler.energy());
```

`RvbWavefunction::ring(n)` takes no parameters, `ring_with_long_bonds(n, theta)`
and `from_bonds(n, &[(i, j)])` build the weighted and arbitrary-bond variants,
and `RvbSampler` implements the `WaveFunction` / `WaveFunctionParams` seam so
the `BlockStats -> StochasticReconfiguration` pipeline works unchanged.

Validated: the two-site energy and correlation are exact; the four-site ring
gives `E = -2.000000000000` against ED `-2.000000000000` with
`|<RVB|ED>|^2 = 1` and `Z = 3.000000000000001`; the six-site ring gives
`E = -2.700000000000` against ED `-2.802775637732` (3.67 percent above,
`|<RVB|ED>|^2 = 0.9715`, per-bond deviation `0.0171`); normalisation agrees
with an independent covering-overlap algorithm to `1.5e-16` for `N = 2, 4, 6, 8`;
the variational bound holds at every tested `theta`; and the sampler
reproduces the six-site energy (`-2.699219 +- 0.002269`, `z = 0.34`) and two
configuration probabilities (`z = -0.11` and `-0.50`) with bitwise same-seed
reproducibility. Stochastic reconfiguration drives the four-site state from
`theta = +0.5` (`E = -0.577530811545`) to `theta = -10.405071`
(`E = -2.000000000000`) in 60 steps.

Limitations: exact covering enumeration costs `(N-1)!!` and caps the state at
`N <= 16` (practical `N <~ 10-12`); only the `S^z = 0` sector with real
amplitudes — no complex phases and no frustrated non-bipartite graphs; the RVB
state is not the exact ground state away from two and four sites (3.67 percent
gap on the six-site ring), and `theta` is deliberately not tuned to close that
gap; VMC only, with no DMC/GFMC projection and no checkpointing;
`HeisenbergGraph` lives in this module until a lattice Hamiltonian layer is
promoted.

## Finite-size scaling and zero-temperature extrapolation (F1-W5)

`qmc_rs::lattice::scaling` turns a family of finite-size QMC runs into a
critical point and its exponents:

```rust
use qmc_rs::lattice::scaling::{PowerLawFit, crossing_point, zero_temperature_extrapolation};

// U4(T) curves for two sizes -> pseudocritical coupling of that pair
let tc = crossing_point(&curve_l8, &curve_l16)?;
// gap(L) at the critical point -> (E_inf - E0) and the 1/L intercept
let extrapolation = zero_temperature_extrapolation(&gaps, &errors, ExtrapolationOrder::Quadratic)?;
// gap(L) = a L^{-1/nu} with a correction term
let fit = PowerLawFit::fit_corrected(&lengths, &gaps, &errors, 1.0)?;
let nu = fit.nu_from_gap_exponent();
```

The module provides `BinderCumulant` (with a delta-method error), `crossing_point`
and `crossing_series` for pseudocritical points, a weighted log-domain
Levenberg-Marquardt `PowerLawFit` (plain, plus a `1 + c x^{-omega}` correction),
`data_collapse` for scaling plots, and `zero_temperature_extrapolation` in
`1/L` (linear and quadratic).

Validated against the exact 1D transverse-field Ising gap
`Delta(L) = 4 sin(pi / (2 (2L + 1)))` for `L = 8 ... 64`: the corrected fit
returns **nu = 1.0008305 +- 0.0018234** (z = 0.46 against 1), the
optimizer-free straightness estimator `nu = 0.999645` (relative error
3.6e-4), and the plain power law deliberately gives an offset
`nu = 1.025514` (+2.6%), which is exactly what the test asserts. `L * Delta`
extrapolated quadratically in `1/L` reaches **3.141599521 +- 0.003836**
against `pi` (z = 0.002). Synthetic 2D Ising data collapses monotonically as
the size set grows (chi-square 2115 -> 762 -> 285) while a wrong `nu = 0.6`
inflates it 47x and a 1% `Tc` error inflates it 126x.

Limitations: `data_collapse` reports a residual, it does not fit
`(Tc, nu, beta/nu)`; its `chi2_per_point` is a relative diagnostic, not a
p-value, because the nearest-neighbour smoother correlates neighbouring
points.

## MPS trial wavefunction (tensor network, F4-W2)

`variational::wavefunction::tensor_network::MpsWavefunction` is an open-boundary
matrix-product-state ansatz for spin-1/2 Heisenberg graphs. Tensors are stored as
`(d_left, 2, d_right)` row-major arrays with physical index `0 = down`, `1 = up`;
bond dimensions are `min(D, 2^cut, 2^(N-cut))`, so small `D` truncates exactly where
the entanglement does.

```rust
use qmc_rs::variational::wavefunction::MpsWavefunction;

let mut mps = MpsWavefunction::random(n_sites, bond_dim, &mut rng);
let (e_local, grad) = mps.energy_and_gradient(&graph, &config);   // O(N D^2)
let sample = mps.sample_config(&mut rng);                          // |psi|^2, i.i.d.
```

- **Amplitude** `psi(s) = A_1^{s_1} A_2^{s_2} ... A_N^{s_N}` by a left-to-right sweep,
  `O(N D^2)`.
- **Local energy** `E_L(s) = sum_b J_b [ 1/4 s_i s_j + 1/2 psi(s^{ij})/psi(s) ]`, the same
  bond convention as the valence-bond ansatz; a node (`psi(s) = 0`) returns a
  `VariationalError` instead of silently returning 0.
- **Gradient** `d ln|psi| / dA_i[l,sigma,r] = delta(sigma, s_i) L_i[l] R_{i+1}[r] / psi(s)`
  from left/right environments, `O(N D^2)` per configuration with no heap allocation in
  the hot path (`MAX_BOND_DIM = 64`).
- **Sampling** is the exact sequential decomposition `p(s_1..s_N) = prod p(s_i | s_<i)`
  computed from the Gram recursion `G_i = sum_sigma A_sigma^dag G_{i+1} A_sigma`; draws are
  independent, so binning needs no autocorrelation correction.
- **Exact diagnostics** for `N <= 16`: `norm_squared`, `probabilities`, `exact_energy`,
  `exact_energy_and_variance` by enumerating all `2^N` configurations.
- It implements `WaveFunction` + `WaveFunctionParams`, so the existing
  `StochasticReconfiguration` and `VmcKernel` drive it unchanged; `MpsSampler`/`MpsWalker`
  wrap the sequential sampler for the walker loop.

### Validated numbers

| System | `D` | `E_MPS` | `E_ED` | gap |
|---|---|---|---|---|
| 4-site ring, `J = 1` | 4 | `-2.0000000000` | `-2.0000000000` | `4.4e-16` (variance `<= 1e-20`, fidelity 1) |
| 6-site chain (OBC) | 8 | `-2.493577133888` | `-2.493577133888` | `<= 1e-12` |
| 6-site chain (OBC) | 4 | `-2.492498384780` | `-2.493577133888` | `1.079e-3` |
| 4-site ring | 2 | `-1.650000000000` | `-2` | `3.5e-1` (Schmidt rank is 4, see below) |

- **`D = 2` cannot be exact on the 4-site ring**: the exact ground state has a Schmidt
  rank of **4** across the `2|2` cut, with singular values `0.8660254, 0.2886751 x3`
  (analytic: `-(A+B)/sqrt3 + (C+D+E+F)/(2 sqrt3)` reshaped gives `a+b, a-b, b, b` with
  `a = 1/sqrt3`, `b = 1/(2 sqrt3)`). The measured spectrum matches; the `D = 2` gap of
  `0.35` is the truncated-subspace gap, not an implementation error, and SR only closes
  part of it (`-1.674012`).
- **Gradient**: analytic environment derivative vs central differences (`h = 1e-6`) on
  20 random parameter sets — worst relative error `1.407e-7`.
- **VMC**: 200k samples (2000 walkers x 100 sweeps) reproduce the ansatz's own
  deterministic energy at `z = 0.27` (`D = 2`, 4-ring) and `z = 0.52` (`D = 4`,
  6-chain); the exact-state cases give `|E - ED| = 4.4e-16` and `2.2e-12`. Sampled
  histograms vs exact `|psi|^2` agree to `4.75e-4` (1e6 draws, 4-ring) and
  `1.15e-3` (200k draws, 6-chain), `max|z| < 1.8`.
- **SR** drives `D = 2` on the 4-site ring from `-0.169749` to `-1.674012`, always
  staying above the ED bound.

Limitations: open boundary only (a periodic graph is treated as a graph-level ring, not
a tensor-level PBC MPO); no `SU(2)` or `S^z` symmetry protection; real amplitudes only;
`from_amplitudes` is successive-SVD truncation, not a variational DMRG sweep;
`local_energy` errors at nodes instead of returning 0.

## Bose–Hubbard path-integral QMC (canonical and grand-canonical)

`qmc_rs::lattice::boson` implements the Bose–Hubbard model on the shared CSR
graph,

```text
H = -t sum_<ij> (b_i^dag b_j + h.c.) + U/2 sum_i n_i (n_i - 1)
    - mu sum_i n_i + V sum_<ij> w_ij n_i n_j,
```

in either the canonical or the grand-canonical ensemble, with a per-site
occupation cutoff; the nearest-neighbour density coupling `V` is supported
through `BoseHubbardModel::with_nearest_neighbor` and the `V` parameter. For
small truncated spaces the exact kernel `K = exp(-tau H)` is built densely
(dimension up to 512) and sampled as `Tr K^M` by a heat-bath sweep over the
periodic time slices. A single-slice Metropolis update freezes at fine
`tau` because the off-diagonal kernel entries are tiny, so the conditional
resampling is load-bearing. The energy uses the link estimator `(H K) / K`;
densities and pair correlations use the equal-time slice average.

```rust
use qmc_rs::prelude::*;

let mut params = Params::new();
params.set("beta", 2.0);
params.set("t", 1.0);
params.set("U", 3.0);
params.set("particles", 2);
params.set("max_occupation", 2);
params.set("slices", 4);
params.set("topology", "chain");
params.set("L", 2);
params.set("pbc", false);

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .run_one::<BosonPimc>(&params);
```

Observables: `BosonEnergy`, `BosonDensity`, `BosonDoubleOccupancy`,
`BosonAcceptance`, `BosonParticles`, `BosonSlices`, `BosonDeltaTau`.

Validated against exact diagonalization for the two-site canonical model,
the four-site hard-core chain, and the 2x2 square lattice (density,
nearest-neighbor density correlation, and energy).

The canonical ensemble is selected by `particles`. The grand-canonical
ensemble uses `BoseHubbardModel::grand_canonical` and the `BosonGrandPimc`
adapter (no `particles` parameter). Because the exact kernel conserves the
particle number, the sampler adds a global worldline shift so the path can
change sectors; this is the minimal grand-canonical ergodicity move, not yet
a worm. Observables: `BosonGrandEnergy`, `BosonGrandDensity`,
`BosonGrandParticles`, `BosonGrandDoubleOccupancy`, `BosonGrandAcceptance`,
`BosonGrandSlices`, `BosonGrandDeltaTau`. Validated against ED for the
two-site and four-site grand-canonical models.

Limitations: the dense kernel caps the dimension at 512.

### Continuous-time worldline Bose–Hubbard (`BosonWorm`)

`BoseWormSampler` and the `BosonWorm` adapter implement an
interaction-picture worldline expansion on a `CsrGraph`: hopping kinks live
at continuous imaginary times, so the cost scales with the number of kinks
rather than the dense Hilbert-space dimension. Moves are pair birth/death,
kink-time relocation, a grand-canonical base shift, and a head/tail
extended ensemble. Parameters: `beta`, `t`, `U`, `mu`, `max_occupation`,
`topology`/`L`/`pbc`. Observables: `BosonWormEnergy`, `BosonWormDensity`,
`BosonWormParticles`, `BosonWormDoubleOccupancy`, `BosonWormAverageSign`,
`BosonWormKinks`, the winding/superfluid columns
(`BosonWormWindingX`, `BosonWormWindingY`, `BosonWormWindingSquared`,
`BosonWormSuperfluidDensity`), and the move-acceptance columns including
`BosonWormCirculationAcceptance`.

Validated against `BoseHubbardModel::grand_canonical` ED for
`t=1, U=3, mu=0.5, N_max=2, beta=2`:

- two-site chain: density `0.8770(22)` vs `0.8748`, pair `0.6260(30)` vs
  `0.6234`, energy `-1.7794(62)` vs `-1.7826`;
- four-site chain: density `0.86678(18)` vs `0.86680`, energy
  `-4.6551(11)` vs `-4.6474`;
- `2x2` torus: density/pair/energy vs ED (dimension 81); the length-2
  periodic axes carry no integer winding, so the winding columns are NaN;
- `4x2` and `2x4` tori: `<W_x^2>` / `<W_y^2>` agree with an exact
  twisted-boundary diagonalization; circulation acceptance is non-zero;
- `4x4` torus: `<W_x> = <W_y> = 0` within error, `<W^2> > 0`, the
  helicity density is positive and equals the winding combination.

Winding needs periodic axes of length `>= 3`; length-2 directions are
flagged degenerate and contribute no integer winding. A plaquette
circulation move reconnects two kinks across a four-cycle, so the winding
sector is reachable; its ergodicity over the full winding sector is
empirical, not proved. The head/tail phase remains a reversible
extended-ensemble scaffold rather than a decorrelating worm. The
representation is spinless/single-flavour. Use it for closed-sector and
winding observables on chains and these small periodic lattices, not yet
as a production worm for frustrated graphs.

## Continuous-time impurity wormhole QMC

`qmc_rs::impurity` implements a generic retarded-interaction directed-loop
engine for one spin-1/2 impurity. Quadratic bosons are integrated out and
represented by two-time four-leg vertices. Diagonal updates sample
`(interaction, omega, tau, tau')`; directed loops convert diagonal and
spin-flip vertices and can traverse the nonlocal endpoint connection—the
wormhole move.

### Basis rotation for the Rabi model

To make the retarded-interaction matrix elements sign-free, the wormhole
solver samples in a **rotated basis** for the `rabi`/`rotated_impurity`
model: `σz_sampled = σx_physical`, `σx_sampled = -σz_physical`, `σy` fixed
(see `BasisTransform::rotated_rabi()`). The observable `MagnetizationSigmaZ`
reported by the wormhole is therefore the **physical ⟨σx⟩**, not ⟨σz⟩.

The occupation solver (`OccupationWorldlineQmc`) does **not** rotate: it
samples in the physical σz basis. Its `OccupationSigmaZ` is the physical
⟨σz⟩, and `OccupationSigmaX` is computed from the transfer matrix.

Direct observable comparison between the two solvers requires accounting
for this basis difference. See `tests/impurity/cross_solver.rs` for the
full convention reconciliation notes.

### Implemented impurity models

Set parameter `model` to:

- `jc` / `jaynes_cummings`;
- `rw_crw` / `weber`;
- `xxz`;
- `xyz`;
- `rabi` / `impurity` / `rotated_impurity`.

### Implemented bath proposals

Set parameter `bath` to:

- `single`;
- `powerlaw`;
- `tabulated`.

### Carlo.rs usage

```rust
use carlo_rs::RayonBackend;
use qmc_rs::prelude::*;

let mut params = Params::new();
params.set("model", "jc");
params.set("bath", "single");
params.set("beta", 8.0);
params.set("omega0", 1.0);
params.set("g", 0.35);
params.set("h_z", 0.4);

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .run_one::<ImpurityQmc>(&params);
```

A complete runnable example is in
[`examples/impurity_wormhole.rs`](examples/impurity_wormhole.rs).

## CT-INT fermionic impurity QMC

`qmc_rs::impurity::ctint` implements continuous-time interaction-expansion
QMC for the single-impurity Anderson model with a finite bath:

```text
H = eps_d (n_up + n_down) + U n_up n_down
  + sum_k eps_k n_k + sum_k V_k (d^dag c_k + c_k^dag d)
```

The expansion is in `U`; the weight is
`(-U)^n / n! det[G0(tau_i - tau_j)]^2` for a spin-symmetric bath. The sampled
order carries the sign `(-1)^n`, and the physical double occupancy is the
sign-corrected ratio stored in `CtiDoubleOccupancySigned / CtiAverageSign`.

```rust
use carlo_rs::RayonBackend;
use qmc_rs::prelude::*;

let mut params = Params::new();
params.set("beta", 1.0);
params.set("U", 0.5);
params.set("epsilon_d", -0.25);
params.set("bath_energies", "0.0");
params.set("bath_couplings", "0.25");
params.set("proposals_per_sweep", 16);

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .run_one::<CtiSiam>(&params);
```

Observables: `CtiAverageSign`, `CtiExpansionOrder`,
`CtiSignedExpansionOrder`, `CtiDoubleOccupancySigned`, `CtiAcceptance`, plus
the `CtiGreen` array on an eight-point midpoint grid. The Green's array is
sign-weighted; the physical `G(tau)` is the elementwise ratio
`CtiGreen / CtiAverageSign`.

Validated against exact diagonalization of the atomic limit and of a
one-bath-level model, including the impurity Green's function against its
exact spectral representation. Known limitations: the CT-INT sign problem
grows at low temperature / strong coupling (measure and report
`CtiAverageSign`); the determinant is recomputed per proposal (the production
follow-up is a Schur-complement / Sherman-Morrison inverse update).

## CT-AUX fermionic impurity QMC

`qmc_rs::impurity::ctaux` implements continuous-time auxiliary-field QMC for
the same single-impurity Anderson model. The interaction vertex is decomposed
with an auxiliary Ising spin; the configuration weight is
`det N_up^-1 det N_down^-1` with `N^-1 = e^V - G0 (e^V - 1)` and
`cosh(gamma) = 1 + U beta / (2K)`.

The expansion order is itself a physical estimator (Gull et al. 2011,
Eq. 86):

```text
K - <k> = beta U <n_up n_down - (n_up+n_down)/2>.
```

```rust
use carlo_rs::RayonBackend;
use qmc_rs::prelude::*;

let mut params = Params::new();
params.set("beta", 1.0);
params.set("U", 0.5);
params.set("epsilon_d", -0.25);
params.set("bath_energies", "0.0");
params.set("bath_couplings", "0.25");
params.set("proposals_per_sweep", 16);
// Optional; defaults to U * beta / 2.
params.set("K", 0.25);

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .run_one::<CauxSiam>(&params);
```

Observables: `CauxAverageSign`, `CauxExpansionOrder`,
`CauxInteractionEnergySigned`, `CauxAcceptance`, plus the `CauxGreen` array
on an eight-point midpoint grid. The Green's array is sign-weighted and uses
the paper convention `G(0^+) = 1 - <n>`; the physical `G(tau)` is
`CauxGreen / CauxAverageSign` (negate to compare with `-<T d d^dag>`).

Validated against exact diagonalization of the atomic limit and a
one-bath-level model, including the impurity Green's function. As with
CT-INT, the sign is monitored and must be reported; the auxiliary-field
parameter `K` is exposed for tuning.

## CT-HYB segment solver

`qmc_rs::impurity::cthyb` implements the hybridization expansion in the
segment representation. A configuration is a set of imaginary-time segments
on the up/down spin lines plus full-line flags for flavors without operator
insertions; the weight is

```text
det Delta_up det Delta_down exp(mu (L_up + L_down) - U O),
mu = -epsilon_d,
```

with the hybridization function of Gull et al. (2011), Eq. (91), using the
antiperiodic negative-time branch (entries with a negative
annihilation-minus-creation time carry a minus sign).
Updates are segment insert/remove, segment shift, and full/empty-line flips;
the determinant is recomputed per proposal.

```rust
use qmc_rs::prelude::*;

let mut params = Params::new();
params.set("beta", 4.0);
params.set("U", 2.0);
params.set("epsilon_d", -1.0);
params.set("bath_energies", "0.0");
params.set("bath_couplings", "0.5");

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .run_one::<CthybSiam>(&params);
```

Observables: `CthybAverageSign`, `CthybExpansionOrder`,
`CthybDensitySigned`, `CthybDoubleOccupancySigned`, `CthybAcceptance`, plus
the `CthybGreen` array on an eight-point midpoint grid. The array is
sign-weighted and uses the `G(tau) = -<T d(tau) d^dag(0)>` convention; the
physical `G(tau)` is `CthybGreen / CthybAverageSign`.

Updates are segment insert/remove (Gull Eq. 99 proposal, `beta l_max/(k+1)`),
antisegment (hole) insert/remove, endpoint shift with a fixed self-balancing
window, and the zero-order full/empty line flip; the determinant is
recomputed per proposal.

Validated against exact diagonalization of the atomic limit, a one-level
bath, a two-level bath, and single-level baths with the level energy offset
from the chemical potential (density, double occupancy and the full
Green's function); same-seed runs are bitwise reproducible, including the
`CthybGreen` array. Setting `infinite_u` to `true` imposes the
`U -> infinity` constraint by rejecting every up/down overlap (a full line is
also forbidden while the other flavor is occupied); the density then matches
a large-`U` ED reference and the double occupancy vanishes exactly.

The antiperiodic hybridisation kernel is load-bearing in two ways. First,
entries with an annihilation-minus-creation time on a negative (or odd
`beta`) sheet carry a minus sign; without it the multi-segment determinant
is trivial and the finite-bath sector is biased. Second, the magnitude on
the positive sheet is `V^2 (1 - n_p)` — the two sheets swap `n_p` and
`1 - n_p`, so a bath level exactly at the chemical potential (where they
coincide) cannot distinguish them, while an off-centre level can; the sign
was wrong before this change and made asymmetric baths disagree with ED.

The impurity Green's function is measured by two exact, disjoint pieces:

- an **operator-insertion** term that adds `d^dag(0) d(tau)` to the local
  operator set for every grid time, recomputes the resulting occupation
  pattern from the alternating creator/annihilator sequence and accumulates
  the local-trace ratio `exp(mu dL - U dO)` (the pair carries no
  hybridisation line, Gull Eq. 101-102). Every Green's-function diagram
  whose base configuration (the diagram minus the pair) is itself a valid
  operator set is generated exactly once this way, including the zero-order
  empty- and full-line contributions;
- the connected Gull (2011) Eq. (104) term `-M_ji/(beta dtau)` restricted to
  the operator pairs whose removal does *not* leave an alternating sequence,
  i.e. all pairs except the diagonal and the cyclic neighbour, which the
  insertion term already covers.

The estimator is not partial any more; the previous ignore-marked test is
replaced by `green_function_matches_ed` (max `|G - G_ED| <= 0.012`) plus an
asymmetric-bath variant. Residual limitations are stated in
[`VALIDATION.md`](VALIDATION.md): single-orbital SIAM only, a finite bath
(the expansion is truncated by the bath rank), and a small estimator
systematic tilt of at most `0.012` on the eight-point grid.

#### The wrapping segment and the hybridization-order identity (Phase H)

`-<H_hyb> = 2<k>/beta` is the identity Gull et al. (2011) Eq. (108) states, with
one convention to keep straight: our `k` counts *pairs* of hybridisation
vertices (each segment is one `d^dag d` and one `d d^dag`, so it carries `V^2`),
whereas the review counts vertices.  Expanding `Z(lambda) = sum_k lambda^{2k}
Z_k` gives `lambda d ln Z/d lambda = 2<k> = -beta <H_hyb>`, so the factor of two
is the pair convention, not a fudge.

That identity was violated by up to 8 % in the sampler.  `occupation_from`
returned the remaining occupancy for the segment containing `time`, but for a
segment that wraps past `beta` it worked from the split interval list
`(start, beta), (0, end - beta)` and therefore truncated at `beta`.  Since the
same helper supplies `length_max` for both `insert_antisegment` and
`remove_antisegment`, a wrapping gap could be filled but never re-opened: a
one-way transition that changes no sign.  The chain over-sampled boundary
configurations, pushing the order distribution low (-4.8 % at `beta = 4,
V = 0.5`) and the particle-hole symmetric density above one (+4.1 % per spin at
`beta = 4, V = 1.0`, double occupancy +10 %).

The fix is one function, computed on the segment list with `rem_euclid`.  After
it, `2<k>/beta` agrees with `-<H_hyb>` to 0.2-0.8 % across `beta = 2/4` and
`V = 0.2/0.5/1.0`, the `beta = 4, V = 1.0` density lands on `0.4999` against
`0.5`, and the strong-coupling order anchor (`average_order_matches_ed_at_strong_coupling`)
is un-ignored with the measured deviation `|dev| <= 0.0032` where it used to be
`0.5466`.

The cause was pinned by exclusion rather than by guessing: the kernel is not
responsible (both mirror branches give the same `+-V^2/2` for the symmetric
bath), `weight()` is not responsible (an independent reimplementation with
algebraic-complement determinants matches every configuration to 0), and the
decisive test is mask invariance -- `{insert, remove, shift, flip}` reproduces
the exact `<k>` to 0.9 %, while adding the two anti-segment moves drops it by
4.8 %.  A carve/add round-trip audit (3923 random configurations, pattern,
weight and segment count all restored) cleared the set algebra, and the
`occupation_from` truncation was the only remaining candidate.

Two limits stay on the record.  At `beta = 8` two equally balanced mixtures
differ by 2 % with error bars of 0.0006, so that point is mixing-limited and its
0.4-0.6 % agreement is not claimed as accuracy.  For a strongly asymmetric
kernel (`beta = 6, epsilon_b = 0.3, U = 3`) there is a ~1 % residual that has not
been separated from the kernel-convention error; the mirror/hole branch is still
far better than the pre-`9479210` kernel (+4 % vs +85 % in double occupancy) and
must not be reverted.

### Gull et al. (2011) conformance (Phase H)

The solver is checked clause by clause against the review, and the four
validation gaps that the paper's own benchmarks expose are now covered by
tests rather than by assertion:

| Gull clause | check | result |
|---|---|---|
| Eq. (91) antiperiodic kernel, both branches | `tests/impurity_delta_audit.rs` at `U = 0` and `U = 2` | the mirror branch would lower the density by `3.3%`; it is pinned |
| Eq. (95) local weight `s exp(mu L - U O)` | segment/antisegment/full-line sectors | exact; `antisegment_sector_and_full_line_are_sampled` covers every sector |
| Eqs. (97)-(100) insert/remove/shift | proposal and acceptance ratios | exact inverses; `beta l_max/(k+1)` and its reciprocal |
| Eq. (104) connected Green's function | `green_estimator_converges_with_the_measurement_grid` | same chain, two grids |
| Eq. (105) `delta-tilde` sign on `beta` wrap | `reduce_time` | `(-1)^wraps` |
| Eq. (108) `E_kin = <k>/beta` | `average_order_estimates_the_hybridization_energy` | see below |

Thermal observables against exact diagonalisation of the same finite bath
(`U = 2`, `epsilon_d = -1`, bath `(0, 0.5)`, 30 000 sweeps):

| `beta` | `<n>` MC | `<n>` ED | `<n_up n_down>` MC | `<n_up n_down>` ED | sign |
|---|---|---|---|---|---|
| 2 | `1.00013` | `1.00000` | `0.09604` | `0.09692` | `1.000000000000` |
| 4 | `1.00562` | `1.00000` | `0.09825` | `0.09752` | `1.000000000000` |
| 8 | `1.01548` | `1.00000` | `0.13175` | `0.12739` | `1.000000000000` |

`beta` independence is therefore real up to `0.03`/`0.02`, and the sign is
exactly one for a single-orbital SIAM whose hybridisation commutes with the
local part (12 chains, `|sign - 1| < 1e-12`), which is the discriminating
statement the paper's sign discussion makes.

The measurement grid does not change the answer: on the same chain with
`beta/32` and `beta/64` grids whose coarse nodes are a subset of the fine
ones, `max |G - G_ED| = 0.016262` on both. That is the expected behaviour of
an expansion with no Trotter error -- the residual is the known estimator
tilt, not a discretisation, and refining the histogram binning does not
improve it.

Eq. (108) is the one place where the implementation deviates, and it is
recorded rather than hidden: at `V = 0.2` the identity holds
(`2<k>/beta = 0.081017 +- 0.001421` against `-<H_hyb> = 0.081418`, `0.5%`),
but at `V = 0.5` the estimator is low by `4.58%` (`14 sigma`, three
independent chains, defect scaling as `V^2`). The particle-hole symmetric
density drifts up by `+1.5%` at `beta = 8` in the same direction, so the two
are consistent with an under-weighted high-order sector. The root cause is
not located; `average_order_matches_ed_at_strong_coupling` keeps the full
numerical record behind `#[ignore]` instead of widening a tolerance.

Structural gaps, unchanged and explicit: general interactions of Sec. V.C
(matrix trace and block diagonalisation; the multi-orbital solver is
density-density only), Krylov propagation, incremental determinant ratios of
Sec. X.A (a performance change that would alter the RNG stream and break the
bitwise-fingerprint tests), worm sampling, Wang-Landau, and vertex functions.


## DMFT self-consistency on the Bethe lattice

`qmc_rs::impurity::fermionic::dmft` turns the impurity solvers into a
single-site dynamical mean-field loop. The lattice is the
infinite-coordination Bethe lattice, so the self-consistency is the local
hybridisation relation

```text
G0^-1(i w_n) = i w_n + mu - Delta(i w_n),
Delta(i w_n) = (W^2 / 4) G_loc(i w_n),
```

with half-bandwidth `W` and the closed-form Hilbert transform
`g(z) = 2/(z + sqrt(z^2 - W^2))` of the semi-circular density of states.

The module supplies the Matsubara grid (`MatsubaraGrid`), the Bethe lattice
(`BetheLattice::{density_of_states, hilbert_transform, noninteracting_green,
noninteracting_hybridization}`), `green_to_matsubara` (with the `1/(i w_n)`
tail subtracted), the `TabulatedGreen` hybridisation table, an
`ImpuritySolver` trait, and three solvers: the exact `HubbardAtomSolver`, the
weak-coupling `SecondOrderSolver` (second-order self-energy, optional
Hartree), and the CT-INT `CtiDmftSolver`. `solve` runs the loop with linear
mixing and stops at `max_n |dG_loc| < tolerance`; a loop that exhausts its
iterations returns `converged = false` with the residual history instead of
an error.

```rust
use qmc_rs::impurity::fermionic::dmft::{solve, DmftConfig, SecondOrderSolver};

let config = DmftConfig::new(4.0, 1.0, 2.0, 1.0)?.half_filling().with_grid(256);
let mut solver = SecondOrderSolver::new(512)?;
let report = solve(&config, &mut solver)?;
assert!(report.converged);
let n = report.occupancy;
let g_loc = report.local_green_function();
```

Validated: at `U = 0` the fixed point is exact (`residual = 8.431e-13`,
`max |G_loc - g_bethe| = 2.329e-13`); in the atomic limit the propagator and
self-energy match the Hubbard atom (`|G_loc - G_atomic| = 8.26e-14`,
`|Sigma - Sigma_atomic| = 3.03e-12`, `n = 0.500000000`); the second-order
self-energy deviates from the exact one by `7.689e-5` at `U = 0.5`,
`n_tau = 512` and `1.796e-5` at `n_tau = 1024`, and the same factor-four
reduction appears at `U = 1` (`4.004e-4 -> 9.349e-5`), confirming the
expected `O(h^2)`; the Hilbert transform matches numerical convolution to
`7.2e-15`; the Matsubara round trip closes to `1.0e-7` and the sum rules
`G(0^-) = n`, `G(beta^-) = -n` hold. The converged fixed point is independent
of the mixing (`4.7e-14` between `alpha = 0.5` and `1`), with a monotone
residual envelope for `alpha = 0.3, 0.5, 1.0`.

Limitations: Bethe lattice only (no arbitrary density of states), single
orbital and paramagnetic; `SecondOrderSolver` is a validation tool, reliable
only for `U/t <~ 1`; `CtiDmftSolver` replaces the high-frequency tail of the
CT-INT self-energy by the Hartree `U <n>`, and its `beta = 4, U = 2`
benchmark has average sign `0.0045` — that corner is not usable.

## Dressed second-order impurity solver

`qmc_rs::impurity::fermionic::dressed_second_order` is the second-order
(GW-like) truncation of the inchworm hierarchy: the self-energy is the
second-order diagram evaluated with the **dressed** propagator and iterated
together with the Dyson equation,

```text
Sigma^(1) = U <n>                          (Hartree, instantaneous)
Sigma^(2)(tau) = U^2 G(tau)^2 G(beta - tau) = -U^2 G(tau)^2 G(-tau),
G = G0 + G0 (Sigma^(1) + Sigma^(2)) G,
```

so it is a self-consistent second-order (GW-style) solver rather than a
converged inchworm. The segment-by-segment advance now exists in
`impurity::fermionic::inchworm` (next section); what remains missing here is
the higher-order vertex content beyond the ring/ladder family. The antiperiodic
imaginary-time Dyson equation is solved by a Neumann series on the midpoint
grid `tau_j = (j + 1/2) beta / N`, each iteration costing `O(N^2)`. The
equal-time kernel is the exact diagonal limit `K0[j][j] = <n> - 1/2`, and the
second-order diagonal is `-U^2 <n>(<n>-1)(2<n>-1)/2`. The frequency-space
product is deliberately avoided: its measured leakage at `N = 64, U = 1` is
`0.245`.

```rust
use qmc_rs::impurity::fermionic::dressed_second_order::{
    equal_time_density, DressedSecondOrderConfig, DressedSecondOrderSolver,
};

let config = DressedSecondOrderConfig {
    slices: 512,
    self_consistent: true,
    ..DressedSecondOrderConfig::default()
};
let solver = DressedSecondOrderSolver::new(hybridization, 0.5, config)?;
let solution = solver.solve()?;
let g = solution.green_function();
let n = equal_time_density(g);
```

Validated against exact diagonalization of the same finite bath: at `U = 0`
the bare propagator is reproduced pointwise to `5.6e-17`; the bare second-order
self-energy equals the analytic convolution `-U^2 G0^2 G0(-tau)` to `1e-12`;
`U = 0.05` dressed vs bare moves by `2.0e-4`. The truncation error against ED
on the symmetric SIAM (`eps_d = -U/2`, bath `[(-0.5, 0.6), (0.5, 0.6)]`,
`beta = 1`, 128 slices, eight `tau` points) is `5.05e-6` (`U = 0.25`),
`4.15e-5` (`U = 0.5`) and `5.65e-4` (`U = 1`), monotone in `U`; at `U = 0.25`
the 256-slice relative error is `6.36e-6`, the same figure the independent
inchworm solver reaches, and the two implementations agree in `Sigma` to
`1.9e-12`. **The pre-fix numbers were an order of magnitude larger because the
self-energy carried the wrong sign** (`+U^2 G^2 G(-tau)` instead of
`-U^2 G^2 G(-tau)`, and `+0.5 U^2` on the kernel diagonal instead of
`-0.5 U^2`); ED arbitrates with `6.4e-6` against `2.8e-3` for the old sign.
CT-INT is no longer the pass criterion: at `U = 0.5` its own statistical floor
is about `2e-3`, larger than the truncation error, so its numbers are
informational (`max |dG| = 1.98e-3`, `max z = 1.69`, `n = 0.499998`, mean
sign `0.725`, mean order `0.214`).

Limitations: second-order truncation only; reliable roughly for
`U/(pi Delta_bath) <~ 1` and `beta U <~ 10`; strong coupling misses the
Kondo and atomic regimes; the iteration can fail to converge (the solution
then reports `converged = false`); no real-frequency output.

## Imaginary-time inchworm (NCA level, F2-W1)

`qmc_rs::impurity::fermionic::inchworm` is the segment-by-segment advance of
the hybridization expansion: the bath is summed exactly into `G0`, so the
interaction enters only as an expansion parameter and the `U = 0` limit is
structurally exact. The solver seeds the second-order self-energy

```text
Sigma^(2)(tau) = U^2 G(tau)^2 G(-tau)
```

and, for every additional rung, convolves one particle-hole bubble
`Pi(tau) = G(tau) G(-tau)`; the default `max_rungs = 4` therefore resums the
ring/ladder family through `O(U^8)`. The advance computes the self-energy on
the determined interval `[0, tau_w]` only (a restricted propagator), raises
the rung ceiling with the window, `1 + floor((max_rungs - 1) w / W)`, and
uses the current best estimate in the undetermined region (the deterministic
`F_inch`), closing the circle to `1e-10`. The mechanism is observable through
`advance()`: for `N = 128` the windows `16..128` give rung ceilings
`1,1,2,2,2,3,3,4` and `10,12,14,16,17,19,20,21` real Neumann terms in the
restricted Dyson equation.

```rust
use qmc_rs::impurity::fermionic::inchworm::{InchwormConfig, InchwormSolver};
```

Validated against a finite-bath exact diagonalisation (six bath orbitals, 64
states, `eps_d = -U/2`, bath `[(-0.5, 0.6), (0.5, 0.6)]`). At `U = 0` the
Green's function is exact to `2.8e-15` (`n = 0.5000000394`). At weak coupling
(`U = 0.5`, `beta = 1`, four rungs) it matches CT-INT to `z <= 1.83`
(`max |dG| / max |G| = 5.5e-3`, CT-INT sign `0.7310`, order `0.203`) and
`n = 0.50004` against `0.50062(363)`. At intermediate coupling (`U = 1`,
`beta = 2`) the relative Green's-function error is `3.8e-2` against CT-HYB,
with `n = 0.50026` against `0.49946(439)` (`z = 0.18`); that residual is the
truncation, not the discretisation, since doubling the slice count eight
times (`32 -> 256`) moves the error only from `3.96e-2` to `3.83e-2`. Going
from one to four rungs changes the self-energy by `16.3%` but the propagator
by only `1.8e-4`, so the rung resummation is not yet converged enough to
claim an order-by-order bound; only the slice refinement is monotone.

An optional one-crossing (OCA) channel exists
(`InchwormConfig::oca`, off by default). It replaces exactly one bubble in
the ladder chain by the crossed bubble `Pi_x(tau) = G(tau) G(tau)`; at half
filling `Pi_x = -Pi_ph`, so the single-crossing `U^3` term cancels 99.85% of
the ladder bubble (the `96.2%` quoted here before the Phase H equal-time fix was
wrong: the bubble diagonals were built from `G(0^+)^2` instead of the one-sided
`G(0^+)G(0^-)` and the cell-averaged crossed bubble). Measured honestly: the channel does **not** improve the
Green's function (`3.833e-2 -> 3.839e-2` relative error at `U = 1`,
`beta = 2`), which is why it stays off by default, but it does fix the local
moment — the double occupancy moves from NCA `0.20466` to OCA `0.19090`
against `0.19013` (exact diagonalisation) and `0.18823(219)` (CT-HYB), i.e.
`z = 7.50 -> 1.22`. The double-occupancy estimator itself is available in
both modes, `InchwormSolution::double_occupancy()`, from
`U (<n>^2 - <n_up n_down>) = int_0^beta dtau Sigma_c(-tau) G(tau)`, which is
exact as `U -> 0` where it returns `<n>^2`.

Limitations: **NCA level by default** — the OCA channel above is a
single-crossing sum, not a pseudoparticle resummation, and the multi-crossing
diagrams are not implemented; the sum is over ring/ladder diagrams rather
than the full hybridization expansion; the double-occupancy estimator is
validated only for the half-filled single-orbital model; the segment advance
is deterministic (no worm sampling of the undetermined region); imaginary
time only.

### Chen, Cohen & Reichman (2017) conformance (Phase H)

`docs/ref/md/monte-carlo/Chen - 2017 - Inchworm Monte Carlo I Theory and algorithms.md`
is the source for the time organisation. The restricted propagator of Sec. II.3
is `extended_kernel` with its three branches (both rungs inside the determined
region, one, none); the proper-diagram criterion of Sec. III.C is
`is_inchworm_proper` (`max(vertices) >= split`, the single-cluster degeneration
of the crossing rule); Eqs. (40)/(41) are `restricted_dyson` and
`ladder_self_energy`/`oca_self_energy`, and Eq. (38) is the equal-time row of
`dressed_kernel` (`<n> - 1/2`).

Two real defects were found by this audit and fixed. The bubble kernels used
`G(0^+)^2` on their diagonal, but the physics is the one-sided pair
`Pi_ph(0) = G(0^+) G(0^-) = n(n-1)` (continuous, `-0.25` at half filling) and the
cell average `Pi_x(0) = ((n-1)^2 + n^2)/2` (a jump, `+0.25` at half filling).
With the equal-time diagonals the one-crossing channel cancels `99.85%` of the
spurious third-order ladder bubble instead of `96.2%`. The advance window count is
now capped at `slices / MINIMUM_SLICES`, so a small grid reports every window as
strictly growing instead of repeating an endpoint. The measurements quoted in the
section above were taken before this fix.

The paper prints no tables, so the literature side is recorded as
"figures only". Local anchors: free impurity `max |G - G0| < 1e-13` and
`n = 0.247871040` against `0.247870889`; resonant two-level model,
`V = 0.8`, `beta = 4`: eigenvalues `+-V` with weight `1/2` to `1e-13` and
`n = 0.500000277`; `U = 1`, `beta = 2` symmetric SIAM: relative Green's-function
error `3.764e-3` (default, one rung), `1.330e-2` (four-rung ladder),
`5.128e-3` (four-rung OCA) against exact diagonalisation. The error does *not*
fall with the rung count, because what is truncated is the ladder family, not the
diagram order the paper counts; that is stated in the module docs and is why the
default stays at one rung. Not reachable from this module: the real-time/Keldysh
version of Eqs. (2), (6)-(16) (this sampler is imaginary time only), the
per-diagram enumeration of `Q'_m` with an explicit update kernel `K(s',s)`, the
`i^m` weight of Eq. (35), and any error bar (the solver is deterministic).


## Multi-orbital CT-HYB (density–density interactions, F2-W4)

`impurity::fermionic::multiorbital` extends the segment picture of
[`cthyb`](src/impurity/fermionic/cthyb.rs) to several orbitals with a
density–density interaction,

```text
H_int = sum_m U_m n_{m,up} n_{m,down} + sum_{m<m'} U_{mm'} n_m n_{m'},
```

which commutes with the occupancy, so each flavour keeps its segment list and
the local weight is the product of (i) the intra-orbital pairs on the same
flavour and (ii) the inter-orbital overlap length between every pair of
orbitals. The hybridization matrix `Delta_m(tau)` is diagonal in the orbital
index, each orbital carrying its own `Vec<BathLevel>`.

```rust
use qmc_rs::impurity::fermionic::{BathLevel, MultiOrbitalCthyb, MultiOrbitalSiam};

let model = MultiOrbitalSiam::new(
    vec![-0.5, -0.25],                                  // epsilon per orbital
    vec![vec![1.5, 1.0], vec![1.0, 1.2]],               // U_mm and U_mm'
    vec![vec![BathLevel::new(0.30, 0.45).unwrap(),
              BathLevel::new(-0.50, 0.30).unwrap()],
         vec![BathLevel::new(0.15, 0.40).unwrap()]],
    2.0,                                                // beta
).unwrap();
let mut solver = MultiOrbitalCthyb::new(model, 128).unwrap();
```

Two-orbital benchmark (`beta = 2`, `epsilon = [-0.5, -0.25]`,
`U_m = [1.5, 1.2]`, `U' = 1.0`, bath `[(0.30, 0.45), (-0.50, 0.30)]` and
`[(0.15, 0.40)]`) against exact diagonalisation of the 10 spin-orbitals
(`2^10 = 1024` states): `n_0 = 0.68651(416)` vs `0.68997`, `D_0 = 0.05142(109)`
vs `0.04913`, `n_1 = 0.51235(451)` vs `0.50311`, `D_1 = 0.02899` vs `0.02907`,
`<n_0 n_1> = 0.23717(283)` vs `0.23424`, average sign `1.000000`.

The solver is exact in three independent ways at the fixed point of the
expansion: the atomic limit reproduces the Fock trace to `2e-16`, hand-built
configuration weights to `1e-12`, the non-interacting `G_0` to `1e-10`, and
one orbital degenerates to `SiamModel` to `1e-12`.

**Kernel branch.** The first implementation inherited a mirrored hybridization
kernel from `cthyb`: it evaluated `Delta(+tau)` instead of `Delta(-tau)`, which
is invisible for a particle–hole symmetric bath but biased the density low by up
to 3.3 % for `epsilon_b != 0`. The fixed kernel is
`M(t) = V^2 (1 - n_p) exp(-eps_p (beta - t))` on `0 < t < beta`; both solvers
now agree with ED at `|z| <= 1` at `U = 0` and `U = 2`
(`tests/impurity_delta_audit.rs`). The remaining known limitation is the Green
estimator's `~1.9e-2` tilt in the last `tau -> beta` bin for asymmetric baths,
documented in `VALIDATION.md`.


## General (Kanamori) interactions for the multi-orbital solver (F2-W3)

`impurity::fermionic::interaction` adds the Kanamori parameterisation of the
two-body interaction on top of the density–density segment solver,

```text
H_int = U sum_m n_{m,up} n_{m,down}
      + U' sum_{m<m'} n_m n_{m'}
      - J_H sum_{m<m'} ( Sz_m Sz_{m'} ) + ...
      + J_pair sum_{m != m'} ( pair hopping ),
U' = U - 2 J_H,   J_pair = J_H.
```

```rust
use qmc_rs::impurity::fermionic::{BathLevel, KanamoriInteraction, MultiOrbitalCthyb, MultiOrbitalSiam};

let interaction = KanamoriInteraction::new(2.0, 1.6, 0.2, 0.2)?;
let mut model = MultiOrbitalSiam::new(
    vec![-0.5, -0.25],
    vec![vec![1.5, 1.0], vec![1.0, 1.2]],
    vec![vec![BathLevel::new(0.30, 0.45)], vec![BathLevel::new(0.15, 0.40)]],
    2.0,
)?;
model = model.with_interaction(interaction)?;
```

The segment weight is unchanged in form — only the flavour-pair coupling table
becomes `W_{m sigma, m' sigma'}` instead of the two-value `(U, U')` rule, so the
same move set and the same `MultiOrbitalCthyb` sampler are used. **Validated**
against a 256-dimensional Fock ED (two orbitals plus one bath level per orbital)
at U=0 (single-particle limit) and at three Kanamori points:

| quantity | MC ± err | ED | z |
|---|---|---|---|
| density[0] | 1.742774 ± 0.003156 | 1.743916 | −0.36 |
| density[1] | 1.816793 ± 0.002798 | 1.813085 | +1.33 |
| double[0] | 0.758522 ± 0.002910 | 0.760311 | −0.61 |
| n[0up]n[1up] | 0.794786 ± 0.002731 | 0.790467 | +1.58 |
| n[0up]n[1dn] | 0.791018 ± 0.003717 | 0.790467 | +0.15 |

Worst |z| over the three interacting points (U=2/J=0.2, U=4/J=0.4, U=3/J=0.75)
is **1.37 / 1.71 / 2.22**. The atomic limit matches an independent Fock trace
bit for bit, and `MultiOrbitalSiam` without `with_interaction` is bit-identical
to the previous density–density solver (its eight tests still pass).

**Limitation.** Only the part of Kanamori that is diagonal in the occupancy is
implemented — density–density, the intra-orbital double occupancy and the
`Sz Sz` exchange. Spin-flip and pair-hopping terms are *refused* by
`with_interaction` (`InvalidParameter`, field `j_hund`, naming both operators)
rather than silently dropped; a matrix/Krylov algorithm (Gull 2011 §V C) is the
named follow-up.

#### Gull et al. (2011) Kanamori conformance (Phase H)

`docs/ref/md/monte-carlo/Gull 等 - 2011 - Continuous-time monte carlo methods for quantum impurity models.md`
Sec. V.A-V.C is the reference for `impurity::fermionic::interaction`.

| Paper clause | Implementation | Verdict |
| --- | --- | --- |
| Eq. (10) `U n_up n_dn`, Eq. (12) `U' n_a n_b`, Eq. (13) `-J m m'` sums | `KanamoriInteraction::new(u, u_prime, j_hund, j_pair)`, `has_non_diagonal()` | density-diagonal part exact |
| Eq. (13) `m != m'` exchange and pair hopping | `multiorbital.rs` rejects them and records `dropped_terms` | **not implemented**, counted truthfully |
| Sec. V.C matrix-trace / block-diagonalised interaction | -- | not implemented |
| Atomic limit `Z = sum over Fock states` | `kanamori_low_temperature.rs` enumerates the Fock space | `2.414329153914181e6` (beta = 8), `3.643910387900665e14` (beta = 20) to `1e-10` |

One real defect was fixed: the guard was `orbitals > 1 || non_diagonal`, so a
single-orbital `j_hund > 0` construction was refused while claiming that two
exchange terms were dropped -- for one orbital the `m != m'` sums are empty and
the operator is identically zero. The guard is now
`orbitals > 1 && interaction.has_non_diagonal()`, so `J = 0.5` on one orbital
builds with no dropped terms.

The truncation error of the density-density projection is measured, not
asserted away (ED, projected vs full Hamiltonian, occupancy bias):

| parameters | beta = 4 | beta = 8 | beta = 20 |
| --- | --- | --- | --- |
| `U = 2, J = 0.3` | `0.022010` | `0.020022` | `0.015209` |
| `U = 4, J = 0.7` | `0.050199` | `0.055401` | `0.047790` |
| `U = 2, J = 0` (control) | `0` | `0` | `0` |

So the 1.5-5 % bias is the projection, not the sampler, and `dropped_terms` is
informational only. Monte Carlo against the 256-dimensional ED: at `beta = 4`
all three parameter points pass with worst `|z| = 3.25`; for three orbitals all
ten observables stay at `|z| <= 2.22`. At `beta = 8` the densities are
`+1.8 %/+2.3 %` inside the 3 % band while the coincidence correlators read
`+9.5 %/-6.3 %`, and the two-orbital `beta = 20` density is `+4.2 %`; both are
printed only and are reproduced as
`#[ignore] low_temperature_double_occupancy_bias`.

## Constrained-phase AFQMC: phase constraint and diagnostics (F3-W3, partial)

`AfqmcSampler` now takes a `Constraint::{Path, Phase}` switch. `Path` is the
historical constrained-path sampler and is bit-frozen: an 18-value `u64`
fingerprint test pins it to the pre-rewrite implementation of `9c47c13`.
`Phase` adds complex weights with the standard CPMC importance sampling — a
charge-channel Hirsch–Hubbard–Stratonovich field with `gamma = sqrt(dt * U)`,
walker weight `R = e^{-|phi|^2/2} O(phi)/O(0)`, acceptance `max(0, Re R)`, and a
gauge rotation `Phi <- e^{-i arg O/(N_up+N_down)} Phi` that makes each walker's
overlap real and positive (all mixed estimators are ratios of overlaps, so the
gauge cancels). The analytic derivatives `d ln O / d phi_j = i gamma X_jj` and
`d^2 ln O / d phi_k d phi_j = gamma^2 X_jk X_kj - delta_jk gamma^2 X_jj` are
public as `log_overlap`, `log_overlap_gradient` and `log_overlap_curvature`.

Diagnostics that are part of the contract: `mean_cos_phase()` (the average
`cos` of the per-slice phase), effective sample size, and `path_acceptance()`.
Measured on a half-filled six-site ring at `U = 1` (`dt = 0.05`, 400 walkers):
`Path` gives `E/site = -1.3503173 +- 0.0001059` against ED `-1.350193049`
(`z = -1.17`); `Phase` gives `-1.3485902 +- 0.0000641` (`z = +25`, i.e. a
`0.12 %` constraint bias that needs about `69x` the samples to resolve at
`3 sigma`) with `mean_cos_phase = 0.92746`.

The phase factor is quantitative, not a numerical artifact: on the four-site
ring `1 - <cos dtheta> = 0.02486, 0.04896, 0.09604, 0.18183` at `U = 0.5, 1, 2,
4`, i.e. `1 - cos ~ dt * U`, and halving `dt` at `U = 2` halves it exactly
(`0.094150 -> 0.048512`). That is the physical per-slice weight loss, so the
combined factor over the projection is `exp(-U tau / 2)` regardless of `dt`.
The phase is stable along the projection (`0.90282` at `tau = 5` through
`0.87304` at `tau = 75`).

Limitations, measured rather than assumed. The four-site `U = 2` ring does
**not** reach `|z| < 3`: `Path` sits `+0.020042` above ED (`z = +41.3`) and
`Phase` `+0.115344` above (`z = +200`), both with the *upper-bound* sign and
independent of `dt` (`0.05` vs `0.025` differ by `6e-5`) and of the projection
window — this is the intrinsic constrained-path/constrained-phase bias, not
statistics or Trotter error. The mixed two-body estimator keeps its bias
(`<n_0 n_1>` is `+500 sigma` on `Path`); the back-propagated pure estimator
added in Phase G removes most of it (next subsection). The phase constraint discards walkers: about 45 % of
the four-site `U = 2` slices are dropped by `cos <= 0`, and the survival rate is
asserted in the tests. The usable criterion is `dt * U <~ 1` (equivalently a
long-run `mean_cos_phase > 0.5`), not a fixed `U`; on a doped four-site ring
with three electrons the phase stays above `0.89` up to `U = 4`, so the
precision there is limited by the constraint bias instead.

Two pre-existing bugs were fixed on the way: walkers never renormalised their
determinants, so `tau >~ 30` overflowed `f64` and every move was silently
rejected as sign-changing; and the test-side Jordan–Wigner string used an empty
interval on the closing bond of a ring, which made a free four-site ring read
`-4.9932` instead of `-4.0`.

### Back-propagated pure estimator (Phase G)

`sample_back_propagated(rng, depth, pairs)` advances `depth` sweeps while every
walker records the fields it accepted together with the ancestor ket those
fields started from, then returns `AfqmcBackPropagated { mixed, back_propagated }`
for the same population. The bra replays the recorded slices from the last one
back to the first (`T_bp = B_1^T ... B_n^T T`), so it contracts against the
block's ancestor. The propagated bra and ket approach the ground-state
estimator with sufficiently long, unconstrained projection. A finite depth
and the trial-overlap constraint can both leave a bias. Legacy path rejections
replay as identity steps and use scalar bra rescaling. The absorbing path
eliminates walkers at node crossings and uses QR on the occupied orbitals. An
invertible basis change cancels in the normalized Green function. The estimate
skips singular contractions and reports an error if these affect more than
half the population.

The mixed estimator's own target is the *exact mixed* value, not the ground
state, and `exact_mixed_observables` now computes it in-repo by diagonalising the
fixed-filling sector with the sampler's own trial determinant (self-checked at
`beta = 0` against the trial values `E/site = -1.0`, `D = 0.25`). On the
half-filled four-site ring that reference is `E/site = -1.207106781` (equal to
`E0`, because `H|Psi0> = E0|Psi0>`) and `D = 0.146446609 = (2 - sqrt 2)/4` at
`U = 2`, `0.118578220` at `U = 4`; the ground-state double occupancy is
`0.113270460` / `0.071831343`. Measured with 200 walkers, seed 13, 100
equilibration sweeps and 20 blocks of depth 20: the mixed double occupancy is
`0.157427 +- 0.001105` at `U = 2` (`z = +9.9` against the mixed reference,
`z = +45` against ED) and `0.126174 +- 0.001347` at `U = 4` (`z = +5.6`), while
the back-propagated value is `0.122792 +- 0.001406` (`z = +6.8` against ED) and
`0.073469 +- 0.002114` (`z = +0.8` against ED `0.071831343`). Back propagation
therefore moves the two-body estimator most of the way to the ground-state value
- fully so at `U = 4`, within `0.01` at `U = 2` - which
`back_propagation_reduces_the_two_body_trial_bias` pins with a fixed `0.02`
absolute tolerance plus a threefold error-reduction requirement, and
`back_propagation_purifies_the_double_occupancy` pins against the exact mixed
reference. The energy central value stays `+0.012` above ED
(`-1.195451 +- 0.005895`, `z = +2.0`) with a fivefold larger error bar than the
mixed estimator, so the energy boundary is *unresolved* by back propagation
rather than fixed: `F3-W3` stays `partial`.

That offset is measured and bounded, and its mechanism is *not* established. A
16-seed rerun of the original configuration gives `+0.01478 +- 0.00162` above ED
(`z = 9.1`) instead of the previously reported `+0.020042` (`z = 41.3`), whose
error bar was about `4.5x` too small. The scans that rule things out: `dt =
0.05/0.025/0.0125/0.00625` gives `+0.0077/+0.0111/+0.0103/+0.0138` (no Trotter
trend); constrained and free-projection trajectories are bit-identical to
`tau = 10` and the path acceptance is `1.0`, so no sign-changing proposal is
being rejected in this window and the offset is not constraint rejection;
`200/800/3200` walkers give `+0.0161/+0.0140/+0.0115` with `N_eff` equal to the
nominal population, so it is not population collapse, though the slow drift with
`N` leaves finite-`N` population control as the leading candidate. Two
population-control schemes were measured against each other at fixed seed:
fixed-`N` systematic resampling (the default) gives `E/site = -1.187065 +- 0.000486`
and `D = 0.156463 +- 0.000243`, the Kim 2018 integer comb gives
`-1.194687 +- 0.000584` and `0.152656 +- 0.000292` - the comb is closer but still
`z = +21` above ED, so the scheme is not the whole story. An earlier reading of
this data attributed the offset to resampling destroying the trial-overlap
measure; that argument rested on a wrong reference value for the mixed double
occupancy (`0.5` instead of the correct `0.146446609`) and is withdrawn.
Resampling only when `N_eff < N/2` does cut the offset to `+0.0053 +- 0.0018`,
but that variant stays off by default because it changes the frozen `Path` bit
fingerprints and lowers the phase-branch effective sample count below its
asserted threshold, so it is a named follow-up instead of a silent behaviour
change.

### Constrained path on the half-filled `4x4` Hubbard model

The opt-in `AfqmcSampler::with_absorbing_path` implements the trial-overlap
boundary of Zhang, Carlson & Gubernatis (1997), as given in Gubernatis,
Kawashima & Werner (2016), §11.3. A walker crossing the boundary has zero
weight. The paired free-projection control retains signed descendants. QR
stabilizes the occupied orbitals during projection and field-history replay.
Kent et al. (2020), §V, describes back propagation. The stochastic integer
branching option borrows the population-control rule from the real-space DMC
section of Kim et al. (2018), §6.1. The default `Path` trajectory retains its
frozen regression fingerprints.

The periodic `U/t = 2` reference is an independent local Lanczos calculation,
`E0/t = -1.626098233` and `D = 0.160846119` per site. The local AFQMC papers
contain no tabulated value for that geometry and coupling. On the open
`U/t = 8` square, Ibarra-García-Padilla et al. (2025), Fig. 6, gives the
extrapolated RNN value `-2.4223(4)` after adding `U/4` per site to put the paper's
energy in the centered convention used here. At `dt = 0.025`, using eight
independent populations of 512 walkers, back-propagated energies were:

| Geometry | Equilibration time / replay time | Systematic resampling | Integer branching |
|---|---:|---:|---:|
| Periodic `U/t = 2` | `6.0 / 0.6` | `-1.586373 ± 0.000898` | `-1.587264 ± 0.000899` |
| Periodic `U/t = 2` | `24.0 / 2.4` | `-1.608493 ± 0.001958` | `-1.606307 ± 0.003374` |
| Open `U/t = 8` | `6.0 / 0.6` | `-2.400493 ± 0.006723` | `-2.418193 ± 0.010933` |

The deeper periodic runs remain `0.017605` and `0.019791` above Lanczos.
On the same periodic case, `with_paired_staggered_trial` builds the two
trial determinants from particle–hole-paired subspaces. With all other
parameters fixed, `Delta = 0.2` and `0.5` reduce the energy gaps to `0.003843`
and `0.001981`, and the double-occupancy gaps to `0.002108` and `0.003070`.
Both runs have unit path acceptance. This option requires a half-filled
bipartite lattice at zero chemical potential. The staggered field enters only
the trial and leaves the propagated Hamiltonian unchanged.

The open runs are `0.021807` and `0.004107` above the RNN central value.
In a four-site replay at the same time step and projection window as the
exact discrete-time reference, a test-only overlap guide sampled more of the
negative double-occupancy tail at nearly the same surviving ancestor fraction.
The mean moved from `0.121333 ± 0.000204` to `0.119271 ± 0.000897`, against the
exact `0.114731`. The errors are across independent replicas. The residual
keeps F3-W3 partially validated. See [VALIDATION.md](VALIDATION.md) for the
matched trial and overlap-guide comparisons.

## Constrained-path AFQMC for the Hubbard model

`qmc_rs::fermion::afqmc` projects a population of Slater determinants in
imaginary time with the same Hirsch–Hubbard–Stratonovich slice matrices as
the DQMC solver. Each walker carries the overlap with a non-interacting
trial determinant; sign-changing moves are rejected (constrained path), and
systematic resampling keeps the population fixed. The ground energy is the
mixed estimator `Re <psi_T|H|phi>/<psi_T|phi>`.

```rust
use qmc_rs::prelude::*;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

let graph = CsrGraph::chain(4, false)?;
let model = HubbardModel::new(graph, 1.0, 2.0, 0.0, 0.05, 2)?;
let mut rng = Xoshiro256PlusPlus::seed_from_u64(13);
let mut sampler = AfqmcSampler::new(model, 200)?;
let energy = sampler.run(&mut rng, 200, 200);
```

The `AfqmcHubbard` adapter exposes the projection as a Carlo run:
`delta_tau` and `walkers` are parameters, and the scheduler's thermalization
and measurement sweeps count projection steps. It reports `AfqmcEnergy`,
`AfqmcDensity`, `AfqmcDoubleOccupancy`, and `AfqmcPopulation`. The density is
ED-validated; the double occupancy is a mixed two-body estimator with a
larger trial-state bias (back-propagation is future work). The model's `beta / slices` only set `delta_tau`; the
projection length is set by the step counts. Validated on the half-filled
two-, four-, and six-site Hubbard chains against ED (within `0.06` at
`delta_tau = 0.025`, projection `beta = 10`), and at `U = 0` the projection
reproduces the non-interacting ground energy to machine precision. Limitations: half
filling with a non-interacting trial determinant; graph edge weights are
not used by the Hubbard model (the same convention as DQMC).

## Hubbard DQMC (determinant / auxiliary field)

`qmc_rs::fermion` provides finite-temperature determinant QMC for the
Hubbard model

```text
H = -t sum_<ij>,s (c^dag c + h.c.) - mu sum n
  + U sum_i (n_up - 1/2)(n_down - 1/2)
```

with a Hirsch-Hubbard-Stratonovich Ising field on the `slices x sites`
space-time lattice. `HubbardModel` owns the single-particle propagator and
the Green's-function/determinant weights; `DqmcHubbard` is the Carlo adapter.
The shared determinant capability (`DenseMatrix`, `InverseMatrix`, LU,
Sherman-Morrison) lives in `qmc_rs::capabilities::determinant` and is shared
with CT-INT/CT-AUX.

```rust
use carlo_rs::RayonBackend;
use qmc_rs::prelude::*;

let mut params = Params::new();
params.set("beta", 2.0);
params.set("U", 1.0);
params.set("t", 1.0);
params.set("mu", 0.0);
params.set("slices", 16);
params.set("topology", "chain");
params.set("L", 2);
params.set("pbc", false);

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .run_one::<DqmcHubbard>(&params);
```

Observables: `DqmcAverageSign`, `DqmcDensitySigned`,
`DqmcDoubleOccupancySigned`, `DqmcEnergySigned`, `DqmcAcceptance`. The
physical estimators are the signed columns divided by `DqmcAverageSign`. The
energy is the Hirsch estimator `Tr K - Tr(K G_up) - Tr(K G_down)` plus the
HS-decoupled interaction `U (n n - (n_up + n_down)/2 + 1/4)` per site.
Setting `green_a`, `green_b`, and optionally `green_spin` (+1 up, -1 down)
adds `DqmcGreenCorrelationSigned`, the equal-time
`Re <c^dag_a c_b> = delta_ab - G_ba` for that spin.

Validated against exact diagonalization of two- and four-site Hubbard chains
at half filling, both non-interacting and `U = 1`; the energy also matches
the analytic non-interacting dimer value. Local flips use the
equal-time Green's-function ratio: prefix/suffix propagators supply the
rank-one vectors, `InverseMatrix::rank_one_update` applies the
Sherman-Morrison update, and the inverse is rebuilt periodically to control
drift.

`DqmcSampler::with_update_path(ProductStore::Cached, anchor_interval)`
enables the interval Q/R cache: slice matrices, suffix checkpoints every
`anchor_interval` slices, a rolling prefix, and delayed block flips shared
by all site flips of a block. With `stabilize=false` this path is bitwise
identical to the reference path; the cached 4-site chain ED anchor,
checkpoint-spacing invariance and Green-drift diagnostics live in
`tests/fermion/dqmc.rs`. Release measurements: `55.6x` (2x2, beta=4, L=24)
and `149.5x` (4x4, beta=4, L=24). The cached path is opt-in; `DqmcHubbard`
still runs the reference path until the adapter reads the cache parameters.
Known limitations: repulsive `U`, the half-filled/bipartite sign is
monitored but not eliminated, the impurity/optical Green's functions are not
measured yet, and the cached `stabilize=true` arithmetic is not bitwise
identical to the reference.

#### What the validated envelope actually is (Phase H)

The rebuild interval used to be a constant 64 accepted updates, and the drift
it produced was reported but never asserted.  Measuring it against exact
diagonalization turned up two separate defects and one real limit.

The first defect was upstream: `dense_from_nalgebra` fed nalgebra's
column-major iterator into the row-major constructor, so every dense matrix
that left `stabilization.rs` — `ManyElectronPropagator::product()` and
`green_function()` included — was transposed.  Nothing caught it because every
observable in use (`det(I+B)`, density, double occupancy, energy) is invariant
under `i <-> j`, and two tests actively compensated for it by building the
product with `push_right` instead of `push`.  Those two call sites now use the
documented left-multiplication and say why in a comment; no assertion was
removed.

The second was the interval.  Sherman-Morrison error accumulates at a rate set
by the conditioning of `I + B`, and at a fixed 64 the Green's function walks
into a wrong basin once `max |B|` grows past `O(1e3)`: measured drift `4.3e1`
at `beta = 4, U = 4` and `1.4e5` at `beta = 8, U = 4` on the `2x2` torus.  The
interval now adapts between one and 64 accepted updates (`DRIFT_LIMIT = 1e-3`
halves it, `DRIFT_TARGET = 1e-5` doubles it), which keeps weak coupling on the
old trajectory — the cached path is still bitwise identical to the reference
there, and `cached_products_match_the_reference_path_bitwise` still passes — and
shortens it only where the drift says it must.

| point | quantity | ED | fixed 64 | adaptive |
| --- | --- | --- | --- | --- |
| 2x2, `beta=4`, `U=4`, `L=32` | `n`, `D` | `1`, `0.07840` | `1.00344(20)`, `0.08427(18)` `z=3.2` | `1.00024(17)`, `0.07681(37)` `z=0.4` |
| 4-site ring, `beta=4`, `U=4`, `L=32` | `n`, `D` | `1`, `0.07840` | `1.00264(15)`, `0.08424(21)` | `0.99823(15)`, `0.07993(16)` |
| 2x2, `beta=8`, `U=4`, `L=64` | — | — | `NaN` (drift `4.7e65`) | `n=0.90258(361)`, `D=0.03156(385)` |

The remaining limit is the ratio formula itself, not the bookkeeping: at
`beta = 8, U = 4` the prefix/suffix factors reach `max |B| = 1.9e15`, so
`1 + v^T (I+B)^-1 u` is a difference of `O(1e14)` terms cancelling to `O(1)`.
Against a 60-digit `Decimal` reference the relative error is up to `21` with
the cached Green's function and `38` even with the exact one.  The sampler is
therefore validated at half filling for `beta <= 2` at `U <= 6` and for
`beta = 4` at `U = 4`, and the rest is recorded honestly:

- `beta = 4, U = 6` (`#[ignore] moderate_coupling_breakdown_is_bounded`):
  `D = 0.07375(52)` against ED `0.04607` (`+60 %`, `z = 5.3`), driven partly by
  the Trotter step (`L = 32/64/128` gives `D = 0.0646/0.0582/0.0515`);
- `beta = 8, U = 4`: density `-4.6 %`, energy `+8.6 %`.

Repairing that regime needs the time-ordered propagation that never forms the
full product (White 1989; Bai and Scalettar 1990).  Neither paper is on disk,
so this is named as the structural gap rather than claimed as implemented.

### Determinant-free FFT prototype

`qmc_rs::fermion::fft` is a research prototype of the Kong et al. (2025)
determinant-free route: particle worldlines are sampled jointly with the
Hirsch fields, and the single-particle transfer kernel is applied in
momentum space as a convolution. It provides a Fourier kernel, FFBS block
sampling with exact backward conditionals, closed-form Gibbs field updates,
and a determinant-free cycle-expansion sector weight. The existing
`HubbardModel`/DQMC objects are reused read-only as anchors.

Validated: the momentum kernel matches `HubbardModel::slice_matrix` to
`<1e-11` on 4/8-site rings and a 4x4 torus; the FFT path sum matches the
committed DQMC propagator to `<1e-9`; the noninteracting `n_k`, density and
energy match the Fermi sums to `<1e-9`; FFBS agrees with brute-force
enumeration within `0.02`. The half-filled sector weight is real and
positive, but the worldline cycle sign efficiency is only `7e-3..5e-2`.

Limitations: the **coupled interacting sampler is not validated** — the
plane-wave kernel is complex, the momentum-marginal proposal samples the
modulus, and the measured average phase is `~0.08`; antisymmetrisation is
the factorial cycle sum, not a production permutation sampler; no
interaction-energy/double-occupancy estimator; 4x4 timing is ignored. This
is a foundation for F3-W1, not a replacement for DQMC, and no `O(N log N)`
total-sampler claim is made.

What each branch actually samples is now written down at the call sites.
`CoupledWorldlineSampler` with the sign-reweighted branch targets the Kong
Eq. (13) measure (`P_HS * sgn(P_up) sgn(P_dn) * prod T`) and its `n_k` is the
Eq. (22) functional; the **modulus branch targets `prod_l |T_l|` over labelled
worldlines with identity closure**, i.e. a diagonal, non-antisymmetrised
measure. Its `momentum_histogram` sums to `particles` per spin by construction
(4x4 half filling gives 8 per spin, 16 in total), which is exactly why that sum
cannot detect the defect, and its `n(0,0)` reaches `6.03-6.06` summed over spin
(`3.03` for a single spin) against the Pauli bound of 2: measured on the 4-site
ring at `U = 0.5, beta = 2` it gives `3.5740` where ED gives `1.9768`, the
`z = 144` that `shipped_coupled_sampler_status_quo` had been printing without
asserting. The exact modulus marginal for a 4-site ring at `U = 2, beta = 2,
L = 8` peaks at `1.076-1.630` per spin where a fermionic distribution is bounded
by 1. The old modulus FFBS had a separate sampling error. Its complex forward
sum followed by an absolute value shifted `n(0)` by `+0.118..+0.388`. The
entrywise-modulus recurrence now gives a maximum absolute error of `0.0197`
against the labelled modulus marginal. Identity closure still describes a
labelled ensemble. Canonical occupations come from the permutation-resolved,
phase-reweighted estimator, with the ED window limited by the mean phase.
The signed sampler exposes momentum occupations and the longitudinal spin
correlations of Eq. 23 through `spin_correlations` and
`spin_structure_factor_z`. These estimators use the jointly sampled Hirsch
fields and the same signed phase as the momentum estimator.

### Lattice CT-INT

`qmc_rs::fermion::CtintHubbard` is the interaction-expansion sibling for the
same Hubbard model:

```text
Z = sum_n (-U)^n/n! sum_{i_k} int dtau_k det[G0(i_k,tau_k; i_l,tau_l)]^2.
```

Half filling for `H = ... + U n n` corresponds to `mu = U/2`. The expansion
order is the double-occupancy estimator:

```text
<sum_i n_i_up n_i_down> = <order> / (beta U sites).
```

```rust
use carlo_rs::RayonBackend;
use qmc_rs::prelude::*;

let mut params = Params::new();
params.set("beta", 1.0);
params.set("U", 0.5);
params.set("t", 1.0);
params.set("mu", 0.25); // U/2, half filling
params.set("topology", "chain");
params.set("L", 4);
params.set("pbc", false);
params.set("proposals_per_sweep", 16);

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .run_one::<CtintHubbard>(&params);
```

Observables: `CtintAverageSign`, `CtintExpansionOrder`,
`CtintDoubleOccupancySigned`, `CtintAcceptance`. The physical double
occupancy is the signed column divided by `CtintAverageSign`.

The estimator layer gained equal-time Green functions and the derived energies
in Phase H: `CtintLatticeObservables` carries `N = 2 tr G`, the kinetic energy
`K = -4 t sum_edges G_xy`, the interaction energy from the order and the total
`E = K - mu N - order/beta`, exposed through `CtintParticleNumberSigned`,
`CtintKineticEnergySigned` and `CtintEnergySigned`.  The equal-time Green
function follows the Dyson form `G = G0 - G0 M^-1 G0` of Gull et al. (2011)
Eqs. (58)-(60); the kinetic estimator needs the factor of two from the two
spin sums, and the first version of it was wrong by exactly that factor until
ED caught it (`K = -1.5086` against `-3.03329`, now `-3.03312 +- 0.09196`).
The identity `U <D> = -<s k> / (beta <s>)` is what fixes the sign convention in
`fermion/mc.rs`, and it is asserted rather than assumed.

`det_up det_dn = det^2` holds **exactly** for this sampler, not by assumption:
`HubbardModel` carries a single `t` and a single `mu`, so `B_up = B_dn` and the
two determinants are equal.  The consequence is a real limitation -- a
spin-polarised Hubbard model cannot be represented here at all -- and it is now
stated in the module documentation.

### Lattice CT-INT: what the sign actually does

Validated on two- and four-site half-filled Hubbard chains against exact
diagonalization, and in Phase H against a finite-temperature ED built from the
same edge list (`exact_thermal` in `tests/fermion/ctint.rs`), the free-gas
propagator, and the closed-form atomic limit:

| point | quantity | sampler | ED / closed form | z |
| --- | --- | --- | --- | --- |
| free, 4-site ring, `U=1e-8`, `beta=2` | `N`, `K`, `order` | `4.00000000`, `-3.85611032`, `0` | `4`, `-3.856110` | absolute `1e-3` |
| atomic, `V=2`, `t=0`, `beta=1`, `U=1` | `order`, `sign`, `N`, `E` | `1.26305 +- 0.00252`, `0.20509 +- 0.00154`, `1.99497 +- 0.02369`, `-0.61263 +- 0.02429` | `1.26464`, `0.20548`, `2`, `-0.62246` | `-0.6`, `-0.3`, `-0.2`, `+0.4` |
| 4-site ring, `beta=1`, `U=0.5`, `mu=0.25` | `sign`, `N`, `D/site`, `K`, `E` | `0.30880 +- 0.00669`, `4.00973 +- 0.13699`, `0.22393 +- 0.01481`, `-3.03312 +- 0.09196`, `-3.58769 +- 0.13598` | `0.30358`, `4`, `0.23058`, `-3.03329`, `-3.57213` | `0.78`, `0.07`, `-0.45`, `0.00`, `-0.11` |
| 4-site ring, `beta=2`, `U=0.25` | `sign`, `D/site`, `K`, `E` | `0.32440 +- 0.00660`, `0.21871 +- 0.01235`, `-3.84298 +- 0.11094`, `-4.12605 +- 0.12964` | `0.31940`, `0.23870`, `-3.85172`, `-4.11303` | `0.76`, `-1.62`, `0.08`, `-0.10` |

The sign is the part that does not behave the way the old note claimed.  At
half filling `(-U)^k` is not sign free, and the measured average sign is
`Z(U)/Z(-U)`:

| `U` \ `beta` | 2 | 4 |
| --- | --- | --- |
| 1 | `1.865e-3` | `7.9e-7` |
| 2 | `5.3e-8` | `3.9e-16` |
| 4 | `3.9e-19` | `1.8e-38` |

So a half-filled repulsive lattice CT-INT run at `U >= 1, beta >= 2` is not a
matter of more sweeps: it has no usable statistics at any budget.  The standard
cure is the bipartite particle-hole transform on one spin,
`c_{x,down} -> (-1)^x c^dag_{x,down}`, which turns the weight positive by
simulating the attractive model and mapping the observables back; this sampler
does not implement it, which is a functional gap rather than a tolerance
question.  `half_filled_strong_coupling_sign_is_at_the_noise_floor` is an
`#[ignore]`d canary that asserts "error bar exceeds value" -- it fails the
moment the transform lands, and that failure is the signal to promote the point
into the asserted grid.

The sign problem grows with lattice size, lower temperature, and stronger
coupling, as the table says quantitatively.

### Lattice CT-AUX

`qmc_rs::fermion::CtauxHubbard` is the auxiliary-field sibling for the same
Hubbard model. Vertices carry `(site, tau, auxiliary_spin)`; the shifted
non-interacting model uses `mu + U/2`, and

```text
cosh(gamma) = 1 + U beta N / (2K).
```

The expansion order gives the total interaction energy:

```text
(K - <k>) / beta
  = U <sum_i [n_i_up n_i_down - (n_i_up+n_i_down)/2]>.
```

```rust
use carlo_rs::RayonBackend;
use qmc_rs::prelude::*;

let mut params = Params::new();
params.set("beta", 1.0);
params.set("U", 0.5);
params.set("t", 1.0);
params.set("mu", 0.25); // U/2, half filling
params.set("topology", "chain");
params.set("L", 2);
params.set("pbc", false);
// Optional; defaults to U * beta * N / 2.
// params.set("K", 0.5);

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .run_one::<CtauxHubbard>(&params);
```

Observables: `CtauxAverageSign`, `CtauxExpansionOrder`,
`CtauxInteractionEnergySigned`, `CtauxAcceptance`. The signed interaction
column is per site; the physical value is `CtauxInteractionEnergySigned /
CtauxAverageSign`.

Validated on two- and four-site half-filled Hubbard chains against exact
diagonalization. The optional `stabilize` parameter QR-re-orthogonalizes the
propagator product at the periodic Green's-function rebuild (Gubernatis et
al. 2016, §7.4); it is off by default and exercised by the low-temperature
dimer test.

## Steady-state two-level quantum-jump QMC (F6)

`qmc_rs::steady` is the first non-equilibrium/steady-state entry: a
quantum-jump (stochastic wave-function) Monte Carlo for a driven, damped
two-level system,

```text
H = (Omega/2) sigma_x + (Delta/2) sigma_z,
L_decay = sqrt(gamma) sigma_-,  L_dephase = sqrt(gamma_phi) sigma_z.
```

Each step applies the exact no-jump evolution
`exp(-i (H - i/2 sum L^dag L) dt)` and then either renormalizes or applies a
Lindblad jump according to the norm-loss survival test. The time average of
one long trajectory converges to the Lindblad steady state.

```rust
use qmc_rs::prelude::*;

let mut params = Params::new();
params.set("drive", 1.0);
params.set("detuning", 0.4);
params.set("decay", 0.8);
params.set("dephasing", 0.3);
params.set("time_step", 0.05); // (decay + dephasing) * time_step <= 0.2

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .run_one::<SteadyTwoLevel>(&params);
```

Observables: `SteadySigmaZ`, `SteadySigmaX`, `SteadyJumpRate`, `SteadyNorm`.
`TwoLevelModel::lindblad_steady_state` returns the analytic Bloch solution
used by the tests. The solver is validated against that solution for a
driven/damped/dephased trajectory and against the closed-form ground state
for pure decay; same-seed runs are bitwise reproducible.

Scope note: this is the stochastic-wave-function route to a steady state.
`qmc_rs::steady::inchworm` adds a deterministic Keldysh Dyson/Hartree
skeleton for the single-orbital Anderson model: it formulates the steady
state directly in the time-difference representation, resums the exact
one-loop hybridisation self-energy through the Keldysh Dyson equation, adds
the static Hartree vertex, and tracks the fixed-point residual. It is
benchmark-exact for the noninteracting resonant level and its finite-band
Dyson checks, but the NCA/OCA restricted propagators and the full inchworm
`F_inch` self-consistency (Hubbard bands, Kondo regime) are **not**
implemented; that skeleton has no Monte Carlo or Carlo adapter. The Kondo
regime remains open. The real-time CT-INT sampler of the next section covers
the finite-`U` real-time window, and the
non-diagonal post-measurement family now has a general bond-operator kernel
(partial; see the post-measurement section).

## Keldysh real-time CT-INT (Fermi polaron)

`qmc_rs::steady::keldysh` is the real-time complement of the deterministic
steady-state skeleton above: a continuous-time interaction-expansion (CT-INT) sampler on
the closed Keldysh contour plus a Matsubara tail, for one spin-degenerate
level coupled to a finite non-interacting bath,

```text
s in [0, T_max]          forward branch,  J = +1
s in (T_max, 2T_max]     backward branch, J = -1
s in (2T_max, L]         Matsubara tail,  J = -i,  L = 2 T_max + beta
w(C) = (1/k!) prod_j [-i U J(s_j)] (det D)^2,   D_up = D_dn
```

so the partition function is exactly `Tr e^{-beta H}` and real-time
correlators need no analytic continuation. The free contour kernel is
`G_C(z,z') = -<T_C d d^dag>_0 = sum_k |u_k|^2 e^{-i Lambda_k (z-z')}` with the
`+f_k` / `-(1-f_k)` branch for `s < s'` / `s > s'`; the estimators are
`G^<(dt) = i conj(G_C(s0, s0+dt))`, `G^>(dt) = i G_C(s0+dt, s0)` and
`n = G_C(s0, s0)`, obeying `G^<(0) + G^>(0) = i(2n-1)` and
`G^<(0) - G^>(0) = i`. The sweep draws the move type uniformly from
insertion, removal and shift: a fixed `insert, insert, remove, shift` cycle
made every sweep end on a removal, phase-locking the sampled state to the
post-removal sector and under-sampling the low orders.

```rust
use qmc_rs::steady::keldysh::{
    BathLevel, KeldyshConfig, KeldyshContour, KeldyshModel, KeldyshProbe, KeldyshSampler,
};

let contour = KeldyshContour::new(2.0, 5.0)?;                        // T_max = 2, beta = 5
let bath = [BathLevel::new(-1.0, 0.8), BathLevel::new(1.0, 0.8)];
let model = KeldyshModel::new(-0.3, 0.05, contour, &bath)?;
let probe = KeldyshProbe::new(0.8, vec![0.0, 0.3, 0.6])?;            // s0 = 0.8
let config = KeldyshConfig {
    thermalization: 1_000,
    measurements: 20_000,
    bins: 50,
    max_order: 64,
};
let mut sampler = KeldyshSampler::new(&model, 0x5EED_0001);
let result = sampler.run(&config, &probe)?;
let occupation = result.occupation().mean().re;
let lesser = result.lesser();
```

Validated: at `U = 0` the sampler is exact and reproduces a 256-dimensional
full diagonalisation in the original orbital basis (`G^<` and `G^>` to
`1e-9`, `n = 0.631519555`, mean phase `1.000000`, mean order `0`); at
`U = 0.05` the answer does not depend on the contour length (`T_max = 2` vs
`4`: `dn = 3.4e-4`, every `G^<` differs by at most `1.6e-3`, mean phase
`0.748` vs `0.697`); the finite-`U` estimators satisfy the anticommutator
identity to the quoted statistics; and the occupation agrees with the
reference at `U = 0.05` (`0.61941` vs `0.61880`, `0.4 sigma`, mean phase
`0.758`) and at `U = 0.2` (`0.58599` vs `0.58203`, `0.6 sigma`, mean phase
`0.313`). Same-seed runs are bitwise reproducible.

Limitations: the bath is discrete, so the late-time behaviour is
quasi-periodic — there is no true `t -> infinity` steady state; the validated
window is `U <= 0.2` (`beta = 5`), and even there the long-time correlator is
not quantitative (`G^<(0.6)` real part `-0.3194 +- 0.0014` against `-0.2998`
at `U = 0.05`, about 7 percent high in magnitude); there is no self-energy,
no self-consistent bath update, and no analytic continuation; spin
degeneracy is assumed; each update rebuilds a `k x k` determinant at
`O(k^3)`; and there is no inchworm or bold resummation.

### Cohen, Gull, Reichman & Millis (2015) conformance (Phase H)

`docs/ref/md/monte-carlo/Cohen - 2015 - Taming the dynamical sign problem.md` sets
the contour and the inchworm organisation this module follows: the restricted
propagator of Eq. (1) is `ContourPropagator` (exact at `U = 0`, `max |dG^<| =
1.63e-15`), the advance loop of Sec. II.D is `layer_advance` with the `t_upper`
frontier, and the truncation-order statement of Sec. III (NCA/OCA/2CA) maps onto
`n = 1` and the `oca` flag. Both qualitative claims of the paper hold locally:
the truncation error is a plateau, `dn = +9.58e-4 / +9.15e-4 / +8.62e-4` at
`T_max = 2/3/4` with `max |dG^<| = 2.87e-3`, and the inchworm phase does not
degrade with time (`0.980 -> 0.966` while bare CT-INT goes `0.294 -> 0.203`). The
`dt -> 0` series: `n = 0.583017 / 0.582940 / 0.582881` at `dt = 0.2/0.1/0.05`,
Richardson `0.582821` against exact `0.582026`.

One real defect was found and fixed here: the Dyson solve weighted only the inner
contraction index while `layer_advance` weights both, so the discrete equation was
`G = G0 + G0 W Sigma G` instead of `G = G0 + G0 W Sigma W G`. At `U = 0.2` the
density moves from `0.577075` (`dn = -4.9e-3`) to `0.582906` (`dn = +8.8e-4`), the
`G^<` residual from `9.16e-3` to `2.86e-3`, and the `dt`-halving drift from `1.70%`
to `0.02%`.

Known limits, with reproducers under `tests/steady/keldysh_literature.rs`: the
fixed point closes on `G(t,t)` at `probe.origin()`, so an incommensurate grid makes
the converged density origin-dependent (`0.4097 / 0.5829 / 0.3522` for origins
`0.5 / 0.8 / 1.0` at `steps = 98`; `2e-4` spread on commensurate grids); and the
CT-INT `G^<` estimator carries an equal-time/parity defect (`4.8e-2 / 6.2e-2 /
7.7e-2` norm deviation at `dt = 0/0.5/1.0`, real part already `1.96e-2` at
`U = 0.05`) although its density is right to `5.4e-3`. Both are recorded as
`#[ignore]` reproductions, not relaxed tolerances.


## Steady-state Keldysh inchworm (F6-W2)

`qmc_rs::steady::inchworm_keldysh` is the deterministic counterpart of
[`steady::keldysh`](#keldysh-real-time-ct-int-fermi-polaron) on the same closed
contour: the hybridisation expansion is truncated at a controlled vertex order,
the self-energy is a functional of the *dressed* restricted propagator, and the
contour-ordered Dyson equation is solved on a quadrature grid.

```text
Phi = F_inch[Phi],     Sigma_2(s, s') = -U^2 G(s, s') G(s, s') G(s', s)
```

One application of the Feynman map grows both time arguments by one slice, so
layer `|i - j| = n` only reads strictly smaller separations; `n = 1` is the NCA
single bubble, `n = 2` adds the one-crossing (OCA) cousin. Lines that cross the
determined boundary factorise into a bare `G0` times the dressed `G`
(Chen–Cohen–Reichman, JCP **146**, 054105 (2017), Eq. 39). With `U = 0` the
self-energy vanishes identically, so the restricted propagator *is* the
closed-form kernel and the grid matrix is exact by construction.

```rust,no_run
use qmc_rs::steady::inchworm_keldysh::{
    InchwormKeldysh, InchwormKeldyshConfig, KeldyshProbe,
};

# fn build() -> Result<(), Box<dyn std::error::Error>> {
let model = qmc_rs::steady::keldysh::KeldyshModel::new(4.0, 5.0); // t_max, beta
let config = InchwormKeldyshConfig::new().with_steps(98).with_rungs(1, false);
let solution = InchwormKeldysh::new(&model, config)?.solve(&KeldyshProbe::default())?;
println!("n = {}", solution.occupation());
# Ok(())
# }
```

Validated (`tests/steady_inchworm_keldysh.rs`, 7 tests):

| check | result |
|---|---|
| `U = 0` structural exactness | `n = 0.631519554769579`, `max abs dG^< = 1.6e-15` at `dt = 0.1` |
| density vs `steady::keldysh` CT-INT | `U = 0.20 / 0.35 / 0.50`: `z = 0.43 / 1.25 / 0.13` |
| `G^<` vs exact diagonalisation | `9.2e-3 / 2.7e-2 / 5.4e-2` (truncation ceiling, not statistics) |
| grid refinement | `dt 0.2667 -> 0.1333` moves `n` by `1.70%` |
| mean phase | `0.999 / 0.996 / 0.985` (NCA), `0.968` (ladder), `0.971` (ladder + OCA) |

Limitations: the retained orders are NCA and one-crossing OCA; at `U = 0.2`
the `G^<` cross-check against CT-INT is already `6.8 sigma`, i.e. the truncation
error dominates the Monte Carlo noise, so the trustworthy window is
`U <~ 0.2`; higher orders (2CA and above), a Monte Carlo segment sampler and a
Carlo adapter are not implemented.

## Coupled determinant-free FFT sampler (F3-W1, sign-limited)

`qmc_rs::fermion::fft::CoupledWorldlineSampler` samples the joint auxiliary-field
and worldline configuration of the determinant-free route of Kong et al. (2025):
particles carry a momentum per slice, the fields are Metropolis-updated, and the
weight is the product of the per-slice FFT transfer elements closed by a
permutation.

Executable coverage: `tests/fermion_fft_reporting.rs` and `tests/fermion_fft_coupled.rs`.
`RingRun` supports even Gibbs rings and HDF5 checkpoints with the `hdf5` feature.
`try_resolved_ratio` accepts independent equal-budget replica means and reports
`RatioError` when the estimate is unresolved.


| check | result |
|---|---|
| single-configuration weight vs canonical enumeration | `1.07e-14` (`U/t = 0.5`), `8.05e-15` (`U/t = 2`) |
| free kernel `n_0` (`U = 0`, `beta = 0.25`) | `1.3220 +- 0.0167` vs ED `1.3202` (`z = 0.11`) |
| free-kernel mean phase | `0.2963` vs analytic `0.3152` |
| phase at `U/t = 0.5 / 1 / 2` (`beta = 2`) | `0.215 / 0.047 / 0.018` |
| error amplification (`beta = 2`) | `1570 / 6987 / ~2.6e6` for 4000 sweeps |

The honest scope is the sign-limited window: the sampler is quantitative while
`|<s>| >~ 0.05`, i.e. roughly `U/t <= 1` and `beta <= 0.5`. Outside it the
phase cancels and no amount of statistics rescues the estimate at fixed cost. At
production sizes that boundary behaves as a **budget**, not a wall: with 20 000
sweeps per point the average phase falls from `3.92e-2` (6 sites, `beta = 0.5`,
`U = 1`) to `3.23e-3` (8 sites, `beta = 1`, `U = 2`), i.e. an amplification of
`6.5e2` to `9.6e4`, and at `0.06-0.09 ms` per sweep a three-sigma answer costs
`0.3 s` to `52.3 s`. `tests/scale_fermion_fft.rs` pins that table in release
builds, so the limitation is stated as a measured cost curve. What still keeps
the package at `validated = partial` is the estimator systematic at
`beta >= 1`, which no amount of sampling removes. The
`phase_efficiency_marks_the_low_temperature_boundary` test asserts the
boundary explicitly rather than hiding it behind a loose tolerance. The
comparison with DQMC is deliberately labelled: this sampler is canonical
(fixed particle number per spin) while the DQMC route is grand canonical, and at
`mu = 0` the two ensembles differ at the percent level even in the exact model.

Limitations: no stabilisation, so strong coupling and low temperature are not
reachable in the validated window. The FFT kernel is regression-checked against the
dense determinant element to `1e-9`; the production-cost table is release-only
(`tests/scale_fermion_fft.rs`) because twenty thousand sweeps per point is too
slow for the debug gate.

### Kong et al. (2025) conformance (Phase H)

The determinant-free route is pinned to the paper equation by equation. Two
clauses that were missing are now implemented rather than only described:

| Kong clause | implementation | measured agreement |
|---|---|---|
| Eq. 12 transfer kernel | `FourierKernel::element` = `W(k'-k) D(k') D(k) / V` | full matrix vs `HubbardModel::slice_matrix`: `2.84e-14` |
| Eq. 13 joint measure | `configuration_weight`, `parity()` | exact vs `canonical_sector_weight` |
| Eq. 14 local-link Metropolis | `local_link_ratio`, `sample_local_link` | ratio vs the printed formula `1e-12`; detailed-balance histogram TV `0.05` |
| Eqs. 15–16, forward messages and backward heat bath | `forward_messages` computes coherent sums. `sample_segment` uses the same recurrence with entrywise `abs(T)` for modulus sampling. | Complex-link path probability error `0.179398 → 0.007732`; fixed-field ring `n(0)` error at most `0.0197`. |
| Eq. 18, field Gibbs given site occupations | `gibbs_probability_plus` gives the site-resolved Hirsch rule. `FieldUpdate::Gibbs` conditions on momentum links with the Fourier sum already taken. | Momentum-path conditional vs enumeration `1e-10`; two-slice TV `0.0039` (Metropolis) / `0.0049` (Gibbs). |
| Eq. 19/20 attractive branch | reproduced only in the numerical check | the printed prefactor `e^{+u/8}` is wrong: at `n_up = n_down = 0` it gives `e^{u/4}`, not 1; `e^{-u/8}` makes all four occupations exact to `1e-10` |
| Eq. 21 sign reweighting | `CoupledWeight::{signed_phase, phase_amplification, samples_for_three_sigma}` | `|<s>| = 8.7e-3` boundary |

Exact Gibbs is *not* faster per sweep in the reachable window, and the
measurement says so instead of the opposite: at `U = 4..12`, `beta = 4..12`,
`L_tau = 16..32` the integrated autocorrelation time of the energy is
`0.92-1.40` under Gibbs versus `0.70-0.94` under Metropolis, because the exact
conditional keeps the old value about `75%` of the time and touches `16-29`
sites per pass while Metropolis proposes every field and touches `25-44` at
roughly `40%` acceptance. What Gibbs does deliver is zero rejection, no tuning
parameter, and the same distribution to within `TV = 0.0049` against the exact
two-slice marginal (`<m>`: exact `-0.000000`, Metropolis `0.001071 +- 0.001105`,
Gibbs `0.003463 +- 0.001982`).

Two exact limits are pinned in release builds
(`tests/fermion_fft_literature.rs`). They probe trends in the paper's figures
using different parameters:

- free limit (`U = 0`): `FourierKernel::propagator` reproduces
  `exp(-beta eps_k)` to `8.9e-16` (`L = 4`) and `1.2e-15` / `9.4e-11`
  (`L = 8`, diagonal/off-diagonal), `n_k` follows the Fermi function to `1e-9`,
  and the occupation is a step at `eps(k) = 0` outside `|eps| < 4/beta` --
  Fig. 1 of the paper.
- strong coupling: `E/N + U/4 = -0.502604 / -0.296694 / -0.102134` for
  `U/t = 4 / 8 / 20` against the Heisenberg `-2t^2/U = -0.5 / -0.25 / -0.1`,
  double occupancy falls to `0.004945`, the local moment rises to `0.742583`
  (`3/4`), and `S(pi,pi)` stays above the free value and above `1` -- Fig. 2.
  `S(pi,pi)` is not monotonic in `U` at fixed `beta`, so the test asserts only
  the two bounds it actually satisfies.

The attractive branch stays a structural gap rather than an approximation:
`FourierKernel::new` rejects `interaction < 0` and the fields are the two-valued
`i8` of Eq. 17, so Eq. 20's Gaussian conditional has no sampler to attach to.

The same-sector DQMC comparison sets `t = U = 1`, `dt = 1/32` and fixes the
particle count at half filling separately for each spin. It reweights DQMC
fields by the coefficients of the canonical traces and measures the FFT ratio
only where its mean phase is resolved. Entries below are per momentum,
summed over both spins.

| Geometry and inverse temperature | DQMC `n(0)` | FFT `n(0)` | Mean phase magnitude / standard error |
|---|---:|---:|---:|
| Four-site ring, `beta = 0.0625` | `1.083051 ± 0.000102` | `1.104013` | `36.94` |
| Four-site ring, `beta = 0.5` | `1.565879 ± 0.002258` | unresolved | `0.67` |
| Periodic `4x4`, `beta = 0.5` | `1.781447 ± 0.000822` | unresolved | `0.74` |

The short-ring occupation difference is `+0.020962`, or `0.96` standard
errors in the signed numerator comparison. For the same ring and parameters,
`S^zz(pi)` is `0.155014` by FFT and `0.171105 ± 0.001130` by canonical DQMC,
a signed residual of `0.10` standard errors. Enumeration resolves the
structure-factor convention to `8.42e-15` on two-slice controls that include
permutation closure. At Kong's `8x8`, `beta = 32`, 1,024-slice parameters,
four FFT replicas give a phase magnitude of `0.67` standard errors at `U/t = 1`
and `1.08` at `U/t = 20` in the original run. The coupled FFT sampler now
rescales each forward row to prevent overflow or underflow on long cycles.
At these parameters, the exact ungrouped modulus representation has an upper
bound on `log10 abs(mean phase)` of `−2107.29` and `−2028.46`, respectively.
The [benchmark driver](examples/phase_h_kong_probe.rs) reproduces the bound
with `fft-phase-bound U`. In the repaired runs, the mean phases are `1.14`
and `1.99` standard errors from zero, below the three-standard-error
criterion. At the same parameters, the opt-in
[`ThermalDqmcSampler`](src/fermion/dqmc/thermal.rs) runs stabilized sweeps.
The benchmark driver projects the sampled fields to 32 particles per spin
with [`canonical_configuration`](src/fermion/dqmc_canonical.rs). At `U/t = 20`,
after 2,048 equilibration and 128 measurement sweeps per replica, the
projected `S^zz(pi,pi)` is `0.2664 ± 0.1856` from random fields and
`9.2272 ± 0.7060` from checkerboard fields. Kong Fig. 2 gives approximately
`2.70`. The start dependence leaves the equilibrium comparison unresolved.
[VALIDATION.md](VALIDATION.md) records the sweep checks, replica results and
residuals against both figures.

## Power-method projection for excitations (F4-W3)

`qmc_rs::variational::kernel::power` projects a variational trial state onto the
low-lying eigenstates of a Heisenberg graph with `(Lambda - H)^k`, then removes
the converged lower states by Gram–Schmidt before projecting the next one. The
shift `Lambda` comes from a rigorous spectral bound, and the whole construction
works inside a fixed `S^z` sector.

```rust,no_run
use qmc_rs::variational::kernel::power::PowerProjector;
use qmc_rs::variational::wavefunction::valence_bond::HeisenbergGraph;

# fn build() -> Result<(), Box<dyn std::error::Error>> {
let graph = HeisenbergGraph::ring(4, 1.0);
let projector = PowerProjector::safe(&graph, 0, 0.5)?; // graph, sector, margin
let (ground, first) = projector.lowest_two(&[0.25, 0.25, 0.25, 0.25])?;
println!("E0 = {}, E1 = {}", ground.energy, first.energy);
# Ok(())
# }
```

Validated (`tests/variational_power.rs`, 8 tests):

| model | `E0` | `E1` | note |
|---|---|---|---|
| two sites | `-0.750000000000` vs exact `-0.75` | `+0.250000000000` vs exact `+0.25` | `abs overlap = 1.1e-16` |
| four-site ring | `-2.000000000000` vs ED `-2` | `-1.000000000000` vs ED `-1` | `abs overlap = 8.6e-17`, residual `1.3e-17` |
| six-site ring (walker, `tau = 0.02`) | `-2.7996 +- 0.0154` vs `-2.80278` | — | `z = 0.20`, acceptance `0.039` |
| four-site walker from a rough trial | `-1.99812 +- 0.0211` | — | `z = 0.09`, improvement from `-1.95772` |

The `Lambda`/`k` table (`Lambda = 3.5, 5, 13`; `k = 5, 20, 100`) shows the
expected exponential convergence once `Lambda` is above the spectral bound.

Limitations: the shift is fixed rather than adapted, so very large `k` is
numerically wasteful; the orthogonalisation is a single Gram–Schmidt sweep, not
iterative re-orthogonalisation; the walker variant is validated on four- and
six-site rings only, with no larger-scale or parallel benchmarks; both are
restricted to a fixed `S^z` sector; there is no Carlo adapter yet.

## Quantum trajectories and entanglement entropy (F6)

`qmc_rs::steady::trajectory` samples the Lindblad master equation

```text
d rho/dt = -i [H, rho] + sum_k (L_k rho L_k^dag - {L_k^dag L_k, rho}/2)
```

by unravelling it into pure-state quantum jumps. `H_eff = H - (i/2) sum_k L_k^dag L_k`
propagates the no-jump branch, whose norm loss `s = ||exp(-i H_eff dt) psi||^2`
is the exact one-step jump probability, and a jump applies `L_k` with weight
`||L_k psi||^2`. Two jump placements exist — `JumpScheme::EndOfStep` and
`JumpScheme::Midpoint` (the default), which applies half a step, places the
jump at the midpoint and propagates the remaining half. The step is validated
so that `dt ||sum_k L_k^dag L_k||_2 <= 0.5`, which keeps `s > 0` and allows at
most one jump per step.

```rust
use qmc_rs::steady::trajectory::{
    bipartite_entropy, JumpScheme, LindbladModel, TrajectorySampler,
};

let model = LindbladModel::from_pauli_vector([0.0, 0.0, 1.0], 0.7)?;   // H = sigma_z/2
let sampler = TrajectorySampler::new(&model, 0.05, JumpScheme::Midpoint)?;
let run = sampler.run(&state, 1_000, 20_000, 0x5EED_0020);
```

`von_neumann_entropy`, `purity` and `bipartite_entropy` are exported alongside
`LindbladModel`, `TrajectorySampler` and `JumpScheme`.

Validated: the ensemble matches dense Liouvillian exponentials — spontaneous
emission (`16 x 16`) at `t = 1, 2, 4` to `4.3e-4` in populations and
`<sigma_z>` (`z <= 1.27`); a driven, damped two-level system to `7.6e-4`
(`z <= 2.15`); and a three-site, two-fermion chain (`64 x 64`) on eight
observables to `7.2e-4` (`z <= 1.74`), with the averaged density matrix at
`||rho - rho_exact||_F / ||rho_exact||_F = 1.766e-3`; the two-time correlator
`<sigma_z(t) sigma_z(0)>` agrees at `z = 1.03`; a Bell pair gives
`S_vN = ln 2` to `1e-12`, a product state gives `0` and a maximally mixed
qubit gives `2 ln 2`; and in the Hamiltonian limit all 16 seeds have zero
jumps, `S_vN < 1e-12` and `max ||psi - exp(-i H t) psi_0|| = 3.22e-15`.

Limitations: dense `n ~ 16` systems only, with no many-body representation;
the jump placement makes the integrator globally first order in `dt` (measured
bias ratio `4.00` under a `4x` step reduction, `EndOfStep` first order with an
eight times larger constant), so `dt` must be small enough that the `O(dt)`
bias sits below the statistical error; there is no generic fermionic sign
mechanism beyond the Jordan-Wigner signs already carried by the occupation
basis; the API is single-trajectory with ensemble parallelism left to the
caller; and there is no steady-state claim — the ensemble converges to the
master-equation solution of the chosen initial state, and single-trajectory
time averages are deliberately not used as steady-state estimators. The
steady-state reference of this family remains the deterministic Keldysh
inchworm skeleton above.

## Variational family (L0–L3)

Continuum variational QMC lives in the `variational/` module family
(`qmc_rs::variational`, with the common entry types also in
`qmc_rs::prelude`), hosted by the same Carlo.rs `sweep`/`measure` contract as
the lattice solvers: the walker
population is solver-internal state and one sweep is one epoch of
single-particle Metropolis over all walkers, on per-walker RNG streams
derived through `RngStreamKey` (walker index in the replica field).

What exists (layer L0):

- `WaveFunction` trait with hand-derived analytic `∇ ln|ψ|`, `∇² ln|ψ|`
  and parameter gradients, plus allocation-free incremental
  `delta_log`/`commit_move` single-particle updates (flat particle-
  interleaved 3-D configurations, open box — no PBC/minimum image yet).
- Three ansätze: `GaussianTrap` (one-body harmonic-trap Gaussian),
  `McMillanJastrow` (`Π exp(−½(b/r)⁵)`) and `HarmonicJastrow`
  (`Π exp(−a r_ij²)`), combinable via the log-additive `Product`
  combinator (the L1 Slater–Jastrow seam).
- `ContinuumHamiltonian` (harmonic trap + Lennard-Jones or harmonic pair
  terms), the `local_energy` estimator, and `VmcKernel<W>` — a
  Metropolis-in-`|ψ_T|²` population kernel implementing `MonteCarlo`
  (drive it with `Run::from_parts`; `FromParams` is deliberately not
  implemented for the generic ansatz type). Versioned JSON checkpoints
  (`qmc-rs-vmc-v1`) cover walkers + parameters and reject unknown or
  corrupted snapshots loudly.

What exists (layer L1, fermionic family behind the same trait):

- `SlaterDeterminant`: two spin blocks of contracted cartesian Gaussians
  (exact HO shells 0..=2 via `harmonic_trap(ω, n_shells)` — 2/8/20
  electrons), dense LU via `nalgebra` (mature-crate policy), hand-derived
  `Tr(D⁻¹∇D)` gradient rows and Hessian-chain Laplacians.
- Single-particle fast path: the Sherman–Morrison column identity gives
  the Metropolis ratio as one O(N) dot product against the cached inverse,
  with an O(N²) rank-1 inverse update on accept and per-sweep `rebuild`
  re-anchoring (the K-rebuild policy).
- `Backflow` (Kwon–Ceperley–Martin quasiparticle displacement,
  electron-gas shape preset): full Jacobian/Laplacian chains; `λ = 0`
  reproduces the plain determinant bit-exactly. With backflow active
  `delta_log` is a full recompute, as the literature prescribes.
- Slater–Jastrow composes through the unmodified `Product` combinator.

Validated domain (exact statements, see `tests/variational/`):
`GaussianTrap` at `α = ω/2` gives `E_L ≡ 3Nω/2` to machine precision (zero
variance) through the full Metropolis pipeline; `HarmonicJastrow` is the
exact ground state (`E₀ = 3aN(N−1)`) of the pair-harmonic trap
`k = 4a²N`; the exact-HO-shell `SlaterDeterminant` is zero-variance at
every closed shell (E₀ = 3ω/18ω/60ω for 2/8/20 electrons) through the LU
path and through the kernel; Sherman–Morrison updates match fresh LU
(ratios and log-dets ≤ 1e-12, entrywise inverse at the conditioning
floor); `delta_log` matches full recomputes at the scale-aware machine
floor `16ε(1+|ln|ψ||)`; every gradient (incl. GTO exponents/coefficients
and the backflow scale) agrees with central finite differences; `λ = 0`
backflow is bit-exact; same-seed runs are bit-identical; the He-4-like
confined McMillan droplet respects the rigorous bound
`E ≥ −ε·N(N−1)/2` and the Slater–Jastrow fermion droplet respects
`E ≥ E₀(H₀)` under a repulsive pair, both with multi-seed z-score
consistency.

What exists (layer L2, parameter optimizers as an outer loop):

- `BlockStats`: block-moment accumulator (energy, variance, centered
  force `S_k = ⟨Ȯ_k E_L⟩`, SR metric `G_kl = ⟨Ȯ_k Ȯ_l⟩`, three-point
  moment `T_kl` for the linear method), fed per sweep by
  `VmcKernel::collect_block_stats`; importance-weighted pushes make
  deterministic quadrature statistics possible for theorem-level tests.
- `StochasticReconfiguration` (Sorella natural gradient,
  `(G + λ·diag G) Δp = −ε S` on `nalgebra` Cholesky) and `LinearMethod`
  (Umrigar–Nightingale generalized eigenproblem on the linearized
  displacement basis, symmetric reduction via Cholesky +
  `SymmetricEigen`), both with a diagonal trust-region shift
  (escalate-and-retry on rejected steps) and patience-based convergence
  on the natural force norm; `VmcKernel::update_wave_function_params`
  applies/reverts parameter updates with walker re-anchoring and
  rollback on out-of-domain steps.
- Validated: SR and LM converge to the closed-form optimum
  `α* = ω/2` of the one-particle Gaussian trap against quadrature-exact
  statistics; the LM predicted energy never exceeds the current block
  energy (subspace convexity); the force vanishes for an exact state
  (zero-variance principle on the statistics layer), deterministically
  and through the Metropolis kernel; trust-region escalation/relaxation
  and input rejection; SR improves the two-parameter
  Gaussian×McMillan LJ droplet beyond noise with physical parameters
  throughout.
#### Sorella (1998) and the F4-W6 optimizer algebra (Phase H)

The corpus paper `docs/ref/md/vmc/sorella-1998-sr/` is *Green function Monte
Carlo with stochastic reconfiguration* (PRL **80**, 4558), whose Eqs. (7)-(10)
fix a reconfiguration of walker weights `p_j` against a fixed distribution
`w^f` through the linear system `S alpha = f` with
`S_kl = <O^l O^k>_f - <O^l>_f <O^k>_f` and
`f_k = <O^k>_w - <O^k>_f`. That double-ensemble machinery is **not**
implemented here: `kernel/gfmc.rs` is a diffusion wrapper, not a reconfiguring
GFMC. What the crate does implement is the VMC form of the same covariance
algebra, Eqs. (A3)-(A5) of Carleo & Troyer (2017) -- `S_kk'` with the mean
subtracted, `F_k = <E_L O_k*> - <E_L><O_k*>`, the regularised solve and the
`lambda(p) = max(lambda0 b^p, lambda_min)` shift. The two papers therefore
agree on `S` and disagree on `f`; the mismatch is recorded here rather than
papered over, and `sr.rs`'s header now states that the update rule follows
Carleo & Troyer while the natural-gradient idea is Sorella's.

One real defect was found and fixed: `stats.force()` is the covariant gradient
`S = (1/2) dE/dp`, so the Newton right-hand side must be `2S` for the module's
own `H delta = -2S` convention. With the Fisher model (`H = 2G`) the old code
returned `-0.5 G^-1 S` where the documentation promised `-G^-1 S`; the step is
now exactly the natural gradient. No other test in the repository drives
`Newton::new`, so the fix has no regression surface.

The anchor lives in `tests/variational/optimizer_lattice.rs`: an eight-site
J1-J2 ring at the Majumdar-Ghosh point `J2 = J1/2`, trial
`psi(s) = (-1)^{n_A} exp(alpha A + beta B)`, every configuration of the
`S^z = 0` sector enumerated, so the block statistics are exact. Dense ED gives
`E0 = -3N/8 = -3.000000000000` (deviation `< 1e-10`); an independent coarse
grid search gives the variational minimum `-2.956483676111` at
`(alpha, beta) = (-0.973699, -0.411579)`, `0.04352` above `E0`, and SR lands on
it to `2e-12` with `Var = 9.381e-2` and `cond(G) = 8.76e2`. A learning-rate
scan (0.05/0.10/0.20/0.40/0.80/1.20) reaches the same energy from below 0.4 and
stalls at 0.8/1.2 (trust region rejecting steps); the best measured rate is
`0.40` in 37 accepted steps, and the variance path is non-monotone (minimum
`6.99e-2` at step 3 against `9.38e-2` at the energy optimum), which is why the
energy and variance objectives are separate entry points. The Fisher-Newton
step matches `-G^-1 S` to `1e-12` after the fix, and the energy-weighted step
is a verified descent direction (`dE = -6.936e-1`).

Structural gaps: Newton is an extension neither paper contains (the
energy-weighted Hessian model keeps `E_L`-weighted three-point curvature, it is
not the exact Hessian), `VarianceMinimization` has no analytic gradient (the
`WaveFunction` trait carries no third-order chain) and its `Config = Positions`
bound excludes lattice spins, so the new lattice anchor covers SR and Newton
only, and the Sorella reconfiguration itself remains out of scope.

- `VarianceMinimization` (third L2 entry point): Umrigar-style
  correlated-sampling variance minimization. Reference configurations
  carry their sampling-measure density (`ReferenceSample`), the
  reweighted two-pass local-energy variance is the objective, and the
  search is `argmin`'s Nelder–Mead simplex (mature-crate policy; the
  objective's parameter gradient would need third-order chains the
  `WaveFunction` trait deliberately does not carry, hence derivative-free).
  Out-of-domain candidates cost a finite penalty the simplex walks
  around. Validated: the objective reproduces the closed form
  `Var(α) = c(α)²·3/(8α²)` on uniform-grid samples (the importance base
  weight makes the reweighting exact quadrature at any candidate) and
  vanishes at the exact state; Nelder–Mead converges to `α* = ω/2`
  deterministically and, on kernel-sampled configurations from a poor
  start, reduces the variance by more than an order of magnitude.

What exists (layer L3, diffusion Monte Carlo):

- `DmcKernel`: the walker population as solver-internal state (one
  `step()` = one imaginary-time step over the whole population).
  Drift-diffusion moves `R' = R + τb + √τ·χ` with drift `b = ∇ln|ψ_T|`,
  Metropolis-accepted against the exact Green-function ratio
  `ln A = 2Δln|ψ| + (|D_fwd|² − |D_bwd|²)/2τ` (backward displacement
  `R−R'−τb(R')` — sign load-bearing, see VALIDATION.md); branching
  `⌊g+u⌋` with `g = exp(−τ(E_L−E_T))` and a population-safety cap;
  classic `E_T = E_ref − ln(N/N_target)/τ` feedback on an EMA reference
  energy; forward-walking pure estimators through per-walker lineage
  rings and a pending-measurement ring (a measurement is credited once
  per surviving descendant line — descendant weighting by construction).
  Versioned checkpoints (`qmc-rs-dmc-v1`) serialize the full state
  including lineage for bit-identical replay.
- Fixed-node enforcement: `WaveFunction::sign` exposes the trial amplitude
  sign (default `+1` for nodeless ansätze; Slater determinants return the
  determinant sign). `DmcKernel` rejects drift-diffusion proposals that flip
  the sign, and counts them via `node_rejections()`.
- Validated: DMC converges to the **derived** exact ground state
  `E₀ = (3/2)(ω + √(ω²+2k))` of the two-particle trap-plus-repulsive-pair
  system from a deliberately approximate nodeless trial state (CM/relative
  separation, fully derived in the test), strictly closer than VMC at the
  same ψ_T; for the exact ψ_T the entire machinery reduces to an identity
  (mixed = pure = E₀ at 1e-10); the population-control bias shrinks from
  N_w = 8 to 64 at equal walker-step budgets; same-seed bit-identical
  runs, checkpoint round-trip/replay, and loud rejection of corrupt or
  mismatched snapshots and invalid constructor inputs. Fixed-node DMC
  reproduces the exact two-spinless-fermion harmonic-trap energy
  `1s + 2p = 4ω` from the signed determinant, with node crossings rejected.
- Scheduler integration: `GfmcKernel::from_dmc` exposes the same branching
  propagator as a first-class Carlo.rs task (`GfmcMixedEnergy`,
  `GfmcPureEnergy`, population, acceptance, birth/death and node-rejection
  columns). The exact-state test drives it through `Run::from_parts` and
  recovers `E0` at `1e-10` with unit branching growth.
- Symmetry-projected excited states: `OddHarmonicTrap`
  (`psi = x exp(-alpha |r|^2)`, `alpha = omega/2`) is the exact first
  excited state along `x` of the 3D harmonic trap. Fixed-node DMC in its
  nodal pocket reproduces `5 omega / 2` with zero variance and rejects
  node-crossing moves.
- Validated domain: nodeless (bosonic) trial states, the fixed-node
  two-fermion trap anchor, and the symmetry-projected first excited trap
  state. The systematic fixed-node error for approximate multi-fermion
  nodal surfaces is not characterized yet.

What exists (layer L4, path-integral ground state):

- `correlated_energy`: shared-configuration energy differences with
  reweighting (Gubernatis et al. 2016, Appendix N), batch-means stderr and
  Kish effective samples; validated on the Gaussian trap against the
  analytic difference with a variance below independent sampling.
- `PigsKernel<W>`: a path of `M+1` beads with `Ψ_T` at both ends, a
  trapezoid potential rule, single-bead uniform-displacement Metropolis, a
  collective half-path slithering move, a true end-regrowth reptation move
  (drop one end; regrow at the other from the kinetic Gaussian), and
  fixed-node rejection of end-bead sign changes. `measure_energy()` returns
  the center-bead local energy.
- Validated on the 3-D harmonic trap `ω = 1.2`: the exact Gaussian trial
  gives `E_L = 3ω/2` to machine precision for every configuration; a
  deliberately wrong trial (`α = 0.3` instead of `0.6`) still projects the
  center-bead variance to the ground-state `1/(2ω)` (sampled within the
  0.06 test tolerance; the exact discretized path variance for `M = 64`,
  `β = 6` is 0.4162 versus the ground-state 0.4167).

Not there yet: reptation (L4), NQS/t-VMC (L5,
mature-crate autodiff decision).
Architecture and layer plan: [`research/vmc/DESIGN.md`](../research/vmc/DESIGN.md).

## Analytic continuation (Maximum Entropy)

`qmc_rs::analysis::maximum_entropy` recovers a non-negative spectral
function from `G = K A` with Gaussian errors by maximizing
`Q = alpha S(A) - chi^2/2`, where `S` is the relative entropy with respect
to a supplied default model. The Newton iteration works in `u = ln(A/m)`,
and `alpha` is selected from a grid by the classical `chi^2 ~ N_tau`
criterion.

```rust
use qmc_rs::analysis::{maximum_entropy, maximum_entropy_svd, MaxEntInput};
// omega, kernel (row-major, includes the frequency quadrature weight),
// values, errors, default, and the alpha grid are caller-supplied.
let solution = maximum_entropy(&input).expect("Maximum Entropy");
let regularized = maximum_entropy_svd(&input, 1e-10).expect("Bryan SVD");
```

`maximum_entropy_svd` is the Bryan variant: it projects `u = ln(A/m)` onto
the right singular vectors of the whitened kernel and keeps singular values
above `rcond * sigma_max`, which removes the null-space directions that make
the plain Newton system ill-conditioned at small `alpha`.

Both variants are validated on a synthetic two-peak spectrum: the selected
`alpha` gives `chi^2` near the number of data points, the spectrum stays
non-negative, and the first moment is recovered within the default-model
tolerance.

## Building your own model

The solvers above are not tied to the benchmark geometries used in this
document: each one takes its model as an argument. The relevant entry points,
grouped by what the model is made of:

| The model is ... | Supply | Consumed by |
|---|---|---|
| a graph plus one coupling | `CsrGraph::from_edges(n, specs)` with `EdgeSpec::new(i, j)` (or `EdgeSpec::typed(i, j, kind, weight)` for bond classes) | Heisenberg worm and SSE, SU(N) directed loop, TFIM worldline/worm, Bose–Hubbard PIMC |
| a graph plus `t`, `U`, `mu` | `HubbardModel::new(graph, t, U, mu, beta, slices)` | DQMC, lattice CT-INT/CT-AUX, AFQMC |
| arbitrary bond operators | `GeneralPostMeasurementHeisenberg::new(vec![((i, j), vec![BondOperator])], model, slices, ...)` | post-measurement SSE |
| symmetric one-body matrices | `PolaronModel::from_matrices(bath, impurity, U, beta)`, `HolsteinLattice::from_matrix(one_body, flavors, omega, g, beta)`, `KeldyshModel::from_matrices(bath, couplings, eps, U, contour)` | CDet, electron–phonon CT-INT, Keldysh CT-INT |
| a bath of levels | `SiamModel::new(eps_d, U, beta, vec![BathLevel])` | CT-INT/CT-AUX/CT-HYB SIAM solvers |
| a hybridization function | any `impl Hybridization` (`TabulatedGreen`, `ClosureBath`, or your own) | dressed second-order, inchworm, DMFT |
| a lattice density of states | `impl LatticeModel` (`BetheLattice`, `BoxLattice`, or your own `hilbert_transform`) | DMFT (`DmftConfig<L>` is generic) |
| a Lindbladian | `LindbladModel::new(H, vec![jump_operators], dt)` | quantum trajectories |
| a set of bonds | `RvbWavefunction::from_bonds(n, &[(i, j)])` | RVB VMC |

Conventions that matter when supplying a model:

- `CsrGraph` is symmetric and unweighted; an edge is unique (`from_edges`
  rejects duplicates and out-of-range endpoints). `EdgeSpec::weight` is a
  multiplicative bond scale, and `kind` is a user-defined bond class that the
  algorithms do not reinterpret — neither is a geometry hint.
- The matrix constructors expect real symmetric matrices; the chemical
  potential and the impurity level sit on the diagonal. Asymmetry,
  non-finite entries and dimension mismatches are rejected as
  `InvalidParameter`, so a silent transpose cannot pass.
- `Hybridization` and `LatticeModel` are traits: a DMFT loop can be run on a
  lattice that is not the Bethe lattice, and the impurity solver is generic
  over its input.
- The post-measurement kernel is the most general operator interface: any list
  of non-overlapping bonds, each carrying real symmetric `BondOperator`s
  (four diagonal entries plus an exchange). Its limitations are stated in that
  section — the general mixed kernel is validated for mixed-sublattice bonds,
  and the same-colour NNN triplet is still open.

What is still hard-wired, and why: multi-orbital impurity problems (the
hybridization expansion is single-orbital), phonon dispersion (the e-ph kernel
is one local Einstein mode), long-range Coulomb (contact `U` only), and
real-frequency output (all impurity solvers are imaginary-time; analytic
continuation is a separate module).

## Coupling conventions

An explicit `lambda`, `lambda_xy`, `lambda_x`, `lambda_y`, or `lambda_z`
always takes precedence.

For the sharp-cutoff power-law convention:

```text
lambda_l = 2 alpha_l omega_c / s.
```

For one mode with `g_l S_l (a + a^dagger)`:

```text
lambda_l = g_l^2 / omega0.
```

For standard Rabi coupling `g_sigma sigma_z (a + a^dagger)`, use
`g_sigma`, giving

```text
lambda = 4 g_sigma^2 / omega0.
```

Using `g` in the Rabi model instead means that `g` multiplies `S_z`.

The JC retarded flip weight is `lambda`; the XXZ exchange-vertex weight is
`lambda_xy / 2`; XYZ exchange and pair-flip weights are respectively
`(lambda_x + lambda_y)/4` and `abs(lambda_x - lambda_y)/4`.

## Common parameters

```text
beta                    required inverse temperature
model                   jc | rw_crw | xxz | xyz | rabi
bath                    single | powerlaw | tabulated
C                       optional positive diagonal shift
h_z                     diagonal field in the sampled basis
diagonal_proposals      fixed proposals per measured sweep
directed_loops          fixed closed loops per measured sweep
max_loop_steps_factor   loop safety limit multiplier
adaptive_schedule       warmup-only work adaptation
adaptation_interval     warmup adaptation window
correlation_samples     random origins for C_z(beta/2)
validate_each_sweep     expensive invariant checks
```

Bath-specific parameters:

```text
single:     omega0
powerlaw:   s, omega_c
tabulated:  bath_omegas="...", bath_weights="...", explicit lambda*
```

## Carlo.rs adapters for the new solvers

The nine solvers added in this round are reachable from the same
`Scheduler` / `FromParams` entry path as the original families. Each adapter is
a thin `MonteCarlo + FromParams` wrapper in the family's own `mc` module, so it
stays inside the adapter layer enforced by `tests/architecture.rs`.

| Adapter | Module | Parameters (defaults) | Observables |
|---------|--------|-----------------------|-------------|
| `WormHeisenberg` | `lattice::worm::mc` | graph (`topology`, `L`, `Lx`, `Ly`, `pbc`, `edges`), `beta`, `J` = 1, `correlation` = first bond | `HeisenbergWormEnergy`, `...Correlation`, `...InsertionAcceptance`, `...MeanOrder` |
| `SuNLoop` | `lattice::directed_loop::mc` | graph, `beta`, `J` = 1, `colors` = 2 | `SuNLoopAverageSign`, `...MeanOrder`, `...Energy`, `...EnergyFromPairs` |
| `RotatedMeasurement` | `lattice::sse_heisenberg::mc` | graph, `beta`, `J` = 1, `slices` = 64, `measured` (`"0-1,2-3"`), `bond_operator` = `singlet` / `triplet` / `diag:d0,d1,d2,d3,e`, `correlation` | `RotatedMeasurementEnergy`, `...Sign`, `...Weight`, `...SliceCorrelation` |
| `InchwormSiam` | `impurity::fermionic::mc` | `beta`, `U`, `eps_d` = -U/2, `bath` = `-0.5:0.6,0.5:0.6`, `slices` = 256, `max_rungs` = 1, `oca` = false | `InchwormDensity`, `...DoubleOccupancy`, `...HartreeShift`, `...DeterminedFraction` |
| `DmftBethe` | `impurity::fermionic::mc` | `beta`, `U`, `half_bandwidth` = 1, `solver` = `second_order` / `hubbard_atom` / `ctint`, `max_iter` = 100, `tol` = 1e-10, `mixing` = 0.5 | `DmftDensity`, `...Residual`, `...Iterations`, `...SigmaIw0` |
| `CdetPolaron` | `diagrammatic::mc` | `sites`, `t_c`, `t_d`, `eps_d`, `mu`, `U`, `beta`, `max_order` = 6, `channel` = `partition` / `local-green`, `window`, `green_tau`, `warmup_per_measure` = 200, `sweeps_per_measure` = 400 | `CdetPartitionRatio`, `...GreenAtTau`, `...AverageSign`, `...BathNumber` |
| `EpCtintHolstein` | `diagrammatic::mc` | `sites`, `flavors`, `t`, `eps`, `omega`, `g`, `beta`, `sweep_proposals` = 16, `measure_block` = 10 | `EpCtintEnergy`, `...Density`, `...BosonOccupation`, `...AverageSign` |
| `KeldyshRealTime` | `steady::mc` | `energy` = -0.3, `coupling` = 0.8, `U` = 0, `beta` = 5, `max_time` = 4, `bath`, `origin`, `offsets`, inner `thermalization` / `measurements` / `bins` / `max_order` | `KeldyshDensity`, `...AveragePhase`, `...Order`, `...Acceptance`, `...Lesser` / `...LesserImag`, `...Greater` / `...GreaterImag` |
| `LindbladTrajectory` | `steady::mc` | `model` = `two_level` / `driven` / `chain`, `dt` = 0.01, `trajectories` = 1, `steps` = 10, `gamma` = 0.1 | `TrajectoryPopulation0` / `...1`, `...Entropy`, `...JumpRate`, `...Norm` |

```rust
use qmc_rs::prelude::*;

let mut params = Params::new();
params.set("L", 4);
params.set("beta", 2.0);
params.set("J", 1.0);

let config = RunConfig {
    thermalization_sweeps: 200,
    measurement_sweeps: 2_000,
    binsize: 20,
    ..Default::default()
};
let results = Scheduler::new(RayonBackend::new(1), config).run_one::<WormHeisenberg>(&params);
```

Three driver semantics are worth knowing before reading the error bars:

- **Sweep-driven** (`WormHeisenberg`, `SuNLoop`, `RotatedMeasurement`,
  `EpCtintHolstein`, `LindbladTrajectory`): every `sweep` advances the chain and
  `measure` publishes the current estimate, so ordinary `RunConfig` bins apply.
- **Solve-once** (`InchwormSiam`, `DmftBethe`, `KeldyshRealTime`): the first
  `sweep` runs the whole solver and caches the solution; later sweeps are
  no-ops and `measure` republishes the same numbers. Use
  `measurement_sweeps: 1` — extra sweeps add no statistics and the reported
  standard error is zero by construction. DMFT reports its outer iteration
  count through `DmftIterations`.
- **Chunked** (`CdetPolaron`): the CDet sampler borrows its model and has no
  single-step API, so each `sweep` builds a sampler and runs one independent
  chunk (`warmup_per_measure` discarded, `sweeps_per_measure` measured). The
  chunks are independent, so `RunConfig` bins need no autocorrelation
  correction, but the outer thermalization must be zero.

Criterion benches live in `benches/` (one per sweep-driven solver plus the
CT-INT impurity chain) on a 4x4 or 6x6 lattice. Reference costs on the
validation machine: SSE 4x4 `beta = 2`, `M = 64` — 28 µs/sweep; Heisenberg worm
6x6 `beta = 2` — 461 µs/sweep; SU(3) loop 4x4 `beta = 1` — 28 µs/sweep; CT-INT
two-level bath, 32 proposals — 6.3 µs/sweep; rotated measurement 4x4
`beta = 2`, `M = 64` — 1.2 s/sweep (the joint exchange-pair move enumerates the
marginal over trace states, so it is a research-speed sampler, not a production
one). `tests/scale_smoke.rs` runs the release-only size smoke (8x8 SSE with
`M = 256` and 400 warm-up sweeps, 6x6 worm, 4x4 SU(3), CT-INT): 47 ms, 192 ms,
13 ms and 4.6 ms respectively for 200 sweeps.

## Production-scale anchors (release only)

Fifteen samplers now carry release-only scale tests: `tests/scale_lattice_prod.rs`
(Heisenberg worm, SU(N) loop), `tests/scale_lattice_boson_prod.rs` (Bose-Hubbard
winding worm, TFIM bond worm), `tests/scale_impurity_prod.rs` (inchworm, DMFT),
`tests/scale_impurity_p2.rs` (CT-INT, CT-AUX, `CtiGeneral`), `tests/scale_mixed_p2.rs`
(Holstein CT-INT, rotated measurement, GFMC), `tests/scale_steady_prod.rs` (Keldysh,
trajectories), `tests/scale_fermion_prod.rs` (DQMC, CDet). They are compiled to an
empty target in debug builds, so the default count is unchanged; run them with

```text
CARGO_INCREMENTAL=0 cargo test --release -p qmc-rs --test scale_lattice_prod -- --nocapture
```

Measured on a 72-core host (2026-11-16, `8ab3a71` plus the wave-2 anchors):

| solver | configuration | cost | physical check |
|---|---|---|---|
| Heisenberg worm | 8x8 torus, beta=2 | 1.17 ms/sweep | E/site -0.5329 (SSE -0.6073, deficit reported) |
| SU(N) loop | 4x4 SU(3), beta=1 | 0.055 ms/sweep | E/site -2.519, sign 0.027 |
| inchworm | U=1, beta=2, 256 slices | 1.89 s/solve | density 0.499998 (ED 0.500000) |
| DMFT | U=1, beta=8, mixing 0.5 | 306 ms/solve | 48 iterations, residual 6.4e-11 |
| Keldysh CT-INT | U=0, beta=5 | 0.0007 ms/sweep | n = 0.631519555 (exact) |
| trajectories | 2000 trajectories, dt=0.05 | 0.0042 ms/trajectory | entropy 0.3435 +/- 0.0078 |
| DQMC | 4x4, beta=2, U=2 | 1.83 ms/sweep (cached) | E/site -1.5239; 124.6x over reference |
| CDet | M=4, beta=2 | 0.89 us/sweep | Z/Zc 0.71450 (ED 0.70838) |

The Heisenberg worm's periodic-lattice deficit **was** 0.074 in E/site on
4x4/6x6/8x8, with `toggle_acceptance()` exactly zero: the single-operator type
toggle cannot close on a torus because the state change has no partner to absorb
it. `fix(QMC): loop-segment type flip` replaced it with the deterministic-loop
decomposition of the `n` operator gaps (union-find over `(gap, site)`, then a
Swendsen-Wang half-probability negation of each loop); an operator flips its type
exactly when its input and output endpoints land in oppositely negated loops, so
every bond stays antiparallel and the string closes by construction. The
partition depends on the bond indices only, so the move is weight neutral and
accepts with alpha = 1. Acceptance is now 0.9994-1.0000 and the periodic
energies agree with SSE:

| lattice | worm E/site | SSE | z |
|---|---|---|---|
| 4x4 torus, beta=2 | -0.64878 +/- 0.01669 | -0.65241 +/- 0.00227 | 0.22 |
| 6x6 torus, beta=2 | -0.61556 +/- 0.01305 | -0.61468 +/- 0.00150 | 0.07 |
| 8x8 torus, beta=2 | -0.60930 +/- 0.01239 | -0.60733 +/- 0.00113 | 0.16 |

The open boundaries keep agreeing to 0.0018-0.0079. The loop flip costs
`O(n * sites)` per sweep, which moved the 8x8 sweep from ~12 ms to ~21 ms.

The other seven solvers of this wave add:

| solver | configuration | cost | physical check |
|---|---|---|---|
| Bose-Hubbard worm | 4x4 torus, beta=2 | 0.22-0.28 ms/sweep | density 1.037, `<W^2>` 2.45 |
| TFIM bond worm | 8x8 torus, beta=2 | 0.72 ms/sweep | `G(0,0->0,1)` 0.9460 vs SSE 0.9361 |
| CT-INT (16 orbitals) | beta U=3 | 11 us/sweep | density z 0.73, double z 0.57 |
| CT-AUX (16 orbitals) | beta U=15 | 141 us/sweep | density z 0.56, sign 1.000 |
| `CtiGeneral` | 6 parameter points | 1.8-51 us/sweep | worst z 1.73 against ED |
| Holstein CT-INT | 12 sites, 2 flavours, beta=4 | 5.6 us/sweep | g=0 density exact to 1e-10 |
| rotated measurement | 4x4, beta=1 | 1.18 s/sweep | `<Sz0 Sz1>` -0.25 exactly |
| GFMC (lattice) | 4/6/8 sites | 0.07-0.13 ms/step | within 2% of E0, never below it |

Two of them are explicitly cost-limited and the docs say so: the rotated
measurement resamples the trace state by enumerating `2^sites`, so 6x6 would need
about 15 days per sweep (the test asserts that extrapolation instead of pretending
the size is runnable), and the Holstein CT-INT cost grows quadratically with the
expansion order (`beta=4`, `g=0.6` reaches 233 ms/sweep). GFMC carries a real
~0.3-1.5% short-time plateau that does not vanish with longer projection, so its
anchors assert `E >= E0`, `E < E_trial` and `|E - E0| < 2%` rather than a
z-score it cannot meet.
## Production-scale anchors, wave D1 (release only)

The wave above covered fifteen samplers at their validated operating points.
This wave pushes the remaining fifteen implemented-and-validated packages to the
same bar, in four release-only files:

```text
cargo test --release -p qmc-rs --test scale_lattice_w4    -- --nocapture
cargo test --release -p qmc-rs --test scale_impurity_w6  -- --nocapture
cargo test --release -p qmc-rs --test scale_variational_w5 -- --nocapture
cargo test --release -p qmc-rs --test scale_resummation_d1 -- --nocapture
cargo test --release -p qmc-rs --test scale_steady_w7    -- --nocapture
```

`F1-W4` — compact operator storage. The `u32` encoding (`0` null, `2*bond+1`
diagonal, `2*bond+2` off-diagonal) is exactly 4x smaller than the wide
representation at every size tested, and the two sessions are bit-identical
(`energy().to_bits()`, order, every spin, every acceptance counter):

| lattice | slots | sweep cost | E/site | compact vs wide |
|---|---|---|---|---|
| 4x4 | 96 | 0.035 us | -0.64828 +/- 0.00580 | bit-identical |
| 8x8 | 384 | 0.339 us | -0.60838 +/- 0.00279 | 6144 B -> 1536 B (4.00x) |
| 16x16 | 1536 | 4.981 us | -0.59435 +/- 0.00174 | 24576 B -> 6144 B (4.00x) |

Saturation is the sharp edge here: at `M = 512` on 16x16 the mean order is 503.4 of
512 slots (98% of the ceiling) and E/site reads -0.483 against an un-truncated
-0.606, so the scale test asserts the *truncation* rather than pretending the
number is converged.

`F1-W5` — Binder cumulants on real QMC data. The machinery is exercised
end-to-end (4x4/6x6/8x8, beta = 0.5 .. 3): U4 falls from 0.35 to 0.09 as
temperature rises, the crossing series does **not** converge (Tc drifts
0.455 -> 0.850), and the data collapse through that anchor gives chi2/point 11.26.
That is the correct outcome and is documented as such: the 2D Heisenberg model
has no finite-temperature U4 fixed point (BKT), so a non-convergent crossing is
the physics, not a defect.

`F1-W6` — per-bond power-law couplings. `K_{3,3}` at beta=2, six chains x 20000
sweeps: alpha=1 E = -5.25362 +/- 0.01135 (ED -5.24707, z = -0.42), alpha=2
E = -10.18703 +/- 0.00814 (ED -10.17865, z = -0.52), sign exactly 1, operator
string consistent. Cost grows 7.73x for 4x the bonds (near-linear in the bond
table).

`F1-W7` — parallel deterministic-loop builder. The labels are bit-identical to
the serial build for 1/2/4/8 threads at every size, but the speedup is **not**
there: 8x8 runs at 1.00/1.03/0.89/0.73x, 16x16 at 1.41/1.28/1.17/1.38x. The
builder is a linear scan with predictable branches, so the rayon fork-join, the
per-chunk vector collection and the serial reduction cost more than the union
work it parallelises. The test therefore asserts correctness only and records
the timings as characterisation.

`F2-W3` — three-orbital Kanamori at beta = 2 and 4. U=0 reproduces the finite-bath
ED to |z| <= 1.76 on every orbital; U=2 keeps sign exactly +1 and stays physical
(densities in [0, 2], doubles in [0, 0.02]). Cost 0.009-0.019 ms/sweep.

`F2-W4` — 3- and 4-orbital CT-HYB. Four orbitals at beta=2: total density
4.068 +/- 0.018 against ED 4.017 (z = +2.93), 0.012 ms/sweep, sign +1. The
four-orbital total is at the edge of the |z| < 3 window, which is the honest
statement: eight spin orbitals is where the estimator's variance starts to
matter.

`F3-W4` — zero-temperature projector on 4- and 6-site rings. The scale test
asserts the stack cap of eight sites on larger tori. The 6-site ring ED has
`E/site = -0.90157614`, double occupancy `0.180816`, and residual `2.29e-14`.
The 4-site ring anchor checks `|E - E0| < 2e-2` and `E >= E0 - 3 sigma`.

`F4-W1` — RVB covering enumeration. The counts follow `(N-1)!!` exactly
(3/15/105/945/10395 for N = 4..12) and N=16 is refused with
`field 'coverings' - more than 200000 perfect matchings`. SR lowers the N=8 ring
energy monotonically; the exact covering sum is not tractable at N=16 and the
test says so instead of extrapolating.

`F4-W2` — MPS bond dimension. The exact bond dimension is the Schmidt rank of
the cut: N=8 needs D=16 and reaches 1.332e-15, N=10 needs D=32 and reaches
4.441e-15; the N=12 chain has centre-cut rank 64, so D=8 leaves +4.635e-5 and
D=64 reaches -9.770e-15. Amplitude cost scales like O(N D^2): N=16 at D=64 is
24.5x the D=2 cost for 364x the contraction work.

`F4-W3` — power-method projection. N=4 and N=8 rings reach the dense ED ground
state; per-row matvec is 37-41 ns at N=4/N=8, and the cost of retaining levels
grows with the Gram-Schmidt work rather than with the matvec.

`F5-W4` — resummation at production series length. The diagonal Pade solve is
exact to 1e-8 up to twenty terms (e^z at [9/9] gives 2.718281828459045, error
0.0e0) and then trips the pivot guard at [11/11] (pivot 7.9e-13 of the largest
entry) and [14/14] — a loud `SingularSystem`, never a plausible wrong number. A
degree-one Borel transform must be fitted at [0/1]: over-fitting it at [9/9] is
rank deficient and refused. Wynn's epsilon acceleration reaches ln 2 to 3.3e-15
at order 9 (naive 40-term sum is off by 1.23e-2) and reports its own degeneracy
at orders 13 and 19. Build cost 0.47-1.15 us, evaluate 35-59 ns, Borel evaluation
0.23-0.46 us.

`F6-W2` — Keldysh inchworm contour scaling. At U=0 the density is the closed form
0.631519555 exactly and no contour moves it; at U=0.2 the strict windows hold on
grids no finer than the validated 0.13 spacing and on contours no longer than
T_max=4 (density -3.3e-3 .. -7.5e-3, `G^<` 7.6e-3 .. 1.2e-2, CT-INT z 2.30/2.90).
Finer grids (dt=0.05, 10.2 s/solve) and longer contours (T_max=6) are recorded as
characterisation: the segment bookkeeping bias grows with 1/dt, which is the same
1.70% effect already documented between dt=0.2667 and 0.1333.

`F6-W3` — weak-measurement strength scan. The energy moves monotonically from the
unmeasured thermal value (-1.54425 +/- 0.00360 at mu=0) toward the projective
value (-1.26610 +/- 0.01424 at mu=40), sign stays exactly +1 at every mu, loop
acceptance stays above 0.99.

`F6-W4` — NNN triplet class. beta=2: `<H>` -1.62092 +/- 0.00160 (ED -1.624609,
z 2.31), `<Sz0 Sz2>` 0.07071 (ED 0.070902, z 0.39), sign 1; beta=4: `<H>`
-1.93886 +/- 0.00774 (ED -1.945973, z 0.92).

`F6-W7` — trace-state energy estimator. At mu=0 the estimator and the
`-d ln Z / d beta` value agree to 4.4e-16; as beta grows the gap between the two
is printed (`gap * beta`, `gap * beta^2`) rather than assumed to scale, because
they estimate different quantities at finite beta.

## Phase E anchors (2026-11-18)

Closes the ten `validated=partial` packages. Eight gained independent anchors; two keep
`partial` but now carry a quantitative boundary (no tolerance was relaxed):

- **F2-W6** — one `sign_stabilization` path shared by CT-INT, CT-AUX, CT-HYB and the
  multi-orbital solver. Turning the schedule on/off leaves the same-seed trajectory
  bit-identical, so stabilization is bookkeeping only. At the atomic limit with `βU=8`,
  `⟨sgn⟩ = 1.2513e-5`, amplification `7.9917e4`, a 1% estimate costs `6.3867e13` samples,
  and the cost grows as `e^{3βU}` (measured `1.6792e5` at ×1.5, `2.7444e10` at ×2).
- **F3-W1** — the coupled FFT sampler is still sign-limited, but the window is now stated
  as a law: `amplification ≥ 60·sqrt(β)·U²` and `N(3σ) = 9·amplification` for
  sites ∈ {4,6}, β ∈ {0.25,0.5}, U ∈ {0.5,1,2}. Phase G measures the production reach:
  over sites ∈ {6,8}, β ∈ {0.5,1}, U ∈ {1,2} the average phase falls from `3.92e-2` to
  `3.23e-3`, so `N(3σ)` runs `5.9e3..8.6e5`; at `0.06-0.09 ms` per sweep a three-sigma
  answer costs `0.3..52.3 s` (`tests/scale_fermion_fft.rs`, release). The boundary is a
  budget, not a wall — `partial` is kept for the β ≥ 1 estimator systematic, not for
  machine time.
- **F3-W3** — the 4-ring `U=2` bias is `+0.01478 ± 0.00162` (z = 9.1) on a 16-seed
  rerun, not `+0.020042` (z = 41.26): that error bar was ~4.5× too small. It is
  bit-identical with the constraint switched off, has no `dt` trend
  (`+0.0077/+0.0111/+0.0103/+0.0138` at `dt = 0.05..0.00625`), and does not scale as
  `1/N` (`200/800/3200` walkers → `+0.0161/+0.0140/+0.0115`), so resampling — which
  discards the trial-overlap measure every sweep — is the remaining suspect
  (`N_eff < N/2` adaptive resampling gives `+0.0053 ± 0.0018` but breaks the frozen
  `Path` fingerprints). Back propagation is implemented and fixes the two-body
  estimator: mixed double occupancy `0.150..0.157` → back-propagated `0.117..0.123`
  vs ED `0.113270460`; the energy offset is unchanged, so the package stays partial.
- **F3-W5/F3-W6** — many-electron propagator against the dense inverse and the free
  partition function; extended Hubbard (V terms) 4-ring ED and two-site analytic.
- **F4-W5/F4-W6** — block power recovers the three lowest states of n = 4/6/8 rings with
  orthogonality ≤ 1.4e-16; Newton converges in 9 steps where natural gradient needs 69,
  to the same `E = −2.771534223765`.
- **F4-W7/F4-W8** — reptation histograms match exact `|ψ|²` (`χ²=12.78/df5` and
  `χ²=22.02/df19`; local-move control `χ²=4.4e5`), and analytic NQS gradients agree with
  finite differences to `1.607e-8`, reaching ED energies on n = 8/10/12 chains.
- **F5-W1** — `zero_returns`/`exact_irreducible_split` classify the second-order
  topologies, and the tadpole chain reproduces the exact g⁴ imaginary part.

## Phase F anchors (release only)

The eight packages closed in Phase E are now `production`: each has a release-only scale
anchor, a check against its validated reference, and a cost curve.

- **F2-W6** — amplification `1/⟨sgn⟩` measured for βU = 2…10 against an independent Fock
  trace (`<1e-12`), with `ln(amp)/βU → 3/2`; a 1% estimate costs `6.3864e13` samples at
  βU=8 and `2.6360e16` at βU=10. `Interval(1)`, `Interval(128)` and `Recompute`
  stabilization give bit-identical trajectories, so the schedule only saves work.
- **F3-W5** — the many-electron propagator stays within `1.7e-15` of a dense LU inverse
  for N=4…64, is 19.3× faster than the dense inverse at N=64, and reproduces the free
  `ln Z` to `1.008e-13`; the `Singular` wall above β≈18 is measured and printed.
- **F3-W6** — extended-Hubbard ED for L=4/6 with V=0…2, density and
  `⟨n0n0⟩ = 1 + 2⟨n0n1⟩` to `1e-10`; on a Slater determinant the Wick bond energy agrees
  with ED to `3.2e-15` (bond correlation `7/9`), and the V-term measurement costs
  `0.047/0.071 µs`.
- **F4-W5/F4-W6** — block power reaches the three lowest states of n=6/8/10 rings to
  `1.7e-14` with orthogonality `3.4e-16` at `2.45/9.98/72.9 µs` per step; Newton needs
  9/4/6 steps where natural gradient needs 69/71/75, to the same energy within `1.6e-14`.
- **F4-W7/F4-W8** — reptation matches exact `|ψ|²` histograms over 1e5 decorrelated
  samples (χ² z∈[−0.95,1.09]) while the local-move control is 52–9168× worse; analytic
  NQS gradients agree with finite differences to `1.4e-7` at n=14 and are 192× cheaper.
- **F5-W1** — the topology sampler reproduces the exact order distribution (`|Δ|<1e-3`),
  starts from cold configurations overshoot (1.576 vs 0.913), and the tadpole chain has a
  residual that grows with g while `residual/g²` falls from 0.50 to 0.40.

## Verification commands

With a Rust toolchain installed at the workspace root:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features
cargo test --workspace --all-features
cargo run -p qmc-rs --example lattice_continuous
cargo run -p qmc-rs --example impurity_wormhole
```

## Roadmap — algorithm families not yet included

This section records **gaps only**. The solvers that exist have their own
sections above, each with an explicit validated domain: lattice
worldline/directed-loop/SSE and worms, continuous-time impurity solvers
(CT-INT, CT-AUX, CT-HYB, wormhole), auxiliary-field and determinant methods
(DQMC, AFQMC, CDet), Keldysh real-time and steady-state, diagrammatic
self-energy, variational and neural-quantum-state families. What is listed
below is **not implemented and not validated**; it is recorded so the
validated domain stays unambiguous, and none of it blocks the production
status of the existing solvers.

### Determinantal / fermionic family

Implemented: **DQMC** (discrete-time auxiliary field), **CT-INT** (lattice
and impurity interaction expansion), **CT-AUX** (auxiliary-field continuous
time, lattice and impurity), **CT-HYB** (hybridization expansion for the
single-orbital SIAM), **AFQMC** (constrained path) and **CDet** (determinant
resummation for the Fermi polaron), with **average-sign measurement** and the
cached interval Q/R machinery in DQMC.

Remaining: **Hirsch–Fye** discrete auxiliary fields, **parallel tempering**
in determinant space, **multi-orbital CT-HYB/CT-AUX** with a general
interaction, and finite-temperature AFQMC at production lattice sizes.

### Bosonic family

- **Canonical Bose–Hubbard path integral** — implemented in
  `qmc_rs::lattice::boson` with a shared CSR graph, an exact small-system
  kernel, and a heat-bath path sampler; validated against ED on two- and
  four-site chains.
- The **continuous-time worldline + worm** for the grand-canonical
  ensemble, with winding/circulation estimators, is implemented in
  `qmc_rs::lattice::boson` (see the BosonWorm section above). Remaining:
  **continuous-space PIMC** (permutation cycles) and a production **superfluid
  density / one-body density matrix** worm estimator. (PIGS lives in the
  variational family and is implemented.)

### Discrete-time SSE and improved estimators

- A **discrete SSE** sibling of the continuous-time directed-loop (reuses
  the K=C−H operator catalog and scattering tables) carrying **loop
  improved estimators** (zero-variance χ, C(τ)) and the **dynamic structure
  factor S(q,ω)** spectral representation. The lattice solver currently
  measures only nearest-neighbor Sz correlations (the long-standing
  QMC-P2.2 deferral).

### Variational family (inside QMC.rs, `variational/` module family) (L0 implemented 2026-08-19)

- Implemented: Slater determinants, Jastrow/Slater–Jastrow and backflow trial
  states, the RVB covering superposition (`valence_bond`, F4-W1), NQS with
  stochastic reconfiguration, and t-VMC. Still open: Pfaffian trial states.
- **VMC** (Jastrow / Slater–Jastrow / backflow / Pfaffian trial states) with
  the **optimization machinery** — stochastic reconfiguration, natural
  gradient, linear method — that is half the method; **NQS** (neural quantum
  states) as modern ansätze; **t-VMC** for real-time dynamics. Optimizer and
  autodiff machinery adopted from mature crates (`nalgebra`, `argmin`,
  candle-class AD at the NQS layer); custom code restricted to physics.
- Architectural note: the family fits the existing `sweep`/`measure`
  contract — the walker population lives as solver-internal state (one
  sweep = one imaginary-time step over all walkers; per-walker RNG streams
  derive from the existing `RngStreamKey` domain separation). What is
  missing is conveniences, not permission: weighted-observable conventions,
  descendant-tracking measurement windows for pure estimators, and
  intra-population parallel dispatch that composes with chain-level
  backends. The genuinely new machinery is wavefunction-gradient
  evaluation and the optimizer outer loop.

#### Carleo & Troyer (2017) conformance (Phase H)

`docs/ref/md/vmc/carleo-troyer-2017-nqs/carleo-troyer-2017-nqs.md` is mapped clause by
clause in `tests/variational/nqs_lit.rs` (9 tests, 6.9 s): the RBM amplitude
`Ψ(s) = exp(Σ a_i s_i) Π_j 2 cosh θ_j` against the explicit `2^M` hidden sum; the log
derivatives Eqs. (C3)–(C5) against central finite differences; the Metropolis rule Eq. (C6)
`A = min(1, |ψ(s')/ψ(s)|²)` together with the angle recurrence Eq. (C7)
`θ_j(s') = θ_j(s) − 2 W_{ji} s_i` against the exact `|ψ|²` histogram and a from-scratch
recomputation of the cached angles; the SR update Eq. (A3) `W(p+1) = W(p) − γ S^{-1} F`
with the covariance (A4) and force (A5) against an independent dense solve of
`(S + λ diag S) Δ = −γ F`; the Appendix A schedule `λ(p) = max(λ0 b^p, λ_min)` with
`λ0 = 100`, `b = 0.9`, `λ_min = 1e-4`, now exposed as `DecayingShift::literature()`
(`QMC.rs/src/variational/optimizer/sr.rs`), step by step; and the singular-metric branch
against an analytic Moore–Penrose pseudo-inverse update.

The paper prints its benchmarks as figures only — it quotes no tabulated energy, just the
accuracy scale (one part per million near `h = 1` with `α ≈ 4` at `N = 80`) — so the
assertions rest on exact references computed inside the test: the free-fermion closed form
for the TFIM chain (verified against dense Lanczos at `N = 8, 12`) and a sparse Lanczos
diagonalisation in the `S^z = 0` sector for Heisenberg (verified against dense
diagonalisation at `N = 8`). The training comparison is kept honest and `#[ignore]`d: with
`M = 8` hidden units and 150 sweeps × 120 samples the optimiser reaches `E = -15.9911111`
against exact `-20.0000000` (`eps_rel 2.0e-1`) at `h = 0` and `-18.9163962` against
`-21.2708883` (`1.1e-1`) at `h = 0.5` — two orders of magnitude above the paper's figure,
which is a budget statement about `α` and `N`, not a conformance claim.

### Configuration-space projection family

- **DMC/GFMC** (fixed-node; the `GfmcKernel` scheduler wrapper exposes the
  same branching/population-control kernel under the GFMC name), **PIGS**,
  **reptation QMC**, **AFQMC** (phaseless — straddles auxiliary-field
  sampling and a variational trial-state constraint).
  Complementary to the worldline solvers: ground-state focus, continuum and
  lattice, fermions via fixed-node rather than the sign problem.

### Sign-problem machinery beyond Marshall

- **Majorana-representation QMC**, **fermion-bag**, **PT-symmetric basis
  optimization** — the means to turn currently-rejected frustrated models
  into computable ones.

### Diagrammatic family

Implemented: second- and fourth-order rainbow/crossed self-energy, the
self-consistent rainbow (Migdal/SCBA) resummation, the minimal full-topology
DiagMC, **CDet** (Fermi polaron), and electron-phonon **CT-INT** (Holstein
with the phonons integrated out). Remaining: bold/skeleton **DiagMC** with the
external-point and equal-time insertions, and a CDet with an interacting or
infinite bath.

### Non-equilibrium and impurity extensions

Implemented: **Keldysh real-time CT-INT** (finite-`U` window `U <= 0.2`),
the deterministic Keldysh Dyson/Hartree skeleton in `steady::inchworm`, and
**quantum trajectories with entanglement entropy** (`steady::trajectory`,
pure-state unravelling; the ensemble solves the master equation of the chosen
initial state, with no steady-state claim). The imaginary-time side now has
the **NCA-level inchworm** (`impurity::fermionic::inchworm`, F2-W1):
hybridization is summed exactly and the ring/ladder family is advanced
segment by segment, but the OCA and higher crossing diagrams are still
missing, so the Kondo regime is out of reach. Remaining: the full steady-state
inchworm and the Kondo regime, **multi-impurity retarded interactions** (RKKY), and
**non-Gaussian/anharmonic baths** — the current `Bath` API supports
single-mode/power-law/tabulated Gaussian baths.

### Suggested priority (by reuse)

Multi-orbital impurity solvers (CT-HYB/CT-AUX with a general interaction) →
OCA and higher crossing diagrams on top of the NCA-level inchworm →
bold/skeleton DiagMC with external-point insertions → the full steady-state
inchworm and Kondo regime → multi-impurity RKKY baths. Discrete SSE with
improved estimators, the lattice-boson worldline/worm, the determinantal
family (DQMC, CT-INT, CT-AUX, CT-HYB, CDet), AFQMC and the first real-time
solver are implemented and are no longer priorities. The variational family
lives inside QMC.rs as the `variational/` module family (see
`research/vmc/DESIGN.md`); its wavefunction-gradient machinery is new ground
but shares the Carlo.rs hosting and RNG-stream conventions.
