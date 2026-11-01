# QMC.rs

QMC.rs is the physics layer of the Scamper Monte Carlo workspace. Carlo.rs
provides scheduling, deterministic RNG setup, thermalization/measurement
phases, accumulation, parallel backends, and result analysis. QMC.rs provides
representations, model catalogs, update kernels, invariants, and estimators.

The module boundary and extension rules are documented in the workspace
`AGENTS.md`.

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

`CsrGraph` is shared with future lattice-based families (SSE, lattice
bosons, determinantal methods). `LatticeQmc<M>` is generic over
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
Fermionic statistics are reserved but not implemented.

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
`PimcNearestNeighborZ`, `PimcClusterFraction`, `PimcSlices`, `PimcDeltaTau`.

Validated against exact Boltzmann enumeration of the `2 x 2` space-time model
and exact diagonalization of the two-site TFIM at fine Trotter step.
Limitations: ferromagnetic `J >= 0`, `h >= 0`; Trotter error is controlled by
`slices`; there is no transverse-energy estimator yet.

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

## Diagrammatic self-energy (single-site Holstein)

`qmc_rs::diagrammatic` starts the F5 diagrammatic family with the
single-site Holstein model. At `g^2` the self-energy is the polaron
tadpole `-g^2/Omega` plus the sunset diagram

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
exponential sign problem of the physical model. CDet remains missing.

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
through tests. The implementation does not fake the sign problem.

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
monitored but not eliminated, the impurity/optical Green's functions are
not measured yet, the cached `stabilize=true` arithmetic is not bitwise
identical to the reference, and a 4x4 `beta=4` run needs a smaller rebuild
interval (the measured drift is pre-existing and identical on both paths).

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

Validated on two- and four-site half-filled Hubbard chains against exact
diagonalization. The CT-INT sign `(-1)^n` is measured and reported; the sign
problem grows with lattice size, lower temperature, and stronger coupling.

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
implemented; there is no Monte Carlo or Carlo adapter. The full
steady-state inchworm, the Kondo regime, and the non-diagonal
post-measurement roadmap remain open.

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

Current coverage is four solver families (lattice directed-loop, impurity
wormhole, cavity-QED occupation, longitudinal cluster), all living in the
sign-free positive-weight world of spins and bosonic occupation; fermionic
statistics are reserved at the `LocalHilbertSpace` boundary and rejected
loudly. Everything below is **not implemented and not validated**; it is
recorded so the validated domain stays unambiguous. None of it blocks the
production status of the existing solvers.

### Determinantal / fermionic family (the largest hole)

- **DQMC** (discrete-time auxiliary field), **CT-INT** (interaction
  expansion), **CT-AUX** (auxiliary-field continuous time), **CT-HYB**
  (hybridization expansion — the standard DMFT impurity solver; the existing
  wormhole handles spin-boson retarded self-interactions, not Anderson
  impurities), **Hirsch–Fye**. With **average-sign measurement** and
  parallel tempering in determinant space. This family decides whether
  correlated-electron physics is reachable at all.

### Bosonic family

- **Canonical Bose–Hubbard path integral** — implemented in
  `qmc_rs::lattice::boson` with a shared CSR graph, an exact small-system
  kernel, and a heat-bath path sampler; validated against ED on two- and
  four-site chains.
- Remaining: **worldline + worm** for larger lattices and the
  grand-canonical ensemble, **continuous-space PIMC** (permutation cycles),
  and **superfluid density / one-body density matrix** worm estimators.
  (PIGS lives in the variational family and is implemented.)

### Discrete-time SSE and improved estimators

- A **discrete SSE** sibling of the continuous-time directed-loop (reuses
  the K=C−H operator catalog and scattering tables) carrying **loop
  improved estimators** (zero-variance χ, C(τ)) and the **dynamic structure
  factor S(q,ω)** spectral representation. The lattice solver currently
  measures only nearest-neighbor Sz correlations (the long-standing
  QMC-P2.2 deferral).

### Variational family (inside QMC.rs, `variational/` module family) (L0 implemented 2026-08-19)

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

- **DiagMC** (bold/skeleton expansions), **CDet** (Fermi polaron),
  electron-phonon **CT-INT**.

### Non-equilibrium and impurity extensions

- **Keldysh real-time QMC**, **multi-impurity retarded interactions**
(RKKY), **non-Gaussian/anharmonic baths** — the current `Bath` API supports
single-mode/power-law/tabulated Gaussian baths.

### Suggested priority (by reuse)

Discrete SSE + improved estimators → lattice-boson worldline + worm →
determinantal family (the `ParticleStatistics::Fermion` boundary and its
rejection logic were designed for exactly this extension) → AFQMC and
real-time. The variational family lives inside QMC.rs as the
`variational/` module family (see `research/vmc/DESIGN.md`); its
wavefunction-gradient machinery is new ground but shares the Carlo.rs
hosting and RNG-stream conventions.
