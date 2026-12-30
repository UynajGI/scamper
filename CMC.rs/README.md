# CMC.rs

## Research analysis in this checkout

Use `observables::disorder` to separate realizations, independent thermal repeats and replicas. `observables::scaling` computes magnetization moments, Binder crossings and covariance-weighted fits over a specified window. Keep every crossing bracket and the selected fit model with the output. The example uses a finite periodic lattice.

```bash
cargo test --locked -p cmc-rs --test upgrade_f02
```

CMC.rs is Scamper's classical Monte Carlo sampling layer. It is intentionally built **on Carlo.rs** rather than duplicating execution infrastructure:

- **Carlo.rs** owns RNG contexts, explicit run phases, scheduling, backends, accumulation/results, checkpoint orchestration and parallel tempering.
- **CMC.rs** owns classical configurations, physical energy models, transactional trial moves, target ensembles, update kernels and observables.

## Quick start

For an external application beside a checkout named `scuttle`, add both path
dependencies to the application's `Cargo.toml`. Adjust the common prefix to
point to the same checkout so the scheduler and models share Carlo.rs types.

```toml
[dependencies]
carlo-rs = { path = "../scuttle/Carlo.rs" }
cmc-rs = { path = "../scuttle/CMC.rs" }
```

This short run checks that the default observables include energy.

```rust
use carlo_rs::{CarloError, Params, RayonBackend, RunConfig, Scheduler};
use cmc_rs::{ClassicalMC, IsingModel, MetropolisCore};

fn main() -> Result<(), CarloError> {
    type IsingMC = ClassicalMC<IsingModel, MetropolisCore>;
    let mut params = Params::new();
    params.set("lattice_type", "square");
    params.set("Lx", 4usize);
    params.set("Ly", 4usize);
    params.set("beta", 0.44_f64);

    let config = RunConfig {
        thermalization_sweeps: 16,
        measurement_sweeps: 64,
        binsize: 4,
        ..RunConfig::default()
    };
    let results = Scheduler::new(RayonBackend::new(1), config).try_run_one::<IsingMC>(&params)?;
    assert!(results.get("Energy").is_some());
    Ok(())
}
```

`Scheduler::try_run_one` returns `Result<Results, CarloError>`. Use `?` to propagate
configuration and runtime errors. The convenience method `run_one` panics on error.

`Params::set` stores strings. The Ising adapter parses positive `usize` lengths,
`f64` values for `beta` and `J`, and a boolean `pbc`. It defaults to `beta = 1.0`,
`J = 1.0`, `pbc = true` and `initial_state = "hot"`. `RunConfig::default()` uses
1,000 warmup sweeps, 10,000 measurement sweeps, bins of 100 and base seed 0.
Check equilibration and autocorrelation before choosing production run lengths
and bin sizes.

The same wrapper continues to support `WolffCore`, `SWCore`, `HeatBathCore`, `ContinuousHeatBathCore`, `MicrocanonicalCore`, and statically composed `HybridCore` updates when the model implements the required capability trait.

## Modules and features

- `core`, `lattice`, `algorithms` and `observables` define the sampling contracts,
  spin models, kernels and measurements used by `ClassicalMC`.
- `particle`, `generalized`, `worm` and `dynamics` provide the specialized samplers below.
- `topology` exposes owned and borrowed directed and undirected graph views.
  `percolation` provides component analysis, scans and process adapters.
- `multi_spin` packs Ising replicas. `postprocess` computes derived observables and
  `statistics` estimates autocorrelation time and effective sample size.

CMC enables only `hypergraph` by default (hypergraphs and simplicial complexes).
Optional features include `io` for network formats, `temporal` for temporal
networks and contact processes, `cache-audit` for automatic cache checks and
`allocation-probe` for allocation benchmarks. `hdf5` and `mpi` forward to Carlo.rs.

## Independent chains and configurations on multiple devices

Use [Carlo's device pool](../Carlo.rs/README.md#adaptive-cpu-and-multi-gpu-batches) with `algorithms::ising_colored_sweeps_with_pool(pool, policy, systems, models, groups, rngs, sweeps)`. Each input chain has its own model, lattice weights and RNG. The coloring must be valid for every chain. Compatible systems in a shard reuse a colored plan. Each chain advances sequentially, with local fields computed by its assigned device and acceptance decisions on the host. No replica exchange occurs. RNG clones must be independent snapshots. Systems and streams are updated only after all shards succeed. The result pairs ordered `IsingChainReport`s with the scheduler report.

`observables::spin_structure_factor_with_pool(pool, policy, spins, spin_dim, dims)` distributes whole configurations and returns one periodic spectrum per input plus the scheduler report. Concatenate configurations in the same site/component order as the single-device routine.

## Explicit CPU and single-GPU computation

Pass a `carlo_rs::ComputeContext` and `carlo_rs::compute::resident::ResidentBackend::{Cpu, CudaNative}` to the following interfaces. Native CUDA requires `cmc-rs/cuda` and a [rebuilt Carlo resident worker](../Carlo.rs/README.md) with `CCMP` and `ZPWR`. The default build uses no CUDA toolchain. A failed device request returns an error without switching backends.

- **Ising.** Initialize the energy cache with `system.recompute_energy(&model)`. `system.ising_flip_deltas_with_backend(&ctx, backend, &model, &sites)` evaluates a nonempty independent set. For a bipartite graph use `let groups = system.lattice.bipartite_sublattices()?;` then `algorithms::ising_colored_sweep_with_backend(&ctx, backend, &mut system, &model, &groups, &mut rng)?`. Each color sees the preceding accepted flips. Supply a complete proper coloring for other loop-free graphs, or use `algorithms::ising_sublattice_with_backend` for one set. The host makes acceptance decisions in the supplied order. Transactional failure requires an independently cloned RNG state. A fixed coloring changes the visit schedule; keep the original sampler for random visits.
- **Repeated Ising sweeps.** Create `let mut plan = algorithms::IsingColoredPlan::new(&ctx, backend, &system, &model, &groups)?;` and call `plan.sweep(&mut system, &model, &mut rng)?` repeatedly. The plan uploads the CSR structure and weights once per color. It compares each color's compact neighbor spins with its resident copy and uploads that entire input slot only on change. Each color's result returns to the host for acceptance. Use `plan.stats()` to inspect transfers. Temperature can change; rebuild after changing the graph or couplings.
- **Particles.** `system.pair_energy_with_backend(&ctx, backend, &potential)` uses the current cell list. `pair_energy_and_forces_with_backend` requires `particle::DifferentiablePairPotential`, implemented for Lennard-Jones. Reuse `particle::ParticlePairWorkspace::<D>::new(&ctx, backend, batch_size)?` across configurations. Distances and force vectors are batched, while potential evaluation, cutoff checks and accumulation stay on the host. Count each minimum-image pair once, strictly inside the cutoff.
- **Generalized ensembles.** `generalized::canonical_reweight_observables_with_backend(&ctx, backend, &axis, &dos, &betas, &columns)` returns one result per beta with an estimate and one mean or error per bin-aligned column. Use `canonical_reweight_many_with_backend` for thermodynamics alone or `histogram_observables_with_backend` for sampled histograms. The host normalizes log weights and evaluates centered fluctuations; the backend multiplies probabilities by the observable table.
- **Periodic spin grids.** `observables::PeriodicSpinPlan::new(&ctx, backend, batch, spin_dim, &dims, workspace_limit_bytes)?` accepts one to three dimensions with axis zero fastest. Input order is `[configuration][site][component]`. Call `let mut spectrum = plan.spectrum(&spins)?;` once, then `spectrum.structure_factor()?` and `spectrum.correlation()?`. For `N` sites these are the component sum of `|FFT(s)|²/N` and the periodic mean of `s(x)·s(x+r)`, respectively. Each configuration keeps its own output. The `_components` methods retain the spin component axis.
- **Percolation.** `percolation::analyze_configurations_with_backend(&ctx, backend, &graph, &configurations, &queries)` labels static site, bond or mixed configurations and returns ordered cluster summaries and boundary results. `scan_site_with_backend` and `scan_bond_with_backend` evaluate activation prefixes in batches. The original incremental Newman–Ziff scan uses less work per prefix. For periodic winding use `analyze_winding` with an embedding.

## Sampling foundation

The local Metropolis path now has five independent parts:

```text
ProposalStrategy
    -> ProposedMove<M>
    -> TrialEvaluator<Model, M>::evaluate_trial (no accepted-state mutation)
    -> Ensemble<Delta>::log_weight_ratio
    -> AcceptanceRule<Delta>::log_acceptance
    -> commit_trial only when accepted
```

Important public building blocks are:

- `ProposedMove<M>`: move payload plus the Hastings proposal-density correction;
- `TrialEvaluator<Model, Movement>`: state-specific trial evaluation and atomic cache commit;
- `ThermodynamicDelta`: physical extensive-variable changes;
- `Ensemble<Delta>` and `CanonicalEnsemble`: target-weight policy;
- `AcceptanceRule<D>` and `MetropolisHastingsAcceptance`: log-acceptance formula (extensible to Barker, rejection-free);
- `EnergyPatch` / `BatchEnergyPatch`: reusable cache workspaces;
- `SiteSpinMove` / `BatchSpinMove`: the current lattice-spin move backend;
- `VisitSchedule` / `SiteOrder`: reusable site traversal without per-sweep allocation.

A custom move can use the generic Metropolis-Hastings driver directly:

```rust,ignore
let outcome = cmc_rs::metropolis_hastings_step(
    &mut state,
    &model,
    &proposal,
    &ensemble,
    &MetropolisHastingsAcceptance,
    &mut patch,
    &mut rng,
);
```

Evaluation is transactional: a rejected move never mutates the accepted configuration or its cache. An accepted move commits configuration and cache changes once.


## Continuous Lennard-Jones NVT

The continuous path reuses exactly the same sampling transaction as the lattice path:

```text
TranslateParticle
    -> ProposedMove<ParticleTranslation<D>>
    -> ParticleSystem::evaluate_trial (read-only accepted state)
    -> CanonicalEnsemble
    -> MetropolisHastingsAcceptance
    -> ParticleSystem::commit_trial (accepted only)
```

A scheduler-ready monatomic simulation is available as `LennardJonesNvt<D>`:

```rust,ignore
use carlo_rs::{Params, RayonBackend, RunConfig, Scheduler};
use cmc_rs::LennardJonesNvt;

let mut params = Params::new();
params.set("n_particles", 108usize);
params.set("density", 0.8);
params.set("beta", 1.0);
params.set("cutoff", 2.5);
params.set("max_displacement", 0.1);

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .try_run_one::<LennardJonesNvt<3>>(&params)
    .expect("valid simulation parameters");
```

`OrthorhombicCell<D>` supports periodic minimum-image geometry in two, three, or other const-generic dimensions. `LennardJones` supports truncated, shifted-potential and shifted-force cutoffs plus Lorentz-Berthelot species mixing. `CellList<D>` stores packed particle buckets and applies accepted membership changes in O(1), without rebuilding on each trial. Translation scale adaptation is restricted to thermalization and frozen before production measurements.

The transaction and parameter contract follows the same five-part sampling foundation described above.

## Batch updates and energy caches

`Hamiltonian::batch_delta_energy` is the general multi-site path. Its default implementation uses a reusable scratch configuration and one exact energy evaluation, so direct multi-body Hamiltonians remain correct.

`PairInteraction` overrides this with an affected-edge implementation:

- changed onsite terms are visited once;
- each affected physical edge is visited once using generation stamps;
- parallel edges and self-loops are handled explicitly;
- no full graph recomputation is needed for Wolff clusters;
- Swendsen-Wang uses the same atomic batch contract.

An optional exact audit remains available on Metropolis:

```rust
use cmc_rs::MetropolisCore;

let algorithm = MetropolisCore::new().with_energy_check_interval(1_000);
```

Debug/test builds audit automatically every 1024 completed sweeps. Optimized builds can enable the same cross-kernel policy with the `cache-audit` feature. Audits detect rather than repair lattice energy drift, particle cell-list inconsistencies, and generalized-ensemble macrostate cache mismatches.

## Explicit Carlo.rs lifecycle

`carlo_rs::Context` now carries a `RunPhase`:

```text
Initialization -> Thermalization -> Measurement -> Finished
```

Schedulers and `Run` call `MonteCarlo::on_phase_start` / `on_phase_end` at boundaries. CMC receives the mapped phase and permits proposal adaptation only during `Thermalization`; production kernels are frozen before the first measurement sweep. Legacy checkpoint phase is inferred from stored counters when needed.

For convergence-driven samplers, Carlo.rs provides `AdaptiveRunControl`, `Scheduler::run_controlled` and `Scheduler::run_controlled_with_state`. CMC.rs adds `WangLandauRunControl` and `IsingWangLandau` as adaptive ensemble implementations, with `WangLandauCore` for user-supplied axes and `EnergyBiasCore` for frozen umbrella/multicanonical production.

## Classical persistent worm

`IsingGraphWormMC` samples the ferromagnetic Ising high-temperature graph representation in explicit physical and two-defect worm sectors. Open, close and local head moves include their complete Hastings factors and are accepted in log space. The chain may remain open across sweep and checkpoint boundaries; optional endpoint-pair samples provide two-point correlation estimators.

**Multi-component lattices are supported.** The high-temperature graph ensemble factorizes over connected components, so `IsingGraphWormMC::from_lattice` (and the `IsingGraphWormEnsemble` it wraps) decomposes any disconnected lattice — isolated sites included — into per-component sub-lattices and runs one independent two-defect worm per component on a domain-separated derived stream (`RngStreamKey`; one salt per component per sweep from the shared context stream, so a checkpointed run replays exactly). Observables combine additively; total energy is measured when every component is physical, which preserves the product ensemble. The raw `IsingGraphWormModel` + `WormKernel` pair remains restricted to connected lattices: its single defect pair would silently freeze the other components, so `IsingGraphWormModel::new` rejects disconnected input loudly for direct users. Multi-defect / multi-leg worm algorithms are not implemented — the two-defect worm per component is the algorithm.

```rust,ignore
use carlo_rs::{Params, RayonBackend, RunConfig, Scheduler};
use cmc_rs::{Bond, BondType, CsrLattice, IsingGraphWormEnsemble, WormConfig};

// Connected lattice through the parameter/scheduler path:
let mut params = Params::new();
params.set("lattice_type", "square");
params.set("Lx", 16usize);
params.set("Ly", 16usize);
params.set("beta", 0.44);
params.set("worm_updates_per_sweep", 512usize);

let results = Scheduler::new(RayonBackend::new(1), RunConfig::default())
    .try_run_one::<cmc_rs::IsingGraphWormMC>(&params)
    .expect("valid simulation parameters");

// Arbitrary (possibly disconnected) lattice directly:
let two_rings = CsrLattice::from_edges(8, vec![
    Bond::new(0, 1, BondType::Generic, 1.0),
    Bond::new(1, 2, BondType::Generic, 1.0),
    Bond::new(2, 3, BondType::Generic, 1.0),
    Bond::new(3, 0, BondType::Generic, 1.0),
    Bond::new(4, 5, BondType::Generic, 1.0),
    Bond::new(5, 6, BondType::Generic, 1.0),
    Bond::new(6, 7, BondType::Generic, 1.0),
    Bond::new(7, 4, BondType::Generic, 1.0),
]);
let ensemble = IsingGraphWormEnsemble::new(two_rings, 0.44, 1.0, WormConfig::default()).unwrap();
assert_eq!(ensemble.n_components(), 2);
```

The reusable `WormModel`/`WormKernel` boundary is intended for future integer-current, dimer and loop-gas representations without pretending that their defect constraints are identical.

## Rigid molecules and external fields

`MolecularMetropolisCore` moves whole rigid molecules (topology-grouped translations and plane rotations) with the same transactional Metropolis-Hastings path as the particle kernels. An optional one-body `DipolarExternalField` couples per-atom point charges to a uniform field: the molecular dipole is measured through minimum-image displacements (wrap-invariant), every trial's acceptance includes the `-E·μ` energy change, and the one-body energy is available through `external_field_energy`. Non-neutral molecules are rejected loudly, because a net charge would couple to the wrapped absolute position and break periodicity. `ParticleSystem::energy` remains the pair energy.

```rust,ignore
use cmc_rs::{DipolarExternalField, MolecularMetropolisCore};

let field = DipolarExternalField::new([2.0, 0.0], vec![0.5, -0.5])?;
let kernel = MolecularMetropolisCore::new(topology, 0.3, 0.4)?
    .with_external_field(field)?; // validates neutrality + charge-table size
```

## Classical dynamics and event time

Stage 6 adds three distinct dynamic paths:

- `KawasakiCore` for magnetization-conserving canonical spin exchange;
- `GillespieKernel` and `BklIsingKernel` for continuous-time rejection-free events;
- `HardSphereEventChain<D>` for lifted rejection-free hard-sphere chains.

Carlo.rs now records sweeps, attempts, accepted/executed moves and event time as separate clocks. `KineticIsingBklMC` advances fixed event-time observation windows, while event-chain lifted distance remains a separate geometric quantity.

## Site, bond and mixed percolation

`percolation/` samples ordinary percolation on any `CsrLattice` as i.i.d.
configurations rather than a Markov chain: every sweep redraws occupancy,
every measurement runs union-find over the occupied subgraph. Set
`thermalization_sweeps = 0`; there is nothing to equilibrate. The support
matrix, frozen scientific definitions, observable semantics, limitations, and
reproducible performance records live in [PERCOLATION.md](PERCOLATION.md).

### `StaticPercolationMC` (owned Carlo.rs adapter)

Three modes (`mode` parameter): `"site"` (default) opens sites with
probability `p`; `"bond"` opens bonds with probability `p`; `"site-bond"`
opens sites with `p_site` and bonds with `p_bond`, where a bond connects
only when it is open **and** both endpoint sites are open. Giving `p` in
mixed mode, or `p_site`/`p_bond` in a pure mode, is a typed error; so are
probabilities outside `[0, 1]` and unknown modes. `pbc` defaults to `false`
and lattice parameters reuse the standard builders (`chain`, `square`,
`cubic`/`hypercubic`).

```rust
use carlo_rs::{Params, RayonBackend, RunConfig, Scheduler};
use cmc_rs::StaticPercolationMC;

let mut params = Params::new();
params.set("lattice_type", "square");
params.set("Lx", 32usize);
params.set("Ly", 32usize);
params.set("mode", "bond");        // "site" (default) | "bond" | "site-bond"
params.set("p", 0.5);              // pure modes; mixed uses p_site/p_bond
let config = RunConfig {
    thermalization_sweeps: 0,      // i.i.d. samples; nothing to equilibrate
    measurement_sweeps: 100_000,
    binsize: 100,
    ..Default::default()
};
let results = Scheduler::new(RayonBackend::new(1), config)
    .try_run_one::<StaticPercolationMC>(&params)
    .expect("valid simulation parameters");
```

Crossing is tested between `spanning_from`/`spanning_to` site sets, given as
comma-separated site lists and always supplied together. Defaults: square
lattices (including 2D `hypercubic`) use the left vs. right column, chains the two end sites; every other
parameter-built topology is rejected loudly and needs explicit sets (or build
the adapter directly with a `BoundaryQuery`).

Observables are chosen with the `observables` parameter as a comma-separated
list (`active-vertices,active-edges,components,largest-size,giant-fraction,
raw-second-moment,finite-cluster-susceptibility`); the default records all of
them under the names `ActiveVertexCount`, `ActiveEdgeCount`, `ComponentCount`,
`LargestSize`, `GiantFraction` (`S_max / V`, total topology vertices),
`RawSecondMoment` (`M2 = sum s_i^2`, construction rejected beyond the exact
f64 integer range), and `FiniteClusterSusceptibility`. The susceptibility
removes one largest component per sample (equal sizes: the canonical lowest-ID
one) before averaging: `chi = (M2 - S_max^2) / (V_active - S_max)`. Samples
where the denominator is zero are undefined: the chi scalar is not written for
them, and the always-recorded `FiniteClusterSusceptibilityDefined` indicator
(0/1 per sample) makes the defined count explicit in `results.json`. Each
boundary query records `BoundaryCrossing0`, `BoundaryCrossing1`, ... in plan
order. Labels are intentionally not part of the plan; `analyze_with_labels`
serves direct label consumers.

On an embedded periodic topology the plan may additionally request
`wrapping` and `winding-rank`, recorded as `Wrapping` (1 when any component
winds, 0 otherwise) and `WindingRank` (the canonical largest component's
winding rank, `0..=D`); see the wrapping section below.

Borrowed graphs and custom laws bypass the owned adapter: call `analyze`
directly, or compose a runtime with `Run::from_parts()`. Arbitrary graphs can
also construct `StaticPercolationMC::new(lattice, law, plan)` with an explicit
`BoundaryQuery` instead of going through `FromParams`.

### Wrapping and winding (W2)

Crossing is not wrapping. On a periodic lattice, wrapping asks whether an
occupied cluster winds around the torus — detected by lifting paths through
the W1 `PeriodicEmbedding` displacements with a union-find of checked `i32`
integer potentials, reporting per-component winding rank and generator
vectors, never only a Boolean. The parameter path attaches the embedding
automatically for `pbc = true` `chain`/`square`/`cubic`/`hypercubic`/
`triangular` topologies (`observables = "wrapping,winding-rank"`); a
wrapping request on an open or non-embedded graph is a typed error:

```rust
use cmc_rs::{build_square_with_embedding, ObservablePlan, StaticLaw,
             StaticObservable, StaticPercolationMC};

let (lattice, embedding) = build_square_with_embedding(32, 32, true).unwrap();
let plan = ObservablePlan::new(
    [StaticObservable::Wrapping, StaticObservable::WindingRank],
    vec![],
);
let adapter =
    StaticPercolationMC::with_embedding(lattice, embedding, StaticLaw::bond(0.5).unwrap(), plan)
        .unwrap();
```

Direct consumers can call `analyze_winding` on any `UndirectedGraphView` with
a `PeriodicEmbedding` and a reusable `WindingWorkspace`; generator vectors
are available directly from the analyzer. Validation
(lift-BFS reference, full 2x2/3x3 enumeration, invariances, z-scores) and
benchmark data are recorded in [PERCOLATION.md](PERCOLATION.md).

### Heterogeneous per-vertex / per-edge probabilities

`StaticLaw` also carries one validated `Probability` per vertex and/or per
physical edge (N1). The constructors take pre-validated values and cannot
fail; the adapter constructor checks field lengths against the topology and
returns a typed `StaticPercolationError::LawDomain` on mismatch. The
`FromParams` schema stays uniform-only, so heterogeneous adapters are
scheduled with `Run::from_parts()`.

The examples below also use `rand = "0.10"` and `rand_xoshiro = "0.8"`
as direct dependencies.

```rust
use carlo_rs::{Context, Run, RunConfig, RunId, TaskId};
use cmc_rs::{
    build_square, BoundaryQuery, GraphView, ObservablePlan, Probability, StaticLaw,
    StaticPercolationMC,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

let lattice = build_square(32, 32, false);
let site_p: Vec<Probability> = (0..lattice.vertex_count())
    .map(|i| Probability::new(0.4 + 0.3 * ((i % 7) as f64) / 6.0).unwrap())
    .collect();
let plan = ObservablePlan::all(vec![BoundaryQuery::new(
    &lattice,
    &(0..32).map(|r| r * 32).collect::<Vec<_>>(),
    &(0..32).map(|r| r * 32 + 31).collect::<Vec<_>>(),
)
.unwrap()]);
let adapter = StaticPercolationMC::new(
    lattice,
    StaticLaw::site_heterogeneous(site_p),
    plan,
)
.unwrap();
let mut run = Run::from_parts(
    Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(42), 0, 100),
    adapter,
    TaskId::new(0),
    RunId::new(0),
    RunConfig { thermalization_sweeps: 0, measurement_sweeps: 100_000,
               binsize: 100, ..Default::default() },
);
run.run(100_000);
let results = run.finalize(42);
```

`StaticLaw::bond_heterogeneous(probabilities)` and
`StaticLaw::mixed_heterogeneous(site_probabilities, bond_probabilities)`
follow the same pattern; a mixed bond connects only when it is open and both
endpoint sites are open. Validation evidence, the uniform-vs-heterogeneous
benchmark, and the zero-allocation adapter gate are recorded in
[PERCOLATION.md](PERCOLATION.md).

### Newman-Ziff parameter scans (Z1)

For uniform site/bond percolation, `scan_site`/`scan_bond` activate one random
permutation incrementally and record the full occupation-count curve;
`reweight` turns that one curve into scalar estimates at any `p` through exact
binomial weights, and `ScanEstimator` reports the independent-scan
uncertainty. The workspace is allocation-free after `prepare`. For heterogeneous
probabilities strictly inside `(0, 1)`, use `reweight_heterogeneous`. Use
direct sampling for fields containing deterministic entries.

```rust
use cmc_rs::{
    build_square, reweight, NewmanZiffWorkspace, Probability, ReweightWorkspace,
    ScanEstimator, ScanObservable,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

let lattice = build_square(64, 64, false);
let mut scan_workspace = NewmanZiffWorkspace::new();
scan_workspace.prepare(lattice.n_sites, lattice.n_edges()).unwrap();
let mut reweight_workspace = ReweightWorkspace::new();
let mut estimator = ScanEstimator::new();
for seed in 0..16 {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let curve = cmc_rs::scan_bond(&lattice, &mut scan_workspace, &mut rng).unwrap();
    let value = reweight(
        &curve,
        Probability::new(0.5).unwrap(),
        ScanObservable::GiantFraction,
        &mut reweight_workspace,
    )
    .unwrap();
    estimator.add(value);
}
let estimate = estimator.estimate().unwrap();
```

Validation (prefix parity, exact 3x3 enumeration and z-scores, direct
Bernoulli confidence intervals, endpoints, reproducibility, multigraph/empty
cases) and benchmark/allocation data are recorded in
[PERCOLATION.md](PERCOLATION.md).

## Arbitrary weighted graph

`CsrLattice` stores each physical undirected edge exactly once and keeps CSR incidences for local access:

```rust
use cmc_rs::{Bond, BondType, CsrLattice};

let graph = CsrLattice::from_edges(
    3,
    vec![
        Bond::new(0, 1, BondType::Generic, 1.0),
        Bond::new(1, 2, BondType::Generic, 0.7),
        Bond::new(0, 2, BondType::Generic, -0.2),
    ],
);
```

Parallel edges and self-loops are represented explicitly. Historical `neighbors`, `offsets`, and directed-incidence `n_bonds` fields remain available; `n_edges()` is the physical bond count.

## Implementing a pair model

Most onsite/pair models only implement `PairInteraction`, then opt into the algorithms they support:

```rust
use cmc_rs::{Bond, PairInteraction};

struct MyModel {
    j: f64,
}

impl PairInteraction for MyModel {
    fn spin_dim(&self) -> usize {
        1
    }

    fn coupling(&self) -> f64 {
        self.j
    }

    fn bond_energy(&self, left: &[f64], right: &[f64], bond: &Bond) -> f64 {
        -self.j * bond.weight * left[0] * right[0]
    }
}
```

Models with genuine multi-site/factor interactions can implement `Hamiltonian` directly and inherit the correct scratch-backed batch path.

## Validation and limits

See [VALIDATION.md](VALIDATION.md) for solver references and known limitations,
and [PERCOLATION.md](PERCOLATION.md) for percolation coverage. Use the following
modules through their qualified paths.

- `cmc_rs::lattice::anisotropic` provides `ClockModel` and `XxzModel` for local
  Metropolis updates. Tests cover four-site rings (q = 5, 6) and an XXZ dimer.
- `cmc_rs::lattice::spin_glass::EdwardsAnderson` runs two independent replica
  ladders for fixed disorder. Exact checks cover a frustrated triangle and a
  periodic 2³ cube. Average over disorder separately from thermal sampling.
- `cmc_rs::particle::gibbs::GibbsEnsemble` exchanges particles and volume between
  two boxes at fixed total particle number and volume. Equilibrium checks cover
  a 1D ideal gas and a two-particle barrier. The 3D Lennard-Jones tests check
  caches and replay only. Phase coexistence and dense-fluid mixing remain open.
- `cmc_rs::generalized::transition` estimates relative densities of states.
  `TransitionMatrix` counts symmetric proposals before acceptance and assumes
  uniform sampling within bins. WHAM combines equilibrated histograms. Exact
  checks cover a six-site Ising ring and three independent two-level sites.
  Absolute normalization requires a separate reference.

`try_run_one` propagates returned errors. It does not catch panics. In particular,
`ClockModel::new` and `XxzModel::new` assert finite couplings (including the
XXZ single-ion term), and Clock requires `2 <= q <= 2^53`. Validate external
inputs before calling these constructors. A rejected trial is a normal sampling
outcome. A successful run alone cannot establish equilibration or detect
unvisited sectors.
