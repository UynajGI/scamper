# Maturity Assessment — Physics Validation Coverage

> Updated 2026-08-19. Covers all 4 crates: Carlo.rs, CMC.rs, QMC.rs, MCMC.rs.
> Per-solver assessment against 8 production-readiness criteria.
> All four crates' physics validation complete (tracker 22/22).
> CMC.rs production hardening complete 2026-08-19: named residues closed,
> input validation audited for all 19 solvers (criterion G evidence in
> `CMC.rs/tests/physics/input_validation.rs`, per-solver domains in
> `CMC.rs/VALIDATION.md`). Second hardening pass (same date): **all 19 solver
> rows production-ready** — multi-component worm implemented, over-relaxation
> validated in composition, every offered hybrid composition validated,
> MultiSpinIsing cross-solver + multi-seed coverage, SW continuous-spin
> cluster updates validated (item 20 closed). QMC.rs production hardening
> complete 2026-08-19: **all 4 solvers production-ready** — generic-S
> scattering identities, occupation per-update DB + update-graph
> connectivity, cluster ergodicity and multi-mode baths validated,
> input-validation audit with a silent free-spin fallback fixed in source
> (`QMC.rs/tests/input_validation.rs`, `QMC.rs/VALIDATION.md`).

## Maturity levels

| Level | Meaning |
|-------|---------|
| **Experimental** | Algorithm implemented, minimal validation |
| **Research-grade** | Validated vs ED/analytic on small systems |
| **Production-ready** | Physics + statistics + software sustained guarantees |
| **Stable** | Production + backward-compat commitment |

## Criteria

| # | Criterion | Standard |
|---|-----------|----------|
| A | Deterministic identities (machine precision) | `abs_error < 1e-12` |
| B | ED/exact comparison (≥3 observables) | E, ⟨M²⟩, C(τ) etc. |
| C | Analytic solvable limits | g=0, high-T, strong field |
| D | Per-update balance & invariants | Each update independently |
| E | Ergodicity evidence | Multi-init convergence, sector access |
| F | Cross-solver validation | Two independent solvers agree |
| G | Input validation | Invalid → error, never silent |
| H | Documented limitations | User-facing validated domain |

---

## 1. Summary status table

### Carlo.rs (framework)

| Component | Status | Notes |
|-----------|--------|-------|
| MC loop / Scheduler / Context | **stable** | 302 suite tests (297 + 5 MPI-ignored), lifecycle, reproducibility |
| Measurements / Accumulators | **stable** | Binning, covariance, jackknife, real autocorr_time |
| Checkpoint (in-memory) | **stable** | JSON serde, clock round-trip |
| Checkpoint (HDF5) | **production-ready** | 7 tests: sweep/clocks/measurements/RNG round-trip, legacy back-compat + loud `CheckpointLoadReport` fallback |
| Error analysis / merge | **research-grade** | Regular + decorrelated autocorr tested; no error-bar coverage calibration |
| Parallel tempering (MPI) | **production-ready** | Exchange acceptance vs analytic (5σ, 50k attempts), np 4 replica round-trip, clean mismatch errors |
| MPI backend | **production-ready** | np 1/2/4 exact fan-out (multiset + exact sum), RNG stream pinning, single-init exclusivity |
| RNG stream derivation | **stable** | Domain separation, reproducibility, thread-count independence |

### CMC.rs (original 19-solver assessment + new capabilities)

The 2026-08-19 assessment covered 19 solvers. Each has criterion-G evidence
(input-validation audit; three source-side holes found and fixed) and a
validated domain (criterion H, `CMC.rs/VALIDATION.md`). All 19 assessed rows
remain production-ready: multi-component worm, microcanonical over-relaxation
in composition, every offered hybrid composition, MultiSpinIsing, and
continuous-spin Swendsen-Wang all received the missing implementation and
validation evidence. New CMC.rs capabilities are assessed independently and
must not inherit this status.

| Solver | Status | Key gap / evidence beyond research-grade |
|--------|--------|---------|
| Local Metropolis | **production-ready** | z-score + connectivity + direct DB; continuous-spin and frustrated-triangle cross-solver; Potts q=3/4 cross-solver + analytic limits; input validation audited |
| Wolff cluster | **production-ready** | z-score; direct DB N=3; Potts q=3/4 exact enumeration (E, m², C) |
| Swendsen-Wang | **production-ready** | Direct DB on 2-site Ising; Potts q=3/4 exact enumeration (E, m², C); β=0 uniform limit; 4-solver cross-solver at q=3 βc; continuous O(2)/O(3) cluster updates validated vs exact quadrature + Wolff 8×8 (2026-08-19) |
| Heat bath (discrete) | **production-ready** | Exact energies N=4/8 z-scores + direct DB; Potts q=3/4 exact enumeration |
| Heat bath (continuous O(N)) | **production-ready** | Finite-T conditional vs Bessel/Langevin (O(2)+O(3)); infinite-T uniform; DB by construction (exact conditional sampling) |
| Microcanonical over-relaxation | **production-ready** | Reflection map machine-precision identities (involution/norm/projection/isometry; deterministic DB); kernel ≡ reflection map bit-exact with per-update \|ΔE\| < 1e-12; Hybrid(Metropolis, Microcanonical) vs exact XY-ring quadrature (E, m², C(τ)) from 2 inits, multi-seed; cross-solver vs Wolff 8×8 O(2)/O(3); analytic limits (β→0 exact, β=8 spin-wave); documented: not ergodic alone — production mode is composition (2026-08-19) |
| Hybrid (composed) | **production-ready** | All six Ising pairwise compositions (Metropolis/Wolff/SW/heat bath) vs exact enumeration (E, m², C; multi-seed + pooled Σz); composition-boundary determinism (≡ manual sequencing bit-exact, repetitions, nesting); continuous O(2) compositions (Wolff+SW, Metropolis+Wolff, Metropolis+ContinuousHeatBath) vs Wolff 8×8; Metropolis+Microcanonical in the over-relaxation row (2026-08-19) |
| MultiSpinIsing (64-replica) | **production-ready** | 8-site exact enumeration cross-check; multi-seed z vs exact (E, m², C at β=0.4/0.8, \|z\|<4); all-64-replica array observable matches exact; cross-solver vs scalar per-site Metropolis on identical physics (E, m², \|m\| pooled z) (2026-08-19) |
| Wang-Landau DOS | **production-ready** | 2/4-site exact + 4×4 (11s, CI-ready) + BinnedAxis production run; unattainable `minimum_visited_fraction` now terminates loudly (`UnreachableBins`) instead of silently non-converging |
| Multicanonical / umbrella | **production-ready** | Full MC-vs-exact distribution (moments + P(E) + flatness); transactional bias algebra |
| Worm (Ising HT graph) | **production-ready** | Exact energy + endpoint correlation; cross-solver vs spin Metropolis; multi-component lattices **supported** (per-component two-defect worms, domain-separated RNG streams, additive observables) validated vs full exact enumeration (E, per-component E, correlations, worm-reconstructed m², partition identity) and vs spin Metropolis on a disconnected geometry; v1/v2 checkpoint round-trips; multi-defect/multi-leg worms documented as not implemented |
| Kawasaki dynamics | **production-ready** | Sector-restricted exact equilibrium (BFS-reachable sector); β/J input validation fixed (was a panic path) |
| BKL / n-fold-way | **production-ready** | Residence-time-weighted equilibrium vs exact (N=4/8, 3 β); input validation fixed (β/J/event window) |
| Gillespie | **production-ready** | 3-state CTMC exact stationary π + Ising equilibrium |
| Event chain (hard sphere) | **production-ready** | EOS via exact virial B₂/B₃ (contact-value + Richardson); cross-solver vs Metropolis NVT |
| Particle NVT | **production-ready** | Energy distribution vs quadrature; input validation audited |
| Particle NPT | **production-ready** | Finite-N ideal gas ⟨V⟩ = (N+1)kT/P exact (long test) + directional response |
| Particle μVT | **production-ready** | Ideal gas Poisson ⟨N⟩ exact (long test) + directional response |
| Rigid molecule | **production-ready** | Equilibrium vs quadrature references; one-body dipolar external field (`DipolarExternalField`) validated vs 2D von Mises + 3D Langevin free-rotor answers with a machine-precision −E·μ identity |
| Percolation platform (static family, uniform + heterogeneous) | **production-ready (on `dev` merge)** | F1-F4 complete and independently reviewed: topology views, activity/law, reusable zero-allocation component analysis, and the `StaticPercolationMC` adapter with every validation asset migrated; static site/bond/mixed on arbitrary undirected graphs is Validated per `CMC.rs/PERCOLATION.md`. Heterogeneous per-vertex/per-edge laws are Validated (N1, independently reviewed; on the `dev` merge). See the [family matrix](CMC.rs/PERCOLATION.md) for additional validated domains. |
| Percolation extensions | **family-specific** | D1–D3 and W2 are Validated. Invasion is Integrator-verified. Versioned network I/O, ordered cascades, global mutual connectivity, hypergraph and simplicial components, and scheduled contact dynamics remain Experimental. The [family matrix](CMC.rs/PERCOLATION.md) records the December checks following the [v3 audit](docs/reviews/2026-10-30-v3-final-audit.md). |

Run `bash CMC.rs/check-library.sh` to validate this library without archived trajectories. The scientific decisions below describe the original experiments and have no bearing on package acceptance.

The [December CMC checks](CMC.rs/VALIDATION.md) assess the new capabilities separately. The round 7 evidence below applies to the indicated finite systems. Round 8 verified the combined CMC and Carlo runtime changes in isolation from unrelated development. Both the custom candidate process and the scheduled contact adapter require `MonteCarlo::check_runtime`, including error propagation through the scheduler and MPI workers. The original Carlo revision `0e9333a` lacks that hook. The audits reject the round 6 coexistence extrapolation and finite-size crossing estimates. The [round 9 replication](CMC.rs/VALIDATION.md#round-9-independent-samples) also fails the joint release criteria. The liquid fit has p = 0.17463, but the leave-one-size-out shift reaches 2.038 SE and one vapor ESS is 25.69. For the Edwards–Anderson model, 18 of 48 matched short-versus-long checks exceed 3 SE. For correlated percolation, the large-window peak fits pass in the replication and pooled samples. The pooled crossing quantile fails the goodness-of-fit criterion, so the effective exponents remain observable-dependent.

The [round 10 checks](CMC.rs/VALIDATION.md#round-10-matched-samples-and-larger-lattices) retain the finite-system ratings. Gibbs passed the ESS, fit and size-deletion tests. An initial-box difference of 3.135 SE failed in the original batch. The targeted follow-up passed, with zero natural reversals across all 56 chains. In the Edwards–Anderson replication, all 48 thermal comparisons passed. Joint crossing frequencies reached 3.45% and 8.35% against a 95% requirement. The correlated percolation fits through L = 4096 failed the common-exponent goodness-of-fit test in both windows. All three physical inferences remain research-grade.

The [round 11 checks](CMC.rs/VALIDATION.md#round-11-independent-disorders-grid-refinement-and-gibbs-paths) retain the research-grade ratings for all three inferences. At T* = 0.91, 32 new ordinary Gibbs chains recorded zero reversals and both density extrapolations failed (p = 0.01538 and 0.01260). Tempering yielded 824 opposite-label returns across three cold temperatures. Eight weighted runs reached the opposite basin at fixed temperature. These establish distinct forms of access to the two basins. For 512 independent Edwards–Anderson disorders per size, joint crossing frequencies were 21.85% and 22.35%, with one zero-trip walker among 113,664. A finer percolation grid gave joint χ²/dof = 4.985 at L ≥ 128 against a limit of 3. The common asymptotic exponent remains unresolved.

The [round 12 checks](CMC.rs/VALIDATION.md#round-12-independent-checks-of-sampling-and-scaling) isolate three sources of uncertainty. At T* = 0.91 the sign changes observed in one-sweep branches depend on sampling near equal densities. The uninterrupted ordinary chains still have zero reversals. All eight independent frozen-bias long chains reached both basins in both directions. Three failed the box-order ESS threshold of 32. Adding a quadratic term to the size fit improves liquid predictions and worsens vapor predictions. For the L = 8 and L = 10 glass samples, both endpoint signs depend on the disorder subset. The three-observable percolation fit reduces residuals with a second power, but the correction exponent reaches a scan boundary at every cut. The three inferences retain their research-grade ratings.

The [round 13 checks](CMC.rs/VALIDATION.md#round-13-paired-starts-and-scaling-diagnostics) retain all three research-grade ratings. The 32 pairs of ordinary Gibbs chains had 89 sign changes before sustained separation and zero during 12,582,912 production sweeps. Liquid density at N = 152 was 3.74 and 3.08 SE below the large-size predictions. The adjusted glass crossing rates were 23.65% and 24.35%, with larger cold-end standard errors. All five percolation quantile fits retained an unresolved correction exponent. These diagnostics leave the original acceptance criteria and decisions in force.

The [round 14 checks](CMC.rs/VALIDATION.md#round-14-collective-moves-and-common-grid) establish bidirectional collective sampling at N = 152 and T* = 0.91. Particle-centered proposals passed the two new eight-chain checks with minimum box-order ESS 51.15 and 62.24. Ordinary unbiased local flips remain zero and the density extrapolation still fails. At L ≥ 128 the common fine percolation grid gives joint χ²/dof = 2.602, largely through increased peak uncertainties. Smaller cuts fail and the peak-only profile reaches the upper limit. Estimated thermal noise contributes less than 0.6% of the two cold-end glass difference variances. All three scientific ratings remain research grade.

The [round 15 checks](CMC.rs/VALIDATION.md#round-15-independent-size-and-field-checks) retain all three research grades. At N = 189 and 243 all 32 ordinary Gibbs chains clear the density ESS threshold but none reverses. Six-size linear fits give vapor p = 0.726 and liquid p = 6.59 × 10⁻⁸. The independent percolation sample gives joint χ²/dof = 3.604 at L ≥ 32 on the fine grid and peak ν drift 0.764. Pooling 640 distinct disorders per size gives joint unique crossing rates of 14.85% and 15.25% against 95%.

[Rounds 16 and 17](CMC.rs/VALIDATION.md#round-17-literature-checks-and-independent-controls) retain research grade for all three claims. Both the one-trial and four-trial chain groups reject the frozen N = 189 liquid prediction. Test insertion on eight archived chain prefixes finds a gas–liquid factor contrast of −1.55 SE. The ordinary chains still lack reversals. Both additional percolation controls exceed the joint χ² limit at the smallest cut, and the boundary inverse-log ν profile remains open at L ≥ 128. For the supplementary L = 5, 10 spin-glass pair the ξ/L unique rate is 97.45% and the joint rate is 66.85%. The original L = 8, 10 point estimates still have no crossing.

[Round 18](CMC.rs/VALIDATION.md#round-18-paired-thresholds-and-equilibrium-checks) retains the same research grades. Paired wrapping means improve joint fits in both six-size cohorts, but the standalone exponent profiles remain open. An independent N = 8 reconstruction agrees with direct sorted densities. At N = 189, 11 of 256 screened windows lack bidirectional passage. The original zero-trip spin-glass walker returns after extension, while 838 of 4,704 nested comparisons have disjoint one-SE intervals. The extension adds no independent disorder.

[Round 19](CMC.rs/VALIDATION.md#round-19-calibration-and-ordered-histories) retains the three research grades. The open crossing and peak fail the pooled joint check at L ≥ 32. Staged insertion restores both repeats of three of nine weak links. The L = 10 ordered histories reproduce a zero-trip walker with temperature-index autocorrelation time about 17,170 sweeps. The frozen prerequisites can be checked with `python3 -B CMC.rs/examples/cmc_release.py`. The previous finite-system assessment remains in force.

[Round 20](CMC.rs/VALIDATION.md#round-20-conditional-crossing-and-independent-diagnostics) preserves the A–H finite-system ratings. The conditional open-crossing estimate reduces sampling error while the fine-grid joint χ²/dof reaches 11.316 at L ≥ 32. Extending all eight fixed-bias chains raises the minimum order ESS to 53.91. The four-size collective runs pass the mixing checks, but the gas 1/N fit fails (p = 0.00365) and local flips remain absent. The independent spin-glass batch passes thermal checks with joint crossing rates of 5.80% and 17.35%. All three large-system claims remain research-grade.

[Round 21](CMC.rs/VALIDATION.md#round-21-joint-replay-and-sensitivity-checks) checks the archived decision and R20 separately with `python3 -B CMC.rs/examples/cmc_release.py --round20`. Both fail. Independent QR fits reproduce the gas deletion shifts. The R20 liquid fit misses N = 189 by 4.916 combined SE. All 64 single-disorder deletions retain the missing L = 8/10 Binder crossing. These results preserve the finite-system assessment and the research grades for the three extrapolations.

[Round 22](CMC.rs/VALIDATION.md#round-22-input-checks-and-volume-quadrature) strengthens input validation for the three scientific checks. The volume experiment reproduces 16,384 original frames. At N = 189 the estimated liquid density shift from midpoint integration falls from +0.002212 at 16 points to −0.00000785 at 64 points. Six staged links remain unresolved. The production scope and all three research grades are unchanged.

[Round 23](CMC.rs/VALIDATION.md#round-23-disjoint-thermal-histories-and-crossing-sensitivity) verifies physical constraints in the spin-glass reader and checks three disjoint segments of eight archived thermal histories. At β ≥ 1, 71 of 144 comparisons in the last segment exceeded three nominal SE. The R11 and R15 point estimates still lack both L = 8/10 crossings. The isolated Python suite passed all 220 tests. The scientific release decision remains negative.

[Round 24](CMC.rs/VALIDATION.md#round-24-staged-insertion-and-host-structure) tested 48 independent staged insertion chains. The three designs passed both controls and failed all six difficult pairs. At k = 140 two replicas exceeded the trip requirement and differed by 8.31 nominal SE in their log ratios. Host structure also differed at matched coupling stages. The isolated Gibbs suite passed 99 tests. C05 remains research-grade for coexistence extrapolation.

| Scope | A–C exact and limiting checks | D–F dynamics and independent checks | G–H limits and disposition |
|---|---|---|---|
| Efficiency and chain statistics | Integer lag sums, three-valued stopping boundary, Ising domain walls | Heat bath and Wolff, two starts, 123/128 coverage for each of three moments | Checked estimators and strict record validation. Calibrated for the stated chain designs. |
| Ising cost, Clock and XXZ | Four-site enumeration, 4×4 row enumeration, anisotropic dimer expansion | Three Ising kernels, Clock conditional sampling and independent XXZ rejection sampling, explicit move tests | Finite-system comparisons passed. Exclude β = 0 permutation Metropolis from efficiency ranking. |
| Two-box Gibbs and tempering | Ideal gas and four integrated square-barrier observables | Per-move ratios, joint sectors from three starts, independent rejection draws | Finite-system kernel checks passed. Dense-fluid coexistence and size extrapolation remain research-grade. |
| Edwards–Anderson | Exact paired cube and β = 0 limits | Heat bath, exchange, independent Metropolis and overlap sectors | Parseval validation and cancellation tests. Finite-system kernel checks passed. Critical crossing remains unresolved. |
| Reweighting and WHAM | Degenerate two-level systems, energy, heat capacity and ground probability | Detailed balance, overlap connectivity and conditional-likelihood reference | Reject failed count reconstruction. Automatic intervals calibrated on the finite ring only. |
| Network, simplicial and temporal extensions | Four-vertex enumeration, Farey masks and three-vertex generator | Independent traversal, subset maximization and uniformization | Typed rejections, finite-time scope and integration dependency in [the family matrix](CMC.rs/PERCOLATION.md). |

### QMC.rs (4 solvers)

Production status since 2026-08-19: **all four production-ready**. Every
PARTIAL/MISSING criterion cell closed with named-test evidence; criterion G
audited across all four solvers (a silent free-spin fallback on unknown model
names was fixed in source); the cluster solver's single-mode limitation was
closed by validating multi-mode baths rather than documenting it.

| Solver | Status | Evidence beyond research-grade |
|--------|--------|---------|
| Lattice directed-loop | **production-ready** | E+⟨m²⟩+NN Sz+χ_z+Binder U4 vs ED; analytic limits; ergodicity; generic-S scattering identities (S ∈ {1/2, 1, 3/2, 2, 5/2}, both policies, 1e-12); unknown model names and empty edge lists rejected loudly |
| Wormhole (spin-boson) | **production-ready** | Interacting MC-vs-ED (3 obs, z-scores < 4); cross-solver ×2; ergodicity; input validation audited (β/model/bath, malformed tabulated baths) |
| Occupation (cavity-QED) | **production-ready** | ⟨σz⟩,⟨σx⟩,E,⟨n⟩ vs ED (Rabi+JC); cross-solver vs wormhole; machine-precision heat-bath-kernel DB + empirical flow balance with stationary marginal; update graph strongly connected + multi-init vs ED |
| Cluster (longitudinal SB) | **production-ready** | ⟨σz⟩,⟨σx⟩,C(τ) vs ED; cross-solver vs wormhole; multi-init convergence to ED + spin/kink sector visits; **multi-mode baths validated** (mass-weighted kernel identity + 3-observable ED match) |

### MCMC.rs (6 kernels + 3 combinators)

| Solver | Status | Key gap |
|--------|--------|---------|
| NUTS | **research-grade** | Accept-step DB not directly tested (leapfrog reversibility + 6-solver posterior agreement instead) |
| Static HMC | **research-grade** | Same as NUTS |
| Random-walk Metropolis | **research-grade** | Machine-precision DB rule + binned flow balance + cross-solver + non-Gaussian |
| Component-wise Metropolis | **research-grade** | Flow balance + cross-solver + non-Gaussian recovery |
| Slice | **research-grade** | Moment recovery (Gaussian/t/bimodal) + cross-solver agreement |
| Gibbs | **research-grade** | Exact conditional + atomicity |
| Combinators (Then/Repeat/Mixture) | **research-grade** | Determinism at boundaries |

---

## 2. Per-solver 8-criteria breakdown

### CMC.rs — Local Metropolis

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| A | Deterministic identities | ✅ PASS | `metropolis_cache_matches_exact_energy`; energy-cache audit |
| B | ED/exact (≥3 obs) | ✅ PASS | Onsager E, exact finite-Ising N=2–4, 2×2×2 within 4σ |
| C | Analytic limits | ✅ PASS | g=0, high-T ⟨m²⟩→1/4N, strong field polarizes, dimer exact |
| D | Per-update balance | ✅ PASS | `asymmetric_hastings_detailed_balance_n2` (direct DB) |
| E | Ergodicity | ✅ PASS | Multi-seed convergence + BFS strong connectivity (N=2) + aperiodicity |
| F | Cross-solver | ✅ PASS | Metropolis vs Wolff vs SW on 8×8 (3σ); Potts q=3 4-solver at βc (2026-08-19) |
| G | Input validation | ✅ PASS | Topology mismatch, malformed params, unknown lattice; `input_validation.rs` audit (2026-08-19) |
| H | Documented limits | ✅ PASS | VALIDATION.md: 19 solvers with validated domain |

### CMC.rs — Wolff cluster

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| A | ✅ PASS | `wolff_batch_cache_matches_exact_energy` |
| B | ✅ PASS | Langevin O(3), Bessel-ratio O(2) exact; 8×8 cross-solver; Potts q=3/4 full enumeration E+m²+C (2026-08-19) |
| C | ✅ PASS | XY/Heisenberg cluster activation, low-T M→1; Potts β=0 uniform, β=8 frozen |
| D | ✅ PASS | `wolff_detailed_balance_n3` (direct DB) |
| E | ✅ PASS | Multi-seed convergence test |
| F | ✅ PASS | Cross-solver 8×8; Potts q=3 4-solver at βc |
| G | ✅ PASS | Sign-problem rejection, model manifold; input-validation audit |
| H | ✅ PASS | VALIDATION.md documents validated domain |

### CMC.rs — Swendsen-Wang

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| A | ✅ PASS | Batch delta cache |
| B | ✅ PASS | Potts q=3/4 full q^N enumeration: ⟨E⟩, ⟨m²⟩, C at β=0.3/0.8 on N=4/N=8 (2026-08-19; q=2 mapped onto Ising by the enumerator anchor) |
| C | ✅ PASS | β=0 exactly-uniform states (⟨E⟩ = −JΣw/q closed form); strong-coupling frozen ground state |
| D | ✅ PASS | Direct DB on 2-site Ising |
| E | ✅ PASS | Multi-seed convergence test; strongly connected N=2 |
| F | ✅ PASS | 8×8 cross-solver; Potts q=3 4-solver at βc = ln(1+√3) |
| G | ✅ PASS | Input-validation audit |
| H | ✅ PASS | VALIDATION.md documents validated domain |

### QMC.rs — Lattice directed-loop

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| A | ✅ PASS | Scattering-table row normalization + detailed balance at 1e-12 for S ∈ {1/2, 1, 3/2, 2, 5/2} across the model catalog (Heisenberg/XXZ/XY/XYZ+pair-flip/tfim/single-ion/site-resolved mixed spin, both scattering policies); exact integer-2S ladder sum rules (`lattice_scattering_generic_s.rs`) |
| B | ✅ PASS | 3-site Heisenberg: E, ⟨Sz_iSz_j⟩, ⟨m²⟩, χ_z, Binder U4 vs ED |
| C | ✅ PASS | Zero-coupling, high-T, strong-field, Ising dimer, dimer correlation |
| D | ✅ PASS | Scattering table detailed balance (both policies) |
| E | ✅ PASS | 4-site Heisenberg from 3 initial states converge |
| F | N/A | Single lattice solver |
| G | ✅ PASS | Sign-problem rejection, frustration detection; unknown model names rejected up front (a typo can no longer silently build a zero-coupling free-spin model); empty edge lists rejected; invalid β/geometry/spin/coupling data rejected (`input_validation.rs`) |
| H | ✅ PASS | README documents S>1/2 caveat, validated domain |

### QMC.rs — Wormhole (spin-boson)

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| A | ✅ PASS | Scattering DB both policies (1e-12); vertex weights |
| B | ✅ PASS | Interacting MC-vs-ED: ⟨σx⟩, expansion order, C(β/2); z-scores < 4 |
| C | ✅ PASS | Poisson expansion, 2-state partition, spin-inversion symmetry |
| D | ✅ PASS | Table-level DB; loop-abort rollback; worldline invariants |
| E | ✅ PASS | 4-seed convergence + z-score framework |
| F | ✅ PASS | wormhole↔occupation (2 tests), wormhole↔cluster (1 test) |
| G | ✅ PASS | Channel validation, non-stoquastic rejection |
| H | ✅ PASS | README documents basis rotation, convention differences |

### QMC.rs — Occupation (cavity-QED)

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| A | ✅ PASS | Transfer matrix eigensystem; sqrt(n) matrix elements |
| B | ✅ PASS | ⟨σz⟩,⟨σx⟩,E,⟨n⟩ vs ED (Rabi+JC); long crossover #[ignore] |
| C | ✅ PASS | Free spin tanh, uncoupled Bose distribution, exact Z |
| D | ✅ PASS | Sweep kernel is the exact heat bath on closed paths — path density under the sweep's own bridge recipe verified at machine precision (`sweep_kernel_is_exact_heat_bath_on_closed_paths`, lib test); empirical flow balance + stationary marginal vs thermal ED (`occupation_detailed_balance.rs`) |
| E | ✅ PASS | Update graph proven strongly connected by BFS over the bridge update graph (`occupation_update_graph_is_strongly_connected`); multi-init convergence vs ED |
| F | ✅ PASS | Cross-solver vs wormhole (free two-level system) |
| G | ✅ PASS | Beta/slices/cutoff validation |
| H | ✅ PASS | README + Rabi QPT tests document domain |

### QMC.rs — Cluster (longitudinal SB)

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| A | ✅ PASS | Retarded kernel KMS symmetry; quadrature normalization |
| B | ✅ PASS | ⟨σz⟩,⟨σx⟩ (via kinks), C(β/2) vs exact cosh; interacting ED |
| C | ✅ PASS | Free 2-level: kink count vs exact mean; ⟨σz⟩ vs tanh |
| D | ✅ PASS | Worldline invariants (even kink); 10k updates validated |
| E | ✅ PASS | Multi-init convergence to ED from distinct initial worldlines (`cluster_multi_init_converges_to_ed`); chain visits both spin sectors and many-kink sectors (`cluster_chain_visits_both_spin_and_many_kink_sectors`) |
| F | ✅ PASS | Cross-solver vs wormhole (longitudinal model) |
| G | ✅ PASS | Invalid β/model/bath parameters rejected (`input_validation.rs`) |
| H | ✅ PASS | Multi-mode baths validated: retarded kernel equals the mass-weighted single-mode sum (`multimode_kernel_equals_mass_weighted_single_mode_sum`); MC vs multi-mode ED on ≥3 observables (`multimode_cluster_matches_ed_three_observables`); README documents the validated domain |

### MCMC.rs — NUTS

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| A | ✅ PASS | Leapfrog reversibility (1e-12); metric velocity exact |
| B | ✅ PASS | Correlated Gaussian (5 moments) + Student-t cov + bimodal moments vs analytic |
| C | ✅ PASS | Non-Gaussian recovery (bimodal mixture occupancy + Student-t ν=5) |
| D | ⚠️ PARTIAL | Leapfrog reversibility; accept-step DB not directly tested for HMC family |
| E | ⚠️ PARTIAL | Step-size search rescues bad scale; no sector test |
| F | ✅ PASS | 6-solver posterior agreement (15 pairs × 5 moments, \|z\| < 4) |
| G | ✅ PASS | NaN, dim mismatch, non-PD mass matrix, bad configs |
| H | ✅ PASS | VALIDATION.md documents validated targets (Gaussian, Student-t, bimodal) |

### MCMC.rs — Static HMC

Same as NUTS minus U-turn tests.

### MCMC.rs — Random-walk Metropolis

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| A | ✅ PASS | Acceptance statistic bit-for-bit `exp(min(0, Δlog p))`; scale adaptation freeze |
| B | ✅ PASS | Correlated Gaussian (5 moments) + Student-t cov + bimodal moments vs analytic |
| C | ✅ PASS | Bimodal mixture (occupancy symmetry) + Student-t ν=5 |
| D | ✅ PASS | Machine-precision DB identity + binned empirical flow balance |
| E | ✅ PASS | Alternating mode inits on bimodal target (16 seeds); multi-seed convergence |
| F | ✅ PASS | 6-solver posterior agreement (\|z\| < 4) |
| G | ✅ PASS | Zero-dim, bad covariance rejected |
| H | ✅ PASS | VALIDATION.md documents validated domain |

### Carlo.rs — Checkpoint (HDF5)

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| A | ✅ PASS | Sweep count, clocks round-trip |
| B | ✅ PASS | Measurements preserved across checkpoint |
| C | ⚠️ PARTIAL | Legacy fallback (unwrap_or(0)) tested |
| D | ✅ PASS | Clocks (attempted/accepted/event_time) now written+read |
| E | N/A | |
| F | N/A | |
| G | ⚠️ PARTIAL | Missing datasets fall back gracefully |
| H | ✅ PASS | VALIDATION.md documents test coverage |

---

## 3. Cross-cutting gaps (universal blockers)

### Resolved (2026-07-23)

1. ~~Ergodicity entirely untested.~~ → CMC: 4 multi-seed tests. QMC: lattice 3-init + impurity 4-seed. Carlo: thread-count independence.
2. ~~No multi-seed statistical monitoring.~~ → CMC: 16-seed z-score framework. QMC: 3–4 seed z-score per test.
3. ~~QMC cross-solver validation absent.~~ → wormhole↔occupation (2 tests), wormhole↔cluster (1 test).
4. ~~QMC susceptibility/Binder unvalidated.~~ → χ_z vs ED, Binder U4 vs ED.
5. ~~Carlo HDF5 checkpoint untested.~~ → 5 tests (clocks fixed).
6. ~~Carlo autocorr_time hardcoded.~~ → Real estimation + 6 AR(1) tests.
7. ~~Carlo MPI untested.~~ → PT exchange verified under mpirun -np 2.
8. ~~strict-repro dead feature.~~ → Removed.

### Still open

9. ~~MCMC: No detailed-balance test~~ → 2026-08-14: machine-precision log-Metropolis rule + binned empirical flow balance (RW + ComponentWise).
10. ~~MCMC: No AR(1) reference test for ESS~~ → 2026-08-14: AR(1) ρ ∈ {0, 0.5, 0.9, 0.99} vs closed-form ESS.
11. ~~MCMC: No cross-solver moment agreement~~ → 2026-08-14: 6 solvers × 15 pairs × 5 moments, |z| < 4.
12. ~~MCMC: No non-Gaussian recovery~~ → 2026-08-14: bimodal mixture + Student-t ν=5, 4 solvers.
13. ~~CMC NPT/μVT equilibrium values wrong~~ → Resolved by e1a07e4: finite-N reference (⟨V⟩=(N+1)kT/P, Poisson ⟨N⟩) matches exactly; earlier mismatch was a test-formula error.
14. ~~Nightly z-score infrastructure~~ → 2026-08-14: `zscore-monitor` job @64 seeds via `SCUTTLE_ZSCORE_SEEDS`; `just nightly-zscore` locally.
15. ~~Carlo PT exchange dynamics untested; MPI only at -np 2; HDF5 legacy fallback silent~~ → 2026-08-14: analytic acceptance-rate validation (5σ), np 1/2/4 backend exactness + replica round-trips, loud `CheckpointLoadReport`; nightly `carlo-framework` job (`just mpi-test`).

### Still open (2026-08-14, Carlo production hardening residue)

16. Carlo error analysis / merge remains research-grade: no error-bar coverage-calibration test (fraction of independent replicas whose truth falls within 1σ ≈ 68%).
17. `Measurements::read_checkpoint_hdf5` still contains 4 silent fallbacks (shape→zeros, flag→false, member_names→empty ×2) — potential silent data loss on corrupt files; report-only for now.
18. MPI failure modes: a rank-local test panic under mpirun deadlocks peers in collectives (finalize semantics); `with_ranks_per_run(k>1)` topology is untestable in-process (single-init exclusivity). The `pt_exchange` end-to-end entry-point test is np 2 only (its entry point owns the MPI init and cannot probe world size).
19. ~~CMC named gaps residue~~ → Closed 2026-08-19:
    - **Potts q>2**: heat bath + SW + Wolff validated against full q^N enumeration (⟨E⟩, ⟨m²⟩, C; N=4/N=8; q=3/4; β=0.3/0.8), plus β=0/strong-coupling analytic limits, 4-solver cross-solver at q=3 βc, q=4 βc = ln 3 anchor (`CMC.rs/tests/physics/potts_exact.rs`).
    - **Molecule one-body external field**: `DipolarExternalField` API added (additive, backward-compatible; neutral molecules enforced loudly); validated against 2D von Mises and 3D Langevin free-rotor moments with a machine-precision −E·μ identity (`CMC.rs/tests/physics/molecule_external_field.rs`).
    - **Wang-Landau `minimum_visited_fraction`**: unattainable fractions now terminate loudly (`WangLandauTermination::UnreachableBins`) once the discovery plateau establishes the reachable set, instead of silently running to the sweep guard; checkpoints carry the evidence (`CMC.rs/tests/physics/wang_landau_convergence.rs`).
    - **Multi-component worm**: honest-limitation route — multi-component (disconnected/isolated-site) lattices, whose components beyond the defect pair would silently freeze, are rejected loudly at construction; multi-defect/multi-leg worms are documented as not implemented; worm-vs-Metropolis cross-solver added.
    - **Input validation (criterion G) for all 19 solvers**: audited with rejection tests (`CMC.rs/tests/physics/input_validation.rs`); three source holes fixed (Kawasaki/BKL β+J panic path, MultiSpinIsing lattice validation, BKL event-window validation).

### Still open (2026-08-19, CMC production residue)

20. ~~CMC solvers remaining research-grade and why: **microcanonical over-relaxation** (not ergodic alone — physical; use in composition), **hybrid compositions** (only Metropolis+Wolff validated), **MultiSpinIsing** (no cross-solver vs scalar Metropolis, no multi-seed z coverage).~~ → Closed 2026-08-19 (second hardening pass, all via implementation + validation, not documentation):
    - **Multi-component worm implemented** (`src/worm/ensemble.rs`): the HT-graph ensemble factorizes over connected components, so `IsingGraphWormMC::from_lattice` / `IsingGraphWormEnsemble` decompose any (disconnected, isolated-site-including) lattice into per-component sub-lattices, each carrying an independent two-defect worm on a domain-separated derived stream (`RngStreamKey`, component index in the replica field; no RNG state hidden from checkpoints). Observables combine additively; energy measured under the all-physical conditioning (product ensemble preserved); endpoint correlations per component; v2 multi-component snapshots + v1 back-compat. Validated vs full 2^8 spin enumeration (total and per-component ⟨E⟩, two-point correlations, worm-reconstructed ⟨m²⟩) with the partition identity Z_spin = 2^N Πcosh(βJ) Π_c Z_graph,c at 1e-10, and cross-solver vs spin Metropolis on two disjoint 4×4 squares (pooled \|z\| < 4). Genuinely invalid input (empty lattice, β<0, non-finite J, J·weight<0, self-loops) still rejected loudly; the raw `IsingGraphWormModel`+`WormKernel` pair remains connected-only by contract (`worm_multi_component.rs`, 4 tests + 3 lib tests).
    - **Microcanonical over-relaxation → production-ready**: not ergodic alone is physics; production evidence earned in its operated mode (composition). A/D: reflection map is an exact involution (1e-15), norm- and field-projection-preserving, and an isometry (O(2): θ' = 2φ−θ, \|J\|=1; O(3): H = 2ħħᵀ−I orthogonal, det +1 — π rotation about the field) ⇒ deterministic DB T(s↔s') = 1; the kernel is bit-identical to the manual sequential reflection with per-update \|ΔE\| < 1e-12. B/E: Hybrid(Metropolis, Microcanonical) vs exact XY-ring spectral quadrature (⟨E⟩, ⟨m²⟩, ⟨cos Δθ⟩) from hot and cold inits, 8 seeds. F: vs Wolff on 8×8 O(2)/O(3). C: β→0 exact limits and β=8 spin-wave harmonic result (`over_relaxation.rs`, 6 tests).
    - **Hybrid compositions → production-ready**: every pairwise Ising composition (Metropolis/Wolff/SW/heat bath, all six) vs exact enumeration on ⟨E⟩, ⟨m²⟩, C (8 seeds each, pooled Σz gate); composition-boundary semantics proven bit-exact (Hybrid(A,B) ≡ A;B, repetitions(k,j) honored, nested combinator closure, same-seed determinism); continuous O(2) compositions (Wolff+SW, Metropolis+Wolff, Metropolis+ContinuousHeatBath) vs a pure-Wolff reference on 8×8 (`hybrid_compositions.rs`, 3 tests).
    - **MultiSpinIsing → production-ready**: multi-seed z vs exact enumeration (⟨E⟩, ⟨m²⟩, C; β=0.4/0.8; 8 seeds; \|z\|<4, \|z̄\|<2, pooled Σz), the all-64-replica array observable verified against the same exact ⟨E⟩ (replicas are exchangeable valid chains), and cross-solver vs scalar per-site Metropolis on identical physics (⟨E⟩, ⟨m²⟩, ⟨\|m\|⟩ pooled z at both temperatures) (`multispin_cross_solver.rs`, 2 tests).
    - **SW continuous-spin cluster updates validated**: the `SWCore`+`ONModel<D>` path (reflection auxiliary, embedded-Ising activation) matches the exact XY-ring quadrature (⟨E⟩, ⟨m²⟩, ⟨cos Δθ⟩; 8 seeds), O(3) analytic limits (β→0 exact, β=8 spin-wave), and Wolff on 8×8 O(2)/O(3) (`sw_continuous.rs`, 4 tests). The former "continuous-spin cluster updates remain unvalidated" residue is closed by evidence, not rewording.

    CMC.rs suite after this pass: 277 default + 15 long + 73 lib.

---

## 4. Prioritized roadmap

### P0 — Correctness risks (must fix)

| # | Task | Crate | Why |
|---|------|-------|-----|
| P0.1 | Wormhole interacting MC-vs-ED (≥3 obs) | QMC | Weakest solver; only free-limit validated |
| P0.2 | Lattice QMC analytic limits (g=0, high-T, strong field) | QMC | Basic limits missing |
| P0.3 | Lattice QMC susceptibility χ_z vs ED | QMC | χ measured but unvalidated |
| P0.4 | MCMC detailed-balance test for accept/reject | MCMC | Core MCMC correctness unverified |
| P0.5 | MCMC AR(1) reference test for ESS | MCMC | ESS estimator uncalibrated |
| P0.6 | Carlo.rs HDF5 checkpoint round-trip | Carlo | Production restart path untested |

### P1 — Production blockers

| # | Task | Crate |
|---|------|-------|
| P1.1 | Ergodicity: multi-init convergence test (all solvers) | ALL |
| P1.2 | QMC cross-solver: wormhole↔occupation numerical agreement | QMC |
| P1.3 | QMC cross-solver: wormhole↔cluster numerical agreement | QMC |
| P1.4 | SW detailed-balance test (direct, not just cross-solver) | CMC |
| P1.5 | MCMC cross-solver: NUTS vs RWM vs Slice posterior agreement | MCMC |
| P1.6 | Carlo.rs MPI PT exchange protocol test | Carlo |
| P1.7 | CMC Wang-Landau 4×4 un-#[ignore] | CMC |
| P1.8 | MCMC non-Gaussian recovery (mixture, Student-t) | MCMC |

### P2 — Robustness

| # | Task | Crate |
|---|------|-------|
| P2.1 | Acceptance formula machine-precision validation | CMC, QMC |
| P2.2 | Continuous heat-bath analytic distribution match | CMC |
| P2.3 | NPT/μVT interacting equation-of-state | CMC |
| P2.4 | MultiSpinIsing exact-energy test | CMC |
| P2.5 | Thread-count independence test | ALL |
| P2.6 | Carlo.rs Estimate.autocorr_time real estimation | Carlo |
| P2.7 | strict-repro feature test | Carlo |
| P2.8 | Multi-seed nightly z-score monitoring infrastructure | ALL |

---

## 5. Status statement

**Repository: research-grade overall (MCMC physics complete); CMC.rs, QMC.rs and the Carlo.rs framework core reached their target maturity on 2026-08-19.**

- **Carlo.rs**: stable framework core; HDF5 checkpoint, MPI backend, and PT exchange now **production-ready** (analytic exchange-acceptance validation, np 1/2/4 exact fan-out, loud legacy fallback; nightly `carlo-framework` regression job) — 302 suite tests (297 + 5 MPI-ignored); error analysis/merge still research-grade
- **CMC.rs**: 292 suite tests (277 + 15 long) + 73 lib. **All 19 solvers production-ready (2026-08-19, after the second hardening pass)**: physics A–F + audited input validation G + documented domains H for every solver. First pass: Potts q=3/4 vs full enumeration, molecule dipolar external field vs Langevin/von Mises, WL `UnreachableBins` loud termination, criterion-G audit (3 panic paths fixed). Second pass (item 20): the multi-component worm is **implemented** (per-component two-defect worms on domain-separated streams, validated vs full enumeration + partition identity + cross-solver on a disconnected geometry, v1/v2 checkpoints); microcanonical over-relaxation is production-validated **in composition** (machine-precision reflection identities + deterministic DB, exact-quadrature equilibrium, Wolff cross-solver, analytic limits); **every offered hybrid composition** is validated (all six Ising pairings vs enumeration, boundary semantics bit-exact, continuous pairings vs Wolff); MultiSpinIsing has cross-solver (vs scalar Metropolis) and multi-seed z coverage; SW continuous-spin cluster updates validated vs quadrature and Wolff
- **QMC.rs**: 202 tests (195 + 7 long). **Production hardening complete (2026-08-19)**: all 4 solvers **production-ready** — generic-S scattering identities (S ∈ {1/2…5/2}, both policies, 1e-12); occupation machine-precision heat-bath-kernel DB + empirical flow balance + strongly-connected update graph; cluster multi-init/sector ergodicity and **multi-mode baths validated** (kernel identity + 3-obs ED); criterion-G audit with a silent free-spin fallback on unknown model names fixed in source
- **MCMC.rs**: 72 tests (69 + 3 long). All 6 kernels research-grade: detailed balance (machine-precision + statistical), ESS calibrated on AR(1), 6-solver posterior agreement, non-Gaussian recovery; nightly z-score monitoring covers CMC/QMC at 64 seeds
