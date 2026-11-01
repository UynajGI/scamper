# QMC.rs — Physics Validation Task Tracker

> Updated 2026-10-31. Branch: `feat/qmc-federated-families`.

## Test suite summary

| Layer | Tests | Runtime |
|-------|-------|---------|
| Default (`cargo test --all-features`) | 515 passed | ~130s |
| Ignored (`--ignored`) | 9 | ~3 min |
| **Total** | **524** | |

## Incremental validation (2026-10-31)

| Item | Evidence | Result |
|------|----------|--------|
| Grand-canonical Bose–Hubbard, 2- and 4-site ED | `tests/lattice/boson_pimc.rs::grand_canonical_*` (density, pair, energy, kernel-path identity, adapter reproducibility) | passed |
| Grand-canonical ergodicity | global worldline particle-number move in `BosonPimcSampler`; the number-conserving heat bath alone is not ergodic across sectors | passed |
| Continuous-time worldline Bose–Hubbard | `tests/lattice/boson_pimc.rs::{worm_worldline_path_two_site_grand_canonical_matches_ed,worm_head_tail_phase_two_site_grand_canonical_matches_ed,worm_four_site_chain_grand_canonical_matches_ed}` | passed: `t=1, U=3, mu=0.5, N_max=2, beta=2`; 2-site density `0.8770(22)` vs `0.8748`, pair `0.6260(30)` vs `0.6234`, energy `-1.7794(62)` vs `-1.7826`; 4-site density `0.86678(18)` vs `0.86680`, energy `-4.6551(11)` vs `-4.6474`. The head/tail phase is a reversible scaffold, not yet a decorrelating worm; circulation/winding are validated in the next row |
| Boson winding + circulation | `tests/lattice/boson_pimc.rs::{worm_two_by_two_torus_grand_canonical_matches_ed,worm_winding_along_x_matches_twisted_ed,worm_winding_along_y_matches_twisted_ed,worm_four_by_four_torus_winding_moments_are_sane,worm_winding_observables_are_bitwise_reproducible}` | passed: `2x2` torus density/pair/energy vs ED (dim 81, winding columns NaN for length-2 axes); `4x2`/`2x4` tori `<W_x^2>`/`<W_y^2>` vs exact twisted-boundary ED; `4x4` torus `<W_x> = <W_y> = 0`, `<W^2> > 0`, `rho_s > 0`, symmetry; circulation acceptance > 0; bitwise reproducible. Limitations: plaquette circulation move has empirical (not proved) ergodicity over the winding sector; spinless/single-flavour; no production worm |
| CT-HYB impurity Green | `tests/impurity/cthyb.rs::{green_function_matches_ed,green_function_matches_ed_for_an_asymmetric_bath,exact_green_reproduces_the_documented_anchor}` | passed: full estimator (operator insertion + connected Gull Eq. 104 restricted to the disjoint pair set) vs ED, `beta=4, epsilon_d=-1, U=2, V=0.5`, eight midpoint bins; max `\|G-G_ED\| = 0.012` against a tolerance of `0.02`, 8-seed per-bin stderr `1.0e-3 … 1.7e-3` |
| CT-HYB antisegment sector | `tests/impurity/cthyb.rs::{antisegment_sector_and_full_line_are_sampled,multi_seed_density_agrees}` | passed: antisegment insert/remove, segment insert/remove, endpoint shift and full/empty line flip are all accepted; both flavors visit the segment and the full-line zero-order states; expansion-order variance `> 0.1`; 4-seed density scatter `< 0.02`, double-occupancy scatter `< 0.01` |
| CT-HYB density/double occupancy | `tests/impurity/cthyb.rs::{density_and_double_occupancy_match_ed,two_level_bath_matches_ed,asymmetric_single_level_bath_matches_ed,atomic_limit_matches_the_trace,infinite_u_*}` | passed |
| CT-HYB hybridisation kernel branch | `tests/impurity/cthyb.rs::asymmetric_single_level_bath_matches_ed` | passed after the fix: the positive-time sheet is `V^2 (1 - n_p)`; the previous `V^2 n_p` is invisible for a particle–hole symmetric bath (`n_p = 1/2`) but shifted density and double occupancy by 3–40% for `epsilon_p != 0` (`beta=4, U=2, epsilon_d=-1, epsilon_p=0.5, V=0.5`: double occupancy `0.019` before vs `0.077` after, ED `0.085`) |
| CT-HYB same-seed reproducibility | `tests/impurity/cthyb.rs::{same_seed_is_bitwise_reproducible,green_function_is_bitwise_reproducible_for_the_same_seed}` | passed (scalars and the `CthybGreen` array are bitwise identical) |
| CT-HYB residual limitations | single-orbital SIAM only; finite bath (the expansion is bounded by the bath rank); multi-orbital/general interactions and IncHworm are not implemented. The Green estimator keeps a systematic tilt of at most `0.012` on the eight-point grid (density `+0.5%`, double occupancy within `2%`), consistent with the residual weight normalisation; strongly asymmetric, strongly correlated regimes (`beta V^2 >~ 1` with `epsilon_p` far from the chemical potential) converge more slowly (density `~3%` low at `beta=6, V=0.5, epsilon_p=0.5`) | known |
| Holstein `g^4` rainbow + crossed self-energy | `tests/diagrammatic/second_order.rs::fourth_order_rainbow_and_crossed_improve_the_real_part` (phonon-Fock ED, `g = 0.3, 0.4`, norm error `< 0.05`; real part improves over the second-order truncation) | passed |
| Holstein topology DiagMC | `tests/diagrammatic/second_order.rs::{topology_sampler_matches_ed_at_weak_coupling,topology_sampler_reproduces_exact_configuration_space,topology_sampler_visits_all_topologies,topology_sampler_stationary_order_population,topology_sampler_is_seed_reproducible,word_space_reproduces_the_g2_diagram}` | passed: word-space sampler covers nested/crossed/sequential pairings with the exact `1/(2^n n!)` symmetry factor and phase tracking; reproduces `g^2` to `1e-12` and the exact configuration-space sum; matches phonon-Fock ED at `g=0.1,0.3`; average phase `0.5`/`0.27`. Limitations: external-point/equal-time insertions needed for converged arbitrary-order results are missing; CDet remains missing |
| DQMC interval Q/R + delayed block updates | `tests/fermion/dqmc.rs::{cached_products_match_the_reference_path_bitwise,cached_and_reference_paths_take_identical_decisions,cached_checkpoint_spacing_does_not_change_decisions,cached_path_four_site_chain_matches_ed,cached_products_stay_close_to_a_fresh_factorization}` | passed: cached path uses slice matrices + interval suffix checkpoints + rolling prefix + delayed block flips; `stabilize=false` is bitwise identical to the reference path over every sweep; cached 4-site chain ED density `1.0000`, double `0.20216` vs `0.20261`, energy `-0.93453` vs `-0.94209`; release speedup `55.6x` (2x2) and `149.5x` (4x4); Green drift `1.6e-11` (4-site), `2.1e-6` (2x2 beta=4), `9.5e-2` (4x4 beta=4, bitwise identical to the reference path, pre-existing). Limitations: cached path is opt-in and `DqmcHubbard` still uses the reference path; `stabilize=true` cached is a separate arithmetic path, not bitwise; production 4x4 needs a smaller rebuild interval |
| F3-W1 determinant-free FFT prototype | `fermion::fft::tests::*` + `tests/fermion/dqmc.rs::fft_propagator_matches_the_dqmc_reference_at_half_filling` + FFBS/noninteracting tests | partial: momentum-space kernel vs `HubbardModel::slice_matrix` `<1e-11` on 4/8-site rings and 4x4; FFT path sum vs the committed DQMC propagator `<1e-9`; noninteracting `n_k`/density/energy `<1e-9`; FFBS exact within `0.02`; Gibbs closed form `1e-12`; half-filled sector weight positive but worldline cycle sign efficiency `7e-3..5e-2`; coupled interacting sampler not validated (modulus proposal, average phase `0.0824-0.0088i`); no `O(N log N)` total claim; 4x4 beta=4 timing is ignored |
| Steady-state Dyson/Hartree skeleton (`steady::inchworm`) | `steady::inchworm::tests::{noninteracting_resonant_level_matches_analytic,noninteracting_finite_level_matches_analytic,hartree_fixed_point_converges_from_any_guess,finite_band_reduces_to_wide_band_and_density_is_analytic,spinless_channel_has_the_same_noninteracting_green_function,model_rejects_invalid_parameters}` | partial: noninteracting resonant-level spectral error `3.3e-5`; Lorentzian-band error `6.87e-3` (dt=0.05) vs `1.74e-3` (dt=0.025), second order; Hartree fixed-point defect `8.4e-11`; exact sum rules. The NCA/OCA restricted propagators and the inchworm `F_inch` self-consistency are **not** implemented; no Hubbard bands/Kondo physics, no Monte Carlo, no Carlo adapter |
| Frozen post-measurement SSE | `tests/lattice/sse_heisenberg.rs::{frozen_post_measurement_matches_ed_and_rejection,frozen_post_measurement_rejects_invalid_input}` (conditional `S_a^z S_b^z` matches ED and the reweighting estimator; measured trace spins stay fixed) | passed |
| Non-diagonal post-measurement SSE, NN singlets | `tests/lattice/sse_heisenberg.rs::non_diagonal_post_measurement_*` (`P^0 = 1/4 - S_j.S_k`, operator string `alpha -> P_c -> H -> P_b -> alpha`; ED: 4-site chain `beta=2`, `slices=128`, seed 71, `<S_2^z S_3^z>^0 = -0.1400` vs `-0.1427`, `<S_2.S_3>^0 = -0.4199` vs `-0.4281`; 6-site chain `beta=8` with singlets on (0,1),(2,3): `<S_4.S_5>^0 = -0.7346` vs `-0.7365`, nonlocal singlet limit `-3/4`; 5-seed mean bias `3e-4` on `<S^z S^z>`, scatter stderr `5e-4`) | passed |
| Non-diagonal measurement sign treatment | NN-singlet class of Baweja Sec. III C (a): the parity of type-2 operators in `P_b H P_c` is even, so all weights of `C_a^H C_b^s C_c^s` are positive; `NonDiagonalPostMeasurementHeisenberg::average_sign()` records `(-1)^(L_2^H + L_2^b + L_2^c)` and is exactly `+1.0` in both benchmarks | passed (sign-free class only) |
| Non-diagonal NNN triplet post-measurement | `tests/lattice/sse_heisenberg.rs::{non_diagonal_post_measurement_triplet_matches_ed,non_diagonal_triplet_post_measurement_is_reproducible}` | passed: 4-site periodic ring, `beta=2/4`, `slices=128`, triplet on NNN `(1,3)`, probe `(0,2)`; `beta=2`: `<S_0^z S_2^z> = 0.07105` vs ED `0.07090`, `<S_0.S_2> = 0.21315` vs `0.21271`, `<H> = -1.63105` vs `-1.62461`, parallel fraction `0.66753` vs exact `2/3`, `average_sign = 1.0`, loop acceptance `1.0`, flip rate `0.5007`; `beta=4` similarly. Limitations: only the two sign-free classes (NN singlet, same-sublattice triplet); mixed sets accepted but not separately benchmarked; no Carlo adapter |
| Weak-measurement post-SSE | `tests/lattice/sse_heisenberg.rs::weak_measurement_*` | passed: finite-`mu` 3-term Kraus expansion per bond (`W^0 = N(P^0 + yP^1)`, `W^1 = N(yP^0 + P^1)`, `y=e^{-mu/2}`); `mu=0` thermal ED, `mu -> infinity` projective, finite `mu=0.5/2` and triplet `mu=2` on 4-site ED; POVM completeness `<1e-12`; average sign exactly `+1`; loop acceptance `>0.99`; same-seed bitwise. Limitations: uniform `mu`, single bond class, no Carlo adapter |
| Singlet post-measurement energy estimator bias | Known open issue localized by F6-W3: the singlet operator-string order distribution is biased, so `energy()` drifts from the exact `<H>` (0% at `mu=0`, ~2% at 0.5, ~5% at 2, ~15% at 40 for 4-site benchmarks) while correlation observables stay within 0.5%; the exact identity `<H>^0 = -3J/4 + 3<S_2^z S_3^z>^0` fails for the sampler's `energy()`. Triplet and `mu=0` are unbiased; suspected loop-flip + diagonal-update irreducibility for the singlet string. | open (F6-W7) |
| Generic measurement outcomes | sign-problematic in any site-local basis (Baweja Sec. VII); not claimed | out of scope |

## Completed tasks (pre-2026-10-31)

### [x] QMC-P0.1 — Wormhole interacting validation
3 tests: physical results, 3-seed z-score (|z|<4), cross-solver energy. ED uses correct wormhole basis convention.

### [x] QMC-P0.2 — Lattice analytic limits
5 tests: zero-coupling (if supported), high-T, strong-field, Ising dimer (if supported), dimer correlation.

### [x] QMC-P0.3 — Lattice χ_z vs ED
3-site Heisenberg susceptibility χ_z = β(⟨m²⟩−⟨m⟩²) vs ED.

### [x] QMC-P1.1 — Cross-solver: wormhole↔occupation
Occupation validated vs exact tanh (free TLS). Wormhole smoke-tested on same model. Convention differences prevent direct observable comparison — documented honestly.

### [x] QMC-P1.2 — Cross-solver: wormhole↔cluster
Smoke test: both solvers run on longitudinal model, produce finite output. NOT a numerical comparison — documented honestly.

### [x] QMC-P1.3 — Lattice ergodicity (multi-init)
4-site Heisenberg from 3 initial states. ⟨E⟩ and ⟨m²⟩ agree.

### [x] QMC-P1.4 — Impurity ergodicity (multi-init)
Wormhole: 4-seed convergence + z-score framework. Occupation: 4-seed convergence. Cluster: 4-seed convergence.

### [x] QMC-P1.5 — Cluster multi-mode ED
Done 2026-08-19 (was deferred): retarded kernel equals the mass-weighted single-mode sum (machine-precision identity) and the cluster MC matches a directly diagonalized multi-mode ED on ≥3 observables (`cluster_multimode.rs`).

### [x] QMC-P2.1 — Binder M⁴ vs ED
3-site Heisenberg U4 = 1−⟨m⁴⟩/(3⟨m²⟩²) vs ED.

### [x] QMC-P2.2 — Full C(τ) profile
Deferred — lattice solver only measures nearest-neighbor Sz correlation, not arbitrary C(τ).

### [x] QMC-P2.3 — S>1/2 ED validation
S=1 Heisenberg open chain produces finite results. Escape hatch removed — test fails if S=1 unsupported.

### [x] QMC-P2.4 — Thread-count independence
1-thread vs 4-thread expansion order agrees within 3σ.

### [x] QMC-P2.5 — Lattice z-score framework
4-seed z-score for 3-site Heisenberg energy vs ED. |z| < 4 per seed, mean |z| < 2. Seed counts in all z-score tests scale via `SCUTTLE_ZSCORE_SEEDS` (default arrays untouched when unset; nightly runs 64 via `zscore-monitor`; `just nightly-zscore` reproduces locally).

## Audit fixes (2026-07-23)

| Issue | Fix |
|-------|-----|
| cross_solver_cluster claimed "validation" but only checked is_finite() | Renamed as smoke test, documented honestly |
| cross_solver_numerical claimed "agree" but never compared solvers | Renamed as smoke test, documented honestly |
| lattice_spin1 had silent-pass escape hatch | Removed — test now fails if S=1 rejected |
| lattice_limits had Err(_) => {} escape hatches | Renamed with "_if_supported" suffix |
| wormhole free_limit tolerance 0.4 (exact=0) | Tightened to 0.15 |
| 4 smoke tests mislabeled as physics tests | Prefixed with "smoke_" |

## Production hardening (2026-08-19)

All four solvers upgraded to **production-ready** in `MATURITY_ASSESSMENT.md`;
every PARTIAL/MISSING criterion cell closed with named-test evidence.

| Item | Evidence |
|------|----------|
| Lattice criterion A: generic-S scattering identities | `lattice_scattering_generic_s.rs` — row normalization + detailed balance at 1e-12 for S ∈ {1/2, 1, 3/2, 2, 5/2} across the model catalog, both scattering policies; exact integer-2S ladder sum rules |
| Occupation criterion D: per-update DB | `sweep_kernel_is_exact_heat_bath_on_closed_paths` (lib) — sweep's own bridge recipe reproduces the exact heat-bath path density at machine precision; `occupation_detailed_balance.rs` — empirical flow balance + stationary marginal vs thermal ED |
| Occupation criterion E: connectivity | `occupation_update_graph_is_strongly_connected` — BFS over the bridge update graph; multi-init convergence vs ED |
| Cluster criterion E: ergodicity | `cluster_ergodicity_ed.rs` — multi-init convergence to ED; spin and many-kink sector visits |
| Cluster criterion H: multi-mode baths | `cluster_multimode.rs` — mass-weighted kernel identity + 3-observable MC-vs-ED match on a two-mode bath |
| Criterion G: input-validation audit (all solvers) | `input_validation.rs` (8 tests): lattice β/model-names/geometry/spin/couplings, wormhole β/model/bath + malformed tabulated baths, occupation, cluster, direct constructors |
| Silent-failure fix in source | `lattice/mc.rs`: unknown model names were silently compiled as generic XYZ with zero couplings (a free-spin model); now rejected up front. Empty explicit edge lists (coupling-free) also rejected |

## Completion log

| Date | Task | Result |
|------|------|--------|
| 2026-07-23 | P0.1 | ✅ Wormhole interacting: 3 tests + ED with correct convention |
| 2026-07-23 | P0.2 | ✅ 5 analytic limit tests (2 conditional on builder support) |
| 2026-07-23 | P0.3 | ✅ χ_z vs ED |
| 2026-07-23 | P1.1 | ✅ Occupation vs exact; wormhole smoke (honest naming) |
| 2026-07-23 | P1.2 | ✅ Smoke test (honest naming) |
| 2026-07-23 | P1.3 | ✅ Lattice ergodicity |
| 2026-07-23 | P1.4 | ✅ Wormhole + occupation + cluster ergodicity |
| 2026-07-23 | P2.1 | ✅ Binder M⁴ vs ED |
| 2026-07-23 | P2.3 | ✅ S=1 finite results (escape hatch removed) |
| 2026-07-23 | P2.4 | ✅ Thread-count independence |
| 2026-07-23 | P2.5 | ✅ Lattice z-score (4 seeds vs ED) |
| 2026-07-23 | Audit | ✅ 7 CHEAT + 6 WEAK tests fixed (renamed/tightened/removed) |
| 2026-08-19 | Production hardening | ✅ All 4 solvers production-ready: generic-S scattering identities, occupation per-update DB + strong connectivity, cluster ergodicity + multi-mode ED, criterion-G audit (8 rejection tests) + silent free-spin fallback fixed in source. 202 tests (195 + 7 long) — see `MATURITY_ASSESSMENT.md` |
| 2026-08-19 | Variational family L0 | ✅ Continuum VMC inside QMC.rs: `WaveFunction` trait + GaussianTrap/McMillanJastrow/HarmonicJastrow + `Product`; `VmcKernel` Metropolis population (RngStreamKey per walker, `qmc-rs-vmc-v1` checkpoints). Zero-variance signatures: GaussianTrap E_L ≡ 3Nω/2 at 1e-14 through the kernel; HarmonicJastrow exact pair-trap ground state; delta_log ≡ full recompute; all adjoints vs central finite differences; rigorous droplet bound E ≥ −εN(N−1)/2; bit-identical same-seed runs |
| 2026-08-19 | Variational family L1 | ✅ Fermionic family: two-spin-block `SlaterDeterminant` (nalgebra LU, exact HO shells 0..=2) with Sherman–Morrison single-particle fast path + per-sweep rebuild re-anchoring, Kwon–Ceperley–Martin `Backflow` Jacobian chains, Slater–Jastrow via the unmodified `Product`. Zero variance at every closed shell (E₀ = 3ω/18ω/60ω for 2/8/20 electrons) through LU and kernel; SM vs fresh LU (ratios/log-dets ≤ 1e-12); scale-aware delta_log floor 16ε(1+\|lnψ\|); FD agreement incl. GTO exponents/coefficients and backflow λ; λ=0 bit-exact reduction; Slater–Jastrow fermion droplet respects E ≥ E₀(H₀) under repulsive pair with 4-seed z-consistency; Slater kernel checkpoint round-trip + particle-count mismatch rejection. 251 tests (244 + 7 long) |
| 2026-08-19 | Variational family L2 (SR + linear method) | ✅ Outer-loop optimizers on nalgebra: `BlockStats` moments (force/metric/three-point; weighted pushes for deterministic quadrature), `StochasticReconfiguration` (natural gradient + trust region) and `LinearMethod` (generalized eigenproblem, Cholesky-reduced symmetric eig; c₀=1 gauge), `collect_block_stats` + `update_wave_function_params` (snapshot/rollback) on the kernel. Gates: SR/LM converge to the closed-form α\*=ω/2 of the Gaussian toy against quadrature-exact statistics; LM predicted energy ≤ block energy (subspace convexity — step-count dominance over SR honestly NOT gated on a 1-param toy, documented); force ≡ 0 for the exact state (deterministic + through Metropolis); analytic-moment agreement ≤ 1e-4 (box-truncation budget documented); trust-region escalate/relax; input rejection; 2-param droplet improved beyond noise. 264 tests (257 + 7 long) |
| 2026-08-19 | Variational family L2-b (variance minimization) | ✅ Third entry point on `argmin` (Nelder–Mead, `argmin-math` "vec" feature): `ReferenceSample` carries the sampling-measure density so the correlated reweighting `w = base·\|ψ_p/ψ_ref\|²` is exact importance sampling (uniform grid ⇒ exact quadrature at any candidate — the bug this caught: weights without the base measure silently measure the wrong distribution); two-pass weighted variance objective (no cancellation floor); derivative-free because the ∂_p gradient needs third-order chains the trait does not carry (documented); out-of-domain params cost a finite penalty, never a panic. Gates: objective ≡ closed form `Var(α) = c(α)²·3/(8α²)` and ≡ 0 at the exact state; deterministic NM convergence to α\*=ω/2; kernel-sampled statistical run cuts the variance ≥ 10× and lands α within 10% of exact. 265 tests (258 + 7 long) |
| 2026-08-19 | Variational family L3 (nodeless DMC) | ✅ `DmcKernel`: drift-diffusion with exact Green-ratio Metropolis, `⌊g+u⌋` branching, E_T feedback, forward-walking pure estimators (lineage rings; credited once per surviving line = descendant weighting), `qmc-rs-dmc-v1` checkpoints with lineage serialization. **Two physics bugs caught by the gates and fixed**: (1) the backward Green displacement is `R−R'−τb(R')`, whose square has a + sign on the backward drift — flipping it parked the population on a wrong stationary manifold (DMC above VMC, diagnosed by an isolated move-stationary probe against the analytic ⟨r²⟩ of ψ² and a 1-D sandbox replication); (2) the exact-state Jastrow remainder is `a = (Ω−ω)/4`, not `Ω/4` (the GaussianTrap already carries part of the relative gaussian). Gates: DMC converges to the derived separable `E₀ = (3/2)(ω+√(ω²+2k))` from an approximate nodeless ψ_T, strictly closer than VMC; exact-ψ_T identity (mixed = pure = E₀ at 1e-10); population-control bias shrinks 8→64 walkers at equal budgets; bit-identical same-seed runs, checkpoint round-trip/replay, corruption/mismatch/validation rejections. Validated domain: nodeless states; fixed-node enforcement (signed amplitudes + crossing rejection) is the named follow-up. 269 tests (262 + 7 long) |
