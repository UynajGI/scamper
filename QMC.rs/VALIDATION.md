# QMC.rs — Physics Validation Task Tracker

> Updated 2026-11-18 (HEAD `dabfdbe`, the Phase F production anchors). Branch: `feat/qmc-federated-families`.

## Test suite summary

| Layer | Tests | Runtime |
|-------|-------|---------|
| Default (`cargo test --all-features`) | 894 passed, 0 failed, 14 ignored | ~1740s (slowest binary ~1163s) |
| Release scale anchors (`--release --test scale_*`, not in default count) | 105 passed, 0 failed | ~520 s total |
| Ignored (`--ignored`) | 14 | not re-run in this round (~3 min) |
| **Total** | **931** | |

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
| CT-HYB hybridisation kernel branch | `tests/impurity/cthyb.rs::asymmetric_single_level_bath_matches_ed`, `tests/impurity_delta_audit.rs::u0_density_tracks_the_exact_finite_bath_result` | passed after two fixes: (i) the factor is `V^2 (1 - n_p)` (an earlier `V^2 n_p` was invisible for a particle-hole symmetric bath); (ii) the exponential sits on the **mirrored** branch, `M(t) = Delta(-t) = V^2 (1 - n_p) exp(-eps_p (beta - t))` on `0 < t < beta`, not `V^2 (1 - n_p) exp(-eps_p t)`. The second point is not an overall sign: `Delta(t)` and `Delta(-t)` coincide at `eps_p = 0`, which is why it survived the symmetric anchors. Exact `Z(V) = 5.268292735 + 7.671163195 V^2 + 3.806392545 V^4` (Fock ED, `det(1 + e^{-beta M})` and a 4x4 T-product double integral agree); density vs 16-state ED after the fix: `U=0.001, V=0.2` `1.4521844` vs `1.4519669` (`z = +0.08`), `U=0.001, V=0.4` `1.4236636` vs `1.4262593` (`z = -1.00`), `U=2, V=0.2` `0.8490206` vs `0.8481587` (`z = +0.58`), `U=2, V=0.4` `0.8370307` vs `0.8369417` (`z = +0.06`); before the fix the same runs were low by `1.4e-2` to `4.7e-2` (`z = -4.9` to `-18.5`). The multi-orbital U=0 anchor improves in the same direction (total density `2.630522(8559)` vs `2.627206`, `z = 0.39`). |
| CT-HYB same-seed reproducibility | `tests/impurity/cthyb.rs::{same_seed_is_bitwise_reproducible,green_function_is_bitwise_reproducible_for_the_same_seed}` | passed (scalars and the `CthybGreen` array are bitwise identical) |
| CT-HYB residual limitations | single-orbital SIAM only; finite bath (the expansion is bounded by the bath rank); multi-orbital/general interactions are in `multiorbital` and IncHworm is separate. The Green estimator keeps a **systematic** tilt of about `1.9e-2` at the last midpoint bin for an asymmetric bath (`tau = 3.75, beta = 4`, stable across seeds and sweeps: `0.0213` at 30 000 sweeps, `0.0188` at 120 000), which is why that anchor runs 120 000 sweeps at the `0.02` tolerance; the density anchors in `tests/impurity_delta_audit.rs` pin the kernel branch at `|z| <= 1` independently. The earlier "density ~3 % low for strongly asymmetric baths" was the mirrored branch and is gone. | known |
| Holstein `g^4` rainbow + crossed self-energy | `tests/diagrammatic/second_order.rs::fourth_order_rainbow_and_crossed_improve_the_real_part` (phonon-Fock ED, `g = 0.3, 0.4`, norm error `< 0.05`; real part improves over the second-order truncation) | passed |
| Holstein topology DiagMC | `tests/diagrammatic/second_order.rs::{topology_sampler_matches_ed_at_weak_coupling,topology_sampler_reproduces_exact_configuration_space,topology_sampler_visits_all_topologies,topology_sampler_stationary_order_population,topology_sampler_is_seed_reproducible,word_space_reproduces_the_g2_diagram}` | passed: word-space sampler covers nested/crossed/sequential pairings with the exact `1/(2^n n!)` symmetry factor and phase tracking; reproduces `g^2` to `1e-12` and the exact configuration-space sum; matches phonon-Fock ED at `g=0.1,0.3`; average phase `0.5`/`0.27`. Limitations: external-point/equal-time insertions needed for converged arbitrary-order results are missing; CDet is implemented and validated separately (see the CDet row) |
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
| Heisenberg independent worm (`lattice::worm::WormHeisenbergSampler`) | `tests/lattice/worm_heisenberg.rs::{two_site_dimer_matches_ed,dimer_energy_matches_ed,four_site_ring_energy_matches_ed,dimer_total_spin_sum_rule,same_seed_reproduces_results_bitwise,agrees_with_deterministic_loop_sse_on_energy,four_site_ring_matrix_matches_ed}` (7 passed, 30.5s) | passed: `(3/4)<sigma_i sigma_j>` reduced once per configuration (the earlier per-gap reduction was biased toward Neel by ~37%: dimer `beta=2` `-0.6347` against exact `-0.4612`); dimer `beta=2` `-0.4640(31)` vs ED `-0.4612` (z=0.89), `beta=4` `-0.6995(31)` vs `-0.6979` (z=0.50); full 4x4 ring correlation matrix, `beta=2` worst z=1.15 and `beta=4` worst z=0.89 over seeds 67-70 (error ~5x the naive single-chain bound, which is the autocorrelation budget), on-site `+3/4`, total-spin sum rule, energy vs deterministic-loop SSE, same-seed bitwise. Limitations: bipartite nearest-neighbour only, `J>0` only, no cluster/spin-flip move, `O(nN)` per proposal, `head_visits` at `tau != 0` not validated |
| DMFT self-consistency on the Bethe lattice (`impurity::fermionic::dmft`) | `tests/impurity/dmft.rs::{u0_fixed_point_is_exact,atomic_limit_matches_hubbard_atom,small_u_matches_second_order_expansion,convergence_history_and_reproducibility,physical_trends_in_u,matsubara_transforms_round_trip,bethe_hilbert_transform_matches_numerical_convolution,config_validation}` (8 passed; `ctint_drives_the_loop` ignored as slow) | passed: `U=0` fixed-point residual `8.431e-13`, `max\|G_loc - g_bethe\| = 2.329e-13`, 72 iterations; atomic limit `max\|G_loc - G_at\| = 8.26e-14`, `max\|Sigma - Sigma_at\| = 3.03e-12`, `n = 0.500000000`; Bethe Hilbert transform worst error `7.2e-15`, DOS norm `1.0`; Matsubara round trip `1.03e-7`, occupancy `0.654824`; second-order deviation `7.689e-5` at `n_tau=512` -> `1.796e-5` at 1024 (`U=0.5`) and `4.004e-4` -> `9.349e-5` (`U=1`), ratio `~4.28` consistent with `O(h^2)`; mixing 0.5/1.0/0.3 -> 58/53/79 iterations, residuals `7.3e-13`/`6.8e-13`/`8.4e-13`, mixing-independent `Sigma` (`4.7e-14`); trends at half filling monotone. Limitations: Bethe lattice only, single-orbital paramagnetic; `SecondOrderSolver` is a weak-coupling validation tool (`U/t <~ 1`); the CT-INT solver replaces the high-frequency tail by the Hartree shift and its average sign collapses (`0.0045` at `beta=4, U=2`) |
| Dressed second-order impurity solver (`impurity::fermionic::dressed_second_order`) | `tests/impurity/dressed_second_order.rs::{zero_interaction_matches_the_bare_propagator_pointwise,bare_second_order_self_energy_matches_the_analytic_convolution,self_consistent_iteration_stays_close_to_the_bare_truncation_at_small_u,cross_solver_green_function_matches_ctint_at_weak_coupling,deviation_from_qmc_grows_with_the_omitted_orders,solution_is_reproducible_at_fixed_configuration,reference_average_sign_and_order_are_measured}` (7 passed) | passed: `U=0` reproduces the bare propagator to `5.551e-17`; the bare second-order self-energy equals the analytic convolution `-U^2 G0^2 G0(-tau)` to `1e-12`; `U=0.05` dressed vs bare `2.019e-4`; truncation error against ED of the same finite bath (`eps_d=-U/2`, bath `[(-0.5,0.6),(0.5,0.6)]`, `beta=1`, 128 slices, eight points): `5.050e-6` (`U=0.25`), `4.148e-5` (`U=0.5`), `5.647e-4` (`U=1`), monotone. At `U=0.25`, 256 slices give `6.36e-6`, matching the independent inchworm solver (`6.355e-6`), and the two agree in `Sigma` to `1.9e-12`. Cross-solver at `beta=1, U=0.5`: density `0.499998`, `max\|dG\| = 1.983e-3` (`max z = 1.69`), where the CT-INT reference's own statistical floor is about `2e-3` (mean sign `0.7251`, mean order `0.214`); same-seed reproducible. **Pre-fix numbers (`2.569e-3`/`5.140e-3`/`2.360e-2`, previously explained as omitted higher orders) came from a wrong sign in the self-energy (`+U^2 G^2 G(-tau)` and `+0.5U^2` on the kernel diagonal instead of `-U^2`/`-0.5U^2`); ED arbitrates with `6.4e-6` versus `2.8e-3`.** Limitations: second-order (GW-like) truncation of the inchworm hierarchy, not a converged inchworm — segment-by-segment advance and higher-order vertex diagrams are not implemented; reliable roughly for `U/(pi Delta_bath) <~ 1` and `beta U <~ 10`; the iteration can fail to converge (`converged = false`) |
| Imaginary-time inchworm, NCA level (`impurity::fermionic::inchworm`, **partial**) | `tests/impurity/inchworm.rs::{zero_interaction_is_exact,advance_windows_grow_with_the_determined_region,repeated_runs_are_bitwise_identical,one_rung_tracks_the_second_order_truncation,weak_coupling_matches_ctint_and_exact_diagonalization,intermediate_coupling_matches_cthyb_and_exact_diagonalization,slice_refinement_lowers_the_error,rung_resummation_changes_the_self_energy_but_not_yet_the_propagator}` | passed: hybridization summed exactly, `U = 0` Green's function exact to `2.8e-15` (`n = 0.5000000394`); weak coupling (`U = 0.5`, `beta = 1`, four rungs) matches CT-INT with `z <= 1.83` (`max|dG|/max|G| = 5.5e-3`, `n = 0.50004` vs `0.50062(363)`); intermediate coupling (`U = 1`, `beta = 2`) relative error `3.8e-2` against CT-HYB (`n = 0.50026` vs `0.49946(439)`, `z = 0.18`), truncation-limited (8x slices move it 3.96e-2 -> 3.83e-2); slice refinement monotone; same seed bitwise. **Limitation: NCA level — OCA and higher crossing diagrams are not implemented** (ring/ladder family through `O(U^8)`, `max_rungs = 4`), **Wave 4 additions:** optional one-crossing (OCA) channel `InchwormConfig::oca` (default off) replacing exactly one bubble by the crossed bubble `Pi_x(tau)=G(tau)G(tau)`; at half filling `Pi_x=-Pi_ph` so the `U^3` single-crossing term cancels 96.2% of the ladder bubble (`max|Sigma_ladder-Sigma2| = 2.542e-2` vs `max|Sigma_OCA-Sigma2| = 9.57e-4`). Honest result: OCA does **not** improve the Green's function (`3.833e-2 -> 3.839e-2` relative error at `U=1`, `beta=2`), so it stays off by default; it does fix the local moment — double occupancy `<n_up n_down>` goes from NCA `0.20466` to OCA `0.19090` against ED `0.19013` / CT-HYB `0.18823(219)` (`z = 7.50 -> 1.22`). `InchwormSolution::double_occupancy()` uses `U(<n>^2 - <n_up n_down>) = int_0^beta dtau Sigma_c(-tau) G(tau)`, exact as `U -> 0` (`|d - n^2| < 1e-12`). Remaining: a true OCA pseudoparticle resummation and multi-crossing diagrams |
| Multi-orbital CT-HYB (`impurity::fermionic::multiorbital`, **partial**: inherited `Delta` bias) | `tests/multiorbital_ed.rs` (8 passed): `{atomic_limit_trace_matches_fock_sum, configuration_weight_matches_independent_reference, noninteracting_green_function_matches_one_body_ed, single_orbital_reduces_to_siam_model, u0_density_matches_exact_ed, two_orbital_ed_anchor, degenerate_orbitals_are_symmetric, invalid_parameters_are_reported_by_field}` | passed: two orbitals, `beta=2`, `epsilon=[-0.5,-0.25]`, `U_m=[1.5,1.2]`, `U'=1.0`, baths `[(0.30,0.45),(-0.50,0.30)]` and `[(0.15,0.40)]`, ED over the 10 spin-orbitals (`2^10=1024`): `n_0=0.68651(416)` vs `0.68997`, `D_0=0.05142(109)` vs `0.04913`, `n_1=0.51235(451)` vs `0.50311`, `D_1=0.02899` vs `0.02907`, `<n_0 n_1>=0.23717(283)` vs `0.23424`, average sign `1.000000`; atomic-limit trace `2e-16`, hand-built weights `<1e-12`, non-interacting `G_0` `<=1e-10`, one-orbital reduction to `SiamModel` `<=1e-12`. The `U=0` anchor is `2.630522(8559)` vs `2.627206` (`z = 0.39`, all orbitals `|z| <= 0.53`) after the hybridization mirror fix (see the kernel-branch row); before it the same anchor was 1.1-1.4 % low, which is what triggered the audit. |
| Keldysh real-time CT-INT (`steady::keldysh`) | `tests/steady/keldysh.rs::{u0_sampler_matches_exact_reference,u0_greater_matches_and_anticommutator_holds,finite_interaction_estimator_is_self_consistent,contour_length_does_not_change_the_answer,rejects_invalid_parameters}` (5 passed) | passed, finite-`U` window: at `U=0` the sampler reproduces the 256-dimensional full diagonalization — `n = 0.631519555`, five `G^<`/`G^>` points to `1e-9`, `<cos theta> = 1.000000`, mean order 0, and the anticommutator `G^<(0)+G^>(0) = i(2n-1)`; contour length `T_max = 2 -> 4` at `U=0.05` changes `n` by `3.4e-4` and every `G^<` by at most `1.6e-3`; `U=0.05` `n = 0.61941` vs ED `0.61880` (`\|d\| = 6.1e-4`, 0.4 sigma, mean sign phase `0.758`, order `0.188`); `U=0.2` `n = 0.58599` vs `0.58203` (0.6 sigma, phase `0.313`, order `0.902`). Limitations: discrete bath (quasi-periodic correlators, no true `t -> infinity` steady state), no self-energy, no analytic continuation, spin degeneracy assumed, `O(k^3)` determinant rebuild per update, no inchworm/bold resummation; the real part of `G^<(0.6)` at `U=0.05` is `-0.3194(14)` against exact `-0.2998` (about 7% high in magnitude), so long-time correlators are not yet quantitative; the validated window is `U <= 0.2` |
| CDet determinant resummation (`diagrammatic::cdet`) | `tests/diagrammatic/cdet.rs::{single_level_weights_match_hand_calculation,single_level_series_matches_closed_form,ring_weights_match_explicit_determinants,partition_and_green_series_are_consistent,bath_sector_matches_free_spectrum,series_matches_exact_diagonalization,series_truncation_converges,monte_carlo_matches_exact_diagonalization,monte_carlo_order_grows_with_window,invalid_parameters_are_rejected}` (10 passed, 202s) | passed: weights to `1e-13`; `M=1` series vs closed form `2e-8`; `M=4` finite-bath anchor `Z_1/(Z_c Z_d) = 0.708381491` (ED) vs fourth order `0.709193477` at 24 slices (gap `8.1e-4`; third order gap `5.4e-3`), Richardson `0.711271835`, worst fourth-order Green error `7.649e-4`; truncation error falls `1.61e-1 -> 5.02e-2 -> 1.23e-2 -> 2.33e-3` for orders 1-4; vacuum-sector Monte Carlo `0.712120126(5936572)` vs ED (0.63 sigma) with average sign `0.456200(5968)` (analytic `0.708/1.552`), local Green at `tau=1` `0.739275(453688)` vs ED `0.744322` (1.1 sigma); mean order grows with the window (`0.108 -> 0.494` for `beta=0.5 -> 2`). Limitations: one impurity, finite noninteracting bath, contact instantaneous interaction, asymptotic `U` expansion (max order 8, at most 64 slices), imaginary time only, no thermodynamic limit, ring sites `>= 3` |
| Long-range / per-bond Heisenberg worm (`lattice::worm`, F1-W6) | `tests/worm_long_range.rs` (9 passed): `{dimer_matches_analytic_ground_state_and_ed, ring4_next_nearest_only_is_two_dimers, dimerized_ring_matches_ed, long_range_bipartite_power_law_matches_ed, finite_beta_bond_sum_identity_holds, frustrated_bond_tables_are_rejected, uniform_constructor_matches_uniform_couplings, fixed_seed_reproduces_bitwise, invalid_inputs_are_rejected_with_fields}` | passed: per-bond `W = (beta^n/n!) prod_b (J_b/2)^{n_b}`; dimer `E = -0.74870(117)` vs `-0.75`, `<S_0.S_1> = -0.74885(8)`; 4-site ring with only `J2 = 1` (two dimers) `E = -1.39715(274)` vs `-1.5` (multi-chain error), `<S_1.S_3> = -0.69772(49)` vs `-0.69791`, nearest-neighbour correlators `< 0.0011` in magnitude; dimerised 6-site ring (`1.0`/`0.35`) `E = -2.13060(344)` vs `-2.12823`, three distance scales within `z < 2.8`; `K_{3,3}` power law `alpha = 1` (`E = -5.22548(1089)` vs `-5.24707`) and `alpha = 2` (`E = -10.17714(1404)` vs `-10.17865`), correlations `z <= 1.21`; finite-beta identity `E - sum_b J_b <S_i.S_j> = 0.00178(3684)` (`z = 0.48`); average sign `1.0000`; same-seed reruns bitwise. Limitation: frustrated (non-bipartite) bond tables are rejected with `InvalidParameter{field:"topology"}` because the closed-string move set departs from the exact `|W|` ensemble there (`<n> = 1.318(4)` vs `1.404` on the triangle) — the analytical sign rule (exchange-operator parity on frustrated bonds) is recorded, but a correct sampler for those tables is a separate work package. |
| SU(N) directed loop (`lattice::directed_loop`) | `tests/lattice/loop_su_n.rs::{su2_degenerates_to_the_spin_half_worm_sampler,su3_matches_dense_exact_diagonalization,su4_matches_dense_exact_diagonalization,sum_rule_and_normalization,same_seed_is_bitwise_reproducible,rejects_invalid_input}` (6 passed) | passed: continuous-time operator-list sampler for `H = J sum_b P_b` (unnormalised convention), no Trotter error and no order truncation; `N = 2` uses the sublattice-rotation expansion (`average_sign == 1`) and `N >= 3` the permutation expansion with `(-1)^n` reweighting. Four-site periodic ring vs dense colour-basis ED (`dim 81` for N=3, `dim 256` for N=4): N=2 beta=2 `E = -1.86658(3097)` vs `-1.887006` (z=0.66) and four bond correlators z<=0.83; N=2 beta=4 `-1.99822(2343)` vs `-1.997986` (z=0.01); N=3 beta=1 `-1.41182(8167)` vs `-1.489009` (z=0.95); N=4 beta=1 `-1.82271(4870)` vs `-1.851480` (z=0.59). `average_sign` matches the exact `Z_AFM/Z_FM`: `0.10064(344)` vs `0.101227` (N=3) and `0.17763(286)` vs `0.179027` (N=4); `sum_b <P_b> = <H>` at z<1.5; `<P_ii> = 1`; same-seed bitwise in both expansions. Limitations: `N >= 3` has a structural sign problem (no unitary product basis makes every swap matrix element non-positive for `N >= 3`), so `average_sign` falls to `0.0144` (N=3) and `0.0523` (N=4) at beta=2 and to `2.7e-4` / `0.0290` at beta=4; `N = 2` needs a bipartite graph; frustrated `N >= 3` is accepted but unvalidated; single-bond correlators are ratios of signed sums and can leave `[-1, 1]` when the sign is small (bond averages are quoted); no field, general spin `S`, bond-dependent `J` or worm sector |
| Resonant valence-bond wavefunction (`variational::wavefunction::valence_bond`) | `tests/variational/valence_bond.rs` (14 passed): `{two_site_singlet_matches_analytic,four_site_ring_is_the_exact_ground_state,six_site_ring_has_a_positive_gap,coverings_are_complete_distinct_and_guarded,normalisation_matches_the_covering_overlap_algebra,variational_bound_holds_across_the_theta_family,monte_carlo_reproduces_exact_weights,sampling_is_bit_reproducible}` | passed: `\|psi> = sum_C exp(theta (L(C) - L_max)) \|C>` over exactly enumerated perfect matchings, `\|C> = prod (up_a dn_b - dn_a up_b)/sqrt 2`, with the Marshall-consistent even->odd (A->B) dimer orientation — the naive `i < j` orientation puts the equal-weight four-site superposition in the `E = 0` excited state. Two-site energy and correlation exact; four-site ring `E = -2.000000000000` vs ED `-2.000000000000` with `\|<RVB\|ED>\|^2 = 1` and `Z = 3.000000000000001`; six-site ring `-2.700000000000` vs `-2.802775637732` (3.67% above, overlap^2 `0.9715`, per-bond `0.0171`); normalisation vs an independent covering-overlap algorithm to `1.5e-16` for N=2,4,6,8; the variational bound holds for every tested theta; MC energy `-2.699219(2269)` (z=0.34) and two configuration probabilities at z=-0.11 and -0.50; SR drives the four-site state from `theta = +0.5, E = -0.577530811545` to `theta = -10.405071, E = -2.000000000000`. Limitations: `(N-1)!!` covering enumeration, `MAX_COVERINGS = 200_000` and `N <= 16` (practical `N <~ 10-12`); `S^z = 0` sector with real amplitudes only; not the exact ground state beyond two and four sites; VMC only, no projection |
| Power-method projection (`variational::kernel::power`) | `tests/variational_power.rs` (8 passed): {two_site_projector_reproduces_singlet_and_triplet,four_ring_matches_dense_ed,walker_projection_improves_a_variational_trial,monte_carlo_estimator_matches_the_variational_energy,shift_and_step_budget,local_energy_agrees_with_the_rvb_implementation,marshall_guards,synthetic_start_is_normalised_and_non_zero} | passed: `(Lambda - H)^k` projection plus Gram–Schmidt against already-converged lower states, in a fixed `S^z` sector with a rigorous spectral bound for `Lambda`. Two sites: `E0 = -0.750000000000` / `E1 = +0.250000000000` (exact), `abs overlap = 1.1e-16`. Four-site ring: `E0 = -2.000000000000` / `E1 = -1.000000000000` (dense ED identical), `abs overlap = 8.6e-17`, residual `1.3e-17`. Six-site ring walker at `tau = 0.02`: `E = -2.7996 +- 0.0154` vs `-2.80278` (`z = 0.20`, acceptance `0.039`, `ESS = 0.82`); four-site ring from a rough trial `-1.95772 -> -1.99812 +- 0.0211` (`z = 0.09`). `Lambda`/`k` table for `Lambda = 3.5, 5, 13` and `k = 5, 20, 100` converges exponentially once `Lambda` exceeds the spectral bound. Limitations: fixed shift (large `k` wasteful), single Gram–Schmidt sweep, walker variant only on 4/6-site rings, fixed `S^z` sector, no Carlo adapter |
| Coupled determinant-free FFT sampler (`fermion::fft::CoupledWorldlineSampler`) | `tests/fermion_fft_coupled.rs` (9 passed): {references_agree_up_to_the_trotter_bias,coupled_weight_enumeration_is_exactly_canonical,free_kernel_phase_matches_the_free_propagator,coupled_sampler_reproduces_the_exact_canonical_ensemble,coupled_configuration_stays_in_the_canonical_sector,phase_efficiency_marks_the_low_temperature_boundary,fft_kernel_matches_the_dense_determinant_element,dqmc_samples_the_grand_canonical_ensemble,shipped_coupled_sampler_status_quo} | passed with an explicit sign-limited window. Single-configuration weights reproduce the canonical enumeration to `1.07e-14` (`U = 0.5`) and `8.05e-15` (`U = 2`); the identity-closure sector matches `(tr T)^2` exactly. Free kernel (`U = 0`, `beta = 0.25`): `n_0 = 1.3220 +- 0.0167` vs ED `1.3202` (`z = 0.11`), mean phase `0.2963` vs analytic `0.3152`. Interacting: phase `0.215`/`0.047`/`0.018` at `U/t = 0.5/1/2` (`beta = 2`), with error amplification `1570`/`6987`/`~2.6e6` and effective samples `2.5`/`1.1`/`0.0` of 4000 — the sampler is quantitative only while `|<s>| >~ 0.05` (`U <~ 1`, `beta <~ 0.5`); the `phase_efficiency` test pins that boundary and asserts the monotone fall with `U`. The canonical sampler and the grand-canonical DQMC are compared explicitly so the ensemble mismatch is not mistaken for a bug. `delta_t = 0.25` rows isolate `beta` and `U`. Limitations: no stabilisation, so strong coupling and low temperature are sign limited; no Carlo adapter; the FFT kernel itself is regression-checked against the dense determinant element at `<=1e-9` |
| MPS trial wavefunction (`variational::wavefunction::tensor_network`) | `tests/mps_variational.rs` (15 passed): `{four_site_ring_is_exact_at_bond_dimension_four,four_site_ring_schmidt_spectrum_has_rank_four,analytic_gradient_matches_central_differences,sampled_histogram_matches_exact_probabilities,variational_energy_never_falls_below_ed,six_site_chain_is_exact_at_bond_dimension_four,vmc_energy_reproduces_ed_when_the_ansatz_is_exact,stochastic_reconfiguration_lowers_the_energy}` | passed: open-boundary MPS `psi(s) = A_1^{s_1}...A_N^{s_N}` with exact contraction `O(N D^2)`, environment gradient `d ln|psi|/dA = delta(sigma,s_i) L_i R_{i+1}/psi`, and exact i.i.d. `|psi|^2` sequential sampling from the Gram recursion. Four-site ring at `D = 4`: `E = -2.0000000000` vs ED `-2.0000000000` (`4.44e-16`, variance `<= 1e-20`, fidelity 1); six-site chain at `D = 8`: `-2.493577133888` vs ED identical (`< 1e-12`); at `D = 4` the gap is `1.079e-3`. The four-site ring needs `D = 4`: its `2\|2` Schmidt rank is 4 (measured spectrum `0.8660254, 0.2886751 x3`, matching the analytic `a+b, a-b, b, b`), so the `D = 2` gap `0.35` is the truncated-subspace gap, not an error. Analytic gradient vs central differences: worst relative error `1.407e-7`. VMC with 200k samples hits the ansatz energy at `z = 0.27`/`0.52` and the exact energies to `4.4e-16`/`2.2e-12`; sampled histograms match `\|psi\|^2` to `4.75e-4` (1e6 draws) and `1.15e-3` (200k draws). SR lowers the `D = 2` ring from `-0.169749` to `-1.674012`, always above ED. Limitations: open boundary only, no SU(2)/S^z symmetry, real amplitudes, `from_amplitudes` is successive-SVD truncation rather than a DMRG sweep |
| Electron-phonon CT-INT (`diagrammatic::ep_ctint`) | `tests/diagrammatic/ep_ctint.rs::{free_fermion_limit_is_exact,single_site_matches_closed_form,single_site_matches_fock_ed,two_site_chain_matches_fock_ed,second_order_coefficient_matches_perturbation_theory,average_sign_is_reported,same_seed_is_bitwise_reproducible,invalid_parameters_are_rejected}` (8 passed) | passed: Holstein model with the phonons integrated out, `D(tau) = g^2 cosh[(tau - beta/2) omega0]/sinh(beta omega0/2)` (Gull 2011 Eq. 131; Assaad-Lang density-density vertex structure, Eqs. 143-148); the symmetric kernel replaces the asymmetric form, which breaks `D(beta - tau) = D(tau)` (its integral is `1.368 g^2/omega0` instead of 2 at `beta omega0 = 1`). `g = 0` is exact to machine precision (`1.131404255723`, `< 1e-12`, empty configuration rather than sampling error); three single-site parameter sets match the closed form with `\|z\| <= 0.73` over density, double occupancy, energy and phonon number; a 12-state phonon Fock ED reproduces that closed form to `8.6e-11` (6-state truncation `4e-5`); the two-site two-flavour run matches Fock ED at `\|z\| <= 1.26`; the second-order coefficients are `4.000008`, `2.500008`, `-1.500009` against the analytic `beta/omega0`, `0.625 beta/omega0` and `-<n^2>_0/omega0` (the `8e-6` is finite-difference truncation); `average_sign = 1.000000` at every measured point. Limitations: no fast update (`O(m^3)` rebuild and factorisation per proposal); weak-coupling `g^2 D` series; one or two flavours; pure Holstein coupling; single Einstein mode; no sign curing |
| Steady-state Keldysh inchworm (`steady::inchworm_keldysh`) | `tests/steady_inchworm_keldysh.rs` (7 passed): {u_zero_is_structurally_exact,u_zero_matches_exact_diagonalisation_on_the_grid,exact_diagonalisation_calibration,ctint_cross_check,time_step_refinement,truncation_order_table,validation_and_quadrature} | passed: closed-Keldysh-contour hybridisation inchworm with restricted propagators and a layered `F_inch` fixed point. `U = 0` is structurally exact — `n = 0.631519554769579` (256-dim ED identical), `max abs dG^< = 1.63e-15` at `dt = 0.1`, zero sweeps. Cross-check against `steady::keldysh` CT-INT: density `z = 0.43 / 1.25 / 0.13` at `U = 0.20 / 0.35 / 0.50`, while `G^<` against ED is `9.16e-3 / 2.67e-2 / 5.43e-2` — the truncation ceiling, not statistics (the CT-INT-vs-`G^<` deviation is already `6.8 sigma` at `U = 0.2`). Grid refinement `dt 0.2667 -> 0.1333` changes `n` by `1.70%`. Truncation table: NCA `n = 0.536164` (phase `0.970`), ladder `0.534631` (`0.968`), ladder+OCA `0.536169` (`0.971`). Limitations: NCA/one-crossing OCA only (no 2CA+), single impurity level with a discrete bath, no Monte Carlo segment sampler, no Carlo adapter; trustworthy window `U <~ 0.2` |
| Quantum trajectories and entanglement entropy (`steady::trajectory`) | `tests/steady/trajectory.rs::{spontaneous_emission_matches_exact_master_equation,driven_damped_two_level_matches_exact_master_equation,fermion_chain_matches_exact_master_equation,no_dissipation_keeps_every_trajectory_pure,entanglement_entropy_of_known_states,chain_entanglement_entropy_versus_bipartition,two_time_correlator_matches_exact_master_equation,same_seed_is_bitwise_reproducible,invalid_parameters_are_rejected}` (10 passed, 2 diagnostics ignored) | passed: Lindblad unravelling with `JumpScheme::{EndOfStep,Midpoint}` and `dt \|\|sum L^dag L\|\|_2 <= 0.5` enforced with the spectral norm. Ensemble vs dense Liouvillian exponentials: spontaneous emission (`16x16`) to `4.3e-4` in populations and `<sigma_z>` (z<=1.27); driven damped two-level to `7.6e-4` (z<=2.15); three-site two-fermion chain (`64x64`) on eight observables to `7.2e-4` (z<=1.74) with `\|\|rho - rho_exact\|\|_F/\|\|rho_exact\|\|_F = 1.766e-3`; two-time correlator `<sigma_z(t) sigma_z(0)>` at z=1.03; Bell pair `S_vN = ln 2` to `1e-12`, product state `0`, maximally mixed qubit `2 ln 2`; Hamiltonian limit: all 16 seeds have zero jumps, `S_vN < 1e-12` and `max \|\|psi - exp(-iHt) psi_0\|\| = 3.22e-15`. Limitations: the integrator is globally first order in `dt` (measured bias ratio `4.00` per `4x` step reduction; `EndOfStep` is first order with an eight times larger constant), so `dt` must keep the `O(dt)` bias under the statistical error; dense `n ~ 16` only; no generic fermionic sign mechanism beyond the Jordan-Wigner signs carried by the occupation basis; no steady-state claim — the ensemble solves the master equation of the chosen initial state |
| General non-diagonal bond operators (`lattice::sse_heisenberg`, **partial**) | `tests/lattice/sse_heisenberg.rs::{bond_operator_conventions_hold,general_post_measurement_degenerates_to_the_singlet_class,general_post_measurement_reproduces_the_thermal_ensemble_for_a_trivial_kernel,general_post_measurement_reproduces_the_diagonal_kernel,general_post_measurement_reproduces_ed_on_a_single_bond,general_post_measurement_handles_a_non_su2_bond,general_post_measurement_reproduces_ed_on_a_two_bond_povm,general_post_measurement_rejects_overlapping_bonds,general_post_measurement_rejects_invalid_input}` (8 passed; the mixed-attachment class is not reachable from this derived seam -- see the rotated row) | **partial**, two defects found and fixed, one anchor open. Defect 1 (fixed): `recompute()` never wrote the propagated row back into `spins`, so diagonal vertices were inserted against a stale pair — seed 99 reported a non-closing string in `59/500` snapshots and the rows disagreed in `392/500` (`25 466` rows); both counters are now zero and the identity-kernel `<S_0^z S_1^z>` moved from `+0.0472 +- 0.0078` to `-0.1340 +- 0.0040` (exact `-0.1290`). Defect 2 (fixed): the lattice model is already in the `sigma^z` rotated basis, and a second rotation by `R = prod_{j in B} sigma_j^x` turns a mixed-sublattice exchange matrix element into a flip (`|up up> <-> |down down>`), so the measured channels are `{Diagonal, Flip}` and a flip vertex connects *horizontally*; the old `Triplet -> Crossed` connection was incompatible with that channel set, which rejected almost every loop flip and left the chain non-ergodic. With `general_connection()` returning `Vertical` for `Identity` and `Horizontal` for `Diagonal | Swap`, the anchors are (four-site ring, `beta = 2`, 64 slices, bond `(0,1)`, 5k burn-in + 200k samples in 20 blocks): identity `E = -1.5476 +- 0.0145` vs `-1.5477` (0.00 sigma); identity `<S_0^z S_1^z> = -0.1274 +- 0.0025` vs `-0.1290` (0.66); diagonal `[1,.5,.5,.25]` `-0.0467 +- 0.0057` vs `-0.0479` (0.19); singlet `-0.2186 +- 0.0012` vs `-0.2185` (0.08); non-SU(2) `[1,.3,.2,.7]`/`exchange=0.4` `0.1086 +- 0.0070` vs `0.1140` (0.78, was `37.7 sigma`); single-bond POVM `P([0]) = 0.6311` vs `0.6369` (tolerance `0.03`); two-bond POVM `[0.4883,0.1457,0.1348,0.2312]` vs `[0.4879,0.1490,0.1490,0.2141]` (tolerance `0.03`). Open anchor: same-colour NNN triplet, four-site ring, bond `(0,2)`, `beta = 3`, 64 slices — `<S_1^z S_3^z> = 0.1458 +- 0.0061` vs ED `0.0812` (`10.7 sigma`). The weight is exact (`W` is one term of `Tr[P e^{-beta H} P]`, symmetric Metropolis, constant orientation rescaling `1.236/0.528`), and the `O_0/O_1` half-split of the diagonal element is validated in the exact small-`beta` limit (`beta = 0.05`: `0.0817 +- 0.0035` vs `0.0833`, `z = 0.46`; two-sided class version `0.0857 +- 0.0044`). What is missing is now quantified exactly: splitting the same anchor by the measured bond into the diagonal half `D = diag(1,1/2,1/2,1)` and the pure exchange half `E` gives `(D,D): Z = 351.2008, <S_1^z S_3^z> = +0.169544`; `(D,E) = (E,D): Z = 37.9112, -0.190205`; `(E,E): Z = 39.9112, -0.180673`; total `Z = 466.9343, +0.081192` (the ED value). The mixed families hold 16.2 % of `Z` with the large negative correlation, so the even-sector restriction gives `0.133809`: the sampled `0.1458` is not even that value, and no class-sampling repair can reach `0.0812`. Reaching them requires the Hamiltonian string to swap the measured pair - the odd transposition `(0 2)`, or the even `(0 2)(1 3)` with two live exchange vertices. All four updates preserve the parity of `n_exchange`, `Identity` has weight zero by construction (`propagation_weight`, `post_measurement.rs:1659`), the instrumented histogram is `[0,0,0,0,4650,0,0,0,350]` (only `(D,D)` and `(S,S)`, with 26 470 rejected `recompute` calls in 5 000 sweeps), and the anchor's mean sign is exactly `1.0000` - the odd sector is absent, not rare. The repair is therefore a new sampler (rotated basis plus an explicit negation channel), not a joint move on these four updates; the sign-free sibling class gives `0.0814` on the same geometry as a reference. |
| Rotated-basis gauge sampler (`lattice::sse_heisenberg::rotated_measurement`, **validated**, experimental) | `tests/lattice/sse_heisenberg.rs::{rotated_post_measurement_matches_ed_at_short_beta,rotated_post_measurement_triplet_class_is_validated,rotated_post_measurement_reaches_the_mixed_attachment_families,rotated_post_measurement_reproduces_the_thermal_ensemble_for_a_trivial_kernel,rotated_post_measurement_reproduces_the_diagonal_kernel,rotated_post_measurement_degenerates_to_the_singlet_class,rotated_post_measurement_handles_a_non_su2_bond,rotated_post_measurement_reproduces_ed_on_a_single_bond_povm,rotated_post_measurement_reproduces_ed_on_a_two_bond_povm}` | `chi(s) = (-1)^(#down on sublattice B)` makes `K = -chi H chi + J N_b/4 = sum_b (J/2)(D_b + X_b)` elementwise positive; `M~[out,in] = chi(out) M[out,in] chi(in)` leaves diagonal entries unchanged, flips the exchange entry on a mixed-colour bond and keeps it on a same-colour bond. Weights are exact order by order (`beta = 2/3`, `n <= 5`, ratio `1.000000`, relative `1e-14`). Anchors (four-site ring, `J = 1`): NNN triplet `(0,2)` `beta = 3` `0.0761 +- 0.0037` / `0.0797 +- 0.0030` vs `0.0812` (`z = 1.4 / 0.5`), short `beta = 0.05` `0.0850 +- 0.0010` vs `0.0833` (`1.6`), diagonal kernel `z = 1.2`, singlet `z = 2.0`, identity kernel `<S_0^z S_1^z> = -0.1296 +- 0.0049` vs `-0.1290` (`0.1`) and `E = -1.4108 +- 0.0410` vs `-1.5477` (`3.3`), non-SU(2) `0.0960 +- 0.0048` vs `0.1140` (`3.8`, mean sign `0.59`), single-bond POVM `P([0]) = 0.6183` vs `0.6369` (tolerance `0.03`), two-bond POVM `[0.4965, 0.1476, 0.1529, 0.2030]` (tolerance `0.03`). The joint exchange-pair move samples removals uniformly over eligible sites with the exact Hastings factor `E / ((n - 1) K)`, taking sweep acceptance from `0.007` to `0.039` and the replay from 29/43 to **43/43**; `<n> = 8.61 / 8.62` against `8.5703`. Limits: bipartite lattices only, no `Carlo` adapter, identity energy and non-SU(2) correlation still the two weakest anchors. |

| 2026-11-17 | F1-W4 compact on-the-fly operator storage | ✅ Validated (`lattice/sse_heisenberg/on_the_fly.rs`, 323 lines; `tests/lattice/sse_on_the_fly.rs`, 5 passed). `OperatorStorage::{Wide(Vec<Operator>), Compact(OnTheFlyOperators)}` packs one `u32` per slot (`0` null, `2*bond+1` diagonal, `2*bond+2` exchange). Opt-in via `with_compact_storage()`; the diagonal update, loop update and measurement path consume the same random numbers in the same order. Bit-for-bit agreement on 4x4 periodic, `J=1`, `beta=2`, `M=256`, seed `0x5eed_0f1a`, 300 sweeps: per-sweep `order`, all `256x16` spins, `energy().to_bits()` and the full operator string agree; final counters (`acceptance`, `loop_acceptance`, `loop_flip_rate`, `nearest_neighbor_z`) agree by bits. Memory at `M=1024`: 16384 B -> 4096 B (**4.00x**). Wall clock unchanged (release 81.056 -> 79.687 us/sweep, 0.983x). Dimer `beta=2` energy -0.464825 +- 0.003774 vs finite-beta exact -0.461235 (within 5 sigma). Limits: `u32` caps bond indices at `2^31-1`; the vertex view is a read path, not a new sampling algorithm |
| 2026-11-17 | F1-W5 finite-size scaling and zero-temperature extrapolation | ✅ Validated (`lattice/scaling.rs`, 1818 lines; `tests/lattice/scaling.rs`, 21 passed). `BinderCumulant` with delta-method error, `crossing_point`/`crossing_series`, `LinearFit`, `PowerLawFit::{fit, fit_corrected, fit_corrected_free_omega}` (log-domain Levenberg-Marquardt, covariance recomputed at the final parameters), `data_collapse`, `zero_temperature_extrapolation` (1/L linear and quadratic), `nu_from_straightness`, `tfim_critical_gap`. **Hard anchor, exact 1D TFIM** `Delta(L)=4 sin(pi/(2(2L+1)))` for `L=8..64`: corrected fit **nu = 1.0008305 +- 0.0018234** (z = 0.4555 vs 1), straightness estimator `nu = 0.999645` (relative 3.55e-4), plain power law deliberately offset `nu = 1.025514` (+2.55%, asserted); `L*Delta` quadratic in `1/L` gives **3.141599521 +- 0.003836** vs pi (z = 0.002); closed-form gap equals the exact value bit for bit. Also: `crossing_point` absolute error 5.551e-17; noisy power law `chi2/dof = 0.80891/1.12559/0.99059/1.00605` over four seeds (b within 4e-4); Binder on 20000 Gaussian samples `U4 = -0.000459 +- 0.011469` (z = 0.040), two-state `+-1` gives `2/3` exactly; synthetic 2D Ising collapse residual falls 2115.07 -> 762.24 -> 285.05 while `nu=0.6` inflates it 47x and a 1% `Tc` error 126x. Limits: `data_collapse` returns a residual, not a fitted `(Tc, nu, beta/nu)`; `chi2_per_point` is a relative diagnostic, not a p-value |
| 2026-11-17 | F1-W7 deterministic parallel loop construction | ✅ Validated for determinism, characterisation for speed (`sse_heisenberg/sampler.rs` +234 lines; `tests/lattice/sse_parallel_loop.rs`, 3 passed). `with_parallel_loops(bool)` (default off) cuts space-time nodes into fixed contiguous chunks whose count depends only on the slice count and thread pool, unions locally in order and defers the few crossing edges to one serial pass; the loop-flip RNG loop is untouched, so trajectories are identical. Evidence: 4x4 `beta=2` `M=256` (4096 nodes) over 200 sweeps agrees on canonical labels, flattened `spin_at`, `order` and `energy` every sweep (819200 node decisions); 200 random configurations x 5 sweeps agree on canonical labels; labels invariant across 1/2/3/4/8/16 threads. **No speed-up at small sizes**: release 8 threads, 8x8 (`beta=2`, `M=256`, 1000 sweeps) 0.2434 s -> 0.2780 s (0.875x), 16x16 (`M=512`, 60 sweeps) 0.1066 s -> 0.0844 s (1.263x); loop builder alone 0.615x and 0.839x. The serial cross-chunk reduction and rayon overhead dominate at 256 nodes, so the switch stays off and the numbers are pinned as a characterisation test. Limits: serial reduction is an Amdahl ceiling; no universal thread sweet spot |
| 2026-11-17 | F3-W3 constrained-phase AFQMC | ⚠️ Partial (`fermion/afqmc.rs`, 1182 lines; `tests/fermion/afqmc.rs`, 17 passed). `Constraint::{Path, Phase}`; `Path` is bit-frozen against `9c47c13` (18 `u64` fingerprints). `Phase` adds charge-channel HS fields (`gamma = sqrt(dt U)`), importance weights `R = e^{-|phi|^2/2} O(phi)/O(0)`, acceptance `max(0, Re R)` and the gauge `Phi <- e^{-i arg O/(N_up+N_down)} Phi`; analytic `log_overlap_gradient/curvature` are public. Half-filled six-site ring at `U = 1`: `Path` gives `E/site = -1.3503173 ± 0.0001059` vs ED `-1.350193049` (`z = -1.17`); `Phase` gives `-1.3485902 ± 0.0000641` (`0.12 %` bias, `z = +25`, ~69x samples needed for `3 sigma`), `mean_cos_phase = 0.92746`. The phase factor is physical and quantitative: `1 - <cos dtheta> = 0.02486/0.04896/0.09604/0.18183` at `U = 0.5/1/2/4`, i.e. `~ dt U`, halving exactly with `dt` (`0.094150 -> 0.048512` at `U = 2`). **Not met:** the four-site `U = 2` ring stays above ED by `+0.020042` (`Path`, `z = +41.3`) and `+0.115344` (`Phase`, `z = +200`), with the upper-bound sign and independent of `dt` (`6e-5` between 0.05 and 0.025) and of the projection window — the intrinsic constraint bias, not statistics or Trotter error. The mixed two-body estimator keeps its bias (`<n_0 n_1>` `z = +500`; back-propagation not implemented). About 45 % of four-site `U = 2` slices are dropped by the phase constraint (survival asserted). Usability criterion: `dt U <~ 1` (long-run `mean_cos_phase > 0.5`), not a fixed `U`. Also fixed two pre-existing bugs: walkers never renormalised their determinants (overflow past `tau ~ 30`, every move silently rejected) and the test-side Jordan–Wigner string used an empty interval on the closing bond of a ring (free four-site ring read `-4.9932`, should be `-4.0`). |
| 2026-11-17 | F3-W4 zero-temperature projector QMC | ✅ Validated (`fermion/projector.rs`, 1392 lines; `tests/fermion_projector.rs`, 10 passed + 1 ignored diagnostic). Sign-free half-filled four-site ring (`t = 1`, `U = 2`, `δτ = 0.05`, 2000 sweeps, 20 bins): `sign = +1.000000`, `density = 1.000000 ± 0.000000`, `acceptance = 0.792`. Energy tracks the exact mixed curve `Σ|c_n|²e^{−βE_n}E_n/Z` at every projection time: `−0.613237 ± 0.003827` (`β = 0.5`, `z = +0.53`), `−0.649268 ± 0.005334` (`1`, `z = −0.57`), `−0.679661 ± 0.005973` (`2`, `z = −0.54`), `−0.698129 ± 0.006485` (`4`, `z = +0.36`), `−0.704879 ± 0.005568` (`8`, `z = +0.36`), and at `β = 8` `|E − E₀| = 2.2e-3` against `E₀ = −0.707107`. Double occupancy matches the exact mixed values (`0.176708 ± 0.001517` at `β = 1`, `0.163671 ± 0.001427` at `2`, `0.151877 ± 0.002332` at `4`), and the correlations use the exact mixed reference (`<n₀n₁> = 1.060267 ± 0.003854` vs `1.061556`, `z = −0.33`; `<n₀n₂> = 0.939733` vs `0.938444`, `z = +0.33`). The dimer reproduces `Tr[Pᵀ e^{−βH} P]` by exact enumeration of its `2⁴` field configurations (relative `4.1e-3`, the Trotter `O(Δτ²)` residual). **Corrected diagnosis:** the earlier short-`β` gap was *not* a missing two-body contraction — a brute-force many-body evaluation of `<L|H|R>/<L|R>` reproduces the sampler's `<K>`/`<D>` to `1e-15`. The defect was a second `|det|` factor in `ProjectorEstimate::from_measurements` (the Metropolis chain already samples `∝ |det|`, so the effective measure was `|det|²`; dimer enumeration separates them: `ΣwE/Σw = −1.096594`, `Σw²E/Σw² = −1.143213`, chain `−1.141508`). One-line fix, sampler untouched (FNV fingerprint `0xbf104dc9b1dc9cf3`). `forward_walking: Option<usize>` (`split = L/2 + k`) is implemented and validated as the identity on the energy (all `k` within `1.6σ`), while `<D>` drifts from `0.1245` (`k = 0`) to `0.1629` (`k = L/2`). Limitations: fixed `(N↑, N↓)` sector, free-electron trial determinant, Trotter `O(Δτ²)`; forward walking carries no energy information at finite `β`. |
| 2026-11-17 | F2-W3 general interactions | ✅ Kanamori on the multi-orbital segment solver (`impurity/fermionic/interaction.rs`, 400 lines; `multiorbital.rs` +182/−11; `tests/impurity_general_interaction.rs`, 13 tests). U=0 single-particle limit vs 256-dim Fock ED: density[0] 1.742774±0.003156 vs 1.743916 (z −0.36), density[1] +1.33, double[0] −0.61, density[total] 3.559567±0.004860 vs 3.557001 (z 0.53), n[0up]n[1up] +1.58, n[0up]n[1dn] +0.15. Three interacting Kanamori points (U=2/J=0.2, U=4/J=0.4, U=3/J=0.75, β=2) worst \|z\| = 1.37/1.71/2.22; atomic-limit Fock trace bit-identical; the density–density path without `with_interaction` is bit-identical (eight `multiorbital_ed` tests). Limitation: only the occupancy-diagonal part of Kanamori is implemented — spin flip and pair hopping are refused (`InvalidParameter`, field `j_hund`) rather than dropped. |
| 2026-11-17 | F5-W4 series resummation | ✅ Padé / Borel–Padé / Shanks (`analysis/resummation.rs`, 1268 lines; 18 tests). Anchors: `1/(1−z)` at z=0.5 exact from four coefficients (0.0 error); `e^z` Taylor-6 [3/3] 2.80e-5 (the 1e-6 target needs order 8 [4/4]: 1.10e-7); factorial `Σ(−1)ⁿn!zⁿ` at z=0.1 Borel–Padé relative 4.4e-13 where the bare sum diverges; alternating `Σ(−1)ⁿzⁿ` at z=0.9 Shanks 2.1e-16. CDet M=4 (four coefficients, ED 0.708381491): bare 0.709097 (7.16e-4) → [2/2] Padé 6.61e-5 (10.8×), Borel [2/2] 2.11e-4 (3.4×), straddling ED. Limitation: the gain depends on `slices` (worse than bare at slices=4), `[2/2]` is the practical ceiling at four coefficients, same-sign factorial series are refused. |
## Production-scale anchors, wave 2 (2026-11-16)

Release-only files (`#![cfg(not(debug_assertions))]`, empty targets in debug so the
default count is unchanged). Command: `cargo test --release -p qmc-rs --test <file> -- --nocapture`.

| Work package | file | scale points and evidence | cost |
|---|---|---|---|
| F1-W1 Bose worm + winding | `scale_lattice_boson_prod.rs` | `4x2` torus vs ED at beta=1/2: density z=-0.02, E/site z=+1.32, `<W_x^2>` z=-1.30; production 4x4/6x6/8x8 beta=1/2 density 1.031-1.040, kinks 106-387 | 0.24-0.67 ms/sweep |
| F1-W8 TFIM bond worm | same | 4x4/6x6/8x8 beta=2 `G(0,0->0,1)` = 0.9451/0.9493/0.9460 vs same-host SSE 0.9361 (delta 0.007-0.013); 3x3 open SSE E/site z=+1.57, `<sigma_x>` z=-0.02 | worm 0.15-0.72 ms/sweep, SSE 1.6-7.8 ms/sweep |
| F1-W2 Heisenberg worm (loop flip) | `scale_lattice_prod.rs` | 4x4/6x6/8x8 torus E/site -0.64878/-0.61556/-0.60930 vs SSE z=0.22/0.07/0.16; loop-flip acceptance 0.9994-1.0000; open boundaries keep 0.0018-0.0079 agreement | 0.52-22.7 ms/sweep |
| F2-W5 fast rank-1 | `scale_impurity_p2.rs` | cached vs reference bitwise identical over 300-sweep trajectories (12 solver/point combos, worst abs(dG)=4.44e-16); half-filling 8/12/16 orbitals worst abs(z)=1.73, large-order family 1.34 | CT-INT 33-53 us/sweep (12-15x), CT-AUX 65-141 us/sweep (9-12x) |
| F2-W7 hybridization + general CT-INT | same | 6 parameter points x 3 bath representations (from_siam / hand-built `impl Hybridization` / `ClosureBath`) statistically identical, worst abs(z)=1.73; hand-built G0 bitwise equal to the model | 1.8-51.5 us/sweep |
| F5-W3 Holstein CT-INT | `scale_mixed_p2.rs` | g=0 density/energy exact to <1e-10 at 6s2f-beta4 and 12s(1f,2f)-beta2/beta4; atomic limit four points abs(z)<=1.94; interacting 6s2f beta=4 g=0.3 density 1.224482+-0.001455, energy -1.599054, sign 1.0000 | 5.6-2.3 ms/sweep (order-dependent) |
| F6-W5 rotated measurement | same | 4x4 singlet bond `<Sz0 Sz1>` = -0.250000000 +- 0 exactly at beta=1/2; identity-kernel NNN vs SSE z=+0.11 | 1.1-1.8 s/sweep (trace resampling enumerates 2^sites) |
| F4-W4 GFMC | same | lattice 4/6/8 sites vs ED: gap +0.0109/+0.0189/+0.0071 (z 2.94/2.50/1.11 over 6 seeds); continuum kernel exact on an eigenstate at 32 and 512 walkers (<1e-9) | 0.067-0.131 ms/step |

Documented limits that the tests assert instead of hiding:

- F1-W1: `<W^2>` is nonzero only on the length-4 axis; length-2 axes are degenerate and length>=5 axes stay in the zero-winding sector. Pinned as a characterisation test.
- F5-W3: cost grows quadratically with the expansion order (233 ms/sweep at beta=4, 12 sites, g=0.6); `phonon_number` sits 1-2% low, so it is only bounded, not z-scored.
- F6-W5: 6x6 would need about 1.4e6 s per sweep (extrapolated and asserted), so 4x4 is the largest runnable size.
- F4-W4: the lattice projector carries a 0.3-1.5% short-time plateau that does not vanish with longer projection (6/8 sites reach z 3.4/13.0), so its anchors assert `E >= E0 - 3 sigma`, `E < E_trial` and `|dE| < 2%`.

## Production-scale anchors, wave D1 (2026-11-18)

Release-only files (`#![cfg(not(debug_assertions))]`, empty targets in debug so the
default count is unchanged). Fifteen more packages reach the production bar; the
two that could not are pinned with the reason instead of a weaker assertion.

| Work package | file | scale points and evidence | cost |
|---|---|---|---|
| F1-W4 compact operator storage | `scale_lattice_w4.rs` | 4x4/8x8/16x16 torus, `beta=2`: E/site -0.64828 +/- 0.00580 / -0.60838 +/- 0.00279 / -0.59435 +/- 0.00174; compact and wide sessions bit-identical (`energy().to_bits()`, order, every spin, every counter); 6144 B -> 1536 B and 24576 B -> 6144 B (4.00x) | 0.035 / 0.339 / 4.981 us/sweep |
| F1-W5 Binder on real QMC | `scale_lattice_w4.rs` | 4x4/6x6/8x8 over `beta=0.5..3`: U4 falls 0.35 -> 0.09; the crossing series does **not** converge (Tc 0.455 -> 0.850) and the collapse through that anchor gives chi2/point 11.26 — the 2D Heisenberg model has no finite-T U4 fixed point, so this is physics, asserted as such | sweep cost from the SSE sampler |
| F1-W6 power-law bond tables | `scale_lattice_w4.rs` | `K_{3,3}` `beta=2`: alpha=1 E = -5.25362 +/- 0.01135 vs ED -5.24707 (z -0.42), alpha=2 E = -10.18703 +/- 0.00814 vs -10.17865 (z -0.52), sign exactly 1, 7.73x cost for 4x the bonds | near-linear in bonds |
| F1-W7 parallel loop builder | `scale_lattice_w4.rs` | labels bit-identical to serial for 1/2/4/8 threads at 8x8 and 16x16; speedup 8x8 1.00/1.03/0.89/0.73x, 16x16 1.41/1.28/1.17/1.38x — the model builder is a linear scan, so rayon fork-join plus the serial cross-chunk reduction cost more than the unions it saves. Asserted as characterisation, no speed claim | — |
| F2-W3 Kanamori at scale | `scale_impurity_w6.rs` | three orbitals, `beta=2/4`: U=0 reproduces finite-bath ED at abs(z)<=1.76 per orbital; U=2 keeps sign exactly +1 and stays physical | 0.009-0.019 ms/sweep |
| F2-W4 three/four orbitals | `scale_impurity_w6.rs` | four orbitals `beta=2`: total density 4.068 +/- 0.018 vs ED 4.017 (z +2.93), sign +1 | 0.012 ms/sweep |
| F3-W4 projector at scale | `scale_impurity_w6.rs` | 6x6 is refused by the stack cap (<=8 sites) and the test asserts the refusal; 6-site ring ED E/site -0.90157614, double occupancy 0.180816, residual 2.29e-14; four-site ring anchor keeps abs(E-E0)<2e-2 and E >= E0-3 sigma | — |
| F4-W1 RVB covering counts | `scale_variational_w5.rs` | counts follow `(N-1)!!` exactly (3/15/105/945/10395 for N=4..12); N=16 refused with field `coverings` (over 200000 matchings); SR lowers the N=8 ring monotonically, always above ED | enumeration-limited |
| F4-W2 MPS bond dimension | `scale_variational_w5.rs` | N=8 needs D=16 (1.332e-15), N=10 needs D=32 (4.441e-15), N=12 centre-cut rank 64 (D=8 leaves +4.635e-5, D=64 reaches -9.770e-15); amplitude cost ~O(N D^2) | 24.5x at N=16 D=64 vs D=2 |
| F4-W3 power-method projection | `scale_variational_w5.rs` | N=4 and N=8 rings reach the dense ED ground state; per-row matvec 37-41 ns | Gram-Schmidt dominated when retaining levels |
| F5-W4 resummation at length | `scale_resummation_d1.rs` | diagonal Pade exact to 1e-8 through 20 terms (e^z at [9/9]: error 0.0e0) then a loud `SingularSystem` at [11/11] (pivot 7.9e-13) and [14/14]; a degree-one Borel transform must be fitted at [0/1] (over-fitting [9/9] is rank deficient); Wynn epsilon reaches ln 2 to 3.3e-15 at order 9 and reports its own degeneracy at 13/19 | build 0.47-1.15 us, evaluate 35-59 ns |
| F6-W2 Keldysh contour scaling | `scale_steady_w7.rs` | U=0 density is the closed form exactly on every grid; U=0.2 holds the strict windows only where spacing >= 0.09 and T_max <= 4 (density -3.3e-3..-7.5e-3, `G^<` 7.6e-3..1.2e-2, CT-INT z 2.30/2.90); dt=0.05 (10.2 s/solve) and T_max=6 are characterisation rows because the segment bookkeeping bias grows like 1/dt (the same 1.70% measured between dt 0.2667 and 0.1333 -- that drift was the Dyson-weighting defect fixed in Phase H; the post-fix rows hold dn at +8.91e-4/+8.34e-4/+8.22e-4 for dt 0.2000/0.1026/0.0506 (spread 0.07%) with max|dG^<| 3.92e-3 -> 2.72e-3 -> 2.85e-3) | 10.2 s/solve at dt=0.05 |
| F6-W3 weak-measurement scan | `scale_steady_w7.rs` | energy moves monotonically from -1.54425 +/- 0.00360 (mu=0) to -1.26610 +/- 0.01424 (mu=40), sign exactly +1 at every mu, loop acceptance >0.99 | — |
| F6-W4 NNN triplet at scale | `scale_steady_w7.rs` | beta=2: `<H>` -1.62092 +/- 0.00160 vs ED -1.624609 (z 2.31), `<Sz0 Sz2>` 0.07071 vs 0.070902 (z 0.39), sign 1; beta=4: `<H>` -1.93886 +/- 0.00774 vs -1.945973 (z 0.92) | — |
| F6-W7 trace-state energy estimator | `scale_steady_w7.rs` | at mu=0 the estimator and `-d ln Z/d beta` agree to 4.4e-16; the finite-beta gap is printed (`gap*beta`, `gap*beta^2`) rather than assumed to scale, because the two quantities differ at finite beta | — |

Documented limits that the tests assert instead of hiding:

- F1-W4: 16x16 at `M=512` sits at 98% of the string ceiling (mean order 503.4), so E/site reads -0.483 against -0.606 untruncated; the scale test asserts the truncation, not convergence.
- F1-W5: a non-convergent crossing is the BKT physics of the 2D Heisenberg model; the test asserts non-convergence and the collapse residual.
- F1-W7: no speed-up at 8x8 (0.73-1.03x); the switch stays off by default and the numbers are characterisation.
- F2-W4: four orbitals put the total density at z=+2.93, i.e. the edge of the |z|<3 window; eight spin orbitals is where estimator variance starts to matter.
- F4-W1: `(N-1)!!` growth with `MAX_COVERINGS=200000` is the hard edge; N=16 is refused, not extrapolated.
- F6-W2: only the validated operating point (T_max=4, dt~0.13) is asserted; finer grids and longer contours are recorded as the cost/bias trade.

## Carlo adapters (2026-11-15)

Each row is the `Scheduler::run_one` path over the adapter, not a direct call
into the solver. `tests/adapters_<family>.rs` are standalone test targets.

| Adapter | Evidence | Result |
|---------|----------|--------|
| `WormHeisenberg` | `tests/adapters_lattice.rs::{worm_heisenberg_params_round_trip,worm_heisenberg_defaults_correlation_to_first_bond,scheduler_runs_every_new_adapter,worm_heisenberg_rejects_missing_beta}` | passed: a 4-site chain (`beta = 1`, 20 + 50 sweeps) publishes `HeisenbergWormEnergy`, `...Correlation`, `...InsertionAcceptance` and `...MeanOrder`; parameter round-trip; the correlation defaults to the first bond; a missing `beta` is rejected with `field = "beta"` |
| `SuNLoop` | `tests/adapters_lattice.rs::{su_n_loop_params_round_trip,su_n_loop_defaults_to_two_colors,scheduler_runs_every_new_adapter,su_n_loop_rejects_one_color}` | passed: the scheduler publishes `SuNLoopAverageSign`, `...MeanOrder`, `...Energy` and `...EnergyFromPairs`; `colors` defaults to two and one colour is rejected with `field = "colors"` |
| `RotatedMeasurement` | `tests/adapters_lattice.rs::{rotated_measurement_params_round_trip,rotated_measurement_accepts_explicit_diagonal_operator,scheduler_runs_every_new_adapter,rotated_measurement_rejects_overlapping_measured,rotated_measurement_rejects_malformed_measured,rotated_measurement_rejects_unknown_bond_operator,rotated_measurement_rejects_singlet_on_non_bipartite_graph}` | passed: triplet kernel on bond `0-1`, `beta = 0.5`, 32 slices, publishes `RotatedMeasurementEnergy`, `...Sign`, `...Weight` and `...SliceCorrelation`; an explicit `diag:` operator is accepted; overlapping or malformed `measured` strings, unknown operators and a singlet on a non-bipartite graph are rejected |
| `InchwormSiam` | `tests/adapters_impurity.rs::inchworm_zero_interaction_is_half_filled_through_the_scheduler` | passed: `U = 0`, `beta = 2`, 256 slices — `n = 0.500000039443` (analytic discretization prediction `3.944e-8`), `D = n^2`, `Hartree = 0`, `determined = 1`, solve-once stderr exactly zero |
| `DmftBethe` | `tests/adapters_impurity.rs::dmft_zero_interaction_bethe_fixed_point_is_exact` | passed: `U = 0`, `beta = 8`, `n = 0.500000000000`, residual `1.110e-16`, 2 outer iterations, `Re Sigma(i omega_0) = 0`, solve-once stderr zero |
| `CdetPolaron` | `tests/adapters_diagrammatic.rs::{cdet_m4_partition_ratio_matches_exact_diagonalization,cdet_params_round_trip,cdet_rejects_zero_max_order,cdet_rejects_window_beyond_beta,cdet_rejects_unknown_channel}` | passed: `M = 4`, `U = 0.4`, `beta = 2` through the scheduler — `Z/Z_c = 0.704820(6198)` vs ED `0.708381491` (within the `0.02` tolerance), mean sign `0.4461`; chunk defaults 200/400 chosen because 20/200 sat 1.8 % low |
| `EpCtintHolstein` | `tests/adapters_diagrammatic.rs::{ep_ctint_free_fermion_density_matches_closed_form,ep_ctint_params_round_trip,ep_ctint_rejects_negative_coupling}` | passed: `g = 0`, 6 sites, 2 flavours, `beta = 4` — density `1.131404256` (closed form), energy `-1.462031`, average sign `1.0` |
| `KeldyshRealTime` | `tests/adapters_steady.rs::{keldysh_u0_density_matches_exact_reference,keldysh_adapter_solves_once,keldysh_params_build_from_flat_keys,keldysh_rejects_negative_interaction}` | passed: `U = 0` — `n = 0.631519555` (exact), phase `1.000000000`, order `0`, and the five-point `G^<` grid matches ED in both real and imaginary parts; solve-once density is bit-identical across repeated sweeps |
| `LindbladTrajectory` | `tests/adapters_steady.rs::{trajectory_ensemble_entropy_reaches_ln2,trajectory_single_state_stays_normalized,lindblad_trajectory_builds_the_three_builtin_models,lindblad_typed_constructor_accepts_models_outside_the_builtins,trajectory_rejects_oversized_step,trajectory_rejects_unknown_model}` | passed: `omega = gamma = 0`, `trajectories = 2` — entropy `0.693147180560` (`ln 2`), norm `1`, populations `0.5`, jump rate `0`; invalid `dt`/`model`/`U` rejected |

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

## Phase E anchors (2026-11-18)

Closes the ten `validated=partial` packages: eight now carry independent anchors; two
(F3-W1, F3-W3) stay partial with a *quantified* boundary instead of a relaxed tolerance.

| Package | Status | Anchor (measured) |
|---|---|---|
| F2-W6 sign/determinant | validated | Shared `sign_stabilization` for CT-INT/CT-AUX/CT-HYB/multiorbital; schedule on/off bit-identical trajectories; atomic limit `⟨sgn⟩(βU=8)=1.2513e-5`, amplification `7.9917e4`, 1% cost `6.3867e13` samples, growth `e^{3βU}` (×1.5→`1.6792e5`, ×2→`2.7444e10`, 5%); finite-bath ED sign; 6 replicas scatter 0.4-2.0× the reported error |
| F3-W1 coupled FFT | partial (bounded) | `amplification ≥ 60√β·U²` over sites∈{4,6}, β∈{0.25,0.5}, U∈{0.5,1,2}; `N_3σ = 9·amplification`. Outside the window the sign still dominates — the bound, not a tolerance, is the deliverable ; Phase G production reach: `|<s>|` `3.92e-2` (6 sites, `beta=0.5`, `U=1`) to `3.23e-3` (8 sites, `beta=1`, `U=2`) → amplification `6.5e2..9.6e4`, `N_3sigma` `5.9e3..8.6e5`; at `0.06-0.09 ms/sweep` a three-sigma answer costs `0.3..52.3 s` (`tests/scale_fermion_fft.rs`, release-only), so the limit is precision at a fixed budget rather than wall-clock |
| F3-W3 constrained-phase AFQMC | partial (diagnosed) | 4-ring U=2 bias `+0.01478±0.00162` (z=9.1, 16 seeds; the earlier `+0.020042`/z=41.26 had an error bar ~4.5× too small) is bit-identical with the constraint switched off ⇒ not constraint-induced; ring6 U=1 unbiased (z=−0.76); Phase variant `+0.115344` (z=+200) |
| F3-W5 many-electron propagator | validated | Dense-inverse agreement, free partition function, long-projection survival (3 anchors) |
| F3-W6 extended Hubbard | validated | 4-ring ED and two-site analytic (V terms) |
| F4-W5 excited states | validated | Block power on n=4/6/8 rings: lowest three states, orthogonality `2.7e-17/1.4e-16/1.1e-16`, energies to ED |
| F4-W6 Newton / variance | validated | Newton 9 steps vs natural gradient 69, same `E=−2.771534223765`, `dE=0` |
| F4-W7 reptation | validated | Histograms vs exact `|ψ|²`: RVB4 `χ²=12.78/df5` (z=2.46), MPS6 `χ²=22.02/df19` (z=0.49); local-move negative control `χ²=4.4e5/1.65e5` |
| F4-W8 NQS gradients | validated | Analytic vs finite difference `rel=1.607e-8`; n=8/10/12 chains `−3.651078/−4.515175/−5.364192` (n=8 ED `−3.651093`) |
| F5-W1 DiagMC topology | validated | `zero_returns` separates nested/crossed/sequential; `exact_irreducible_split`; tadpole chain reproduces the exact g⁴ imaginary part |

## Phase F anchors (2026-11-18)

Pushes the eight packages closed in Phase E to `production`: each gets a release-only
scale anchor, a physical check against the validated reference, and a cost curve.

| Package | Anchor (measured) |
|---|---|
| F2-W6 sign boundary | Amplification `1/⟨sgn⟩` over βU=2..10 against an independent Fock trace (<1e-12); `ln(amp)/βU → 1.5`; 1% cost `6.3864e13` at βU=8 and `2.6360e16` at βU=10; the three stabilization schedules give bit-identical trajectories (`0x4eb25b1d6d0ede3a`); replica scatter `2.8194e-3` vs reported `2.8365e-3`; 1/√N ratio `0.4906` |
| F3-W5 propagator | N=4..64: max element difference to a dense LU inverse ≤`1.7e-15`; stabilized inverse 19.3× faster (N=64 `156.57` vs `3018.92 µs`); free `ln Z` rel ≤`1.008e-13`; sign stays +1 to β=16, relative error <1e-9 to β=4, and the `Singular` wall at β≳18 is printed rather than hidden |
| F3-W6 extended Hubbard | ED for L=4/6, V=0..2 (E/site `−1.2071→−1.9327` and `−1.4016→−2.0061`); density and `<n0n0>=1+2<n0n1>` to `1e-10`; free limits exact; the Slater-determinant Wick bond energy matches ED to `3.2e-15` (bond correlation `7/9`); V-term measurement overhead `0.047/0.071 µs` |
| F4-W5 block power | n=6/8/10 rings, three lowest states, `|dE|≤1.7e-14`, orthogonality ≤`3.4e-16`; 1024-step cost `2.510/10.215/74.675 ms` (`2.451/9.976/72.925 µs/step`), strictly increasing |
| F4-W6 Newton | 9/4/6 steps vs natural gradient 69/71/75 (ratios `0.090/0.056/0.080`), final energies equal to ≤`1.6e-14`; per-step `2.97/15.56/536.11 ms` vs `12.12/131.95/4269.70 ms`; both solvers fail on the ill-conditioned start (κ=`2.303e2`) and the test asserts the error instead of a silent wrong value |
| F4-W7 reptation | 1e5 decorrelated samples (stride 32, 3.2e6 proposals) against exact `|ψ|²`: six rows, χ² z∈[−0.95,1.09], max|p̂−p| ≤6σ; the local-move control is `9167.7×/94.8×/52.7×` worse; `94.8/209.8/935.1 ns` per proposal |
| F4-W8 NQS gradients | Analytic vs central differences: rel `1.69e-8/3.62e-8/6.87e-8/1.44e-7` for n=8/10/12/14; autodiff speedup 192× (`5.21e-3` vs `1/(2p)=5.10e-3`); SR 300 steps gives gap `2.1e-5` at n=8 (asserted), `3.2e-4`/`2.3e-2` at n=10/12 printed |
| F5-W1 DiagMC | Order distribution cold/hot `1.576` vs `0.91285` (cold overshoot, direction and magnitude asserted); exact configuration-space comparison `|Δ|<1.01e-3`; tadpole residual grows monotonically with g while `residual/g²` falls `0.50→0.40`; `0.5/0.8/1.3/1.8 ms` per sweep for max_order 2/4/6/8 |

## Phase G anchors (2026-11-18)

F3-W3 was attacked as a mixed-estimator/back-propagation work package. The propagator,
the discrete-Hirsch coupling and the local energy are exonerated; the two-body
measurement is fixed; the energy offset is bounded and attributed. The package stays
`partial` because the energy does not reach `|z| < 3`.

| Claim | Evidence (measured) |
|---|---|
| The estimator is exact at zero projection | Fresh population, `tau = 0`: `E/site = -1.0` (trial kinetic `2(-2) + 2(0)` per four sites) and double occupancy `0.25/site` (`G_ii = 1/2` per spin), both matching hand computation; the same per-walker formula then reproduces ED double occupancy through back propagation |
| The propagator is not the source | `slice_matrix = H D H` with `cosh(lambda) = exp(dt U / 2)` (`hubbard.rs:67-69`), i.e. the exact discrete Hirsch transform; fixed-window `dt` scan `0.05/0.025/0.0125/0.00625` → `+0.0077/+0.0111/+0.0103/+0.0138` above the exact ED mixed value `-1.204372751`, no trend |
| The constraint is not the source | Constrained and free-projection trajectories are bit-identical to `tau = 10`; they differ only once free-projection sign noise appears (`sign -0.15` at `tau = 20`) |
| The estimator window is not the source | Mixed estimator tracks the exact ED mixed curve (`-1.0228/-1.0835/-1.1148/-1.1469/-1.1759/-1.1943/-1.1951/-1.1961` at `tau = 0.05..12.5`) to `tau ~ 2`, then plateaus `+0.011` above it |
| Population collapse is not the source | `N_eff = 186.31/744.45/2975.23` for 200/800/3200 walkers, i.e. equal to the nominal population; bias `+0.01605±0.00257/+0.01403±0.00120/+0.01150±0.00153` |
| The exact mixed reference is now pinned | `exact_mixed_observables` diagonalises the fixed-filling sector with the sampler's own trial determinant; self-checked at `beta = 0` (`E/site = -1.0`, `D = 0.25`) and at large `beta` (`E/site = -1.207106781 = E0`). Double occupancy: `0.146446609 = (2-sqrt2)/4` (`U = 2`) and `0.118578220` (`U = 4`) against the ground-state `0.113270460`/`0.071831343`. **This corrects Phase G**, which used `0.5` as the mixed reference (a bug in the throwaway script) and therefore over-read the mixed-vs-reference gap |
| Population control does not explain the offset | Fixed-`N` systematic resampling (default): `E/site = -1.187065±0.000486`, `D = 0.156463±0.000243`; Kim 2018 integer comb (same seed): `-1.194687±0.000584`, `0.152656±0.000292`, population `186..220`. The comb is closer but still `z = +21` above ED, and the resampler is itself a comb in expectation (`E[m_i] = N p_i`), so the scheme is not the whole story. Adaptive (`N_eff < N/2`) reaches `+0.0053±0.0018` but is **not** enabled: it changes the frozen `Path` bit fingerprints and drops the phase-branch effective sample count below its asserted threshold |
| Back propagation fixes the two-body estimator | `AfqmcBackPropagated`/`sample_back_propagated`/`back_propagated_observables`; bra `T_bp = B_1^T...B_n^T T` replayed in reverse onto the ancestor. Four-site ring, `dt = 0.025`, 200 walkers, seed 13, 100 equilibration, 20 blocks of depth 20: mixed `D = 0.157427±0.001105` (`U=2`, `z = +9.9` vs mixed reference, `+45` vs ED) → pure `0.122792±0.001406` (`z = +6.8` vs ED `0.113270460`); `U=4` mixed `0.126174±0.001347` → pure `0.073469±0.002114` vs ED `0.071831343` (`z = +0.8`). Gated by `back_propagation_reduces_the_two_body_trial_bias` (fixed `0.02`, threefold reduction) and `back_propagation_purifies_the_double_occupancy` (against the exact mixed reference) |
| The energy offset is unresolved, not fixed, by back propagation | Back-propagated `E/site = -1.195451±0.005895` (`U=2`, `z = +2.0`) and `-1.489854±0.017852` (`U=4`, `z = +2.0`): the central values still sit above ED by `+0.012`, but with a fivefold larger error bar than the mixed estimator, so the boundary is a statistical statement at this budget. `F3-W3` therefore stays `partial` |

### F3-W1 production reach (2026-11-18)

The debug anchor stops at six sites and `beta = 0.5`; `tests/scale_fermion_fft.rs`
(release-only, `#![cfg(not(debug_assertions))]`) measures the same phase average at
production parameters with 500 thermalisation sweeps plus 20 000 measurement sweeps per
point, four worldline slices, two particles, seed `0x9A17`.

| sites | beta | U | average phase | amplification | `N_3sigma` | ms/sweep | 3-sigma cost |
|---|---|---|---|---|---|---|---|
| 6 | 0.5 | 1 | `3.9164e-2 +- 9.4e-3` | `6.52e2` | `5.87e3` | 0.082 | 0.5 s |
| 6 | 0.5 | 2 | `1.4196e-2 +- 9.1e-3` | `4.96e3` | `4.47e4` | 0.085 | 3.8 s |
| 6 | 1.0 | 1 | `1.3076e-2 +- 1.0e-2` | `5.85e3` | `5.26e4` | 0.083 | 4.4 s |
| 6 | 1.0 | 2 | `7.5024e-3 +- 9.6e-3` | `1.78e4` | `1.60e5` | 0.087 | 13.9 s |
| 8 | 0.5 | 1 | `4.6012e-2 +- 1.0e-2` | `4.72e2` | `4.25e3` | 0.060 | 0.3 s |
| 8 | 0.5 | 2 | `1.3220e-2 +- 1.1e-2` | `5.72e3` | `5.15e4` | 0.061 | 3.1 s |
| 8 | 1.0 | 1 | `1.7801e-2 +- 1.1e-2` | `3.16e3` | `2.84e4` | 0.060 | 1.7 s |
| 8 | 1.0 | 2 | `3.2340e-3 +- 8.6e-3` | `9.56e4` | `8.61e5` | 0.061 | 52.3 s |

The test asserts only what the measurement establishes: the phase modulus is at most one,
the internal identities `amplification = |<s>|^-2` and `N_3sigma = 9*amplification` hold
to `1e-9`, the amplification grows strictly with `U` at fixed size and temperature, a
sweep stays sub-millisecond, and the worst-case three-sigma cost stays under ten minutes.
Two conclusions follow. The sign problem grows with `U`, `beta` and the number of sites
as expected, but even the worst point (`8` sites, `beta = 1`, `U = 2`,
`N_3sigma = 8.61e5`) is reachable in under a minute, so the boundary is a **budget**:
precision at fixed wall-clock rather than an unreachable wall. That is also why `F3-W1`
keeps `validated = partial` — the limiting error at `beta >= 1` is the estimator
systematic, which more statistics does not remove.

### F3-W1 Kong et al. (2025) conformance (2026-11-18)

These tests cover the transfer kernel, local moves, binary-field conditionals,
and phase reweighting. The matched-geometry section below records which
conditionals differ from the paper and the current limits of the comparison.

| Kong clause | check | measured agreement |
|---|---|---|
| Eq. 12 transfer kernel | `FourierKernel::element` vs `HubbardModel::slice_matrix`, whole matrix | `2.84e-14` |
| Eq. 13 joint measure | `configuration_weight`/`parity()` vs `canonical_sector_weight` | exact |
| Eq. 14 local-link Metropolis | `local_link_ratio` vs the printed ratio, 512 random link pairs | `1e-12` |
| Eq. 14 detailed balance | `sample_local_link` stationary histogram vs `exact(k)` | TV `0.05` over 1200 x 24 steps |
| Eq. 15/16 messages and backward conditional | `forward_messages` and `sample_segment` | Free propagator errors `8.9e-16`/`1.2e-15`. The interacting modulus recurrence has a separate joint-law test below. |
| Eq. 18 field Gibbs | `field_gibbs_probability` vs enumeration conditional on 625 momentum paths x 10 field sites | `1e-10` |
| Eq. 18 sampler | two-slice marginal vs exact | TV `0.0039` (Metropolis) / `0.0049` (Gibbs) |
| Eq. 19/20 attractive branch | printed prefactor at `n_up = n_down = 0` | printed `e^{+u/8}` gives `e^{u/4}`; `e^{-u/8}` is exact to `1e-10` -- a paper typo |
| Eq. 21 sign reweighting | `CoupledWeight` reweighting + jackknife | `|<s>| = 8.7e-3` at the boundary |

Exact Gibbs is measured against Metropolis on the same target distribution and does
**not** win on cost per sweep in the reachable window: integrated autocorrelation time
`0.92-1.40` (Gibbs) versus `0.70-0.94` (Metropolis) at `U = 4..12`, `beta = 4..12`,
`L_tau = 16..32`, because the exact conditional keeps the old value about `75%` of the
time and touches `16-29` sites per pass while Metropolis touches `25-44` at roughly `40%`
acceptance. It does win on rejection (zero), on tuning (none), and it reproduces the
distribution to `TV = 0.0049`. The negative result is recorded rather than smoothed over.

The release checks in [fermion_fft_literature.rs](tests/fermion_fft_literature.rs)
use free propagation and four-site strong-coupling ED as controls. The free
occupation has a Fermi step at `eps(k) = 0`. The strong-coupling ED approaches
the Heisenberg energy `E/N + U/4 -> -2t^2/U`, with double occupancy `0.0049`
and local moment `0.743` at `U = 20`. Kong's interacting figures use larger
squares. `FourierKernel::new` rejects attractive coupling, so the Gaussian
conditional in Eq. 20 has no sampler entry point.

### F2-W6 CT-HYB Gull et al. (2011) conformance (2026-11-18)

The review's clauses are checked one by one, and the four validation gaps it exposes are
now covered by tests. No production code changed: the deliverable is `+334/-0` in
`tests/impurity/cthyb.rs`.

| Gull clause | check | result |
|---|---|---|
| Eq. (91) antiperiodic kernel, both branches | `tests/impurity_delta_audit.rs` at `U = 0`, `U = 2` | the mirror branch would lower the density by `3.3%` |
| Eq. (95) local weight | segment / antisegment / full-line sectors | every sector sampled |
| Eqs. (97)-(100) insert, remove, shift | proposal and acceptance ratios | exact inverses |
| Eq. (104) connected Green's function | `green_estimator_converges_with_the_measurement_grid` | grid independent |
| Eq. (105) `delta-tilde` sign | `reduce_time` | `(-1)^wraps` |
| Eq. (108) `E_kin = <k>/beta` | `average_order_estimates_the_hybridization_energy` | `0.5%` at `V = 0.2`, `-4.58%` at `V = 0.5` |

Thermal observables against exact diagonalisation of the same finite bath (`U = 2`,
`epsilon_d = -1`, bath `(0, 0.5)`, 30 000 sweeps, tolerances `0.03`/`0.02` unchanged):

| `beta` | `<n>` MC | `<n>` ED | `<n_up n_down>` MC | `<n_up n_down>` ED | sign |
|---|---|---|---|---|---|
| 2 | `1.00013` | `1.00000` | `0.09604` | `0.09692` | `1.000000000000` |
| 4 | `1.00562` | `1.00000` | `0.09825` | `0.09752` | `1.000000000000` |
| 8 | `1.01548` | `1.00000` | `0.13175` | `0.12739` | `1.000000000000` |

The measurement grid is not a source of error: on the same chain with `beta/32` and
`beta/64` grids whose coarse nodes are a subset of the fine ones, `max |G - G_ED| =
0.016262` on both, so the residual is the known estimator tilt rather than a
discretisation -- the expected behaviour of an expansion without Trotter error.

The one real deviation is recorded, not absorbed: at `V = 0.5` the expansion-order
estimator is low by `4.58%` (`14 sigma`, three independent 100k-sweep chains, defect
scaling as `V^2`), while the particle-hole symmetric density drifts up by `+1.5%` at
`beta = 8` in the same direction, consistent with an under-weighted high-order sector.
`average_order_matches_ed_at_strong_coupling` keeps the numbers behind `#[ignore]`
instead of widening a tolerance.

Structural gaps, unchanged: general interactions of Sec. V.C, Krylov propagation,
incremental determinant ratios of Sec. X.A (they would change the RNG stream), worm
sampling, Wang-Landau, and vertex functions.

### F1-W1 Alet, Wessel & Troyer (2005) conformance (2026-11-18)

The directed-loop paper is mapped onto the deterministic-loop update that the sampler
already uses. The new `lattice::sse_heisenberg::directed_loop` module exposes the
quantities the paper defines so they can be tested.

| AWT clause | item | result |
|---|---|---|
| Eq. (8)-(9) | four-leg vertex weight | `directed_loop_vertex_weight_matches_equation_8` |
| Eq. (12) | local detailed balance | residual exactly `0` wherever `W != 0` |
| Eq. (22) | `P_insert = 1` for `S = 1/2` | exact |
| Eq. (24) | ladder matrix element | `{1, 0}` to `1e-15` |
| Eqs. (26)-(29) | probability bounds, column sums, equiprobable legs, minimal bounce trace | residuals `< 1e-15` over all 16 vertices |
| Fig. 15 | bounce / straight / jump / turn | `LoopPath::classify` |
| Sec. V.A | bounce-free boundary at `Delta = +-J`, `eps = 0` | the sampler sits exactly there |

An early version that spread the outgoing probability equally over all non-bounce legs
violated Eq. (12) by `0.5`; the deterministic turn solution AWT identify at `Delta = +-J`
is reversible with zero bounce trace and matches the sampler leg for leg, so the
constraints now hold exactly.

| model | quantity | ED | sampler | deviation |
|---|---|---|---|---|
| 4-site ring, `M = 128` | `<H>` | `-1.840735` | `-1.815933` | `0.0248` (tolerance `0.06`) |
| 4-site ring | `<S^z_i S^z_j>` NN | `-0.153395` | `-0.152996` | `0.0004` |
| 4-site ring | `<S^z_0 S^z_2>` | `0.080502` | `0.079492` | `0.0010` |
| 2x2 torus, `M = 256` | `<H>` | `-3.985067` | `-3.976522` | `0.0085` (tolerance `0.08`) |
| 2x2 torus | `<S^z_i S^z_j>` NN | `-0.166044` | `-0.166850` | `0.0008` |
| 2x2 torus | `<S^z_0 S^z_3>` | `0.083325` | `0.082915` | `0.0004` |

Loop acceptance is `1.000000`, the flip rate `0.499204`, and `<S^z_i S^z_i> = 0.25`
exactly. AWT's TABLE I (an `S = 3/2` XY chain in a field) is out of reach for this model
(`S = 1/2`, `Delta = J`, `h = 0`, no XY anisotropy) and is recorded as such rather than
approximated; the six-leg `a/b` table is cited from Syljuasen-Sandvik (2002), which is
not in the corpus. Structural gaps: the worm sector of Secs. II.B/III.B (head and tail,
`A0 A0^dag` insertion, the Green's-function estimator) -- `loop_root_serial` is only its
closed-loop limit; the general XXZ parameterisation of Eq. (30); and the linear program
of Eq. (29) with the six strategies of Sec. VII.A.

### F4-W8 Carleo & Troyer (2017) conformance (2026-11-18)

`docs/ref/md/vmc/carleo-troyer-2017-nqs/carleo-troyer-2017-nqs.md`, checked clause by
clause in `tests/variational/nqs_lit.rs` (9 tests, 6.9 s):

| clause | implementation | check |
|---|---|---|
| RBM amplitude | `exp(Σ a_i s_i) Π_j 2 cosh θ_j` | explicit `2^M` hidden sum, exact |
| Eqs. (C3)–(C5) | `s_i`, `tanh θ_j`, `s_i tanh θ_j` | central finite differences |
| Eq. (C6) Metropolis | `A = min(1, \|ψ(s')/ψ(s)\|²)` | exact `\|ψ\|²` histogram, 1 spin/step |
| Eq. (C7) recurrence | `θ_j(s') = θ_j(s) − 2 W_{ji} s_i` | cached angles vs from-scratch recompute |
| Eq. (A3) SR update | `W(p+1) = W(p) − γ S^{-1} F` | independent dense solve of `(S+λ diag S)Δ = −γF` |
| Eqs. (A4)/(A5) | covariance / force | same dense solve |
| Appendix A schedule | `λ(p) = max(λ0 b^p, λ_min)`, `λ0=100`, `b=0.9`, `λ_min=1e-4` | `DecayingShift::literature()` step by step |
| singular metric | Moore–Penrose pseudo-inverse | analytic pseudo-inverse update |
| local energy | TFIM and Heisenberg ansätze | dense Hamiltonian / Marshall form |

The paper reports its benchmarks as figures only (accuracy scale: one part per million
near `h = 1`, `α ≈ 4`, `N = 80`), so the assertions rest on exact references computed in
the test itself: free-fermion TFIM closed form verified against dense Lanczos at `N = 8,
12`, and sparse Lanczos in the `S^z = 0` sector verified against dense diagonalisation at
`N = 8`. Honest budget statement, kept behind `#[ignore]`: at `M = 8` hidden units and
150 sweeps × 120 samples the optimiser gives `E = -15.9911111` (exact `-20.0000000`,
`eps_rel 2.0e-1`) at `h = 0` and `-18.9163962` (exact `-21.2708883`, `1.1e-1`) at `h = 0.5`
— two orders of magnitude above the paper's figure, which is a statement about `α` and
`N`, not about the update rules, all of which match.

### F1-W1 Evertz (2003) loop-algorithm conformance (2026-11-18)

`docs/ref/md/monte-carlo/Evertz - 2003 - The loop algorithm.md`, mapped onto the
existing sampler and its tests (no new assertions were needed; every clause was
already pinned by a named test):

| clause | implementation | pinned by |
|---|---|---|
| Eq. (3.18) fixed `L`, empty operators, `beta^n (L-n)!/L!` | `slices` slots of `Operator::{Null,Diagonal,OffDiagonal}`, `order()` = `n` | `four_site_chain_matches_ed` |
| Eq. (3.19) diagonal update, denominators `L-n` / `L-n+1` | `diagonal_update`, reported as `acceptance()` | `four_site_chain_matches_ed` |
| Eq. (3.22) `E = n/beta` | `energy()` = `-<n>/beta + J N_b/4` | `four_site_chain_matches_ed` |
| Eq. (3.22) `C_V = <n^2> - <n>^2 - <n>` | the same formula in the test | `specific_heat_and_susceptibility_match_ed` |
| Secs. 2.2/3.6 loop flipped with probability `1/2` | `loop_update`, `loop_flip_rate()` | `four_site_chain_matches_ed` (`0.3..0.7`) |
| Sec. 2.6 deterministic operator loops | `loop_root_serial` | `sampler_loops_realize_the_directed_loop_turn_pairs` |
| Sec. 2.9 ergodicity | ensemble averages | `two_by_two_heisenberg_torus_matches_ed`, `z_correlations_and_structure_factor_match_ed` |
| Sec. 5.3 directed loops | `directed_loop.rs` | the AWT block above |

Structural gaps: the single-cluster variant of Sec. 2.11 (start at a random leg,
stop when the loop closes); the continuous-time limit of Sec. 2.13 (separate
module, not a mode); the heat-bath breakup probabilities Eqs. (3.20)/(3.21),
which only differ from the deterministic turn solution away from `Delta = +-J`;
and Sec. 4.2 bond disorder, unreachable because the model takes a single coupling
-- the diagonal update draws the bond uniformly after `beta * sum_b w_b / (L-n)`,
which is detailed-balance-correct only while the `w_b` are equal.

### F2-W1 Chen, Cohen & Reichman (2017) conformance (2026-11-18)

Paper: `docs/ref/md/monte-carlo/Chen - 2017 - Inchworm Monte Carlo I Theory and algorithms.md`.
It numbers Eqs. (1)-(16) and (32)-(41) and prints **no numeric table**, so every
literature row below is qualitative and the quantitative anchors are analytic or
ED.

| paper clause | local object | status |
| --- | --- | --- |
| Eq. (1) `Tr e^{-beta H}` as a contour-ordered series | `InchwormSolver` expansion measure | conformant (the `U = 0` limit is exact to 1e-13) |
| Sec. II.3 restricted propagator, three branches | `extended_kernel` | conformant (`controlled_region_matches_brute_force` theory-side test) |
| Sec. III.C proper diagrams, `max(vertices) >= split` | `is_inchworm_proper` | conformant |
| Eq. (38) equal-time row `<n> - 1/2` | `dressed_kernel` row | **defect fixed**: bubbles used `G(0^+)^2`; now `Pi_ph(0) = n(n-1)` and `Pi_x(0)` cell average |
| Eqs. (40)/(41) Dyson with the restricted kernel | `restricted_dyson` | conformant |
| ladder / crossed self-energy | `ladder_self_energy`, `oca_self_energy` | conformant after the diagonal fix (OCA cancels 99.85% of the third-order ladder bubble, was 96.2%) |
| advance windows grow monotonically | `advance` | **defect fixed**: count capped at `slices / MINIMUM_SLICES`; 16 slices with `advance_segments = 8` now gives 4 growing windows instead of repeating an endpoint |
| Eqs. (2), (6)-(16) real-time/Keldysh | none | out of scope: this sampler is imaginary time only |
| Eq. (35) `i^m` weight, per-diagram `Q'_m` with kernel `K(s',s)`, error bars | none | not implemented (deterministic solver, no stochastic error bar) |

Anchors: free impurity `max |G - G0| < 1e-13`, `n = 0.247871040` vs `0.247870889`;
resonant two-level `V = 0.8`, `beta = 4` -> eigenvalues `+-V` with weight `1/2` to
`1e-13`, `n = 0.500000277`; `U = 1`, `beta = 2` symmetric SIAM -> relative
Green's-function error `3.764e-3` (default), `1.330e-2` (four-rung ladder),
`5.128e-3` (four-rung OCA) vs ED. The error does not fall with the rung count
because the truncated object is the ladder family, not the diagram order the paper
counts, so the default stays at one rung.

### F6-W1/F6-W2 Cohen, Gull, Reichman & Millis (2015) conformance (2026-11-18)

Paper: `docs/ref/md/monte-carlo/Cohen - 2015 - Taming the dynamical sign problem.md`
(only Eqs. 1-3 numbered, results are figures). Anchors live in
`QMC.rs/tests/steady/keldysh_literature.rs` (release-only, 6 tests, 2 ignored
reproducers).

| claim | local evidence | status |
| --- | --- | --- |
| Eq. (1) restricted propagator | `ContourPropagator` exact at `U = 0`, `max abs dG^< = 1.63e-15` | conformant |
| Sec. II.D inchworm advance with `t_upper` frontier | `layer_advance` | conformant |
| Sec. III truncation orders (NCA/OCA/2CA) | `n = 1` and the `oca` flag; 2CA absent | partial: 2CA and multi-crossing not implemented |
| truncation error is a plateau in `T_max` | `dn = +9.58e-4/+9.15e-4/+8.62e-4` at `T_max = 2/3/4`, `max abs dG^< = 2.87e-3` | conformant |
| the sign problem does not grow with time | inchworm phase `0.980 -> 0.966` vs bare CT-INT `0.294 -> 0.203` | conformant |
| `dt -> 0` controllable | `n = 0.583017/0.582940/0.582881` at `dt = 0.2/0.1/0.05`, Richardson `0.582821` vs exact `0.582026` | conformant |
| Dyson convolution measure | **defect fixed**: `G = G0 + G0 W Sigma G` -> `G = G0 + G0 W Sigma W G`; at `U = 0.2` `dn` `-4.9e-3 -> +8.8e-4`, `max abs dG^<` `9.16e-3 -> 2.86e-3`, `dt`-halving drift `1.70% -> 0.02%` | fixed |
| origin independence of the fixed point | density `0.4097/0.5829/0.3522` for origins `0.5/0.8/1.0` at `steps = 98` (`2e-4` on commensurate grids) | **not fixed**, `#[ignore]` reproducer |
| CT-INT `G^<` equal-time/parity estimator | norm deviation `4.8e-2/6.2e-2/7.7e-2` at `dt = 0/0.5/1.0`; density still right to `5.4e-3` | **not fixed**, `#[ignore]` reproducer |

Release-scale re-measurement after the Dyson fix (`cargo test --release -p qmc-rs
--test scale_steady_w7`, 6 passed, 15.76 s): the `U = 0.2, T_max = 4` rows give
`dn = +8.91e-4 / +8.34e-4 / +8.22e-4` and `max abs dG^< = 3.92e-3 / 2.72e-3 /
2.85e-3` at `dt = 0.2000 / 0.1026 / 0.0506`, i.e. the dt drift that the earlier
record attributed to "segment bookkeeping" was this weighting error.

### F4-W6 Sorella (1998) / Carleo & Troyer (2017) optimizer conformance (2026-11-18)

| Paper clause | Local implementation | Verdict and evidence |
| --- | --- | --- |
| Sorella Eq. (10): `S alpha = f`, `S_kl = <O^l O^k>_f - <O^l>_f <O^k>_f` | `variational/optimizer/mod.rs` `metric()` | covariance algebra matches (mean subtracted, weight-normalised); the `w^f` ensemble and the solve for `alpha` are absent |
| Sorella Eq. (9): reconfiguration probabilities `p_j` | -- | not implemented; `kernel/gfmc.rs` is a diffusion wrapper, not reconfiguring GFMC |
| Sorella `f_k = <O^k>_w - <O^k>_f` | `force()` computes Carleo-Troyer (A5) | definition differs; recorded rather than patched |
| Carleo & Troyer (A4), (A5) | `mod.rs` `metric()`, `force()` | consistent |
| Carleo & Troyer (A3) `W -= gamma S^-1 F`, regularisation, decay | `sr.rs` `propose`, `DecayingShift::literature()` | consistent; schedule covered by `nqs_lit.rs` |
| Newton `H delta = -2S` | `newton.rs` `propose` | **defect fixed**: `force()` is `S = 1/2 dE/dp`, the right-hand side is now `2S`, so the Fisher step equals `-G^-1 S` (was `-0.5 G^-1 S`) |
| Variance objective `Var = sum w (E_L - E)^2 / sum w` | `variance.rs` | correct Umrigar form; derivative-free, `Config = Positions` only |

Lattice anchor (`tests/variational/optimizer_lattice.rs`): eight-site J1-J2 ring at `J2 = J1/2`, exact enumeration of the `S^z = 0` sector. Dense ED `E0 = -3.000000000000` (`< 1e-10` off the Majumdar-Ghosh value `-3N/8`); independent variational reference `-2.956483676111` at `(alpha, beta) = (-0.973699, -0.411579)`; SR final `-2.956483676113` (`2e-12` agreement) with `Var = 9.381e-2`, `cond(G) = 8.76e2`; best measured learning rate `0.40` (37 accepted steps) against `0.8/1.2` stalling; variance minimum `6.99e-2` at step 3 is above the optimum's `9.38e-2`, so the two objectives are genuinely different. Newton Fisher step `(-0.499999999999, ~0)` equals `-G^-1 S`; energy-weighted step is a descent direction with `dE = -6.936e-1`. Literature numbers: Sorella's SR data exist only as figures, so this row is anchored on ED, not on a tabulated value.

### F6-W3 Baweja, Luitz & Garratt (2025) weak-measurement conformance (2026-11-18)

Clause-by-clause re-check of the weak-measurement sampler against the source text: no physics deviation was found, so `src/` is unchanged and the evidence is test-side.

| Paper clause | Implementation | Verdict |
| --- | --- | --- |
| Eq. (27) Kraus form `W^s = w_s exp[(s-1/2) mu S_j.S_k]` | `weak_measurement.rs` closed form `W^0 = N(P^0 + y P^1)`, `y = e^{-mu/2}` | consistent: `mu` sits in the matrix element, not in a Born prefactor |
| Eq. (28)-(29) `rho^s ∝ W^s e^{-beta H} W^s`, `Z^s = Tr[W^2 e^{-beta H}]` | sampling path | `sum_s Z^s_mu = Z_thermal` to `1e-12` (ring and torus) |
| Eq. (30)-(32) three-term coefficients, ratios `2/(e^{mu/2}-1)` / `coth(mu/4)` | `measurement_diagonal_update`, `loop_update` | ED law `p^0 = (P_0 + y^2(1-P_0))/(1+y^2)` matched to `1e-12` |
| Eqs. (25)-(26) two-copy operator string | `energy`, `measurement_slice_correlation`, `conditioned_correlation` | consistent |
| Eq. (4) no-signalling | -- | trace level only |
| Sec. III A sequential Born sampling | -- | not implemented (outcomes are inputs) |
| Appendix B non-uniform time grid | deliberately absent | same ensemble, different cost |

Anchors: four-site ring at `beta = 2`, `J = 1` gives `<H> = -1.547652` (`mu = 0`), the intermediate minimum `-1.583800` at `mu = 0.5`, and `-1.266027` at `mu = 40` with `<S^z_0 S^z_1> = -0.250000`. The 2x2 torus (eight unit edges) gives `-3.887006` / `-2.928086` and the singlet factorisation `1.5 + 6*(-0.238014) = 0.071916` against `<S^2> = 0.071914`. `p^0` monotone up, `<S^2>` monotone down, energy non-monotone; the `Delta mu = 2` steps stay inside the `0.5 Delta mu` Lipschitz bound. QMC torus check (`mu = 1`, seed 181, 40 000 sweeps): `-0.21013 / -0.20339` vs ED `-0.21112 / -0.20443`, sign `+1`, acceptance `1.0000`. Test-side corrections: `weak_kraus` had `w_0`/`w_1` swapped (`w_0 = N e^{-3 mu/8}`, `w_1 = N e^{-mu/8}`).

### F1-W8 Blote & Deng (2002) / Koziol et al. (2021) conformance (2026-11-18)

| Paper clause | Implementation | Verdict |
| --- | --- | --- |
| Blote-Deng Eq. (2) self-dual line `sinh 2K_x sinh 2K_y = 1` at `h = J` | `pimc/model.rs` split `K_s = Delta tau J`, `K_t = -ln tanh(Delta tau h)/2` | `< 1e-12` on `slices = 2..64`; `h = 0.5` deviates `> 0.1` (non-vacuous) |
| Blote-Deng Eq. (3) `exp(-2K_y) = eps` | same lines | pinned to `1e-13` |
| Blote-Deng Eq. (6) transfer matrix | `TransferMatrix` in `tests/lattice/worm.rs` | `< 1e-9` vs `2^V` enumeration |
| Blote-Deng Eq. (12) `K^(n)`, `tanh K_z^(n)` | `Delta tau = beta/n` | consistent |
| Blote-Deng Sec. III FK bond probability | `WolffUpdater` (different updater from the worm) | consistent |
| Koziol Eq. (1) long-range couplings | nearest-neighbour single scalar `J`; `Edge::weight` ignored | **not implemented**, `#[ignore]` reproducer |
| Koziol Eq. (1) coupling sign | `J < 0` rejected | **deviation**, `#[ignore]` reproducer |
| Koziol Eq. (17) cluster update, (18)/(20) Ewald, (21) `S(q)`, (22) Binder, (4)/(5) exponents | -- | not implemented |
| De Oliveira & Chiappin Eqs. (2)-(17) | -- | algorithm family not implemented |

Measured: the split is the Blote-Deng Hamiltonian-limit form, not a symmetric Trotter one, and its `O(Delta tau^2)` bias is `8.383e-2 / 2.415e-2 / 6.283e-3 / 1.590e-3` at `Delta tau = 0.5 / 0.25 / 0.125 / 0.0625` (ratios `3.47/3.85/3.95`). Equal-time correlations `[1, 0.716513, 0.673542, 0.713380]` vs ED `[1, 0.713190, 0.677423, 0.713190]` (max `3.9e-3`, tolerance tightened from `0.06` to `0.015`). Ring energies match the Jordan-Wigner solution at nine `(N, h)` points to `< 1e-9`, with `E0(8, h=J)/N = -1.281457724` vs `-4/pi = -1.273239545`. Correlation length `389.5 / 28.73 / 2.716` at `h = 0.5 / 1 / 2`. Long-range reproducer: one edge of weight `0.0884` leaves `G(0,1) = 0.7001` bit-identical to the unit-weight graph against the weighted ED `0.5160`; antiferromagnetic reproducer: `J = -1` rejected with `invalid parameter J: must be finite and non-negative, got -1`.

### F2-W3 Kanamori Gull et al. (2011) conformance (2026-11-18)

| Paper clause | Status | Evidence |
| --- | --- | --- |
| Eq. (10)/(12) diagonal `U`, `U'` | implemented | `KanamoriInteraction`, atomic-limit Fock sum to `1e-10` |
| Eq. (13) exchange and pair hopping | **not implemented** | rejected, `dropped_terms` reported |
| Sec. V.C matrix-trace interaction | **not implemented** | -- |
| density-density truncation | measured, not hidden | `1.5-5 %` occupancy bias, `J = 0` control exactly `0` |
| Monte Carlo vs 256-dim ED | pass at `beta = 4` | worst `|z| = 3.25`; three orbitals all ten observables `|z| <= 2.22` |

One real defect fixed: a single-orbital `j_hund > 0` construction was refused
with a two-term `dropped_terms` claim although the `m != m'` sums are empty for
one orbital; the guard is now `orbitals > 1 && has_non_diagonal()`.

### F5-W3 electron-phonon CT-INT conformance (2026-11-18)

| Paper clause | Status | Evidence |
| --- | --- | --- |
| Gull Eq. (131)/(143) retarded kernel | implemented | `1e-7` against the analytic transform |
| `1/m!` symmetry factor | implemented | exact order distribution |
| sign reweighting | implemented | sign `1.00000` at all measured points |
| Hubbard `U` | absent | `U = 0` only |
| second mode, `flavors > 2`, rank-one updates | absent | documented |
| equal-time tadpole (Holstein module) | **kept temperature independent** | the polaron shift `-g^2/Omega` is exact for every `beta` (completing the square moves the `n = 1` sector by `g^2/Omega`); the free contraction `-g^2 coth(beta Omega/2)` belongs to the free-phonon expansion in `ep_ctint` and breaks the `g^4` anchor here (`-0.15375` -> `-0.25021` at `Omega = 1, beta = 4`) |

Anchors: `g = 0.5, beta = 2` gives `n = 1.552743 +- 0.005367` vs Fock ED
`1.546704`; `g = 1, beta = 2` gives `1.995347` vs `1.994394`; worst `|z| = 1.71`
in the fast set and `2.36` in the release-only strong-coupling grid. The Fock
cutoff must resolve `langle N rangle = n_B + (g n/w0)^2`, otherwise the ED
reference itself is wrong (cutoff 24 gives `14.42` against the true `16.15`).

### F1-W8 per-bond TFIM couplings (2026-11-19)

Blöte–Deng (2002) writes the spatial Boltzmann weight bond by bond,
`K_s,b = Delta_tau J_b`, and Koziol et al. (2021) put a bond-dependent
`J_ij = J |i-j|^-(d+sigma)` into exactly that slot. The crate instead took one
scalar `J` and never read `CsrGraph`'s `weight`, so a weighted graph was sampled
as a uniform one. The geometry that exposed it (three-site chain, weights
`1, 1, 2^-3.5`, `beta = 4`, `h = 1`, `M = 32`) gave `G(0,1) = 0.700062`,
bit-identical to the unit-weight graph, against the weighted ED `0.516036`.

| Check | Before | After | Reference |
| --- | --- | --- | --- |
| `G(0,1)`, weight `0.0884` edge | `0.700062` | `0.519553` | `0.516036` (weighted ED) |
| `G(0,2)`, same graph | `0.701450` | `0.360281` | `0.359329` |
| `m^2`, single bond `J_b = 0.3` | `0.6439` | `0.4404` | `0.4377` |
| nearest-neighbour `sz sz`, same | `0.7833` | `0.3132` | `0.3100` |
| exchange energy, same | `-0.3917` | `-0.0470` | `-0.0465` |
| `K_{3,3}`, `alpha = 1`, worst `|dG|` | identical to `alpha = 2` | `0.0107` | ED |
| `K_{3,3}`, `alpha = 2`, worst `|dG|` | identical to `alpha = 1` | `0.0063` | ED |

`PimcTfimModel::new` keeps `J_b = J * w_b` and stays bit-identical on unit-weight
graphs; `with_couplings` accepts an explicit table; a negative or non-finite
`J_b` is rejected with the bond index; `coupling()` and `space_coupling()`
return `NaN` on a non-uniform table so the bonds cannot be averaged away. The
Wolff probability is `1 - exp(-2 K_s,b)` per bond, the worm activation is
`tanh(K_s,b)`, and `PimcExchangeEnergy` publishes
`-(1/(M N)) sum_s sum_b J_b sigma sigma`. No pre-existing test could see the
defect: every physics test used a unit-weight topology, and the in-repo
"exact" references called the same scalar accessor, so reference and sampler
shared the same wrong Hamiltonian.

Gates: `cargo test -p qmc-rs --lib lattice -j 8` 27 passed; `--test suite
lattice` 186 passed / 1 ignored; `--test suite pimc` 25 passed. The single
`#[ignore]` is the antiferromagnetic reproducer, which records the ferromagnetic
reference values (`E0 = -4.758770483`, `<sz0 sz1> = 0.494818`,
`<sx> = 0.810095`) next to the rejection message.

### F3-W1 worldline measure audit (2026-11-19)

| Claim | Evidence |
| --- | --- |
| sign-reweighted branch targets Kong Eq. (13) | `coupled_weight_enumeration_is_exactly_canonical` against `canonical_sector_weight`; `n_k` matches ED in the window where `|langle s rangle| >~ 0.05` |
| modulus branch samples `prod_l |T_l|` over labelled worldlines | `momentum_histogram` sums to `particles` per spin by construction (8 per spin, 16 total on 4x4), so that sum is insensitive to the defect |
| modulus `n(0,0)` violates Pauli | `6.03-6.06` summed over spin, `3.03` single spin, against the bound 2; 4-site ring `U = 0.5, beta = 2` gives `3.5740` where ED gives `1.9768` (`z = 144`) |
| exact modulus marginal exceeds the fermionic bound | `1.076-1.630` per spin on the 4-site ring (`U = 2, beta = 2, L = 8`) where the fermionic value is bounded by 1 |
| Historical control for modulus FFBS | Taking the magnitude after summing complex paths displaced `k = 0` by `+0.118..+0.388`. Entrywise-modulus convolution reduces the maximum absolute discrepancy to `0.0197` across the same eight fixed-field cases. |
| `D` and `langle S^2 rangle` are not available from that branch | neither is computed in `fft.rs`; the `28.6` and `-42.2` of an earlier audit were inverted out of `n_k` (`0.75 (1 - 2 * 28.6) = -42.15`) |

The audit's "sum n_k = 8 against 16 particles" was a per-spin sum compared with
a total count, so the normalisation was never wrong; the real defect is the
measure. Making the modulus branch physical needs split/merge moves on a real
kernel and is a rewrite, so it stays a diagnostic with `#[ignore]` reproducers
and the sign-reweighted branch keeps its validated window.

### Lattice CT-INT measure and estimators (2026-11-19)

| Claim | Evidence |
| --- | --- |
| the weight and measure follow Iazzi & Troyer (2015) Eqs. (1)-(9) | insertion ratio reproduces `beta V |U|/(k+1)`, deletion is its inverse, relocation has measure ratio 1; constant-term check `1.26455` vs `1.26305` (`z = -0.6`) |
| free limit is exact | `U = 1e-8`: `N = 4.00000000`, `K = E = -3.85611032`, `order = 0` |
| atomic limit matches the closed form | `order 1.26305 +- 0.00252` vs `1.26464`, `P(k=0) 0.36049` vs `0.36039`, `sign 0.20509 +- 0.00154` vs `0.20548` |
| four-site ring matches finite-temperature ED | three `(beta, U)` points, twelve observables, worst `|z| = 1.62` (`D/site` at `beta=2, U=0.25`) |
| equal-time Green and energies are consistent | `G = G0 - G0 M^-1 G0`; `N = 2 tr G` within `z <= 0.11`; `K = -4 t sum_edges G_xy` gives `-3.03312 +- 0.09196` against ED `-3.03329` (the first version used `-2t` and was off by exactly a factor of 2, caught by this anchor) |
| `det_up det_dn = det^2` is exact, not assumed | `HubbardModel` carries one `t` and one `mu`, so `B_up = B_dn`; the limitation (no spin-polarised Hubbard) is documented |
| the interaction-energy sign is the identity, not a convention | `U <D> = -<s k>/(beta <s>)`, which is what `fermion/mc.rs` implements |
| half-filled repulsive CT-INT has a sign problem | `|<s>| = Z(U)/Z(-U)`: `1.865e-3` / `7.9e-7` (`U=1`, `beta=2/4`), `5.3e-8` / `3.9e-16` (`U=2`), `3.9e-19` / `1.8e-38` (`U=4`); measured `2.21e-3 +- 1.56e-3` against `1.865e-3` |
| the strong-coupling grid is unmeasurable, and that is recorded | `#[ignore] half_filled_strong_coupling_sign_is_at_the_noise_floor` asserts "error bar exceeds value" and fails once the bipartite particle-hole transform lands |
| the tau = 0 doc was wrong, the code was right | `HubbardModel::lattice_green_function` returns the `+<c^dag c>` density-matrix branch; the determinant is insensitive because `M_code = S M S` with alternating signs |

### F3-W2 DQMC validated envelope (2026-11-19)

| Claim | Evidence |
| --- | --- |
| the transpose in `dense_from_nalgebra` is fixed | every dense matrix leaving `stabilization.rs` was transposed (column-major iterator into a row-major constructor); the two tests that had compensated with `push_right` now use the documented `push`, and all density/energy anchors still pass |
| the rebuild interval adapts to the measured drift | `DRIFT_LIMIT = 1e-3` halves it, `DRIFT_TARGET = 1e-5` doubles it, bounded by `REBUILD_INTERVAL = 64`; weak coupling keeps the old trajectory bitwise (`cached_products_match_the_reference_path_bitwise`) |
| the interval was a real defect, not tuning | `2x2, beta=4, U=4, L=32`: double occupancy `0.08427(18)` against ED `0.07840` (`z=3.2`) at fixed 64, `0.07681(37)` (`z=0.4`) adaptive; `2x2, beta=8, U=4` was `NaN` (drift `4.7e65`) and now returns `n=0.90258(361)`, `D=0.03156(385)` |
| the ratio formula is the remaining limit | at `beta=8, U=4` `max\|B\| = 1.9e15` and `1 + v^T (I+B)^-1 u` cancels `O(1e14)` to `O(1)`; relative error against a 60-digit `Decimal` reference is `21` (cached `G`) and `38` (exact `G`) |
| the validated envelope is stated, not implied | half filling, `beta <= 2` for `U <= 6` and `beta = 4` for `U = 4`, on the 4-site ring and the `2x2` torus (`ring_four_sites_matches_ed_at_moderate_coupling`, `two_by_two_torus_matches_ed_at_moderate_coupling`) |
| the breakdown is pinned, not hidden | `#[ignore] moderate_coupling_breakdown_is_bounded`: `beta=4, U=6` gives `D=0.07375(52)` against `0.04607` (`+60 %`, `z=5.3`) with `L=32/64/128` drifting `0.0646/0.0582/0.0515`; `beta=8, U=4` density `-4.6 %`, energy `+8.6 %` |
| the repair is named and absent | time-ordered propagation that never forms the full product (White 1989; Bai and Scalettar 1990); neither paper is on disk, so it is a structural gap |

### F1-W8 continuous-time TFIM per-bond couplings (2026-11-19)

| Claim | Evidence |
| --- | --- |
| `edge.weight` is honoured | `new(graph, J, h, beta)` computes `J_b = J * w_b`; `with_couplings(graph, table, h, beta)` takes one entry per edge with periodic images already folded (Koziol et al. (2021) Eqs. (18)-(20)) |
| the defect was invisible before | every existing test built `CsrGraph::chain`, whose weights are 1, and every in-repo exact reference used the same scalar `J`, so sampler and reference shared the wrong Hamiltonian; no test had ever constructed a non-unit weight |
| two sites with `J_b = 2.5, h = 0.5, beta = 2` | `E = -2.61402 +- 0.00391` vs weighted ED `-2.614449` (`0.11 sigma`); the old scalar code gives `-1.269144`, `344 sigma` away |
| chain 4 with `J_b = [1, 0.25, 2], h = 0.8` | `E = -4.21636 +- 0.00627` vs `-4.220881` (`0.72 sigma`), `C(1,2) = 0.281376 +- 0.007691` vs `0.281581` (`0.03 sigma`); the old code gives `0.710538`, `55.8 sigma` away |
| the same table at `beta = 4` | `E = -4.40835 +- 0.01249` vs `-4.403862` (`0.36 sigma`), `C(1,2) = 0.300918 +- 0.011295` vs `0.302806` (`0.17 sigma`) |
| a zero coupling truncates without changing topology | `J_b = [1, 0, 2]`: `C(1,2) = 0.012342 +- 0.014268`, decoupled as expected; the old code gives `0.710538` |
| `nearest_neighbor_z` normalises by `sum_b J_b` | checked against the `J`-weighted expectation `(1*C0 + 0.25*C1 + 2*C2)/3.25 = 0.722632`; the old `J * bonds` divisor is wrong for a non-uniform table |
| the uniform case is unchanged | `uniform_weights_are_bit_identical` reproduces the pre-change `to_bits` fingerprints (chain 2, `J=1, h=0.5, beta=2, seed=7`: `E = 0xbfe8494cce743d42`, `NN = 0xbfcedaccc62f0af8`, order 2, acceptance `0x3fc281b4e81b4e82`) and `uniform_table_matches_new_bitwise` matches an explicit `vec![1.0; 3]` table |
| negative couplings are refused, not absolutised | `LatticeQmcError::parameter("couplings", "bond {b} has coupling {c}: ...")`; folding to `\|J\|` would silently flip the sign of `nearest_neighbor_z` |

### F2-W6 CT-HYB wrapping-segment defect (2026-11-19)

| Claim | Evidence |
| --- | --- |
| `-<H_hyb> = 2<k>/beta` is the pair-convention form of Gull Eq. (108) | `Z(lambda) = sum_k lambda^{2k} Z_k` gives `lambda d ln Z/d lambda = 2<k> = -beta <H_hyb>`; ED at `beta=2, V=0.2` gives `0.061009` for both, and the factor 1 is off by exactly two |
| the sampler violated it before the fix | ratio `2<k>/beta / -<H_hyb>` was `0.951/0.947/0.950` at `beta=2, V=1.0`, `0.920/0.917/0.918` at `beta=4, V=1.0`, `0.914/0.918/0.914` at `beta=8, V=0.5` (three seeds, 200k sweeps) |
| the defect is `occupation_from` on a wrapping segment | it truncated at `beta` when the segment was split into `(start, beta), (0, end-beta)`, so a wrapping gap could be filled by `insert_antisegment` but never re-opened by `remove_antisegment` |
| the kernel and the weight are not responsible | both mirror branches give `+-V^2/2` on the symmetric bath and the defect persists; an independent reimplementation (own kernel, algebraic-complement determinant, breakpoint-scan overlap) matches every configuration at `k=1..6` with `diff = 0.000000` |
| the mask-invariance test decides it | `{insert, remove, shift, flip}` gives `<k>` within 0.9 % of exact `1.1473`; adding the two anti-segment moves gives `-4.8 %` |
| the fix restores the identity | ratio after the fix `0.990-1.003` over all nine `(beta, V)` points, with `beta=8` stated as mixing-limited (two balanced mixtures differ by 2 % at error bars of 0.0006) |
| the physical anchors move onto ED | `beta=4, V=1.0` density `0.5207 -> 0.4999` (ED `0.5`), double occupancy `0.2025 -> 0.18490/0.18556/0.18420` (ED `0.18411`); `beta=8, V=0.5` density `0.5084 -> 0.4995`, double occupancy `0.1324 -> 0.1282-0.1287` (ED `0.12739`) |
| the previously ignored anchor is now asserted | `average_order_matches_ed_at_strong_coupling` lost its `#[ignore]`: measured `\|dev\| <= 0.0032` where the pre-fix value was `0.5466` |
| the order distribution itself is exact | Cauchy-integral extraction of `Z_k` from `Z(V)` at three radii agrees to `1e-8`; predicted `[0.638, 0.297, 0.058, 0.0063]` against sampled `[0.6399, 0.2949, 0.0585, 0.0065]` |
| the fix is protected against regression | the two new unit tests fail immediately when the old `occupation_from` is restored (`assertion failed: (sampler.occupation_from(0, beta - 0.25).unwrap() - 0.75).abs() < 1e-12`) |

### Hubbard literature comparisons on matched geometries (2026-11-25)

#### FFT worldlines and determinant QMC

| Kong et al. (2025) | Implementation | Comparison |
|---|---|---|
| Eqs. 5, 12–14 | Symmetric kinetic halves, Fourier links and the two-link ratio | Dense slice elements agree to `2.842e-14`. The link-ratio regression covers 512 cases. |
| Eqs. 15–16 | `sample_segment` for the labelled modulus ensemble uses FFT convolution of entrywise link magnitudes and backward conditional sampling | The largest joint-probability error across 16 paths fell from `0.179398` to `0.007732` over 20,000 draws. The signed, permutation-resolved sampler uses a separate dense modulus conditional. |
| Eq. 18 | `FieldUpdate::Gibbs` sums over sites inside the Fourier links, then computes the binary conditional for fixed momentum paths | Agrees with enumeration within `1e-10`. Eq. 18 conditions on site occupations, so its simplified Bernoulli formula has a different conditioning variable. |
| Eqs. 19–20 | The current Hirsch sampler has discrete fields and accepts repulsive coupling | The attractive continuous-field sampler is absent. |
| Eqs. 13, 21–22 | The signed branch restores permutation parity and complex phases and measures `n(k)` | The labelled identity-closure branch can violate Pauli bounds. |
| Eq. 23 | `spin_correlations` and `spin_structure_factor_z` use equal-slice Hirsch field pairs and the derivative of the potential slice for the contact term | Compared with the independent real-space canonical Trotter trace over both fields and paths, the maximum error is `8.42e-15`, including permutation closure, with `S^zz(0)` within `2.20e-15` of zero. |

[Same-sector comparison](tests/scale_fft_dqmc_literature.rs) with `U/t = 1`,
`dt*t = 1/32` and fixed half filling per spin. DQMC fields are reweighted by
`Z_p(up) Z_p(down) / Z_grand` using the coefficients of `det(I+z P)`.
Twenty blocks use 100 DQMC or 1,000 FFT measurements each. Occupations sum
over spins. The residual is the signed numerator minus the DQMC estimate
multiplied by the signed denominator. This residual stays defined for an
unresolved mean phase.

| Geometry | `beta*t` | DQMC `n(0)` | FFT `n(0)` | FFT mean phase / standard error | Residual z |
|---|---:|---:|---:|---:|---:|
| Four-site ring | 0.0625 | `1.083051 ± 0.000102` | `1.104013` | `36.94` | `0.96` |
| Four-site ring | 0.5 | `1.565879 ± 0.002258` | unresolved | `0.67` | `0.49` |
| Periodic `4x4` | 0.5 | `1.781447 ± 0.000822` | unresolved | `0.74` | `0.84` |

The same four-site ring at `beta*t = 0.0625` gives `S^zz(pi) = 0.155014` by FFT
and `0.171105 ± 0.001130` by DQMC, with a signed residual of `0.10` standard
errors. For the DQMC spin insertion, the principal minors of the one-body
product give the diagonal two-particle weights, with the time seam shifted
to the potential slice by a kinetic half step.

Kong §4 contains no numerical 1D benchmark or tabulated DQMC occupations.
Figures 1 and 2 use periodic `8x8`, `16x16` and `32x32` squares, `beta*t = 32`,
`dt*t = 1/32` and blocks of 32 or 64 slices. Approximate readings of their
`S^zz(pi,pi)` peaks for these three sizes are `1.05 / 2.1 / 4.0` at `U/t = 1`
and `2.7 / 6.3 / 11.1` at `U/t = 20`. These are figure readings.

The [8×8 diagnostic](examples/phase_h_kong_probe.rs) uses the paper's lattice,
`beta`, step size and coupling. For each `U`, run the release example with
`fft U 24 8 8 SEED` for seeds 8517–8520. Each replica ran 24 initial sweeps
and eight blocks of eight measurement sweeps. The FFT cycle conditional
is dense in this implementation and samples whole cycles. The paper instead
reports blocks of 32 or 64 and GPU timings. This four-replica run measures
phase resolution at the stated budget. Equilibration was not certified.

| `U/t` | Figure `S^zz(pi,pi)` | Mean phase `d` | SE of `d` | Phase magnitude / SE | Signed spin residual `N - S^zz_fig d` | SE of residual |
|---:|---:|---|---:|---:|---|---:|
| 1 | ~1.05 | `0.065965 - 0.010028i` | `0.099701` | `0.67` | `-0.026494 + 0.007513i` | `0.037665` |
| 20 | ~2.70 | `0.071452 + 0.077712i` | `0.098169` | `1.08` | `-0.174631 - 0.192802i` | `0.238789` |

The SE is the complex standard error of four independent replica means.
Neither denominator reaches three standard errors. Both the spin ratio and
the momentum step ratio are unresolved. The residual comparison stays finite
but cannot certify the plotted spin peaks. A four-sweep startup timing gave
`10.3–11.5 s` per sweep on the local CPU. GPU throughput remains untested.

At the same parameters the existing DQMC startup probe reports infinite
initial weight, density `2.0` and double occupancy `1.0` at `U/t = 1`, and
`NaN` observables at `U/t = 20`. Neither completed a sweep within 120 s.
A separate `Cached` run at `U/t = 1` with eight-slice checkpoints completed
one sweep in `846.9 s`. It still reported infinite weight, density `2.0` and
double occupancy `1.0` after `61,115` accepted flips. The sweep's maximum
recorded Green rebuild drift was `4.86e-42`, so a small drift between these
rebuilds did not diagnose the incorrect Green function.

[`stabilized_configuration`](src/fermion/dqmc.rs) evaluates the equal-time
Green functions and signed log weight of a specified HS field. It follows
Iazzi & Troyer (2015), Supplement §Stabilization procedure, Eqs. 18–20, for
the short-block factorization, with the symmetric discrete slices of Kong
Eq. 5. The diagonal scales stay in log form through the shifted solve.
[The release checks](tests/scale_dqmc_fixed_field.rs) compare a non-symmetric
five-site product with dense LU and use the bipartite particle-hole identities
on the `8x8` torus at `beta*t = 32` and 1,024 slices.

| `U/t` | Sign | `ln abs(weight)` | Density per site | Maximum Green identity error | Spin log-weight difference error |
|---:|---:|---:|---:|---:|---:|
| 1 | `+1` | `3733.384289` | `1.000000000000` | `7.69e-11` | `2.57e-11` |
| 20 | `+1` | `11846.291354` | `1.000000000000` | `4.35e-10` | `8.43e-9` |

These are fixed-field results at the paper's parameters. The legacy sweep
uses explicit prefix and suffix products. The opt-in
[`ThermalDqmcSampler`](src/fermion/dqmc/thermal.rs) instead moves the Green
function to the current potential slice. Each accepted flip uses a
Sherman–Morrison update in that basis. Two-sided logarithmic factors reset
the Green function every four slices. The particle–hole relation gives the
two-spin grand-canonical log ratio from the up-spin ratio, for bipartite
models at `mu = 0`. A dense replay test checks every decision on a small
lattice.

[Five paper-parameter sweeps](tests/dqmc_thermal.rs) per coupling, starting
from random fields with seed `0x2173`, made 65,536 proposals and 256 resets
per sweep. All retained configurations had positive sign and unit density.
An independent two-spin solve checks the measurements after each sweep.

| `U/t` | CPU time per sweep | Maximum Green error vs independent solve | Maximum log-weight error |
|---:|---:|---:|---:|
| 1 | `0.51 s` | `5.20e-12` | `2.00e-11` |
| 20 | `0.47 s` | `1.79e-8` | `5.82e-11` |

[`canonical_configuration`](src/fermion/dqmc_canonical.rs) separately projects
onto fixed spin counts. It sums determinants and observable numerators on a
shifted fugacity contour with `V+1` nodes, using the factored matrices in the
shifted solves. The same-spin Wick pairs are projected at each node before
combining the two spins. The independent [checkerboard field test](tests/dqmc_canonical_fixed_field.rs)
at the paper's parameters compares with momentum-block log polynomials. For
`U/t = 1, 20`, maximum per-spin log-weight errors are `2.46e-11, 1.82e-11`
and maximum momentum-occupation errors are `6.90e-13, 1.90e-15`.

The `thermal` mode of the [benchmark driver](examples/phase_h_kong_probe.rs)
reweights these grand-canonical fields by `Z_32(up) Z_32(down)/Z_GC` to match
the FFT sector. With four random starts, 24 initial and 64 measured sweeps
per replica, the preliminary estimates are:

| `U/t` | DQMC `n(0) - n(pi,pi)` | DQMC `S^zz(pi,pi)` | Fig. 1/2 `S^zz(pi,pi)` (approx.) | DQMC minus figure |
|---:|---:|---:|---:|---:|
| 1 | `1.9882 ± 0.0055` | `0.8301 ± 0.1412` | `1.05` | `-0.2199` |
| 20 | `1.2578 ± 0.0543` | `0.1777 ± 0.0326` | `2.70` | `-2.5223` |

At `U/t = 20`, three replicas have mean reweighting factors near one and the
fourth has a mean of `5.3e-214`. To test equilibration, the longer runs use
256 initial sweeps and the same eight blocks of eight measurements. The
`thermal-ordered` mode starts from a static checkerboard field on every
slice, and `thermal` starts from independent random fields. Run the release
example with `thermal U 256 8 8 SEED` or
`thermal-ordered U 256 8 8 SEED`, for seeds 8517–8520 in each row.

| `U/t` | Starting field | DQMC `n(0) - n(pi,pi)` | DQMC `S^zz(pi,pi)` | Figure peak (approx.) | DQMC minus figure |
|---:|---|---:|---:|---:|---:|
| 1 | Random | `1.9900 ± 0.0066` | `0.7154 ± 0.0848` | `1.05` | `-0.3346` |
| 1 | Checkerboard | `2.0007 ± 0.0031` | `0.7581 ± 0.0461` | `1.05` | `-0.2919` |
| 20 | Random | `1.0410 ± 0.0557` | `0.3536 ± 0.0674` | `2.70` | `-2.3464` |
| 20 | Checkerboard | `0.9024 ± 0.0366` | `11.3951 ± 0.5756` | `2.70` | `+8.6951` |

For each row, the estimate is the ratio of the summed replica numerators to
the summed replica weights. Its standard error uses the across-replica
scatter of the numerator minus the ratio times the weight, divided by the
mean weight. This measures sampling variation within each start protocol.
At `U/t = 1`, the two starts give compatible spin peaks below Fig. 1. At
`U/t = 20`, the random-start replica with seed 8517 has mean reweighting
factor `1.74e-240`, whereas the other seven replicas have factors near one.
The large spin-peak difference between starts leaves equilibration at
`U/t = 20` unresolved. The closeout repeated both start protocols at
`U/t = 20` with 2,048 equilibration and 128 measurement sweeps per chain.
Run `thermal 20 2048 8 16 SEED` or `thermal-ordered 20 2048 8 16 SEED`,
again with seeds 8517–8520.

| Starting field | DQMC `n(0) - n(pi,pi)` | DQMC `S^zz(pi,pi)` | DQMC minus Fig. 2 (~2.70) |
|---|---:|---:|---:|
| Random | `0.7957 ± 0.0376` | `0.2664 ± 0.1856` | `−2.4336` |
| Checkerboard | `0.8193 ± 0.0342` | `9.2272 ± 0.7060` | `+6.5272` |

After eight times the initial sweeps, the spin peak still differs by
`8.96` between starts. The random-start seed 8517 has mean canonical
reweighting factor `1.07e-259`, with the other seven near one. These runs
leave the strong-coupling equilibrium peak unresolved.

#### FFT long-cycle replay and the equilibrium phase bound

The coupled modulus sampler now rescales every forward message row by its
maximum. A state's common row scale cancels from the backward conditional.
The regression `long_modulus_cycle_matches_the_two_link_conditional` uses
1,024 slices at `beta*t = 32`, `U/t = 20`, with uniform fields except for the
last two links. The exact chance of visiting momentum `pi` on the last node
is `0.317284313071`. The original implementation generates a forbidden
momentum path on the first draw. The rescaled implementation gives `0.28125`
and `0.33203125` over 256 draws per spin, with no forbidden paths.

For the exact modulus of the independent labelled paths in Kong Eq. 13,
the [benchmark driver](examples/phase_h_kong_probe.rs) computes a bound on
`ln abs(Z/Z_modulus)` with `fft-phase-bound U`. At half filling let `V` be
the number of sites, `p = V/2` the particle count per spin, `E_K` the lowest
kinetic energy of the two-spin fermion sector, and `E_label = 2p min(e_k)`.
The fermion trace is bounded above by `C(V,p)^2 exp[-beta (E_K - UV/4)]`
using the operator norms of the symmetric Trotter factors. The modulus trace
contains the subset with every labelled line at the lowest momentum. Its
positive closure terms cancel the `p!` label divisor for each spin. Sum all
Hirsch fields on each slice in that subset to get the factor
`A = E_j[(1 - (1 - exp(-dt U)) ((2j - V)/V)^2)^p]`, with
`j ~ Binomial(V, 1/2)`. The centered interaction prefactor and the common
Hirsch factors give `exp(beta UV/4)` in the lower bound, which cancels the
same factor in the numerator. The resulting upper bound is
`2 ln C(V,p) + beta (E_label - E_K) - L_tau ln A`.

| `U/t`, 8×8, `beta*t = 32`, `L_tau = 1024` | Upper bound on `log10 abs(mean phase)` |
|---|---:|
| 1 | `−2107.288662` |
| 20 | `−2028.456989` |

A free four-site test checks the bound against the exact finite-temperature
fermionic and modulus traces. The bound applies to exact link magnitudes.
The sampler's positive floor on zero or tiny links changes the numerical
target. Grouping signed paths into determinants before taking absolute
values also changes the modulus measure. The bound therefore concerns the
ungrouped worldline representation, while the determinant-summed half-filled
thermal sampler uses the particle–hole sign relation. The paper uses
fixed-endpoint blocks of length 32 or 64, while the coupled implementation
updates an entire permutation cycle.

The repaired sampler was rerun with `fft U 24 8 8 SEED`, using four
independent seeds (8517–8520) at each coupling. The eight runs completed at
about 11.4–11.5 seconds per sweep under concurrent load.
For the paper's green 8×8 spin cuts in Figs. 1 and 2, let `d` be the mean
phase and `N` the mean signed spin numerator. `S_fig` is the approximate
figure value at `(pi,pi)`. Standard errors below use the complex scatter
across independent replica means.

| `U/t` | `d` | SE of `d` | `abs(d)/SE` | `N - S_fig*d` | SE of residual | Residual / SE |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | `0.063383 + 0.006809i` | `0.055772` | `1.14` | `0.195639 + 0.035067i` | `0.170001` | `1.17` |
| 20 | `0.040760 + 0.044727i` | `0.030390` | `1.99` | `−0.090702 − 0.100630i` | `0.068135` | `1.99` |

The signed momentum-step numerators are `0.040524 + 0.004899i` (SE
`0.039775`) and `0.015957 + 0.013085i` (SE `0.010920`). Both phase denominators
fall below the existing three-standard-error criterion, so neither spin
nor momentum ratios are resolved. Fig. 1 and Fig. 2 occupation panels use
32×32, while the spin cuts include 8×8. Agreement with their plotted spin
peaks cannot be established from the unresolved ratios. The long-cycle test
supersedes the original unscaled FFT run above. F3-W1 remains `partial`.

#### Absorbing constrained-path AFQMC

| Reference | Implementation and control |
|---|---|
| Zhang, Carlson & Gubernatis (1997), as presented in Gubernatis, Kawashima & Werner (2016), §11.3 | `with_absorbing_path` eliminates descendants of walkers that cross the trial-overlap node. The free-projection control retains the negative sign. The legacy path's frozen regression also runs. |
| Gubernatis, Kawashima & Werner (2016), §11.4 and Kent et al. (2020), §V | Field-history replay contracts the propagated trial bra with the ancestor ket. QR preserves the normalized contraction under an occupied-orbital basis change. Finite replay depth and the constrained ensemble can affect the result. |
| Kim et al. (2018), real-space DMC §6.1 | Integer branching with `floor(N p_i + xi_i)` is tested alongside fixed-population systematic resampling. An extinct absorbing population stays extinct. |

[The release benchmark](tests/scale_afqmc_literature.rs) uses `t = 1`,
`dt = 0.025`, eight independent runs with 512 target walkers and 16 replay
blocks per run. All energies and double occupancies are per site. The periodic
4×4 `U/t = 2` reference is local [Lanczos](scripts/hubbard_lanczos.cpp), using
`N_up = N_down = 8` and the translation-zero sector of dimension 10,353,252.
The total energy residual is `2.0e-10 t`. This gives `E0/t = -1.626098233` and
`D0 = 0.160846119`. The four-site ring control gives `E0/t = -1.207106781`.
The local Kent/Kim papers do not give a periodic 4×4 `U/t = 2` Hubbard energy.
For the open `U/t = 8` comparison, Ibarra-García-Padilla et al. (2025), Fig. 6,
reports an extrapolated RNN energy `-4.4223(4) t` per site. Adding `U/4` to
account for the centered interaction gives `-2.4223(4) t` per site.

| Geometry | Equilibration / replay sweeps | Population control | Mixed E | BP E | BP minus reference | Mixed D | BP D |
|---|---:|---|---:|---:|---:|---:|---:|
| Periodic, U=2 | 240 / 24 | Systematic | `-1.581476 ± 0.000527` | `-1.586373 ± 0.000898` | `+0.039725` | `0.209262` | `0.180853` |
| Periodic, U=2 | 240 / 24 | Integer | `-1.579706 ± 0.000720` | `-1.587264 ± 0.000899` | `+0.038835` | `0.210147` | `0.182352` |
| Periodic, U=2 | 960 / 96 | Systematic | `-1.583694 ± 0.000148` | `-1.608493 ± 0.001958` | `+0.017605` | `0.208153` | `0.172285` |
| Periodic, U=2 | 960 / 96 | Integer | `-1.583247 ± 0.000555` | `-1.606307 ± 0.003374` | `+0.019791` | `0.208377` | `0.172914` |
| Open, U=8 | 240 / 24 | Systematic | `-2.362767 ± 0.003694` | `-2.400493 ± 0.006723` | `+0.021807` | `0.125658` | `0.048692` |
| Open, U=8 | 240 / 24 | Integer | `-2.365510 ± 0.007118` | `-2.418193 ± 0.010933` | `+0.004107` | `0.125316` | `0.049414` |

The periodic double-occupancy gap falls from `0.020007–0.021506` to
`0.011439–0.012068`. Equilibration and replay both change between these rows.
The open integer-branching run agrees within its statistical error with the
RNN reference.

For the periodic `U/t = 2` point at 960 equilibration sweeps and 96 replay
sweeps, the matched trial control keeps the same seeds, 512 walkers and
systematic resampling. `with_paired_staggered_trial` uses the occupied space
of `K + Delta S` and the sublattice transform of its complementary space,
where `S` is the diagonal sublattice sign. The down-spin generator is
`K - Delta S = -S (K + Delta S) S`. The overlap identity for a repulsive
Hirsch path makes the two-spin overlap nonnegative. The unit tests check
that identity and reject invalid trial parameters. The two trial fields
below are local choices.

| Trial | BP E | BP E minus ED | BP D | BP D minus ED | Path acceptance |
|---|---:|---:|---:|---:|---:|
| Kinetic | `-1.608493 ± 0.001958` | `+0.017605` | `0.172285 ± 0.000437` | `+0.011439` | `0.998681` |
| Paired, `Delta = 0.2` | `-1.622255 ± 0.000695` | `+0.003843` | `0.162955 ± 0.000407` | `+0.002108` | `1.000000` |
| Paired, `Delta = 0.5` | `-1.624117 ± 0.001401` | `+0.001981` | `0.163916 ± 0.000393` | `+0.003070` | `1.000000` |

On the four-site ring, the `Delta = 0.5` trial at 512 and 4,096 walkers gives
BP double occupations `0.122585 ± 0.000558` and `0.121343 ± 0.000568`, against
ED `0.113270460`, with unit acceptance at both populations. The independent
36-state reference `paired_trial_finite_replay_matches_the_four_site_sector_reference`
evolves the same staggered trial with the many-body symmetric Trotter slice.
The bra evolves for 2.4 and the 16 ancestor times are `6.0 + 2.4*k` for
`k = 0..15`. The exact mean double occupancy over that window is `0.114731`
at `dt = 0.025` and `0.114693` at `dt = 0.0125`. The corresponding finite-window
energies per site are `−1.205069832` and `−1.205067085`. The 4,096-walker mean exceeds
the matching discrete-time reference by `0.006612 ± 0.000568`. A residual
therefore remains after accounting for deterministic projection and time-step
errors.

#### Paired AFQMC overlap tails

The forward walk already applies the node test and stabilizes its determinants.
The replay reverses the stored field sequence on the bra without a second node
filter, as in Gubernatis, Kawashima & Werner (2016), §11.4.2, pp. 354–355.
A two-site regression in [the AFQMC module](src/fermion/afqmc.rs) checks the
contraction near a paired overlap node. The weight goes as the square of the
one-spin determinant, while the local double-occupancy estimator can diverge
as its inverse square. The product of weight and observable stays finite in
this example, but the weight times the squared observable diverges.

Run the four-site comparison with
`cargo test --release -p qmc-rs --lib paired_trial_four_site_replay_tail_diagnostic -- --ignored --nocapture`.
It uses the same `Delta = 0.5`, `dt = 0.025` and 16 projection windows as the
exact `D = 0.114730955` reference above, with 768 target walkers and eight
independent seeds (12001–12008). The test-only guide uses `O + 0.01` on
orthonormal Slater determinants, where `O` is the paired trial overlap. The
step weights include the QR determinant factors, and endpoint reweighting
by `O/(O + 0.01)` recovers the original finite-path measure before
finite-population ratio estimation. Each baseline block is also checked
against the public replay estimator.

| Population control and guide | Replay D | D minus exact | Distinct ancestors / start population | Endpoint O < 0.01 | Local D < −1 |
|---|---:|---:|---:|---:|---:|
| Systematic, overlap | `0.121332921 ± 0.000204295` | `+0.006601967` | `0.118703` | 18 | 4 |
| Integer, overlap | `0.122297747 ± 0.000956856` | `+0.007566792` | `0.080504` | 12 | 10 |
| Systematic, shifted guide | `0.119271275 ± 0.000896529` | `+0.004540321` | `0.117808` | 268 | 36 |

Tail counts include shared descendants. Errors use independent replica means.
The shifted guide samples a more negative tail, with minimum local `D` of
`−204.95` versus `−1.66` under systematic overlap guidance. The mean moves
toward the exact replay at nearly the same ancestor fraction, while switching
to integer branching reduces the ancestor fraction and leaves the discrepancy.
The shifted estimate still differs by about 5.1 standard errors under the
reported error estimate. F3-W3 stays `partial`, with the shifted guide confined
to the diagnostic.
