# CMC.rs — Physics Validation & Validated Domain

## Research workflow checks

`cargo test --locked -p cmc-rs --test upgrade_f02` covers finite-size fits, singular covariance and crossing multiplicity. `cargo test --locked -p scamper --test research_e2e independent_diagnostics_preserve_sampling_levels` exercises hierarchical averaging from an external consumer. C04, C05 and C07 retain their original research criteria.

## Library acceptance

Run `bash CMC.rs/check-library.sh` from a clean checkout with the workspace toolchain, MPI and HDF5 development libraries. The script checks formatting, minimal features, lint, the default and full Rust suites, example tests, and an independent Cargo application built from the README. It exits on the first failure. All inputs come from the checkout and Cargo dependencies. See [PERCOLATION.md](PERCOLATION.md) for validation by family.

The experiments below document applications and their limits. `examples/cmc_release.py` retains the historical name, input hashes and decisions for the C04, C05 and C07 studies. Its `passed` field applies only to those studies. Exit 1 records a rejected scientific criterion and exit 2 identifies missing or invalid data. Library acceptance depends on the executable checks above, including exact finite systems, detailed balance, error handling and reproducibility. It has no dependency on the archived experiments or their scientific conclusions.

## CMC updates (2026-12-26)

- C01 and C02 exercise scale invariance of ESS and energy-origin invariance of canonical heat capacity. The latter is a total heat capacity. The legacy per-site analysis of merged raw moments is unchanged.
- C03 runs with `cargo run --release -p cmc-rs --all-features --example ising_efficiency -- calibrate 4096`. Use `full 4096` for L = 4, 16, 32, 64. Each JSON line contains a pilot and eight independent chains summarized in 64-step blocks. The L = 4 calibration compared 18 estimates to exact enumeration, with a maximum absolute deviation of 2.22 between-chain standard errors. Time at target precision is an extrapolation. Flagged estimates require review.
- In the 4096-step grid, 7 of 72 observable estimates triggered the minimum single-chain ESS rule (<32). Four independent reruns used `single STEPS L BETA ALGORITHM SEED` with eight fresh seeds per condition. For L = 32 and 64 use 16384 and 65536 steps respectively, seed `300000000 + 100 * L` for `wolff` at β = 0.3 and add 10 for `metropolis` at β = 0.4406867935097715. The minimum ESS across both observables and all chains reached 51.06 and 74.32 for Wolff, 59.24 and 51.46 for Metropolis. All four reruns cleared the ESS and hot/cold checks. Across eight observables, the largest change from the first run was 2.30 combined standard errors for absolute magnetization per site at L = 64 with Wolff.
- C04 follows the [per-family matrix](PERCOLATION.md) and [v3 audit](../docs/reviews/2026-10-30-v3-final-audit.md). Two-layer cascades remain Experimental. The correlated exponent, latent heat and large-scale aging studies retain their original exploratory scope.

### C05–C08 targeted validation (2026-12-26)

Run `cargo test --release -p cmc-rs --all-features --test suite -- checkpoint_grid:: percolation_attack:: achlioptas_process:: gibbs:: anisotropic:: spin_glass:: transition:: --show-output` for 44 checks including two new C04 grid tests and 18 existing process regressions.

- C05 `particle::gibbs::GibbsEnsemble` passed seven tests including a four-particle ideal gas at fixed total volume 10, restricted by minimum-image geometry to `0.2 ≤ V₁/V ≤ 0.8`. The independent reference integrates the conditional binomial law over that interval. Transfer and log-volume moves have forward/reverse checks.
- C06 `lattice::anisotropic` uses local Metropolis updates. The q = 5 and 6 four-site rings cover 1,921 configurations. The classical XXZ Hamiltonian uses `+D Sz²`. Across nine sampled moments for the rings, isotropic dimer and single-ion limit, the largest error was 0.89 block standard errors (64 blocks of 512 sweeps after 512 warmup sweeps).
- C07 `lattice::spin_glass` uses two independent ladders on one signed triangle with J = 0.75, β = 0, 0.3, 0.8, 1.4. After 400 warmup sweeps, 200 blocks of 100 sweeps gave a maximum error of 1.55 block standard errors across energy and squared overlap. Each overlap-bin frequency matched the enumerated probability within 0.02. Tests also cover exchanges, round trips and the separation of thermal and disorder variance.
- C08 `generalized::transition` estimates relative log densities. The transition estimator integrates reciprocal ratios on a maximum spanning tree, omitting redundant cycles. On the six-site ring at held-out β = 0.43, eight frozen Wang–Landau walks gave heat-capacity RMSE 0.01257 for transition counts and 0.03191 for the Wang–Landau DOS. Eight independent WHAM fits to Metropolis histograms at β = 0.10, 0.32, 0.68 (8,192 observations per temperature) gave RMSE 0.01464 for energy and 0.00734 for total heat capacity. Disconnected supports and failed convergence are explicit errors.

#### Gibbs coexistence at one temperature

[Vrabec et al., Comprehensive study of the vapour–liquid coexistence of the truncated and shifted Lennard–Jones fluid including planar and spherical interface properties, Table 1](https://doi.org/10.1080/00268970600556774) gives vapour and liquid densities 0.0483(8) and 0.6556(3) at T* = 0.91. The example uses potential shifting at 2.5σ without tail corrections, N = 152 and V = 760 in reduced units. It alternates the initial dense-box label with seed parity. One round translates every particle, tries 16 transfers and one log-volume-ratio move. Each JSON line retains the labelled boxes. The summary lists the lower and higher densities in that order.

| Seeds | Warmup | Measured per chain | Minimum ESS, vapour / liquid | Vapour mean ± SE | Liquid mean ± SE |
|---|---:|---:|---|---|---|
| 52000–52007 | 1024 | 4096 | 6.47 / 21.68 | 0.04986 ± 0.00270 | 0.65810 ± 0.00270 |
| 53000–53007 | 8192 | 65536 | 25.17 / 228.97 | 0.04987 ± 0.00081 | 0.65615 ± 0.00061 |
| 54000–54007 | 16384 | 196608 | 74.56 / 744.20 | 0.04904 ± 0.00043 | 0.65571 ± 0.00023 |

Run `cargo run --release -p cmc-rs --all-features --example gibbs_lj -- 54000 16384 196608` once per seed. Every row uses eight fresh chains and between-chain standard errors. Only the last row cleared the minimum ESS of 32 in each chain and phase. Combining the reported reference uncertainty and sampling SE in quadrature gives differences of 0.81 and 0.28 combined errors. Differences between the two initial label groups were 0.20 and 0.22 combined SE. No density-order reversals occurred in any measured chain. The comparison covers sorted densities at one temperature. Label mixing and the full coexistence curve remain open.

### Additional checks (2026-12-26, round 3)

- C02 `postprocess::WithEnergyMoments` wraps an observable set. Use `take_batch` on each chain, merge `EnergyMoments` across disjoint batches, then call `specific_heat(beta, n_sites)`. The reference sequence with three ones and seven zeros gives 0.105 for β = 2, N = 8, including shifts by ±2³⁰. The existing `Results` path retains the original raw moments. The scheduler does not collect the optional batches automatically.
- C04 `hypergraph::` checks seven summary fields for 1,160 masks against independent bipartite traversal. With `allocation-probe`, a fixed 64-vertex graph used the same number of allocations for one and 4,096 identical hyperedges. `performance_bench -- hypergraph --quick` measured 69.86 µs for a 4,096-vertex chain of triples on this host. The two-layer cascade and the piecewise-constant contact process have separate replay checks.
- C07 `spin_glass_3d L 512 32 128 218:9001 219:9002 220:9003 221:9004 222:9005 223:9006 224:9007 225:9008` produced byte-identical JSONL across two runs for each L. With 13 inverse temperatures from 0 to 1.2, per-replica round trips ranged from 11 to 31 at L = 3 and from 3 to 15 at L = 4. Minimum adjacent exchange fractions were 0.494 and 0.312. At β = 1.2, mean q² was 0.61434 (thermal SE 0.00252, disorder SE 0.06462) and 0.55528 (0.00226, 0.04706), respectively.
- C08 `multi_histogram_bootstrap` independently resamples complete blocks within each input trace, fits WHAM again for every draw and propagates errors to energy and total heat capacity. A six-site ring test uses 64 draws and block length 128. It compares the resulting standard errors with a two-pass calculation from independently reconstructed histograms. A failed fit terminates the estimate.

#### Gibbs temperature and size checks

`gibbs_lj SEED WARMUP STEPS [T [N [TRIALS]]]` keeps the original defaults 0.91, 152 and 1. Each row uses eight consecutive seeds and mean density 0.2. The initial 65,536-step runs (first seeds 55000, 55100, 55200) had 1, 6 and 3 vapour chains below ESS 32. Fresh chains used 16,384 warmup sweeps. All passed ESS and initial-label checks. The largest initial-label difference was 2.73 combined SE.

| First seed | T* | N | Steps | Minimum ESS, vapour / liquid | Vapour mean ± SE | Liquid mean ± SE |
|---|---:|---:|---:|---|---|---|
| 56000 | 0.85 | 152 | 196608 | 72.89 / 1035.66 | 0.030076 ± 0.000297 | 0.698109 ± 0.000140 |
| 56100 | 0.97 | 152 | 262144 | 78.80 / 733.30 | 0.077397 ± 0.000532 | 0.603677 ± 0.000487 |
| 56200 | 0.91 | 280 | 262144 | 61.88 / 977.33 | 0.048838 ± 0.000533 | 0.656617 ± 0.000235 |

At T* = 0.91 the N = 280 and N = 152 estimates differ by −0.29 and +2.78 combined SE for vapour and liquid. All three temperatures report sorted densities. The runs showed no reversals of the density ordering. The T* = 0.85 and 0.97 points are internal checks.

`attempt_biased_transfer` includes the original donor position in the reverse Rosenbluth sum. A two-particle square barrier test checks conditional close-pair occupation and both transition rates. One trial reproduced all 4,096 original measurement rows for seed 52000. The T* = 0.85 pilot (57000–57007 vs 57100–57107, 8,192 warmup and 65,536 measurement sweeps) had two single-trial vapour chains below ESS 32. Four trials raised the acceptance fraction from 0.00682 to 0.02274. Timings use summed ESS divided by summed measurement time on a shared host.

The follow-up used new seeds, 16,384 warmup sweeps and 196,608 measurements per chain. All 3,145,728 labelled rows passed independent checks of particle counts, volumes, densities, sweep indices and phase ordering. Neither group had a density-order reversal. The differences in sorted means were 1.75 and 0.49 combined SE. The ratios of four-trial to one-trial ESS/s were 1.95 for vapour and 1.00 for liquid. The default remains one trial.

| Trials | Seeds | Transfer acceptance | Minimum ESS, vapour / liquid | ESS/s, vapour / liquid | Vapour mean ± SE | Liquid mean ± SE |
|---|---|---:|---|---|---|---|
| 1 | 58000–58007 | 0.6746% | 42.78 / 966.50 | 0.497 / 6.521 | 0.030109 ± 0.000180 | 0.698348 ± 0.000081 |
| 4 | 58100–58107 | 2.2783% | 215.11 / 1279.54 | 0.968 / 6.549 | 0.029751 ± 0.000098 | 0.698248 ± 0.000188 |

### Scheduler, resampling and size checks (2026-12-26, round 4)

`postprocess::EnergyMomentsMC` collects total energy only in `measure`. Retrieve the chain using `run_controlled_with_state` and call `specific_heat_per_site()` at fixed β. The Ising regression compares 259 measurements in bins of 16 (three in the last bin) with two-pass statistics from spins for shifts 0 and ±2⁴⁰ and warmup lengths 0 and 31. The original five observables retain their means and bin counts. Runs that discard the chain still return the original `Results`.

For the correlated percolation check at a=1.5, the public `bootstrap` routine divided the resampled standard deviation by √200 a second time. L=16 gave 0.00507906 instead of 0.07182870. Shifting a second statistic by 2⁴⁰ gave zero instead of 1.31890766. Scaling, centering and the B−1 divisor restore both results. The 2.5% and 97.5% endpoints now use the documented nearest ranks. A fresh mask analysis for 64 replicas on 41 probabilities matched the C2 susceptibility at every point, with peak position / bootstrap SD of 0.46470924 / 0.07182870 at L=16 and 0.50057014 / 0.01270835 at L=32. The v2 ladder already used a separate standard deviation calculation.

`TransitionMatrix::estimate_dos_weighted` uses all reciprocal transitions, weighted by the inverse sum of reciprocal counts. An inconsistent triangle has an analytic solution. A 16,384-leaf star checks sparse storage and convergence. The original tree estimator remains available. For the six-site ring, `wham_bootstrap_holdout_coverage_on_six_site_ring` used 128 independent experiments with seeds 8100000 + 4r + [0,1,2,3], β=0.10/0.32/0.68, 8,192 samples per temperature, blocks of 64, 256 refits and holdout β=0.43. Normal 95% intervals covered the exact mean energy 122/128 times and total heat capacity 118/128 times. Both 99% Wilson intervals contained 0.95 (energy 0.878829–0.982760, heat capacity 0.837986–0.964184).

For `spin_glass_3d L 4096 32 512`, disorder and thermal seeds were 70000+100L+i and 80000+100L+i for i=0,…,15. Two independent ladders used β=0 to 1.2 in steps of 0.05. Diagnostics include warmup. Duplicate runs at each size produced identical 41-line files. Each size had 800 walkers. The screening criteria were at least one round trip per walker and minimum exchange rate 0.1.

| L | Round trips | Minimum exchange rate | Mean q² at β=1.2 | Thermal SE | Disorder SE |
|---|---|---:|---:|---:|---:|
| 5 | 6–25 | 0.47529 | 0.475312 | 0.001824 | 0.031260 |
| 6 | 3–19 | 0.35186 | 0.429877 | 0.001857 | 0.033102 |

#### Density ordering and label mixing

Each condition used eight consecutive seeds, 16,384 warmup sweeps, four transfer candidates and mean density 0.2. The first 80 chains took 22,763 summed wall seconds on a shared host. All 11,272,192 rows passed independent checks of particle and volume conservation, density, sweep index, sorted averages, label occupancies, longest runs and reversals. Ties are counted separately and omitted from label runs. Standard errors use independent chain means. The minimum ESS requirement is 32 for each ordered density in every chain.

| Seed | T* | N | Steps per chain | Lower density ± SE | Higher density ± SE | Min ESS low / high | Reversals | Chains with reversals |
|---|---:|---:|---:|---|---|---|---:|---:|
| 61100 | 0.79 | 152 | 196608 | 0.017747 ± 0.000125 | 0.736103 ± 0.000131 | 166.50 / 1489.48 | 0 | 0 |
| 61900 | 0.82 | 152 | 196608 | 0.023388 ± 0.000116 | 0.717884 ± 0.000217 | 205.21 / 1386.53 | 0 | 0 |
| 61300 | 0.88 | 152 | 131072 | 0.038846 ± 0.000281 | 0.677645 ± 0.000195 | 71.89 / 608.10 | 0 | 0 |
| 61000 | 0.91 | 407 | 196608 | 0.048893 ± 0.000344 | 0.656681 ± 0.000180 | 66.86 / 703.47 | 0 | 0 |
| 61400 | 0.94 | 152 | 131072 | 0.061725 ± 0.000644 | 0.631936 ± 0.000501 | 113.57 / 448.29 | 0 | 0 |
| 61500 | 1.00 | 152 | 131072 | 0.093583 ± 0.000564 | 0.558885 ± 0.002521 | 89.04 / 61.92 | 259 | 7 |
| 61600 | 1.03 | 152 | 131072 | 0.117972 ± 0.000565 | 0.451772 ± 0.003647 | 252.38 / 51.69 | 7535 | 8 |
| 61700 | 1.06 | 152 | 131072 | 0.145762 ± 0.000386 | 0.305344 ± 0.001178 | 665.47 / 138.01 | 32222 | 8 |
| 61800 | 1.09 | 152 | 131072 | 0.159234 ± 0.000220 | 0.255039 ± 0.000489 | 1851.43 / 498.71 | 52187 | 8 |
| 61200 | 1.30 | 152 | 32768 | 0.177559 ± 0.000171 | 0.222804 ± 0.000134 | 1088.44 / 1093.20 | 28784 | 8 |

At T*=1.03 all chains reversed, yet box 0 held the larger density for 18.4%–77.8% of measurements across chains. At T*=1.30 that range narrowed to 48.9%–53.9%. Even this high-temperature control has different sorted means. Use these as finite-size order statistics near and above the transition. Low-temperature chains retain the initial label. The maximum difference between the two initial orientations among the first ten conditions was 1.60 combined SE.

#### Matched size comparison at T*=0.91

All three sizes used four candidates and the same run length (16,384 warmup and 196,608 measured sweeps). Seed 61000 and its seven successors are the N=407 group above. Two additional groups brought the round to 96 chains, 14,417,920 independently checked measurements, and 30,715 summed wall seconds. All 192 density series had ESS ≥ 51.68. The initial orientation contrast is the difference of the two four-chain means divided by their combined standard error. Positive values indicate larger ordered densities in the group that started with box 0 dense.

| First seed | N | Lower density ± SE | Higher density ± SE | Min ESS low / high | Initial orientation contrast low / high |
|---|---:|---|---|---|---|
| 62000 | 152 | 0.048545 ± 0.000293 | 0.655666 ± 0.000364 | 202.79 / 1124.32 | 2.74 / 2.79 |
| 62100 | 280 | 0.048746 ± 0.000165 | 0.656745 ± 0.000134 | 101.68 / 709.59 | −0.39 / 0.08 |
| 61000 | 407 | 0.048893 ± 0.000344 | 0.656681 ± 0.000180 | 66.86 / 703.47 | 0.92 / 1.10 |

No chain reversed at this temperature. The N=280 and 407 higher densities exceeded N=152 by 2.78 and 2.50 combined SE, respectively. The N=407 minus N=280 contrast was −0.28 SE. The initial orientation differences at N=152 and the 2.38 paired SE rise in the N=280 higher density between run halves warrant further replication. A thermodynamic extrapolation remains open.

#### Engineering checks

The third round passed 977 Release tests including ignored cases and 927 default tests with 22 ignored. Round 4 passed 994 Release and 938 default tests with 23 ignored in the default configuration. The full runs started before the final bounded-draw change. Subsequent checks covered 113 focused Release tests, 21 default tests and 24 tests without default features. `AchlioptasProcessMC::try_run_with_draw` accepts an explicit budget including null steps. `with_candidate_draw` exposes a Carlo model that reports a terminal error and suppresses partial measurements on exhaustion. Format, all-feature Release Clippy with warnings denied, and the minimal all-target build passed. Logs are in `target/cmc-1226-r4/`.

### Independent chains and correlated observations (2026-12-26, round 5)

`EnergyMomentsMC::energy_chain_record` snapshots a chain without draining its accumulator. Version 1 JSON uses unsigned 64-bit integers for the floating point bit patterns. `EnergyChainSummary::from_records` weights the pooled moments by measurement count and estimates uncertainty with a delete-group jackknife, deleting one chain at a time. The test uses three Carlo chains, a two-pass calculation from all original energies and shifts of ±2⁴⁰. Distinct IDs, identical β and equal site counts are checked. The caller supplies independent chains with the same Hamiltonian and energy origin. Unequal lengths assume comparable information per sweep.

`generalized::transition::windowed_multi_histogram` restricts each partition sum and denominator to its allowed bins. The regression uses three overlapping hard windows and distinguishes an unsampled allowed bin from a forbidden bin. Runs need a connected graph of observed overlaps.

The six-site ring test used 128 independent experiments, 6,144 warmup proposals and 8,192 consecutive single-spin proposals per temperature, including rejected moves. For each experiment the same observations at β=0.10, 0.32 and 0.68 were resampled 256 times per block length. The holdout β was 0.43. Seeds were 9100000 + 6r + [0,…,5]. The prespecified criterion for block length 128 required each 99% Wilson interval for the coverage rate to contain 0.95. Both passed. Shorter blocks were controls.

| Proposals per block | Energy hits / 128 | Heat capacity hits / 128 | Mean SE of energy | Mean SE of heat capacity |
|---:|---:|---:|---:|---:|
| 1 | 60 | 65 | 0.015713 | 0.008195 |
| 8 | 101 | 106 | 0.032914 | 0.014577 |
| 128 | 122 | 124 | 0.048859 | 0.020482 |

The point estimates were identical across block lengths. RMSE was 0.049058 for energy and 0.020496 for heat capacity.

For correlated site percolation with a=1.5, `correlated_static_peaks_and_size_cut_stability` rebuilt static masks at 57 probabilities for L=32, 64, 128 and 256, with 128 realizations per size and 200 bootstrap resamples. The fit fixed ν=4/3. Including L=32 gave p_c=0.5378031 ± 0.0073484 and χ²/dof=1.1993. Omitting L=32 gave 0.5459056 ± 0.0112194 and χ²/dof=1.2387. Both estimates were within 0.02 of the reference 0.54299. The shift of 0.0081025 passed the 0.015 stability check. The larger calibration retains its own tighter criteria.

#### Sensitivity to system size

At T*=0.91 the matched round 4 data were fitted to ρ(N)=ρ∞+b/N by inverse variance weighting. The conditional intercepts were 0.049032 ± 0.000415 and 0.657411 ± 0.000352 for the lower and higher densities. The respective χ² values were 0.030 and 2.544 with one degree of freedom. Omitting N=152, 280 and 407 in turn gave lower intercepts 0.049218, 0.049100 and 0.048983, and higher intercepts 0.656540, 0.657286 and 0.658027. The spread across these fits exceeds the formal error of the higher intercept. These figures describe sensitivity to a linear 1/N assumption.

#### Paired initial conditions at T*=0.91

`gibbs_lj SEED 16384 131072 0.91 152 4 DENSE_BOX DENSITY` crossed the two initial orientations with dense-box densities 0.625 and 0.42 at fixed initial counts 125 and 27 and total volume 760. Omitting the two new arguments preserves the seed-parity convention and density 0.625. For seeds 62000 and 62001 the first 512 measured rows reproduced round 4 exactly. The two batches used seeds 63000–63015 and 63100–63115. The second batch was added after seeing the first orientation contrast. Each seed defines one independent group of four trajectories. The estimates average contrasts over the other factor before computing the standard error across seeds.

All 16,777,216 measured rows from 128 trajectories passed independent checks of particle and volume conservation, density, label counts, longest residence, reversals and summary means. Minimum ESS was 55.28 per series. Summed elapsed time was 31,142 seconds on the shared host. All trajectories retained their initial density order. `randomized_boxes` samples an equally weighted permutation for observations with a separate RNG. A separate replay test checks that the original physical trajectory remains identical. Random permutations do not enter reversal counts.

| Contrast | Lower density, batch 1 / 2 in SE | Higher density, batch 1 / 2 in SE | Pooled lower difference ± SE | Pooled higher difference ± SE |
|---|---|---|---|---|
| Dense box 0 minus 1 | 2.46 / −1.63 | 0.48 / −1.18 | 0.000061 ± 0.000207 | −0.000117 ± 0.000198 |
| Initial density 0.625 minus 0.42 | 1.60 / 2.58 | 1.12 / 0.37 | 0.000479 ± 0.000166 | 0.000239 ± 0.000223 |

Pooled ordered densities were 0.048269 ± 0.000098 and 0.655206 ± 0.000115. The lower-density contrast between initial densities was 2.88 paired SE, below the prespecified 3 SE repeat threshold. Both batches agreed on its sign. Longer thermalization at the same paired seeds is the next check for initial-state dependence.

#### Overlap distributions and round trips

Each realization used 4,096 warmup sweeps, two ladders and 512 sweeps per measurement block. For i=0,…,63 the disorder seed was 91000+100L+i and the thermal seed was 101000+100L+i. L=6 used 32 blocks and 25 equally spaced β values from 0 to 1.2. L=8 used 64 blocks and 37 values over the same range. At every temperature the histogram of agreeing spins m had L³+1 bins. Its sum matched the number of measured sweeps and the second moment of q=2m/L³−1 matched the block estimate to 10⁻¹². Pairwise pooled histograms were checked bin by bin. The averages below give equal weight to each disorder realization, retaining all initial runs.

| L | Walkers | Round trips | Minimum adjacent acceptance | Mean q² at β=1.2 | Thermal SE | Disorder SE | Mean absolute q | Probability of −0.2 ≤ q ≤ 0.2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 3200 | 2–16 | 0.35488 | 0.447344 | 0.000864 | 0.018053 | 0.622352 ± 0.016642 | 0.094011 ± 0.013776 |
| 8 | 4736 | 0–10 | 0.34728 | 0.400240 | 0.000598 | 0.016582 | 0.590157 ± 0.016113 | 0.089664 ± 0.013844 |

At β=0 the exact second moment is 1/L³ for independent spins. Measured values 0.00463658 and 0.00195600 differed by 1.10 and 1.45 between-realization SE. The minimum exchange rate target was 0.1. The round-trip criterion includes warmup and requires at least one return by every walker. Five L=8 walkers missed it, one each in disorder samples 91801, 91805, 91845, 91848 and 91859. The follow-up used the same seeds with 160 measurement blocks for each of these samples and its adjacent control. The longer runs share the shorter runs' prefixes and carry no additional disorder weight. The five previously stalled walkers completed 6, 8, 10, 7 and 5 round trips respectively. All 740 walkers in the extended runs made 5–22 trips, with minimum adjacent acceptance 0.35045. The 370 temperature histograms each contained 81,920 observations and reproduced the corresponding second moments to 10⁻¹².

#### Engineering checks for round 5

The all-feature Release run including ignored cases passed 303 module, 698 integration and 9 documentation tests (1,010 total). The default run passed 292, 651 and 8 respectively (951 total), with 24 integration tests and one documentation test ignored. Both exited successfully. The focused run passed 80 integration tests. With default features disabled, all targets compiled and 78 selected integration tests passed with two ignored. Formatting, all-target all-feature Release Clippy with warnings denied and `git diff --check` passed. Local evidence is in `target/cmc-1226-r5/` under `release-all.log`, `default.log`, `focus2.log`, `minimal-tests.log`, `paired-audit.log`, `replicate-audit.log` and the corresponding raw trajectories.

### Chain recovery, replica exchange and finite systems (2026-12-26, round 6)

Local evidence lives under `target/cmc-1226-r6/`. `python3 -B CMC.rs/examples/gibbs_audit.py BATCH` reads the compressed data from the workspace root. The `baseline`, `long`, `pt` and `size` reports reproduced byte for byte. The audit exits with status 1 after publishing the `size` report because one chain missed the ESS criterion. Throughout this section uncertainties on averages refer to independent seeds, with one contribution per seed.

#### C02 and C08

`EnergyChainSegment::restore` reconstructs contiguous observation prefixes by chain ID across task boundaries. Tests exercise interleaved records, gaps, overlaps, duplicates, parameter mismatches and energy shifts of ±2⁴⁰. The restored state contains central moments. Resuming physical updates requires separate simulation and RNG state. `EnergyChainSummary::equal_chain_weight` assigns mass 1/K to each chain, includes between-chain variation and deletes a whole chain for each jackknife replicate. `from_records` retains sample weighting. Both methods require independent chains sampling the same equilibrium distribution with a common energy origin.

`wham_block_diagnostics` checks energy, squared centered energy and every visited bin indicator per temperature. `multi_histogram_bootstrap_auto` chooses the smallest divisor of the trace length at least ceil(16 τmax) that retains at least 16 blocks. Impossible partitions produce per-run diagnostics. Each of 128 independent six-site ring experiments used 6,144 burn-in moves, 8,192 observations at each of β = 0.10, 0.32, 0.68, and 256 bootstrap fits for the held-out β = 0.43. The seeds start at 12,800,000 + 4r for experiment r. Selected block lengths were 32 in all 128 runs at the first temperature, 64/128 in 127/1 at the second, and 128/256 in 23/105 at the third. Both energy and heat capacity intervals covered the exact result 117/128 times (91.41%). The 99% Wilson interval [82.82%, 95.91%] includes the nominal 95%. The measured coverage applies to this stationary-chain calibration. See `focus2.log` and `wham_auto_correlated_ring_coverage`.

#### C04 network and critical-point checks

The [network definitions](PERCOLATION.md#network-observables-and-replay-c04-2026-12-26) specify the ordered and global observables. Independent four-vertex enumeration covers 65,536 layer/mask combinations. A 64-sweep replay checks the exact activity masks, iteration counts, initial counts and subsequent random draw. Invalid CSR layers and allocation failure just below the capacity bound now yield typed errors. Duplicate configuration keys, including escaped equivalents, are rejected before JSON value conversion. The regression logs are `reserve-before.log`, `reserve-after.log`, `duplicate-before.log` and `duplicate-after.log`.

`anchors.log` records three-layer Poisson and shared-pair triple brackets at two sizes each. `farey_triangle_percolation_matches_root_edge_branching` enumerates generations 1–3 at five probabilities. The correlated-field shift fit passed its synthetic calibration. For a = 1.5 all three free fits at Lmin = 8, 16 and 32 ended at the upper search bound ν = 6. The fitted threshold span 0.0432315 exceeded 0.015. These data leave ν unresolved. The previous fixed-ν comparison remains conditional on ν = 4/3.

#### C05 two-box mixing and size dependence

At T* = 0.91, N = 152, the same 128 trajectories from round 5 were split into two 65,536-sweep windows. The initial density contrast for the lower density was 3.01 SE early and 0.76 SE late. The paired change was −1.41 SE. Independent seeds 64100–64115 used 81,920 warmup and 131,072 measured sweeps, four candidates, both box orientations and both initial densities (0.625 and 0.42). The 8,388,608 measurements gave 0.048360 ± 0.000158 and 0.655287 ± 0.000144. Initial density contrasts were 1.06 and 0.37 SE. Minimum ESS values were 49.05 and 498.54. None of the 64 trajectories reversed the density ordering. Summed elapsed time was 17,163 s.

`gibbs_lj --temper SEED 16384 65536 0.91 152 4 BOX 0.625 0.94,0.97,1.00,1.03,1.06,1.10` used seeds 64200–64207 and BOX = SEED mod 2. The eight ladders took 5,125 summed seconds. Minimum adjacent acceptance was 0.31960. All 56 walkers made 11–27 cold–hot–cold trips including warmup. During measurement there were 47,511 changes of density ordering along walkers across all temperatures. The cold slot changed walker 102,525 times. All 45,798 cold-slot label changes coincided with a walker change. The fraction of measurements with box 0 denser was 0.4302 ± 0.0698. The sorted cold densities were 0.048703 ± 0.000314 and 0.655458 ± 0.000501 with minimum ESS 146.79 and 803.90. A separate two-particle barrier test checks the analytically integrated equilibrium probabilities and exchange rate.

For N = 637, seeds 64000–64007 used 16,384 warmup and 196,608 measured sweeps with four candidates at T* = 0.91. All 1,572,864 measurements passed the trajectory checks. No reversal occurred. The eight chains took 21,705 summed seconds. Mean densities were 0.048395 ± 0.000194 and 0.656273 ± 0.000193. Seed 64003 had lower-density ESS 20.30, below 32. The minimum higher-density ESS was 556.64. The exploratory 1/N fit keeps all eight seeds and the three matched sizes from round 4.

| Density | Intercept ± nominal SE | χ² for 2 degrees of freedom | Range after omitting one size |
|---|---:|---:|---:|
| Lower | 0.048518 ± 0.000248 | 2.404 | 0.048191–0.049032 |
| Higher | 0.656714 ± 0.000245 | 10.100 | 0.656032–0.657411 |

The higher-density fit is sensitive to the size range. Its nominal SE omits finite-size model uncertainty.

`gibbs_audit.py BATCH --check-ess` reconstructs the two ordered density traces and computes autocovariances by zero-padded FFT, independently of the direct Rust lag sums. It applies the same initial-positive pairing from lags (0,1) onward. All 416 estimates from 208 chains agreed to relative tolerance 10⁻⁹. For seed 64003 the spectral lower-density ESS was 20.3033545456985. The four `*-spectral.json` files retain these estimates. The original summary fields were unchanged.

An independent N = 637 retest used seed 64013, initial dense box 1 at density 0.625, 16,384 warmup and 262,144 measured sweeps. `gibbs_audit.py retest --check-ess` verified all measurements and both ESS estimates (106.72 and 682.91). The means were 0.048897 and 0.655788, with zero reversals in 3,585 s. The two half-run means were 0.048415 and 0.049380 for the lower density and 0.656363 and 0.655214 for the higher density. This single trajectory is separate from the matched-budget fit and has no between-chain SE.

#### C07 cubic spin glass

`spin_glass_3d --cubic L 8192 BLOCKS 512 D:T ...` measures three axial minimum-wavevector modes and the fourth overlap moment. `python3 -B CMC.rs/examples/spin_glass_audit.py FILE ...` recomputes moments from overlap histograms and checks the exchange counts. Binder and ξ/L use ratios of disorder averages, with one whole disorder sample deleted per jackknife estimate. The unit-coupling heat-bath table preserves the generic sweep order and RNG stream. The reference and optimized example produced identical 51-line output in the timing check (7.50 s and 1.01 s on the shared host).

The first 16 samples per size used 32, 64 and 96 blocks respectively. At L = 6 all 800 walkers made at least three trips. Two of 1,184 walkers at L = 8 missed the criterion. At 160 blocks these two made 4 and 10 trips. At L = 10, 40 of 1,568 walkers in 13 samples missed it. Extending all 16 to 256 blocks gave 2–15 trips per walker, with 2–8 for the originally stalled walkers. At β = 1.2 the paired change in q² was 0.003752 ± 0.002530 at L = 10. Each extended run shares the shorter prefix and contributes once at its final budget.

The expanded run used disorder seeds 130000 + 1000L + i with i starting at 0 and thermal seeds 30000 higher. The grid spacing was 1/20, 1/30 and 1/40 for L = 6, 8 and 10. The first three rows below use 128, 128 and 64 disorder samples. At β = 0 the deviations of q² from 1/L³ were +1.33, +1.35 and +0.28 between-sample SE. Those of S(kmin) from 1 were +0.89, −0.93 and +1.24 SE. The table reports moments at β = 1.2 and mixing across the full temperature grid.

| L | Samples | Blocks | Walkers | Trips | Min acceptance | q² ± SE | Binder ± SE | ξ/L ± SE |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 6 | 128 | 64 | 6400 | 7–30 | 0.35728 | 0.44965 ± 0.01211 | 0.84054 ± 0.01129 | 0.87250 ± 0.02995 |
| 8 | 128 | 160 | 9472 | 3–24 | 0.34783 | 0.42054 ± 0.01185 | 0.84691 ± 0.01233 | 0.91651 ± 0.03460 |
| 10 | 64 | 256 | 6272 | 1–16 | 0.32771 | 0.37051 ± 0.01457 | 0.83586 ± 0.01727 | 0.88963 ± 0.04296 |

`python3 -B CMC.rs/examples/spin_glass_audit.py --round-six target/cmc-1226-r6` checks all seed and budget assignments and reproduces `crossings.json`. At the six common β points from 0.7 to 1.2 in increments of 0.1, the sole linear crossing was ξ/L at β = 0.700913 for L = 6 and 8. The difference there at β = 0.7 was only 0.008 combined SE. Each of 2,000 bootstrap replicates (seed 20261226) resampled whole disorder realizations independently at each size, preserving temperature correlations. Results below count replicates by number of intersections. The percentile range in the JSON file is conditional on a unique intersection.

| L | Observable | No crossing | One | Multiple |
|---|---|---:|---:|---:|
| 6, 8 | Binder | 1283 | 525 | 192 |
| 6, 8 | ξ/L | 1205 | 699 | 96 |
| 8, 10 | Binder | 1391 | 588 | 21 |
| 8, 10 | ξ/L | 1365 | 616 | 19 |

#### C07 equal sample counts

Adding independent L = 10 disorder seeds 140064–140127 at 256 blocks brought all sizes to 128 samples. The full L = 10 sample includes the first 64 once. The new half alone gave q² = 0.37540 ± 0.01550 at β = 1.2. For all 128, q² = 0.37295 ± 0.01060, Binder = 0.83244 ± 0.01252 and ξ/L = 0.88862 ± 0.03070. At β = 0, q² and S(kmin) were +1.39 and +1.00 SE from the exact values. The 12,544 L = 10 walkers made 1–16 trips and the minimum adjacent acceptance was 0.32754. In total all 28,416 walkers across 384 samples met the one-trip criterion.

Adding `--balanced` to the `--round-six` command uses all 128 L = 10 samples. The extra 64 bootstrap draws per replicate use seed 20261227 to keep the L = 6 and 8 draws identical. The counts for L = 6 versus 8 reproduced exactly. For L = 8 versus 10 there was no intersection in either full-sample curve pair. The no/single/multiple counts were 1579/410/11 for Binder and 1430/556/14 for ξ/L. All 2,000 replicates were finite. The data give no stable critical crossing on this grid. See `balanced-10.json` and `crossings-balanced.json`.

#### Engineering checks for round 6

The all-feature Release run including ignored tests passed 304 module, 734 integration and 10 documentation tests (1,048 total). The default run passed 293, 678 and 9 (980 total), with 28 integration tests and one documentation test ignored. The integration suites took 742.62 s and 527.43 s respectively. `release-complete.log`, `default-complete.log` and `minimal-complete.log` cover both runs and the no-default-features all-target check. The temporal-only run passed 29 selected tests. Both development and Release all-feature, all-target Clippy checks passed with warnings denied. Formatting and patch whitespace checks passed. `cargo bench --locked -p cmc-rs --bench performance_bench` measured eight cases in `performance.log`, including the 4,096-vertex hypergraph case at 85.18 μs. The timings describe this shared host.

After those full runs, the near-capacity allocation-failure test in `tests/physics/multilayer.rs` was updated to bypass allocation counting for that assertion. The typed-error check still runs. All eight multilayer tests passed again in default, all-feature debug and all-feature Release configurations. Both Clippy profiles passed again. See `multilayer-{default,debug-all,release-all}.log` and `lint-latest*.log`.

### Production checks for the December extensions (round 7)

The criteria in `../MATURITY_ASSESSMENT.md` apply to each model and estimator separately. The original 19 solver ratings above and below this section have their own evidence. This round uses `target/cmc-1226-r7/` for local logs. `focus4.log` covers 9 module and 163 integration checks after the numerical review. The following domains describe what the comparison tests exercise.

| Area | Independent reference and invariants | Scope and rejection behavior |
|---|---|---|
| C01 statistical efficiency | `statistical_regression` computes lag sums with integer arithmetic for all 8,188 binary traces of lengths 2 through 12 at three scales. A three-valued length-10 trace has τ = 0.6 across changes of origin and units. The AR(1) calibration and round 6 Fourier comparison provide longer-chain controls. | For reversible stationary chains use the checked API. It rejects short, constant or nonfinite series and invalid elapsed times. The first nonpositive Geyer pair stops the sum. A pair within eight machine epsilons of the lag-zero sum in absolute ratio counts as zero. |
| C02 central moments | `heterogeneous_ring_chain_coverage_and_iid_rejection` compares heat bath and lazy Wolff sampling of an eight-site ring at β = 0.4 with the domain-wall degeneracies. Each of 128 trials uses 64 independent chains from two starts. Mean energy, variance and specific heat intervals each cover 123 times. The independent-observation negative control covers 91 times. | The chain is the independent unit. Use equal chain weights for the tested heterogeneous design. The sample-weighted estimator assumes comparable information per observation. Version 1 cannot verify a subnormal nonzero M₂ history beyond two observations and rejects such persisted states. Recovery concerns statistics only. |
| C03 Ising cost | `cargo test --release -p cmc-rs --all-features --example ising_efficiency` compares Metropolis, Wolff and Swendsen–Wang with independent bit-row enumeration for E/V, absolute M/V and (E/V)² on 4×4 at β = 0.4, using 16 chains per kernel. `calibrate 4096` gave 18 estimates, maximum deviation 2.2161 chain SE, minimum ESS 799.49 and zero review flags. | The single-run CLI rejects β = 0 for permutation Metropolis. Each sweep would flip every spin, conserving energy and absolute magnetization. Target cost extrapolation assumes stationary variance and autocorrelation. |
| C04 percolation | See the [network and process checks](PERCOLATION.md). `bootstrap_retains_small_residuals_after_cancellation` recovers 1/3 from three permutations of 10¹⁶, −10¹⁶ and 1. The translated spread and nearest-rank tests remain in place. | Bootstrap the independent realizations. The correlated-field free exponent and the spin-glass crossing remain unresolved as documented in round 6. |
| C05 two-box Gibbs | `barrier_gibbs_matches_iid_and_integrals_from_each_sector` uses 200,000 independent rejection draws and three 100,000-sweep chains starting at particle numbers 0, 1 and 2. The four exact targets are 0.1, 0.55, 1/3 and 1/6. Separate tests cover translation, biased insertion, volume Jacobian, temperature exchange, six joint sectors and energy-cache recovery after extreme drops. | Single species and a common Hamiltonian. Positive transfer counts are required for particle-number mixing. Temperature round trips with zero transfers only diagnose exchange. Retain the failed ESS observation and the four-size extrapolation sensitivity in round 6. |
| C06 Clock and classical XXZ | Clock four-site enumeration and an independent Gibbs chain cover q = 5, 6. The q = 2 infinite-temperature test visits all 16 states. The XXZ anisotropic dimer uses a spherical moment expansion and independent rejection sampling. Compare E, E² and m² from ordered and random starts. Both models test individual Metropolis–Hastings moves. | The two-state Clock proposal now permits a self-transition. Its random stream changes. The XXZ convention is +D Sz². These tests cover finite-system equilibrium observables. |
| C07 Edwards–Anderson | A frustrated 2×2×2 cube uses 65,536 paired configurations, two Metropolis starts and parallel tempering at β = 0, 0.10 and 0.22. Check E, q², q⁴, minimum-wave-vector structure factor, heat-bath probabilities, exchange, sector access and walker identities. | The low-mode estimator rejects inconsistent spectral weight and treats cancellation within its amplitude roundoff budget as zero. Undefined correlation lengths remain absent. Use independent disorder samples in the jackknife. |
| C08 DOS and WHAM | Three independent two-state particles give degeneracies 1,3,3,1. Check mean energy, heat capacity and ground probability at held-out β = 0 and ln(3). A conditional-likelihood root solve checks WHAM. Round 7 reproduced both 117/128 automatic-block coverage counts. | Canonical weights remove both energy and log-DOS offsets. Nonrepresentable thermodynamic outputs and failed WHAM count reconstruction return errors. Sampled windows must overlap and chains must be equilibrated. Block diagnostics cannot identify missing sectors. |

#### Round 7 reproduction and release status

`cargo test --locked --release -p cmc-rs --all-features -- --include-ignored --test-threads=16` passed 308 module, 775 integration and 10 documentation tests (1,093 total). The default run passed 296, 710 and 9 (1,015 total) with 29 ignored. The temporal-only schedule suite passed all 16 tests. The minimal all-target build, both all-feature all-target Clippy profiles with warnings denied, `cargo fmt -p cmc-rs -- --check` and the two Ising example tests passed. See `release-final.log`, `default-final.log`, `temporal-final.log`, `minimal-final.log`, `lint-final.log`, `dev-lint-final.log`, `fmt-final.log` and `example-final.log`.

`gibbs_lj 63000 16384 512 0.91 152 4 0 0.625` reproduced all 512 measurement rows of the round 5 trajectory byte for byte. `spin_glass_3d --cubic 6 8192 32 512 136000:166000 136001:166001` reproduced both round 6 ladder records and all 50 overlap histograms. The independent `spin_glass_audit.py` check passed on the replay output.

The `percolation_allocations` benchmark passed its built-in allocation assertions. `percolation_network_io` completed 15 measurements across 16,384-edge, million-edge and multiplex million-edge cases. With 4,096 vertices and a million edges shared by two of three layers, the Criterion point estimates for text parse/write, JSON parse/write and main-layer CSR projection were 304.27/195.55 ms, 376.64/316.27 ms and 441.88 ms respectively. Timings are specific to the shared host. See `allocations.log` and `io-bench.log`.

These runs used the working-tree Carlo. In a clean dependency check with workspace members from `0e9333a` and the current CMC sources, both the custom Achlioptas draw and scheduled contact adapter failed to compile because the committed `MonteCarlo` trait lacks `check_runtime` (`isolated-final.log`, E0407). Release requires the trait hook and scheduler checks before recording progress and measurements. The isolated follow-up is recorded below.

### Round 8 runtime and inference checks

The isolated worktree used `0e9333a` plus CMC and six Carlo files containing the runtime changes. `cargo check --locked --offline -p cmc-rs --all-features --all-targets` passed. The original MPI worker retried a failed step until the 25-second timeout. The repaired worker propagates the failure to all ranks. A terminal sweep or measurement failure discards the run's measurement accumulators, including its earlier samples. Resume only from a valid full checkpoint. The scheduler also checks the model after the final phase hook.

The isolated CMC run passed 308 library, 776 integration and 10 documentation tests in Release with all features and ignored tests included. Default features passed 1,015 tests with 29 ignored. After the last scheduler change, 44 Release and 26 default CMC adapter tests passed. Carlo passed 365 Release checks plus its five MPI tests launched separately with two or four ranks. `target/cmc-1226-r8/` holds the logs, including `mpi-before.log`, `readback-before.log`, `finish-before.log`, `repair.log`, `carlo-verified.log`, `adapter-final.log` and `isolated-final.log`.

Run `python3 -B -m unittest discover -s CMC.rs/examples -p 'test_*audit.py'`. Nine cases run from source alone. Two additional cases replay the historical datasets. All eleven passed with those datasets available.

- `python3 -B CMC.rs/examples/gibbs_audit.py size` returns 1 for the round 6 observations. The screening criteria require each ESS ≥ 32, four-size χ² ≤ 5.99146 for two degrees of freedom and each leave-one-size-out shift ≤ 2 full-fit standard errors. The last criterion is an added sensitivity check. Seed 64003 has vapor ESS 20.303. Liquid χ² is 10.100 (p = 0.00641). The largest shifts are 2.073 and 2.847 standard errors.
- `python3 -B CMC.rs/examples/spin_glass_audit.py --round-six target/cmc-1226-r6 --balanced --strict` returns 1. Only 51/2,000 replicates have one crossing for both observables at both size pairs, below the required 95%. Conditional percentiles are used for consistency checks only.
- The correlated threshold fit returns `FitWindow` on singular transformed sizes. The three size cuts for the a = 1.5 free fit still hit ν = 6 and give a threshold span of 0.04323 against a limit of 0.015. No free exponent is reported as resolved.

### Round 9 independent samples

#### Correlated percolation at a = 1.5

`perc_shift` generates independent periodic Gaussian fields. Each field provides the largest periodic component on the original 111-point grid and the first horizontal crossing of an open square. The latter observable estimates the quantile at crossing probability 0.10. Both observables share the same fields. The first batch used 8,192 fields per side from 8 through 256, 4,096 at 512 and 1,536 at 1,024. After the first fit failed, the replication used three times these counts in independent streams. The pooled analysis includes both batches. A static traversal checked 48 fields at all grid points and above and below the crossing threshold.

The table gives ν and χ²/dof in order of increasing lower size cut (32, 64, 128) with maximum side 1,024. Each fit searched ν = 0.400 to 6.000 in steps of 0.001. The nominal 95% profiles must close within the scan, with χ²/dof ≤ 3 in each fit, Δν ≤ 0.5 and Δp_c ≤ 0.015 across the three cuts. The cuts share samples.

| Batch | Observable | ν | χ²/dof | Δν | Δp_c | Stable |
|---|---|---|---|---:|---:|---|
| Initial | Peak | 2.477 / 2.193 / 3.184 | 1.193 / 1.708 / 0.002 | 0.991 | 0.00833 | No |
| Initial | Crossing | 1.804 / 1.711 / 1.780 | 2.430 / 3.166 / 6.143 | 0.093 | 0.00207 | No |
| Replication | Peak | 2.251 / 2.212 / 2.181 | 0.025 / 0.024 / 0.039 | 0.070 | 0.00062 | Yes |
| Replication | Crossing | 1.742 / 1.660 / 1.701 | 1.838 / 0.850 / 1.488 | 0.082 | 0.00180 | Yes |
| Pooled | Peak | 2.287 / 2.325 / 2.454 | 0.065 / 0.084 / 0.008 | 0.167 | 0.00147 | Yes |
| Pooled | Crossing | 1.763 / 1.676 / 1.722 | 3.669 / 3.044 / 5.748 | 0.087 | 0.00192 | No |

The original cuts at 8, 16 and 32 through 256 fail for both observables in all batches. The two large-size sequences give different effective exponents. The combined crossing data reject the single-power fit. A common asymptotic exponent remains unresolved.

With `PERC_SHIFT_DIR` unset, the regression replays the three crossing fits from recorded quantiles and bootstrap errors. To regenerate the raw observations, use an empty directory and run both sampling commands. The primary raw-data check tests the crossing fits and prints the peak fits separately. The expected exit codes for `initial`, `extra` and `pooled` are 101, 0 and 101.

```sh
export PERC_SHIFT_DIR="$PWD/target/perc-shift-replay"
cargo run --release --locked -p cmc-rs --all-features --example perc_shift -- "$PERC_SHIFT_DIR"
cargo run --release --locked -p cmc-rs --all-features --example perc_shift -- "$PERC_SHIFT_DIR" --extend
for batch in initial extra pooled; do
  PERC_SHIFT_BATCH="$batch" cargo test --release --locked -p cmc-rs --all-features --test suite percolation_correlated::correlated_crossing_free_shift -- --ignored --exact --nocapture
done
unset PERC_SHIFT_DIR
```

#### Gibbs and Edwards–Anderson trajectories

Build `gibbs_lj` and `spin_glass_3d` in Release with all features. The audits read `target/cmc-1226-r9/` and keep the round 6 observations separate.

- For i = 0 through 31 use `gibbs_lj SEED 81920 196608 0.91 N 4 BOX 0.625` with seed 910000 + i, box i mod 2 and N = 637, 407, 280, 152 in consecutive groups of eight. Compress the entire output as `lj-SEED.jsonl.gz`. Run `python3 -B CMC.rs/examples/gibbs_audit.py ninth --workers 6`. The original size decision is `size_fit_passed`. A separate 3 SE check for half-chain drift and initial box orientation also applies to `publishable`. The new audit recomputes all ESS values by FFT and applies to density-sorted phases only.
- For each L = 6, 8, 10 run `spin_glass_3d --cubic L 4096 16 512 D:T ...` with four consecutive seed pairs per file. For `ea-L-g.jsonl`, g = 0 through 383, start at D = 950000 + 2000L + 4g and set T = D + 50000. For `paired-L-g.jsonl`, g = 0 through 31, start at D = 130000 + 1000L + 4g and set T = D + 90000. Run `python3 -B CMC.rs/examples/spin_glass_audit.py --round-six target/cmc-1226-r6 --round-nine target/cmc-1226-r9 --balanced --strict`. Each bootstrap draw retains the whole temperature curve of a disorder realization. Both β grids (0.7–1.2 and 0.5–1.2 by 0.1) use 2,000 draws and the original joint 95% requirement. The audit also requires all walkers to return, minimum exchange acceptance of 0.10 and paired differences within 3 jackknife SE.

The Gibbs replication contains 6,291,456 observations from 32 independent chains. All 64 spectral ESS estimates agree with the Rust estimates. Seed 910007 at N = 637 has vapor ESS 25.687 (minimum 32). The smallest liquid ESS is 572.307. No label reversals occurred. Half-chain and initial-orientation differences reached at most 1.16 and 1.65 SE, respectively. The table gives descriptive intercepts of weighted linear fits in 1/N with two degrees of freedom. Omitting N = 152 moves the liquid intercept to 0.656699, exceeding the 2 SE limit. The isolated checkout reproduced `gibbs-final.json` byte for byte, including the rejection (exit 1).

| Phase | Intercept ± SE | χ² | p | Maximum omission shift (SE) |
|---|---|---:|---:|---:|
| Vapor | 0.048398 ± 0.000304 | 0.8852 | 0.64237 | 0.734 |
| Liquid | 0.657183 ± 0.000237 | 3.4902 | 0.17463 | 2.038 |

For the 384 matched disorder realizations, 18 of 48 paired checks exceeded 3 SE. At L = 10 and β = 1.0 the short run gave ξ/L lower by 0.04146 (8.12 SE). Of the 12,544 walkers at L = 10 in the paired runs, 9,239 never returned despite a minimum acceptance of 31.49%. The short runs therefore fail the equilibration check.

With 1,536 independent disorder samples per size, both grids yielded 0/2,000 joint unique crossings against a minimum of 1,900. For each grid, L = 6 versus 8 had 954 single Binder crossings and 1,836 single ξ/L crossings. For L = 8 versus 10 the counts were both zero. Extending the grid to β = 0.5 did not restore an intersection. All six β = 0 checks in the new data lie within 1.27 SE of the exact values. At least one walker returned in every ladder, but 138,517 of the 340,992 individual walkers had zero round trips. This replication diagnoses thermal bias and does not supersede the longer round 6 measurements.

| L | Zero returns / walkers | Minimum exchange acceptance | Binder at β = 1.2 | ξ/L at β = 1.2 |
|---:|---:|---:|---:|---:|
| 6 | 78 / 76,800 | 34.52% | 0.84560 ± 0.00346 | 0.88135 ± 0.00923 |
| 8 | 26,827 / 113,664 | 32.99% | 0.84516 ± 0.00348 | 0.89932 ± 0.00938 |
| 10 | 111,612 / 150,528 | 31.17% | 0.81636 ± 0.00393 | 0.83700 ± 0.00864 |

#### Isolated checks

The isolated candidate on `0e9333a` includes the six-file Carlo runtime patch from round 8. Formatting, both Clippy profiles with warnings denied, minimal-feature and all-feature offline compilation passed. The all-feature Release run with ignored tests included passed 308 library + 777 integration + 10 documentation tests. The default run passed 296 + 710 + 9 with 30 ignored. The Python suite passed 19 checks with local data and 17 with two historical replays skipped in a clean tree. The three raw percolation replays reproduced the original profiles. The independent science checks are separate from the engineering test counts. See `target/cmc-1226-r9/` for `clean-release.log`, `clean-default.log`, `audit-final.log`, `gibbs-final.json`, `glass.json` and `perc-summary.log`.

### Round 10 matched samples and larger lattices

Round 10 keeps the earlier failures and uses separate files under `target/cmc-1226-r10`. In the examples below, `R6`, `R9` and `R10` denote the corresponding directories under `target`. A strict audit returns 1 for a rejected estimate and 2 for invalid data. A passing regression can verify that an invalid physical claim is rejected.

#### Gibbs density extrapolation

For i from 0 to 31 use the round 9 size and orientation order with seed 1010000 + i. Run `gibbs_lj SEED 81920 STEPS 0.91 N 4 BOX 0.625`. Use 393216 steps at N = 637 and 196608 at all other sizes. Compress each full stream to `lj-SEED.jsonl.gz`. Run `python3 -B CMC.rs/examples/gibbs_audit.py tenth --workers 6`. This recomputes the ninth and tenth batches from raw data, checks the three acceptance counts and rejects duplicate count and volume trajectories even with exchanged box labels. The 32 chains contribute 7,864,320 measurements. Each phase must pass the original ESS, fit and omission checks, both 3 SE contrasts and the 3 combined-SE comparison with the ninth intercept. These estimates use the density ordering at T* = 0.91. Natural mixing of box labels is measured separately.

All 64 effective sample sizes agreed with the independent FFT calculation. The smallest were 63.07 (vapor) and 761.28 (liquid). At N = 637 the minima were 141.09 and 1160.79. Summed chain elapsed time was 45,319 s. There were zero natural reversals.

| Phase | 1/N intercept ± SE | χ² (2 df) | p | Largest deletion shift (SE) | Change from round 9 (SE) |
|---|---:|---:|---:|---:|---:|
| Vapor | 0.049064 ± 0.000193 | 1.3985 | 0.4970 | 1.502 | +1.848 |
| Liquid | 0.656985 ± 0.000160 | 0.3041 | 0.8589 | 0.331 | −0.692 |

The maximum half-chain difference was 2.435 SE. One orientation contrast failed. At N = 280 the vapor difference was 0.001403 ± 0.000447 (3.135 SE), so the original round 10 audit returned 1. A single targeted follow-up uses seeds 1021000–1021023 and the same N = 280 settings, with initial dense box equal to seed parity. Place these files under `$R10/contrast` and run `python3 -B CMC.rs/examples/gibbs_audit.py contrast --workers 6`. The report retains the original rejection and separates the 24 new chains from the augmented 56-chain analysis. Selection of N = 280 followed the failed contrast.

The follow-up passed. Its minimum vapor and liquid ESS were 83.87 and 792.13. The vapor orientation difference was +0.000219 ± 0.000296 (0.741 SE), 2.208 combined SE below the original difference. The liquid contrast was 1.131 SE. The two half-chain contrasts were 0.276 and 1.539 SE. Across 88 chains from both rounds and the follow-up, the audit found no repeated trajectories and reproduced the original round 10 report exactly.

With all 56 round 10 chains (12,582,912 measurements, 60,166 summed elapsed seconds), the augmented fit passed the numerical criteria. The vapor and liquid intercepts were 0.049047 ± 0.000191 and 0.656956 ± 0.000157. The p values were 0.9845 and 0.4777. Maximum omission shifts were 0.333 and 1.065 SE. The initial-box contrasts at N = 280 were 1.888 and 2.066 SE. The targeted analysis shares 32 chains with the rejected batch. All 56 chains had zero natural reversals. The results cover density-sorted estimates at a single temperature. The original decision and the limitation on low-temperature mixing remain in force.

#### Edwards–Anderson thermal replication

Use the round 6 disorders, D = 130000 + 1000L + i for i = 0 through 127, and T = D + 150000. For L = 6, 8, 10 use (warmup, blocks) = (16384, 64), (40960, 160), (65536, 256) with block size 512. Run `spin_glass_3d --cubic L WARMUP BLOCKS 512 D:T ...` for four consecutive pairs per `paired-L-g.jsonl`, g = 0 through 31. Run `python3 -B CMC.rs/examples/spin_glass_audit.py --round-six "$R6" --round-ten "$R10" --balanced --strict`. Use `--paired-nine "$R9"` in place of `--round-ten "$R10"` for the previous short chains. Bootstrap resamples contain 128 independent disorders per size. Returns include warmup. The 48 predeclared paired differences and both crossing grids retain the round 9 criteria. The six β = 0 checks must also agree within 3 SE. The additional full-grid contrasts are correlated diagnostics.

The short-chain replay matched the original 48 contrasts exactly. It failed 18 of them. Full-grid Binder and ξ/L comparisons exceeded 3 SE in 59 of 219 defined cases. Three more ξ/L comparisons had an undefined point or deletion. For L = 10, ξ/L and q² differed over 23 consecutive slots from β = 0.65 to 1.2 and energy differed at 22 slots.

The independent thermal replication passed all 48 paired checks (maximum 2.006 SE) and all six hot limits. All 28,416 walkers completed a return. The minimum return counts by size were 8, 6 and 1, and minimum exchange acceptance rates were 0.360, 0.349 and 0.328. Of 666 full-grid comparisons, 663 were defined. Only S(kmin) at L = 10 and β = 0.2 exceeded 3 SE (+0.000789 ± 0.000233). The ξ/L comparisons were undefined at (L, β) = (6, 0), (10, 0) and (10, 0.025).

| β range | 6–8 Binder | 6–8 ξ/L | 8–10 Binder | 8–10 ξ/L | Simultaneous unique roots per 2,000 draws |
|---|---:|---:|---:|---:|---:|
| 0.7–1.2 | 520 | 703 | 491 | 693 | 69 (3.45%) |
| 0.5–1.2 | 1258 | 1601 | 494 | 693 | 167 (8.35%) |

Neither grid reached 1,900 simultaneous unique roots. The L = 8 and 10 point estimates had no crossing for either quantity. At β = 1.2 their differences (8 minus 10) were +0.0118 ± 0.0177 for Binder and +0.0185 ± 0.0465 for ξ/L. The extra thermal histories keep the independent disorder count at 128 per size. The strict audit returned 1.

#### Correlated percolation

The two estimators share a field. Resample each record as a pair and fit a common critical probability and free exponent by generalized least squares with separate amplitudes. Use the measured 2×2 covariance at each size. For the pooled round 9 data, the fitted ν values for minimum sizes 32, 64 and 128 were 1.587, 1.521 and 1.484. The respective reduced χ² values were 14.399, 7.330 and 6.908, above 3. Adding independent amplitudes for a common correction power on the fixed ω grid gave Δν = 0.886 and an open profile at minimum size 64. This sensitivity analysis does not change the original R10 quantile decision.

Run `perc_shift "$R10" --large` for 3072 independent fields at L = 2048 and 1536 at L = 4096. Each size uses shards 0 through 23 in the round 9 seed formula and 200 paired bootstrap draws with shard 255. Keep the 111-point grid and horizontal crossing quantile 0.10. For the historical coarse-only report run `python3 -B CMC.rs/examples/perc_shift_audit.py --root "$R9" --holdout "$R10"`. Strict evaluation requires the round 11 `--fine` input as well. The output retains all round 9 decisions. Predictions use the previous fits without refitting. The residuals condition on their fitted coefficients. For the expanded sample, fit both observables separately and jointly through L = 4096 with lower cuts 32/64/128 and 128/256/512. All six fits across the two windows must pass their three cuts, closed profiles, reduced χ² ≤ 3, Δν ≤ 0.5 and Δpc ≤ 0.015. A comparison of two correlation exponents would additionally need an independent a = 1.25 data set.

The 4,608 held-out fields took 4,840 s with 24 workers. At L = 2048, the crossing quantile and peak were 0.532551 ± 0.000239 and 0.537397 ± 0.000173 (correlation 0.193). At L = 4096 they were 0.536426 ± 0.000252 and 0.539679 ± 0.000101 (correlation 0.305). Both observations fell below every separate round 9 prediction and above every joint prediction. The errors here are paired bootstrap standard deviations.

| Lower cuts | Observable | Free ν at each cut | Reduced χ² at each cut | Decision |
|---|---|---|---|---|
| 32/64/128 | Crossing quantile | 1.686 / 1.618 / 1.601 | 4.301 / 2.098 / 2.704 | Reject |
| 32/64/128 | Periodic peak | 2.088 / 2.032 / 2.006 | 0.469 / 0.425 / 0.516 | Pass |
| 32/64/128 | Joint | 1.621 / 1.575 / 1.560 | 12.147 / 6.290 / 5.172 | Reject |
| 128/256/512 | Crossing quantile | 1.601 / 1.458 / 1.611 | 2.704 / 0.644 / 0.009 | Pass |
| 128/256/512 | Periodic peak | 2.006 / 1.882 / 1.808 | 0.516 / 0.320 / 0.563 | Pass |
| 128/256/512 | Joint | 1.560 / 1.510 / 1.606 | 5.172 / 2.068 / 0.303 | Reject |

All single-power profiles closed and met both drift bounds. The three rejections came from reduced χ² above 3. The correction exponent had open support on the ω grid for every cut. In the shifted window the corrected ν span was 2.970 and the profile at the largest cut reached 6. The strict audit returned 1. The asymptotic exponent remains unresolved.

An additional grid diagnostic kept the original fits unchanged. Four and three grid points respectively reached at least half the peak height at L = 2048 and 4096. Interpolating the even and odd subsets separately at spacing 0.008 gave even-minus-odd peak shifts of 0.001149 ± 0.000099 and 0.001081 ± 0.000285. Each of the 200 resamples used the same fields for both subsets. This measures sensitivity to coarsening. Quantifying the bias at the original spacing 0.004 requires finer sampling. The audit rejects a boundary maximum or tied maxima.

#### Round 10 isolated checks

The candidate based on `0e9333a` included only the six Carlo runtime files from round 8 alongside the CMC changes, assessment, roadmap and typo configuration. The locked offline all-target build, minimal-feature build, formatting, development and Release Clippy checks passed. Release with all features and ignored tests enabled passed 1,095 tests (308 + 777 + 10). The default build passed 1,015 (296 + 710 + 9) with 30 ignored. The Carlo failed-measurement regression passed separately.

Run `python3 -B -m unittest discover -s CMC.rs/examples -p 'test_*audit.py'` with Python 3.12. All 32 tests passed with the local historical data. The isolated checkout passed 28 and skipped four data-dependent tests. The matched thermal reports were byte-identical. The grid sensitivity diagnostic reproduced every existing percolation fit and decision. The three strict physical audits returned 1.

### Round 11 independent disorders, grid refinement and Gibbs paths

#### Gibbs tempering at N = 152

Run `python3 -B CMC.rs/examples/gibbs_tempering_audit.py --root target --workers 5` on the 24 ladders under `target/cmc-1226-r11/pt`. Each `gibbs_lj --temper` run used 32,768 warmup and 131,072 measurement sweeps, four insertion trials and initial density 0.625. For cold index j = 0, 1, 2 the seeds were 1200000 + 100j + i with 0 ≤ i < 8 and initial dense box i mod 2. Temperature increased by 0.03 through 1.06, then continued at 1.10, 1.15, 1.21 and 1.30. A return compares the same walker's final cold sample before departure with its first cold sample after return. Both endpoints must have |ρ₀ − ρ₁| ≥ 0.30 with opposite signs. Every ladder had both directions, all walkers completed round trips including warmup, and each cold phase had ESS ≥ 32. Across independent ladders the two-half, initial-orientation and occupation contrasts were within 3 SE. Only the cold slot has a sweep-level trace.

| Cold T* | Returns 0→1 / 1→0 | Walkers with zero such returns | Minimum trips | Minimum acceptance | Minimum ESS | Low density ± SE | High density ± SE |
|---|---|---|---|---|---|---|---|
| 0.85 | 120 / 111 | 8 / 96 | 2 | 0.3177 | 515.04 | 0.029838 ± 0.000177 | 0.698086 ± 0.000120 |
| 0.91 | 132 / 139 | 2 / 80 | 4 | 0.3154 | 291.40 | 0.048409 ± 0.000206 | 0.655130 ± 0.000235 |
| 0.97 | 159 / 163 | 1 / 64 | 17 | 0.3104 | 252.37 | 0.076483 ± 0.000366 | 0.602429 ± 0.000503 |

All 304,074 cold-slot label changes coincided with walker replacement. Consecutive cold sweeps of the same walker yielded zero reversals. The 824 returns describe temperature-assisted mixing. The 0.91 density differences from round 10 at the same size were −0.14 and −1.95 combined SE. Post hoc `--legacy` replay of round 6 gave 53 / 45 returns, with seven of 56 walkers contributing zero. The original round 10 initial-orientation rejection and the four-size extrapolation status are unchanged.

#### Fixed-temperature first passages

`gibbs_paths SEED BLOCKS [--ranked|--gap]` uses the original labelled Gibbs kernels at T* = 0.91, N = 152 and V = 760. Each seed initializes a single configuration with dense box seed mod 2 and warms it for 32,768 sweeps. A path starts at signed density difference ≥ 0.30 relative to that box and is absorbed at the first monitored endpoint ≤ −0.30. Every sweep translates particles, attempts 16 transfers with four trials and one volume change. Resampling copies only within strata, assigning four children per occupied stratum and conserving its total weight. Children receive distinct random streams. No temperature or box permutation is used.

| Strata | Seeds | Blocks × sweeps | Total propagated sweeps | Independent runs reaching the target, 0→1 / 1→0 |
|---|---|---|---|---|
| Fixed bins of excess particle count Nᵢ − 0.2Vᵢ | 1210000–1210007 | 256 × 64 | 2,413,568 | 0 / 0 |
| Ranks of excess particle count | 1220000–1220007 | 256 × 64 | 3,127,296 | 0 / 0 |
| Ranks of signed density difference | 1230000–1230007 | 512 × 16 | 1,556,800 | 4 / 4 |

The two follow-ups changed the resampling scheme after zero-hit trials. The last also shortened the monitoring interval. `python3 -B CMC.rs/examples/gibbs_paths_audit.py target/cmc-1226-r11` checks all 24 runs and the first successful genealogy per seed, including every particle and volume increment. The first monitored hits occurred after 720–2,048 sweeps along those lineages. The absorbed weights at 8,192 sweeps varied from 7.89 × 10⁻²⁵ to 2.80 × 10⁻¹⁵ across the eight starts. This is evidence for path accessibility. Shared ancestry and the large weight dispersion limit inference about equilibrium mixing and first-passage probabilities. The ordinary constant-temperature chains still have zero recorded low-temperature reversals.

The isolated binary reproduced all 4,104 JSON records from the density-difference runs byte for byte. Each recorded genealogy also passed the independent particle-count and log-volume increment checks.

#### Independent four-size Gibbs confirmation

`python3 -B CMC.rs/examples/gibbs_audit.py confirm --root target --workers 6` returned 1. The new sample uses seeds 1240000 + i, i = 0…31, with consecutive groups of eight at N = 637, 407, 280 and 152. The warmup, measurement lengths, alternating initial box and transfer rules match round 10. All 32 ordinary chains at T* = 0.91 yielded 7,864,320 measurements with zero natural reversals. The strict reader checks adjacent particle changes against 16 transfers, the log volume ratio change against 0.08, and accepted counts against observed increments. It recomputed ESS by FFT for both phases across the new and two original reference batches, 96 chains in total. The 24 targeted round 10 follow-up chains passed the same step checks separately.

| Phase | Minimum ESS | Intercept ± SE | χ² (2 dof) | p | Shift omitting N = 637 / 152 (SE) | Difference from rounds 9 / 10 (combined SE) |
|---|---|---|---|---|---|---|
| Vapor | 75.98 | 0.049230 ± 0.000284 | 8.350 | 0.01538 | 2.820 / 3.433 | +1.999 / +0.484 |
| Liquid | 604.72 | 0.657376 ± 0.000270 | 8.748 | 0.01260 | 3.583 / 3.294 | +0.537 / +1.246 |

The largest absolute initial-box and half-chain contrasts were 0.702 and 2.165 SE. Both 1/N fits exceed χ² = 5.99146. Removing either endpoint size moves each intercept by more than 2 full-fit SE. The independent confirmation rejects both extrapolations. The selected N = 280 follow-up remains a separate diagnostic.

#### Independent Edwards–Anderson disorders

`python3 -B CMC.rs/examples/spin_glass_audit.py --round-eleven target/cmc-1226-r11 --balanced --strict` returned 1. All 384 files passed input validation. For each L = 6, 8, 10 the 512 disorders used seeds D = 1100000 + 1000L + i, i = 0…511, thermal seed D + 50000. The measurement lengths were 64, 160 and 256 blocks of 512 sweeps respectively. Warmup was half the measurement length. The 48 round 10 matched thermal checks passed separately. The six β = 0 comparisons were within 1.30 SE of their exact limits.

| L | Walkers | Zero round trips | Minimum adjacent acceptance | Trip range |
|---|---|---|---|---|
| 6 | 25,600 | 0 | 0.3555 | 7–36 |
| 8 | 37,888 | 0 | 0.3486 | 5–33 |
| 10 | 50,176 | 1 | 0.3279 | 0–22 |

Each of 2,000 draws resampled complete disorder curves independently by size with seed 20261226. The point estimates were identical on both grids. Each column requires at least 1,900 draws with a unique root, including simultaneous uniqueness in all four comparisons.

| Observable | Point β | Unique on 0.7–1.2 | Unique on 0.5–1.2 |
|---|---|---|---|
| L = 6, 8 Binder | 0.772046 | 1,900 | 1,992 |
| L = 6, 8 ξ/L | 0.803498 | 1,981 | 1,995 |
| L = 8, 10 Binder | None | 459 | 459 |
| L = 8, 10 ξ/L | None | 805 | 807 |
| Joint | Missing two roots | 437 (21.85%) | 447 (22.35%) |

The L = 8 minus L = 10 point differences are positive at all eight temperatures. At β = 1.2 the differences are 0.00593 ± 0.00813 in Binder and 0.00419 ± 0.02285 in ξ/L, using independent disorder jackknife errors. The four conditional percentile ranges intersect on each grid. The point and joint criteria fail on both grids.

The only zero-trip walker was index 3 in the first ladder of disorder 1110424. A post hoc check repeated its entire four-disorder group (1110424…1110427) at 393,216 sweeps, with warmup 65,536 and 640 measurement blocks of 512. Thermal seeds used offsets +50000, +200000, +300000 and +400000 relative to D. With the original offset, all trip counts, accepted exchanges and temperature-resolved histogram counts were nondecreasing relative to the original run. Walker 3 completed 5 trips on that stream and 12, 16 and 13 on the fresh streams. All 1,568 walkers completed at least five trips and minimum acceptance was 0.33045. The follow-up leaves the original zero-trip result and crossing frequencies unchanged.

#### Correlated percolation on a finer grid

`perc_shift target/cmc-1226-r11/fine --fine` regenerated the 4,608 round 10 fields. Every threshold and all 511,488 original cluster counts matched. The lattice sizes through 1,024 retained their round 9 grids. `python3 -B CMC.rs/examples/perc_shift_audit.py --root target/cmc-1226-r9 --holdout target/cmc-1226-r10 --fine target/cmc-1226-r11/fine --strict` returned 1 and preserved the complete earlier reports. The 200 paired resamples used the same field indices at every spacing within each size.

| L | Fields | Points at or above half maximum, 0.004 → 0.0005 | Peak at 0.0005 | Fine minus 0.004 ± paired SD |
|---|---|---|---|---|
| 2,048 | 3,072 | 4 → 34 | 0.537131 | −0.000267 ± 0.000351 |
| 4,096 | 1,536 | 3 → 21 | 0.539819 | +0.000140 ± 0.000263 |

| Lower cut | Joint ν | Joint χ²/dof | Crossing ν | Peak ν | Width ν | Width χ²/dof |
|---|---|---|---|---|---|---|
| 32 | 1.625 | 11.941 | 1.686 | 2.130 | 1.623 | 22.189 |
| 64 | 1.571 | 6.117 | 1.618 | 2.083 | 1.581 | 7.324 |
| 128 | 1.551 | 4.985 | 1.601 | 2.065 | 1.548 | 2.616 |
| 256 | 1.482 | 1.818 | 1.458 | 1.927 | 1.525 | 1.050 |
| 512 | 1.611 | 0.415 | 1.611 | 1.840 | 1.536 | 1.343 |

Both cut sets include L ≥ 128 and require reduced χ² ≤ 3 at every cut. Both joint fits fail. The correction exponent ω has open support at all five cuts, and the corrected ν span reaches 2.357 for cuts 128/256/512. A post hoc fit of the crossing quantile width Q₉₀ − Q₁₀ to A L^(−1/ν) removes the critical probability and the peak interpolation from the model. It uses the same fields. Its small-size residuals and the joint rejection leave the asymptotic ν unresolved.

#### Round 11 verification

The isolated checkout included only the six required Carlo runtime files alongside the CMC candidate and its tracked maintenance changes. Release all-features with ignored tests enabled passed 1,095 tests. The default configuration passed 1,015 and ignored 30. The Release example tests, both Clippy profiles, formatting and minimal-feature checks passed. Python discovery with the round 6 tempering archive enabled passed all 50 tests. Without the local archives it passed 41 and skipped nine. The strict percolation decision requires the original pooled test and every supplied extension to pass. Replaying the refined data after that change reproduced the full report byte for byte.

### Round 12 independent checks of sampling and scaling

The local reports and experiment designs are in `target/cmc-1226-r12/`. The diagnostic fits use existing fields or disorders. The new simulations use independent Gibbs seeds. All primary decisions from round 11 are retained.

#### Frozen density bias at fixed temperature

`gibbs_bias` uses N = 152, V = 760, T* = 0.91 and the shifted Lennard–Jones potential with cutoff 2.5. At this cutoff each cubic box must have volume at least 125 up to the tolerance used for minimum-image distances. The ordinary, tempered, weighted and biased trajectory readers now check both boxes. All four reports reproduced the previous results byte for byte.

The auxiliary density is proportional to the original density times exp(B), where B is a piecewise linear function of the absolute density gap. The knot spacing is 0.02 up to 0.60 with a constant continuation. Translations leave B unchanged. The 16 repeated transfer attempts form a reversible proposal. This proposal and the subsequent volume move each receive a separate Metropolis correction min(1, exp(ΔB)). At stationarity, independent selection with probability exp(−B) recovers the original marginal distribution. The selected time series retains correlations. Its passage counts describe the auxiliary chain.

Sixteen pilots with seeds 1300000–1300015 learned the bias. `gibbs_bias_audit.py --freeze` uses every pilot and recomputes the frozen table for each audit. Production runs alternate initial box orientation and discard 32,768 sweeps. Each run must visit both basins in both directions among selected observations, with signed gaps ≥ 0.30 and ≤ −0.30. Gas, liquid and box-order ESS must each reach 32. Initial orientation, half-chain and external reference differences must stay within 3 SE. The reference densities are the ordinary N = 152 round 11 estimates. Box-order symmetry gives the reference probability 0.5.

The first eight runs, seeds 1310000–1310007, retained 457,147 of 1,048,576 observations. There were 36 passages in each direction before selection and 16 and 15 afterwards. All chains passed the density checks. Seven failed the box-order ESS threshold, with minimum 4.53. `bias.json` records the rejection. All eight short trajectories and the eight round 11 weighted paths were reproduced byte for byte with the isolated binaries.

A separate test uses a single particle at total volume 10 and cutoff 0.5. Its occupied volume v has density v/40 on [1,9]. For each physical box, the probabilities of being occupied with v below and above 5 are 0.15 and 0.35. The test compares these four probabilities after selection and integrates the biased law with B = min(5/v, 3) before selection. Both checks passed within 0.018 absolute error. Zero bias reproduces the original random stream and trajectory.

The independent confirmation used the same frozen bias, 32,768 warmup sweeps and 2,097,152 measurements for each seed 1320000–1320007. It retained 8,020,780 of 16,777,216 observations (47.81%). The two directions had 408 and 410 passages before selection and 167 and 170 after selection. The largest absolute initial, half-chain or reference contrast was 1.688 SE. The estimates below use equal weight per seed.

| Observable | Mean ± chain SE | Minimum ESS | Chains below 32 |
|---|---|---|---|
| Vapor density | 0.048587 ± 0.000119 | 1,407.58 | 0 |
| Liquid density | 0.655383 ± 0.000097 | 6,457.87 | 0 |
| Box 0 denser | 0.48713 ± 0.01897 | 22.35 | 3 |

`python3 -B CMC.rs/examples/gibbs_bias_audit.py target/cmc-1226-r12 --long` returned 1. Seeds 1320000, 1320003 and 1320006 had box-order ESS of 28.89, 22.35 and 25.36. These were the only failed checks. The short and long experiments remain separate. The ordinary 32-chain sample still has zero natural reversals in 7,864,320 measurements.

#### Ordinary one-sweep sign changes

For N = 152 and V = 760 the sign of the density difference equals the sign of 5n − v, where n and v refer to box 0. At equilibrium each of 16 ordinary transfer attempts has the same marginal distribution. A single transfer can reach the other sign or a tie only if |5n − v| ≤ 5, and only one of two directions helps away from a tie. A volume proposal can cross when its log-ratio increment spans the distance to log(n/(152−n)). `gibbs_flux.py` integrates these proposal probabilities ignoring rejections. Their sum bounds the equilibrium sign-change probability per sweep. The numerical estimate of this bound has sampling uncertainty. It uses all biased states with weights exp(−B) normalized by chain.

The short-chain estimate was (6.24 ± 1.43) × 10⁻¹² opportunities per sweep. A separate check used `gibbs_bias SEED frozen.json --probe` and `python3 -B CMC.rs/examples/gibbs_flux.py target/cmc-1226-r12 --probe`. Starting at measurement index 0 and then every eighth index, a cloned state underwent one ordinary sweep with a separate random stream. Every starting count and volume matched the archived parent. Among 131,072 branches, 844 changed from positive to negative gap and 789 from negative to positive. After reweighting the starting states, the estimated probability per sweep was (7.03 ± 1.63) × 10⁻¹³. Errors are empirical standard errors over eight seeds. Seven of the short parent chains failed box-order ESS. These estimates are exploratory. Branches measure a single sign change and do not count as reversals in uninterrupted ordinary chains.

`python3 -B CMC.rs/examples/gibbs_flux.py target/cmc-1226-r12 --long` verified all eight archived trajectory fingerprints. Its estimate of the proposal bound was (3.93 ± 0.16) × 10⁻¹² per sweep. For the round 11 N = 152 budget of 8 × 196,608 sweeps the corresponding estimate is 6.18 × 10⁻⁶ opportunities. This comparison applies only to N = 152. The three low box-order ESS values limit the precision of the estimate.

#### Density extrapolation by held-out batch

`gibbs_size_diagnostic.py` reproduced eight original linear fits and 32 fits omitting one size. Each prediction holds out one entire batch. The targeted N = 280 follow-up and enhanced sampling experiments are excluded. The sensitivity analysis omits round 6, which used shorter warmup for the smaller sizes.

| Batches | Phase | Prediction RMSE with 1/N | With 1/N and 1/N² |
|---|---|---|---|
| 6, 9, 10, 11 | Vapor | 0.000318 | 0.000375 |
| 6, 9, 10, 11 | Liquid | 0.000339 | 0.000263 |
| 9, 10, 11 | Vapor | 0.000355 | 0.000493 |
| 9, 10, 11 | Liquid | 0.000321 | 0.000297 |

For the four batches, adding curvature lowered the liquid residual χ² of the four size means from 17.307 to 1.045. Vapor χ² fell from 2.668 to 0.000059 while prediction error increased. The corresponding vapor intercept jackknife SE increased from 0.000176 to 0.000665. The original independent extrapolation failed in both phases.

#### Disorder sensitivity of the cold endpoint

`spin_glass_precision.py` reproduced 437 and 447 joint successes in 2,000 full-curve resamples. At β = 1.2 the L = 8 minus L = 10 differences were 0.73 SE for Binder and 0.18 SE for ξ/L. The jackknife correlations between β = 1.1 and 1.2 were 0.978 and 0.977. Splitting by disorder index parity gave Binder differences −0.00412 and +0.01564 and ξ/L differences −0.01832 and +0.02756. These overlapping sensitivity checks add no independent disorders.

#### Joint percolation fit including crossing width

`perc_joint_diagnostic.py` found that transforming both measurements to Gaussian thresholds changed the refined L ≥ 128 joint χ²/dof from 4.985 to 4.976. Back-transformed mean absolute prediction error at the two largest sizes increased from 0.001022 to 0.001052.

`python3 -B CMC.rs/examples/perc_width_joint.py target` uses the original 200 paired field resamples at each of eight sizes. It reproduces every round 11 point estimate, standard deviation and crossing–peak covariance. The correlation of the 10th percentile and the width ranges from −0.786 to −0.592. The fit uses the full three-observable covariance, a shared intercept for crossing and peak, and zero intercept for width. Each observable has an independent amplitude for each power. The correction adds the power L^(−1/ν−ω). The ω scan uses the same nine values as round 11.

| Lower cut | Leading ν | Leading χ²/dof | Corrected ν | Corrected χ²/dof | Supported ω extrema |
|---|---|---|---|---|---|
| 32 | 1.632 | 13.204 | 1.398 | 1.345 | 0.01–0.5 |
| 64 | 1.588 | 5.914 | 1.468 | 1.377 | 0.01–1 |
| 128 | 1.557 | 3.496 | 1.505 | 1.307 | 0.01–2 |
| 256 | 1.533 | 1.719 | 1.535 | 1.074 | 0.5–8 |
| 512 | 1.535 | 0.920 | 1.486 | 1.368 | 0.01–8 |

Every ω support reaches a grid boundary. At the largest cut the ν profile spans 1.046–6.000, reaching the upper bound. The correction reduces residuals while leaving both sets of cuts unresolved. The original two-observable gate still rejects both windows.

#### Round 12 verification

The isolated checkout passed 10 Release example tests, formatting, debug and Release Clippy with all features and targets, and the minimal-feature build. Python discovery over `test_*.py` passed 74 tests with the legacy tempering archive enabled. The isolated checkout passed 60 and skipped 14 archive-dependent checks. The broader Rust library and integration results are recorded under round 11. The six-file Carlo dependency patch was unchanged.

### Round 13 paired starts and scaling diagnostics

All three original decisions remain unchanged. The local designs, trajectories and reports are under `target/cmc-1226-r13/`. Only the ordinary Gibbs experiment adds physical samples.

#### Ordinary Gibbs relaxation

`gibbs_relax SEED equal|separated` used 32 independent seeds 1400000–1400031, each shared between two starts. Both used N = 152, V = 760, T* = 0.91 and the original shifted potential with cutoff 2.5. Equal starts had 76 particles in volume 380 per box. Separated starts used 125 and 27 particles in volumes 200 and 560. Seed parity alternated orientations. Each sweep used translations, 16 four-trial transfers and one volume update. The separated starts reproduced both particle counts and both volumes for the first 8,192 sweeps in each orientation against `gibbs_lj` for seeds 1400000 and 1400001.

Each chain used 81,920 warmup and 196,608 production sweeps. A sustained phase assignment requires 32 consecutive observations of the same sign with |ρ₀ − ρ₁| ≥ 0.30. Sign changes ignore exact ties. Event counts restart at the production boundary. Equal starts first met the sustained criterion at sweeps 47–265 (median 127.5). All 89 warmup sign changes in 22 chains preceded this point in their respective chains.

| Start | Warmup sign changes | Production sign changes | First sustained assignment, box 0 / box 1 denser | Minimum vapor / liquid ESS | Constant box order in production |
|---|---|---|---|---|---|
| Equal | 89 | 0 | 19 / 13 | 111.12 / 832.20 | 32 of 32 |
| Separated | 0 | 0 | 16 / 16 | 95.27 / 743.36 | 32 of 32 |

The paired density differences were −1.74 SE for vapor and −1.18 SE for liquid. All orientation, half-chain and round 11 reference differences were within 3 SE. Neither start recorded a natural reversal across 12,582,912 production sweeps in total. The order ESS is undefined for every chain. The round 12 equilibrium proposal bound estimate gives about 0.0000494 opportunities at this budget, subject to the three low order ESS values in that experiment.

`python3 -B CMC.rs/examples/gibbs_relax_audit.py target` reads `ordinary/{equal,separated}-SEED.jsonl.gz` and returns 1 for this scientific rejection. With `--predictions` it emits the post hoc forecast using the same exit status. The reports are `ordinary.json` and `ordinary-predictions.json`. A truncated archive returned 2.

#### Independent observations at the smallest size

The linear fit in 1/N uses rounds 9–11 at N = 280, 407 and 637 only. Weights use the inverse variance of the seed means. Prediction errors combine the fitted and held-out standard errors in quadrature. Adding the held-out point increases χ² by the squared standardized error in all four checks. The last column gives the conditional four-point fit with two degrees of freedom. The two starts share seeds and training data.

| Phase | Start | Prediction at 152 | Observation | Error in SE | Conditional p |
|---|---|---|---|---|---|
| Vapor | Equal | 0.048995 ± 0.000392 | 0.048086 ± 0.000177 | −2.11 | 0.10167 |
| Vapor | Separated | 0.048995 ± 0.000392 | 0.048560 ± 0.000187 | −1.00 | 0.57423 |
| Liquid | Equal | 0.656740 ± 0.000372 | 0.655204 ± 0.000173 | −3.74 | 0.000717 |
| Liquid | Separated | 0.656740 ± 0.000372 | 0.655473 ± 0.000174 | −3.08 | 0.006733 |

`python3 -B CMC.rs/examples/gibbs_volume_diagnostic.py target` checked 34,603,008 production observations from 160 chains and reproduced each phase mean and SE within 10⁻¹². For each chain and density-ranked phase, mean(ρ) = mean(n)/mean(V) − cov(ρ,V)/mean(V), with population normalization. Applying the original density weights to both terms preserves the same forecast residual. In `volume.json` the liquid residuals are −0.001536 and −0.001267. The covariance contributions are −0.00000629 and +0.00003856, or 0.41% and 3.04% in absolute value. The liquid discrepancy persists in the ratio of means. The independent round 11 tests still give p = 0.01538 and 0.01260 against 0.05.

#### Spin glass loop controls

`cargo build --release --locked --offline -p cmc-rs --example spin_glass_loops` reconstructs the bond exporter. `OPENBLAS_NUM_THREADS=1 .venv/bin/python -B CMC.rs/examples/spin_glass_controls.py` uses NumPy and checks the positive bond counts of all 1,536 archived disorders. The three periodic loop products (1×1, 1×2 and 2×2) each have zero population mean for independent fair bonds. Four-fold regressions correct q², q⁴ and S(k) before computing ratios. Each of 2,000 paired whole-curve resamples refits the regressions with repeated copies in the same fold.

`ea.json` reproduces the raw 437 and 447 joint successes exactly. The adjusted counts are 473 and 487 against 1,900 required in each window. At β = 1.2 the adjusted L = 8 minus L = 10 differences are 0.005402 ± 0.008226 for Binder and 0.002660 ± 0.023147 for ξ/L. Their SEs increased by 1.56% and 1.12%. Both point crossings remain absent. The original zero-trip walker remains in the sample.

#### Percolation quantile profiles

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B CMC.rs/examples/perc_quantiles.py target` uses Python 3.12 and LP64 `liblapack.so.3`. The 158,208 fields from rounds 9 and 10 supply nine quantiles from 0.1 to 0.9. Each size uses 200 paired whole-field bootstrap draws for the full 9×9 covariance. The fit shares p_c, ν and ω with separate amplitudes per quantile. The scan covers 5,601 ν values and 86 ω values. Each one-parameter support uses Δχ² ≤ 3.841459.

| Lower cut | Leading ν | Leading χ²/dof | Corrected ν | Corrected χ²/dof | Supported ω extrema |
|---|---|---|---|---|---|
| 32 | 1.618 | 3.661 | 1.488 | 1.240 | 0.01–1.20 |
| 64 | 1.576 | 1.853 | 1.508 | 1.198 | 0.01–3.25 |
| 128 | 1.547 | 1.310 | 1.502 | 1.162 | 0.01–8.00 |
| 256 | 1.527 | 1.165 | 1.526 | 1.111 | 0.775–8.00 |
| 512 | 1.526 | 1.066 | 1.481 | 0.883 | 0.01–8.00 |

All five corrected ω profiles reach a scan boundary in `perc-quantiles.json`. At L ≥ 128 a supplementary scan with ω spacing 0.001 from 0.010 to 0.250 over ν = 1.530–2.500 leaves two ν intervals, [1.239, 1.544] and [1.843, 2.316]. At L ≥ 512 the support reaches ν = 6. The original crossing and peak joint fit remains at χ²/dof = 4.985 against the limit of 3.

#### Round 13 verification

The isolated checkout passed 11 Release example tests, Rustfmt, debug and Release Clippy for all features and targets, and the minimal-feature check. The project Python 3.13 environment with NumPy, the Release bond exporter and the legacy archives passed all 89 tests. The isolated system Python 3.12 run passed 70 and skipped 19 for absent archives or dependencies. The prediction report regenerated from the compressed trajectories matched the independent calculation byte for byte.

### Round 14 collective moves and common grid

#### Constant-temperature Gibbs sampling

The new kernel in `examples/gibbs_collective.rs` runs after the original local sweep at N = 152, V = 760, T* = 0.91. It exchanges volumes and the points outside two periodic spheres of radius 0.90. Interior points stay with their original box and move with the sphere center. The spheres and exteriors must all contain particles. Unequal sphere populations exclude a pure permutation. Unequal exterior populations ensure that the labeled particle counts change. The exchange can reverse the density order directly without traversing the near-equal-density region. Only the local portion of the unbiased chain measures ordinary sign changes.

The inverse exchanges centers. Translations and exchange preserve the physical point-set measure. With uniform centers the log acceptance ratio is −βΔU + ΔB. In the second experiment, select one uniform particle per box and displace the center uniformly in its sphere. For counts n,m, sphere occupancies c,d and sphere volume v, the forward center density is cd/(nm v²). The reverse retains c,d and has counts n′,m′. Add log[nm/(n′m′)] to the log ratio. Empty boxes reject. Tests include periodic inversion and the exact conditional count law of eight particles at β = 0 in cubes of sides 2.1 and 2.7. Across 100,000 independent configurations per center rule, the small-box binomial χ² values were 5.784 and 3.037 for eight degrees of freedom.

Each row uses eight consecutive seeds, 32,768 warmup sweeps and 262,144 measurements per chain. The two auxiliary rows use the unchanged round 12 table with retention probability exp(−B). Direct counts require a single accepted move between opposite gaps of magnitude at least 0.30. Retained passages count opposite strong observations in the selected trajectory, including paths with intermediate gaps. The last column reports the minimum box-order ESS across all eight chains.

| Center rule | Target | First seed | Direct +→− / −→+ | Retained +→− / −→+ | Minimum ESS |
|---|---|---:|---:|---:|---:|
| Uniform | Physical | 1500000 | 61 / 61 | 61 / 61 | 7.05 |
| Uniform | Frozen bias | 1510000 | 220 / 244 | 168 / 170 | 10.59 |
| Particle | Physical | 1520000 | 375 / 373 | 375 / 373 | 51.15 |
| Particle | Frozen bias | 1530000 | 1469 / 1458 | 470 / 472 | 62.24 |

Uniform centers failed the ESS threshold of 32 in eight physical and six auxiliary chains. The independent particle-centered runs passed each registered check. The physical and auxiliary samples retained 2,097,152 and 905,396 observations respectively. Minimum vapor/liquid ESS were 133.88/1028.13 and 77.33/674.21. The largest of nine absolute contrasts in each group was 2.114 and 2.025 SE, below 3. The unbiased runs had zero local flips under either rule. The round 12 long-chain failures, round 13 ordinary-chain result and the round 11 four-size rejection remain in force. These new runs cover a single size and temperature.

From the repository root run `python3 -B CMC.rs/examples/gibbs_collective_audit.py target` for `collective.json` (exit 1) and append `--anchored` for `anchored.json` (exit 0). Each log in `target/cmc-1226-r14/{collective,anchored}/g-SEED.jsonl.gz` comes from `gibbs_collective SEED MODE` with the same optional flag. MODE is `--physical` or `target/cmc-1226-r12/frozen.json`. The audit checks count and volume changes, decisions conditional on the recorded energy increments, and retention. The logs contain summaries of configurations, so an independent energy check requires replay of the simulator.

#### Percolation grid and covariance

`perc_shift DIR --fine-pooled L` reconstructs the initial and additional fields at L = 32, 64, 128, 256, 512 and 1024. The archived directory is `target/cmc-1226-r14/fine`. With the round 11 large sizes, all 158,208 thresholds and 17,561,088 original grid counts match. Run `.venv/bin/python -B CMC.rs/examples/perc_influence.py` and then repeat with `--all-fine`. The two outputs are `perc-influence.json` and `perc-grid.json`. Resample whole fields, keeping the 200 original draws and adding 1,800 draws. Independent whitened SVD fits reproduce the original joint profiles.

At L ≥ 128 the mixed grid uses fine spacing only at L = 2048 and 4096. The common grid uses 0.0005 throughout. Each diagnostic below refits the model, exchanging the point estimates and covariance separately.

| Draws | Mixed grid | Only covariance refined | Only points refined | Both refined |
|---:|---:|---:|---:|---:|
| 200 | 4.985 | 2.515 | 7.410 | 2.602 |
| 2000 | 4.515 | 2.423 | 7.708 | 2.540 |

The drop in joint χ²/dof depends on larger peak uncertainties. With 2,000 draws, peak SE increases by factors of 1.365, 2.482, 3.064 and 3.904 at L = 128 through 1024. The common-grid joint fits at cuts 32/64/128/256/512 give 6.472/4.046/2.540/1.067/1.005. The fixed window fails. In the shifted window the peak-only ν profile reaches 6 at the largest cut, with Δν = 3.860 and Δp_c = 0.01668 across cuts. The original rejection and the unresolved correction exponent from round 13 stand.

#### Spin glass variance decomposition

`.venv/bin/python -B CMC.rs/examples/spin_glass_noise.py` produces the `ea-final.json` diagnostic. The strict round 11 replay retains 437 and 447 joint unique roots per 2,000 resamples, below 1,900, and one walker without a round trip. The L = 8 minus L = 10 differences stay positive at all eight temperatures. At β = 1.2 they are 0.005926 ± 0.008132 for Binder and 0.004188 ± 0.022843 for ξ/L. For 128 matched disorder pairs per size from rounds 6 and 10, half the variance of differences estimates thermal contributions of 0.588% and 0.537% of total variance. Eliminating this component at fixed means would reduce either SE by less than 0.30%. The two runs have different warmups. This comparison does not measure common equilibration bias. Repeated thermal seeds contribute no new disorders.

#### Round 14 verification

The isolated candidate passed Rustfmt, Clippy with all targets and features in debug and Release, the minimal-feature build and 14 Release example tests. All 102 Python tests passed with NumPy, the actual Release exporters and historical data. System Python without the optional dependencies or archives passed 73 and skipped 29. Both collective audit reports and the original round 12 frozen-bias long-chain report reproduced byte for byte. The original eight short frozen-bias trajectories also reproduced after the shared-kernel extraction. No previous scientific rejection was removed.

### Round 15 independent size and field checks

`target/cmc-1226-r15/design.txt` fixes the follow-up before sampling. The new Gibbs and percolation observations are independent of their respective training sets. The spin-glass analysis reuses two disjoint disorder cohorts. All prior decisions stand.

#### Gibbs intermediate sizes

Run `gibbs_lj SEED 81920 196608 0.91 N 4 BOX 0.625` with seeds 1600000–1600031, BOX = seed mod 2, N = 189 for the first 16 and 243 for the rest. Save gzip output as `size/lj-SEED.jsonl.gz` under the round directory. `python3 -B CMC.rs/examples/gibbs_intermediate.py --workers 12` validates all 6,291,456 rows, compares chain ESS against the FFT calculation and checks for duplicate trajectories. All chains stayed in one box order. The largest absolute initial-orientation or paired half-chain contrast was 1.696 SE.

| N | Vapor density ± SE | Liquid density ± SE | Minimum vapor / liquid ESS | Natural reversals |
|---:|---:|---:|---:|---:|
| 189 | 0.048606 ± 0.000157 | 0.657128 ± 0.000167 | 114.91 / 705.95 | 0 |
| 243 | 0.048733 ± 0.000150 | 0.656308 ± 0.000127 | 86.41 / 799.91 | 0 |

`gibbs.json` uses inverse-variance pooled size means from the original rounds 9–11. Joint prediction χ² includes the covariance of the two predictions and agrees with the increase in fit χ² after adding both sizes. Individual z scores use the combined prediction and measurement SE. The predictions are correlated, especially when both sizes lie outside the training range.

| Training sizes | Model | Vapor p | Liquid p | Liquid z at 189 / 243 |
|---|---|---:|---:|---:|
| 280, 407, 637 | Linear in 1/N | 0.5791 | 0.000334 | +1.250 / −1.915 |
| 152, 280, 407, 637 | Linear in 1/N | 0.9509 | 2.37 × 10⁻⁷ | +5.326 / +0.195 |
| 152, 280, 407, 637 | Quadratic in 1/N | 0.9064 | 2.20 × 10⁻⁷ | +4.326 / −1.438 |

The six-size linear fits have four degrees of freedom. Vapor gives χ² = 2.054, p = 0.7258 and maximum deletion shift 1.327 SE. Liquid gives χ² = 39.115, p = 6.59 × 10⁻⁸ and shifts of 2.628 and 2.237 SE on deleting N = 152 and 637. The liquid fit misses both limits (p ≥ 0.05 and shift ≤ 2 SE). The ordinary local chain still fails mixing. These results leave the round 11 confirmation and round 14 collective test separate.

#### Independent percolation fields

Run `perc_shift target/cmc-1226-r15/fine --independent L` once for each L = 32, 64, 128, 256, 512, 1024. Field counts are 32,768 each through 256, then 16,384 and 6,144. Each of 16 shards uses seed `0x12270f1500000000 + 256*L + shard` starting at shard zero. `.venv/bin/python -B CMC.rs/examples/perc_replication.py` checks the 153,600 thresholds for duplicates within each size and overlap with the original cohort. The two grids share the same rows and indices. For each size the first 200 resamples use shard 255 and the remaining 1,800 use PCG64 seeded by `[15, L]`. The original profile scan and an independent whitened SVD agree on the joint fits.

| Bootstrap draws | Grid spacing | Joint χ²/dof at lower cuts 32 / 64 / 128 | Peak ν span |
|---:|---:|---:|---:|
| 200 | 0.004 | 4.496 / 2.076 / 1.074 | 0.401 |
| 200 | 0.0005 | 3.515 / 0.207 / 0.195 | 0.747 |
| 2,000 | 0.004 | 4.534 / 2.250 / 1.094 | 0.403 |
| 2,000 | 0.0005 | 3.604 / 0.199 / 0.190 | 0.764 |

`perc.json` retains every fit. All single-power profiles close. Both grids exceed 3 at the smallest cut, and the fine-grid peak exceeds the 0.5 drift bound. The largest difference from the corresponding round 14 fine-grid point is 1.56 combined SE at 2,000 draws. This six-size experiment leaves the historical shifted window and correction-exponent failures unchanged.

#### Spin glass pooled diagnostic

`.venv/bin/python -B CMC.rs/examples/spin_glass_combined.py --strict` checks 2,304 thermal histories. Each size contributes 128 paired disorders from rounds 6 and 10 and 512 independent disorders from round 11. Average the paired raw moments before computing the ratios. Resample the two strata separately, keeping each temperature curve intact and the same L = 8 draw in both comparisons.

| Matched history used with round 11 | β = 0.7–1.2 | β = 0.5–1.2 |
|---|---:|---:|
| Paired mean | 297 / 2,000 | 305 / 2,000 |
| Round 6 only | 283 / 2,000 | 291 / 2,000 |
| Round 10 only | 312 / 2,000 | 321 / 2,000 |

`ea.json` gives L = 6 and 8 crossings at β = 0.764202 for Binder and 0.787381 for ξ/L. Neither observable crosses for L = 8 and 10. At β = 1.2 their differences are +0.007303 ± 0.007222 and +0.008074 ± 0.020424. All analyses miss the required 1,900 joint unique draws. The walker without a return remains in the round 11 cohort.

#### Round 15 verification

The isolated candidate at `0e9333a` includes the unchanged six-file Carlo patch. Rustfmt, Clippy with warnings denied in both configurations, the minimal build and 14 Release example tests passed. With the historical inputs and rebuilt exporters, all 110 Python tests passed without skips. System Python without the archives and optional dependencies passed 76 and skipped 34. The isolated replay reproduced `gibbs.json`, `perc.json` and `ea.json` byte for byte. Each scientific audit exited 1 for rejection.

### Round 16 confirmation and prediction checks

`target/cmc-1226-r16/design.txt` fixes the design. The original release decisions remain unchanged. All three follow-up commands below ran from the repository root and returned 1. The isolated checkout reproduced their JSON output byte for byte. The 26 regression tests for the five affected Python modules passed without skips. The Gibbs reader now rejects duplicate JSON keys in measurements and summaries. Replaying round 15 through that reader reproduced its full Gibbs report.

#### Ordinary Gibbs confirmation at N = 189

Run `gibbs_lj SEED 81920 196608 0.91 189 TRIALS BOX DENSITY` with SEED = 1700000 + i for i = 0…31. Use four trial positions for the first 16 and one for the last 16. BOX = i mod 2 and DENSITY = 0.625 for i mod 4 below 2, otherwise 0.42. Save compressed rows to `size/lj-SEED.jsonl.gz` in the round directory. `python3 -B CMC.rs/examples/gibbs_confirmation.py --workers 12` checks the frozen round 15 reference and reconstructs the training fit. The table gives two-sided normal p values for the N = 189 prediction, including prediction uncertainty. These differ from the original four-size goodness-of-fit p values.

| Trials | Minimum vapor / liquid ESS | Vapor density ± SE | Liquid density ± SE | Vapor / liquid prediction p | Local reversals |
|---:|---:|---:|---:|---:|---:|
| 4 | 97.24 / 844.46 | 0.049082 ± 0.000180 | 0.657061 ± 0.000126 | 0.0303 / 2.94 × 10⁻⁹ | 0 |
| 1 | 50.31 / 815.31 | 0.048612 ± 0.000325 | 0.656983 ± 0.000280 | 0.9794 / 0.00191 | 0 |

All 6,291,456 measurements passed input checks. The two liquid estimates differ by 0.253 combined SE, and both exceed the frozen four-size prediction 0.656042 ± 0.000117. Both kernels share the same energy, volume and boundary implementations. The discrepancy persists with a single insertion trial. `gibbs.json` retains the independent tests, including the four-trial vapor rejection.

#### Percolation predictions

`.venv/bin/python -B CMC.rs/examples/perc_prediction.py` uses the full paired covariances from round 14 and 15 fine grids. At 2,000 draws, adding the prespecified term Bᵢ L^(−1/ν−0.5) reduces conditional weighted loss from 47.503 to 10.568 for round 14 predicting round 15 and from 76.798 to 20.818 in reverse. Training on both six-size cohorts and adding L = 2048 and 4096 gives Δχ² of 15.315 and 2.378 respectively for leading and corrected laws (four nominal degrees of freedom, p = 0.00409 and 0.66652). These larger sizes had already been inspected in earlier rounds. With the correction, the pooled training ν profile reaches 6 at both lower cuts 64 and 128. `perc.json` retains both budgets. The fixed correction improves prediction while the original stability requirements remain unmet.

#### Spin-glass cohort comparison

`.venv/bin/python -B CMC.rs/examples/spin_glass_cohorts.py --strict` compares the L = 8 minus L = 10 Binder and ξ/L difference curves in 128 matched disorders per size versus 512 independent disorders per size. All four differences are positive at β = 1.1 and 1.2. The 16-dimensional covariance has rank 16 and condition number 6.43 × 10⁵. In 5,000 centered whole-disorder resamples, 301 statistics reached the observed χ² = 26.092 or higher, giving p = 0.06039 with Monte Carlo SE 0.00337. This tests cohort compatibility. The crossing rates and zero-return walker remain separate failures in `ea.json` and the round 15 record.

#### References for interpreting these checks

- [Computer Simulations in the Gibbs Ensemble](https://doi.org/10.1007/978-94-011-1679-4_6), Smit, discussion after Eq. 42 and §4. The box-specific chemical potential average assumes persistent phase identity. Sciverse `doc_id` `9a2fc458d7ea7e7e69e999723d4b4ba05c9506c087758ad53e8a9ec8f446c856`.
- [Comprehensive study of the vapour–liquid coexistence of the truncated and shifted Lennard–Jones fluid including planar and spherical interface properties](https://doi.org/10.1080/00268970600556774), Vrabec et al., §§2–3 and Table 1. The Grand Equilibrium bulk results provide a separate reference at the same cutoff. Sciverse `doc_id` `37c841d7413734cfac461553ab0ba5350169008470daf74737b7f9f6809803d6`.
- [Correlated quantum percolation in the lowest Landau level](https://doi.org/10.1103/PhysRevB.70.045309), Sandler et al., classical percolation discussion, Eq. 35. The two strict inequalities meet at a = 3/2. The equation does not specify the correction exponent there. Sciverse `doc_id` `7b07a43517657dd9ebe171b8112b0c2288123f69771809dc37f59a0ce5cfe26b`.
- [Critical behavior of the three-dimensional Ising spin glass](https://doi.org/10.1103/PhysRevB.62.14237), Ballesteros et al., Eqs. 17–19. The quotient method uses ξ/L crossings with scaling corrections. Their geometry is helicoidal. Sciverse `doc_id` `5440c1d562c695fc1545e3efbd4340394ecdd34bb3ae4f7ce2cb38bf7e0a448b`.
- [Critical parameters of the three-dimensional Ising spin glass](https://doi.org/10.1103/PhysRevB.88.224416), Baity-Jesi et al., abstract only. L up to 40, leading corrections and Tc = 1.1019(29). Sciverse `doc_id` `d4b5cb01a5f6fdae0caccd676155c253cc308670b6f0f67abad58b51a7895ad7`.

### Round 17 literature checks and independent controls

The protocols in `target/cmc-1226-r17/{design,ea-design,gibbs-design}.txt` preceded sampling. The [percolation](REVIEW_C04.md), [Gibbs](REVIEW_C05.md) and [spin glass](REVIEW_C07.md) reviews distinguish primary text, abstracts and bibliographic records. The original release gates still reject all three research claims.

#### Correlated occupancy on both sides of a = 1.5

For each L = 32, 64, 128, 256, 512, 1024 run `perc_shift target/cmc-1226-r17 --a125 L` and repeat with `--a175`. Each arm uses the round 15 field counts and 16 shards. Seed bases are `0x12270f1701250000` and `0x12270f1701750000`, plus 256L and the shard index. The 307,200 new fields use the same Gaussian threshold and paired horizontal crossing quantile and periodic variance peak as round 15. `.venv/bin/python -B CMC.rs/examples/perc_branches.py` checks overlap of thresholds and replays the original round 15 profiles. Shard 255 supplies 200 resamples, followed by 1,800 using PCG64 seeded by `[17, 125 or 175, L]`.

| a | Joint χ²/dof for lower cuts 32 / 64 / 128 | Peak ν span | Joint ν at L ≥ 128 | Δχ² at reference ν |
|---|---|---|---|---|
| 1.25 | 8.845 / 4.228 / 0.787 | 1.865 | 1.667 | 1.49 at 1.6 |
| 1.50 | 3.604 / 0.199 / 0.190 | 0.764 | 1.589 | 31.05 at 4/3 |
| 1.75 | 3.255 / 2.161 / 1.606 | 0.186 | 1.470 | 10.03 at 4/3 |

The table uses spacing 0.0005 and 2,000 paired resamples. Every joint fit at the smallest cut exceeds 3. At L ≥ 128, imposing a common exponent adds 7.12 to χ² for 1.25 vs 1.75 and 0.99 and 2.73 for the two adjacent pairs. These are nominal one-parameter contrasts with overlapping data. They describe finite-window exponents. The benchmark at equality does not fix the correction law. The 1.75 fine-grid fit changes from 2.866 to 3.255 at the smallest cut when the replicate count increases from 200 to 2,000. `perc.json` retains both counts and the coarse controls.

The post hoc `perc_prediction.py --inverse-log` check uses pᵢ = p_c + L^(−1/ν)(Aᵢ + Bᵢ/ln L) on the two previously inspected a = 1.5 cohorts. The [literature review](REVIEW_C04.md) documents the logarithmic conjecture. The particular additive form is a sensitivity test. With 2,000 resamples the two cross-prediction losses are 10.266 and 20.513. The pooled large-size prediction gives nominal p = 0.70075. The three training profiles for ν span [1.354, 1.616], [1.339, 3.631] and [0.980, 6]. The last is open, so `logarithmic.json` retains rejection. The prediction and fit now use the same correction function. A regression test demonstrated the previous inconsistency at ω = 0.75. Round 16 used ω = 0.5 throughout and its report reproduced exactly.

#### Gibbs test insertion

Run `gibbs_widom SEED` for seeds 1700000–1700007 and save each output as `gibbs-SEED.jsonl` under the round directory. `python3 -B CMC.rs/examples/gibbs_widom.py` compares the particle numbers and volumes at steps 0, 16, …, 32752 with the round 16 trajectories. All 16,384 observations match exactly. Coordinates were unavailable for comparison. A separate stream makes 512 uniform test insertions per box per observation, 16,777,216 in total.

Using Smit Eq. 42 with Λ = 1, the chain-paired difference of mean insertion factors is −0.207256 ± 0.399763 for box 0 minus box 1 and −0.544433 ± 0.351573 for vapor minus liquid. The latter gives μ* = −3.177095 and −3.192063 after averaging factors before taking logarithms. `gibbs.json` includes all eight chains. Phase order persisted. At finite N a fixed-box insertion samples only the part of the N+1 ensemble with that box occupied. These measurements leave both the ordinary reversal failure and the independent N = 189 liquid prediction failure in force.

#### Fixed size ratio in the spin glass

Run `spin_glass_3d --cubic 5 8192 32 512 D:T ...` with four consecutive pairs per `ea/ea-5-g.jsonl`, g = 0…31, D = 1750000 + 4g + i, i = 0…3, T = D + 50000. Combine the 128 new L = 5 disorders with the 512 archived L = 10 disorders only for this comparison. `.venv/bin/python -B CMC.rs/examples/spin_glass_quotient.py --strict` uses 2,000 whole-disorder draws and checks the archived round 11 decision against the original comparison counts. Incomplete bootstrap inputs are rejected.

On both grids ξ/L crosses at β = 0.96933 in the point estimate with 1,949 unique draws. Binder crosses at 1.11424 with 1,337 unique draws. Both are unique together in 1,337 draws (66.85%). Conditional on unique ξ/L crossings, the central 95% range of η_eff is [−0.57022, −0.28472] with point estimate −0.43671 from −1 − log₂(⟨q²⟩₁₀/⟨q²⟩₅). All 6,400 L = 5 walkers returned. L = 10 retains one zero return. `ea-quotient.json` preserves the original 437 and 447 joint successes out of 2,000 against the required 1,900.

#### Round 17 verification

The isolated checkout at `0e9333a` with the six-file Carlo patch passed formatting, development and Release Clippy with warnings denied, the minimal build, 17 Release example tests and all 130 Python historical tests without skips. After the inverse-log change all 35 percolation tests passed in isolation, including the new nondefault correction regression. The branch comparison, strict quotient audit and inverse-log diagnostic each returned 1. The insertion report is descriptive and has no release decision. All four JSON reports reproduced byte for byte.

### Round 18 paired thresholds and equilibrium checks

The three research claims retain their prior release decisions. The protocols and observations are under `target/cmc-1226-r18/`. The two confirmation designs and the cross-volume screen were added after inspecting the respective first batches. Use the repository root for the commands below. Rust programs are Release examples of `cmc-rs`.

#### Horizontal wrapping on the same fields

For L = 32, 64, 128, 256, 512, 1024, run `perc_shift DIR --paired L` for R15 and `perc_shift DIR --paired-pooled L` for R14 in a fresh directory. Each cohort replays 153,600 archived fields. The signed horizontal lift around a closed path detects winding, including diagonal winding. A path crossing the seam without a noncontractible cycle does not qualify. As in Zierenberg et al. §IV Eq. 15, map each threshold to its Gaussian occupation probability before averaging. All open thresholds, bootstrap quantiles and the original covariance entries match their archives. The R14 comparison covers the six shared sizes only.

Run `.venv/bin/python -B CMC.rs/examples/perc_paired.py --cohort 15` and repeat with `14`. The table gives joint χ²/dof with the periodic variance peak for lower cuts 32 / 64 / 128, using 2,000 paired draws. Both reports retain the 200-draw results.

| First-threshold statistic | R15 | R14 |
|---|---|---|
| Open 10th percentile, original | 3.604 / 0.199 / 0.190 | 7.379 / 5.370 / 3.956 |
| Open mean | 3.055 / 1.507 / 1.555 | 1.751 / 1.790 / 1.342 |
| Horizontal wrapping 10th percentile | 5.253 / 0.630 / 0.028 | 6.860 / 4.726 / 2.679 |
| Horizontal wrapping mean | 1.910 / 0.818 / 1.074 | 1.149 / 1.124 / 0.568 |

The last joint fit satisfies all three cuts at both draw counts in both cohorts. The wrapping mean alone gives open ν profiles at cuts 64 and 128 in both cohorts. With ν fixed at 4/3 and L ≥ 64, its single-observable p_c estimates are 0.542891 ± 0.000143 and 0.542713 ± 0.000142. These are conditional on the assumed exponent. The original peak-only R15 ν span remains 0.764 against 0.5. `perc.json` and `perc-confirm.json` retain the original failure.

#### Gibbs mechanical balance and independent reconstruction

Run `gibbs_pressure SEED` for 1700000…1700007 and save `gibbs-SEED.jsonl`. `python3 -B CMC.rs/examples/gibbs_pressure.py` checks 16,384 frames against the R17 particle counts and volumes. Coordinates were unavailable in the archive. With the initially dense box volume v, a = 125 and V = 945, take f = (v−a)(V−a−v) and g = f(2v−V)/(V−2a). At fixed fractional coordinates and counts, the logarithmic derivative of the volume density is (P₀−P₁)/T with 0 denoting the initially dense box. Both functions vanish at the endpoints. Integration by parts therefore predicts zero mean for [f′ + f(P₀−P₁)/T]/(V−2a) and its g counterpart. Independent virial sums give −2.240 and +2.176 seed SE. Integrating over v at spacing 0.25 gives density 0.657011 ± 0.000334, still above the frozen prediction 0.656042 ± 0.000117. `gibbs-pressure.json` is descriptive. The original one-trial and four-trial liquid p values remain 0.00191 and 2.94 × 10⁻⁹, with zero ordinary reversals.

For groups G = 0…7, save `gibbs_partition G` and `gibbs_partition G --confirm` as `partition-G.jsonl` and `partition-32-G.jsonl`. Run `python3 -B CMC.rs/examples/gibbs_partition.py target/cmc-1226-r18 --confirm`. Each single-box adjacent-count histogram supplies Q(k+1)/Q(k) = H(k+1)/(z H(k)) at z = 0.025, anchored to Q(0) = 1 independently for each volume. Multiply two independent banks at complementary volumes and counts before normalizing over the uniform midpoint grid. Each window has 50,000 warmup and 500,000 counted attempts, including stays.

At N = 8, V = 300, all 7,168 windows at 8, 16 and 32 nodes are connected. The 32-node sorted densities are 0.03536174 ± 0.00000088 and 0.01797118 ± 0.00000114. Differences from independent direct Gibbs sampling are +0.77 and −0.21 combined SE. For the denser box side, 16 minus 8 nodes gives +3.02 SE and 32 minus 16 gives +0.75 SE. `partition-confirm.json` retains the former alert. This dilute finite system checks reconstruction only.

For I = 0…15 save `gibbs_partition coverage I` as `partition-coverage-I.jsonl`, then run the same analyzer with `--coverage`. For N = 189, V = 945, two independent streams at 16 midpoint volumes test links k ↔ k+1 for k = 0, 40, 100, 140, 147, 160, 175, 188. Of 256 windows, 18 have fewer than 100 passages in at least one direction, including 11 without bidirectional passage. These 11 occur at v = 146.71875 and 190.15625. `coverage.json` retains the missing ratios as null. Full reconstruction requires estimates for every contributing link or an independently bounded truncation error. No N = 189 density is inferred from this screen.

#### Spin-glass production-length doubling

For L = 10, D = 1110424…1110427 and thermal offsets 50000 and 200000, use `spin_glass_3d --cubic 10 65536 B 512 D:T D2:T2` in consecutive pairs with T = D + offset, B = 128, 256, 512. Reuse R11 at 256 blocks for offset 50000. Save new pairs as `ea-OFFSET-B-D.jsonl`. Compare to all four archived 640-block histories. `python3 -B CMC.rs/examples/spin_glass_equilibration.py --strict` checks 19 input files. In 4,704 comparisons of three nested lengths across 49 temperatures and four observables, 838 pairs have disjoint marginal one-SE intervals. These correlated, unadjusted checks are descriptive. The largest nominal shift is S(k_min) at β = 1.1 for D = 1110426 and T = 1310426. The last 256 blocks minus the first 256 give 1.0482 ± 0.1532 under the exchangeable-block approximation. Ordered blocks were unavailable for estimating slow correlations. Walker 3 on ladder 0 of D = 1110424 at offset 50000 completed 0, 0, 3, 5 trips at the four lengths. `ea-report.json` retains the failed R11 joint counts 437 and 447 against 1,900. No new disorder was introduced.

#### Verification

The isolated candidate at `0e9333a` passed Rustfmt, development and Release Clippy with warnings denied, a minimal build, 23 Release example tests and 155 Python tests across 30 modules with history present and no skips. All six JSON reports reproduced byte for byte. The pressure report exited 0. Both percolation checks, the partition confirmation, the coverage screen and strict spin-glass check exited 1. R16 Gibbs and R11 spin-glass decisions are checked against archived data.

### Round 19 calibration and ordered histories

Run `python3 -B CMC.rs/examples/cmc_release.py` from the repository root. An optional directory argument selects the archive root. This historical audit checks six file digests, rechecks the pooled and both holdout decisions, reports local reversals, order ESS and size fits, and rechecks both glass crossing decisions. Exit 1 indicates failed scientific prerequisites and 2 indicates invalid inputs. New experiments require separate assessment. The R19 outputs reside under `target/cmc-1226-r19/`. Use the project Python environment for NumPy analyses.

#### C04 paired calibration

`perc_calibration.py` merges raw independent R14 and R15 fields at the six common sizes and retains the historical samples at 2048 and 4096. This gives 311,808 fields. PCG64 seeded by [19, L] gives 2,000 whole-field bootstrap draws for both grids. Both observables share each index vector. Each fit scans 5,601 ν values. For the joint check, center the bootstrap residuals at their bootstrap mean and add the fitted model, then refit every draw with the original covariance held fixed. Coverage measures the fraction containing the fitted ν under that conditional model. Both windows include the same cut at 128.

| Grid spacing | Lower cuts | Joint χ²/dof | Draws reaching observed χ² | Conditional coverage |
|---|---|---|---|---|
| 0.004 | 32, 64, 128 | 11.320, 5.730, 3.706 | 0, 0, 0 | 94.8%, 94.5%, 95.3% |
| 0.004 | 128, 256, 512 | 3.706, 0.999, 0.634 | 0, 850, 1276 | 95.3%, 95.2%, 94.7% |
| 0.0005 | 32, 64, 128 | 6.840, 2.880, 1.224 | 0, 11, 544 | 94.7%, 94.95%, 94.45% |
| 0.0005 | 128, 256, 512 | 1.224, 0.632, 0.708 | 544, 1366, 1109 | 94.45%, 94.3%, 94.05% |

Fine-grid peak-only ν changes from 1.736 to 3.312 in the shifted window. Its final interval [1.304, 6.000] reaches the upper grid limit. The calibration omits covariance estimation uncertainty. All original rejections remain in `perc.json`.

#### C05 staged insertion

Run `gibbs_staged I` and `gibbs_staged I --mobile` for I = 0 through 23, saving one JSON record as `staged-I.json` or `mobile-I.json` respectively. Run `gibbs_staged.py` with the corresponding flag. Each run samples k full particles and one tagged particle with interaction diameter j/24 and the original shifted potential at j = 24. The j = 0 particle contributes a free integral V. For frozen log weights b, the grand-canonical log ratio equals log[zV/(k+1)] + log[H(24)/H(0)] − b(24) + b(0). Tagged relabelling at full coupling preserves the measure. Half and replicate contrasts use paired endpoint counts in blocks. Block errors can still underestimate slow relaxation.

The 24 windows include both repeats of all nine weak links and three control links. Each chain uses 20 production blocks of 200,000 attempts for the first protocol and 1,000,000 for the second. After seeing the first results, the follow-up uses new seeds, more frequent tagged translations and smaller adaptation gains. Both freeze weights before production. Screens require at least 100 passages each way per edge, 32 complete endpoint round trips, both endpoints in every block, and half and independent repeat contrasts within three combined SE. The ideal control checks log(zV). The number of chains with zero complete trips falls from eight to one. Both repeats pass for three previously weak links at (V, k) = (190.15625, 160), (190.15625, 175), (233.59375, 188). Six weak links still fail, including all five at V = 146.71875. One k = 147 half contrast reaches −5.95 SE. The full N = 189 density remains unresolved. Endpoint trips in this auxiliary system do not count toward ordinary two-box reversals.

#### C07 ordered temperature and observable histories

The optional `spin_glass_3d --cubic --trace DIR` records walker temperatures after every exchange round and per-slot block averages in production. At L = 6 the untraced and traced summaries agree byte for byte. Run `spin_glass_3d --cubic --trace DIR 10 65536 256 512 1110424:1160424 1110426:1310426` and save stdout as `ea10.jsonl`. The two trace files contain 418,306 lines in total. `spin_glass_trace.py ea10.jsonl DIR --historical` reproduces the original records and checks permutations, exchange counts, trips, block means and errors. The initial positive sequence estimate uses τ = 1/2 + Σρ and ESS = n/(2τ), capped at n.

Walker 3 of the first ladder for 1110424 completes zero trips and has estimated temperature-index τ = 17,170 sweeps. At β = 1.1 the two S(k_min) series have 24.38 and 29.58 effective blocks out of 256. Grouping 512-sweep blocks into groups of 16 raises the respective SEs from 0.0610 to 0.1461 and 0.1041 to 0.2441. These two selected histories diagnose slow modes. No independent disorder was added. The original crossing and thermalization criteria remain unchanged.

### Round 20 conditional crossing and independent diagnostics

#### C04 spatial mean

Build `perc_shift` in Release. Run `perc_shift target/cmc-1226-r20 --means L` for each power of two from 32 through 4096, then `.venv/bin/python -B CMC.rs/examples/perc_conditional.py`. The replay consumes L² + 4 uniforms per field, checks the first threshold for every size and cohort, and reproduces the R19 pooled bootstrap indices. Separate six-size resamples use PCG64 seeded with [20, round, L]. Both grids retain their original cluster sizes and peak statistics.

The zero Fourier mode is an independent Gaussian spatial mean Z. Its variance is the zero-frequency spectral mass divided by the sum of the clipped spectrum. Subtract Z from the open threshold in field coordinates to obtain T. At probability p the conditional crossing probability is Φ((T − Φ⁻¹(1−p))/σ_Z). Average over fields and solve for probability 0.10. The exporter supplies both coordinate transforms. The largest discrepancy from the standard library inverse was 1.46 × 10⁻⁹ over all 311,808 fields. Switching transforms changed the pooled probability estimates by at most 1.03 × 10⁻¹⁰.

| Fine grid | Lower cut 32 | Lower cut 64 | Lower cut 128 |
|---|---:|---:|---:|
| R14 joint χ²/dof | 7.677 | 5.753 | 3.945 |
| R15 joint χ²/dof | 5.872 | 0.559 | 0.687 |
| Pooled joint χ²/dof | 11.316 | 4.442 | 2.272 |

Pooled open-crossing standard errors fell to 49.2–73.4% of the empirical-quantile errors. The paired shifts stayed within 1.76 SE. None of the 2,000 refits reached the observed pooled joint χ² at cuts 32 and 64. Cuts 128, 256 and 512 passed the joint check. The last peak-only profile still reached ν = 6.000. The diagnostic exited 1. The original strict report reproduced byte for byte. Missing either grid now exits 2 before fitting.

#### C05 fixed-bias extension

For each seed from 1320000 to 1320007 run `gibbs_bias SEED target/cmc-1226-r12/frozen.json 4194304`. Compress each stream to `target/cmc-1226-r20/long/bias-SEED.jsonl.gz` and run `python3 -B CMC.rs/examples/gibbs_bias_audit.py target --extended`. The reader verifies the pilot-derived frozen table, the R11 reference, and every line of the original 2,097,152-step trajectory per seed. Only the scheduled length in the header changes. All eight prefixes matched. The effective number of independent chains remains eight.

After 32,768 warmup sweeps per chain, 15,793,479 of 33,554,432 measurements were retained. Minimum ESS values were 2,666.71 for the gas density, 13,218.23 for the liquid density and 53.91 for the box-order indicator. The three previously low order ESS values changed from 28.89, 22.35 and 25.36 to 93.32, 53.91 and 65.85. A separate real FFT with padding to twice the retained length agreed within 10⁻¹² for all eight order ESS estimates. Each chain made at least 38 retained passages in each direction. The largest of the nine absolute initial-side, split-chain and reference contrasts was 1.73 SE. The extended fixed-bias N = 152 diagnostic passed. The R12 budget still fails. Ordinary local dynamics and the extrapolation have separate tests.

#### C05 four-size collective sampling

Use `gibbs_collective SEED --physical --anchored --size N` for eight consecutive seeds per size, beginning at 2500000, 2500008, 2500016 and 2500024 for N = 637, 407, 280 and 152 respectively. The initial dense box is `SEED % 2`, its density is 0.625, the total volume is 5N and T* = 0.91. Each sweep includes 16 four-trial transfers and a particle-centered collective proposal of radius 0.90. After 81,920 warmup sweeps, record 393,216 measurements at N = 637 and 196,608 at every other size. Save gzip streams as `target/cmc-1226-r20/collective/g-SEED.jsonl.gz`. Run `python3 -B CMC.rs/examples/gibbs_collective_audit.py target --four-size --workers 8`.

| N | Minimum gas ESS | Minimum liquid ESS | Minimum order ESS | Direct passages by direction | Local flips |
|---:|---:|---:|---:|---:|---:|
| 637 | 84.03 | 1215.35 | 97.49 | 586 / 585 | 0 |
| 407 | 91.97 | 639.02 | 47.18 | 291 / 293 | 0 |
| 280 | 100.14 | 902.01 | 73.85 | 336 / 335 | 0 |
| 152 | 136.09 | 734.40 | 46.45 | 307 / 309 | 0 |

All 32 chains passed the mixing checks across 7,864,320 measurements. Each made at least 28 direct passages in each direction. All 3,042 direct passages occurred during collective proposals. The largest absolute half, start or reference contrast was 2.463 SE or less. The fitted intercepts differed from R10 and R11 by at most 2.016 combined SE.

The gas linear 1/N fit gave χ² = 11.22664 for two degrees of freedom (p = 0.003649). Omitting N = 637 or 152 moved the intercept by 5.566 or 4.450 full-fit SE, above the limit of 2. The liquid fit gave χ² = 2.01381 (p = 0.36535) and a maximum deletion shift of 1.192 SE or less. The four-size diagnostic exited 1. Passing the collective diagnostic alone would still leave the local reversal requirement open. The independent N = 189 normalization, six-size liquid discrepancy and multi-temperature coexistence curve remain unresolved.

#### C07 independent disorder and thermal histories

The new cohort uses D = 2600000 + 1000L + i for i = 0,…,31 at each of L = 6, 8, 10. Thermal seeds are D + 50000 and D + 200000. Each history uses the R11 schedule and budget. The 192 histories give 32 independent disorders per size. Average the two sets of moments for each disorder before forming ratios. The original and extended windows each use 2,000 whole-curve resamples with seed 20261226. Run `python3 -B CMC.rs/examples/spin_glass_independent.py --strict` with the registered design and all 48 group exports under `target/cmc-1226-r20/`.

All 48 paired thermal checks and the β = 0 tests passed. The smallest exchange acceptance was 0.32906. The minimum walker round-trip counts over the two histories were 10, 6 and 2 at L = 6, 8 and 10. The L = 6/8 point crossings were β = 0.88859 for Binder and 0.87027 for ξ/L. At L = 8/10 the ξ/L crossing was 0.82666. Binder had no point crossing in either window.

| β window | Unique 6/8 Binder | Unique 6/8 ξ/L | Unique 8/10 Binder | Unique 8/10 ξ/L | Joint unique |
|---|---:|---:|---:|---:|---:|
| 0.7–1.2 | 1244 | 1125 | 575 | 738 | 116 (5.80%) |
| 0.5–1.2 | 1478 | 1434 | 647 | 1194 | 347 (17.35%) |

Both joint counts fall below 1,900. The independent diagnostic exited 1. Its report reproduced byte for byte in isolation. The R11 decision comes from the digest-verified archive and remains separate from this cohort. The original 640-disorder pooled result is unchanged.

#### Round 20 regression and disposition

The isolated candidate based on `0e9333a` passed Rustfmt, development and Release Clippy with warnings denied, the minimal build, 27 Release example tests, 1,096 all-feature Release tests including ignored tests, and 1,016 default tests with 30 ignored. The project Python environment passed 189 tests with archived inputs and no skips. Without archives, project Python passed 140 and skipped 43. System Python passed 109 and skipped 80 without archives or NumPy.

The R11 strict percolation report, R12 fixed bias and R14 anchored collective reports reproduced byte for byte. Two R14 exports from the new binary (1520000 and 1530001) matched all 524,288 historical measurement rows and their headers. The paired R20 reports for conditional crossing, fixed bias, collective sampling and independent disorder matched byte for byte. The frozen six-report checks in `cmc_release.py` remain separate from the R20 diagnostics. The C04, C05 and C07 scientific prerequisites still fail. Their finite-system ratings remain unchanged.

### Round 21 joint replay and sensitivity checks

Run `python3 -B CMC.rs/examples/cmc_release.py --round20` from the workspace root. Without the flag the six historical inputs and output format stay unchanged. The expanded check also verifies the four R20 summaries, the R10 fluid reference and the independent disorder design. It refits the archived percolation points, recomputes both fluid decisions from chain summaries and repeats both 2,000-draw spin-glass analyses from the 48 group exports. It does not regenerate the underlying percolation fields or Gibbs trajectories. `history` contains the original decision and `diagnostics_passed` describes R20 alone. Both are required for the combined `passed` flag. Exit 1 denotes a scientific rejection. Invalid input exits 2 with empty stdout. The combined run exited 1 on both Python versions and produced identical output.

**C04.** The two cohorts and their pooled sample on two grids required 72 profile fits of 5,601 exponent values each, including overlapping windows. For a second calculation at the 32 cut, form the paired residual at each size and solve the 2×2 covariance system to obtain its quadratic form. All six sums match the archived joint χ² to within 10⁻⁸. In the pooled fine grid the contributions at L = 32 through 4096 are 40.26, 25.69, 7.95, 4.24, 11.15, 13.60, 18.89 and 14.02. These numbers describe a single fit. Changing the lower cut requires refitting.

**C05.** Run `.venv/bin/python -B CMC.rs/examples/gibbs_collective_influence.py --target target`. The QR calculation uses independent chain means and their absolute standard errors. Both full fits and all eight deletions reproduce the original weighted regression. Gas leverage is 0.759 at N = 637 and 0.917 at N = 152. At these endpoints the signed leave-one-out prediction errors divided by the combined observation and prediction SE are +3.304 and +3.029. The original intercept shifts are 5.566 and 4.450 full-fit SE.

For the retrospective check, train on the R20 four sizes and compare to the two R15 intermediate sizes. Include the common prediction covariance in the two-point quadratic form. These observations were already available before R20 and carry no new release authority.

| Density | N = 189 error (SE) | N = 243 error (SE) | χ² (2 df) | p |
|---|---:|---:|---:|---:|
| Gas | −0.943 | −0.860 | 1.201 | 0.54855 |
| Liquid | +4.916 | −0.392 | 29.835 | 3.32 × 10⁻⁷ |

**C07.** At L = 8 and 10, average the paired histories using `spin_glass_independent.paired_curves`. Remove one entire disorder curve at one size at a time, leaving the other size intact. Recompute each ratio with `spin_glass_audit.evaluate` and count roots with `crossings`. In each window all 64 deletions preserve zero Binder roots and one ξ/L root. For β = 0.7 through 1.2, the Binder differences divided by their pointwise jackknife errors range from +0.326 to +1.462. The deletion counts measure sensitivity to one disorder and do not enter the 2,000-draw joint rate.

The isolated Python replay passed all 196 tests with archived inputs and zero skips. Both interpreters passed all five release tests. A missing thermal group, a changed R20 summary or an invalid historical input returns exit 2 before writing a verdict. The historical report and the independent QR replay matched their comparison files byte for byte. This round changed Python and documentation only. The Rust results are from round 20.

### Round 22 input checks and volume quadrature

The R16–20 checks exercise malformed input through real subprocesses. The percolation cases include incomplete groups, invalid thresholds and damaged CSV data. The fluid checks include invalid object structure, truncated compression streams, missing fields and nonnumeric values. `gibbs_pressure.py --root` now uses the supplied archive. Spin-glass checks cover invalid histories and corrupt R11 reports before optional skips. `cmc_release.py --round20` also handles deeply nested JSON in individual disorder exports. These cases require exit 2 and empty standard output.

For the staged insertion records, the sampler moves by at most one stage per attempt. Each block must visit a contiguous set. Reaching a new set and traversing its range consume recorded edge crossings. Endpoint counts must admit the observed first and last blocks, directional totals and minimum number of alternations. The first endpoint observation initializes the counter even when the last warmup state was already an endpoint. Both R19 protocols previously accepted a corrupted zero-passage count as a scientific rejection. They now reject the record as invalid. The two intact 24-record reports retain their exact output and exit 1.

#### C05 volume resolution at N = 189

`target/cmc-1226-r22/volume-design.txt` specifies a retrospective check of the 32 ordinary R16 chains. The trajectory digests and phase means match the original records. The four-trial and one-trial arms each contribute 16 independent chain means over 3,145,728 frames. Across both arms, no frame in any of the six unresolved R19 cells had a box with at least the lower particle count of that link. The observed count supplies no independent probability bound for omitting the upper tail.

For each uniform volume grid on [125, 820], select the central quarter or eighth of each cell. Compare the mean sorted liquid density on those frames with the whole-chain mean. On the 16-cell grid the four-trial shifts were +0.002086 and +0.002244 (11.75 and 11.95 SE). The one-trial shifts were +0.002805 and +0.003017 (9.96 and 10.92 SE). The 32, 64 and 128-cell shifts were within 2.35 SE for both phases in both arms. The following check replaces interval selection with explicit midpoint evaluation.

`conditional-design.txt` specifies the follow-up on the eight R18 four-trial histories. The Rust experiment reproduced all 16,384 records, including both pressures and both conditional means. For a fractional configuration X, let q(X,v) contain both volume Jacobians and the Boltzmann factor. Use the original trapezoidal integral I(X) with spacing 0.25. If M denotes the midpoint sum including the cell width, estimate the density on each chain as the sum of M(qρ)/I over frames divided by the sum of M(q)/I. Here ρ is the greater of the two densities at each volume. This normalization accounts for the continuous-volume distribution of X. The table gives paired differences from the continuous conditional mean, with SE from eight chains.

| Midpoints | Mean M(q)/I | Density difference | SE | Difference / SE |
|---:|---:|---:|---:|---:|
| 16 | 1.080418 | +0.00221181 | 0.00083046 | +2.663 |
| 32 | 1.012809 | +0.00024083 | 0.00020664 | +1.165 |
| 64 | 0.998266 | −0.00000785 | 0.00004216 | −0.186 |
| 128 | 1.000015 | +6.89 × 10⁻⁷ | 7.93 × 10⁻⁷ | +0.868 |
| 256 | 1.000000 | −4.97 × 10⁻¹⁰ | 8.29 × 10⁻⁹ | −0.060 |

All five direct contrasts were within the registered 3 SE threshold. Changing the reference spacing to 0.5 changed any chain contrast by at most 1.89 × 10⁻⁹. The 16-point effect on these histories is large compared with the original liquid discrepancy. The R16 solver sampled continuous volumes, so its discrepancy remains open. The two checks share histories. Neither repairs the missing single-box weights or supplies ordinary reversals.

The local experiment directory retains `volume_support.py`, `conditional.rs`, `conditional_check.py`, the two designs, replayed observations and results. Run the Python files in the project environment. Compile `conditional.rs` with the same dependencies as `gibbs_pressure`, run seeds 1700000 through 1700007 and save each standard output as `quad-SEED.jsonl` before running `conditional_check.py`.

#### Round 22 regression

The isolated project interpreter passed 215 tests with archived inputs and zero skips. Without archives it passed 149 and skipped 56. System Python without archives passed 110 and skipped 105. All 4,096 generated valid stage walks satisfied the new constraints. Three tests of the separate Rust integration experiment covered periodic pair energy, the cutoff, ideal particle normalization and density. The production Rust sources were unchanged.

The historical and expanded release outputs, R17–20 percolation reports, both R19 insertion protocols and the R20 bias and collective reports matched their originals byte for byte. Only the extended bias check returned 0. The other nine returned 1. Historical failures and experiment-specific outcomes remain separate.

### Round 23 disjoint thermal histories and crossing sensitivity

`python3 -B CMC.rs/examples/spin_glass_segments.py --strict` verifies the R11 decision, the R18 report and all 19 input digests. The audit reconstructs production blocks 1–128, 129–256 and 513–640 for the two prespecified histories of each of four selected L = 10 disorders. Each segment has 65,536 sweeps. The 256 intervening blocks lack a midpoint checkpoint. Subtracting the earlier within-segment and between-segment sums of squares from the cumulative sum recovers the later block variance. All 2,352 second and fourth moments agree with the incremental histograms. The original walker completed 0, 0, 3 and 5 cumulative trips at blocks 128, 256, 512 and 640. The diagnostic exited 1.

| Comparison | All 49 temperatures | Cold end, β ≥ 1 |
|---|---:|---:|
| Same history, disjoint one-SE intervals | 1,656 / 4,704 | 554 / 864 |
| Independent histories, difference above 3 combined SE | 219 / 2,352 | 130 / 432 |
| Late segment against each earlier segment, mean shift above 3 SE over four disorders | 7 / 392 | 0 / 72 |

At the cold end the three successive segments had 7, 52 and 71 independent-history differences above 3 nominal SE out of 144 each. The last segment's largest was 7.61 SE for the minimum-mode structure factor at β = 1.2, disorder 1110424. The paired estimate first averages the two histories of each disorder. Its small sample and the correlated comparisons limit interpretation.

The two R19 traces confirm all 784 reconstructed mean and SE pairs in the first two segments. In those histories the median effective count at the cold end was 20.10 of 128 blocks. Adjusting each segment SE by the square root of twice its estimated integrated autocorrelation time reduced the count of disjoint intervals from 24 to 3 out of 72 at the cold end and from 142 to 56 out of 392 overall. The late segment lacks ordered records. Its errors remain nominal.

The precision sensitivity calculation preserves each observed mean vector and multiplies the centered bootstrap fluctuations of the moments by a common factor before recomputing both ratios. At factor 1 the two windows reproduce all root categories, joint counts and decisions for R11 and R15. Each row uses the same 2,000 draws per cohort. The L = 8/10 point curves have no crossing for either observable in either cohort. The calculation holds these estimates fixed and does not predict future observations.

| Error factor | R11 original / extended | R15 original / extended |
|---|---:|---:|
| 1 | 437 / 447 | 297 / 305 |
| 1/√2 | 292 / 293 | 161 / 163 |
| 1/2 | 122 / 122 | 50 / 50 |
| 1/√8 | 33 / 33 | 2 / 2 |
| 1/4 | 3 / 3 | 0 / 0 |
| 1/√32 | 0 / 0 | 0 / 0 |

Run `trace_check.py` and `precision.py` in `target/cmc-1226-r23/` from the repository root with `PYTHONPATH=CMC.rs/examples OPENBLAS_NUM_THREADS=1 .venv/bin/python -B` followed by the script path. The two designs and the output files `trace.json`, `precision.json` and `segments.json` reside there. R20 remains separate.

The shared reader verifies the zero-mode standard error against the overlap second moment, bounds total energy by 3L³ in magnitude and applies the Rust Parseval bound to the lowest modes. Five internally consistent but physically invalid exports and deeply nested JSON now exit 2 with empty stdout. The R18 thermal and combined release reports retain their original bytes and exit 1. The isolated project Python suite passed 220 tests with zero skips in 469.468 seconds. No production Rust code changed in this round.

### Round 24 staged insertion and host structure

The experiment used the six unresolved R19 links and the k = 0, 100 controls. Each of the three arms used two independent seeds per link. Each chain equilibrated for one million attempts at stage zero and three million with frozen weights, followed by 20 blocks of one million attempts. The 48 chains contributed 960 million production attempts. R19 histories supplied training data only. The audit used the original bidirectional edge, trip, endpoint, half-chain and replicate tests. `audit_window` accepts a specified seed and block size. The historical command still derives both from its fixed design.

| Frozen bias and translation rule | Controls passed | Difficult pairs passed | Round trips | Zero-trip chains | Blocks visiting both endpoints |
|---|---:|---:|---:|---:|---:|
| R19 bias for the corresponding bank | 2/2 | 0/6 | 147 | 5/12 | 91/240 |
| Bias corrected by R19 stage occupancy | 2/2 | 0/6 | 235 | 3/12 | 128/240 |
| Corrected bias with extra local host updates | 2/2 | 0/6 | 320 | 3/12 | 126/240 |

The last three columns exclude controls. The correction averages the centered bias minus log occupancy over pilot chains visiting all stages. At volume 146.71875 and k = 188 only one pilot qualified. For local updates half the translation choices select a host within 1.5 of the tagged particle. Rejecting exits keeps the set of eligible hosts identical on forward and reverse proposals. The remaining translations retain unrestricted access.

At volume 146.71875 and k = 140 the corrected-bias runs completed 62 and 40 trips. Their log-ratio estimates were −4.292 and −6.936, separated by 8.31 nominal combined SE. With local moves the counts were 88 and 73, and the estimates differed by 6.06 nominal combined SE. The stage counts alone miss a difference in host structure.

For both corrected arms at k = 100, 140 and 188, replaying 12 chains reproduced each original output byte for byte. We saved 400 host configurations per chain. For each frame we measured host-only LJTS energy per host and the maximum normalized power |Σ exp(2πi h·x/L)|²/k² over 584 mode pairs with 16 ≤ |h|² ≤ 49. Within each exact stage we subtracted bank 1 from bank 0, retaining stages with at least five samples per bank and weighting each by the smaller count. At k = 100 the absolute power contrasts were below 0.003. At k = 140 the energy and power contrasts were −0.2653 and +0.3605 over 22 stages for the corrected bias, then +0.2102 and −0.3013 over 24 stages with local updates. At k = 188 only two and one stages qualified, respectively. These correlated frames describe structural differences. They provide no equilibrium phase assignment or tail bound.

The independent calculation on frame 200 of each chain used all 1,168 signed modes and direct pair sums. Maximum absolute discrepancies were 4.44 × 10⁻¹⁶ for power and zero for energy. Both experimental builds passed the four sampler checks. The two Python interpreters passed six window tests each, reproduced identical R24 decisions and the isolated Gibbs suite passed all 99 tests with zero skips. Both R19 reports reproduced byte for byte. The production Rust sampler was unchanged.

The protocols, raw chains, frames, scripts and logs reside in `target/cmc-1226-r24/`. From the repository root, run `PYTHONPATH=CMC.rs/examples python3 -B target/cmc-1226-r24/report.py` for the diagnostic (exit 1) and `OPENBLAS_NUM_THREADS=1 .venv/bin/python -B target/cmc-1226-r24/structure.py` for the structural comparison. These single-box measurements leave the original two-box release criteria unchanged.

## Test suite summary (2026-10-09 snapshot)

| Layer | Tests | Runtime |
|-------|-------|---------|
| Default (`cargo test`) | 345 | ~60s |
| Long stochastic (`--ignored`) | 17 | ~40s |
| **Suite total** | **362** | (+136 lib unit tests) |

## Per-solver validated domain

### Local Metropolis (`MetropolisCore`)
- **Validated:** Ising S=1/2 on chain/square/hypercubic graphs, PBC and OBC; q-state Potts (q=3,4) via cross-solver and β=0/strong-coupling limits
- **Observables:** ⟨E⟩, ⟨m²⟩ vs exact enumeration (N=2,3,4,8)
- **Detailed balance:** Direct DB verified on N=2 (1e-15 precision)
- **Ergodicity:** 16-seed z-score framework (|z|<4, no systematic bias)
- **Connectivity:** Explicit Markov chain strongly connected on N=2
- **Cross-solver:** Agrees with Wolff and SW within 3σ on 8×8 Ising; continuous-spin cross-solver XY (O(2)) and Heisenberg (O(3)) vs Wolff on 8×8 (pooled |z|<4 at β=0.7/0.9 and 0.5/0.9); 8×8 q=3 Potts 4-solver agreement (see Potts section)
- **Frustrated:** AFM XY triangle (J<0): full equilibrium vs spectral quadrature reference — ⟨E⟩ and chirality ⟨κ²⟩ at β=1,3 (per-seed |z|<3, ground-state algebra exact)
- **NOT validated:** —

### Wolff cluster (`WolffCore`)
- **Validated:** Ising S=1/2, XY (O(2)), Heisenberg (O(3)) on chain/square; q-state Potts q=3,4 (2026-08-19)
- **Observables:** ⟨E⟩ vs exact enumeration, Langevin/Bessel-ratio analytic limits; Potts ⟨E⟩, ⟨m²⟩, C vs full q^N enumeration (N=4, 8; β=0.3/0.8; per-seed |z|<4, pooled Σz gate)
- **Detailed balance:** Direct DB verified on N=3
- **Ergodicity:** 16-seed z-score, strongly connected on N=2
- **NOT validated:** —

### Swendsen-Wang (`SWCore`)
- **Validated:** Ising S=1/2 on chain/square; q-state Potts q=3,4 (2026-08-19); continuous O(2)/O(3) cluster updates (2026-08-19, see below)
- **Detailed balance:** Direct DB verified on N=2 (50k samples/state)
- **Exact equilibrium:** Potts ⟨E⟩, ⟨m²⟩, C vs full q^N enumeration on N=4/N=8 at β=0.3/0.8 (16-seed z-scores); β=0 exactly-uniform state distribution (⟨E⟩ = −JΣw/q closed form)
- **Continuous spins (2026-08-19):** XY 4-ring vs exact spectral quadrature — ⟨E⟩, ⟨m²⟩, ⟨cos Δθ⟩ at β ∈ {0.6, 1.2}, 8 seeds, |z| < 4 per seed, |z̄| < 2; O(3) 4-ring analytic limits (β→0: ⟨E⟩ = 0 and ⟨m²⟩ = 1/N exactly; β=8 spin-wave ⟨E⟩ = −J·N + (N−1)/β); cross-solver vs Wolff on 8×8 O(2)/O(3) at β=0.9 (pooled |z| < 4 on ⟨E⟩ and ⟨m²⟩) — `sw_continuous.rs`
- **Ergodicity:** Strongly connected on N=2
- **Cross-solver:** Agrees with Metropolis within 3σ on 8×8; 8×8 q=3 near βc = ln(1+√3) 4-solver agreement
- **NOT validated:** —

### Heat bath — discrete (`HeatBathCore`)
- **Validated:** Ising S=1/2; q-state Potts q=3,4 (2026-08-19)
- **Detailed balance:** Direct DB verified on N=2
- **Exact energies:** ⟨E⟩ and ⟨m²⟩ vs exact enumeration on N=4 and N=8 at β=0.3/0.8 (16-seed z-scores, max|z|<2.5); Potts adds ⟨E⟩, ⟨m²⟩, C on N=4/N=8 (2026-08-19)
- **NOT validated:** —

### Heat bath — continuous O(N) (`ContinuousHeatBathCore`)
- **Validated:** O(3) uniform-on-sphere at β→0 (⟨s_α⟩≈0, ⟨s_α²⟩≈1/3)
- **Finite-T conditional distribution:** single-spin ⟨cosθ⟩/⟨cos²θ⟩ vs exact O(2) Bessel ratio I₁(x)/I₀(x) and O(3) Langevin coth(x)−1/x at x ∈ [0.2, 5]; analytic anchors (limits at small/large x, Bessel recurrence) to 1e-4–1e-12; two-spin XY pair equilibrium matches the conditional moment (rotational invariance)
- **NOT validated:** — (finite-T distribution and XY validated 2026-08-14; lattice-scale O(N) cross-solver via Metropolis-vs-Wolff above)

### Microcanonical over-relaxation (`MicrocanonicalCore`)
- **Validated:** Energy conservation to 2e-10, unit norm preservation to 3e-12 (long sweeps)
- **Reflection-map identities (2026-08-19, machine precision):** R(s) = 2(s·ĥ)ĥ − s is an exact involution (R∘R = id, 1e-15), norm-preserving (1e-15), preserves the local-field projection (bond energies unchanged, 1e-15), and is an isometry with |Jacobian| = 1 — O(2): θ' = 2φ − θ exactly (residual < 1e-14); O(3): the map matrix 2ħħᵀ − I is orthogonal with det = +1 (π rotation about the field axis; the field direction is fixed, the orthogonal plane reversed). A deterministic involutive isometry satisfies detailed balance against any rotation-invariant measure: T(s→s') = T(s'→s) = 1
- **Kernel ≡ the reflection map (2026-08-19):** with the sequential visit schedule the kernel sweep is bit-identical to the manual per-site reflection, and every transactional update reports |ΔE| < 1e-12 (per-update machine-precision conservation; `energy_error` after full sweeps ≤ 1e-12)
- **Composition equilibrium (2026-08-19):** Hybrid(Metropolis, Microcanonical) on the XY 4-ring vs exact spectral quadrature (zero mode factored, grid-doubling anchored) — ⟨E⟩, ⟨m²⟩, ⟨cos(θ1−θ3)⟩ at β ∈ {0.6, 1.2}, from hot and cold initializations, 8 seeds, |z| < 4 per seed, |z̄| < 2 per observable
- **Cross-solver (2026-08-19):** the composition vs Wolff on 8×8 O(2) and O(3) at β=0.9 (pooled |z| < 4 on ⟨E⟩ and ⟨m²⟩)
- **Analytic limits in composition (2026-08-19):** β→0 gives exactly ⟨E⟩ = 0 and ⟨m²⟩ = 1/N; β=8 approaches the spin-wave result ⟨E⟩ = −J·N + (N−1)/(2β) (tolerance 0.05; anharmonic remainder O(β⁻²)) with ⟨m²⟩ → 1
- **Physics note:** over-relaxation alone is deterministic and energy-conserving, hence **not ergodic** — this is physics, not a defect; the validated production mode is composition with an ergodic kernel (`over_relaxation.rs`)
- **NOT validated:** —

### Hybrid (`HybridCore<A, B>`)
- **Validated:** Hybrid(Metropolis, Wolff) ⟨E⟩ and ⟨m²⟩ vs exact enumeration on 4-site Ising (p2_remaining)
- **All Ising pairwise compositions (2026-08-19):** every pairing of the four Ising-capable kernels — Metropolis+Wolff, Metropolis+SW, Metropolis+HeatBath, Wolff+SW, Wolff+HeatBath, SW+HeatBath — vs full 2^4 enumeration on the 4-site ring at β=0.5: ⟨E⟩, ⟨m²⟩ and C = β²(⟨E²⟩−⟨E⟩²), 8 seeds each, |z| < 4 per seed, |z̄| < 2 per combo, pooled one-sided Σz gate across the matrix
- **Composition boundary semantics (2026-08-19):** same-seed determinism; Hybrid(A, B) ≡ manual `A; B` sequencing bit-for-bit; `repetitions(2, 3)` ≡ `A; A; B; B; B`; the nested combinator closure Hybrid(A, Hybrid(B, C)) ≡ `A; B; C`
- **Continuous compositions (2026-08-19):** O(2) Wolff+SW, Metropolis+Wolff and Metropolis+ContinuousHeatBath vs a pure-Wolff reference on 8×8 at β=0.9 (pooled |z| < 4 on ⟨E⟩ and ⟨m²⟩); Metropolis+Microcanonical validated in the microcanonical section (quadrature, limits, Wolff cross-solver)
- **NOT validated:** —

### MultiSpinIsing (64-replica bit-parallel, `MultiSpinIsing`)
- **Validated:** 8-site exact enumeration cross-check (`p2_validation.rs`); acceptance LUT anchors, PT weight ratio, per-replica array observables (lib tests)
- **Multi-seed z coverage (2026-08-19):** 8-site PBC chain, β ∈ {0.4, 0.8}, 8 seeds — ⟨E⟩, ⟨m²⟩ and C = β²(⟨E²⟩−⟨E⟩²) vs full 2^8 enumeration, |z| < 4 per seed, |z̄| < 2 per (β, observable), pooled one-sided Σz gate
- **All 64 replicas ensemble-consistent (2026-08-19):** the `Energy_replica` array observable (averaged over replicas and time) matches the same exact ⟨E⟩ (|z̄| < 1) — replica 0 is not special; the replicas are exchangeable valid Metropolis chains
- **Cross-solver (2026-08-19):** vs scalar per-site `MetropolisCore` on identical physics (same lattice, β, J) at both temperatures — pooled cross-solver z on ⟨E⟩, ⟨m²⟩ and ⟨|m|⟩, all |z| < 4 (`multispin_cross_solver.rs`)
- **NOT validated:** —

### Wang-Landau (`WangLandauCore`)
- **Validated:** DOS matches exact 4×4 Ising enumeration (un-ignored, ~11s)
- **Validated:** 2-site exact DOS levels/degeneracies
- **Validated:** Canonical reweighting recovers exact ⟨E⟩
- **BinnedAxis production run:** binned DOS vs exact binned degeneracies (8-level weighted 6-ring, 14-bin axis; per-bin |Δln g| RMS 0.013, gate 0.05); canonical reweighting ⟨E⟩(T) at 3 temperatures vs exact (|z|≤1.2); flat-histogram-only route error floor documented (RMS ≤0.1)
- **Convergence robustness (2026-08-19):** an unattainable `minimum_visited_fraction` (more visited bins demanded than physically reachable) terminates loudly with `WangLandauTermination::UnreachableBins` after the discovery plateau is established (500 stalled flatness checks), instead of silently burning sweeps to the maximum-sweep guard; checkpoint round-trips the failure and its evidence; version-1 checkpoints without the stall fields still load
- **NOT validated:** —

### Multicanonical / umbrella (`EnergyBiasCore`)
- **Validated:** Transactional rejection, bias algebra, axis boundaries
- **Validated:** Discrete DOS reweighting matches enumeration
- **Full MC-vs-exact:** real EnergyBiasCore sampling with exact-DOS bias on the 6-site ring — ⟨E⟩(T), ⟨m²⟩(T) at β ∈ {0.2, 0.5, 1.0} (max|z|=3.4 over 16 seeds, |z̄|≤0.65), full P(E) at β=0.5 within 4σ binomial band (TV distance 0.005 vs gate 0.02), biased histogram flatness ≥0.90 (canonical would give 0.003)
- **NOT validated:** — (full MC distribution validated 2026-08-14; experimental status lifted)

### Worm (Ising HT graph) (`WormKernel`)
- **Validated:** HT graph partition identity matches spin enumeration
- **Validated:** Graph energy estimator matches exact spin energy
- **Validated:** Hastings reciprocity, endpoint correlation
- **Cross-solver (2026-08-19):** 4×4 square ⟨E⟩ at β=0.44 agrees with spin Metropolis within pooled 4σ
- **Multi-component lattices supported (2026-08-19, second pass):** the HT-graph ensemble factorizes over connected components, so `IsingGraphWormMC::from_lattice` / `IsingGraphWormEnsemble` (`src/worm/ensemble.rs`) run one independent two-defect worm per component on domain-separated derived streams (`carlo_rs::RngStreamKey`, component index in the replica field; one salt per component per sweep from the shared context stream, so no RNG state is hidden from a checkpoint). Observables combine additively; total energy is measured under the all-physical conditioning (the product ensemble is preserved); endpoint correlations are per component (cross-component pairs have no worm estimator — they factorize to zero); isolated sites form trivial components sampled exactly by the empty graph. Validated vs full 2^8 spin enumeration on a 4-ring + 3-chain + isolated-site lattice (total and per-component ⟨E⟩, two-point correlations, and ⟨m²⟩ reconstructed from the worm pair correlations); partition identity Z_spin = 2^N Π cosh(βJ_e) Π_c Z_graph,c at 1e-10; cross-solver vs spin Metropolis on two disjoint 4×4 squares (pooled |z| < 4); v2 multi-component snapshots round-trip bit-exact trajectories, v1 single-component snapshots still load (and are rejected loudly for multi-component ensembles)
- **Input rejection:** genuinely invalid input is still rejected loudly at construction — empty lattice, non-finite/negative β, non-finite coupling, `J · weight < 0` on any edge, self-loops. The raw `IsingGraphWormModel` + `WormKernel` pair additionally requires a **connected** lattice: its single defect pair would silently freeze the other components, so `IsingGraphWormModel::new` rejects disconnected input for direct users while the ensemble adapter handles it by decomposition
- **NOT validated:** multi-defect / multi-leg (multi-component) worm algorithms — not implemented; the kernel is a two-defect kernel by design (documented in `worm` module docs)

### Kawasaki dynamics (`KawasakiCore`)
- **Validated:** Signed magnetization conservation (exact)
- **Validated:** Energy decreases on cooling (directional)
- **Validated:** High-T equilibration
- **Quantitative equilibrium:** sector-restricted exact validation — BFS over the exchange graph from the initial state pins the reachable fixed-M sector (full sector on 4-ring M=0 and 8-ring M=+2; no hidden invariants), exact sector Boltzmann reference, ⟨E⟩ at β=0.3/0.8 with multi-seed |z|<2.4; sector ⟨E⟩ demonstrably ≠ canonical ⟨E⟩ (0.08 vs −3.20 at β=0.8)
- **NOT validated:** — (quantitative equilibrium validated 2026-08-14; superseded a physically-wrong cross-seed zombie test, see Known issues 3)

### BKL / n-fold-way (`BklIsingKernel`)
- **Validated:** Exact-trajectory reproducibility (bit-exact checkpoint)
- **Validated:** Fixed-time sampling matches exact small-Ising energy
- **Long-time equilibrium:** residence-time-weighted ⟨E⟩ and ⟨m²⟩ vs exact enumeration on N=4 and N=8 at β ∈ {0.2, 0.6, 1.0} (8 seeds; per-seed stderr from time-blocked means — per-visit averaging is length-biased and would be wrong, the estimator is pinned explicitly)
- **NOT validated:** — (long-time equilibrium validated 2026-08-14)

### Gillespie (`GillespieKernel`)
- **Validated:** Rate selection + exponential wait-time mean
- **Validated:** Absorbing-state clock advance
- **Multi-state equilibrium:** 3-state asymmetric CTMC — occupancy fractions vs exact stationary π (solved in-code via Cramer, πQ=0 verified to 1e-12); π = (0.1955, 0.4965, 0.3080); plus Ising-via-Gillespie ⟨E⟩ vs exact at β=0.6 (|z|≤2.1)
- **NOT validated:** — (multi-state equilibrium validated 2026-08-14)

### Event chain (`HardSphereEventChain`)
- **Validated:** Collision geometry, lifting at exact collision, PBC wrapping
- **Validated:** Snapshot restore
- **Equation of state:** contact-value identity Z = 1 + 2η(1−1/N)g(σ⁺) — event-chain collision rate (sausage average + Richardson extrapolation over chain lengths 1σ/2σ) reproduces the exact hard-disk virial series through B₃ (B₂ = πσ²/2, B₃ = 1.9295σ⁴) at η = 0.04/0.07 within 4σ; B₃ constant independently cross-checked by Mayer triple-integral MC (4σ)
- **Cross-solver:** g(σ⁺) at η=0.2 agrees with particle Metropolis NVT shell estimator within pooled 4σ (both in literature window 1.15–1.5); long variant adds η=0.12 and η=0.3
- **NOT validated:** — (EOS and pressure validated 2026-08-14; experimental status lifted)

### Particle NVT (`ParticleMetropolisCore`)
- **Validated:** Two-particle analytic pair energy
- **Validated:** Energy distribution vs quadrature
- **Validated:** Cache integrity, fixed-seed reproducibility
- **NOT validated:** Multi-particle EOS

### Particle NPT (`ParticleNptMetropolisCore`)
- **Validated:** V increases when P decreases (directional)
- **Validated:** V(P1)/V(P2) > 1.02 (non-trivial response)
- **Validated:** Finite-N ideal gas exact: ⟨V⟩ = (N+1)kT/P (long test, `npt_ideal_gas_volume_matches_finite_n_exact`)
- **Resolved:** Earlier "equilibrium volume mismatch" was a missing finite-N correction in the reference formula, not a solver bug

### Particle μVT (`ParticleGrandCanonicalCore`)
- **Validated:** N increases with μ (directional)
- **Validated:** N(μ1)/N(μ2) > 1.02 (non-trivial response)
- **Validated:** Ideal gas Poisson ⟨N⟩ exact (long test, `muvt_ideal_gas_particle_number_matches_poisson_most_probable`; plus `ideal_gas_grand_canonical_number_mean_is_poisson`)
- **Resolved:** Same finite-N reference correction as NPT

### Rigid molecule (`MolecularMetropolisCore`)
- **Validated:** Bond-length preservation, geometry preservation
- **Equilibrium distribution:** three analytic cases against in-code quadrature references through the real solver (translation + plane-rotation moves): two-molecule pair ⟨U⟩ and bound fraction (1D Simpson); dumbbell+atom probe nematic ⟨cos 2α⟩ and ⟨U⟩ (2D midpoint); rotor-pair alignment ⟨cos 2Δθ⟩ across a coupling sweep ε=1→3 (linear response → saturation, the Langevin-x analog; max|z|=1.26 default, 7-coupling long variant max|z|=1.7). Thermalization-length pitfall documented (20k+ sweeps needed at strong coupling)
- **External field (2026-08-19):** one-body dipolar term `DipolarExternalField` (per-atom charges, wrap-safe minimum-image dipoles, non-neutral molecules rejected loudly); free-rotor equilibrium vs the analytic Langevin-dipole answers through the real kernel — 2D: ⟨cosθ⟩=I₁(x)/I₀(x), ⟨cos²θ⟩=(1+I₂/I₀)/2; 3D: ⟨cosθ⟩=L(x), ⟨cos²θ⟩=1−2L(x)/x; x=βpE grid 0.5–5, per-seed |z|<4; machine-precision identity `external_field_energy = −E·μ` (1e-12) every sweep
- **NOT validated:** — (external-field Langevin case validated 2026-08-19)

### Read-only topology capability (`GraphView`, F1, Experimental, 2026-09-03)
- **Owned/borrowed parity:** `CsrLattice` and `BorrowedUndirectedCsr` agree on vertex/edge counts, physical endpoints, and every incidence for a fixture combining disconnected components, isolates, parallel edges, and a self-loop.
- **Representation invariants:** constructor tests reject missing/nonzero/decreasing/wrong-end offsets, incidence length mismatch, out-of-range neighbors/edge IDs/endpoints (including `usize::MAX` edge ID), incidence-to-endpoint mismatch, incorrect physical-edge multiplicity, two same-direction incidences, a third self-loop incidence, and a large unreferenced edge table. Empty borrowed graphs are explicitly valid as `offsets = [0]`; private helper coverage checks reportable validation-capacity overflow.
- **API invariants:** IDs are publicly produced only by the current view, have checked dense bounds and transparent `usize` layout, but carry no graph provenance. The public incidence contract requires only `Iterator`; directed out/in signatures and their compile fixtures remain crate-private pending D1.
- **Validation memory:** temporary scratch is one byte per physical edge via `try_reserve_exact` and is dropped before returning the zero-payload borrowed view. Reportable reserve failures return `ValidationCapacity`; abort-on-OOM allocators remain outside the recoverability claim.
- **Performance:** the repeated three-path `topology_view` benchmark records no >5% regression for generic owned or generic borrowed edge/incidence scans. The allocation probe measures constructor scratch separately and records zero allocations/bytes across 128 post-construction scans; machine-specific results are in [PERCOLATION.md](PERCOLATION.md). No CI timing threshold.
- **Directed CSR:** D1 has since been validated independently (see the family matrix). The independently reviewed topology-generic F3 analyzer and the F4 `StaticPercolationMC` composition remain Experimental until the platform merges into `dev`.

### Activity configuration and Bernoulli laws (F2, Experimental, 2026-09-03)
- **Ownership and API:** `StaticConfiguration` owns only private vertex/edge masks. The mask type, `law` module, concrete variants, and storage counters are not public; reviewed configuration/activity/probability/law entry points are selectively re-exported.
- **Validation and atomicity:** `Probability` rejects NaN, infinities, and values outside `[0, 1]`. Sampling checks configuration and every heterogeneous-field length before mutation or RNG consumption. Unit tests preserve the complete logical activity
configuration after a mixed edge-length error and compare the next 16 RNG words against an untouched clone. Uniform site, bond, and all four mixed `p=0/1` combinations consume no RNG; heterogeneous fields claim only per-element endpoint skipping.
- **Correctness:** unit tests cover exact endpoints, fixed-seed reproduction, pure/mixed reductions, borrowed/owned fields, a fixed-RNG heterogeneous reference, zero-size borrowed graphs, ID bounds, stale clearing, and resize/capacity reuse.
- **Statistical:** `tests/physics/percolation_law_zscore.rs` runs 16 seeds by default, scaled through the full `SCUTTLE_ZSCORE_SEEDS=1..=4096` range, with 512 samples/seed. Each of six domains (uniform site, uniform bond, uniform mixed vertex/edge, heterogeneous mixed vertex/edge) has one aggregate gate over all seeds. For probabilities `p_i`, the exact total moments are `mean = seeds * samples * sum(p_i)` and `variance = seeds * samples * sum(p_i * (1-p_i))`; uniform fields reduce to the binomial formula and heterogeneous fields are Poisson-binomial. Each aggregate requires `|z| < 4.5`; across six approximately normal gates this gives a family-wise false-alarm probability of about `4.1e-5`. A zero-variance field instead requires exact equality. No per-seed maximum, sign-fraction, or pseudo-exact dispersion gate is used.
- **Performance:** uniform endpoint probabilities use logical all/none states without RNG loops. The 14-ID `percolation_laws` Criterion target isolates sampling with correct `V`, `E`, and `V+E` throughput denominators. Across 25 law/topology allocation records, the probe
reports zero allocations/bytes for 128 post-warmup iterations of site, bond,
mixed, heterogeneous mixed, and two-sample endpoint switching. Recorded measurements are in [PERCOLATION.md](PERCOLATION.md).
- **Limitations:** the API passed F2 review but remains provisional and
  Experimental until the platform merges into `dev`. Heterogeneous fields were
  an Experimental F2 substrate until N1 promoted them to the Validated
  heterogeneous family (see the N1 section below). Network observables have separate validation records. The independently reviewed F3 analyzer/workspace and the F4 adapter compose into the Validated static family (see below).

### Undirected component analyzer (F3, Experimental, 2026-09-03)
- **Semantics and API:** `analyze` composes `UndirectedGraphView`, `VertexActivity`, and `EdgeActivity` without a mode enum. An active physical edge is counted and joined only when its edge and both endpoints are active; self-loops count once. `ComponentSummary` reports active vertices/edges, component count, canonical-minimum largest identity with deterministic lowest-ID tie breaking, largest size, and raw `M2`. `AnalysisResult<'_>` borrows reusable query outcomes and optional labels from `ComponentWorkspace`, preventing another analysis while results are live.
- **Boundary queries:** construction from raw indices validates range before allocation, sorts and removes duplicates, accepts empty sets (always false), and defines overlap as crossing when an active common vertex exists. Several queries are answered from one component result without cloning query storage per sample.
- **Reference and edge cases:** eight F3 integration-test entries include exhaustive 2x2 configurations for site/bond/mixed activity; 7 topologies x 3 laws x 128 seeded configurations against an independent incidence/stack flood fill; owned/borrowed CSR parity; self-loops, parallel edges, disconnected graphs, isolates, empty borrowed CSR, overlap, empty/duplicate/multiple queries, all summary fields, labels partition, edge-order-independent identity, typed vertex/edge/query errors, and grow/shrink/labels/query workspace reuse. An internal unit test forces the query generation stamp through `u64::MAX` and verifies clearing before reuse.
- **Atomicity:** activity and query dimensions are validated before workspace mutation. Capacity errors are typed; successful earlier `try_reserve` calls may retain capacity if a later reserve fails, but no partial scientific result is returned. Abort-on-OOM allocators remain outside the recoverability claim.
- **Performance:** 15 allocation records (5 topologies x 3 laws, 128 post-warmup sample+analyze calls each) report zero allocations and zero bytes per sample after `ComponentWorkspace::prepare`, versus the retained F0 reference's 7 allocations / 86,016 bytes per sample. Feature-gated audit accounting measures all six workspace Vec capacities as 196,609 bytes at V=4096, Q=1, labels enabled, exactly matching allocator-observed prepare bytes. The 48-ID Criterion run reports samples/s and edges/s and compares every topology/law against an equivalent independent flood fill after 128-sample parity. Fresh-process Linux `/proc` probes record square and sparse-ER process `VmHWM`; full data are in [PERCOLATION.md](PERCOLATION.md).
- **Maturity and limits:** passed independent review and engineering gates; still Experimental. F4 now composes this analyzer into `ObservablePlan` observables and the `StaticPercolationMC` adapter (see below).

### Static observables and production adapter (F4, `StaticPercolationMC`, Validated — review passed, 2026-10-02)
- **Observable semantics:** `ObservablePlan` explicitly requests `ActiveVertexCount`, `ActiveEdgeCount`, `ComponentCount`, `LargestSize`, `GiantFraction` (denominator fixed to total topology `V`), `RawSecondMoment` (`M2 = sum s_i^2`, unnormalized, largest included), and `FiniteClusterSusceptibility`. The susceptibility removes exactly one largest component per sample — equal sizes choose the canonical lowest identity, matching the F3 tie policy — before averaging, so it cannot be reconstructed from separately aggregated means (unit-tested counterexample against the ratio of means). `chi = (M2 - S_max^2)/(V_active - S_max)`; samples with a zero denominator are undefined: the chi scalar is not written for them (its `n_bins` counts only defined samples), while the always-recorded `FiniteClusterSusceptibilityDefined` indicator (0/1 per sample) keeps the defined fraction explicit in `results.json`. Boundary queries record `BoundaryCrossing0`, `BoundaryCrossing1`, ... in plan order. Labels are intentionally not part of the plan; `analyze_with_labels` serves direct label consumers.
- **Conversion policy:** moment observables convert u128 sums of squares up to `V^2` into f64. Plans whose topology could exceed the exact 2^53 f64 integer range (V > 94,906,265) are rejected at construction (`ObservablePlanError::InexactMomentConversion`) for both `RawSecondMoment` and the susceptibility numerator, so no silent precision loss is possible.
- **Adapter composition:** `StaticPercolationMC` composes an owned `CsrLattice`, the uniform `StaticLaw` enum (site/bond/mixed, only at this adapter boundary), `StaticConfiguration`, a prepared `ComponentWorkspace`, and the `ObservablePlan`. `sweep()` only resamples occupancy; `measure()` analyzes with the preallocated workspace and records exactly the planned scalars. Borrowed graphs and custom laws bypass the adapter through `analyze` or `Run::from_parts()`.
- **Parameter schema:** `mode` site/bond/site-bond with strict `p` vs `p_site`/`p_bond` mutual exclusion; lattice parameters reuse the standard builders; `pbc` defaults to `false`; spanning defaults are square left/right columns and chain endpoints, everything else requires explicit `spanning_from`/`spanning_to` comma lists (always both, or the adapter is constructed directly with a `BoundaryQuery`); `observables` defaults to the full plan. Invalid modes, probabilities, observable names, site lists, mismatched dimensions, and missing probabilities are typed rejections (unit-tested error paths).
- **Migrated validation:** every PR #4 asset now runs against the final API in `tests/physics/percolation.rs` (14 tests, 2 `#[ignore]` long) — 2x2 exhaustive enumeration vs hand-derived moments, site spanning polynomial, mixed closed form `2 p_s^2 p_b - p_s^4 p_b^2`, mixed-to-pure reduction identities, p = 0 / p = 1 occupation extremes, chain closed forms, union-find vs flood-fill parity across seven topologies x three modes, crossing monotonicity (pure and per-probability mixed), scheduler 2x2 exact moments, scheduler chain closed forms, fixed-seed bitwise reproduction, and the ignored 32x32 bond p_c = 1/2 and 16^3 cubic critical-bracket long tests. `tests/physics/percolation_zscore.rs` gates `BoundaryCrossing0` and `LargestSize` for site, bond, and mixed modes over 16 default seeds (SCUTTLE_ZSCORE_SEEDS-scalable, |z| < 4, |zbar| < 1.5, no one-sided bias).
- **New F4 coverage:** per-sample tie exclusion (canonical largest), no-active-vertices and V=0, single-giant-component undefined chi, multi-finite-cluster values, per-sample exclusion vs ratio-of-means counterexample, undefined-chi Results behavior and indicator counts under the scheduler, JSON schema and observable selection, and the full FromParams rejection matrix. Adapter unit tests (observable.rs + carlo.rs) add 10 cases; the whole percolation unit+integration set is green with `SCUTTLE_ZSCORE_SEEDS=64`.
- **Performance:** 15 adapter allocation records (5 topologies x 3 laws, 128 post-warmup sweep+measure cycles each) report 0.000 allocations and 0.000 bytes per cycle in steady state; the Criterion target adds 15 `static-mc-sweep+measure` IDs composing sampling, analysis, and recording. F3 core throughput paths are unchanged code whose parity and sequence assertions still pass; same-run adapter-vs-core comparison shows measure overhead within contention noise, and cross-day point estimates carry documented host-load inflation (see [PERCOLATION.md](PERCOLATION.md)).
- **NOT validated (unchanged scope):** process families, network facades over heterogeneous fields (N2/N3); scalar Newman-Ziff site/bond scans are implemented by Z1 as Experimental (awaiting review, see below); wrapping/winding is implemented by W2 as Experimental (awaiting review, see below); chi tie conventions other than single canonical-largest exclusion are separate named policies and do not exist. Heterogeneous probabilities were promoted to Validated by N1 (see below).

### Heterogeneous Bernoulli laws (N1, `StaticLaw` heterogeneous variants, Validated — independently reviewed, 2026-10-08)
- **API surface:** `StaticLaw::site_heterogeneous` / `bond_heterogeneous` / `mixed_heterogeneous` own one validated `Probability` per vertex and/or per physical edge (`impl Into<Vec<Probability>>`, infallible by construction); `StaticPercolationMC::new` validates field lengths against the topology and returns the typed `StaticPercolationError::LawDomain(SamplingError::ProbabilityFieldLength {..})` on mismatch. The analyzer/workspace/observable plan are untouched (roadmap §9 N1). `FromParams` stays uniform-only; heterogeneous adapters are scheduled through `Run::from_parts()` with a seeded `Context`.
- **Exact non-iid enumeration:** 2x2 open square with four distinct probabilities per domain, per-element weights `prod p_i^{x_i} (1-p_i)^{1-x_i}` (sum-to-one asserted); scheduler `BoundaryCrossing0`/`LargestSize`/`RawSecondMoment` within |z| < 4 for site/bond/mixed over 4 seeds x 200k sweeps. Hand-derived chain closed forms `P = prod p_i` (site), `prod q_j` (bond), element-product (mixed) through the scheduler at L = 6 within |z| < 4. The 3x3 mixed z-score reference (2^21 configurations) was reproduced during independent N1 review by a from-scratch Python flood-fill enumeration (different code and summation order) agreeing to ~1e-13-1e-14 relative.
- **Reductions and identities (bitwise):** heterogeneous all-equal-p fields reproduce uniform-law `Results` means bit-for-bit at identical seeds for site, bond, and mixed (p in {0.0, 0.3, 0.5, 1.0}; six observables) because the RNG draw order is identical and exact endpoints consume no RNG; heterogeneous mixed with an all-one edge field equals the heterogeneous site law and with an all-one site field the heterogeneous bond law, bitwise.
- **Endpoint exactness:** all-0/1 fields are deterministic; hand-checked chain configurations pin ActiveVertexCount, ActiveEdgeCount, ComponentCount, LargestSize, RawSecondMoment, and BoundaryCrossing0 exactly.
- **Invalid-domain rejection:** wrong-length site (3 vs V=4), bond (5 vs E=4), and mixed fields are typed `LawDomain` rejections before any sampling; NaN/±inf/out-of-range f64 cannot reach the constructors (`Probability::new` is the only f64 entry point).
- **Statistical (scheduler-level, `tests/physics/percolation_heterogeneous_zscore.rs`, 7 tests):** 16 default seeds, SCUTTLE_ZSCORE_SEEDS-scalable (verified at 64), labeled seed base `0x4845_5445_0000` ("HETE"). `BoundaryCrossing0` and `LargestSize` against full heterogeneous enumeration on the 3x3 square — site 2^9, bond 2^12, mixed 2^21 shared across its two tests — with per-seed |z| < 4, |z̄| < 1.5, no one-sided bias; plus a Poisson-binomial activity gate through the adapter (site `ActiveVertexCount` mean `sum p_i`, bond `ActiveEdgeCount` mean `sum q_j`, mixed `ActiveEdgeCount` mean `sum_j q_j p_u(j) p_v(j)`, |z| < 4 per seed).
- **Deterministic gates (`tests/physics/percolation_heterogeneous.rs`, 7 tests):** weight normalization, chain element-product closed forms (3 modes), 2x2 heterogeneous enumeration vs scheduler (3 modes x 4 seeds x 3 observables), bitwise uniform reduction (3 families x 4 probabilities x 6 observables), bitwise mixed-to-pure identities, endpoint determinism (3 hand-checked configurations), construction rejections.
- **Unit coverage (`src/percolation/carlo.rs`, 3 heterogeneous tests):** owned/borrowed constructor round-trips for all three variants, exact typed payloads for site/bond/mixed length mismatches, and the `Probability::new` invalid-value gate.
- **Performance:** `percolation_laws` grows to 16 Criterion IDs with heterogeneous site and bond rows next to heterogeneous mixed; on the recorded Xeon Gold 6148 host, heterogeneous sampling costs ~47-51% more time than uniform p = 0.5 (584-595 vs 393-397 M entities/s) from the per-element probability load in the dense loop — point estimates, not CI thresholds. The `percolation_allocations` probe adds 15 heterogeneous adapter records (5 topologies x site/bond/mixed): 0.000 allocations and 0.000 bytes per steady-state sweep+measure cycle, zero peak live allocations. Data and commands in [PERCOLATION.md](PERCOLATION.md).
- **Limitations:** `FromParams` uniform-only (no probability-list input format — by roadmap design); per-element values must be validated upstream; no network facade, degree conditioning (N2), or attacks (N3); scalar observables only (C0 pending).

### Periodic embedding capability (W1, `PeriodicEmbedding`/`LatticeEmbedding`, Experimental — independently reviewed, 2026-10-08)
- **Semantics:** one explicit integer fundamental-cell displacement per directed incidence, keyed by the pair (physical edge, endpoint) and returned as a lazily negated `DirectedDisplacement` view, so `d(v->u) = -d(u->v)` is structural. Open boundaries are a typed `EmbeddingError::OpenBoundaries` rejection, not a vacuous zero-winding embedding; self-loops, zero dimensions, wrong table lengths, `i32::MIN` components, and capacity failures are typed construction rejections. Cocycle consistency is a producer contract verified by tests, not re-checked at construction.
- **No inference:** displacements are recorded by the pbc chain/square/hypercubic builders (`hypercubic_bonds`) and the triangular builder (`triangular_bonds`) at bond emission; `BondType` and vertex IDs are never consulted. The embedding builders reproduce the plain builders' lattices bit-for-bit (tested). `BorrowedUndirectedCsr` intentionally does not implement the capability.
- **Gates (unit tests, all green):** hand-derived 2x2 torus (all 8 bonds, both directions); independent mixed-radix geometry re-derivation over 8 dimension sets including 3D and a length-1 axis; parallel-edge distinctness (L=2 ring `0`/`-1`, 2x2 square, 2x2 triangular double diagonals `(1,0)`/`(0,-1)`); OBC rejection; cocycle sums zero around all 3x3 square plaquettes and all 18 elementary triangular triangles; fundamental axis rings wind exactly once (squares L=2/3/4, 5-ring, 2x3x2 cubic).
- **Not implemented:** honeycomb/kagome embeddings (their `from_adjacency` construction drops per-bond direction; small-cell parallel bonds are unrecoverable without guessing). No benchmark added: O(1) no-allocation table lookup, storage `16 + 4D` bytes/edge. Evidence and commands in [PERCOLATION.md](PERCOLATION.md).

### Winding analyzer (W2, `analyze_winding`/`WindingWorkspace` + adapter `Wrapping`/`WindingRank`, Experimental — awaiting review, 2026-10-09)
- **Semantics:** one physical-edge scan of union-find with checked `i32` `Z^D` potentials over a W1 `PeriodicEmbedding` (displacements keyed by the directed incidence `(edge, endpoint)`, never inferred); same-root cycle-sum mismatches fold into a per-component first-nonzero-pivot echelon basis, so results report winding **rank and generators**, never only a Boolean. `i32` overflow ownership is W2's: every accumulation is checked and returns the typed `WindingError::DisplacementOverflow { edge }` — no silent wrap. Open/non-embedded wrapping requests are typed errors (`WindingWithoutEmbedding` adapter-side; loud parameter-path rejection).
- **Independent reference:** finite-cover lift-BFS over a `5^D` replica (radius 2, provably sufficient on the tested tori) with f64 real-rank elimination — no algorithmic path shared with the production weighted union-find. Parity (identity, size, rank per component) on every hand case, every enumerated configuration, and sampled tori inside the Criterion target.
- **Hand-constructed cycles:** contractible plaquette (rank 0); single-axis ring with generator exactly `[1,0]`; two-axis cross-ring component rank 2 (`[1,0]`,`[0,1]`); diagonal `(1,1)` wrap of rank 1 distinguished by its generator; L=2 parallel-bond ring winds only through the cycle (wrap-only bond set = open path, rank 0); 2x3x4 cubic torus rank 3 with unit generators.
- **Invariances:** gauge/representative shifts `d' = d + phi(t) - phi(s)` and full edge-direction reversal leave summaries equal and generated lattices identical (test-side Hermite comparison) over 8 random samples; cyclic relabeling of a winding ring preserves rank and generator for every shift.
- **Full enumeration vs reference:** all 2^8 configurations of the 2x2 bond torus and all 2^18 of the 3x3 bond torus parity-checked; exact p = 1/2 values P(wrapping) = 187/256 (2x2) and 186684/262144 (3x3), mean largest winding rank 252/256 and 259658/262144.
- **Statistical (scheduler-level):** 16-seed z-scores (|z| < 4 per seed, |z̄| < 1.5, no one-sided bias) of `Wrapping` and `WindingRank` against the exact 2x2 enumeration at 4000 sweeps/seed; `SCUTTLE_ZSCORE_SEEDS`-scalable (verified at 64). Endpoints exact: bond/site p = 1 wrap (rank 2), p = 0 never; fixed seeds reproduce bitwise.
- **Rejections:** activity-length mismatch, zero dimensions, missing-displacement table, adapter edge-count/endpoint/magnitude gates (`max |d| * (2V + 2) <= i32::MAX`); adversarial 8-cycle table (cycle sums 4.8e9) errors typed at the analyzer and is rejected at adapter construction.
- **Performance:** 0.000 allocations/sample steady-state on the winding hot path and winding adapter (6 probe records); winding scan ~2.3-2.6x F3 per edge (15 Criterion IDs over ring/square/cubic tori). Data and commands in [PERCOLATION.md](PERCOLATION.md).
- **Limitations:** generators are an echelon set, not HNF; overflow check conservative; `WindingRank` tracks the canonical largest component and `Wrapping` = any-component-wraps (other conventions are unimplemented named policies); fixed-shape output follows C0 where supported, honeycomb/kagome have no embedding.

### Newman-Ziff parameter scans (Z1, `scan_site`/`scan_bond` + `reweight`, Experimental — awaiting review, 2026-10-21)
- **Semantics:** one uniformly random activation permutation per curve. Site scans activate vertices and count a physical edge when both endpoints are active (self-loop once, parallel edges separately); bond scans activate physical edges while tracking every vertex from the start, so isolates count. `ScanPoint` reports occupation, active edges, component count, largest size, and raw `M2`; `ScanCurve` exposes the dense order and `trials + 1` points. Uniform site/bond only: no heterogeneous, mixed, deletion, crossing, or wrapping scan.
- **API and reweighting:** `NewmanZiffWorkspace::prepare(V,E)` makes repeated scans allocation-free; `reweight` takes a validated `Probability`, applies exact binomial weights computed by a mode-centered recurrence, and returns one scalar for `ComponentCount`/`ActiveEdgeCount`/`LargestComponentSize`/`GiantFraction`/`RawSecondMoment`. `p=0/1` are exact endpoints; `GiantFraction` at `V=0` and `RawSecondMoment` beyond `V^2 > 2^53` are typed rejections. `ScanEstimator` reports the independent-scan sample variance and standard error; it is not the binomial per-`k` variance.
- **Naive prefix parity:** every occupation-count prefix for chain 8, 4x4 square, 2x2x2 cubic, 3x3 triangular, 2x2 honeycomb, 2x2 kagome, a seeded random graph, and a self-loop/parallel-edge multigraph, four seeds, is compared field-by-field to a fresh F3 `analyze` over the same occupancy. F3 is independently flood-fill validated.
- **Exact enumeration and statistics:** full 3x3 site (2^9) and bond (2^12) enumeration at p = 0.3/0.5/0.7 for all five observables; `R = 16 * zscore_seed_count(16)` independent scans (default 256, SCUTTLE_ZSCORE_SEEDS-scalable) feed `ScanEstimator`, with per-gate |z| < 4.5, exact equality for the deterministic bond `ActiveEdgeCount`, and a sign-balance check. Direct Bernoulli occupancy + F3 analysis at p = 0.55 (8192 samples) agrees within a combined 4-sigma interval for `ComponentCount` and `LargestComponentSize`. Verified at 64 seeds; endpoints, fixed-seed bitwise order/points, shifted-seed difference, empty borrowed graph, and site/bond workspace reuse are covered.
- **Coverage:** 11 unit tests (`newman_ziff.rs` 5, `reweight.rs` 6) and 6 integration tests in `tests/physics/percolation_scan.rs`.
- **Performance:** 10 allocation records (5 topologies x site/bond, 128 post-warmup scan+reweight iterations) report 0.000 allocations/bytes and zero peak live allocations after one `prepare`; retained capacity is dominated by the 48-byte point buffer. The `percolation_newman_ziff` Criterion target compares 64 scans + 17 reweights against 64 direct Bernoulli draws + F3 analysis at each p, showing 1.83-4.65x lower time on the recorded Xeon Gold 6148 host (short-run point estimates; raw Bernoulli direct path, not the full law/scheduler). Data and commands in [PERCOLATION.md](PERCOLATION.md).
- **Limitations:** uniform site/bond only; no scheduler `MonteCarlo`/`FromParams` adapter or vector `Results` until C0; no heterogeneous/mixed/deletion/crossing/wrapping/network/attack scans; the estimator's variance is scan-to-scan only.

### Percolation, site / bond / mixed (`PercolationMC`, 2026-09-02 — superseded)
- **Status:** Experimental PR #4 reference implementation, now **superseded**:
  the API (`PercolationMC`, `PercolationMode`, `OccupancyState`, `cluster_stats`,
  `UnionFind`) has been deleted and every validation asset below is migrated to
  the F4 `StaticPercolationMC` API (observable names updated: `MaxCluster` ->
  `LargestSize`, `SecondMoment` -> `RawSecondMoment`, `NClusters` ->
  `ComponentCount`, `Spanning` -> `BoundaryCrossing0`, `Occupied` ->
  `ActiveVertexCount`/`ActiveEdgeCount`). See
  [PERCOLATION.md](PERCOLATION.md) for the four-state support matrix, scientific
  definitions, limitations, and benchmark baselines.
- **Validation assets:** Ordinary site, bond and mixed site-bond percolation on arbitrary `CsrLattice` graphs (i.i.d. occupancy resampling, union-find cluster analysis; mixed connects a bond only when it and both endpoint sites are open). 2×2 open square: full 16-configuration enumeration vs hand-derived closed-form moments for site and bond — ⟨MaxCluster⟩ = 30/16 and 45/16, ⟨sum(s_i²)⟩ = 76/16 and 164/16, ⟨NClusters⟩ = 17/16 and 33/16, P(spanning) = 7/16 and 12/16 at p = 1/2; site spanning matches the polynomial 2p²(1−p)² + 4p³(1−p) + p⁴ across p ∈ {0.2, 0.44, 0.5927, 0.8}
- **Mixed closed form (hand-derived):** 2×2 site-bond P(span) = 2·p_s²·p_b − p_s⁴·p_b² (only an active horizontal bond crosses; the two rows coincide only when everything is open) — exact at (p_s, p_b) ∈ {(0.6,0.7), (0.9,0.4), (1,0.5), (0.5,1), (0.3,0.3)}; reduces exactly to the pure-mode values in both limits
- **Reduction identities (strict):** mixed at p_site = 1 reproduces pure bond moments, at p_bond = 1 pure site moments (all four, 1e-12, at p ∈ {0.2, 0.5, 0.8})
- **Independent algorithm cross-check:** `cluster_stats` (union find) vs an in-test flood-fill reference sharing no algorithmic path, configuration-by-configuration, all three modes — exhaustive on chain-8, square-3x3, cubic-2x2x2, triangular-2x2, honeycomb-2x2, kagome-2x2 site, random-graph site (≈22k configurations); seeded random configurations beyond
- **1D exact solution:** open chain P(span) = p^L (site), p^(L−1) (bond), p_s^L·p_b^(L−1) (mixed) — exact enumeration at three (p_s, p_b) points and through the full scheduler stack at L = 6 for all three modes (100k sweeps, |z| < 4)
- **Scheduler end-to-end:** 200k i.i.d. sweeps on the 2×2 square reproduce all four enumerated moments within |z| < 4; p = 0 and p = 1 boundary behavior exact in unit tests (no span / single spanning cluster); fixed seed reproduces bitwise for pure and mixed modes, different seed shifts the stream
- **Statistical:** 4×4 site at p = 0.6 (2¹⁶ = 65536 configurations), 3×3 bond at p = 0.55 near p_c = 1/2 (2¹²) and 3×3 mixed at (0.6, 0.7) (2²¹ = 2097152 configurations, shared across its two tests) fully enumerated as references; 16-seed z-scores on `Spanning` and `MaxCluster` for all three modes (|z| < 4, |z̄| < 1.5, no one-sided bias) — `tests/physics/percolation_zscore.rs`
- **Physics sanity:** crossing probability monotone non-decreasing in p (8×8, site and bond, p = 0.1…0.9) and separately in p_site / p_bond for mixed (fixed coordinate at 0.9); overlapping spanning-set degeneracy pinned by unit test; probability-parameter mismatches (p in mixed mode, p_site/p_bond in pure modes) rejected loudly
- **Critical-point checks (long, `#[ignore]`, nightly):** 32×32 bond at p_c = 1/2 (exact self-duality) → crossing within 0.06 of 1/2; 16³ cubic bond brackets the critical region — P(cross) < 0.05 at p = 0.12 and > 0.95 at p = 0.40 around p_c ≈ 0.2488 (no unproven 3D duality assumed)
- **NOT validated:** kinetic variants outside this static family (invasion has a separate Integrator-verified record), spanning defaults limited to square/chain (other graphs require explicit site sets, rejected loudly otherwise); critical crossing on pbc triangular/honeycomb/kagome (builders are periodic-only; no clean crossing convention); no exact mixed critical line exists for the square lattice (validated via reductions and closed forms instead)

## Input-validation coverage (criterion G)

`tests/physics/input_validation.rs` (2026-08-19) sweeps the parameter and
constructor surface of every scheduler-ready solver; invalid input must
return `InvalidConfig` (or the kernel error type), never a silent accept and
never an unintended panic:

- Lattice kernels (Metropolis/Wolff/SW/heat baths/continuous heat
  bath/microcanonical/hybrid): negative/NaN β, unknown lattice names, zero
  or malformed dimensions, OBC triangles, Potts q<2, non-finite J, unknown
  `initial_state`.
- MultiSpinIsing, Wang-Landau (fraction/flatness/log_f/interval ranges,
  24-site exact-axis limit), worm (β, coupling sign, close probability,
  fugacity), Kawasaki/BKL (incl. the fixed β/J validation — previously
  `J = NaN` panicked in an assert-backed constructor), BKL event windows,
  event chain (box/particles/diameter/chain lengths), particle NVT/NPT/μVT
  (density, cutoff, displacement, pressure, activity) and the molecule
  kernel (scales, D≥2, topology corruption).

## Statistical validation framework

- **z-score tests:** 16 independent seeds per solver (8 where chains are more expensive), |z|<4 per seed, |z̄|<2 mean, no one-sided bias. Seed counts scale via `SCUTTLE_ZSCORE_SEEDS` (unset → default unchanged; nightly `zscore-monitor` uses 64; `just nightly-zscore` reproduces locally). Σz thresholds are scale-invariant (−2√n); in test files with many configuration cells (Potts, external field) the Σz gate is pooled over all scores of one solver/test to control the multiple-comparisons false-alarm rate.
- **Cross-solver:** Metropolis vs Wolff pooled z-scores agree (|Δz̄|<2); Potts 4-solver pairwise |z|<4 at βc; worm vs Metropolis pooled |z|<4; MultiSpinIsing vs scalar Metropolis pooled |z|<4; SW-continuous and over-relaxation-composition vs Wolff pooled |z|<4
- **Connectivity:** Explicit Markov chain enumeration on N=2 Ising (4 states), BFS strong connectivity + aperiodicity check

## Known issues

1. ~~NPT/μVT equilibrium values~~ → Resolved 2026-08-14 (fixed in e1a07e4): the finite-N reference formulas (⟨V⟩=(N+1)kT/P, Poisson ⟨N⟩) match exactly; the old "mismatch" was a test-side formula error.
2. **strict-repro feature:** Was defined in Cargo.toml but had zero implementation. Removed.
3. ~~Kawasaki cross-seed zombie test~~ → Removed 2026-08-14: `kawasaki_2d_ising_energy_converges_same_regardless_of_seed` was #[ignore]'d with a reason stating it cannot pass (random starts land in different fixed-M sectors whose ⟨E⟩ genuinely differ), yet `--ignored` runs executed it anyway and it failed deterministically at HEAD. Physically-wrong criterion; superseded by the sector-restricted exact validation in `kawasaki_exact.rs`.
4. ~~Kawasaki/BKL β/J validation~~ → Fixed 2026-08-19: `from_params` previously forwarded user `beta`/`J` into assert-backed constructors, so `J = "NaN"` panicked instead of returning `InvalidConfig`. Both adapters now validate through a shared `validate_kinetic_ising_params`.

## Completion log

| Date | Task | Result |
|------|------|--------|
| 2026-07-23 | Gap 1: z-score framework | ✅ 5 tests (16 seeds × 3 solvers + cross-solver) |
| 2026-07-23 | Gap 2: Markov chain connectivity | ✅ 4 tests (Metropolis/Wolff/SW strong connectivity) |
| 2026-07-23 | Gap 3: Quantitative EOS | ✅ NPT/μVT directional + non-trivial response; documented equilibrium issue |
| 2026-07-23 | Gap 4: Validated domain docs | ✅ This document |
| 2026-08-14 | Production hardening: 8 solvers | ✅ 31 new tests: multicanonical full-MC (4), WL binned (4), event-chain EOS (4+1 long), molecule equilibrium (4+1 long), Kawasaki sector-exact (2), heat-bath discrete+O(N) (5), BKL/Gillespie equilibrium (4), continuous-spin cross-solver + frustrated triangle (6) |
| 2026-08-14 | Zombie test removal | ✅ Physically-wrong Kawasaki cross-seed test deleted; superseded by sector-exact validation |
| 2026-08-19 | Production: Potts q>2 | ✅ 8 tests (`potts_exact.rs`): full q^N enumeration on 2×2 square and N=8 chain, q ∈ {3,4}, β ∈ {0.3, 0.8}, observables ⟨E⟩/⟨m²⟩/C for heat bath + SW + Wolff; enumeration anchors (q=1 degenerate, q=2 ≡ Ising with J/2); β=0 uniform and β=8 frozen analytic limits; 8×8 q=3 4-solver cross-solver at βc; q=4 βc = ln 3 directional anchor |
| 2026-08-19 | Production: molecule external field | ✅ 4 tests (`molecule_external_field.rs`): `DipolarExternalField` API (additive, backward-compatible), 2D von Mises + 3D Langevin free-rotor moments, −E·μ machine-precision identity, loud rejection of non-neutral/short/non-finite charge tables |
| 2026-08-19 | Production: WL convergence robustness | ✅ 4 tests (`wang_landau_convergence.rs`): unattainable `minimum_visited_fraction` → loud `UnreachableBins` termination (not Converged/MaximumSweeps), auto-derived reachable set matches enumeration, checkpoint evidence guards, version-1 back-compat |
| 2026-08-19 | Production: multi-component worm | ✅ Honest limitation route: multi-component (disconnected/isolated-site) lattices now rejected loudly at `IsingGraphWormModel::new` (defect pair confined to one component would silently freeze the rest); multi-defect/multi-leg worms documented as not implemented; + worm-vs-Metropolis cross-solver test |
| 2026-08-19 | Production: input-validation audit | ✅ 10 tests (`input_validation.rs`) across all 19 solvers; fixed three source holes (Kawasaki/BKL β+J panic path, MultiSpinIsing lattice validation, BKL event-window validation) |
| 2026-08-19 | Production: multi-component worm implemented | ✅ `src/worm/ensemble.rs` + `IsingGraphWormMC::from_lattice` (per-component two-defect worms, `RngStreamKey` domain-separated streams, additive observables, v1/v2 checkpoints) + `CsrLattice::connected_components`; 4 suite tests (`worm_multi_component.rs`: exact 2^8 enumeration incl. per-component energies/correlations/worm-reconstructed m², partition identity at 1e-10, snapshot round-trip + loud rejections, cross-solver vs spin Metropolis on two disjoint 4×4 squares) + 3 lib tests; multi-component input no longer rejected at the scheduler surface — genuinely invalid input still is |
| 2026-08-19 | Production: over-relaxation in composition | ✅ 6 tests (`over_relaxation.rs`): reflection-map machine-precision identities + deterministic DB (involution/isometry, O(2) angle form, O(3) orthogonal π-rotation); kernel ≡ manual reflection bit-exact with per-update \|ΔE\|<1e-12; Hybrid(Metropolis, Microcanonical) vs exact XY-ring quadrature from 2 inits; analytic limits (β→0 exact, β=8 spin-wave); cross-solver vs Wolff 8×8 O(2)/O(3) |
| 2026-08-19 | Production: all hybrid compositions | ✅ 3 tests (`hybrid_compositions.rs`): all six Ising pairwise combos vs exact enumeration (E, m², C; multi-seed + pooled Σz); boundary semantics bit-exact (sequencing/repetitions/nesting/determinism); continuous O(2) combos vs Wolff 8×8 |
| 2026-08-19 | Production: MultiSpinIsing | ✅ 2 tests (`multispin_cross_solver.rs`): multi-seed z vs exact enumeration (E, m², C at β=0.4/0.8) + all-64-replica array-observable consistency; cross-solver vs scalar Metropolis (E, m², \|m\| pooled z) |
| 2026-08-19 | Production: SW continuous spins | ✅ 4 tests (`sw_continuous.rs`): XY-ring exact quadrature (E, m², cos Δθ), O(3) analytic limits (β→0, β=8 spin-wave with the zero-mode-counted formula), cross-solver vs Wolff 8×8 O(2)/O(3) |
