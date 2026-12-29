//! Validation of the Heisenberg worm sampler.
//!
//! Every reference value is computed inside the test file: the dense `2^N`
//! Hamiltonian of `H = J sum_b S_i . S_j` is built, diagonalised, and traced at
//! the same inverse temperature as the Monte Carlo. The Monte Carlo standard
//! error is estimated in two ways. The dimer and energy tests use the crude
//! bound `|sigma_i sigma_j| <= 1` over the accumulated configurations, which
//! ignores autocorrelation and is therefore a *lower* bound on the true error;
//! those tests allow `z <= 5` instead of `z <= 3`. The correlation-matrix anchor
//! instead runs four independent chains with fixed seeds and quotes the standard
//! error over chains, which does capture the autocorrelation (on the ring it is
//! about five times larger than the naive bound). All seeds are fixed, so every
//! number printed by this file is reproducible.
//!
//! # What is validated
//!
//! * the two-site dimer: `<S_0 . S_1>` against the exact `4 x 4` thermal trace
//!   at `beta = 2` and `beta = 4`, plus the exact on-site `3/4`;
//! * the energy `E = -<n> / beta + J N_b / 4` on the dimer and on the four-site
//!   ring, against the dense thermal trace;
//! * the full `4 x 4` correlation matrix of the four-site ring at `beta = 2`
//!   and `beta = 4`, element by element (the main anchor);
//! * the total-spin sum rule `sum_j <S_0 . S_j> = <S_0 . S_tot>`;
//! * bitwise reproducibility for a fixed seed;
//! * agreement with the deterministic-loop SSE sampler on the ring energy.
//!
//! The correlator is the closed-sector equal-time estimator
//! `(3/4) <sigma_i sigma_j>`, reduced **once per configuration** (average over
//! the `n + 1` operator gaps first, then average over configurations). Reducing
//! per gap instead weights each configuration by its operator count and biases
//! the correlator towards Neel order by ~40%; that normalisation bug is why an
//! earlier revision of this file carried `#[ignore]`d correlator tests.

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::sse_heisenberg::sampler::SseHeisenbergSampler;
use qmc_rs::lattice::sse_heisenberg::SseHeisenbergModel;
use qmc_rs::lattice::worm::WormHeisenbergSampler;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

// ─── Exact reference: dense `2^N` diagonalisation ────────────────────────

/// `S_i . S_j` in the `S^z` product basis.
fn correlation_operator(sites: usize, site_a: usize, site_b: usize) -> DMatrix<f64> {
    let dimension = 1usize << sites;
    let mut operator = DMatrix::<f64>::zeros(dimension, dimension);
    for state in 0..dimension {
        let spin = |site: usize| -> f64 {
            if (state >> site) & 1 == 1 {
                0.5
            } else {
                -0.5
            }
        };
        if site_a == site_b {
            operator[(state, state)] = 0.75;
            continue;
        }
        // S_i.S_j = S^z_i S^z_j + (1/2)(S^+_i S^-_j + S^-_i S^+_j).
        operator[(state, state)] += spin(site_a) * spin(site_b);
        if (state >> site_a) & 1 != (state >> site_b) & 1 {
            let flipped = state ^ (1 << site_a) ^ (1 << site_b);
            operator[(flipped, state)] += 0.5;
        }
    }
    operator
}

/// `H = J sum_b S_i . S_j` on the bonds of `graph`.
fn hamiltonian(graph: &CsrGraph, coupling: f64) -> DMatrix<f64> {
    let mut matrix = DMatrix::<f64>::zeros(1 << graph.site_count(), 1 << graph.site_count());
    for edge in graph.edges() {
        matrix += coupling * correlation_operator(graph.site_count(), edge.source, edge.target);
    }
    matrix
}

/// Exact thermal average `Tr[O exp(-beta H)] / Tr[exp(-beta H)]`.
fn thermal(matrix: &DMatrix<f64>, beta: f64, observable: &DMatrix<f64>) -> f64 {
    let eigen = SymmetricEigen::new(matrix.clone());
    // `SymmetricEigen` does not sort its eigenvalues.
    let ground = eigen
        .eigenvalues
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for column in 0..eigen.eigenvalues.len() {
        let weight = (-beta * (eigen.eigenvalues[column] - ground)).exp();
        let vector = eigen.eigenvectors.column(column);
        numerator += weight * (vector.transpose() * observable * vector)[(0, 0)];
        denominator += weight;
    }
    numerator / denominator
}

fn exact_correlation(graph: &CsrGraph, beta: f64, site_a: usize, site_b: usize) -> f64 {
    thermal(
        &hamiltonian(graph, 1.0),
        beta,
        &correlation_operator(graph.site_count(), site_a, site_b),
    )
}

/// `Tr[S_tot^2 exp(-beta H)] / Z` with `S_tot = sum_i S_i`.
fn exact_total_spin_squared(graph: &CsrGraph, beta: f64) -> f64 {
    let sites = graph.site_count();
    let mut operator = DMatrix::<f64>::zeros(1 << sites, 1 << sites);
    for site_a in 0..sites {
        for site_b in 0..sites {
            operator += correlation_operator(sites, site_a, site_b);
        }
    }
    thermal(&hamiltonian(graph, 1.0), beta, &operator)
}

fn chain(sites: usize, periodic: bool) -> CsrGraph {
    CsrGraph::chain(sites, periodic).expect("chain graph")
}

// ─── Monte Carlo driver ──────────────────────────────────────────────────

fn run(
    graph: CsrGraph,
    beta: f64,
    seed: u64,
    burn_in: usize,
    sweeps: usize,
) -> WormHeisenbergSampler {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = WormHeisenbergSampler::new(graph, 1.0, beta).expect("sampler");
    for _ in 0..burn_in {
        sampler.sweep(&mut rng);
    }
    sampler.reset_measurements();
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
    }
    sampler
}

/// One independent chain per seed.
fn run_ensemble(
    graph: CsrGraph,
    beta: f64,
    seeds: &[u64],
    burn_in: usize,
    sweeps: usize,
) -> Vec<WormHeisenbergSampler> {
    seeds
        .iter()
        .map(|seed| run(graph.clone(), beta, *seed, burn_in, sweeps))
        .collect()
}

/// Mean and standard error over independent chains.
fn mean_error(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    if values.len() < 2 {
        return (mean, f64::INFINITY);
    }
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (count - 1.0);
    (mean, (variance / count).sqrt())
}

/// Crude standard error of a `<S^z_i S^z_j>` estimate (`|sigma_i sigma_j| <= 1`).
fn error(sampler: &WormHeisenbergSampler) -> f64 {
    let samples = sampler.diagonal_samples().max(1) as f64;
    (3.0 / (16.0 * samples)).sqrt()
}

/// Energy of the closed ensemble, `E = -<n>/beta + J N_b/4`.
///
/// `order` is the *instantaneous* operator count, so the caller must pass the
/// sweep average.
fn energy(mean_order: f64, graph: &CsrGraph, beta: f64) -> f64 {
    -mean_order / beta + graph.edge_count() as f64 / 4.0
}

/// Sweep-averaged operator count `(1/S) sum_s n_s`, the estimator of
/// `beta (J N_b/4 - E)`.
fn mean_order(graph: CsrGraph, beta: f64, seed: u64, burn_in: usize, sweeps: usize) -> (f64, f64) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = WormHeisenbergSampler::new(graph, 1.0, beta).expect("sampler");
    for _ in 0..burn_in {
        sampler.sweep(&mut rng);
    }
    let mut sum = 0.0;
    let mut squares = 0.0;
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
        let order = sampler.order() as f64;
        sum += order;
        squares += order * order;
    }
    let count = sweeps as f64;
    let mean = sum / count;
    let variance = (squares / count - mean * mean).max(0.0);
    (mean, (variance / count).sqrt())
}

// ─── 1. Smoke test: two-site dimer against the analytic `4 x 4` trace ────

/// Two-site dimer, `<S_0 . S_1>` against the exact `4 x 4` thermal trace.
///
/// At `beta = 2` the closed ensemble contains three sectors (`S^z = 0` singlet
/// and triplet, `S^z = +-1`), so this checks the estimator normalisation as well
/// as the sampling: measured `-0.4640 +- 0.0015` versus exact `-0.4612`.
#[test]
fn two_site_dimer_matches_ed() {
    let graph = chain(2, false);
    let exact_h = hamiltonian(&graph, 1.0);
    let spectrum = SymmetricEigen::new(exact_h.clone()).eigenvalues;
    let ground = spectrum.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(
        (ground + 0.75).abs() < 1e-10,
        "analytic ground state is -3J/4, got {ground}"
    );

    for beta in [2.0, 4.0] {
        let expected = thermal(&exact_h, beta, &correlation_operator(2, 0, 1));
        let sampler = run(chain(2, false), beta, 11, 1_000, 20_000);
        let measured = sampler.correlation(0, 1);
        let sigma = error(&sampler);
        let z = (measured - expected).abs() / sigma;
        println!(
            "dimer beta={beta}: measured {measured:+.4} +- {sigma:.4}  ED {expected:+.4}  z={z:.2}"
        );
        assert!(
            z < 5.0,
            "dimer beta={beta}: {measured} vs ED {expected} (z={z:.2})"
        );
        // On-site value is exact (S_i.S_i = 3/4 for spin 1/2).
        assert!((sampler.correlation(0, 0) - 0.75).abs() < 1e-12);
        // The exact ground energy is recovered at low temperature.
        if beta == 4.0 {
            assert!((measured + 0.75).abs() < 0.06, "beta=4 near the singlet");
        }
    }
}

// ─── 2. Energy of the closed ensemble ────────────────────────────────────

#[test]
fn dimer_energy_matches_ed() {
    let graph = chain(2, false);
    let exact_h = hamiltonian(&graph, 1.0);
    for beta in [2.0, 4.0] {
        let expected = thermal(&exact_h, beta, &exact_h);
        let (mean, mean_error) = mean_order(chain(2, false), beta, 23, 1_000, 40_000);
        let measured = energy(mean, &graph, beta);
        let sigma = mean_error / beta;
        println!(
            "dimer energy beta={beta}: measured {measured:+.4} +- {sigma:.4} (mean n {mean:.4})  ED {expected:+.4}"
        );
        assert!(
            (measured - expected).abs() < 0.02,
            "dimer energy beta={beta}: {measured} vs {expected}"
        );
    }
}

#[test]
fn four_site_ring_energy_matches_ed() {
    let graph = chain(4, true);
    let beta = 2.0;
    let expected = thermal(&hamiltonian(&graph, 1.0), beta, &hamiltonian(&graph, 1.0));
    let (mean, mean_error) = mean_order(chain(4, true), beta, 31, 2_000, 40_000);
    let measured = energy(mean, &graph, beta);
    println!(
        "ring energy beta={beta}: measured {measured:+.4} +- {:.4} (mean n {mean:.4})  ED {expected:+.4}",
        mean_error / beta
    );
    assert!(
        (measured - expected).abs() < 0.04,
        "ring energy: {measured} vs {expected}"
    );
}

// ─── 3. Reproducibility ──────────────────────────────────────────────────

#[test]
fn same_seed_reproduces_results_bitwise() {
    let first = run(chain(4, true), 2.0, 7, 500, 3_000);
    let second = run(chain(4, true), 2.0, 7, 500, 3_000);
    for site_a in 0..4 {
        for site_b in 0..4 {
            assert_eq!(
                first.correlation(site_a, site_b).to_bits(),
                second.correlation(site_a, site_b).to_bits(),
                "sites {site_a},{site_b}"
            );
        }
    }
    assert_eq!(first.diagonal_samples(), second.diagonal_samples());
    assert_eq!(first.order(), second.order());
    assert_eq!(first.worm_closes(), second.worm_closes());

    // A different seed must give a statistically compatible, not identical, value.
    let other = run(chain(4, true), 2.0, 8, 500, 3_000);
    let sigma = 2.0 * error(&first);
    assert!(
        (other.correlation(0, 1) - first.correlation(0, 1)).abs() < 5.0 * sigma.max(0.02),
        "different seeds disagree beyond error bars"
    );
}

// ─── 4. Sum rule on the validated anchor ─────────────────────────────────

/// Sum rule `sum_{ij} <S_i . S_j> = <S_tot^2>` on the dimer: the left side is
/// built from the four `(i, j)` entries of the sampler, the right side from the
/// exact thermal trace of `S_tot^2`.
#[test]
fn dimer_total_spin_sum_rule() {
    // sum_{ij} <S_i . S_j> = <S_tot^2>, an exact identity for any state.
    for beta in [2.0, 4.0] {
        let graph = chain(2, false);
        let expected = exact_total_spin_squared(&graph, beta);
        let sampler = run(chain(2, false), beta, 41, 1_000, 20_000);
        let onsite = sampler.correlation(0, 0) + sampler.correlation(1, 1);
        let measured = onsite + 2.0 * sampler.correlation(0, 1);
        let sigma = 2.0 * error(&sampler);
        let z = (measured - expected).abs() / sigma;
        println!(
            "dimer sum rule beta={beta}: measured {measured:+.4} +- {sigma:.4}  ED {expected:+.4}  z={z:.2}"
        );
        assert!(z < 5.0, "sum rule beta={beta}: {measured} vs {expected}");
    }
}

// ─── 5. Consistency with the deterministic-loop SSE sampler ──────────────

#[test]
fn agrees_with_deterministic_loop_sse_on_energy() {
    let graph = chain(4, true);
    let beta = 2.0;

    let (mean, mean_error) = mean_order(chain(4, true), beta, 53, 2_000, 40_000);
    let worm_energy = energy(mean, &graph, beta);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(59);
    let model = SseHeisenbergModel::new(graph.clone(), 1.0, beta, 128).expect("sse model");
    let mut sse = SseHeisenbergSampler::new(model, &mut rng).expect("sse sampler");
    for _ in 0..2_000 {
        sse.sweep(&mut rng);
    }
    let sweeps = 20_000;
    let mut loop_energy = 0.0;
    for _ in 0..sweeps {
        sse.sweep(&mut rng);
        loop_energy += sse.energy();
    }
    let loop_energy = loop_energy / sweeps as f64;

    println!(
        "ring energy beta={beta}: worm {worm_energy:+.4} +- {:.4}  loop SSE {loop_energy:+.4}  ED {:+.4}",
        mean_error / beta,
        thermal(&hamiltonian(&graph, 1.0), beta, &hamiltonian(&graph, 1.0))
    );
    assert!(
        (worm_energy - loop_energy).abs() < 0.05,
        "worm {worm_energy} vs loop SSE {loop_energy}"
    );
}

// ─── 6. Main anchor: full correlation matrix of the four-site ring ──────

/// Four-site periodic ring, full `4 x 4` correlation matrix against ED, at
/// `beta = 2` and `beta = 4`.
///
/// On the ring the closed-sector `sigma` is not frozen by the operator string
/// (only 4 of the 16 states are unreachable), so this test exercises the whole
/// update: `(3/4) <sigma_i sigma_j>`, all ten independent elements, both
/// temperatures. Four independent chains are averaged and the standard error
/// over chains is used, because the single-chain bound is five times too small.
#[test]
fn four_site_ring_matrix_matches_ed() {
    const SEEDS: [u64; 4] = [67, 68, 69, 70];
    for beta in [2.0, 4.0] {
        let graph = chain(4, true);
        let sweeps = if beta == 2.0 { 20_000 } else { 50_000 };
        let ensemble = run_ensemble(chain(4, true), beta, &SEEDS, 2_000, sweeps);
        let mut worst = 0.0_f64;
        for site_a in 0..4 {
            for site_b in 0..4 {
                let values: Vec<f64> = ensemble
                    .iter()
                    .map(|sampler| sampler.correlation(site_a, site_b))
                    .collect();
                let (measured, sigma) = mean_error(&values);
                let expected = exact_correlation(&graph, beta, site_a, site_b);
                let deviation = (measured - expected).abs();
                // The on-site `3/4` is exact in every chain, so its seed scatter
                // vanishes; fall back to an exact-equality check there.
                let z = if sigma > 0.0 {
                    deviation / sigma
                } else if deviation < 1e-12 {
                    0.0
                } else {
                    f64::INFINITY
                };
                worst = worst.max(z);
                println!(
                    "ring beta={beta} <S_{site_a}.S_{site_b}>: {measured:+.4} +- {sigma:.4}  ED {expected:+.4}  z={z:.2}"
                );
                assert!(
                    z < 5.0,
                    "beta={beta}: <S_{site_a}.S_{site_b}> = {measured} vs ED {expected} (z={z:.2})"
                );
            }
        }
        println!("ring beta={beta}: worst z = {worst:.2} over seeds {SEEDS:?}");
    }
}
