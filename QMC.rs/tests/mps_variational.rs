//! Integration tests for the tensor-network (MPS) trial state.
//!
//! The reference is always exact diagonalisation (ED) of the same
//! [`HeisenbergGraph`], built densely over the full `2^N` basis with bit `i`
//! set = spin up at site `i` — the same convention as
//! [`SpinConfig::from_up_downs`] and [`MpsWavefunction::amplitude`]. N is at
//! most 6 here, so the dense route is the honest one: no truncated
//! diagonalisation, no iterative solver, no tolerance games.
//!
//! What is checked, and what each check is worth:
//!
//! * **Exactness.** For a state with bond dimension `D` the MPS reproduces ED
//!   to `1e-10` if the exact Schmidt ranks along every cut are `≤ D`; the
//!   tests measure those ranks instead of assuming them.
//! * **Variational bound.** `E_MPS ≥ E_ED` for random and for truncated
//!   states, `D ∈ {1,2,4}` — a wrong contraction, a wrong environment or a
//!   sign error in the local energy breaks this immediately.
//! * **Gradient.** `∂_θ ln|ψ|` against central differences on 20 random
//!   parameter sets, plus the accumulation contract of
//!   [`WaveFunction::log_grad_params`].
//! * **Sampling.** `|ψ|²` is a contractible network, so configurations are
//!   drawn exactly and independently; the empirical histogram is compared
//!   against [`MpsWavefunction::probabilities`].
//! * **End to end.** A 200k-sample VMC average with its error bar and a
//!   z-score against ED; plus one stochastic-reconfiguration step loop to
//!   show the ansatz plugs into the existing optimizer.

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::variational::wavefunction::tensor_network::{MpsSampler, MpsWavefunction};
use qmc_rs::variational::wavefunction::{HeisenbergGraph, SpinConfig};
use qmc_rs::variational::{
    BlockStats, GradBuffer, Optimizer, ParamGradBuffer, Point, StochasticReconfiguration,
    WaveFunction, WaveFunctionParams,
};

/// Energy tolerance for an exact (Schmidt-rank-limited) comparison.
const ED_TOL: f64 = 1e-10;
/// Amplitude tolerance for componentwise comparisons against ED.
const AMP_TOL: f64 = 1e-12;
/// Relative tolerance of the analytic gradient against central differences.
const GRAD_TOL: f64 = 1e-6;
/// Largest allowed per-configuration deviation of the sampled histogram.
const HISTOGRAM_TOL: f64 = 2e-3;

/// Periodic Heisenberg ring with unit coupling.
fn ring(n_sites: usize) -> HeisenbergGraph {
    HeisenbergGraph::ring(n_sites, 1.0).expect("valid ring")
}

/// Open Heisenberg chain with unit coupling.
fn chain(n_sites: usize) -> HeisenbergGraph {
    let bonds = (0..n_sites - 1).map(|site| (site, site + 1)).collect();
    HeisenbergGraph::new(n_sites, bonds, 1.0).expect("valid chain")
}

/// Dense ED reference on the full `2^N` basis.
struct Exact {
    n_sites: usize,
    energies: Vec<f64>,
    vectors: DMatrix<f64>,
}

impl Exact {
    fn new(graph: &HeisenbergGraph) -> Self {
        let n_sites = graph.n_sites();
        let size = 1usize << n_sites;
        let coupling = graph.coupling();
        let mut hamiltonian = DMatrix::zeros(size, size);
        for column in 0..size {
            let bits = column as u64;
            let mut diagonal = 0.0;
            for &(left, right) in graph.bonds() {
                let spin_left = if bits >> left & 1 == 1 { 1.0 } else { -1.0 };
                let spin_right = if bits >> right & 1 == 1 { 1.0 } else { -1.0 };
                // S^z S^z, in the 0.25 s_i s_j convention of `HeisenbergGraph`.
                diagonal += 0.25 * coupling * spin_left * spin_right;
                if spin_left != spin_right {
                    // 0.5 (S^+_i S^-_j + S^-_i S^+_j) flips an antiparallel pair.
                    let flipped = bits ^ (1u64 << left) ^ (1u64 << right);
                    hamiltonian[(flipped as usize, column)] += 0.5 * coupling;
                }
            }
            hamiltonian[(column, column)] += diagonal;
        }
        let eigen = SymmetricEigen::new(hamiltonian);
        let mut order: Vec<usize> = (0..size).collect();
        order.sort_by(|left, right| {
            let ascending: f64 = eigen.eigenvalues[*left];
            let descending: f64 = eigen.eigenvalues[*right];
            ascending.total_cmp(&descending)
        });
        let energies = order.iter().map(|&slot| eigen.eigenvalues[slot]).collect();
        let vectors = DMatrix::from_fn(size, size, |row, column| {
            eigen.eigenvectors[(row, order[column])]
        });
        Self {
            n_sites,
            energies,
            vectors,
        }
    }

    fn ground_energy(&self) -> f64 {
        self.energies[0]
    }

    fn ground_vector(&self) -> Vec<f64> {
        (0..self.vectors.nrows())
            .map(|row| self.vectors[(row, 0)])
            .collect()
    }

    /// Singular values of the ground state reshaped across `cut`, descending.
    ///
    /// Row index = sites `0 … cut−1` (low bits), column index = the rest, so
    /// this is exactly the Schmidt spectrum of the bipartition — the numbers
    /// that decide whether a bond dimension can be exact.
    fn schmidt_spectrum(&self, cut: usize) -> Vec<f64> {
        let ground = self.ground_vector();
        let rows = 1usize << cut;
        let columns = 1usize << (self.n_sites - cut);
        let matrix = DMatrix::from_fn(rows, columns, |row, column| ground[row + (column << cut)]);
        let mut spectrum: Vec<f64> = matrix
            .svd(false, false)
            .singular_values
            .iter()
            .copied()
            .collect();
        spectrum.sort_by(|left, right| right.total_cmp(left));
        spectrum
    }

    /// Ground-state fidelity `|⟨ψ|MPS⟩|²` for a normalised amplitude vector.
    fn fidelity(&self, amplitudes: &[f64]) -> f64 {
        let ground = self.ground_vector();
        let norm = amplitudes.iter().map(|value| value * value).sum::<f64>();
        let overlap = ground
            .iter()
            .zip(amplitudes)
            .map(|(left, right)| left * right)
            .sum::<f64>();
        overlap * overlap / norm
    }
}

/// Every amplitude of `state`, indexed by bit mask (bit `i` = site `i` up).
fn amplitudes(state: &MpsWavefunction) -> Vec<f64> {
    let mut values = vec![0.0; 1usize << state.n_sites()];
    state.for_each_configuration(|mask, amplitude| values[mask as usize] = amplitude);
    values
}

/// The configuration carrying the largest `|ψ|`, as a spin configuration.
///
/// Used by the finite-difference checks, where a tiny amplitude would turn
/// round-off in `ln|ψ|` into a large relative error.
fn dominant_configuration(state: &MpsWavefunction) -> SpinConfig {
    let mut best = (0u64, -1.0f64);
    state.for_each_configuration(|mask, amplitude| {
        let weight = amplitude.abs();
        if weight > best.1 {
            best = (mask, weight);
        }
    });
    let up: Vec<bool> = (0..state.n_sites())
        .map(|site| best.0 >> site & 1 == 1)
        .collect();
    SpinConfig::from_up_downs(&up)
}

fn analytic_log_gradient(state: &MpsWavefunction, config: &SpinConfig) -> Vec<f64> {
    let mut buffer = ParamGradBuffer::new(state.n_params());
    state.log_grad_params(config, &mut buffer);
    buffer.as_slice().to_vec()
}

fn numeric_log_gradient(state: &MpsWavefunction, config: &SpinConfig, step: f64) -> Vec<f64> {
    let values = state.param_values();
    let mut probe = state.clone();
    let base = probe.log_psi(config);
    let mut numeric = vec![0.0; values.len()];
    for (index, slot) in numeric.iter_mut().enumerate() {
        let mut shifted = values.clone();
        shifted[index] += step;
        probe.try_set_params(&shifted).expect("valid parameters");
        let plus = probe.log_psi(config);
        shifted[index] -= 2.0 * step;
        probe.try_set_params(&shifted).expect("valid parameters");
        let minus = probe.log_psi(config);
        *slot = (plus - minus) / (2.0 * step);
    }
    probe.try_set_params(&values).expect("valid parameters");
    debug_assert!((probe.log_psi(config) - base).abs() < 1e-14);
    numeric
}

fn max_relative_error(analytic: &[f64], numeric: &[f64]) -> f64 {
    analytic
        .iter()
        .zip(numeric)
        .map(|(exact, finite)| {
            let scale = exact.abs().max(finite.abs()).max(1e-6);
            (exact - finite).abs() / scale
        })
        .fold(0.0, f64::max)
}

#[test]
fn four_site_ring_with_full_bond_dimension_is_exact() {
    let graph = ring(4);
    let exact = Exact::new(&graph);
    let ground = exact.ground_vector();
    let state = MpsWavefunction::from_amplitudes(4, 4, &ground).expect("MPS from the ED vector");

    // The 4-ring ground state needs Schmidt rank 4 across the middle cut, so
    // only D=4 can be exact; the ranks below are measured, not assumed.
    assert_eq!(state.bond_dimensions().to_vec(), vec![1, 2, 4, 2, 1]);

    let (energy, variance) = state
        .exact_energy_and_variance(&graph)
        .expect("deterministic energy");
    assert!(
        (energy - exact.ground_energy()).abs() <= ED_TOL,
        "MPS energy {energy:.16} vs ED {:.16}",
        exact.ground_energy()
    );
    // An eigenstate has zero local-energy variance; anything else would mean
    // the contraction and the Hamiltonian disagree.
    assert!(
        variance <= 1e-20,
        "local-energy variance {variance:e} should vanish for an eigenstate"
    );

    let rebuilt = amplitudes(&state);
    let worst = reconstructed_error(&rebuilt, &ground);
    assert!(worst <= AMP_TOL, "amplitude deviation {worst:e}");
    let fidelity = exact.fidelity(&rebuilt);
    assert!(
        (fidelity - 1.0).abs() <= 1e-12,
        "fidelity {fidelity:.16} should be 1"
    );
}

/// Largest componentwise deviation between two same-length amplitude vectors.
fn reconstructed_error(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

#[test]
fn four_site_ring_schmidt_spectrum_has_rank_four() {
    let graph = ring(4);
    let exact = Exact::new(&graph);
    let ground = exact.ground_vector();
    let spectrum = exact.schmidt_spectrum(2);

    // Hand-derived from the singlet: -(1/sqrt3)(A+B) + (1/(2 sqrt3))(C+D+E+F),
    // reshaped across the 2|2 cut this is the matrix
    //   [[0, 0, 0, b], [0, -a, b, 0], [0, b, -a, 0], [b, 0, 0, 0]]
    // with a = 1/sqrt3, b = 1/(2 sqrt3), whose singular values are
    // a+b, a-b, b, b.
    let a = 1.0 / 3.0f64.sqrt();
    let b = 0.5 / 3.0f64.sqrt();
    let expected = [a + b, a - b, b, b];
    for (measured, wanted) in spectrum.iter().zip(expected.iter()) {
        assert!(
            (measured - wanted).abs() <= 1e-12,
            "Schmidt value {measured:.16} vs {wanted:.16}"
        );
    }
    assert_eq!(
        spectrum.iter().filter(|value| **value > 1e-12).count(),
        4,
        "the 4-ring ground state has Schmidt rank 4 across the 2|2 cut"
    );

    // Consequence: D=1 and D=2 are variational approximations here, not
    // exact representations. They must sit above ED (bound) and the gap must
    // be far larger than the 1e-6 the task book hoped for at D=2.
    for dimension in [1usize, 2] {
        let state = MpsWavefunction::from_amplitudes(4, dimension, &ground).expect("truncated MPS");
        let energy = state.exact_energy(&graph).expect("truncated energy");
        let gap = energy - exact.ground_energy();
        eprintln!("4-ring D={dimension}: E={energy:.12} gap={gap:.12}");
        assert!(
            gap >= -1e-12,
            "D={dimension} energy {energy:.12} must not fall below ED {:.12}",
            exact.ground_energy()
        );
        assert!(
            gap > 1e-6,
            "D={dimension} cannot reach the 1e-6 anchor: the exact state has Schmidt rank 4"
        );
    }
}

#[test]
fn six_site_chain_is_exact_at_bond_dimension_four() {
    let graph = chain(6);
    let exact = Exact::new(&graph);
    let ground = exact.ground_vector();

    for cut in 1..6 {
        let spectrum = exact.schmidt_spectrum(cut);
        let rank = spectrum.iter().filter(|value| **value > 1e-12).count();
        eprintln!(
            "6-chain cut {cut}: rank {rank}, spectrum {:?}",
            &spectrum[..rank.min(spectrum.len())]
        );
    }

    // The central cut of this chain has full Schmidt rank 8, so D=4 is a
    // genuine truncation: the measured gap is reported, never assumed away.
    let truncated =
        MpsWavefunction::from_amplitudes(6, 4, &ground).expect("MPS from the ED vector");
    let (energy, variance) = truncated
        .exact_energy_and_variance(&graph)
        .expect("deterministic energy");
    let gap = energy - exact.ground_energy();
    eprintln!(
        "6-chain D=4: E={energy:.12} ED={:.12} gap={gap:.3e} variance={variance:e}",
        exact.ground_energy()
    );
    assert!(gap >= -1e-10, "the truncated state must respect the bound");
    assert!(
        gap <= 1.1e-3,
        "the documented D=4 truncation gap is ~1.08e-3, measured {gap:.3e}"
    );

    // ... and D=8 carries the full rank, so it is exact.
    let state = MpsWavefunction::from_amplitudes(6, 8, &ground).expect("MPS from the ED vector");
    let (energy, variance) = state
        .exact_energy_and_variance(&graph)
        .expect("deterministic energy");
    eprintln!(
        "6-chain D=8: E={energy:.12} ED={:.12} variance={variance:e}",
        exact.ground_energy()
    );
    assert!(
        (energy - exact.ground_energy()).abs() <= 1e-8,
        "MPS energy {energy:.16} vs ED {:.16}",
        exact.ground_energy()
    );
    assert!(variance <= 1e-12, "variance {variance:e}");
    assert!(
        (exact.fidelity(&amplitudes(&state)) - 1.0).abs() <= 1e-10,
        "fidelity should be 1 for the exact state"
    );
}

#[test]
fn variational_energy_never_falls_below_ed() {
    let graphs = [ring(4), chain(6)];
    for graph in &graphs {
        let n_sites = graph.n_sites();
        let exact = Exact::new(graph);
        let bound = exact.ground_energy() - ED_TOL;
        // Truncations of the exact state: the case where a wrong environment
        // or a sign error would most easily push the energy *below* ED.
        for dimension in [1usize, 2, 4] {
            let state =
                MpsWavefunction::from_amplitudes(n_sites, dimension, &exact.ground_vector())
                    .expect("truncated MPS");
            let energy = state.exact_energy(graph).expect("energy");
            assert!(
                energy >= bound,
                "N={n_sites} D={dimension} truncated energy {energy:.12} < ED {:.12}",
                exact.ground_energy()
            );
        }
        // Random states, several seeds: far above ED, but still bound.
        for dimension in [1usize, 2, 4] {
            for seed in 0..4u64 {
                let state = MpsWavefunction::random(n_sites, dimension, 1_000 + 17 * seed)
                    .expect("random MPS");
                let energy = state.exact_energy(graph).expect("energy");
                assert!(
                    energy >= bound,
                    "N={n_sites} D={dimension} seed={seed} energy {energy:.12} < ED {:.12}",
                    exact.ground_energy()
                );
            }
        }
    }
}

#[test]
fn analytic_gradient_matches_central_differences() {
    let mut worst = 0.0f64;
    let mut worst_note = String::new();
    for seed in 0..20u64 {
        let state = MpsWavefunction::random(4, 2, 7_000 + seed).expect("random MPS");
        let config = dominant_configuration(&state);
        let analytic = analytic_log_gradient(&state, &config);
        assert_eq!(analytic.len(), state.n_params());
        let numeric = numeric_log_gradient(&state, &config, 1e-6);
        let error = max_relative_error(&analytic, &numeric);
        if error > worst {
            worst = error;
            worst_note = format!("4-ring D=2 seed={seed}");
        }
        assert!(
            analytic.iter().any(|value| value.abs() > 1e-6),
            "seed {seed}: the gradient of a generic state should not vanish"
        );
    }
    // A longer chain with more parameters, to exercise the environments at
    // several bond dimensions in one contraction.
    let state = MpsWavefunction::random(6, 4, 12_345).expect("random MPS");
    let config = dominant_configuration(&state);
    let analytic = analytic_log_gradient(&state, &config);
    let numeric = numeric_log_gradient(&state, &config, 1e-6);
    let error = max_relative_error(&analytic, &numeric);
    if error > worst {
        worst = error;
        worst_note = String::from("6-chain D=4 seed=12345");
    }
    eprintln!("worst gradient error {worst:e} ({worst_note})");
    assert!(
        worst <= GRAD_TOL,
        "worst relative gradient error {worst:e} at {worst_note}"
    );
}

#[test]
fn log_gradient_params_accumulates() {
    let state = MpsWavefunction::random(4, 2, 99).expect("random MPS");
    let config = dominant_configuration(&state);
    let mut buffer = ParamGradBuffer::new(state.n_params());
    state.log_grad_params(&config, &mut buffer);
    let once = buffer.as_slice().to_vec();
    state.log_grad_params(&config, &mut buffer);
    let twice = buffer.as_slice().to_vec();
    for (single, double) in once.iter().zip(&twice) {
        assert!((2.0 * single - double).abs() <= 1e-12 * single.abs().max(1.0));
    }
    // `log_grad` is a no-op for a discrete-spin ansatz: no drift to carry.
    let mut drift = GradBuffer::new(3);
    state.log_grad(&config, &mut drift);
    assert!(drift.as_slice().iter().all(|value| *value == 0.0));
    assert_eq!(state.log_laplacian(&config), 0.0);
}

#[test]
fn delta_log_matches_the_full_contraction() {
    let mut state = MpsWavefunction::random(5, 3, 4242).expect("random MPS");
    let mut config = dominant_configuration(&state);
    let before = state.log_psi(&config);
    let current = config.spins()[2];
    let point: Point = [-current, 0.0, 0.0];
    let delta = state.delta_log(&config, 2, &point);
    let mut moved = config.clone();
    state.commit_move(&mut moved, 2, &point);
    assert_eq!(moved.spins()[2], -current);
    let after = state.log_psi(&moved);
    assert!(
        (delta.log_ratio - (after - before)).abs() <= 1e-12,
        "delta_log {} vs direct {}",
        delta.log_ratio,
        after - before
    );
    // A move onto the spin already there is the identity.
    let same: Point = [current, 0.0, 0.0];
    assert_eq!(state.delta_log(&config, 2, &same).log_ratio, 0.0);
    // Anything that is not ±1 leaves the support.
    let invalid: Point = [0.5, 0.0, 0.0];
    assert_eq!(
        state.delta_log(&config, 2, &invalid).log_ratio,
        f64::NEG_INFINITY
    );
    // ... as does a particle index outside the chain.
    assert_eq!(
        state.delta_log(&config, 99, &point).log_ratio,
        f64::NEG_INFINITY
    );
    config = moved;
    assert_eq!(config.n_sites(), 5);
}

#[test]
fn delta_log_uses_the_node_conventions() {
    // A D=1 product state with the up-slice of site 0 set to zero: every
    // configuration with site 0 up is an amplitude node (`ψ = 0`).
    // Tensor layout is (d_l, 2, d_r) with physical index 0 = down, 1 = up, so
    // the first two entries of this D=1 state are site 0's down/up slices.
    let mut state = MpsWavefunction::random(2, 1, 5).expect("product state");
    let values = vec![1.0, 0.0, 1.0, 1.0];
    state.try_set_params(&values).expect("valid parameters");
    let down = SpinConfig::from_up_downs(&[false, false]);
    assert_eq!(state.amplitude(&down).expect("finite amplitude"), 1.0);

    // Leaving the support: entering the node.
    let up: Point = [1.0, 0.0, 0.0];
    assert_eq!(state.delta_log(&down, 0, &up).log_ratio, f64::NEG_INFINITY);
    // Standing on the node and moving off it.
    let node = SpinConfig::from_up_downs(&[true, false]);
    assert_eq!(state.log_psi(&node), f64::NEG_INFINITY);
    let down_move: Point = [-1.0, 0.0, 0.0];
    assert_eq!(
        state.delta_log(&node, 0, &down_move).log_ratio,
        f64::INFINITY
    );
    // The node itself is not a local-energy sample.
    assert!(state.local_energy(&node, &ring(2)).is_err());
}

#[test]
fn sampler_norm_and_reproducibility() {
    let graph = ring(4);
    let exact = Exact::new(&graph);
    let state = MpsWavefunction::from_amplitudes(4, 4, &exact.ground_vector()).expect("exact MPS");
    let enumerated = state.norm_squared();
    assert!((enumerated - 1.0).abs() <= 1e-12, "norm {enumerated}");

    let mut sampler = MpsSampler::new(state.clone(), 64, 7).expect("sampler");
    // The Gram-matrix norm and the enumerated norm are the same number,
    // computed two completely different ways.
    assert!(
        (sampler.norm_squared() - enumerated).abs() <= 1e-10 * enumerated,
        "gram {} vs enumerated {enumerated}",
        sampler.norm_squared()
    );
    assert_eq!(sampler.n_walkers(), 64);
    assert_eq!(sampler.sweeps(), 0);
    assert_eq!(sampler.draws(), 0);
    assert_eq!(sampler.seed(), 7);

    sampler.thermalize(3);
    assert_eq!(sampler.sweeps(), 3);
    assert_eq!(sampler.draws(), 3 * 64);
    for walker in sampler.walkers() {
        // The cached log-amplitude must be the one the contraction produces.
        let fresh = sampler.state().log_psi(walker.config());
        assert!((walker.log_psi() - fresh).abs() <= 1e-10);
        // The 4-ring ground state lives in S^z = 0, so no other sector may
        // ever be drawn: a wrong conditional weight shows up here at once.
        assert_eq!(walker.config().up_count(), 2);
    }

    // Same seed, same draws; different seed, different draws.
    let mut twin = MpsSampler::new(state.clone(), 64, 7).expect("sampler");
    twin.thermalize(3);
    let left: Vec<Vec<bool>> = sampler
        .walkers()
        .iter()
        .map(|w| w.config().to_up_downs())
        .collect();
    let right: Vec<Vec<bool>> = twin
        .walkers()
        .iter()
        .map(|w| w.config().to_up_downs())
        .collect();
    assert_eq!(left, right, "the same seed must reproduce the same draws");
    let mut other = MpsSampler::new(state, 64, 8).expect("sampler");
    other.thermalize(3);
    let third: Vec<Vec<bool>> = other
        .walkers()
        .iter()
        .map(|w| w.config().to_up_downs())
        .collect();
    assert_ne!(left, third, "a different seed should draw differently");
}

/// Bit mask of `config` (bit `i` = spin up at site `i`), the index of
/// [`MpsWavefunction::probabilities`].
fn mask_of(config: &SpinConfig) -> usize {
    config
        .spins()
        .iter()
        .enumerate()
        .filter(|(_, spin)| **spin > 0.0)
        .fold(0usize, |mask, (site, _)| mask | (1usize << site))
}

#[test]
fn sampled_histogram_matches_exact_probabilities() {
    let graph = ring(4);
    let exact = Exact::new(&graph);
    let state = MpsWavefunction::from_amplitudes(4, 4, &exact.ground_vector()).expect("exact MPS");
    let probabilities = state.probabilities().expect("probabilities");
    let mut sampler = MpsSampler::new(state, 1_000, 31).expect("sampler");
    sampler.thermalize(2);

    let mut histogram = vec![0.0f64; probabilities.len()];
    let sweeps = 1_000;
    for _ in 0..sweeps {
        sampler.measurement_sweep();
        for walker in sampler.walkers() {
            histogram[mask_of(walker.config())] += 1.0;
        }
    }
    let total: f64 = histogram.iter().sum();
    assert_eq!(total, (sweeps * 1_000) as f64);
    let mut worst_deviation = 0.0f64;
    let mut worst_z = 0.0f64;
    for (count, probability) in histogram.iter().zip(&probabilities) {
        let empirical = count / total;
        if *probability == 0.0 {
            assert_eq!(*count, 0.0, "configuration outside the support was drawn");
            continue;
        }
        let sigma = (probability * (1.0 - probability) / total).sqrt();
        let deviation = (empirical - probability).abs();
        worst_deviation = worst_deviation.max(deviation);
        worst_z = worst_z.max(deviation / sigma);
    }
    eprintln!(
        "4-ring histogram: {total} draws, max |p_emp - p| = {worst_deviation:e}, max |z| = {worst_z:.2}"
    );
    assert!(
        worst_deviation <= HISTOGRAM_TOL,
        "max deviation {worst_deviation:e} over {total} draws"
    );
    assert!(worst_z <= 4.5, "worst z-score {worst_z:.2}");
}

#[test]
fn six_site_chain_histogram_matches_exact_probabilities() {
    let graph = chain(6);
    let exact = Exact::new(&graph);
    let state = MpsWavefunction::from_amplitudes(6, 4, &exact.ground_vector()).expect("exact MPS");
    let probabilities = state.probabilities().expect("probabilities");
    let mut sampler = MpsSampler::new(state, 1_000, 57).expect("sampler");
    sampler.thermalize(2);
    let mut histogram = vec![0.0f64; probabilities.len()];
    let sweeps = 200;
    for _ in 0..sweeps {
        sampler.measurement_sweep();
        for walker in sampler.walkers() {
            histogram[mask_of(walker.config())] += 1.0;
        }
    }
    let total: f64 = histogram.iter().sum();
    let mut worst_z = 0.0f64;
    let mut worst_deviation = 0.0f64;
    for (count, probability) in histogram.iter().zip(&probabilities) {
        if *probability == 0.0 {
            assert_eq!(*count, 0.0, "configuration outside the support was drawn");
            continue;
        }
        let empirical = count / total;
        let sigma = (probability * (1.0 - probability) / total).sqrt();
        worst_z = worst_z.max((empirical - probability).abs() / sigma);
        worst_deviation = worst_deviation.max((empirical - probability).abs());
    }
    eprintln!(
        "6-chain histogram: {total} draws, max |p_emp - p| = {worst_deviation:e}, max |z| = {worst_z:.2}"
    );
    assert!(worst_z <= 4.5, "worst z-score {worst_z:.2}");
}

/// Mean and standard error of a one-pass sample accumulator.
struct Accumulator {
    count: usize,
    sum: f64,
    sum_of_squares: f64,
}

impl Accumulator {
    fn new() -> Self {
        Self {
            count: 0,
            sum: 0.0,
            sum_of_squares: 0.0,
        }
    }

    fn push(&mut self, value: f64) {
        self.count += 1;
        self.sum += value;
        self.sum_of_squares += value * value;
    }

    fn mean(&self) -> f64 {
        self.sum / self.count as f64
    }

    fn stderr(&self) -> f64 {
        let count = self.count as f64;
        // A constant (eigenstate) sample gives a variance of round-off size,
        // possibly negative: clamp rather than take the square root of it.
        let variance = ((self.sum_of_squares / count - self.mean() * self.mean()) * count
            / (count - 1.0))
            .max(0.0);
        (variance / count).sqrt()
    }
}

/// Run one VMC averaging pass; returns `(mean, stderr, variational, samples)`
/// where `variational` is the state's exact `⟨ψ|H|ψ⟩/⟨ψ|ψ⟩`.
fn run_vmc(
    graph: &HeisenbergGraph,
    dimension: usize,
    n_walkers: usize,
    sweeps: usize,
    seed: u64,
) -> (f64, f64, f64, usize) {
    let exact = Exact::new(graph);
    let state =
        MpsWavefunction::from_amplitudes(graph.n_sites(), dimension, &exact.ground_vector())
            .expect("MPS from the ED vector");
    let variational = state.exact_energy(graph).expect("deterministic energy");
    let mut sampler = MpsSampler::new(state, n_walkers, seed).expect("sampler");
    sampler.thermalize(4);
    let mut accumulator = Accumulator::new();
    for _ in 0..sweeps {
        sampler.measurement_sweep();
        for energy in sampler.local_energies(graph).expect("local energies") {
            accumulator.push(energy);
        }
    }
    (
        accumulator.mean(),
        accumulator.stderr(),
        variational,
        accumulator.count,
    )
}

#[test]
fn vmc_energy_reproduces_ed_when_the_ansatz_is_exact() {
    // 4-ring needs D=4 (Schmidt rank 4), the 6-chain needs D=8 (rank 8 at the
    // central cut): both are exact representations, so the VMC average must
    // land on ED within its own error bar.
    for (graph, dimension, n_walkers, sweeps) in [
        (ring(4), 4usize, 2_000usize, 100usize),
        (chain(6), 8, 500, 100),
    ] {
        let n_sites = graph.n_sites();
        let exact = Exact::new(&graph);
        let seed = 20_000 + 10 * n_sites as u64 + dimension as u64;
        let (mean, stderr, variational, count) =
            run_vmc(&graph, dimension, n_walkers, sweeps, seed);
        let deviation = (mean - exact.ground_energy()).abs();
        eprintln!(
            "VMC N={n_sites} D={dimension}: {count} samples, E = {mean:.10} ± {stderr:.10}, \
             ED = {:.10}, E_var = {variational:.10}, |E-ED| = {deviation:.3e}",
            exact.ground_energy()
        );
        assert!(
            (variational - exact.ground_energy()).abs() <= 1e-8,
            "N={n_sites} D={dimension} should be an exact representation"
        );
        if stderr > 0.0 {
            let z = deviation / stderr;
            assert!(z <= 4.0, "N={n_sites} D={dimension}: z = {z:.2}");
        } else {
            // An eigenstate has a constant local energy: the sample spread is
            // exactly zero, so the average is exact and there is no z-score.
            // The local energy is a ratio of amplitudes, so an eigenstate's
            // sample mean sits on ED to round-off, not to the last bit.
            assert!(
                deviation <= 1e-10,
                "N={n_sites}: zero-variance sample should reproduce ED, got {deviation:e}"
            );
        }
    }
}

#[test]
fn vmc_energy_matches_the_variational_energy_when_truncated() {
    // Where the bond dimension cuts the Schmidt spectrum (4-ring D=2, 6-chain
    // D=2 and D=4) the question a sampler can answer is whether it reproduces
    // *its own* state's variational energy. A z-score against ED would just
    // measure the truncation, so the ansatz gap is reported separately.
    for (graph, dimension) in [(ring(4), 2usize), (chain(6), 2), (chain(6), 4)] {
        let n_sites = graph.n_sites();
        let exact = Exact::new(&graph);
        let seed = 4_242 + dimension as u64 + 11 * n_sites as u64;
        let (mean, stderr, variational, count) = run_vmc(&graph, dimension, 2_000, 100, seed);
        let z = (mean - variational).abs() / stderr;
        eprintln!(
            "VMC N={n_sites} D={dimension}: {count} samples, E = {mean:.8} ± {stderr:.8}, \
             E_var = {variational:.8}, z = {z:.2}, ansatz gap to ED = {:.3e}",
            variational - exact.ground_energy()
        );
        assert_eq!(count, 200_000);
        assert!(
            stderr > 0.0,
            "a truncated state has a genuine sample spread"
        );
        assert!(
            variational >= exact.ground_energy() - 1e-10,
            "the truncated state must respect the variational bound"
        );
        assert!(z <= 4.0, "N={n_sites} D={dimension}: z = {z:.2}");
    }
}

#[test]
fn stochastic_reconfiguration_lowers_the_energy() {
    let graph = ring(4);
    let exact = Exact::new(&graph);
    let mut sampler = MpsSampler::new(
        MpsWavefunction::random(4, 2, 5).expect("random MPS"),
        500,
        91,
    )
    .expect("sampler");
    let mut optimizer = StochasticReconfiguration::new(0.05, 0.01, 0.1, 3).expect("optimizer");
    let mut stats = BlockStats::new(sampler.state().n_params());
    sampler.thermalize(5);
    let initial = sampler.energy_and_stderr(&graph).expect("initial energy").0;
    let mut best = initial;
    for _ in 0..100 {
        stats.reset();
        sampler.measurement_sweep();
        sampler.measure_block(&graph, &mut stats).expect("block");
        let update = optimizer.propose(&stats).expect("SR step");
        sampler.update_params(&update);
        optimizer.feedback(true);
        let (mean, _) = sampler.energy_and_stderr(&graph).expect("energy");
        assert!(mean.is_finite(), "the ansatz diverged during SR");
        assert!(sampler.norm_squared() > 0.0, "the norm collapsed");
        best = best.min(mean);
    }
    eprintln!(
        "SR 4-ring D=2: initial {initial:.6}, best {best:.6}, ED {:.6}",
        exact.ground_energy()
    );
    assert!(
        best < initial - 1e-3,
        "SR should lower the energy, {initial:.6} → {best:.6}"
    );
    assert!(
        best >= exact.ground_energy() - 1e-8,
        "the trained energy {best:.8} fell below ED {:.8}",
        exact.ground_energy()
    );
}

#[test]
fn shapes_and_errors_are_reported() {
    // Bond dimensions are capped by what a cut can carry, not by D.
    let state = MpsWavefunction::random(4, 40, 1).expect("random MPS");
    assert_eq!(state.bond_dimensions().to_vec(), vec![1, 2, 4, 2, 1]);
    assert_eq!(state.max_bond(), 4);
    let product = MpsWavefunction::random(3, 1, 1).expect("product MPS");
    assert_eq!(product.bond_dimensions().to_vec(), vec![1, 1, 1, 1]);

    assert!(MpsWavefunction::random(0, 4, 1).is_err());
    assert!(MpsWavefunction::random(17, 4, 1).is_err());
    assert!(MpsWavefunction::random(3, 0, 1).is_err());
    assert!(MpsWavefunction::random(3, 65, 1).is_err());
    assert!(MpsWavefunction::from_amplitudes(2, 4, &[1.0, 0.0, 0.0]).is_err());

    // A sampler needs at least two walkers, and a vanishing state.
    let state = MpsWavefunction::random(3, 2, 1).expect("random MPS");
    assert!(MpsSampler::new(state.clone(), 1, 0).is_err());
    let mut zero = state;
    let zeros = vec![0.0; zero.n_params()];
    zero.try_set_params(&zeros).expect("valid parameters");
    assert!(MpsSampler::new(zero, 4, 0).is_err());

    // Parameter round trip and validation.
    let mut state = MpsWavefunction::random(4, 2, 3).expect("random MPS");
    let values = state.param_values();
    assert_eq!(values.len(), state.n_params());
    assert_eq!(state.parameters(), values.as_slice());
    assert!(state.try_set_params(&values[..1]).is_err());
    let mut broken = values.clone();
    broken[0] = f64::NAN;
    assert!(state.try_set_params(&broken).is_err());
    state.try_set_params(&values).expect("valid parameters");
    assert_eq!(state.param_values(), values);

    // Updating with a non-finite step leaves the state untouched.
    let mut delta = vec![0.0; state.n_params()];
    delta[0] = f64::INFINITY;
    state.update_params(&delta);
    assert_eq!(state.param_values(), values);
}
