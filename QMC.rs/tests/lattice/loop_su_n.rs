//! Validation of the SU(N) directed-loop sampler [`SuNLoopSampler`].
//!
//! Every anchor compares the Monte Carlo estimates with dense exact
//! diagonalization of the same finite lattice (a four-site periodic ring, at
//! most `N^4 = 256` states), so the reference values are exact up to floating
//! point. Errors of the Monte Carlo averages are the standard error over
//! independent chains; `z = |MC - ED| / sigma_MC` and the tests require `z < 3`.
//!
//! The anchors are:
//!
//! 1. `N = 2` degeneracy: the sampler reproduces the existing spin-1/2 worm
//!    sampler (via `H = J sum P = 2 J sum S.S + J N_b / 2`) and the exact
//!    energies and bond correlations at `beta = 2` and `beta = 4`.
//! 2. `N = 3` and `N = 4`: exact diagonalization anchors for the energy, the
//!    two energy estimators and every bond correlation.
//! 3. The sum rule `sum_b <P_b> = -d ln Z / dJ / beta = <H> / J`, plus the
//!    normalization `<P_ii> = 1` and the bounds `-1 <= <P_ij> <= 1`.
//! 4. Bitwise reproducibility for a fixed seed, and the average sign against
//!    the exact ratio `Z_AFM / Z_FM` of the partition functions.
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::directed_loop::SuNLoopSampler;
use qmc_rs::lattice::worm::WormHeisenbergSampler;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

// --------------------------------------------------------------------------
// Exact diagonalization in the colour basis
// --------------------------------------------------------------------------

/// Local colour digits of a basis state, least significant digit first.
fn decode(mut index: usize, colors: usize, sites: usize) -> Vec<usize> {
    let mut digits = vec![0; sites];
    for digit in digits.iter_mut() {
        *digit = index % colors;
        index /= colors;
    }
    digits
}

/// Inverse of [`decode`].
fn encode(digits: &[usize], colors: usize) -> usize {
    let mut index = 0;
    for digit in digits.iter().rev() {
        index = index * colors + digit;
    }
    index
}

/// Basis index after exchanging the colours of sites `a` and `b`.
fn swap_index(index: usize, colors: usize, sites: usize, a: usize, b: usize) -> usize {
    let mut digits = decode(index, colors, sites);
    digits.swap(a, b);
    encode(&digits, colors)
}

/// Dense spectrum of `H = J sum_b P_b` plus everything needed for thermal
/// expectations.
struct Exact {
    energies: Vec<f64>,
    vectors: DMatrix<f64>,
    graph: CsrGraph,
    colors: usize,
    sites: usize,
}

impl Exact {
    fn new(graph: CsrGraph, colors: usize, coupling: f64) -> Self {
        let sites = graph.site_count();
        let dim = colors.pow(sites as u32);
        let mut matrix = DMatrix::zeros(dim, dim);
        for index in 0..dim {
            let digits = decode(index, colors, sites);
            for edge in graph.edges() {
                let mut swapped = digits.clone();
                swapped.swap(edge.source, edge.target);
                matrix[(encode(&swapped, colors), index)] += coupling;
            }
        }
        let asymmetry = (&matrix - matrix.transpose()).amax();
        assert!(asymmetry < 1e-12, "the Hamiltonian must be symmetric");
        let eigen = SymmetricEigen::new(matrix);
        Self {
            energies: eigen.eigenvalues.iter().copied().collect(),
            vectors: eigen.eigenvectors,
            graph,
            colors,
            sites,
        }
    }

    fn dimension(&self) -> usize {
        self.energies.len()
    }

    /// Boltzmann weights, shifted by the ground state energy for stability.
    fn weights(&self, beta: f64) -> Vec<f64> {
        let ground = self.energies.iter().copied().fold(f64::INFINITY, f64::min);
        let raw: Vec<f64> = self
            .energies
            .iter()
            .map(|energy| (-beta * (energy - ground)).exp())
            .collect();
        let total: f64 = raw.iter().sum();
        raw.into_iter().map(|weight| weight / total).collect()
    }

    fn expectation(&self, beta: f64, per_state: impl Fn(usize) -> f64) -> f64 {
        self.weights(beta)
            .iter()
            .enumerate()
            .map(|(state, weight)| weight * per_state(state))
            .sum()
    }

    fn energy(&self, beta: f64) -> f64 {
        self.expectation(beta, |state| self.energies[state])
    }

    /// `<P_b>` of bond `bond`: `<k|P_b|k> = sum_i v_k[i] v_k[swap_b(i)]`.
    fn bond(&self, beta: f64, bond: usize) -> f64 {
        let edge = self.graph.edge(bond);
        self.expectation(beta, |state| {
            let column = self.vectors.column(state);
            (0..self.dimension())
                .map(|index| {
                    column[index]
                        * column
                            [swap_index(index, self.colors, self.sites, edge.source, edge.target)]
                })
                .sum()
        })
    }

    fn bonds(&self, beta: f64) -> Vec<f64> {
        (0..self.graph.edge_count())
            .map(|bond| self.bond(beta, bond))
            .collect()
    }

    /// Exact `Z(+J) / Z(-J)`, i.e. the ratio of the antiferromagnetic to the
    /// ferromagnetic partition function. It equals the mean sign of the
    /// permutation expansion, whose `|W|` ensemble is the `+J` model.
    fn sign_ratio(&self, beta: f64) -> f64 {
        let logsum = |sign: f64| -> f64 {
            let values: Vec<f64> = self
                .energies
                .iter()
                .map(|energy| sign * beta * energy)
                .collect();
            let peak = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            peak + values
                .iter()
                .map(|value| (value - peak).exp())
                .sum::<f64>()
                .ln()
        };
        (logsum(-1.0) - logsum(1.0)).exp()
    }
}

// --------------------------------------------------------------------------
// Monte Carlo drivers
// --------------------------------------------------------------------------

fn seed_for(chain: u64, seed: u64) -> u64 {
    seed ^ 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(chain + 1)
}

fn run_ensemble(
    graph: &CsrGraph,
    colors: usize,
    beta: f64,
    chains: u64,
    burn_in: usize,
    sweeps: usize,
    seed: u64,
) -> Vec<SuNLoopSampler> {
    (0..chains)
        .map(|chain| {
            let mut sampler =
                SuNLoopSampler::new(graph.clone(), colors, 1.0, beta).expect("valid SU(N) sampler");
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed_for(chain, seed));
            for _ in 0..burn_in {
                sampler.sweep(&mut rng);
            }
            sampler.reset_measurements();
            for _ in 0..sweeps {
                sampler.sweep(&mut rng);
            }
            sampler
        })
        .collect()
}

/// Per-chain sweep averages of the spin-1/2 worm sampler.
struct WormRun {
    order: f64,
    bonds: Vec<f64>,
}

/// Run `chains` independent worm chains, averaging the operator count and every
/// bond correlation over sweeps.
///
/// `WormHeisenbergSampler::order` is instantaneous, so the sweep average has to
/// be taken here; its energy is `E = -<n> / beta + J N_b / 4` and its
/// correlation is `<S_i . S_j>`.
fn worm_runs(
    graph: &CsrGraph,
    coupling: f64,
    beta: f64,
    chains: u64,
    burn_in: usize,
    sweeps: usize,
    seed: u64,
) -> Vec<WormRun> {
    let edges: Vec<(usize, usize)> = graph
        .edges()
        .iter()
        .map(|edge| (edge.source, edge.target))
        .collect();
    (0..chains)
        .map(|chain| {
            let mut sampler =
                WormHeisenbergSampler::new(graph.clone(), coupling, beta).expect("valid worm");
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed_for(chain, seed));
            for _ in 0..burn_in {
                sampler.sweep(&mut rng);
            }
            let mut order = 0.0;
            let mut bonds = vec![0.0; edges.len()];
            for _ in 0..sweeps {
                sampler.sweep(&mut rng);
                order += sampler.order() as f64;
                for (average, (source, target)) in bonds.iter_mut().zip(edges.iter()) {
                    *average += sampler.correlation(*source, *target);
                }
            }
            let count = sweeps as f64;
            for average in bonds.iter_mut() {
                *average = 2.0 * *average / count + 0.5;
            }
            WormRun {
                order: order / count,
                bonds,
            }
        })
        .collect()
}

/// Mean and standard error of the mean over independent chains.
fn stats(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    assert!(count > 1.0, "at least two chains are needed");
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (count - 1.0);
    (mean, (variance / count).sqrt())
}

fn chain_stats<T>(items: &[T], observable: impl Fn(&T) -> f64) -> (f64, f64) {
    let values: Vec<f64> = items.iter().map(observable).collect();
    stats(&values)
}

fn z_score(measured: (f64, f64), exact: f64) -> f64 {
    assert!(
        measured.1.is_finite() && measured.1 > 0.0,
        "the Monte Carlo error must be finite and positive, got {:?}",
        measured
    );
    (measured.0 - exact).abs() / measured.1
}

// --------------------------------------------------------------------------
// Anchor 1: N = 2 degenerates to the spin-1/2 solver
// --------------------------------------------------------------------------

/// `H = J sum_b P_b = 2 J sum_b S_i.S_j + J N_b / 2`, so with `J = 1` on a
/// four-bond ring the loop energies are `2 E_worm + 2` and the bond correlations
/// are `2 <S_i.S_j> + 1/2`.
#[test]
fn su2_degenerates_to_the_spin_half_worm_sampler() {
    let graph = CsrGraph::chain(4, true).expect("periodic ring");
    let exact = Exact::new(graph.clone(), 2, 1.0);
    let bonds = graph.edge_count();
    for beta in [2.0, 4.0] {
        let energy_exact = exact.energy(beta);
        let bonds_exact = exact.bonds(beta);
        let sweeps = if beta > 3.0 { 4000 } else { 3000 };
        let loops = run_ensemble(&graph, 2, beta, 6, 300, sweeps, 0x51_9202);
        let (energy, error) = chain_stats(&loops, SuNLoopSampler::energy);
        let (pairs, pairs_error) = chain_stats(&loops, SuNLoopSampler::energy_from_pairs);
        let (sign, sign_error) = chain_stats(&loops, SuNLoopSampler::average_sign);
        println!(
            "N=2 beta={beta}: loop E={energy:.5} +- {error:.5} (pairs {pairs:.5} +- {pairs_error:.5}) \
             ED={energy_exact:.6} z={:.2}",
            z_score((energy, error), energy_exact)
        );
        assert!(z_score((energy, error), energy_exact) < 3.0);
        assert!(z_score((pairs, pairs_error), energy_exact) < 3.0);
        assert!(
            (sign - 1.0).abs() < 5.0 * sign_error.max(1e-12),
            "the rotated N=2 expansion is sign free, mean sign {sign:.6} +- {sign_error:.6}"
        );
        for (bond, expected) in bonds_exact.iter().enumerate() {
            let (value, bond_error) = chain_stats(&loops, |sampler| sampler.bond_correlator(bond));
            let z = z_score((value, bond_error), *expected);
            println!(
                "  bond {bond}: loop <P>={value:.5} +- {bond_error:.5} ED={expected:.6} z={z:.2}"
            );
            assert!(z < 3.0, "N=2 beta={beta} bond {bond}");
        }

        // Existing spin-1/2 solver, same `beta`. Since `P = 2 S.S + 1/2`,
        // `H = sum P = H_h(2) + N_b/2` exactly, so the spin model has to be run
        // at coupling `J = 2`: then `E_P = E_spin + N_b/2` and
        // `<P> = 2 <S_i.S_j> + 1/2`.
        let spin_coupling = 2.0;
        let spin_sweeps = if beta > 3.0 { 16_000 } else { 10_000 };
        let runs = worm_runs(
            &graph,
            spin_coupling,
            beta,
            3,
            2_000,
            spin_sweeps,
            0x51_9203,
        );
        let energies: Vec<f64> = runs
            .iter()
            .map(|run| -run.order / beta + spin_coupling * bonds as f64 / 4.0 + bonds as f64 / 2.0)
            .collect();
        let (worm_energy, worm_error) = stats(&energies);
        let z = z_score((worm_energy, worm_error), energy_exact);
        println!(
            "  worm E mapped={worm_energy:.5} +- {worm_error:.5} ED={energy_exact:.6} z={z:.2}"
        );
        assert!(z < 3.0, "worm energy N=2 beta={beta}");

        for (bond, expected) in bonds_exact.iter().enumerate() {
            let values: Vec<f64> = runs.iter().map(|run| run.bonds[bond]).collect();
            let (value, bond_error) = stats(&values);
            let z = z_score((value, bond_error), *expected);
            // The worm correlation carries a long autocorrelation time; the
            // existing ring test allows `z < 5` for the same reason.
            println!(
                "  worm bond {bond}: <P>={value:.5} +- {bond_error:.5} ED={expected:.6} z={z:.2}"
            );
            assert!(z < 5.0, "worm N=2 beta={beta} bond {bond}");
        }
    }
}

// ─── 2. Dense diagonalization anchors for N = 3 and N = 4 ──────────────

/// Lowest and highest eigenvalue of the exact spectrum.
fn spectrum(exact: &Exact) -> (f64, f64) {
    exact
        .energies
        .iter()
        .copied()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), energy| {
            (low.min(energy), high.max(energy))
        })
}

/// Check every measured bond correlation against the exact value.
///
/// The single-bond estimator is the ratio `(N + 1) p_b - 1` of two strongly
/// fluctuating signed sums, and its autocorrelation time is much longer than the
/// one of the energy; the tolerance is therefore `z < 5`, as in the existing
/// spin-1/2 ring test, and the bond *average* is checked at `z < 3`.
fn assert_bonds(loops: &[SuNLoopSampler], exact: &Exact, beta: f64, label: &str) {
    let expected_bonds = exact.bonds(beta);
    let mut worst = 0.0_f64;
    for (bond, expected) in expected_bonds.iter().enumerate() {
        let (value, error) = chain_stats(loops, |sampler| sampler.bond_correlator(bond));
        let z = z_score((value, error), *expected);
        worst = worst.max(z);
        println!("  {label} bond {bond}: <P>={value:.5} +- {error:.5} ED={expected:.6} z={z:.2}");
        assert!(z < 5.0, "{label} bond {bond}");
    }
    let (average, average_error) = chain_stats(loops, |sampler| {
        sampler.bond_correlators().iter().sum::<f64>() / expected_bonds.len() as f64
    });
    let expected_average = expected_bonds.iter().sum::<f64>() / expected_bonds.len() as f64;
    let z = z_score((average, average_error), expected_average);
    println!("  {label} bond average <P>={average:.5} +- {average_error:.5} ED={expected_average:.6} z={z:.2} (worst single bond z={worst:.2})");
    assert!(z < 3.0, "{label} bond average");
}

/// `N = 3` on the four-site ring against the `81 x 81` dense spectrum.
///
/// The permutation expansion is not sign free for `N >= 3`; at `beta = 1` the
/// mean sign is large enough for the reweighted averages to converge, and the
/// mean sign itself is compared with the exact `Z_AFM / Z_FM`.
#[test]
fn su3_matches_dense_exact_diagonalization() {
    let graph = CsrGraph::chain(4, true).expect("periodic ring");
    let colors = 3_usize;
    let beta = 1.0;
    let exact = Exact::new(graph.clone(), colors, 1.0);
    let ferromagnet = Exact::new(graph.clone(), colors, -1.0);
    let (low, high) = spectrum(&exact);
    println!(
        "N={colors}: dimension {} spectrum [{low:.4}, {high:.4}]",
        exact.dimension()
    );

    let loops = run_ensemble(&graph, colors, beta, 12, 500, 12_000, 0x3a_9001);
    let energy_exact = exact.energy(beta);
    let (energy, error) = chain_stats(&loops, SuNLoopSampler::energy);
    let (pairs, pairs_error) = chain_stats(&loops, SuNLoopSampler::energy_from_pairs);
    let (sign, sign_error) = chain_stats(&loops, SuNLoopSampler::average_sign);
    let (absolute, absolute_error) = chain_stats(&loops, SuNLoopSampler::mean_order_absolute);
    let sign_exact = exact.sign_ratio(beta);
    let absolute_exact: f64 = beta * ferromagnet.bonds(beta).iter().sum::<f64>();
    println!(
        "  E={energy:.5} +- {error:.5} (pairs {pairs:.5} +- {pairs_error:.5}) ED={energy_exact:.6} z={:.2}",
        z_score((energy, error), energy_exact)
    );
    println!(
        "  sign={sign:.5} +- {sign_error:.5} ED={sign_exact:.6} z={:.2}",
        z_score((sign, sign_error), sign_exact)
    );
    println!(
        "  <n>_abs={absolute:.5} +- {absolute_error:.5} ED={absolute_exact:.6} z={:.2}",
        z_score((absolute, absolute_error), absolute_exact)
    );
    assert!(
        z_score((energy, error), energy_exact) < 3.0,
        "N=3 energy from the operator count"
    );
    assert!(
        z_score((pairs, pairs_error), energy_exact) < 3.0,
        "N=3 energy from the bond correlations"
    );
    assert!(
        z_score((sign, sign_error), sign_exact) < 3.0,
        "N=3 average sign"
    );
    assert!(
        z_score((absolute, absolute_error), absolute_exact) < 3.0,
        "N=3 operator count of the |W| ensemble"
    );
    assert_bonds(&loops, &exact, beta, "N=3");
}

/// `N = 4` on the four-site ring against the `256 x 256` dense spectrum.
#[test]
fn su4_matches_dense_exact_diagonalization() {
    let graph = CsrGraph::chain(4, true).expect("periodic ring");
    let colors = 4_usize;
    let beta = 1.0;
    let exact = Exact::new(graph.clone(), colors, 1.0);
    let ferromagnet = Exact::new(graph.clone(), colors, -1.0);
    let (low, high) = spectrum(&exact);
    println!(
        "N={colors}: dimension {} spectrum [{low:.4}, {high:.4}]",
        exact.dimension()
    );

    let loops = run_ensemble(&graph, colors, beta, 12, 500, 10_000, 0x4b_4001);
    let energy_exact = exact.energy(beta);
    let (energy, error) = chain_stats(&loops, SuNLoopSampler::energy);
    let (pairs, pairs_error) = chain_stats(&loops, SuNLoopSampler::energy_from_pairs);
    let (sign, sign_error) = chain_stats(&loops, SuNLoopSampler::average_sign);
    let (absolute, absolute_error) = chain_stats(&loops, SuNLoopSampler::mean_order_absolute);
    let sign_exact = exact.sign_ratio(beta);
    let absolute_exact: f64 = beta * ferromagnet.bonds(beta).iter().sum::<f64>();
    println!(
        "  E={energy:.5} +- {error:.5} (pairs {pairs:.5} +- {pairs_error:.5}) ED={energy_exact:.6} z={:.2}",
        z_score((energy, error), energy_exact)
    );
    println!(
        "  sign={sign:.5} +- {sign_error:.5} ED={sign_exact:.6} z={:.2}",
        z_score((sign, sign_error), sign_exact)
    );
    println!(
        "  <n>_abs={absolute:.5} +- {absolute_error:.5} ED={absolute_exact:.6} z={:.2}",
        z_score((absolute, absolute_error), absolute_exact)
    );
    assert!(
        z_score((energy, error), energy_exact) < 3.0,
        "N=4 energy from the operator count"
    );
    assert!(
        z_score((pairs, pairs_error), energy_exact) < 3.0,
        "N=4 energy from the bond correlations"
    );
    assert!(
        z_score((sign, sign_error), sign_exact) < 3.0,
        "N=4 average sign"
    );
    assert!(
        z_score((absolute, absolute_error), absolute_exact) < 3.0,
        "N=4 operator count of the |W| ensemble"
    );
    assert_bonds(&loops, &exact, beta, "N=4");
}

// ─── 3. Sum rule, normalization and bounds ─────────────────────────────

/// `sum_b <P_b> = <H> / J = -d ln Z / dJ`, the two energy estimators, and the
/// normalization of the bond correlations.
#[test]
fn sum_rule_and_normalization() {
    let graph = CsrGraph::chain(4, true).expect("periodic ring");
    let beta = 1.0;
    for colors in [2_usize, 3, 4] {
        let loops = run_ensemble(
            &graph,
            colors,
            beta,
            6,
            400,
            6_000,
            0x7c_0000 + colors as u64,
        );
        let (energy, error) = chain_stats(&loops, SuNLoopSampler::energy);
        let (pairs, pairs_error) = chain_stats(&loops, SuNLoopSampler::energy_from_pairs);
        let (bond_sum, bond_sum_error) =
            chain_stats(&loops, |sampler| sampler.bond_correlators().iter().sum());
        let combined = (error * error + pairs_error * pairs_error).sqrt();
        println!(
            "N={colors}: <H>={energy:.5} +- {error:.5}  from <P>: {pairs:.5} +- {pairs_error:.5}  \
             sum_b <P_b>={bond_sum:.5} +- {bond_sum_error:.5}"
        );
        // The two energy estimators come from independent parts of the same
        // configuration, so their statistical errors are added in quadrature.
        assert!(
            (energy - pairs).abs() < 3.0 * combined,
            "N={colors}: the two energy estimators disagree"
        );
        // `J = 1`, so the sum rule is `sum_b <P_b> = <H>`.
        let sum_error = (error * error + bond_sum_error * bond_sum_error).sqrt();
        assert!(
            (energy - bond_sum).abs() < 3.0 * sum_error,
            "N={colors}: sum rule sum_b <P_b> = <H> / J violated"
        );

        // Bounds hold for the ensemble average: a single chain estimates `p_b`
        // as a ratio of two signed sums and may step outside `[-1, 1]` while the
        // sign is small.
        for bond in 0..graph.edge_count() {
            let (value, value_error) = chain_stats(&loops, |sampler| sampler.bond_correlator(bond));
            assert!(
                (-1.0..=1.0).contains(&value),
                "N={colors}: <P_{bond}> = {value} +- {value_error} outside [-1, 1]"
            );
            // The projection weight `(1 + <P>)/2` is the probability that the
            // bond projects onto its symmetric channel.
            let weight = (1.0 + value) / 2.0;
            assert!(
                (0.0..=1.0).contains(&weight),
                "N={colors}: projection weight {weight} outside [0, 1]"
            );
        }
        for sampler in &loops {
            assert!(sampler.is_consistent(), "N={colors}: inconsistent state");
            for site in 0..graph.site_count() {
                assert_eq!(
                    sampler.pair_correlator(site, site),
                    1.0,
                    "N={colors}: <P_ii> must be 1"
                );
            }
            // Off-bond correlators are not defined by the sampler.
            assert!(sampler.pair_correlator(0, 2).is_nan());
        }
    }
}

// ─── 4. Reproducibility and input validation ───────────────────────────

/// The same seed reproduces the trajectory bit for bit, in both expansions.
#[test]
fn same_seed_is_bitwise_reproducible() {
    let graph = CsrGraph::chain(4, true).expect("periodic ring");
    for colors in [2_usize, 3] {
        let run = |seed: u64| {
            let mut sampler =
                SuNLoopSampler::new(graph.clone(), colors, 1.0, 2.0).expect("valid sampler");
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            for _ in 0..500 {
                sampler.sweep(&mut rng);
            }
            sampler
        };
        let left = run(0xdead_beef);
        let right = run(0xdead_beef);
        assert_eq!(left.trace_state(), right.trace_state(), "N={colors} state");
        assert_eq!(left.order(), right.order(), "N={colors} order");
        assert_eq!(
            left.energy().to_bits(),
            right.energy().to_bits(),
            "N={colors} energy"
        );
        assert_eq!(
            left.average_sign().to_bits(),
            right.average_sign().to_bits(),
            "N={colors} sign"
        );
        assert_eq!(
            left.energy_from_pairs().to_bits(),
            right.energy_from_pairs().to_bits(),
            "N={colors} pair energy"
        );
        assert_eq!(
            left.bond_correlators(),
            right.bond_correlators(),
            "N={colors} bond correlations"
        );
        assert_eq!(left.samples(), right.samples(), "N={colors} samples");
        // The single-chain bond estimator is a ratio of two signed sums and may
        // step outside `[-1, 1]` while the sign is small, so only the exact
        // diagonal is printed here; the ensemble-level bond values are checked
        // in the anchors above.
        println!(
            "N={colors}: order {} energy {:.6} samples {} sign {:.4} <P_00> {:.1}",
            left.order(),
            left.energy(),
            left.samples(),
            left.average_sign(),
            left.pair_correlator(0, 0)
        );
    }
}

/// Invalid parameters and non-bipartite `N = 2` graphs are rejected.
#[test]
fn rejects_invalid_input() {
    let ring = CsrGraph::chain(4, true).expect("periodic ring");
    assert!(SuNLoopSampler::new(ring.clone(), 1, 1.0, 1.0).is_err());
    assert!(SuNLoopSampler::new(ring.clone(), 0, 1.0, 1.0).is_err());
    assert!(SuNLoopSampler::new(ring.clone(), 256, 1.0, 1.0).is_err());
    assert!(SuNLoopSampler::new(ring.clone(), 3, 0.0, 1.0).is_err());
    assert!(SuNLoopSampler::new(ring.clone(), 3, -1.0, 1.0).is_err());
    assert!(SuNLoopSampler::new(ring.clone(), 3, f64::NAN, 1.0).is_err());
    assert!(SuNLoopSampler::new(ring.clone(), 3, f64::INFINITY, 1.0).is_err());
    assert!(SuNLoopSampler::new(ring.clone(), 3, 1.0, 0.0).is_err());
    assert!(SuNLoopSampler::new(ring.clone(), 3, 1.0, -2.0).is_err());
    assert!(SuNLoopSampler::new(ring.clone(), 3, 1.0, f64::NAN).is_err());
    // A triangle is not bipartite, so the sign-free `N = 2` expansion does not
    // exist there; `N >= 3` still works but carries a sign.
    let triangle = CsrGraph::chain(3, true).expect("triangle");
    assert!(SuNLoopSampler::new(triangle.clone(), 2, 1.0, 1.0).is_err());
    assert!(SuNLoopSampler::new(triangle, 3, 1.0, 1.0).is_ok());
}
