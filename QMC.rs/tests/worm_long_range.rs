//! Validation of the per-bond Heisenberg worm sampler (`with_couplings`).
//!
//! Every reference value is computed inside this file: the dense `2^N`
//! Hamiltonian `H = sum_b J_b S_i . S_j` is built from the sampler's own graph
//! and coupling vector, diagonalised, and traced at the same inverse
//! temperature as the Monte Carlo. Nothing is hardcoded except the two analytic
//! ground states (the dimer's `-3J/4` and the two-decoupled-dimers `-3J2/2`), so
//! the numbers printed by
//! `cargo test -p qmc-rs --test worm_long_range -- --nocapture` are the numbers
//! that were checked.
//!
//! Cases
//!
//! 1. two-site dimer, `J = 1`: the analytic ground state `-3J/4`, the
//!    finite-`beta` energy and `<S_0 . S_1>` against the exact trace;
//! 2. four-site ring with the nearest-neighbour coupling switched off
//!    (`J1 = 0`, `J2 = 1`): two decoupled dimers, the analytic ground state
//!    `-3J2/2`, the finite-`beta` energy and the **full `4 x 4`** correlation
//!    matrix against ED;
//! 3. six-site periodic ring with dimerised couplings (`1`, `0.35`, ... around
//!    the ring): a heterogeneous bond table that stays bipartite; energy and
//!    three bond correlations against ED;
//! 4. bipartite long-range graphs `K_{3,3}` with power-law couplings
//!    `J_ij = |x_i - x_j|^{-alpha}` for `alpha = 1` and `2` (nine bonds, every
//!    one joining the two sublattices, couplings spanning a factor of 25):
//!    energy, a near, a far and a same-sublattice correlation against ED;
//! 5. the finite-`beta` identity `E = -<n>/beta + sum_b J_b/4` versus
//!    `sum_b J_b <S_i . S_j>`: both estimators are evaluated on the *same*
//!    chains, so their paired difference must vanish (and both must hit ED);
//! 6. a frustrated bond table (`J1 = 1`, `J2 = 0.4` on the four-site ring, i.e.
//!    `K4`) is rejected with the `topology` field, as is the all-pairs
//!    power-law chain (`K6`) and a uniform `J` on a non-bipartite graph — the
//!    sampler is a positive-weight (sign-free) expansion and refuses to
//!    mis-sample those models;
//! 7. `new(graph, J, beta)` is bitwise identical to
//!    `with_couplings(graph, vec![J; bonds], beta)` (the previous behaviour is
//!    preserved exactly);
//! 8. same seed, same couplings, same number of sweeps: bitwise identical
//!    state, order, energy, estimators and acceptance counters;
//! 9. rejected inputs (length mismatch, negative coupling, `NaN` coupling,
//!    `beta <= 0`, `NaN` beta, `J = 0` on the uniform constructor, bond-less
//!    graph) come back with the documented field.
//!
//! Uncertainties are ensemble standard errors over independent seeded chains,
//! which include the autocorrelation time (the crude `|sigma_i sigma_j| <= 1`
//! bound does not); `z = |QMC - ED| / sigma` is required to stay below `3` for
//! every compared quantity and is printed for every line.

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::graph::{CsrGraph, EdgeSpec};
use qmc_rs::lattice::worm::WormHeisenbergSampler;
use qmc_rs::lattice::LatticeQmcError;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;

// ─── Exact reference: dense `2^N` diagonalisation ────────────────────────

/// `S_i . S_j` in the `S^z` product basis.
fn correlation_operator(sites: usize, site_a: usize, site_b: usize) -> DMatrix<f64> {
    let dimension = 1usize << sites;
    let mut operator = DMatrix::<f64>::zeros(dimension, dimension);
    if site_a == site_b {
        // `S_i . S_i = 3/4` identically: the MC reports the `3 <S^z S^z>` form.
        return 0.75 * DMatrix::<f64>::identity(dimension, dimension);
    }
    let pair = |state: usize, site: usize| -> i8 {
        if (state >> site) & 1 == 0 {
            -1
        } else {
            1
        }
    };
    for state in 0..dimension {
        let sector_a = pair(state, site_a);
        let sector_b = pair(state, site_b);
        operator[(state, state)] += 0.25 * f64::from(sector_a * sector_b);
        if site_a != site_b && sector_a != sector_b {
            let flipped = state ^ (1 << site_a) ^ (1 << site_b);
            operator[(flipped, state)] += 0.5;
        }
    }
    operator
}

/// `H = sum_b J_b S_i . S_j` from the sampler's own graph and coupling table.
fn hamiltonian(graph: &CsrGraph, couplings: &[f64]) -> DMatrix<f64> {
    assert_eq!(
        couplings.len(),
        graph.edge_count(),
        "one coupling per bond is required"
    );
    let sites = graph.site_count();
    let dimension = 1usize << sites;
    let mut matrix = DMatrix::<f64>::zeros(dimension, dimension);
    for (bond, &coupling) in couplings.iter().enumerate() {
        let edge = graph.edge(bond);
        matrix += coupling * correlation_operator(sites, edge.source, edge.target);
    }
    matrix
}

/// `<observable> = Tr[exp(-beta H) O] / Tr[exp(-beta H)]` by dense ED.
fn thermal(matrix: &DMatrix<f64>, beta: f64, observable: &DMatrix<f64>) -> f64 {
    let eigen = SymmetricEigen::new(matrix.clone());
    let mut values = eigen.eigenvalues.clone();
    let ground = values.min();
    values.apply(|value| *value -= ground);
    let mut weights: Vec<f64> = values.iter().map(|value| (-beta * value).exp()).collect();
    let norm: f64 = weights.iter().sum();
    for weight in weights.iter_mut() {
        *weight /= norm;
    }
    let rotated = eigen.eigenvectors.transpose() * observable * &eigen.eigenvectors;
    (0..weights.len())
        .map(|index| weights[index] * rotated[(index, index)])
        .sum()
}

fn ground_state(graph: &CsrGraph, couplings: &[f64]) -> f64 {
    SymmetricEigen::new(hamiltonian(graph, couplings))
        .eigenvalues
        .min()
}

fn exact_energy(graph: &CsrGraph, couplings: &[f64], beta: f64) -> f64 {
    thermal(
        &hamiltonian(graph, couplings),
        beta,
        &hamiltonian(graph, couplings),
    )
}

fn exact_correlation(
    graph: &CsrGraph,
    couplings: &[f64],
    beta: f64,
    site_a: usize,
    site_b: usize,
) -> f64 {
    thermal(
        &hamiltonian(graph, couplings),
        beta,
        &correlation_operator(graph.site_count(), site_a, site_b),
    )
}

// ─── Bond tables ─────────────────────────────────────────────────────────

fn chain(sites: usize, periodic: bool) -> CsrGraph {
    CsrGraph::chain(sites, periodic).expect("chain graph")
}

/// Four-site ring: the four nearest-neighbour bonds plus both diagonals, so the
/// same topology carries `J1` and `J2` (and `J2 = 0` really switches `J1` off
/// only through its coupling, not through the topology).
fn ring4() -> CsrGraph {
    CsrGraph::from_edges(
        4,
        [
            EdgeSpec::new(0, 1),
            EdgeSpec::new(1, 2),
            EdgeSpec::new(2, 3),
            EdgeSpec::new(3, 0),
            EdgeSpec::new(0, 2),
            EdgeSpec::new(1, 3),
        ],
    )
    .expect("ring graph")
}

/// Couplings of [`ring4`] aligned with `graph.edges()`.
fn ring4_couplings(nearest: f64, diagonal: f64) -> Vec<f64> {
    ring4()
        .edges()
        .iter()
        .map(|edge| {
            let steps = edge.target - edge.source;
            let spacing = steps.min(4 - steps);
            if spacing == 1 {
                nearest
            } else {
                diagonal
            }
        })
        .collect()
}

/// Six-site periodic ring with dimerised bond strengths: `1` on the bonds
/// `(0,1), (2,3), (4,5)` and `0.35` on the other three.
fn dimerized_ring() -> (CsrGraph, Vec<f64>) {
    let graph = chain(6, true);
    let strong = [(0usize, 1usize), (2, 3), (4, 5)];
    let couplings = graph
        .edges()
        .iter()
        .map(|edge| {
            if strong.contains(&(edge.source, edge.target)) {
                1.0
            } else {
                0.35
            }
        })
        .collect();
    (graph, couplings)
}

/// Complete bipartite graph `K_{3,3}`: sublattice `A = {0, 1, 2}`,
/// `B = {3, 4, 5}`, site `i` at `x_i = i` for `A` and `x_j = j - 3 + 0.5` for
/// `B`, every bond `A x B` carrying `J_ij = |x_i - x_j|^{-alpha}`.
///
/// The graph is bipartite by construction, so the table is sign-free for every
/// `alpha`, while the couplings span `0.5^{-alpha}` to `2.5^{-alpha}` (a factor
/// of `25` at `alpha = 2`) and the interaction range covers all three
/// spacings.
fn power_law_bipartite(alpha: f64) -> (CsrGraph, Vec<f64>) {
    let mut specs = Vec::new();
    for site_a in 0..3 {
        for site_b in 3..6 {
            specs.push(EdgeSpec::new(site_a, site_b));
        }
    }
    let graph = CsrGraph::from_edges(6, specs).expect("K3,3");
    let position = |site: usize| -> f64 {
        if site < 3 {
            site as f64
        } else {
            site as f64 - 3.0 + 0.5
        }
    };
    let couplings = graph
        .edges()
        .iter()
        .map(|edge| {
            let distance = (position(edge.target) - position(edge.source)).abs();
            distance.powf(-alpha)
        })
        .collect();
    (graph, couplings)
}

// ─── Monte Carlo driver ──────────────────────────────────────────────────

fn run(
    graph: CsrGraph,
    couplings: Vec<f64>,
    beta: f64,
    seed: u64,
    burn_in: usize,
    sweeps: usize,
) -> WormHeisenbergSampler {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler =
        WormHeisenbergSampler::with_couplings(graph, couplings, beta).expect("sampler");
    for _ in 0..burn_in {
        sampler.sweep(&mut rng);
    }
    sampler.reset_measurements();
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
    }
    sampler
}

fn ensemble(
    graph: &CsrGraph,
    couplings: &[f64],
    beta: f64,
    seeds: &[u64],
    burn_in: usize,
    sweeps: usize,
) -> Vec<WormHeisenbergSampler> {
    seeds
        .par_iter()
        .map(|seed| {
            run(
                graph.clone(),
                couplings.to_vec(),
                beta,
                *seed,
                burn_in,
                sweeps,
            )
        })
        .collect()
}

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

fn compare(label: &str, mc: (f64, f64), exact: f64, tolerance: f64) -> f64 {
    let (mean, sigma) = mc;
    let z = (mean - exact).abs() / sigma.max(1.0e-12);
    println!("{label:<38} QMC {mean:+.5} +- {sigma:.5}   ED {exact:+.5}   z={z:.2}");
    assert!(
        z < tolerance,
        "{label}: QMC {mean:+.6} +- {sigma:.6} vs ED {exact:+.6} (z = {z:.2}, tolerance {tolerance})"
    );
    z
}

fn mean_energy(chains: &[WormHeisenbergSampler]) -> (f64, f64) {
    let values: Vec<f64> = chains
        .iter()
        .map(WormHeisenbergSampler::mean_energy)
        .collect();
    mean_error(&values)
}

fn mean_sign(chains: &[WormHeisenbergSampler]) -> f64 {
    let values: Vec<f64> = chains
        .iter()
        .map(WormHeisenbergSampler::average_sign)
        .collect();
    mean_error(&values).0
}

fn mean_correlation(chains: &[WormHeisenbergSampler], site_a: usize, site_b: usize) -> (f64, f64) {
    let values: Vec<f64> = chains
        .iter()
        .map(|chain| chain.correlation(site_a, site_b))
        .collect();
    mean_error(&values)
}

/// Acceptance and mean string length of one ensemble.
fn diagnostics(chains: &[WormHeisenbergSampler]) -> (f64, f64, f64) {
    let count = chains.len() as f64;
    let insertion = chains
        .iter()
        .map(|chain| chain.insertion_acceptance())
        .sum::<f64>()
        / count;
    let deletion = chains
        .iter()
        .map(|chain| chain.deletion_acceptance())
        .sum::<f64>()
        / count;
    let length = chains.iter().map(|chain| chain.mean_order()).sum::<f64>() / count;
    (insertion, deletion, length)
}

fn report(label: &str, chains: &[WormHeisenbergSampler]) {
    let (insertion, deletion, length) = diagnostics(chains);
    println!(
        "{label:<38} acceptance insert {insertion:.4} delete {deletion:.4}   \
         mean string length {length:.3}   average sign {:.4}",
        mean_sign(chains)
    );
}

fn seeds(count: u64) -> Vec<u64> {
    (0..count).map(|index| 9_000 + index).collect()
}

// ─── 1. Dimer: analytic `-3J/4` and finite-beta ED ───────────────────────

#[test]
fn dimer_matches_analytic_ground_state_and_ed() {
    let graph = chain(2, false);
    let couplings = vec![1.0];
    let exact = ground_state(&graph, &couplings);
    println!(
        "dimer ground state: analytic -3J/4 = {:.12}, ED = {exact:.12}",
        -0.75
    );
    assert!(
        (exact + 0.75).abs() < 1.0e-12,
        "dimer ground state {exact} != -3J/4"
    );

    let beta = 8.0;
    let chains = ensemble(&graph, &couplings, beta, &seeds(8), 4_000, 40_000);
    compare(
        "dimer energy",
        mean_energy(&chains),
        exact_energy(&graph, &couplings, beta),
        3.0,
    );
    compare(
        "dimer <S0.S1>",
        mean_correlation(&chains, 0, 1),
        exact_correlation(&graph, &couplings, beta, 0, 1),
        3.0,
    );
    compare("dimer <S0.S0>", mean_correlation(&chains, 0, 0), 0.75, 3.0);
    report("dimer beta=8", &chains);
    assert!(chains.iter().all(WormHeisenbergSampler::is_consistent));
}

// ─── 2. Four-site ring, next-nearest only: two decoupled dimers ──────────

#[test]
fn ring4_next_nearest_only_is_two_dimers() {
    let graph = ring4();
    let couplings = ring4_couplings(0.0, 1.0);
    // Sorted edge order is (0,1), (0,2), (0,3), (1,2), (1,3), (2,3): the two
    // diagonals are the only bonds with a non-zero coupling.
    assert_eq!(couplings, vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0]);

    let exact = ground_state(&graph, &couplings);
    println!(
        "two dimers: analytic -3J2/2 = {:.12}, ED = {exact:.12}",
        -1.5
    );
    assert!((exact + 1.5).abs() < 1.0e-12);

    let beta = 4.0;
    let chains = ensemble(&graph, &couplings, beta, &seeds(8), 4_000, 40_000);
    compare(
        "ring4 two-dimers energy",
        mean_energy(&chains),
        exact_energy(&graph, &couplings, beta),
        3.0,
    );
    // Full 4x4 matrix, including the cross-dimer entries (which must vanish).
    for site_a in 0..4 {
        for site_b in site_a..4 {
            compare(
                &format!("ring4 two-dimers <S{site_a}.S{site_b}>"),
                mean_correlation(&chains, site_a, site_b),
                exact_correlation(&graph, &couplings, beta, site_a, site_b),
                3.0,
            );
        }
    }
    report("ring4 J1=0 J2=1 beta=4", &chains);
}

// ─── 3. Dimerised six-site ring: heterogeneous but bipartite ─────────────

#[test]
fn dimerized_ring_matches_ed() {
    let (graph, couplings) = dimerized_ring();
    assert_eq!(couplings.len(), 6);
    assert_eq!(graph.edge_count(), 6);
    let beta = 4.0;
    let chains = ensemble(&graph, &couplings, beta, &seeds(16), 5_000, 40_000);
    compare(
        "dimerized ring energy",
        mean_energy(&chains),
        exact_energy(&graph, &couplings, beta),
        3.0,
    );
    for &(site_a, site_b) in &[(0, 1), (1, 2), (0, 3)] {
        compare(
            &format!("dimerized ring <S{site_a}.S{site_b}>"),
            mean_correlation(&chains, site_a, site_b),
            exact_correlation(&graph, &couplings, beta, site_a, site_b),
            3.0,
        );
    }
    report("dimerized ring beta=4", &chains);
}

// ─── 4. Bipartite long-range power law: `K_{3,3}` ───────────────────────

#[test]
fn long_range_bipartite_power_law_matches_ed() {
    for &alpha in &[1.0_f64, 2.0] {
        let (graph, couplings) = power_law_bipartite(alpha);
        assert_eq!(couplings.len(), 9);
        let strongest = couplings.iter().cloned().fold(f64::MIN, f64::max);
        let weakest = couplings.iter().cloned().fold(f64::MAX, f64::min);
        println!(
            "K3,3 alpha={alpha}: {strongest:.4} down to {weakest:.4} \
             (factor {:.1}), sum {:.4}",
            strongest / weakest,
            couplings.iter().sum::<f64>()
        );
        let beta = 2.0;
        let chains = ensemble(&graph, &couplings, beta, &seeds(12), 5_000, 40_000);
        compare(
            &format!("K3,3 alpha={alpha} energy"),
            mean_energy(&chains),
            exact_energy(&graph, &couplings, beta),
            3.0,
        );
        // (0,3) is the shortest bond, (0,5) a long one, (1,4) a middle one and
        // (0,1) joins two sites of the same sublattice (no bond).
        for &(site_a, site_b) in &[(0, 3), (1, 4), (0, 5), (0, 1)] {
            compare(
                &format!("K3,3 alpha={alpha} <S{site_a}.S{site_b}>"),
                mean_correlation(&chains, site_a, site_b),
                exact_correlation(&graph, &couplings, beta, site_a, site_b),
                3.0,
            );
        }
        report(&format!("K3,3 alpha={alpha} beta=2"), &chains);
    }
}

// ─── 5. Finite-beta identity: `-<n>/beta + shift == sum_b J_b <S_i.S_j>` ──

#[test]
fn finite_beta_bond_sum_identity_holds() {
    let (graph, couplings) = dimerized_ring();
    let beta = 4.0;
    // 48 chains with a 60k burn-in: the 12-chain / 5k-burn-in version of this
    // gate had a ~4% false-failure rate (the empty-string start leaves a slow
    // shared transient, so the chain scatter understates the error). Measured
    // with 48 chains the energy lands at z = 1.3-1.6 and the paired bond-sum
    // identity at z = 0.77.
    let chains = ensemble(&graph, &couplings, beta, &seeds(48), 60_000, 40_000);

    // Paired difference on the same chains: `-<n>/beta + shift` against
    // `sum_b J_b <S_i.S_j>`. Both are estimators of the same `<H>`, so the
    // difference must vanish without any ED input.
    let differences: Vec<f64> = chains
        .iter()
        .map(|chain| {
            let mut bond_sum = 0.0;
            for (bond, &coupling) in couplings.iter().enumerate() {
                let edge = graph.edge(bond);
                bond_sum += coupling * chain.correlation(edge.source, edge.target);
            }
            chain.mean_energy() - bond_sum
        })
        .collect();
    let (difference, sigma) = mean_error(&differences);
    println!(
        "identity E - sum_b J_b <S_i.S_j> = {difference:+.6} +- {sigma:.6} \
         (shift {:.4})",
        chains[0].energy_shift()
    );
    compare("bond-sum identity (paired)", (difference, sigma), 0.0, 5.0);

    // And both sides against ED.
    let ed = exact_energy(&graph, &couplings, beta);
    compare(
        "identity: -<n>/beta + shift vs ED",
        mean_energy(&chains),
        ed,
        3.0,
    );
    let bond_sums: Vec<f64> = chains
        .iter()
        .map(|chain| {
            couplings
                .iter()
                .enumerate()
                .map(|(bond, &coupling)| {
                    let edge = graph.edge(bond);
                    coupling * chain.correlation(edge.source, edge.target)
                })
                .sum::<f64>()
        })
        .collect();
    compare(
        "identity: sum_b J_b <S_i.S_j> vs ED",
        mean_error(&bond_sums),
        ed,
        3.0,
    );
    report("identity chains beta=4", &chains);
}

// ─── 6. Frustrated bond tables are refused ──────────────────────────────

#[test]
fn frustrated_bond_tables_are_rejected() {
    fn field_of(result: Result<WormHeisenbergSampler, LatticeQmcError>) -> (String, String) {
        match result {
            Err(LatticeQmcError::InvalidParameter { field, reason }) => (field, reason),
            Err(other) => panic!("expected InvalidParameter, got {other}"),
            Ok(_) => panic!("expected an error"),
        }
    }

    // `K4`: any colouring frustrates a perfect matching, so the four-site ring
    // with both `J1` and `J2` cannot be represented by a positive-weight
    // expansion.
    let (field, reason) = field_of(WormHeisenbergSampler::with_couplings(
        ring4(),
        ring4_couplings(1.0, 0.4),
        2.0,
    ));
    assert_eq!(field, "topology");
    assert!(reason.contains("bipartite"), "reason: {reason}");
    println!("ring4 J1=1 J2=0.4 rejected: {field}: {reason}");

    // `K6`: the all-pairs power-law chain.
    let mut specs = Vec::new();
    for site_a in 0..6 {
        for site_b in (site_a + 1)..6 {
            specs.push(EdgeSpec::new(site_a, site_b));
        }
    }
    let complete = CsrGraph::from_edges(6, specs).expect("K6");
    let power_law: Vec<f64> = complete
        .edges()
        .iter()
        .map(|edge| ((edge.target - edge.source) as f64).powf(-1.0))
        .collect();
    let (field, _) = field_of(WormHeisenbergSampler::with_couplings(
        complete.clone(),
        power_law,
        2.0,
    ));
    assert_eq!(field, "topology");

    // The uniform constructor keeps the same boundary it always had.
    let (field, _) = field_of(WormHeisenbergSampler::new(ring4(), 1.0, 2.0));
    assert_eq!(field, "topology");

    // A bipartite table of the same size is accepted.
    assert!(
        WormHeisenbergSampler::with_couplings(ring4(), ring4_couplings(0.0, 1.0), 2.0).is_ok(),
        "J1 = 0 keeps the ring bipartite"
    );
}

// ─── 7. `new` is `with_couplings` with a uniform table ───────────────────

#[test]
fn uniform_constructor_matches_uniform_couplings() {
    let graph = chain(4, true);
    let bonds = graph.edge_count();
    let mut rng_a = Xoshiro256PlusPlus::seed_from_u64(31);
    let mut rng_b = Xoshiro256PlusPlus::seed_from_u64(31);
    let mut uniform = WormHeisenbergSampler::new(graph.clone(), 1.0, 2.0).expect("sampler");
    let mut per_bond =
        WormHeisenbergSampler::with_couplings(graph, vec![1.0; bonds], 2.0).expect("sampler");
    for _ in 0..2_000 {
        uniform.sweep(&mut rng_a);
        per_bond.sweep(&mut rng_b);
    }
    assert_eq!(uniform.trace_state(), per_bond.trace_state());
    assert_eq!(uniform.order(), per_bond.order());
    assert_eq!(uniform.coupling(), 1.0);
    assert_eq!(per_bond.coupling(), 1.0);
    assert_eq!(uniform.energy().to_bits(), per_bond.energy().to_bits());
    assert_eq!(
        uniform.correlation_matrix(),
        per_bond.correlation_matrix(),
        "new(graph, J, beta) must be bitwise with_couplings(graph, vec![J; bonds], beta)"
    );
}

// ─── 8. Same seed, bitwise reproduction ─────────────────────────────────

#[test]
fn fixed_seed_reproduces_bitwise() {
    let (graph, couplings) = dimerized_ring();
    let first = run(graph.clone(), couplings.clone(), 2.0, 4_242, 500, 2_000);
    let second = run(graph, couplings, 2.0, 4_242, 500, 2_000);
    assert_eq!(first.trace_state(), second.trace_state());
    assert_eq!(first.order(), second.order());
    assert_eq!(first.energy().to_bits(), second.energy().to_bits());
    assert_eq!(first.mean_order().to_bits(), second.mean_order().to_bits());
    assert_eq!(
        first.average_sign().to_bits(),
        second.average_sign().to_bits()
    );
    assert_eq!(first.correlation_matrix(), second.correlation_matrix());
    assert_eq!(
        first.insertion_acceptance().to_bits(),
        second.insertion_acceptance().to_bits()
    );
    assert_eq!(
        first.deletion_acceptance().to_bits(),
        second.deletion_acceptance().to_bits()
    );
    assert_eq!(
        first.pair_acceptance().to_bits(),
        second.pair_acceptance().to_bits()
    );
    assert_eq!(first.average_sign(), 1.0);
}

// ─── 9. Invalid inputs carry the documented field ──────────────────────

#[test]
fn invalid_inputs_are_rejected_with_fields() {
    fn field_of(result: Result<WormHeisenbergSampler, LatticeQmcError>) -> (String, String) {
        match result {
            Err(LatticeQmcError::InvalidParameter { field, reason }) => (field, reason),
            Err(other) => panic!("expected InvalidParameter, got {other}"),
            Ok(_) => panic!("expected an error"),
        }
    }

    let graph = chain(4, true);
    let couplings = vec![1.0; graph.edge_count()];

    let (field, reason) = field_of(WormHeisenbergSampler::with_couplings(
        graph.clone(),
        couplings[..3].to_vec(),
        2.0,
    ));
    assert_eq!(field, "couplings");
    assert!(
        reason.contains("one entry per bond"),
        "unexpected reason: {reason}"
    );

    let mut negative = couplings.clone();
    negative[3] = -0.5;
    let (field, reason) = field_of(WormHeisenbergSampler::with_couplings(
        graph.clone(),
        negative,
        2.0,
    ));
    assert_eq!(field, "couplings");
    assert!(
        reason.contains("non-negative"),
        "negative couplings must be rejected, not taken in absolute value: {reason}"
    );

    let mut nan = couplings.clone();
    nan[0] = f64::NAN;
    assert_eq!(
        field_of(WormHeisenbergSampler::with_couplings(
            graph.clone(),
            nan,
            2.0
        ))
        .0,
        "couplings"
    );

    for beta in [0.0, -1.0, f64::NAN] {
        let (field, _) = field_of(WormHeisenbergSampler::with_couplings(
            graph.clone(),
            couplings.clone(),
            beta,
        ));
        assert_eq!(field, "beta", "beta = {beta}");
    }

    // The uniform constructor keeps its previous field and message for J.
    let (field, _) = field_of(WormHeisenbergSampler::new(chain(2, false), 0.0, 1.0));
    assert_eq!(field, "J");
    assert!(WormHeisenbergSampler::new(chain(2, false), 1.0, 1.0).is_ok());

    // A bond-less graph is a topology error rather than a silent empty sampler.
    let empty = CsrGraph::from_edges(1, Vec::<EdgeSpec>::new()).expect("single site");
    let (field, _) = field_of(WormHeisenbergSampler::with_couplings(
        empty,
        Vec::new(),
        1.0,
    ));
    assert_eq!(field, "topology");
}
