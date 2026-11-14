//! Resonating-valence-bond (RVB) trial states: analytic anchors, exact
//! diagonalisation, Monte Carlo normalisation and the SR pipeline.
//!
//! Pose: `|ψ> = Σ_C f_C |C>` on a finite spin lattice with `|C>` a product of
//! singlets on the dimers of a perfect matching, and amplitude
//! `⟨s|ψ⟩ = 2^{-N/2} Σ_{C compatible with s} f_C (−1)^{#dimers with the
//! lower-index site down}`. Every number checked here is either derived by
//! hand in the assertions' comments or computed by the dense ED helper below;
//! nothing is copied from a table.

use nalgebra::{DMatrix, SymmetricEigen};

use qmc_rs::variational::wavefunction::{HeisenbergGraph, RvbSampler, RvbWavefunction, SpinConfig};
use qmc_rs::variational::{
    BlockStats, GradBuffer, Optimizer, ParamGradBuffer, StochasticReconfiguration, WaveFunction,
    WaveFunctionParams,
};

/// Machine-precision tolerance for closed-form comparisons.
const TOL: f64 = 1e-12;

fn graph_ring(n_sites: usize) -> HeisenbergGraph {
    HeisenbergGraph::ring(n_sites, 1.0).expect("ring graph")
}

fn rvb_ring(n_sites: usize) -> RvbWavefunction {
    RvbWavefunction::ring(n_sites).expect("ring RVB state")
}

/// Configuration from `n_sites` bits; bit `site` set means spin up.
fn config_from_bits(bits: u64, n_sites: usize) -> SpinConfig {
    let spins: Vec<f64> = (0..n_sites)
        .map(|site| if bits >> site & 1 == 1 { 1.0 } else { -1.0 })
        .collect();
    SpinConfig::new(spins).expect("valid configuration")
}

fn config_up_downs(up: &[bool]) -> SpinConfig {
    SpinConfig::from_up_downs(up)
}

// ── Dense exact diagonalisation in the S^z = 0 sector ──────────────────────

/// `H = Σ_bonds J S_i·S_j` diagonalised exactly on the `S^z = 0` sector.
///
/// The spin basis is `m ∈ {0, 1}^N` with bit `i` set for `↑`, the same
/// convention as [`SpinConfig`]. The matrix elements follow from
/// `S_i·S_j = S^z_i S^z_j + ½(S^+_i S^-_j + S^-_i S^+_j)`:
/// diagonal `J s_i s_j / 4`, off-diagonal `J/2` between antiparallel partners.
struct Exact {
    basis: Vec<u64>,
    index: Vec<usize>,
    energies: Vec<f64>,
    ground: Vec<f64>,
}

impl Exact {
    fn new(graph: &HeisenbergGraph) -> Self {
        let n_sites = graph.n_sites();
        let half = n_sites / 2;
        let basis: Vec<u64> = (0u64..(1u64 << n_sites))
            .filter(|bits| bits.count_ones() as usize == half)
            .collect();
        let dim = basis.len();
        let mut index = vec![usize::MAX; 1usize << n_sites];
        for (row, &bits) in basis.iter().enumerate() {
            index[bits as usize] = row;
        }
        let mut hamiltonian = DMatrix::<f64>::zeros(dim, dim);
        for (row, &bits) in basis.iter().enumerate() {
            for &(left, right) in graph.bonds() {
                let left_up = bits >> left & 1 == 1;
                let right_up = bits >> right & 1 == 1;
                let left_spin = if left_up { 1.0 } else { -1.0 };
                let right_spin = if right_up { 1.0 } else { -1.0 };
                hamiltonian[(row, row)] += 0.25 * graph.coupling() * left_spin * right_spin;
                if left_up != right_up {
                    let flipped = (bits ^ (1 << left) ^ (1 << right)) as usize;
                    hamiltonian[(row, index[flipped])] += 0.5 * graph.coupling();
                }
            }
        }
        let eigen = SymmetricEigen::new(hamiltonian);
        let mut order: Vec<usize> = (0..dim).collect();
        order.sort_by(|a, b| {
            eigen.eigenvalues[*a]
                .partial_cmp(&eigen.eigenvalues[*b])
                .expect("symmetric spectrum is ordered")
        });
        let energies: Vec<f64> = order.iter().map(|&k| eigen.eigenvalues[k]).collect();
        let ground: Vec<f64> = (0..dim)
            .map(|row| eigen.eigenvectors[(row, order[0])])
            .collect();
        Self {
            basis,
            index,
            energies,
            ground,
        }
    }

    fn ground_energy(&self) -> f64 {
        self.energies[0]
    }

    /// `⟨S_i·S_j⟩` in the ground state (no `J`).
    ///
    /// `⟨S_i·S_j⟩ = Σ_s [¼ s_i s_j ψ(s)² + ½ ψ(s) ψ(s^{ij})] / Σ_s ψ(s)²`,
    /// the second term only for an antiparallel pair.
    fn bond_correlation(&self, left: usize, right: usize) -> f64 {
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for (row, &bits) in self.basis.iter().enumerate() {
            let amplitude = self.ground[row];
            denominator += amplitude * amplitude;
            let left_up = bits >> left & 1 == 1;
            let right_up = bits >> right & 1 == 1;
            let left_spin = if left_up { 1.0 } else { -1.0 };
            let right_spin = if right_up { 1.0 } else { -1.0 };
            numerator += 0.25 * left_spin * right_spin * amplitude * amplitude;
            if left_up != right_up {
                let flipped = (bits ^ (1 << left) ^ (1 << right)) as usize;
                let partner = self.ground[self.index[flipped]];
                numerator += 0.5 * amplitude * partner;
            }
        }
        numerator / denominator
    }

    /// Squared overlap `|⟨RVB|ED⟩|² / (⟨RVB|RVB⟩ ⟨ED|ED⟩)`, in `[0, 1]`.
    fn squared_overlap(&self, rvb: &RvbWavefunction) -> f64 {
        let mut overlap = 0.0;
        let mut norm = 0.0;
        for (row, &bits) in self.basis.iter().enumerate() {
            let amplitude = rvb
                .amplitude(&config_from_bits(bits, rvb.n_sites()))
                .expect("amplitude");
            overlap += amplitude * self.ground[row];
            norm += amplitude * amplitude;
        }
        let ed_norm: f64 = self.ground.iter().map(|value| value * value).sum();
        overlap * overlap / (norm * ed_norm)
    }
}

// ── 2 sites: the single singlet ────────────────────────────────────────────

#[test]
fn two_site_singlet_matches_analytic() {
    let rvb = rvb_ring(2);
    let graph = graph_ring(2);

    assert_eq!(rvb.n_coverings(), 1);
    assert_eq!(rvb.n_params(), 0);
    assert!((rvb.singlet_factor() - 0.5f64.sqrt()).abs() < TOL);
    assert_eq!(rvb.covering(0), Some(&[(0usize, 1usize)][..]));

    // |C> = (|↑↓> − |↓↑>)/√2, so the amplitudes are ±1/√2.
    let up_down = config_up_downs(&[true, false]);
    let down_up = config_up_downs(&[false, true]);
    let plus = rvb.amplitude(&up_down).expect("amplitude");
    let minus = rvb.amplitude(&down_up).expect("amplitude");
    assert!((plus - 0.5f64.sqrt()).abs() < TOL, "ψ(↑↓) = {plus}");
    assert!((minus + 0.5f64.sqrt()).abs() < TOL, "ψ(↓↑) = {minus}");
    assert!((plus / minus + 1.0).abs() < TOL, "singlet amplitude ratio");

    // ⟨ψ|ψ⟩ = 2 · (1/√2)² = 1, and the equal-spin sectors have zero overlap.
    assert!((rvb.exact_norm_squared() - 1.0).abs() < TOL);
    assert_eq!(rvb.amplitude(&config_up_downs(&[true, true])).unwrap(), 0.0);
    assert_eq!(
        rvb.amplitude(&config_up_downs(&[false, false])).unwrap(),
        0.0
    );

    // E = −3J/4 for the singlet, J = 1, and it is an exact eigenstate: the
    // local energy is configuration-independent.
    let energy = rvb.exact_energy(&graph).expect("exact energy");
    assert!((energy + 0.75).abs() < TOL, "E = {energy}");
    for bits in [0b01u64, 0b10] {
        let local = rvb
            .local_energy(&config_from_bits(bits, 2), &graph)
            .expect("local energy");
        assert!((local + 0.75).abs() < TOL, "E_L = {local}");
    }
    assert!((rvb.exact_bond_correlation(0, 1).unwrap() + 0.75).abs() < TOL);

    // The sign and log-amplitude interface agree with the raw amplitude.
    assert!((rvb.sign(&up_down) - 1.0).abs() < TOL);
    assert!((rvb.sign(&down_up) + 1.0).abs() < TOL);
    // ln|ψ| = −½ ln 2 for the singlet amplitude 1/√2.
    let expected_log = -0.5 * 2.0f64.ln();
    assert!((rvb.log_psi(&up_down) - expected_log).abs() < TOL);

    // Coupling scales the energy linearly.
    let doubled = HeisenbergGraph::ring(2, 2.0).expect("graph");
    let scaled = rvb.exact_energy(&doubled).expect("exact energy");
    assert!((scaled + 1.5).abs() < TOL, "J=2 gives {scaled}");

    // ED reproduces the analytic singlet: E0 = −3/4, ⟨S_0·S_1⟩ = −3/4.
    let exact = Exact::new(&graph);
    assert!((exact.ground_energy() + 0.75).abs() < TOL);
    assert!((exact.bond_correlation(0, 1) + 0.75).abs() < TOL);
    assert!((exact.squared_overlap(&rvb) - 1.0).abs() < TOL);
}

// ── 4 sites: the equal-weight RVB state is the exact ground state ──────────

#[test]
fn four_site_ring_is_the_exact_ground_state() {
    let rvb = rvb_ring(4);
    let graph = graph_ring(4);

    // Two nearest-neighbour coverings: (01)(23) and (12)(30).
    assert_eq!(rvb.n_coverings(), 2);
    assert_eq!(rvb.n_params(), 0);
    let mut coverings: Vec<Vec<(usize, usize)>> = (0..rvb.n_coverings())
        .map(|index| rvb.covering(index).expect("covering").to_vec())
        .collect();
    coverings.sort();
    assert_eq!(
        coverings,
        vec![
            vec![(0usize, 1usize), (2, 3)],
            vec![(0usize, 3usize), (1, 2)],
        ]
    );

    // Amplitudes from ψ(s) = 2^{-2} Σ_{compatible C} (−1)^{#dimers_L down}:
    // ring-bond pairs get −1/2 (both coverings contribute −1/4 each), the
    // diagonal pairs (02) and (13) get +1 (one covering, compatible, even).
    let ring_bonds = [(0usize, 1usize), (1, 2), (2, 3), (3, 0)];
    for left in 0..4usize {
        for right in (left + 1)..4usize {
            let bits = (1u64 << left) | (1u64 << right);
            let amplitude = rvb
                .amplitude(&config_from_bits(bits, 4))
                .expect("amplitude");
            let is_ring_bond =
                ring_bonds.contains(&(left, right)) || ring_bonds.contains(&(right, left));
            let expected = if is_ring_bond { -0.5 } else { 1.0 };
            assert!(
                (amplitude - expected).abs() < TOL,
                "ψ({left}{right}) = {amplitude}, expected {expected}"
            );
        }
    }
    // ⟨ψ|ψ⟩ = 4·(1/4) + 2·1 = 3.
    assert!((rvb.exact_norm_squared() - 3.0).abs() < TOL);

    // ED on the 4-ring: spectrum {−2, −1, 0, 0, 0, 1}, so E0 = −2.
    let exact = Exact::new(&graph);
    let spectrum: Vec<String> = exact
        .energies
        .iter()
        .map(|energy| format!("{energy:.6}"))
        .collect();
    println!("4-ring spectrum: [{}]", spectrum.join(", "));
    assert!(
        (exact.ground_energy() + 2.0).abs() < 1e-10,
        "E0 = {}",
        exact.ground_energy()
    );

    // The RVB energy is exactly E0: this state is the exact ground state, so
    // the variational gap closes.
    let energy = rvb.exact_energy(&graph).expect("exact energy");
    let gap = energy - exact.ground_energy();
    println!(
        "4-ring: E_RVB = {energy:.15}, E0 = {:.15}, gap = {gap:.3e}",
        exact.ground_energy()
    );
    assert!((energy + 2.0).abs() < 1e-12, "E_RVB = {energy}");
    assert!((gap - 0.0).abs() < 1e-12, "gap = {gap}");
    assert!((exact.squared_overlap(&rvb) - 1.0).abs() < 1e-12);

    // Zero variance: every configuration in the support carries E0.
    for bits in 0u64..(1u64 << 4) {
        if bits.count_ones() != 2 {
            continue;
        }
        let config = config_from_bits(bits, 4);
        if rvb.amplitude(&config).expect("amplitude") == 0.0 {
            continue;
        }
        let local = rvb.local_energy(&config, &graph).expect("local energy");
        assert!((local + 2.0).abs() < 1e-12, "E_L(s={bits:04b}) = {local}");
    }

    // Per-bond correlations: −1/2 on every ring bond (sum = E0), matching ED.
    let mut total = 0.0;
    for &(left, right) in graph.bonds() {
        let value = rvb
            .exact_bond_correlation(left, right)
            .expect("correlation");
        total += value;
        assert!(
            (value + 0.5).abs() < 1e-12,
            "⟨S_{left}·S_{right}⟩ = {value}"
        );
        let ed_value = exact.bond_correlation(left, right);
        assert!(
            (value - ed_value).abs() < 1e-12,
            "RVB {value} vs ED {ed_value} on ({left}, {right})"
        );
    }
    assert!((total + 2.0).abs() < 1e-12);
}

// ── 6 sites: a genuine variational gap ────────────────────────────────────

#[test]
fn six_site_ring_has_a_positive_gap() {
    let rvb = rvb_ring(6);
    let graph = graph_ring(6);

    // Two nearest-neighbour coverings on the hexagon, ⟨C1|C2⟩ = 2^{1−3} = 1/4,
    // so Z = 2 + 2/4 = 5/2.
    assert_eq!(rvb.n_coverings(), 2);
    assert!(
        (rvb.exact_norm_squared() - 2.5).abs() < TOL,
        "Z = {}",
        rvb.exact_norm_squared()
    );

    // Hand result: ⟨C|H|C⟩ = −9/4 per covering (three singlet bonds at −3/4),
    // ⟨C1|H|C2⟩ = −9/8, so E = (2·(−9/4) + 2·(−9/8))/(5/2) = −27/10.
    let energy = rvb.exact_energy(&graph).expect("exact energy");
    println!("6-ring: E_RVB = {energy:.15}");
    assert!((energy + 2.7).abs() < 1e-12, "E_RVB = {energy}");

    // ED on the hexagon: E0 = −2.802775637…, the known Heisenberg result.
    let exact = Exact::new(&graph);
    let ground = exact.ground_energy();
    println!("6-ring: E0(ED) = {ground:.15}");
    assert!((ground + 2.802775637731995).abs() < 1e-9, "E0 = {ground}");

    let gap = energy - ground;
    println!(
        "6-ring: gap = {gap:.15} ({:.4} % of |E0|)",
        100.0 * gap / ground.abs()
    );
    assert!(
        gap > 0.0,
        "the RVB state must not beat the exact ground state"
    );
    assert!((gap - 0.1027756377).abs() < 1e-8, "gap = {gap}");
    assert!(energy < 0.0);

    // Variational bound and the overlap diagnostic: close but not exact.
    assert!(energy >= ground - TOL);
    let overlap = exact.squared_overlap(&rvb);
    println!("6-ring: |⟨RVB|ED⟩|² = {overlap:.12}");
    assert!(
        overlap > 0.97 && overlap < 1.0 - 1e-6,
        "overlap = {overlap}"
    );

    // Bond correlations: the NN bonds of the hexagon are all equivalent.
    for &(left, right) in graph.bonds() {
        let value = rvb
            .exact_bond_correlation(left, right)
            .expect("correlation");
        let ed_value = exact.bond_correlation(left, right);
        println!("6-ring ⟨S_{left}·S_{right}⟩: RVB {value:+.9}, ED {ed_value:+.9}");
        assert!(value < 0.0);
        assert!(
            (value - ed_value).abs() < 0.05,
            "RVB {value} vs ED {ed_value}"
        );
    }
}

// ── Coverings: completeness, distinctness, guards ─────────────────────────

/// All `S^z = 0` bit masks of an `n_sites` ring, as used by the ED helper.
fn balanced_bits(n_sites: usize) -> Vec<u64> {
    (0u64..(1u64 << n_sites))
        .filter(|bits| bits.count_ones() as usize == n_sites / 2)
        .collect()
}

#[test]
fn coverings_are_complete_distinct_and_guarded() {
    // A ring admits exactly two nearest-neighbour coverings, for every even N.
    // A two-site ring is a single bond: one covering, not two.
    assert_eq!(rvb_ring(2).n_coverings(), 1);
    for n_sites in [4usize, 6, 8] {
        assert_eq!(rvb_ring(n_sites).n_coverings(), 2, "N = {n_sites}");
    }

    // The complete matching graph has (N−1)!! coverings: 1, 3, 15, 105.
    for (n_sites, expected) in [(2usize, 1usize), (4, 3), (6, 15), (8, 105)] {
        let rvb = RvbWavefunction::ring_with_long_bonds(n_sites, 0.0).expect("state");
        assert_eq!(rvb.n_coverings(), expected, "N = {n_sites}");
        let mut coverings: Vec<Vec<(usize, usize)>> = Vec::new();
        for index in 0..rvb.n_coverings() {
            let covering = rvb.covering(index).expect("covering").to_vec();
            let mut covered = vec![false; n_sites];
            for &(left, right) in &covering {
                assert!(left < right, "dimers are stored with i < j");
                assert!(!covered[left] && !covered[right], "site covered twice");
                covered[left] = true;
                covered[right] = true;
            }
            assert!(covered.iter().all(|&flag| flag), "site left uncovered");
            assert_eq!(covering.len(), n_sites / 2);
            coverings.push(covering);
        }
        let mut sorted = coverings.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), coverings.len(), "duplicate covering");
    }

    // Ring coverings are the two Kekulé structures; on four sites they share
    // no dimer, on six sites the union is the hexagon.
    let ring_four: Vec<Vec<(usize, usize)>> = (0..2)
        .map(|index| rvb_ring(4).covering(index).expect("covering").to_vec())
        .collect();
    assert_eq!(ring_four[0], vec![(0usize, 1usize), (2, 3)]);
    assert_eq!(ring_four[1], vec![(0usize, 3usize), (1, 2)]);

    // `from_bonds` accepts any graph with a perfect matching and reproduces
    // the ring state when given the ring bonds in either orientation.
    let from_bonds =
        RvbWavefunction::from_bonds(4, &[(0, 1), (1, 2), (2, 3), (0, 3)]).expect("from_bonds");
    assert_eq!(from_bonds.n_coverings(), 2);
    assert_eq!(from_bonds.n_params(), 0);
    let graph_four = graph_ring(4);
    let reference = rvb_ring(4).exact_energy(&graph_four).expect("energy");
    let rebuilt = from_bonds.exact_energy(&graph_four).expect("energy");
    assert!((rebuilt - reference).abs() < TOL);

    // Guards: odd site counts, out-of-range sizes, graphs without a perfect
    // matching, and the covering-count cap.
    for bad in [0usize, 1, 3, 17, 18] {
        assert!(
            RvbWavefunction::ring(bad).is_err(),
            "N = {bad} must be rejected"
        );
    }
    assert!(RvbWavefunction::from_bonds(4, &[(0, 1)]).is_err());
    assert!(RvbWavefunction::from_bonds(4, &[]).is_err());
    // K16 has 2 027 025 coverings, far above MAX_COVERINGS.
    let overflow = RvbWavefunction::ring_with_long_bonds(16, 0.0);
    assert!(overflow.is_err(), "the covering cap must reject K16");
    // θ is validated on construction and on `try_set_params`.
    assert!(RvbWavefunction::ring_with_long_bonds(6, 25.0).is_err());
    assert!(RvbWavefunction::ring_with_long_bonds(6, f64::NAN).is_err());

    // A two-site ring has no long dimer, so the parameter disappears.
    let two = RvbWavefunction::ring_with_long_bonds(2, 0.7).expect("state");
    assert_eq!(two.n_params(), 0);
    assert_eq!(two.theta(), 0.0);
    assert_eq!(two.weight_normalisation(), 0);

    // `HeisenbergGraph` validates its own inputs.
    assert!(HeisenbergGraph::new(4, vec![(0, 0)], 1.0).is_err());
    assert!(HeisenbergGraph::new(4, Vec::new(), 1.0).is_err());
    assert!(HeisenbergGraph::ring(2, f64::INFINITY).is_err());
    assert!((HeisenbergGraph::ring(2, 3.0).expect("graph").coupling() - 3.0).abs() < TOL);
}

// ── Normalisation: independent covering-overlap route ─────────────────────

/// The even-first dimer orientation, re-derived here so the test does not
/// borrow the implementation's verdict on its own gauge.
fn oriented_pair(left: usize, right: usize) -> (usize, usize) {
    if (left ^ right) & 1 == 1 && !left.is_multiple_of(2) {
        (right, left)
    } else {
        (left, right)
    }
}

/// `|C>` as a dense `S^z = 0` vector: `2^{-N/4}` times `(−1)^{head down}` per
/// dimer, `0` when the dimer is parallel.
fn covering_vector(rvb: &RvbWavefunction, index: usize) -> Vec<f64> {
    let n_sites = rvb.n_sites();
    let dimers = rvb.covering(index).expect("covering");
    let factor = 0.5f64.sqrt().powi(n_sites as i32 / 2);
    let mut vector = Vec::new();
    for bits in balanced_bits(n_sites) {
        let mut amplitude = factor;
        for &(left, right) in dimers {
            let (head, tail) = oriented_pair(left, right);
            let head_up = bits >> head & 1 == 1;
            let tail_up = bits >> tail & 1 == 1;
            if head_up == tail_up {
                amplitude = 0.0;
                break;
            }
            if !head_up {
                amplitude = -amplitude;
            }
        }
        vector.push(amplitude);
    }
    vector
}

/// `⟨ψ|ψ⟩ = Σ_{C,C'} f_C f_C' ⟨C|C'⟩` computed from the dense covering
/// vectors, i.e. without reusing [`RvbWavefunction::exact_norm_squared`].
fn covering_overlap_norm(rvb: &RvbWavefunction) -> f64 {
    let vectors: Vec<Vec<f64>> = (0..rvb.n_coverings())
        .map(|index| covering_vector(rvb, index))
        .collect();
    let weights: Vec<f64> = (0..rvb.n_coverings())
        .map(|index| rvb.covering_weight(index).expect("weight"))
        .collect();
    let mut total = 0.0;
    for (a, first) in vectors.iter().enumerate() {
        for (b, second) in vectors.iter().enumerate() {
            let dot: f64 = first.iter().zip(second).map(|(x, y)| x * y).sum();
            total += weights[a] * weights[b] * dot;
        }
    }
    total
}

#[test]
fn normalisation_matches_the_covering_overlap_algebra() {
    let states: Vec<(&str, RvbWavefunction)> = vec![
        ("ring(2)", rvb_ring(2)),
        ("ring(4)", rvb_ring(4)),
        ("ring(6)", rvb_ring(6)),
        ("ring(8)", rvb_ring(8)),
        (
            "weighted(4, 0)",
            RvbWavefunction::ring_with_long_bonds(4, 0.0).expect("state"),
        ),
        (
            "weighted(4, -1.5)",
            RvbWavefunction::ring_with_long_bonds(4, -1.5).expect("state"),
        ),
        (
            "weighted(4, +1.5)",
            RvbWavefunction::ring_with_long_bonds(4, 1.5).expect("state"),
        ),
        (
            "weighted(6, 0.7)",
            RvbWavefunction::ring_with_long_bonds(6, 0.7).expect("state"),
        ),
    ];
    for (label, rvb) in states {
        let exact = rvb.exact_norm_squared();
        let overlap = covering_overlap_norm(&rvb);
        let relative = (exact - overlap).abs() / overlap.abs().max(TOL);
        println!("{label}: Z(exhaustive) = {exact:.15}, Z(coverings) = {overlap:.15}, rel = {relative:.3e}");
        assert!(relative < 1e-10, "{label}: relative deviation {relative}");

        // Third route: rebuild every amplitude from the covering vectors.
        for bits in balanced_bits(rvb.n_sites()) {
            let config = config_from_bits(bits, rvb.n_sites());
            let amplitude = rvb.amplitude(&config).expect("amplitude");
            let mut rebuilt = 0.0;
            for index in 0..rvb.n_coverings() {
                let vector = covering_vector(&rvb, index);
                let slot = balanced_bits(rvb.n_sites())
                    .iter()
                    .position(|&mask| mask == bits)
                    .expect("balanced mask");
                rebuilt += rvb.covering_weight(index).expect("weight") * vector[slot];
            }
            assert!(
                (amplitude - rebuilt).abs() < 1e-12,
                "{label}: ψ({bits:0width$b}) = {amplitude}, rebuilt {rebuilt}",
                width = rvb.n_sites()
            );
        }
    }

    // A normalised state has ⟨ψ|ψ⟩ > 0 and a finite exact energy.
    let rvb = rvb_ring(6);
    assert!(rvb.exact_norm_squared() > 0.0);
    let energy = rvb.exact_energy(&graph_ring(6)).expect("energy");
    assert!(energy.is_finite());
}

// ── Variational bound across the long-bond family ────────────────────────

#[test]
fn variational_bound_holds_across_the_theta_family() {
    for n_sites in [4usize, 6] {
        let graph = graph_ring(n_sites);
        let exact = Exact::new(&graph).ground_energy();
        for theta in [-6.0, -2.0, 0.0, 2.0, 6.0] {
            let rvb = RvbWavefunction::ring_with_long_bonds(n_sites, theta).expect("state");
            let energy = rvb.exact_energy(&graph).expect("energy");
            println!("N = {n_sites}, θ = {theta:+.1}: E = {energy:+.12}, E0 = {exact:+.12}, gap = {:.3e}", energy - exact);
            assert!(
                energy >= exact - 3.0 * TOL,
                "N = {n_sites}, θ = {theta}: E = {energy} below E0 = {exact}"
            );
            assert!(energy < 0.0);
        }

        // The two analytic limits of the 4-ring family: suppressing the long
        // dimer leaves the exact nearest-neighbour RVB state, while
        // enhancing it selects the purely long covering (02)(13), whose
        // energy is 0 because none of the four ring bonds lies inside a
        // dimer.
        let short = RvbWavefunction::ring_with_long_bonds(n_sites, -20.0).expect("state");
        let short_energy = short.exact_energy(&graph).expect("energy");
        let nearest = rvb_ring(n_sites).exact_energy(&graph).expect("energy");
        println!("N = {n_sites}: θ = −20 ⇒ E = {short_energy:+.12}, NN RVB = {nearest:+.12}");
        // θ = −20 suppresses the long dimers by exp(−40) ≈ 4e-18, so the
        // state is the nearest-neighbour one up to that residual weight.
        let tolerance = if n_sites == 4 { 1e-12 } else { 1e-8 };
        assert!((short_energy - nearest).abs() < tolerance);
        if n_sites == 4 {
            let long = RvbWavefunction::ring_with_long_bonds(n_sites, 20.0).expect("state");
            let long_energy = long.exact_energy(&graph).expect("energy");
            println!("4-ring: θ = +20 ⇒ E = {long_energy:+.12}");
            assert!(
                long_energy.abs() < 1e-12,
                "long-covering energy = {long_energy}"
            );
            assert!(long_energy > nearest);
        }
    }
}

// ── Monte Carlo: weights, reproducibility, contract ───────────────────────

/// Grand mean and batch-means standard error of a correlated series.
///
/// The series is split into `binsize`-sized bins; the error is the scatter of
/// the bin means, `sd / √n_bins`. Needs at least four bins.
fn batch_means(samples: &[f64], binsize: usize) -> (f64, f64) {
    assert!(binsize > 0);
    let n_bins = samples.len() / binsize;
    assert!(n_bins >= 4, "need at least 4 bins, got {n_bins}");
    let means: Vec<f64> = samples
        .chunks_exact(binsize)
        .map(|bin| bin.iter().sum::<f64>() / binsize as f64)
        .collect();
    let grand = means.iter().sum::<f64>() / means.len() as f64;
    let variance = means
        .iter()
        .map(|mean| (mean - grand) * (mean - grand))
        .sum::<f64>()
        / (means.len() - 1) as f64;
    (grand, (variance / means.len() as f64).sqrt())
}

fn config_bits(config: &SpinConfig) -> u64 {
    let mut bits = 0u64;
    for (site, &spin) in config.spins().iter().enumerate() {
        if spin > 0.0 {
            bits |= 1 << site;
        }
    }
    bits
}

#[test]
fn monte_carlo_reproduces_exact_weights() {
    let n_sites = 6usize;
    let rvb = rvb_ring(n_sites);
    let graph = graph_ring(n_sites);
    let norm = rvb.exact_norm_squared();
    let exact_energy = rvb.exact_energy(&graph).expect("energy");

    // The two configurations with the largest and the smallest non-zero
    // probability, computed exactly, become the z-score targets.
    let mut ranked: Vec<(u64, f64)> = balanced_bits(n_sites)
        .into_iter()
        .map(|bits| {
            let amplitude = rvb
                .amplitude(&config_from_bits(bits, n_sites))
                .expect("amplitude");
            (bits, amplitude * amplitude / norm)
        })
        .collect();
    ranked.sort_by(|left, right| right.1.partial_cmp(&left.1).expect("ordered"));
    let favourite = ranked[0];
    let rarest = *ranked
        .iter()
        .rev()
        .find(|(_, probability)| *probability > 1e-6)
        .expect("a non-zero probability");

    let n_walkers = 16usize;
    let sweeps = 800usize;
    let mut sampler = RvbSampler::new(rvb, n_walkers, 0x5eed).expect("sampler");
    sampler.thermalize(400);

    let mut counts = vec![0u64; 1usize << n_sites];
    let mut energy_series = Vec::with_capacity(sweeps);
    let mut favourite_series = Vec::with_capacity(sweeps);
    let mut rarest_series = Vec::with_capacity(sweeps);
    for _ in 0..sweeps {
        sampler.measurement_sweep();
        let energies = sampler.local_energies(&graph).expect("local energies");
        energy_series.push(energies.iter().sum::<f64>() / n_walkers as f64);
        let mut favourite_hits = 0.0;
        let mut rarest_hits = 0.0;
        for walker in sampler.walkers() {
            counts[config_bits(walker.config()) as usize] += 1;
            let bits = config_bits(walker.config());
            if bits == favourite.0 {
                favourite_hits += 1.0;
            }
            if bits == rarest.0 {
                rarest_hits += 1.0;
            }
        }
        favourite_series.push(favourite_hits / n_walkers as f64);
        rarest_series.push(rarest_hits / n_walkers as f64);
    }

    let bin = sweeps / 20;
    let (energy_mean, energy_stderr) = batch_means(&energy_series, bin);
    let (favourite_mean, favourite_stderr) = batch_means(&favourite_series, bin);
    let (rarest_mean, rarest_stderr) = batch_means(&rarest_series, bin);
    let energy_z = (energy_mean - exact_energy) / energy_stderr;
    let favourite_z = (favourite_mean - favourite.1) / favourite_stderr;
    let rarest_z = (rarest_mean - rarest.1) / rarest_stderr;
    println!(
        "MC ring(6): E = {energy_mean:.6} ± {energy_stderr:.6} (exact {exact_energy:.6}, z = {energy_z:+.2})"
    );
    println!(
        "MC ring(6): p(favourite) = {favourite_mean:.5} ± {favourite_stderr:.5} (exact {:.5}, z = {favourite_z:+.2})",
        favourite.1
    );
    println!(
        "MC ring(6): p(rarest) = {rarest_mean:.5} ± {rarest_stderr:.5} (exact {:.5}, z = {rarest_z:+.2})",
        rarest.1
    );
    println!("MC ring(6): acceptance = {:.4}", sampler.acceptance_ratio());
    for &(bits, probability) in &[favourite, rarest] {
        let observed = counts[bits as usize] as f64 / (sweeps * n_walkers) as f64;
        println!("  config {bits:06b}: observed {observed:.5}, exact {probability:.5}");
    }

    assert!(energy_z.abs() < 5.0, "energy z-score {energy_z}");
    assert!(favourite_z.abs() < 5.0, "favourite z-score {favourite_z}");
    assert!(rarest_z.abs() < 5.0, "rarest z-score {rarest_z}");
    let acceptance = sampler.acceptance_ratio();
    assert!(
        acceptance > 0.2 && acceptance < 0.95,
        "acceptance {acceptance}"
    );

    // Sanity: every configuration in the observed support has non-zero exact
    // weight, and the sampled mass sums to one.
    let total: u64 = counts.iter().sum();
    assert_eq!(total, (sweeps * n_walkers) as u64);
    for (bits, &count) in counts.iter().enumerate() {
        if count > 0 {
            let amplitude = rvb_ring(n_sites)
                .amplitude(&config_from_bits(bits as u64, n_sites))
                .expect("amplitude");
            assert!(
                amplitude != 0.0,
                "sampled a zero-amplitude config {bits:06b}"
            );
        }
    }
}

#[test]
fn sampling_is_bit_reproducible() {
    let n_walkers = 4usize;
    let n_sites = 6usize;
    let mut first = RvbSampler::new(rvb_ring(n_sites), n_walkers, 12345).expect("sampler");
    let mut second = RvbSampler::new(rvb_ring(n_sites), n_walkers, 12345).expect("sampler");
    first.thermalize(10);
    second.thermalize(10);
    first.measurement_sweep();
    second.measurement_sweep();

    assert_eq!(first.sweeps(), 11);
    assert_eq!(first.sweeps(), second.sweeps());
    assert_eq!(first.attempted(), second.attempted());
    assert_eq!(first.accepted(), second.accepted());
    assert_eq!(first.attempted(), (n_walkers * n_sites * 11) as u64);
    assert!(first.accepted() <= first.attempted());
    for (left, right) in first.walkers().iter().zip(second.walkers()) {
        assert_eq!(left.config(), right.config());
        assert_eq!(left.log_psi().to_bits(), right.log_psi().to_bits());
    }

    // The cached log-amplitude is the ansatz's own value.
    for walker in first.walkers() {
        let fresh = first.state().log_psi(walker.config()).to_bits();
        assert_eq!(walker.log_psi().to_bits(), fresh);
    }

    // A different seed traces a different path (not a hardness guarantee, but
    // with 4 walkers over 11 sweeps the probability of an identical trace is
    // negligible).
    let mut other = RvbSampler::new(rvb_ring(n_sites), n_walkers, 999).expect("sampler");
    other.thermalize(10);
    other.measurement_sweep();
    let identical = other
        .walkers()
        .iter()
        .zip(first.walkers())
        .all(|(left, right)| left.config() == right.config());
    assert!(!identical, "different seeds must not give identical traces");
}

#[test]
fn delta_log_matches_full_recompute() {
    for theta in [0.0, -0.7, 0.7] {
        let rvb = RvbWavefunction::ring_with_long_bonds(6, theta).expect("state");
        for bits in balanced_bits(6) {
            let config = config_from_bits(bits, 6);
            let before = rvb.amplitude(&config).expect("amplitude");
            for particle in 0..6usize {
                for proposed in [-1.0, 1.0] {
                    let mut spins = config.spins().to_vec();
                    spins[particle] = proposed;
                    let moved = SpinConfig::new(spins).expect("configuration");
                    let after = rvb.amplitude(&moved).expect("amplitude");
                    let delta = rvb
                        .delta_log(&config, particle, &[proposed, 0.0, 0.0])
                        .log_ratio;
                    match (before == 0.0, after == 0.0) {
                        (false, false) => {
                            let expected = (after.abs() / before.abs()).ln();
                            assert!(
                                (delta - expected).abs() < 1e-12,
                                "θ = {theta}, s = {bits:06b}, site {particle} → {proposed}: {delta} vs {expected}"
                            );
                        }
                        (true, false) => assert_eq!(delta, f64::INFINITY),
                        (false, true) => assert_eq!(delta, f64::NEG_INFINITY),
                        (true, true) => assert!(delta.is_infinite() && delta < 0.0),
                    }
                }
            }
        }
    }

    // A no-op proposal has ratio exactly zero; an invalid spin is rejected by
    // returning −∞ (the move can never be accepted).
    let rvb = rvb_ring(4);
    let config = config_from_bits(0b0011, 4);
    let current = config.spins()[2];
    assert_eq!(
        rvb.delta_log(&config, 2, &[current, 0.0, 0.0]).log_ratio,
        0.0
    );
    assert_eq!(
        rvb.delta_log(&config, 2, &[0.5, 0.0, 0.0]).log_ratio,
        f64::NEG_INFINITY
    );
}

#[test]
fn log_grad_params_matches_finite_differences() {
    let mut rvb = RvbWavefunction::ring_with_long_bonds(6, 0.3).expect("state");
    assert_eq!(rvb.n_params(), 1);
    assert_eq!(rvb.param_values(), vec![0.3]);

    for bits in balanced_bits(6) {
        let config = config_from_bits(bits, 6);
        if rvb.amplitude(&config).expect("amplitude") == 0.0 {
            continue;
        }
        let mut buffer = ParamGradBuffer::new(1);
        rvb.log_grad_params(&config, &mut buffer);
        let single = buffer.as_slice()[0];
        assert!((single - rvb.dlog_dtheta(&config).expect("derivative")).abs() < 1e-12);

        // The trait contract: implementations accumulate, so a second call
        // doubles the entry without clearing it.
        rvb.log_grad_params(&config, &mut buffer);
        assert!((buffer.as_slice()[0] - 2.0 * single).abs() < 1e-12);

        // Central finite difference of ln|ψ| in θ.
        let h = 1e-5;
        let theta = rvb.theta();
        rvb.try_set_params(&[theta + h]).expect("θ + h");
        let plus = rvb.log_psi(&config);
        rvb.try_set_params(&[theta - h]).expect("θ − h");
        let minus = rvb.log_psi(&config);
        rvb.try_set_params(&[theta]).expect("restore");
        let finite_difference = (plus - minus) / (2.0 * h);
        assert!(
            (single - finite_difference).abs() < 1e-6,
            "s = {bits:06b}: analytic {single}, finite difference {finite_difference}"
        );
    }

    // Parameter validation.
    assert!(rvb.try_set_params(&[]).is_err());
    assert!(rvb.try_set_params(&[0.0, 1.0]).is_err());
    assert!(rvb.try_set_params(&[25.0]).is_err());
    assert!(rvb.try_set_params(&[f64::NAN]).is_err());
    assert!((rvb.param_values()[0] - 0.3).abs() < 1e-12);
    // `update_params` clamps at the θ limit instead of overflowing.
    rvb.update_params(&[1e6]);
    assert!((rvb.theta() - 20.0).abs() < 1e-12);
    rvb.update_params(&[-1e6]);
    assert!((rvb.theta() + 20.0).abs() < 1e-12);
}

#[test]
fn sr_pipeline_lowers_the_weighted_energy() {
    let n_sites = 4usize;
    let graph = graph_ring(n_sites);
    let exact = Exact::new(&graph).ground_energy();
    let mut rvb = RvbWavefunction::ring_with_long_bonds(n_sites, 0.5).expect("state");
    let mut optimizer = StochasticReconfiguration::new(0.5, 1e-3, 1e-8, 4).expect("optimizer");
    let initial = rvb.exact_energy(&graph).expect("energy");
    let initial_theta = rvb.theta();

    for _ in 0..60 {
        let mut stats = BlockStats::new(rvb.n_params());
        // Deterministic quadrature over the S^z = 0 sector: the exact
        // statistics the SR solver consumes, so no sampling noise masks a
        // gradient bug.
        for bits in balanced_bits(n_sites) {
            let config = config_from_bits(bits, n_sites);
            let amplitude = rvb.amplitude(&config).expect("amplitude");
            if amplitude == 0.0 {
                continue;
            }
            let energy = rvb.local_energy(&config, &graph).expect("local energy");
            let operator = [rvb.dlog_dtheta(&config).expect("derivative")];
            stats.push_weighted(energy, &operator, amplitude * amplitude);
        }
        assert!(stats.n_samples() > 0);
        let update = optimizer.propose(&stats).expect("SR proposal");
        rvb.update_params(&update);
    }

    let final_energy = rvb.exact_energy(&graph).expect("energy");
    println!(
        "SR: E(θ = {initial_theta:+.4}) = {initial:+.12} → E(θ = {:+.6}) = {final_energy:+.12}, exact {exact:+.12}",
        rvb.theta()
    );
    assert!(final_energy < initial - 0.1, "SR must lower the energy");
    assert!(final_energy >= exact - TOL);
    assert!(
        (final_energy - exact).abs() < 1e-3,
        "SR converged to {final_energy}, exact {exact}"
    );
    assert!(
        rvb.theta() < initial_theta,
        "θ must move towards the short-bond limit"
    );
}

#[test]
fn sampler_measure_block_feeds_block_stats() {
    let graph = graph_ring(6);
    let rvb = rvb_ring(6);
    let n_walkers = 8usize;
    let mut sampler = RvbSampler::new(rvb, n_walkers, 99).expect("sampler");
    sampler.thermalize(50);

    let mut stats = BlockStats::new(0);
    sampler.measure_block(&graph, &mut stats).expect("block");
    assert_eq!(stats.n_samples(), n_walkers);
    assert!(stats.energy().is_finite());
    assert!(stats.energy() < 0.0);

    let (mean, stderr) = sampler.energy_and_stderr(&graph).expect("estimate");
    assert!((mean + 2.7).abs() < 0.5, "MC energy {mean}");
    assert!(stderr > 0.0 && stderr.is_finite());

    // The parameter-free family has no operator entries, so a mismatched
    // statistics buffer is rejected rather than silently ignored.
    let mut mismatched = BlockStats::new(2);
    assert!(sampler.measure_block(&graph, &mut mismatched).is_err());
}

#[test]
fn invalid_inputs_are_rejected() {
    let rvb = rvb_ring(4);
    let graph = graph_ring(4);

    // Wrong configuration size, wrong graph size, and degenerate site pairs.
    let wrong = SpinConfig::new(vec![1.0; 6]).expect("configuration");
    assert!(rvb.amplitude(&wrong).is_err());
    assert!(rvb.local_energy(&wrong, &graph).is_err());
    assert!(rvb.bond_correlation(&wrong, 0, 1).is_err());
    assert!(rvb
        .bond_correlation(&config_from_bits(0b0011, 4), 1, 1)
        .is_err());
    assert!(rvb
        .bond_correlation(&config_from_bits(0b0011, 4), 0, 9)
        .is_err());
    assert!(rvb.exact_energy(&graph_ring(6)).is_err());

    // Configurations outside the S^z = 0 sector have zero amplitude, so local
    // quantities are undefined (not silently zero).
    let all_up = SpinConfig::new(vec![1.0; 4]).expect("configuration");
    assert_eq!(rvb.amplitude(&all_up).expect("amplitude"), 0.0);
    assert!(rvb.local_energy(&all_up, &graph).is_err());

    // A genuine amplitude node on the hexagon: it is sampled with probability
    // zero but still has to be rejected as an evaluation point.
    let hexagon = rvb_ring(6);
    let hexagon_graph = graph_ring(6);
    let node = balanced_bits(6)
        .into_iter()
        .map(|bits| config_from_bits(bits, 6))
        .find(|config| hexagon.amplitude(config).expect("amplitude") == 0.0)
        .expect("a node exists on the hexagon");
    assert!(hexagon.local_energy(&node, &hexagon_graph).is_err());

    // `SpinConfig` validation.
    assert!(SpinConfig::new(Vec::new()).is_err());
    assert!(SpinConfig::new(vec![0.0, 1.0]).is_err());
    assert!(SpinConfig::new(vec![1.0, 1.0]).is_ok());
    let mut config = config_from_bits(0b0011, 4);
    assert_eq!(config.up_count(), 2);
    config.flip_pair(0, 2);
    assert!(!config.is_up(0) && config.is_up(1) && config.is_up(2) && !config.is_up(3));
    assert_eq!(config.up_count(), 2);
    assert_eq!(config.to_up_downs(), vec![false, true, true, false]);

    // The sampler needs at least two walkers for an error bar.
    assert!(RvbSampler::new(rvb_ring(4), 0, 1).is_err());
    assert!(RvbSampler::new(rvb_ring(4), 1, 1).is_err());
    assert!(RvbSampler::new(rvb_ring(4), 2, 1).is_ok());
}

// ── `WaveFunction` contract: the interface the VMC pipeline relies on ─────

#[test]
fn wavefunction_trait_contract_surface() {
    let mut rvb = rvb_ring(4);
    let config = config_from_bits(0b0011, 4);
    let amplitude = rvb.amplitude(&config).expect("amplitude");

    // A discrete spin ansatz has no continuous gradient: `log_grad` must add
    // nothing (it accumulates, so pre-filled buffers stay untouched).
    let mut gradient = GradBuffer::new(4);
    gradient.as_mut_slice().fill(7.0);
    rvb.log_grad(&config, &mut gradient);
    assert!(gradient.as_slice().iter().all(|&value| value == 7.0));
    assert_eq!(rvb.log_laplacian(&config), 0.0);

    // `log_psi` is ln|ψ| and `sign` is the amplitude's sign (0 at a node).
    assert!((rvb.log_psi(&config) - amplitude.abs().ln()).abs() < 1e-12);
    assert_eq!(rvb.sign(&config), amplitude.signum());

    // Single-site moves are committed through the trait interface.
    let mut moved = config.clone();
    rvb.commit_move(&mut moved, 1, &[-1.0, 0.0, 0.0]);
    assert!(!moved.is_up(1));
    assert_eq!(moved.up_count(), 1);
    rvb.rebuild(&moved);
    rvb.update_params(&[]);
    assert_eq!(rvb.theta(), 0.0);

    // At an amplitude node the sign vanishes and the log-amplitude is −∞.
    let hexagon = rvb_ring(6);
    let node = balanced_bits(6)
        .into_iter()
        .map(|bits| config_from_bits(bits, 6))
        .find(|candidate| hexagon.amplitude(candidate).expect("amplitude") == 0.0)
        .expect("a node exists on the hexagon");
    assert_eq!(hexagon.sign(&node), 0.0);
    assert_eq!(hexagon.log_psi(&node), f64::NEG_INFINITY);

    // The parameter-free family exposes no parameters, and the weighted one
    // exposes exactly θ.
    assert_eq!(rvb.n_params(), 0);
    assert!(rvb.param_values().is_empty());
    assert!(rvb.try_set_params(&[1.0]).is_err());
    let weighted = RvbWavefunction::ring_with_long_bonds(6, 0.25).expect("state");
    assert_eq!(weighted.n_params(), 1);
    assert_eq!(weighted.param_values(), vec![0.25]);
}
