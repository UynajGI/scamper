//! Worm validation against exact enumeration of the space-time Ising model.
//!
//! Three independent references are used:
//!
//! 1. brute-force enumeration of the `slices x sites` Ising model built from
//!    [`PimcTfimModel::space_coupling`] / [`PimcTfimModel::time_coupling`]
//!    (small `4^slices`);
//! 2. the row transfer matrix `T = W B` of that same model, which evaluates the
//!    same correlations exactly for any slice count;
//! 3. dense diagonalisation of the quantum Hamiltonian
//!    `H = -J sum_<ij> sz_i sz_j - h sum_i sx_i` at inverse temperature `beta`.
//!
//! Reference 1 pins the sampler to the classical model, reference 2 pins the
//! classical model to the quantum one in the Trotter limit, and reference 3
//! provides the literature anchor: the mapping `K_s = Delta_tau J`,
//! `exp(-2 K_t) = tanh(Delta_tau h)` is Blote-Deng Eq. (3) with Eq. (6), and at
//! `h = J` it lands exactly on their self-dual line `sinh 2K_s sinh 2K_t = 1`
//! (Blote-Deng Eq. (2)).

use carlo_rs::{Params, RayonBackend, RunConfig, Scheduler};
use nalgebra::DMatrix;
use qmc_rs::graph::{CsrGraph, EdgeSpec};
use qmc_rs::lattice::{PimcTfimModel, WormTfim, WormTfimSampler};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Exact `<sigma_tail sigma_v>` of the classical space-time Ising model.
fn exact_classical_correlation(
    model: &PimcTfimModel,
    tail_slice: usize,
    tail_site: usize,
) -> Vec<f64> {
    let slices = model.slices();
    let sites = model.site_count();
    let vertices = slices * sites;
    assert!(
        vertices <= 20,
        "exhaustive enumeration needs a small lattice"
    );
    let tail = tail_slice * sites + tail_site;
    let space = model.space_coupling();
    let time = model.time_coupling();
    let mut partition = 0.0;
    let mut correlations = vec![0.0; vertices];
    for bits in 0..(1u32 << vertices) {
        let spin = |vertex: usize| -> f64 {
            if (bits >> vertex) & 1 == 1 {
                1.0
            } else {
                -1.0
            }
        };
        let mut spatial = 0.0;
        for slice in 0..slices {
            for edge in model.graph().edges() {
                spatial += spin(slice * sites + edge.source) * spin(slice * sites + edge.target);
            }
        }
        let mut temporal = 0.0;
        for slice in 0..slices {
            for site in 0..sites {
                temporal +=
                    spin(slice * sites + site) * spin(((slice + 1) % slices) * sites + site);
            }
        }
        let weight = (space * spatial + time * temporal).exp();
        partition += weight;
        let tail_spin = spin(tail);
        for (vertex, correlation) in correlations.iter_mut().enumerate() {
            *correlation += weight * tail_spin * spin(vertex);
        }
    }
    for correlation in &mut correlations {
        *correlation /= partition;
    }
    correlations
}

/// Row transfer matrix `T = W B` of the space-time Ising model.
///
/// `W[s] = exp(K_s sum_<ij> s_i s_j)` is the intra-slice Boltzmann factor and
/// `B[s, s'] = exp(K_t sum_i s_i s'_i)` couples consecutive slices, so the
/// partition function is `Tr T^M` and an equal-slice correlator is
/// `Tr(T^M sigma_i sigma_j) / Tr(T^M)`.
///
/// `T` is similar to the symmetric `S = W^(1/2) B W^(1/2)`, and a diagonal
/// operator `A` commutes with `W`, hence
/// `Tr(T^M A) = sum_k lambda_k^M <k|A|k>` with `(lambda_k, |k>)` the spectrum of
/// `S`. That form is numerically stable and needs one diagonalisation.
struct TransferMatrix {
    eigenvalues: Vec<f64>,
    /// `probability[s][k] = <s|k>^2`, the overlap of basis state `s` with
    /// eigenvector `k`.
    probability: Vec<Vec<f64>>,
}

impl TransferMatrix {
    fn new(model: &PimcTfimModel) -> Self {
        let sites = model.site_count();
        let dim = 1usize << sites;
        assert!(dim <= 256, "transfer matrix keeps 2^N <= 256");
        let space = model.space_coupling();
        let time = model.time_coupling();
        assert!(time.is_finite(), "h = 0 has no finite transfer matrix");
        let diagonal: Vec<f64> = (0..dim)
            .map(|state| {
                let spin = |site: usize| if (state >> site) & 1 == 1 { 1.0 } else { -1.0 };
                let mut energy = 0.0;
                for edge in model.graph().edges() {
                    energy += spin(edge.source) * spin(edge.target);
                }
                (space * energy).exp()
            })
            .collect();
        let root: Vec<f64> = diagonal.iter().map(|value| value.sqrt()).collect();
        let mut symmetric = DMatrix::<f64>::zeros(dim, dim);
        for left in 0..dim {
            for right in 0..dim {
                let mut overlap = 0.0;
                for site in 0..sites {
                    let left_spin = if (left >> site) & 1 == 1 { 1.0 } else { -1.0 };
                    let right_spin = if (right >> site) & 1 == 1 { 1.0 } else { -1.0 };
                    overlap += left_spin * right_spin;
                }
                symmetric[(left, right)] = root[left] * root[right] * (time * overlap).exp();
            }
        }
        let eigen = nalgebra::linalg::SymmetricEigen::new(symmetric);
        let eigenvalues: Vec<f64> = eigen.eigenvalues.iter().copied().collect();
        let probability: Vec<Vec<f64>> = (0..dim)
            .map(|state| {
                (0..dim)
                    .map(|mode| eigen.eigenvectors[(state, mode)].powi(2))
                    .collect()
            })
            .collect();
        Self {
            eigenvalues,
            probability,
        }
    }

    /// `<sigma_0 sigma_j>` at a single slice, for `slices` rows.
    fn row_correlation(&self, model: &PimcTfimModel) -> Vec<f64> {
        let slices = model.slices();
        let sites = model.site_count();
        let dim = self.eigenvalues.len();
        let mut partition = 0.0;
        let mut numerator = vec![0.0; sites];
        let mut largest = f64::NEG_INFINITY;
        for value in &self.eigenvalues {
            largest = largest.max(*value);
        }
        for mode in 0..dim {
            let weight = (self.eigenvalues[mode] / largest).powi(slices as i32);
            if weight == 0.0 {
                continue;
            }
            partition += weight;
            for (target, value) in numerator.iter_mut().enumerate() {
                let mut average = 0.0;
                for (state, row) in self.probability.iter().enumerate() {
                    let spin = |index: usize| if (state >> index) & 1 == 1 { 1.0 } else { -1.0 };
                    average += row[mode] * spin(0) * spin(target);
                }
                *value += weight * average;
            }
        }
        numerator.iter().map(|value| value / partition).collect()
    }
}

/// Spectrum of `H = -J sum_<ij> sz_i sz_j - h sum_i sx_i` at inverse
/// temperature `beta`.
struct QuantumEd {
    /// `<sz_0 sz_j>_beta`, one entry per site.
    sz0_sz: Vec<f64>,
    /// `<sx_i>_beta`, averaged over sites.
    sx: f64,
    /// Ground-state energy `E_0`.
    ground_energy: f64,
    /// `<sx_i>` in the ground state.
    ground_sx: f64,
}

impl QuantumEd {
    fn new(graph: &CsrGraph, coupling: f64, field: f64, beta: f64) -> Self {
        let sites = graph.site_count();
        let dim = 1usize << sites;
        assert!(dim <= 256, "dense diagonalisation keeps 2^N <= 256");
        let mut hamiltonian = DMatrix::<f64>::zeros(dim, dim);
        for state in 0..dim {
            let spin = |site: usize| if (state >> site) & 1 == 1 { 1.0 } else { -1.0 };
            let mut diagonal = 0.0;
            for edge in graph.edges() {
                diagonal -= coupling * spin(edge.source) * spin(edge.target);
            }
            hamiltonian[(state, state)] = diagonal;
            for site in 0..sites {
                hamiltonian[(state, state ^ (1 << site))] = -field;
            }
        }
        Self::from_hamiltonian(hamiltonian, beta)
    }

    /// Dense diagonalisation with per-edge couplings `J_ij`, i.e.
    /// `H = -sum_<ij> J_ij sz_i sz_j - h sum_i sx_i`. Used to check whether
    /// `CsrGraph` edge weights reach the sampler (Koziol et al. Eq. (1)).
    fn with_couplings(graph: &CsrGraph, couplings: &[f64], field: f64, beta: f64) -> Self {
        let sites = graph.site_count();
        let dim = 1usize << sites;
        assert!(dim <= 256, "dense diagonalisation keeps 2^N <= 256");
        assert_eq!(
            couplings.len(),
            graph.edges().len(),
            "one coupling per graph edge"
        );
        let mut hamiltonian = DMatrix::<f64>::zeros(dim, dim);
        for state in 0..dim {
            let spin = |site: usize| if (state >> site) & 1 == 1 { 1.0 } else { -1.0 };
            let mut diagonal = 0.0;
            for (edge, coupling) in graph.edges().iter().zip(couplings) {
                diagonal -= coupling * spin(edge.source) * spin(edge.target);
            }
            hamiltonian[(state, state)] = diagonal;
            for site in 0..sites {
                hamiltonian[(state, state ^ (1 << site))] = -field;
            }
        }
        Self::from_hamiltonian(hamiltonian, beta)
    }

    /// Observables of `hamiltonian` at inverse temperature `beta`.
    fn from_hamiltonian(hamiltonian: DMatrix<f64>, beta: f64) -> Self {
        let dim = hamiltonian.nrows();
        let sites = dim.trailing_zeros() as usize;
        let eigen = nalgebra::linalg::SymmetricEigen::new(hamiltonian);
        let ground = eigen
            .eigenvalues
            .iter()
            .enumerate()
            .min_by(|left, right| left.1.total_cmp(right.1))
            .map(|(index, _)| index)
            .expect("at least one eigenvalue");
        let ground_energy = eigen.eigenvalues[ground];
        let mut weights: Vec<f64> = eigen
            .eigenvalues
            .iter()
            .map(|value| (-beta * (value - eigen.eigenvalues[ground])).exp())
            .collect();
        let partition: f64 = weights.iter().sum();
        for weight in &mut weights {
            *weight /= partition;
        }
        let mut sz0_sz = vec![0.0; sites];
        let mut sx = 0.0;
        for state in 0..dim {
            let spin = |site: usize| if (state >> site) & 1 == 1 { 1.0 } else { -1.0 };
            let density: f64 = (0..dim)
                .map(|mode| weights[mode] * eigen.eigenvectors[(state, mode)].powi(2))
                .sum();
            for (site, value) in sz0_sz.iter_mut().enumerate() {
                *value += density * spin(0) * spin(site);
            }
            for site in 0..sites {
                let flipped = state ^ (1 << site);
                let coherence: f64 = (0..dim)
                    .map(|mode| {
                        weights[mode]
                            * eigen.eigenvectors[(state, mode)]
                            * eigen.eigenvectors[(flipped, mode)]
                    })
                    .sum();
                sx += coherence;
            }
        }
        let mut ground_sx = 0.0;
        for state in 0..dim {
            for site in 0..sites {
                ground_sx += eigen.eigenvectors[(state, ground)]
                    * eigen.eigenvectors[(state ^ (1 << site), ground)];
            }
        }
        Self {
            sz0_sz,
            sx: sx / sites as f64,
            ground_energy,
            ground_sx: ground_sx / sites as f64,
        }
    }
}

/// Block average of the worm's equal-slice row `G(0, j)` over seeds.
fn worm_row(
    model: &PimcTfimModel,
    thermalization: usize,
    sweeps: usize,
    seeds: &[u64],
) -> Vec<f64> {
    let sites = model.site_count();
    let mut total = vec![0.0; sites];
    for seed in seeds {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(*seed);
        let mut sampler = WormTfimSampler::new(model.clone(), 0, 0).expect("sampler");
        for _ in 0..thermalization {
            sampler.sweep(&mut rng);
        }
        sampler.reset_measurements();
        for _ in 0..sweeps {
            sampler.sweep(&mut rng);
        }
        for (site, value) in total.iter_mut().enumerate() {
            *value += sampler.green(0, site);
        }
    }
    total
        .iter()
        .map(|value| value / seeds.len() as f64)
        .collect()
}

fn assert_worm_matches_exact(graph: CsrGraph, slices: usize, seed: u64) {
    let model = PimcTfimModel::new(graph, 1.0, 1.0, 2.0, slices).expect("model");
    let exact = exact_classical_correlation(&model, 0, 0);
    let (slices, sites) = (model.slices(), model.site_count());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = WormTfimSampler::new(model, 0, 0).expect("sampler");
    for _ in 0..200 {
        sampler.sweep(&mut rng);
    }
    sampler.reset_measurements();
    for _ in 0..5_000 {
        sampler.sweep(&mut rng);
    }
    for slice in 0..slices {
        for site in 0..sites {
            let measured = sampler.green(slice, site);
            let expected = exact[slice * sites + site];
            assert!(
                (measured - expected).abs() < 0.06,
                "G({slice}, {site}) {measured} vs exact {expected}"
            );
        }
    }
    assert!(
        sampler.closed_fraction() > 0.0,
        "the closed reference sector must be visited"
    );
    assert!(sampler.acceptance() > 0.0);
}

#[test]
fn worm_green_matches_exact_space_time_ising() {
    // Uniform-degree lattice and an open chain with lower-degree endpoints
    // (exercises the degree-ratio acceptance).
    assert_worm_matches_exact(CsrGraph::chain(2, false).expect("graph"), 8, 19);
    assert_worm_matches_exact(CsrGraph::chain(4, false).expect("graph"), 4, 23);
}

#[test]
fn adapter_average_green_matches_exact() {
    let model = PimcTfimModel::new(CsrGraph::chain(2, false).expect("graph"), 1.0, 1.0, 2.0, 4)
        .expect("model");
    let exact = exact_classical_correlation(&model, 0, 0);
    let exact_average = exact.iter().sum::<f64>() / exact.len() as f64;
    let mut params = Params::new();
    params.set("beta", 2.0);
    params.set("J", 1.0);
    params.set("h", 1.0);
    params.set("slices", 4);
    params.set("topology", "chain");
    params.set("L", 2);
    params.set("pbc", false);
    let config = RunConfig {
        thermalization_sweeps: 100,
        measurement_sweeps: 400,
        binsize: 20,
        base_seed: 7,
        ..Default::default()
    };
    let results = Scheduler::new(RayonBackend::new(1), config).run_one::<WormTfim>(&params);
    let average = results
        .get("WormTfimAverageGreen")
        .expect("average green")
        .mean;
    let closed = results
        .get("WormTfimClosedFraction")
        .expect("closed fraction")
        .mean;
    assert!(
        (average - exact_average).abs() < 0.06,
        "average G {average} vs exact {exact_average}"
    );
    assert!((0.0..=1.0).contains(&closed), "closed fraction {closed}");
}

#[test]
fn worm_rejects_an_out_of_range_tail() {
    let model = PimcTfimModel::new(CsrGraph::chain(2, false).expect("graph"), 1.0, 1.0, 2.0, 4)
        .expect("model");
    assert!(WormTfimSampler::new(model.clone(), 4, 0).is_err());
    assert!(WormTfimSampler::new(model, 0, 2).is_err());
}

/// Blote-Deng Eq. (2) with Eq. (3): the transfer-matrix mapping
/// `K_s = Delta_tau J`, `exp(-2 K_t) = tanh(Delta_tau h)` puts the
/// space-time model exactly on the self-dual line of the square-lattice Ising
/// model when `h = J`, for *every* Trotter step.
///
/// Proof of the identity: with `x = Delta_tau h = Delta_tau J`,
/// `sinh 2K_s = sinh 2x` and `sinh 2K_t = 1 / sinh 2x` because
/// `exp(2K_t) = coth x`.
#[test]
fn worm_couplings_land_on_the_blote_deng_self_dual_line() {
    for slices in [2usize, 4, 8, 16, 64] {
        let model = PimcTfimModel::new(
            CsrGraph::chain(4, true).expect("graph"),
            1.0,
            1.0,
            2.0,
            slices,
        )
        .expect("model");
        let space = 2.0 * model.space_coupling();
        let time = 2.0 * model.time_coupling();
        let product = space.sinh() * time.sinh();
        assert!(
            (product - 1.0).abs() < 1e-12,
            "sinh 2K_s sinh 2K_t = {product} at Delta_tau = {}",
            model.delta_tau()
        );
        // The same identity written through the transfer-matrix element that
        // Blote-Deng match: exp(-2K_t) = tanh(Delta_tau h).
        assert!(((-time).exp() - (model.delta_tau() * model.field()).tanh()).abs() < 1e-13);
    }
    // Off the self-dual point the product must move away from one, otherwise
    // the previous assertions would be vacuous.
    let off =
        PimcTfimModel::new(CsrGraph::chain(4, true).expect("graph"), 1.0, 0.5, 2.0, 8).expect("m");
    let product = (2.0 * off.space_coupling()).sinh() * (2.0 * off.time_coupling()).sinh();
    assert!(
        (product - 1.0).abs() > 0.1,
        "h = 0.5 should leave the self-dual line, got {product}"
    );
}

/// The transfer-matrix reference must reproduce the brute-force enumeration of
/// the same space-time model before it is used for larger slice counts.
#[test]
fn transfer_matrix_matches_brute_force_enumeration() {
    let model = PimcTfimModel::new(CsrGraph::chain(3, false).expect("graph"), 1.0, 0.7, 2.0, 4)
        .expect("model");
    let enumerated = exact_classical_correlation(&model, 0, 0);
    let transfer = TransferMatrix::new(&model);
    let row = transfer.row_correlation(&model);
    for site in 0..model.site_count() {
        let expected = enumerated[site];
        let measured = row[site];
        assert!(
            (measured - expected).abs() < 1e-9,
            "transfer {measured} vs enumeration {expected} at site {site}"
        );
    }
}

/// Literature anchor: the Trotterized correlation converges to the exact
/// quantum one as `Delta_tau -> 0` at fixed `beta`.
///
/// The reported numbers are the *exact* (no Monte Carlo) deviation
/// `|G_classical(0, j) - <sz_0 sz_j>_beta|` of the transfer matrix from dense
/// diagonalisation, i.e. the bias that the worm inherits from the mapping.
#[test]
fn trotter_bias_vanishes_with_the_step_size() {
    let graph = CsrGraph::chain(4, true).expect("graph");
    let beta = 2.0;
    let exact = QuantumEd::new(&graph, 1.0, 1.0, beta);
    let mut previous = f64::INFINITY;
    for slices in [4usize, 8, 16, 32] {
        let model = PimcTfimModel::new(graph.clone(), 1.0, 1.0, beta, slices).expect("model");
        let transfer = TransferMatrix::new(&model);
        let row = transfer.row_correlation(&model);
        let bias = row
            .iter()
            .zip(&exact.sz0_sz)
            .map(|(measured, expected)| (measured - expected).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "Delta_tau = {:.4}  max |G - <sz0 szj>| = {bias:.5}  (exact <sz0 sz1> = {:.5}, \
             <sx> = {:.5})",
            model.delta_tau(),
            exact.sz0_sz[1],
            exact.sx
        );
        assert!(
            bias < previous,
            "bias {bias} did not improve on {previous} at Delta_tau = {}",
            model.delta_tau()
        );
        if previous.is_finite() {
            assert!(
                previous / bias > 2.5,
                "halving Delta_tau only reduced the bias {previous} -> {bias}"
            );
        }
        previous = bias;
    }
    assert!(
        previous < 0.0025,
        "finest-step Trotter bias {previous} is too large"
    );
}

/// Worm versus exact diagonalisation at the same parameters.
#[test]
fn worm_equal_time_correlation_matches_exact_diagonalisation() {
    let beta = 2.0;
    let graph = CsrGraph::chain(4, true).expect("graph");
    let exact = QuantumEd::new(&graph, 1.0, 1.0, beta);
    let model = PimcTfimModel::new(graph, 1.0, 1.0, beta, 32).expect("model");
    let measured = worm_row(&model, 200, 6_000, &[11, 23, 37]);
    println!("worm  G(0, j) = {measured:?}");
    println!(
        "exact <sz0 szj> = {:?}  (E0 = {:.6}, <sx>_ground = {:.6})",
        exact.sz0_sz, exact.ground_energy, exact.ground_sx
    );
    for (site, value) in measured.iter().enumerate() {
        assert!(
            (value - exact.sz0_sz[site]).abs() < 0.015,
            "G(0, {site}) {value} vs exact {}",
            exact.sz0_sz[site]
        );
    }
    // Ferromagnetic order at h = J on a 4-site chain: the correlations at
    // h = J = 1 must be sizeable and positive.
    assert!(
        measured[1] > 0.2,
        "G(0, 1) = {} is not ferromagnetic",
        measured[1]
    );
}

/// Direction of the critical behaviour around `h_c = J`.
///
/// In the ordered phase (`h < J`) the equal-slice correlation is saturated by a
/// finite spontaneous magnetisation and is nearly distance independent; in the
/// disordered phase (`h > J`) it decays exponentially with a short length. The
/// measured correlation length therefore decreases monotonically through
/// `h = J`, which is where the sigma -> infinity limit of Koziol et al. Eq. (1)
/// places the critical field (their `h_c = 1` for `J = 1`).
#[test]
fn worm_correlation_decays_slowest_at_the_critical_field() {
    let beta = 4.0;
    let mut lengths = Vec::new();
    let mut rows = Vec::new();
    for field in [0.5, 1.0, 2.0] {
        let graph = CsrGraph::chain(6, true).expect("graph");
        let model = PimcTfimModel::new(graph, 1.0, field, beta, 16).expect("model");
        let row = worm_row(&model, 200, 4_000, &[5, 13]);
        // Correlation length from the furthest sites of the ring
        // (r = 3 is the maximum distance on a 6-site ring).
        let length = -(3.0 / (row[3] / row[1]).abs().max(1e-12).ln());
        println!("h = {field}: G(0, r) = {row:?}, xi_3 = {length:.3}");
        lengths.push((field, length));
        rows.push(row);
    }
    for window in lengths.windows(2) {
        assert!(
            window[0].1 > window[1].1,
            "correlation length must decrease with the field: {:?} then {:?}",
            window[0],
            window[1]
        );
    }
    // Ordered phase: the tail stays close to the r = 1 value.
    assert!(
        rows[0][3] > 0.9,
        "h = 0.5 must be ferromagnetically saturated, got {}",
        rows[0][3]
    );
    // Disordered phase: the tail has decayed by an order of magnitude.
    assert!(
        rows[2][3] < 0.2,
        "h = 2 must be disordered, got {}",
        rows[2][3]
    );
    // Ring symmetry: G(r) = G(N - r) up to statistics.
    for row in &rows {
        assert!((row[1] - row[5]).abs() < 0.02, "ring symmetry {row:?}");
        assert!((row[2] - row[4]).abs() < 0.02, "ring symmetry {row:?}");
    }
}

/// Momentum sums of the Jordan-Wigner quasiparticle energy
/// `eps_k = 2 sqrt(J^2 + h^2 - 2 J h cos k)`.
///
/// The two fermion-parity sectors of the ring allow `k = 2 pi n / N` and
/// `k = 2 pi (n + 1/2) / N`; the ground energy is `-sum_k eps_k / 2` over the
/// lower sector, i.e. `-sum_k sqrt(J^2 + h^2 - 2 J h cos k)`.
fn free_fermion_energy(sites: usize, coupling: f64, field: f64, half_integer: bool) -> f64 {
    let shift = if half_integer { 0.5 } else { 0.0 };
    let mut total = 0.0;
    for mode in 0..sites {
        let k = 2.0 * std::f64::consts::PI * (mode as f64 + shift) / sites as f64;
        total += (coupling * coupling + field * field - 2.0 * coupling * field * k.cos()).sqrt();
    }
    -total
}

/// Literature anchor for the model the worm samples: the ring Hamiltonian
/// `H = -J sum_<ij> sz_i sz_j - h sum_i sx_i` (Blote-Deng Eq. (7)) is exactly
/// solvable by Jordan-Wigner, so diagonalisation can be checked against a
/// closed form instead of only against itself.
#[test]
fn tfim_ring_energy_matches_the_free_fermion_solution() {
    for sites in [4usize, 6, 8] {
        let graph = CsrGraph::chain(sites, true).expect("graph");
        for (coupling, field) in [(1.0, 0.5), (1.0, 1.0), (1.0, 2.0)] {
            let exact = QuantumEd::new(&graph, coupling, field, 1_000.0);
            let antiparallel = free_fermion_energy(sites, coupling, field, true);
            let parallel = free_fermion_energy(sites, coupling, field, false);
            let expected = antiparallel.min(parallel);
            println!(
                "N = {sites}, h = {field}: ED {:.12}, free fermions {:.12} (other sector {:.12}), \
                 <sx> = {:.7}",
                exact.ground_energy,
                expected,
                antiparallel.max(parallel),
                exact.ground_sx
            );
            assert!(
                (exact.ground_energy - expected).abs() < 1e-9,
                "N = {sites}, h = {field}: ED {} vs free fermions {expected}",
                exact.ground_energy
            );
        }
    }
    // Pfeuty value at the critical point: E0 / N -> -4 / pi. The conformal
    // finite-size correction `-pi c v / (6 N^2)` is negative, so rings approach
    // it from below, and N = 8 is already within one percent.
    let critical = CsrGraph::chain(8, true).expect("graph");
    let exact = QuantumEd::new(&critical, 1.0, 1.0, 1_000.0);
    let density = exact.ground_energy / 8.0;
    let thermodynamic = -4.0 / std::f64::consts::PI;
    println!("E0(8, h = J) / N = {density:.9}, -4/pi = {thermodynamic:.9}");
    assert!(
        density < thermodynamic,
        "the conformal correction pushes finite rings below -4/pi, got {density}"
    );
    assert!(
        (density - thermodynamic).abs() < 0.01,
        "E0 / N = {density} is not within one percent of {thermodynamic}"
    );
}

/// Koziol et al. Eq. (1) couple every distance with `J / |i - j|^(d + sigma)`,
/// and their whole programme is the sigma dependence of `h_c`. The
/// Trotterized model here carries a single scalar `J`, so a graph built with
/// per-edge `weight`s is sampled as if every bond had unit weight.
///
/// Reproducer: it asserts the physically required behaviour (a weighted graph
/// is reproduced), so it fails until per-bond couplings reach the sampler.
#[test]
#[ignore = "Koziol 2021 Eq. (1)/(18): PimcTfimModel 只有标量 J。sigma=2.5 时远键 |i-j|^-3.5=0.0884 被忽略：实测 worm G(0,1)=0.7001，按权重精确对角化为 0.5160，且 worm 结果与全单位权重图逐位相同 [1.0, 0.7001, 0.7014]"]
fn long_range_edge_weights_reach_the_worm() {
    let sigma = 2.5;
    let far = 1.0 / 2.0_f64.powf(1.0 + sigma);
    let weighted = CsrGraph::from_edges(
        3,
        [
            EdgeSpec::typed(0, 1, 0, 1.0),
            EdgeSpec::typed(1, 2, 0, 1.0),
            EdgeSpec::typed(0, 2, 0, far),
        ],
    )
    .expect("graph");
    let unweighted = CsrGraph::from_edges(
        3,
        [
            EdgeSpec::typed(0, 1, 0, 1.0),
            EdgeSpec::typed(1, 2, 0, 1.0),
            EdgeSpec::typed(0, 2, 0, 1.0),
        ],
    )
    .expect("graph");
    let model = PimcTfimModel::new(weighted.clone(), 1.0, 1.0, 4.0, 32).expect("model");
    let measured = worm_row(&model, 200, 8_000, &[3, 5, 7]);
    let couplings: Vec<f64> = weighted.edges().iter().map(|edge| edge.weight).collect();
    let exact = QuantumEd::with_couplings(&weighted, &couplings, 1.0, 4.0);
    let flat_model = PimcTfimModel::new(unweighted, 1.0, 1.0, 4.0, 32).expect("model");
    let flat = worm_row(&flat_model, 200, 8_000, &[3, 5, 7]);
    println!("|1-j|^-3.5 = {far:.6}");
    println!("weighted graph, worm  : {measured:?}");
    println!("weighted graph, exact : {:?}", exact.sz0_sz);
    println!("unit-weight graph, worm: {flat:?}");
    for site in 1..3 {
        assert!(
            (measured[site] - exact.sz0_sz[site]).abs() < 0.02,
            "G(0, {site}) {} vs weighted exact {} (unit-weight value {})",
            measured[site],
            exact.sz0_sz[site],
            flat[site]
        );
    }
}

/// Koziol et al. keep the sign of the exchange in Eq. (1); on a bipartite
/// graph `J < 0` is a gauge transform of `J > 0`. [`PimcTfimModel`] rejects it
/// because the bond expansion `v = tanh(Delta_tau J)` changes sign, which
/// would break the positive measure the sampler relies on.
#[test]
#[ignore = "Koziol 2021 Eq. (1) 保留交换作用符号；此处 J<0 被 validate_parameters 拒绝，实测错误串 `invalid parameter J: must be finite and non-negative, got -1`。铁磁参照（开链 N=4, J=h=1）：E0=-4.758770483, <sz0 sz1>=0.494818, <sx>=0.810095"]
fn antiferromagnetic_coupling_is_supported() {
    let graph = CsrGraph::chain(4, false).expect("graph");
    let ferromagnetic = QuantumEd::new(&graph, 1.0, 1.0, 1_000.0);
    println!(
        "FM reference: E0 = {:.9}, <sz0 sz1> = {:.6}, <sx> = {:.6}",
        ferromagnetic.ground_energy, ferromagnetic.sz0_sz[1], ferromagnetic.ground_sx
    );
    let antiferromagnetic = PimcTfimModel::new(graph, -1.0, 1.0, 2.0, 16);
    println!(
        "AFM model: {:?}",
        antiferromagnetic
            .as_ref()
            .err()
            .map(|error| error.to_string())
    );
    assert!(
        antiferromagnetic.is_ok(),
        "AFM model rejected: {:?}",
        antiferromagnetic.err()
    );
}
