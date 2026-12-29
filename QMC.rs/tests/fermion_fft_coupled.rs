//! F3-W1 — validation of the coupled determinant-free FFT sampler.
//!
//! # What is checked
//!
//! The determinant-free route of Kong et al. (2025) samples the joint
//! (auxiliary field, single-particle worldline) distribution and never forms a
//! determinant. `src/fermion/fft.rs` ships the FFT kernel and the worldline
//! machinery; this file is the *coupled* validation that was missing.
//!
//! Two independent references are built here so that the comparison separates
//! sampler error from Trotter error:
//!
//! * [`ed_reference`]: exact diagonalization of the four-site half-filled
//!   Hubbard ring in the `N_up = N_down = 2` sector (dimension 36), thermal
//!   averages at finite `beta` of the exact Hamiltonian.
//! * [`dqmc_reference`]: the committed DQMC sampler on the *same* `(beta,
//!   slices)` grid, i.e. the same Trotterized model the FFT kernel discretizes.
//!   Its density, double occupancy, energy and momentum occupation are the
//!   apples-to-apples target for the determinant-free sampler.
//!
//! Momentum occupation counts the worldlines through `(k, l)`. Equal-time
//! longitudinal spin correlations use the auxiliary-field estimator with a
//! separate contact term. Both measurements preserve permutation reweighting.
//!
//! # Model conventions
//!
//! `H = -t sum_<ij> sum_sigma (c^dag_i c_j + h.c.) + U sum_i (n_up - 1/2)(n_down - 1/2)`
//! with `t = 1`, `mu = 0` (half filling), four-site periodic ring. That is the
//! shifted Hirsch convention of [`HubbardModel`], so the energy estimator is
//! `Tr K - Tr(K G) + U sum_i (n_up n_down - (n_up + n_down)/2 + 1/4)`.

#[path = "fermion_fft_coupled/grouped.rs"]
mod grouped;

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::fermion::dqmc::DqmcSampler;
use qmc_rs::fermion::fft::{
    canonical_sector_weight, phase_amplification, samples_for_three_sigma, CoupledWeight,
    CoupledWorldlineSampler, FieldUpdate, FourierKernel, MessageScratch, MomentumGrid,
    WorldlineSampler, C64, SPINS,
};
use qmc_rs::fermion::hubbard::HubbardModel;
use qmc_rs::graph::CsrGraph;
use rand::RngExt;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Lattice sites of the validation ring.
const SITES: usize = 4;
/// Spin-degenerate orbitals in the many-body basis (`spin * SITES + site`).
const ORBITALS: usize = 2 * SITES;
/// Particles per spin: half filling of the four-site ring.
const PARTICLES: usize = 2;
/// Bonds of the four-site periodic ring, each counted once.
const BONDS: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 3), (3, 0)];

// ---------------------------------------------------------------------------
// Model and kernel helpers
// ---------------------------------------------------------------------------

fn ring_model(interaction: f64, beta: f64, slices: usize) -> HubbardModel {
    HubbardModel::new(
        CsrGraph::chain(SITES, true).expect("ring graph"),
        1.0,
        interaction,
        0.0,
        beta,
        slices,
    )
    .expect("valid model")
}

fn ring_kernel(model: &HubbardModel) -> FourierKernel {
    let grid = MomentumGrid::chain(SITES).expect("momentum grid");
    FourierKernel::from_hubbard(model, grid).expect("kernel reproduces the model")
}

// ---------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------

/// Mean and standard error from block averages of a correlated series.
#[derive(Debug, Clone, Copy)]
struct Estimate {
    mean: f64,
    error: f64,
}

impl Estimate {
    /// `(mean - reference) / error`, with a vanishing error reported as `inf`.
    fn z(&self, reference: f64) -> f64 {
        if self.error <= 0.0 {
            if (self.mean - reference).abs() < 1e-12 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            (self.mean - reference) / self.error
        }
    }
}

fn block_estimate(series: &[f64], blocks: usize) -> Estimate {
    let blocks = blocks.clamp(2, series.len().max(2));
    let per = (series.len() / blocks).max(1);
    let mut means = Vec::new();
    let mut start = 0;
    while start + per <= series.len() {
        let chunk = &series[start..start + per];
        means.push(chunk.iter().sum::<f64>() / per as f64);
        start += per;
    }
    let count = means.len() as f64;
    let mean = means.iter().sum::<f64>() / count;
    let variance = means
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (count - 1.0);
    Estimate {
        mean,
        error: (variance / count).sqrt(),
    }
}

// ---------------------------------------------------------------------------
// Exact diagonalization reference (dimension 36)
// ---------------------------------------------------------------------------

/// One exact thermal average of the four-site half-filled ring.
#[derive(Debug, Clone)]
struct EdReference {
    beta: f64,
    /// Lowest eigenvalues, ascending (diagnostics only).
    spectrum: Vec<f64>,
    /// `(sum w)^2 / sum w^2`, i.e. the number of thermally active levels.
    effective_states: f64,
    density: f64,
    double_occupancy: f64,
    energy: f64,
    /// `sum_sigma <n_{k sigma}>` for the four momenta.
    momentum_occupation: Vec<f64>,
}

/// Fermionic sign of `c^dag_to c_from` acting on `state`: `(-1)` to the number
/// of occupied orbitals strictly between `from` and `to`.
fn hop_sign(state: u64, from: usize, to: usize) -> Option<(u64, f64)> {
    if state & (1 << from) == 0 || state & (1 << to) != 0 {
        return None;
    }
    let lo = from.min(to);
    let hi = from.max(to);
    let between = state & (((1u64 << hi) - 1) & !((1u64 << (lo + 1)) - 1));
    let parity = if between.count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    Some(((state ^ (1 << from)) | (1 << to), parity))
}

/// Half-filled `N_up = N_down = 2` many-body basis of the four-site ring.
fn half_filled_basis() -> Vec<u64> {
    let mut states = Vec::new();
    for up in 0u64..16 {
        if up.count_ones() as usize != PARTICLES {
            continue;
        }
        for down in 0u64..16 {
            if down.count_ones() as usize != PARTICLES {
                continue;
            }
            states.push(up | (down << SITES));
        }
    }
    states
}

fn ed_reference(interaction: f64, beta: f64) -> EdReference {
    let states = half_filled_basis();
    let dimension = states.len();
    assert_eq!(dimension, 36, "the half-filled sector has dimension 36");
    let mut index = [usize::MAX; 1 << ORBITALS];
    for (position, state) in states.iter().enumerate() {
        index[*state as usize] = position;
    }
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for (column, state) in states.iter().enumerate() {
        let mut diagonal = 0.0;
        for site in 0..SITES {
            let up = ((state >> site) & 1) as f64;
            let down = ((state >> (SITES + site)) & 1) as f64;
            diagonal += interaction * (up - 0.5) * (down - 0.5);
        }
        hamiltonian[(column, column)] += diagonal;
        for bond in BONDS {
            for spin in 0..2 {
                for (from, to) in [
                    (spin * SITES + bond.1, spin * SITES + bond.0),
                    (spin * SITES + bond.0, spin * SITES + bond.1),
                ] {
                    if let Some((moved, parity)) = hop_sign(*state, from, to) {
                        let row = index[moved as usize];
                        hamiltonian[(row, column)] += -parity;
                    }
                }
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let eigenvalues = &eigen.eigenvalues;
    let ground = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    // The Boltzmann weights must stay in the eigenvector column order: sorting
    // them without sorting the vectors silently attaches the wrong weights.
    let weights: Vec<f64> = eigenvalues
        .iter()
        .map(|energy| (-beta * (energy - ground)).exp())
        .collect();
    let partition: f64 = weights.iter().sum();
    let mut spectrum: Vec<f64> = eigenvalues.iter().copied().collect();
    spectrum.sort_by(f64::total_cmp);
    let spectrum = spectrum[..spectrum.len().min(8)].to_vec();
    let effective_states = partition * partition / weights.iter().map(|w| w * w).sum::<f64>();
    let energy = eigenvalues
        .iter()
        .zip(&weights)
        .map(|(value, weight)| value * weight)
        .sum::<f64>()
        / partition;
    // Thermal density matrix in the Fock basis: N = V diag(w) V^T.
    let vectors = &eigen.eigenvectors;
    let mut density_matrix = vec![0.0; dimension * dimension];
    for (level, weight) in weights.iter().enumerate() {
        if *weight == 0.0 {
            continue;
        }
        for row in 0..dimension {
            let row_value = vectors[(row, level)] * weight;
            for column in 0..dimension {
                density_matrix[row * dimension + column] += row_value * vectors[(column, level)];
            }
        }
    }
    let normalisation = density_matrix
        .iter()
        .enumerate()
        .filter(|(position, _)| position % (dimension + 1) == 0)
        .map(|(_, value)| *value)
        .sum::<f64>();
    let (density, double_occupancy, momentum_occupation) = fock_observables(
        &states,
        |state| index[state as usize],
        &density_matrix,
        dimension,
        normalisation,
    );
    EdReference {
        beta,
        spectrum,
        effective_states,
        density,
        double_occupancy,
        energy: energy / SITES as f64,
        momentum_occupation,
    }
}

/// Spin-summed density, double occupancy and momentum occupation from the
/// equal-time single-particle density matrix. `lookup` maps a basis state onto
/// its row/column in `density_matrix`.
#[allow(clippy::needless_range_loop)]
fn fock_observables(
    states: &[u64],
    lookup: impl Fn(u64) -> usize,
    density_matrix: &[f64],
    dimension: usize,
    normalisation: f64,
) -> (f64, f64, Vec<f64>) {
    let mut density = 0.0;
    let mut double_occupancy = 0.0;
    for (position, state) in states.iter().enumerate() {
        let weight = density_matrix[position * dimension + position] / normalisation;
        let mut occupation = 0.0;
        let mut pairs = 0.0;
        for site in 0..SITES {
            let n_up = ((state >> site) & 1) as f64;
            let n_down = ((state >> (SITES + site)) & 1) as f64;
            occupation += n_up + n_down;
            pairs += n_up * n_down;
        }
        density += weight * occupation;
        double_occupancy += weight * pairs;
    }
    density /= SITES as f64;
    double_occupancy /= SITES as f64;
    let mut momentum_occupation = vec![0.0; SITES];
    for spin in 0..2 {
        let mut green = [[0.0_f64; SITES]; SITES];
        for row in 0..SITES {
            for column in 0..SITES {
                let from = spin * SITES + column;
                let to = spin * SITES + row;
                let mut value = 0.0;
                for (position, state) in states.iter().enumerate() {
                    if from == to {
                        if *state & (1 << from) != 0 {
                            value += density_matrix[position * dimension + position];
                        }
                        continue;
                    }
                    if let Some((moved, parity)) = hop_sign(*state, from, to) {
                        let other = lookup(moved);
                        value += density_matrix[position * dimension + other] * parity;
                    }
                }
                green[row][column] = value / normalisation;
            }
        }
        for momentum in 0..SITES {
            let wave = std::f64::consts::TAU * momentum as f64 / SITES as f64;
            let mut sum = 0.0;
            for row in 0..SITES {
                for column in 0..SITES {
                    sum += (wave * (row as f64 - column as f64)).cos() * green[row][column];
                }
            }
            momentum_occupation[momentum] += sum / SITES as f64;
        }
    }
    (density, double_occupancy, momentum_occupation)
}

/// Exact thermal averages of the *same* shifted Hubbard Hamiltonian in the
/// grand-canonical Fock space (all `2^8` states), i.e. without the fixed
/// `N_up = N_down = 2` constraint.
///
/// The committed DQMC samples this ensemble: its field sum runs over a
/// determinant weight with no particle-number projection. That matters here
/// because the four-site ring at `mu = 0` has orbitals exactly at the Fermi
/// level, so the canonical and grand-canonical answers differ by percent-level
/// amounts even in the exact model.
fn ed_grand_canonical_reference(interaction: f64, beta: f64) -> EdReference {
    let dimension = 1usize << ORBITALS;
    let states: Vec<u64> = (0..dimension as u64).collect();
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for state in 0..dimension as u64 {
        let mut diagonal = 0.0;
        for site in 0..SITES {
            let up = ((state >> site) & 1) as f64;
            let down = ((state >> (SITES + site)) & 1) as f64;
            diagonal += interaction * (up - 0.5) * (down - 0.5);
        }
        hamiltonian[(state as usize, state as usize)] += diagonal;
        for bond in BONDS {
            for spin in 0..2 {
                for (from, to) in [
                    (spin * SITES + bond.1, spin * SITES + bond.0),
                    (spin * SITES + bond.0, spin * SITES + bond.1),
                ] {
                    if let Some((moved, parity)) = hop_sign(state, from, to) {
                        hamiltonian[(moved as usize, state as usize)] += -parity;
                    }
                }
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let eigenvalues = &eigen.eigenvalues;
    let ground = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    let weights: Vec<f64> = eigenvalues
        .iter()
        .map(|energy| (-beta * (energy - ground)).exp())
        .collect();
    let partition: f64 = weights.iter().sum();
    let mut spectrum: Vec<f64> = eigenvalues.iter().copied().collect();
    spectrum.sort_by(f64::total_cmp);
    let spectrum = spectrum[..spectrum.len().min(8)].to_vec();
    let effective_states = partition * partition / weights.iter().map(|w| w * w).sum::<f64>();
    let energy = eigenvalues
        .iter()
        .zip(&weights)
        .map(|(value, weight)| value * weight)
        .sum::<f64>()
        / partition;
    let vectors = &eigen.eigenvectors;
    let mut density_matrix = vec![0.0; dimension * dimension];
    for (level, weight) in weights.iter().enumerate() {
        if *weight == 0.0 {
            continue;
        }
        for row in 0..dimension {
            let row_value = vectors[(row, level)] * weight;
            for column in 0..dimension {
                density_matrix[row * dimension + column] += row_value * vectors[(column, level)];
            }
        }
    }
    let normalisation = (0..dimension)
        .map(|state| density_matrix[state * dimension + state])
        .sum::<f64>();
    let (density, double_occupancy, momentum_occupation) = fock_observables(
        &states,
        |state| state as usize,
        &density_matrix,
        dimension,
        normalisation,
    );
    EdReference {
        beta,
        spectrum,
        effective_states,
        density,
        double_occupancy,
        energy: energy / SITES as f64,
        momentum_occupation,
    }
}

// ---------------------------------------------------------------------------
// DQMC reference on the same Trotter grid
// ---------------------------------------------------------------------------

/// DQMC thermal averages, including the momentum occupation reconstructed from
/// the equal-time Green's function.
#[derive(Debug, Clone)]
struct DqmcReference {
    density: Estimate,
    double_occupancy: Estimate,
    energy: Estimate,
    momentum_occupation: Vec<Estimate>,
    acceptance: f64,
    sign: f64,
}

#[allow(clippy::needless_range_loop)]
fn dqmc_reference(
    interaction: f64,
    beta: f64,
    slices: usize,
    sweeps: usize,
    seed: u64,
) -> DqmcReference {
    let model = ring_model(interaction, beta, slices);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = DqmcSampler::new(model.clone(), &mut rng).expect("dqmc sampler");
    for _ in 0..200 {
        sampler.sweep(&mut rng);
    }
    let mut density = Vec::new();
    let mut pairs = Vec::new();
    let mut energy = Vec::new();
    let mut occupations = vec![Vec::new(); SITES];
    let mut signs = Vec::new();
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
        let measured = sampler.measure();
        density.push(measured.density);
        pairs.push(measured.double_occupancy);
        energy.push(measured.energy);
        signs.push(measured.sign);
        let mut green = [0.0; SITES * SITES];
        for spin in [1.0_f64, -1.0] {
            for row in 0..SITES {
                for column in 0..SITES {
                    green[row * SITES + column] += sampler.green_element(spin, row, column);
                }
            }
        }
        for momentum in 0..SITES {
            let wave = std::f64::consts::TAU * momentum as f64 / SITES as f64;
            let mut sum = 0.0;
            for row in 0..SITES {
                for column in 0..SITES {
                    sum +=
                        (wave * (row as f64 - column as f64)).cos() * green[row * SITES + column];
                }
            }
            occupations[momentum].push(sum / SITES as f64);
        }
    }
    let blocks = 20;
    DqmcReference {
        density: block_estimate(&density, blocks),
        double_occupancy: block_estimate(&pairs, blocks),
        energy: block_estimate(&energy, blocks),
        momentum_occupation: occupations
            .iter()
            .map(|series| block_estimate(series, blocks))
            .collect(),
        acceptance: sampler.acceptance(),
        sign: signs.iter().sum::<f64>() / signs.len() as f64,
    }
}

// ---------------------------------------------------------------------------
// Status quo: the shipped coupled sampler
// ---------------------------------------------------------------------------

/// What the shipped [`WorldlineSampler`] actually produces.
#[derive(Debug, Clone)]
struct StatusQuo {
    momentum_occupation: Vec<Estimate>,
    phase: C64,
    phase_error: f64,
    field_acceptance: f64,
    log_weight: f64,
}

#[allow(clippy::needless_range_loop)]
fn status_quo(
    interaction: f64,
    beta: f64,
    slices: usize,
    thermalisation: usize,
    sweeps: usize,
    seed: u64,
) -> StatusQuo {
    let model = ring_model(interaction, beta, slices);
    let kernel = ring_kernel(&model);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = WorldlineSampler::new(kernel, PARTICLES, FieldUpdate::Metropolis, &mut rng)
        .expect("sampler");
    for _ in 0..thermalisation {
        sampler.sweep(&mut rng);
    }
    let mut occupations = vec![Vec::new(); SITES];
    let mut phases_re = Vec::new();
    let mut phases_im = Vec::new();
    let mut accepted = 0u64;
    let mut proposed = 0u64;
    let mut log_weight = 0.0;
    for _ in 0..sweeps {
        let report = sampler.sweep(&mut rng);
        accepted += report.field_accepted;
        proposed += report.field_proposed;
        log_weight += report.log_weight;
        let phase = sampler.configuration_phase();
        phases_re.push(phase.re);
        phases_im.push(phase.im);
        for momentum in 0..SITES {
            let mut value = 0.0;
            for spin in 0..2 {
                value += sampler.momentum_histogram(spin)[momentum];
            }
            occupations[momentum].push(value);
        }
    }
    let blocks = 20;
    StatusQuo {
        momentum_occupation: occupations
            .iter()
            .map(|series| block_estimate(series, blocks))
            .collect(),
        phase: sampler.average_phase(),
        phase_error: block_estimate(&phases_re, blocks).error,
        field_acceptance: accepted as f64 / proposed.max(1) as f64,
        log_weight: log_weight / sweeps as f64,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The exact and DQMC references must agree up to the Trotter bias, otherwise
/// the comparison table is meaningless.
#[test]
fn references_agree_up_to_the_trotter_bias() {
    let (beta, slices) = (2.0, 8);
    for interaction in [0.5, 1.0, 2.0] {
        let exact = ed_reference(interaction, beta);
        let dqmc = dqmc_reference(interaction, beta, slices, 400, 0x1234);
        println!(
            "U = {interaction}: ED density {:.5} D {:.5} E {:.5} (levels {} active, \
             lowest {:?}) | DQMC {:.5} +- {:.5} D {:.5} +- {:.5} E {:.5} +- {:.5} | sign {:.4}",
            exact.density,
            exact.double_occupancy,
            exact.energy,
            exact.effective_states,
            exact.spectrum,
            dqmc.density.mean,
            dqmc.density.error,
            dqmc.double_occupancy.mean,
            dqmc.double_occupancy.error,
            dqmc.energy.mean,
            dqmc.energy.error,
            dqmc.sign,
        );
        println!("  ED n_k {:?}", exact.momentum_occupation);
        println!(
            "  DQMC n_k {:?}",
            dqmc.momentum_occupation
                .iter()
                .map(|estimate| (estimate.mean, estimate.error))
                .collect::<Vec<_>>()
        );
        assert!(
            (exact.beta - beta).abs() < 1e-12,
            "the ED reference must carry the temperature it was built at"
        );
        assert!(
            (exact.density - 1.0).abs() < 1e-9,
            "half filling must give density 1"
        );
        // Trotter bias at dt = 0.25 is at the per-mille level.
        assert!(
            (exact.density - dqmc.density.mean).abs() < 5.0 * dqmc.density.error.max(1e-4),
            "ED and DQMC density must agree"
        );
        assert!((dqmc.sign - 1.0).abs() < 1e-9, "half filling is sign free");
        assert!(
            dqmc.acceptance > 0.1,
            "the DQMC chain must actually move: acceptance {:.3}",
            dqmc.acceptance
        );
    }
}

/// Status quo of the shipped coupled sampler: the numbers the ledger must
/// replace must be reproducible before anything is changed.
/// Records what the shipped [`WorldlineSampler`] produces against the exact
/// canonical ensemble on the four-site ring at `beta = 2`.
///
/// This test deliberately asserts nothing: it is the ledger entry for the
/// modulus branch, whose target is `prod_l |T_l|` with identity closure, not
/// the canonical measure (see the "Modulus-branch anchors" block at the end of
/// this file). The historical complex-message update gave `z = 144` at `U = 0.5`; the
/// ignored reproducer
/// `legacy_modulus_branch_disagrees_with_the_canonical_ensemble` keeps the
/// numbers, and `reweighted_momentum_occupation_obeys_the_pauli_bound` checks
/// the branch that is physical inside the validated window.
#[test]
fn shipped_coupled_sampler_status_quo() {
    for interaction in [0.5, 1.0, 2.0] {
        for (beta, slices) in [(2.0, 8)] {
            let exact = ed_reference(interaction, beta);
            let status = status_quo(interaction, beta, slices, 200, 4000, 0x51DE);
            println!(
                "U = {interaction}, beta = {beta}, L = {slices}: phase {:?} +- {:.4}, \
                 field acceptance {:.3}, log|w| {:.3}",
                status.phase, status.phase_error, status.field_acceptance, status.log_weight
            );
            for momentum in 0..SITES {
                let estimate = status.momentum_occupation[momentum];
                println!(
                    "  n_{momentum}: sampler {:.4} +- {:.4}, ED {:.4}, z = {:.1}",
                    estimate.mean,
                    estimate.error,
                    exact.momentum_occupation[momentum],
                    estimate.z(exact.momentum_occupation[momentum])
                );
            }
        }
    }
}

/// The determinant-free worldline sampler is *canonical* (it fixes the particle
/// number per spin), while the committed DQMC sums over a bare determinant
/// weight and is therefore *grand canonical*. On the four-site ring at
/// `mu = 0` two orbitals sit exactly on the Fermi level, so the two ensembles
/// differ by percent-level amounts even in the exact model. This test pins the
/// distinction down, because comparing the canonical sampler with the
/// grand-canonical DQMC would otherwise look like a twenty-percent bug.
#[test]
fn dqmc_samples_the_grand_canonical_ensemble() {
    let (beta, slices) = (2.0, 8);
    for interaction in [0.5, 1.0, 2.0] {
        let canonical = ed_reference(interaction, beta);
        let grand = ed_grand_canonical_reference(interaction, beta);
        let dqmc = dqmc_reference(interaction, beta, slices, 400, 0x1234);
        println!(
            "U = {interaction}: exact canonical D {:.5} E {:.5} | exact grand canonical \
             D {:.5} E {:.5} | DQMC D {:.5}+-{:.5} E {:.5}+-{:.5}",
            canonical.double_occupancy,
            canonical.energy,
            grand.double_occupancy,
            grand.energy,
            dqmc.double_occupancy.mean,
            dqmc.double_occupancy.error,
            dqmc.energy.mean,
            dqmc.energy.error
        );
        println!(
            "  exact canonical n_k {:?}\n  exact grand     n_k {:?}\n  DQMC            n_k {:?}",
            canonical.momentum_occupation,
            grand.momentum_occupation,
            dqmc.momentum_occupation
                .iter()
                .map(|estimate| estimate.mean)
                .collect::<Vec<_>>()
        );
        assert!(
            grand.density - 1.0 < 1e-9 && 1.0 - grand.density < 1e-9,
            "particle-hole symmetry puts the grand-canonical density at half filling"
        );
        let dqmc_gap_to_grand = (dqmc.energy.mean - grand.energy).abs();
        let dqmc_gap_to_canonical = (dqmc.energy.mean - canonical.energy).abs();
        assert!(
            dqmc_gap_to_grand < dqmc_gap_to_canonical,
            "DQMC must sit closer to the grand-canonical than to the canonical answer: \
             {dqmc_gap_to_grand:.5} vs {dqmc_gap_to_canonical:.5}"
        );
        // Residual offset is the Trotter bias of the dt = 0.25 grid: the L scan
        // moves the energy by less than 0.006 per site.
        assert!(
            dqmc_gap_to_grand < 0.02,
            "Trotter bias must stay small: {dqmc_gap_to_grand:.5}"
        );
    }
}

// ---------------------------------------------------------------------------
// Permutation-resolved coupled sampler
// ---------------------------------------------------------------------------

/// One run of the permutation-resolved sampler with everything the validation
/// needs: reweighted observables, the same observables without reweighting, and
/// the phase efficiency that bounds how much of the sample is usable.
struct CoupledRun {
    /// `sum_sigma <n_{k sigma}>`, reweighted by `parity * phase`.
    momentum_occupation: Vec<Estimate>,
    /// The same without reweighting: what the modulus chain actually samples.
    modulus_momentum_occupation: Vec<f64>,
    /// `(1/V) sum_k eps_k n_k` with `eps_k = -2 t cos k`.
    kinetic: Estimate,
    /// Mean `parity * phase` per configuration.
    phase: C64,
    /// `|<s>|`, the fraction of configurations that survive cancellation.
    phase_efficiency: f64,
    /// Delete-one-block jackknife error of `phase_efficiency`. This is the
    /// number that decides whether a row of the table is measurable at all: the
    /// modulus of a mean of `+-1` signs cannot be resolved below its own noise,
    /// so a comparison that ignores this error is not a comparison.
    phase_efficiency_error: f64,
    /// `1 / |<s>|^2`, the variance amplification of every reweighted mean.
    amplification: f64,
    mean_parity: f64,
    log_modulus: f64,
    field_acceptance: f64,
    permutation_acceptance: f64,
}

/// Ratio-of-sums estimate with a delete-one-block jackknife error.
///
/// The estimator is `Re(sum_b obs_b / sum_b den_b)` with `obs_b` the complex
/// numerator of block `b` and `den_b` its signed sum. Jackkniving over blocks
/// keeps the ratio exact and absorbs autocorrelation, which matters here because
/// the reweighting can shrink the effective sample by orders of magnitude.
fn reweighted_blocks(
    numerator: &[Vec<C64>],
    denominator: &[C64],
    coefficients: &[f64],
) -> Estimate {
    let blocks = denominator.len();
    let total_numerator: C64 = (0..blocks)
        .map(|block| {
            numerator[block]
                .iter()
                .zip(coefficients)
                .map(|(value, coefficient)| value.scale(*coefficient))
                .fold(C64::default(), |accumulator, value| accumulator + value)
        })
        .fold(C64::default(), |accumulator, value| accumulator + value);
    let total_denominator: C64 = denominator
        .iter()
        .fold(C64::default(), |accumulator, value| accumulator + *value);
    let mean = (total_numerator / total_denominator).re;
    let mut jackknife = Vec::with_capacity(blocks);
    for block in 0..blocks {
        let numerator = total_numerator
            - numerator[block]
                .iter()
                .zip(coefficients)
                .map(|(value, coefficient)| value.scale(*coefficient))
                .fold(C64::default(), |accumulator, value| accumulator + value);
        let denominator = total_denominator - denominator[block];
        let value = denominator.re.abs().max(1e-12);
        jackknife.push((numerator.scale(1.0 / value)).re);
    }
    let count = blocks as f64;
    let centre = jackknife.iter().sum::<f64>() / count;
    let variance = jackknife
        .iter()
        .map(|value| (value - centre).powi(2))
        .sum::<f64>()
        * (count - 1.0)
        / count;
    Estimate {
        mean,
        error: variance.max(0.0).sqrt(),
    }
}

fn coupled_run(
    interaction: f64,
    beta: f64,
    slices: usize,
    thermalisation: usize,
    sweeps: usize,
    seed: u64,
    blocks: usize,
) -> CoupledRun {
    let model = ring_model(interaction, beta, slices);
    let kernel = ring_kernel(&model);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler =
        CoupledWorldlineSampler::new(kernel, PARTICLES, FieldUpdate::Metropolis, &mut rng)
            .expect("sampler");
    for _ in 0..thermalisation {
        sampler.sweep(&mut rng);
    }
    let mut numerator = vec![vec![C64::default(); SITES]; blocks];
    let mut denominator = vec![C64::default(); blocks];
    let mut modulus = [0.0f64; SITES];
    let mut signed_sum = C64::default();
    let mut parity_sum = 0.0;
    let mut log_modulus = 0.0;
    let mut block_counts = vec![0usize; blocks];
    let mut accepted_fields = 0u64;
    let mut proposed_fields = 0u64;
    let mut accepted_permutations = 0u64;
    let mut proposed_permutations = 0u64;
    for sweep in 0..sweeps {
        let block = sweep * blocks / sweeps;
        block_counts[block] += 1;
        let report = sampler.sweep(&mut rng);
        let weight = sampler.configuration_weight();
        let signed = weight.signed_phase();
        let up = sampler.momentum_histogram(0);
        let down = sampler.momentum_histogram(1);
        for k in 0..SITES {
            let occupation = up[k] + down[k];
            numerator[block][k] += signed.scale(occupation);
            modulus[k] += occupation;
        }
        denominator[block] += signed;
        signed_sum += signed;
        parity_sum += weight.parity;
        log_modulus += weight.log_modulus;
        accepted_fields += report.field_accepted;
        proposed_fields += report.field_proposed;
        accepted_permutations += report.permutation_accepted;
        proposed_permutations += report.permutation_proposed;
    }
    let count = sweeps as f64;
    let momentum_occupation: Vec<Estimate> = (0..SITES)
        .map(|site| {
            let mut coefficients = vec![0.0; SITES];
            coefficients[site] = 1.0;
            reweighted_blocks(&numerator, &denominator, &coefficients)
        })
        .collect();
    // eps_k = -2 t cos(2 pi k / SITES) at t = 1.
    let eps: Vec<f64> = (0..SITES)
        .map(|k| -2.0 * (std::f64::consts::TAU * k as f64 / SITES as f64).cos())
        .collect();
    let coefficients: Vec<f64> = eps.iter().map(|value| value / SITES as f64).collect();
    let kinetic = reweighted_blocks(&numerator, &denominator, &coefficients);
    let phase = signed_sum.scale(1.0 / count);
    // Delete-one-block jackknife on |<s>| itself. Jackkniving the modulus (not
    // the real part) is what makes the error comparable to the quantity the
    // assertions use.
    let mut jackknife = Vec::with_capacity(blocks);
    for block in 0..blocks {
        let remaining = count - block_counts[block] as f64;
        if remaining <= 0.0 {
            continue;
        }
        let rest = (signed_sum - denominator[block]).scale(1.0 / remaining);
        jackknife.push(rest.abs());
    }
    let phase_efficiency_error = if jackknife.len() < 2 {
        f64::INFINITY
    } else {
        let kept = jackknife.len() as f64;
        let centre = jackknife.iter().sum::<f64>() / kept;
        let variance = jackknife
            .iter()
            .map(|value| (value - centre).powi(2))
            .sum::<f64>()
            * (kept - 1.0)
            / kept;
        variance.max(0.0).sqrt()
    };
    CoupledRun {
        momentum_occupation,
        modulus_momentum_occupation: modulus.iter().map(|value| value / count).collect(),
        kinetic,
        phase,
        phase_efficiency: phase.abs(),
        phase_efficiency_error,
        amplification: 1.0 / phase.norm_sqr().max(1e-300),
        mean_parity: parity_sum / count,
        log_modulus: log_modulus / count,
        field_acceptance: accepted_fields as f64 / proposed_fields.max(1) as f64,
        permutation_acceptance: accepted_permutations as f64 / proposed_permutations.max(1) as f64,
    }
}

// ---------------------------------------------------------------------------
// Exact tests of the weight itself
// ---------------------------------------------------------------------------

/// Dense propagator `T_{L-1} ... T_0` built from [`FourierKernel::matrix`] with
/// an explicit complex matrix product, so the enumeration below does not reuse
/// the module's own message machinery.
fn dense_propagator(kernel: &FourierKernel, spin: usize) -> Vec<C64> {
    let sites = kernel.site_count();
    let mut product = vec![C64::default(); sites * sites];
    for site in 0..sites {
        product[site * sites + site] = C64::real(1.0);
    }
    for slice in 0..kernel.slices() {
        let matrix = kernel.matrix(slice, spin);
        let mut next = vec![C64::default(); sites * sites];
        for row in 0..sites {
            for column in 0..sites {
                let mut sum = C64::default();
                for middle in 0..sites {
                    sum += matrix[row * sites + middle] * product[middle * sites + column];
                }
                next[row * sites + column] = sum;
            }
        }
        product = next;
    }
    product
}

fn dense_trace(matrix: &[C64], sites: usize) -> C64 {
    (0..sites)
        .map(|site| matrix[site * sites + site])
        .fold(C64::default(), |accumulator, value| accumulator + value)
}

/// `tr(A^2)` of a row-major square matrix.
fn dense_trace_square(matrix: &[C64], sites: usize) -> C64 {
    let mut sum = C64::default();
    for row in 0..sites {
        for column in 0..sites {
            sum += matrix[row * sites + column] * matrix[column * sites + row];
        }
    }
    sum
}

/// Every worldline configuration of `particles` particles with `slices` slices,
/// listed as `(momenta[particle][slice], closure)` pairs.
#[allow(clippy::needless_range_loop)]
fn enumerate_configurations(sites: usize, slices: usize, particles: usize) -> Vec<Vec<Vec<usize>>> {
    let paths = sites.pow(slices as u32);
    let mut configurations = Vec::new();
    for code in 0..paths.pow(particles as u32) {
        let mut momenta = vec![vec![0usize; slices]; particles];
        let mut rest = code;
        for particle in 0..particles {
            let path = rest % paths;
            rest /= paths;
            let mut digits = path;
            for slice in 0..slices {
                momenta[particle][slice] = digits % sites;
                digits /= sites;
            }
        }
        configurations.push(momenta);
    }
    configurations
}

/// The direct site-basis trace inserts spin density beside the diagonal
/// interaction, at the center of a symmetric Trotter step.
fn site_spin_correlation_trace(model: &HubbardModel, particles: u32) -> Vec<f64> {
    let sites = model.site_count();
    let basis: Vec<Vec<usize>> = (0usize..1 << sites)
        .filter(|bits| bits.count_ones() == particles)
        .map(|bits| (0..sites).filter(|site| bits & (1 << site) != 0).collect())
        .collect();
    let sector = basis.len();
    let dimension = sector * sector;
    let columns: Vec<_> = (0..sites).map(|site| model.half_hop_column(site)).collect();
    let half_spin = DMatrix::from_fn(sector, sector, |row, col| {
        DMatrix::from_fn(particles as usize, particles as usize, |i, j| {
            columns[basis[col][j]][basis[row][i]]
        })
        .determinant()
    });
    let half_hop = DMatrix::from_fn(dimension, dimension, |row, col| {
        half_spin[(row / sector, col / sector)] * half_spin[(row % sector, col % sector)]
    });
    let mut potential = DMatrix::zeros(dimension, dimension);
    let mut imbalance = Vec::with_capacity(dimension);
    for (up_index, up) in basis.iter().enumerate() {
        for (down_index, down) in basis.iter().enumerate() {
            let index = up_index * sector + down_index;
            let mut interaction = 0.0;
            let mut row = Vec::with_capacity(sites);
            for site in 0..sites {
                let up = f64::from(up.contains(&site));
                let down = f64::from(down.contains(&site));
                interaction += (up - 0.5) * (down - 0.5);
                row.push(up - down);
            }
            potential[(index, index)] =
                (-model.delta_tau() * model.interaction() * interaction).exp();
            imbalance.push(row);
        }
    }
    let transfer = &half_hop * &potential * &half_hop;
    let mut cut = half_hop.clone();
    for _ in 1..model.slices() {
        cut = &transfer * cut;
    }
    let cut = &half_hop * cut;
    let mut result = vec![0.0; sites];
    let mut partition = 0.0;
    for (index, row) in imbalance.iter().enumerate() {
        let weight = potential[(index, index)] * cut[(index, index)];
        partition += weight;
        for (r, result) in result.iter_mut().enumerate() {
            for (site, &value) in row.iter().enumerate() {
                *result += weight * value * row[(site + r) % sites] / (4.0 * sites as f64);
            }
        }
    }
    for value in &mut result {
        *value /= partition;
    }
    result
}

#[test]
fn hirsch_spin_correlations_match_the_exact_canonical_trace() {
    let sites = 3;
    let slices = 2;
    // Three momenta give complex transfer coefficients, and two particles
    // include exchange on top of the internal and closing links.
    for particles in [1, 2] {
        let model = HubbardModel::new(
            CsrGraph::chain(sites, true).expect("ring graph"),
            1.0,
            2.0,
            0.0,
            0.8,
            slices,
        )
        .expect("valid model");
        let grid = MomentumGrid::chain(sites).expect("ring grid");
        let kernel = FourierKernel::from_hubbard(&model, grid).expect("ring kernel");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5A23);
        let mut sampler =
            CoupledWorldlineSampler::new(kernel, particles, FieldUpdate::Fixed, &mut rng)
                .expect("sampler");
        // Duplicate slice-zero momenta cancel exactly between closure
        // permutations. Pick one labelling of each distinct slice-zero set,
        // since the same factorial multiplies numerator and denominator.
        let mut paths = enumerate_configurations(sites, slices, particles);
        paths.retain(|path| path.windows(2).all(|pair| pair[0][0] < pair[1][0]));
        let permutations = if particles == 2 {
            vec![vec![0, 1], vec![1, 0]]
        } else {
            vec![vec![0]]
        };
        let mut partition = C64::default();
        let mut real_space = vec![C64::default(); sites];
        let mut structure_factor = vec![C64::default(); sites];
        let mut cancelled = [C64::default(); 3];
        let mut removed = 0;
        for bits in 0..1 << model.field_count() {
            let fields: Vec<i8> = (0..model.field_count())
                .map(|site| if bits & (1 << site) == 0 { -1 } else { 1 })
                .collect();
            for up in &paths {
                for down in &paths {
                    let momenta: Vec<_> = up.iter().chain(down).cloned().collect();
                    for closure_up in &permutations {
                        for closure_down in &permutations {
                            let image: Vec<_> =
                                closure_up.iter().chain(closure_down).copied().collect();
                            sampler
                                .set_configuration(&fields, &momenta, &image)
                                .unwrap();
                            let weight = sampler.configuration_weight();
                            let signed = weight.signed_phase().scale(weight.log_modulus.exp());
                            let spin = sampler.spin_correlations().unwrap();
                            assert_eq!(
                                sampler.spin_structure_factor_z(1).unwrap(),
                                spin.structure_factor[1]
                            );
                            let paired = sampler.exchange_paired_phase();
                            let delta = signed - paired.scale(weight.log_modulus.exp());
                            if delta.abs() > 0.0 {
                                removed += 1;
                                cancelled[0] += delta;
                                cancelled[1] += delta.scale(spin.structure_factor[1]);
                                cancelled[2] += delta.scale(sampler.momentum_histogram(0)[0]);
                            }
                            partition += signed;
                            for index in 0..sites {
                                real_space[index] += signed.scale(spin.real_space[index]);
                                structure_factor[index] +=
                                    signed.scale(spin.structure_factor[index]);
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(removed > 0, particles == 2);
        println!("exchange pairing removed={removed} cancelled={cancelled:?}");
        for sum in cancelled {
            assert!(sum.abs() < 1e-12 * partition.abs());
        }
        let expected = site_spin_correlation_trace(&model, particles as u32);
        let max_error = (0..sites)
            .map(|index| {
                let expected_structure =
                    expected
                        .iter()
                        .enumerate()
                        .fold(C64::default(), |total, (r, &spin)| {
                            total + sampler.kernel().grid().plane_phase(index, r).scale(spin)
                        });
                let real_error = (real_space[index] / partition - C64::real(expected[index])).abs();
                let structure_error =
                    (structure_factor[index] / partition - expected_structure).abs();
                real_error.max(structure_error)
            })
            .fold(0.0, f64::max);
        let uniform = (structure_factor[0] / partition).abs();
        println!("{particles} particles per spin, {slices} slices: max Eq. (23) error {max_error:.3e}, |Szz(0)| {uniform:.3e}");
        assert!(
            max_error < 1e-12,
            "site-basis trace disagrees with Eq. (23)"
        );
        assert!(
            uniform < 1e-12,
            "Szz(0) must vanish at fixed equal populations"
        );
    }
}

/// Exact enumeration of the sampler's state space against the canonical weight.
///
/// This is the decisive test of the *weight*: it sums `|w| phase parity` over
/// every worldline configuration and every closure permutation for a frozen
/// field configuration and compares the result with `N!^2 e_N(T_up) e_N(T_down)`
/// computed from the dense propagators. No Monte Carlo enters, so the tolerance
/// can be tight.
#[test]
fn coupled_weight_enumeration_is_exactly_canonical() {
    for interaction in [0.5, 2.0] {
        let (beta, slices) = (1.0, 2);
        let model = ring_model(interaction, beta, slices);
        let fields: Vec<i8> = (0..slices * SITES)
            .map(|index| if index % 3 == 0 { -1 } else { 1 })
            .collect();
        let mut kernel = ring_kernel(&model);
        kernel.set_fields(&fields).expect("fields");
        let propagators: Vec<Vec<C64>> =
            (0..2).map(|spin| dense_propagator(&kernel, spin)).collect();
        // e_2(T) = ((tr T)^2 - tr T^2) / 2, the canonical two-particle weight.
        let mut expected = C64::real(1.0);
        for propagator in &propagators {
            let trace = dense_trace(propagator, SITES);
            let square = dense_trace_square(propagator, SITES);
            let canonical = (trace * trace - square).scale(0.5);
            // Cross-check against the module's own cycle expansion.
            let sector = canonical_sector_weight(propagator, SITES, PARTICLES).expect("sector");
            let difference = (sector.signed - canonical).abs();
            assert!(
                difference <= 1e-10 * canonical.abs().max(1.0),
                "cycle expansion {difference:.3e} disagrees with the minors"
            );
            expected = expected * canonical;
        }
        // N! configurations per spin share the same unlabelled state.
        let factorial = [1.0, 1.0, 2.0, 6.0][PARTICLES];
        // The unlabelled canonical weight carries 1/N! per spin, so the labelled
        // enumeration needs N!^2 in front of e_2(T_up) e_2(T_down).
        expected = expected.scale(factorial * factorial);

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xE11E);
        let mut sampler = CoupledWorldlineSampler::new(
            ring_kernel(&model),
            PARTICLES,
            FieldUpdate::Fixed,
            &mut rng,
        )
        .expect("sampler");
        let configurations = enumerate_configurations(SITES, slices, PARTICLES);
        let permutations: [Vec<usize>; 2] = [vec![0, 1], vec![1, 0]];
        let mut total = C64::default();
        let mut identity_only = C64::default();
        for up in &configurations {
            for down in &configurations {
                for closure_up in &permutations {
                    for closure_down in &permutations {
                        let image = [
                            closure_up[0],
                            closure_up[1],
                            closure_down[0],
                            closure_down[1],
                        ];
                        let momenta: Vec<Vec<usize>> =
                            up.iter().chain(down.iter()).cloned().collect();
                        sampler
                            .set_configuration(&fields, &momenta, &image)
                            .expect("configuration");
                        let weight: CoupledWeight = sampler.configuration_weight();
                        let value = weight.signed_phase().scale(weight.log_modulus.exp());
                        total += value;
                        if closure_up == &permutations[0] && closure_down == &permutations[0] {
                            identity_only += value;
                        }
                    }
                }
            }
        }
        println!(
            "U = {interaction}: enumerated weight {:?} vs canonical {:?} (relative {:.2e})",
            total,
            expected,
            (total - expected).abs() / expected.abs()
        );
        assert!(
            (total - expected).abs() <= 1e-9 * expected.abs(),
            "enumeration must reproduce the canonical weight: {:?} vs {:?}",
            total,
            expected
        );
        // The shipped sampler keeps the identity closure only. Its target is
        // therefore (tr T_up)^2 (tr T_down)^2, not the antisymmetrised weight.
        let mut identity_expected = C64::real(1.0);
        for propagator in &propagators {
            let trace = dense_trace(propagator, SITES);
            identity_expected = identity_expected * trace * trace;
        }
        // The identity sector sums over labelled particles already: no N! enters.
        println!(
            "  identity closure {:?} vs (tr T)^2 target {:?}: {}x the canonical weight",
            identity_only,
            identity_expected,
            (identity_only.abs() / expected.abs()).round()
        );
        assert!(
            (identity_only - identity_expected).abs() <= 1e-9 * identity_expected.abs(),
            "identity-only closure must reproduce (tr T)^N"
        );
        assert!(
            identity_only.abs() > 1.2 * expected.abs(),
            "the missing transposition sector must be a large effect"
        );
    }
}

/// At `U = 0` the phase is exactly one and the whole reweighting efficiency is
/// the fermionic sector cancellation, which is known in closed form from the
/// free propagator. That makes `average_phase` checkable without any statistics.
#[test]
fn free_kernel_phase_matches_the_free_propagator() {
    for (beta, slices) in [(0.25, 8), (0.5, 8), (2.0, 8)] {
        let model = ring_model(0.0, beta, slices);
        let mut kernel = ring_kernel(&model);
        let fields = vec![1i8; slices * SITES];
        kernel.set_fields(&fields).expect("fields");
        let propagator = dense_propagator(&kernel, 0);
        let mut signed = C64::real(1.0);
        let mut absolute = 1.0;
        for _ in 0..2 {
            let mut trace = 0.0;
            let mut square = 0.0;
            for momentum in 0..SITES {
                let value = propagator[momentum * SITES + momentum].abs();
                trace += value;
                square += value * value;
            }
            signed = signed * C64::real(trace * trace - square);
            absolute *= trace * trace + square;
        }
        let analytic = signed.abs() / absolute;
        // Where `|<s>|` is small, `N_eff = N |<s>|^2` is smaller than one and no
        // comparison of means means anything. The resolution floor of the
        // estimator is quoted explicitly instead of hidden behind a fixed
        // absolute tolerance: for a mean of `+-1` signs the noise floor of
        // `|<mean>|` is `sqrt(2 / (pi N))`.
        let sweeps = if analytic >= 0.05 { 40000 } else { 20000 };
        let noise_floor = (2.0 / (std::f64::consts::PI * sweeps as f64)).sqrt();
        let run = coupled_run(0.0, beta, slices, 200, sweeps, 0x00C0_FFEE, 20);
        let effective = sweeps as f64 / run.amplification;
        println!(
            "beta = {beta}: analytic |<s>| = {analytic:.5}, sampler {:.5} +- {:.5}              (parity {:.5}), N_eff {:.2} of {sweeps}, noise floor {noise_floor:.5}",
            run.phase_efficiency, run.phase_efficiency_error, run.mean_parity, effective
        );
        // At `U = 0` the phase is exactly one, so the whole efficiency is the
        // fermionic sign: the parity average and the phase average coincide.
        assert!(
            (run.phase_efficiency - run.mean_parity.abs()).abs() <= 1e-9,
            "at U = 0 the efficiency is pure parity: {:.6} vs {:.6}",
            run.phase_efficiency,
            run.mean_parity.abs()
        );
        if analytic >= 0.05 {
            // Resolvable regime: the sampler must reproduce the closed form
            // inside its own jackknife error.
            assert!(
                effective > 20.0,
                "beta = {beta}: only {effective:.2} effective configurations,                  the strict comparison would be vacuous"
            );
            assert!(
                (run.phase_efficiency - analytic).abs()
                    <= 3.0 * run.phase_efficiency_error + 0.05 * analytic,
                "average phase {:.5} +- {:.5} must match the free prediction {analytic:.5}",
                run.phase_efficiency,
                run.phase_efficiency_error
            );
        } else {
            // Sign-limited regime: `N_eff < 1`, so the measured modulus is the
            // noise floor, not the analytic value. Say so explicitly and require
            // the sampler to be consistent with the floor rather than to agree
            // with a number it cannot resolve.
            println!(
                "  beta = {beta} is sign limited: N_eff {effective:.3} < 1, measured \
                 |<s>| {:.5} sits at the {noise_floor:.5} noise floor of {analytic:.5}",
                run.phase_efficiency
            );
            assert!(
                effective < 5.0,
                "beta = {beta}: the row must be explicitly sign limited"
            );
            assert!(
                run.phase_efficiency < 4.0 * noise_floor,
                "a sign-limited row must not report more than noise: {:.5} vs floor {noise_floor:.5}",
                run.phase_efficiency
            );
        }
    }
}

/// The sampler is exact: at moderate `beta`, where the cancellation is still
/// affordable, it reproduces the exact canonical `n_k` and kinetic energy.
///
/// The guard on the amplification is what makes the word "validated" mean
/// something: a point is only compared when the reweighting keeps at least a few
/// per cent of the sample, otherwise the error bar swallows the physics and the
/// test would be vacuous.
#[test]
fn coupled_sampler_reproduces_the_exact_canonical_ensemble() {
    let (beta, slices) = (0.25, 8);
    for interaction in [0.0, 0.5, 1.0] {
        let reference = ed_reference(interaction, beta);
        let run = coupled_run(interaction, beta, slices, 300, 40000, 0x00C0_FFEE, 20);
        println!(
            "U = {interaction}, beta = {beta}: |<s>| {:.4}, phase {:?}, amplification {:.0}, \
             N_eff {:.0} of 40000, field acceptance {:.3}, permutation acceptance {:.3}",
            run.phase_efficiency,
            run.phase,
            run.amplification,
            40000.0 / run.amplification,
            run.field_acceptance,
            run.permutation_acceptance
        );
        assert!(
            run.amplification <= 3000.0,
            "the validation point must keep a usable sample: amplification {:.0}",
            run.amplification
        );
        for momentum in 0..SITES {
            let estimate = run.momentum_occupation[momentum];
            let exact = reference.momentum_occupation[momentum];
            println!(
                "  n_{momentum}: sampler {:.4} +- {:.4}, exact {:.4}, z = {:+.2} \
                 (modulus-only {:.4})",
                estimate.mean,
                estimate.error,
                exact,
                estimate.z(exact),
                run.modulus_momentum_occupation[momentum]
            );
            assert!(
                (estimate.mean - exact).abs() <= 3.0 * estimate.error + 0.02,
                "n_{momentum} = {:.4} +- {:.4} must match {exact:.4}",
                estimate.mean,
                estimate.error
            );
        }
        let exact_kinetic = reference.energy - interaction * (reference.double_occupancy - 0.25);
        println!(
            "  K/site: sampler {:.4} +- {:.4}, exact {:.4}, z = {:+.2}",
            run.kinetic.mean,
            run.kinetic.error,
            exact_kinetic,
            run.kinetic.z(exact_kinetic)
        );
        assert!(
            (run.kinetic.mean - exact_kinetic).abs() <= 3.0 * run.kinetic.error + 0.02,
            "kinetic energy must match: {:.4} +- {:.4} vs {exact_kinetic:.4}",
            run.kinetic.mean,
            run.kinetic.error
        );
        assert!(
            run.log_modulus.is_finite(),
            "the modulus weight must stay finite"
        );
        // The modulus chain alone is *not* the physical distribution: dropping
        // the sign and phase biases every occupation.
        let bias = (0..SITES)
            .map(|momentum| {
                (run.modulus_momentum_occupation[momentum]
                    - reference.momentum_occupation[momentum])
                    .abs()
            })
            .fold(0.0, f64::max);
        println!("  modulus-only bias {bias:.4}");
        // The modulus chain is sign free, so its own noise is tiny; a bias this
        // large is the sign/phase, not statistics.
        assert!(
            bias > 0.05,
            "reweighting must matter: {bias:.4} occupation numbers"
        );
    }
}

/// The FFT kernel *is* the dense slice matrix in real space.
///
/// The kernel is only worth anything if `T_{l,sigma}` transformed back to real
/// space reproduces `HubbardModel::slice_matrix` — that is the object the
/// committed DQMC multiplies. The comparison is done at the same `(beta,
/// slices)` so the two discretizations are identical, and it is the regression
/// that keeps the FFT path honest: the plane-wave kernel is Hermitian but not
/// real, so a sign or an ordering slip in the transform is not visible from the
/// kernel alone.
#[test]
fn fft_kernel_matches_the_dense_determinant_element() {
    let mut worst = 0.0f64;
    for interaction in [0.0, 1.0, 2.0] {
        for slices in [2usize, 8] {
            let beta = 2.0;
            let model = ring_model(interaction, beta, slices);
            let mut kernel = ring_kernel(&model);
            let fields: Vec<i8> = (0..slices * SITES)
                .map(|index| ((index * 37 + 11) % 5) as i8 - 2)
                .collect();
            kernel.set_fields(&fields).expect("fields");
            for slice in 0..slices {
                for spin in 0..2 {
                    // `HubbardModel::slice_matrix` takes sigma = +1 for up, -1
                    // for down, while the kernel uses a 0/1 spin index.
                    let sigma = if spin == 0 { 1.0 } else { -1.0 };
                    let dense = model.slice_matrix(sigma, slice, &fields);
                    let transformed = kernel.real_space_matrix(slice, spin);
                    for row in 0..SITES {
                        for column in 0..SITES {
                            let difference =
                                (transformed[row * SITES + column] - dense[(row, column)]).abs();
                            worst = worst.max(difference);
                            assert!(
                                difference <= 1e-9,
                                "U = {interaction}, L = {slices}, slice {slice}, spin {spin}, \
                                 [{row}, {column}]: FFT {:.12} vs dense {:.12}",
                                transformed[row * SITES + column],
                                dense[(row, column)]
                            );
                        }
                    }
                }
            }
        }
    }
    println!("worst FFT-vs-dense element deviation {worst:.3e}");
    assert!(worst <= 1e-9, "kernel regression: {worst:.3e}");
}

/// The sampler's configuration stays inside its sector.
///
/// Two labelled particles per spin, each worldline a closed loop with a
/// permutation closure: that is the canonical `N = 2` sector of the four-site
/// ring, so the density is exactly `2 * N / V` for every configuration and no
/// observability test can hide a leaked particle. The modulus chain is also
/// checked to stay finite (the weight floor is what keeps `ln` bounded).
#[test]
fn coupled_configuration_stays_in_the_canonical_sector() {
    let model = ring_model(1.0, 2.0, 8);
    let kernel = ring_kernel(&model);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5EED);
    let mut sampler =
        CoupledWorldlineSampler::new(kernel, PARTICLES, FieldUpdate::Metropolis, &mut rng)
            .expect("sampler");
    for _ in 0..200 {
        let report = sampler.sweep(&mut rng);
        assert!(report.field_accepted <= report.field_proposed);
        assert!(report.permutation_accepted <= report.permutation_proposed);
        assert!(report.shift_accepted <= report.shift_proposed);
        for spin in 0..2 {
            let histogram = sampler.momentum_histogram(spin);
            let total: f64 = histogram.iter().sum();
            assert!(
                (total - PARTICLES as f64).abs() <= 1e-12,
                "spin {spin} carries {total} worldlines, expected {PARTICLES}"
            );
            for momentum in &histogram {
                assert!(*momentum >= 0.0 && momentum.is_finite());
            }
            for particle in 0..PARTICLES {
                let path = sampler.momenta(spin)[particle].clone();
                assert_eq!(path.len(), 8, "one momentum per slice");
                for momentum in &path {
                    assert!(*momentum < SITES, "momentum {momentum} out of range");
                }
            }
            let image = sampler.image(spin);
            let mut seen = [false; PARTICLES];
            for target in image {
                assert!(!seen[*target], "the closure must be a permutation");
                seen[*target] = true;
            }
            assert!(seen.iter().all(|hit| *hit));
        }
        // 2 up + 2 down on 4 sites.
        let density = 2.0 * PARTICLES as f64 / SITES as f64;
        assert!((density - 1.0).abs() <= 1e-12);
        let weight = sampler.configuration_weight();
        assert!(weight.log_modulus.is_finite());
        assert!(weight.parity.abs() == 1.0);
        assert!(weight.signed_phase().abs() <= 1.0 + 1e-12);
    }
}

/// The reweighting efficiency as a function of `(U, beta)`, and with it the
/// boundary where the coupled sampler stops being usable.
///
/// `|<s>|` is the fraction of configurations that survive the sign and phase
/// cancellation, so `N_eff = N |<s>|^2` and the variance amplification is
/// `1/|<s>|^2`. The table is the applicability boundary demanded by the task:
/// below `|<s>| ~ 0.05` a run needs more than `400 |O|` sweeps per unit of
/// statistical error and the sampler cannot resolve the physics on this lattice.
#[test]
fn phase_efficiency_marks_the_low_temperature_boundary() {
    let mut table = Vec::new();
    // dt = 0.25 on every row, so the rows differ only in beta and U.
    for (interaction, beta, slices) in [
        (0.5, 0.25, 8),
        (0.5, 0.5, 8),
        (0.5, 1.0, 8),
        (0.5, 2.0, 8),
        (0.5, 4.0, 16),
        (1.0, 0.25, 8),
        (1.0, 0.5, 8),
        (1.0, 1.0, 8),
        (1.0, 2.0, 8),
        (1.0, 4.0, 16),
        (2.0, 0.25, 8),
        (2.0, 0.5, 8),
        (2.0, 1.0, 8),
        (2.0, 2.0, 8),
    ] {
        let sweeps = 4000usize;
        let run = coupled_run(interaction, beta, slices, 200, sweeps, 0x00C0_FFEE, 20);
        println!(
            "U = {interaction}, beta = {beta}, L = {slices}: |<s>| = {:.4} (parity {:.4}), \
             N_eff = {:.1} of {sweeps}, amplification {:.0}",
            run.phase_efficiency,
            run.mean_parity,
            sweeps as f64 / run.amplification,
            run.amplification
        );
        table.push((
            interaction,
            beta,
            run.phase_efficiency,
            run.amplification,
            run,
        ));
    }
    let lookup = |interaction: f64, beta: f64| {
        table
            .iter()
            .find(|(u, b, _, _, _)| *u == interaction && *b == beta)
            .map(|(_, _, efficiency, amplification, _)| (*efficiency, *amplification))
            .expect("tabulated point")
    };
    for (_, _, efficiency, _, _) in &table {
        assert!(
            *efficiency > 0.0 && *efficiency <= 1.0,
            "the efficiency is a modulus fraction"
        );
    }
    let (warm, warm_amplification) = lookup(0.5, 0.25);
    let (cold, cold_amplification) = lookup(0.5, 2.0);
    assert!(
        warm > 0.05,
        "the warm point must still be usable: {warm:.4}"
    );
    assert!(
        cold < 0.05,
        "the beta = 2 point must be sign limited: {cold:.4}"
    );
    assert!(
        cold_amplification > 1000.0,
        "the variance amplification at beta = 2 must be explicit: {cold_amplification:.0}"
    );
    assert!(
        cold_amplification > 10.0 * warm_amplification,
        "the amplification must degrade with beta: {warm_amplification:.0} -> {cold_amplification:.0}"
    );
    // At fixed beta the efficiency falls with the coupling, monotonically.
    let weak = lookup(0.5, 0.25).0;
    let middle = lookup(1.0, 0.25).0;
    let strong = lookup(2.0, 0.25).0;
    println!(
        "coupling trend at beta = 0.25: |<s>| = {weak:.4} (U = 0.5), {middle:.4} (U = 1), \
         {strong:.4} (U = 2)"
    );
    assert!(
        weak > middle && middle > strong,
        "efficiency must fall with U at fixed beta: {weak:.4} {middle:.4} {strong:.4}"
    );
    // At fixed weak/moderate coupling it also falls with beta. At U = 2 the trend
    // reverses slightly: field scattering spreads the worldlines over momenta and
    // partially undoes the free-propagator cancellation, so the minimum of the
    // whole table sits at weak coupling and low temperature (see the U = 0 row of
    // `free_kernel_phase_matches_the_free_propagator`).
    for interaction in [0.5, 1.0] {
        let (warm, _) = lookup(interaction, 0.25);
        let (cold, _) = lookup(interaction, 2.0);
        assert!(
            cold < warm,
            "efficiency must fall with beta at U = {interaction}: {warm:.4} -> {cold:.4}"
        );
    }
    let (low_u, high_u) = (lookup(2.0, 0.5).0, lookup(2.0, 2.0).0);
    println!(
        "non-monotone corner: at U = 2 the efficiency rises from {low_u:.4} at beta = 0.5 to \
         {high_u:.4} at beta = 2"
    );
    // Every low-temperature row is sign limited, and the error bars are larger
    // than the physics they would have to resolve.
    for (interaction, beta, _, _, run) in &table {
        if *beta < 1.0 {
            continue;
        }
        assert!(
            lookup(*interaction, *beta).0 < 0.05,
            "every beta >= 1 row must be sign limited"
        );
        let reference = ed_reference(*interaction, *beta);
        let widest = run
            .momentum_occupation
            .iter()
            .map(|estimate| estimate.error)
            .fold(0.0, f64::max);
        let spread = reference
            .momentum_occupation
            .iter()
            .fold(0.0f64, |accumulator, value| accumulator.max(*value))
            - reference
                .momentum_occupation
                .iter()
                .fold(f64::INFINITY, |accumulator, value| accumulator.min(*value));
        println!(
            "  U = {interaction}, beta = {beta}: widest n_k error {widest:.3} against a \
             physical spread of {spread:.3}"
        );
        assert!(
            widest > 0.1,
            "the low-temperature error bar must be visibly unusable: {widest:.3}"
        );
    }
}

// ---------------------------------------------------------------------------
// F3-W1: measured phase-loss scaling and the quantitative window
// ---------------------------------------------------------------------------

/// Average phase of the coupled sampler on a periodic ring of `sites` sites.
fn coupled_phase(
    sites: usize,
    interaction: f64,
    beta: f64,
    slices: usize,
    thermalisation: usize,
    sweeps: usize,
    seed: u64,
) -> (C64, f64) {
    let model = HubbardModel::new(
        CsrGraph::chain(sites, true).expect("ring graph"),
        1.0,
        interaction,
        0.0,
        beta,
        slices,
    )
    .expect("valid model");
    let grid = MomentumGrid::chain(sites).expect("momentum grid");
    let kernel = FourierKernel::from_hubbard(&model, grid).expect("kernel reproduces the model");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = CoupledWorldlineSampler::new(kernel, 2, FieldUpdate::Metropolis, &mut rng)
        .expect("sampler");
    for _ in 0..thermalisation {
        sampler.sweep(&mut rng);
    }
    let mut real_parts = Vec::new();
    let mut imaginary_parts = Vec::new();
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
        let phase = sampler.configuration_weight().signed_phase();
        real_parts.push(phase.re);
        imaginary_parts.push(phase.im);
    }
    let error = block_estimate(&real_parts, 20).error + block_estimate(&imaginary_parts, 20).error;
    (sampler.average_phase(), error)
}

/// Measured phase loss of the coupled sampler, and the window it allows.
///
/// The table below is the measurement this test reproduces (200 thermalisation
/// sweeps, 3000 sweeps, seed `0x9A17`, four time slices, two particles per
/// spin, `|<s>|` with its block error):
///
/// ```text
/// sites beta  U    |<s>|            ln|<s>|  amplification  N_3sigma
///    4  0.25  0.5  1.5863e-1 +- 2.8e-2  -1.841   4.0e1          3.6e2
///    4  0.25  1    1.0003e-1 +- 2.7e-2  -2.302   1.0e2          9.0e2
///    4  0.25  2    2.8382e-2 +- 2.4e-2  -3.562   1.2e3          1.1e4
///    4  0.5   0.5  7.3764e-2 +- 2.1e-2  -2.607   1.8e2          1.7e3
///    4  0.5   1    4.0478e-2 +- 2.7e-2  -3.207   6.1e2          5.5e3
///    4  0.5   2    2.2626e-2 +- 2.1e-2  -3.789   2.0e3          1.8e4
///    6  0.25  0.5  2.5346e-1 +- 2.6e-2  -1.373   1.6e1          1.4e2
///    6  0.25  1    1.2105e-1 +- 2.2e-2  -2.112   6.8e1          6.1e2
///    6  0.25  2    4.3011e-2 +- 2.9e-2  -3.146   5.4e2          4.9e3
///    6  0.5   0.5  1.0681e-1 +- 3.0e-2  -2.237   8.8e1          7.9e2
///    6  0.5   1    3.5738e-2 +- 2.0e-2  -3.332   7.8e2          7.0e3
///    6  0.5   2    2.1011e-3 +- 2.4e-2  -6.165   2.3e5          2.0e6
/// ```
///
/// Fitted lower envelope: `1/|<s>|^2 >= 60 sqrt(beta) U^2`, i.e.
/// `ln|<s>| <= -0.5 ln(60 sqrt(beta) U^2)`, with the smallest measured margin a
/// factor 2.1 (at `sites = 6, beta = 0.25, U = 0.5`). This is the quantitative
/// boundary F3-W1 asks for: there is no stabilisation to add (see
/// `phase_amplification`), so the reachable window is set by the cost formula
/// `N = 9 / |<s>|^2`, and a 1 % answer at `U/t = 2`, `beta = 0.5` already costs
/// `100 * 9 * 2.3e5 ~ 2e8` sweeps.
#[test]
fn phase_loss_scaling_bounds_the_coupled_sampler_window() {
    let thermalisation = 200;
    let sweeps = 3_000;
    for &sites in &[4usize, 6] {
        for &beta in &[0.25f64, 0.5] {
            let mut weak = 0.0;
            for &interaction in &[0.5f64, 1.0, 2.0] {
                let (phase, error) =
                    coupled_phase(sites, interaction, beta, 4, thermalisation, sweeps, 0x9A17);
                let modulus = phase.abs();
                let amplification = phase_amplification(modulus);
                let three_sigma = samples_for_three_sigma(modulus);
                println!(
                    "sites {sites} beta {beta} U {interaction}: |<s>| {modulus:.4e} +- {error:.1e}, \
                     ln|<s>| {:.3}, amplification {amplification:.1e}, N_3sigma {three_sigma:.1e}",
                    modulus.ln()
                );
                // A phase average never exceeds the modulus bound, and the cost
                // formula is exactly the amplification times sigma^2.
                assert!(
                    modulus <= 1.0 + 1e-12,
                    "sites {sites} beta {beta} U {interaction}"
                );
                assert!((three_sigma - 9.0 * amplification).abs() <= 1e-9 * three_sigma.max(1.0));
                // Measured lower envelope: the amplification grows at least like
                // sqrt(beta) U^2 over the window this sampler can reach.
                assert!(
                    amplification >= 60.0 * beta.sqrt() * interaction * interaction,
                    "sites {sites} beta {beta} U {interaction}: amplification {amplification:.3e}"
                );
                if interaction == 0.5 {
                    weak = amplification;
                } else if interaction == 2.0 {
                    // Stronger coupling always costs more.
                    assert!(
                        amplification > weak,
                        "sites {sites} beta {beta}: {amplification:.3e} vs {weak:.3e}"
                    );
                }
            }
        }
    }
}
// ---------------------------------------------------------------------------
// Kong (2025) Eq. (14): local-link Metropolis moves
// ---------------------------------------------------------------------------

/// Exact conditional distribution of the outgoing momentum of one link with the
/// two neighbouring links held fixed:
/// `w(k) = |T_{l-1}(k, k_{l-1})| |T_l(k_{l+1}, k)|`.
///
/// Eq. (14) is the ratio of this weight at two momenta. A link move is exact
/// only *given* its neighbours, because the neighbours are themselves
/// distributed, so that conditional -- not a full marginal -- is the target a
/// unit test can compare against.
fn link_conditional(
    kernel: &FourierKernel,
    spin: usize,
    slice: usize,
    previous: usize,
    next: usize,
) -> Vec<f64> {
    let before = (slice + kernel.slices() - 1) % kernel.slices();
    let mut weights: Vec<f64> = (0..kernel.site_count())
        .map(|momentum| {
            kernel.element(before, spin, momentum, previous).abs()
                * kernel.element(slice, spin, next, momentum).abs()
        })
        .collect();
    let total: f64 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= total;
    }
    weights
}

#[test]
fn local_link_ratio_reproduces_kong_eq14() {
    let mut kernel = ring_kernel(&ring_model(3.0, 2.0, 8));
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x1_4);
    // A uniform field makes `What(q)` vanish for `q != 0` on any translation
    // invariant point, which would make every link element identically zero.
    let fields: Vec<i8> = (0..kernel.slices() * SITES)
        .map(|_| if rng.random::<bool>() { 1 } else { -1 })
        .collect();
    kernel.set_fields(&fields).expect("fields");
    let slices = kernel.slices();
    for _ in 0..512 {
        let spin = if rng.random::<bool>() { 0 } else { 1 };
        let slice = rng.random_range(0..slices);
        let before = (slice + slices - 1) % slices;
        let previous = rng.random_range(0..SITES);
        let next = rng.random_range(0..SITES);
        let momentum = rng.random_range(0..SITES);
        let proposed = rng.random_range(0..SITES);
        let ratio = kernel.local_link_ratio(spin, slice, previous, next, momentum, proposed);
        // Eq. (14) verbatim: the kinetic prefactor times the ratio of the two
        // neighbouring kernels. `What` is unnormalised there and the `1/V` of
        // Eq. (12) cancels between numerator and denominator, while
        // `D(k')^2 / D(k)^2` is exactly `exp[-dt (eps_{k'} - eps_k)]`.
        let dispersion = |k: usize| {
            kernel
                .grid()
                .dispersion(k, kernel.hopping(), kernel.chemical_potential())
        };
        let kinetic = (-kernel.delta_tau() * (dispersion(proposed) - dispersion(momentum))).exp();
        let incoming = |k: usize| {
            kernel.potential_transform(before, spin)[kernel.grid().difference(k, previous)]
        };
        let outgoing =
            |k: usize| kernel.potential_transform(slice, spin)[kernel.grid().difference(next, k)];
        let expected = C64::real(kinetic) * incoming(proposed) * outgoing(proposed)
            / (incoming(momentum) * outgoing(momentum));
        assert!(
            (ratio - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "spin {spin} slice {slice} k {momentum} -> {proposed}: {ratio:?} vs {expected:?}"
        );
        // The same statement one level down: `R` is the ratio of the two
        // products of transfer elements, i.e. of the joint measure. The ratio
        // is complex -- `What(-q) = conj(What(q))` only fixes the moduli, not
        // the four phases -- which is why the modulus-target samplers accept on
        // `|R|` and why Eq. (14) cannot be read as a real Boltzmann ratio in
        // this basis.
        let joint = kernel.element(before, spin, proposed, previous)
            * kernel.element(slice, spin, next, proposed)
            / (kernel.element(before, spin, momentum, previous)
                * kernel.element(slice, spin, next, momentum));
        assert!(
            (joint - ratio).abs() <= 1e-12 * joint.abs().max(1.0),
            "joint ratio {joint:?} vs {ratio:?}"
        );
    }
}

#[test]
fn local_link_move_is_exact_given_its_neighbours() {
    // Five sites, not the four-site ring: on four sites the auxiliary field is
    // two-valued, a pattern with `s_r = s_{r+2}` annihilates `What(q = pi)`
    // exactly and the link weights acquire exact zeros, so a weight-ratio test
    // would divide by zero by construction.
    let mut kernel = enumeration_kernel();
    let sites = kernel.site_count();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x0e_14);
    let fields: Vec<i8> = (0..kernel.slices() * sites)
        .map(|_| if rng.random::<bool>() { 1 } else { -1 })
        .collect();
    kernel.set_fields(&fields).expect("fields");
    for sample in 0..6 {
        let spin = sample % SPINS;
        let slice = (sample * 3) % kernel.slices();
        let previous = (sample * 5 + 1) % sites;
        let next = (sample * 7 + 2) % sites;
        let exact = link_conditional(&kernel, spin, slice, previous, next);
        // Detailed balance as an identity on the acceptance ratio: for every
        // pair of momenta the Metropolis ratio has to be the ratio of the exact
        // conditionals of `link_conditional`.
        for momentum in 0..sites {
            // A vanishing source weight is not a state the chain can sit on, so
            // detailed balance says nothing about it.
            if exact[momentum] <= 1e-14 {
                continue;
            }
            for proposed in 0..sites {
                let ratio =
                    kernel.local_link_ratio(spin, slice, previous, next, momentum, proposed);
                let forward = exact[proposed] / exact[momentum];
                assert!(
                    (ratio.abs() - forward).abs() <= 1e-9 * forward.max(1.0),
                    "spin {spin} k {momentum} -> {proposed}: |R| {:.15} vs {forward:.15}",
                    ratio.abs()
                );
            }
        }
        // Run the move itself and histogram the momentum it leaves behind.
        let mut counts = vec![0.0f64; sites];
        for _ in 0..1200 {
            let mut momentum = rng.random_range(0..sites);
            for _ in 0..24 {
                let movement =
                    kernel.sample_local_link(spin, slice, previous, next, momentum, &mut rng);
                if movement.accepted {
                    momentum = movement.proposed;
                }
            }
            counts[momentum] += 1.0;
        }
        let total: f64 = counts.iter().sum();
        let distance: f64 = (0..sites)
            .map(|k| (counts[k] / total - exact[k]).abs())
            .sum::<f64>()
            * 0.5;
        assert!(
            distance < 0.05,
            "sample {sample}: total variation {distance:.4} from {exact:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Kong (2025) Eq. (18): exact auxiliary-field Gibbs steps
// ---------------------------------------------------------------------------

/// Reference grid for the exact-distribution tests: five momenta, two slices,
/// one particle per spin, `U = 2`, `beta t = 1`.
///
/// Five sites rather than four on purpose: on the four-site ring the field is
/// two-valued, so `s_r = s_{r+2}` makes `What(q = pi)` vanish *exactly* and the
/// model acquires configurations of measure zero. Five sites have irrational
/// plane-wave phases, so no field pattern annihilates a transform component.
///
/// Here the auxiliary-field sum has `2^10 = 1024` terms and the worldline sum
/// `(5^2)^2 = 625` terms, i.e. 640000 products of four kernel elements -- small
/// enough to enumerate inside a debug test, which turns "the Gibbs step is
/// exact" into a comparison against the exact distribution instead of a
/// comparison of two Monte Carlo chains.
const ENUM_SLICES: usize = 2;
const ENUM_SITES: usize = 5;
const ENUM_POINTS: usize = ENUM_SLICES * ENUM_SITES;
const ENUM_PARTICLES: usize = 1;

/// Mirror of the kernel's `WEIGHT_FLOOR`: [`CoupledWorldlineSampler`] clamps
/// every link modulus from below, and the enumeration has to use the same
/// convention to agree with `log_modulus` bit for bit.
const ENUM_WEIGHT_FLOOR: f64 = 1e-300;

fn enumeration_kernel() -> FourierKernel {
    let model = HubbardModel::new(
        CsrGraph::chain(ENUM_SITES, true).expect("enumeration ring"),
        1.0,
        2.0,
        0.0,
        1.0,
        ENUM_SLICES,
    )
    .expect("enumeration model");
    FourierKernel::from_hubbard(
        &model,
        MomentumGrid::chain(ENUM_SITES).expect("momentum grid"),
    )
    .expect("enumeration kernel")
}

fn field_patterns() -> Vec<[i8; ENUM_POINTS]> {
    (0..1usize << ENUM_POINTS)
        .map(|code| {
            let mut pattern = [1i8; ENUM_POINTS];
            for (point, value) in pattern.iter_mut().enumerate() {
                *value = if code & (1 << point) == 0 { -1 } else { 1 };
            }
            pattern
        })
        .collect()
}

fn worldline_patterns() -> Vec<[[usize; ENUM_SLICES]; SPINS]> {
    let per_spin = ENUM_SITES.pow(ENUM_SLICES as u32);
    (0..per_spin * per_spin)
        .map(|code| {
            let mut pattern = [[0usize; ENUM_SLICES]; SPINS];
            for (spin, line) in pattern.iter_mut().enumerate() {
                let mut rest = (code / per_spin.pow(spin as u32)) % per_spin;
                for momentum in line.iter_mut() {
                    *momentum = rest % ENUM_SITES;
                    rest /= ENUM_SITES;
                }
            }
            pattern
        })
        .collect()
}

fn random_pattern(rng: &mut impl rand::Rng) -> [i8; ENUM_POINTS] {
    let mut pattern = [1i8; ENUM_POINTS];
    for value in &mut pattern {
        *value = if rng.random::<bool>() { 1 } else { -1 };
    }
    pattern
}

/// `|w|` of one canonical configuration: each worldline closes on itself, so
/// the product runs over `ENUM_SLICES` links per spin.
fn closed_weight(kernel: &FourierKernel, worldline: &[[usize; ENUM_SLICES]; SPINS]) -> f64 {
    let mut weight = 1.0;
    for (spin, line) in worldline.iter().enumerate() {
        for (slice, momentum) in line.iter().enumerate() {
            let next = (slice + 1) % ENUM_SLICES;
            weight *= kernel
                .modulus_element(slice, spin, line[next], *momentum)
                .max(ENUM_WEIGHT_FLOOR);
        }
    }
    weight
}

/// Exact marginal weight of every field pattern, summed over worldlines. The
/// returned vector is in `field_patterns()` order.
fn exact_field_weights(kernel: &mut FourierKernel) -> Vec<f64> {
    let worldlines = worldline_patterns();
    field_patterns()
        .into_iter()
        .map(|pattern| {
            kernel.set_fields(&pattern).expect("field pattern");
            worldlines
                .iter()
                .map(|worldline| closed_weight(kernel, worldline))
                .sum()
        })
        .collect()
}

/// Exact `P(s_point = +1 | other fields, worldline)` by enumerating the two
/// values of the single field the Gibbs step touches.
fn exact_conditional_given_rest(
    kernel: &mut FourierKernel,
    worldline: &[[usize; ENUM_SLICES]; SPINS],
    pattern: &[i8; ENUM_POINTS],
    point: usize,
) -> f64 {
    let mut candidate = *pattern;
    let mut weights = [0.0f64; 2];
    for (index, value) in [-1i8, 1].into_iter().enumerate() {
        candidate[point] = value;
        kernel.set_fields(&candidate).expect("conditional pattern");
        weights[index] = closed_weight(kernel, worldline);
    }
    weights[1] / (weights[1] + weights[0])
}

#[test]
fn gibbs_field_conditional_is_exact_given_the_rest() {
    let mut kernel = enumeration_kernel();
    let worldlines = worldline_patterns();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x18);
    for base in 0..3 {
        let pattern = random_pattern(&mut rng);
        for point in 0..ENUM_POINTS {
            let slice = point / ENUM_SITES;
            let site = point % ENUM_SITES;
            for (index, worldline) in worldlines.iter().enumerate() {
                let exact = exact_conditional_given_rest(&mut kernel, worldline, &pattern, point);
                let links: Vec<(usize, usize, usize)> = (0..SPINS)
                    .map(|spin| {
                        (
                            spin,
                            worldline[spin][(slice + 1) % ENUM_SLICES],
                            worldline[spin][slice],
                        )
                    })
                    .collect();
                // The conditional must not depend on the *current* value of the
                // field it replaces: Eq. (18) is a function of the imbalance
                // alone, and the momentum-basis form removes the current
                // contribution (`What - W(r) e^{iqr}`) before adding either
                // candidate.
                for current in [-1i8, 1] {
                    let mut trial = pattern;
                    trial[point] = current;
                    kernel.set_fields(&trial).expect("trial fields");
                    let probability = kernel.field_gibbs_probability(slice, site, &links);
                    assert!(
                        (probability - exact).abs() <= 1e-10,
                        "base {base} point {point} worldline {index} s = {current}: \
                         {probability:.12} vs {exact:.12}"
                    );
                }
            }
        }
    }
}

#[test]
fn gibbs_and_metropolis_reproduce_the_exact_two_slice_distribution() {
    let mut reference = enumeration_kernel();
    let patterns = field_patterns();
    let weights = exact_field_weights(&mut reference);
    let total: f64 = weights.iter().sum();
    let exact_magnetisation: f64 = patterns
        .iter()
        .zip(&weights)
        .map(|(pattern, weight)| {
            weight * pattern.iter().map(|&value| f64::from(value)).sum::<f64>() / ENUM_POINTS as f64
        })
        .sum::<f64>()
        / total;
    let exact_point: f64 = patterns
        .iter()
        .zip(&weights)
        .filter(|(pattern, _)| pattern[0] > 0)
        .map(|(_, weight)| weight)
        .sum::<f64>()
        / total;
    let mut exact_shape = vec![0.0f64; ENUM_POINTS + 1];
    for (pattern, weight) in patterns.iter().zip(&weights) {
        let positives = pattern.iter().filter(|value| **value > 0).count();
        exact_shape[positives] += weight / total;
    }
    println!(
        "exact two-slice reference: <m> {exact_magnetisation:.6}, P(s_00 = +1) {exact_point:.6}"
    );

    for gibbs in [false, true] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(if gibbs { 0x18b } else { 0x18a });
        let mut sampler = CoupledWorldlineSampler::new(
            enumeration_kernel(),
            ENUM_PARTICLES,
            if gibbs {
                FieldUpdate::Gibbs
            } else {
                FieldUpdate::Metropolis
            },
            &mut rng,
        )
        .expect("sampler");
        // The enumerated measure has to be the sampler's measure, otherwise the
        // comparison below would be vacuous: check the sampler's own log weight
        // against `closed_weight` on its initial state.
        let mut pattern = [1i8; ENUM_POINTS];
        pattern.copy_from_slice(sampler.fields());
        let mut reference_kernel = enumeration_kernel();
        reference_kernel
            .set_fields(&pattern)
            .expect("initial fields");
        let worldline: [[usize; ENUM_SLICES]; SPINS] = [
            [sampler.momenta(0)[0][0], sampler.momenta(0)[0][1]],
            [sampler.momenta(1)[0][0], sampler.momenta(1)[0][1]],
        ];
        let enumerated = closed_weight(&reference_kernel, &worldline).ln();
        assert!(
            (sampler.log_modulus() - enumerated).abs() <= 1e-10,
            "sampler weight {} vs enumerated {enumerated}",
            sampler.log_modulus()
        );
        for _ in 0..400 {
            sampler.sweep(&mut rng);
        }
        let sweeps = 20000;
        let mut magnetisation = Vec::with_capacity(sweeps);
        let mut point = Vec::with_capacity(sweeps);
        let mut shape = [0.0f64; ENUM_POINTS + 1];
        let mut flips = 0.0f64;
        let mut proposals = 0.0f64;
        for _ in 0..sweeps {
            let report = sampler.sweep(&mut rng);
            flips += report.field_accepted as f64;
            proposals += report.field_proposed as f64;
            let fields = sampler.fields();
            magnetisation.push(
                fields.iter().map(|&value| f64::from(value)).sum::<f64>() / ENUM_POINTS as f64,
            );
            point.push(if fields[0] > 0 { 1.0 } else { 0.0 });
            shape[fields.iter().filter(|value| **value > 0).count()] += 1.0;
        }
        let magnetisation_estimate = block_estimate(&magnetisation, 30);
        let point_estimate = block_estimate(&point, 30);
        let total: f64 = shape.iter().sum();
        let distance: f64 = shape
            .iter()
            .zip(&exact_shape)
            .map(|(sampled, exact)| (sampled / total - exact).abs())
            .sum::<f64>()
            * 0.5;
        println!(
            "{}: <m> {:.6} +- {:.6} (z {:+.2}), P(s_00=+1) {:.6} +- {:.6} (z {:+.2}), \
             field flips {:.3}, magnetisation TV {distance:.4}",
            if gibbs { "Gibbs" } else { "Metropolis" },
            magnetisation_estimate.mean,
            magnetisation_estimate.error,
            magnetisation_estimate.z(exact_magnetisation),
            point_estimate.mean,
            point_estimate.error,
            point_estimate.z(exact_point),
            flips / proposals.max(1.0),
        );
        assert!(
            magnetisation_estimate.z(exact_magnetisation).abs() < 4.0,
            "magnetisation z {:.3}",
            magnetisation_estimate.z(exact_magnetisation)
        );
        assert!(
            point_estimate.z(exact_point).abs() < 4.0,
            "point z {:.3}",
            point_estimate.z(exact_point)
        );
        assert!(distance < 0.1, "magnetisation shape TV {distance:.4}");
    }
}

/// Integrated autocorrelation time of a scalar series, truncated at the first
/// non-positive correlation (window a quarter of the chain).
fn integrated_autocorrelation(series: &[f64]) -> f64 {
    let count = series.len() as f64;
    let mean = series.iter().sum::<f64>() / count;
    let variance = series
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / count;
    if variance <= f64::MIN_POSITIVE {
        return 0.5;
    }
    let mut tau = 0.5;
    for lag in 1..series.len() / 4 {
        let covariance: f64 = (0..series.len() - lag)
            .map(|index| (series[index] - mean) * (series[index + lag] - mean))
            .sum::<f64>()
            / (series.len() - lag) as f64;
        let correlation = covariance / variance;
        if correlation <= 0.0 {
            break;
        }
        tau += correlation;
    }
    tau
}

/// Unweighted and staggered auxiliary-field magnetisation, averaged over the
/// slices: `(1/LN) sum_{r l} s` and `(1/LN) sum_{r l} (-1)^r s`.
fn field_moments(fields: &[i8], slices: usize) -> (f64, f64) {
    let mut uniform = 0.0;
    let mut staggered = 0.0;
    for slice in 0..slices {
        for site in 0..SITES {
            let value = f64::from(fields[slice * SITES + site]);
            uniform += value;
            staggered += if site % 2 == 0 { value } else { -value };
        }
    }
    let count = (slices * SITES) as f64;
    (uniform / count, staggered / count)
}

#[test]
fn gibbs_and_metropolis_field_sweeps_agree_on_the_same_target() {
    let interaction = 8.0;
    let beta = 8.0;
    let slices = 16;
    let sweeps = 4000;
    let mut results = Vec::new();
    for gibbs in [false, true] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(if gibbs { 0x11_8b } else { 0x11_8a });
        let mut sampler = CoupledWorldlineSampler::new(
            ring_kernel(&ring_model(interaction, beta, slices)),
            PARTICLES,
            if gibbs {
                FieldUpdate::Gibbs
            } else {
                FieldUpdate::Metropolis
            },
            &mut rng,
        )
        .expect("sampler");
        for _ in 0..400 {
            sampler.sweep(&mut rng);
        }
        let mut uniform = Vec::with_capacity(sweeps);
        let mut staggered = Vec::with_capacity(sweeps);
        let mut occupations: Vec<Vec<f64>> =
            (0..SITES).map(|_| Vec::with_capacity(sweeps)).collect();
        let mut flips = 0.0f64;
        let mut proposals = 0.0f64;
        for _ in 0..sweeps {
            let report = sampler.sweep(&mut rng);
            flips += report.field_accepted as f64;
            proposals += report.field_proposed as f64;
            let (uniform_value, staggered_value) = field_moments(sampler.fields(), slices);
            uniform.push(uniform_value);
            staggered.push(staggered_value);
            let up = sampler.momentum_histogram(0);
            let down = sampler.momentum_histogram(1);
            for k in 0..SITES {
                occupations[k].push(up[k] + down[k]);
            }
        }
        let occupation: Vec<Estimate> = occupations
            .iter()
            .map(|series| block_estimate(series, 25))
            .collect();
        results.push((
            gibbs,
            integrated_autocorrelation(&uniform),
            integrated_autocorrelation(&staggered),
            integrated_autocorrelation(&occupations[0]),
            flips / proposals.max(1.0),
            occupation,
        ));
    }
    let (
        metropolis_gibbs,
        metropolis_uniform,
        metropolis_staggered,
        metropolis_momentum,
        metropolis_rate,
        metropolis_occupation,
    ) = &results[0];
    let (gibbs_gibbs, gibbs_uniform, gibbs_staggered, gibbs_momentum, gibbs_rate, gibbs_occupation) =
        &results[1];
    assert!(!*metropolis_gibbs && *gibbs_gibbs);
    println!(
        "field sweep comparison at U {interaction}, beta {beta}, L {slices}: \n  \
         Metropolis tau_int {metropolis_uniform:.2} (uniform) / {metropolis_staggered:.2} \
         (staggered) / {metropolis_momentum:.2} (n_k), field changes per site {metropolis_rate:.3}; \n  \
         Gibbs tau_int {gibbs_uniform:.2} / {gibbs_staggered:.2} / {gibbs_momentum:.2}, \
         field changes per site {gibbs_rate:.3}"
    );
    for k in 0..SITES {
        let difference = gibbs_occupation[k].mean - metropolis_occupation[k].mean;
        let error =
            (metropolis_occupation[k].error.powi(2) + gibbs_occupation[k].error.powi(2)).sqrt();
        println!(
            "  n_k {k}: Metropolis {:.5} +- {:.5}, Gibbs {:.5} +- {:.5} (z {:+.2})",
            metropolis_occupation[k].mean,
            metropolis_occupation[k].error,
            gibbs_occupation[k].mean,
            gibbs_occupation[k].error,
            difference / error.max(1e-12),
        );
        // Both field passes target the same modulus measure, so the momentum
        // occupations they produce have to agree within their joint error. This
        // is the quantitative statement that the Gibbs step is not merely
        // ergodic but samples the same law.
        assert!(
            difference.abs() <= 4.0 * error.max(1e-6),
            "n_k {k}: {difference:.5} vs {error:.5}"
        );
    }
    // Both chains decorrelate within a couple of sweeps.  The comparison itself
    // is a measurement, not a requirement: on this four-site ring the exact
    // Gibbs conditional is strongly peaked -- at half filling the modulus
    // weight barely depends on the field -- so it *changes fewer sites per
    // sweep* than a Metropolis pass with a 40% acceptance, and the measured
    // autocorrelation time is correspondingly no smaller.  The two numbers are
    // reported above; what the test pins down is the weaker, robust statement
    // that neither pass is the bottleneck (tau ~ 1 means the series is already
    // white).
    assert!(
        *metropolis_uniform < 5.0 && *metropolis_staggered < 5.0 && *metropolis_momentum < 5.0,
        "Metropolis autocorrelation times are large"
    );
    assert!(
        *gibbs_uniform < 5.0 && *gibbs_staggered < 5.0 && *gibbs_momentum < 5.0,
        "Gibbs autocorrelation times are large"
    );
    assert!(
        *gibbs_rate < *metropolis_rate,
        "a Gibbs pass should change fewer sites than a Metropolis pass at this acceptance: \
         {gibbs_rate:.3} vs {metropolis_rate:.3}"
    );
}
// ---------------------------------------------------------------------------
// Modulus-branch anchors
//
// The audit of 2026-10-30 measured, on the 4x4 torus at half filling
// (`U = 4`, `beta = 2`, 16 electrons), `n(0,0) ~ 5.0`, `sum_k n_k = 8`,
// double occupancy `D = 28.6` and `<S^2> = -42.2`. This block pins down what
// each of those numbers is, and adds the anchors that were missing:
//
// * `sum_k n_k = 8` is *one spin's* sum. `momentum_histogram` counts the
//   labelled worldlines of a single spin, so its entries sum to `particles`
//   by construction; the spin-summed total on the 4x4 torus is exactly 16 and
//   is asserted in `half_filled_square_torus_reports_sixteen_particles`.
// * `n_k > 1` per spin (5.0 spin-summed, 3.0 per spin) is real and is a
//   property of the sampled *target*, not of the histogram. The modulus
//   branch samples `prod_l |T_l(k_{l+1}, k_l)|` with identity closure, i.e.
//   labelled particles without antisymmetrisation, and its exact marginal
//   already exceeds one particle per momentum state
//   (`modulus_marginal_on_a_four_site_ring_is_not_pauli_bounded`).
// * `D` and `<S^2>` are not functions of any configuration in this module:
//   `fft.rs` exposes no double-occupancy estimator, and the momentum-only
//   representation cannot reconstruct the equal-time Green's function of a
//   given site. The audit's values also violate the exact bounds for this
//   Hamiltonian (`D in [0, 1/2]`, `<S^2> in [0, 3/4]`), which
//   `exact_references_bound_the_canonical_observables` asserts. The
//   `<S^2> = 0.75 (1 - 2 D)` identity used by
//   `tests/fermion_fft_literature.rs:449` maps `D = 28.6` onto
//   `<S^2> = -42.15`, so the pair is one artefact, not two.
// * The physical estimator is the permutation-resolved, sign-reweighted one
//   (`coupled_sampler_reproduces_the_exact_canonical_ensemble` and
//   `reweighted_momentum_occupation_obeys_the_pauli_bound`). On the 4-site
//   ring at `beta = 2`, `U = 0.5` the modulus chain gives `n_0 = 3.574`
//   against the exact `1.977` (`z = 144`, the ledger row); the ignored
//   reproducer at the end of this block keeps that measurement.
// ---------------------------------------------------------------------------

/// A `width x width` periodic square lattice with `t = 1`, `mu = 0`.
fn square_model(width: usize, interaction: f64, beta: f64, slices: usize) -> HubbardModel {
    HubbardModel::new(
        CsrGraph::square(width, width, true).expect("torus graph"),
        1.0,
        interaction,
        0.0,
        beta,
        slices,
    )
    .expect("valid model")
}

fn square_kernel(width: usize, model: &HubbardModel) -> FourierKernel {
    FourierKernel::from_hubbard(model, MomentumGrid::square(width, width).expect("grid"))
        .expect("kernel")
}

/// Entrywise modulus of `kernel.matrix(slice, spin)`, row-major `[k' * sites + k]`.
fn abs_kernel_matrix(kernel: &FourierKernel, slice: usize, spin: usize) -> Vec<f64> {
    kernel
        .matrix(slice, spin)
        .iter()
        .map(|value| value.abs())
        .collect()
}

/// Row-major `n x n` matrix product.
fn matrix_product(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut product = vec![0.0; n * n];
    for row in 0..n {
        for column in 0..n {
            let mut sum = 0.0;
            for inner in 0..n {
                sum += a[row * n + inner] * b[inner * n + column];
            }
            product[row * n + column] = sum;
        }
    }
    product
}

/// Exact single-slice marginal of the closed-worldline modulus target,
/// normalised to one.
///
/// A closed worldline of the modulus chain has weight
/// `prod_l |T_l(k_{l+1}, k_l)|` with `k_L = k_0`. Summing every other node
/// leaves the `k_j`-diagonal of the cyclic product of the entrywise-absolute
/// one-slice kernels, `A_{j-1} A_{j-2} ... A_j`; averaging over `j` gives the
/// single-worldline histogram. Multiply by `particles` for
/// [`WorldlineSampler::momentum_histogram`].
fn modulus_marginal(kernel: &FourierKernel, spin: usize) -> Vec<f64> {
    let sites = kernel.site_count();
    let slices = kernel.slices();
    let mut marginal = vec![0.0; sites];
    for start in 0..slices {
        let mut product = abs_kernel_matrix(kernel, start, spin);
        for step in 1..slices {
            let slice = (start + slices - step) % slices;
            product = matrix_product(&abs_kernel_matrix(kernel, slice, spin), &product, sites);
        }
        let trace: f64 = (0..sites).map(|k| product[k * sites + k]).sum();
        for k in 0..sites {
            marginal[k] += product[k * sites + k] / trace;
        }
    }
    for value in &mut marginal {
        *value /= slices as f64;
    }
    marginal
}

/// The same marginal by brute-force enumeration of every closed path.
#[allow(clippy::needless_range_loop)]
fn enumerate_closed_paths(kernel: &FourierKernel, spin: usize) -> Vec<f64> {
    let sites = kernel.site_count();
    let slices = kernel.slices();
    let weights: Vec<Vec<f64>> = (0..slices)
        .map(|slice| abs_kernel_matrix(kernel, slice, spin))
        .collect();
    let mut histograms = vec![vec![0.0; sites]; slices];
    let mut total = 0.0;
    let mut path = vec![0usize; slices];
    loop {
        let mut weight = 1.0;
        for slice in 0..slices {
            let next = path[(slice + 1) % slices];
            weight *= weights[slice][next * sites + path[slice]];
        }
        if weight > 0.0 {
            total += weight;
            for slice in 0..slices {
                histograms[slice][path[slice]] += weight;
            }
        }
        let mut position = 0;
        while position < slices {
            path[position] += 1;
            if path[position] < sites {
                break;
            }
            path[position] = 0;
            position += 1;
        }
        if position == slices {
            break;
        }
    }
    let mut marginal = vec![0.0; sites];
    for histogram in &histograms {
        for k in 0..sites {
            marginal[k] += histogram[k] / total;
        }
    }
    for value in &mut marginal {
        *value /= slices as f64;
    }
    marginal
}

/// The exact modulus marginal is the cyclic-matrix-product formula, not a
/// guess: it must reproduce closed-path enumeration to round-off. That makes
/// the following anchors exact statements about the sampled target.
#[test]
fn modulus_marginal_formula_matches_closed_path_enumeration() {
    let model = ring_model(2.0, 2.0, 8);
    let kernel = ring_kernel(&model);
    for spin in 0..SPINS {
        let cyclic = modulus_marginal(&kernel, spin);
        let enumerated = enumerate_closed_paths(&kernel, spin);
        let worst = cyclic
            .iter()
            .zip(&enumerated)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            worst < 1e-11,
            "cyclic product and path enumeration disagree by {worst:.3e} (spin {spin})"
        );
        let normalisation: f64 = cyclic.iter().sum();
        assert!(
            (normalisation - 1.0).abs() < 1e-12,
            "modulus marginal is not normalised: {normalisation:.15}"
        );
    }
}

/// The modulus target has no antisymmetry: with labelled worldlines and
/// identity closure the exact marginal can put more than one particle in the
/// same momentum state. Measured on the four-site ring at `U = 2`, `beta = 2`,
/// `L = 8` (exact, no sampling): per-spin `n_0 = 1.289` (spin up) and
/// `1.331` (spin down), i.e. `1.29 / 1.33` particles out of two in `k = 0`.
/// Across four field configurations the per-spin maximum ranges over
/// `1.08 .. 1.63`. The corrected sampler is checked against those same
/// marginals by `modulus_chain_matches_the_exact_fixed_field_marginal`.
#[test]
fn modulus_marginal_on_a_four_site_ring_is_not_pauli_bounded() {
    let slices = 8;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xC0FFEE);
    let model = ring_model(2.0, 2.0, slices);
    let sampler =
        WorldlineSampler::new(ring_kernel(&model), PARTICLES, FieldUpdate::Fixed, &mut rng)
            .expect("sampler");
    let mut maxima = Vec::new();
    for spin in 0..SPINS {
        let marginal = modulus_marginal(sampler.kernel(), spin);
        let normalisation: f64 = marginal.iter().sum();
        assert!(
            (normalisation - 1.0).abs() < 1e-12,
            "marginal is not normalised: {normalisation:.15}"
        );
        let per_spin = marginal
            .iter()
            .map(|value| value * PARTICLES as f64)
            .collect::<Vec<_>>();
        let total: f64 = per_spin.iter().sum();
        assert!(
            (total - PARTICLES as f64).abs() < 1e-12,
            "the modulus marginal must carry exactly {PARTICLES} particles per spin, got {total}"
        );
        let maximum = per_spin.iter().cloned().fold(0.0, f64::max);
        assert!(
            maximum > 1.2,
            "the exact modulus target no longer exceeds one particle per momentum state \
             (spin {spin}, max {maximum:.4}); the Pauli-violation argument in the module docs \
             depends on this"
        );
        maxima.push(maximum);
    }
    // The two spins see different field configurations through the potential
    // transform, so they need not agree; the audit's 5.0 spin-summed value is
    // about `2 x 1.3 + 2 x 1.1`, not a single spin's 5.
    assert!(
        maxima.iter().sum::<f64>() > 2.4,
        "spin-summed modulus maximum collapsed: {maxima:?}"
    );
}

/// With fixed fields, the cyclic product of entrywise moduli gives an exact
/// reference for the identity-closure sampler. The original complex-message
/// update put `+0.118 .. +0.388` extra particles into `k = 0` across these four
/// field configurations and both spins. Keep the original `0.05` bound as
/// an upper limit on the corrected sampler's absolute error.
#[test]
fn modulus_chain_matches_the_exact_fixed_field_marginal() {
    let slices = 8;
    let mut largest_error = 0.0_f64;
    for seed in 0..4u64 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xC0FFEE + 97 * seed);
        let model = ring_model(2.0, 2.0, slices);
        let mut sampler =
            WorldlineSampler::new(ring_kernel(&model), PARTICLES, FieldUpdate::Fixed, &mut rng)
                .expect("sampler");
        for _ in 0..500 {
            sampler.sweep(&mut rng);
        }
        let sweeps = 2000;
        let mut totals = vec![vec![0.0; SITES]; SPINS];
        for _ in 0..sweeps {
            sampler.sweep(&mut rng);
            for (spin, row) in totals.iter_mut().enumerate() {
                let histogram = sampler.momentum_histogram(spin);
                for (total, value) in row.iter_mut().zip(histogram) {
                    *total += value;
                }
            }
        }
        for (spin, row) in totals.iter().enumerate() {
            let sampled: Vec<f64> = row.iter().map(|value| value / sweeps as f64).collect();
            let exact: Vec<f64> = modulus_marginal(sampler.kernel(), spin)
                .iter()
                .map(|value| value * PARTICLES as f64)
                .collect();
            let sampled_total: f64 = sampled.iter().sum();
            assert!(
                (sampled_total - PARTICLES as f64).abs() < 1e-12,
                "sampled histogram does not carry {PARTICLES} particles per spin: {sampled_total}"
            );
            let gap = sampled[0] - exact[0];
            println!(
                "seed {seed} spin {spin}: n_0 sampled {:.4}, exact {:.4}, gap {gap:+.4}",
                sampled[0], exact[0]
            );
            assert!(
                gap.abs() < 0.05,
                "seed {seed} spin {spin}: n_0 sampled {:.4} vs exact {:.4}",
                sampled[0],
                exact[0]
            );
            largest_error = largest_error.max(gap.abs());
        }
    }
    assert!(
        largest_error < 0.05,
        "worst absolute k = 0 error {largest_error:.4}"
    );
}

/// Reproduce the old complex-message sampler for the historical audit controls.
/// Each backward draw uses `|sum_paths product T| * |T_next|`.
fn legacy_modulus_histograms(
    kernel: FourierKernel,
    particles: usize,
    thermalisation: usize,
    sweeps: usize,
    seed: u64,
) -> Vec<Vec<Vec<f64>>> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let initial = WorldlineSampler::new(kernel, particles, FieldUpdate::Fixed, &mut rng)
        .expect("initial state");
    let mut kernel = initial.kernel().clone();
    let mut fields = initial.fields().to_vec();
    let mut paths = initial.momenta().to_vec();
    let sites = kernel.site_count();
    let slices = kernel.slices();
    let mut scratch = MessageScratch::new(sites, slices + 1);
    let mut weights = vec![0.0; sites];
    let mut segments = 0;
    let mut histograms = Vec::with_capacity(sweeps);
    for sweep in 0..thermalisation + sweeps {
        for slice in 0..slices {
            let next = (slice + 1) % slices;
            for site in 0..sites {
                let index = slice * sites + site;
                let mut ratio = C64::real(1.0);
                for (slot, path) in paths.iter().enumerate() {
                    let spin = slot / particles;
                    let sigma = if spin == 0 { 1.0 } else { -1.0 };
                    let exponent = sigma * kernel.lambda() * f64::from(fields[index]);
                    let change = (-exponent).exp() - exponent.exp();
                    let q = kernel.grid().difference(path[slice], path[next]);
                    let old = kernel.potential_transform(slice, spin)[q];
                    if old.abs() >= 1e-300 {
                        let new = old + kernel.grid().plane_phase(q, site).scale(change);
                        ratio = ratio * (new / old);
                    }
                }
                if rng.random::<f64>() < ratio.abs().min(1.0) {
                    fields[index] = -fields[index];
                    kernel.refresh_slice(slice, &fields);
                }
            }
        }
        for (slot, path) in paths.iter_mut().enumerate() {
            let spin = slot / particles;
            let anchor = (segments + slot % particles) % slices;
            let indices: Vec<_> = (anchor..=anchor + slices).map(|i| i % slices).collect();
            kernel
                .forward_messages(spin, &indices, path[anchor], &mut scratch)
                .expect("legacy messages");
            let mut next = path[anchor];
            let mut completed = true;
            for (step, &slice) in indices[..slices].iter().enumerate().rev() {
                for (k, weight) in weights.iter_mut().enumerate() {
                    *weight = scratch.messages()[step * sites + k].abs()
                        * kernel.element(slice, spin, next, k).abs();
                }
                let total: f64 = weights.iter().sum();
                if total <= 1e-300 {
                    completed = false;
                    break;
                }
                let target = rng.random::<f64>() * total;
                let mut cumulative = 0.0;
                next = weights
                    .iter()
                    .position(|weight| {
                        cumulative += weight;
                        cumulative > target
                    })
                    .unwrap_or(sites - 1);
                path[slice] = next;
            }
            segments += usize::from(completed);
        }
        if sweep >= thermalisation {
            let mut counts = vec![vec![0.0; sites]; SPINS];
            for (slot, path) in paths.iter().enumerate() {
                for &k in path {
                    counts[slot / particles][k] += 1.0 / slices as f64;
                }
            }
            histograms.push(counts);
        }
    }
    histograms
}

/// Half-filled 4x4 torus, modulus branch: 16 electrons, 8 per spin.
#[test]
fn half_filled_square_torus_reports_sixteen_particles() {
    let width = 4;
    let slices = 8;
    let particles = width * width / 2;
    let model = square_model(width, 4.0, 2.0, slices);
    let kernel = square_kernel(width, &model);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x51DE);
    let mut sampler = WorldlineSampler::new(kernel, particles, FieldUpdate::Metropolis, &mut rng)
        .expect("sampler");
    for _ in 0..200 {
        sampler.sweep(&mut rng);
    }
    let sweeps = 400;
    let mut totals = vec![vec![0.0; width * width]; SPINS];
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
        for (spin, row) in totals.iter_mut().enumerate() {
            let histogram = sampler.momentum_histogram(spin);
            for (total, value) in row.iter_mut().zip(histogram) {
                *total += value;
            }
        }
    }
    let mut spin_sums = [0.0; SPINS];
    for (spin, row) in totals.iter().enumerate() {
        let total: f64 = row.iter().sum::<f64>() / sweeps as f64;
        assert!(
            (total - particles as f64).abs() < 1e-9,
            "spin {spin} carries {total} particles, expected {particles}"
        );
        spin_sums[spin] = total;
    }
    let total: f64 = spin_sums.iter().sum();
    assert!(
        (total - 2.0 * particles as f64).abs() < 1e-9,
        "half-filled 4x4 torus must carry {} electrons, histogram sums to {total}",
        2 * particles
    );
}

/// Historical audit thresholds for the old complex-message update.
#[test]
fn legacy_complex_message_bias_on_square_torus() {
    let width = 4;
    let model = square_model(width, 4.0, 2.0, 8);
    let histograms = legacy_modulus_histograms(square_kernel(width, &model), 8, 200, 400, 0x51DE);
    for spin in 0..SPINS {
        let maximum = (0..width * width)
            .map(|k| histograms.iter().map(|h| h[spin][k]).sum::<f64>() / histograms.len() as f64)
            .fold(0.0, f64::max);
        assert!(
            maximum > 2.0,
            "legacy spin {spin} occupation max {maximum:.3}"
        );
    }
    let zero_momentum: f64 =
        histograms.iter().map(|h| h[0][0] + h[1][0]).sum::<f64>() / histograms.len() as f64;
    assert!(zero_momentum > 3.0, "legacy n(0,0) = {zero_momentum:.3}");
}

/// Exact references bracket the canonical observables, and the audit's `D`
/// and `<S^2>` fall outside those bounds.
///
/// `ed_reference` is the canonical `N_up = N_down = 2` sector (`dim = 36`);
/// `ed_grand_canonical_reference` is the full `2^8 = 256`-state Fock space
/// that the committed DQMC samples. Both are checked because the 4-site ring
/// at `mu = 0` has orbitals at the Fermi level, so canonical and
/// grand-canonical averages differ slightly. The Hamiltonian bounds are exact:
/// `D = <n_up n_down> in [0, 1/2]` on a half-filled site and
/// `<S^2> = (3/4)(n_up + n_down) - (3/2) n_up n_down in [0, 3/4]`, with
/// `<S^2> = 0.75 (1 - 2 D)` at half filling.
#[test]
fn exact_references_bound_the_canonical_observables() {
    for interaction in [0.5, 1.0, 2.0] {
        let reference = ed_reference(interaction, 2.0);
        assert!(
            (reference.density - 1.0).abs() < 1e-12,
            "the canonical reference is not at half filling: {}",
            reference.density
        );
        let total: f64 = reference.momentum_occupation.iter().sum();
        assert!(
            (total - SITES as f64).abs() < 1e-9,
            "canonical n_k sums to {total}, expected {} (two electrons per site)",
            SITES
        );
        for value in &reference.momentum_occupation {
            assert!(
                *value <= 2.0 + 1e-9,
                "canonical n_k = {value} exceeds the spin-summed Pauli bound 2"
            );
        }
        assert!(
            (0.0..=0.5).contains(&reference.double_occupancy),
            "canonical D = {} is outside [0, 1/2]",
            reference.double_occupancy
        );
        let moment = 0.75 * (1.0 - 2.0 * reference.double_occupancy);
        assert!(
            (0.0..=0.75).contains(&moment),
            "canonical <S^2> = {moment} is outside [0, 3/4]"
        );

        let grand = ed_grand_canonical_reference(interaction, 2.0);
        assert!(
            (grand.density - 1.0).abs() < 1e-9,
            "the 256-state reference is not particle-hole symmetric: density {}",
            grand.density
        );
        let grand_total: f64 = grand.momentum_occupation.iter().sum();
        assert!(
            (grand_total - SITES as f64).abs() < 1e-6,
            "grand-canonical n_k sums to {grand_total}, expected {SITES}"
        );
        assert!(
            (0.0..=0.5).contains(&grand.double_occupancy),
            "grand-canonical D = {} is outside [0, 1/2]",
            grand.double_occupancy
        );
    }

    // The audit's pair is outside the exact range of this Hamiltonian by two
    // orders of magnitude, so it cannot be a functional of a sampled
    // configuration. This is the negative control for the D / <S^2> clause.
    let audited_double_occupancy = 28.6_f64;
    let audited_moment: f64 = 0.75 * (1.0 - 2.0 * audited_double_occupancy);
    assert!(
        audited_double_occupancy > 0.5,
        "the audit value is not outside the exact D range"
    );
    assert!(
        audited_moment < 0.0,
        "the audit <S^2> = {audited_moment} is not outside the exact range"
    );
    assert!(
        (audited_moment + 42.15).abs() < 1e-7,
        "the <S^2> = 0.75 (1 - 2 D) identity no longer maps D = 28.6 onto -42.15"
    );
}

/// The sign-reweighted estimator, inside the validated window, obeys the Pauli
/// bound and the particle-number sum.
///
/// `beta = 0.25`, `U = 0.5`, `L = 8`: mean phase `0.0856`, amplification
/// `137`, so the 20000 sweeps are worth about 146 independent configurations
/// per observable. Measured `n_k = 1.329 +- 0.070, 1.096 +- 0.059,
/// 0.635 +- 0.051, 0.939 +- 0.053`, spin-summed, total exactly 4.
#[test]
fn reweighted_momentum_occupation_obeys_the_pauli_bound() {
    let run = coupled_run(0.5, 0.25, 8, 300, 20_000, 0xC0FFEE, 8);
    let mut total = 0.0;
    for (k, estimate) in run.momentum_occupation.iter().enumerate() {
        assert!(
            estimate.mean + 3.0 * estimate.error <= 2.0 + 0.02,
            "k = {k}: reweighted n_k = {:.4} +- {:.4} violates the spin-summed Pauli bound 2",
            estimate.mean,
            estimate.error
        );
        total += estimate.mean;
    }
    assert!(
        (total - 2.0 * PARTICLES as f64).abs() < 1e-6,
        "reweighted n_k sums to {total}, expected {} (two electrons per spin)",
        2 * PARTICLES
    );
    assert!(
        run.phase_efficiency > 0.05,
        "phase efficiency {:.4} left the validated window; this test assumes beta <= 0.5, U <= 1",
        run.phase_efficiency
    );
}

/// Reproduce the historical `z = 144` ledger row using the legacy sampler.
#[test]
#[ignore = "historical audit of the legacy complex-message update"]
fn legacy_modulus_branch_disagrees_with_the_canonical_ensemble() {
    let model = ring_model(0.5, 2.0, 8);
    let histograms = legacy_modulus_histograms(ring_kernel(&model), PARTICLES, 200, 4000, 0x51DE);
    let series: Vec<_> = histograms.iter().map(|h| h[0][0] + h[1][0]).collect();
    let measured = block_estimate(&series, 20);
    let reference = ed_reference(0.5, 2.0);
    let zero = measured.mean;
    let exact = reference.momentum_occupation[0];
    assert!(
        (zero - 3.574).abs() < 0.35,
        "the measured n(0) changed: {zero:.4} (documented 3.574)"
    );
    assert!(
        (exact - 1.9768).abs() < 1e-4,
        "the exact n(0) changed: {exact:.6} (documented 1.9768)"
    );
    let z = measured.z(exact);
    println!(
        "modulus chain, 4-site ring, U = 0.5, beta = 2: n(0) = {zero:.4} vs exact {exact:.4}, \
         z = {z:.1}; exact D = {:.5}, <S^2> = {:.5}",
        reference.double_occupancy,
        0.75 * (1.0 - 2.0 * reference.double_occupancy)
    );
    assert!(
        z.abs() > 20.0,
        "z = {z:.1} no longer reproduces the ledger's 144-row disagreement"
    );
}
