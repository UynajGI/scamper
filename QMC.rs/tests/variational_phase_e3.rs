#![cfg(not(debug_assertions))]
//! Release-only anchors for Phase E-3 (task-64): F4-W5 excited states, F4-W6
//! Newton/variance optimization, F4-W7 lattice reptation, F4-W8 NQS gradients.
//!
//! Every check is deterministic except the reptation histograms, which use a
//! fixed seed and report a chi-square statistic (df = #configurations - 1).

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::variational::kernel::power::{PowerProjector, SpinSector};
use qmc_rs::variational::optimizer::newton::{
    natural_gradient_minimize, newton_minimize, NewtonOptions,
};
use qmc_rs::variational::wavefunction::{
    HeisenbergGraph, MpsWavefunction, RvbWavefunction, SpinConfig,
};
use qmc_rs::variational::{RbmNqs, ReptationSampler};

/// Deterministic anchor tolerance for exact (dense) comparisons.
const EXACT_TOL: f64 = 1e-8;

fn diagonal_energy(graph: &HeisenbergGraph, bits: u64) -> f64 {
    let coupling = graph.coupling();
    graph
        .bonds()
        .iter()
        .map(|&(left, right)| {
            if ((bits >> left) & 1) == ((bits >> right) & 1) {
                0.25 * coupling
            } else {
                -0.25 * coupling
            }
        })
        .sum()
}

/// Independent dense Hamiltonian of the balanced sector (no projector calls).
fn dense_hamiltonian(graph: &HeisenbergGraph, sector: &SpinSector) -> DMatrix<f64> {
    let dim = sector.dim();
    let mut matrix = DMatrix::zeros(dim, dim);
    for row in 0..dim {
        let bits = sector.bits(row).expect("row inside the sector");
        matrix[(row, row)] = diagonal_energy(graph, bits);
        for &(left, right) in graph.bonds() {
            if ((bits >> left) & 1) == ((bits >> right) & 1) {
                continue;
            }
            let flipped = bits ^ (1u64 << left) ^ (1u64 << right);
            let column = sector.row_of(flipped).expect("a spin flip keeps S^z");
            matrix[(row, column)] += 0.5 * graph.coupling();
        }
    }
    matrix
}

fn exact_spectrum(graph: &HeisenbergGraph, sector: &SpinSector) -> Vec<f64> {
    let eigen = SymmetricEigen::new(dense_hamiltonian(graph, sector));
    let mut values: Vec<f64> = eigen.eigenvalues.iter().copied().collect();
    values.sort_by(|left, right| left.partial_cmp(right).expect("finite eigenvalues"));
    values
}

fn bits_of(config: &SpinConfig) -> u64 {
    config
        .spins()
        .iter()
        .enumerate()
        .filter(|(_, spin)| **spin > 0.0)
        .fold(0u64, |bits, (site, _)| bits | (1u64 << site))
}

fn subspace_starts(sector: &SpinSector, count: usize) -> Vec<Vec<f64>> {
    (0..count)
        .map(|index| {
            (0..sector.dim())
                .map(|row| {
                    let x = row as f64 + 1.0;
                    let j = index as f64 + 1.0;
                    (x * j * 0.37).sin()
                        + (x * 0.71 + index as f64 * 1.3).cos()
                        + 0.03 * ((row + index) % 4) as f64
                })
                .collect()
        })
        .collect()
}

fn chi_square(observed: &[usize], expected: &[f64]) -> f64 {
    let total: usize = observed.iter().sum();
    assert!(total > 0, "the histogram must contain samples");
    let total = total as f64;
    observed
        .iter()
        .zip(expected.iter())
        .map(|(&count, probability)| {
            let expected = probability * total;
            let deviation = count as f64 - expected;
            deviation * deviation / expected
        })
        .sum()
}

/// F4-W5: simultaneous block power reaches the three lowest states of the
/// 4-, 6- and 8-site Heisenberg rings and keeps the subspace orthonormal.
#[test]
fn f4_w5_block_power_reaches_three_lowest_ring_states() {
    for (n_sites, steps) in [(4usize, 400usize), (6, 1000), (8, 4000)] {
        let graph = HeisenbergGraph::ring(n_sites, 1.0).expect("ring");
        let sector = SpinSector::balanced(n_sites).expect("balanced sector");
        let exact = exact_spectrum(&graph, &sector);
        let lambda = PowerProjector::safe_lambda(&graph, 0.5).expect("shift");
        let projector = PowerProjector::new(&graph, &sector, lambda).expect("projector");
        let starts = subspace_starts(&sector, 3);
        let subspace = projector
            .project_subspace(&starts, steps)
            .expect("block projection");
        assert_eq!(subspace.len(), 3);
        assert!(
            subspace.orthogonality < EXACT_TOL,
            "n={n_sites}: subspace overlap {:.3e}",
            subspace.orthogonality
        );
        for index in 0..3 {
            let error = subspace
                .error(index, exact[index])
                .expect("index inside the subspace");
            assert!(
                error < EXACT_TOL,
                "n={n_sites} state {index}: |E-E_ED| = {error:.3e}"
            );
            assert!(
                subspace.residuals[index] < EXACT_TOL,
                "n={n_sites} state {index}: residual {:.3e}",
                subspace.residuals[index]
            );
        }
        println!(
            "W5 n={n_sites} steps={steps} E={:?} exact={:?} orth={:.3e}",
            subspace.energies,
            &exact[..3],
            subspace.orthogonality
        );
    }
}

/// F4-W5: a two-dimer graph has a two-fold degenerate first excited level;
/// the Ritz step must resolve both members without mixing them.
#[test]
fn f4_w5_block_power_resolves_a_degenerate_pair() {
    let graph =
        HeisenbergGraph::new(4, vec![(0, 1), (2, 3)], 1.0).expect("two disconnected dimers");
    let sector = SpinSector::balanced(4).expect("balanced sector");
    let exact = exact_spectrum(&graph, &sector);
    assert!(exact.len() >= 4);
    assert!((exact[0] + 1.5).abs() < 1e-12);
    assert!((exact[1] + 0.5).abs() < 1e-12);
    assert!((exact[2] + 0.5).abs() < 1e-12);
    assert!((exact[3] - 0.5).abs() < 1e-12);

    let lambda = PowerProjector::safe_lambda(&graph, 0.5).expect("shift");
    let projector = PowerProjector::new(&graph, &sector, lambda).expect("projector");
    let starts = subspace_starts(&sector, 4);
    let subspace = projector
        .project_subspace(&starts, 500)
        .expect("block projection");
    for index in 0..4 {
        let error = subspace.error(index, exact[index]).expect("state");
        assert!(
            error < EXACT_TOL,
            "degenerate state {index}: |E-E_ED| = {error:.3e}"
        );
        assert!(subspace.residuals[index] < EXACT_TOL);
    }
    println!(
        "W5 degenerate E={:?} exact={:?} orth={:.3e}",
        subspace.energies,
        &exact[..4],
        subspace.orthogonality
    );
}

/// Exact variational energy, gradient and Fisher metric of the one-parameter
/// RVB family on a ring, by enumerating the S^z = 0 sector.
fn rvb_exact(theta: f64) -> (f64, f64, f64) {
    let n_sites = 6;
    let graph = HeisenbergGraph::ring(n_sites, 1.0).expect("ring");
    let state = RvbWavefunction::ring_with_long_bonds(n_sites, theta).expect("one-parameter RVB");
    assert!((state.theta() - theta).abs() < 1e-15);
    let sector = SpinSector::balanced(n_sites).expect("balanced sector");
    let dim = sector.dim();

    let mut weights = Vec::with_capacity(dim);
    let mut energies = Vec::with_capacity(dim);
    let mut operators = Vec::with_capacity(dim);
    let mut total_weight = 0.0;
    for row in 0..dim {
        let config = sector.config(row).expect("row inside the sector");
        let amplitude = state.amplitude(&config).expect("amplitude");
        let weight = amplitude * amplitude;
        total_weight += weight;
        weights.push(weight);
        energies.push(state.local_energy(&config, &graph).expect("local energy"));
        operators.push(state.dlog_dtheta(&config).expect("gradient"));
    }
    assert!(total_weight > 0.0);

    let mut energy = 0.0;
    let mut mean_operator = 0.0;
    for row in 0..dim {
        let probability = weights[row] / total_weight;
        energy += probability * energies[row];
        mean_operator += probability * operators[row];
    }
    let mut force = 0.0;
    let mut metric = 0.0;
    for row in 0..dim {
        let probability = weights[row] / total_weight;
        let centered = operators[row] - mean_operator;
        force += probability * centered * (energies[row] - energy);
        metric += probability * centered * centered;
    }
    (energy, 2.0 * force, metric)
}

/// F4-W6: Newton with a finite-difference Hessian versus natural-gradient
/// descent (Fisher metric) on the same exact energy surface.
#[test]
fn f4_w6_newton_and_natural_gradient_both_converge_on_rvb() {
    let start = 1.0;
    let (e_start, g_start, m_start) = rvb_exact(start);
    assert!(g_start.abs() > 1e-3, "the start must not be stationary");

    let options = NewtonOptions {
        max_steps: 100,
        gradient_tol: 1e-11,
        step_tol: 1e-14,
        ..NewtonOptions::default()
    };
    let newton = newton_minimize(
        &[start],
        |params| {
            let (energy, gradient, _) = rvb_exact(params[0]);
            Ok((energy, vec![gradient]))
        },
        &options,
    )
    .expect("Newton minimization");

    let natural = natural_gradient_minimize(
        &[start],
        |params| {
            let (energy, gradient, metric) = rvb_exact(params[0]);
            Ok((energy, vec![gradient], DMatrix::from_element(1, 1, metric)))
        },
        0.05,
        4000,
        1e-10,
        1e-10,
    )
    .expect("natural-gradient minimization");

    assert!(
        newton.converged,
        "Newton did not converge: steps={} energy={} gradient={}",
        newton.steps, newton.energy, newton.gradient_norm
    );
    assert!(
        natural.converged,
        "natural gradient did not converge: steps={} energy={} gradient={}",
        natural.steps, natural.energy, natural.gradient_norm
    );
    let gap = (newton.energy - natural.energy).abs();
    assert!(
        gap < 1e-9,
        "final energies differ: Newton {} vs natural {}",
        newton.energy,
        natural.energy
    );
    assert!(
        newton.steps < natural.steps,
        "Newton needed {} steps, natural gradient {}",
        newton.steps,
        natural.steps
    );
    println!(
        "W6 start E={e_start:.12} g={g_start:.3e} G={m_start:.3e} | Newton steps={} E={:.12} g={:.2e} | natural steps={} E={:.12} g={:.2e} | dE={:.2e}",
        newton.steps, newton.energy, newton.gradient_norm, natural.steps, natural.energy,
        natural.gradient_norm, gap
    );
}

/// F4-W7: exact |psi|^2 head histograms from the global-proposal reptation
/// sampler, plus a quantified study of the finite-path bias of the local
/// neighbour-proposal variant.
#[test]
fn f4_w7_reptation_reproduces_exact_lattice_histograms() {
    let mut summary = Vec::new();

    // RVB on a 4-site ring: six S^z = 0 configurations.
    {
        let n_sites = 4;
        let state = RvbWavefunction::ring(n_sites).expect("RVB ring");
        let sector = SpinSector::balanced(n_sites).expect("sector");
        let exact = exact_probabilities(&|config| state.amplitude(config), &sector);
        let (chi2, z, samples, max_deviation, counts) = reptation_histogram_uniform(
            state.clone(),
            &sector,
            &exact,
            2 * n_sites,
            2_000_000,
            64,
            20261117,
        );
        println!("W7 RVB4 global counts={counts:?} exact={exact:?}");
        assert!(
            chi2 < 20.5,
            "RVB 4-ring chi^2 = {chi2:.2} (df = {}, z = {z:.2})",
            exact.len() - 1
        );
        summary.push(("RVB4", exact.len(), chi2, z, samples, max_deviation));

        // Local neighbour proposals: the head marginal is biased at finite L.
        let mut bias = Vec::new();
        for length in [2usize, 8] {
            let (chi2_local, _z, samples_local, max_deviation_local, counts_local) =
                reptation_histogram(
                    state.clone(),
                    &sector,
                    &exact,
                    length,
                    2_000_000,
                    1,
                    900 + length as u64,
                );
            println!(
                "W7 RVB4 local L={length} counts={counts_local:?} chi2={chi2_local:.1} max|dp|={max_deviation_local:.4} samples={samples_local}"
            );
            bias.push((length, max_deviation_local));
        }
        assert!(
            bias[0].1 > 0.05,
            "the local L=2 snake should show the finite-path bias, got {:.4}",
            bias[0].1
        );
        assert!(
            bias[1].1 < bias[0].1,
            "the local bias should shrink with L: L=2 {:.4}, L=8 {:.4}",
            bias[0].1,
            bias[1].1
        );
    }

    // MPS D = 2 on a 6-site ring: twenty configurations.
    {
        let n_sites = 6;
        let state = MpsWavefunction::random(n_sites, 2, 42).expect("random MPS");
        let sector = SpinSector::balanced(n_sites).expect("sector");
        let exact = exact_probabilities(&|config| state.amplitude(config), &sector);
        let (chi2, z, samples, max_deviation, counts) = reptation_histogram_uniform(
            state.clone(),
            &sector,
            &exact,
            2 * n_sites,
            4_000_000,
            64,
            20261118,
        );
        println!("W7 MPS6 global counts={counts:?}");
        assert!(
            chi2 < 43.8,
            "MPS 6-ring chi^2 = {chi2:.2} (df = {}, z = {z:.2})",
            exact.len() - 1
        );
        summary.push(("MPS6", exact.len(), chi2, z, samples, max_deviation));
    }

    for (label, dim, chi2, z, samples, max_deviation) in summary {
        println!(
            "W7 {label} dim={dim} samples={samples} chi2={chi2:.2} df={} z={z:.2} max|p_hat-p|={max_deviation:.4}",
            dim - 1
        );
    }
}

fn exact_probabilities(
    amplitude: &impl Fn(&SpinConfig) -> Result<f64, qmc_rs::variational::VariationalError>,
    sector: &SpinSector,
) -> Vec<f64> {
    let mut probabilities = Vec::with_capacity(sector.dim());
    let mut total = 0.0;
    for row in 0..sector.dim() {
        let config = sector.config(row).expect("row inside the sector");
        let amplitude = amplitude(&config).expect("amplitude");
        let weight = amplitude * amplitude;
        total += weight;
        probabilities.push(weight);
    }
    assert!(total > 0.0);
    for probability in probabilities.iter_mut() {
        *probability /= total;
    }
    probabilities
}

#[allow(clippy::too_many_arguments)]
fn reptation_histogram<T>(
    target: T,
    sector: &SpinSector,
    exact: &[f64],
    path_length: usize,
    steps: usize,
    stride: usize,
    seed: u64,
) -> (f64, f64, usize, f64, Vec<usize>)
where
    T: qmc_rs::variational::ReptationTarget,
{
    let mut sampler = ReptationSampler::new(target, path_length, seed).expect("reptation sampler");
    sampler.thermalize(2000).expect("thermalisation");
    let mut counts = vec![0usize; exact.len()];
    for step in 0..steps {
        sampler.step().expect("reptation step");
        if step % stride == 0 {
            let bits = bits_of(sampler.head());
            let row = sector.row_of(bits).expect("head inside the sector");
            counts[row] += 1;
        }
    }
    let samples: usize = counts.iter().sum();
    let chi2 = chi_square(&counts, exact);
    let df = (exact.len() - 1) as f64;
    let z = (chi2 - df) / (2.0 * df).sqrt();
    let max_deviation = counts
        .iter()
        .zip(exact.iter())
        .map(|(&count, probability)| (count as f64 / samples as f64 - probability).abs())
        .fold(0.0_f64, f64::max);
    (chi2, z, samples, max_deviation, counts)
}

#[allow(clippy::too_many_arguments)]
fn reptation_histogram_uniform<T>(
    target: T,
    sector: &SpinSector,
    exact: &[f64],
    path_length: usize,
    steps: usize,
    stride: usize,
    seed: u64,
) -> (f64, f64, usize, f64, Vec<usize>)
where
    T: qmc_rs::variational::ReptationTarget,
{
    let basis: Vec<SpinConfig> = (0..sector.dim())
        .map(|row| sector.config(row).expect("row inside the sector"))
        .collect();
    let mut sampler =
        ReptationSampler::new_uniform(target, path_length, basis, seed).expect("reptation sampler");
    sampler.thermalize(200).expect("thermalisation");
    let mut counts = vec![0usize; exact.len()];
    for step in 0..steps {
        sampler.step().expect("reptation step");
        if step % stride == 0 {
            let bits = bits_of(sampler.head());
            let row = sector.row_of(bits).expect("head inside the sector");
            counts[row] += 1;
        }
    }
    let samples: usize = counts.iter().sum();
    let chi2 = chi_square(&counts, exact);
    let df = (exact.len() - 1) as f64;
    let z = (chi2 - df) / (2.0 * df).sqrt();
    let max_deviation = counts
        .iter()
        .zip(exact.iter())
        .map(|(&count, probability)| (count as f64 / samples as f64 - probability).abs())
        .fold(0.0_f64, f64::max);
    (chi2, z, samples, max_deviation, counts)
}

/// Dense Marshall-transformed Heisenberg Hamiltonian in the balanced sector.
///
/// Diagonal `(J/4) s_i s_j`; an antiparallel bond has matrix element `-J/2`
/// to the pair-flipped configuration. The sign is the Marshall transformation,
/// so the spectrum equals the untransformed antiferromagnet while its ground
/// state is positive.
fn dense_heisenberg(bonds: &[(usize, usize)], coupling: f64, sector: &SpinSector) -> DMatrix<f64> {
    let dim = sector.dim();
    let mut matrix = DMatrix::zeros(dim, dim);
    for row in 0..dim {
        let bits = sector.bits(row).expect("row inside the sector");
        let mut diagonal = 0.0;
        for &(left, right) in bonds {
            let left_up = (bits >> left) & 1 == 1;
            let right_up = (bits >> right) & 1 == 1;
            diagonal += 0.25 * coupling * if left_up == right_up { 1.0 } else { -1.0 };
            if left_up != right_up {
                let flipped = bits ^ (1u64 << left) ^ (1u64 << right);
                let column = sector
                    .row_of(flipped)
                    .expect("a pair flip keeps the magnetisation");
                matrix[(row, column)] -= 0.5 * coupling;
            }
        }
        matrix[(row, row)] += diagonal;
    }
    matrix
}

/// F4-W8: analytic back-propagation gradient against central finite
/// differences of the exact energy, then SR training against ED on 8, 10 and
/// 12 sites.
#[test]
fn f4_w8_nqs_gradient_and_larger_lattice_energies() {
    let coupling = 1.0;
    let n_hidden = 8;

    // Gradient check on 8 sites.
    {
        let n_sites = 8;
        let sector = SpinSector::balanced(n_sites).expect("sector");
        let bonds: Vec<(usize, usize)> = (0..n_sites)
            .map(|site| (site, (site + 1) % n_sites))
            .collect();
        let mut nqs = RbmNqs::random(n_sites, n_hidden, 11).expect("RBM");
        let statistics = nqs
            .exact_statistics(&sector, &bonds, coupling)
            .expect("exact statistics");
        let base = nqs.parameters();
        let mut finite_difference = vec![0.0; base.len()];
        for index in 0..base.len() {
            let step = 1e-6 * (1.0 + base[index].abs());
            let mut plus = base.clone();
            plus[index] += step;
            nqs.set_parameters(&plus).expect("plus point");
            let energy_plus = nqs
                .exact_statistics(&sector, &bonds, coupling)
                .expect("plus statistics")
                .energy;
            let mut minus = base.clone();
            minus[index] -= step;
            nqs.set_parameters(&minus).expect("minus point");
            let energy_minus = nqs
                .exact_statistics(&sector, &bonds, coupling)
                .expect("minus statistics")
                .energy;
            finite_difference[index] = (energy_plus - energy_minus) / (2.0 * step);
        }
        nqs.set_parameters(&base).expect("restore parameters");
        let scale = statistics
            .gradient
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max)
            .max(1e-12);
        let deviation = statistics
            .gradient
            .iter()
            .zip(finite_difference.iter())
            .map(|(analytic, numeric)| (analytic - numeric).abs())
            .fold(0.0_f64, f64::max);
        let relative = deviation / scale;
        println!(
            "W8 gradient n=8 params={} max|g|={scale:.4} max|dE|={deviation:.3e} rel={relative:.3e}",
            base.len()
        );
        assert!(
            relative < 1e-6,
            "analytic gradient vs finite difference: rel = {relative:.3e}"
        );
    }

    // Energies on 8, 10 and 12 sites.
    let mut rows = Vec::new();
    for n_sites in [8usize, 10, 12] {
        let sector = SpinSector::balanced(n_sites).expect("sector");
        let bonds: Vec<(usize, usize)> = (0..n_sites)
            .map(|site| (site, (site + 1) % n_sites))
            .collect();
        let exact = SymmetricEigen::new(dense_heisenberg(&bonds, coupling, &sector))
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let mut nqs = RbmNqs::random(n_sites, n_hidden, 100 + n_sites as u64).expect("RBM");
        let steps = 600;
        let history = nqs
            .train_sr(&sector, &bonds, coupling, steps, 0.02, 1e-2)
            .expect("SR training");
        println!(
            "W8 history n={n_sites} first={:.6} last={:.6} steps={}",
            history[0],
            history[history.len() - 1],
            history.len() - 1
        );
        let energy = *history.last().expect("history");
        let relative_gap = (energy - exact) / exact.abs();
        assert!(
            energy >= exact - 1e-8,
            "n={n_sites}: variational energy {energy} below ED {exact}"
        );
        rows.push((n_sites, exact, energy, relative_gap));
        println!(
            "W8 n={n_sites} ED={exact:.10} NQS={energy:.10} E-E_ED={:.3e} rel={relative_gap:.3e} params={}",
            energy - exact,
            nqs.n_params()
        );
    }
    for (n_sites, _exact, energy, relative_gap) in &rows {
        let tolerance = match *n_sites {
            8 => 1e-4,
            10 => 1e-3,
            _ => 1e-2,
        };
        assert!(
            *relative_gap < tolerance,
            "n={n_sites}: relative gap {relative_gap:.3e} above {tolerance}"
        );
        assert!(energy.is_finite());
    }
}
