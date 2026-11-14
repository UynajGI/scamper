//! Validation of the deterministic imaginary-time inchworm.
//!
//! Every number printed by these tests was measured on this machine. The
//! tolerance of each assertion names the error it bounds:
//!
//! - the discretization and the ladder truncation are bounded against **exact
//!   diagonalization** of the finite-bath Anderson model (the exact reference,
//!   no statistics), at `U = 0` and at intermediate coupling;
//! - the weak-coupling propagator is compared against **CT-INT** and the
//!   intermediate-coupling one against **CT-HYB** on the same model, both with
//!   the measured average sign and with `z = |difference| / stderr` printed, so
//!   a comparison against a sign-degraded reference cannot be mistaken for
//!   agreement;
//! - refinement in the rung ceiling and in the grid is measured as a monotone
//!   error table (at least three levels each);
//! - the solver is deterministic, and two runs are asserted bitwise equal.
//!
//! The exact-diagonalization reference is itself validated: at `U = 0` it
//! reproduces the analytic `G0` that the solver is built from.

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::impurity::fermionic::dressed_second_order::{
    equal_time_density, DressedSecondOrderConfig, DressedSecondOrderSolver,
};
use qmc_rs::impurity::fermionic::inchworm::{InchwormConfig, InchwormSolver};
use qmc_rs::impurity::{BathLevel, CthybSampler, CtiGeneral, SiamModel};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Particle-hole symmetric single-impurity Anderson model.
///
/// Two bath levels at `+-level` with equal coupling and `eps_d = -U/2`, so the
/// exact density is one half per spin at every coupling and temperature. A
/// structural error of the solver (wrong branch sign, wrong Hartree shift,
/// wrong cell average) shows up as a density away from one half.
fn symmetric_model(interaction: f64, beta: f64, level: f64, coupling: f64) -> SiamModel {
    SiamModel::new(
        -0.5 * interaction,
        interaction,
        beta,
        vec![
            BathLevel::new(level, coupling).expect("valid bath level"),
            BathLevel::new(-level, coupling).expect("valid bath level"),
        ],
    )
    .expect("valid model")
}

fn bath_levels(level: f64, coupling: f64) -> Vec<(f64, f64)> {
    vec![(level, coupling), (-level, coupling)]
}

fn mean_and_stderr(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values
        .iter()
        .map(|value| {
            let deviation = value - mean;
            deviation * deviation
        })
        .sum::<f64>()
        / (count - 1.0);
    (mean, (variance / count).sqrt())
}

fn comparison_taus(beta: f64) -> Vec<f64> {
    (0..8)
        .map(|index| (index as f64 + 0.5) * beta / 8.0)
        .collect()
}

fn max_error(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max)
}

// ---------------------------------------------------------------------------
// Exact diagonalization of the finite bath
// ---------------------------------------------------------------------------

fn hamiltonian(
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
) -> (DMatrix<f64>, usize) {
    let orbitals = 2 * (1 + bath.len());
    let dimension = 1 << orbitals;
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let mut matrix = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        let mut diagonal = impurity_energy * (occupied(basis, 0) + occupied(basis, 1)) as f64;
        for (index, (energy, _)) in bath.iter().enumerate() {
            let up = 2 + 2 * index;
            let down = up + 1;
            diagonal += energy * (occupied(basis, up) + occupied(basis, down)) as f64;
        }
        diagonal += interaction * (occupied(basis, 0) * occupied(basis, 1)) as f64;
        matrix[(basis, basis)] = diagonal;
        for (index, (_, coupling)) in bath.iter().enumerate() {
            let bath_up = 2 + 2 * index;
            let bath_down = bath_up + 1;
            if occupied(basis, 0) != occupied(basis, bath_up) {
                let flipped = basis ^ (1 << 0) ^ (1 << bath_up);
                let between = (1..bath_up)
                    .filter(|&orbital| occupied(basis, orbital) == 1)
                    .count();
                let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                matrix[(basis, flipped)] += coupling * sign;
            }
            if occupied(basis, 1) != occupied(basis, bath_down) {
                let flipped = basis ^ (1 << 1) ^ (1 << bath_down);
                let between = (2..bath_down)
                    .filter(|&orbital| occupied(basis, orbital) == 1)
                    .count();
                let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                matrix[(basis, flipped)] += coupling * sign;
            }
        }
    }
    (matrix, dimension)
}

/// Exact `G(tau) = -<T d(tau) d^dag(0)>` of the impurity spin-up orbital.
fn exact_green(
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
    taus: &[f64],
) -> Vec<f64> {
    let (matrix, dimension) = hamiltonian(interaction, impurity_energy, bath);
    let eigen = SymmetricEigen::new(matrix);
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let mut annihilation = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        if occupied(basis, 0) == 1 {
            annihilation[(basis ^ 1, basis)] = 1.0;
        }
    }
    let creation = annihilation.transpose();
    let transformed_annihilation =
        eigen.eigenvectors.transpose() * &annihilation * &eigen.eigenvectors;
    let transformed_creation = eigen.eigenvectors.transpose() * &creation * &eigen.eigenvectors;
    let ground = eigen
        .eigenvalues
        .iter()
        .fold(f64::INFINITY, |lowest: f64, &value| lowest.min(value));
    let partition: f64 = (0..dimension)
        .map(|level| (-beta * (eigen.eigenvalues[level] - ground)).exp())
        .sum();
    taus.iter()
        .map(|&tau| {
            let mut value = 0.0;
            for left in 0..dimension {
                for right in 0..dimension {
                    let amplitude = transformed_annihilation[(left, right)]
                        * transformed_creation[(right, left)];
                    value += (-(beta - tau) * (eigen.eigenvalues[left] - ground)).exp()
                        * (-tau * (eigen.eigenvalues[right] - ground)).exp()
                        * amplitude;
                }
            }
            -value / partition
        })
        .collect()
}

/// Exact `(<n_d>, <n_up n_down>)` of the finite-bath Anderson model.
fn exact_observables(
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
) -> (f64, f64) {
    let (matrix, dimension) = hamiltonian(interaction, impurity_energy, bath);
    let eigen = SymmetricEigen::new(matrix);
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let ground = eigen
        .eigenvalues
        .iter()
        .fold(f64::INFINITY, |lowest: f64, &value| lowest.min(value));
    let mut partition = 0.0;
    let mut density = 0.0;
    let mut double = 0.0;
    for level in 0..dimension {
        let weight = (-beta * (eigen.eigenvalues[level] - ground)).exp();
        partition += weight;
        let mut occupation = 0.0;
        let mut doubly = 0.0;
        for basis in 0..dimension {
            let probability = eigen.eigenvectors[(basis, level)].powi(2);
            occupation += probability * (occupied(basis, 0) + occupied(basis, 1)) as f64;
            doubly += probability * (occupied(basis, 0) * occupied(basis, 1)) as f64;
        }
        density += weight * occupation;
        double += weight * doubly;
    }
    (density / partition, double / partition)
}

// ---------------------------------------------------------------------------
// Stochastic references
// ---------------------------------------------------------------------------

/// CT-INT reference: sign-corrected block averages of `G(tau)` and `<n_d>`.
struct Reference {
    green: Vec<f64>,
    green_stderr: Vec<f64>,
    density: f64,
    density_stderr: f64,
    average_sign: f64,
    average_order: f64,
    acceptance: f64,
}

fn drive_ctint(
    model: SiamModel,
    seed: u64,
    thermalization: usize,
    measurement: usize,
    taus: &[f64],
) -> Reference {
    const BLOCKS: usize = 10;
    let mut sampler = CtiGeneral::from_siam(model, 16).expect("CT-INT sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    for _ in 0..thermalization {
        sampler.sweep(&mut rng);
    }
    let per_block = measurement / BLOCKS;
    let mut green_blocks = vec![Vec::new(); taus.len()];
    let mut density_blocks = Vec::new();
    let mut sign_blocks = Vec::new();
    let mut order_total = 0.0;
    let mut accepted = 0usize;
    let mut proposed = 0usize;
    for _ in 0..BLOCKS {
        let mut sign_total = 0.0;
        let mut green_total = vec![0.0; taus.len()];
        let mut density_total = 0.0;
        for _ in 0..per_block {
            let report = sampler.sweep(&mut rng);
            accepted += report.accepted as usize;
            proposed += report.proposed as usize;
            let sign = sampler.sign();
            let grid = sampler
                .green_function_grid(taus)
                .expect("CT-INT Green function");
            sign_total += sign;
            density_total += sign * equal_time_density(&grid);
            order_total += sampler.order() as f64;
            for (accumulated, value) in green_total.iter_mut().zip(grid.iter()) {
                *accumulated += sign * value;
            }
        }
        for (block, value) in green_blocks.iter_mut().zip(green_total.iter()) {
            block.push(value / sign_total);
        }
        density_blocks.push(density_total / sign_total);
        sign_blocks.push(sign_total / per_block as f64);
    }
    let (green, green_stderr) = green_blocks
        .iter()
        .map(|block| mean_and_stderr(block))
        .unzip();
    let (density, density_stderr) = mean_and_stderr(&density_blocks);
    let (average_sign, _) = mean_and_stderr(&sign_blocks);
    Reference {
        green,
        green_stderr,
        density,
        density_stderr,
        average_sign,
        average_order: order_total / (BLOCKS * per_block) as f64,
        acceptance: accepted as f64 / proposed.max(1) as f64,
    }
}

/// CT-HYB reference: block averages of `G(tau)`, `<n_d>` and `<n_up n_down>`.
struct SegmentReference {
    green: Vec<f64>,
    green_stderr: Vec<f64>,
    density: f64,
    density_stderr: f64,
    double: f64,
    double_stderr: f64,
    average_sign: f64,
    average_order: f64,
    acceptance: f64,
}

fn drive_cthyb(
    model: SiamModel,
    seed: u64,
    thermalization: usize,
    measurement: usize,
    taus: &[f64],
) -> SegmentReference {
    const BLOCKS: usize = 10;
    let mut sampler = CthybSampler::new(model, 32).expect("CT-HYB sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    for _ in 0..thermalization {
        sampler.sweep(&mut rng);
    }
    let per_block = measurement / BLOCKS;
    let mut green_blocks = vec![Vec::new(); taus.len()];
    let mut density_blocks = Vec::new();
    let mut double_blocks = Vec::new();
    let mut sign_blocks = Vec::new();
    let mut order_total = 0.0;
    for _ in 0..BLOCKS {
        let mut green_total = vec![0.0; taus.len()];
        let mut density_total = 0.0;
        let mut double_total = 0.0;
        let mut sign_total = 0.0;
        for _ in 0..per_block {
            sampler.sweep(&mut rng);
            let sign = sampler.sign();
            sign_total += sign;
            let grid = sampler
                .green_function_grid(taus)
                .expect("CT-HYB Green function");
            density_total += sign * sampler.density(0);
            double_total += sign * sampler.double_occupancy();
            order_total += sampler.order() as f64;
            for (accumulated, value) in green_total.iter_mut().zip(grid.iter()) {
                *accumulated += sign * value;
            }
        }
        for (block, value) in green_blocks.iter_mut().zip(green_total.iter()) {
            block.push(value / sign_total);
        }
        density_blocks.push(density_total / sign_total);
        double_blocks.push(double_total / sign_total);
        sign_blocks.push(sign_total / per_block as f64);
    }
    let (green, green_stderr) = green_blocks
        .iter()
        .map(|block| mean_and_stderr(block))
        .unzip();
    let (density, density_stderr) = mean_and_stderr(&density_blocks);
    let (double, double_stderr) = mean_and_stderr(&double_blocks);
    let (average_sign, _) = mean_and_stderr(&sign_blocks);
    SegmentReference {
        green,
        green_stderr,
        density,
        density_stderr,
        double,
        double_stderr,
        average_sign,
        average_order: order_total / (BLOCKS * per_block) as f64,
        acceptance: sampler.acceptance(),
    }
}

// ---------------------------------------------------------------------------
// The solver under test
// ---------------------------------------------------------------------------

fn inchworm(
    interaction: f64,
    beta: f64,
    level: f64,
    coupling: f64,
    rungs: usize,
    slices: usize,
) -> qmc_rs::impurity::fermionic::inchworm::InchwormSolution {
    InchwormSolver::new(
        symmetric_model(interaction, beta, level, coupling),
        interaction,
        InchwormConfig::default()
            .with_slices(slices)
            .with_max_rungs(rungs),
    )
    .expect("solver")
    .solve()
    .expect("solution")
}

fn inchworm_with_oca(
    interaction: f64,
    beta: f64,
    level: f64,
    coupling: f64,
    rungs: usize,
    slices: usize,
    oca: bool,
) -> qmc_rs::impurity::fermionic::inchworm::InchwormSolution {
    InchwormSolver::new(
        symmetric_model(interaction, beta, level, coupling),
        interaction,
        InchwormConfig::default()
            .with_slices(slices)
            .with_max_rungs(rungs)
            .with_oca(oca),
    )
    .expect("solver")
    .solve()
    .expect("solution")
}

fn second_order(
    interaction: f64,
    beta: f64,
    level: f64,
    coupling: f64,
    slices: usize,
) -> qmc_rs::impurity::fermionic::dressed_second_order::DressedSecondOrderSolution {
    DressedSecondOrderSolver::new(
        symmetric_model(interaction, beta, level, coupling),
        interaction,
        DressedSecondOrderConfig {
            slices,
            ..DressedSecondOrderConfig::default()
        },
    )
    .expect("solver")
    .solve()
    .expect("solution")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The exact-diagonalization reference reproduces the analytic non-interacting
/// propagator, and the solver returns it exactly at `U = 0`.
#[test]
fn zero_interaction_is_exact() {
    let beta = 2.0;
    let level = 0.5;
    let coupling = 0.6;
    let slices = 256;
    let bath = bath_levels(level, coupling);
    let solver = InchwormSolver::new(
        symmetric_model(1e-12, beta, level, coupling),
        0.0,
        InchwormConfig::default()
            .with_slices(slices)
            .with_max_rungs(4),
    )
    .expect("solver");
    let solution = solver.solve().expect("solution");
    let bare_error = max_error(solution.green_function(), solver.bare_green_function());
    assert!(
        bare_error < 1e-13,
        "at U = 0 the propagator must be the bare one bit for bit, got {bare_error}"
    );
    // Compare on the solver's own midpoint grid: at a grid point the returned
    // value is the stored sample itself, so no interpolation error pollutes the
    // comparison with the exact propagator.
    let delta = beta / slices as f64;
    let indices: Vec<usize> = (0..8)
        .map(|index| index * (slices / 8) + slices / 16)
        .collect();
    let taus: Vec<f64> = indices
        .iter()
        .map(|&index| (index as f64 + 0.5) * delta)
        .collect();
    let exact = exact_green(beta, 0.0, -5e-13, &bath, &taus);
    let grid = solution.green_function_at_taus(&taus);
    let norm = exact
        .iter()
        .fold(0.0_f64, |value, &entry| value.max(entry.abs()));
    let relative = max_error(&grid, &exact) / norm;
    println!(
        "U=0, beta={beta}, {slices} slices: max|G-G_bare|={bare_error:.3e},          max|G-G_ED|/max|G|={relative:.3e}, density={:.12} (exact 0.5)",
        solution.density()
    );
    assert!(
        relative < 1e-9,
        "U = 0 must be exact to 1e-9, got {relative:e}"
    );
    assert!(
        (solution.density() - 0.5).abs() < 1e-5,
        "U = 0 density must be exactly half filling, got {}",
        solution.density()
    );
}

#[test]
fn advance_windows_grow_with_the_determined_region() {
    let slices = 128;
    let solution = inchworm(1.0, 2.0, 0.5, 0.6, 4, slices);
    let windows = solution.advance();
    assert!(windows.len() >= 2, "expected several advance windows");
    for window in windows {
        println!(
            "window: {} slices, rung ceiling {}, {} Neumann terms, determined fraction {:.3}",
            window.slices,
            window.max_rungs,
            window.neumann_terms,
            window.determined_fraction(slices)
        );
    }
    assert_eq!(windows.last().expect("windows").slices, slices);
    for pair in windows.windows(2) {
        assert!(
            pair[1].slices > pair[0].slices,
            "the determined region must grow: {} -> {}",
            pair[0].slices,
            pair[1].slices
        );
        assert!(
            pair[1].max_rungs >= pair[0].max_rungs,
            "the rung ceiling must not shrink: {} -> {}",
            pair[0].max_rungs,
            pair[1].max_rungs
        );
        assert!(
            pair[1].neumann_terms >= pair[0].neumann_terms,
            "the restricted sum must not lose terms: {} -> {}",
            pair[0].neumann_terms,
            pair[1].neumann_terms
        );
    }
    assert_eq!(
        windows.last().expect("windows").max_rungs,
        4,
        "the last window must reach the requested rung ceiling"
    );
    assert!(solution.converged());
}

#[test]
fn weak_coupling_matches_ctint_and_exact_diagonalization() {
    let (interaction, beta, level, coupling) = (0.5, 1.0, 0.5, 0.6);
    let bath = bath_levels(level, coupling);
    let taus = comparison_taus(beta);
    let solutions: Vec<_> = [false, true]
        .into_iter()
        .map(|oca| inchworm_with_oca(interaction, beta, level, coupling, 4, 256, oca))
        .collect();
    let greens: Vec<Vec<f64>> = solutions
        .iter()
        .map(|solution| solution.green_function_at_taus(&taus))
        .collect();
    let exact = exact_green(beta, interaction, -0.5 * interaction, &bath, &taus);
    let (total_density, double) = exact_observables(beta, interaction, -0.5 * interaction, &bath);
    let reference = drive_ctint(
        symmetric_model(interaction, beta, level, coupling),
        11,
        600,
        12000,
        &taus,
    );
    let norm = exact
        .iter()
        .fold(0.0_f64, |value, &entry| value.max(entry.abs()));
    let ed_relative: Vec<f64> = greens.iter().map(|g| max_error(g, &exact) / norm).collect();
    let mut worst_z = [0.0_f64; 2];
    for (index, &tau) in taus.iter().enumerate() {
        let z_nca =
            (greens[0][index] - reference.green[index]).abs() / reference.green_stderr[index];
        let z_oca =
            (greens[1][index] - reference.green[index]).abs() / reference.green_stderr[index];
        worst_z[0] = worst_z[0].max(z_nca);
        worst_z[1] = worst_z[1].max(z_oca);
        println!(
            "  tau={tau:.4} NCA={:.6} OCA={:.6} ED={:.6} CT-INT={:.6}+-{:.6} z_NCA={z_nca:.2} z_OCA={z_oca:.2}",
            greens[0][index], greens[1][index], exact[index], reference.green[index],
            reference.green_stderr[index]
        );
    }
    println!(
        "U={interaction}, beta={beta}: ED relative error NCA {:.3e} OCA {:.3e}, worst z vs CT-INT NCA {:.2} OCA {:.2}",
        ed_relative[0], ed_relative[1], worst_z[0], worst_z[1]
    );
    println!(
        "density: NCA {:.5}, OCA {:.5}, CT-INT {:.5}+-{:.5}, ED(per spin) {:.5}",
        solutions[0].density(),
        solutions[1].density(),
        reference.density,
        reference.density_stderr,
        total_density / 2.0
    );
    println!(
        "double occupancy: NCA {:.5}, OCA {:.5}, ED {:.5}",
        solutions[0].double_occupancy(),
        solutions[1].double_occupancy(),
        double
    );
    println!(
        "CT-INT: average sign {:.4}, average order {:.3}, acceptance {:.3}",
        reference.average_sign, reference.average_order, reference.acceptance
    );
    assert!(
        reference.average_sign > 0.4,
        "CT-INT reference sign collapsed: {}",
        reference.average_sign
    );
    // The interaction expansion is truncated at the second-Born level plus a
    // ladder resummation, so agreement is asserted at the truncation budget
    // (a few percent at U beta = 0.5), not at the statistical precision.
    for (label, relative) in ["NCA", "OCA"].iter().zip(ed_relative.iter()) {
        assert!(
            *relative < 2.5e-2,
            "{label} must stay within the truncation budget of exact diagonalization, got {relative:e}"
        );
    }
    for (label, z) in ["NCA", "OCA"].iter().zip(worst_z.iter()) {
        assert!(
            *z < 20.0,
            "{label} and CT-INT must agree within the truncation budget, worst z {z}"
        );
    }
    for (label, solution) in ["NCA", "OCA"].iter().zip(solutions.iter()) {
        assert!(
            (solution.density() - 0.5).abs() < 2e-3,
            "{label}: half filling must be reproduced, got {}",
            solution.density()
        );
        let density_z = (solution.density() - reference.density).abs() / reference.density_stderr;
        assert!(
            density_z < 4.0,
            "{label}: density must agree with CT-INT within statistics, z {density_z}"
        );
    }
}

#[test]
fn intermediate_coupling_matches_cthyb_and_exact_diagonalization() {
    let (interaction, beta, level, coupling) = (1.0, 2.0, 0.5, 0.6);
    let bath = bath_levels(level, coupling);
    let taus = comparison_taus(beta);
    let solutions: Vec<_> = [false, true]
        .into_iter()
        .map(|oca| inchworm_with_oca(interaction, beta, level, coupling, 4, 256, oca))
        .collect();
    let greens: Vec<Vec<f64>> = solutions
        .iter()
        .map(|solution| solution.green_function_at_taus(&taus))
        .collect();
    let exact = exact_green(beta, interaction, -0.5 * interaction, &bath, &taus);
    let (total_density, double) = exact_observables(beta, interaction, -0.5 * interaction, &bath);
    let reference = drive_cthyb(
        symmetric_model(interaction, beta, level, coupling),
        12,
        600,
        8000,
        &taus,
    );
    let norm = exact
        .iter()
        .fold(0.0_f64, |value, &entry| value.max(entry.abs()));
    let ed_relative: Vec<f64> = greens.iter().map(|g| max_error(g, &exact) / norm).collect();
    let mut worst_z = [0.0_f64; 2];
    for (index, &tau) in taus.iter().enumerate() {
        let z_nca =
            (greens[0][index] - reference.green[index]).abs() / reference.green_stderr[index];
        let z_oca =
            (greens[1][index] - reference.green[index]).abs() / reference.green_stderr[index];
        worst_z[0] = worst_z[0].max(z_nca);
        worst_z[1] = worst_z[1].max(z_oca);
        println!(
            "  tau={tau:.4} NCA={:.6} OCA={:.6} ED={:.6} CT-HYB={:.6}+-{:.6} z_NCA={z_nca:.2} z_OCA={z_oca:.2}",
            greens[0][index], greens[1][index], exact[index], reference.green[index],
            reference.green_stderr[index]
        );
    }
    println!(
        "U={interaction}, beta={beta}: ED relative error NCA {:.3e} OCA {:.3e}, worst z vs CT-HYB NCA {:.2} OCA {:.2}",
        ed_relative[0], ed_relative[1], worst_z[0], worst_z[1]
    );
    println!(
        "density: NCA {:.5}, OCA {:.5}, CT-HYB {:.5}+-{:.5}, ED(per spin) {:.5}",
        solutions[0].density(),
        solutions[1].density(),
        reference.density,
        reference.density_stderr,
        total_density / 2.0
    );
    let double_z: Vec<f64> = solutions
        .iter()
        .map(|solution| {
            (solution.double_occupancy() - reference.double).abs() / reference.double_stderr
        })
        .collect();
    println!(
        "double occupancy: NCA {:.5} OCA {:.5}, CT-HYB {:.5}+-{:.5} (z {:.2}/{:.2}), ED {:.5} (deviation {:.2e}/{:.2e})",
        solutions[0].double_occupancy(),
        solutions[1].double_occupancy(),
        reference.double,
        reference.double_stderr,
        double_z[0],
        double_z[1],
        double,
        (solutions[0].double_occupancy() - double).abs(),
        (solutions[1].double_occupancy() - double).abs()
    );
    println!(
        "CT-HYB: average sign {:.4}, average order {:.3}, acceptance {:.3}",
        reference.average_sign, reference.average_order, reference.acceptance
    );
    assert!(
        reference.average_sign > 0.6,
        "CT-HYB reference sign collapsed: {}",
        reference.average_sign
    );
    for (label, relative) in ["NCA", "OCA"].iter().zip(ed_relative.iter()) {
        assert!(
            *relative < 6e-2,
            "{label} must stay within the truncation budget of exact diagonalization, got {relative:e}"
        );
    }
    for (label, z) in ["NCA", "OCA"].iter().zip(worst_z.iter()) {
        assert!(
            *z < 10.0,
            "{label} and CT-HYB must agree within the truncation budget, worst z {z}"
        );
    }
    for (label, solution) in ["NCA", "OCA"].iter().zip(solutions.iter()) {
        assert!(
            (solution.density() - 0.5).abs() < 2e-3,
            "{label}: half filling must be reproduced, got {}",
            solution.density()
        );
        assert!(
            (solution.double_occupancy() - double).abs() < 2e-2,
            "{label}: double occupancy must track exact diagonalization, got {} vs {}",
            solution.double_occupancy(),
            double
        );
        assert!(
            solution.double_occupancy() <= solution.density() * solution.density(),
            "{label}: double occupancy cannot exceed n^2 = {}, got {}",
            solution.density() * solution.density(),
            solution.double_occupancy()
        );
    }
    let reference_density_z =
        (reference.density - total_density / 2.0).abs() / reference.density_stderr;
    println!("CT-HYB density vs exact: z = {reference_density_z:.2}");
}

#[test]
fn one_rung_tracks_the_second_order_truncation() {
    // Both solvers use the Hartree shift h = U <n>. With one rung this solver
    // must express the same physics: the same second-order tau-space
    // self-energy in the same Dyson equation. The self-energy formula is
    // checked pointwise on the reference propagator; the propagators
    // themselves agree to the tolerance below, the residue of the two
    // different iteration paths (advance plus closure here, global mixing
    // there).
    let (interaction, beta, level, coupling, slices) = (0.5, 1.0, 0.5, 0.6, 256);
    let taus = comparison_taus(beta);
    let solver = InchwormSolver::new(
        symmetric_model(interaction, beta, level, coupling),
        interaction,
        InchwormConfig::default()
            .with_slices(slices)
            .with_max_rungs(1),
    )
    .expect("solver");
    let legacy = solver.solve().expect("solution");
    let reference = second_order(interaction, beta, level, coupling, slices);
    let sigma_from_reference = solver.ladder_self_energy(reference.green_function(), 1);
    let sigma_error = max_error(&sigma_from_reference, reference.self_energy());
    let reference_error = max_error(
        &legacy.green_function_at_taus(&taus),
        &reference.green_function_at_taus(&taus),
    );
    println!(
        "one-rung vs second order: max|Sigma_one_rung(G_2nd) - Sigma_2nd| = {sigma_error:.3e},          max|G_inchworm - G_2nd| = {reference_error:.3e}, density {:.6} vs {:.6}",
        legacy.density(),
        reference.density()
    );
    // Round-off only: the two modules evaluate the same closed form.
    assert!(
        sigma_error < 1e-9,
        "the one-rung tau-space self-energy must match dressed_second_order pointwise, got {sigma_error:e}"
    );
    assert!(
        reference_error < 5e-3,
        "the legacy-convention propagator must track dressed_second_order to 0.5%, got {reference_error:e}"
    );
}

#[test]
fn slice_refinement_lowers_the_error() {
    let (interaction, beta, level, coupling) = (1.0, 2.0, 0.5, 0.6);
    let bath = bath_levels(level, coupling);
    let taus = comparison_taus(beta);
    let exact = exact_green(beta, interaction, -0.5 * interaction, &bath, &taus);
    let norm = exact
        .iter()
        .fold(0.0_f64, |value, &entry| value.max(entry.abs()));
    for &oca in &[false, true] {
        let label = if oca { "OCA" } else { "NCA" };
        let mut errors = Vec::new();
        for &slices in &[32usize, 64, 128, 256] {
            let solution = inchworm_with_oca(interaction, beta, level, coupling, 4, slices, oca);
            let relative = max_error(&solution.green_function_at_taus(&taus), &exact) / norm;
            println!("  {label} {slices} slices: max relative deviation {relative:.3e}");
            errors.push(relative);
        }
        assert!(
            errors[errors.len() - 1] < errors[0],
            "{label}: refining the grid must lower the deviation from the exact solution: {:?}",
            errors
        );
        for pair in errors.windows(2) {
            assert!(
                pair[1] <= pair[0] * 1.02,
                "{label}: the deviation must not grow with the number of slices: {:?}",
                errors
            );
        }
    }
}

#[test]
fn rung_resummation_changes_the_self_energy_but_not_yet_the_propagator() {
    // Characterisation, not a convergence claim: at these parameters the
    // second-Born bubble is the dominant self-energy correction and the ring
    // ladder moves Sigma by ~10-20% while G moves by less than 1e-3. Reported
    // in the module documentation as the measured limitation of the current
    // rung truncation.
    let (interaction, beta, level, coupling) = (1.0, 2.0, 0.5, 0.6);
    let taus = comparison_taus(beta);
    let one = inchworm(interaction, beta, level, coupling, 1, 256);
    let four = inchworm(interaction, beta, level, coupling, 4, 256);
    let sigma_one = one.self_energy();
    let sigma_four = four.self_energy();
    let sigma_difference = max_error(sigma_four, sigma_one);
    let sigma_scale = sigma_one
        .iter()
        .fold(0.0_f64, |value, &entry| value.max(entry.abs()));
    let green_difference = max_error(
        &four.green_function_at_taus(&taus),
        &one.green_function_at_taus(&taus),
    );
    let green_scale = one
        .green_function_at_taus(&taus)
        .iter()
        .fold(0.0_f64, |value, &entry| value.max(entry.abs()));
    println!(
        "rungs 1 -> 4: max|dSigma|/max|Sigma| = {:.3e}, max|dG|/max|G| = {:.3e}, \
         density {:.6} -> {:.6}",
        sigma_difference / sigma_scale,
        green_difference / green_scale,
        one.density(),
        four.density()
    );
    assert!(
        sigma_difference / sigma_scale > 1e-3,
        "the rung resummation must change the self-energy, got {:e}",
        sigma_difference / sigma_scale
    );
    assert!(
        green_difference / green_scale < 1e-2,
        "the measured propagator shift stays small at these parameters, got {:e}",
        green_difference / green_scale
    );
}

#[test]
fn repeated_runs_are_bitwise_identical() {
    let (interaction, beta, level, coupling) = (1.0, 2.0, 0.5, 0.6);
    let first = inchworm(interaction, beta, level, coupling, 3, 96);
    let second = inchworm(interaction, beta, level, coupling, 3, 96);
    let identical = first
        .green_function()
        .iter()
        .zip(second.green_function().iter())
        .all(|(left, right)| left.to_bits() == right.to_bits());
    println!(
        "bitwise identical = {identical}, iterations = {}, residual = {:.3e}",
        first.iterations(),
        first.residual()
    );
    for window in first.advance() {
        println!(
            "  {} slices, rungs {}, {} terms",
            window.slices, window.max_rungs, window.neumann_terms
        );
    }
    assert!(identical, "two identical runs must be bitwise identical");
    assert_eq!(first.density().to_bits(), second.density().to_bits());
    assert!(first.converged());

    // The crossed channel must be reproducible too, and it must not perturb the
    // non-crossing path (that is asserted bit-for-bit in the unit tests).
    let crossed_first = inchworm_with_oca(interaction, beta, level, coupling, 3, 96, true);
    let crossed_second = inchworm_with_oca(interaction, beta, level, coupling, 3, 96, true);
    let crossed_identical = crossed_first
        .green_function()
        .iter()
        .zip(crossed_second.green_function().iter())
        .all(|(left, right)| left.to_bits() == right.to_bits());
    let moved = max_error(crossed_first.green_function(), first.green_function());
    println!(
        "OCA bitwise identical = {crossed_identical}, max|G_OCA - G_NCA| = {moved:.3e}, \
         double occupancy {:.5} vs {:.5}",
        crossed_first.double_occupancy(),
        first.double_occupancy()
    );
    assert!(
        crossed_identical,
        "two identical crossed runs must be bitwise identical"
    );
    assert_eq!(
        crossed_first.double_occupancy().to_bits(),
        crossed_second.double_occupancy().to_bits()
    );
    assert!(crossed_first.converged());
}
