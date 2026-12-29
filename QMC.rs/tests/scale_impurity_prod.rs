#![cfg(not(debug_assertions))]
//! Production-scale evidence for the two F2 impurity work items.
//!
//! Run with
//!
//! ```text
//! CARGO_INCREMENTAL=0 cargo test --release -p qmc-rs \
//!     --test scale_impurity_prod -- --nocapture
//! ```
//!
//! The file is compiled to an **empty test target** in debug builds
//! (`#![cfg(not(debug_assertions))]`), so the workspace test count and the
//! ignored-test count are unchanged; only a release build runs these anchors.
//!
//! Every number printed here was measured on the machine that ran the release
//! gate. Each anchor prints its wall clock and the cost of one unit of work
//! (one `solve()`, or one DMFT outer iteration), so a release run doubles as a
//! coarse performance record and a regression on either cost shows up as a
//! changed number rather than only as a slower suite.
//!
//! # What is anchored
//!
//! **F2-W1, imaginary-time inchworm** ([`InchwormSolver`], one rung, i.e. the
//! dressed second-Born / NCA self-energy) on the particle-hole symmetric
//! two-level SIAM (`eps_d = -U/2`, bath `[(-0.5, 0.6), (0.5, 0.6)]`):
//!
//! * `U = 0.5`, `beta = 1`, 256 slices -- density inside `[0.45, 0.55]`, and
//!   the relative deviation from exact diagonalization (ED) of the same
//!   six-orbital bath below `5e-2`;
//! * `U = 1`, `beta = 2`, 256 slices -- the documented default configuration,
//!   with the relative `G(tau)` error against ED below `2e-2`;
//! * `U = 1`, `beta = 2`, 512 slices -- the same ED budget, plus a discrepancy
//!   against the 256-slice run below `5e-3`, which is the measured
//!   discretization plateau: doubling the grid must not move the answer.
//!
//! **F2-W2, DMFT self-consistency** ([`DmftConfig<BetheLattice>`] with
//! [`SecondOrderSolver`]):
//!
//! * `U = 0`, `beta = 8` -- the exact non-interacting fixed point: residual
//!   below `1e-12`, at most 10 outer iterations, density `0.5 +- 1e-9`;
//! * `U = 1`, `beta = 8` -- residual below `1e-10`, at most 200 outer
//!   iterations, finite density strictly inside `(0, 1)`;
//! * three mixing parameters (`0.2`, `0.5`, `0.8`) all converging below
//!   `1e-10` within 400 iterations, with the iteration count *measured* to
//!   depend on the mixing (a loop whose stopping rule ignored the mixing would
//!   return the same count three times).
//!
//! The ED reference is the exact, statistics-free comparison for the finite
//! bath the solvers are handed, so a systematic error of the truncation shows
//! up as a deviation and not as a widened error bar. It is built in this file
//! from the same Hamiltonian that constructs the [`SiamModel`].

use std::time::{Duration, Instant};

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::impurity::fermionic::dmft::{solve, BetheLattice, DmftConfig, SecondOrderSolver};
use qmc_rs::impurity::fermionic::inchworm::{InchwormConfig, InchwormSolution, InchwormSolver};
use qmc_rs::impurity::{BathLevel, SiamModel};

/// Bath level of the two-level SIAM; `eps_d = -U/2` makes the model
/// particle-hole symmetric, so the exact density is one half per spin.
const LEVEL: f64 = 0.5;
/// Hybridization of each bath level.
const COUPLING: f64 = 0.6;
/// Wall-clock budget of one inchworm solve. The measured cost is four orders of
/// magnitude below it; the assertion exists to catch a complexity regression,
/// not to track the load of the machine.
const SOLVE_BUDGET: Duration = Duration::from_secs(60);

fn symmetric_model(interaction: f64, beta: f64) -> SiamModel {
    SiamModel::new(
        -0.5 * interaction,
        interaction,
        beta,
        vec![
            BathLevel::new(LEVEL, COUPLING).expect("valid bath level"),
            BathLevel::new(-LEVEL, COUPLING).expect("valid bath level"),
        ],
    )
    .expect("valid model")
}

fn bath_levels() -> Vec<(f64, f64)> {
    vec![(LEVEL, COUPLING), (-LEVEL, COUPLING)]
}

/// One production-size inchworm solve, timed.
fn inchworm(
    interaction: f64,
    beta: f64,
    slices: usize,
    rungs: usize,
) -> (InchwormSolution, Duration) {
    let solver = InchwormSolver::new(
        symmetric_model(interaction, beta),
        interaction,
        InchwormConfig::default()
            .with_slices(slices)
            .with_max_rungs(rungs),
    )
    .expect("solver");
    let start = Instant::now();
    let solution = solver.solve().expect("solution");
    (solution, start.elapsed())
}

fn comparison_taus(beta: f64) -> Vec<f64> {
    (0..8)
        .map(|index| (index as f64 + 0.5) * beta / 8.0)
        .collect()
}

fn max_abs(values: &[f64]) -> f64 {
    values
        .iter()
        .fold(0.0_f64, |norm, &value| norm.max(value.abs()))
}

fn max_error(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max)
}

// ---------------------------------------------------------------------------
// Exact diagonalization of the finite bath (64 states)
// ---------------------------------------------------------------------------

/// Hamiltonian of the two-orbital impurity plus the two bath levels, in the
/// occupation-number basis of the six spin orbitals.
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

/// Exact `(<n_d> per spin, <n_up n_down>)` of the finite-bath Anderson model.
///
/// The trace sums both spin species, so the occupancy is halved to match the
/// per-spin convention of [`InchwormSolution::density`] and [`DmftReport::occupancy`];
/// the double occupancy is a single `<n_up n_down>` and is *not* halved.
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
    // `occupation` counts both spins; the solver reports one spin species.
    (0.5 * density / partition, double / partition)
}

// ---------------------------------------------------------------------------
// F2-W1: imaginary-time inchworm at production size
// ---------------------------------------------------------------------------

#[test]
fn inchworm_u0p5_beta1_256_slices_matches_exact_diagonalization() {
    let (interaction, beta, slices) = (0.5, 1.0, 256usize);
    let (solution, elapsed) = inchworm(interaction, beta, slices, 1);
    let bath = bath_levels();
    let (ed_density, ed_double) = exact_observables(beta, interaction, -0.5 * interaction, &bath);
    let taus = comparison_taus(beta);
    let exact = exact_green(beta, interaction, -0.5 * interaction, &bath, &taus);
    let grid = solution.green_function_at_taus(&taus);
    let norm = max_abs(&exact);
    let green_error = max_error(&grid, &exact) / norm;
    let density_error = (solution.density() - ed_density).abs() / ed_density;
    println!(
        "F2-W1 U=0.5 beta=1 slices={slices} rungs=1: solve in {elapsed:?}, \
         {:.3} ms/solve",
        elapsed.as_secs_f64() * 1e3
    );
    println!(
        "  density {:.6} (ED {:.6}, relative {:.3e}), double occupancy {:.6} (ED {:.6})",
        solution.density(),
        ed_density,
        density_error,
        solution.double_occupancy(),
        ed_double
    );
    println!(
        "  closure: {} iterations, residual {:.3e}, converged {}, {} advance windows",
        solution.iterations(),
        solution.residual(),
        solution.converged(),
        solution.advance().len()
    );
    println!("  max|G-ED|/max|G| = {green_error:.3e}");
    assert!(
        (0.45..=0.55).contains(&solution.density()),
        "density must stay in [0.45, 0.55], got {}",
        solution.density()
    );
    assert!(
        density_error <= 5e-2,
        "density must match ED within 5e-2, got {density_error:e}"
    );
    assert!(
        green_error <= 5e-2,
        "Green's function must match ED within 5e-2, got {green_error:e}"
    );
    assert!(solution.converged(), "the closure must converge");
    assert!(
        elapsed < SOLVE_BUDGET,
        "one solve must stay below {SOLVE_BUDGET:?}, took {elapsed:?}"
    );
}

#[test]
fn inchworm_u1_beta2_256_slices_default_configuration() {
    // The documented default configuration: 256 slices, one rung, no OCA.
    let (interaction, beta, slices) = (1.0, 2.0, 256usize);
    let (solution, elapsed) = inchworm(interaction, beta, slices, 1);
    let bath = bath_levels();
    let (ed_density, ed_double) = exact_observables(beta, interaction, -0.5 * interaction, &bath);
    let taus = comparison_taus(beta);
    let exact = exact_green(beta, interaction, -0.5 * interaction, &bath, &taus);
    let grid = solution.green_function_at_taus(&taus);
    let norm = max_abs(&exact);
    let green_error = max_error(&grid, &exact) / norm;
    println!(
        "F2-W1 U=1 beta=2 slices={slices} rungs=1 (default): solve in {elapsed:?}, \
         {:.3} ms/solve",
        elapsed.as_secs_f64() * 1e3
    );
    println!(
        "  density {:.6} (ED {:.6}), double occupancy {:.6} (ED {:.6})",
        solution.density(),
        ed_density,
        solution.double_occupancy(),
        ed_double
    );
    println!(
        "  closure: {} iterations, residual {:.3e}, converged {}",
        solution.iterations(),
        solution.residual(),
        solution.converged()
    );
    println!("  max|G-ED|/max|G| = {green_error:.3e}");
    assert!(
        (0.45..=0.55).contains(&solution.density()),
        "density must stay in [0.45, 0.55], got {}",
        solution.density()
    );
    // Budget of the one-rung truncation at `U beta = 2` (measured `3.8e-3`).
    assert!(
        green_error <= 2e-2,
        "Green's function must match ED within 2e-2, got {green_error:e}"
    );
    assert!(solution.converged(), "the closure must converge");
    assert!(
        elapsed < SOLVE_BUDGET,
        "one solve must stay below {SOLVE_BUDGET:?}, took {elapsed:?}"
    );
}

#[test]
fn inchworm_slice_refinement_is_a_plateau_at_512_slices() {
    let (interaction, beta) = (1.0, 2.0);
    let (coarse, coarse_elapsed) = inchworm(interaction, beta, 256, 1);
    let (fine, fine_elapsed) = inchworm(interaction, beta, 512, 1);
    let bath = bath_levels();
    let taus = comparison_taus(beta);
    let exact = exact_green(beta, interaction, -0.5 * interaction, &bath, &taus);
    let norm = max_abs(&exact);
    let coarse_grid = coarse.green_function_at_taus(&taus);
    let fine_grid = fine.green_function_at_taus(&taus);
    let coarse_error = max_error(&coarse_grid, &exact) / norm;
    let fine_error = max_error(&fine_grid, &exact) / norm;
    let grid_change = max_error(&fine_grid, &coarse_grid) / norm;
    let density_change = (fine.density() - coarse.density()).abs();
    println!(
        "F2-W1 U=1 beta=2 slice refinement: 256 slices {coarse_elapsed:?} \
         ({:.3} ms), 512 slices {fine_elapsed:?} ({:.3} ms), cost ratio {:.2}x",
        coarse_elapsed.as_secs_f64() * 1e3,
        fine_elapsed.as_secs_f64() * 1e3,
        fine_elapsed.as_secs_f64() / coarse_elapsed.as_secs_f64()
    );
    println!(
        "  max|G-ED|/max|G|: 256 {coarse_error:.3e} -> 512 {fine_error:.3e}; \
         |G_512-G_256|/max|G| {grid_change:.3e}; |n_512-n_256| {density_change:.3e}"
    );
    println!(
        "  density: 256 {:.6}, 512 {:.6} (exact 0.5)",
        coarse.density(),
        fine.density()
    );
    assert!(
        fine_error <= 2e-2,
        "512 slices must match ED within 2e-2, got {fine_error:e}"
    );
    assert!(
        grid_change <= 5e-3,
        "the discretization must be a plateau: |G_512-G_256|/max|G| = {grid_change:e}"
    );
    assert!(
        density_change <= 5e-3,
        "the density must be a plateau: |n_512-n_256| = {density_change:e}"
    );
    assert!(
        fine_elapsed < SOLVE_BUDGET && coarse_elapsed < SOLVE_BUDGET,
        "each solve must stay below {SOLVE_BUDGET:?}"
    );
}

// ---------------------------------------------------------------------------
// F2-W2: DMFT self-consistency at production size
// ---------------------------------------------------------------------------

#[test]
fn dmft_u0_beta8_reproduces_the_noninteracting_fixed_point() {
    let (beta, half_bandwidth, interaction) = (8.0, 1.0, 0.0);
    let lattice = BetheLattice::new(half_bandwidth).expect("lattice");
    let config = DmftConfig::new(beta, lattice.half_bandwidth(), interaction, 0.0)
        .expect("config")
        .half_filling()
        .with_grid(128)
        .with_tolerance(1e-12)
        .expect("tolerance");
    let mut solver = SecondOrderSolver::new(1024).expect("solver");
    let start = Instant::now();
    let report = solve(&config, &mut solver).expect("dmft");
    let elapsed = start.elapsed();
    let residual = report.final_residual();
    println!(
        "F2-W2 U=0 beta={beta} half_bandwidth={half_bandwidth}: solve in {elapsed:?}, \
         {} outer iterations ({:.3} ms/iteration), residual {residual:.3e}",
        report.iterations(),
        elapsed.as_secs_f64() * 1e3 / report.iterations() as f64
    );
    println!(
        "  density {:.12} (exact 0.5), converged {}, solver {}",
        report.occupancy, report.converged, report.solver
    );
    assert!(report.converged, "the U = 0 loop must converge");
    assert!(
        residual < 1e-12,
        "the U = 0 residual must be below 1e-12, got {residual:e}"
    );
    assert!(
        report.iterations() <= 10,
        "the U = 0 fixed point must be reached in at most 10 iterations, took {}",
        report.iterations()
    );
    assert!(
        (report.occupancy - 0.5).abs() < 1e-9,
        "the U = 0 density must be 0.5, got {}",
        report.occupancy
    );
}

#[test]
fn dmft_u1_beta8_converges_at_production_scale() {
    let (beta, half_bandwidth, interaction) = (8.0, 1.0, 1.0);
    let lattice = BetheLattice::new(half_bandwidth).expect("lattice");
    let config = DmftConfig::new(beta, lattice.half_bandwidth(), interaction, 0.0)
        .expect("config")
        .half_filling()
        .with_grid(128)
        .with_tolerance(1e-10)
        .expect("tolerance")
        .with_max_iterations(400);
    let mut solver = SecondOrderSolver::new(1024).expect("solver");
    let start = Instant::now();
    let report = solve(&config, &mut solver).expect("dmft");
    let elapsed = start.elapsed();
    let residual = report.final_residual();
    let per_iteration = elapsed.as_secs_f64() * 1e3 / report.iterations() as f64;
    println!(
        "F2-W2 U=1 beta={beta} half_bandwidth={half_bandwidth} mixing={}: solve in {elapsed:?}, \
         {} outer iterations, {per_iteration:.3} ms/iteration",
        config.mixing(),
        report.iterations()
    );
    println!(
        "  density {:.9} (exact 0.5), residual {residual:.3e}, converged {}",
        report.occupancy, report.converged
    );
    assert!(report.converged, "the U = 1 loop must converge");
    assert!(
        residual < 1e-10,
        "the U = 1 residual must be below 1e-10, got {residual:e}"
    );
    assert!(
        report.iterations() <= 200,
        "the U = 1 loop must converge in at most 200 iterations, took {}",
        report.iterations()
    );
    assert!(
        report.occupancy.is_finite() && report.occupancy > 0.0 && report.occupancy < 1.0,
        "the U = 1 density must be finite and inside (0, 1), got {}",
        report.occupancy
    );
}

#[test]
fn dmft_mixing_sweep_converges_and_the_iteration_count_depends_on_it() {
    let (beta, half_bandwidth, interaction) = (8.0, 1.0, 1.0);
    let lattice = BetheLattice::new(half_bandwidth).expect("lattice");
    let mut counts = Vec::new();
    for mixing in [0.2, 0.5, 0.8] {
        let config = DmftConfig::new(beta, lattice.half_bandwidth(), interaction, 0.0)
            .expect("config")
            .half_filling()
            .with_grid(128)
            .with_tolerance(1e-10)
            .expect("tolerance")
            .with_max_iterations(400)
            .with_mixing(mixing)
            .expect("mixing");
        let mut solver = SecondOrderSolver::new(1024).expect("solver");
        let start = Instant::now();
        let report = solve(&config, &mut solver).expect("dmft");
        let elapsed = start.elapsed();
        let residual = report.final_residual();
        let per_iteration = elapsed.as_secs_f64() * 1e3 / report.iterations() as f64;
        println!(
            "F2-W2 mixing={mixing}: {elapsed:?} total, {} iterations, \
             {per_iteration:.3} ms/iteration, residual {residual:.3e}, density {:.9}",
            report.iterations(),
            report.occupancy
        );
        assert!(
            report.converged,
            "mixing {mixing} must converge, stopped at {} iterations with residual {residual:e}",
            report.iterations()
        );
        assert!(
            residual < 1e-10,
            "mixing {mixing} must reach 1e-10, got {residual:e}"
        );
        assert!(
            report.iterations() <= 400,
            "mixing {mixing} must converge within 400 iterations, took {}",
            report.iterations()
        );
        counts.push(report.iterations());
    }
    println!("F2-W2 iteration counts by mixing (0.2, 0.5, 0.8): {counts:?}");
    assert!(
        counts.iter().any(|&count| count != counts[0]),
        "the iteration count must depend on the mixing, got {counts:?}"
    );
}
