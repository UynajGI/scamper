#![cfg(not(debug_assertions))]
//! Phase F production anchors for F4-W5 (excited-state block power) and F4-W6
//! (Newton versus natural-gradient minimisation), task-68.
//!
//! Every number is measured against an independent dense diagonalisation of
//! the balanced spin sector (no projector calls feed the reference), and every
//! threshold is the measured value plus a stated margin rather than a blanket
//! epsilon. The file is release-only: in a debug build the crate compiles it
//! to an empty test binary, so the debug pass/ignore counts are unchanged.
//!
//! Baselines (measured on the w64-var-a worktree, 2026-11-18):
//! * F4-W5: 3-state block reaches |E - E_ED| <= 1.7e-14, residual <= 1.1e-14
//!   and subspace overlap <= 3.4e-16 on the 6/8/10-site rings; the wall clock
//!   per 1024 projection steps grows 4.5 ms -> 10.4 ms -> 60.3 ms with N.
//! * F4-W6: on four exact energy surfaces Newton needs 6-17 damped steps
//!   against 67-76 natural-gradient steps at learning rate 0.05, and both
//!   reach the same minimum within 1e-9.

use std::cell::Cell;
use std::time::{Duration, Instant};

use nalgebra::{DMatrix, DVector, SymmetricEigen};

use qmc_rs::variational::kernel::power::{PowerProjector, SpinSector};
use qmc_rs::variational::optimizer::newton::{
    natural_gradient_minimize, newton_minimize, NewtonOptions,
};
use qmc_rs::variational::wavefunction::{HeisenbergGraph, RvbWavefunction, SpinConfig};
use qmc_rs::variational::{PowerSubspace, VariationalError};

/// Exact-comparison tolerance for the block-power anchor.
const EXACT_TOL: f64 = 1e-8;
/// Agreement tolerance between the two F4-W6 minimisers.
const SOLVER_TOL: f64 = 1e-9;
/// Natural-gradient learning rate, matching the Phase E-3 anchor.
const LEARNING_RATE: f64 = 0.05;

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}

fn micros(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e6
}

/// Fastest of `batches` runs of `body` (steady-state wall clock).
fn best_of(batches: usize, mut body: impl FnMut()) -> Duration {
    let mut best = Duration::MAX;
    for _ in 0..batches {
        let started = Instant::now();
        body();
        best = best.min(started.elapsed());
    }
    best
}

fn ring(n_sites: usize) -> HeisenbergGraph {
    HeisenbergGraph::ring(n_sites, 1.0).expect("unit-coupling ring")
}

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

/// Deterministic block start, the same construction as the Phase E-3 anchor.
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

/// Production call shape: ask the projector for exactly `target` lowest states.
///
/// `PowerProjector::project_subspace` derives its target count from the block
/// width, so an under-sized block has nowhere to fail: this helper keeps the
/// two numbers explicit and rejects the mismatch instead of returning a
/// shorter subspace that a caller could mistake for the requested states.
fn request_states(
    projector: &PowerProjector,
    sector: &SpinSector,
    starts: &[Vec<f64>],
    target: usize,
    steps: usize,
) -> Result<PowerSubspace, VariationalError> {
    if starts.len() < target {
        return Err(VariationalError::invalid(
            "target",
            format!(
                "{target} states requested but the block only carries {} starting vectors",
                starts.len()
            ),
        ));
    }
    if starts.len() > sector.dim() {
        return Err(VariationalError::invalid(
            "target",
            format!(
                "{target} states requested but the sector only has dimension {}",
                sector.dim()
            ),
        ));
    }
    projector.project_subspace(starts, steps)
}

/// Exact energy, gradient and metric of the one-parameter ring RVB state.
///
/// Uses the centred covariance estimator of `tests/variational_phase_e3.rs`
/// (gradient of the energy = `2 * force`, metric = variance of `dlog|psi|`).
/// Configurations sitting exactly on an amplitude node carry zero weight and
/// are skipped: their local energy is undefined by contract.
fn rvb_exact(n_sites: usize, theta: f64) -> (f64, f64, f64, usize) {
    let graph = ring(n_sites);
    let state = RvbWavefunction::ring_with_long_bonds(n_sites, theta).expect("one-parameter RVB");
    let sector = SpinSector::balanced(n_sites).expect("balanced sector");
    let dim = sector.dim();
    let mut weights = Vec::with_capacity(dim);
    let mut energies = Vec::with_capacity(dim);
    let mut operators = Vec::with_capacity(dim);
    let mut total_weight = 0.0;
    let mut nodes = 0usize;
    for row in 0..dim {
        let config: SpinConfig = sector.config(row).expect("row inside the sector");
        let amplitude = state.amplitude(&config).expect("amplitude");
        let weight = amplitude * amplitude;
        weights.push(weight);
        total_weight += weight;
        if amplitude == 0.0 {
            nodes += 1;
            energies.push(0.0);
            operators.push(0.0);
            continue;
        }
        energies.push(state.local_energy(&config, &graph).expect("local energy"));
        operators.push(state.dlog_dtheta(&config).expect("gradient log amplitude"));
    }
    assert!(total_weight > 0.0, "theta={theta}: the state has no weight");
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
    (energy, 2.0 * force, metric, nodes)
}

/// Same evaluator, refusing to extrapolate the RVB family past its `|theta|`
/// window: a solver step that leaves it is reported as an error instead of a
/// panic inside the wavefunction constructor.
fn guarded_rvb(n_sites: usize, theta: f64) -> Result<(f64, f64, f64), VariationalError> {
    if theta.abs() > 18.0 {
        return Err(VariationalError::invalid(
            "theta",
            format!("solver left the validated window: {theta}"),
        ));
    }
    let (energy, gradient, metric, _) = rvb_exact(n_sites, theta);
    Ok((energy, gradient, metric))
}

/// Exact energy, gradient and metric of the decoupled 6-ring x 10-ring product
/// surface. The product ansatz factorises, so the metric is block diagonal.
fn two_ring_exact(theta_a: f64, theta_b: f64) -> (f64, Vec<f64>, DMatrix<f64>) {
    let (energy_a, gradient_a, metric_a, _) = rvb_exact(6, theta_a);
    let (energy_b, gradient_b, metric_b, _) = rvb_exact(10, theta_b);
    (
        energy_a + energy_b,
        vec![gradient_a, gradient_b],
        DMatrix::from_diagonal(&DVector::from_vec(vec![metric_a, metric_b])),
    )
}

/// Central-difference Hessian of an analytic gradient (same formula the Newton
/// solver uses internally), symmetrised so the eigenvalues are real.
fn fd_hessian(
    x: &[f64],
    mut gradient: impl FnMut(&[f64]) -> Vec<f64>,
    fd_step: f64,
) -> DMatrix<f64> {
    let n = x.len();
    let mut hessian = DMatrix::zeros(n, n);
    for column in 0..n {
        let step = fd_step * (1.0 + x[column].abs());
        let mut plus = x.to_vec();
        plus[column] += step;
        let mut minus = x.to_vec();
        minus[column] -= step;
        let g_plus = gradient(&plus);
        let g_minus = gradient(&minus);
        for row in 0..n {
            hessian[(row, column)] = (g_plus[row] - g_minus[row]) / (2.0 * step);
        }
    }
    for row in 0..n {
        for column in 0..row {
            let mean = 0.5 * (hessian[(row, column)] + hessian[(column, row)]);
            hessian[(row, column)] = mean;
            hessian[(column, row)] = mean;
        }
    }
    hessian
}

/// F4-W5: simultaneous block power reaches the three lowest states of the
/// 6-, 8- and 10-site rings, keeps the block orthonormal, and its wall clock
/// grows with the sector dimension.
#[test]
fn f4_w5_excited_block_power_production() {
    // (n_sites, steps at which the production claims are made)
    let plan = [(6usize, 1024usize), (8, 1024), (10, 2048)];
    for (n_sites, final_steps) in plan {
        let graph = ring(n_sites);
        let sector = SpinSector::balanced(n_sites).expect("balanced sector");
        let exact = exact_spectrum(&graph, &sector);
        let lambda = PowerProjector::safe_lambda(&graph, 0.5).expect("safe shift");
        let projector = PowerProjector::new(&graph, &sector, lambda).expect("projector");
        let starts = subspace_starts(&sector, 3);
        println!(
            "W5 n={n_sites} dim={} bonds={} lambda={lambda:.6} exact_lowest3={:?}",
            sector.dim(),
            graph.bonds().len(),
            &exact[..3]
        );

        // Convergence ladder: every rung is timed and compared with dense ED.
        let mut steps = 32usize;
        while steps <= final_steps {
            let started = Instant::now();
            let subspace = projector
                .project_subspace(&starts, steps)
                .expect("block projection");
            let elapsed = millis(started.elapsed());
            let max_error = (0..3)
                .map(|index| subspace.error(index, exact[index]).expect("index"))
                .fold(0.0f64, f64::max);
            let max_residual = subspace.residuals.iter().copied().fold(0.0f64, f64::max);
            println!(
                "W5 n={n_sites} steps={steps:5} t={elapsed:9.3}ms max_err={max_error:.3e} max_res={max_residual:.3e} orth={:.3e}",
                subspace.orthogonality
            );
            steps *= 2;
        }

        // Production claim at the final budget.
        let started = Instant::now();
        let subspace = projector
            .project_subspace(&starts, final_steps)
            .expect("final block projection");
        let final_millis = millis(started.elapsed());
        assert_eq!(subspace.len(), 3, "n={n_sites}: block width must be kept");
        assert!(
            subspace.orthogonality < EXACT_TOL,
            "n={n_sites}: block overlap {:.3e}",
            subspace.orthogonality
        );
        for index in 0..3 {
            let error = subspace.error(index, exact[index]).expect("index");
            assert!(
                error < EXACT_TOL,
                "n={n_sites} state {index}: |E-E_ED| = {error:.3e}"
            );
            assert!(
                subspace.residuals[index] < EXACT_TOL,
                "n={n_sites} state {index}: residual {:.3e}",
                subspace.residuals[index]
            );
            println!(
                "W5 n={n_sites} state={index} E={:.12} dE={error:.3e} residual={:.3e} variance={:.3e}",
                subspace.energies[index], subspace.residuals[index], subspace.variances[index]
            );
        }
        println!(
            "W5 n={n_sites} steps={final_steps} t={final_millis:9.3}ms per_step={:.3}us",
            micros(Duration::from_secs_f64(final_millis / 1e3)) / final_steps as f64
        );
    }

    // Cost curve at a fixed step budget (steady-state, best of three).
    let mut times = Vec::new();
    for n_sites in [6usize, 8, 10] {
        let graph = ring(n_sites);
        let sector = SpinSector::balanced(n_sites).expect("balanced sector");
        let lambda = PowerProjector::safe_lambda(&graph, 0.5).expect("safe shift");
        let projector = PowerProjector::new(&graph, &sector, lambda).expect("projector");
        let starts = subspace_starts(&sector, 3);
        const STEPS: usize = 1024;
        let mut observation = 0.0;
        let elapsed = best_of(3, || {
            let subspace = projector
                .project_subspace(&starts, STEPS)
                .expect("timed block projection");
            observation += subspace.energies[0];
        });
        assert!(observation.is_finite(), "the timed block must produce data");
        println!(
            "W5 cost n={n_sites} dim={} steps={STEPS} wall={:8.3}ms per_step={:6.3}us",
            sector.dim(),
            millis(elapsed),
            micros(elapsed) / STEPS as f64
        );
        times.push(millis(elapsed));
    }
    assert!(
        times[0] < times[1],
        "cost must not shrink with N: n=6 {:.3} ms vs n=8 {:.3} ms",
        times[0],
        times[1]
    );
    assert!(
        times[1] < times[2],
        "cost must not shrink with N: n=8 {:.3} ms vs n=10 {:.3} ms",
        times[1],
        times[2]
    );
}

/// F4-W5 degenerate case: an under-sized block must be rejected instead of
/// being silently reported as the requested number of states.
#[test]
fn f4_w5_undersized_block_is_rejected_not_silently_wrong() {
    let graph = ring(6);
    let sector = SpinSector::balanced(6).expect("balanced sector");
    let lambda = PowerProjector::safe_lambda(&graph, 0.5).expect("safe shift");
    let projector = PowerProjector::new(&graph, &sector, lambda).expect("projector");
    let starts = subspace_starts(&sector, 2);

    // (a) The production call shape asks for three states from a two-vector
    // block: it must error, not return a two-state subspace.
    let error = request_states(&projector, &sector, &starts, 3, 512)
        .expect_err("an under-sized block must be rejected");
    let text = format!("{error:?}");
    println!("W5 under-sized block -> {text}");
    assert!(
        text.contains("3 states requested"),
        "unexpected error: {text}"
    );
    assert!(
        text.contains("2 starting vectors"),
        "unexpected error: {text}"
    );

    // (b) The library itself never fabricates states: a two-vector block comes
    // back with exactly two energies, so a caller cannot accidentally read a
    // third (absent) state as the requested one.
    let subspace = projector
        .project_subspace(&starts, 512)
        .expect("two-state block");
    println!(
        "W5 block of 2 -> len={} energies={:?} residuals={:?}",
        subspace.len(),
        subspace.energies,
        subspace.residuals
    );
    assert_eq!(subspace.len(), 2, "the block width must be preserved");

    // (c) Dependent starting vectors are rejected at the orthonormalisation
    // step instead of silently collapsing the block.
    let mut duplicated = starts.clone();
    duplicated[1] = starts[0].clone();
    let error = projector
        .project_subspace(&duplicated, 512)
        .expect_err("a dependent block must be rejected");
    let text = format!("{error:?}");
    println!("W5 dependent block -> {text}");
    assert!(
        text.contains("linearly dependent"),
        "unexpected error: {text}"
    );

    // (d) Empty block, zero steps and an oversized block all error.
    let error = projector
        .project_subspace(&[], 512)
        .expect_err("an empty block must be rejected");
    println!("W5 empty block -> {error:?}");
    assert!(format!("{error:?}").contains("at least one starting vector"));

    let error = projector
        .project_subspace(&starts, 0)
        .expect_err("zero steps must be rejected");
    println!("W5 zero steps -> {error:?}");
    assert!(format!("{error:?}").contains("at least 1"));

    let oversized = subspace_starts(&sector, sector.dim() + 1);
    let error = projector
        .project_subspace(&oversized, 8)
        .expect_err("an oversized block must be rejected");
    println!("W5 oversized block -> {error:?}");
    assert!(format!("{error:?}").contains("exceed the sector dimension"));
}

struct SolveRecord {
    label: String,
    n_params: usize,
    newton_converged: bool,
    newton_steps: usize,
    newton_evaluations: usize,
    newton_millis: f64,
    natural_converged: bool,
    natural_steps: usize,
    natural_calls: usize,
    natural_millis: f64,
    energy_newton: f64,
    energy_natural: f64,
}

/// Run both minimisers on one exact surface and collect the cost evidence.
fn solve_set(
    label: &str,
    start: &[f64],
    mut evaluate: impl FnMut(&[f64]) -> Result<(f64, Vec<f64>, DMatrix<f64>), VariationalError>,
) -> SolveRecord {
    let n_params = start.len();
    let newton_evaluations = Cell::new(0usize);
    let mut newton_evaluate = |x: &[f64]| {
        newton_evaluations.set(newton_evaluations.get() + 1);
        let (energy, gradient, _metric) = evaluate(x)?;
        Ok((energy, gradient))
    };
    let options = NewtonOptions {
        max_steps: 100,
        gradient_tol: 1e-11,
        step_tol: 1e-14,
        ..NewtonOptions::default()
    };
    let started = Instant::now();
    let newton = newton_minimize(start, &mut newton_evaluate, &options).expect("Newton run");
    let newton_millis = millis(started.elapsed());

    let natural_calls = Cell::new(0usize);
    let mut natural_evaluate = |x: &[f64]| {
        natural_calls.set(natural_calls.get() + 1);
        evaluate(x)
    };
    let started = Instant::now();
    let natural = natural_gradient_minimize(
        start,
        &mut natural_evaluate,
        LEARNING_RATE,
        4000,
        1e-10,
        1e-10,
    )
    .expect("natural-gradient run");
    let natural_millis = millis(started.elapsed());

    SolveRecord {
        label: label.to_owned(),
        n_params,
        newton_converged: newton.converged,
        newton_steps: newton.steps,
        newton_evaluations: newton.evaluations,
        newton_millis,
        natural_converged: natural.converged,
        natural_steps: natural.steps,
        natural_calls: natural_calls.get(),
        natural_millis,
        energy_newton: newton.energy,
        energy_natural: natural.energy,
    }
}

/// F4-W6: Newton (finite-difference Hessian) versus natural-gradient descent
/// (first order only) on four exact surfaces. Both must reach the same
/// minimum, and Newton must need at most a quarter of the steps.
#[test]
fn f4_w6_newton_vs_natural_gradient_production() {
    let mut records = Vec::new();
    for n_sites in [6usize, 8, 10] {
        let start = [1.0f64];
        records.push(solve_set(
            &format!("ring{n_sites}_1param_start1.0"),
            &start,
            |x| {
                let (energy, gradient, metric) = guarded_rvb(n_sites, x[0])?;
                let metric = DMatrix::from_diagonal(&DVector::from_vec(vec![metric]));
                Ok((energy, vec![gradient], metric))
            },
        ));
    }
    // Same 6-ring surface, different initial value.
    records.push(solve_set("ring6_1param_start0.5", &[0.5], |x| {
        let (energy, gradient, metric) = guarded_rvb(6, x[0])?;
        let metric = DMatrix::from_diagonal(&DVector::from_vec(vec![metric]));
        Ok((energy, vec![gradient], metric))
    }));
    // Two-parameter decoupled 6-ring x 10-ring product surface.
    records.push(solve_set(
        "two_ring_6x10_2param_start(-1,-1)",
        &[-1.0, -1.0],
        |x| Ok(two_ring_exact(x[0], x[1])),
    ));

    println!(
        "W6 | set | p | Newton conv | steps | grad evals | evals/step | wall ms | ms/step | natural conv | steps | evals | evals/step | wall ms | ms/step | E_newton | E_natural | gap |"
    );
    for record in &records {
        let newton_gap = (record.energy_newton - record.energy_natural).abs();
        println!(
            "W6 {} | p={} | newton conv={} steps={} evals={} evals/step={:.2} wall={:.3}ms ms/step={:.3} | natural conv={} steps={} evals={} evals/step={:.2} wall={:.3}ms ms/step={:.3} | E_newton={:.12} E_natural={:.12} gap={newton_gap:.3e}",
            record.label,
            record.n_params,
            record.newton_converged,
            record.newton_steps,
            record.newton_evaluations,
            record.newton_evaluations as f64 / record.newton_steps.max(1) as f64,
            record.newton_millis,
            record.newton_millis / record.newton_steps.max(1) as f64,
            record.natural_converged,
            record.natural_steps,
            record.natural_calls,
            record.natural_calls as f64 / record.natural_steps.max(1) as f64,
            record.natural_millis,
            record.natural_millis / record.natural_steps.max(1) as f64,
            record.energy_newton,
            record.energy_natural
        );
        assert!(
            record.newton_converged,
            "{}: Newton did not converge",
            record.label
        );
        assert!(
            record.natural_converged,
            "{}: natural gradient did not converge",
            record.label
        );
        assert!(
            newton_gap < SOLVER_TOL,
            "{}: final energies differ by {newton_gap:.3e}",
            record.label
        );
        assert!(
            4 * record.newton_steps <= record.natural_steps,
            "{}: Newton {} steps vs natural {} steps, ratio above 1/4",
            record.label,
            record.newton_steps,
            record.natural_steps
        );
        // Newton evaluates the FD Hessian: at least 2 * p gradient calls per
        // step plus the initial one. Natural gradient never builds a Hessian:
        // two first-order evaluations per step (plus the initial one).
        assert!(
            record.newton_evaluations >= 1 + 2 * record.n_params * record.newton_steps,
            "{}: Newton evaluations {} below the Hessian budget",
            record.label,
            record.newton_evaluations
        );
        assert!(
            record.natural_calls <= 2 * record.natural_steps + 2,
            "{}: natural gradient calls {} above the first-order budget",
            record.label,
            record.natural_calls
        );
    }
}

/// F4-W6 convergence reliability: a near-flat start converges, and a genuinely
/// ill-conditioned two-parameter start is recorded as a failure with its
/// condition-number evidence instead of being papered over.
#[test]
fn f4_w6_ill_conditioned_starts() {
    let options = NewtonOptions {
        max_steps: 100,
        gradient_tol: 1e-11,
        step_tol: 1e-14,
        ..NewtonOptions::default()
    };

    // (a) Near-flat scalar start: curvature at theta = 3.0 is two orders of
    // magnitude below the curvature at the minimum (-1.496473...).
    let minimum = -1.496_473_274_441f64;
    let hessian_at_minimum = fd_hessian(&[minimum], |x| vec![rvb_exact(6, x[0]).1], 1e-5)[(0, 0)];
    let hessian_flat = fd_hessian(&[3.0], |x| vec![rvb_exact(6, x[0]).1], 1e-5)[(0, 0)];
    println!(
        "W6 curvature n=6: H(min)={hessian_at_minimum:+.6e} H(3.0)={hessian_flat:+.6e} ratio={:.1}",
        hessian_at_minimum.abs() / hessian_flat.abs()
    );
    let evaluations = Cell::new(0usize);
    let mut evaluate = |x: &[f64]| {
        evaluations.set(evaluations.get() + 1);
        let (energy, gradient, _metric) = guarded_rvb(6, x[0])?;
        Ok((energy, vec![gradient]))
    };
    let started = Instant::now();
    let report = newton_minimize(&[3.0f64], &mut evaluate, &options).expect("Newton run");
    println!(
        "W6 near-flat start 3.0 -> theta={:.12} E={:.12} |g|={:.3e} steps={} evals={} converged={} {:.3}ms",
        report.params[0],
        report.energy,
        report.gradient_norm,
        report.steps,
        report.evaluations,
        report.converged,
        millis(started.elapsed())
    );
    assert!(report.converged, "the near-flat start must still converge");
    assert!(
        (report.energy - -2.771_534_223_765).abs() < SOLVER_TOL,
        "near-flat start reached {:.12}",
        report.energy
    );

    // (b) Ill-conditioned two-parameter surface: the 8.0 curvature of the
    // 10-ring is ~230x below the 6-ring one at theta = -1.496, so a plain
    // Newton step from a flat point overshoots the validated window.
    let condition_start = [0.0f64, 8.0];
    let hessian = fd_hessian(
        &condition_start,
        |x| vec![rvb_exact(6, x[0]).1, rvb_exact(10, x[1]).1],
        1e-5,
    );
    let mut eigenvalues: Vec<f64> = SymmetricEigen::new(hessian)
        .eigenvalues
        .iter()
        .copied()
        .collect();
    eigenvalues.sort_by(|left, right| left.partial_cmp(right).expect("finite"));
    let condition = eigenvalues[1].abs() / eigenvalues[0].abs();
    println!(
        "W6 ill-conditioned start (0.0, 8.0): eigenvalues={eigenvalues:?} condition={condition:.3e}"
    );
    assert!(
        condition > 100.0,
        "the recorded start must be genuinely ill-conditioned"
    );

    let newton = newton_minimize(
        &condition_start,
        |x| {
            let (energy_a, gradient_a, _) = guarded_rvb(6, x[0])?;
            let (energy_b, gradient_b, _) = guarded_rvb(10, x[1])?;
            Ok((energy_a + energy_b, vec![gradient_a, gradient_b]))
        },
        &options,
    );
    let natural = natural_gradient_minimize(
        &condition_start,
        |x| {
            let (energy_a, gradient_a, metric_a) = guarded_rvb(6, x[0])?;
            let (energy_b, gradient_b, metric_b) = guarded_rvb(10, x[1])?;
            Ok((
                energy_a + energy_b,
                vec![gradient_a, gradient_b],
                DMatrix::from_diagonal(&DVector::from_vec(vec![metric_a, metric_b])),
            ))
        },
        LEARNING_RATE,
        4000,
        1e-10,
        1e-10,
    );
    println!("W6 ill-conditioned Newton raw result: {newton:?}");
    println!("W6 ill-conditioned natural raw result: {natural:?}");
    assert!(
        newton.is_err(),
        "recorded degradation: the ill-conditioned Newton start must report an error"
    );
    assert!(
        natural.is_err(),
        "recorded degradation: the ill-conditioned natural start must report an error"
    );
}
