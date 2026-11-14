//! Quantum trajectories: exact-master-equation anchors, the pure-state limit,
//! entanglement entropy, a two-time correlator, time-step order and
//! reproducibility.
//!
//! Every anchor is compared against an independent deterministic integration of
//! the same Lindblad equation: a dense Liouvillian matrix exponential for the
//! two-level systems and the three-site chain (dimensions 16 x 16 and 64 x 64),
//! cross-checked against a fourth-order Runge-Kutta integration of the same
//! Liouvillian action. The trajectory ensemble is the only stochastic object;
//! the reference is deterministic.
//!
//! Statistical statements use the trajectory mean and standard error,
//! `z = |mean - exact| / stderr`, with independent random-number streams per
//! trajectory (`RngStreamKey`) so that a fixed seed reproduces the run
//! bit-for-bit at a fixed worker count.

use std::f64::consts::{FRAC_1_SQRT_2, LN_2};

use carlo_rs::{RngPhase, RngStreamKey};
use nalgebra::{DMatrix, DVector};
use qmc_rs::steady::trajectory::{
    bipartite_entropy, purity, von_neumann_entropy, JumpScheme, LindbladModel, TrajectorySampler,
};
use qmc_rs::steady::SteadyError;
use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;

type C = nalgebra::Complex<f64>;

/// Trajectories for the two-level master-equation anchors.
const TWO_LEVEL_TRAJECTORIES: usize = 1_000_000;

/// Trajectories for the fermion-chain master-equation anchor.
const CHAIN_TRAJECTORIES: usize = 1_000_000;

/// Trajectories for the entanglement-entropy sweep.
const ENTROPY_TRAJECTORIES: usize = 10_000;

/// Trajectories for the two-time correlator.
const CORRELATOR_TRAJECTORIES: usize = 1_000_000;

/// Trajectories for the spontaneous-emission anchor (twice the statistical
/// floor of the other anchors because the excited population is `O(1)`).
const EMISSION_TRAJECTORIES: usize = 2_000_000;

/// Trajectories for the time-step scaling study.
const SCALING_TRAJECTORIES: usize = 4_000_000;

/// Maximum number of worker threads used by the ensemble runs.
const MAX_THREADS: usize = 16;

// ── Small complex helpers ────────────────────────────────────────────────

fn complex(re: f64, im: f64) -> C {
    C::new(re, im)
}

fn real(value: f64) -> C {
    C::new(value, 0.0)
}

fn scale(matrix: &DMatrix<C>, factor: f64) -> DMatrix<C> {
    matrix * real(factor)
}

// ── Two-level operators (sigma_z = diag(1, -1), ground state first) ──────

fn pauli_x() -> DMatrix<C> {
    DMatrix::from_row_slice(2, 2, &[real(0.0), real(1.0), real(1.0), real(0.0)])
}

fn pauli_y() -> DMatrix<C> {
    DMatrix::from_row_slice(
        2,
        2,
        &[real(0.0), complex(0.0, -1.0), complex(0.0, 1.0), real(0.0)],
    )
}

fn pauli_z() -> DMatrix<C> {
    DMatrix::from_row_slice(2, 2, &[real(1.0), real(0.0), real(0.0), real(-1.0)])
}

/// `sigma_- = |g><e|`: `sigma_- |e> = |g>`, with `|g> = (1, 0)` and
/// `|e> = (0, 1)`.
fn lowering() -> DMatrix<C> {
    DMatrix::from_row_slice(2, 2, &[real(0.0), real(1.0), real(0.0), real(0.0)])
}

fn ground() -> DVector<C> {
    DVector::from_column_slice(&[real(1.0), real(0.0)])
}

fn excited() -> DVector<C> {
    DVector::from_column_slice(&[real(0.0), real(1.0)])
}

fn plus_x() -> DVector<C> {
    DVector::from_column_slice(&[real(FRAC_1_SQRT_2), real(FRAC_1_SQRT_2)])
}

/// Driven, damped two-level model: `H = (Omega/2) sigma_x + (Delta/2) sigma_z`,
/// spontaneous emission `L = sqrt(gamma) sigma_-` and pure dephasing
/// `L_phi = sqrt(gamma_phi) sigma_z` (so `L_phi^dag L_phi = gamma_phi`).
fn driven_two_level(
    drive: f64,
    detuning: f64,
    decay: f64,
    dephasing: f64,
    time_step: f64,
    scheme: JumpScheme,
) -> LindbladModel {
    let mut hamiltonian = scale(&pauli_x(), 0.5 * drive);
    hamiltonian += &scale(&pauli_z(), 0.5 * detuning);
    let mut jumps = Vec::new();
    if decay > 0.0 {
        jumps.push(scale(&lowering(), decay.sqrt()));
    }
    if dephasing > 0.0 {
        jumps.push(scale(&pauli_z(), dephasing.sqrt()));
    }
    LindbladModel::new(hamiltonian, jumps, time_step)
        .expect("driven two-level model")
        .with_scheme(scheme)
}

// ── Spinless-fermion chain in the occupation basis ───────────────────────

/// Fermionic annihilation operator of `site` (site 0 is the most significant
/// bit), with the Jordan-Wigner sign of the sites before `site`.
fn annihilation(sites: usize, site: usize) -> DMatrix<C> {
    let dimension = 1usize << sites;
    let mut operator = DMatrix::zeros(dimension, dimension);
    for state in 0..dimension {
        let bit = sites - 1 - site;
        if ((state >> bit) & 1) == 1 {
            let occupied_before = (state >> (bit + 1)).count_ones();
            let sign = if occupied_before.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            operator[(state & !(1 << bit), state)] = real(sign);
        }
    }
    operator
}

/// `H = -J sum_i (c_i^dag c_{i+1} + h.c.)` with loss `sqrt(gamma) c_i` on every
/// site.
fn fermion_chain(
    sites: usize,
    hopping: f64,
    loss: f64,
    time_step: f64,
    scheme: JumpScheme,
) -> LindbladModel {
    let dimension = 1usize << sites;
    let mut hamiltonian = DMatrix::zeros(dimension, dimension);
    let mut jumps = Vec::new();
    for site in 0..sites {
        let destroy = annihilation(sites, site);
        if loss > 0.0 {
            jumps.push(scale(&destroy, loss.sqrt()));
        }
        if site + 1 < sites {
            let neighbour = annihilation(sites, site + 1);
            let forward = destroy.adjoint() * &neighbour;
            hamiltonian -= &scale(&forward, hopping);
            hamiltonian -= &scale(&forward.adjoint(), hopping);
        }
    }
    LindbladModel::new(hamiltonian, jumps, time_step)
        .expect("fermion chain model")
        .with_scheme(scheme)
}

fn chain_state(sites: usize, occupied: &[usize]) -> DVector<C> {
    let mut state = DVector::zeros(1usize << sites);
    let mut index = 0;
    for &site in occupied {
        index |= 1 << (sites - 1 - site);
    }
    state[index] = real(1.0);
    state
}

fn occupation_diagonal(sites: usize, site: usize) -> Vec<f64> {
    (0..1usize << sites)
        .map(|state| f64::from(((state >> (sites - 1 - site)) & 1) as u32))
        .collect()
}

fn pair_diagonal(sites: usize, first: usize, second: usize) -> Vec<f64> {
    let left = occupation_diagonal(sites, first);
    let right = occupation_diagonal(sites, second);
    left.iter().zip(&right).map(|(a, b)| a * b).collect()
}

/// Hermitian particle current `-i (c_i^dag c_{i+1} - c_{i+1}^dag c_i)`.
///
/// For a real Hamiltonian started from a real state the coherences between
/// hopping partners are purely imaginary, so `c_i^dag c_{i+1} + h.c.` has an
/// identically vanishing real expectation. The current is the Hermitian
/// observable that exposes exactly that phase and therefore also tests the
/// off-diagonal part of the sampled state.
fn current_operator(sites: usize, site: usize) -> DMatrix<C> {
    let destroy = annihilation(sites, site);
    let neighbour = annihilation(sites, site + 1);
    let forward = destroy.adjoint() * &neighbour;
    let mut current = &forward - &forward.adjoint();
    current *= complex(0.0, -1.0);
    current
}

// ── Exact reference: dense Liouvillian and Runge-Kutta ───────────────────

fn lindblad_rhs(hamiltonian: &DMatrix<C>, jumps: &[DMatrix<C>], rho: &DMatrix<C>) -> DMatrix<C> {
    let mut out = hamiltonian * rho - rho * hamiltonian;
    out *= complex(0.0, -1.0);
    for operator in jumps {
        let adjoint = operator.adjoint();
        let dagger_operator = &adjoint * operator;
        let mut term = operator * rho * &adjoint;
        let mut anticommutator = &dagger_operator * rho;
        anticommutator += rho * &dagger_operator;
        term -= &scale(&anticommutator, 0.5);
        out += term;
    }
    out
}

/// Dense Liouvillian matrix in the column-major basis `E_ij`, built by
/// applying the Lindblad right-hand side to every basis matrix.
fn liouvillian_matrix(hamiltonian: &DMatrix<C>, jumps: &[DMatrix<C>]) -> DMatrix<C> {
    let dimension = hamiltonian.nrows();
    let mut generator = DMatrix::zeros(dimension * dimension, dimension * dimension);
    let mut basis = DMatrix::zeros(dimension, dimension);
    for column in 0..dimension {
        for row in 0..dimension {
            basis[(row, column)] = real(1.0);
            let image = lindblad_rhs(hamiltonian, jumps, &basis);
            basis[(row, column)] = real(0.0);
            let offset = column * dimension + row;
            for (element, value) in image.as_slice().iter().enumerate() {
                generator[(element, offset)] = *value;
            }
        }
    }
    generator
}

/// Exact `rho(t) = exp(L t) rho(0)` via the dense Liouvillian exponential.
fn exact_density_matrix(
    hamiltonian: &DMatrix<C>,
    jumps: &[DMatrix<C>],
    initial: &DMatrix<C>,
    time: f64,
) -> DMatrix<C> {
    let dimension = hamiltonian.nrows();
    let generator = liouvillian_matrix(hamiltonian, jumps);
    let flat = DVector::from_column_slice(initial.as_slice());
    let propagated = (generator * real(time)).exp() * flat;
    DMatrix::from_column_slice(dimension, dimension, propagated.as_slice())
}

/// Exact `rho(t)` via classical fourth-order Runge-Kutta on the same
/// Liouvillian action (independent of [`liouvillian_matrix`]).
fn exact_density_matrix_rk4(
    hamiltonian: &DMatrix<C>,
    jumps: &[DMatrix<C>],
    initial: &DMatrix<C>,
    time: f64,
    steps: usize,
) -> DMatrix<C> {
    let step = time / steps as f64;
    let mut rho = initial.clone();
    for _ in 0..steps {
        let k1 = lindblad_rhs(hamiltonian, jumps, &rho);
        let k2 = lindblad_rhs(hamiltonian, jumps, &(&rho + &scale(&k1, 0.5 * step)));
        let k3 = lindblad_rhs(hamiltonian, jumps, &(&rho + &scale(&k2, 0.5 * step)));
        let k4 = lindblad_rhs(hamiltonian, jumps, &(&rho + &scale(&k3, step)));
        let mut increment = k1;
        increment += &scale(&k2, 2.0);
        increment += &scale(&k3, 2.0);
        increment += &k4;
        rho += &scale(&increment, step / 6.0);
    }
    rho
}

/// `tr(rho O)` for a density matrix and an observable.
fn expectation_of(rho: &DMatrix<C>, observable: &DMatrix<C>) -> f64 {
    (rho * observable).trace().re
}

/// Frobenius norm.
fn frobenius(matrix: &DMatrix<C>) -> f64 {
    matrix
        .iter()
        .map(|value| value.norm().powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Partial trace over subsystem B of a pure bipartition `A (x) B`, with the
/// same site ordering as [`bipartite_entropy`].
fn partial_trace(rho: &DMatrix<C>, dimension_a: usize, dimension_b: usize) -> DMatrix<C> {
    let mut reduced = DMatrix::zeros(dimension_a, dimension_a);
    for row in 0..dimension_a {
        for column in 0..dimension_a {
            let mut value = complex(0.0, 0.0);
            for block in 0..dimension_b {
                value += rho[(row * dimension_b + block, column * dimension_b + block)];
            }
            reduced[(row, column)] = value;
        }
    }
    reduced
}

// ── Ensemble machinery ───────────────────────────────────────────────────

/// Observable evaluated on every trajectory at every snapshot.
#[derive(Clone)]
enum Probe {
    /// Diagonal operator in the computational basis.
    Diagonal(Vec<f64>),
    /// Dense Hermitian operator.
    Hermitian(DMatrix<C>),
    /// Entanglement entropy of the bipartition `sites_a | rest`.
    Entropy(u32),
    /// Number of jumps recorded by the sampler so far.
    Jumps,
}

#[derive(Clone, Copy, Debug)]
struct Estimate {
    mean: f64,
    error: f64,
}

impl Estimate {
    fn z_score(self, exact: f64) -> f64 {
        if self.error > 0.0 {
            ((self.mean - exact) / self.error).abs()
        } else {
            f64::INFINITY
        }
    }

    fn relative_error(self, exact: f64) -> f64 {
        (self.mean - exact).abs() / exact.abs().max(f64::MIN_POSITIVE)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Accumulator {
    count: u64,
    sum: f64,
    sum_squares: f64,
}

impl Accumulator {
    fn add(&mut self, value: f64) {
        self.count += 1;
        self.sum += value;
        self.sum_squares += value * value;
    }

    fn merge(&mut self, other: Self) {
        self.count += other.count;
        self.sum += other.sum;
        self.sum_squares += other.sum_squares;
    }

    fn estimate(self) -> Estimate {
        let count = self.count as f64;
        if count <= 0.0 {
            return Estimate {
                mean: f64::NAN,
                error: f64::INFINITY,
            };
        }
        let mean = self.sum / count;
        let variance = (self.sum_squares / count - mean * mean).max(0.0);
        Estimate {
            mean,
            error: (variance / count).sqrt(),
        }
    }
}

/// Per-thread sums for one snapshot.
struct SnapshotSums {
    steps: usize,
    probes: Vec<Accumulator>,
    density_matrix: Option<Vec<C>>,
}

impl SnapshotSums {
    fn new(steps: usize, probes: usize, density_matrix: bool, dimension: usize) -> Self {
        Self {
            steps,
            probes: vec![Accumulator::default(); probes],
            density_matrix: density_matrix.then(|| vec![complex(0.0, 0.0); dimension * dimension]),
        }
    }
}

struct Snapshot {
    steps: usize,
    time: f64,
    estimates: Vec<Estimate>,
    density_matrix: Option<DMatrix<C>>,
}

struct Ensemble {
    trajectories: usize,
    snapshot_steps: Vec<usize>,
    seed: u64,
    threads: usize,
    collect_density_matrix: bool,
}

fn ensemble(trajectories: usize, snapshot_steps: Vec<usize>, seed: u64) -> Ensemble {
    Ensemble {
        trajectories,
        snapshot_steps,
        seed,
        threads: worker_threads(),
        collect_density_matrix: false,
    }
}

fn worker_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |count| count.get().min(MAX_THREADS))
}

fn record(sampler: &TrajectorySampler, probes: &[Probe], sums: &mut SnapshotSums) {
    for (accumulator, probe) in sums.probes.iter_mut().zip(probes) {
        let value = match probe {
            Probe::Diagonal(diagonal) => sampler
                .diagonal_expectation(diagonal)
                .expect("diagonal expectation"),
            Probe::Hermitian(operator) => sampler.expectation(operator).expect("expectation"),
            Probe::Entropy(sites_a) => sampler
                .bipartite_entropy(*sites_a)
                .expect("bipartite entropy"),
            Probe::Jumps => sampler.jumps() as f64,
        };
        accumulator.add(value);
    }
    if let Some(density_matrix) = sums.density_matrix.as_mut() {
        let state = sampler.state().as_slice();
        let dimension = sampler.dimension();
        for (row, &row_amplitude) in state.iter().enumerate() {
            for (column, &column_amplitude) in state.iter().enumerate() {
                // `from_column_slice` expects the column-major layout used by
                // nalgebra, so the flat index of (row, column) is
                // `column * dimension + row`.
                density_matrix[column * dimension + row] += row_amplitude * column_amplitude.conj();
            }
        }
    }
}

fn sample_thread(
    model: &LindbladModel,
    initial: &DVector<C>,
    probes: &[Probe],
    run: &Ensemble,
    thread: usize,
    threads: usize,
    maximum: usize,
) -> Vec<SnapshotSums> {
    let dimension = model.dimension();
    let mut sampler = TrajectorySampler::new(model.clone()).expect("trajectory sampler");
    let mut sums: Vec<SnapshotSums> = run
        .snapshot_steps
        .iter()
        .map(|&steps| SnapshotSums::new(steps, probes.len(), run.collect_density_matrix, dimension))
        .collect();
    let mut trajectory = thread;
    while trajectory < run.trajectories {
        let mut rng: Xoshiro256PlusPlus = RngStreamKey::new(run.seed)
            .with_replica(trajectory as u64)
            .with_thread(thread as u64)
            .with_phase(RngPhase::Measurement)
            .seeded();
        sampler.set_initial_state(initial).expect("initial state");
        let mut next = 0;
        while next < sums.len() && sums[next].steps == 0 {
            record(&sampler, probes, &mut sums[next]);
            next += 1;
        }
        for _ in 0..maximum {
            sampler.step(&mut rng);
            let steps = sampler.steps() as usize;
            while next < sums.len() && sums[next].steps == steps {
                record(&sampler, probes, &mut sums[next]);
                next += 1;
            }
        }
        trajectory += threads;
    }
    sums
}

fn sample_ensemble(
    model: &LindbladModel,
    initial: &DVector<C>,
    probes: &[Probe],
    run: &Ensemble,
) -> Vec<Snapshot> {
    assert!(
        !run.snapshot_steps.is_empty(),
        "at least one snapshot is required"
    );
    assert!(
        run.snapshot_steps.windows(2).all(|pair| pair[0] < pair[1]),
        "snapshot steps must increase"
    );
    let maximum = *run.snapshot_steps.last().expect("snapshot");
    let threads = run.threads.clamp(1, run.trajectories.max(1));
    let mut partials: Vec<Vec<SnapshotSums>> = Vec::with_capacity(threads);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for thread in 0..threads {
            let model = model.clone();
            let initial = initial.clone();
            handles.push(scope.spawn(move || {
                sample_thread(&model, &initial, probes, run, thread, threads, maximum)
            }));
        }
        for handle in handles {
            partials.push(handle.join().expect("trajectory worker"));
        }
    });
    let mut merged: Vec<SnapshotSums> = run
        .snapshot_steps
        .iter()
        .map(|&steps| {
            SnapshotSums::new(
                steps,
                probes.len(),
                run.collect_density_matrix,
                model.dimension(),
            )
        })
        .collect();
    for partial in &partials {
        for (target, source) in merged.iter_mut().zip(partial) {
            for (left, right) in target.probes.iter_mut().zip(&source.probes) {
                left.merge(*right);
            }
            if let (Some(left), Some(right)) = (&mut target.density_matrix, &source.density_matrix)
            {
                for (a, b) in left.iter_mut().zip(right) {
                    *a += *b;
                }
            }
        }
    }
    let trajectory_count = run.trajectories as f64;
    merged
        .into_iter()
        .map(|sums| {
            let density_matrix = sums.density_matrix.map(|values| {
                let scaled: Vec<C> = values
                    .iter()
                    .map(|value| *value * real(1.0 / trajectory_count))
                    .collect();
                DMatrix::from_column_slice(model.dimension(), model.dimension(), &scaled)
            });
            Snapshot {
                steps: sums.steps,
                time: sums.steps as f64 * model.time_step(),
                estimates: sums.probes.into_iter().map(Accumulator::estimate).collect(),
                density_matrix,
            }
        })
        .collect()
}

/// Print an estimate against its exact value and return `(z, relative)`.
fn report(label: &str, estimate: Estimate, exact: f64) -> (f64, f64) {
    let mean = estimate.mean;
    let error = estimate.error;
    let absolute = (mean - exact).abs();
    let relative = estimate.relative_error(exact);
    let z = estimate.z_score(exact);
    println!(
        "{label}: mean = {mean:.9e} +/- {error:.2e}, exact = {exact:.9e}, abs = {absolute:.2e}, rel = {relative:.2e}, z = {z:.2}"
    );
    (z, relative)
}

fn diagonal_operator(diagonal: &[f64]) -> DMatrix<C> {
    let values: Vec<C> = diagonal.iter().map(|&value| real(value)).collect();
    DMatrix::from_diagonal(&DVector::from_column_slice(&values))
}

// ── Anchor 1: spontaneous emission against the exact master equation ─────

#[test]
fn spontaneous_emission_matches_exact_master_equation() {
    let decay: f64 = 0.7;
    let hamiltonian = scale(&pauli_z(), 0.5);
    let jump = scale(&lowering(), decay.sqrt());
    // The survival probability of a single decay channel is the exact norm
    // loss of the no-jump propagator, so this scheme is step-size exact for
    // pure spontaneous emission; `dt = 0.05` keeps the test cheap while the
    // snapshots still reach `T = 4 / gamma`.
    let time_step = 0.05;
    let model = LindbladModel::new(hamiltonian.clone(), vec![jump.clone()], time_step)
        .expect("spontaneous-emission model")
        .with_scheme(JumpScheme::EndOfStep);
    let initial = excited();
    let rho0 = initial.clone() * initial.adjoint();
    let jumps = vec![jump];
    let steps = [20usize, 40, 80];
    let probes = vec![
        Probe::Diagonal(vec![1.0, 0.0]),
        Probe::Diagonal(vec![0.0, 1.0]),
        Probe::Diagonal(vec![1.0, -1.0]),
        Probe::Jumps,
    ];
    let labels = [
        "ground population",
        "excited population",
        "<sigma_z>",
        "jumps",
    ];
    let results = sample_ensemble(
        &model,
        &initial,
        &probes,
        &ensemble(EMISSION_TRAJECTORIES, steps.to_vec(), 2026_0314),
    );
    for snapshot in &results {
        let exact_rho = exact_density_matrix(&hamiltonian, &jumps, &rho0, snapshot.time);
        let excited_exact = exact_rho[(1, 1)].re;
        // Closed-form check of the reference itself.
        assert!((excited_exact - (-decay * snapshot.time).exp()).abs() < 1e-12);
        let exact_values = [
            exact_rho[(0, 0)].re,
            excited_exact,
            1.0 - 2.0 * excited_exact,
            1.0 - (-decay * snapshot.time).exp(),
        ];
        for (index, label) in labels.iter().enumerate() {
            let estimate = snapshot.estimates[index];
            let exact_value = exact_values[index];
            let (z, relative) = report(label, estimate, exact_value);
            assert!(z < 3.5, "{label}: z = {z} at t = {}", snapshot.time);
            // Relative accuracy is only meaningful for observables well away
            // from zero; near zero the `1/sqrt(N)` floor of the absolute error
            // is the honest criterion.
            if exact_value.abs() >= 0.6 {
                assert!(
                    relative < 1e-3,
                    "{label}: relative error {relative} at t = {}",
                    snapshot.time
                );
            } else {
                assert!(
                    (estimate.mean - exact_value).abs() < 2e-3,
                    "{label}: absolute error at t = {}",
                    snapshot.time
                );
            }
        }
    }
}

// ── Anchor 2: driven, damped two-level system ────────────────────────────

#[test]
fn driven_damped_two_level_matches_exact_master_equation() {
    let model = driven_two_level(1.0, 0.4, 0.8, 0.2, 0.01, JumpScheme::Midpoint);
    let initial = plus_x();
    let hamiltonian = model.hamiltonian().clone();
    let jumps = model.jump_operators().to_vec();
    let rho0 = initial.clone() * initial.adjoint();
    let steps = 100;
    let probes = vec![
        Probe::Hermitian(pauli_x()),
        Probe::Hermitian(pauli_y()),
        Probe::Hermitian(pauli_z()),
        Probe::Diagonal(vec![0.0, 1.0]),
    ];
    let results = sample_ensemble(
        &model,
        &initial,
        &probes,
        &ensemble(TWO_LEVEL_TRAJECTORIES, vec![steps], 2026_0407),
    );
    let exact = exact_density_matrix(
        &hamiltonian,
        &jumps,
        &rho0,
        model.time_step() * steps as f64,
    );
    let exact_values = [
        expectation_of(&exact, &pauli_x()),
        expectation_of(&exact, &pauli_y()),
        expectation_of(&exact, &pauli_z()),
        exact[(1, 1)].re,
    ];
    let labels = ["<sigma_x>", "<sigma_y>", "<sigma_z>", "excited population"];
    for (index, label) in labels.iter().enumerate() {
        let estimate = results[0].estimates[index];
        let exact_value = exact_values[index];
        let (z, relative) = report(label, estimate, exact_value);
        assert!(z < 3.5, "{label}: z = {z}");
        if exact_value.abs() >= 0.6 {
            assert!(relative < 1e-3, "{label}: relative error {relative}");
        } else {
            assert!(
                (estimate.mean - exact_value).abs() < 2e-3,
                "{label}: absolute error {} ({relative})",
                (estimate.mean - exact_value).abs()
            );
        }
    }
}

// ── Anchor 3: three-site fermion chain against the exact master equation ─

#[test]
fn fermion_chain_matches_exact_master_equation() {
    let model = fermion_chain(3, 1.0, 0.5, 0.01, JumpScheme::Midpoint);
    let initial = chain_state(3, &[0, 1]);
    let hamiltonian = model.hamiltonian().clone();
    let jumps = model.jump_operators().to_vec();
    let rho0 = initial.clone() * initial.adjoint();
    let steps = 100;
    let diagonals = [
        occupation_diagonal(3, 0),
        occupation_diagonal(3, 1),
        occupation_diagonal(3, 2),
        pair_diagonal(3, 0, 1),
        pair_diagonal(3, 0, 2),
        pair_diagonal(3, 1, 2),
    ];
    let mut probes: Vec<Probe> = diagonals
        .iter()
        .map(|diagonal| Probe::Diagonal(diagonal.clone()))
        .collect();
    probes.push(Probe::Hermitian(current_operator(3, 0)));
    probes.push(Probe::Hermitian(current_operator(3, 1)));
    let labels = [
        "<n_0>",
        "<n_1>",
        "<n_2>",
        "<n_0 n_1>",
        "<n_0 n_2>",
        "<n_1 n_2>",
        "<j 0-1>",
        "<j 1-2>",
    ];
    let mut run = ensemble(CHAIN_TRAJECTORIES, vec![steps], 2026_0517);
    run.collect_density_matrix = true;
    let results = sample_ensemble(&model, &initial, &probes, &run);
    let time = model.time_step() * steps as f64;
    let exact = exact_density_matrix(&hamiltonian, &jumps, &rho0, time);
    // Independent cross-check of the dense exponential: RK4 on the same
    // Liouvillian action must reproduce it at its own truncation error.
    let rk4 = exact_density_matrix_rk4(&hamiltonian, &jumps, &rho0, time, 400);
    let reference_gap = frobenius(&(rk4 - &exact)) / frobenius(&exact);
    println!(
        "exact reference at step {} (t = {time}): ||rho_rk4 - rho_exp||_F / ||rho_exp||_F = {reference_gap:.3e}",
        results[0].steps
    );
    assert!(
        reference_gap < 1e-6,
        "RK4 and dense-exponential references disagree: {reference_gap}"
    );
    for (index, label) in labels.iter().enumerate() {
        let exact_value = match &probes[index] {
            Probe::Diagonal(diagonal) => expectation_of(&exact, &diagonal_operator(diagonal)),
            Probe::Hermitian(operator) => expectation_of(&exact, operator),
            Probe::Entropy(_) | Probe::Jumps => unreachable!("diagonal or Hermitian probe"),
        };
        let estimate = results[0].estimates[index];
        let (z, relative) = report(label, estimate, exact_value);
        assert!(z < 3.5, "{label}: z = {z}");
        if exact_value.abs() >= 0.6 {
            assert!(relative < 1e-3, "{label}: relative error {relative}");
        } else {
            assert!(
                (estimate.mean - exact_value).abs() < 2e-3,
                "{label}: absolute error {} ({relative})",
                (estimate.mean - exact_value).abs()
            );
        }
    }
    // Average density matrix against the exact solution.
    let average = results[0]
        .density_matrix
        .as_ref()
        .expect("average density matrix");
    let mut hermiticity = 0.0_f64;
    for row in 0..average.nrows() {
        for column in 0..average.ncols() {
            hermiticity =
                hermiticity.max((average[(row, column)] - average[(column, row)].conj()).norm());
        }
    }
    assert!(
        hermiticity < 1e-13,
        "average density matrix is not Hermitian: {hermiticity}"
    );
    let distance = frobenius(&(average - &exact)) / frobenius(&exact);
    let trace = average.trace().re;
    println!("average density matrix: trace = {trace:.12}, ||rho - rho_exact||_F / ||rho_exact||_F = {distance:.3e}");
    assert!(
        (trace - 1.0).abs() < 1e-12,
        "average density matrix trace = {trace}"
    );
    assert!(
        distance < 1e-2,
        "average density matrix distance = {distance}"
    );
}

// ── Anchor 4: no dissipation keeps every trajectory pure ────────────────

#[test]
fn no_dissipation_keeps_every_trajectory_pure() {
    let model = fermion_chain(4, 1.0, 0.0, 0.05, JumpScheme::Midpoint);
    let initial = chain_state(4, &[0, 1]);
    let time_step = model.time_step();
    let steps = 40;
    let time = time_step * steps as f64;
    let hamiltonian = model.hamiltonian().clone();
    let mut generator = hamiltonian.clone();
    generator *= complex(0.0, -1.0);
    generator *= real(time);
    let exact_state = generator.exp() * initial.clone();
    let exact_entropies = [
        bipartite_entropy(&exact_state, 1).expect("exact entropy"),
        bipartite_entropy(&exact_state, 2).expect("exact entropy"),
    ];
    let mut sampler =
        TrajectorySampler::with_initial_state(model.clone(), &initial).expect("pure sampler");
    for seed in 0..16 {
        let mut rng: Xoshiro256PlusPlus = RngStreamKey::new(7_700)
            .with_replica(seed)
            .with_phase(RngPhase::Measurement)
            .seeded();
        sampler.set_initial_state(&initial).expect("initial state");
        sampler.evolve(steps, &mut rng);
        assert_eq!(sampler.jumps(), 0, "unitary evolution produced a jump");
        let norm = sampler.norm();
        assert!((norm - 1.0).abs() < 1e-13, "norm drifted to {norm}");
        let rho = sampler.density_matrix();
        let entropy = von_neumann_entropy(&rho);
        let state_purity = purity(&rho);
        assert!(entropy < 1e-12, "trajectory entropy {entropy}");
        assert!((state_purity - 1.0).abs() < 1e-12, "purity {state_purity}");
        let overlap: C = exact_state
            .iter()
            .zip(sampler.state().iter())
            .map(|(exact, actual)| exact.conj() * actual)
            .sum();
        assert!(
            (overlap.norm() - 1.0).abs() < 1e-12,
            "overlap with exact state {}",
            overlap.norm()
        );
        for (index, sites_a) in [1_u32, 2].iter().enumerate() {
            let entropy = sampler.bipartite_entropy(*sites_a).expect("entropy");
            assert!(
                (entropy - exact_entropies[index]).abs() < 1e-12,
                "bipartite entropy {entropy} vs exact {}",
                exact_entropies[index]
            );
        }
    }
    // The deterministic no-jump propagator must agree with the stochastic
    // step for a unitary model.
    sampler.set_initial_state(&initial).expect("initial state");
    sampler.free_evolution(steps);
    let mut deviation = 0.0_f64;
    for (exact, actual) in exact_state.iter().zip(sampler.state().iter()) {
        deviation = deviation.max((exact - actual).norm());
    }
    println!("unitary free evolution: max |psi - exp(-i H t) psi_0| = {deviation:.3e}");
    assert!(deviation < 1e-12, "free evolution deviation {deviation}");
}

// ── Anchor 5: entanglement entropy of known bipartitions ────────────────

#[test]
fn entanglement_entropy_of_known_states() {
    let bell = DVector::from_column_slice(&[
        real(FRAC_1_SQRT_2),
        real(0.0),
        real(0.0),
        real(FRAC_1_SQRT_2),
    ]);
    let bell_entropy = bipartite_entropy(&bell, 1).expect("bell entropy");
    assert!(
        (bell_entropy - LN_2).abs() < 1e-12,
        "Bell pair entropy {bell_entropy} vs ln 2 = {LN_2}"
    );
    let singlet = DVector::from_column_slice(&[
        real(0.0),
        real(FRAC_1_SQRT_2),
        real(-FRAC_1_SQRT_2),
        real(0.0),
    ]);
    let singlet_entropy = bipartite_entropy(&singlet, 1).expect("singlet entropy");
    assert!((singlet_entropy - LN_2).abs() < 1e-12);
    assert!(bipartite_entropy(&bell, 0).expect("trivial cut") < 1e-13);
    assert!(bipartite_entropy(&bell, 2).expect("full cut") < 1e-13);
    let product = DVector::from_column_slice(&[real(0.5), real(0.5), real(0.5), real(0.5)]);
    let product_entropy = bipartite_entropy(&product, 1).expect("product entropy");
    assert!(
        product_entropy < 1e-13,
        "product state entropy {product_entropy}"
    );
    // Mixed states: the same spectral definition through the density matrix.
    let maximally_mixed = DMatrix::identity(4, 4) * real(0.25);
    let mixed_entropy = von_neumann_entropy(&maximally_mixed);
    assert!(
        (mixed_entropy - 2.0 * LN_2).abs() < 1e-12,
        "maximally mixed entropy {mixed_entropy} vs 2 ln 2 = {}",
        2.0 * LN_2
    );
    assert!((purity(&maximally_mixed) - 0.25).abs() < 1e-12);
    let bell_rho = bell.clone() * bell.adjoint();
    assert!(von_neumann_entropy(&bell_rho) < 1e-12);
    assert!((purity(&bell_rho) - 1.0).abs() < 1e-12);
    let diagonal = DMatrix::from_diagonal(&DVector::from_column_slice(&[
        real(0.5),
        real(0.0),
        real(0.0),
        real(0.5),
    ]));
    assert!((von_neumann_entropy(&diagonal) - LN_2).abs() < 1e-12);
    // Validation.
    let not_a_power_of_two = DVector::from_column_slice(&[real(1.0), real(0.0), real(0.0)]);
    assert!(matches!(
        bipartite_entropy(&not_a_power_of_two, 1),
        Err(SteadyError::InvalidParameter { field: "state", .. })
    ));
    assert!(matches!(
        bipartite_entropy(&bell, 3),
        Err(SteadyError::InvalidParameter {
            field: "sites_a",
            ..
        })
    ));
}

// ── Anchor 6: entropy versus bipartition on a short chain ───────────────

#[test]
fn chain_entanglement_entropy_versus_bipartition() {
    let model = fermion_chain(4, 1.0, 0.5, 0.05, JumpScheme::Midpoint);
    let initial = chain_state(4, &[0, 1]);
    let steps = 20;
    let cuts = [1_u32, 2, 3];
    let probes: Vec<Probe> = cuts.iter().map(|&cut| Probe::Entropy(cut)).collect();
    let mut run = ensemble(ENTROPY_TRAJECTORIES, vec![0, steps], 2026_0611);
    run.collect_density_matrix = true;
    let results = sample_ensemble(&model, &initial, &probes, &run);
    for (index, cut) in cuts.iter().enumerate() {
        let estimate = results[0].estimates[index];
        assert!(
            estimate.mean.abs() < 1e-12,
            "cut {cut} at t = 0: entropy {} (initial state is a product state)",
            estimate.mean
        );
    }
    let state = results[1]
        .density_matrix
        .as_ref()
        .expect("average density matrix");
    println!(
        "four-site chain, two particles, loss 0.5, J = 1, T = {}",
        results[1].time
    );
    for (index, cut) in cuts.iter().enumerate() {
        let estimate = results[1].estimates[index];
        let mean = estimate.mean;
        let error = estimate.error;
        let dimension_a = 1usize << cut;
        let reduced = partial_trace(state, dimension_a, 16 / dimension_a);
        let mixed_entropy = von_neumann_entropy(&reduced);
        let bound = (dimension_a.min(16 / dimension_a) as f64).ln();
        println!(
            "cut {cut} | {}: E[S(psi)] = {mean:.6} +/- {error:.2e}, bounded by {bound:.6}, S(rho_avg) = {mixed_entropy:.6}",
            4 - cut
        );
        assert!(mean >= 0.0, "cut {cut}: negative entropy {mean}");
        assert!(
            mean <= bound + 1e-9,
            "cut {cut}: entropy {mean} above bound {bound}"
        );
        // The von Neumann entropy is concave: S(<rho>) >= <S(psi)>. The gap
        // measures how much of the entropy of the averaged state is classical
        // mixing across trajectories rather than entanglement.
        assert!(
            mixed_entropy + 3.0 * error >= mean,
            "cut {cut}: concavity violated, E[S] = {mean}, S(rho_avg) = {mixed_entropy}"
        );
    }
}

// ── Anchor 7: two-time correlator against the exact master equation ─────

#[test]
fn two_time_correlator_matches_exact_master_equation() {
    let model = driven_two_level(1.0, 0.4, 0.8, 0.2, 0.01, JumpScheme::Midpoint);
    let steps = 100;
    let time = model.time_step() * steps as f64;
    let hamiltonian = model.hamiltonian().clone();
    let jumps = model.jump_operators().to_vec();
    // The projective sigma_z measurement on |+x> prepares the maximally mixed
    // state I/2, so the protocol estimates the correlator of that state:
    // <sigma_z(t) sigma_z(0)> = tr[sigma_z exp(L t)(sigma_z / 2)].
    let injected = scale(&pauli_z(), 0.5);
    let exact = expectation_of(
        &exact_density_matrix(&hamiltonian, &jumps, &injected, time),
        &pauli_z(),
    );
    let threads = worker_threads();
    let mut partials = vec![Accumulator::default(); threads];
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for thread in 0..threads {
            let model = model.clone();
            handles.push(scope.spawn(move || {
                let mut sampler = TrajectorySampler::with_initial_state(model, &ground())
                    .expect("correlator sampler");
                let mut accumulator = Accumulator::default();
                let mut trajectory = thread;
                while trajectory < CORRELATOR_TRAJECTORIES {
                    let mut rng: Xoshiro256PlusPlus = RngStreamKey::new(31_337)
                        .with_replica(trajectory as u64)
                        .with_thread(thread as u64)
                        .with_phase(RngPhase::Measurement)
                        .seeded();
                    let (post, sign) = if rng.random::<f64>() < 0.5 {
                        (ground(), 1.0)
                    } else {
                        (excited(), -1.0)
                    };
                    sampler
                        .set_initial_state(&post)
                        .expect("post-measurement state");
                    sampler.evolve(steps, &mut rng);
                    accumulator.add(sign * sampler.expectation(&pauli_z()).expect("sigma_z"));
                    trajectory += threads;
                }
                accumulator
            }));
        }
        for (thread, handle) in handles.into_iter().enumerate() {
            partials[thread] = handle.join().expect("correlator worker");
        }
    });
    let mut total = Accumulator::default();
    for partial in partials {
        total.merge(partial);
    }
    let estimate = total.estimate();
    let (z, relative) = report("<sigma_z(t) sigma_z(0)>", estimate, exact);
    assert!(z < 3.5, "correlator z = {z}");
    assert!(relative < 2e-2, "correlator relative error {relative}");
}

// ── Reproducibility and validation ──────────────────────────────────────

#[test]
fn same_seed_is_bitwise_reproducible() {
    let model = fermion_chain(3, 1.0, 0.5, 0.02, JumpScheme::Midpoint);
    let initial = chain_state(3, &[0, 1]);
    let probes = vec![
        Probe::Diagonal(occupation_diagonal(3, 0)),
        Probe::Diagonal(pair_diagonal(3, 1, 2)),
    ];
    let mut run = ensemble(2_000, vec![20], 424_242);
    run.threads = 4;
    run.collect_density_matrix = true;
    let first = sample_ensemble(&model, &initial, &probes, &run);
    let second = sample_ensemble(&model, &initial, &probes, &run);
    for (left, right) in first[0].estimates.iter().zip(&second[0].estimates) {
        assert_eq!(left.mean.to_bits(), right.mean.to_bits());
        assert_eq!(left.error.to_bits(), right.error.to_bits());
    }
    let left = first[0].density_matrix.as_ref().expect("density matrix");
    let right = second[0].density_matrix.as_ref().expect("density matrix");
    for (a, b) in left.iter().zip(right.iter()) {
        assert_eq!(a.re.to_bits(), b.re.to_bits());
        assert_eq!(a.im.to_bits(), b.im.to_bits());
    }
    let mut other_run = ensemble(2_000, vec![20], 424_243);
    other_run.threads = 4;
    let other = sample_ensemble(&model, &initial, &probes, &other_run);
    assert_ne!(
        first[0].estimates[0].mean.to_bits(),
        other[0].estimates[0].mean.to_bits(),
        "a different seed produced the identical estimate"
    );
    // Sampler-level reproducibility, including the jump counters.
    let mut left_sampler =
        TrajectorySampler::with_initial_state(model.clone(), &initial).expect("sampler");
    let mut right_sampler =
        TrajectorySampler::with_initial_state(model, &initial).expect("sampler");
    let mut left_rng: Xoshiro256PlusPlus = RngStreamKey::new(5).seeded();
    let mut right_rng: Xoshiro256PlusPlus = RngStreamKey::new(5).seeded();
    left_sampler.evolve(100, &mut left_rng);
    right_sampler.evolve(100, &mut right_rng);
    assert_eq!(left_sampler.jumps(), right_sampler.jumps());
    for (a, b) in left_sampler
        .state()
        .iter()
        .zip(right_sampler.state().iter())
    {
        assert_eq!(a.re.to_bits(), b.re.to_bits());
        assert_eq!(a.im.to_bits(), b.im.to_bits());
    }
}

#[test]
fn invalid_parameters_are_rejected() {
    let hamiltonian = scale(&pauli_z(), 0.5);
    let jump = lowering();
    for bad_step in [0.0, -0.01, f64::NAN, f64::INFINITY] {
        let error = LindbladModel::new(hamiltonian.clone(), vec![jump.clone()], bad_step)
            .expect_err("time step must be rejected");
        assert!(matches!(
            error,
            SteadyError::InvalidParameter {
                field: "time_step",
                ..
            }
        ));
        assert!(error.to_string().contains("invalid"));
    }
    let error = LindbladModel::new(hamiltonian.clone(), vec![jump.clone()], 0.6)
        .expect_err("step above the validated jump probability");
    assert!(matches!(
        error,
        SteadyError::InvalidParameter {
            field: "time_step",
            ..
        }
    ));
    let mut not_hermitian = hamiltonian.clone();
    not_hermitian[(0, 1)] = real(0.3);
    let error = LindbladModel::new(not_hermitian, vec![jump.clone()], 0.01)
        .expect_err("non-Hermitian Hamiltonian");
    assert!(matches!(
        error,
        SteadyError::InvalidParameter {
            field: "hamiltonian",
            ..
        }
    ));
    let non_square = DMatrix::zeros(2, 3);
    assert!(LindbladModel::new(non_square, vec![jump.clone()], 0.01).is_err());
    let mut infinite = hamiltonian.clone();
    infinite[(0, 0)] = complex(f64::INFINITY, 0.0);
    assert!(LindbladModel::new(infinite, vec![jump.clone()], 0.01).is_err());
    let wrong_dimension = DMatrix::zeros(3, 3);
    let error = LindbladModel::new(hamiltonian.clone(), vec![wrong_dimension], 0.01)
        .expect_err("jump operator dimension mismatch");
    assert!(matches!(
        error,
        SteadyError::InvalidParameter {
            field: "jump_operator",
            ..
        }
    ));
    let model = LindbladModel::new(hamiltonian, vec![jump], 0.01).expect("valid model");
    let zero = DVector::zeros(2);
    assert!(TrajectorySampler::with_initial_state(model.clone(), &zero).is_err());
    let wrong_length = DVector::from_column_slice(&[real(1.0), real(0.0), real(0.0)]);
    assert!(TrajectorySampler::with_initial_state(model.clone(), &wrong_length).is_err());
    let mut sampler = TrajectorySampler::with_initial_state(model, &ground()).expect("sampler");
    assert!(sampler.set_initial_state(&zero).is_err());
    assert!(sampler.expectation(&DMatrix::zeros(3, 3)).is_err());
    assert!(sampler.diagonal_expectation(&[1.0, 0.0, 0.0]).is_err());
}

// ── Scheme order ────────────────────────────────────────────────────────

/// The scheme is locally second order, so over `T/dt` steps the bias is
/// `O(dt)`: a fourfold reduction of `dt` must reduce the bias by roughly a
/// factor of four. The local order itself is measured in the report with the
/// deterministic one-step map (orders 1.83-1.98 for `Midpoint`, 1.87-1.98 for
/// `EndOfStep`), which statistical noise cannot resolve through the sampler.
#[test]
fn time_step_scaling_reports_the_declared_order() {
    let time = 2.0;
    let steps = [0.4, 0.2, 0.1];
    let mut biases_by_scheme = Vec::new();
    for scheme in [JumpScheme::EndOfStep, JumpScheme::Midpoint] {
        let mut biases = Vec::new();
        let mut errors = Vec::new();
        for &time_step in &steps {
            let model = driven_two_level(1.0, 0.4, 0.8, 0.2, time_step, scheme);
            let initial = plus_x();
            let hamiltonian = model.hamiltonian().clone();
            let jumps = model.jump_operators().to_vec();
            let rho0 = initial.clone() * initial.adjoint();
            let step_count = (time / time_step).round() as usize;
            let results = sample_ensemble(
                &model,
                &initial,
                &[Probe::Hermitian(pauli_z())],
                &ensemble(SCALING_TRAJECTORIES, vec![step_count], 2026_0701),
            );
            let exact = expectation_of(
                &exact_density_matrix(&hamiltonian, &jumps, &rho0, time_step * step_count as f64),
                &pauli_z(),
            );
            let estimate = results[0].estimates[0];
            let label = format!("{scheme:?} dt = {time_step:.2}");
            let _ = report(&label, estimate, exact);
            biases.push(estimate.mean - exact);
            errors.push(estimate.error);
        }
        // Here the discretisation bias is the signal, not a defect: the
        // coarsest step must show a bias clearly above the statistical error.
        assert!(
            biases[0].abs() > 3.0 * errors[0],
            "{scheme:?}: dt = {} bias is not resolved above the noise ({:.2e} vs {:.2e})",
            steps[0],
            biases[0],
            errors[0]
        );
        let over_four = biases[0].abs() / biases[2].abs().max(f64::MIN_POSITIVE);
        // `dt` shrinks by four, i.e. by 2^2, so bias ~ dt^p gives p = log2(ratio)/2.
        let order = over_four.log2() / 2.0;
        println!(
            "{scheme:?}: |bias| = [{:.2e}, {:.2e}, {:.2e}] for dt = [0.40, 0.20, 0.10], \
             ratio(0.40/0.10) = {over_four:.2}, global order = {order:.2}",
            biases[0].abs(),
            biases[1].abs(),
            biases[2].abs()
        );
        biases_by_scheme.push(biases[2].abs());
        assert!(
            (3.0..=6.5).contains(&over_four),
            "{scheme:?}: a locally second-order scheme integrated over T/dt steps \
             must show a global first-order bias, measured ratio {over_four:.2}"
        );
    }
    assert!(
        biases_by_scheme[1] < 0.5 * biases_by_scheme[0],
        "the midpoint scheme should keep the smaller error constant ({:.2e} vs {:.2e})",
        biases_by_scheme[1],
        biases_by_scheme[0]
    );
}

// ── Throughput benchmark (manual) ───────────────────────────────────────

fn benchmark(model: &LindbladModel, initial: &DVector<C>, label: &str) {
    let steps = 2_000;
    let trajectories = 2_000;
    let mut sampler =
        TrajectorySampler::with_initial_state(model.clone(), initial).expect("sampler");
    let mut rng: Xoshiro256PlusPlus = RngStreamKey::new(7)
        .with_phase(RngPhase::Measurement)
        .seeded();
    let start = std::time::Instant::now();
    for _ in 0..trajectories {
        sampler.set_initial_state(initial).expect("initial state");
        for _ in 0..steps {
            sampler.step(&mut rng);
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let total = (steps * trajectories) as f64;
    let nanoseconds = 1e9 * elapsed / total;
    println!("{label}: {nanoseconds:.1} ns/step ({total:.0} steps in {elapsed:.2} s)");
}

#[test]
#[ignore = "throughput benchmark, run manually with --ignored --nocapture"]
fn step_throughput_benchmark() {
    let two_level = driven_two_level(1.0, 0.4, 0.8, 0.2, 0.01, JumpScheme::Midpoint);
    benchmark(&two_level, &plus_x(), "two-level (dim 2)");
    let chain_three = fermion_chain(3, 1.0, 0.5, 0.02, JumpScheme::Midpoint);
    benchmark(&chain_three, &chain_state(3, &[0, 1]), "chain (dim 8)");
    let chain_four = fermion_chain(4, 1.0, 0.5, 0.05, JumpScheme::Midpoint);
    benchmark(&chain_four, &chain_state(4, &[0, 1]), "chain (dim 16)");
    let end_of_step = driven_two_level(1.0, 0.4, 0.8, 0.2, 0.01, JumpScheme::EndOfStep);
    benchmark(&end_of_step, &plus_x(), "two-level end-of-step (dim 2)");
}

/// Normalized rank-one projector `|v><v|`.
fn normalized_outer(vector: &DVector<C>) -> DMatrix<C> {
    let scaled = vector * real(1.0 / vector.norm());
    scaled.clone() * scaled.adjoint()
}

/// Deterministic measurement of the *local* (one-step) truncation order.
///
/// This rebuilds the documented one-step maps from the model operators, so it
/// isolates the discretization error from the Monte Carlo noise that hides a
/// `O(dt^2)` signal in an ensemble at these step sizes. The no-jump branch,
/// the branch probabilities and the conditional jump states are exactly the
/// ones the sampler implements; the test only removes the random choice of
/// branch by averaging over it. Ignored by default, run with `--ignored`.
#[test]
#[ignore = "diagnostic: prints the local truncation order"]
fn one_step_map_order_diagnostic() {
    let model = driven_two_level(1.0, 0.4, 0.8, 0.2, 0.01, JumpScheme::Midpoint);
    let hamiltonian = model.hamiltonian().clone();
    let jumps = model.jump_operators().to_vec();
    let dissipator = jumps.iter().fold(DMatrix::<C>::zeros(2, 2), |sum, jump| {
        sum + jump.adjoint() * jump
    });
    let generator_matrix = &hamiltonian * complex(0.0, -1.0) - &(dissipator.clone() * real(0.5));
    let propagator = |time_step: f64| (generator_matrix.clone() * real(time_step)).exp();
    let initial = plus_x();
    let rho0 = initial.clone() * initial.adjoint();
    let mut previous_midpoint: Option<(f64, f64)> = None;
    let mut previous_end: Option<(f64, f64)> = None;
    for &time_step in &[0.4, 0.2, 0.1, 0.05, 0.025] {
        let half = propagator(time_step / 2.0);
        let full = propagator(time_step);
        let exact = exact_density_matrix(&hamiltonian, &jumps, &rho0, time_step);

        let evolved = &full * &initial;
        let survival = evolved.norm().powi(2);
        let end_branches: Vec<(DVector<C>, f64)> = jumps
            .iter()
            .map(|jump| {
                let branch = jump * &evolved;
                let weight = branch.norm().powi(2);
                (branch, weight)
            })
            .collect();
        let end_total: f64 = end_branches.iter().map(|(_, weight)| weight).sum();
        let mut end_of_step = normalized_outer(&evolved) * real(survival);
        for (branch, weight) in &end_branches {
            end_of_step +=
                normalized_outer(branch) * real(1.0 - survival) * real(weight / end_total);
        }

        let mid = &half * &initial;
        let no_jump = &half * &mid;
        let survival = no_jump.norm().powi(2);
        let mid_branches: Vec<(DVector<C>, f64)> = jumps
            .iter()
            .map(|jump| {
                let projected = jump * &mid;
                let weight = projected.norm().powi(2);
                (&half * projected, weight)
            })
            .collect();
        let mid_total: f64 = mid_branches.iter().map(|(_, weight)| weight).sum();
        let mut midpoint = normalized_outer(&no_jump) * real(survival);
        for (branch, weight) in &mid_branches {
            midpoint += normalized_outer(branch) * real(1.0 - survival) * real(weight / mid_total);
        }

        let midpoint_error = frobenius(&(midpoint - &exact));
        let end_error = frobenius(&(end_of_step - &exact));
        let midpoint_order = previous_midpoint.map_or(f64::NAN, |(previous, dt_previous)| {
            (previous / midpoint_error).log2() / (dt_previous / time_step).log2()
        });
        let end_order = previous_end.map_or(f64::NAN, |(previous, dt_previous)| {
            (previous / end_error).log2() / (dt_previous / time_step).log2()
        });
        println!(
            "dt = {time_step:.3}: midpoint one-step error = {midpoint_error:.3e} (order {midpoint_order:.2}), end-of-step = {end_error:.3e} (order {end_order:.2})"
        );
        previous_midpoint = Some((midpoint_error, time_step));
        previous_end = Some((end_error, time_step));
    }
}
