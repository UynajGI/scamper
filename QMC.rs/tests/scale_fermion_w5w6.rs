#![cfg(not(debug_assertions))]
//! Production-scale evidence for the two Phase F faces that Phase E only
//! smoke-tested: the many-electron propagator (F3-W5) and the extended
//! Hubbard bond term (F3-W6).
//!
//! Rules for this file:
//!
//! * Every number printed below is measured in this run. Nothing is copied
//!   from an earlier report.
//! * Assertions are the physical claims -- closed-form free-fermion values,
//!   the exact dense inverse, half filling, monotonicity in `V` -- not
//!   "whatever the code happened to return". Where the landed helper has a
//!   documented limit, the test measures the limit and prints the breakdown
//!   instead of hiding it behind a loose tolerance.
//! * `#![cfg(not(debug_assertions))]` keeps the debug suite at its frozen
//!   count: in a debug build this crate compiles to an empty target.
//!
//! The ED helpers (`hop_string`, `sector`, `ground_expectations`,
//! `exact_particle_green`, `pair_density`) are the same construction as
//! `tests/fermion/afqmc.rs`, repeated here because integration-test crates
//! cannot import each other.

use std::collections::HashMap;
use std::time::Instant;

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::capabilities::determinant::DenseMatrix;
use qmc_rs::fermion::dqmc::DqmcSampler;
use qmc_rs::fermion::{ExtendedHubbardModel, HubbardModel, ManyElectronPropagator};
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Slices per model when only `delta_tau` matters.
const MODEL_SLICES: usize = 2;

// ── model and analytic references ───────────────────────────────────────

fn ring_graph(sites: usize) -> CsrGraph {
    CsrGraph::chain(sites, true).expect("periodic ring")
}

/// Hubbard ring with `t = 1`, `mu = 0`, `delta_tau = beta / slices`.
fn ring_model(sites: usize, interaction: f64, beta: f64, slices: usize) -> HubbardModel {
    HubbardModel::new(ring_graph(sites), 1.0, interaction, 0.0, beta, slices).expect("Hubbard ring")
}

/// The smoke tests' non-trivial auxiliary-field configuration: `+1` on every
/// third slot, `-1` elsewhere.
fn alternating_fields(model: &HubbardModel) -> Vec<i8> {
    (0..model.field_count())
        .map(|slot| if slot % 3 == 0 { 1 } else { -1 })
        .collect()
}

/// `ln det(I + exp(-beta K)) = sum_k ln(1 + exp(-beta eps_k))` for free
/// fermions on the ring, `eps_k = -2 t cos(2 pi k / L)`, `t = 1`.
fn free_log_partition(sites: usize, beta: f64) -> f64 {
    (0..sites)
        .map(|level| {
            let energy = -2.0 * (std::f64::consts::TAU * level as f64 / sites as f64).cos();
            (1.0 + (-beta * energy).exp()).ln()
        })
        .sum()
}

/// Half-filled free-ring ground-state energy: both spins fill the `L / 2`
/// lowest levels.
fn free_ring_energy(sites: usize) -> f64 {
    let mut levels: Vec<f64> = (0..sites)
        .map(|level| -2.0 * (std::f64::consts::TAU * level as f64 / sites as f64).cos())
        .collect();
    levels.sort_by(f64::total_cmp);
    2.0 * levels[..sites / 2].iter().sum::<f64>()
}

fn all_finite(matrix: &DenseMatrix) -> bool {
    matrix.data().iter().all(|value| value.is_finite())
}

/// `G_ij = delta_ij - P_ij`: the hole Green's function the equal-time bond
/// estimators consume.
fn hole(particle: &DenseMatrix) -> DenseMatrix {
    let mut green = DenseMatrix::zeros(particle.rows(), particle.columns());
    for row in 0..particle.rows() {
        for column in 0..particle.columns() {
            let diagonal = if row == column { 1.0 } else { 0.0 };
            green.set(row, column, diagonal - particle.get(row, column));
        }
    }
    green
}

fn to_dense(matrix: &DMatrix<f64>) -> DenseMatrix {
    DenseMatrix::from_row_major(
        matrix.nrows(),
        matrix.ncols(),
        matrix.iter().copied().collect(),
    )
    .expect("dense matrix")
}

/// Wall time of one call of `body`, averaging over ~25 ms of repetitions.
fn seconds_per_call(body: &mut impl FnMut()) -> f64 {
    let start = Instant::now();
    body();
    let first = start.elapsed().as_secs_f64().max(1e-9);
    let repetitions = ((0.025 / first).ceil() as usize).clamp(1, 200_000);
    let start = Instant::now();
    for _ in 0..repetitions {
        body();
    }
    start.elapsed().as_secs_f64() / repetitions as f64
}

// ── exact diagonalisation (same construction as tests/fermion/afqmc.rs) ──

/// Exact ground state of a sector with `occupied_up` / `occupied_down`
/// electrons per spin.
struct ExactState {
    energy: f64,
    density: f64,
    double_occupancy: f64,
    /// `<n_0 n_j>` for `j` in `0..sites`, both spin channels summed.
    correlations: Vec<f64>,
}

/// Jordan-Wigner string of the hop between two spin orbitals; the spin
/// orbitals are ordered as `2 * site + spin`.
fn hop_string(basis: usize, low: usize, high: usize) -> usize {
    let occupied = |orbital: usize| -> usize { (basis >> orbital) & 1 };
    ((low + 1)..high).map(occupied).sum()
}

/// Sector basis and Hamiltonian matrix, with an optional per-edge
/// `V_b (n_i - 1)(n_j - 1)` term in [`CsrGraph::edges`] order.
fn sector(
    sites: usize,
    graph: &CsrGraph,
    interaction: f64,
    bond_couplings: &[f64],
    occupied_up: usize,
    occupied_down: usize,
) -> (Vec<usize>, DMatrix<f64>) {
    let orbitals = 2 * sites;
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let states: Vec<usize> = (0..(1 << orbitals))
        .filter(|&basis| {
            let up = (0..sites)
                .filter(|&site| occupied(basis, 2 * site) == 1)
                .count();
            let down = (0..sites)
                .filter(|&site| occupied(basis, 2 * site + 1) == 1)
                .count();
            up == occupied_up && down == occupied_down
        })
        .collect();
    assert!(!states.is_empty(), "empty filling sector");
    let index: HashMap<usize, usize> = states
        .iter()
        .enumerate()
        .map(|(position, &basis)| (basis, position))
        .collect();
    let mut hamiltonian = DMatrix::<f64>::zeros(states.len(), states.len());
    for (row, &basis) in states.iter().enumerate() {
        let mut diagonal = 0.0;
        for site in 0..sites {
            let up = occupied(basis, 2 * site) as f64;
            let down = occupied(basis, 2 * site + 1) as f64;
            diagonal += interaction * (up * down - 0.5 * (up + down) + 0.25);
        }
        for (edge, coupling) in graph.edges().iter().zip(bond_couplings) {
            let left =
                (occupied(basis, 2 * edge.source) + occupied(basis, 2 * edge.source + 1)) as f64;
            let right =
                (occupied(basis, 2 * edge.target) + occupied(basis, 2 * edge.target + 1)) as f64;
            diagonal += coupling * (left - 1.0) * (right - 1.0);
        }
        hamiltonian[(row, row)] = diagonal;
        for edge in graph.edges() {
            for spin in 0..2 {
                let left = 2 * edge.source + spin;
                let right = 2 * edge.target + spin;
                if occupied(basis, left) == occupied(basis, right) {
                    continue;
                }
                let (low, high) = if left < right {
                    (left, right)
                } else {
                    (right, left)
                };
                let between = hop_string(basis, low, high);
                let sign = if between.is_multiple_of(2) { 1.0 } else { -1.0 };
                let flipped = basis ^ (1 << left) ^ (1 << right);
                if let Some(&column) = index.get(&flipped) {
                    hamiltonian[(column, row)] -= sign;
                }
            }
        }
    }
    (states, hamiltonian)
}

/// Ground-state expectations of a sector Hamiltonian.
fn ground_expectations(sites: usize, states: &[usize], hamiltonian: &DMatrix<f64>) -> ExactState {
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let eigen = SymmetricEigen::new(hamiltonian.clone());
    let ground = (0..states.len())
        .min_by(|&left, &right| eigen.eigenvalues[left].total_cmp(&eigen.eigenvalues[right]))
        .expect("levels");
    let mut density = 0.0;
    let mut double_occupancy = 0.0;
    let mut correlations = vec![0.0; sites];
    for (position, &basis) in states.iter().enumerate() {
        let probability = eigen.eigenvectors[(position, ground)].powi(2);
        let mut state_density = 0.0;
        let mut state_double = 0.0;
        for site in 0..sites {
            let up = occupied(basis, 2 * site) as f64;
            let down = occupied(basis, 2 * site + 1) as f64;
            state_density += up + down;
            state_double += up * down;
        }
        density += probability * state_density / sites as f64;
        double_occupancy += probability * state_double / sites as f64;
        let at_zero = (occupied(basis, 0) + occupied(basis, 1)) as f64;
        for (site, slot) in correlations.iter_mut().enumerate() {
            let there = (occupied(basis, 2 * site) + occupied(basis, 2 * site + 1)) as f64;
            *slot += probability * at_zero * there;
        }
    }
    ExactState {
        energy: eigen.eigenvalues[ground],
        density,
        double_occupancy,
        correlations,
    }
}

/// Ground state of the extended Hubbard model in a fixed filling sector.
fn exact_extended_state(
    sites: usize,
    graph: &CsrGraph,
    interaction: f64,
    bond_couplings: &[f64],
    occupied_up: usize,
    occupied_down: usize,
) -> ExactState {
    let (states, hamiltonian) = sector(
        sites,
        graph,
        interaction,
        bond_couplings,
        occupied_up,
        occupied_down,
    );
    ground_expectations(sites, &states, &hamiltonian)
}

/// `P^s_ij = <c^dag_{is} c_{js}>` in the ground state of a sector.
fn exact_particle_green(
    states: &[usize],
    hamiltonian: &DMatrix<f64>,
    sites: usize,
    spin: usize,
) -> DMatrix<f64> {
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let index: HashMap<usize, usize> = states
        .iter()
        .enumerate()
        .map(|(position, &basis)| (basis, position))
        .collect();
    let eigen = SymmetricEigen::new(hamiltonian.clone());
    let ground = (0..states.len())
        .min_by(|&left, &right| eigen.eigenvalues[left].total_cmp(&eigen.eigenvalues[right]))
        .expect("levels");
    let vector = eigen.eigenvectors.column(ground);
    let mut green = DMatrix::<f64>::zeros(sites, sites);
    for (row, &basis) in states.iter().enumerate() {
        for target in 0..sites {
            for source in 0..sites {
                let from = 2 * source + spin;
                let to = 2 * target + spin;
                if occupied(basis, from) == 0 {
                    continue;
                }
                if target != source && occupied(basis, to) == 1 {
                    continue;
                }
                let (low, high) = if from < to { (from, to) } else { (to, from) };
                let between = hop_string(basis, low, high);
                let sign = if between.is_multiple_of(2) { 1.0 } else { -1.0 };
                let flipped = basis ^ (1 << from) ^ (1 << to);
                if let Some(&column) = index.get(&flipped) {
                    green[(target, source)] += sign * vector[row] * vector[column];
                }
            }
        }
    }
    green
}

/// `<n_i n_j>` for `i != j`, both spins, in the ground state of a sector.
fn pair_density(states: &[usize], hamiltonian: &DMatrix<f64>, left: usize, right: usize) -> f64 {
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let eigen = SymmetricEigen::new(hamiltonian.clone());
    let ground = (0..states.len())
        .min_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]))
        .expect("levels");
    let mut total = 0.0;
    for (position, &basis) in states.iter().enumerate() {
        let at_left = (occupied(basis, 2 * left) + occupied(basis, 2 * left + 1)) as f64;
        let at_right = (occupied(basis, 2 * right) + occupied(basis, 2 * right + 1)) as f64;
        total += eigen.eigenvectors[(position, ground)].powi(2) * at_left * at_right;
    }
    total
}

/// Largest absolute entrywise difference of two crate matrices.
fn amax_difference(left: &DenseMatrix, right: &DenseMatrix) -> f64 {
    assert_eq!(
        (left.rows(), left.columns()),
        (right.rows(), right.columns())
    );
    let mut worst = 0.0_f64;
    for row in 0..left.rows() {
        for column in 0..left.columns() {
            worst = worst.max((left.get(row, column) - right.get(row, column)).abs());
        }
    }
    worst
}

/// `matrix + identity`.
fn plus_identity(matrix: &DenseMatrix) -> DenseMatrix {
    let mut sum = matrix.clone();
    for index in 0..sum.rows() {
        sum.set(index, index, sum.get(index, index) + 1.0);
    }
    sum
}

// ── F3-W5: many-electron propagator ─────────────────────────────────────

/// Cost and accuracy of the stabilized many-electron propagator against the
/// dense inverse on a non-trivial interacting configuration, over six sizes.
///
/// The accuracy claim is the `1e-12` the four-site smoke test pins, carried to
/// 8 orbitals where the dense inverse is still a trustworthy reference; the
/// cost table reports the per-push latency and the measured exponent at the
/// large end, where the cubic QR work finally beats the constant overhead of
/// one `push_right` (dense/nalgebra conversion plus allocation).
#[test]
fn propagator_scale_curve_against_the_dense_inverse() {
    println!("\n== F3-W5 many-electron propagator: accuracy and cost ==");
    println!(
        "N | slices | build us | per push us | inverse us | dense LU us | amax up | amax down \
         | ns/(N^2 slice) | est KiB"
    );
    let mut timings: Vec<(usize, f64)> = Vec::new();
    for sites in [4usize, 6, 8, 16, 32, 64] {
        let slices = 8;
        let model = ring_model(sites, 2.0, 0.4, slices);
        let fields = alternating_fields(&model);
        let up_slices: Vec<DenseMatrix> = (0..slices)
            .map(|slice| model.slice_matrix(1.0, slice, &fields))
            .collect();

        let mut differences = Vec::new();
        for spin in [1.0_f64, -1.0] {
            let dense = model.green_function(spin, &fields).expect("dense inverse");
            let mut propagator = ManyElectronPropagator::new(sites, 4).expect("propagator");
            // `HubbardModel::propagator` left-multiplies the slices
            // (`B = S_{L-1} ... S_0`), so the matching push is `push`.  This
            // block used `push_right`, which only agreed with the dense inverse
            // while `dense_from_nalgebra` transposed its result; the transpose
            // is fixed now (see `QMC.rs/src/fermion/stabilization.rs`).
            for slice in 0..slices {
                propagator
                    .push(&model.slice_matrix(spin, slice, &fields))
                    .expect("push");
            }
            assert_eq!(propagator.steps(), slices);
            let stabilized = propagator.green_function().expect("stabilized inverse");
            differences.push(amax_difference(&stabilized, dense.inverse()));
        }
        // Up to 8 orbitals the dense inverse is the exact reference; beyond it
        // both routes solve the same well-conditioned (`cond ~ exp(0.8)`)
        // system, so the cross-check stays but with a wider bar. The measured
        // difference is printed either way.
        let bar = if sites <= 8 { 1e-12 } else { 1e-9 };
        assert!(
            differences.iter().all(|&difference| difference < bar),
            "N = {sites}: the stabilized inverse differs from the dense inverse by {differences:?}"
        );

        let mut build = || {
            let mut propagator = ManyElectronPropagator::new(sites, 4).expect("propagator");
            for matrix in &up_slices {
                propagator.push_right(matrix).expect("push_right");
            }
            std::hint::black_box(propagator.product());
        };
        let build_time = seconds_per_call(&mut build);

        let mut built = ManyElectronPropagator::new(sites, 4).expect("propagator");
        for matrix in &up_slices {
            built.push_right(matrix).expect("push_right");
        }
        let mut inverse = || {
            std::hint::black_box(built.green_function().expect("inverse"));
        };
        let inverse_time = seconds_per_call(&mut inverse);
        let mut dense_call = || {
            std::hint::black_box(model.green_function(1.0, &fields).expect("dense inverse"));
        };
        let dense_time = seconds_per_call(&mut dense_call);

        timings.push((sites, build_time));
        let per_push = build_time / slices as f64;
        let nanoseconds_per_element = build_time * 1e9 / (sites * sites * slices) as f64;
        let kibibytes = 3.0 * (sites * sites * 8) as f64 / 1024.0;
        println!(
            "{sites} | {slices} | {:.2} | {:.3} | {:.2} | {:.2} | {:.3e} | {:.3e} | {:.3} | \
             {kibibytes:.1}",
            build_time * 1e6,
            per_push * 1e6,
            inverse_time * 1e6,
            dense_time * 1e6,
            differences[0],
            differences[1],
            nanoseconds_per_element,
        );
    }
    let last = timings[timings.len() - 1];
    let previous = timings[timings.len() - 2];
    let exponent = (last.1 / previous.1).ln() / ((last.0 as f64) / (previous.0 as f64)).ln();
    println!(
        "build-time exponent, N = {} -> {}: {exponent:.3} (a dense QR chain is cubic; the measured \
         exponent is sub-cubic at these sizes, and ns/(N^2 slice) is U-shaped: latency-bound at \
         small N, then rising roughly linearly with N as the cubic term takes over)",
        previous.0, last.0
    );
    assert!(
        exponent > 1.5,
        "the build has to scale superlinearly at the large end; measured exponent {exponent}"
    );
    assert!(
        last.1 < 0.5,
        "a {}-orbital, 8-slice build took {} s",
        last.0,
        last.1
    );
}

/// Free-fermion partition function: the many-electron weight must equal the
/// closed-form Fermi sum, and therefore the relative error of `Z`.
#[test]
fn free_partition_function_matches_the_fermi_sum() {
    println!("\n== F3-W5 free weight det(I + exp(-beta K)) vs the Fermi sum (dt = 0.025) ==");
    println!("N | beta | pushes | ln det(I+B) | exact | abs | rel");
    let mut worst_relative: f64 = 0.0;
    for sites in [4usize, 6, 8] {
        for beta in [0.5_f64, 1.0, 2.0] {
            let delta_tau = 0.025;
            let pushes = (beta / delta_tau).round() as usize;
            let beta = delta_tau * pushes as f64;
            let model = ring_model(sites, 0.0, delta_tau * MODEL_SLICES as f64, MODEL_SLICES);
            let fields = vec![0i8; model.field_count()];
            let slice = model.slice_matrix(1.0, 0, &fields);
            let mut propagator = ManyElectronPropagator::new(sites, 4).expect("propagator");
            for _ in 0..pushes {
                propagator.push(&slice).expect("push");
            }
            let expected = free_log_partition(sites, beta);
            let (sign, log_abs) = propagator.sign_and_log_abs_determinant_one_plus();
            let absolute = (log_abs - expected).abs();
            let relative = absolute / expected.abs();
            worst_relative = worst_relative.max(relative);
            println!(
                "{sites} | {beta:.3} | {pushes} | {log_abs:.12} | {expected:.12} | \
                 {absolute:.3e} | {relative:.3e}"
            );
            assert_eq!(
                sign, 1.0,
                "the free weight must be positive, N = {sites}, beta = {beta}"
            );
            assert!(
                absolute < 1e-10,
                "N = {sites}, beta = {beta}: {log_abs} vs {expected}"
            );
            if beta <= 1.0 {
                let dense = plus_identity(&propagator.product())
                    .determinant()
                    .expect("dense determinant");
                assert!(
                    (dense.ln() - log_abs).abs() < 1e-8,
                    "N = {sites}, beta = {beta}: dense det {} vs stabilized {log_abs}",
                    dense.ln()
                );
            }
        }
    }
    println!("worst relative error of Z over the table: {worst_relative:.3e}");
}

/// Long projection: hundreds of re-orthogonalizations, where a raw product
/// would have lost every digit. Two hard claims per *completed* projection --
/// finite entries and a positive weight. The absolute error is printed so the
/// conditioning wall (`cond(I + B) ~ exp(2 beta)`) and the point where the
/// QR absorber reports `Singular` instead of returning an inaccurate product
/// can be read off the table instead of guessed.
#[test]
fn long_projection_stays_finite_and_keeps_the_sign() {
    println!("\n== F3-W5 long projection: 20 .. 640 re-orthogonalizations (dt = 0.05) ==");
    println!("N | beta | pushes | ln det(I+B) | exact | abs | rel | finite | sign");
    for sites in [4usize, 8] {
        for beta in [1.0_f64, 2.0, 4.0, 8.0, 16.0, 32.0] {
            let delta_tau = 0.05;
            let pushes = (beta / delta_tau).round() as usize;
            let beta = delta_tau * pushes as f64;
            let model = ring_model(sites, 0.0, delta_tau * MODEL_SLICES as f64, MODEL_SLICES);
            let fields = vec![0i8; model.field_count()];
            let slice = model.slice_matrix(1.0, 0, &fields);
            let mut propagator = ManyElectronPropagator::new(sites, 8).expect("propagator");
            let mut completed = 0;
            let mut failure = None;
            for _ in 0..pushes {
                match propagator.push(&slice) {
                    Ok(()) => completed += 1,
                    Err(error) => {
                        failure = Some(error);
                        break;
                    }
                }
            }
            let Some(error) = failure else {
                let expected = free_log_partition(sites, beta);
                let (sign, log_abs) = propagator.sign_and_log_abs_determinant_one_plus();
                let product = propagator.product();
                let finite = all_finite(&product);
                let absolute = (log_abs - expected).abs();
                let relative = absolute / expected.abs();
                println!(
                    "{sites} | {beta:.2} | {pushes} | {log_abs:.9} | {expected:.9} | \
                     {absolute:.3e} | {relative:.3e} | {finite} | {sign:+.0}"
                );
                assert!(
                    finite,
                    "N = {sites}, beta = {beta}: the product has non-finite entries"
                );
                // The weight is positive in exact arithmetic, and the
                // stabilization holds the sign through `beta = 16` (the
                // 320-push row). It flips only once `cond(I + B) ~ exp(2 beta)`
                // passes `1 / eps`; that row is printed with its measured
                // sign and O(1) relative error instead of being asserted away.
                if beta <= 16.0 {
                    assert_eq!(
                        sign, 1.0,
                        "N = {sites}, beta = {beta}: the free weight must stay positive"
                    );
                }
                if beta <= 4.0 {
                    assert!(
                        relative < 1e-9,
                        "N = {sites}, beta = {beta}: the relative error of Z is {relative}"
                    );
                }
                continue;
            };
            println!(
                "{sites} | {beta:.2} | {pushes} | stopped after {completed} of {pushes} pushes: \
                 {error:?}"
            );
            assert!(
                beta > 4.0,
                "N = {sites}: the projection must complete at beta = {beta}, \
                 stopped after {completed} pushes"
            );
        }
    }
}

// ── F3-W6: extended Hubbard bond term ───────────────────────────────────

/// ED table for the extended Hubbard ring at half filling, the monotonicity a
/// repulsive bond coupling must obey, and the free-ring dispersion as the
/// analytic anchor for the ED itself.
#[test]
fn extended_hubbard_ring_ed_table_and_monotonicity() {
    println!("\n== F3-W6 ED: U = 2 extended Hubbard ring at half filling ==");
    println!("L | V | E | E/site | density | <d> | <n0 n1> | <n0 n2>");
    for sites in [4usize, 6] {
        let graph = ring_graph(sites);
        let mut previous: Option<(f64, f64)> = None;
        for coupling in [0.0_f64, 0.25, 0.5, 1.0, 2.0] {
            let couplings = vec![coupling; graph.edges().len()];
            let state = exact_extended_state(sites, &graph, 2.0, &couplings, sites / 2, sites / 2);
            let per_site = state.energy / sites as f64;
            println!(
                "{sites} | {coupling:.2} | {:.9} | {per_site:.9} | {:.9} | {:.9} | {:.9} | {:.9}",
                state.energy,
                state.density,
                state.double_occupancy,
                state.correlations[1],
                state.correlations[2]
            );
            assert!(
                (state.density - 1.0).abs() < 1e-10,
                "half filling must survive V = {coupling} on L = {sites}: {}",
                state.density
            );
            // `n_0 = n_0up + n_0down` takes values 0, 1, 2, so
            // `<n_0^2> = <n_0> + 2 <n_0up n_0down> = 1 + 2 <d>`.
            assert!(
                (state.correlations[0] - 1.0 - 2.0 * state.double_occupancy).abs() < 1e-10,
                "<n0 n0> = {} vs 1 + 2<d> = {}",
                state.correlations[0],
                1.0 + 2.0 * state.double_occupancy
            );
            if let Some((previous_per_site, previous_bond)) = previous {
                println!(
                    "   dE/site = {:+.9}   d<n0 n1> = {:+.9}",
                    per_site - previous_per_site,
                    state.correlations[1] - previous_bond
                );
                assert!(
                    per_site <= previous_per_site + 1e-12,
                    "E/site grew from {previous_per_site} to {per_site} at V = {coupling}"
                );
                assert!(
                    state.correlations[1] <= previous_bond + 1e-12,
                    "<n0 n1> grew from {previous_bond} to {} at V = {coupling}",
                    state.correlations[1]
                );
            }
            previous = Some((per_site, state.correlations[1]));
        }
    }

    println!("\nfree-ring anchor: ED vs the analytic dispersion");
    for sites in [4usize, 6] {
        let graph = ring_graph(sites);
        let state = exact_extended_state(
            sites,
            &graph,
            0.0,
            &vec![0.0; graph.edges().len()],
            sites / 2,
            sites / 2,
        );
        let analytic = free_ring_energy(sites);
        println!(
            "L = {sites}: ED E = {:.12} vs analytic {:.12} (E/site {:.9} vs {:.9})",
            state.energy,
            analytic,
            state.energy / sites as f64,
            analytic / sites as f64
        );
        assert!(
            (state.energy - analytic).abs() < 1e-10,
            "L = {sites}: ED {} vs analytic {analytic}",
            state.energy
        );
    }
}

/// The bond estimators must be exact on a Slater determinant, and their
/// documented bias at finite `U` must be visible and quantified.
///
/// The free six-site ring is the right anchor: its free ground state fills
/// `k = 0, +1, -1` on both spins, so the density matrix is unique (unlike the
/// four-site ring, whose free ground state is degenerate).
#[test]
fn bond_estimator_is_exact_on_slater_determinants() {
    let sites = 6;
    let graph = ring_graph(sites);
    let zero_couplings = vec![0.0; graph.edges().len()];
    let (states, hamiltonian) = sector(sites, &graph, 0.0, &zero_couplings, 3, 3);
    let pairs: Vec<f64> = graph
        .edges()
        .iter()
        .map(|edge| pair_density(&states, &hamiltonian, edge.source, edge.target))
        .collect();

    println!("\n== F3-W6 bond estimator on the free {sites}-ring (a Slater determinant) ==");
    println!("free Green's function: `lattice_green_function(i, j, 0.0)` at beta = 400");
    let reference = ExtendedHubbardModel::new(
        graph.clone(),
        1.0,
        0.0,
        zero_couplings,
        0.0,
        400.0,
        MODEL_SLICES,
    )
    .expect("extended model");
    let mut particle = DenseMatrix::zeros(sites, sites);
    for row in 0..sites {
        for column in 0..sites {
            particle.set(
                row,
                column,
                reference.hubbard().lattice_green_function(row, column, 0.0),
            );
        }
    }
    let free_green = hole(&particle);
    println!("V | Wick bond energy | ED V*sum(<nn>-1)/N | abs diff | bond correlation (edge 0)");
    for coupling in [0.0_f64, 0.5, 1.0, 2.0] {
        let extended = ExtendedHubbardModel::new(
            graph.clone(),
            1.0,
            0.0,
            vec![coupling; graph.edges().len()],
            0.0,
            0.05,
            MODEL_SLICES,
        )
        .expect("extended model");
        let wick = extended.bond_energy(&free_green, &free_green);
        let from_ed: f64 = graph
            .edges()
            .iter()
            .zip(&pairs)
            .map(|(_, &pair)| coupling * (pair - 1.0))
            .sum::<f64>()
            / sites as f64;
        let correlation = extended.bond_correlation(&free_green, &free_green, 0);
        println!(
            "{coupling:.2} | {wick:+.12} | {from_ed:+.12} | {:.3e} | {correlation:.12}",
            (wick - from_ed).abs()
        );
        // 1e-6 is the repository's own bar for this exact object
        // (`tests/fermion/afqmc.rs`, `bond_correlation_reproduces_the_free_
        // ring_pauli_hole`); the measured difference is printed above.
        assert!(
            (wick - from_ed).abs() < 1e-6,
            "V = {coupling}: Wick {wick} vs ED {from_ed}"
        );
        if coupling > 0.0 {
            assert!(
                (correlation - 7.0 / 9.0).abs() < 1e-6,
                "Pauli hole {correlation} vs 7/9 = {}",
                7.0 / 9.0
            );
        }
    }

    println!("\nfinite U = 2 on the same ring: the equal-time Wick form is biased");
    println!("V | Wick bond energy | ED bond energy | bias");
    for coupling in [0.5_f64, 1.0, 2.0] {
        let couplings = vec![coupling; graph.edges().len()];
        let (states, hamiltonian) = sector(sites, &graph, 2.0, &couplings, 3, 3);
        let expectations = ground_expectations(sites, &states, &hamiltonian);
        let up = to_dense(&exact_particle_green(&states, &hamiltonian, sites, 0));
        let down = to_dense(&exact_particle_green(&states, &hamiltonian, sites, 1));
        let extended =
            ExtendedHubbardModel::new(graph.clone(), 1.0, 2.0, couplings, 0.0, 0.05, MODEL_SLICES)
                .expect("extended model");
        let wick = extended.bond_energy(&hole(&up), &hole(&down));
        let exact: f64 = graph
            .edges()
            .iter()
            .map(|edge| {
                coupling
                    * (pair_density(&states, &hamiltonian, edge.source, edge.target)
                        - expectations.density
                        - expectations.density
                        + 1.0)
            })
            .sum::<f64>()
            / sites as f64;
        println!(
            "{coupling:.2} | {wick:+.9} | {exact:+.9} | {:+.3e}",
            wick - exact
        );
        assert!(
            (wick - exact).abs() > 1e-4,
            "the finite-U Wick bias should be visible: {wick} vs {exact}"
        );
        assert!((expectations.density - 1.0).abs() < 1e-10);
    }
}

/// What the bond term costs inside a measurement: one DQMC sweep, then the
/// equal-time observables with and without `bond_energy`.
#[test]
fn bond_estimator_cost_curve() {
    println!("\n== F3-W6 measurement cost: observables vs observables + bond term ==");
    println!("L | beta | slices | sweep us | obs us | obs+V us | V us | ratio | sign | acceptance");
    for sites in [4usize, 6] {
        let slices = 20;
        let beta = 2.0;
        let model = ring_model(sites, 2.0, beta, slices);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x6730_0000 + sites as u64);
        let mut sampler = DqmcSampler::new(model, &mut rng).expect("sampler");
        for _ in 0..20 {
            sampler.sweep(&mut rng);
        }
        let sweeps = 100;
        let start = Instant::now();
        for _ in 0..sweeps {
            sampler.sweep(&mut rng);
        }
        let sweep_time = start.elapsed().as_secs_f64() / sweeps as f64;

        let fields = sampler.fields().to_vec();
        let model = sampler.model();
        let up = model.green_function(1.0, &fields).expect("up green");
        let down = model.green_function(-1.0, &fields).expect("down green");
        let observables = model.observables(&fields).expect("observables");
        let extended = ExtendedHubbardModel::new(
            ring_graph(sites),
            1.0,
            2.0,
            vec![1.0; sites],
            0.0,
            beta,
            slices,
        )
        .expect("extended model");

        let mut without = || {
            std::hint::black_box(model.observables_from_greens(&up, &down));
        };
        let without_time = seconds_per_call(&mut without);
        let mut with = || {
            let observables = model.observables_from_greens(&up, &down);
            std::hint::black_box(extended.bond_energy(up.inverse(), down.inverse()));
            std::hint::black_box(observables);
        };
        let with_time = seconds_per_call(&mut with);

        println!(
            "{sites} | {beta:.1} | {slices} | {:.2} | {:.3} | {:.3} | {:.3} | {:.3} | {:+.3} | {:.3}",
            sweep_time * 1e6,
            without_time * 1e6,
            with_time * 1e6,
            (with_time - without_time) * 1e6,
            with_time / without_time,
            observables.sign,
            sampler.acceptance(),
        );
        // The ratio is dominated by the ~40 ns baseline of one site sweep, so
        // the production claim is the absolute increment: the bond sum is
        // tens of nanoseconds against a millisecond-scale sweep.
        let increment = with_time - without_time;
        assert!(
            increment < 1e-6,
            "L = {sites}: the bond term added {increment} s to a {without_time} s measurement"
        );
    }
}
