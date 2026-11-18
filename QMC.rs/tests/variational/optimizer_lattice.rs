//! Lattice-spin anchor for the F4-W6 optimizers.
//!
//! The continuum tests in the parent module check the algebra of
//! [`BlockStats`] against a Gaussian closed form. This module adds the
//! complementary evidence the stochastic-reconfiguration rule needs: a genuine
//! spin-1/2 lattice with a dense exact diagonalisation anchor.
//!
//! Model: the eight-site J1-J2 ring at the Majumdar-Ghosh point
//! `J2 = J1/2`, whose ground energy is known exactly, `E0 = -3 N / 8`.
//! Trial state: a two-parameter spin Jastrow with the Marshall sign,
//! `psi(s) = (-1)^{n_A(s)} exp(alpha A(s) + beta B(s))`, where `A` and `B`
//! are the nearest- and next-nearest-neighbour spin correlations. Every
//! configuration of the `S^z = 0` sector is enumerated, so the block
//! statistics are exact (no Monte Carlo noise): the SR trajectory is a
//! deterministic flow on the exact variational energy surface.
//!
//! What is asserted:
//! * the dense ED ground energy equals the Majumdar-Ghosh value;
//! * the variational energy never falls below it (upper-bound theorem);
//! * SR reaches the independently computed variational minimum;
//! * the Fisher-Newton direction equals the natural gradient `-G^-1 S`
//!   (this is the factor-two check of `Newton::propose`);
//! * the energy-weighted Newton step is a descent direction.

use nalgebra::{DMatrix, DVector, SymmetricEigen};
use qmc_rs::variational::kernel::power::SpinSector;
use qmc_rs::variational::{BlockStats, Newton, NewtonModel, Optimizer, StochasticReconfiguration};

const N_SITES: usize = 8;
const J1: f64 = 1.0;
const J2: f64 = 0.5;

/// Marshall sign `(-1)^{number of up spins on the even sublattice}`.
fn marshall_sign(bits: u64) -> f64 {
    let up_even = (0..N_SITES)
        .filter(|&site| site % 2 == 0 && (bits >> site) & 1 == 1)
        .count();
    if up_even % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Nearest- and next-nearest-neighbour spin correlations of one basis state.
fn correlations(bits: u64) -> (f64, f64) {
    let spin = |site: usize| if (bits >> site) & 1 == 1 { 1.0 } else { -1.0 };
    let mut nearest = 0.0;
    let mut next_nearest = 0.0;
    for site in 0..N_SITES {
        nearest += spin(site) * spin((site + 1) % N_SITES);
        next_nearest += spin(site) * spin((site + 2) % N_SITES);
    }
    (nearest, next_nearest)
}

/// Dense `J1-J2` ring Hamiltonian in the balanced `S^z` sector.
fn j1j2_hamiltonian(sector: &SpinSector) -> DMatrix<f64> {
    let dim = sector.dim();
    let mut hamiltonian = DMatrix::zeros(dim, dim);
    for row in 0..dim {
        let bits = sector.bits(row).expect("row inside the sector");
        let mut diagonal = 0.0;
        for site in 0..N_SITES {
            for (neighbour, coupling) in [((site + 1) % N_SITES, J1), ((site + 2) % N_SITES, J2)] {
                let same = ((bits >> site) & 1) == ((bits >> neighbour) & 1);
                diagonal += coupling * if same { 0.25 } else { -0.25 };
                if !same {
                    let flipped = bits ^ (1u64 << site) ^ (1u64 << neighbour);
                    let column = sector.row_of(flipped).expect("a spin flip preserves S^z");
                    hamiltonian[(row, column)] += 0.5 * coupling;
                }
            }
        }
        hamiltonian[(row, row)] += diagonal;
    }
    hamiltonian
}

/// Smallest eigenvalue of the dense Hamiltonian.
fn exact_ground_energy(hamiltonian: &DMatrix<f64>) -> f64 {
    let eigen = SymmetricEigen::new(hamiltonian.clone());
    eigen
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
}

/// Signed amplitudes of the Jastrow state over the whole sector.
fn amplitudes(alpha: f64, beta: f64, sector: &SpinSector) -> Vec<f64> {
    (0..sector.dim())
        .map(|row| {
            let bits = sector.bits(row).expect("row inside the sector");
            let (nearest, next_nearest) = correlations(bits);
            marshall_sign(bits) * (alpha * nearest + beta * next_nearest).exp()
        })
        .collect()
}

/// Exact variational energy `sum |psi|^2 E_L / sum |psi|^2` (independent of
/// [`BlockStats`], so the reference is not circular).
fn lattice_energy(alpha: f64, beta: f64, sector: &SpinSector, hamiltonian: &DMatrix<f64>) -> f64 {
    let psi = DVector::from_vec(amplitudes(alpha, beta, sector));
    let h_psi = hamiltonian * &psi;
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for row in 0..sector.dim() {
        let weight = psi[row] * psi[row];
        numerator += weight * h_psi[row] / psi[row];
        denominator += weight;
    }
    numerator / denominator
}

/// Exact block statistics: every sector configuration with weight
/// `|psi|^2`, local energy `(H psi)/psi`, and `O = (A, B)`.
fn lattice_stats(
    alpha: f64,
    beta: f64,
    sector: &SpinSector,
    hamiltonian: &DMatrix<f64>,
) -> BlockStats {
    let psi = DVector::from_vec(amplitudes(alpha, beta, sector));
    let h_psi = hamiltonian * &psi;
    let mut stats = BlockStats::new(2);
    for row in 0..sector.dim() {
        let bits = sector.bits(row).expect("row inside the sector");
        let (nearest, next_nearest) = correlations(bits);
        let weight = psi[row] * psi[row];
        let local_energy = h_psi[row] / psi[row];
        stats.push_weighted(local_energy, &[nearest, next_nearest], weight);
    }
    stats
}

/// Condition number of the (symmetric positive definite) SR metric.
fn condition_number(metric: &DMatrix<f64>) -> f64 {
    let eigen = SymmetricEigen::new(metric.clone());
    let largest = eigen
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let smallest = eigen
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    largest / smallest.max(1e-300)
}

/// Independent variational minimum: coarse grid followed by a shrinking
/// coordinate pattern search. Uses [`lattice_energy`] only.
fn reference_minimum(sector: &SpinSector, hamiltonian: &DMatrix<f64>) -> (f64, f64, f64) {
    let mut best = (f64::INFINITY, 0.0, 0.0);
    let mut alpha = -2.0;
    while alpha <= 1.0 {
        let mut beta = -1.0;
        while beta <= 1.0 {
            let energy = lattice_energy(alpha, beta, sector, hamiltonian);
            if energy < best.0 {
                best = (energy, alpha, beta);
            }
            beta += 0.025;
        }
        alpha += 0.025;
    }
    let mut step = 0.025;
    while step > 1e-10 {
        let (_, alpha, beta) = best;
        let mut improved = false;
        for (delta_alpha, delta_beta) in [(step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)] {
            let energy =
                lattice_energy(alpha + delta_alpha, beta + delta_beta, sector, hamiltonian);
            if energy < best.0 - 1e-15 {
                best = (energy, alpha + delta_alpha, beta + delta_beta);
                improved = true;
            }
        }
        if !improved {
            step *= 0.5;
        }
    }
    best
}

/// Per-step `(energy, variance, metric condition number)` trace.
type SrTrace = Vec<(f64, f64, f64)>;

/// Final `(energy, variance, parameters, trace)` of an SR run.
type SrRun = (f64, f64, [f64; 2], SrTrace);

/// Run SR with a reject-and-retry trust region. Returns the final energy,
/// variance, parameter vector, and the per-step trace `(E, Var, kappa)`.
fn run_sr(
    learning_rate: f64,
    max_steps: usize,
    sector: &SpinSector,
    hamiltonian: &DMatrix<f64>,
) -> SrRun {
    let mut params = [0.0, 0.0];
    let mut optimizer =
        StochasticReconfiguration::new(learning_rate, 1e-6, 1e-12, 3).expect("SR optimizer");
    let mut trace = Vec::new();
    for _ in 0..max_steps {
        let stats = lattice_stats(params[0], params[1], sector, hamiltonian);
        let energy = stats.energy();
        trace.push((
            energy,
            stats.energy_variance(),
            condition_number(&stats.metric()),
        ));
        let mut accepted = false;
        for _ in 0..12 {
            let delta = optimizer.propose(&stats).expect("SR proposal");
            let candidate = [params[0] + delta[0], params[1] + delta[1]];
            let candidate_energy = lattice_energy(candidate[0], candidate[1], sector, hamiltonian);
            if candidate_energy <= energy + 1e-14 {
                params = candidate;
                optimizer.feedback(true);
                accepted = true;
                break;
            }
            optimizer.feedback(false);
        }
        if !accepted || optimizer.converged() {
            break;
        }
    }
    let final_stats = lattice_stats(params[0], params[1], sector, hamiltonian);
    (
        final_stats.energy(),
        final_stats.energy_variance(),
        params,
        trace,
    )
}

#[test]
fn lattice_spin_sr_reaches_the_exact_variational_minimum() {
    let sector = SpinSector::balanced(N_SITES).expect("S^z = 0 sector");
    assert_eq!(sector.dim(), 70, "C(8,4) basis states");
    let hamiltonian = j1j2_hamiltonian(&sector);
    let ground = exact_ground_energy(&hamiltonian);
    // Majumdar-Ghosh point: E0 = -3 N / 8 = -3 for J1 = 1, J2 = 1/2.
    assert!(
        (ground + 3.0).abs() < 1e-10,
        "dense ED ground energy {ground} vs Majumdar-Ghosh -3"
    );

    let (reference, alpha_ref, beta_ref) = reference_minimum(&sector, &hamiltonian);
    assert!(
        reference >= ground - 1e-12,
        "variational bound violated: {reference} < {ground}"
    );
    println!(
        "ED E0 = {ground:.12}; variational min E = {reference:.12} \
         at (alpha, beta) = ({alpha_ref:.6}, {beta_ref:.6}); gap = {:.6e}",
        reference - ground
    );

    // Learning-rate scan: report the final energy and the number of
    // accepted steps; the best rate is the measured optimal step size.
    let mut best = (f64::INFINITY, 0.0, 0usize, [0.0; 2]);
    for learning_rate in [0.05, 0.1, 0.2, 0.4, 0.8, 1.2] {
        let (energy, variance, params, trace) = run_sr(learning_rate, 60, &sector, &hamiltonian);
        println!(
            "lr = {learning_rate:.2}: E = {energy:.12}, Var = {variance:.3e}, \
             params = ({:.6}, {:.6}), accepted = {}, final kappa = {:.3e}",
            params[0],
            params[1],
            trace.len(),
            trace.last().map(|entry| entry.2).unwrap_or(f64::NAN)
        );
        if energy < best.0 {
            best = (energy, learning_rate, trace.len(), params);
        }
    }
    assert!(
        best.0 <= reference + 1e-7,
        "SR final energy {:.12} vs exact variational minimum {reference:.12}",
        best.0
    );
    assert!(
        best.0 < reference + 1e-4,
        "the measured optimal step must reach the minimum, got {:.3e}",
        best.0 - reference
    );

    // Full trace at the measured optimal learning rate.
    let (energy, variance, params, trace) = run_sr(best.1, 60, &sector, &hamiltonian);
    println!(
        "optimal lr = {:.2} (E = {energy:.12}, Var = {variance:.3e}, \
         params = ({:.6}, {:.6}), accepted = {})",
        best.1,
        params[0],
        params[1],
        trace.len()
    );
    for (step, (e, var, kappa)) in trace.iter().enumerate() {
        println!("  step {step:2}: E = {e:.12}, Var = {var:.3e}, cond(G) = {kappa:.3e}");
    }
    let first = trace.first().expect("at least one block");
    let last = trace.last().expect("at least one block");
    assert!(
        last.0 < first.0,
        "SR must lower the energy: {:.12} -> {:.12}",
        first.0,
        last.0
    );
    assert!(
        last.1 < first.1,
        "SR must lower the local-energy variance: {:.3e} -> {:.3e}",
        first.1,
        last.1
    );
    assert!(
        last.2.is_finite() && last.2 > 0.0,
        "the final metric condition number must be finite and positive, got {}",
        last.2
    );

    // First-step optimal multiplier along the natural-gradient direction:
    // SR takes t = learning_rate, so this is the measured optimal step.
    let stats = lattice_stats(0.0, 0.0, &sector, &hamiltonian);
    let metric = stats.metric();
    let force = DVector::from_vec(stats.force());
    let direction = -metric.cholesky().expect("positive metric").solve(&force);
    let mut best_step = (f64::INFINITY, 0.0);
    for index in 0..=200 {
        let t = index as f64 * 0.01;
        let e = lattice_energy(t * direction[0], t * direction[1], &sector, &hamiltonian);
        if e < best_step.0 {
            best_step = (e, t);
        }
    }
    println!(
        "first-step natural-gradient line search: t* = {:.3}, E = {:.12}",
        best_step.1, best_step.0
    );
    assert!(
        best_step.1 > 0.0 && best_step.1 < 2.0,
        "the measured first-step optimum must be interior, got t* = {}",
        best_step.1
    );
}

#[test]
fn newton_fisher_step_equals_the_natural_gradient() {
    let sector = SpinSector::balanced(N_SITES).expect("S^z = 0 sector");
    let hamiltonian = j1j2_hamiltonian(&sector);
    let stats = lattice_stats(0.0, 0.0, &sector, &hamiltonian);
    let mut newton = Newton::new(NewtonModel::Fisher, 1e-12, 1e-14, 3).expect("Newton optimizer");
    let delta = newton.propose(&stats).expect("Newton proposal");

    // The documented convention is gradient = dE/dp = 2 S, Hessian = 2 G,
    // so the Fisher-Newton step is -2 (2G)^-1 S = -G^-1 S, identical to
    // the natural-gradient direction. Damping 1e-12 is negligible here.
    let metric = stats.metric();
    let force = DVector::from_vec(stats.force());
    let expected = -metric.cholesky().expect("positive metric").solve(&force);
    for component in 0..2 {
        let scale = 1.0 + expected[component].abs();
        assert!(
            (delta[component] - expected[component]).abs() <= 1e-8 * scale,
            "component {component}: Newton {} vs -G^-1 S {}",
            delta[component],
            expected[component]
        );
    }
    println!(
        "Newton Fisher step = ({:.12}, {:.12}); -G^-1 S = ({:.12}, {:.12})",
        delta[0], delta[1], expected[0], expected[1]
    );
}

#[test]
fn newton_energy_weighted_step_is_a_descent_direction() {
    let sector = SpinSector::balanced(N_SITES).expect("S^z = 0 sector");
    let hamiltonian = j1j2_hamiltonian(&sector);
    let stats = lattice_stats(0.0, 0.0, &sector, &hamiltonian);
    let mut newton =
        Newton::new(NewtonModel::EnergyWeighted, 1e-6, 1e-14, 3).expect("Newton optimizer");
    let delta = newton.propose(&stats).expect("Newton proposal");

    // dE = 2 S . delta to first order; the Levenberg shift makes the
    // shifted Hessian positive definite, so this must be negative.
    let slope: f64 = stats
        .force()
        .iter()
        .zip(delta.iter())
        .map(|(force, step)| force * step)
        .sum();
    assert!(
        slope < 0.0,
        "the energy-weighted Newton step must be a descent direction, got 2 S.delta = {}",
        2.0 * slope
    );
    let energy_before = lattice_energy(0.0, 0.0, &sector, &hamiltonian);
    let energy_after = lattice_energy(delta[0], delta[1], &sector, &hamiltonian);
    println!(
        "EnergyWeighted Newton: delta = ({:.9}, {:.9}), 2 S.delta = {:.3e}, \
         E = {energy_before:.12} -> {energy_after:.12} (dE = {:.3e})",
        delta[0],
        delta[1],
        2.0 * slope,
        energy_after - energy_before
    );
    assert!(
        energy_after < energy_before,
        "the energy-weighted Newton step increased the energy: {energy_before:.12} -> {energy_after:.12}"
    );
}
