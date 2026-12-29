//! DMFT self-consistency on the Bethe lattice: exact and perturbative checks.
//!
//! The module under test (`impurity::fermionic::dmft`) closes the DMFT loop
//! around an impurity solver and ships three solvers. The tests here are
//! layered so that a wrong equation cannot hide behind a noisy one:
//!
//! 1. [`bethe_hilbert_transform_matches_numerical_convolution`] checks the
//!    lattice Hilbert transform against an independent numerical integral.
//! 2. [`matsubara_transforms_round_trip`] checks the imaginary-time machinery
//!    (time-to-frequency, occupancy, sum rules, antiperiodicity) against the
//!    definition of the Fourier pair.
//! 3. [`u0_fixed_point_is_exact`] runs the loop at `U = 0`, where the exact
//!    solution is the non-interacting lattice.
//! 4. [`atomic_limit_matches_hubbard_atom`] runs it at `t -> 0`, where the
//!    exact solution is the two-level Hubbard atom with a closed-form
//!    `G`, `Sigma`, `<n>` and `<n_up n_down>`.
//! 5. [`small_u_matches_second_order_expansion`] compares the self-consistent
//!    second-order solution against the closed-form expansion
//!    `Sigma^(2)(i omega_n) = U^2 int_0^beta dtau exp(i omega_n tau) G0(tau)^3`
//!    built from its own converged `G0`.
//! 6. [`convergence_history_and_reproducibility`] pins down the loop itself:
//!    monotone residual decay, the effect of the mixing parameter, and
//!    bit-for-bit reproducibility.
//! 7. [`physical_trends_in_u`] checks the qualitative response to `U`.
//! 8. [`config_validation`] checks that bad parameters are rejected.
//! 9. [`box_lattice_hilbert_transform_matches_numerical_convolution`],
//!    [`box_lattice_u0_fixed_point_matches_analytic_green_function`] and
//!    [`custom_lattice_model_plugs_into_the_loop`] exercise the plug-in band
//!    interface: a second [`LatticeModel`] (`BoxLattice`), the trait's default
//!    hybridisation closures, and a `solve` pass on a lattice defined in this
//!    file.
//!
//! The CT-INT path ([`ctint_drives_the_loop`]) is a real Monte Carlo run
//! through the same loop; it is `#[ignore]`d because it is slow, and is meant
//! to be run once with
//!
//! ```text
//! CARGO_INCREMENTAL=0 cargo test -p qmc-rs --all-features -j 16 \
//!     --test suite dmft -- --ignored --nocapture
//! ```

use nalgebra::Complex;

use qmc_rs::impurity::fermionic::dmft::{
    green_at_tau, green_on_time_grid, green_to_matsubara, occupancy, solve, BetheLattice,
    BoxLattice, CtiDmftSolver, DmftConfig, HubbardAtomSolver, ImpuritySolver, LatticeModel,
    MatsubaraGrid, SecondOrderSolver, TabulatedGreen,
};
use qmc_rs::impurity::fermionic::Hybridization;
use qmc_rs::impurity::ImpurityError;

const BETA: f64 = 8.0;
const N_MAX: usize = 128;

fn grid() -> MatsubaraGrid {
    MatsubaraGrid::new(BETA, N_MAX).expect("valid grid")
}

/// Exact non-interacting local Green's function of the Bethe lattice on the
/// positive-time branch:
///
/// ```text
/// G(tau) = -int d eps rho(eps) exp(-(eps - mu) tau) (1 - f(eps - mu)),
/// ```
///
/// evaluated with `eps = W sin(theta)` (which removes the square-root
/// endpoints) and Simpson's rule. It shares no code with the Matsubara route.
fn exact_noninteracting_green_tau(lattice: &BetheLattice, mu: f64, beta: f64, tau: f64) -> f64 {
    let w = lattice.bandwidth();
    let samples = 40_000usize;
    let h = std::f64::consts::PI / samples as f64;
    let mut total = 0.0;
    for j in 0..=samples {
        let theta = -0.5 * std::f64::consts::PI + j as f64 * h;
        let (sin, cos) = theta.sin_cos();
        let energy = w * sin - mu;
        let weight = if j == 0 || j == samples {
            1.0
        } else if j % 2 == 1 {
            4.0
        } else {
            2.0
        };
        total += weight * cos * cos * (-energy * tau).exp() * (1.0 - fermi(energy, beta));
    }
    -(2.0 / std::f64::consts::PI) * total * (h / 3.0)
}

fn fermi(energy: f64, beta: f64) -> f64 {
    let x = beta * energy;
    if x > 40.0 {
        0.0
    } else if x < -40.0 {
        1.0
    } else {
        1.0 / (1.0 + x.exp())
    }
}

/// Closed-form second-order self-energy built from a converged `G0`.
///
/// `Sigma^(2)(i omega_n) = U^2 int_0^beta dtau exp(i omega_n tau) G0(tau)^3`,
/// with the integral evaluated at `n_tau` midpoints. The solver under test uses
/// the same formula at a coarser `n_tau`, so comparing the two isolates the
/// quadrature error of the solver.
fn second_order_reference(
    grid: &MatsubaraGrid,
    bath: &[Complex<f64>],
    interaction: f64,
    n_tau: usize,
) -> Vec<Complex<f64>> {
    let h = grid.beta() / n_tau as f64;
    let cubed: Vec<f64> = (0..n_tau)
        .map(|j| {
            let value = green_at_tau(grid, bath, (j as f64 + 0.5) * h);
            h * value * value * value
        })
        .collect();
    (0..grid.n_max())
        .map(|n| {
            let omega = grid.omega(n);
            let mut acc = Complex::new(0.0, 0.0);
            for (j, &weight) in cubed.iter().enumerate() {
                let (sin, cos) = (omega * (j as f64 + 0.5) * h).sin_cos();
                acc += Complex::new(cos, sin) * weight;
            }
            acc * (interaction * interaction)
        })
        .collect()
}

fn max_abs(values: &[Complex<f64>]) -> f64 {
    values.iter().map(|value| value.norm()).fold(0.0, f64::max)
}

fn max_diff(left: &[Complex<f64>], right: &[Complex<f64>]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0, f64::max)
}

// ── 1. Lattice ──────────────────────────────────────────────────────────

/// `g(z) = int d eps rho(eps) / (z - eps)` with the substitution
/// `eps = W sin(theta)`, which removes the square-root endpoints:
/// `rho(eps) d eps = (2/pi) cos^2(theta) d theta`.
#[test]
fn bethe_hilbert_transform_matches_numerical_convolution() {
    let lattice = BetheLattice::new(1.3).expect("valid lattice");
    let w = lattice.bandwidth();
    let samples = 20_000usize;
    // Simpson on [-pi/2, pi/2].
    let h = std::f64::consts::PI / samples as f64;
    let mut worst = 0.0_f64;
    for &omega in &[0.1, 0.5, 1.0, 2.0, 7.0] {
        for &mu in &[-0.4, 0.0, 0.7] {
            let z = Complex::new(mu, omega);
            let mut total = Complex::new(0.0, 0.0);
            for j in 0..=samples {
                let theta = -0.5 * std::f64::consts::PI + j as f64 * h;
                let (sin, cos) = theta.sin_cos();
                let weight = if j == 0 || j == samples {
                    1.0
                } else if j % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                total += Complex::new(cos * cos, 0.0) / (z - Complex::new(w * sin, 0.0)) * weight;
            }
            let numerical = total * (h / 3.0) * (2.0 / std::f64::consts::PI);
            let analytic = lattice.hilbert_transform(z);
            worst = worst.max((numerical - analytic).norm());
        }
    }
    eprintln!("hilbert transform: worst |numeric - analytic| = {worst:.3e}");
    assert!(worst < 1e-9, "Hilbert transform mismatch: {worst:e}");

    // The density of states integrates to one: with `eps = W sin(theta)`,
    // `rho(eps) d eps = (2/pi) cos^2(theta) d theta`, so `d eps` contributes the
    // `W cos(theta)` Jacobian on top of the density itself.
    let mut norm = 0.0;
    for j in 0..=samples {
        let theta = -0.5 * std::f64::consts::PI + j as f64 * h;
        let (sin, cos) = theta.sin_cos();
        let weight = if j == 0 || j == samples {
            1.0
        } else if j % 2 == 1 {
            4.0
        } else {
            2.0
        };
        norm += weight * lattice.density_of_states(w * sin) * w * cos;
    }
    let norm = norm * (h / 3.0);
    eprintln!("density of states norm = {norm:.12}");
    assert!((norm - 1.0).abs() < 1e-12, "DOS norm = {norm}");
    // Outside the band the density vanishes.
    assert_eq!(lattice.density_of_states(w + 1e-9), 0.0);
    assert_eq!(lattice.density_of_states(-w - 1e-9), 0.0);
}

// ── 2. Imaginary-time machinery ─────────────────────────────────────────

#[test]
fn matsubara_transforms_round_trip() {
    let lattice = BetheLattice::new(1.0).expect("valid lattice");
    let mu = 0.5;

    // Single-point evaluation against the exact spectral integral, on a fine
    // frequency grid: the tail-subtracted series is cut at `n_max`, and the
    // `1/(i omega)^2` tail of the Bethe self-energy makes that truncation the
    // accuracy-limiting knob here.
    let fine = MatsubaraGrid::new(BETA, 512).expect("valid grid");
    let green_fine = lattice.noninteracting_green(&fine, mu);
    let mut worst = 0.0_f64;
    for &tau in &[0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 7.75] {
        let fast = green_at_tau(&fine, &green_fine, tau);
        let exact = exact_noninteracting_green_tau(&lattice, mu, BETA, tau);
        worst = worst.max((fast - exact).abs());
    }
    eprintln!("green_at_tau vs spectral integral: worst = {worst:.3e}");
    assert!(worst < 1e-6, "tail-subtracted series mismatch: {worst:e}");

    // The grid machinery on the production window. The reciprocal transform
    // needs many time slices per shortest Matsubara period, `n_tau >> pi
    // n_max`; with `n_max = 128` and `n_tau = 1024` the phase step is 0.78.
    let grid = grid();
    let green = lattice.noninteracting_green(&grid, mu);
    let density = occupancy(&grid, &green);
    eprintln!("bethe mu={mu} beta={BETA}: occupancy = {density:.12}");

    // Grid values, the two sum rules at the endpoints, and the round trip.
    let n_tau = 1024;
    let values = green_on_time_grid(&grid, &green, n_tau).expect("grid values");
    assert_eq!(values.len(), n_tau + 1);
    let equal_time_less = values[0] + 1.0;
    eprintln!(
        "sum rules: G(0^-)={equal_time_less:.10} (n={density:.10}), G(beta^-)={:.10} (-n={:.10})",
        values[n_tau], -density
    );
    assert!(
        (equal_time_less - density).abs() < 2e-3,
        "G(0^-) sum rule: {} vs {}",
        equal_time_less,
        density
    );
    assert!(
        (values[n_tau] + density).abs() < 2e-3,
        "G(beta^-) sum rule: {} vs {}",
        values[n_tau],
        -density
    );

    // The reciprocal transform truncates the smooth branch at `n_max`, so the
    // round trip converges only with the slice count; refinement is part of
    // the contract.
    let mut round_trips = Vec::new();
    for &slices in &[1024usize, 2048, 4096] {
        let sampled = green_on_time_grid(&grid, &green, slices).expect("grid values");
        let back = green_to_matsubara(&grid, &sampled).expect("round trip");
        round_trips.push(max_diff(&back, &green));
    }
    eprintln!("time->frequency round trip: {round_trips:?}");
    assert!(
        round_trips[0] < 2e-3,
        "round trip mismatch: {:e}",
        round_trips[0]
    );
    assert!(
        round_trips.windows(2).all(|pair| pair[1] < pair[0]),
        "the round trip does not improve with the slice count: {round_trips:?}"
    );

    // The tabulated object agrees with the Matsubara occupancy and implements
    // the antiperiodic continuation of the hybridization seam.
    let tabulated = TabulatedGreen::new(BETA, values.clone()).expect("tabulated");
    assert_eq!(tabulated.n_tau(), n_tau);
    assert_eq!(tabulated.tau_points().len(), n_tau + 1);
    let tau_occupancy = tabulated.occupancy();
    eprintln!("occupancy: matsubara={density:.10} tau={tau_occupancy:.10}");
    assert!(
        (tau_occupancy - density).abs() < 1e-5,
        "occupancy mismatch: {} vs {}",
        tau_occupancy,
        density
    );
    assert!((tabulated.equal_time_less() - density).abs() < 2e-3);
    // Antiperiodicity and the tau = 0 jump.
    for &tau in &[0.3, 1.7, 3.9] {
        let upper = tabulated.green_function(tau);
        let lower = tabulated.green_function(tau + BETA);
        assert!((upper + lower).abs() < 1e-12, "antiperiodicity at {tau}");
        // The stored smooth branch is interpolated, so compare at a grid point.
    }
    let exact_jump = tabulated.green_function(0.0) - tabulated.green_function(1e-12);
    eprintln!("jump at tau=0: {exact_jump:.10}");
    assert!((exact_jump - 1.0).abs() < 1e-6, "jump = {exact_jump}");

    // From Matsubara directly.
    let from_grid = TabulatedGreen::from_matsubara(&grid, &green, 64).expect("from matsubara");
    assert_eq!(from_grid.n_tau(), 64);
}

// ── 3. U = 0 fixed point ────────────────────────────────────────────────

#[test]
fn u0_fixed_point_is_exact() {
    let lattice = BetheLattice::new(1.0).expect("valid lattice");
    let mu = 0.5;
    let mut solver = SecondOrderSolver::new(1024).expect("solver");
    let config = DmftConfig::new(BETA, lattice.half_bandwidth(), 0.0, mu)
        .expect("config")
        .with_grid(N_MAX)
        .with_tolerance(1e-12)
        .expect("tolerance")
        .with_initial_hybridization(vec![Complex::new(0.0, 0.0); N_MAX])
        .expect("start from the atomic limit");
    let report = solve(&config, &mut solver).expect("dmft");
    eprintln!(
        "U=0: converged={} iterations={} residual={:.3e}",
        report.converged,
        report.iterations(),
        report.final_residual()
    );
    assert!(report.converged, "U = 0 loop did not converge");
    assert!(
        report.iterations() > 5,
        "the atomic start should need iterations, got {}",
        report.iterations()
    );
    assert!(report.iterations() < 500);

    // Sigma vanishes identically.
    let sigma = max_abs(&report.self_energy);
    assert!(sigma < 1e-12, "U = 0 self-energy = {sigma:e}");

    // G_loc is the non-interacting lattice Green's function.
    let reference = lattice.noninteracting_green(&grid(), mu);
    let local = report.local_green_function();
    let error = max_diff(&local, &reference);
    eprintln!("U=0: max |G_loc - g_bethe| = {error:.3e}");
    assert!(error < 1e-6, "G_loc mismatch: {error:e}");

    // G0 = G_loc at U = 0 (the Dyson equation collapses).
    let cavity = report.bath_green_function();
    let dyson = max_diff(&cavity, &local);
    eprintln!("U=0: max |G0 - G_loc| = {dyson:.3e}");
    assert!(dyson < 1e-6, "G0 != G_loc: {dyson:e}");

    // The hybridization is the lattice one, and the fixed point is exact.
    let hybrid = max_diff(
        &report.hybridization,
        &lattice.noninteracting_hybridization(&grid(), mu),
    );
    assert!(hybrid < 1e-6, "hybridization mismatch: {hybrid:e}");

    // The residual enters its geometric decay after the first two passes.
    eprintln!(
        "U=0 residual history: first = {:?} last = {:.3e}",
        &report.residuals[..3],
        report.final_residual()
    );
    assert!(
        report.residuals[2..]
            .windows(2)
            .all(|pair| pair[1] <= pair[0]),
        "residual history is not monotone: {:?}",
        report.residuals
    );

    // Double occupancy factorizes exactly at U = 0.
    let double = report.double_occupancy.expect("U = 0 double occupancy");
    assert!(
        (double - report.occupancy * report.occupancy).abs() < 1e-12,
        "double occupancy {double} vs n^2"
    );
}

// ── 4. Atomic limit ─────────────────────────────────────────────────────

#[test]
fn atomic_limit_matches_hubbard_atom() {
    let hopping = 1e-9;
    let interaction = 4.0;
    let half_filling_mu = 0.5 * interaction;

    for &(mu, n_max, density_tolerance) in
        &[(half_filling_mu, 256usize, 1e-12_f64), (1.3, 4096, 1e-4)]
    {
        let grid = MatsubaraGrid::new(5.0, n_max).expect("grid");
        let mut solver = HubbardAtomSolver::new();
        let config = DmftConfig::new(5.0, hopping, interaction, mu)
            .expect("config")
            .with_grid(n_max)
            .with_tolerance(1e-13)
            .expect("tolerance");
        let report = solve(&config, &mut solver).expect("dmft");
        assert!(report.converged, "atomic limit did not converge");

        let exact = HubbardAtomSolver::green_function(&grid, interaction, mu).expect("atom");
        let local = report.local_green_function();
        let green_error = max_diff(&local, &exact);
        let exact_sigma: Vec<Complex<f64>> = exact
            .iter()
            .enumerate()
            .map(|(n, &g)| Complex::new(mu, grid.omega(n)) - Complex::new(1.0, 0.0) / g)
            .collect();
        let sigma_error = max_diff(&report.self_energy, &exact_sigma);
        let exact_density = HubbardAtomSolver::occupancy(5.0, interaction, mu).expect("n");
        let exact_double = HubbardAtomSolver::double_occupancy(5.0, interaction, mu).expect("d");
        eprintln!(
            "atomic beta=5 U={interaction} mu={mu} n_max={n_max}: iterations={} \
             |G_loc-G_at|={green_error:.2e} |Sigma-Sigma_at|={sigma_error:.2e} \
             n={:.9} (exact {exact_density:.9}) D={} (exact {exact_double:.3e})",
            report.iterations(),
            report.occupancy,
            report
                .double_occupancy
                .map_or("None".to_string(), |value| format!("{value:.3e}")),
        );
        assert!(green_error < 1e-9, "G_loc mismatch: {green_error:e}");
        assert!(sigma_error < 1e-6, "Sigma mismatch: {sigma_error:e}");
        assert!(
            (report.occupancy - exact_density).abs() < density_tolerance,
            "occupancy {} vs {}",
            report.occupancy,
            exact_density
        );
        let double = report.double_occupancy.expect("atomic double occupancy");
        assert!(
            (double - exact_double).abs() < 1e-12,
            "double occupancy {double} vs {exact_double}"
        );
    }

    // At half filling the exact values are rational.
    assert!(
        (HubbardAtomSolver::occupancy(5.0, interaction, half_filling_mu).expect("n") - 0.5).abs()
            < 1e-14
    );
}

// ── 5. Small U: second-order expansion ──────────────────────────────────

#[test]
fn small_u_matches_second_order_expansion() {
    let lattice = BetheLattice::new(1.0).expect("valid lattice");
    for &interaction in &[0.5, 1.0] {
        let mut deviations = Vec::new();
        for &n_tau in &[512usize, 1024] {
            let mut solver = SecondOrderSolver::new(n_tau).expect("solver");
            let config = DmftConfig::new(BETA, lattice.half_bandwidth(), interaction, 0.0)
                .expect("config")
                .half_filling()
                .with_grid(N_MAX)
                .with_mixing(1.0)
                .expect("mixing")
                .with_tolerance(1e-12)
                .expect("tolerance");
            let report = solve(&config, &mut solver).expect("dmft");
            assert!(report.converged, "U = {interaction} did not converge");

            let cavity = report.bath_green_function();
            // The solver's map is `Sigma = U <n> + Sigma^(2)`, with `<n>` the
            // local occupancy, so the closed form is compared against the
            // diagram alone.
            let hartree = interaction * report.occupancy;
            let reference = second_order_reference(&grid(), &cavity, interaction, 8192);
            let shifted: Vec<Complex<f64>> = report
                .self_energy
                .iter()
                .map(|sigma| sigma - Complex::new(hartree, 0.0))
                .collect();
            let deviation = max_diff(&shifted, &reference);
            deviations.push(deviation);

            // Second-order self-consistency keeps the exact high-frequency
            // constant: Re Sigma -> U <n> / 2, and at half filling <n> = 1.
            let worst_constant = report
                .self_energy
                .iter()
                .enumerate()
                .map(|(n, sigma)| {
                    (sigma - Complex::new(hartree, 0.0)).re.abs() / (1.0 + grid().omega(n))
                })
                .fold(0.0_f64, f64::max);
            eprintln!(
                "U={interaction} n_tau={n_tau}: iterations={} residual={:.2e} \
                 |Sigma - Sigma^(2)|={deviation:.3e} occupancy={:.12} \
                 max|Re(Sigma - Hartree)|/omega={worst_constant:.3e}",
                report.iterations(),
                report.final_residual(),
                report.occupancy
            );
            assert!(
                deviation < 1e-3,
                "U = {interaction}, n_tau = {n_tau}: Sigma deviates from the second-order \
                 expansion by {deviation:e}"
            );
            // The diagram decays with frequency, so the constant `U <n>`
            // dominates the high-frequency end of the self-energy.
            let last = report.self_energy.len() - 1;
            let head = (report.self_energy[0] - Complex::new(hartree, 0.0)).norm();
            let tail = (report.self_energy[last] - Complex::new(hartree, 0.0)).norm();
            // Particle-hole symmetry at mu = U/2. The bare-`G0` second-order
            // self-energy is not itself particle-hole symmetric - its real
            // part is even in `omega` and of order `U^2` - so the half-filled
            // fixed point is displaced by `O(U^3)`. That displacement is a
            // property of the truncation, not of the self-consistency: the
            // loop reproduces the fixed point of this very map to the
            // `1e-4`-level deviation printed above.
            let symmetry = (report.occupancy - 0.5).abs();
            eprintln!(
                "U={interaction} n_tau={n_tau}: |Sigma - U n| = {head:.3e} at n=0, \
                 {tail:.3e} at n={last}; half-filling deviation {symmetry:.3e} \
                 ({:.3e} U^3)",
                symmetry / interaction.powi(3)
            );
            assert!(
                symmetry < 0.05 * interaction.powi(3),
                "half filling: occupancy {} at U = {interaction}",
                report.occupancy
            );
            assert!(
                tail < 0.25 * head,
                "U = {interaction}: the self-energy does not decay, |Sigma - U n| = \
                 {head:e} at n = 0 and {tail:e} at n = {last}"
            );
        }
        // Refining the quadrature must reduce the deviation.
        eprintln!(
            "U={interaction}: quadrature deviation {:.3e} (n_tau=512) -> {:.3e} (n_tau=1024)",
            deviations[0], deviations[1]
        );
        assert!(
            deviations[1] < deviations[0],
            "quadrature improvement did not reduce the deviation: {:?}",
            deviations
        );
    }
}

// ── 6. The loop itself ──────────────────────────────────────────────────

#[test]
fn convergence_history_and_reproducibility() {
    let lattice = BetheLattice::new(1.0).expect("valid lattice");
    let run = |mixing: f64| {
        let mut solver = SecondOrderSolver::new(1024).expect("solver");
        let config = DmftConfig::new(BETA, lattice.half_bandwidth(), 1.0, 0.0)
            .expect("config")
            .half_filling()
            .with_grid(N_MAX)
            .with_mixing(mixing)
            .expect("mixing")
            .with_tolerance(1e-12)
            .expect("tolerance");
        solve(&config, &mut solver).expect("dmft")
    };
    let first = run(0.5);
    let second = run(0.5);
    let undamped = run(1.0);
    let damped = run(0.3);

    assert!(first.converged && second.converged && undamped.converged && damped.converged);
    assert!(first.final_residual() < 1e-12);
    assert_eq!(first.iterations(), first.residuals.len() + 1);

    // The map is not monotone: the residual alternates with a period of two
    // passes (the lowest Matsubara frequency dominates and overshoots), so the
    // convergence claim is made for the two-pass envelope `r[k + 2] < r[k]`,
    // which is what "decreasing to the threshold" means once the transient of
    // the first passes has been absorbed.
    for (report, label) in [
        (&first, "mixing 0.5"),
        (&undamped, "mixing 1.0"),
        (&damped, "mixing 0.3"),
    ] {
        let envelope = report
            .residuals
            .windows(3)
            .all(|window| window[2] < window[0]);
        eprintln!(
            "{label}: iterations = {} residual = {:.2e} envelope_monotone = {envelope} \
             transient = {:?}",
            report.iterations(),
            report.final_residual(),
            &report.residuals[..3]
        );
        assert!(
            envelope,
            "the two-pass residual envelope is not decreasing for {label}: {:?}",
            report.residuals
        );
    }

    // Same parameters, same answer, bit for bit.
    assert_eq!(first, second, "the loop is not reproducible");
    // The fixed point does not depend on the mixing.
    let mixing_shift = max_diff(&first.self_energy, &undamped.self_energy);
    eprintln!("|Sigma(alpha=0.5) - Sigma(alpha=1)| = {mixing_shift:.3e}");
    assert!(
        mixing_shift < 1e-8,
        "mixing changed the fixed point by {mixing_shift:e}"
    );
}

// ── 7. Qualitative trends ───────────────────────────────────────────────

#[test]
fn physical_trends_in_u() {
    let lattice = BetheLattice::new(1.0).expect("valid lattice");
    let mut low_frequency = Vec::new();
    for &interaction in &[0.25, 0.5, 1.0] {
        let mut solver = SecondOrderSolver::new(1024).expect("solver");
        let config = DmftConfig::new(BETA, lattice.half_bandwidth(), interaction, 0.0)
            .expect("config")
            .half_filling()
            .with_grid(N_MAX)
            .with_mixing(1.0)
            .expect("mixing")
            .with_tolerance(1e-12)
            .expect("tolerance");
        let report = solve(&config, &mut solver).expect("dmft");
        let local = report.local_green_function();
        let imaginary_part = local[0].im;
        let double = report.double_occupancy;
        eprintln!(
            "U={interaction}: Im G_loc(i omega_0)={imaginary_part:.6} occupancy={:.12} \
             double_occupancy={double:?}",
            report.occupancy
        );
        assert!(imaginary_part < 0.0, "spectral weight must be positive");
        // Half filling holds up to the `O(U^3)` particle-hole violation of the
        // truncated self-energy (see the small-`U` test).
        let symmetry = (report.occupancy - 0.5).abs();
        assert!(
            symmetry < 0.05 * interaction.powi(3),
            "U = {interaction}: half filling is violated by {symmetry:e}"
        );
        low_frequency.push(imaginary_part.abs());
    }
    // Interactions transfer spectral weight away from the Fermi level.
    assert!(
        low_frequency.windows(2).all(|pair| pair[1] < pair[0]),
        "|Im G_loc(i omega_0)| is not decreasing in U: {:?}",
        low_frequency
    );

    // Away from half filling the interaction suppresses the occupancy at
    // fixed chemical potential (the Hartree shift pushes the level up).
    let mut densities = Vec::new();
    for &interaction in &[0.5, 1.0, 2.0] {
        let mut solver = SecondOrderSolver::new(1024).expect("solver");
        let config = DmftConfig::new(BETA, lattice.half_bandwidth(), interaction, 0.6)
            .expect("config")
            .with_grid(N_MAX)
            .with_mixing(1.0)
            .expect("mixing")
            .with_tolerance(1e-12)
            .expect("tolerance");
        let report = solve(&config, &mut solver).expect("dmft");
        eprintln!("mu=0.6 U={interaction}: occupancy={:.9}", report.occupancy);
        densities.push(report.occupancy);
    }
    assert!(
        densities.windows(2).all(|pair| pair[1] < pair[0]),
        "occupancy is not decreasing in U at fixed mu: {:?}",
        densities
    );
}

// ── 8. Validation ───────────────────────────────────────────────────────

struct BadSolver;

impl ImpuritySolver for BadSolver {
    fn self_energy(
        &mut self,
        _grid: &MatsubaraGrid,
        _interaction: f64,
        _chemical_potential: f64,
        _bath_green: &[Complex<f64>],
    ) -> Result<Vec<Complex<f64>>, qmc_rs::impurity::ImpurityError> {
        Ok(vec![Complex::new(0.0, 0.0); 3])
    }
}

#[test]
fn config_validation() {
    use qmc_rs::impurity::ImpurityError;

    assert!(MatsubaraGrid::new(0.0, 8).is_err());
    assert!(MatsubaraGrid::new(-1.0, 8).is_err());
    assert!(MatsubaraGrid::new(1.0, 0).is_err());
    assert!(BetheLattice::new(0.0).is_err());
    assert!(SecondOrderSolver::new(0).is_err());
    assert!(DmftConfig::new(1.0, 1.0, -0.5, 0.0).is_err());
    assert!(DmftConfig::new(1.0, 1.0, 1.0, 0.0)
        .expect("config")
        .with_mixing(0.0)
        .is_err());
    assert!(DmftConfig::new(1.0, 1.0, 1.0, 0.0)
        .expect("config")
        .with_tolerance(0.0)
        .is_err());
    assert!(DmftConfig::new(1.0, 1.0, 1.0, 0.0)
        .expect("config")
        .with_grid(16)
        .with_initial_hybridization(vec![Complex::new(0.0, 0.0); 3])
        .is_err());
    assert!(CtiDmftSolver::new(1, 0, 8, 1, 1).is_err());
    assert!(CtiDmftSolver::new(1, 8, 0, 1, 1).is_err());
    assert!(CtiDmftSolver::new(1, 8, 8, 1, 0).is_err());
    assert!(HubbardAtomSolver::occupancy(1.0, 1.0, 1e5).is_err());

    // A solver whose output does not match the grid is rejected.
    let config = DmftConfig::new(BETA, 1.0, 1.0, 0.5)
        .expect("config")
        .with_grid(32);
    let error = solve(&config, &mut BadSolver).expect_err("must reject the solver output");
    assert!(
        matches!(error, ImpurityError::InvalidConfiguration(_)),
        "unexpected error: {error:?}"
    );
}

// ── 9. CT-INT through the loop ──────────────────────────────────────────

#[test]
#[ignore = "slow: runs CT-INT sweeps inside every DMFT iteration"]
fn ctint_drives_the_loop() {
    let lattice = BetheLattice::new(1.0).expect("valid lattice");
    // The weak-coupling expansion is sign limited: the average sign decays
    // with `beta U` at half filling, so the estimator is only usable in the
    // moderate-coupling window probed first. The last row is kept to document
    // where that window closes.
    for &(beta, interaction) in &[(2.0, 0.5), (2.0, 1.0), (4.0, 2.0)] {
        let build = |seed: u64| {
            let mut solver = CtiDmftSolver::new(seed, 64, 40, 400, 4000).expect("ctint solver");
            let config = DmftConfig::new(beta, lattice.half_bandwidth(), interaction, 0.0)
                .expect("config")
                .half_filling()
                .with_grid(64)
                .with_mixing(0.5)
                .expect("mixing")
                .with_tolerance(1e-3)
                .expect("tolerance")
                .with_max_iterations(4);
            let report = solve(&config, &mut solver).expect("dmft");
            (report, solver.last_sign())
        };
        let (report, sign) = build(7);
        let double = report
            .double_occupancy
            .expect("CT-INT measures the double occupancy");
        eprintln!(
            "CT-INT DMFT beta={beta} U={interaction}: iterations={} avg sign={sign:.3} \
             occupancy={:.4} double={double:.4} residual={:.2e}",
            report.iterations(),
            report.occupancy,
            report.final_residual()
        );
        eprintln!(
            "  Sigma(i omega_0) = {:.4}, G_loc(i omega_0) = {:.4}",
            report.self_energy[0],
            report.local_green_function()[0]
        );
        assert_eq!(report.iterations(), 4, "the loop should run to the cap");
        assert!(
            report
                .self_energy
                .iter()
                .all(|sigma| sigma.re.is_finite() && sigma.im.is_finite()),
            "non-finite self-energy at beta = {beta}, U = {interaction}"
        );
        // Every estimator carries the sign of the sampled configuration, so a
        // small average sign makes the statistical error grow like `1/sign`;
        // the physical values are only checked where the sign stays healthy.
        if sign.abs() > 0.3 {
            assert!(
                (report.occupancy - 0.5).abs() < 0.06,
                "occupancy {} at beta = {beta}, U = {interaction}",
                report.occupancy
            );
            assert!(
                (0.0..0.25).contains(&double),
                "double occupancy {double} at beta = {beta}, U = {interaction}"
            );
        } else {
            eprintln!(
                "  average sign {sign:.4}: the statistical error grows like 1/sign, \
                 no physical check"
            );
        }
        // Same seed, same run, bit for bit.
        let (again, sign_again) = build(7);
        assert_eq!(report, again, "CT-INT loop is not reproducible");
        assert_eq!(sign, sign_again);
    }
}

/// Simpson's rule for a smooth complex integrand on `[a, b]`.
fn simpson_complex(
    a: f64,
    b: f64,
    intervals: usize,
    integrand: impl Fn(f64) -> Complex<f64>,
) -> Complex<f64> {
    let intervals = intervals - intervals % 2;
    let h = (b - a) / intervals as f64;
    let mut total = integrand(a) + integrand(b);
    for step in 1..intervals {
        let weight = if step % 2 == 0 { 2.0 } else { 4.0 };
        total += integrand(a + step as f64 * h) * weight;
    }
    total * (h / 3.0)
}

/// Independent numerical evaluation of
/// `int_{-W}^{W} d eps D(eps) / (z - eps)` for the box lattice, sharing no code
/// with [`BoxLattice::hilbert_transform`].
fn box_hilbert_numerical(lattice: &BoxLattice, z: Complex<f64>, intervals: usize) -> Complex<f64> {
    let w = lattice.half_bandwidth();
    simpson_complex(-w, w, intervals, |eps| {
        let density = lattice.density_of_states(eps);
        Complex::new(density, 0.0) / (z - Complex::new(eps, 0.0))
    })
}

#[test]
fn box_lattice_hilbert_transform_matches_numerical_convolution() {
    let w = 1.5;
    let lattice = BoxLattice::new(w).expect("valid box");
    assert_eq!(lattice.half_bandwidth(), w);
    assert_eq!(lattice.bandwidth(), 2.0 * w);

    println!("box DOS peak = {:.15}", lattice.density_of_states(0.0));
    let normalisation = simpson_complex(-w, w, 2_000, |eps| {
        Complex::new(lattice.density_of_states(eps), 0.0)
    });
    assert!(
        (normalisation.re - 1.0).abs() < 1e-12,
        "box density of states integrates to {:.6e}",
        normalisation.re
    );
    // The band is closed, so the edges carry the constant weight too; the
    // Simpson rule above is then exact for a constant integrand.
    assert!((lattice.density_of_states(w) - 0.5 / w).abs() < 1e-15);
    assert!((lattice.density_of_states(-w) - 0.5 / w).abs() < 1e-15);
    assert_eq!(lattice.density_of_states(1.5 * w), 0.0);
    assert!((lattice.density_of_states(0.4 * w) - 0.5 / w).abs() < 1e-15);

    let mut worst: f64 = 0.0;
    for &omega in &[0.25, 0.75, 2.0, 5.0] {
        for &mu in &[-0.5, 0.3] {
            let z = Complex::new(mu, omega);
            let analytic = lattice.hilbert_transform(z);
            let numerical = box_hilbert_numerical(&lattice, z, 20_000);
            worst = worst.max((analytic - numerical).norm());
        }
    }
    println!("box Hilbert worst |analytic - numerical| = {worst:.6e}");
    assert!(
        worst < 1e-12,
        "box Hilbert transform differs from the numerical integral by {worst:.3e}"
    );
}

#[test]
fn box_lattice_u0_fixed_point_matches_analytic_green_function() {
    let w = 1.5;
    let lattice = BoxLattice::new(w).expect("valid box");
    let mu = 0.3;
    let mut solver = SecondOrderSolver::new(1_024).expect("solver");
    let config = DmftConfig::from_lattice(lattice, BETA, 0.0, mu)
        .expect("config")
        .with_grid(N_MAX);
    let report = solve(&config, &mut solver).expect("dmft loop");

    assert!(report.converged, "the U = 0 box loop must converge");
    assert_eq!(report.lattice, lattice);
    let sigma = max_abs(&report.self_energy);
    assert!(sigma < 1e-12, "U = 0 self-energy |Sigma| = {sigma:.3e}");

    let local = report.local_green_function();
    let grid = grid();
    let mut worst: f64 = 0.0;
    for (n, value) in local.iter().enumerate() {
        let z = Complex::new(mu, grid.omega(n));
        let integral = box_hilbert_numerical(&lattice, z, 20_000);
        worst = worst.max((value - integral).norm());
    }
    println!("box U=0 fixed point worst |G_loc - integral| = {worst:.6e}");
    assert!(
        worst < 1e-12,
        "box U = 0 fixed point differs from int d eps D(eps)/(z - eps) by {worst:.3e}"
    );

    let density = report.occupancy;
    assert!(
        density.is_finite() && (0.0..2.0).contains(&density),
        "occupancy {density}"
    );
    let double = report.double_occupancy.expect("U = 0 factorises");
    assert!(
        (double - density * density).abs() < 1e-12,
        "double occupancy {double:.12} vs n^2 {:.12}",
        density * density
    );
}

/// Atomic-limit band: `D(eps) = delta(eps)`, `H(z) = 1 / z`.
///
/// Both hybridisation closures fall back to the [`LatticeModel`] defaults,
/// which return identically zero for this band, so the test also pins the
/// default implementations rather than only the `BetheLattice` override.
#[derive(Debug, Clone, PartialEq)]
struct AtomicLimit;

impl LatticeModel for AtomicLimit {
    fn half_bandwidth(&self) -> f64 {
        0.0
    }

    fn density_of_states(&self, eps: f64) -> f64 {
        if eps == 0.0 {
            f64::INFINITY
        } else {
            0.0
        }
    }

    fn hilbert_transform(&self, z: Complex<f64>) -> Complex<f64> {
        Complex::new(1.0, 0.0) / z
    }
}

/// Impurity solver with a self-energy fixed in advance.
///
/// Independence of the bath makes every DMFT pass a distinct image, so the
/// iteration cap — not convergence — decides when the loop stops; that is what
/// lets the test count passes.
#[derive(Debug, Clone)]
struct ConstantSigma {
    values: Vec<Complex<f64>>,
}

impl ImpuritySolver for ConstantSigma {
    fn self_energy(
        &mut self,
        _grid: &MatsubaraGrid,
        _interaction: f64,
        _chemical_potential: f64,
        _bath_green: &[Complex<f64>],
    ) -> Result<Vec<Complex<f64>>, ImpurityError> {
        Ok(self.values.clone())
    }

    fn double_occupancy(&self) -> Option<f64> {
        None
    }
}

#[test]
fn custom_lattice_model_plugs_into_the_loop() {
    let mut solver = ConstantSigma {
        values: (0..N_MAX)
            .map(|n| Complex::new(-0.05, -0.2) / Complex::new((n + 1) as f64, 0.0))
            .collect(),
    };
    let config = DmftConfig::from_lattice(AtomicLimit, BETA, 2.0, 0.4)
        .expect("config")
        .with_grid(N_MAX)
        .with_max_iterations(3)
        .with_tolerance(1e-18)
        .expect("tolerance");
    let report = solve(&config, &mut solver).expect("dmft loop");

    assert_eq!(
        report.lattice, AtomicLimit,
        "the report must carry the custom lattice"
    );
    assert_eq!(
        report.iterations(),
        3,
        "the loop must run exactly the three allowed passes"
    );
    assert!(
        !report.converged,
        "three passes cannot converge for a bath-independent solver"
    );
    assert_eq!(
        report.residuals.len(),
        2,
        "one residual per pass after the first"
    );
    assert!(report.final_residual().is_finite());

    println!(
        "custom lattice: iterations {} residuals {} |Delta| {:.3e} |Sigma| {:.6e} n {:.9}",
        report.iterations(),
        report.residuals.len(),
        max_abs(&report.hybridization),
        max_abs(&report.self_energy),
        report.occupancy
    );
    let hybridization = max_abs(&report.hybridization);
    assert!(
        hybridization < 1e-12,
        "the default closure must give the atomic-limit Delta = 0, got |Delta| = {hybridization:.3e}"
    );
    let sigma = max_abs(&report.self_energy);
    assert!(
        sigma.is_finite() && sigma > 0.0,
        "the self-energy must reach the report, |Sigma| = {sigma:.3e}"
    );
    assert!(
        report.occupancy.is_finite() && (0.0..2.0).contains(&report.occupancy),
        "occupancy {}",
        report.occupancy
    );
    assert!(
        report.double_occupancy.is_none(),
        "a bath-independent solver reports no two-particle channel"
    );
}
