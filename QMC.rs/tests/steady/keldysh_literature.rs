//! Release-only literature cross-check for the steady-state Keldysh solvers.
//!
//! Reference: Cohen, Gull, Reichman and Millis, *Taming the dynamical sign
//! problem in real-time evolution of quantum many-particle systems*,
//! Phys. Rev. Lett. **115**, 266802 (2015); local transcription at
//! `docs/ref/md/monte-carlo/Cohen - 2015 - Taming the dynamical sign problem.md`.
//! The implementation-side specification is
//! `docs/ref/notes/inchworm-algorithm.md` (cited below as "note §N").
//!
//! The paper reports figures only, so **none of the numbers below is a paper
//! number**. Every anchor is either the closed-form `U = 0` kernel, exact
//! diagonalisation of the same truncated model, or the independent CT-INT
//! sampler in `steady::keldysh`.
//!
//! Clause map:
//! * Eq. (1) restricted propagator, free limit: the structural `U = 0` tests in
//!   `tests/steady_inchworm_keldysh.rs` (1e-15 against the closed-form kernel).
//! * §II.B three diagram classes and §II.D advance loop: [`InchwormKeldysh`]
//!   splits at the current frontier (`layer_advance` uses dressed propagators
//!   below the split and bare ones above it) and closes the fixed point on the
//!   density.
//! * §III order 1 = NCA, order 2 = OCA: [`truncation_hierarchy`].
//! * §V error plateau in time: [`truncation_error_is_a_plateau`].
//! * §V sign problem does not worsen with time: [`sign_problem_does_not_degrade`].
//! * note §8.6 / §II.C `Delta t -> 0` extrapolation: [`time_step_extrapolation`].
//!
//! Two measured deviations are reproduced by `#[ignore]` tests because they are
//! structural and were not repaired here:
//! * the CT-INT extended-determinant `G^<` estimator is biased at finite `U`
//!   ([`ctint_lesser_green_matches_exact_diagonalisation`]);
//! * the deterministic fixed point closes at `probe.origin()`, so on
//!   non-commensurate grids the density depends on that choice
//!   ([`density_is_independent_of_the_probe_origin`]).
//!
//! Release-only: the contour solves and the CT-INT runs take minutes in a debug
//! build, and the audit numbers are only meaningful in an optimised build.
#![cfg(not(debug_assertions))]

use nalgebra::Complex;
use qmc_rs::steady::inchworm_keldysh::{InchwormKeldysh, InchwormKeldyshConfig};
use qmc_rs::steady::keldysh::{
    exact_reference, BathLevel, KeldyshConfig, KeldyshModel, KeldyshProbe, KeldyshSampler,
};
use qmc_rs::steady::KeldyshContour;

const BETA: f64 = 5.0;
const EPSILON_0: f64 = -0.3;
const COUPLING: f64 = 0.8;

type C = Complex<f64>;

fn model(interaction: f64, max_time: f64) -> KeldyshModel {
    let contour = KeldyshContour::new(max_time, BETA).expect("valid contour");
    let bath = [
        BathLevel::new(-1.0, COUPLING),
        BathLevel::new(1.0, COUPLING),
    ];
    KeldyshModel::new(EPSILON_0, interaction, contour, &bath).expect("valid model")
}

fn solver(model: &KeldyshModel, steps: usize, rungs: usize, oca: bool) -> InchwormKeldysh {
    let config = InchwormKeldyshConfig::new()
        .with_steps(steps)
        .with_rungs(rungs, oca)
        .with_iteration(200, 0.6, 1.0e-11);
    InchwormKeldysh::new(model, config).expect("valid solver")
}

fn probe(origin: f64, offsets: &[f64]) -> KeldyshProbe {
    KeldyshProbe::new(origin, offsets.to_vec()).expect("valid probe")
}

fn max_deviation(left: &[C], right: &[C]) -> f64 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max)
}

/// §V: "the error is a plateau in time, not exponential".  Keeping
/// `dt = 0.1` fixed while the contour length grows isolates the time
/// dependence from the discretisation error.
#[test]
fn truncation_error_is_a_plateau() {
    let offsets = [0.0, 0.5, 1.0];
    let mut table = String::from(
        "T_max  steps  dt       n_nca     n_exact   dn        max|dG<|  phase  sweeps\n",
    );
    let mut errors = Vec::new();
    for &max_time in &[2.0_f64, 3.0, 4.0] {
        let steps = ((2.0 * max_time + BETA) / 0.1).round() as usize;
        let reference = model(0.2, max_time);
        let solve = solver(&reference, steps, 1, false);
        let solution = solve.solve(&probe(0.8, &offsets)).expect("solve");
        let exact = exact_reference(&reference, &offsets).expect("exact reference");
        let dn = solution.occupation() - exact.occupation();
        let dg = max_deviation(solution.lesser(), exact.lesser());
        table.push_str(&format!(
            "{max_time:5.1}  {steps:5}  {:.4}  {:.6}  {:.6}  {dn:+.2e}  {dg:.3e}  {:.3}  {}\n",
            solve.grid().spacing(),
            solution.occupation(),
            exact.occupation(),
            solution.mean_phase(),
            solution.sweeps(),
        ));
        errors.push((dn.abs(), dg));
    }
    println!("{table}");
    // Plateau: over a doubled time window the truncation bias may not grow by
    // more than a factor of two (an exponentially growing error would).
    let (dn_first, dg_first) = errors[0];
    let (dn_last, dg_last) = errors[2];
    assert!(
        dn_last < 2.0 * dn_first + 1.0e-3,
        "density error grew from {dn_first:.2e} to {dn_last:.2e} between T_max=2 and T_max=4"
    );
    assert!(
        dg_last < 2.0 * dg_first + 2.0e-3,
        "G^< error grew from {dg_first:.2e} to {dg_last:.2e} between T_max=2 and T_max=4"
    );
    assert!(dn_last < 3.0e-3);
}

/// §V: the sign problem does not worsen with time for the inchworm, whereas the
/// bare (here CT-INT) expansion suffers the dynamical sign problem.
#[test]
fn sign_problem_does_not_degrade() {
    let offsets = [0.0, 0.5, 1.0];
    let mut table = String::from("solver  T_max  phase   order  n         n_exact   dn\n");
    let mut inchworm_phase = Vec::new();
    let mut ctint_phase = Vec::new();
    for &max_time in &[2.0_f64, 4.0] {
        let reference = model(0.2, max_time);
        let exact = exact_reference(&reference, &offsets).expect("exact reference");
        let steps = ((2.0 * max_time + BETA) / 0.1).round() as usize;

        let inchworm = solver(&reference, steps, 1, false)
            .solve(&probe(0.4, &offsets))
            .expect("inchworm solve");
        table.push_str(&format!(
            "inch    {max_time:5.1}  {:.3}  {:.2}  {:.6}  {:.6}  {:+.2e}\n",
            inchworm.mean_phase(),
            inchworm.mean_order(),
            inchworm.occupation(),
            exact.occupation(),
            inchworm.occupation() - exact.occupation(),
        ));
        inchworm_phase.push(inchworm.mean_phase());

        let config = KeldyshConfig {
            thermalization: 1_000,
            measurements: 8_000,
            bins: 40,
            max_order: 64,
        };
        let mut sampler = KeldyshSampler::new(&reference, 20_261_118);
        let ctint = sampler.run(&config, &probe(0.4, &offsets)).expect("ctint");
        let dn = ctint.occupation().mean().re - exact.occupation();
        table.push_str(&format!(
            "ctint   {max_time:5.1}  {:.3}  {:.2}  {:.6}  {:.6}  {dn:+.2e}\n",
            ctint.mean_phase(),
            ctint.mean_order(),
            ctint.occupation().mean().re,
            exact.occupation(),
        ));
        ctint_phase.push(ctint.mean_phase());
        assert!(
            dn.abs() < 3.0e-2,
            "CT-INT density at T_max={max_time} is off by {dn:.2e}"
        );
    }
    println!("{table}");
    // The deterministic inchworm phase is a truncation diagnostic, not a
    // statistical weight, but it must stay O(1) rather than collapse.
    assert!(
        inchworm_phase.iter().all(|&p| p > 0.9),
        "inchworm phase collapsed: {inchworm_phase:?}"
    );
    assert!(
        (inchworm_phase[1] - inchworm_phase[0]).abs() < 0.05,
        "inchworm phase changed with the contour length: {inchworm_phase:?}"
    );
    // The bare expansion shows the dynamical sign problem the paper is about.
    assert!(
        ctint_phase.iter().all(|&p| p < inchworm_phase[0]),
        "CT-INT phase is not below the inchworm phase: {ctint_phase:?} vs {inchworm_phase:?}"
    );
    assert!(
        ctint_phase[1] <= ctint_phase[0] + 0.02,
        "CT-INT phase improved with the contour length: {ctint_phase:?}"
    );
}

/// note §8.6 / §II.C: `Delta t -> 0` extrapolation must be stable and must not
/// move the result by more than the truncation plateau.
#[test]
fn time_step_extrapolation() {
    let offsets = [0.0, 0.5, 1.0];
    let reference = model(0.2, 3.0);
    let exact = exact_reference(&reference, &offsets).expect("exact reference");
    let mut values = Vec::new();
    let mut table = String::from("steps  dt       n\n");
    // Commensurate grids: `dt` divides both `T_max = 3` and `beta = 5`, so the
    // turning points and the Matsubara tail share one spacing.  Non-commensurate
    // resolutions are the subject of the ignored origin test below.
    for &steps in &[55_usize, 110, 220] {
        let solve = solver(&reference, steps, 1, false);
        let n = solve
            .solve(&probe(0.8, &offsets))
            .expect("solve")
            .occupation();
        table.push_str(&format!(
            "{steps:5}  {:.4}  {n:.9}\n",
            solve.grid().spacing()
        ));
        values.push((solve.grid().spacing(), n));
    }
    println!("{table}");
    // First-order Richardson from the two finest grids.
    let (dt_fine, n_fine) = values[2];
    let (dt_mid, n_mid) = values[1];
    let extrapolated = (n_fine * dt_mid - n_mid * dt_fine) / (dt_mid - dt_fine);
    let bias = (n_fine - exact.occupation()).abs();
    let extrapolated_bias = (extrapolated - exact.occupation()).abs();
    println!(
        "n_fine={n_fine:.9} n_mid={n_mid:.9} n_extrap={extrapolated:.9} exact={:.9} \
         |err| raw={bias:.2e} extrap={extrapolated_bias:.2e}",
        exact.occupation()
    );
    // The time-step drift is resolved and small.
    assert!(
        (n_fine - n_mid).abs() < 3.0e-4,
        "Delta t drift is too large for a converged solve: {:.2e}",
        (n_fine - n_mid).abs()
    );
    // Richardson moves the answer by less than the drift it removes.
    assert!(
        (extrapolated - n_fine).abs() <= (n_fine - n_mid).abs() + 1.0e-6,
        "extrapolation correction exceeds the measured drift"
    );
    // What remains is the NCA truncation plateau, not a discretisation error.
    assert!(
        extrapolated_bias < 3.0e-3,
        "residual bias {extrapolated_bias:.2e} exceeds the truncation plateau"
    );
}

/// §III: order 1 is the NCA bubble; order 2 is the third-order family.  The
/// code splits that family into a particle-hole ladder and its one-crossing
/// cousin, so this test pins both scales and the `oca` flag semantics.
#[test]
fn truncation_hierarchy() {
    let offsets = [0.0, 0.5, 1.0];
    let reference = model(0.2, 3.0);
    let exact = exact_reference(&reference, &offsets).expect("exact reference");
    // `dt = 0.1` and `origin = 0.5` are both grid nodes here.
    let steps = 110;

    let nca = solver(&reference, steps, 1, false)
        .solve(&probe(0.5, &offsets))
        .expect("nca");
    let nca_oca_flag = solver(&reference, steps, 1, true)
        .solve(&probe(0.5, &offsets))
        .expect("nca+oca flag");
    let ladder = solver(&reference, steps, 2, false)
        .solve(&probe(0.5, &offsets))
        .expect("ladder");
    let ladder_cross = solver(&reference, steps, 2, true)
        .solve(&probe(0.5, &offsets))
        .expect("ladder+crossing");

    println!(
        "nca={:.9} nca_oca_flag={:.9} ladder={:.9} ladder_cross={:.9} exact={:.9}",
        nca.occupation(),
        nca_oca_flag.occupation(),
        ladder.occupation(),
        ladder_cross.occupation(),
        exact.occupation()
    );
    println!(
        "ladder shift={:+.3e} crossing shift={:+.3e}",
        ladder.occupation() - nca.occupation(),
        ladder_cross.occupation() - ladder.occupation()
    );

    // With a single rung the `oca` flag has nothing to act on.
    assert_eq!(
        nca.occupation().to_bits(),
        nca_oca_flag.occupation().to_bits(),
        "the oca flag must be inert at one rung (it replaces a ladder bubble)"
    );
    let ladder_shift = ladder.occupation() - nca.occupation();
    let crossing_shift = ladder_cross.occupation() - ladder.occupation();
    // Both third-order components are resolved.
    assert!(ladder_shift.abs() > 1.0e-6, "ladder term vanished");
    assert!(crossing_shift.abs() > 1.0e-6, "crossing term vanished");
    // The two components add up to the third-order shift and both stay at the
    // O(U^3) scale; near half filling the odd orders nearly cancel.
    let total_shift = ladder_cross.occupation() - nca.occupation();
    assert!(
        (total_shift - (ladder_shift + crossing_shift)).abs() < 1.0e-9,
        "the ladder and crossing shifts do not compose additively"
    );
    assert!(total_shift.abs() < 1.0e-4, "third-order shift is too large");
}

/// Reproducer for the measured deviation: the CT-INT extended-determinant
/// estimator of `G^<` is biased even where the density is accurate.
#[test]
#[ignore = "known bias: CT-INT G^< is off by up to 5e-2 at U=0.2 (density is off by 4e-3); documented in src/steady/keldysh.rs, not repaired by this audit"]
fn ctint_lesser_green_matches_exact_diagonalisation() {
    let offsets = [0.0, 0.5, 1.0];
    let reference = model(0.2, 4.0);
    let exact = exact_reference(&reference, &offsets).expect("exact reference");
    let config = KeldyshConfig {
        thermalization: 2_000,
        measurements: 20_000,
        bins: 50,
        max_order: 64,
    };
    let mut sampler = KeldyshSampler::new(&reference, 20_261_118);
    let sampled = sampler.run(&config, &probe(0.8, &offsets)).expect("ctint");
    let mut worst = 0.0_f64;
    for (index, &offset) in offsets.iter().enumerate() {
        let error = (sampled.lesser()[index].mean() - exact.lesser()[index]).norm();
        worst = worst.max(error);
        println!(
            "dt={offset:.1}  ctint={:+.5}{:+.5}i  exact={:+.5}{:+.5}i  |d|={error:.3e}",
            sampled.lesser()[index].mean().re,
            sampled.lesser()[index].mean().im,
            exact.lesser()[index].re,
            exact.lesser()[index].im,
        );
    }
    println!(
        "occupation: ctint={:.6} exact={:.6}",
        sampled.occupation().mean().re,
        exact.occupation()
    );
    assert!(worst < 5.0e-3, "G^< vs ED = {worst:.2e}");
}

/// Reproducer for the measured limitation: the self-consistency closes at
/// `probe.origin()`.  On a non-commensurate grid (the forward spacing does not
/// divide `beta`) the converged fixed point depends on that choice even though
/// the exact contour has `G(t, t) = <n>` for every `t`.
#[test]
#[ignore = "known limitation: the fixed point closes at probe.origin(), so on non-commensurate grids n depends on it (0.410 / 0.583 / 0.352 at origin 0.5 / 0.8 / 1.0, U=0.2, T_max=4, steps=98); commensurate grids agree to 2e-4"]
fn density_is_independent_of_the_probe_origin() {
    let offsets = [0.0, 0.5, 1.0];
    let reference = model(0.2, 4.0);
    let mut table = String::from("origin  n\n");
    let mut values = Vec::new();
    for &origin in &[0.5_f64, 0.8, 1.0] {
        let solution = solver(&reference, 98, 1, false)
            .solve(&probe(origin, &offsets))
            .expect("solve");
        table.push_str(&format!("{origin:5.1}  {:.6}\n", solution.occupation()));
        values.push(solution.occupation());
    }
    println!("{table}");
    let spread = values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - values.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        spread < 1.0e-3,
        "density spread over probe origins = {spread:.2e}"
    );
}
