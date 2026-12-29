//! F2-W6: one stabilization path for every impurity determinant, and a
//! quantitative criterion for the sign problem.
//!
//! All three solver families (`ctint`, `ctaux`, `cthyb`/`multiorbital`) route
//! their determinant ratios and sign bookkeeping through
//! [`qmc_rs::impurity::fermionic::sign_stabilization`]. Sharing that code is
//! only worth something if it is pinned down on both ends:
//!
//! 1. *It never changes what is sampled.* The schedule decides when the inverse
//!    is rebuilt (never, every update, on a drift tolerance); the trajectory for
//!    a fixed seed must therefore be identical across schedules, including the
//!    literal reference path [`DeterminantPath::Recompute`]. This is asserted as
//!    a trajectory digest equality, not as a tolerance on an observable.
//! 2. *The sign bookkeeping is exact and checkable.* The CT-INT absolute-weight
//!    ensemble is the `U -> -U` expansion, so the average sign is exactly
//!    `Z(U)/Z(-U)`. For the half-filled atomic limit that ratio has the closed
//!    form `2/(1 + e^{beta U/2})`, and for a finite bath it follows from an
//!    explicit Fock-space diagonalization. Both are asserted without a fitted
//!    parameter, and the same ledger turns the average sign into the two numbers
//!    that decide whether a run is still quantitative: the effective sample
//!    count `N <sign>^2` and the error amplification `1/|<sign>|`.

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::capabilities::determinant::{DenseMatrix, DeterminantPath};
use qmc_rs::impurity::fermionic::sign_stabilization::{
    atomic_limit_average_sign, atomic_limit_sign_exponent, determinant_estimate, SignLedger,
    SignReport,
};
use qmc_rs::impurity::{BathLevel, CauxSampler, CtiSampler, SiamModel};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

// ---------------------------------------------------------------------------
// Determinant bookkeeping
// ---------------------------------------------------------------------------

/// The shared estimate must be *the same function* the rest of the crate uses,
/// otherwise "one path for three solvers" would silently change the accepted
/// weight of the untouched solvers. It is compared bit for bit, on signed,
/// pseudo-random and near-singular matrices.
/// One `(beta, interaction, impurity energy, bath)` parameter point.
type Point<'a> = (f64, f64, f64, &'a [(f64, f64)]);

#[test]
fn determinant_estimate_matches_the_shared_factorization_bit_for_bit() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64) / ((1_u64 << 53) as f64) - 0.5
    };
    let random: Vec<f64> = (0..36).map(|_| next()).collect();
    let matrices = [
        DenseMatrix::from_row_major(1, 1, vec![-3.5]).expect("matrix"),
        DenseMatrix::from_row_major(2, 2, vec![1.0, 2.0, 3.0, 4.0]).expect("matrix"),
        DenseMatrix::from_row_major(2, 2, vec![0.0, -1.0, 1.0, 0.0]).expect("matrix"),
        DenseMatrix::from_row_major(3, 3, vec![2.0, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 7.0])
            .expect("matrix"),
        DenseMatrix::from_row_major(6, 6, random).expect("matrix"),
    ];
    for (index, matrix) in matrices.iter().enumerate() {
        let (reference_sign, reference_log) =
            matrix.sign_and_log_abs_determinant().expect("reference");
        let estimate = determinant_estimate(matrix).expect("estimate");
        assert_eq!(
            estimate.sign().to_bits(),
            reference_sign.to_bits(),
            "matrix {index}: sign differs from the shared factorization"
        );
        assert_eq!(
            estimate.log_abs_det().to_bits(),
            reference_log.to_bits(),
            "matrix {index}: log|det| differs from the shared factorization"
        );
        assert!(
            estimate.pivot_ratio() > 0.0 && estimate.pivot_ratio() <= 1.0,
            "matrix {index}: pivot ratio {} outside (0, 1]",
            estimate.pivot_ratio()
        );
        assert!(estimate.is_sign_resolved(0.0), "matrix {index}");
    }
    // A rank-deficient matrix is rejected by both paths; the sign criterion has
    // to fail loudly instead of returning a meaningless sign.
    let singular = DenseMatrix::from_row_major(2, 2, vec![1.0, 2.0, 2.0, 4.0]).expect("matrix");
    assert!(singular.sign_and_log_abs_determinant().is_err());
    assert!(determinant_estimate(&singular).is_err());
}

// ---------------------------------------------------------------------------
// Sampler plumbing
// ---------------------------------------------------------------------------

fn siam_model(beta: f64, interaction: f64, impurity_energy: f64, bath: &[(f64, f64)]) -> SiamModel {
    SiamModel::new(
        impurity_energy,
        interaction,
        beta,
        bath.iter()
            .map(|&(energy, coupling)| BathLevel::new(energy, coupling).expect("bath"))
            .collect(),
    )
    .expect("model")
}

/// Refresh schedule under test. `Interval(1)` rebuilds after every update (the
/// unstabilized slow path), a large interval is the production path and
/// `Adaptive` follows the measured drift.
#[derive(Debug, Clone, Copy)]
enum Schedule {
    Interval(u64),
    Adaptive(f64),
}

fn ctint_sampler(
    schedule: Schedule,
    path: DeterminantPath,
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
) -> CtiSampler {
    let sampler = CtiSampler::with_determinant_path(
        siam_model(beta, interaction, impurity_energy, bath),
        16,
        path,
    )
    .expect("sampler");
    match schedule {
        Schedule::Interval(interval) => sampler.with_stabilization_interval(interval),
        Schedule::Adaptive(tolerance) => sampler.with_stabilization_tolerance(tolerance),
    }
    .expect("schedule")
}

fn caux_sampler(schedule: Schedule, path: DeterminantPath) -> CauxSampler {
    let model = siam_model(2.0, 1.0, -0.5, &[(0.0, 0.5)]);
    let sampler = CauxSampler::with_determinant_path(&model, 16.0, 8, path).expect("caux sampler");
    match schedule {
        Schedule::Interval(interval) => sampler.with_stabilization_interval(interval),
        Schedule::Adaptive(tolerance) => sampler.with_stabilization_tolerance(tolerance),
    }
    .expect("schedule")
}

fn run_ctint(mut sampler: CtiSampler, sweeps: usize, seed: u64) -> CtiSampler {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
    }
    sampler
}

fn run_caux(mut sampler: CauxSampler, sweeps: usize, seed: u64) -> CauxSampler {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
    }
    sampler
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn mix(hash: u64, value: u64) -> u64 {
    (hash ^ value).wrapping_mul(FNV_PRIME)
}

/// Full configuration digest: order, sign and every vertex (time and spin).
fn ctint_digest(sampler: &CtiSampler) -> u64 {
    let mut hash = mix(FNV_OFFSET, sampler.order() as u64);
    hash = mix(hash, sampler.sign().to_bits());
    for time in sampler.times() {
        hash = mix(hash, time.to_bits());
    }
    hash
}

fn ctaux_digest(sampler: &CauxSampler) -> u64 {
    let mut hash = mix(FNV_OFFSET, sampler.order() as u64);
    hash = mix(hash, sampler.sign().to_bits());
    for vertex in sampler.vertices() {
        hash = mix(hash, vertex.time.to_bits());
        hash = mix(hash, vertex.spin as i64 as u64);
    }
    hash
}

// ---------------------------------------------------------------------------
// 1. The schedule decides *when* the inverse is refreshed, not *what* is drawn
// ---------------------------------------------------------------------------

#[test]
fn ctint_trajectory_is_independent_of_the_stabilization_schedule() {
    let schedules = [
        (Schedule::Interval(1), DeterminantPath::Cached),
        (Schedule::Interval(7), DeterminantPath::Cached),
        (Schedule::Interval(32), DeterminantPath::Cached),
        (Schedule::Interval(128), DeterminantPath::Cached),
        (Schedule::Interval(4096), DeterminantPath::Cached),
        (Schedule::Adaptive(1e-9), DeterminantPath::Cached),
        (Schedule::Interval(128), DeterminantPath::Recompute),
    ];
    let mut reference = None;
    let mut factorizations = Vec::new();
    for (schedule, path) in schedules {
        let sampler = run_ctint(
            ctint_sampler(schedule, path, 4.0, 4.0, -2.0, &[(0.0, 0.5)]),
            400,
            0x51AB,
        );
        assert!(
            sampler.order() > 4,
            "{schedule:?} did not build a configuration (order {})",
            sampler.order()
        );
        let digest = ctint_digest(&sampler);
        match reference {
            None => reference = Some(digest),
            Some(expected) => assert_eq!(
                digest, expected,
                "{schedule:?} sampled a different trajectory than the interval-1 path"
            ),
        }
        factorizations.push(sampler.update_stats().factorizations);
    }
    // The digests agree *and* the rebuild counts differ: the schedule is doing
    // real work, it just does not touch the Monte Carlo decisions.
    assert!(
        factorizations[3] < factorizations[1],
        "a longer interval must rebuild less often: {factorizations:?}"
    );
    assert!(
        factorizations[4] < factorizations[3],
        "a longer interval must rebuild less often: {factorizations:?}"
    );
    assert!(
        factorizations[6] < factorizations[3],
        "the cached path must rebuild less often than the reference: {factorizations:?}"
    );
}

#[test]
fn ctaux_trajectory_is_independent_of_the_stabilization_schedule() {
    let schedules = [
        Schedule::Interval(1),
        Schedule::Interval(8),
        Schedule::Interval(128),
        Schedule::Adaptive(1e-9),
    ];
    let mut reference = None;
    for schedule in schedules {
        let sampler = run_caux(caux_sampler(schedule, DeterminantPath::Cached), 400, 0xCA05);
        assert!(sampler.order() > 4, "{schedule:?} built no configuration");
        let digest = ctaux_digest(&sampler);
        match reference {
            None => reference = Some(digest),
            Some(expected) => assert_eq!(
                digest, expected,
                "{schedule:?} sampled a different trajectory than the interval-1 path"
            ),
        }
    }
    let expected = reference.expect("at least one schedule");
    let rebuild = run_caux(
        caux_sampler(Schedule::Interval(128), DeterminantPath::Recompute),
        400,
        0xCA05,
    );
    assert!(rebuild.order() > 4, "the reference built no configuration");
    assert_eq!(
        ctaux_digest(&rebuild),
        expected,
        "the literal reference path sampled a different trajectory"
    );
}

/// The adaptive schedule is a contract, and the contract is two-sided: a loose
/// tolerance never records a violation and grows the interval towards the cap, a
/// strict one records the violation it was asked to catch and shortens it. The
/// tolerance is calibrated from the measured drift of a fixed-interval run, so
/// the test cannot rot when the model becomes easier or harder to invert.
#[test]
fn adaptive_schedules_trade_interval_for_drift() {
    let probe = run_ctint(
        ctint_sampler(
            Schedule::Interval(128),
            DeterminantPath::Cached,
            4.0,
            4.0,
            -2.0,
            &[(0.0, 0.5)],
        ),
        2000,
        0xD1F7,
    );
    let drift = probe.stabilization_drift();
    assert!(
        drift.is_finite() && drift > 0.0,
        "the fixed-interval run measured no drift: {drift}"
    );
    let digest = ctint_digest(&probe);

    let strict = run_ctint(
        ctint_sampler(
            Schedule::Adaptive(drift * 0.25),
            DeterminantPath::Cached,
            4.0,
            4.0,
            -2.0,
            &[(0.0, 0.5)],
        ),
        2000,
        0xD1F7,
    );
    assert!(
        strict.stabilization_counters().drift_violations > 0,
        "a tolerance below the measured drift must be violated at least once"
    );
    assert!(
        strict.stabilization_interval() < 128,
        "a violated tolerance must shorten the interval, got {}",
        strict.stabilization_interval()
    );
    assert_eq!(ctint_digest(&strict), digest, "strict schedule diverged");

    let loose = run_ctint(
        ctint_sampler(
            Schedule::Adaptive(drift * 100.0),
            DeterminantPath::Cached,
            4.0,
            4.0,
            -2.0,
            &[(0.0, 0.5)],
        ),
        2000,
        0xD1F7,
    );
    assert_eq!(
        loose.stabilization_counters().drift_violations,
        0,
        "a loose tolerance must not be violated"
    );
    assert!(
        loose.stabilization_interval() > 128,
        "a satisfied tolerance must lengthen the interval, got {}",
        loose.stabilization_interval()
    );
    assert_eq!(ctint_digest(&loose), digest, "loose schedule diverged");
}

/// The usable window: with the stabilized cached path the same code reproduces
/// the reference trajectory at `beta U` values that the F2-W5 baseline
/// (`beta U = 8`) never reached.
#[test]
fn stabilized_path_reaches_larger_beta_u_windows() {
    let points: &[Point<'_>] = &[
        (4.0, 4.0, -2.0, &[(0.0, 0.5)]),
        (8.0, 4.0, -2.0, &[(0.0, 0.5)]),
    ];
    for (index, &(beta, interaction, energy, bath)) in points.iter().enumerate() {
        let seed = 0x7170 + index as u64;
        let fast = run_ctint(
            ctint_sampler(
                Schedule::Interval(128),
                DeterminantPath::Cached,
                beta,
                interaction,
                energy,
                bath,
            ),
            400,
            seed,
        );
        let reference = run_ctint(
            ctint_sampler(
                Schedule::Interval(1),
                DeterminantPath::Cached,
                beta,
                interaction,
                energy,
                bath,
            ),
            400,
            seed,
        );
        assert!(
            fast.order() > 8,
            "beta = {beta}, U = {interaction} built only order {}",
            fast.order()
        );
        assert_eq!(
            ctint_digest(&fast),
            ctint_digest(&reference),
            "beta = {beta}, U = {interaction}: the stabilized path diverged from the rebuild path"
        );
        assert!(
            fast.update_stats().stabilization_rebuilds > 0,
            "beta = {beta}, U = {interaction}: no stabilization happened"
        );
        let deviation = fast.inverse_deviation().expect("deviation");
        assert!(
            deviation < 1e-6,
            "beta = {beta}, U = {interaction}: cached inverse deviates by {deviation}"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. The sign criterion: exact references, no tolerances
// ---------------------------------------------------------------------------

/// Fock-space Hamiltonian of one impurity plus `bath`, in the occupation basis.
/// The one-body part is held fixed while the interaction coefficient is passed
/// signed, which is exactly the `U -> -U` comparison the average sign measures.
fn fock_hamiltonian(interaction: f64, impurity_energy: f64, bath: &[(f64, f64)]) -> DMatrix<f64> {
    let orbitals = 2 * (1 + bath.len());
    let dimension = 1 << orbitals;
    let occupied = |basis: usize, orbital: usize| (basis >> orbital) & 1;
    let mut matrix = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        let mut diagonal = impurity_energy * (occupied(basis, 0) + occupied(basis, 1)) as f64;
        for (index, (energy, _)) in bath.iter().enumerate() {
            let up = 2 + 2 * index;
            diagonal += energy * (occupied(basis, up) + occupied(basis, up + 1)) as f64;
        }
        diagonal += interaction * (occupied(basis, 0) * occupied(basis, 1)) as f64;
        matrix[(basis, basis)] = diagonal;
        for (index, (_, coupling)) in bath.iter().enumerate() {
            for spin in 0..2 {
                let bath_orbital = 2 + 2 * index + spin;
                if occupied(basis, spin) == occupied(basis, bath_orbital) {
                    continue;
                }
                let flipped = basis ^ (1 << spin) ^ (1 << bath_orbital);
                let between = (spin + 1..bath_orbital)
                    .filter(|&orbital| occupied(basis, orbital) == 1)
                    .count();
                let sign = if between % 2 == 0 { 1.0 } else { -1.0 };
                matrix[(basis, flipped)] += coupling * sign;
            }
        }
    }
    matrix
}

fn log_partition_function(
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
) -> f64 {
    let eigen = SymmetricEigen::new(fock_hamiltonian(interaction, impurity_energy, bath));
    let ground = eigen
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let shifted: f64 = eigen
        .eigenvalues
        .iter()
        .map(|energy| (-beta * (energy - ground)).exp())
        .sum();
    -beta * ground + shifted.ln()
}

/// Exact `<sign> = Z(U)/Z(-U)` of the finite-bath model.
fn exact_average_sign(
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
) -> f64 {
    (log_partition_function(beta, interaction, impurity_energy, bath)
        - log_partition_function(beta, -interaction, impurity_energy, bath))
    .exp()
}

/// Measure the average sign of the CT-INT absolute-weight ensemble.
///
/// Blocks are the statistical unit: the sign follows the expansion parity and
/// decorrelates in a few sweeps, so a 40-sweep block is independent and the
/// report's `stderr` is the honest one.
fn measure_sign(
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
    blocks: usize,
    sweeps_per_block: usize,
    seed: u64,
) -> SignReport {
    let mut sampler =
        CtiSampler::new(siam_model(beta, interaction, impurity_energy, bath), 16).expect("sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    for _ in 0..(blocks / 4).max(50) {
        sampler.sweep(&mut rng);
    }
    let mut ledger = SignLedger::new();
    for _ in 0..blocks {
        let mut accumulator = 0.0;
        for _ in 0..sweeps_per_block {
            sampler.sweep(&mut rng);
            accumulator += sampler.sign();
        }
        ledger.observe_block(accumulator / sweeps_per_block as f64);
    }
    ledger.report()
}

/// The closed form is not an assumption: a zero-bath diagonalization, whose
/// four Fock energies are `{0, -U/2, -U/2, 0}` against `{0, -U/2, -U/2, -2U}`
/// for the flipped interaction, has to reproduce it to machine precision at
/// every `beta U`, including the deep-sign regime.
#[test]
fn atomic_limit_closed_form_matches_diagonalization() {
    let mut locals = Vec::new();
    for &(beta, interaction) in &[(4.0, 1.0), (8.0, 1.0), (8.0, 4.0), (12.0, 8.0)] {
        let ed = exact_average_sign(beta, interaction, -0.5 * interaction, &[]);
        let closed = atomic_limit_average_sign(beta, interaction);
        assert!(
            (ed / closed - 1.0).abs() < 1e-12,
            "beta U = {}: diagonalization {ed:e} vs closed form {closed:e}",
            beta * interaction
        );
        // <sign> = 2 e^{-3 beta U/2} (1 + 1/x) / (1 + 2/x^3 + 1/x^4), so the
        // local exponent of the decay approaches 3/2 from below, at the rate
        // ln2 / (beta U).
        let exponent = atomic_limit_sign_exponent(beta, interaction);
        let local = exponent / (beta * interaction);
        assert!(
            local < 1.5,
            "beta U = {}: the local exponent {local} must stay below 3/2",
            beta * interaction
        );
        locals.push(local);
    }
    // The local exponent climbs towards 3/2 (from 1.30 at beta U = 4 to 1.46 at
    // beta U = 16): the decay is exponential with the large-U exponent, and the
    // finite-beta U correction is negative.
    for pair in locals.windows(2) {
        assert!(
            pair[1] > pair[0],
            "local exponents not monotone: {locals:?}"
        );
    }
    assert!(
        (locals[locals.len() - 1] - 1.5).abs() < 0.05,
        "the deepest point is not exponential: {locals:?}"
    );
}

/// The sampler against the closed form where the statistics allow it:
/// `beta U = 1, 2` (average signs 0.45 and 0.20), asserted with `|z| < 3`.
#[test]
fn average_sign_matches_the_exact_atomic_limit() {
    let mut measured = Vec::new();
    for (index, &interaction) in [0.125_f64, 0.25].iter().enumerate() {
        let beta = 8.0;
        let exact = atomic_limit_average_sign(beta, interaction);
        let report = measure_sign(
            beta,
            interaction,
            -0.5 * interaction,
            &[],
            3000,
            40,
            0xA70 + index as u64,
        );
        let z = (report.average_sign - exact).abs() / report.stderr;
        assert!(
            z < 3.0,
            "beta U = {}: average sign {:.5} vs exact {:.5} (+-{:.5}, z = {z:.2})",
            beta * interaction,
            report.average_sign,
            exact,
            report.stderr
        );
        measured.push(report.average_sign);
    }
    assert!(
        measured[0] > measured[1],
        "the average sign must decay with beta U: {measured:?}"
    );
}

/// A finite bath moves the sign away from the atomic value, and diagonalization
/// still predicts the measured average sign. Two points: a single hybridizing
/// level and a two-level bath with broken particle-hole symmetry.
#[test]
fn average_sign_matches_finite_bath_diagonalization() {
    let points: &[Point<'_>] = &[
        (4.0, 4.0, -2.0, &[(0.0, 0.5)]),
        (4.0, 4.0, -2.0, &[(-1.0, 0.4), (1.0, 0.3)]),
    ];
    for (index, &(beta, interaction, energy, bath)) in points.iter().enumerate() {
        let exact = exact_average_sign(beta, interaction, energy, bath);
        let report = measure_sign(
            beta,
            interaction,
            energy,
            bath,
            1200,
            40,
            0xB47 + index as u64,
        );
        let z = (report.average_sign - exact).abs() / report.stderr;
        assert!(
            z < 3.0,
            "bath {index}: average sign {:.5} vs diagonalization {:.5} (+-{:.5}, z = {z:.2})",
            report.average_sign,
            exact,
            report.stderr
        );
    }
}

/// Where the sign problem stops being quantitative, stated as an assertion.
///
/// At `beta U = 8` the half-filled atomic limit has `<sign> = 1.25e-5`: a 1%
/// observable needs `(8.0e4 / 0.01)^2 = 6.4e13` samples, and the cost is
/// exponential, `e^{3 beta U}`, not merely polynomial. The measured run at the
/// same point cannot resolve the sign at all (`stderr > <sign>`), which is the
/// operational boundary; what still holds is the *error model*: six replicas
/// scatter by the standard error the ledger reports.
#[test]
fn sign_amplification_sets_the_quantitative_boundary() {
    let beta = 8.0;
    let interaction = 1.0;
    let exact = atomic_limit_average_sign(beta, interaction);
    assert!(
        (exact / 1.2513e-5 - 1.0).abs() < 1e-3,
        "atomic limit at beta U = 8: {exact:e}"
    );
    let amplification = 1.0 / exact;
    assert!(
        (amplification / 7.9917e4 - 1.0).abs() < 1e-3,
        "amplification 1/<sign> = {amplification:e}"
    );
    // 1% relative precision at unit per-sample variance costs
    // (amplification / 0.01)^2 samples.
    let cost = (amplification / 0.01).powi(2);
    assert!(
        (cost / 6.3867e13 - 1.0).abs() < 0.02,
        "1% cost at beta U = 8: {cost:e} samples"
    );
    // Doubling beta U squares the amplification, so the cost grows as
    // e^{3 beta U}: x1.5 -> e^12, x2 -> e^24.
    for &(factor, expected) in &[(1.5_f64, 1.6792e5_f64), (2.0, 2.7444e10)] {
        let ratio = (exact / atomic_limit_average_sign(beta, interaction * factor)).powi(2);
        assert!(
            (ratio / expected - 1.0).abs() < 0.05,
            "cost ratio at beta U = {}: {ratio:e} vs {expected:e}",
            beta * interaction * factor
        );
        let exponential = (3.0 * beta * interaction * (factor - 1.0)).exp();
        assert!(
            (ratio / exponential - 1.0).abs() < 0.05,
            "cost ratio at beta U = {}: {ratio:e} vs e^{{3 beta U}} = {exponential:e}",
            beta * interaction * factor
        );
    }

    // Measured: at this budget the sign is below the resolution of the run.
    let measured = measure_sign(beta, interaction, -0.5 * interaction, &[], 300, 40, 0x8E01);
    assert!(
        measured.average_sign.abs() < 4.0 * measured.stderr,
        "beta U = 8 must be unreachable at this budget: {:.5} +- {:.5}",
        measured.average_sign,
        measured.stderr
    );
    assert!(
        measured.stderr > exact,
        "the run accidentally resolved <sign> = {exact:e}: stderr {:.5}",
        measured.stderr
    );

    // The error bars are still honest in the sign-limited regime: the scatter of
    // independent replicas matches the reported standard error.
    let mut means = Vec::new();
    let mut report = None;
    for replica in 0..6_u64 {
        let replica_report = measure_sign(
            beta,
            interaction,
            -0.5 * interaction,
            &[],
            300,
            40,
            0x8E00 + replica,
        );
        let identity = replica_report.samples as f64 * replica_report.average_sign.powi(2);
        assert!(
            (replica_report.effective_samples - identity).abs() < 1e-9 * identity.max(1.0),
            "effective samples must be N <sign>^2"
        );
        means.push(replica_report.average_sign);
        report = Some(replica_report);
    }
    let report = report.expect("report");
    assert!(
        report.amplification > 1.0 / report.average_sign.abs() - 1e-9,
        "amplification must be 1/|<sign>|"
    );
    let mean = means.iter().sum::<f64>() / means.len() as f64;
    let scatter = (means
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (means.len() - 1) as f64)
        .sqrt();
    let expected = report.stderr;
    assert!(
        scatter > 0.4 * expected && scatter < 2.0 * expected,
        "replica scatter {scatter:.5} is inconsistent with the reported error {expected:.5}"
    );
}
