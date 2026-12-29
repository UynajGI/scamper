#![cfg(not(debug_assertions))]
//! Production-scale evidence for the steady-state family: Keldysh real-time
//! CT-QMC (`F6-W1`) and quantum-trajectory unravelling with entanglement
//! entropy (`F6-W6`).
//!
//! This target is an *empty* test target in debug builds
//! (`#![cfg(not(debug_assertions))]`), so the workspace test and ignored-test
//! counts do not move; run it with
//! `cargo test --release -p qmc-rs --test scale_steady_prod -- --nocapture`.
//!
//! # What is asserted, and what is only printed
//!
//! The physical anchors are the ones already established by
//! `tests/steady/keldysh.rs` and `tests/steady/trajectory.rs`; this file puts
//! them at production size and records what they cost.
//!
//! * `F6-W1` — the `U = 0` sampler is structurally exact (no vertex can be
//!   generated), so the production-size statement is about *cost* and about
//!   reaching the published exact value `n = 0.631519555` for the two-level
//!   bath at `beta = 5`. At `U = 0.2` there is no exact anchor that the
//!   sampler can be held to (that is the documented limitation of the CT-INT
//!   window), so the assertions are an amplitude window, a two-seed
//!   convergence check, and contour-length insensitivity.
//! * `F6-W6` — a pair of independent spontaneous-emission atoms is solved
//!   exactly by a dense `16 x 16` Liouvillian. On a product state that
//!   propagator must factorise into the two single-atom solutions (machine
//!   precision, validated against the closed form `p_e = exp(-gamma t)`), and
//!   from the entangled Bell start the trajectory ensemble is compared against
//!   the exact master equation: populations within statistics, unit norm, unit
//!   purity, entropy inside `[0, ln 2]` and bounded by concavity. The driven
//!   two-level unravelling must keep the exact unit trace, and the four-site
//!   two-particle chain must keep a non-negative finite entropy.
//!
//! Timing assertions are loose order-of-magnitude ceilings only (the CI
//! machines differ far too much for anything tighter); the measured values
//! printed next to them are the actual evidence.

use std::f64::consts::{FRAC_1_SQRT_2, LN_2};
use std::time::{Duration, Instant};

use nalgebra::{Complex, DMatrix, DVector};
use qmc_rs::steady::keldysh::{
    exact_reference, BathLevel, KeldyshConfig, KeldyshContour, KeldyshModel, KeldyshProbe,
    KeldyshSampler,
};
use qmc_rs::steady::trajectory::{
    von_neumann_entropy, JumpScheme, LindbladModel, TrajectorySampler,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

type C = Complex<f64>;

/// Inverse temperature shared by every Keldysh run (the value the published
/// exact density belongs to).
const BETA: f64 = 5.0;

// ── Small complex helpers ────────────────────────────────────────────────

fn real(value: f64) -> C {
    C::new(value, 0.0)
}

fn scale(matrix: &DMatrix<C>, factor: f64) -> DMatrix<C> {
    matrix * real(factor)
}

fn kron(left: &DMatrix<C>, right: &DMatrix<C>) -> DMatrix<C> {
    left.kronecker(right)
}

/// `purity` under a name that no local `Accumulator` can shadow.
fn steady_purity(rho: &DMatrix<C>) -> f64 {
    qmc_rs::steady::trajectory::purity(rho)
}

fn modulus(value: C) -> f64 {
    (value.re * value.re + value.im * value.im).sqrt()
}

fn format_complex(value: C, error: C) -> String {
    format!("{:+.4}{:+.4}i +- {:.4}", value.re, value.im, modulus(error))
}

/// Wall clock per unit of work, in milliseconds.
fn milliseconds(duration: Duration, units: usize) -> f64 {
    duration.as_secs_f64() * 1e3 / units as f64
}

// ── Keldysh model: the anchor of `tests/steady/keldysh.rs` ───────────────

fn bath() -> Vec<BathLevel> {
    vec![BathLevel::new(-1.0, 0.8), BathLevel::new(1.0, 0.8)]
}

fn keldysh_model(interaction: f64, max_time: f64) -> KeldyshModel {
    let contour = KeldyshContour::new(max_time, BETA).expect("contour");
    KeldyshModel::new(-0.3, interaction, contour, &bath()).expect("model")
}

fn keldysh_config(thermalization: usize, measurements: usize) -> KeldyshConfig {
    KeldyshConfig {
        thermalization,
        measurements,
        bins: 50,
        max_order: 64,
    }
}

// ── Trajectory operators and exact references ────────────────────────────

fn pauli_x() -> DMatrix<C> {
    DMatrix::from_row_slice(2, 2, &[real(0.0), real(1.0), real(1.0), real(0.0)])
}

fn pauli_z() -> DMatrix<C> {
    DMatrix::from_row_slice(2, 2, &[real(1.0), real(0.0), real(0.0), real(-1.0)])
}

fn identity() -> DMatrix<C> {
    DMatrix::from_row_slice(2, 2, &[real(1.0), real(0.0), real(0.0), real(1.0)])
}

/// `sigma_- = |g><e|` with `|g> = (1, 0)`, `|e> = (0, 1)`.
fn lowering() -> DMatrix<C> {
    DMatrix::from_row_slice(2, 2, &[real(0.0), real(1.0), real(0.0), real(0.0)])
}

fn plus_x() -> DVector<C> {
    DVector::from_column_slice(&[real(FRAC_1_SQRT_2), real(FRAC_1_SQRT_2)])
}

/// `(|eg> + |ge>) / sqrt(2)`, with `index = 2 * atom0 + atom1`,
/// `0 = g`, `1 = e`.
fn bell_state() -> DVector<C> {
    DVector::from_column_slice(&[
        real(0.0),
        real(FRAC_1_SQRT_2),
        real(FRAC_1_SQRT_2),
        real(0.0),
    ])
}

/// Two independent two-level atoms, each with `H_i = (1/2) sigma_z` and
/// spontaneous emission `sqrt(gamma) sigma_-`. The Hilbert space is
/// 4-dimensional, so the Liouvillian below is `16 x 16`.
fn two_atom_emission_model(decay: f64) -> (DMatrix<C>, Vec<DMatrix<C>>) {
    let half_z = scale(&pauli_z(), 0.5);
    let hamiltonian = kron(&half_z, &identity()) + kron(&identity(), &half_z);
    let jump = decay.sqrt();
    let jumps = vec![
        scale(&kron(&lowering(), &identity()), jump),
        scale(&kron(&identity(), &lowering()), jump),
    ];
    (hamiltonian, jumps)
}

/// Driven, damped two-level system: `H = (Omega/2) sigma_x + (Delta/2) sigma_z`,
/// spontaneous emission `L = sqrt(gamma) sigma_-` and pure dephasing
/// `L_phi = sqrt(gamma_phi) sigma_z`.
fn driven_two_level(
    drive: f64,
    detuning: f64,
    decay: f64,
    dephasing: f64,
    time_step: f64,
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
    LindbladModel::new(hamiltonian, jumps, time_step).expect("driven two-level model")
}

/// Spinless-fermion annihilation operator of `site` (site 0 is the most
/// significant bit) with the Jordan-Wigner sign of the sites before it.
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

/// `H = -J sum_i (c_i^dag c_{i+1} + h.c.)` with loss `sqrt(gamma) c_i` on
/// every site.
fn fermion_chain(sites: usize, hopping: f64, loss: f64, time_step: f64) -> LindbladModel {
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
    LindbladModel::new(hamiltonian, jumps, time_step).expect("fermion chain model")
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

// ── Exact Lindblad reference: dense Liouvillian exponential ──────────────

fn lindblad_rhs(hamiltonian: &DMatrix<C>, jumps: &[DMatrix<C>], rho: &DMatrix<C>) -> DMatrix<C> {
    let mut out = hamiltonian * rho - rho * hamiltonian;
    out *= C::new(0.0, -1.0);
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

/// Dense Liouvillian in the column-major basis `E_ij`.
fn liouvillian(hamiltonian: &DMatrix<C>, jumps: &[DMatrix<C>]) -> DMatrix<C> {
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

/// Exact `rho(t) = exp(L t) rho(0)`.
fn evolved_density_matrix(generator: &DMatrix<C>, initial: &DMatrix<C>, time: f64) -> DMatrix<C> {
    let dimension = initial.nrows();
    let mut scaled = generator.clone();
    scaled *= real(time);
    let flat = DVector::from_column_slice(initial.as_slice());
    let propagated = scaled.exp() * flat;
    DMatrix::from_column_slice(dimension, dimension, propagated.as_slice())
}

fn frobenius_norm(matrix: &DMatrix<C>) -> f64 {
    matrix
        .iter()
        .map(|value| value.norm_sqr())
        .sum::<f64>()
        .sqrt()
}

/// Running mean and standard error of the mean for one scalar observable.
#[derive(Clone, Copy, Default)]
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

    fn mean(self) -> f64 {
        self.sum / self.count as f64
    }

    fn stderr(self) -> f64 {
        let count = self.count as f64;
        let mean = self.sum / count;
        let variance = (self.sum_squares / count - mean * mean).max(0.0);
        (variance / count).sqrt()
    }
}

// ══════════════════════════════════════════════════════════════════════════
// F6-W1 — Keldysh real-time CT-QMC at production size
// ══════════════════════════════════════════════════════════════════════════

/// `U = 0`, `beta = 5`, `T_max = 4`: the sampler is structurally exact (every
/// vertex carries a factor `U`, so only `k = 0` survives) and must therefore
/// reproduce the published exact density `n = 0.631519555` with *statistical*
/// precision — no systematic error is admissible. The independent anchor is
/// the 256-dimensional full diagonalisation in [`exact_reference`].
#[test]
fn keldysh_u0_production_density_is_exact() {
    const EXACT_DENSITY: f64 = 0.631_519_555;
    const THERMALIZATION: usize = 10_000;
    const MEASUREMENTS: usize = 500_000;

    let model = keldysh_model(0.0, 4.0);
    let probe = KeldyshProbe::new(0.4, vec![0.0, 0.3, 0.6]).expect("probe");
    let reference = exact_reference(&model, probe.offsets()).expect("reference");
    let config = keldysh_config(THERMALIZATION, MEASUREMENTS);

    let mut sampler = KeldyshSampler::new(&model, 0x5EED_1001);
    let start = Instant::now();
    let result = sampler.run(&config, &probe).expect("run");
    let elapsed = start.elapsed();
    let sweeps = THERMALIZATION + MEASUREMENTS;
    let per_sweep = milliseconds(elapsed, sweeps);

    let occupation = result.occupation().mean();
    println!(
        "keldysh U=0 beta=5 T_max=4: {sweeps} sweeps in {elapsed:?} \
         ({per_sweep:.4} ms/sweep)"
    );
    println!(
        "  n = {:.9} +- {:.2e}   exact = {:.9}   ED = {:.9}   phase = {:.6}   order = {:.3e}   accept = {:.4}",
        occupation.re,
        result.occupation().error().re,
        EXACT_DENSITY,
        reference.occupation(),
        result.mean_phase(),
        result.mean_order(),
        result.acceptance()
    );
    let exact_lesser = exact_reference(&model, probe.offsets()).expect("reference");
    for (index, estimate) in result.lesser().iter().enumerate() {
        println!(
            "  dt={:.2}  G^< = {}   exact = {}",
            probe.offsets()[index],
            format_complex(estimate.mean(), estimate.error()),
            format_complex(exact_lesser.lesser()[index], real(0.0))
        );
    }

    // No vertex may be generated at U = 0 — that is the structural statement.
    assert_eq!(result.mean_order(), 0.0, "U=0 must not generate vertices");
    assert!(
        result.mean_phase() > 0.999_999,
        "U=0 weight is real and positive, phase = {}",
        result.mean_phase()
    );
    assert!(
        (occupation.re - EXACT_DENSITY).abs() < 1e-6,
        "n = {} must match the published exact value {} to 1e-6",
        occupation.re,
        EXACT_DENSITY
    );
    assert!(
        (occupation.re - reference.occupation()).abs() < 1e-9,
        "n must match the independent 256-dimensional diagonalisation to 1e-9"
    );
    assert!(occupation.im.abs() < 1e-9, "n must be real by symmetry");
    assert!(
        per_sweep < 100.0,
        "per-sweep cost {per_sweep:.4} ms must stay below the 100 ms ceiling"
    );
}

/// Contour-length insensitivity at production size. The contour is closed, so
/// stretching the real-time branches must not move the density: at `U = 0` the
/// statement is structural (the answer is the free occupation, independent of
/// `T_max`) and at `U = 0.05` it is a genuine sampling check.
#[test]
fn keldysh_contour_length_is_irrelevant_at_production_size() {
    const THERMALIZATION: usize = 5_000;
    const MEASUREMENTS: usize = 500_000;

    // `U = 0`: exact at both contour lengths.
    let short = keldysh_model(0.0, 2.0);
    let long = keldysh_model(0.0, 4.0);
    let short_probe = KeldyshProbe::new(0.4, vec![0.0, 0.3, 0.6]).expect("probe");
    let long_probe = KeldyshProbe::new(0.4, vec![0.0, 0.3, 0.6]).expect("probe");
    let config = keldysh_config(THERMALIZATION, MEASUREMENTS);

    let start = Instant::now();
    let mut first = KeldyshSampler::new(&short, 0x5EED_1002);
    let left = first.run(&config, &short_probe).expect("short run");
    let split = start.elapsed();
    let mut second = KeldyshSampler::new(&long, 0x5EED_1003);
    let right = second.run(&config, &long_probe).expect("long run");
    let elapsed = start.elapsed();
    let sweeps = 2 * (THERMALIZATION + MEASUREMENTS);

    let difference = (left.occupation().mean().re - right.occupation().mean().re).abs();
    println!(
        "keldysh U=0 contour pair: {sweeps} sweeps in {elapsed:?} \
         ({:.4} ms/sweep; T_max=2 half took {split:?})",
        milliseconds(elapsed, sweeps)
    );
    println!(
        "  n(T_max=2) = {:.9}   n(T_max=4) = {:.9}   |d| = {:.3e}",
        left.occupation().mean().re,
        right.occupation().mean().re,
        difference
    );
    println!(
        "  phase  {:.6} / {:.6}   order {:.3e} / {:.3e}",
        left.mean_phase(),
        right.mean_phase(),
        left.mean_order(),
        right.mean_order()
    );
    assert!(
        difference <= 5e-3,
        "U=0 density must not depend on T_max, |d| = {difference:.3e}"
    );

    // `U = 0.05`: the same statement with vertices present. The published
    // window for this sampler is `U <= 0.2`; `U = 0.05` keeps the sign problem
    // mild (phase ~0.76) so a 500k-sweep run has the statistical resolution to
    // resolve a 5e-3 shift.
    let short_finite = keldysh_model(0.05, 2.0);
    let long_finite = keldysh_model(0.05, 4.0);
    let start = Instant::now();
    let mut first = KeldyshSampler::new(&short_finite, 0x5EED_1004);
    let left = first
        .run(&config, &short_probe)
        .expect("short finite-U run");
    let mut second = KeldyshSampler::new(&long_finite, 0x5EED_1005);
    let right = second.run(&config, &long_probe).expect("long finite-U run");
    let elapsed = start.elapsed();
    let difference = (left.occupation().mean().re - right.occupation().mean().re).abs();
    let error = left.occupation().error().re + right.occupation().error().re;
    println!(
        "keldysh U=0.05 contour pair: {sweeps} sweeps in {elapsed:?} \
         ({:.4} ms/sweep)",
        milliseconds(elapsed, sweeps)
    );
    println!(
        "  n(T_max=2) = {:.6} +- {:.2e}   n(T_max=4) = {:.6} +- {:.2e}   |d| = {:.3e}",
        left.occupation().mean().re,
        left.occupation().error().re,
        right.occupation().mean().re,
        right.occupation().error().re,
        difference
    );
    println!(
        "  phase {:.4} / {:.4}   order {:.3} / {:.3}   accept {:.3} / {:.3}",
        left.mean_phase(),
        right.mean_phase(),
        left.mean_order(),
        right.mean_order(),
        left.acceptance(),
        right.acceptance()
    );
    assert!(
        left.mean_order() > 0.0 && right.mean_order() > 0.0,
        "finite U must generate vertices"
    );
    assert!(
        difference <= 5e-3,
        "U=0.05 density must not depend on T_max, |d| = {difference:.3e} (combined error {error:.2e})"
    );
}

/// `U = 0.2`, `beta = 5`: the edge of the documented sign window. There is no
/// exact anchor the sampler can be held to here (that is the documented
/// limitation of the CT-INT window), so the checks are the ones that *are*
/// meaningful: the density stays in a physical window, the shift from `U = 0`
/// is bounded by the interaction scale, and two independent seeds converge to
/// the same value.
#[test]
fn keldysh_u02_production_window_and_convergence() {
    const THERMALIZATION: usize = 5_000;
    const MEASUREMENTS: usize = 500_000;
    const U0_DENSITY: f64 = 0.631_519_555;

    let model = keldysh_model(0.2, 2.0);
    let probe = KeldyshProbe::new(0.4, vec![0.0, 0.3, 0.6]).expect("probe");
    let reference = exact_reference(&model, probe.offsets()).expect("reference");
    let config = keldysh_config(THERMALIZATION, MEASUREMENTS);
    let sweeps = THERMALIZATION + MEASUREMENTS;

    let start = Instant::now();
    let mut first_seed = KeldyshSampler::new(&model, 0x5EED_1006);
    let first = first_seed.run(&config, &probe).expect("first run");
    let first_time = start.elapsed();

    let start = Instant::now();
    let mut second_seed = KeldyshSampler::new(&model, 0x5EED_1007);
    let second = second_seed.run(&config, &probe).expect("second run");
    let second_time = start.elapsed();

    let per_sweep = milliseconds(first_time + second_time, 2 * sweeps);
    let density = first.occupation().mean().re;
    let density_second = second.occupation().mean().re;
    let shift = (density - U0_DENSITY).abs();

    println!(
        "keldysh U=0.2 beta=5 T_max=2: 2 x {sweeps} sweeps in {:?} ({per_sweep:.4} ms/sweep)",
        first_time + second_time
    );
    println!(
        "  seed A  n = {:.6} +- {:.2e}   phase = {:.4}   order = {:.3}   accept = {:.3}",
        density,
        first.occupation().error().re,
        first.mean_phase(),
        first.mean_order(),
        first.acceptance()
    );
    println!(
        "  seed B  n = {:.6} +- {:.2e}   phase = {:.4}   order = {:.3}   accept = {:.3}",
        density_second,
        second.occupation().error().re,
        second.mean_phase(),
        second.mean_order(),
        second.acceptance()
    );
    println!(
        "  |n_A - n_B| = {:.2e}   |n(U=0.2) - n(U=0)| = {shift:.4}   ED n = {:.6}",
        (density - density_second).abs(),
        reference.occupation()
    );
    for (index, estimate) in first.lesser().iter().enumerate() {
        println!(
            "  dt={:.2}  G^< = {}   ED = {}",
            probe.offsets()[index],
            format_complex(estimate.mean(), estimate.error()),
            format_complex(reference.lesser()[index], real(0.0))
        );
    }

    assert!(
        density.is_finite() && density > 0.0 && density < 1.0,
        "sampled density must stay in (0, 1), got {density}"
    );
    assert!(
        first.occupation().error().re.is_finite(),
        "the bin error must be finite"
    );
    assert!(
        (0.0..=0.2).contains(&shift),
        "the interaction shift |n(U=0.2) - n(U=0)| = {shift} must lie in [0, 0.2]"
    );
    assert!(
        shift > 1e-4,
        "U=0.2 must actually move the density away from the U=0 value"
    );
    assert!(
        (density - density_second).abs() < 0.05,
        "two independent seeds must converge to the same density"
    );
    assert!(
        first.mean_phase() > 0.1,
        "phase = {} must stay usable at U = 0.2",
        first.mean_phase()
    );
    assert!(
        first.mean_order() > 0.1 && second.mean_order() > 0.1,
        "finite U must generate a non-trivial vertex order"
    );
    assert!(
        per_sweep < 100.0,
        "per-sweep cost {per_sweep:.4} ms must stay below the 100 ms ceiling"
    );
}

// ══════════════════════════════════════════════════════════════════════════
// F6-W6 — quantum trajectories and entanglement entropy at production size
// ══════════════════════════════════════════════════════════════════════════

/// One trajectory of a `LindbladModel`, sampled from `initial`, returning the
/// ensemble observables the caller asks for.
fn run_trajectory<F: FnMut(&TrajectorySampler, &mut Vec<f64>)>(
    model: &LindbladModel,
    initial: &DVector<C>,
    steps: usize,
    seed: u64,
    mut record: F,
) -> (Vec<f64>, u64) {
    let mut sampler = TrajectorySampler::new(model.clone()).expect("trajectory sampler");
    sampler.set_initial_state(initial).expect("initial state");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    sampler.evolve(steps, &mut rng);
    let mut values = Vec::new();
    record(&sampler, &mut values);
    (values, sampler.jumps())
}

/// Trace out the second atom of a `4 x 4` pair density matrix, with the
/// convention `index = 2 * atom0 + atom1`.
fn partial_trace_second_atom(rho: &DMatrix<C>) -> DMatrix<C> {
    let mut reduced = DMatrix::zeros(2, 2);
    for a in 0..2 {
        for b in 0..2 {
            for environment in 0..2 {
                reduced[(a, b)] += rho[(2 * a + environment, 2 * b + environment)];
            }
        }
    }
    reduced
}

/// Spontaneous emission of a *pair* of independent atoms, started from the
/// Bell singlet `(|eg> + |ge>)/sqrt(2)`.
///
/// The two atoms do not interact, so the generator is a sum of local terms and
/// the propagator factorises as a channel, `exp(L t) = exp(L_1 t) (x) exp(L_2 t)`.
/// That is checked on a *product* initial state, where it implies that the
/// `16 x 16` Liouvillian exponential reproduces `rho_1 (x) rho_2` to machine
/// precision — an independent validation of the generator that shares no code
/// with the sampler.
///
/// The Bell start is entangled, so its exact density matrix is *not* a product;
/// it is obtained from the same `16 x 16` exponential. Against that reference:
///
/// * the diagonal populations must match the exact master equation within
///   statistics;
/// * every trajectory is a pure state (unit-efficiency jump unravelling of a
///   pure state stays pure), so its `1 | 1` entanglement entropy lies in
///   `[0, ln 2]`, starts at `ln 2`, and — because emission carries which-path
///   information into the environment — decreases in the mean;
/// * by concavity of the von Neumann entropy the trajectory-averaged entropy
///   can never exceed the entropy of the exact averaged density matrix, which
///   is the upper bound asserted here.
#[test]
fn trajectory_emission_pair_entropy_and_populations() {
    const DECAY: f64 = 0.7;
    const TIME_STEP: f64 = 0.05;
    const STEPS: usize = 20;
    const TRAJECTORIES: usize = 2_000;
    let total_time = TIME_STEP * STEPS as f64;

    let (hamiltonian, jumps) = two_atom_emission_model(DECAY);
    let generator = liouvillian(&hamiltonian, &jumps);
    let initial = bell_state();
    let rho0 = initial.clone() * initial.adjoint();

    let model = LindbladModel::new(hamiltonian.clone(), jumps.clone(), TIME_STEP)
        .expect("pair emission model")
        .with_scheme(JumpScheme::EndOfStep);

    // Single-atom reference: `p_e(t) = exp(-gamma t)` from `|e>`, checked
    // against the closed form, and `|g>` is a fixed point.
    let single_generator =
        liouvillian(&scale(&pauli_z(), 0.5), &[scale(&lowering(), DECAY.sqrt())]);
    let excited_state = DVector::from_column_slice(&[real(0.0), real(1.0)]);
    let ground_state = DVector::from_column_slice(&[real(1.0), real(0.0)]);
    let excited_density = excited_state.clone() * excited_state.adjoint();
    let ground_density = ground_state.clone() * ground_state.adjoint();
    let single_excited = evolved_density_matrix(&single_generator, &excited_density, total_time);
    let single_ground = evolved_density_matrix(&single_generator, &ground_density, total_time);
    let reference_excited_population = (-DECAY * total_time).exp();
    assert!(
        (single_excited[(1, 1)].re - reference_excited_population).abs() < 1e-12,
        "the single-atom reference must match the closed form exp(-gamma t)"
    );
    assert!(
        (single_ground[(0, 0)].re - 1.0).abs() < 1e-12 && single_ground[(1, 1)].re.abs() < 1e-12,
        "the single-atom ground state must be a fixed point"
    );

    // `exp(L t) = exp(L_1 t) (x) exp(L_2 t)` on the product state `|eg>`.
    let product = excited_state.kronecker(&ground_state);
    let product_rho = product.clone() * product.adjoint();
    let product_exact = evolved_density_matrix(&generator, &product_rho, total_time);
    let product_factorised = single_excited.kronecker(&single_ground);
    let factorisation_gap = frobenius_norm(&(&product_exact - &product_factorised));

    // The Bell start is entangled: its exact state is *not* a product, and it
    // is the reference the trajectory ensemble is held to.
    let exact_rho = evolved_density_matrix(&generator, &rho0, total_time);
    let exact_both_ground = exact_rho[(0, 0)].re;
    let exact_both_excited = exact_rho[(3, 3)].re;
    let exact_single_excitation = exact_rho[(1, 1)].re + exact_rho[(2, 2)].re;
    let exact_entropy = von_neumann_entropy(&partial_trace_second_atom(&exact_rho));

    println!(
        "trajectory pair emission (16x16 Liouvillian) dt={TIME_STEP} steps={STEPS} \
         trajectories={TRAJECTORIES} (gamma={DECAY}, t={total_time})"
    );
    println!(
        "  channel factorisation on |eg>: ||rho_L - rho_1 (x) rho_2||_F = {factorisation_gap:.3e}"
    );
    println!(
        "  exact 1|1 entropy of rho(t) = {exact_entropy:.6}   (starts at ln 2 = {LN_2:.6})   \
         p_e single atom = {reference_excited_population:.6}"
    );
    assert!(
        factorisation_gap < 1e-12,
        "the 16x16 propagator must factorise on a product state, gap = {factorisation_gap:.3e}"
    );

    let start = Instant::now();
    let mut both_ground = Accumulator::default();
    let mut both_excited = Accumulator::default();
    let mut single_excitation = Accumulator::default();
    let mut trace = Accumulator::default();
    let mut entropy = Accumulator::default();
    let mut purity = Accumulator::default();
    let mut total_jumps = 0_u64;

    // The initial entropy, on one trajectory before any step, is the ceiling.
    let seeded_pure_entropy = {
        let probe_sampler =
            TrajectorySampler::with_initial_state(model.clone(), &initial).expect("sampler");
        probe_sampler.bipartite_entropy(1).expect("initial entropy")
    };

    for trajectory in 0..TRAJECTORIES {
        let (values, jumps) = run_trajectory(
            &model,
            &initial,
            STEPS,
            0x5EED_2000 + trajectory as u64,
            |sampler, out| {
                out.push(
                    sampler
                        .diagonal_expectation(&[1.0, 0.0, 0.0, 0.0])
                        .expect("|gg><gg|"),
                );
                out.push(
                    sampler
                        .diagonal_expectation(&[0.0, 0.0, 0.0, 1.0])
                        .expect("|ee><ee|"),
                );
                out.push(
                    sampler
                        .diagonal_expectation(&[0.0, 1.0, 1.0, 0.0])
                        .expect("one excitation"),
                );
                out.push(sampler.norm());
                out.push(sampler.bipartite_entropy(1).expect("bipartite entropy"));
                out.push(steady_purity(&sampler.density_matrix()));
            },
        );
        both_ground.add(values[0]);
        both_excited.add(values[1]);
        single_excitation.add(values[2]);
        trace.add(values[3]);
        entropy.add(values[4]);
        purity.add(values[5]);
        total_jumps += jumps;
    }
    let elapsed = start.elapsed();
    let per_trajectory = milliseconds(elapsed, TRAJECTORIES);

    println!(
        "  {TRAJECTORIES} trajectories in {elapsed:?} ({per_trajectory:.4} ms/trajectory, \
         {:.1} trajectories/s)",
        TRAJECTORIES as f64 / elapsed.as_secs_f64()
    );
    println!(
        "  <|gg><gg|>  = {:.6} +- {:.2e}   exact = {:.6}",
        both_ground.mean(),
        both_ground.stderr(),
        exact_both_ground
    );
    println!(
        "  <|ee><ee|>  = {:.6} +- {:.2e}   exact = {:.6}",
        both_excited.mean(),
        both_excited.stderr(),
        exact_both_excited
    );
    println!(
        "  <one exc.>  = {:.6} +- {:.2e}   exact = {:.6}",
        single_excitation.mean(),
        single_excitation.stderr(),
        exact_single_excitation
    );
    println!(
        "  norm        = {:.9} +- {:.2e}   (must be 1)",
        trace.mean(),
        trace.stderr()
    );
    println!(
        "  entropy     = {:.6} +- {:.2e}   initial {:.6}, exact rho(t) {:.6}, ceiling {:.6}",
        entropy.mean(),
        entropy.stderr(),
        seeded_pure_entropy,
        exact_entropy,
        LN_2
    );
    println!(
        "  purity      = {:.6} +- {:.2e}   (must be 1: pure state)",
        purity.mean(),
        purity.stderr()
    );
    println!("  total jumps = {total_jumps}");

    assert!(
        (seeded_pure_entropy - LN_2).abs() < 1e-9,
        "the singlet start must carry S = ln 2, got {seeded_pure_entropy}"
    );
    assert!(
        trace.mean().is_finite() && (trace.mean() - 1.0).abs() < 1e-9,
        "the trajectory norm must be 1, got {}",
        trace.mean()
    );
    assert!(
        purity.mean().is_finite() && (purity.mean() - 1.0).abs() < 1e-9,
        "the unravelled state must stay pure, purity = {}",
        purity.mean()
    );
    assert!(
        both_ground.mean().is_finite()
            && both_excited.mean().is_finite()
            && single_excitation.mean().is_finite(),
        "populations must be finite"
    );

    // `0 <= S <= ln 2` for a pure state's `1 | 1` bipartition, and emission
    // must dissipate entanglement rather than create it.
    assert!(
        entropy.mean() >= 0.0 && entropy.mean() <= LN_2 + 1e-9,
        "entropy {} must lie in [0, ln 2 + 1e-9]",
        entropy.mean()
    );
    assert!(
        entropy.mean() < seeded_pure_entropy - 1e-3,
        "emission must reduce the entanglement entropy below ln 2, got {}",
        entropy.mean()
    );
    // Concavity of the von Neumann entropy makes `E[S_traj] <= S(E[rho])` an
    // exact statement about the ensemble; the *sample* mean still carries a
    // standard error of `stderr`, so the check allows four of them.
    let concavity_slack = 4.0 * entropy.stderr();
    assert!(
        entropy.mean() <= exact_entropy + concavity_slack,
        "mean trajectory entropy {} must not exceed S(rho(t)) = {} beyond 4 stderr ({concavity_slack:.2e})",
        entropy.mean(),
        exact_entropy
    );

    // Populations against the exact master equation; the trajectory count puts
    // the standard error well under the four-sigma window used here.
    for (label, accumulated, exact_value) in [
        ("<|gg><gg|>", both_ground, exact_both_ground),
        ("<|ee><ee|>", both_excited, exact_both_excited),
        (
            "<one excitation>",
            single_excitation,
            exact_single_excitation,
        ),
    ] {
        let z =
            (accumulated.mean() - exact_value).abs() / accumulated.stderr().max(f64::MIN_POSITIVE);
        println!("  {label}: z = {z:.2}");
        assert!(
            z < 4.0,
            "{label}: z = {z} against the exact master equation"
        );
    }
    assert!(
        per_trajectory < 50.0,
        "per-trajectory cost {per_trajectory:.4} ms must stay below the 50 ms ceiling"
    );
}

/// Driven, damped two-level system: the unravelling must keep the trace at
/// exactly one for every trajectory (the jump branch renormalises), so
/// `p_0 + p_1 = 1` to machine precision, and the ensemble must reproduce the
/// exact master equation.
#[test]
fn trajectory_driven_two_level_keeps_unit_trace() {
    const TIME_STEP: f64 = 0.02;
    const STEPS: usize = 50;
    const TRAJECTORIES: usize = 2_000;

    let model = driven_two_level(1.0, 0.4, 0.8, 0.2, TIME_STEP);
    let initial = plus_x();
    let rho0 = initial.clone() * initial.adjoint();
    let generator = liouvillian(model.hamiltonian(), model.jump_operators());
    let exact = evolved_density_matrix(&generator, &rho0, TIME_STEP * STEPS as f64);

    let start = Instant::now();
    let mut ground = Accumulator::default();
    let mut excited = Accumulator::default();
    let mut norm = Accumulator::default();
    let mut sigma_x = Accumulator::default();
    let mut total_jumps = 0_u64;

    for trajectory in 0..TRAJECTORIES {
        let (values, jumps) = run_trajectory(
            &model,
            &initial,
            STEPS,
            0x5EED_3000 + trajectory as u64,
            |sampler, out| {
                out.push(sampler.diagonal_expectation(&[1.0, 0.0]).expect("p0"));
                out.push(sampler.diagonal_expectation(&[0.0, 1.0]).expect("p1"));
                out.push(sampler.norm());
                out.push(sampler.expectation(&pauli_x()).expect("<sigma_x>"));
            },
        );
        ground.add(values[0]);
        excited.add(values[1]);
        norm.add(values[2]);
        sigma_x.add(values[3]);
        total_jumps += jumps;
    }
    let elapsed = start.elapsed();
    let per_trajectory = milliseconds(elapsed, TRAJECTORIES);

    println!(
        "trajectory driven two-level dt={TIME_STEP} steps={STEPS} \
         trajectories={TRAJECTORIES} (Omega=1, Delta=0.4, gamma=0.8, gamma_phi=0.2)"
    );
    println!(
        "  {TRAJECTORIES} trajectories in {elapsed:?} ({per_trajectory:.4} ms/trajectory, \
         {:.1} trajectories/s)",
        TRAJECTORIES as f64 / elapsed.as_secs_f64()
    );
    println!(
        "  p0      = {:.9} +- {:.2e}   exact = {:.9}",
        ground.mean(),
        ground.stderr(),
        exact[(0, 0)].re
    );
    println!(
        "  p1      = {:.9} +- {:.2e}   exact = {:.9}",
        excited.mean(),
        excited.stderr(),
        exact[(1, 1)].re
    );
    println!(
        "  p0 + p1 = {:.12}   (exact trace = {:.12})",
        ground.mean() + excited.mean(),
        exact.trace().re
    );
    println!("  norm    = {:.12} +- {:.2e}", norm.mean(), norm.stderr());
    println!(
        "  <sigma_x> = {:.6} +- {:.2e}   exact = {:.6}",
        sigma_x.mean(),
        sigma_x.stderr(),
        (exact.clone() * pauli_x()).trace().re
    );
    println!("  total jumps = {total_jumps}");

    assert!(
        (ground.mean() + excited.mean() - 1.0).abs() < 1e-6,
        "p0 + p1 = {} must equal 1 to 1e-6",
        ground.mean() + excited.mean()
    );
    assert!(
        (norm.mean() - 1.0).abs() < 1e-6,
        "the trajectory norm must be 1 to 1e-6, got {}",
        norm.mean()
    );
    assert!(
        norm.mean().is_finite() && ground.mean().is_finite() && excited.mean().is_finite(),
        "every observable must be finite"
    );
    assert!(
        ground.mean() >= 0.0 && ground.mean() <= 1.0,
        "p0 = {} must be a probability",
        ground.mean()
    );
    assert!(
        excited.mean() >= 0.0 && excited.mean() <= 1.0,
        "p1 = {} must be a probability",
        excited.mean()
    );
    // The ensemble average must track the exact master equation. 300
    // trajectories put the standard error at O(1e-2), so the window is set by
    // statistics: 5 sigma on the populations and on <sigma_x>.
    for (label, accumulated, exact_value) in [
        ("p0", ground, exact[(0, 0)].re),
        ("p1", excited, exact[(1, 1)].re),
        ("<sigma_x>", sigma_x, (exact.clone() * pauli_x()).trace().re),
    ] {
        let z =
            (accumulated.mean() - exact_value).abs() / accumulated.stderr().max(f64::MIN_POSITIVE);
        println!("  {label}: z = {z:.2}");
        assert!(
            z < 5.0,
            "{label}: z = {z} against the exact master equation"
        );
    }
    assert!(
        per_trajectory < 50.0,
        "per-trajectory cost {per_trajectory:.4} ms must stay below the 50 ms ceiling"
    );
}

/// Four-site two-particle fermion chain: the largest Hilbert space in this
/// file (`2^4 = 16`), two particles, and an entropy that must stay finite and
/// non-negative. This is the entropy-at-scale case: the bipartition `2 | 2`
/// has `min(4, 4) = 4` Schmidt channels, so `S <= ln 4`, and the pair hopping
/// spreads weight across them.
#[test]
fn trajectory_chain_entropy_at_production_size() {
    const SITES: usize = 4;
    const HOPPING: f64 = 1.0;
    const LOSS: f64 = 0.5;
    const TIME_STEP: f64 = 0.05;
    const STEPS: usize = 10;
    const TRAJECTORIES: usize = 2_000;

    let model = fermion_chain(SITES, HOPPING, LOSS, TIME_STEP);
    let initial = chain_state(SITES, &[0, 1]);
    let dimension = 1usize << SITES;

    let start = Instant::now();
    let mut norm = Accumulator::default();
    let mut entropy = Accumulator::default();
    let mut particles = Accumulator::default();
    let mut purity = Accumulator::default();
    let mut total_jumps = 0_u64;

    let occupation: Vec<Vec<f64>> = (0..SITES)
        .map(|site| {
            (0..dimension)
                .map(|state| f64::from(((state >> (SITES - 1 - site)) & 1) as u32))
                .collect()
        })
        .collect();
    let observable = (0..dimension)
        .map(|state| f64::from(state.count_ones()))
        .collect::<Vec<f64>>();

    for trajectory in 0..TRAJECTORIES {
        let (values, jumps) = run_trajectory(
            &model,
            &initial,
            STEPS,
            0x5EED_4000 + trajectory as u64,
            |sampler, out| {
                out.push(sampler.norm());
                out.push(sampler.bipartite_entropy(2).expect("2|2 entropy"));
                out.push(
                    sampler
                        .diagonal_expectation(&observable)
                        .expect("particle number"),
                );
                out.push(steady_purity(&sampler.density_matrix()));
                for diagonal in &occupation {
                    out.push(
                        sampler
                            .diagonal_expectation(diagonal)
                            .expect("site occupation"),
                    );
                }
            },
        );
        norm.add(values[0]);
        entropy.add(values[1]);
        particles.add(values[2]);
        purity.add(values[3]);
        total_jumps += jumps;
    }
    let elapsed = start.elapsed();
    let per_trajectory = milliseconds(elapsed, TRAJECTORIES);

    println!(
        "trajectory 4-site 2-particle chain (H=-t sum c^dag c, loss=sqrt(gamma) c) \
         dt={TIME_STEP} steps={STEPS} trajectories={TRAJECTORIES}"
    );
    println!(
        "  {TRAJECTORIES} trajectories in {elapsed:?} ({per_trajectory:.4} ms/trajectory, \
         {:.1} trajectories/s)",
        TRAJECTORIES as f64 / elapsed.as_secs_f64()
    );
    println!(
        "  norm        = {:.9} +- {:.2e}",
        norm.mean(),
        norm.stderr()
    );
    println!(
        "  entropy(2|2)= {:.6} +- {:.2e}   (ceiling ln 4 = {:.6})",
        entropy.mean(),
        entropy.stderr(),
        4.0_f64.ln()
    );
    println!(
        "  <N>         = {:.6} +- {:.2e}   (initial 2, loss channel only decreases it)",
        particles.mean(),
        particles.stderr()
    );
    println!(
        "  purity      = {:.9} +- {:.2e}",
        purity.mean(),
        purity.stderr()
    );
    println!("  total jumps = {total_jumps}");

    assert!(
        norm.mean().is_finite() && (norm.mean() - 1.0).abs() < 1e-9,
        "the chain trajectory norm must be 1, got {}",
        norm.mean()
    );
    assert!(
        entropy.mean().is_finite() && entropy.mean() >= 0.0,
        "the chain entropy must be finite and non-negative, got {}",
        entropy.mean()
    );
    assert!(
        entropy.mean() <= 4.0_f64.ln() + 1e-9,
        "the 2|2 entropy must not exceed ln 4, got {}",
        entropy.mean()
    );
    assert!(
        purity.mean().is_finite() && (purity.mean() - 1.0).abs() < 1e-9,
        "the chain state must stay pure, purity = {}",
        purity.mean()
    );
    assert!(
        particles.mean().is_finite() && (0.0..=SITES as f64).contains(&particles.mean()),
        "the particle number must stay in [0, 4], got {}",
        particles.mean()
    );
    assert!(
        per_trajectory < 50.0,
        "per-trajectory cost {per_trajectory:.4} ms must stay below the 50 ms ceiling"
    );
}
