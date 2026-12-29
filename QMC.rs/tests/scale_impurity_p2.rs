#![cfg(not(debug_assertions))]
//! Production-scale evidence for the P2 impurity work items: the fast
//! (rank-one / bordered) determinant paths against the reference path, and the
//! general-hybridization CT-INT solver against the discrete-bath one.
//!
//! Run with
//!
//! ```text
//! CARGO_INCREMENTAL=0 cargo test --release -p qmc-rs \
//!     --test scale_impurity_p2 -- --nocapture --test-threads=1
//! ```
//!
//! The file is compiled to an **empty test target** in debug builds
//! (`#![cfg(not(debug_assertions))]`), so the workspace test count and the
//! ignored-test count are unchanged; only a release build runs these anchors.
//!
//! # Two families of parameter points, and why
//!
//! CT-INT's configuration sign is `(-1)^k`, so a half-filled impurity at low
//! temperature has an intrinsically small average sign: the parity sectors
//! cancel. Measured here, an average sign above `0.3` at half filling is only
//! available while the expansion order stays below one, and an order around
//! five costs the sign to about `0.01`. Since a meaningful fast-path comparison
//! needs a configuration with several vertices, the file uses two families:
//!
//! * [`scale_points`] -- half filling (`eps_d = -U/2`) at moderate `beta`.
//!   Density is `0.5`, double occupancy is `0.18`-`0.22`, so the statistical
//!   check has real content; the order is 0.2-1.5.
//! * [`high_order_points`] -- the same three orbital counts pushed to
//!   `beta U` around `12`, where the order is 5-6 and the sign stays near
//!   `0.4`. The density is small and so is the double occupancy, but the
//!   comparison exercises the bordered/rank-one updates properly.
//!
//! Both families run the bitwise comparison; both are also checked against
//! exact diagonalization within three standard errors, and both print wall
//! clocks. The intrinsic sign problem is reported rather than hidden.
//!
//! # What is anchored
//!
//! **P2-W1, fast path at scale.** [`DeterminantPath::Cached`] (rank-one /
//! bordered inverse updates) and [`DeterminantPath::Recompute`] (the
//! reference: one factorization per proposal) run with the same seed and the
//! same proposal count on three orbital counts, and the accepted configuration
//! must agree **bit for bit** -- every vertex time compared as
//! `f64::to_bits()`, every auxiliary spin compared exactly. The Green's
//! function of the *same* configuration is then compared element-wise between
//! the two paths, and the update counters must show the fast path really did
//! local updates instead of re-factorizing. The comparison covers the whole
//! trajectory -- every sweep's order and every vertex of every sweep are folded
//! into a digest the two paths must match -- because a half-filled point ends
//! on an empty configuration often enough that comparing only the final one
//! would prove little.
//!
//! **P2-W2, correctness at scale.** Density and double occupancy against exact
//! diagonalization of the *same* bath within three standard errors. The 12- and
//! 16-orbital baths are built from degenerate energy shells, which collapse
//! exactly onto a smaller bath (only the symmetric combination of degenerate
//! levels couples to the impurity); the collapse is itself validated against
//! full ED where the full problem fits the budget.
//!
//! **P2-W3, general hybridization.** [`CtiGeneral`] is driven by three baths
//! per point: a [`SiamModel`] (via `from_siam`), a test-local
//! `impl Hybridization` that diagonalizes the single-particle problem itself,
//! and a [`ClosureBath`] wrapping that same `G0`. Each must reproduce the
//! density and double occupancy within three standard errors, and the
//! `from_siam` case must additionally reproduce the discrete-bath
//! configuration bit for bit.
//!
//! Every number printed here was measured on the machine that ran the release
//! gate, so a release run doubles as a coarse performance record: a complexity
//! regression shows up as a changed number rather than only as a slower suite.

use std::time::Instant;

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::capabilities::determinant::DeterminantPath;
use qmc_rs::impurity::{
    BathLevel, CauxSampler, ClosureBath, CtiGeneral, CtiSampler, Hybridization, SiamModel,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Highest Hilbert-space dimension for which full exact diagonalization is
/// attempted here. `2^12 = 4096` took over two minutes per point on the gate
/// machine, so the reference is only built where the problem is cheap and the
/// degenerate-shell collapse carries the larger systems.
const MAX_ED_DIM: usize = 1024;

/// Number of statistically independent blocks behind every error bar.
const BLOCKS: usize = 10;

/// Seeds of the two solvers. They differ so the two algorithms do not consume
/// the same random stream, which would make their agreement less informative.
const CTINT_SEED: u64 = 0x51;
const CAUX_SEED: u64 = 0x52;

/// One system under test.
struct Point {
    label: &'static str,
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: Vec<(f64, f64)>,
}

impl Point {
    fn orbitals(&self) -> usize {
        2 * (1 + self.bath.len())
    }

    fn model(&self) -> SiamModel {
        SiamModel::new(
            self.impurity_energy,
            self.interaction,
            self.beta,
            self.bath
                .iter()
                .map(|&(energy, coupling)| {
                    BathLevel::new(energy, coupling).expect("valid bath level")
                })
                .collect(),
        )
        .expect("valid model")
    }

    /// The same bath with degenerate energy shells merged into one level whose
    /// coupling is the root of the summed squares.
    ///
    /// Levels that share an energy couple to the impurity only through their
    /// symmetric combination, so this is an exact reduction of the
    /// single-particle problem, not an approximation. The reduction is
    /// validated against full ED by [`degenerate_shells_collapse_exactly`].
    fn collapsed_bath(&self) -> Vec<(f64, f64)> {
        let mut shells: Vec<(f64, f64)> = Vec::new();
        for &(energy, coupling) in &self.bath {
            match shells
                .iter_mut()
                .find(|(shell_energy, _)| (*shell_energy - energy).abs() < 1e-12)
            {
                Some((_, weight)) => *weight += coupling * coupling,
                None => shells.push((energy, coupling * coupling)),
            }
        }
        shells
            .into_iter()
            .map(|(energy, weight)| (energy, weight.sqrt()))
            .collect()
    }

    /// The exact reference: the full bath while it fits the ED budget, the
    /// exactly-equivalent collapsed bath above it.
    fn reference(&self) -> (f64, f64) {
        let full_dimension = 1usize << (2 * (1 + self.bath.len()));
        let bath = if full_dimension <= MAX_ED_DIM {
            self.bath.clone()
        } else {
            self.collapsed_bath()
        };
        exact_density_and_double_occupancy(self.beta, self.interaction, self.impurity_energy, &bath)
    }
}

/// Bath of `count_low` levels at `low` and `count_high` levels at `high`, all
/// with the same coupling.
fn two_shells(
    low: f64,
    high: f64,
    count_low: usize,
    count_high: usize,
    coupling: f64,
) -> Vec<(f64, f64)> {
    let mut bath = Vec::with_capacity(count_low + count_high);
    bath.extend(std::iter::repeat_n((low, coupling), count_low));
    bath.extend(std::iter::repeat_n((high, coupling), count_high));
    bath
}

/// Half-filled family: `eps_d = -U/2`, moderate `beta`.
fn scale_points() -> Vec<Point> {
    vec![
        Point {
            label: "8 orbitals, 3 bath levels, beta U = 1",
            beta: 1.0,
            interaction: 0.5,
            impurity_energy: -0.25,
            bath: vec![(-0.5, 0.3), (0.0, 0.3), (0.5, 0.3)],
        },
        Point {
            label: "12 orbitals, 5 bath levels (2 shells), beta U = 2.25",
            beta: 1.5,
            interaction: 0.75,
            impurity_energy: -0.375,
            bath: two_shells(-0.5, 0.5, 3, 2, 0.3),
        },
        Point {
            label: "16 orbitals, 7 bath levels (2 shells), beta U = 3",
            beta: 2.0,
            interaction: 1.0,
            impurity_energy: -0.5,
            bath: two_shells(-0.5, 0.5, 4, 3, 0.3),
        },
    ]
}

/// Large-order family: the same orbital counts at `beta U` around 12, where the
/// average sign is still usable and the configuration carries 5-6 vertices.
fn high_order_points() -> Vec<Point> {
    vec![
        Point {
            label: "8 orbitals, 3 bath levels, beta U = 12",
            beta: 4.0,
            interaction: 3.0,
            impurity_energy: 1.5,
            bath: vec![(-0.5, 0.3), (0.0, 0.3), (0.5, 0.3)],
        },
        Point {
            label: "12 orbitals, 5 bath levels (2 shells), beta U = 15",
            beta: 5.0,
            interaction: 3.0,
            impurity_energy: 1.5,
            bath: two_shells(-0.5, 0.5, 3, 2, 0.3),
        },
        Point {
            label: "16 orbitals, 7 bath levels (2 shells), beta U = 15",
            beta: 5.0,
            interaction: 3.0,
            impurity_energy: 1.5,
            bath: two_shells(-0.5, 0.5, 4, 3, 0.3),
        },
    ]
}

/// Fermi function with the same clipping the model uses, so the test-local
/// `G0` reference is evaluated on the same footing as `SiamModel`'s.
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

/// Exact diagonalization of the impurity plus bath, returning the density (per
/// spin) and the double occupancy.
fn exact_density_and_double_occupancy(
    beta: f64,
    interaction: f64,
    impurity_energy: f64,
    bath: &[(f64, f64)],
) -> (f64, f64) {
    let orbitals = 2 * (1 + bath.len());
    let dimension = 1usize << orbitals;
    assert!(
        dimension <= MAX_ED_DIM,
        "ED dimension {dimension} exceeds the {MAX_ED_DIM} budget"
    );
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for basis in 0..dimension {
        let mut diagonal = impurity_energy * (occupied(basis, 0) + occupied(basis, 1)) as f64;
        for (index, &(energy, _)) in bath.iter().enumerate() {
            let up = 2 + 2 * index;
            diagonal += energy * (occupied(basis, up) + occupied(basis, up + 1)) as f64;
        }
        diagonal += interaction * (occupied(basis, 0) * occupied(basis, 1)) as f64;
        hamiltonian[(basis, basis)] = diagonal;
        // Hybridization hops; the sign is the parity of the occupied orbitals
        // strictly between the impurity orbital and the bath orbital.
        for (index, &(_, coupling)) in bath.iter().enumerate() {
            let up = 2 + 2 * index;
            for (impurity, bath_orbital) in [(0usize, up), (1usize, up + 1)] {
                if occupied(basis, impurity) == occupied(basis, bath_orbital) {
                    continue;
                }
                let target = basis ^ (1 << impurity) ^ (1 << bath_orbital);
                let lower = impurity.min(bath_orbital) + 1;
                let upper = impurity.max(bath_orbital);
                let hops = (lower..upper)
                    .filter(|&orbital| occupied(basis, orbital) == 1)
                    .count();
                hamiltonian[(basis, target)] += coupling * if hops % 2 == 0 { 1.0 } else { -1.0 };
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let (mut partition, mut density, mut double) = (0.0, 0.0, 0.0);
    for level in 0..dimension {
        let weight = (-beta * eigen.eigenvalues[level]).exp();
        partition += weight;
        let mut level_density = 0.0;
        let mut level_double = 0.0;
        for basis in 0..dimension {
            let probability = eigen.eigenvectors[(basis, level)].powi(2);
            level_density += probability * occupied(basis, 0) as f64;
            level_double += probability * (occupied(basis, 0) * occupied(basis, 1)) as f64;
        }
        density += weight * level_density;
        double += weight * level_double;
    }
    (density / partition, double / partition)
}

/// The degenerate-shell collapse is an identity, not an approximation: full ED
/// and collapsed ED agree to machine precision wherever both are affordable.
#[test]
fn degenerate_shells_collapse_exactly() {
    let cases = vec![
        // Three distinct energies: the collapse must be a no-op.
        (
            "8 orbitals, 3 bath levels (no degeneracy)",
            4.0,
            3.0,
            1.5,
            vec![(-0.5, 0.3), (0.0, 0.3), (0.5, 0.3)],
        ),
        // One degenerate shell with two levels plus one distinct level.
        (
            "6 orbitals, 2 bath levels (1 degenerate shell)",
            3.0,
            2.0,
            -1.0,
            vec![(0.0, 0.3), (0.0, 0.4), (0.7, 0.35)],
        ),
    ];
    for (label, beta, interaction, impurity_energy, bath) in cases {
        let point = Point {
            label,
            beta,
            interaction,
            impurity_energy,
            bath: bath.clone(),
        };
        let full = exact_density_and_double_occupancy(
            point.beta,
            point.interaction,
            point.impurity_energy,
            &bath,
        );
        let collapsed = exact_density_and_double_occupancy(
            point.beta,
            point.interaction,
            point.impurity_energy,
            &point.collapsed_bath(),
        );
        eprintln!(
            "{label}: full ED n = {:.12}, D = {:.12}; collapsed ED n = {:.12}, D = {:.12}",
            full.0, full.1, collapsed.0, collapsed.1
        );
        assert!(
            (full.0 - collapsed.0).abs() < 1e-10,
            "{label}: density {:.12} vs collapsed {:.12}",
            full.0,
            collapsed.0
        );
        assert!(
            (full.1 - collapsed.1).abs() < 1e-10,
            "{label}: double occupancy {:.12} vs collapsed {:.12}",
            full.1,
            collapsed.1
        );
    }
}

fn mean_and_stderr(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (count - 1.0);
    (mean, (variance / count).sqrt())
}

fn max_abs_difference(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f64::max)
}

/// A blocked, sign-weighted estimate of the two observables.
#[derive(Debug, Clone, Copy)]
struct Estimate {
    density: f64,
    density_stderr: f64,
    double_occupancy: f64,
    double_occupancy_stderr: f64,
    average_sign: f64,
    average_order: f64,
    micros_per_sweep: f64,
}

impl Estimate {
    fn density_z(&self, reference: f64) -> f64 {
        (self.density - reference).abs() / self.density_stderr
    }

    fn double_z(&self, reference: f64) -> f64 {
        (self.double_occupancy - reference).abs() / self.double_occupancy_stderr
    }

    fn assert_matches(&self, label: &str, reference: (f64, f64)) -> f64 {
        let density_z = self.density_z(reference.0);
        let double_z = self.double_z(reference.1);
        eprintln!(
            "  {label}: n = {:.5}({:.5}) vs {:.5} => |z| = {:.2} | D = {:.5}({:.5}) vs {:.5} \
             => |z| = {:.2} | <sign> = {:.3}, <k> = {:.2} | {:.1} us/sweep",
            self.density,
            self.density_stderr,
            reference.0,
            density_z,
            self.double_occupancy,
            self.double_occupancy_stderr,
            reference.1,
            double_z,
            self.average_sign,
            self.average_order,
            self.micros_per_sweep
        );
        assert!(
            density_z < 3.0,
            "{label}: density {:.5} is {density_z:.2} sigma from {:.5}",
            self.density,
            reference.0
        );
        assert!(
            double_z < 3.0,
            "{label}: double occupancy {:.5} is {double_z:.2} sigma from {:.5}",
            self.double_occupancy,
            reference.1
        );
        density_z.max(double_z)
    }

    fn cross_z(&self, other: &Estimate) -> f64 {
        (self.density - other.density).abs()
            / (self.density_stderr.powi(2) + other.density_stderr.powi(2)).sqrt()
    }
}

/// Drive a CT-INT sampler and block the sign-weighted observables.
fn measure_ctint(
    point: &Point,
    path: DeterminantPath,
    thermalization: usize,
    measurement: usize,
) -> Estimate {
    let mut sampler =
        CtiSampler::with_determinant_path(point.model(), 32, path).expect("valid CT-INT sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(CTINT_SEED);
    for _ in 0..thermalization {
        sampler.sweep(&mut rng);
    }
    let per_block = measurement / BLOCKS;
    let mut signs = Vec::with_capacity(BLOCKS);
    let mut densities = Vec::with_capacity(BLOCKS);
    let mut doubles = Vec::with_capacity(BLOCKS);
    let mut orders = Vec::with_capacity(BLOCKS);
    let start = Instant::now();
    for _ in 0..BLOCKS {
        let (mut sign_sum, mut density_sum, mut double_sum, mut order_sum) = (0.0, 0.0, 0.0, 0.0);
        for _ in 0..per_block {
            sampler.sweep(&mut rng);
            let sign = sampler.sign();
            sign_sum += sign;
            order_sum += sampler.order() as f64;
            density_sum += sign
                * sampler
                    .green_function_grid(&[0.0])
                    .expect("CT-INT Green's function")[0];
            // The CT-INT order is `-U d ln Z / dU`, so `k/(beta U)` carries the
            // opposite sign of the physical double occupancy.
            double_sum += -sign * sampler.double_occupancy();
        }
        signs.push(sign_sum / per_block as f64);
        orders.push(order_sum / per_block as f64);
        densities.push(density_sum / sign_sum);
        doubles.push(double_sum / sign_sum);
    }
    let elapsed = start.elapsed().as_secs_f64() * 1e6 / measurement as f64;
    let (density, density_stderr) = mean_and_stderr(&densities);
    let (double_occupancy, double_occupancy_stderr) = mean_and_stderr(&doubles);
    let (average_sign, _) = mean_and_stderr(&signs);
    let (average_order, _) = mean_and_stderr(&orders);
    Estimate {
        density,
        density_stderr,
        double_occupancy,
        double_occupancy_stderr,
        average_sign,
        average_order,
        micros_per_sweep: elapsed,
    }
}

/// Drive a CT-AUX sampler and block the sign-weighted observables.
fn measure_caux(
    point: &Point,
    path: DeterminantPath,
    thermalization: usize,
    measurement: usize,
) -> Estimate {
    let model = point.model();
    let k_parameter = 0.5 * point.interaction * point.beta;
    let mut sampler = CauxSampler::with_determinant_path(&model, k_parameter, 32, path)
        .expect("valid CT-AUX sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(CAUX_SEED);
    for _ in 0..thermalization {
        sampler.sweep(&mut rng);
    }
    let per_block = measurement / BLOCKS;
    let mut signs = Vec::with_capacity(BLOCKS);
    let mut densities = Vec::with_capacity(BLOCKS);
    let mut doubles = Vec::with_capacity(BLOCKS);
    let mut orders = Vec::with_capacity(BLOCKS);
    let start = Instant::now();
    for _ in 0..BLOCKS {
        let (mut sign_sum, mut density_sum, mut double_sum, mut order_sum) = (0.0, 0.0, 0.0, 0.0);
        for _ in 0..per_block {
            sampler.sweep(&mut rng);
            let sign = sampler.sign();
            // The CT-AUX Green's function uses the paper convention
            // `G(0^+) = 1 - <n>`.
            let density = 1.0
                - sampler
                    .green_function_grid(&[0.0])
                    .expect("CT-AUX Green's function")[0];
            sign_sum += sign;
            order_sum += sampler.order() as f64;
            density_sum += sign * density;
            // Eq. (86): `K - <k> = beta U (<D> - <n>)`, so the sampled
            // interaction energy already carries the double occupancy.
            double_sum += sign * (sampler.interaction_energy() / point.interaction + density);
        }
        signs.push(sign_sum / per_block as f64);
        orders.push(order_sum / per_block as f64);
        densities.push(density_sum / sign_sum);
        doubles.push(double_sum / sign_sum);
    }
    let elapsed = start.elapsed().as_secs_f64() * 1e6 / measurement as f64;
    let (density, density_stderr) = mean_and_stderr(&densities);
    let (double_occupancy, double_occupancy_stderr) = mean_and_stderr(&doubles);
    let (average_sign, _) = mean_and_stderr(&signs);
    let (average_order, _) = mean_and_stderr(&orders);
    Estimate {
        density,
        density_stderr,
        double_occupancy,
        double_occupancy_stderr,
        average_sign,
        average_order,
        micros_per_sweep: elapsed,
    }
}

/// Fold one value into a configuration digest (FNV-1a mixing followed by an
/// avalanche step, so a single flipped bit changes the digest everywhere).
fn mix(state: u64, value: u64) -> u64 {
    let mixed = state ^ value.wrapping_mul(0x100_0000_01b3);
    mixed.rotate_left(31).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// The digest's initial value.
const TRAJECTORY_SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// One solver's configuration, Green's function and update counters after a
/// fixed number of sweeps at a fixed seed.
struct PathOutcome {
    path: DeterminantPath,
    /// The final accepted configuration, as raw bit patterns.
    configuration: Vec<(u64, i8)>,
    /// A digest of *every* configuration the run visited: the order and all
    /// vertex bit patterns of each of the `BITWISE_SWEEPS` sweeps are folded
    /// in. The final configuration of a half-filled point is often empty, so a
    /// comparison of that alone would be vacuous; this digest makes the
    /// bit-for-bit claim cover the whole trajectory.
    trajectory: u64,
    green: Vec<f64>,
    max_order: usize,
    updates: u64,
    factorizations: u64,
    reference_fallbacks: u64,
    micros_per_sweep: f64,
}

const BITWISE_SEED: u64 = 0xFA57;
const BITWISE_THERMALIZATION: usize = 200;
const BITWISE_SWEEPS: usize = 300;

/// Run one CT-INT path and capture everything the comparison needs.
fn cti_path(point: &Point, path: DeterminantPath, taus: &[f64]) -> PathOutcome {
    let mut sampler =
        CtiSampler::with_determinant_path(point.model(), 32, path).expect("valid CT-INT sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(BITWISE_SEED);
    for _ in 0..BITWISE_THERMALIZATION {
        sampler.sweep(&mut rng);
    }
    let start = Instant::now();
    let mut max_order = sampler.order();
    let mut trajectory = mix(TRAJECTORY_SEED, sampler.order() as u64);
    for time in sampler.times() {
        trajectory = mix(trajectory, time.to_bits());
    }
    for _ in 0..BITWISE_SWEEPS {
        let order = sampler.sweep(&mut rng).order;
        max_order = max_order.max(order);
        trajectory = mix(trajectory, order as u64);
        for time in sampler.times() {
            trajectory = mix(trajectory, time.to_bits());
        }
    }
    let micros = start.elapsed().as_secs_f64() * 1e6 / BITWISE_SWEEPS as f64;
    let stats = sampler.update_stats();
    PathOutcome {
        path,
        configuration: sampler
            .times()
            .iter()
            .map(|time| (time.to_bits(), 0))
            .collect(),
        trajectory,
        green: sampler
            .green_function_grid(taus)
            .expect("CT-INT Green's function"),
        max_order,
        updates: stats.insertions + stats.removals + stats.moves,
        factorizations: stats.factorizations,
        reference_fallbacks: stats.reference_fallbacks,
        micros_per_sweep: micros,
    }
}

/// Run one CT-AUX path and capture everything the comparison needs.
fn caux_path(point: &Point, path: DeterminantPath, taus: &[f64]) -> PathOutcome {
    let model = point.model();
    let mut sampler =
        CauxSampler::with_determinant_path(&model, 0.5 * point.interaction * point.beta, 32, path)
            .expect("valid CT-AUX sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(BITWISE_SEED);
    for _ in 0..BITWISE_THERMALIZATION {
        sampler.sweep(&mut rng);
    }
    let start = Instant::now();
    let mut max_order = sampler.order();
    let mut trajectory = mix(TRAJECTORY_SEED, sampler.order() as u64);
    for vertex in sampler.vertices() {
        trajectory = mix(trajectory, vertex.time.to_bits());
        trajectory = mix(trajectory, vertex.spin as u64);
    }
    for _ in 0..BITWISE_SWEEPS {
        let order = sampler.sweep(&mut rng).order;
        max_order = max_order.max(order);
        trajectory = mix(trajectory, order as u64);
        for vertex in sampler.vertices() {
            trajectory = mix(trajectory, vertex.time.to_bits());
            trajectory = mix(trajectory, vertex.spin as u64);
        }
    }
    let micros = start.elapsed().as_secs_f64() * 1e6 / BITWISE_SWEEPS as f64;
    let stats = sampler.update_stats();
    PathOutcome {
        path,
        configuration: sampler
            .vertices()
            .iter()
            .map(|vertex| (vertex.time.to_bits(), vertex.spin))
            .collect(),
        trajectory,
        green: sampler
            .green_function_grid(taus)
            .expect("CT-AUX Green's function"),
        max_order,
        updates: stats.insertions + stats.removals + stats.moves + stats.spin_flips,
        factorizations: stats.factorizations,
        reference_fallbacks: stats.reference_fallbacks,
        micros_per_sweep: micros,
    }
}

/// Compare the fast and reference outcomes for one solver on one point, and
/// return the largest `|dG|` seen.
fn assert_paths_agree(
    solver: &str,
    point: &Point,
    fast: &PathOutcome,
    reference: &PathOutcome,
    tolerance: f64,
) -> f64 {
    assert!(fast.path.is_cached());
    assert!(!reference.path.is_cached());
    eprintln!(
        "  {solver} {:?}: order = {} (max {}), {:.1} us/sweep, updates = {}, \
         factorizations = {}",
        fast.path,
        fast.configuration.len(),
        fast.max_order,
        fast.micros_per_sweep,
        fast.updates,
        fast.factorizations
    );
    eprintln!(
        "  {solver} {:?}: order = {}, {:.1} us/sweep",
        reference.path,
        reference.configuration.len(),
        reference.micros_per_sweep
    );
    assert!(
        fast.max_order >= 3,
        "{}: {solver} never exceeded order 2, so the fast path was not exercised",
        point.label
    );
    assert!(
        fast.factorizations * 4 <= fast.updates,
        "{}: {solver} fast path factorized {} times for {} updates",
        point.label,
        fast.factorizations,
        fast.updates
    );
    assert_eq!(
        fast.reference_fallbacks, 0,
        "{}: {solver} fast path fell back to the reference",
        point.label
    );
    assert_eq!(
        fast.trajectory, reference.trajectory,
        "{}: {solver} trajectories differ ({:#018x} vs {:#018x})",
        point.label, fast.trajectory, reference.trajectory
    );
    assert_eq!(
        fast.configuration.len(),
        reference.configuration.len(),
        "{}: {solver} orders differ",
        point.label
    );
    for (index, (fast_vertex, reference_vertex)) in fast
        .configuration
        .iter()
        .zip(&reference.configuration)
        .enumerate()
    {
        assert_eq!(
            fast_vertex, reference_vertex,
            "{}: {solver} vertex[{index}] is not bitwise identical \
             ({:#x}, {}) vs ({:#x}, {})",
            point.label, fast_vertex.0, fast_vertex.1, reference_vertex.0, reference_vertex.1
        );
    }
    let green_delta = max_abs_difference(&fast.green, &reference.green);
    eprintln!(
        "  {solver}: {} sweeps of trajectory bitwise identical (digest {:#018x}), final \
         configuration {} vertices, max |dG| = {green_delta:.2e}",
        BITWISE_SWEEPS,
        fast.trajectory,
        fast.configuration.len()
    );
    assert!(
        green_delta < tolerance,
        "{}: {solver} Green's function differs by {green_delta:.2e}",
        point.label
    );
    green_delta
}

/// Run the bitwise comparison for one family of points.
fn bitwise_family(name: &str, points: Vec<Point>) -> f64 {
    let mut worst = 0.0f64;
    for point in points {
        let taus: Vec<f64> = (0..16)
            .map(|index| (index as f64 + 0.5) * point.beta / 16.0)
            .collect();
        eprintln!("{name} / {} ({} orbitals)", point.label, point.orbitals());
        for solver in ["CT-INT", "CT-AUX"] {
            let fast = match solver {
                "CT-INT" => cti_path(&point, DeterminantPath::Cached, &taus),
                _ => caux_path(&point, DeterminantPath::Cached, &taus),
            };
            let reference = match solver {
                "CT-INT" => cti_path(&point, DeterminantPath::Recompute, &taus),
                _ => caux_path(&point, DeterminantPath::Recompute, &taus),
            };
            worst = worst.max(assert_paths_agree(solver, &point, &fast, &reference, 1e-10));
        }
    }
    worst
}

/// The fast path must accept the *same* configuration as the reference path at
/// scale, for both solvers, in both parameter families.
#[test]
fn fast_path_matches_reference_bitwise_at_scale() {
    let half_filled = bitwise_family("half-filled", scale_points());
    let large_order = bitwise_family("large-order", high_order_points());
    eprintln!(
        "worst |dG| over both families: half-filled {half_filled:.2e}, \
         large-order {large_order:.2e}"
    );
}

/// Density, double occupancy and wall clock at the three scales, checked
/// against exact diagonalization of the same bath.
#[test]
fn density_and_double_occupancy_match_ed_at_scale() {
    let mut worst_z = 0.0f64;
    for point in scale_points() {
        let reference = point.reference();
        eprintln!(
            "{} ({} orbitals): ED n = {:.6}, D = {:.6}",
            point.label,
            point.orbitals(),
            reference.0,
            reference.1
        );
        let cti = measure_ctint(&point, DeterminantPath::Cached, 1_000, 100_000);
        worst_z = worst_z.max(cti.assert_matches("CT-INT", reference));
        let aux = measure_caux(&point, DeterminantPath::Cached, 1_000, 100_000);
        worst_z = worst_z.max(aux.assert_matches("CT-AUX", reference));
        // The two solvers are independent algorithms, so their agreement is a
        // cross-check that does not route through the ED reference.
        eprintln!(
            "  CT-INT vs CT-AUX: |z| = {:.2} on the density; {:.1} us/sweep combined",
            cti.cross_z(&aux),
            cti.micros_per_sweep + aux.micros_per_sweep
        );
    }
    eprintln!("half-filled worst |z| against ED: {worst_z:.2}");
}

/// The large-order family gets the same statistical treatment: the fast path is
/// what a production run uses, so its observables must be right there too.
#[test]
fn large_order_points_match_ed_at_scale() {
    let mut worst_z = 0.0f64;
    for point in high_order_points() {
        let reference = point.reference();
        eprintln!(
            "{} ({} orbitals): ED n = {:.6}, D = {:.6}",
            point.label,
            point.orbitals(),
            reference.0,
            reference.1
        );
        let cti = measure_ctint(&point, DeterminantPath::Cached, 1_000, 100_000);
        worst_z = worst_z.max(cti.assert_matches("CT-INT", reference));
        let aux = measure_caux(&point, DeterminantPath::Cached, 1_000, 100_000);
        worst_z = worst_z.max(aux.assert_matches("CT-AUX", reference));
        eprintln!(
            "  CT-INT vs CT-AUX: |z| = {:.2} on the density; {:.1} us/sweep combined",
            cti.cross_z(&aux),
            cti.micros_per_sweep + aux.micros_per_sweep
        );
    }
    eprintln!("large-order worst |z| against ED: {worst_z:.2}");
}

/// `G0(tau)` of a star bath, computed here from the single-particle problem so
/// the general solver can be driven by a bath that never passes through
/// `SiamModel`'s own `Hybridization` implementation.
struct StarBath {
    beta: f64,
    slices: usize,
    eigenvalues: Vec<f64>,
    weights: Vec<f64>,
}

impl StarBath {
    fn new(beta: f64, slices: usize, impurity_energy: f64, bath: &[(f64, f64)]) -> Self {
        let size = 1 + bath.len();
        let mut single_particle = DMatrix::<f64>::zeros(size, size);
        single_particle[(0, 0)] = impurity_energy;
        for (index, &(energy, coupling)) in bath.iter().enumerate() {
            single_particle[(0, index + 1)] = coupling;
            single_particle[(index + 1, 0)] = coupling;
            single_particle[(index + 1, index + 1)] = energy;
        }
        let eigen = SymmetricEigen::new(single_particle);
        let eigenvalues = eigen.eigenvalues.iter().copied().collect();
        let weights = (0..size)
            .map(|level| eigen.eigenvectors[(0, level)].powi(2))
            .collect();
        Self {
            beta,
            slices,
            eigenvalues,
            weights,
        }
    }
}

impl Hybridization for StarBath {
    fn beta(&self) -> f64 {
        self.beta
    }

    fn slices(&self) -> usize {
        self.slices
    }

    fn green_function(&self, tau: f64) -> f64 {
        let shifts = (tau / self.beta).floor() as i64;
        let time = tau.rem_euclid(self.beta);
        let sign = if shifts.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        if time.abs() < 1e-12 {
            return sign
                * self
                    .eigenvalues
                    .iter()
                    .zip(&self.weights)
                    .map(|(&energy, &weight)| weight * fermi(energy, self.beta))
                    .sum::<f64>();
        }
        sign * -self
            .eigenvalues
            .iter()
            .zip(&self.weights)
            .map(|(&energy, &weight)| {
                weight * (-time * energy).exp() * (1.0 - fermi(energy, self.beta))
            })
            .sum::<f64>()
    }
}

/// Drive a [`CtiGeneral`] sampler and block the sign-weighted observables.
fn measure_general<H: Hybridization>(
    bath: H,
    interaction: f64,
    thermalization: usize,
    measurement: usize,
) -> Estimate {
    let mut sampler = CtiGeneral::new(bath, interaction, 32).expect("valid general sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(CTINT_SEED);
    for _ in 0..thermalization {
        sampler.sweep(&mut rng);
    }
    let per_block = measurement / BLOCKS;
    let mut signs = Vec::with_capacity(BLOCKS);
    let mut densities = Vec::with_capacity(BLOCKS);
    let mut doubles = Vec::with_capacity(BLOCKS);
    let mut orders = Vec::with_capacity(BLOCKS);
    let start = Instant::now();
    for _ in 0..BLOCKS {
        let (mut sign_sum, mut density_sum, mut double_sum, mut order_sum) = (0.0, 0.0, 0.0, 0.0);
        for _ in 0..per_block {
            sampler.sweep(&mut rng);
            let sign = sampler.sign();
            sign_sum += sign;
            order_sum += sampler.order() as f64;
            density_sum += sign * sampler.density().expect("general CT-INT density");
            double_sum += -sign * sampler.double_occupancy();
        }
        signs.push(sign_sum / per_block as f64);
        orders.push(order_sum / per_block as f64);
        densities.push(density_sum / sign_sum);
        doubles.push(double_sum / sign_sum);
    }
    let elapsed = start.elapsed().as_secs_f64() * 1e6 / measurement as f64;
    let (density, density_stderr) = mean_and_stderr(&densities);
    let (double_occupancy, double_occupancy_stderr) = mean_and_stderr(&doubles);
    let (average_sign, _) = mean_and_stderr(&signs);
    let (average_order, _) = mean_and_stderr(&orders);
    Estimate {
        density,
        density_stderr,
        double_occupancy,
        double_occupancy_stderr,
        average_sign,
        average_order,
        micros_per_sweep: elapsed,
    }
}

/// The general hybridization solver must reproduce the discrete-bath sampler,
/// whether it is handed the model object, an independent `impl Hybridization`,
/// or a closure bath wrapping that same `G0`.
#[test]
fn general_hybridization_matches_the_discrete_bath_at_scale() {
    const THERMALIZATION: usize = 1_000;
    const MEASUREMENT: usize = 100_000;
    let mut worst_z = 0.0f64;
    let mut cases = scale_points();
    cases.extend(high_order_points());

    for point in cases {
        let reference = point.reference();
        eprintln!(
            "{} ({} orbitals): ED n = {:.6}, D = {:.6}",
            point.label,
            point.orbitals(),
            reference.0,
            reference.1
        );
        let discrete = measure_ctint(&point, DeterminantPath::Cached, THERMALIZATION, MEASUREMENT);
        eprintln!(
            "  discrete CT-INT: n = {:.5}({:.5}), D = {:.5}({:.5}), <sign> = {:.3}, \
             <k> = {:.2}, {:.1} us/sweep",
            discrete.density,
            discrete.density_stderr,
            discrete.double_occupancy,
            discrete.double_occupancy_stderr,
            discrete.average_sign,
            discrete.average_order,
            discrete.micros_per_sweep
        );

        // The test-local bath must describe the same `G0` as the model before
        // it can serve as an independent reference.
        let star = StarBath::new(point.beta, 1024, point.impurity_energy, &point.bath);
        let model = point.model();
        let taus: Vec<f64> = (0..16)
            .map(|index| (index as f64 + 0.5) * point.beta / 16.0)
            .collect();
        let local: Vec<f64> = taus.iter().map(|&tau| star.green_function(tau)).collect();
        let from_model: Vec<f64> = taus
            .iter()
            .map(|&tau| SiamModel::green_function(&model, tau))
            .collect();
        let g0_delta = max_abs_difference(&local, &from_model);
        eprintln!("  test-local G0 vs SiamModel G0: max |dG0| = {g0_delta:.2e}");
        assert!(
            g0_delta < 1e-12,
            "{}: test-local G0 differs from the model by {g0_delta:.2e}",
            point.label
        );

        // 1. `from_siam` must build the same sampler, configuration included.
        let mut general = CtiGeneral::from_siam(point.model(), 32).expect("general from_siam");
        let mut sampler = CtiSampler::new(point.model(), 32).expect("discrete CT-INT sampler");
        let mut general_rng = Xoshiro256PlusPlus::seed_from_u64(0x1234);
        let mut sampler_rng = Xoshiro256PlusPlus::seed_from_u64(0x1234);
        for _ in 0..BITWISE_SWEEPS {
            general.sweep(&mut general_rng);
            sampler.sweep(&mut sampler_rng);
        }
        assert_eq!(
            general.order(),
            sampler.order(),
            "{}: from_siam order differs",
            point.label
        );
        for (index, (&general_time, &model_time)) in
            general.times().iter().zip(sampler.times()).enumerate()
        {
            assert_eq!(
                general_time.to_bits(),
                model_time.to_bits(),
                "{}: from_siam time[{index}] is not bitwise identical",
                point.label
            );
        }
        eprintln!(
            "  from_siam: {} times bitwise identical to the discrete sampler",
            general.order()
        );

        // 2. The three bath representations must each reproduce the statistics.
        let from_siam = measure_general(
            point.model(),
            point.interaction,
            THERMALIZATION,
            MEASUREMENT,
        );
        worst_z = worst_z.max(from_siam.assert_matches("general/SiamModel", reference));
        let from_local = measure_general(star, point.interaction, THERMALIZATION, MEASUREMENT);
        worst_z = worst_z.max(from_local.assert_matches("general/impl Hybridization", reference));

        // The closure wraps a pre-built `StarBath` so the wall clock measures
        // the solver rather than re-diagonalizing the bath per `G0` value.
        let closure_star = StarBath::new(point.beta, 1024, point.impurity_energy, &point.bath);
        let closure = ClosureBath::new(point.beta, 1024, move |tau: f64| {
            closure_star.green_function(tau)
        })
        .expect("valid closure bath");
        let from_closure = measure_general(closure, point.interaction, THERMALIZATION, MEASUREMENT);
        worst_z = worst_z.max(from_closure.assert_matches("general/ClosureBath", reference));
    }
    eprintln!("worst |z| of the general solver against ED: {worst_z:.2}");
}
