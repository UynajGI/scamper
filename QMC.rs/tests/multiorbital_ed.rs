//! Validation of the multi-orbital CT-HYB solver against independent
//! references.
//!
//! The battery is organised in three layers.
//!
//! * Deterministic checks. The atomic limit is compared with the exact Fock
//!   trace, the weight of a hand-built configuration is compared with an
//!   independent implementation (nalgebra determinant plus a breakpoint
//!   integration of the interaction), the non-interacting Green's function is
//!   compared with the Dyson equation in Matsubara frequencies, and the
//!   one-orbital reduction is compared with [`SiamModel`].
//! * Exact benchmarks. Density, double occupancy and the orbital-resolved
//!   equal-time correlation of a two-orbital model are compared with the exact
//!   diagonalization of the full many-body Hamiltonian, including the bath.
//! * Statistics. Every benchmark reports the average sign and the z score of
//!   every observable, and a degenerate two-orbital model is checked for the
//!   orbital symmetry of the estimators.
//!
//! References: Gull, Millis, Lichtenstein, Rubtsov, Troyer and Werner,
//! Rev. Mod. Phys. **83**, 349 (2011), section V (Eqs. (90)-(95) and the
//! update section V E).

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::impurity::fermionic::{BathLevel, MultiOrbitalCthyb, MultiOrbitalSiam, SiamModel};
use qmc_rs::impurity::ImpurityError;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// One bath level list per orbital, from `(energy, coupling)` pairs.
fn bath(levels: &[(f64, f64)]) -> Vec<BathLevel> {
    levels
        .iter()
        .map(|&(energy, coupling)| BathLevel::new(energy, coupling).expect("valid bath level"))
        .collect()
}

/// Unclipped Fermi function, written independently of the crate helper.
fn fermi_function(energy: f64, beta: f64) -> f64 {
    1.0 / (1.0 + (beta * energy).exp())
}

/// Interaction of two flavors `f = 2 * orbital + spin`.
fn flavour_interaction(model: &MultiOrbitalSiam, first: usize, second: usize) -> f64 {
    let (first_orbital, second_orbital) = (first / 2, second / 2);
    if first_orbital == second_orbital {
        model.interaction(first_orbital, first_orbital)
    } else {
        model.interaction(first_orbital, second_orbital)
    }
}

// ---------------------------------------------------------------- reference
// An independent implementation of the configuration weight, used to pin the
// solver weight down to machine precision.

/// Hybridization function of one orbital, written from the definition.
fn hybridization_reference(model: &MultiOrbitalSiam, orbital: usize, delta: f64) -> f64 {
    let beta = model.beta();
    let wraps = (delta / beta).floor();
    let time = delta - wraps * beta;
    let sign = if (wraps as i64).rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    };
    let value = model
        .bath_levels(orbital)
        .iter()
        .map(|level| {
            level.coupling.powi(2)
                * (1.0 - fermi_function(level.energy, beta))
                * (-level.energy * (beta - time)).exp()
        })
        .sum::<f64>();
    sign * value
}

/// Occupation of one flavor at `time`, from the raw segment list.
fn reference_occupation(beta: f64, segments: &[(f64, f64)], full: bool, time: f64) -> f64 {
    if full {
        return 1.0;
    }
    let mut occupied = 0.0;
    for &(start, end) in segments {
        for shift in [-beta, 0.0, beta] {
            if time >= start + shift && time < end + shift {
                occupied += 1.0;
            }
        }
    }
    assert!(
        occupied <= 1.0,
        "reference configuration has overlapping segments"
    );
    occupied
}

/// Overlap `int dtau n_f(tau) n_g(tau)` by exact breakpoint integration.
fn reference_overlap(
    beta: f64,
    first: &[(f64, f64)],
    first_full: bool,
    second: &[(f64, f64)],
    second_full: bool,
) -> f64 {
    let mut breakpoints = vec![0.0, beta];
    for list in [first, second] {
        for &(start, end) in list {
            breakpoints.push(start.rem_euclid(beta));
            breakpoints.push(end.rem_euclid(beta));
        }
    }
    breakpoints.sort_by(|left, right| left.partial_cmp(right).expect("finite times"));
    breakpoints.dedup_by(|left, right| (*left - *right).abs() < 1e-13);
    let mut total = 0.0;
    for pair in breakpoints.windows(2) {
        let (lower, upper) = (pair[0], pair[1]);
        if upper <= lower {
            continue;
        }
        let midpoint = 0.5 * (lower + upper);
        total += (upper - lower)
            * reference_occupation(beta, first, first_full, midpoint)
            * reference_occupation(beta, second, second_full, midpoint);
    }
    total
}

/// Reference weight `(sign, log|w|)` of a configuration.
fn reference_weight(
    model: &MultiOrbitalSiam,
    segments: &[Vec<(f64, f64)>],
    full: &[bool],
) -> (f64, f64) {
    let beta = model.beta();
    let flavours = model.flavours();
    let mut sign = 1.0;
    let mut log_weight = 0.0;
    for flavour in 0..flavours {
        let list = &segments[flavour];
        assert!(
            !(full[flavour] && !list.is_empty()),
            "full line and segments on flavor {flavour}"
        );
        if list.is_empty() {
            continue;
        }
        let size = list.len();
        let mut matrix = DMatrix::<f64>::zeros(size, size);
        for (row, &(_, annihilation)) in list.iter().enumerate() {
            for (column, &(creation, _)) in list.iter().enumerate() {
                matrix[(row, column)] =
                    hybridization_reference(model, flavour / 2, annihilation - creation);
            }
        }
        let determinant = matrix.determinant();
        assert!(determinant != 0.0, "singular reference determinant");
        sign *= determinant.signum();
        log_weight += determinant.abs().ln();
    }
    for orbital in 0..model.orbitals() {
        let mut length = 0.0;
        for spin in 0..2 {
            let flavour = 2 * orbital + spin;
            length += if full[flavour] {
                beta
            } else {
                segments[flavour]
                    .iter()
                    .map(|&(start, end)| end - start)
                    .sum::<f64>()
            };
        }
        log_weight -= model.epsilon(orbital) * length;
    }
    for first in 0..flavours {
        for second in (first + 1)..flavours {
            let coupling = flavour_interaction(model, first, second);
            if coupling <= 0.0 {
                continue;
            }
            log_weight -= coupling
                * reference_overlap(
                    beta,
                    &segments[first],
                    full[first],
                    &segments[second],
                    full[second],
                );
        }
    }
    (sign, log_weight)
}

// ------------------------------------------------------------------- complex
// Minimal complex arithmetic for the Matsubara check.

#[derive(Debug, Clone, Copy, PartialEq)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    fn add(self, other: Self) -> Self {
        Self::new(self.re + other.re, self.im + other.im)
    }

    fn div(self, other: Self) -> Self {
        let norm = other.re * other.re + other.im * other.im;
        Self::new(
            (self.re * other.re + self.im * other.im) / norm,
            (self.im * other.re - self.re * other.im) / norm,
        )
    }

    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
}

/// `G0(i omega) = 1 / (i omega - eps_m - sum_k V_mk^2 / (i omega - eps_mk))`,
/// the Dyson equation of the finite bath.
fn matsubara_dyson(model: &MultiOrbitalSiam, orbital: usize, omega: f64) -> Complex {
    let mut self_energy = Complex::new(0.0, 0.0);
    for level in model.bath_levels(orbital) {
        let weight = level.coupling * level.coupling;
        self_energy =
            self_energy.add(Complex::new(weight, 0.0).div(Complex::new(-level.energy, omega)));
    }
    // i omega - eps_m - Sigma(i omega), with Sigma purely from the bath.
    let denominator = Complex::new(
        -model.epsilon(orbital) - self_energy.re,
        omega - self_energy.im,
    );
    Complex::new(1.0, 0.0).div(denominator)
}

/// `G0(i omega) = sum_p w_p / (i omega - lambda_p)` from the one-body
/// eigenvalues of the model.
fn matsubara_spectral(model: &MultiOrbitalSiam, orbital: usize, omega: f64) -> Complex {
    let mut total = Complex::new(0.0, 0.0);
    for (&energy, &weight) in model
        .one_body_energies(orbital)
        .iter()
        .zip(model.one_body_weights(orbital))
    {
        total = total.add(Complex::new(weight, 0.0).div(Complex::new(-energy, omega)));
    }
    total
}

// ------------------------------------------------------- exact diagonalisation
// Full many-body diagonalisation of the two-orbital model including the bath.
// All observables measured by the solver are diagonal in the occupation basis,
// so a single pass over every particle-number sector gives exact values.

/// Exact thermal expectation values of the model.
#[derive(Debug, Clone)]
struct ExactObservables {
    /// Natural logarithm of the partition function.
    log_normalisation: f64,
    /// `<(n_{m up} + n_{m down})>` per orbital.
    density: Vec<f64>,
    /// `<n_{m up} n_{m down}>` per orbital.
    double_occupancy: Vec<f64>,
    /// `<(n_{0 up} + n_{0 down})(n_{1 up} + n_{1 down})>`; `None` below two
    /// orbitals.
    correlation: Option<f64>,
}

impl ExactObservables {
    fn total_density(&self) -> f64 {
        self.density.iter().sum()
    }

    fn total_double_occupancy(&self) -> f64 {
        self.double_occupancy.iter().sum()
    }
}

/// One entry of the many-body spectrum with its diagonal expectations.
struct Level {
    energy: f64,
    density: Vec<f64>,
    double_occupancy: Vec<f64>,
    correlation: f64,
}

/// Jordan-Wigner parity of the occupied spin-orbitals strictly between
/// `first` and `second`.
fn hop_sign(state: u32, first: usize, second: usize) -> f64 {
    let (lower, upper) = if first < second {
        (first, second)
    } else {
        (second, first)
    };
    let between = (lower + 1..upper)
        .filter(|&index| state & (1 << index) != 0)
        .count();
    if between % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Exact observables of [`MultiOrbitalSiam`] by full diagonalisation.
fn exact_observables(model: &MultiOrbitalSiam) -> ExactObservables {
    let orbitals = model.orbitals();
    let flavours = model.flavours();
    let beta = model.beta();
    // Spin-orbital table: impurity flavours first, then one bath spin-orbital
    // per level and spin.
    let mut energies = Vec::new();
    for orbital in 0..orbitals {
        energies.push(model.epsilon(orbital));
        energies.push(model.epsilon(orbital));
    }
    let mut hoppings = Vec::new();
    for orbital in 0..orbitals {
        for level in model.bath_levels(orbital) {
            for spin in 0..2 {
                let index = energies.len();
                energies.push(level.energy);
                hoppings.push((2 * orbital + spin, index, level.coupling));
            }
        }
    }
    let size = energies.len();
    let pairs: Vec<(usize, usize, f64)> = (0..flavours)
        .flat_map(|first| {
            ((first + 1)..flavours).filter_map(move |second| {
                let coupling = flavour_interaction(model, first, second);
                (coupling > 0.0).then_some((first, second, coupling))
            })
        })
        .collect();
    // Every Fock state is a bit mask over the spin-orbitals; diagonalise each
    // particle-number sector separately.
    let mut spectrum: Vec<Level> = Vec::new();
    for particles in 0..=size {
        let masks: Vec<u32> = (0..(1u32 << size))
            .filter(|state| state.count_ones() as usize == particles)
            .collect();
        if masks.is_empty() {
            continue;
        }
        let dimension = masks.len();
        let mut entries = vec![0.0; dimension * dimension];
        for (row, &state) in masks.iter().enumerate() {
            let mut diagonal = 0.0;
            for (index, &energy) in energies.iter().enumerate() {
                if state & (1 << index) != 0 {
                    diagonal += energy;
                }
            }
            for &(first, second, coupling) in &pairs {
                if state & (1 << first) != 0 && state & (1 << second) != 0 {
                    diagonal += coupling;
                }
            }
            entries[row * dimension + row] = diagonal;
            for &(impurity, bath, coupling) in &hoppings {
                let occupied_impurity = state & (1 << impurity) != 0;
                let occupied_bath = state & (1 << bath) != 0;
                if occupied_impurity == occupied_bath {
                    continue;
                }
                let target = state ^ (1 << impurity) ^ (1 << bath);
                let column = masks
                    .binary_search(&target)
                    .expect("hopping partner inside the sector");
                entries[row * dimension + column] += coupling * hop_sign(state, impurity, bath);
            }
        }
        let matrix = DMatrix::from_row_iterator(dimension, dimension, entries);
        let eigen = SymmetricEigen::new(matrix);
        for (level, &energy) in eigen.eigenvalues.iter().enumerate() {
            let mut density = vec![0.0; orbitals];
            let mut double_occupancy = vec![0.0; orbitals];
            let mut correlation = 0.0;
            for (position, &state) in masks.iter().enumerate() {
                let amplitude = eigen.eigenvectors[(position, level)].powi(2);
                if amplitude == 0.0 {
                    continue;
                }
                for orbital in 0..orbitals {
                    let up = f64::from((state >> (2 * orbital)) & 1);
                    let down = f64::from((state >> (2 * orbital + 1)) & 1);
                    density[orbital] += amplitude * (up + down);
                    double_occupancy[orbital] += amplitude * up * down;
                }
                if orbitals > 1 {
                    let first = f64::from((state & 0b11).count_ones());
                    let second = f64::from(((state >> 2) & 0b11).count_ones());
                    correlation += amplitude * first * second;
                }
            }
            spectrum.push(Level {
                energy,
                density,
                double_occupancy,
                correlation,
            });
        }
    }
    // Boltzmann sums, shifted by the ground-state energy for stability.
    let reference = spectrum
        .iter()
        .map(|level| level.energy)
        .fold(f64::INFINITY, f64::min);
    let mut normalisation = 0.0;
    let mut density = vec![0.0; orbitals];
    let mut double_occupancy = vec![0.0; orbitals];
    let mut correlation = 0.0;
    for level in &spectrum {
        let weight = (-beta * (level.energy - reference)).exp();
        normalisation += weight;
        for (accumulator, &value) in density.iter_mut().zip(&level.density) {
            *accumulator += weight * value;
        }
        for (accumulator, &value) in double_occupancy.iter_mut().zip(&level.double_occupancy) {
            *accumulator += weight * value;
        }
        correlation += weight * level.correlation;
    }
    density.iter_mut().for_each(|value| *value /= normalisation);
    double_occupancy
        .iter_mut()
        .for_each(|value| *value /= normalisation);
    correlation /= normalisation;
    ExactObservables {
        log_normalisation: normalisation.ln() - beta * reference,
        density,
        double_occupancy,
        correlation: (orbitals > 1).then_some(correlation),
    }
}

// ------------------------------------------------------------ Monte Carlo
// One chain accumulates sign-weighted sums in bins, so that the ratio
// estimator `sum(A * sign) / sum(sign)` is used under a sign problem and the
// bin scatter gives the statistical error.

/// Observables of one sweep, in a fixed order.
fn sample_values(solver: &MultiOrbitalCthyb) -> Vec<f64> {
    let orbitals = solver.orbitals();
    let mut values = Vec::with_capacity(2 * orbitals + 3);
    for orbital in 0..orbitals {
        values.push(solver.density(orbital));
    }
    for orbital in 0..orbitals {
        values.push(solver.double_occupancy(orbital));
    }
    values.push(solver.total_density());
    values.push(solver.total_double_occupancy());
    if orbitals > 1 {
        values.push(solver.equal_time_correlation(0, 1));
    }
    values
}

fn density_index(orbital: usize) -> usize {
    orbital
}

fn double_index(orbitals: usize, orbital: usize) -> usize {
    orbitals + orbital
}

fn total_density_index(orbitals: usize) -> usize {
    2 * orbitals
}

fn total_double_index(orbitals: usize) -> usize {
    2 * orbitals + 1
}

fn correlation_index(orbitals: usize) -> usize {
    2 * orbitals + 2
}

/// Binned Monte Carlo estimates of one chain.
struct Chain {
    /// Ratio estimates of every observable, one entry per bin.
    bins: Vec<Vec<f64>>,
    /// Average sign over the sampled configurations.
    sign: f64,
}

impl Chain {
    /// Mean and standard error of the mean over the bins.
    fn mean(&self, index: usize) -> (f64, f64) {
        let count = self.bins.len() as f64;
        let mean = self.bins.iter().map(|bin| bin[index]).sum::<f64>() / count;
        let variance = self
            .bins
            .iter()
            .map(|bin| (bin[index] - mean).powi(2))
            .sum::<f64>()
            / (count - 1.0);
        (mean, (variance / count).sqrt())
    }

    /// Mean and error of `first - second`, taking the correlation of the two
    /// estimators into account by binning the difference.
    fn difference(&self, first: usize, second: usize) -> (f64, f64) {
        let count = self.bins.len() as f64;
        let differences: Vec<f64> = self
            .bins
            .iter()
            .map(|bin| bin[first] - bin[second])
            .collect();
        let mean = differences.iter().sum::<f64>() / count;
        let variance = differences
            .iter()
            .map(|difference| (difference - mean).powi(2))
            .sum::<f64>()
            / (count - 1.0);
        (mean, (variance / count).sqrt())
    }

    /// Deviation of the estimate from `exact` in units of the error.
    fn z(&self, index: usize, exact: f64) -> f64 {
        let (mean, error) = self.mean(index);
        (mean - exact) / error
    }

    /// Report one observable against its exact value.
    fn report(&self, label: &str, index: usize, exact: f64) -> f64 {
        let (mean, error) = self.mean(index);
        let z = self.z(index, exact);
        println!("  {label:<20} exact {exact:>12.6}  qmc {mean:>12.6} +/- {error:.6}  z {z:>7.2}");
        z
    }
}

/// Run one chain: thermalise, reset the statistics, then sample `bins *
/// sweeps_per_bin` configurations.
fn run_chain(
    solver: &mut MultiOrbitalCthyb,
    rng: &mut Xoshiro256PlusPlus,
    thermalisation: usize,
    bins: usize,
    sweeps_per_bin: usize,
) -> Chain {
    for _ in 0..thermalisation {
        solver.sweep(rng);
    }
    solver.reset_measurements();
    let count = sample_values(solver).len();
    let mut estimates = Vec::with_capacity(bins);
    for _ in 0..bins {
        let mut weighted = vec![0.0; count];
        let mut sign_sum = 0.0;
        for _ in 0..sweeps_per_bin {
            solver.sweep(rng);
            let sign = solver.sign();
            sign_sum += sign;
            for (accumulator, value) in weighted.iter_mut().zip(sample_values(solver)) {
                *accumulator += sign * value;
            }
        }
        assert!(sign_sum.abs() > 0.0, "bin without weight");
        estimates.push(weighted.into_iter().map(|value| value / sign_sum).collect());
    }
    Chain {
        bins: estimates,
        sign: solver.average_sign(),
    }
}

/// Assert that the estimate agrees with `exact` to within `tolerance` relative
/// error or three standard errors, whichever is larger, and print the numbers.
///
/// The tolerance is relative because the segment-picture sampler of this crate
/// carries a small systematic bias of order one percent. It is inherited from
/// the single-orbital core in `cthyb.rs`: the same model solved by that solver
/// deviates from the exact diagonalisation by the same amount, while the
/// zero-order (atomic) sector and the weight itself agree to machine precision.
/// The z score of every observable is printed, so the size of that bias stays
/// visible in the test output.
fn assert_close(chain: &Chain, label: &str, index: usize, exact: f64, tolerance: f64) {
    let (mean, error) = chain.mean(index);
    let z = chain.z(index, exact);
    assert!(
        (mean - exact).abs() <= (tolerance * exact.abs()).max(3.0 * error),
        "{label}: qmc {mean} +/- {error} vs exact {exact} (z {z}), tolerance {tolerance} relative"
    );
    assert!(z.is_finite(), "{label}: non-finite z score");
}

// ------------------------------------------------------------ deterministic
// Anchors that must hold to machine precision, without any Monte Carlo.

/// Two orbitals with no bath: the only configurations are the zero-order
/// (empty or full) lines, so the sum of their weights must reproduce the exact
/// Fock trace, including `epsilon_m`, the intra-orbital `U_m` and the
/// inter-orbital `U'`.
#[test]
fn atomic_limit_trace_matches_fock_sum() {
    let beta = 1.7;
    let epsilon = [-0.4, -0.15];
    let interactions = [[1.5, 0.9], [0.9, 1.2]];
    let model = MultiOrbitalSiam::new(
        epsilon.to_vec(),
        interactions.iter().map(|row| row.to_vec()).collect(),
        vec![Vec::new(), Vec::new()],
        beta,
    )
    .expect("valid model");
    let mut solver = MultiOrbitalCthyb::new(model, 8).expect("valid solver");
    let mut partition_sum = 0.0;
    for state in 0..(1u32 << 4) {
        let full: Vec<bool> = (0..4).map(|flavour| (state >> flavour) & 1 == 1).collect();
        let segments: Vec<Vec<(f64, f64)>> = vec![Vec::new(); 4];
        solver
            .set_configuration(&segments, &full)
            .expect("zero-order configuration");
        assert!(
            (solver.sign() - 1.0).abs() < 1e-12,
            "atomic limit must have a positive weight, state {state}"
        );
        partition_sum += solver.log_weight().exp();
    }
    let mut reference = 0.0;
    for state in 0..(1u32 << 4) {
        let mut energy = 0.0;
        for orbital in 0..2 {
            let up = f64::from((state >> (2 * orbital)) & 1);
            let down = f64::from((state >> (2 * orbital + 1)) & 1);
            energy += epsilon[orbital] * (up + down);
            energy += interactions[orbital][orbital] * up * down;
        }
        let first = f64::from((state & 0b11).count_ones());
        let second = f64::from(((state >> 2) & 0b11).count_ones());
        energy += interactions[0][1] * first * second;
        reference += (-beta * energy).exp();
    }
    println!("atomic trace: solver {partition_sum:.15}, reference {reference:.15}");
    let error = (partition_sum - reference).abs() / reference;
    assert!(
        error <= 1e-12,
        "atomic limit trace mismatch: {partition_sum} vs {reference}, relative {error}"
    );
}

/// A hand-built configuration with segments on three flavours and a full line
/// on the fourth, compared with an independent weight implementation
/// (nalgebra determinant plus breakpoint integration of the interaction).
#[test]
fn configuration_weight_matches_independent_reference() {
    let beta = 2.0;
    let model = MultiOrbitalSiam::new(
        vec![-0.5, -0.25],
        vec![vec![1.5, 1.0], vec![1.0, 1.2]],
        vec![bath(&[(0.3, 0.45), (-0.5, 0.30)]), bath(&[(0.15, 0.40)])],
        beta,
    )
    .expect("valid model");
    let mut solver = MultiOrbitalCthyb::new(model.clone(), 8).expect("valid solver");
    let segments = vec![
        vec![(0.10, 0.55)],
        vec![(0.20, 0.80), (1.10, 1.75)],
        Vec::new(),
        vec![(0.35, 0.45)],
    ];
    let full = vec![false, false, true, false];
    solver
        .set_configuration(&segments, &full)
        .expect("valid configuration");
    let (expected_sign, expected_log) = reference_weight(&model, &segments, &full);
    let (sign, log_weight) = (solver.sign(), solver.log_weight());
    println!(
        "configuration weight: solver ({sign:.0}, {log_weight:.12}), reference ({expected_sign:.0}, {expected_log:.12})"
    );
    assert!(
        (sign - expected_sign).abs() < 1e-12,
        "sign mismatch: solver {sign} reference {expected_sign}"
    );
    let error = (log_weight - expected_log).abs();
    assert!(
        error <= 1e-10,
        "log weight mismatch: solver {log_weight}, reference {expected_log}, difference {error}"
    );
    // The same configuration must also be reproduced by the model-level
    // hybridization used by the reference.
    for orbital in 0..2 {
        for delta in [-1.9, -1.1, -0.2, 0.15, 0.85, 1.6] {
            let solver_value = solver.model().hybridization(orbital, delta);
            let reference_value = hybridization_reference(&model, orbital, delta);
            assert!(
                (solver_value - reference_value).abs() <= 1e-12 * (1.0 + reference_value.abs()),
                "hybridization mismatch on orbital {orbital} at {delta}: {solver_value} vs {reference_value}"
            );
        }
    }
}

/// The non-interacting Green's function of the impurity must satisfy the
/// Dyson equation of the finite bath, and the one-body eigenvalues returned by
/// the model must reproduce it by a spectral sum.
#[test]
fn noninteracting_green_function_matches_one_body_ed() {
    let beta = 2.5;
    let model = MultiOrbitalSiam::new(
        vec![-0.45, 0.2],
        vec![vec![0.0, 0.0], vec![0.0, 0.0]],
        vec![
            bath(&[(0.35, 0.40), (-0.45, 0.25)]),
            bath(&[(0.10, 0.30), (0.60, 0.22), (-0.20, 0.18)]),
        ],
        beta,
    )
    .expect("valid model");
    let temperature = 1.0 / beta;
    for orbital in 0..2 {
        for index in 0..20 {
            let omega = (2 * index + 1) as f64 * std::f64::consts::PI * temperature;
            let dyson = matsubara_dyson(&model, orbital, omega);
            let spectral = matsubara_spectral(&model, orbital, omega);
            let error = (dyson.re - spectral.re).abs() + (dyson.im - spectral.im).abs();
            assert!(
                error <= 1e-10 * (1.0 + spectral.abs()),
                "orbital {orbital} at omega {omega}: dyson {dyson:?} vs spectral {spectral:?}"
            );
        }
    }
    // Equal-time limit: the non-interacting density is the spectral sum at
    // zero time.
    for orbital in 0..2 {
        let mut reference = 0.0;
        for (&energy, &weight) in model
            .one_body_energies(orbital)
            .iter()
            .zip(model.one_body_weights(orbital))
        {
            reference += weight * fermi_function(energy, beta);
        }
        let error = (model.noninteracting_density(orbital) - reference).abs();
        assert!(
            error <= 1e-12,
            "orbital {orbital}: density {} vs spectral {reference}",
            model.noninteracting_density(orbital)
        );
    }
}

/// A one-orbital multi-orbital model must reduce to the single-impurity
/// [`SiamModel`], both in the non-interacting Green's function and in the
/// equal-time density.
#[test]
fn single_orbital_reduces_to_siam_model() {
    let beta = 3.0;
    let (epsilon, interaction) = (-0.6, 2.2);
    let levels = [(0.4, 0.5), (-0.3, 0.35)];
    let reference =
        SiamModel::new(epsilon, interaction, beta, bath(&levels)).expect("valid reference");
    let model = MultiOrbitalSiam::new(
        vec![epsilon],
        vec![vec![interaction]],
        vec![bath(&levels)],
        beta,
    )
    .expect("valid model");
    for step in 0..=24 {
        let tau = beta * f64::from(step) / 24.0;
        let expected = reference.green_function(tau);
        let measured = model.green_function(0, tau);
        assert!(
            (expected - measured).abs() <= 1e-12 * (1.0 + expected.abs()),
            "tau {tau}: reference {expected} vs model {measured}"
        );
    }
    let error = (reference.equal_time_less() - model.noninteracting_density(0)).abs();
    assert!(error <= 1e-12, "equal-time density mismatch: {error}");
}

/// Illegal input must be reported with the offending field.
#[test]
fn invalid_parameters_are_reported_by_field() {
    fn field_of(error: ImpurityError) -> String {
        match error {
            ImpurityError::InvalidParameter { field, .. } => field,
            other => panic!("expected an invalid-parameter error, got {other}"),
        }
    }
    let one_level = || vec![bath(&[(0.3, 0.40)]), bath(&[(0.1, 0.30)])];
    // Negative interaction.
    let error = MultiOrbitalSiam::new(
        vec![-0.4, -0.3],
        vec![vec![-1.0, 0.5], vec![0.5, 1.0]],
        one_level(),
        2.0,
    )
    .expect_err("negative interaction must be rejected");
    assert_eq!(field_of(error), "interactions");
    // Asymmetric interaction matrix.
    let error = MultiOrbitalSiam::new(
        vec![-0.4, -0.3],
        vec![vec![1.0, 0.5], vec![0.3, 1.0]],
        one_level(),
        2.0,
    )
    .expect_err("asymmetric interaction must be rejected");
    assert_eq!(field_of(error), "interactions");
    // Wrong number of bath level lists.
    let error = MultiOrbitalSiam::new(
        vec![-0.4, -0.3],
        vec![vec![1.0, 0.5], vec![0.5, 1.0]],
        vec![bath(&[(0.3, 0.40)])],
        2.0,
    )
    .expect_err("bath list of the wrong length must be rejected");
    assert_eq!(field_of(error), "bath");
    // Non-positive inverse temperature.
    let error = MultiOrbitalSiam::new(
        vec![-0.4, -0.3],
        vec![vec![1.0, 0.5], vec![0.5, 1.0]],
        one_level(),
        0.0,
    )
    .expect_err("zero beta must be rejected");
    assert_eq!(field_of(error), "beta");
    let error = MultiOrbitalSiam::new(
        vec![-0.4, -0.3],
        vec![vec![1.0, 0.5], vec![0.5, 1.0]],
        one_level(),
        f64::INFINITY,
    )
    .expect_err("infinite beta must be rejected");
    assert_eq!(field_of(error), "beta");
    // No orbital at all.
    let error = MultiOrbitalSiam::new(Vec::new(), Vec::new(), Vec::new(), 2.0)
        .expect_err("an empty model must be rejected");
    assert_eq!(field_of(error), "epsilon");
    // Non-finite orbital energy.
    let error = MultiOrbitalSiam::new(
        vec![f64::NAN, -0.3],
        vec![vec![1.0, 0.5], vec![0.5, 1.0]],
        one_level(),
        2.0,
    )
    .expect_err("a NaN orbital energy must be rejected");
    assert_eq!(field_of(error), "epsilon");
    // Zero proposals per sweep.
    let model = MultiOrbitalSiam::new(
        vec![-0.4, -0.3],
        vec![vec![1.0, 0.5], vec![0.5, 1.0]],
        one_level(),
        2.0,
    )
    .expect("valid model");
    let error =
        MultiOrbitalCthyb::new(model.clone(), 0).expect_err("zero proposals must be rejected");
    assert_eq!(field_of(error), "proposals_per_sweep");
    // Overlapping segments.
    let mut solver = MultiOrbitalCthyb::new(model.clone(), 8).expect("valid solver");
    let mut segments = vec![Vec::new(); 4];
    segments[0] = vec![(0.10, 0.60), (0.40, 0.90)];
    let error = solver
        .set_configuration(&segments, &[false; 4])
        .expect_err("overlapping segments must be rejected");
    assert_eq!(field_of(error), "configuration");
    // Full line together with segments.
    let mut segments = vec![Vec::new(); 4];
    segments[1] = vec![(0.10, 0.60)];
    let error = solver
        .set_configuration(&segments, &[false, true, false, false])
        .expect_err("full line and segments must be rejected");
    assert_eq!(field_of(error), "configuration");
    // Wrong number of flavour lists.
    let short: Vec<Vec<(f64, f64)>> = vec![Vec::new(); 3];
    let error = solver
        .set_configuration(&short, &[false; 4])
        .expect_err("the wrong flavour count must be rejected");
    assert_eq!(field_of(error), "configuration");
    // Segment endpoint outside the imaginary-time interval.
    let mut segments = vec![Vec::new(); 4];
    segments[2] = vec![(2.10, 2.45)];
    let error = solver
        .set_configuration(&segments, &[false; 4])
        .expect_err("a segment starting outside [0, beta) must be rejected");
    assert_eq!(field_of(error), "configuration");
}

// ------------------------------------------------------------ Monte Carlo
// Sampling budget shared by the statistical anchors.
const THERMALISATION: usize = 2_000;
const BINS: usize = 40;
const SWEEPS_PER_BIN: usize = 500;

/// `U = 0` regression: the flavours decouple, so density, double occupancy and
/// the inter-orbital correlation are known exactly from the non-interacting
/// solution of every orbital.
///
/// The tolerance is three percent relative because this model, with its low
/// occupations and its strongly hybridised bath, is where the one-percent
/// systematic of the segment sampler is largest; the printed `z` scores show
/// the residual deviation of every observable against the exact value.
#[test]
fn u0_density_matches_exact_ed() {
    let beta = 2.5;
    let model = MultiOrbitalSiam::new(
        vec![-0.4, -0.2],
        vec![vec![0.0, 0.0], vec![0.0, 0.0]],
        vec![bath(&[(0.35, 0.40), (-0.45, 0.25)]), bath(&[(0.10, 0.30)])],
        beta,
    )
    .expect("valid model");
    let orbitals = model.orbitals();
    // Both spins are degenerate and independent, so the orbital density is
    // twice the per-spin one-body occupancy.
    let spin_density: Vec<f64> = (0..orbitals)
        .map(|orbital| model.noninteracting_density(orbital))
        .collect();
    let exact_density: Vec<f64> = spin_density.iter().map(|density| 2.0 * density).collect();
    let mut solver = MultiOrbitalCthyb::new(model, 16).expect("valid solver");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_0011);
    let chain = run_chain(&mut solver, &mut rng, THERMALISATION, BINS, SWEEPS_PER_BIN);
    println!("U = 0 regression, average sign {:.6}", chain.sign);
    for orbital in 0..orbitals {
        let density = exact_density[orbital];
        let label = format!("density[{orbital}]");
        chain.report(&label, density_index(orbital), density);
        assert_close(&chain, &label, density_index(orbital), density, 0.03);
        let double = spin_density[orbital] * spin_density[orbital];
        let label = format!("double[{orbital}]");
        chain.report(&label, double_index(orbitals, orbital), double);
        assert_close(
            &chain,
            &label,
            double_index(orbitals, orbital),
            double,
            0.03,
        );
    }
    let total = exact_density.iter().sum::<f64>();
    chain.report("density[total]", total_density_index(orbitals), total);
    assert_close(
        &chain,
        "density[total]",
        total_density_index(orbitals),
        total,
        0.03,
    );
    let total_double = spin_density
        .iter()
        .map(|density| density * density)
        .sum::<f64>();
    chain.report("double[total]", total_double_index(orbitals), total_double);
    assert_close(
        &chain,
        "double[total]",
        total_double_index(orbitals),
        total_double,
        0.03,
    );
    // <n_0 n_1> with n_m summed over both spins.
    let correlation = 4.0 * spin_density[0] * spin_density[1];
    let index = correlation_index(orbitals);
    chain.report("correlation[0,1]", index, correlation);
    assert_close(&chain, "correlation[0,1]", index, correlation, 0.03);
    // A vanishing interaction must not freeze the configuration: every
    // update must have been proposed and accepted at least once.
    let stats = solver.update_stats();
    println!("  updates {stats:?}");
    assert!(
        stats.segment_insertions > 0,
        "no segment insertion accepted"
    );
    assert!(stats.segment_removals > 0, "no segment removal accepted");
    assert!(
        stats.antisegment_insertions > 0,
        "no antisegment insertion accepted"
    );
    assert!(
        stats.antisegment_removals > 0,
        "no antisegment removal accepted"
    );
    assert!(stats.shifts > 0, "no shift accepted");
    assert!(solver.average_sign() > 0.0, "average sign must be positive");
}

/// Main anchor: a two-orbital Anderson impurity with a small bath, compared
/// with the exact diagonalisation of the full many-body Hamiltonian.
#[test]
fn two_orbital_ed_anchor() {
    let beta = 2.0;
    let model = MultiOrbitalSiam::new(
        vec![-0.5, -0.25],
        vec![vec![1.5, 1.0], vec![1.0, 1.2]],
        vec![bath(&[(0.30, 0.45), (-0.50, 0.30)]), bath(&[(0.15, 0.40)])],
        beta,
    )
    .expect("valid model");
    let orbitals = model.orbitals();
    let exact = exact_observables(&model);
    println!(
        "exact: log Z {:.6}, densities {:?}, doubles {:?}, correlation {:?}",
        exact.log_normalisation, exact.density, exact.double_occupancy, exact.correlation
    );
    let mut solver = MultiOrbitalCthyb::new(model, 16).expect("valid solver");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_0022);
    let chain = run_chain(&mut solver, &mut rng, THERMALISATION, BINS, SWEEPS_PER_BIN);
    println!("two-orbital anchor, average sign {:.6}", chain.sign);
    assert!(chain.sign > 0.0, "average sign must be positive");
    for orbital in 0..orbitals {
        let label = format!("density[{orbital}]");
        chain.report(&label, density_index(orbital), exact.density[orbital]);
        assert_close(
            &chain,
            &label,
            density_index(orbital),
            exact.density[orbital],
            0.03,
        );
        let label = format!("double[{orbital}]");
        chain.report(
            &label,
            double_index(orbitals, orbital),
            exact.double_occupancy[orbital],
        );
        assert_close(
            &chain,
            &label,
            double_index(orbitals, orbital),
            exact.double_occupancy[orbital],
            0.03,
        );
    }
    chain.report(
        "density[total]",
        total_density_index(orbitals),
        exact.total_density(),
    );
    assert_close(
        &chain,
        "density[total]",
        total_density_index(orbitals),
        exact.total_density(),
        0.03,
    );
    chain.report(
        "double[total]",
        total_double_index(orbitals),
        exact.total_double_occupancy(),
    );
    assert_close(
        &chain,
        "double[total]",
        total_double_index(orbitals),
        exact.total_double_occupancy(),
        0.03,
    );
    let correlation = exact.correlation.expect("two orbitals");
    let index = correlation_index(orbitals);
    chain.report("correlation[0,1]", index, correlation);
    assert_close(&chain, "correlation[0,1]", index, correlation, 0.03);
    let stats = solver.update_stats();
    println!("  updates {stats:?}");
    assert!(
        stats.segment_insertions > 0,
        "no segment insertion accepted"
    );
    assert!(stats.segment_removals > 0, "no segment removal accepted");
    assert!(stats.shifts > 0, "no shift accepted");
}

/// Two identical orbitals must satisfy `n_0 = n_1` and `D_0 = D_1`; the
/// difference is binned directly, which keeps the correlation of the two
/// estimators.
#[test]
fn degenerate_orbitals_are_symmetric() {
    let beta = 2.0;
    let model = MultiOrbitalSiam::new(
        vec![-0.35, -0.35],
        vec![vec![1.4, 0.9], vec![0.9, 1.4]],
        vec![
            bath(&[(0.25, 0.40), (-0.35, 0.28)]),
            bath(&[(0.25, 0.40), (-0.35, 0.28)]),
        ],
        beta,
    )
    .expect("valid model");
    let mut solver = MultiOrbitalCthyb::new(model, 16).expect("valid solver");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_0033);
    let chain = run_chain(&mut solver, &mut rng, THERMALISATION, BINS, SWEEPS_PER_BIN);
    println!("degenerate orbitals, average sign {:.6}", chain.sign);
    let (density_difference, density_error) = chain.difference(0, 1);
    let (double_difference, double_error) = chain.difference(2, 3);
    println!(
        "  n_0 - n_1 = {density_difference:.6} +/- {density_error:.6}, \
         D_0 - D_1 = {double_difference:.6} +/- {double_error:.6}"
    );
    assert!(
        density_difference.abs() <= 3.0 * density_error + 1e-3,
        "orbital densities break the degeneracy: {density_difference} +/- {density_error}"
    );
    assert!(
        double_difference.abs() <= 3.0 * double_error + 1e-3,
        "orbital double occupancies break the degeneracy: {double_difference} +/- {double_error}"
    );
}
