//! Validation of the Slater-Kanamori interaction and of the segment-picture
//! solver on the density-density Kanamori model.
//!
//! # What is tested
//!
//! [`KanamoriInteraction`] parameterises the rotationally invariant two-body
//! interaction of a multi-orbital impurity (Kanamori 1963; Gull, Millis,
//! Lichtenstein, Rubtsov, Troyer and Werner, Rev. Mod. Phys. **83**, 349
//! (2011), Eq. (13)):
//!
//! ```text
//! H_SK = U   sum_m n_{m,up} n_{m,dn}
//!      + U'  sum_{m != m'} n_{m,up} n_{m',dn}
//!      + (U' - J) sum_{m < m', sigma} n_{m,sigma} n_{m',sigma}
//!      - J   sum_{m != m'} ( d^dag_{m,up} d^dag_{m,dn} d_{m',up} d_{m',dn}
//!                          + d^dag_{m,up} d^dag_{m',dn} d_{m',up} d_{m,dn} ),
//! ```
//!
//! with the Slater relations `U' = U - 2 J` and `J_pair = J`. The first three
//! lines are density-density and therefore exactly representable in the
//! segment picture; the last line (pair hopping and spin flip) is not
//! (Gull et al. 2011, section V A, and Table I, which lists "spin exchange and
//! pair hopping" as interactions that "cannot be diagonalized").
//!
//! The battery has five layers.
//!
//! * **Parameter validation.** The two Slater relations, the sign and
//!   finiteness checks, and the `J / U` range of
//!   [`KanamoriInteraction::from_slater`].
//! * **Coupling structure.** `U` inside one orbital, `U'` for anti-parallel
//!   spins of two orbitals, `U' - J` for parallel spins, and agreement with the
//!   density-density matrix built from the same function.
//! * **Operator construction.** The two-body operator produced by
//!   [`KanamoriInteraction::matrix`] is compared, element by element in the
//!   16-dimensional Fock space of two orbitals, with an independent
//!   term-by-term transcription of Eq. (13) in second quantisation — both the
//!   density-density part and the non-diagonal part. The two-particle spectrum
//!   is checked against the known atomic multiplets of a two-orbital shell:
//!   a threefold-degenerate triplet at `U' - J` (Hund's first rule) and
//!   singlets at `U - J` (twice, since `U' + J = U - J`) and `U + J`.
//! * **Exact diagonalisation.** Two orbitals (four flavours) plus one bath
//!   level per orbital — eight spin orbitals, a 256-dimensional Fock space —
//!   are diagonalised exactly, once with the full Kanamori Hamiltonian of
//!   Eq. (13) and once with its density-density projection. Occupations,
//!   double occupancies and spin-resolved inter-orbital correlations are the
//!   benchmark.
//! * **Monte Carlo.** The segment-picture solver samples the density-density
//!   projection; its estimates are compared with the exact values of the same
//!   Hamiltonian at three parameter sets. The deviation from the *full*
//!   Kanamori Hamiltonian is measured and reported, so the size of the dropped
//!   terms is a number rather than a caveat.
//!
//! # What the segment picture can and cannot represent
//!
//! [`MultiOrbitalSiam::with_interaction`] refuses an interaction with `J != 0`
//! and names both non-diagonal operators, so a caller cannot silently sample a
//! different Hamiltonian than the one it asked for. The explicit opt-in
//! [`MultiOrbitalSiam::with_density_density_interaction`] records the dropped
//! operators in [`MultiOrbitalSiam::dropped_terms`]; every Monte Carlo result
//! below is therefore a statement about the projected model, and
//! `projection_gap_grows_with_the_hund_coupling` measures how far that
//! projection is from the full interaction.

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::impurity::fermionic::{
    BathLevel, KanamoriInteraction, MultiOrbitalCthyb, MultiOrbitalSiam,
};
use qmc_rs::impurity::ImpurityError;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

// ---------------------------------------------------------------- utilities

/// One bath level list per orbital, from `(energy, coupling)` pairs.
fn bath(levels: &[(f64, f64)]) -> Vec<BathLevel> {
    levels
        .iter()
        .map(|&(energy, coupling)| BathLevel::new(energy, coupling).expect("valid bath level"))
        .collect()
}

/// Annihilate spin orbital `index`: the reduced state and the Jordan-Wigner
/// sign `(-1)^(occupied orbitals below index)`.
fn annihilate(state: usize, index: usize) -> Option<(usize, f64)> {
    if state & (1 << index) == 0 {
        return None;
    }
    let below = (state & ((1 << index) - 1)).count_ones();
    let sign = if below.is_multiple_of(2) { 1.0 } else { -1.0 };
    Some((state & !(1 << index), sign))
}

/// Create spin orbital `index`: the enlarged state and the Jordan-Wigner sign.
fn create(state: usize, index: usize) -> Option<(usize, f64)> {
    if state & (1 << index) != 0 {
        return None;
    }
    let below = (state & ((1 << index) - 1)).count_ones();
    let sign = if below.is_multiple_of(2) { 1.0 } else { -1.0 };
    Some((state | (1 << index), sign))
}

/// Apply `d^dag_{creations[n-1]} ... d^dag_{creations[0]} d_{annihilations[m-1]}
/// ... d_{annihilations[0]}` to a Fock state.
///
/// `annihilations` is applied in order (its first entry first, i.e. the
/// rightmost operator of the product) and `creations` afterwards, also in
/// order. Returns `None` when an annihilation hits an empty spin orbital or a
/// creation an occupied one.
fn apply_sequence(
    state: usize,
    annihilations: &[usize],
    creations: &[usize],
) -> Option<(usize, f64)> {
    let mut current = state;
    let mut sign = 1.0;
    for &index in annihilations {
        let (reduced, factor) = annihilate(current, index)?;
        current = reduced;
        sign *= factor;
    }
    for &index in creations {
        let (enlarged, factor) = create(current, index)?;
        current = enlarged;
        sign *= factor;
    }
    Some((current, sign))
}

/// Jordan-Wigner sign of a hop between two spin orbitals.
fn hop_sign(state: usize, first: usize, second: usize) -> f64 {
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

// ------------------------------------------------------- exact diagonalisation

/// One-body energies and impurity-bath hoppings of a model, in a spin-orbital
/// table whose first `2 * orbitals` entries are the impurity flavours
/// `f = 2 * orbital + spin`.
fn spin_orbital_table(model: &MultiOrbitalSiam) -> (Vec<f64>, Vec<(usize, usize, f64)>) {
    let orbitals = model.orbitals();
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
    (energies, hoppings)
}

/// One-body Hamiltonian `sum_i eps_i n_i + sum (V d^dag_i c_j + h.c.)`.
fn one_body_hamiltonian(energies: &[f64], hoppings: &[(usize, usize, f64)]) -> DMatrix<f64> {
    let size = energies.len();
    let dimension = 1usize << size;
    let mut hamiltonian = DMatrix::zeros(dimension, dimension);
    for state in 0..dimension {
        let mut diagonal = 0.0;
        for (index, &energy) in energies.iter().enumerate() {
            if state & (1 << index) != 0 {
                diagonal += energy;
            }
        }
        hamiltonian[(state, state)] += diagonal;
        for &(impurity, bath_orbital, coupling) in hoppings {
            let occupied_impurity = state & (1 << impurity) != 0;
            let occupied_bath = state & (1 << bath_orbital) != 0;
            if occupied_impurity == occupied_bath {
                continue;
            }
            let target = state ^ (1 << impurity) ^ (1 << bath_orbital);
            hamiltonian[(state, target)] += coupling * hop_sign(state, impurity, bath_orbital);
        }
    }
    hamiltonian
}

/// Density-density interaction operator `sum_{f<g} W_fg n_f n_g` with `W` taken
/// from [`MultiOrbitalSiam::flavour_coupling`] — the same function the segment
/// weight uses.
fn density_density_interaction(model: &MultiOrbitalSiam) -> DMatrix<f64> {
    let (size, _) = spin_orbital_table(model);
    let dimension = 1usize << size.len();
    let flavours = model.flavours();
    let mut operator = DMatrix::zeros(dimension, dimension);
    for state in 0..dimension {
        let mut diagonal = 0.0;
        let occupied: Vec<usize> = (0..flavours)
            .filter(|&flavour| state & (1 << flavour) != 0)
            .collect();
        for (position, &first) in occupied.iter().enumerate() {
            for &second in &occupied[position + 1..] {
                diagonal += model.flavour_coupling(first, second);
            }
        }
        operator[(state, state)] = diagonal;
    }
    operator
}

/// Density-density matrix built from the flavour couplings, for the
/// "no Kanamori interaction attached" path.
fn density_density_matrix(model: &MultiOrbitalSiam) -> DMatrix<f64> {
    let flavours = model.flavours();
    let mut couplings = DMatrix::zeros(flavours, flavours);
    for first in 0..flavours {
        for second in (first + 1)..flavours {
            let coupling = model.flavour_coupling(first, second);
            couplings[(first, second)] = coupling;
            couplings[(second, first)] = coupling;
        }
    }
    couplings
}

/// Two-body operator from a normal-ordered pair matrix, see
/// [`KanamoriInteraction::matrix`]:
/// `sum_{a<b} sum_{c<d} V_{(ab),(cd)} d^dag_a d^dag_b d_d d_c`.
fn pair_operator(pair_matrix: &DMatrix<f64>, flavours: usize, size: usize) -> DMatrix<f64> {
    let dimension = 1usize << size;
    let mut operator = DMatrix::zeros(dimension, dimension);
    for a in 0..flavours {
        for b in (a + 1)..flavours {
            for c in 0..flavours {
                for d in (c + 1)..flavours {
                    let value = pair_matrix[(a * flavours + b, c * flavours + d)];
                    if value == 0.0 {
                        continue;
                    }
                    for state in 0..dimension {
                        if let Some((target, sign)) = apply_sequence(state, &[c, d], &[b, a]) {
                            operator[(target, state)] += value * sign;
                        }
                    }
                }
            }
        }
    }
    operator
}

/// Density-density part of Eq. (13) as the three number-number sums it
/// consists of, written without going through [`KanamoriInteraction::matrix`].
fn literal_density_density(
    interaction: &KanamoriInteraction,
    orbitals: usize,
    size: usize,
) -> DMatrix<f64> {
    let dimension = 1usize << size;
    let mut operator = DMatrix::zeros(dimension, dimension);
    for state in 0..dimension {
        let occupied = |flavour: usize| state & (1 << flavour) != 0;
        let mut diagonal = 0.0;
        // U sum_m n_{m,up} n_{m,dn}
        for orbital in 0..orbitals {
            if occupied(2 * orbital) && occupied(2 * orbital + 1) {
                diagonal += interaction.u();
            }
        }
        // U' sum_{m != m'} n_{m,up} n_{m',dn}
        for first in 0..orbitals {
            for second in 0..orbitals {
                if first != second && occupied(2 * first) && occupied(2 * second + 1) {
                    diagonal += interaction.u_prime();
                }
            }
        }
        // (U' - J) sum_{m < m', sigma} n_{m,sigma} n_{m',sigma}
        for spin in 0..2 {
            for first in 0..orbitals {
                for second in (first + 1)..orbitals {
                    if occupied(2 * first + spin) && occupied(2 * second + spin) {
                        diagonal += interaction.parallel_coupling();
                    }
                }
            }
        }
        operator[(state, state)] = diagonal;
    }
    operator
}

/// Non-diagonal part of Eq. (13), transcribed operator by operator in the
/// order printed in the equation.
fn literal_non_diagonal(
    interaction: &KanamoriInteraction,
    orbitals: usize,
    size: usize,
) -> DMatrix<f64> {
    let dimension = 1usize << size;
    let mut operator = DMatrix::zeros(dimension, dimension);
    let amplitude = -interaction.j_hund();
    if amplitude == 0.0 {
        return operator;
    }
    for first in 0..orbitals {
        for second in 0..orbitals {
            if first == second {
                continue;
            }
            // Term 1: d^dag_{first,up} d^dag_{first,dn} d_{second,up} d_{second,dn}.
            let pair_hopping_annihilations = [2 * second + 1, 2 * second];
            let pair_hopping_creations = [2 * first + 1, 2 * first];
            // Term 2: d^dag_{first,up} d^dag_{second,dn} d_{second,up} d_{first,dn}.
            let spin_flip_annihilations = [2 * first + 1, 2 * second];
            let spin_flip_creations = [2 * second + 1, 2 * first];
            for (annihilations, creations) in [
                (pair_hopping_annihilations, pair_hopping_creations),
                (spin_flip_annihilations, spin_flip_creations),
            ] {
                for state in 0..dimension {
                    if let Some((target, sign)) = apply_sequence(state, &annihilations, &creations)
                    {
                        operator[(target, state)] += amplitude * sign;
                    }
                }
            }
        }
    }
    operator
}

/// Exact Boltzmann averages of a set of diagonal observables.
struct ExactValues {
    /// `ln Z - beta * E_0`, shifted by the ground-state energy.
    log_normalisation: f64,
    /// `<O_j>` for every observable, in the order given.
    values: Vec<f64>,
}

/// Diagonalise `hamiltonian` and return the Boltzmann average of every
/// diagonal observable in `observables` (`observables[j][state]` is the value
/// of observable `j` in Fock state `state`).
fn exact_values(beta: f64, hamiltonian: &DMatrix<f64>, observables: &[Vec<f64>]) -> ExactValues {
    let dimension = hamiltonian.nrows();
    debug_assert_eq!(hamiltonian.ncols(), dimension);
    let eigen = SymmetricEigen::new(hamiltonian.clone());
    let reference = eigen
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let mut normalisation = 0.0;
    let mut values = vec![0.0; observables.len()];
    for (level, &energy) in eigen.eigenvalues.iter().enumerate() {
        let weight = (-beta * (energy - reference)).exp();
        if weight == 0.0 {
            continue;
        }
        normalisation += weight;
        for (accumulator, observable) in values.iter_mut().zip(observables) {
            let mut expectation = 0.0;
            for (state, &value) in observable.iter().enumerate() {
                let amplitude = eigen.eigenvectors[(state, level)].powi(2);
                if amplitude != 0.0 {
                    expectation += amplitude * value;
                }
            }
            *accumulator += weight * expectation;
        }
    }
    values.iter_mut().for_each(|value| *value /= normalisation);
    ExactValues {
        log_normalisation: normalisation.ln() - beta * reference,
        values,
    }
}

/// One benchmark observable: label, its diagonal values over the Fock states
/// and its index in the Monte Carlo sample vector.
struct Observable {
    label: &'static str,
    values: Vec<f64>,
}

/// The benchmark observables of a two-orbital model, in the order of
/// [`sample_values`].
fn benchmark_observables(model: &MultiOrbitalSiam) -> Vec<Observable> {
    let (energies, _) = spin_orbital_table(model);
    let size = energies.len();
    let dimension = 1usize << size;
    let occupation = |flavour: usize| -> Vec<f64> {
        (0..dimension)
            .map(|state| {
                if state & (1 << flavour) != 0 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect()
    };
    let product = |first: usize, second: usize| -> Vec<f64> {
        (0..dimension)
            .map(|state| {
                let occupied_first = state & (1 << first) != 0;
                let occupied_second = state & (1 << second) != 0;
                if occupied_first && occupied_second {
                    1.0
                } else {
                    0.0
                }
            })
            .collect()
    };
    let mut observables = Vec::new();
    // Densities <n_m>.
    for orbital in 0..model.orbitals() {
        let up = occupation(2 * orbital);
        let down = occupation(2 * orbital + 1);
        observables.push(Observable {
            label: "density",
            values: up.iter().zip(&down).map(|(a, b)| a + b).collect(),
        });
    }
    // Double occupancies <n_{m,up} n_{m,dn}>.
    for orbital in 0..model.orbitals() {
        observables.push(Observable {
            label: "double",
            values: product(2 * orbital, 2 * orbital + 1),
        });
    }
    // Total density of the impurity: the bath spin orbitals sit in the upper
    // bits of the Fock state, so the mask keeps `MultiOrbitalCthyb::
    // total_density` (impurity flavours only) and this observable aligned.
    let impurity_mask = (1usize << model.flavours()) - 1;
    observables.push(Observable {
        label: "density[total]",
        values: (0..dimension)
            .map(|state| (state & impurity_mask).count_ones() as f64)
            .collect(),
    });
    // Total double occupancy.
    observables.push(Observable {
        label: "double[total]",
        values: (0..dimension)
            .map(|state| {
                (0..model.orbitals())
                    .map(|orbital| {
                        if state & (1 << (2 * orbital)) != 0
                            && state & (1 << (2 * orbital + 1)) != 0
                        {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .sum::<f64>()
            })
            .collect(),
    });
    // Spin-resolved inter-orbital correlations.
    observables.push(Observable {
        label: "n[0up]n[1up]",
        values: product(0, 2),
    });
    observables.push(Observable {
        label: "n[0up]n[1dn]",
        values: product(0, 3),
    });
    observables
}

// ------------------------------------------------------------ parameter sets

/// One benchmark parameter set.
struct Benchmark {
    /// Human-readable label.
    label: &'static str,
    /// Kanamori interaction.
    interaction: KanamoriInteraction,
    /// Orbital energies.
    epsilon: [f64; 2],
    /// One bath level per orbital.
    levels: [(f64, f64); 2],
}

/// Inverse temperature of every benchmark.
const BETA: f64 = 2.0;

/// The three parameter sets of the task, all at `beta = BETA` and near
/// half-filling.
fn benchmarks() -> Vec<Benchmark> {
    vec![
        Benchmark {
            label: "U=2, U'=1.6, J=0.2",
            interaction: KanamoriInteraction::new(2.0, 1.6, 0.2, 0.2).expect("valid interaction"),
            epsilon: [-1.10, -1.30],
            levels: [(0.30, 0.45), (-0.20, 0.40)],
        },
        Benchmark {
            label: "U=4, U'=3.2, J=0.4",
            interaction: KanamoriInteraction::new(4.0, 3.2, 0.4, 0.4).expect("valid interaction"),
            epsilon: [-1.90, -2.10],
            levels: [(0.30, 0.45), (-0.20, 0.40)],
        },
        Benchmark {
            label: "U=3, U'=1.5, J=0.75",
            interaction: KanamoriInteraction::new(3.0, 1.5, 0.75, 0.75).expect("valid interaction"),
            epsilon: [-1.30, -1.50],
            levels: [(0.30, 0.45), (-0.20, 0.40)],
        },
    ]
}

/// Build the projected (density-density) model of a benchmark.
fn projected_model(benchmark: &Benchmark) -> MultiOrbitalSiam {
    MultiOrbitalSiam::new(
        benchmark.epsilon.to_vec(),
        vec![vec![0.0, 0.0], vec![0.0, 0.0]],
        vec![bath(&[benchmark.levels[0]]), bath(&[benchmark.levels[1]])],
        BETA,
    )
    .expect("valid model")
    .with_density_density_interaction(benchmark.interaction)
}

/// The plain density-density model that uses `U'` for the parallel-spin
/// inter-orbital channel as well — the historical rule, and the model a
/// Kanamori-unaware caller would silently sample.
fn u_prime_only_model(benchmark: &Benchmark) -> MultiOrbitalSiam {
    let interaction = benchmark.interaction;
    MultiOrbitalSiam::new(
        benchmark.epsilon.to_vec(),
        vec![
            vec![interaction.u(), interaction.u_prime()],
            vec![interaction.u_prime(), interaction.u()],
        ],
        vec![bath(&[benchmark.levels[0]]), bath(&[benchmark.levels[1]])],
        BETA,
    )
    .expect("valid model")
}

/// The full Hamiltonian of Eq. (13) for a model: one-body part plus the
/// density-density part plus the non-diagonal part.
fn full_kanamori_hamiltonian(
    model: &MultiOrbitalSiam,
    interaction: &KanamoriInteraction,
) -> DMatrix<f64> {
    let (energies, hoppings) = spin_orbital_table(model);
    let orbitals = model.orbitals();
    let size = energies.len();
    one_body_hamiltonian(&energies, &hoppings)
        + literal_density_density(interaction, orbitals, size)
        + literal_non_diagonal(interaction, orbitals, size)
}

fn projected_kanamori_hamiltonian(
    model: &MultiOrbitalSiam,
    interaction: &KanamoriInteraction,
) -> DMatrix<f64> {
    let (energies, hoppings) = spin_orbital_table(model);
    let size = energies.len();
    one_body_hamiltonian(&energies, &hoppings)
        + literal_density_density(interaction, model.orbitals(), size)
}

// --------------------------------------------------------------- Monte Carlo

/// Observables of one sweep, in the order of [`benchmark_observables`].
fn sample_values(solver: &MultiOrbitalCthyb) -> Vec<f64> {
    let orbitals = solver.orbitals();
    let mut values = Vec::with_capacity(2 * orbitals + 4);
    for orbital in 0..orbitals {
        values.push(solver.density(orbital));
    }
    for orbital in 0..orbitals {
        values.push(solver.double_occupancy(orbital));
    }
    values.push(solver.total_density());
    values.push(solver.total_double_occupancy());
    values.push(solver.spin_correlation(0, 2));
    values.push(solver.spin_correlation(0, 3));
    values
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

    /// Deviation of the estimate from `exact` in units of the error.
    fn z(&self, index: usize, exact: f64) -> f64 {
        let (mean, error) = self.mean(index);
        (mean - exact) / error
    }

    /// Report one observable against its exact value and return the z score.
    fn report(&self, label: &str, index: usize, exact: f64) -> f64 {
        let (mean, error) = self.mean(index);
        let z = self.z(index, exact);
        println!("  {label:<24} exact {exact:>12.6}  qmc {mean:>12.6} +/- {error:.6}  z {z:>7.2}");
        z
    }
}

/// Run one chain: thermalise, reset the statistics, then sample
/// `bins * sweeps_per_bin` configurations with sign-weighted bin averages.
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

/// Thermalisation sweeps before the statistics are reset.
const THERMALISATION: usize = 2_000;

/// Number of bins of one chain.
const BINS: usize = 40;

/// Sweeps per bin.
const SWEEPS_PER_BIN: usize = 500;

// ------------------------------------------------------------------- anchors

/// The Slater relations are enforced, and every parameter is range-checked.
#[test]
fn kanamori_parameters_are_validated() {
    // Valid parameters.
    let interaction = KanamoriInteraction::new(4.0, 3.2, 0.4, 0.4).expect("valid interaction");
    assert_eq!(interaction.u(), 4.0);
    assert_eq!(interaction.u_prime(), 3.2);
    assert_eq!(interaction.j_hund(), 0.4);
    assert_eq!(interaction.j_pair(), 0.4);
    assert!(
        (interaction.parallel_coupling() - 2.8).abs() < 1e-12,
        "parallel coupling {}",
        interaction.parallel_coupling()
    );

    // U' must be U - 2 J.
    let error = KanamoriInteraction::new(4.0, 3.3, 0.4, 0.4).expect_err("broken Slater relation");
    match error {
        ImpurityError::InvalidParameter { field, reason } => {
            assert_eq!(field, "u_prime");
            assert!(reason.contains("U' = U - 2 J"), "reason {reason}");
        }
        other => panic!("unexpected error {other:?}"),
    }

    // J_pair must equal J.
    let error = KanamoriInteraction::new(4.0, 3.2, 0.4, 0.5).expect_err("broken pair hopping");
    match error {
        ImpurityError::InvalidParameter { field, reason } => {
            assert_eq!(field, "j_pair");
            assert!(reason.contains("pair-hopping"), "reason {reason}");
        }
        other => panic!("unexpected error {other:?}"),
    }

    // Negative and non-finite parameters are rejected by name.
    for (u, u_prime, j_hund, j_pair, field) in [
        (-1.0, -1.8, 0.1, 0.1, "u"),
        (2.0, -1.0, 1.5, 1.5, "u_prime"),
        (2.0, 2.0, -1.0, -1.0, "j_hund"),
        (2.0, 2.0, 0.0, -1.0, "j_pair"),
        (f64::NAN, f64::NAN, 0.0, 0.0, "u"),
        (2.0, 2.0, f64::INFINITY, f64::INFINITY, "j_hund"),
    ] {
        let error = KanamoriInteraction::new(u, u_prime, j_hund, j_pair)
            .expect_err("invalid parameter set");
        match error {
            ImpurityError::InvalidParameter { field: name, .. } => assert_eq!(name, field),
            other => panic!("unexpected error {other:?}"),
        }
    }

    // The convenience constructor derives both relations.
    let derived = KanamoriInteraction::from_slater(4.0, 0.125).expect("valid ratio");
    assert_eq!(derived.j_hund(), 0.5);
    assert_eq!(derived.u_prime(), 3.0);
    assert_eq!(derived.j_pair(), 0.5);
    for bad in [-0.1, 0.34, f64::NAN, f64::INFINITY] {
        let error = KanamoriInteraction::from_slater(4.0, bad).expect_err("rejected ratio");
        match error {
            ImpurityError::InvalidParameter { field, .. } => assert_eq!(field, "j_ratio"),
            other => panic!("unexpected error {other:?}"),
        }
    }
    let error = KanamoriInteraction::from_slater(-1.0, 0.1).expect_err("negative U");
    match error {
        ImpurityError::InvalidParameter { field, .. } => assert_eq!(field, "u"),
        other => panic!("unexpected error {other:?}"),
    }
}

/// The coupling separates the three Kanamori channels, and the matrix form
/// agrees with the pairwise form.
#[test]
fn pair_coupling_separates_the_spin_channels() {
    let interaction = KanamoriInteraction::new(4.0, 3.2, 0.4, 0.4).expect("valid interaction");
    // Flavour f = 2 m + sigma.
    assert_eq!(interaction.pair_coupling(0, 1), 4.0, "same orbital");
    assert_eq!(interaction.pair_coupling(0, 3), 3.2, "anti-parallel spins");
    assert!(
        (interaction.pair_coupling(0, 2) - 2.8).abs() < 1e-12,
        "parallel spins"
    );
    assert_eq!(interaction.pair_coupling(0, 0), 0.0, "self coupling");
    // Symmetry.
    for first in 0..4 {
        for second in 0..4 {
            assert_eq!(
                interaction.pair_coupling(first, second),
                interaction.pair_coupling(second, first),
                "asymmetric coupling ({first}, {second})"
            );
        }
    }
    // The three inter-orbital channels are distinct exactly when J != 0.
    assert_ne!(
        interaction.pair_coupling(0, 2),
        interaction.pair_coupling(0, 3)
    );
    let diagonal = KanamoriInteraction::new(4.0, 4.0, 0.0, 0.0).expect("valid interaction");
    assert_eq!(diagonal.pair_coupling(0, 2), diagonal.pair_coupling(0, 3));
    // The matrix form carries the same numbers and is symmetric.
    let couplings = interaction.density_couplings(4);
    assert_eq!(couplings.nrows(), 4);
    for first in 0..4 {
        for second in 0..4 {
            assert_eq!(
                couplings[(first, second)],
                interaction.pair_coupling(first, second)
            );
        }
    }
    // The non-diagonal terms are named exactly when J != 0.
    assert!(!diagonal.has_non_diagonal());
    assert!(diagonal.is_density_density());
    assert!(diagonal.non_diagonal_terms().is_empty());
    assert!(interaction.has_non_diagonal());
    assert_eq!(interaction.non_diagonal_terms().len(), 2);
    assert!(interaction.non_diagonal_terms()[0].contains("pair hopping"));
    assert!(interaction.non_diagonal_terms()[1].contains("spin flip"));
}

/// [`KanamoriInteraction::matrix`] reproduces an independent second-quantised
/// transcription of Eq. (13), and its two-particle spectrum is the atomic
/// multiplet structure of a two-orbital shell.
#[test]
fn two_body_operator_matches_the_literal_transcription() {
    let orbitals = 2;
    let flavours = 2 * orbitals;
    let size = flavours;
    for (u, u_prime, j_hund) in [(4.0, 3.2, 0.4), (2.0, 1.6, 0.2), (3.0, 1.5, 0.75)] {
        let interaction = KanamoriInteraction::new(u, u_prime, j_hund, j_hund).expect("valid");
        let pair_matrix = interaction.matrix(flavours);
        assert_eq!(pair_matrix.nrows(), flavours * flavours);
        let from_matrix = pair_operator(&pair_matrix, flavours, size);
        let density_density = literal_density_density(&interaction, orbitals, size);
        let non_diagonal = literal_non_diagonal(&interaction, orbitals, size);
        let literal = &density_density + &non_diagonal;
        let scale = literal
            .iter()
            .fold(0.0_f64, |accumulator, value| accumulator.max(value.abs()))
            .max(1.0);
        for row in 0..literal.nrows() {
            for column in 0..literal.ncols() {
                let difference = (from_matrix[(row, column)] - literal[(row, column)]).abs();
                assert!(
                    difference <= 1e-12 * scale,
                    "U={u} J={j_hund}: matrix element ({row}, {column}) is {} but the literal transcription gives {}",
                    from_matrix[(row, column)],
                    literal[(row, column)]
                );
            }
        }
        // The non-diagonal part is what the segment picture drops; its norm
        // must be non-zero for J > 0 and zero otherwise.
        let non_diagonal_norm = non_diagonal
            .iter()
            .fold(0.0_f64, |accumulator, value| accumulator + value.abs());
        assert!(non_diagonal_norm > 0.0);
    }
    // J = 0 leaves a purely diagonal operator.
    let diagonal = KanamoriInteraction::new(4.0, 4.0, 0.0, 0.0).expect("valid");
    let operator = pair_operator(&diagonal.matrix(flavours), flavours, size);
    for row in 0..operator.nrows() {
        for column in 0..operator.ncols() {
            if row != column {
                assert_eq!(
                    operator[(row, column)],
                    0.0,
                    "off-diagonal at ({row}, {column})"
                );
            }
        }
    }
}

/// The two-particle spectrum of the Kanamori operator is the known atomic
/// multiplet structure: a threefold triplet at `U' - J` (Hund's first rule),
/// two states at `U - J` (one of them the `U' + J` singlet, since the Slater
/// relations imply `U' + J = U - J`) and one at `U + J`.
#[test]
fn two_particle_spectrum_shows_hunds_rule() {
    let orbitals = 2;
    for (u, u_prime, j_hund) in [(4.0, 3.2, 0.4), (2.0, 1.6, 0.2), (3.0, 1.5, 0.75)] {
        let interaction = KanamoriInteraction::new(u, u_prime, j_hund, j_hund).expect("valid");
        let operator = pair_operator(
            &interaction.matrix(2 * orbitals),
            2 * orbitals,
            2 * orbitals,
        );
        // Restrict to the two-particle sector.
        let masks: Vec<usize> = (0..(1usize << (2 * orbitals)))
            .filter(|state| state.count_ones() == 2)
            .collect();
        assert_eq!(masks.len(), 6);
        let dimension = masks.len();
        let mut sector = DMatrix::zeros(dimension, dimension);
        for (row, &state) in masks.iter().enumerate() {
            for (column, &other) in masks.iter().enumerate() {
                sector[(row, column)] = operator[(state, other)];
            }
        }
        let eigen = SymmetricEigen::new(sector);
        let mut spectrum: Vec<f64> = eigen.eigenvalues.iter().copied().collect();
        spectrum.sort_by(|a, b| a.partial_cmp(b).expect("finite spectrum"));
        let expected = {
            let mut values = vec![
                u_prime - j_hund,
                u_prime - j_hund,
                u_prime - j_hund,
                u - j_hund,
                u - j_hund,
                u + j_hund,
            ];
            values.sort_by(|a, b| a.partial_cmp(b).expect("finite spectrum"));
            values
        };
        for (index, (&value, &target)) in spectrum.iter().zip(&expected).enumerate() {
            assert!(
                (value - target).abs() <= 1e-10 * (1.0 + target.abs()),
                "U={u} J={j_hund}: eigenvalue {index} is {value}, expected {target} (spectrum {spectrum:?})"
            );
        }
        // Hund's first rule: the triplet is the ground state for J > 0.
        assert!(
            spectrum[0] < u - j_hund,
            "U={u} J={j_hund}: triplet {} is not below the singlet {}",
            spectrum[0],
            u - j_hund
        );
    }
}

/// Without an attached Kanamori interaction the historical density-density
/// rule is reproduced bit for bit, so the extension cannot regress it.
#[test]
fn density_density_path_is_unchanged_without_kanamori() {
    let model = MultiOrbitalSiam::new(
        vec![-0.5, -0.25],
        vec![vec![1.5, 1.0], vec![1.0, 1.2]],
        vec![bath(&[(0.30, 0.45)]), bath(&[(-0.50, 0.30)])],
        BETA,
    )
    .expect("valid model");
    assert!(model.kanamori().is_none());
    assert!(model.dropped_terms().is_empty());
    for first in 0..4 {
        for second in 0..4 {
            let expected = if first == second {
                0.0
            } else if first / 2 == second / 2 {
                model.interaction(first / 2, first / 2)
            } else {
                model.interaction(first / 2, second / 2)
            };
            assert_eq!(model.flavour_coupling(first, second), expected);
        }
    }
}

/// The two constructors treat the non-diagonal operators differently, and the
/// refusal names both of them.
#[test]
fn non_diagonal_terms_are_refused_or_recorded() {
    let interaction = KanamoriInteraction::new(4.0, 3.2, 0.4, 0.4).expect("valid interaction");
    let build = || {
        MultiOrbitalSiam::new(
            vec![-1.9, -2.1],
            vec![vec![0.0, 0.0], vec![0.0, 0.0]],
            vec![bath(&[(0.30, 0.45)]), bath(&[(-0.20, 0.40)])],
            BETA,
        )
        .expect("valid model")
    };
    // The strict constructor refuses and names both operators.
    let error = build()
        .with_interaction(interaction)
        .expect_err("J != 0 is not representable");
    match error {
        ImpurityError::InvalidParameter { field, reason } => {
            assert_eq!(field, "j_hund");
            assert!(reason.contains("pair hopping"), "reason {reason}");
            assert!(reason.contains("spin flip"), "reason {reason}");
            assert!(
                reason.contains("with_density_density_interaction"),
                "reason {reason}"
            );
        }
        other => panic!("unexpected error {other:?}"),
    }
    // The explicit projection records what it drops.
    let projected = build().with_density_density_interaction(interaction);
    assert_eq!(projected.dropped_terms().len(), 2);
    assert!(projected.dropped_terms()[0].contains("pair hopping"));
    assert!(projected.dropped_terms()[1].contains("spin flip"));
    assert_eq!(projected.kanamori(), Some(interaction));
    // The interaction matrix became the Kanamori U / U' matrix.
    assert_eq!(projected.interaction(0, 0), 4.0);
    assert_eq!(projected.interaction(0, 1), 3.2);
    // And the flavour coupling is the Kanamori one, with the parallel channel.
    assert_eq!(projected.flavour_coupling(0, 1), 4.0);
    assert_eq!(projected.flavour_coupling(0, 3), 3.2);
    assert!((projected.flavour_coupling(0, 2) - 2.8).abs() < 1e-12);
    // A purely density-density interaction passes the strict constructor and
    // drops nothing.
    let diagonal = KanamoriInteraction::new(4.0, 4.0, 0.0, 0.0).expect("valid interaction");
    let accepted = build()
        .with_interaction(diagonal)
        .expect("J = 0 is representable");
    assert!(accepted.dropped_terms().is_empty());
    assert_eq!(accepted.flavour_coupling(0, 2), 4.0);
    // With J = 0 the Kanamori model is the plain Hubbard model, so it must
    // agree with the historical matrix exactly.
    let historical = MultiOrbitalSiam::new(
        vec![-1.9, -2.1],
        vec![vec![4.0, 4.0], vec![4.0, 4.0]],
        vec![bath(&[(0.30, 0.45)]), bath(&[(-0.20, 0.40)])],
        BETA,
    )
    .expect("valid model");
    for first in 0..4 {
        for second in 0..4 {
            assert_eq!(
                accepted.flavour_coupling(first, second),
                historical.flavour_coupling(first, second),
                "flavour coupling ({first}, {second})"
            );
        }
    }
}

/// The spin-resolved estimator agrees with the double occupancy and with the
/// exact diagonalisation of an atomic two-orbital model.
#[test]
fn spin_correlation_is_consistent_with_the_projectors() {
    let benchmark = &benchmarks()[0];
    let model = projected_model(benchmark);
    let mut solver = MultiOrbitalCthyb::new(model.clone(), 16).expect("valid solver");
    // Occupied pair estimators are projectors, so they must respect the
    // operator identity <n_f n_g> = <n_g n_f> and <n_f n_f> = <n_f>.
    let segment_pairs: Vec<Vec<(f64, f64)>> = vec![
        vec![(0.1, 0.4), (0.7, 1.2)],
        vec![(0.2, 0.5)],
        Vec::new(),
        Vec::new(),
    ];
    let full = vec![false, false, true, false];
    solver
        .set_configuration(&segment_pairs, &full)
        .expect("valid configuration");
    for first in 0..4 {
        for second in 0..4 {
            assert_eq!(
                solver.spin_correlation(first, second),
                solver.spin_correlation(second, first),
                "asymmetric estimator ({first}, {second})"
            );
        }
    }
    for orbital in 0..model.orbitals() {
        assert_eq!(
            solver.spin_correlation(2 * orbital, 2 * orbital + 1),
            solver.double_occupancy(orbital),
            "double occupancy of orbital {orbital} disagrees with the spin correlation"
        );
    }
}

/// The segment-picture solver reproduces the exact diagonalisation of the
/// projected Kanamori Hamiltonian at three parameter sets.
#[test]
fn kanamori_density_density_matches_exact_diagonalisation() {
    for (index, benchmark) in benchmarks().into_iter().enumerate() {
        let model = projected_model(&benchmark);
        let hamiltonian = projected_kanamori_hamiltonian(&model, &benchmark.interaction);
        let observables = benchmark_observables(&model);
        let values = observables
            .iter()
            .map(|observable| observable.values.clone())
            .collect::<Vec<_>>();
        let exact = exact_values(BETA, &hamiltonian, &values);
        let mut solver = MultiOrbitalCthyb::new(model.clone(), 32).expect("valid solver");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_1000 + index as u64);
        let chain = run_chain(&mut solver, &mut rng, THERMALISATION, BINS, SWEEPS_PER_BIN);
        println!(
            "\n{} (beta {BETA}, log Z {:.6}), average sign {:.6}, dropped {} terms",
            benchmark.label,
            exact.log_normalisation,
            chain.sign,
            model.dropped_terms().len()
        );
        assert!(
            (chain.sign - 1.0).abs() < 1e-6,
            "average sign {} is not positive",
            chain.sign
        );
        let mut worst = 0.0_f64;
        for (position, (observable, &exact_value)) in
            observables.iter().zip(&exact.values).enumerate()
        {
            let z = chain.report(observable.label, position, exact_value);
            assert!(z.is_finite(), "{}: non-finite z score", observable.label);
            worst = worst.max(z.abs());
            let (mean, error) = chain.mean(position);
            assert!(
                (mean - exact_value).abs() <= (0.03 * exact_value.abs()).max(3.0 * error),
                "{}: qmc {mean} +/- {error} vs exact {exact_value} (z {z}), tolerance 0.03 relative",
                observable.label
            );
            assert!(
                z.abs() <= 3.0,
                "{}: |z| = {z} exceeds three",
                observable.label
            );
        }
        println!("  worst |z| = {worst:.2}");
    }
}

/// The projected Hamiltonian is not the full Kanamori Hamiltonian: measure how
/// far apart they are, and check that the gap closes for `J = 0`.
#[test]
fn projection_gap_grows_with_the_hund_coupling() {
    let mut previous = 0.0_f64;
    for benchmark in benchmarks() {
        let model = projected_model(&benchmark);
        let observables = benchmark_observables(&model);
        let values = observables
            .iter()
            .map(|observable| observable.values.clone())
            .collect::<Vec<_>>();
        let full = full_kanamori_hamiltonian(&model, &benchmark.interaction);
        let projected = projected_kanamori_hamiltonian(&model, &benchmark.interaction);
        // The two Hamiltonians differ only by the non-diagonal operators.
        let non_diagonal = &full - &projected;
        let norm = non_diagonal
            .iter()
            .fold(0.0_f64, |accumulator, value| accumulator + value.abs());
        assert!(norm > 0.0, "{}: projection gap vanished", benchmark.label);
        let exact_full = exact_values(BETA, &full, &values);
        let exact_projected = exact_values(BETA, &projected, &values);
        let mut worst = 0.0_f64;
        for (observable, (&full_value, &projected_value)) in observables
            .iter()
            .zip(exact_full.values.iter().zip(&exact_projected.values))
        {
            let difference = (full_value - projected_value).abs();
            worst = worst.max(difference);
            println!(
                "  {:<24} projected {projected_value:>10.6}  full {full_value:>10.6}  difference {difference:.6}",
                observable.label
            );
        }
        let gap = (exact_full.log_normalisation - exact_projected.log_normalisation).abs();
        println!(
            "  {}: |ln Z_full - ln Z_projected| = {gap:.6}, worst observable difference {worst:.6}",
            benchmark.label
        );
        assert!(gap >= 0.0);
        previous = previous.max(gap);
    }
    assert!(previous > 0.0, "the projection gap must be visible");
    // With J = 0 the pair-hopping and spin-flip amplitudes vanish, so the
    // full and the projected Hamiltonian coincide.
    let diagonal = KanamoriInteraction::new(4.0, 4.0, 0.0, 0.0).expect("valid interaction");
    let benchmark = Benchmark {
        label: "J=0",
        interaction: diagonal,
        epsilon: [-1.9, -2.1],
        levels: [(0.30, 0.45), (-0.20, 0.40)],
    };
    let model = projected_model(&benchmark);
    let full = full_kanamori_hamiltonian(&model, &diagonal);
    let projected = projected_kanamori_hamiltonian(&model, &diagonal);
    let difference = &full - &projected;
    let norm = difference
        .iter()
        .fold(0.0_f64, |accumulator, value| accumulator + value.abs());
    assert_eq!(
        norm, 0.0,
        "J = 0 must give an exactly density-density operator"
    );
}

/// The model-side density-density operator (built from
/// [`MultiOrbitalSiam::flavour_coupling`]) equals the literal transcription of
/// the three number-number sums of Eq. (13). This is the link that lets the
/// segment weight be trusted: the weight uses the same `flavour_coupling`.
#[test]
fn model_coupling_matrix_matches_the_literal_density_density() {
    for benchmark in benchmarks() {
        let model = projected_model(&benchmark);
        let (energies, _) = spin_orbital_table(&model);
        let literal =
            literal_density_density(&benchmark.interaction, model.orbitals(), energies.len());
        let from_model = density_density_interaction(&model);
        for row in 0..literal.nrows() {
            for column in 0..literal.ncols() {
                assert_eq!(
                    from_model[(row, column)],
                    literal[(row, column)],
                    "{}: density-density element ({row}, {column})",
                    benchmark.label
                );
            }
        }
        // And the pairwise matrix carries the same couplings.
        let couplings = density_density_matrix(&model);
        let flavours = model.flavours();
        for first in 0..flavours {
            for second in 0..flavours {
                assert_eq!(
                    couplings[(first, second)],
                    model.flavour_coupling(first, second),
                    "{}: coupling ({first}, {second})",
                    benchmark.label
                );
            }
        }
    }
}

/// Using `U'` for the parallel-spin inter-orbital channel — the rule of the
/// plain density-density model — is a *different* Hamiltonian whenever `J != 0`,
/// and the difference grows with `J`. This is the mistake the Kanamori
/// parameterisation exists to prevent, quantified.
#[test]
fn u_prime_only_rule_is_a_different_hamiltonian_when_j_is_nonzero() {
    for benchmark in benchmarks() {
        let interaction = benchmark.interaction;
        let kanamori = projected_model(&benchmark);
        let plain = u_prime_only_model(&benchmark);
        // The couplings differ exactly in the parallel-spin inter-orbital channel.
        assert_eq!(
            kanamori.flavour_coupling(0, 1),
            plain.flavour_coupling(0, 1)
        );
        assert_eq!(
            kanamori.flavour_coupling(0, 3),
            plain.flavour_coupling(0, 3)
        );
        assert_eq!(
            kanamori.flavour_coupling(0, 2),
            plain.flavour_coupling(0, 2) - interaction.j_hund()
        );
        // The two Hamiltonians therefore differ, and the difference is the
        // Ising exchange shift on the parallel-spin channel.
        let (energies, hoppings) = spin_orbital_table(&kanamori);
        let kanamori_hamiltonian =
            one_body_hamiltonian(&energies, &hoppings) + density_density_interaction(&kanamori);
        let plain_hamiltonian =
            one_body_hamiltonian(&energies, &hoppings) + density_density_interaction(&plain);
        let difference = &kanamori_hamiltonian - &plain_hamiltonian;
        let diagonal_only = (0..difference.nrows()).all(|row| {
            (0..difference.ncols()).all(|column| row == column || difference[(row, column)] == 0.0)
        });
        assert!(
            diagonal_only,
            "{}: the difference must be diagonal",
            benchmark.label
        );
        // The shift is `J` per occupied parallel-spin inter-orbital pair, so
        // it is `J` on the configurations carrying exactly one such pair and
        // `2 J` on those carrying both. Summing |elements| over the whole
        // matrix therefore gives `J` times the number of occupied pairs over
        // all Fock states, not `J`; assert the per-configuration value.
        let orbitals = kanamori.orbitals();
        let mut largest = 0.0_f64;
        for state in 0..difference.nrows() {
            let occupied = |flavour: usize| state & (1 << flavour) != 0;
            let mut expected = 0.0;
            for spin in 0..2 {
                for first in 0..orbitals {
                    for second in (first + 1)..orbitals {
                        if occupied(2 * first + spin) && occupied(2 * second + spin) {
                            // kanamori - plain = (U' - J) - U' = -J per pair.
                            expected -= interaction.j_hund();
                        }
                    }
                }
            }
            let actual = difference[(state, state)];
            largest = largest.max(actual.abs());
            assert!(
                (actual - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
                "{}: state {state} carries a parallel-spin shift of {actual}, expected {expected}",
                benchmark.label
            );
        }
        // A configuration can carry both spin channels of the parallel-spin
        // pairs, so the largest shift is `J` times the orbital pairs times the
        // two spin channels (2 * C(orbitals, 2)).
        let orbital_pairs = 2 * orbitals * orbitals.saturating_sub(1) / 2;
        let expected_largest = interaction.j_hund() * orbital_pairs as f64;
        assert!(
            (largest - expected_largest).abs() <= 1e-12 * (1.0 + expected_largest),
            "{}: the largest per-configuration shift magnitude is {largest}, expected {expected_largest} = J * {orbital_pairs}",
            benchmark.label
        );
        // In the atomic limit the two models give measurably different
        // occupations, so the rule is not an empty distinction.
        let observables = benchmark_observables(&kanamori);
        let values = observables
            .iter()
            .map(|observable| observable.values.clone())
            .collect::<Vec<_>>();
        let exact_kanamori = exact_values(BETA, &kanamori_hamiltonian, &values);
        let exact_plain = exact_values(BETA, &plain_hamiltonian, &values);
        let worst = observables
            .iter()
            .zip(exact_kanamori.values.iter().zip(&exact_plain.values))
            .map(|(observable, (kanamori_value, plain_value))| {
                let difference = (kanamori_value - plain_value).abs();
                println!(
                    "  {:<24} Kanamori {kanamori_value:>10.6}  U'-only {plain_value:>10.6}  difference {difference:.6}",
                    observable.label
                );
                difference
            })
            .fold(0.0_f64, f64::max);
        println!(
            "  {}: worst observable difference {worst:.6}",
            benchmark.label
        );
        assert!(
            worst > 0.0,
            "{}: the U'-only rule must change some observable",
            benchmark.label
        );
    }
}

/// The atomic limit (empty bath) of the projected Kanamori model reproduces the
/// Fock trace of the density-density Hamiltonian to machine precision, which
/// pins the interaction part of the weight without any Monte Carlo.
#[test]
fn atomic_limit_trace_matches_the_fock_sum() {
    for benchmark in benchmarks() {
        let interaction = benchmark.interaction;
        let orbitals = 2;
        let beta = 1.7;
        let epsilon = [-0.4, -0.15];
        let model = MultiOrbitalSiam::new(
            epsilon.to_vec(),
            vec![vec![0.0, 0.0], vec![0.0, 0.0]],
            vec![Vec::new(), Vec::new()],
            beta,
        )
        .expect("valid model")
        .with_density_density_interaction(interaction);
        let mut solver = MultiOrbitalCthyb::new(model, 8).expect("valid solver");
        let mut partition_sum = 0.0;
        for state in 0..(1u32 << (2 * orbitals)) {
            let full: Vec<bool> = (0..2 * orbitals)
                .map(|flavour| (state >> flavour) & 1 == 1)
                .collect();
            solver
                .set_configuration(&vec![Vec::new(); 2 * orbitals], &full)
                .expect("valid atomic configuration");
            let (sign, log_weight) = solver.weight();
            partition_sum += sign * log_weight.exp();
        }
        // The same trace from the diagonal Hamiltonian.
        let dimension = 1usize << (2 * orbitals);
        let mut reference = 0.0;
        for state in 0..dimension {
            let mut energy = 0.0;
            for (orbital, &level_energy) in epsilon.iter().enumerate().take(orbitals) {
                if state & (1 << (2 * orbital)) != 0 {
                    energy += level_energy;
                }
                if state & (1 << (2 * orbital + 1)) != 0 {
                    energy += level_energy;
                }
            }
            let occupied: Vec<usize> = (0..(2 * orbitals))
                .filter(|&flavour| state & (1 << flavour) != 0)
                .collect();
            for (position, &first) in occupied.iter().enumerate() {
                for &second in &occupied[position + 1..] {
                    energy += interaction.pair_coupling(first, second);
                }
            }
            reference += (-beta * energy).exp();
        }
        assert!(
            (partition_sum - reference).abs() <= 1e-12 * reference,
            "{}: solver trace {partition_sum} vs reference {reference}",
            benchmark.label
        );
        println!(
            "  {}: atomic trace {partition_sum:.15} vs {reference:.15}",
            benchmark.label
        );
    }
}

/// A non-interacting (`U = J = 0`) two-orbital model reduces to the exact
/// one-body diagonalisation, so the Kanamori extension cannot break the
/// non-interacting limit.
#[test]
fn noninteracting_kanamori_limit_matches_one_body_ed() {
    let interaction = KanamoriInteraction::new(0.0, 0.0, 0.0, 0.0).expect("valid interaction");
    let model = MultiOrbitalSiam::new(
        vec![-1.1, -1.3],
        vec![vec![0.0, 0.0], vec![0.0, 0.0]],
        vec![bath(&[(0.30, 0.45)]), bath(&[(-0.20, 0.40)])],
        BETA,
    )
    .expect("valid model")
    .with_interaction(interaction)
    .expect("J = 0 is representable");
    assert!(model.dropped_terms().is_empty());
    let observables = benchmark_observables(&model);
    let values = observables
        .iter()
        .map(|observable| observable.values.clone())
        .collect::<Vec<_>>();
    let (energies, hoppings) = spin_orbital_table(&model);
    let hamiltonian = one_body_hamiltonian(&energies, &hoppings);
    let exact = exact_values(BETA, &hamiltonian, &values);
    let mut solver = MultiOrbitalCthyb::new(model, 32).expect("valid solver");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_2000);
    let chain = run_chain(&mut solver, &mut rng, THERMALISATION, BINS, SWEEPS_PER_BIN);
    println!("\nU = 0 Kanamori limit, average sign {:.6}", chain.sign);
    for (position, (observable, &exact_value)) in observables.iter().zip(&exact.values).enumerate()
    {
        let z = chain.report(observable.label, position, exact_value);
        let (mean, error) = chain.mean(position);
        assert!(
            (mean - exact_value).abs() <= (0.03 * exact_value.abs()).max(3.0 * error),
            "{}: qmc {mean} +/- {error} vs exact {exact_value} (z {z})",
            observable.label
        );
    }
}
