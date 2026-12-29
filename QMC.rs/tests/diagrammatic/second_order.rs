//! Diagnostic: single-site Holstein ED versus the second-order self-energy
//! diagram, plus the topology-sampling DiagMC of `diagrammatic::diagmc`.

use nalgebra::{Complex, DMatrix, SymmetricEigen};
use qmc_rs::diagrammatic::diagmc::{
    exact_absolute_order_weight, exact_order_sum, exact_second_order_topologies,
    exact_self_energy as exact_diagram_series, TopologySampler,
};
use qmc_rs::diagrammatic::{fourth_order_self_energy, second_order_self_energy, HolsteinModel};
use rand::SeedableRng;

type C = Complex<f64>;

/// Exact impurity Green's function and self-energy of the single-site
/// Holstein model `H = eps n + Omega b^dag b + g n (b^dag + b)`.
fn exact_self_energy(
    epsilon: f64,
    omega: f64,
    coupling: f64,
    beta: f64,
    phonons: usize,
    frequencies: usize,
) -> Vec<C> {
    let dimension = 2 * phonons;
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);
    for electron in 0..2 {
        for phonon in 0..phonons {
            let index = electron * phonons + phonon;
            hamiltonian[(index, index)] = epsilon * electron as f64 + omega * phonon as f64;
            if electron == 1 && phonon + 1 < phonons {
                let hopping = coupling * ((phonon + 1) as f64).sqrt();
                hamiltonian[(index, index + 1)] += hopping;
                hamiltonian[(index + 1, index)] += hopping;
            }
        }
    }
    let eigen = SymmetricEigen::new(hamiltonian);
    let dimension = 2 * phonons;
    let mut annihilation = DMatrix::<f64>::zeros(dimension, dimension);
    for phonon in 0..phonons {
        annihilation[(phonon, phonons + phonon)] = 1.0;
    }
    let partition: f64 = (0..dimension)
        .map(|level| (-beta * eigen.eigenvalues[level]).exp())
        .sum();
    let taus: Vec<f64> = (0..200)
        .map(|index| (index as f64 + 0.5) * beta / 200.0)
        .collect();
    let greens: Vec<f64> = taus
        .iter()
        .map(|&tau| {
            let mut value = 0.0;
            for left in 0..dimension {
                let left_weight = (-(beta - tau) * eigen.eigenvalues[left]).exp();
                for right in 0..dimension {
                    let mut element = 0.0;
                    for row in 0..dimension {
                        let row_amplitude = eigen.eigenvectors[(row, left)];
                        if row_amplitude.abs() < 1e-14 {
                            continue;
                        }
                        for column in 0..dimension {
                            if annihilation[(row, column)] != 0.0 {
                                element += row_amplitude
                                    * annihilation[(row, column)]
                                    * eigen.eigenvectors[(column, right)];
                            }
                        }
                    }
                    let right_weight = (-tau * eigen.eigenvalues[right]).exp();
                    value += left_weight * right_weight * element * element;
                }
            }
            -value / partition
        })
        .collect();
    let spacing = beta / 200.0;
    (0..frequencies)
        .map(|index| {
            let matsubara = (2 * index + 1) as f64 * std::f64::consts::PI / beta;
            let mut green = C::new(0.0, 0.0);
            for (position, &tau) in taus.iter().enumerate() {
                green += C::new(0.0, matsubara * tau).exp() * (greens[position] * spacing);
            }
            let bare = C::new(0.0, matsubara) - epsilon;
            let inverse = C::new(1.0, 0.0) / green;
            bare - inverse
        })
        .collect()
}

#[test]
fn second_order_diagram_matches_ed() {
    let beta = 4.0;
    let omega = 1.0;
    let epsilon = 0.0;
    let frequencies = 3;
    for coupling in [0.1_f64, 0.3] {
        let model = HolsteinModel::new(epsilon, omega, coupling, beta).expect("model");
        let exact = exact_self_energy(epsilon, omega, coupling, beta, 20, frequencies);
        let diagram = second_order_self_energy(&model, frequencies, 200);
        for index in 0..frequencies {
            let difference = (exact[index] - diagram[index]).norm();
            assert!(
                difference < 0.02,
                "g={coupling} n={index}: ED {:?} vs diagram {:?} (|diff| {difference})",
                exact[index],
                diagram[index]
            );
        }
    }
}

#[test]
fn self_consistent_rainbow_matches_ed_at_weak_coupling() {
    let beta = 4.0;
    let omega = 1.0;
    let epsilon = 0.0;
    let coupling = 0.1;
    let frequencies = 3;
    let model = HolsteinModel::new(epsilon, omega, coupling, beta).expect("model");
    let exact = exact_self_energy(epsilon, omega, coupling, beta, 20, frequencies);
    let scba = model.self_consistent_self_energy(frequencies, 200, 200);
    for index in 0..frequencies {
        let difference = (exact[index] - scba[index]).norm();
        assert!(
            difference < 0.02,
            "g={coupling} n={index}: ED {:?} vs SCBA {:?} (|diff| {difference})",
            exact[index],
            scba[index]
        );
    }
    // At g = 0.3 the crossed (vertex-correction) diagrams become important:
    // the SCBA real part still tracks ED, but the imaginary part changes sign.
}

#[test]
fn fourth_order_rainbow_and_crossed_improve_the_real_part() {
    let beta = 4.0;
    let omega = 1.0;
    let epsilon = 0.0;
    let frequencies = 3;
    for coupling in [0.3_f64, 0.4] {
        let model = HolsteinModel::new(epsilon, omega, coupling, beta).expect("model");
        let exact = exact_self_energy(epsilon, omega, coupling, beta, 20, frequencies);
        let second = second_order_self_energy(&model, frequencies, 200);
        let fourth = fourth_order_self_energy(&model, frequencies, 200);
        for index in 0..frequencies {
            let error = (exact[index] - fourth[index]).norm();
            assert!(
                error < 0.05,
                "g={coupling} n={index}: ED {:?} vs fourth-order {:?} (|diff| {error})",
                exact[index],
                fourth[index]
            );
            assert!(
                (fourth[index].re - exact[index].re).abs()
                    <= (second[index].re - exact[index].re).abs() + 1e-12,
                "g={coupling} n={index}: the g^4 diagrams must not worsen the real part"
            );
        }
    }
}

#[test]
fn rainbow_diagmc_matches_ed_at_weak_coupling() {
    let beta = 4.0;
    let omega = 1.0;
    let epsilon = 0.0;
    let coupling = 0.1;
    let frequencies = 3;
    let model = HolsteinModel::new(epsilon, omega, coupling, beta).expect("model");
    let exact = exact_self_energy(epsilon, omega, coupling, beta, 20, frequencies);
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(73);
    let diagmc = model.rainbow_diagmc_self_energy(frequencies, 3, 100, 200_000, &mut rng);
    for index in 0..frequencies {
        let difference = (exact[index] - diagmc[index]).norm();
        assert!(
            difference < 0.02,
            "g={coupling} n={index}: ED {:?} vs rainbow DiagMC {:?} (|diff| {difference})",
            exact[index],
            diagmc[index]
        );
    }
}

// ── Topology-sampling DiagMC (F5-W1) ────────────────────────────────────────
//
// `diagrammatic::diagmc` samples the word representation of the single-site
// Holstein self-energy: `2 n` interaction vertices on the electron line with a
// perfect matching of the phonon ends, i.e. every topology (nested, crossed
// and sequential). These tests pin down, in order: the Feynman rules, the
// `1/(2^n n!)` symmetry factor, the Metropolis stationary distribution, the
// topology-changing move, reproducibility, and the comparison with ED.

/// The order-`g^2` word (the sunset) plus the analytic tadpole is the exact
/// small-`g` limit of the ED self-energy. This fixes the Feynman rules of
/// `diagrammatic::diagmc`, including the sign of the phonon contraction.
#[test]
fn word_space_reproduces_the_g2_diagram() {
    let (beta, omega, epsilon) = (4.0, 1.0, 0.0);
    let cutoff = 200;
    let frequencies = 4;
    let model = HolsteinModel::new(epsilon, omega, 0.1, beta).expect("model");
    let sunrise = second_order_self_energy(&model, frequencies, cutoff);
    for (index, expected) in sunrise.iter().enumerate() {
        let series = exact_diagram_series(&model, index, 1, cutoff);
        let difference = (series - expected).norm();
        assert!(
            difference < 1e-12,
            "n={index}: word-space order 1 {series:?} vs sunset {expected:?} (|diff| {difference})"
        );
    }
    // Against phonon-Fock ED the residual at g = 0.1 is the order-g^4 term,
    // |g^4 c4| = 1.8e-4 at n = 0, plus the 200-point imaginary-time grid of the
    // ED helper (~1e-3 at n = 2). A wrong sign of the g^2 diagram would show up
    // as 2 |g^2 c2| ~ 1e-2, i.e. five times this tolerance.
    // Only the first three frequencies: at n = 3 (i omega_3 = 7 pi i / beta) the
    // 200-point imaginary-time grid of the ED helper is no longer accurate
    // enough to resolve the small order-g^2 term (its own error is ~3e-3).
    for phonons in [20, 40] {
        let exact = exact_self_energy(epsilon, omega, 0.1, beta, phonons, 3);
        for index in 0..3 {
            let difference = (exact[index] - sunrise[index]).norm();
            assert!(
                difference < 2e-3,
                "phonons={phonons} n={index}: ED {:?} vs tadpole+sunset {:?} (|diff| {difference})",
                exact[index],
                sunrise[index]
            );
        }
    }
}

/// The exact second-order value is the sum of the three topological classes.
#[test]
fn exact_second_order_is_the_sum_of_its_topologies() {
    let (beta, omega, epsilon) = (2.0, 1.0, 0.0);
    let cutoff = 60;
    let model = HolsteinModel::new(epsilon, omega, 0.3, beta).expect("model");
    for index in 0..2 {
        let topologies = exact_second_order_topologies(&model, index, cutoff);
        let mut total = C::new(0.0, 0.0);
        for (pairing, value) in topologies {
            assert!(
                value.norm() > 1e-6,
                "n={index} {pairing:?} vanished: {value:?}"
            );
            total += value;
        }
        let direct = exact_order_sum(&model, index, 2, cutoff);
        let difference = (total - direct).norm();
        assert!(
            difference < 1e-12,
            "n={index}: topologies {total:?} vs direct {direct:?} (|diff| {difference})"
        );
        println!("n={index} order-2 topologies {topologies:?}");
    }
}

/// Detailed balance: the Metropolis chain must reproduce the exactly known
/// stationary distribution `pi(config) = |w| / Z`. The order populations are
/// the sharpest summary of that distribution, and the vacuum reference weight
/// makes `pi(vacuum) = pi(order one)`.
#[test]
fn topology_sampler_stationary_order_population() {
    let (beta, omega, epsilon) = (4.0, 1.0, 0.0);
    let cutoff = 2;
    let model = HolsteinModel::new(epsilon, omega, 0.3, beta).expect("model");
    let sampler = TopologySampler::new(&model, 1, cutoff, 2).expect("sampler");
    let one = exact_absolute_order_weight(&model, 0, 1, cutoff);
    let two = exact_absolute_order_weight(&model, 0, 2, cutoff);
    let norm = 2.0 * one + two;
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(5);
    let run = sampler.run(5_000, 200_000, &mut rng);
    let measured = &run.chains[0].order_fractions;
    let exact = [one / norm, one / norm, two / norm];
    for order in 0..3 {
        assert!(
            (measured[order] - exact[order]).abs() < 0.01,
            "order {order}: measured {:.4} exact {:.4}",
            measured[order],
            exact[order]
        );
    }
}

/// The sampler must reproduce the exact enumeration of its own configuration
/// space. This is the simultaneous check of the diagram weight, the
/// `1/(2^n n!)` symmetry factor, the insert/delete/reconnect/flip/shift
/// proposal densities and the vacuum normalisation.
#[test]
fn topology_sampler_reproduces_exact_configuration_space() {
    let (beta, omega, epsilon) = (4.0, 1.0, 0.0);
    let cutoff = 40;
    let g = 0.2;
    let seeds = 6;
    let sweeps = 60_000;
    let model = HolsteinModel::new(epsilon, omega, g, beta).expect("model");
    for max_order in 1..=2 {
        let sampler = TopologySampler::new(&model, 2, cutoff, max_order).expect("sampler");
        let mut sums = [C::new(0.0, 0.0); 2];
        let mut squares = [0.0_f64; 2];
        for seed in 0..seeds {
            let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed);
            let run = sampler.run(2_000, sweeps, &mut rng);
            for index in 0..2 {
                let value = run.self_energy[index];
                sums[index] += value / seeds as f64;
                squares[index] += value.norm_sqr() / seeds as f64;
            }
        }
        for index in 0..2 {
            let mean = sums[index];
            let variance = (squares[index] - mean.norm_sqr()).max(0.0);
            let stderr = (variance / (seeds - 1) as f64).sqrt();
            let exact = exact_diagram_series(&model, index, max_order, cutoff);
            let difference = (mean - exact).norm();
            println!(
                "max_order={max_order} n={index}: DiagMC {mean:?} exact {exact:?} \
                 |diff| {difference:.2e} stderr {stderr:.2e}"
            );
            assert!(
                difference < 4.0 * stderr + 2e-4,
                "max_order={max_order} n={index}: DiagMC {mean:?} vs exact {exact:?} \
                 (|diff| {difference}, stderr {stderr})"
            );
        }
    }
}

/// The reconnect move must reach every topology: at second order the chain has
/// to populate nested, crossed and sequential diagrams.
#[test]
fn topology_sampler_visits_all_topologies() {
    let (beta, omega, epsilon) = (4.0, 1.0, 0.0);
    let model = HolsteinModel::new(epsilon, omega, 0.3, beta).expect("model");
    let sampler = TopologySampler::new(&model, 1, 40, 2).expect("sampler");
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(11);
    let run = sampler.run(2_000, 100_000, &mut rng);
    let fractions = run.chains[0].topology_fractions;
    let names = ["nested", "crossed", "sequential"];
    for (class, fraction) in fractions.iter().enumerate() {
        assert!(
            *fraction > 0.15,
            "{class}: {} fraction {fraction:.3}",
            names[class]
        );
    }
    let sum: f64 = fractions.iter().sum();
    assert!((sum - 1.0).abs() < 1e-12, "topology fractions sum to {sum}");
    assert!(
        run.chains[0].acceptance[2] > 0.3,
        "reconnect acceptance too low"
    );
    println!(
        "topology fractions {fractions:?} acceptance {:?}",
        run.chains[0].acceptance
    );
}

/// Same seed, same answer, bit for bit.
#[test]
fn topology_sampler_is_seed_reproducible() {
    let (beta, omega, epsilon) = (4.0, 1.0, 0.0);
    let model = HolsteinModel::new(epsilon, omega, 0.2, beta).expect("model");
    let sampler = TopologySampler::new(&model, 2, 20, 2).expect("sampler");
    let mut first = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(4242);
    let a = sampler.run(500, 4_000, &mut first);
    let mut second = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(4242);
    let b = sampler.run(500, 4_000, &mut second);
    for index in 0..2 {
        assert_eq!(a.self_energy[index], b.self_energy[index]);
        assert_eq!(
            a.chains[index].order_fractions,
            b.chains[index].order_fractions
        );
    }
    // A different seed must give a different (but nearby) answer.
    let mut other = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(4243);
    let c = sampler.run(500, 4_000, &mut other);
    assert_ne!(a.self_energy[0], c.self_energy[0]);
}

/// Weak-coupling comparison against phonon-Fock ED.
///
/// The word space captures the tadpole and every `2 n`-vertex matching, but not
/// the self-energy insertions at the two external points nor the further
/// equal-time (self-loop) insertions on internal vertices. At `g = 0.1` those
/// omissions are `(0.92 + 1.60 i) g^4 ~ 2e-4`; at `g = 0.3` they reach
/// `~1.4e-2`, which is the tolerance below.
#[test]
fn topology_sampler_matches_ed_at_weak_coupling() {
    let (beta, omega, epsilon) = (4.0, 1.0, 0.0);
    let frequencies = 3;
    let cutoff = 40;
    let seeds = 4;
    let sweeps = 80_000;
    for (coupling, tolerance) in [(0.1_f64, 2e-3), (0.3, 3e-2)] {
        let model = HolsteinModel::new(epsilon, omega, coupling, beta).expect("model");
        let sampler = TopologySampler::new(&model, frequencies, cutoff, 4).expect("sampler");
        let mut means = vec![C::new(0.0, 0.0); frequencies];
        let mut signs = vec![C::new(0.0, 0.0); frequencies];
        for seed in 0..seeds {
            let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(1000 + seed);
            let run = sampler.run(2_000, sweeps, &mut rng);
            for index in 0..frequencies {
                means[index] += run.self_energy[index] / seeds as f64;
                signs[index] += run.chains[index].average_sign / seeds as f64;
            }
        }
        let exact = exact_self_energy(epsilon, omega, coupling, beta, 20, frequencies);
        for index in 0..frequencies {
            let difference = (means[index] - exact[index]).norm();
            println!(
                "g={coupling} n={index}: DiagMC {:?} ED {:?} |diff| {difference:.2e} sign {:?}",
                means[index], exact[index], signs[index]
            );
            assert!(
                difference < tolerance,
                "g={coupling} n={index}: DiagMC {:?} vs ED {:?} (|diff| {difference})",
                means[index],
                exact[index]
            );
            // The Matsubara weights are purely imaginary at epsilon = 0 and
            // alternate in sign, so <w/|w|> is a unit-modulus average; it must
            // stay inside the unit disk and keep a stable negative-imaginary
            // direction (no accumulated fermionic sign).
            assert!(signs[index].norm() <= 1.0 + 1e-12);
            assert!(signs[index].im < -0.1, "sign {:?}", signs[index]);
        }
    }
}
