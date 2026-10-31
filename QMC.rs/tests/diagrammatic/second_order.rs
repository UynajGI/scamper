//! Diagnostic: single-site Holstein ED versus the second-order self-energy
//! diagram. The diagram is the building block of the planned DiagMC sampler.

use nalgebra::{Complex, DMatrix, SymmetricEigen};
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
