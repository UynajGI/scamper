//! Maximum Entropy continuation validation on a synthetic two-peak spectrum.

use qmc_rs::analysis::{maximum_entropy, maximum_entropy_svd, MaxEntInput};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn gaussian(omega: f64, center: f64, width: f64) -> f64 {
    (-0.5 * ((omega - center) / width).powi(2)).exp()
        / (width * (2.0 * std::f64::consts::PI).sqrt())
}

fn synthetic_input() -> MaxEntInput {
    let beta = 20.0;
    let omega: Vec<f64> = (0..48)
        .map(|index| 0.2 + 4.8 * (index as f64 + 0.5) / 48.0)
        .collect();
    let spacing = omega[1] - omega[0];
    let taus: Vec<f64> = (0..24)
        .map(|index| (index as f64 + 0.5) * beta / 24.0)
        .collect();
    let true_spectral: Vec<f64> = omega
        .iter()
        .map(|&value| 0.7 * gaussian(value, 1.0, 0.25) + 0.3 * gaussian(value, 2.8, 0.35))
        .collect();
    let mut kernel = Vec::with_capacity(taus.len() * omega.len());
    let mut values = Vec::with_capacity(taus.len());
    for &tau in &taus {
        let mut integral = 0.0;
        for (column, &frequency) in omega.iter().enumerate() {
            let entry = (-tau * frequency).exp() / (1.0 + (-beta * frequency).exp());
            kernel.push(entry * spacing);
            integral += entry * spacing * true_spectral[column];
        }
        values.push(integral);
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
    for value in &mut values {
        let first = rng.random::<f64>().max(f64::MIN_POSITIVE);
        let second = rng.random::<f64>();
        let radius = (-2.0_f64 * first.ln()).sqrt();
        *value += 1e-4 * radius * (std::f64::consts::TAU * second).cos();
    }
    let default: Vec<f64> = omega
        .iter()
        .map(|&value| gaussian(value, 1.5, 1.0))
        .collect();
    MaxEntInput {
        omega,
        kernel,
        values,
        errors: vec![1e-4; taus.len()],
        default,
        alphas: (0..25)
            .map(|index| 1e-3 * 10.0_f64.powf(4.0 * index as f64 / 24.0))
            .collect(),
    }
}

#[test]
fn recovers_a_synthetic_two_peak_spectrum() {
    let input = synthetic_input();
    let solution = maximum_entropy(&input).expect("Maximum Entropy");
    let spacing = input.omega[1] - input.omega[0];
    let true_spectral: Vec<f64> = input
        .omega
        .iter()
        .map(|&value| 0.7 * gaussian(value, 1.0, 0.25) + 0.3 * gaussian(value, 2.8, 0.35))
        .collect();
    assert!(
        solution.chi_squared > 0.2 * 24.0 && solution.chi_squared < 5.0 * 24.0,
        "chi^2 {} is not near N",
        solution.chi_squared
    );
    assert!(solution.spectral.iter().all(|&value| value >= 0.0));
    let true_moment: f64 = input
        .omega
        .iter()
        .zip(&true_spectral)
        .map(|(frequency, value)| frequency * value * spacing)
        .sum();
    let recovered_moment: f64 = input
        .omega
        .iter()
        .zip(&solution.spectral)
        .map(|(frequency, value)| frequency * value * spacing)
        .sum();
    assert!(
        (recovered_moment - true_moment).abs() < 0.25,
        "first moment {recovered_moment} vs true {true_moment} (alpha {})",
        solution.alpha
    );
    let repeated = maximum_entropy(&input).expect("repeat");
    assert_eq!(solution, repeated);
}

#[test]
fn rejects_dimension_mismatches() {
    let input = MaxEntInput {
        omega: vec![0.0, 1.0],
        kernel: vec![1.0],
        values: vec![1.0],
        errors: vec![1.0],
        default: vec![1.0, 1.0],
        alphas: vec![1.0],
    };
    assert!(maximum_entropy(&input).is_err());
}

#[test]
fn svd_variant_recovers_the_synthetic_two_peak_spectrum() {
    let input = synthetic_input();
    let solution = maximum_entropy_svd(&input, 1e-10).expect("SVD Maximum Entropy");
    let spacing = input.omega[1] - input.omega[0];
    let true_spectral: Vec<f64> = input
        .omega
        .iter()
        .map(|&value| 0.7 * gaussian(value, 1.0, 0.25) + 0.3 * gaussian(value, 2.8, 0.35))
        .collect();
    assert!(
        solution.chi_squared > 0.2 * 24.0 && solution.chi_squared < 5.0 * 24.0,
        "chi^2 {} is not near N",
        solution.chi_squared
    );
    assert!(solution.spectral.iter().all(|&value| value >= 0.0));
    let true_moment: f64 = input
        .omega
        .iter()
        .zip(&true_spectral)
        .map(|(frequency, value)| frequency * value * spacing)
        .sum();
    let recovered_moment: f64 = input
        .omega
        .iter()
        .zip(&solution.spectral)
        .map(|(frequency, value)| frequency * value * spacing)
        .sum();
    assert!(
        (recovered_moment - true_moment).abs() < 0.25,
        "first moment {recovered_moment} vs true {true_moment} (alpha {})",
        solution.alpha
    );
}

#[test]
fn svd_rejects_invalid_rcond() {
    let input = synthetic_input();
    assert!(maximum_entropy_svd(&input, -1.0).is_err());
    assert!(maximum_entropy_svd(&input, 1.0).is_err());
}
