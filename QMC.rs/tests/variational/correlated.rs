//! Correlated-sampling validation on the 3-D harmonic trap.

use qmc_rs::variational::{
    correlated_energy, local_energy, ContinuumHamiltonian, GaussianTrap, GradBuffer, HarmonicTrap,
    Positions, DIM,
};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

const OMEGA: f64 = 1.2;

fn hamiltonian() -> ContinuumHamiltonian {
    ContinuumHamiltonian::trap_only(HarmonicTrap::new(OMEGA, [0.0; DIM]).expect("trap"))
        .expect("hamiltonian")
}

fn gaussian_configurations(
    alpha: f64,
    count: usize,
    rng: &mut Xoshiro256PlusPlus,
) -> Vec<Positions> {
    let sigma = (1.0 / (2.0 * alpha)).sqrt();
    (0..count)
        .map(|_| {
            let coordinates = (0..DIM)
                .map(|_| {
                    let first = rng.random::<f64>().max(f64::MIN_POSITIVE);
                    let second = rng.random::<f64>();
                    let radius = (-2.0_f64 * first.ln()).sqrt();
                    sigma * radius * (std::f64::consts::TAU * second).cos()
                })
                .collect();
            Positions::from_flat(coordinates).expect("position")
        })
        .collect()
}

fn mean_energy(wave_function: &GaussianTrap, configurations: &[Positions]) -> (f64, f64) {
    let mut grad = GradBuffer::new(1);
    let hamiltonian = hamiltonian();
    let mut sum = 0.0;
    let mut squared = 0.0;
    for configuration in configurations {
        let energy = local_energy(wave_function, &hamiltonian, configuration, &mut grad).value;
        sum += energy;
        squared += energy * energy;
    }
    let count = configurations.len() as f64;
    let mean = sum / count;
    let variance = (squared / count - mean * mean) * count / (count - 1.0);
    (mean, (variance / count).sqrt())
}

fn analytic_energy(alpha: f64) -> f64 {
    // GaussianTrap expectation: E_L = 3 omega^2 / (4 alpha).
    3.0 * OMEGA * OMEGA / (4.0 * alpha)
}

#[test]
fn correlated_difference_matches_analytic_and_reduces_variance() {
    let reference_alpha = 0.5;
    let target_alpha = 0.5001;
    let reference_state = GaussianTrap::new(reference_alpha, [0.0; DIM]).expect("reference");
    let target_state = GaussianTrap::new(target_alpha, [0.0; DIM]).expect("target");
    let hamiltonian = hamiltonian();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
    let configurations = gaussian_configurations(reference_alpha, 20_000, &mut rng);
    let estimate = correlated_energy(
        &reference_state,
        &target_state,
        &hamiltonian,
        &configurations,
    )
    .expect("correlated estimate");
    let expected_reference = analytic_energy(reference_alpha);
    let expected_target = analytic_energy(target_alpha);
    assert!(
        (estimate.reference - expected_reference).abs() < 0.01,
        "reference {} vs analytic {expected_reference}",
        estimate.reference
    );
    assert!(
        (estimate.target - expected_target).abs() < 0.01,
        "target {} vs analytic {expected_target}",
        estimate.target
    );
    assert!(
        (estimate.difference - (expected_target - expected_reference)).abs() < 0.002,
        "difference {} vs analytic {}",
        estimate.difference,
        expected_target - expected_reference
    );
    assert!(estimate.effective_samples > 0.0);

    // Independent estimates for the variance comparison.
    let independent_reference = gaussian_configurations(reference_alpha, 20_000, &mut rng);
    let independent_target = gaussian_configurations(target_alpha, 20_000, &mut rng);
    let (_, reference_error) = mean_energy(&reference_state, &independent_reference);
    let (_, target_error) = mean_energy(&target_state, &independent_target);
    let independent_error =
        (reference_error * reference_error + target_error * target_error).sqrt();
    assert!(
        estimate.difference_stderr < independent_error,
        "correlated stderr {} must be below independent {independent_error}",
        estimate.difference_stderr
    );

    let repeated = correlated_energy(
        &reference_state,
        &target_state,
        &hamiltonian,
        &configurations,
    )
    .expect("repeat");
    assert_eq!(estimate, repeated);
}
