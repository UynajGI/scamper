//! Quantum quasi-Monte Carlo validation for the Trotterized path integral.

use qmc_rs::diagrammatic::PathIntegralModel;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn dense_partition(model: &PathIntegralModel) -> f64 {
    let slices = model.slices();
    assert_eq!(slices, 2, "the dense reference is for two beads");
    let delta_tau = model.beta() / slices as f64;
    let kinetic = model.mass() / delta_tau;
    let potential = delta_tau * model.mass() * model.omega() * model.omega();
    let a00 = 2.0 * kinetic + potential;
    let a01 = -2.0 * kinetic;
    let extent = 6.0_f64;
    let points = 801;
    let step = 2.0 * extent / (points - 1) as f64;
    let prefactor = (model.mass() / (std::f64::consts::TAU * delta_tau)).powf(0.5 * slices as f64);
    let mut sum = 0.0;
    for left in 0..points {
        let x0 = -extent + left as f64 * step;
        for right in 0..points {
            let x1 = -extent + right as f64 * step;
            let quadratic = 0.5 * (a00 * x0 * x0 + 2.0 * a01 * x0 * x1 + a00 * x1 * x1);
            let quartic = model.quartic() * (x0.powi(4) + x1.powi(4));
            sum += (-quadratic - delta_tau * quartic).exp();
        }
    }
    prefactor * sum * step * step
}

#[test]
fn gaussian_partition_is_normalized() {
    let model = PathIntegralModel::new(1.0, 1.0, 0.0, 4.0, 8).expect("model");
    let analytic = model.gaussian_partition().expect("analytic");
    let quasi = model.quasi_monte_carlo_partition(10_000).expect("quasi");
    assert!(
        (quasi - analytic).abs() < 1e-10,
        "quasi {quasi} vs analytic {analytic}"
    );
}

#[test]
fn anharmonic_matches_dense_grid() {
    let model = PathIntegralModel::new(1.0, 1.0, 0.1, 4.0, 2).expect("model");
    let reference = dense_partition(&model);
    let quasi = model.quasi_monte_carlo_partition(200_000).expect("quasi");
    assert!(
        (quasi - reference).abs() / reference < 0.005,
        "quasi {quasi} vs dense {reference}"
    );
}

#[test]
fn quasi_matches_pseudo_random() {
    let model = PathIntegralModel::new(1.0, 1.0, 0.1, 4.0, 8).expect("model");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
    let pseudo = model
        .pseudo_random_partition(200_000, &mut rng)
        .expect("pseudo");
    let quasi = model.quasi_monte_carlo_partition(200_000).expect("quasi");
    assert!(
        (quasi - pseudo).abs() / pseudo < 0.01,
        "quasi {quasi} vs pseudo {pseudo}"
    );
}

#[test]
fn rejects_invalid_parameters() {
    assert!(PathIntegralModel::new(0.0, 1.0, 0.0, 4.0, 8).is_err());
    assert!(PathIntegralModel::new(1.0, 0.0, 0.0, 4.0, 8).is_err());
    assert!(PathIntegralModel::new(1.0, 1.0, -1.0, 4.0, 8).is_err());
    assert!(PathIntegralModel::new(1.0, 1.0, 0.0, 4.0, 1).is_err());
}
