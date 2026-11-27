//! Registration of the impurity derived observables.
//!
//! The `Evaluator` helpers are the only impurity code that touches the Carlo.rs
//! host contract. They live in `qmc_rs::impurity` (implemented in
//! `src/impurity/adapters/carlo.rs`) so the physics modules stay free of
//! `CarloError`; these tests pin the names and the arithmetic they register,
//! because a silently skipped registration would leave a `NaN` column in the
//! output rather than an error.

use carlo_rs::{Evaluator, ResultObservable};
use qmc_rs::impurity::{
    register_cluster_evaluables, register_connected_susceptibility, register_impurity_evaluables,
    Bath, ImpurityModel, SingleModeBath,
};
use std::collections::HashMap;

const REBIN_COUNT: usize = 8;

/// A constant-sample observable. Constant rebin means make the jackknife
/// bias-correction a no-op, so the registered value is the plain function of
/// the means and can be asserted exactly.
fn constant_observable(value: f64) -> ResultObservable<f64> {
    ResultObservable::<f64> {
        internal_bin_length: 10,
        rebin_length: 10 * REBIN_COUNT as u64,
        mean: ndarray::Array1::from_vec(vec![value]).into_dyn(),
        error: ndarray::Array1::from_vec(vec![0.0]).into_dyn(),
        covariance: None,
        autocorrelation_time: ndarray::Array1::from_vec(vec![0.5]).into_dyn(),
        rebin_means: ndarray::Array1::from_vec(vec![value; REBIN_COUNT]).into_dyn(),
    }
}

fn evaluator_with(names: &[&str], values: &[f64]) -> Evaluator {
    let observables = names
        .iter()
        .copied()
        .zip(values.iter().copied())
        .map(|(name, value)| (name.to_string(), constant_observable(value)))
        .collect::<HashMap<_, _>>();
    Evaluator::new(observables, false)
}

fn single_mode() -> Bath {
    Bath::SingleMode(SingleModeBath::new(1.0).expect("single mode bath"))
}

const CONNECTED_INGREDIENTS: [&str; 2] = ["MagnetizationSz", "M2Sz"];

#[test]
fn connected_susceptibility_registers_beta_times_the_variance() {
    let mut evaluator = evaluator_with(&CONNECTED_INGREDIENTS, &[0.3, 0.25]);
    let beta = 4.0;

    register_connected_susceptibility(
        &mut evaluator,
        "ChiZConnected",
        CONNECTED_INGREDIENTS[0],
        CONNECTED_INGREDIENTS[1],
        beta,
    )
    .expect("registration succeeds when both ingredients exist");

    let registered = evaluator
        .evaluables()
        .get("ChiZConnected")
        .expect("the derived observable must be registered");
    // beta * (<M^2> - <M>^2) = 4 * (0.25 - 0.09)
    assert!(
        (registered[0] - 0.64).abs() < 1e-12,
        "got {}",
        registered[0]
    );
}

#[test]
fn connected_susceptibility_is_idempotent_per_name() {
    let mut evaluator = evaluator_with(&CONNECTED_INGREDIENTS, &[0.3, 0.25]);
    for _ in 0..3 {
        register_connected_susceptibility(
            &mut evaluator,
            "ChiZConnected",
            CONNECTED_INGREDIENTS[0],
            CONNECTED_INGREDIENTS[1],
            4.0,
        )
        .expect("repeated registration succeeds");
    }
    assert_eq!(evaluator.evaluables().len(), 1);
}

#[test]
fn connected_susceptibility_skips_missing_ingredients() {
    // Carlo.rs logs a warning and returns Ok rather than failing, so a model
    // that never measured the ingredient leaves the column absent instead of
    // aborting the run. Pin that behaviour: silently producing nothing is the
    // documented degradation, and it must not be turned into an error here.
    let mut evaluator = evaluator_with(&["MagnetizationSz"], &[0.3]);
    register_connected_susceptibility(
        &mut evaluator,
        "ChiZConnected",
        "MagnetizationSz",
        "MissingSquared",
        4.0,
    )
    .expect("a missing ingredient is not an error");
    assert!(evaluator.evaluables().is_empty());
}

#[test]
fn impurity_evaluables_register_the_basis_aware_set() {
    let model = ImpurityModel::xxz(single_mode(), 0.0, 0.0, 0.0, None).expect("xxz model");
    let mut evaluator = evaluator_with(
        &[
            "SampledMagnetizationSz",
            "SampledM2Sz",
            "PhysicalMagnetizationSZ",
            "PhysicalM2SZ",
            "MagnetizationSz",
            "M2Sz",
        ],
        &[0.3, 0.25, 0.3, 0.25, 0.3, 0.25],
    );

    register_impurity_evaluables(&mut evaluator, 2.0, &model)
        .expect("all ingredients of an identity-basis model are present");

    let mut names: Vec<&str> = evaluator.evaluables().keys().map(String::as_str).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        [
            "ChiPhysicalZConnected",
            "ChiSampledZConnected",
            "ChiZConnected"
        ],
        "the identity-basis model registers exactly these three derived observables"
    );
    for name in &names {
        let value = evaluator.evaluables()[*name][0];
        // beta * (0.25 - 0.09) for every registered pair.
        assert!((value - 0.32).abs() < 1e-12, "{name} = {value}");
    }
}

#[test]
fn impurity_evaluables_follow_the_rotated_basis_label() {
    let model = ImpurityModel::rotated_impurity(single_mode(), 0.5, 0.0, None)
        .expect("rotated impurity model");
    let physical = model
        .basis_transform()
        .physical_for_sampled(qmc_rs::impurity::PhysicalAxis::Z);
    let label = physical.axis.label();

    let magnetization = format!("PhysicalMagnetizationS{label}");
    let squared = format!("PhysicalM2S{label}");
    let mut evaluator = evaluator_with(
        &[
            "SampledMagnetizationSz",
            "SampledM2Sz",
            magnetization.as_str(),
            squared.as_str(),
        ],
        &[0.3, 0.25, 0.3, 0.25],
    );

    register_impurity_evaluables(&mut evaluator, 2.0, &model).expect("registration succeeds");

    // The physical pair is registered under the axis the rotation maps Z onto.
    // A rotated model must not also claim the identity-basis `ChiZConnected`,
    // which would attach the wrong estimator to the same column name.
    let chi_physical = format!("ChiPhysical{label}Connected");
    assert!(evaluator.evaluables().contains_key(&chi_physical));
    assert!(evaluator.evaluables().contains_key("ChiSampledZConnected"));
    if label != "Z" {
        assert!(!evaluator.evaluables().contains_key("ChiZConnected"));
    }
}

#[test]
fn cluster_evaluables_register_all_four_estimators() {
    let mut evaluator = evaluator_with(
        &[
            "ClusterMagnetizationSigmaZ",
            "ClusterM2SigmaZ",
            "ClusterMagnetizationSz",
            "ClusterM2Sz",
            "ClusterImprovedMagnetizationSigmaZ",
            "ClusterImprovedM2SigmaZ",
            "ClusterImprovedMagnetizationSz",
            "ClusterImprovedM2Sz",
        ],
        &[0.3, 0.25, 0.3, 0.25, 0.3, 0.25, 0.3, 0.25],
    );

    register_cluster_evaluables(&mut evaluator, 2.0).expect("all cluster ingredients are present");

    let mut names: Vec<&str> = evaluator.evaluables().keys().map(String::as_str).collect();
    names.sort_unstable();
    assert_eq!(
        names,
        [
            "ClusterChiSigmaZConnected",
            "ClusterChiSzConnected",
            "ClusterImprovedChiSigmaZConnected",
            "ClusterImprovedChiSzConnected",
        ]
    );
}
