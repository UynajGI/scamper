//! Carlo.rs evaluator registration for impurity observables.

use carlo_rs::{CarloError, Evaluator};

use crate::impurity::core::operators::PhysicalAxis;
use crate::impurity::spin_boson::model::ImpurityModel;

/// Register a jackknife-safe connected susceptibility in Carlo.rs.
pub fn register_connected_susceptibility(
    evaluator: &mut Evaluator,
    name: &str,
    magnetization: &str,
    magnetization_squared: &str,
    beta: f64,
) -> Result<(), CarloError> {
    evaluator.evaluate(name, &[magnetization, magnetization_squared], move |args| {
        (&args[1] - &(&args[0] * &args[0])) * beta
    })
}

/// Register connected susceptibilities after binned measurements have been
/// accumulated. This subtraction must be done at ensemble level, not on each
/// configuration separately.
pub fn register_impurity_evaluables(
    evaluator: &mut Evaluator,
    beta: f64,
    model: &ImpurityModel,
) -> Result<(), CarloError> {
    register_connected_susceptibility(
        evaluator,
        "ChiSampledZConnected",
        "SampledMagnetizationSz",
        "SampledM2Sz",
        beta,
    )?;
    // Preserve the historical identity-basis label when it is physically Z.
    let physical = model
        .basis_transform()
        .physical_for_sampled(PhysicalAxis::Z);
    let magnetization = format!("PhysicalMagnetizationS{}", physical.axis.label());
    let squared = format!("PhysicalM2S{}", physical.axis.label());
    let name = format!("ChiPhysical{}Connected", physical.axis.label());
    register_connected_susceptibility(evaluator, &name, &magnetization, &squared, beta)?;
    if physical.axis == PhysicalAxis::Z {
        register_connected_susceptibility(
            evaluator,
            "ChiZConnected",
            "MagnetizationSz",
            "M2Sz",
            beta,
        )?;
    }
    Ok(())
}

/// Register jackknife-safe connected susceptibilities for direct and
/// cluster-improved longitudinal estimators.
pub fn register_cluster_evaluables(evaluator: &mut Evaluator, beta: f64) -> Result<(), CarloError> {
    register_connected_susceptibility(
        evaluator,
        "ClusterChiSigmaZConnected",
        "ClusterMagnetizationSigmaZ",
        "ClusterM2SigmaZ",
        beta,
    )?;
    register_connected_susceptibility(
        evaluator,
        "ClusterChiSzConnected",
        "ClusterMagnetizationSz",
        "ClusterM2Sz",
        beta,
    )?;
    register_connected_susceptibility(
        evaluator,
        "ClusterImprovedChiSigmaZConnected",
        "ClusterImprovedMagnetizationSigmaZ",
        "ClusterImprovedM2SigmaZ",
        beta,
    )?;
    register_connected_susceptibility(
        evaluator,
        "ClusterImprovedChiSzConnected",
        "ClusterImprovedMagnetizationSz",
        "ClusterImprovedM2Sz",
        beta,
    )
}
