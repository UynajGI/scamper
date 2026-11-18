//! Estimators for the Trotterized TFIM.

use super::model::PimcTfimModel;
use super::state::PimcState;

/// Scalar estimators for one measurement.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PimcObservables {
    /// Uniform magnetization over all space-time sites.
    pub magnetization_z: f64,
    /// Absolute uniform magnetization.
    pub abs_magnetization_z: f64,
    /// Squared uniform magnetization.
    pub magnetization_z_squared: f64,
    /// Equal-time nearest-neighbor `sz_i sz_j`, averaged over bonds and slices
    /// (unweighted, so it is a bond correlation and not an energy).
    pub nearest_neighbor_z: f64,
    /// Coupling-weighted bond sum `-(1/(M N)) sum_s sum_b J_b sz_s,i sz_s,j`,
    /// the Ising (`zz`) part of the energy per site; it reduces to
    /// `-J * (bonds / N) * nearest_neighbor_z` for a uniform bond table and is
    /// the estimator that must see every bond's own `J_b`.
    pub exchange_energy: f64,
    /// Fraction of space-time sites in the last Wolff cluster.
    pub cluster_fraction: f64,
}

/// Measure one configuration.
pub fn measure_observables(
    model: &PimcTfimModel,
    state: &PimcState,
    cluster_size: usize,
) -> PimcObservables {
    let magnetization_z = state.magnetization();
    let nearest_neighbor_z = if model.graph().edge_count() == 0 {
        0.0
    } else {
        let mut sum = 0.0;
        for slice in 0..model.slices() {
            for edge in model.graph().edges() {
                sum += f64::from(state.spin(slice, edge.source) * state.spin(slice, edge.target));
            }
        }
        sum / (model.slices() * model.graph().edge_count()) as f64
    };
    let exchange_energy = if model.site_count() == 0 || model.graph().edge_count() == 0 {
        0.0
    } else {
        let mut sum = 0.0;
        for slice in 0..model.slices() {
            for (bond, edge) in model.graph().edges().iter().enumerate() {
                sum += model.coupling_for(bond)
                    * f64::from(state.spin(slice, edge.source) * state.spin(slice, edge.target));
            }
        }
        -sum / (model.slices() * model.site_count()) as f64
    };
    let cluster_fraction = if state.is_empty() {
        0.0
    } else {
        cluster_size as f64 / state.len() as f64
    };
    PimcObservables {
        magnetization_z,
        abs_magnetization_z: magnetization_z.abs(),
        magnetization_z_squared: magnetization_z * magnetization_z,
        nearest_neighbor_z,
        exchange_energy,
        cluster_fraction,
    }
}
