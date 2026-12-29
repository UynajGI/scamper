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
    /// Squared space-time magnetization density.
    pub magnetization_z_squared: f64,
    /// Fourth power of the space-time magnetization density.
    pub magnetization_z_fourth: f64,
    /// Mean of the squared magnetization densities of individual slices.
    pub equal_time_magnetization_squared: f64,
    /// Mean of the fourth powers of the individual slice densities.
    pub equal_time_magnetization_fourth: f64,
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
    let mut spin_sum = 0.0;
    let mut layer_m2 = 0.0;
    let mut layer_m4 = 0.0;
    let mut bond_sum = 0.0;
    let mut weighted_sum = 0.0;
    for spins in state.spins().chunks_exact(model.site_count()) {
        let sum = spins.iter().map(|&spin| f64::from(spin)).sum::<f64>();
        spin_sum += sum;
        let m2 = (sum / model.site_count() as f64).powi(2);
        layer_m2 += m2;
        layer_m4 += m2 * m2;
        for (bond, edge) in model.graph().edges().iter().enumerate() {
            let product = f64::from(spins[edge.source] * spins[edge.target]);
            bond_sum += product;
            weighted_sum += model.coupling_for(bond) * product;
        }
    }
    let magnetization_z = spin_sum / state.len() as f64;
    let nearest_neighbor_z = if model.graph().edge_count() == 0 {
        0.0
    } else {
        bond_sum / (model.slices() * model.graph().edge_count()) as f64
    };
    let exchange_energy = -weighted_sum / state.len() as f64;
    let cluster_fraction = if state.is_empty() {
        0.0
    } else {
        cluster_size as f64 / state.len() as f64
    };
    PimcObservables {
        magnetization_z,
        abs_magnetization_z: magnetization_z.abs(),
        magnetization_z_squared: magnetization_z * magnetization_z,
        magnetization_z_fourth: magnetization_z.powi(4),
        equal_time_magnetization_squared: layer_m2 / model.slices() as f64,
        equal_time_magnetization_fourth: layer_m4 / model.slices() as f64,
        nearest_neighbor_z,
        exchange_energy,
        cluster_fraction,
    }
}
