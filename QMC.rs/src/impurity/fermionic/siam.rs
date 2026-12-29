//! Single-impurity Anderson model with a finite bath.
//!
//! The impurity is orbital 0; bath levels couple to it through a real
//! hybridization `V_k`. The non-interacting impurity Green's function is
//! obtained from the eigen-decomposition of the `(K+1) x (K+1)`
//! single-particle matrix.

use nalgebra::{DMatrix, SymmetricEigen};

use crate::impurity::ImpurityError;

const FERMI_CLIP: f64 = 40.0;

/// One bath level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BathLevel {
    /// Level energy.
    pub energy: f64,
    /// Hybridization to the impurity.
    pub coupling: f64,
}

impl BathLevel {
    /// Construct a validated bath level.
    pub fn new(energy: f64, coupling: f64) -> Result<Self, ImpurityError> {
        if !energy.is_finite() {
            return Err(ImpurityError::parameter("bath energy", "must be finite"));
        }
        if !coupling.is_finite() {
            return Err(ImpurityError::parameter("bath coupling", "must be finite"));
        }
        Ok(Self { energy, coupling })
    }
}

/// Validated SIAM parameters and the non-interacting impurity Green's
/// function.
#[derive(Debug, Clone)]
pub struct SiamModel {
    impurity_energy: f64,
    interaction: f64,
    beta: f64,
    bath: Vec<BathLevel>,
    eigenvalues: Vec<f64>,
    impurity_weights: Vec<f64>,
}

impl SiamModel {
    #[cfg(feature = "hdf5")]
    pub(super) fn checkpoint_identity(&self, out: &mut Vec<u8>) {
        use crate::capabilities::snapshot::State;
        [self.impurity_energy, self.interaction, self.beta].put(out);
        self.bath.len().put(out);
        for level in &self.bath {
            [level.energy, level.coupling].put(out);
        }
        self.eigenvalues.put(out);
        self.impurity_weights.put(out);
    }

    /// Construct a model. `interaction` must be positive: CT-INT expands in
    /// `U`, and `U = 0` is the non-interacting limit.
    pub fn new(
        impurity_energy: f64,
        interaction: f64,
        beta: f64,
        bath: Vec<BathLevel>,
    ) -> Result<Self, ImpurityError> {
        Self::validate_parameters(impurity_energy, interaction, beta)?;
        for level in &bath {
            if !level.energy.is_finite() || !level.coupling.is_finite() {
                return Err(ImpurityError::parameter(
                    "bath",
                    "energies and couplings must be finite",
                ));
            }
        }
        let size = bath.len() + 1;
        let mut single_particle = DMatrix::<f64>::zeros(size, size);
        single_particle[(0, 0)] = impurity_energy;
        for (index, level) in bath.iter().enumerate() {
            let orbital = index + 1;
            single_particle[(orbital, orbital)] = level.energy;
            single_particle[(0, orbital)] = level.coupling;
            single_particle[(orbital, 0)] = level.coupling;
        }
        let eigen = SymmetricEigen::new(single_particle);
        let eigenvalues = eigen.eigenvalues.iter().copied().collect::<Vec<_>>();
        let impurity_weights = (0..size)
            .map(|level| eigen.eigenvectors[(0, level)].powi(2))
            .collect::<Vec<_>>();
        Ok(Self {
            impurity_energy,
            interaction,
            beta,
            bath,
            eigenvalues,
            impurity_weights,
        })
    }

    /// Validate scalar parameters.
    pub fn validate_parameters(
        impurity_energy: f64,
        interaction: f64,
        beta: f64,
    ) -> Result<(), ImpurityError> {
        if !impurity_energy.is_finite() {
            return Err(ImpurityError::parameter("epsilon_d", "must be finite"));
        }
        if !interaction.is_finite() || interaction <= 0.0 {
            return Err(ImpurityError::parameter(
                "U",
                format!("must be finite and positive, got {interaction}"),
            ));
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(ImpurityError::parameter(
                "beta",
                format!("must be finite and positive, got {beta}"),
            ));
        }
        Ok(())
    }

    /// Impurity energy.
    pub fn impurity_energy(&self) -> f64 {
        self.impurity_energy
    }

    /// Hubbard interaction.
    pub fn interaction(&self) -> f64 {
        self.interaction
    }

    /// Inverse temperature.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Bath levels.
    pub fn bath(&self) -> &[BathLevel] {
        &self.bath
    }

    /// Non-interacting impurity Green's function `G0(tau)` with the
    /// antiperiodic convention `G(tau + beta) = -G(tau)`.
    ///
    /// `G(0)` returns the equal-time `G(0^-) = <n_d>`, which is the
    /// contraction used on the diagonal of the CT-INT determinant.
    pub fn green_function(&self, tau: f64) -> f64 {
        let shifts = (tau / self.beta).floor() as i64;
        let time = tau.rem_euclid(self.beta);
        let sign = if shifts.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        if time.abs() < 1e-12 {
            return sign * self.equal_time_less();
        }
        sign * self.positive_time_green(time)
    }

    /// `G(0^-) = <n_d>` in the non-interacting bath.
    pub fn equal_time_less(&self) -> f64 {
        self.eigenvalues
            .iter()
            .zip(&self.impurity_weights)
            .map(|(&energy, &weight)| weight * fermi(energy, self.beta))
            .sum()
    }

    fn positive_time_green(&self, time: f64) -> f64 {
        -self
            .eigenvalues
            .iter()
            .zip(&self.impurity_weights)
            .map(|(&energy, &weight)| {
                weight * (-time * energy).exp() * (1.0 - fermi(energy, self.beta))
            })
            .sum::<f64>()
    }
}

pub(crate) fn fermi(energy: f64, beta: f64) -> f64 {
    let x = beta * energy;
    if x > FERMI_CLIP {
        0.0
    } else if x < -FERMI_CLIP {
        1.0
    } else {
        1.0 / (1.0 + x.exp())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_limit_green_function_is_the_two_level_spectral_sum() {
        let beta = 2.0;
        let energy = 0.3;
        let model = SiamModel::new(energy, 1.0, beta, Vec::new()).expect("model");
        let occupation = fermi(energy, beta);
        assert!((model.green_function(0.0) - occupation).abs() < 1e-12);
        let half = beta / 2.0;
        let expected = -(-half * energy).exp() * (1.0 - occupation);
        assert!((model.green_function(half) - expected).abs() < 1e-12);
        assert!((model.green_function(-half) + model.green_function(half)).abs() < 1e-12);
        assert!(
            (model.green_function(beta - 1e-9) + model.green_function(0.0)).abs() < 1e-6,
            "antiperiodic boundary"
        );
    }

    #[test]
    fn two_level_bath_reproduces_its_spectral_sum() {
        let model = SiamModel::new(
            -0.5,
            1.0,
            2.0,
            vec![BathLevel::new(0.0, 0.5).expect("bath")],
        )
        .expect("model");
        let tau = 0.37;
        // Direct 2x2 eigen-decomposition reference.
        let h = DMatrix::<f64>::from_row_slice(2, 2, &[-0.5, 0.5, 0.5, 0.0]);
        let eigen = SymmetricEigen::new(h);
        let expected = -(0..2)
            .map(|level| {
                eigen.eigenvectors[(0, level)].powi(2)
                    * (-tau * eigen.eigenvalues[level]).exp()
                    * (1.0 - fermi(eigen.eigenvalues[level], 2.0))
            })
            .sum::<f64>();
        assert!((model.green_function(tau) - expected).abs() < 1e-12);
    }
}
