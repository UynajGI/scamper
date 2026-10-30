//! Diagrammatic self-energy of the single-site Holstein model.
//!
//! `H = epsilon n + Omega b^dag b + g n (b^dag + b)`. The self-energy is
//! expanded in `g`. The `g^2` tadpole is the polaron shift `-g^2/Omega`;
//! the sunset diagram is
//!
//! `Sigma_sunset(iw_n) = -g^2 (1/beta) sum_m D(i nu_m) G0(iw_n - i nu_m)`,
//!
//! with `D(i nu) = 2 Omega / ((i nu)^2 - Omega^2)` and
//! `G0(z) = 1/(z - epsilon)`. Validated against phonon-Fock ED at small `g`.

use nalgebra::Complex;

use super::DiagrammaticError;

/// Validated single-site Holstein parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HolsteinModel {
    epsilon: f64,
    omega: f64,
    coupling: f64,
    beta: f64,
}

impl HolsteinModel {
    /// Build a model.
    pub fn new(
        epsilon: f64,
        omega: f64,
        coupling: f64,
        beta: f64,
    ) -> Result<Self, DiagrammaticError> {
        if !epsilon.is_finite() {
            return Err(DiagrammaticError::parameter("epsilon", "must be finite"));
        }
        if !omega.is_finite() || omega <= 0.0 {
            return Err(DiagrammaticError::parameter(
                "omega",
                "must be finite and positive",
            ));
        }
        if !coupling.is_finite() || coupling < 0.0 {
            return Err(DiagrammaticError::parameter(
                "g",
                "must be finite and non-negative",
            ));
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(DiagrammaticError::parameter("beta", "must be positive"));
        }
        Ok(Self {
            epsilon,
            omega,
            coupling,
            beta,
        })
    }

    /// Impurity energy.
    pub const fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Phonon frequency.
    pub const fn omega(&self) -> f64 {
        self.omega
    }

    /// Electron-phonon coupling.
    pub const fn coupling(&self) -> f64 {
        self.coupling
    }

    /// Inverse temperature.
    pub const fn beta(&self) -> f64 {
        self.beta
    }

    /// Polaron tadpole `-g^2 / Omega`.
    pub fn tadpole_self_energy(&self) -> f64 {
        -self.coupling * self.coupling / self.omega
    }

    /// Self-consistent Born (rainbow) self-energy on a positive fermionic
    /// Matsubara grid: `Sigma = tadpole + g^2 (1/beta) sum_m D(i nu_m)
    /// G(iw - i nu_m)`, `G = 1/(iw - epsilon - Sigma)`. The negative
    /// frequencies use the particle-hole symmetry `G(-i w) = -G(i w)`,
    /// which holds for the symmetric Holstein model at `epsilon = 0`.
    pub fn self_consistent_self_energy(
        &self,
        frequencies: usize,
        fermionic_cutoff: i64,
        bosonic_cutoff: i64,
    ) -> Vec<Complex<f64>> {
        let size = fermionic_cutoff.max(frequencies as i64) as usize;
        let frequencies_grid: Vec<Complex<f64>> = (0..size)
            .map(|n| Complex::new(0.0, (2 * n + 1) as f64 * std::f64::consts::PI / self.beta))
            .collect();
        let phonons: Vec<Complex<f64>> = (-bosonic_cutoff..=bosonic_cutoff)
            .map(|m| {
                let nu = 2.0 * m as f64 * std::f64::consts::PI / self.beta;
                Complex::new(2.0 * self.omega, 0.0)
                    / Complex::new(-(nu * nu) - self.omega * self.omega, 0.0)
            })
            .collect();
        let tadpole = self.tadpole_self_energy();
        let mut sigma = vec![Complex::new(tadpole, 0.0); size];
        let mut green = vec![Complex::new(0.0, 0.0); size];
        for _ in 0..2_000 {
            for index in 0..size {
                green[index] = Complex::new(1.0, 0.0)
                    / (frequencies_grid[index] - self.epsilon - sigma[index]);
            }
            let mut change: f64 = 0.0;
            for (index, sigma_value) in sigma.iter_mut().enumerate() {
                let mut convolution = Complex::new(0.0, 0.0);
                for (position, &phonon) in phonons.iter().enumerate() {
                    let bosonic = position as isize - bosonic_cutoff as isize;
                    let target = index as isize - bosonic;
                    let value = if target >= 0 {
                        if target as usize >= size {
                            continue;
                        }
                        green[target as usize]
                    } else {
                        let positive = (-target - 1) as usize;
                        if positive >= size {
                            continue;
                        }
                        -green[positive]
                    };
                    convolution += phonon * value;
                }
                let new_sigma = Complex::new(tadpole, 0.0)
                    + self.coupling * self.coupling * convolution / self.beta;
                change = change.max((new_sigma - *sigma_value).norm());
                *sigma_value = new_sigma;
            }
            if change < 1e-12 {
                break;
            }
        }
        sigma.into_iter().take(frequencies).collect()
    }

    /// `g^2` sunset self-energy at fermionic Matsubara index `n`.
    pub fn sunset_self_energy(&self, index: usize, bosonic_cutoff: i64) -> Complex<f64> {
        let matsubara = (2 * index + 1) as f64 * std::f64::consts::PI / self.beta;
        let mut sum = Complex::new(0.0, 0.0);
        for m in -bosonic_cutoff..=bosonic_cutoff {
            let nu = 2.0 * m as f64 * std::f64::consts::PI / self.beta;
            let bare = Complex::new(0.0, matsubara - nu) - self.epsilon;
            let phonon = Complex::new(2.0 * self.omega, 0.0)
                / Complex::new(-(nu * nu) - self.omega * self.omega, 0.0);
            sum += phonon / bare;
        }
        -self.coupling * self.coupling * sum / self.beta
    }
}

/// Tadpole plus sunset self-energy for the first `frequencies` fermionic
/// Matsubara frequencies.
pub fn second_order_self_energy(
    model: &HolsteinModel,
    frequencies: usize,
    bosonic_cutoff: i64,
) -> Vec<Complex<f64>> {
    let tadpole = model.tadpole_self_energy();
    (0..frequencies)
        .map(|index| Complex::new(tadpole, 0.0) + model.sunset_self_energy(index, bosonic_cutoff))
        .collect()
}
