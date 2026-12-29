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
use rand::{Rng, RngExt};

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

    /// Polaron shift `-g^2 / Omega`, exact and temperature independent.
    ///
    /// This is not the free-boson equal-time contraction
    /// `-g^2 <(b^dag + b)^2> = -g^2 coth(beta Omega / 2)`; the two differ by a
    /// factor `Omega` and by the thermal factor.  The shift is exact at every
    /// temperature because completing the square,
    /// `Omega b^dag b + g n (b^dag + b) = Omega (b + g n / Omega)^dag
    /// (b + g n / Omega) - g^2 n^2 / Omega`, lowers the `n = 1` sector by
    /// exactly `g^2 / Omega` for all `beta`.  Using the contraction instead
    /// breaks the dressed-tadpole identity checked by
    /// `diagrammatic::diagmc::tests::tadpole_chain_reproduces_the_exact_g4_imaginary_part`
    /// (measured: the `g^4` imaginary part moves from `-0.15375` to
    /// `-0.25021` at `Omega = 1`, `beta = 4`, i.e. far outside the `1e-3`
    /// anchor), which is the reliable statement here: the anchor table is the
    /// arbiter, not a plausibility argument about contractions.
    pub fn tadpole_self_energy(&self) -> f64 {
        -self.coupling * self.coupling / self.omega
    }

    /// Rainbow DiagMC self-energy in Matsubara space. Sums the nested
    /// rainbow diagrams to `orders` phonon lines and samples the internal
    /// bosonic frequencies for orders above two. The crossed
    /// (vertex-correction) diagrams are not sampled.
    pub fn rainbow_diagmc_self_energy(
        &self,
        frequencies: usize,
        orders: usize,
        bosonic_cutoff: i64,
        samples: usize,
        rng: &mut impl Rng,
    ) -> Vec<Complex<f64>> {
        let beta = self.beta;
        let volume = (2 * bosonic_cutoff + 1) as f64;
        let tadpole = self.tadpole_self_energy();
        let bosonic: Vec<(Complex<f64>, f64)> = (-bosonic_cutoff..=bosonic_cutoff)
            .map(|m| {
                let nu = 2.0 * m as f64 * std::f64::consts::PI / beta;
                (
                    Complex::new(2.0 * self.omega, 0.0)
                        / Complex::new(-(nu * nu) - self.omega * self.omega, 0.0),
                    nu,
                )
            })
            .collect();
        let green = |omega: Complex<f64>| Complex::new(1.0, 0.0) / (omega - self.epsilon);
        (0..frequencies)
            .map(|index| {
                let omega = Complex::new(0.0, (2 * index + 1) as f64 * std::f64::consts::PI / beta);
                let mut total = Complex::new(tadpole, 0.0);
                for order in 1..=orders {
                    let power = (-self.coupling * self.coupling).powi(order as i32);
                    let sum = if order == 1 {
                        let mut value = Complex::new(0.0, 0.0);
                        for &(phonon, nu) in &bosonic {
                            value += phonon * green(omega - Complex::new(0.0, nu));
                        }
                        value
                    } else if order == 2 {
                        let mut value = Complex::new(0.0, 0.0);
                        for &(first, nu1) in &bosonic {
                            let after_first = omega - Complex::new(0.0, nu1);
                            for &(second, nu2) in &bosonic {
                                value += first
                                    * green(after_first)
                                    * second
                                    * green(after_first - Complex::new(0.0, nu2));
                            }
                        }
                        value
                    } else {
                        let mut value = Complex::new(0.0, 0.0);
                        for _ in 0..samples {
                            let mut argument = omega;
                            let mut weight = Complex::new(1.0, 0.0);
                            for _ in 0..order {
                                let position = rng.random_range(0..bosonic.len());
                                let (phonon, nu) = bosonic[position];
                                argument -= Complex::new(0.0, nu);
                                weight *= phonon * green(argument);
                            }
                            value += weight;
                        }
                        value * volume.powi(order as i32) / samples as f64
                    };
                    total += power * sum / beta.powi(order as i32);
                }
                total
            })
            .collect()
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

    /// `g^4` crossed (vertex-correction) self-energy at fermionic index `n`.
    ///
    /// The two phonon lines connect the same pair of electron vertices:
    /// `g^4 (1/beta^2) sum_{m1,m2} D(nu1) G0(w-nu1) D(nu2) G0(w-nu2)`.
    /// This is the diagram that the rainbow/SCBA resummation omits and that
    /// changes the imaginary part at strong coupling.
    pub fn crossed_self_energy(&self, index: usize, bosonic_cutoff: i64) -> Complex<f64> {
        let matsubara = (2 * index + 1) as f64 * std::f64::consts::PI / self.beta;
        let mut sum = Complex::new(0.0, 0.0);
        for first in -bosonic_cutoff..=bosonic_cutoff {
            let nu1 = 2.0 * first as f64 * std::f64::consts::PI / self.beta;
            let phonon1 = Complex::new(2.0 * self.omega, 0.0)
                / Complex::new(-(nu1 * nu1) - self.omega * self.omega, 0.0);
            let green1 =
                Complex::new(1.0, 0.0) / (Complex::new(0.0, matsubara - nu1) - self.epsilon);
            for second in -bosonic_cutoff..=bosonic_cutoff {
                let nu2 = 2.0 * second as f64 * std::f64::consts::PI / self.beta;
                let phonon2 = Complex::new(2.0 * self.omega, 0.0)
                    / Complex::new(-(nu2 * nu2) - self.omega * self.omega, 0.0);
                let green2 =
                    Complex::new(1.0, 0.0) / (Complex::new(0.0, matsubara - nu2) - self.epsilon);
                sum += phonon1 * green1 * phonon2 * green2;
            }
        }
        Complex::new(self.coupling.powi(4), 0.0) * sum / (self.beta * self.beta)
    }

    /// Deterministic `g^4` rainbow (nested) self-energy at fermionic index
    /// `n`: `g^4 (1/beta^2) sum D(nu1) G0(w-nu1) D(nu2) G0(w-nu1-nu2)`.
    pub fn rainbow_fourth_order(&self, index: usize, bosonic_cutoff: i64) -> Complex<f64> {
        let matsubara = (2 * index + 1) as f64 * std::f64::consts::PI / self.beta;
        let mut sum = Complex::new(0.0, 0.0);
        for first in -bosonic_cutoff..=bosonic_cutoff {
            let nu1 = 2.0 * first as f64 * std::f64::consts::PI / self.beta;
            let phonon1 = Complex::new(2.0 * self.omega, 0.0)
                / Complex::new(-(nu1 * nu1) - self.omega * self.omega, 0.0);
            let intermediate = Complex::new(0.0, matsubara - nu1);
            let green1 = Complex::new(1.0, 0.0) / (intermediate - self.epsilon);
            for second in -bosonic_cutoff..=bosonic_cutoff {
                let nu2 = 2.0 * second as f64 * std::f64::consts::PI / self.beta;
                let phonon2 = Complex::new(2.0 * self.omega, 0.0)
                    / Complex::new(-(nu2 * nu2) - self.omega * self.omega, 0.0);
                let green2 =
                    Complex::new(1.0, 0.0) / (intermediate - Complex::new(0.0, nu2) - self.epsilon);
                sum += phonon1 * green1 * phonon2 * green2;
            }
        }
        Complex::new(self.coupling.powi(4), 0.0) * sum / (self.beta * self.beta)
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

/// Tadpole + sunset + the two `g^4` diagrams (rainbow and crossed).
pub fn fourth_order_self_energy(
    model: &HolsteinModel,
    frequencies: usize,
    bosonic_cutoff: i64,
) -> Vec<Complex<f64>> {
    let tadpole = model.tadpole_self_energy();
    (0..frequencies)
        .map(|index| {
            Complex::new(tadpole, 0.0)
                + model.sunset_self_energy(index, bosonic_cutoff)
                + model.rainbow_fourth_order(index, bosonic_cutoff)
                + model.crossed_self_energy(index, bosonic_cutoff)
        })
        .collect()
}
