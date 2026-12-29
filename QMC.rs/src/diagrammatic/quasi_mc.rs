//! Quantum quasi-Monte Carlo for the Trotterized imaginary-time path
//! integral.
//!
//! For `M` beads and `dt = beta / M`,
//!
//! `Z_M = (m/(2 pi dt))^(M/2) integral dx exp(-1/2 x^T A x - dt lambda sum x_k^4)`,
//!
//! with the cyclic matrix `A = (m/dt) T + dt m omega^2 I`. The Gaussian part
//! is integrated exactly and the quartic weight is averaged over a Halton
//! sequence transformed to standard normals, `x = L z` with `A^-1 = L L^T`.

use nalgebra::{DMatrix, DVector};
use rand::{Rng, RngExt};

use super::DiagrammaticError;

/// Validated path-integral parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathIntegralModel {
    mass: f64,
    omega: f64,
    quartic: f64,
    beta: f64,
    slices: usize,
}

impl PathIntegralModel {
    /// Build a model. `quartic` is the coefficient of `x^4`.
    pub fn new(
        mass: f64,
        omega: f64,
        quartic: f64,
        beta: f64,
        slices: usize,
    ) -> Result<Self, DiagrammaticError> {
        if !mass.is_finite() || mass <= 0.0 {
            return Err(DiagrammaticError::parameter(
                "mass",
                "must be finite and positive",
            ));
        }
        if !omega.is_finite() || omega <= 0.0 {
            return Err(DiagrammaticError::parameter(
                "omega",
                "must be finite and positive",
            ));
        }
        if !quartic.is_finite() || quartic < 0.0 {
            return Err(DiagrammaticError::parameter(
                "quartic",
                "must be finite and non-negative",
            ));
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(DiagrammaticError::parameter("beta", "must be positive"));
        }
        if slices < 2 {
            return Err(DiagrammaticError::parameter("slices", "must be at least 2"));
        }
        Ok(Self {
            mass,
            omega,
            quartic,
            beta,
            slices,
        })
    }

    /// Mass.
    pub const fn mass(&self) -> f64 {
        self.mass
    }

    /// Harmonic frequency.
    pub const fn omega(&self) -> f64 {
        self.omega
    }

    /// Quartic coefficient.
    pub const fn quartic(&self) -> f64 {
        self.quartic
    }

    /// Inverse temperature.
    pub const fn beta(&self) -> f64 {
        self.beta
    }

    /// Number of beads.
    pub const fn slices(&self) -> usize {
        self.slices
    }

    /// Gaussian (quartic-free) Trotterized partition function.
    pub fn gaussian_partition(&self) -> Result<f64, DiagrammaticError> {
        let (matrix, delta_tau) = self.matrix();
        let determinant = matrix.determinant();
        if !determinant.is_finite() || determinant <= 0.0 {
            return Err(DiagrammaticError::parameter(
                "matrix",
                "the bead matrix is not positive definite",
            ));
        }
        // (m/(2 pi dt))^(M/2) * (2 pi)^(M/2) / sqrt(det A)
        // = (m/dt)^(M/2) / sqrt(det A).
        let log_partition =
            0.5 * self.slices as f64 * (self.mass / delta_tau).ln() - 0.5 * determinant.ln();
        Ok(log_partition.exp())
    }

    /// Quasi-Monte Carlo partition function with `samples` Halton points.
    pub fn quasi_monte_carlo_partition(&self, samples: usize) -> Result<f64, DiagrammaticError> {
        if samples == 0 {
            return Err(DiagrammaticError::parameter(
                "samples",
                "must be at least 1",
            ));
        }
        let (matrix, delta_tau) = self.matrix();
        let factor = self.cholesky_factor(&matrix)?;
        let bases = first_primes(self.slices);
        let mut sum = 0.0;
        for sample in 0..samples {
            let mut normal = DVector::<f64>::zeros(self.slices);
            for (dimension, &base) in bases.iter().enumerate() {
                let uniform = radical_inverse(sample as u64 + 1, base);
                normal[dimension] = inverse_normal(uniform);
            }
            let position = &factor * normal;
            let quartic: f64 = position.iter().map(|value| value.powi(4)).sum::<f64>();
            sum += (-delta_tau * self.quartic * quartic).exp();
        }
        Ok(self.gaussian_partition()? * sum / samples as f64)
    }

    /// Plain pseudo-random Monte Carlo with the same Gaussian transform,
    /// provided as a variance/consistency reference.
    pub fn pseudo_random_partition(
        &self,
        samples: usize,
        rng: &mut impl Rng,
    ) -> Result<f64, DiagrammaticError> {
        if samples == 0 {
            return Err(DiagrammaticError::parameter(
                "samples",
                "must be at least 1",
            ));
        }
        let (matrix, delta_tau) = self.matrix();
        let factor = self.cholesky_factor(&matrix)?;
        let mut sum = 0.0;
        for _ in 0..samples {
            let mut normal = DVector::<f64>::zeros(self.slices);
            for dimension in 0..self.slices {
                let uniform = rng.random::<f64>().clamp(1e-12, 1.0 - 1e-12);
                normal[dimension] = inverse_normal(uniform);
            }
            let position = &factor * normal;
            let quartic: f64 = position.iter().map(|value| value.powi(4)).sum::<f64>();
            sum += (-delta_tau * self.quartic * quartic).exp();
        }
        Ok(self.gaussian_partition()? * sum / samples as f64)
    }

    fn matrix(&self) -> (DMatrix<f64>, f64) {
        let slices = self.slices;
        let delta_tau = self.beta / slices as f64;
        let kinetic = self.mass / delta_tau;
        let potential = delta_tau * self.mass * self.omega * self.omega;
        let mut matrix = DMatrix::<f64>::zeros(slices, slices);
        for site in 0..slices {
            matrix[(site, site)] += 2.0 * kinetic + potential;
            let next = (site + 1) % slices;
            matrix[(site, next)] -= kinetic;
            matrix[(next, site)] -= kinetic;
        }
        (matrix, delta_tau)
    }

    fn cholesky_factor(&self, matrix: &DMatrix<f64>) -> Result<DMatrix<f64>, DiagrammaticError> {
        let inverse = matrix
            .clone()
            .try_inverse()
            .ok_or_else(|| DiagrammaticError::parameter("matrix", "the bead matrix is singular"))?;
        let cholesky = inverse.cholesky().ok_or_else(|| {
            DiagrammaticError::parameter(
                "matrix",
                "the inverse bead matrix is not positive definite",
            )
        })?;
        Ok(cholesky.l().into_owned())
    }
}

fn radical_inverse(mut index: u64, base: u64) -> f64 {
    let mut result = 0.0;
    let mut factor = 1.0 / base as f64;
    while index > 0 {
        result += factor * (index % base) as f64;
        index /= base;
        factor /= base as f64;
    }
    result
}

fn first_primes(count: usize) -> Vec<u64> {
    let mut primes = Vec::with_capacity(count);
    let mut candidate = 2u64;
    while primes.len() < count {
        if primes
            .iter()
            .take_while(|&&prime| prime * prime <= candidate)
            .all(|&prime| !candidate.is_multiple_of(prime))
        {
            primes.push(candidate);
        }
        candidate += 1;
    }
    primes
}

/// Acklam's inverse normal CDF approximation.
fn inverse_normal(probability: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    let probability = probability.clamp(1e-12, 1.0 - 1e-12);
    let low = 0.024_25;
    let high = 1.0 - low;
    if probability < low {
        let q = (-2.0 * probability.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if probability <= high {
        let q = probability - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - probability).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}
