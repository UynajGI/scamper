//! Anisotropic spins for local [`crate::MetropolisCore`] updates.
//! Neither model assumes the reflection symmetry required by O(N) clusters.
//!
//! The local Metropolis tests compare four-site Clock rings (q = 5, 6,
//! J = 1.25, β = 0.55) with enumeration and Gibbs sampling. For q = 2,
//! proposals redraw either label, including the current one, to ensure access
//! to all states at β = 0. For q > 2 they exclude the current label.
//! Classical XXZ tests compare a dimer (Jxy = 0.7, Jz = −1.1, D = 0.35,
//! β = 0.6) with sphere integrals and independent rejection sampling.
//! These small-system checks give no mixing-time guarantee for larger or
//! low-temperature systems. Check convergence separately in those regimes.
//! Validate externally supplied spins with [`crate::System::validate`] and
//! recompute the cached energy after initialization, before sampling.

use crate::core::r#move::Spin;
use crate::lattice::graph::Bond;
use crate::lattice::interaction::{Initializable, Measurable, PairInteraction, Proposable};
use crate::lattice::models::HeisenbergModel;
use rand::{Rng, RngExt};
use smallvec::smallvec;
use std::f64::consts::TAU;

/// Planar clock with `H = -J Σ_e w_e cos(θ_i - θ_j)`.
/// Each site stores one integer label `k` in `[0,q)` as an f64, with `θ = 2πk/q`.
#[derive(Debug, Clone)]
pub struct ClockModel {
    j: f64,
    q: usize,
}

impl ClockModel {
    /// Requires finite exchange and at least two distinguishable labels.
    pub fn new(j: f64, q: usize) -> Self {
        assert!(j.is_finite(), "clock coupling must be finite");
        assert!(
            q >= 2 && (q as u64) <= (1_u64 << f64::MANTISSA_DIGITS),
            "clock q must be in 2..=2^53 for exact f64 labels"
        );
        Self { j, q }
    }

    pub const fn q(&self) -> usize {
        self.q
    }

    pub const fn spin_dim(&self) -> usize {
        1
    }

    pub const fn coupling(&self) -> f64 {
        self.j
    }

    fn angle(&self, label: f64) -> f64 {
        (TAU / self.q as f64) * label
    }
}

impl PairInteraction for ClockModel {
    fn spin_dim(&self) -> usize {
        self.spin_dim()
    }

    fn coupling(&self) -> f64 {
        self.coupling()
    }

    fn bond_energy(&self, left: &[f64], right: &[f64], bond: &Bond) -> f64 {
        -self.j * bond.weight * self.angle(left[0] - right[0]).cos()
    }

    fn validate_spin(&self, spin: &[f64]) -> Result<(), String> {
        match spin {
            &[k] if (0.0..self.q as f64).contains(&k) && k.fract() == 0.0 => Ok(()),
            _ => Err(format!(
                "clock spin must be one integer in [0, {}), got {spin:?}",
                self.q
            )),
        }
    }
}

impl Initializable for ClockModel {
    fn random_spin(&self, rng: &mut impl Rng) -> Spin {
        smallvec![rng.random_range(0..self.q) as f64]
    }

    fn ordered_spin(&self) -> Spin {
        smallvec![0.0]
    }
}

impl Proposable for ClockModel {
    fn propose(&self, rng: &mut impl Rng) -> Spin {
        self.random_spin(rng)
    }

    fn propose_from(&self, current: &[f64], rng: &mut impl Rng) -> Spin {
        // At q=2 a forced flip at every site would only invert the entire
        // configuration on each permutation sweep when beta or J is zero.
        if self.q == 2 {
            return self.random_spin(rng);
        }
        // Each other label has probability 1/(q-1) in both directions.
        let k = rng.random_range(0..self.q - 1);
        let next = if k >= current[0] as usize { k + 1 } else { k };
        smallvec![next as f64]
    }
}

impl Measurable for ClockModel {
    fn magnetization(&self, spins: &[f64]) -> f64 {
        if spins.is_empty() {
            return 0.0;
        }
        let (mut x, mut y) = (0.0, 0.0);
        for &k in spins {
            let (sin, cos) = self.angle(k).sin_cos();
            x += cos;
            y += sin;
        }
        x.hypot(y) / spins.len() as f64
    }
}

/// Classical XXZ with three-component unit spins and single-ion anisotropy.
///
/// `H = -Σ_e w_e [Jxy (x_i x_j + y_i y_j) + Jz z_i z_j] + D Σ_i z_i²`.
/// Positive D favors the xy plane. Negative D favors the z axis.
/// The O(3) model supplies only the spin geometry and uniform sphere proposals.
#[derive(Debug, Clone)]
pub struct XxzModel {
    sphere: HeisenbergModel,
    j_z: f64,
    d: f64,
}

impl XxzModel {
    /// All three parameters must be finite. Exchange may have either sign.
    pub fn new(j_xy: f64, j_z: f64, d: f64) -> Self {
        assert!(
            j_xy.is_finite() && j_z.is_finite() && d.is_finite(),
            "XXZ couplings and single-ion anisotropy must be finite"
        );
        Self {
            sphere: HeisenbergModel::new(j_xy),
            j_z,
            d,
        }
    }

    pub const fn spin_dim(&self) -> usize {
        3
    }

    /// Transverse exchange Jxy.
    pub const fn coupling(&self) -> f64 {
        self.sphere.coupling()
    }

    pub const fn j_z(&self) -> f64 {
        self.j_z
    }

    pub const fn d(&self) -> f64 {
        self.d
    }
}

impl PairInteraction for XxzModel {
    fn spin_dim(&self) -> usize {
        self.spin_dim()
    }

    fn coupling(&self) -> f64 {
        self.coupling()
    }

    fn bond_energy(&self, left: &[f64], right: &[f64], bond: &Bond) -> f64 {
        let xy = left[0] * right[0] + left[1] * right[1];
        -bond.weight * (self.coupling() * xy + self.j_z * left[2] * right[2])
    }

    fn onsite_energy(&self, _site: usize, spin: &[f64]) -> f64 {
        self.d * spin[2] * spin[2]
    }

    fn validate_spin(&self, spin: &[f64]) -> Result<(), String> {
        self.sphere.validate_spin(spin)
    }
}

impl Initializable for XxzModel {
    fn random_spin(&self, rng: &mut impl Rng) -> Spin {
        self.sphere.random_spin(rng)
    }

    fn ordered_spin(&self) -> Spin {
        self.sphere.ordered_spin()
    }
}

impl Proposable for XxzModel {
    fn propose(&self, rng: &mut impl Rng) -> Spin {
        self.random_spin(rng)
    }

    fn normalize_spin(&self, spin: &mut [f64]) {
        self.sphere.normalize_spin(spin);
    }
}

impl Measurable for XxzModel {
    fn magnetization(&self, spins: &[f64]) -> f64 {
        self.sphere.magnetization(spins)
    }
}
