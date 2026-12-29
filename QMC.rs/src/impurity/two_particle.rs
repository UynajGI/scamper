//! Equilibrium density response and diagonal-flavor particle-hole vertices.
#[path = "two_particle/adapters/carlo.rs"]
pub mod carlo;
use super::{
    fermionic::{local_matrix_trace::LocalOperator, LocalMatrixTrace},
    ImpurityError,
};

/// Atomic time-ordered four-point function in the supplied operator order,
/// with no overall minus sign. Equal times require a caller-chosen point split.
pub fn atomic_four_point(
    atom: &LocalMatrixTrace,
    mut operators: [LocalOperator; 4],
) -> Result<f64, ImpurityError> {
    // The trace takes increasing times while time ordering places latest first.
    // Reversing four operators has even parity.
    let mut sign = 1.0;
    for i in 1..4 {
        for j in (1..=i).rev() {
            if operators[j - 1].tau <= operators[j].tau {
                break;
            }
            operators.swap(j - 1, j);
            sign = -sign;
        }
    }
    let value = atom.operator_trace(&operators)?;
    // Use the same ground-state shift for numerator and denominator.
    let partition = atom.operator_trace(&[])?;
    Ok(sign * value.sign * (value.log_abs - partition.log_abs).exp())
}
use nalgebra::{Complex, DMatrix};

type C = Complex<f64>;

/// A single particle-hole element in the w2dynamics G4/beta convention.
#[derive(Clone, Copy, Debug)]
pub struct ParticleHole {
    /// Generalized susceptibility with the direct contraction removed.
    pub chi: C,
    /// Four-point cumulant with both Wick contractions removed.
    pub connected: C,
    /// Full (reducible) vertex, defined by connected = -GG F GG / beta.
    pub vertex: C,
}

/// Process one element after ensemble averaging, never sample by sample.
/// `lines(a,n)` gives G_a(i(2n+1)pi/beta). The external indices are
/// `(flavor, fermion index)` and `transfer` counts bosonic frequencies.
pub fn particle_hole(
    beta: f64,
    left: (usize, i32),
    right: (usize, i32),
    transfer: i32,
    g4_over_beta: C,
    lines: impl Fn(usize, i32) -> Option<C>,
) -> Result<ParticleHole, ImpurityError> {
    let invalid = || {
        ImpurityError::parameter(
            "particle_hole",
            "invalid beta, missing line, nonfinite value or singular amputation",
        )
    };
    if !beta.is_finite() || beta <= 0.0 {
        return Err(invalid());
    }
    let pair = |(a, n): (usize, i32)| -> Option<_> {
        Some((lines(a, n)?, lines(a, n.checked_add(transfer)?)?))
    };
    let (a, b) = pair(left).ok_or_else(invalid)?;
    let (c, d) = pair(right).ok_or_else(invalid)?;
    let mut chi = g4_over_beta;
    if transfer == 0 {
        chi -= a * c;
    }
    let mut connected = chi;
    if left == right {
        connected += a * b;
    }
    let legs = a * b * c * d;
    if !legs.is_finite() || legs.norm() <= f64::EPSILON {
        return Err(invalid());
    }
    let vertex = -connected * beta / legs;
    if !vertex.is_finite() {
        return Err(invalid());
    }
    Ok(ParticleHole {
        chi,
        connected,
        vertex,
    })
}

/// Same-flavor Matsubara vertex of a density-diagonal atom. All other
/// occupations are conserved, so each spectator sector is a free level.
/// Average Wick products *before* subtracting products of ensemble averages.
/// `energies` uses Fock bit-mask order, including chemical potentials.
pub fn atomic_particle_hole(
    beta: f64,
    energies: &[f64],
    flavor: usize,
    n: i32,
    m: i32,
    transfer: i32,
) -> Result<ParticleHole, ImpurityError> {
    if !beta.is_finite()
        || beta <= 0.0
        || !energies.len().is_power_of_two()
        || flavor >= energies.len().ilog2() as usize
        || energies.iter().any(|e| !e.is_finite())
    {
        return Err(ImpurityError::parameter(
            "atom",
            "invalid beta, Fock spectrum or flavor",
        ));
    }
    let bit = 1usize << flavor;
    let ground = energies.iter().copied().fold(f64::INFINITY, f64::min);
    let weight = |e: f64| (-(e - ground) * beta).exp();
    let z: f64 = energies.iter().copied().map(weight).sum();
    let sectors = energies
        .iter()
        .enumerate()
        .filter(|(i, _)| i & bit == 0)
        .map(|(i, &empty)| {
            let full = energies[i | bit];
            ((weight(empty) + weight(full)) / z, full - empty)
        });
    let green =
        |e: f64, k: i32| C::new(-e, (2.0 * f64::from(k) + 1.0) * std::f64::consts::PI / beta).inv();
    let shifted = n
        .checked_add(transfer)
        .ok_or_else(|| ImpurityError::parameter("transfer", "frequency index overflow"))?;
    let mut raw = C::default();
    for (p, e) in sectors.clone() {
        if transfer == 0 {
            raw += p * green(e, n) * green(e, m);
        }
        if n == m {
            raw -= p * green(e, n) * green(e, shifted);
        }
    }
    particle_hole(beta, (flavor, n), (flavor, m), transfer, raw, |_, k| {
        Some(sectors.clone().map(|(p, e)| p * green(e, k)).sum())
    })
}

/// Connected `<A(tau) B(0)>` for real density operators in an energy eigenbasis.
/// Energies are grand canonical. Splitting the Boltzmann factor avoids overflow
/// when an excited state propagates backwards. Operators may be different.
pub fn density_response(
    beta: f64,
    tau: f64,
    energies: &[f64],
    a: &DMatrix<f64>,
    b: &DMatrix<f64>,
) -> Result<f64, ImpurityError> {
    let n = energies.len();
    let invalid = || {
        ImpurityError::parameter(
            "density_response",
            "expected finite spectrum, matching square operators and 0 <= tau <= beta",
        )
    };
    if n == 0
        || !beta.is_finite()
        || beta <= 0.0
        || !(0.0..=beta).contains(&tau)
        || a.shape() != (n, n)
        || b.shape() != (n, n)
        || !energies
            .iter()
            .chain(a.iter())
            .chain(b.iter())
            .all(|x| x.is_finite())
    {
        return Err(invalid());
    }
    let ground = energies.iter().copied().fold(f64::INFINITY, f64::min);
    let weight = |i: usize, t: f64| (-(energies[i] - ground) * t).exp();
    let (mut z, mut ma, mut mb, mut ab) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let w = weight(i, beta);
        z += w;
        ma += w * a[(i, i)];
        mb += w * b[(i, i)];
        for j in 0..n {
            ab += weight(i, beta - tau) * weight(j, tau) * a[(i, j)] * b[(j, i)];
        }
    }
    let value = ab / z - (ma / z) * (mb / z);
    value.is_finite().then_some(value).ok_or_else(invalid)
}
