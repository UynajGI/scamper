//! Single-orbital particle-hole G4 with an explicit four-operator worm.
//!
//! For bath endpoints X use the full signed CT-HYB weights W_Z(X) and
//! W_4(X,t). Only the local string and its permutation include the worm.
//! Sample |W_Z| dX and |W_4| dX dt1 dt2 dt3 / beta^3 with unit relative
//! fugacity. Thus a uniform toggle needs no extra volume factor. No division
//! by a partition trace or a determinant minor is involved. With t4 = 0,
//! `G4/beta = beta^2 <I_4 sign(W_4) exp(i phi)> / <I_Z sign(W_Z)>`,
//! phi = nu t1 - (nu + Omega) t2 + (nu' + Omega) t3.

mod mc;

use super::{
    Annihilate, BathLevel, Create, ImpurityError, LocalMatrixTrace, LocalOperator, MatrixCthyb,
};
use rand::{Rng, RngExt};
use std::f64::consts::PI;

/// Correlated raw sample. Include rejected steps and both sectors when
/// averaging. Divide the complex numerator mean by the denominator mean.
#[derive(Debug, Clone, Copy)]
pub struct MatrixG4Measurement {
    /// Real and imaginary parts, zero in the partition sector.
    pub numerator: [f64; 2],
    /// Signed partition indicator, zero in the worm sector.
    pub denominator: f64,
    /// Full weight sign before the Fourier phase.
    pub sign: f64,
    /// Number of bath pairs, excluding all external operators.
    pub order: usize,
}

/// Independent chain for one frequency tuple. The inner sampler supplies
/// bath updates and weights only. Its Green moves and archives are unused.
///
/// Carlo parameters are scalar `beta`, `epsilon`, `u`, JSON `bath` (a list
/// of `[energy, coupling]` pairs), spins `a`, `b`, fermionic indices `n`, `m`
/// and bosonic `transfer`. Each sweep attempts four proposals. `MatrixG4`
/// stores `[Re numerator, Im numerator, denominator, 0]` in one observable
/// for [`carlo_rs::evaluable::paired_ratio`]. Keep zero entries in both sectors.
#[derive(Debug, Clone)]
pub struct MatrixG4 {
    core: MatrixCthyb,
    spins: [usize; 2],
    phase: [f64; 3],
    times: Option<[f64; 3]>,
}

impl MatrixG4 {
    /// Supply the impurity alone (two spins), real bath levels shared by
    /// both spins, two (spin, fermionic index) pairs and a bosonic index.
    pub fn new(
        local: LocalMatrixTrace,
        bath: Vec<BathLevel>,
        (a, n): (usize, i32),
        (b, m): (usize, i32),
        transfer: i32,
    ) -> Result<Self, ImpurityError> {
        if local.flavours() != 2 || a >= 2 || b >= 2 {
            return Err(ImpurityError::parameter(
                "spin",
                "expected a single orbital and spin indices 0 or 1",
            ));
        }
        let scale = local.beta().powi(2);
        if !scale.is_finite() || scale == 0. {
            return Err(ImpurityError::parameter("beta", "invalid G4 normalization"));
        }
        let shifted = |i: i32| {
            i.checked_add(transfer)
                .ok_or_else(|| ImpurityError::parameter("transfer", "frequency index overflow"))
        };
        let nu_beta = |i: i32| PI * (2. * f64::from(i) + 1.);
        let phase = [nu_beta(n), -nu_beta(shifted(n)?), nu_beta(shifted(m)?)];
        Ok(Self {
            core: MatrixCthyb::new(local, vec![bath], 1)?,
            spins: [a, b],
            phase,
            times: None,
        })
    }

    /// One Metropolis proposal. Discard the chain on a runtime error.
    pub fn step(&mut self, rng: &mut impl Rng) -> Result<bool, ImpurityError> {
        self.core.check_state()?;
        let beta = self.core.local.beta();
        let mut events = self.core.events.clone();
        let mut times = self.times;
        let mut proposal = 0.;
        match rng.random_range(0..4) {
            0 => {
                times = if times.is_some() {
                    None
                } else {
                    Some(std::array::from_fn(|_| rng.random_range(0.0..beta)))
                };
            }
            1 => {
                // At fixed orders the sorted uniform density is constant in
                // both directions. This connects time orderings, including
                // both labellings of identical-spin annihilations. Each order
                // can reach strings of adjacent removable pairs this way.
                if events.is_empty() && times.is_none() {
                    return Ok(false);
                }
                for e in &mut events {
                    e.tau = rng.random_range(0.0..beta);
                }
                if let Some(t) = &mut times {
                    *t = std::array::from_fn(|_| rng.random_range(0.0..beta));
                }
            }
            direction => {
                let spin = rng.random_range(0..2);
                let Some(ratio) = self
                    .core
                    .propose_pair(&mut events, spin, direction == 2, rng)
                else {
                    return Ok(false);
                };
                proposal = ratio;
            }
        }
        events.sort_unstable_by(|a, b| a.tau.total_cmp(&b.tau));
        if events.windows(2).any(|p| p[0].tau == p[1].tau)
            || events
                .iter()
                .any(|e| e.tau == 0. || times.is_some_and(|t| t.contains(&e.tau)))
            || times
                .is_some_and(|t| t.contains(&0.) || t[0] == t[1] || t[0] == t[2] || t[1] == t[2])
        {
            return Ok(false);
        }
        let external = self.external(times);
        let (trace, weight) = self
            .core
            .evaluate_string(&events, external.as_slice().as_flattened())
            .map_err(|reason| self.core.fail(reason))?;
        if weight.sign == 0.
            || rng.random::<f64>().ln() >= weight.log_abs - self.core.weight.log_abs + proposal
        {
            return Ok(false);
        }
        self.core.events = events;
        self.core.trace = trace;
        self.core.weight = weight;
        self.times = times;
        Ok(true)
    }

    fn external(&self, times: Option<[f64; 3]>) -> Option<[LocalOperator; 4]> {
        let [a, b] = self.spins;
        // Earliest applied first. Reverse c_a c†_a c_b c†_b before the
        // shared chronological sort, keeping the external labels distinct.
        times.map(|[t1, t2, t3]| {
            [
                LocalOperator {
                    flavour: b,
                    kind: Create,
                    tau: 0.,
                },
                LocalOperator {
                    flavour: b,
                    kind: Annihilate,
                    tau: t3,
                },
                LocalOperator {
                    flavour: a,
                    kind: Create,
                    tau: t2,
                },
                LocalOperator {
                    flavour: a,
                    kind: Annihilate,
                    tau: t1,
                },
            ]
        })
    }

    /// Four proposals including any rejections.
    pub fn sweep(&mut self, rng: &mut impl Rng) -> Result<(), ImpurityError> {
        for _ in 0..4 {
            self.step(rng)?;
        }
        Ok(())
    }

    /// Measure at fixed proposal intervals. For independent equal-length
    /// chain means use a paired ratio with a resolved signed denominator.
    pub fn measure(&self) -> Result<MatrixG4Measurement, ImpurityError> {
        self.core.check_state()?;
        let sign = self.core.weight.sign;
        let (numerator, denominator) = if let Some(t) = self.times {
            let beta = self.core.local.beta();
            let phi: f64 = self
                .phase
                .iter()
                .zip(t)
                .map(|(p, tau)| p * (tau / beta))
                .sum();
            let (sin, cos) = phi.sin_cos();
            let scale = sign * beta.powi(2);
            ([scale * cos, scale * sin], 0.)
        } else {
            ([0.; 2], sign)
        };
        Ok(MatrixG4Measurement {
            numerator,
            denominator,
            sign,
            order: self.core.events.len() / 2,
        })
    }
}
