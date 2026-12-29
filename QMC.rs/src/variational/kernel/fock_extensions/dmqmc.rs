//! Symmetric Bloch propagation on ordered determinant pairs.
use super::super::fciqmc::ProjectedEnergy;
use super::{deposit, time_step, Error, Sector};
use rand::{Rng, RngExt};
use std::collections::BTreeMap;

pub struct DensityMatrix<'a> {
    sector: &'a Sector,
    entries: BTreeMap<(usize, usize), i64>,
    beta: f64,
}
impl<'a> DensityMatrix<'a> {
    /// Uniform independent diagonal draws sample the canonical identity.
    pub fn identity(
        sector: &'a Sector,
        population: usize,
        rng: &mut impl Rng,
    ) -> Result<Self, Error> {
        if population == 0 || population > i64::MAX as usize {
            return Err(Error::InvalidOptions("invalid trace population"));
        }
        let mut entries = BTreeMap::new();
        for _ in 0..population {
            let i = rng.random_range(0..sector.states.len());
            *entries.entry((i, i)).or_default() += 1;
        }
        Ok(Self {
            sector,
            entries,
            beta: 0.0,
        })
    }
    pub fn beta(&self) -> f64 {
        self.beta
    }
    /// Unnormalized signed samples. Absent pairs have zero weight.
    pub fn entries(&self) -> &BTreeMap<(usize, usize), i64> {
        &self.entries
    }
    /// Tr(H rho) and Tr(rho), to be accumulated across independent loops.
    pub fn energy(&self) -> ProjectedEnergy {
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for (&(i, j), &n) in &self.entries {
            if i == j {
                numerator += self.sector.diagonal[i] * n as f64;
                denominator += n as f64;
            } else if let Some(&(_, h)) = self.sector.edges[i].iter().find(|&&(k, _)| k == j) {
                numerator += h * n as f64;
            }
        }
        ProjectedEnergy {
            numerator,
            denominator,
        }
    }
    /// One Euler step of dρ/dβ = Sρ − (Hρ+ρH)/2. A fixed shift leaves
    /// the continuous-time normalized density matrix unchanged.
    pub fn step(&mut self, dbeta: f64, shift: f64, rng: &mut impl Rng) -> Result<(), Error> {
        time_step(dbeta)?;
        if !shift.is_finite() || !(self.beta + dbeta).is_finite() {
            return Err(Error::NonFinite("shift or beta"));
        }
        let mut next = self.entries.clone();
        for (&(i, j), &n) in &self.entries {
            let death = dbeta * (0.5 * (self.sector.diagonal[i] + self.sector.diagonal[j]) - shift);
            if death > 1.0 {
                return Err(Error::UnstableTimeStep {
                    state: self.sector.states[i],
                    probability: death,
                });
            }
            let sign = n.signum() as f64;
            for _ in 0..n.unsigned_abs() {
                for (left, k) in [(true, i), (false, j)] {
                    let edges = &self.sector.edges[k];
                    if edges.is_empty() {
                        continue;
                    }
                    let (t, h) = edges[rng.random_range(0..edges.len())];
                    let pair = if left { (t, j) } else { (i, t) };
                    let mut spawn = 0;
                    deposit(
                        &mut spawn,
                        -0.5 * dbeta * sign * h * edges.len() as f64,
                        rng,
                    )?;
                    if spawn != 0 {
                        let dst = next.entry(pair).or_default();
                        *dst = dst.checked_add(spawn).ok_or(Error::PopulationOverflow)?;
                    }
                }
                deposit(next.entry((i, j)).or_default(), -sign * death, rng)?;
            }
        }
        next.retain(|_, n| *n != 0);
        if next.is_empty() {
            return Err(Error::Extinction);
        }
        self.entries = next;
        self.beta += dbeta;
        Ok(())
    }
}
