//! Unlinked CCMC. Sample composite terms of N0 exp(T/N0)|0> with
//! replacement. Empty and single-excitor clusters are enumerated exactly.
use super::super::fciqmc::ProjectedEnergy;
use super::{deposit, time_step, Error, FockState, Sector};
use rand::{Rng, RngExt};

// Normalize each excitor so that its action on the reference gives the
// canonical determinant with positive phase, then apply it to `state`.
fn apply(
    reference: FockState,
    target: FockState,
    mut state: FockState,
) -> Option<(FockState, f64)> {
    let mut check = reference;
    let mut phase = 1.0;
    for (src, dst, offset) in [
        (reference.up, target.up, 0u8),
        (reference.down, target.down, 64),
    ] {
        let mut holes = src & !dst;
        let mut particles = dst & !src;
        while holes != 0 {
            let from = offset + holes.trailing_zeros() as u8;
            let to = offset + particles.trailing_zeros() as u8;
            let (a, p) = check.one_body(from, to)?;
            let (b, q) = state.one_body(from, to)?;
            check = a;
            state = b;
            phase *= f64::from(p * q);
            holes &= holes - 1;
            particles &= particles - 1;
        }
    }
    Some((state, phase))
}

pub struct CoupledCluster<'a> {
    sector: &'a Sector,
    reference: usize,
    active: Vec<bool>,
    max_size: usize,
    counts: Vec<i64>,
}
impl<'a> CoupledCluster<'a> {
    /// Truncate the residual and excitors at `rank`, retaining disconnected
    /// higher excitations in the sampled wavefunction.
    pub fn new(
        sector: &'a Sector,
        reference: FockState,
        rank: usize,
        initial: i64,
    ) -> Result<Self, Error> {
        let &r = sector
            .index
            .get(&reference)
            .ok_or(Error::InvalidState(reference))?;
        if initial <= 0 || rank == 0 {
            return Err(Error::InvalidOptions("invalid CCMC population or rank"));
        }
        let mut active = Vec::new();
        let mut max_size = 0;
        for &s in &sector.states {
            if s.up.count_ones() != reference.up.count_ones()
                || s.down.count_ones() != reference.down.count_ones()
            {
                return Err(Error::InvalidState(s));
            }
            let level = ((s.up & !reference.up).count_ones()
                + (s.down & !reference.down).count_ones()) as usize;
            max_size = max_size.max(level);
            active.push(level <= rank);
        }
        let mut counts = vec![0; active.len()];
        counts[r] = initial;
        Ok(Self {
            sector,
            reference: r,
            active,
            max_size,
            counts,
        })
    }
    pub fn excitors(&self) -> &[i64] {
        &self.counts
    }
    /// Estimate CI coefficients. Each ordered k-tuple has probability
    /// product(|n_i|/L)/(max_size-1), with L the non-reference L1 norm.
    pub fn sample_wave(&self, samples: usize, rng: &mut impl Rng) -> Result<Vec<f64>, Error> {
        if samples == 0 {
            return Err(Error::InvalidOptions("zero cluster samples"));
        }
        let mut wave: Vec<_> = self.counts.iter().map(|&n| n as f64).collect();
        let mut cdf = Vec::new();
        let mut total = 0u64;
        for (i, &n) in self.counts.iter().enumerate() {
            if i != self.reference && n != 0 {
                total = total
                    .checked_add(n.unsigned_abs())
                    .ok_or(Error::PopulationOverflow)?;
                cdf.push((total, i));
            }
        }
        if total == 0 || self.max_size < 2 {
            return Ok(wave);
        }
        let reference = self.sector.states[self.reference];
        let n0 = wave[self.reference];
        'sample: for _ in 0..samples {
            let size = rng.random_range(2..=self.max_size);
            let mut state = reference;
            let mut weight = n0 * (self.max_size - 1) as f64 / samples as f64;
            for k in 1..=size {
                let draw = rng.random_range(0..total);
                let i = cdf[cdf.partition_point(|&(bound, _)| bound <= draw)].1;
                let Some((next, phase)) = apply(reference, self.sector.states[i], state) else {
                    continue 'sample;
                };
                state = next;
                weight *= phase * self.counts[i].signum() as f64 * total as f64 / (n0 * k as f64);
            }
            let &j = self
                .sector
                .index
                .get(&state)
                .ok_or(Error::InvalidState(state))?;
            wave[j] += weight;
            if !wave[j].is_finite() {
                return Err(Error::NonFinite("cluster weight"));
            }
        }
        Ok(wave)
    }
    /// Sample the projected energy before the update, and stochastically
    /// round the unlinked residual (H−E)ψ + (E−S)t (HANDE ccmc.f90,
    /// eq. 13). An independent cluster draw for E avoids self-products.
    pub fn step(
        &mut self,
        dt: f64,
        shift: f64,
        samples: usize,
        rng: &mut impl Rng,
    ) -> Result<ProjectedEnergy, Error> {
        time_step(dt)?;
        if !shift.is_finite() {
            return Err(Error::NonFinite("shift"));
        }
        let wave = self.sample_wave(samples, rng)?;
        let mut next = self.counts.clone();
        let r = self.reference;
        let probe = self.sample_wave(samples, rng)?;
        let numerator = self.sector.diagonal[r] * probe[r]
            + self.sector.edges[r]
                .iter()
                .map(|&(j, h)| h * probe[j])
                .sum::<f64>();
        let energy = numerator / probe[r];
        for (i, dst) in next.iter_mut().enumerate() {
            if !self.active[i] {
                continue;
            }
            let hw = self.sector.diagonal[i] * wave[i]
                + self.sector.edges[i]
                    .iter()
                    .map(|&(j, h)| h * wave[j])
                    .sum::<f64>();
            let residual = hw - energy * wave[i] + (energy - shift) * self.counts[i] as f64;
            deposit(dst, -dt * residual, rng)?;
        }
        if next[self.reference] <= 0 {
            return Err(Error::Extinction);
        }
        self.counts = next;
        Ok(ProjectedEnergy {
            numerator,
            denominator: wave[self.reference],
        })
    }
}
