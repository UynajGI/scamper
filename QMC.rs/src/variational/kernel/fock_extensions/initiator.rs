//! Synchronous integer i-FCIQMC with independent population control per copy.
use super::super::fciqmc::{FciqmcOptions, ProjectedEnergy, ShiftControl};
use super::{deposit, time_step, Error, FockState, Sector};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

#[derive(Clone, Copy, Debug)]
pub enum Rule {
    /// Rimu SimpleInitiator. Only parents with |n| > threshold spawn.
    Simple(u64),
    /// Also allow spawning onto determinants occupied before the sweep.
    Occupied(u64),
}

pub struct Replica<'a> {
    sector: &'a Sector,
    reference: usize,
    options: FciqmcOptions,
    rule: Rule,
    counts: Vec<i64>,
    population: u64,
    shift: f64,
    seed: u64,
    rng: Xoshiro256PlusPlus,
}
impl<'a> Replica<'a> {
    pub fn new(
        sector: &'a Sector,
        reference: FockState,
        initial: i64,
        options: FciqmcOptions,
        rule: Rule,
        seed: u64,
    ) -> Result<Self, Error> {
        time_step(options.time_step)?;
        if initial <= 0 || !options.initial_shift.is_finite() {
            return Err(Error::InvalidOptions("invalid initial population or shift"));
        }
        if let ShiftControl::DoubleLog {
            target_walkers,
            damping,
            restoring,
        } = options.shift_control
        {
            if target_walkers == 0
                || !damping.is_finite()
                || damping < 0.0
                || !restoring.is_finite()
                || restoring < 0.0
            {
                return Err(Error::InvalidOptions("invalid feedback"));
            }
        }
        let &reference = sector
            .index
            .get(&reference)
            .ok_or(Error::InvalidState(reference))?;
        let mut counts = vec![0; sector.states.len()];
        counts[reference] = initial;
        Ok(Self {
            sector,
            reference,
            options,
            rule,
            counts,
            population: initial as u64,
            shift: options.initial_shift,
            seed,
            rng: Xoshiro256PlusPlus::seed_from_u64(seed),
        })
    }
    pub fn walkers(&self) -> &[i64] {
        &self.counts
    }
    pub fn population(&self) -> u64 {
        self.population
    }
    pub fn shift(&self) -> f64 {
        self.shift
    }
    pub fn projected(&self) -> ProjectedEnergy {
        ProjectedEnergy {
            numerator: self.sector.row(self.reference, &self.counts),
            denominator: self.counts[self.reference] as f64,
        }
    }
    /// Rimu AllOverlaps with H. Sum both fields before taking their ratio.
    pub fn overlap_energy(&self, other: &Self) -> Result<ProjectedEnergy, Error> {
        if self.seed == other.seed || !std::ptr::eq(self.sector, other.sector) {
            return Err(Error::InvalidOptions(
                "require distinct streams on the same sector",
            ));
        }
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for (i, &a) in self.counts.iter().enumerate() {
            numerator += a as f64 * self.sector.row(i, &other.counts);
            denominator += a as f64 * other.counts[i] as f64;
        }
        Ok(ProjectedEnergy {
            numerator,
            denominator,
        })
    }
    pub fn step(&mut self) -> Result<(), Error> {
        let dt = self.options.time_step;
        let mut next = self.counts.clone();
        for (i, &n) in self.counts.iter().enumerate() {
            if n == 0 {
                continue;
            }
            let death = dt * (self.sector.diagonal[i] - self.shift);
            if death > 1.0 {
                return Err(Error::UnstableTimeStep {
                    state: self.sector.states[i],
                    probability: death,
                });
            }
            let edges = &self.sector.edges[i];
            let sign = n.signum() as f64;
            for _ in 0..n.unsigned_abs() {
                if !edges.is_empty() {
                    let (j, h) = edges[self.rng.random_range(0..edges.len())];
                    let allowed = match self.rule {
                        Rule::Simple(t) => n.unsigned_abs() > t,
                        Rule::Occupied(t) => n.unsigned_abs() > t || self.counts[j] != 0,
                    };
                    if allowed {
                        deposit(
                            &mut next[j],
                            -sign * dt * h * edges.len() as f64,
                            &mut self.rng,
                        )?;
                    }
                }
                deposit(&mut next[i], -sign * death, &mut self.rng)?;
            }
        }
        let pop = next
            .iter()
            .try_fold(0u64, |p, x| p.checked_add(x.unsigned_abs()))
            .ok_or(Error::PopulationOverflow)?;
        if pop == 0 {
            return Err(Error::Extinction);
        }
        if let ShiftControl::DoubleLog {
            target_walkers,
            damping,
            restoring,
        } = self.options.shift_control
        {
            let shift = self.shift
                - damping / dt * (pop as f64 / self.population as f64).ln()
                - restoring / dt * (pop as f64 / target_walkers as f64).ln();
            if !shift.is_finite() {
                return Err(Error::NonFinite("shift"));
            }
            self.shift = shift;
        }
        self.population = pop;
        self.counts = next;
        Ok(())
    }
}
