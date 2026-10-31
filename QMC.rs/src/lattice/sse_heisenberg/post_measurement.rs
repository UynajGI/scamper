//! Post-measurement conditioning for the Heisenberg SSE.
//!
//! For measurements diagonal in the `S^z` basis, the post-measurement
//! density matrix is `P_m rho P_m / Tr(P_m rho)` with `P_m` the product of
//! local projectors. The thermal SSE samples `rho`, so conditioning the spin
//! state at a fixed time slice on the outcomes gives exact post-measurement
//! expectations of diagonal observables. Non-diagonal measurements require
//! the generalized post-measurement SSE (Baweja, Luitz & Garratt 2025) and
//! are not implemented here.

use rand::Rng;

use crate::lattice::error::LatticeQmcError;

use super::model::SseHeisenbergModel;
use super::sampler::SseHeisenbergSampler;

/// Conditional (post-measurement) estimator on top of the thermal SSE.
#[derive(Debug, Clone)]
pub struct PostMeasurementHeisenberg {
    sampler: SseHeisenbergSampler,
    slice: usize,
    measured: Vec<(usize, i8)>,
}

impl PostMeasurementHeisenberg {
    /// Condition the spin state at `slice` on the given `(site, outcome)`
    /// pairs (`outcome` is `+1` or `-1`, i.e. `S^z = ±1/2`).
    pub fn new(
        model: SseHeisenbergModel,
        slice: usize,
        measured: Vec<(usize, i8)>,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        if slice >= model.slices() {
            return Err(LatticeQmcError::parameter(
                "slice",
                "must be below the number of operator slots",
            ));
        }
        if measured.is_empty() {
            return Err(LatticeQmcError::parameter(
                "measured",
                "at least one site must be measured",
            ));
        }
        let sites = model.sites();
        let mut seen = vec![false; sites];
        for &(site, outcome) in &measured {
            if site >= sites {
                return Err(LatticeQmcError::parameter(
                    "measured",
                    "site is outside the lattice",
                ));
            }
            if seen[site] {
                return Err(LatticeQmcError::parameter(
                    "measured",
                    "a site is measured more than once",
                ));
            }
            if outcome != 1 && outcome != -1 {
                return Err(LatticeQmcError::parameter("outcome", "must be +1 or -1"));
            }
            seen[site] = true;
        }
        let sampler = SseHeisenbergSampler::new(model, rng)?;
        Ok(Self {
            sampler,
            slice,
            measured,
        })
    }

    /// Underlying thermal sampler.
    pub const fn sampler(&self) -> &SseHeisenbergSampler {
        &self.sampler
    }

    /// Thermal probability of the conditioned measurement outcome.
    pub fn outcome_probability(
        &mut self,
        burn_in: usize,
        samples: usize,
        rng: &mut impl Rng,
    ) -> f64 {
        for _ in 0..burn_in {
            self.sampler.sweep(rng);
        }
        let mut matches = 0;
        for _ in 0..samples {
            self.sampler.sweep(rng);
            if self.matches() {
                matches += 1;
            }
        }
        matches as f64 / samples as f64
    }

    /// Conditional `S_a^z S_b^z` at the measurement slice for two unmeasured
    /// sites. Returns `None` if no sampled configuration matched the outcome.
    pub fn conditioned_correlation(
        &mut self,
        site_a: usize,
        site_b: usize,
        burn_in: usize,
        samples: usize,
        rng: &mut impl Rng,
    ) -> Result<Option<f64>, LatticeQmcError> {
        let sites = self.sampler.model().sites();
        if site_a >= sites || site_b >= sites {
            return Err(LatticeQmcError::parameter(
                "sites",
                "correlation sites are outside the lattice",
            ));
        }
        if self
            .measured
            .iter()
            .any(|&(site, _)| site == site_a || site == site_b)
        {
            return Err(LatticeQmcError::parameter(
                "sites",
                "correlation sites must not be measured",
            ));
        }
        for _ in 0..burn_in {
            self.sampler.sweep(rng);
        }
        let mut sum = 0.0;
        let mut count = 0;
        for _ in 0..samples {
            self.sampler.sweep(rng);
            if !self.matches() {
                continue;
            }
            let first = self.sampler.spin_at(self.slice, site_a) as f64;
            let second = self.sampler.spin_at(self.slice, site_b) as f64;
            sum += first * second;
            count += 1;
        }
        if count == 0 {
            Ok(None)
        } else {
            Ok(Some(sum / (4.0 * count as f64)))
        }
    }

    fn matches(&self) -> bool {
        self.measured
            .iter()
            .all(|&(site, outcome)| self.sampler.spin_at(self.slice, site) == outcome)
    }
}

/// Directly sampled diagonal post-measurement ensemble.
///
/// Instead of filtering thermal configurations, the measured trace spins are
/// frozen and the deterministic-loop update rejects flips that would change
/// them (Baweja, Luitz & Garratt 2025, Fig. 15). The measurement slice is the
/// `tau = 0` trace slice; imaginary-time translation invariance makes this
/// equivalent to measuring at any other slice.
#[derive(Debug, Clone)]
pub struct FrozenPostMeasurementHeisenberg {
    sampler: SseHeisenbergSampler,
    measured: Vec<(usize, i8)>,
}

impl FrozenPostMeasurementHeisenberg {
    /// Freeze the measured `S^z` outcomes at the trace slice.
    pub fn new(
        model: SseHeisenbergModel,
        measured: Vec<(usize, i8)>,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        if measured.is_empty() {
            return Err(LatticeQmcError::parameter(
                "measured",
                "at least one site must be measured",
            ));
        }
        let sampler = SseHeisenbergSampler::with_frozen(model, measured.clone(), rng)?;
        Ok(Self { sampler, measured })
    }

    /// Underlying frozen-loop sampler.
    pub const fn sampler(&self) -> &SseHeisenbergSampler {
        &self.sampler
    }

    /// Measured sites and frozen outcomes.
    pub fn measured(&self) -> &[(usize, i8)] {
        &self.measured
    }

    /// Conditional `S_a^z S_b^z` at the measurement slice.
    pub fn conditioned_correlation(
        &mut self,
        site_a: usize,
        site_b: usize,
        burn_in: usize,
        samples: usize,
        rng: &mut impl Rng,
    ) -> Result<f64, LatticeQmcError> {
        let sites = self.sampler.model().sites();
        if site_a >= sites || site_b >= sites {
            return Err(LatticeQmcError::parameter(
                "sites",
                "correlation sites are outside the lattice",
            ));
        }
        if self
            .measured
            .iter()
            .any(|&(site, _)| site == site_a || site == site_b)
        {
            return Err(LatticeQmcError::parameter(
                "sites",
                "correlation sites must not be measured",
            ));
        }
        for _ in 0..burn_in {
            self.sampler.sweep(rng);
        }
        let mut sum = 0.0;
        for _ in 0..samples {
            self.sampler.sweep(rng);
            sum +=
                f64::from(self.sampler.spin_at(0, site_a) * self.sampler.spin_at(0, site_b)) / 4.0;
        }
        Ok(sum / samples as f64)
    }

    /// Conditional `S_a^z` at the measurement slice.
    pub fn conditioned_magnetization(
        &mut self,
        site: usize,
        burn_in: usize,
        samples: usize,
        rng: &mut impl Rng,
    ) -> Result<f64, LatticeQmcError> {
        let sites = self.sampler.model().sites();
        if site >= sites {
            return Err(LatticeQmcError::parameter(
                "site",
                "site is outside the lattice",
            ));
        }
        if self.measured.iter().any(|&(measured, _)| measured == site) {
            return Err(LatticeQmcError::parameter(
                "site",
                "the magnetization site must not be measured",
            ));
        }
        for _ in 0..burn_in {
            self.sampler.sweep(rng);
        }
        let mut sum = 0.0;
        for _ in 0..samples {
            self.sampler.sweep(rng);
            sum += f64::from(self.sampler.spin_at(0, site)) / 2.0;
        }
        Ok(sum / samples as f64)
    }
}
