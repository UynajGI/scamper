//! Mutable configuration and canonical-ensemble state.

use crate::algorithms::{Algorithm, SimulationPhase};
use crate::core::cache::{BatchEnergyPatch, EnergyPatch};
use crate::core::ensemble::{CanonicalEnsemble, ThermodynamicDelta};
use crate::core::r#move::{BatchSpinMove, SiteSpinMove};
use crate::core::trial::TrialEvaluator;
use crate::lattice::graph::CsrLattice;
use crate::lattice::interaction::Hamiltonian;
use carlo_rs::compute::{ComputeContext, ComputeError};
use rand::Rng;

/// Explicit one-site change, useful for custom update kernels.
#[derive(Debug, Clone)]
pub struct SiteChange {
    pub site: usize,
    pub new_spin: Vec<f64>,
}

/// Mutable state of one classical Monte Carlo chain.
#[derive(Debug, Clone)]
pub struct System {
    pub lattice: CsrLattice,
    /// Flat site-major spin storage.
    pub spins: Vec<f64>,
    /// Cached physical energy, never multiplied by beta.
    pub energy: f64,
    /// Canonical inverse temperature.
    pub beta: f64,
}

impl System {
    pub fn new(lattice: CsrLattice, spin_dim: usize, init_value: f64, beta: f64) -> Self {
        assert!(spin_dim > 0, "spin dimension must be positive");
        assert!(
            beta.is_finite() && beta >= 0.0,
            "beta must be finite and non-negative"
        );
        let spins = vec![init_value; lattice.n_sites * spin_dim];
        Self {
            lattice,
            spins,
            energy: 0.0,
            beta,
        }
    }

    #[inline]
    pub fn n_sites(&self) -> usize {
        self.lattice.n_sites
    }

    #[inline]
    pub fn spin_at(&self, site: usize, spin_dim: usize) -> &[f64] {
        let base = site * spin_dim;
        &self.spins[base..base + spin_dim]
    }

    #[inline]
    pub fn spin_at_mut(&mut self, site: usize, spin_dim: usize) -> &mut [f64] {
        let base = site * spin_dim;
        &mut self.spins[base..base + spin_dim]
    }

    #[inline]
    pub fn canonical_ensemble(&self) -> CanonicalEnsemble {
        CanonicalEnsemble::new(self.beta)
    }

    pub fn set_beta(&mut self, beta: f64) -> Result<(), String> {
        if !beta.is_finite() || beta < 0.0 {
            return Err("beta must be finite and non-negative".to_string());
        }
        self.beta = beta;
        Ok(())
    }

    pub fn recompute_energy<H: Hamiltonian>(&mut self, model: &H) -> f64 {
        self.energy = model.compute_total_energy(&self.spins, &self.lattice, self.beta);
        self.energy
    }

    pub fn energy_error<H: Hamiltonian>(&self, model: &H) -> f64 {
        self.energy - model.compute_total_energy(&self.spins, &self.lattice, self.beta)
    }

    /// Evaluate independent one-site alternatives against this single snapshot.
    ///
    /// Patches contain physical ΔE in input order, without an acceptance decision.
    /// Repeated sites are allowed. After any commit, re-evaluate remaining moves;
    /// these deltas cannot be added to evaluate a joint move. Use patches only on success.
    pub fn evaluate_site_moves_parallel<H: Hamiltonian>(
        &self,
        ctx: &ComputeContext,
        model: &H,
        movements: &[SiteSpinMove],
        patches: &mut [EnergyPatch],
    ) -> Result<(), ComputeError> {
        if movements.len() != patches.len() {
            return Err(ComputeError::InvalidInput(
                "spin movement and patch counts differ",
            ));
        }
        self.check_parallel_state(model)?;
        for movement in movements {
            if movement.site >= self.n_sites() || movement.spin.len() != model.spin_dim() {
                return Err(ComputeError::InvalidInput("invalid spin site or dimension"));
            }
            if movement.spin.iter().any(|x| !x.is_finite()) {
                return Err(ComputeError::NonFinite("trial spin"));
            }
            model
                .validate_spin(&movement.spin)
                .map_err(|_| ComputeError::InvalidInput("invalid trial spin"))?;
        }
        ctx.for_each_mut(patches, |index, patch| {
            let movement = &movements[index];
            patch.delta_energy =
                model.delta_energy(&self.spins, &self.lattice, movement.site, &movement.spin);
        });
        if patches.iter().any(|patch| !patch.delta_energy.is_finite()) {
            return Err(ComputeError::NonFinite("spin delta energy"));
        }
        Ok(())
    }

    /// Sweep independent systems with one persistent (algorithm, RNG) pair per system.
    ///
    /// All inputs are checked before any chain advances. Each chain runs its usual
    /// serial sweep, preserving visit order, acceptance draws and phase adaptation.
    /// As for a direct sweep, initialize each energy cache for `model` first.
    pub fn sweep_independent<H, A, R>(
        ctx: &ComputeContext,
        systems: &mut [Self],
        model: &H,
        drivers: &mut [(A, R)],
        phase: SimulationPhase,
    ) -> Result<(), ComputeError>
    where
        H: Hamiltonian,
        A: Algorithm<H>,
        R: Rng + Send,
    {
        if systems.len() != drivers.len() {
            return Err(ComputeError::InvalidInput(
                "lattice system and driver counts differ",
            ));
        }
        for system in systems.iter() {
            system.check_parallel_state(model)?;
        }
        ctx.for_each_pair_mut(systems, drivers, |_, system, (algorithm, rng)| {
            algorithm.sweep_with_phase(system, model, rng, phase);
        })
    }

    fn check_parallel_state<H: Hamiltonian>(&self, model: &H) -> Result<(), ComputeError> {
        if !model.coupling().is_finite() || self.spins.iter().any(|x| !x.is_finite()) {
            return Err(ComputeError::NonFinite("lattice coupling or spin"));
        }
        self.validate(model)
            .map_err(|_| ComputeError::InvalidInput("invalid lattice state"))
    }

    pub fn validate<H: Hamiltonian>(&self, model: &H) -> Result<(), String> {
        self.lattice.validate()?;
        let spin_dim = model.spin_dim();
        if spin_dim == 0 {
            return Err("spin dimension must be positive".to_string());
        }
        let expected = self
            .n_sites()
            .checked_mul(spin_dim)
            .ok_or_else(|| "spin buffer size overflow".to_string())?;
        if self.spins.len() != expected {
            return Err(format!(
                "spin buffer length mismatch: expected {expected}, got {}",
                self.spins.len()
            ));
        }
        if !self.beta.is_finite() || self.beta < 0.0 {
            return Err("beta must be finite and non-negative".to_string());
        }
        model.validate_configuration(&self.spins, self.n_sites())?;
        if !self.energy.is_finite() {
            return Err("cached energy is non-finite".to_string());
        }
        Ok(())
    }
}

impl<H: Hamiltonian> TrialEvaluator<H, SiteSpinMove> for System {
    type Delta = ThermodynamicDelta;
    type Patch = EnergyPatch;

    fn evaluate_trial(
        &self,
        model: &H,
        movement: &SiteSpinMove,
        patch: &mut EnergyPatch,
    ) -> ThermodynamicDelta {
        assert!(movement.site < self.n_sites(), "trial site out of range");
        model
            .validate_spin(&movement.spin)
            .expect("trial spin is outside the model's physical state manifold");
        patch.delta_energy =
            model.delta_energy(&self.spins, &self.lattice, movement.site, &movement.spin);
        assert!(
            patch.delta_energy.is_finite(),
            "model returned non-finite delta energy"
        );
        ThermodynamicDelta::energy(patch.delta_energy)
    }

    fn commit_trial(&mut self, movement: &SiteSpinMove, patch: &EnergyPatch) {
        let spin_dim = movement.spin.len();
        self.spin_at_mut(movement.site, spin_dim)
            .copy_from_slice(&movement.spin);
        self.energy += patch.delta_energy;
        assert!(
            self.energy.is_finite(),
            "accepted trial produced non-finite energy"
        );
    }
}

impl<H: Hamiltonian> TrialEvaluator<H, BatchSpinMove> for System {
    type Delta = ThermodynamicDelta;
    type Patch = BatchEnergyPatch;

    fn evaluate_trial(
        &self,
        model: &H,
        movement: &BatchSpinMove,
        patch: &mut BatchEnergyPatch,
    ) -> ThermodynamicDelta {
        assert_eq!(
            movement.spin_dim(),
            model.spin_dim(),
            "batch spin dimension mismatch"
        );
        for index in 0..movement.len() {
            model
                .validate_spin(movement.spin(index))
                .expect("batch trial spin is outside the model's physical state manifold");
        }
        let delta_energy = model.batch_delta_energy(
            &self.spins,
            &self.lattice,
            self.energy,
            movement,
            &mut patch.workspace,
        );
        patch.delta_energy = delta_energy;
        assert!(
            patch.delta_energy.is_finite(),
            "model returned non-finite batch delta energy"
        );
        ThermodynamicDelta::energy(patch.delta_energy)
    }

    fn commit_trial(&mut self, movement: &BatchSpinMove, patch: &BatchEnergyPatch) {
        let spin_dim = movement.spin_dim();
        for (index, &site) in movement.sites().iter().enumerate() {
            self.spin_at_mut(site, spin_dim)
                .copy_from_slice(movement.spin(index));
        }
        self.energy += patch.delta_energy;
        assert!(
            self.energy.is_finite(),
            "accepted batch produced non-finite energy"
        );
    }
}
