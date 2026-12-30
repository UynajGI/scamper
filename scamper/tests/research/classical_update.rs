use scamper::carlo_rs::{Backend, RayonBackend};
use scamper::cmc_rs::{
    metropolis_hastings_step, BatchEnergyPatch, BatchSpinMove, CanonicalEnsemble, Ensemble,
    MetropolisHastingsAcceptance, ProposedMove, System, ThermodynamicDelta, TrialEvaluator,
    TrialOutcome,
};

use crate::custom_classical::Ring;

pub(super) type Rng = <RayonBackend as Backend>::Rng;

pub(super) struct SpinDelta {
    pub thermodynamic: ThermodynamicDelta,
    pub magnetization: f64,
}

struct SpinTrial<'a>(&'a mut System);

impl TrialEvaluator<Ring, BatchSpinMove> for SpinTrial<'_> {
    type Delta = SpinDelta;
    type Patch = BatchEnergyPatch;

    fn evaluate_trial(
        &self,
        model: &Ring,
        movement: &BatchSpinMove,
        patch: &mut Self::Patch,
    ) -> Self::Delta {
        let thermodynamic = self.0.evaluate_trial(model, movement, patch);
        let magnetization = movement
            .sites()
            .iter()
            .enumerate()
            .map(|(index, &site)| movement.spin(index)[0] - self.0.spins[site])
            .sum();
        SpinDelta {
            thermodynamic,
            magnetization,
        }
    }

    fn commit_trial(&mut self, movement: &BatchSpinMove, patch: &Self::Patch) {
        <System as TrialEvaluator<Ring, BatchSpinMove>>::commit_trial(self.0, movement, patch);
    }
}

struct FixedMagnetization(CanonicalEnsemble);

impl Ensemble<SpinDelta> for FixedMagnetization {
    fn log_weight_ratio(&self, delta: &SpinDelta) -> f64 {
        if delta.magnetization == 0.0 {
            self.0.log_weight_ratio(&delta.thermodynamic)
        } else {
            f64::NEG_INFINITY
        }
    }
}

// Conditional on a uniformly chosen bond, flipping both ends is its own inverse.
pub(super) fn attempt(state: &mut System, i: usize, rng: &mut Rng) -> TrialOutcome<SpinDelta> {
    let j = (i + 1) % state.n_sites();
    let mut movement = BatchSpinMove::new(1);
    movement.push(i, &[-state.spins[i]]);
    movement.push(j, &[-state.spins[j]]);
    let target = FixedMagnetization(state.canonical_ensemble());
    metropolis_hastings_step(
        &mut SpinTrial(state),
        &Ring,
        &ProposedMove::symmetric(movement),
        &target,
        &MetropolisHastingsAcceptance,
        &mut BatchEnergyPatch::default(),
        rng,
    )
}
