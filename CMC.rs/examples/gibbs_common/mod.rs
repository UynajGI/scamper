use cmc_rs::particle::{
    gibbs::GibbsEnsemble, CutoffTreatment, LennardJones, OrthorhombicCell, ParticleConfiguration,
    ParticleError, SimulationCell,
};
use rand_xoshiro::Xoshiro256PlusPlus;
use std::num::NonZeroUsize;

pub(super) type State = GibbsEnsemble<3, LennardJones>;
pub(super) fn initial(dense: usize) -> Result<State, ParticleError> {
    initial_size(dense, 152)
}

pub(super) fn initial_size(dense: usize, particles: usize) -> Result<State, ParticleError> {
    let (liquid, gas) = match particles {
        152 => (5, 3),
        280 => (6, 4),
        407 => (7, 4),
        637 => (8, 5),
        _ => {
            return Err(ParticleError::InvalidMove(
                "expected N=152,280,407,637".into(),
            ))
        }
    };
    let cubic = |n: usize, volume: f64| {
        let side = volume.cbrt();
        let positions = (0..n.pow(3))
            .map(|i| [i % n, i / n % n, i / n.pow(2)].map(|j| (j as f64 + 0.5) * side / n as f64))
            .collect();
        ParticleConfiguration::new(
            positions,
            vec![0; n.pow(3)],
            OrthorhombicCell::new([side; 3])?,
        )
    };
    let volume = (liquid as f64).powi(3) / 0.625;
    let mut boxes = [
        cubic(liquid, volume)?,
        cubic(gas, 5. * particles as f64 - volume)?,
    ];
    boxes.swap(0, dense);
    let potential = LennardJones::with_treatment(1., 1., 2.5, CutoffTreatment::ShiftedPotential)?;
    GibbsEnsemble::new(boxes, potential, 1. / 0.91, 0.15, 0.08)
}

pub(super) fn snapshot(state: &State) -> [(usize, f64); 2] {
    state
        .boxes()
        .each_ref()
        .map(|s| (s.len(), s.configuration().cell().volume()))
}

pub(super) fn sweep(state: &mut State, rng: &mut Xoshiro256PlusPlus) {
    state.translate(rng);
    for _ in 0..16 {
        state.attempt_biased_transfer(NonZeroUsize::new(4).unwrap(), rng);
    }
    state.attempt_volume_exchange(rng);
}
