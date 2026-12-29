use super::gibbs_common::{snapshot, State};
use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::num::NonZeroUsize;

pub(super) const K: usize = 31;
pub(super) type Bias = [f64; K];

pub(super) fn coordinate(state: &State) -> (usize, f64) {
    let [a, b] = snapshot(state).map(|(n, v)| n as f64 / v);
    let x = ((a - b).abs() * 50.).min((K - 1) as f64);
    let i = (x as usize).min(K - 2);
    (i, x - i as f64)
}

pub(super) fn value(state: &State, bias: &Bias) -> f64 {
    let (i, t) = coordinate(state);
    bias[i] * (1. - t) + bias[i + 1] * t
}

pub(super) fn correction(old: f64, new: f64) -> f64 {
    (new - old).min(0.).exp()
}

pub(super) fn retention(bias: f64) -> f64 {
    (-bias).exp()
}

pub(super) fn biased_sweep(state: &mut State, bias: &Bias, rng: &mut Xoshiro256PlusPlus) {
    state.translate(rng);
    // Powers of a single reversible kernel are reversible. Volume moves need a separate correction.
    for volume in [false, true] {
        let original = state.clone();
        if volume {
            if !state.attempt_volume_exchange(rng) {
                continue;
            }
        } else {
            for _ in 0..16 {
                state.attempt_biased_transfer(NonZeroUsize::new(4).unwrap(), rng);
            }
        }
        let accept = correction(value(&original, bias), value(state, bias));
        if accept < 1. && rng.random::<f64>() >= accept {
            *state = original;
        }
    }
}
