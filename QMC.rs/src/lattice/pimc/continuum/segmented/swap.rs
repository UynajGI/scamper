//! Adapt the free-propagator partner bias of Boninsegni et al., PRE 74,
//! 036701 (Swap), to a fixed equal-time cut and two resampled tails.

use super::{Model, Path, Rng, RngExt};

// Use the nearest image only to rank partners. The actual image law and
// lifted free densities remain in tail_mass. A cut integrates to a constant,
// and the number of cut connections is unchanged by a transposition.
fn weights(m: Model, p: &Path, first: usize, i: usize, out: &mut [f64]) -> f64 {
    let var = 2. * (m.lambda * m.beta) * ((m.slices - first) as f64 / m.slices as f64);
    let cost = |src: usize, dest: usize| {
        if p.open && dest == 0 {
            return 0.;
        }
        let start = (first * m.particles + src) * m.dimensions;
        let end = dest * m.dimensions;
        let mut sq = 0.;
        for a in 0..m.dimensions {
            sq += m.distance(p.beads[start + a] - p.beads[end + a]).powi(2);
        }
        0.5 * (sq / var)
    };
    let a = p.permutation[i];
    let original = cost(i, a);
    let mut total = 0.;
    for (j, w) in out.iter_mut().enumerate() {
        if j == i {
            *w = 0.;
            continue;
        }
        let b = p.permutation[j];
        let delta = (cost(i, b) + cost(j, a)) - (original + cost(j, b));
        // Barker weight K_cross / (K_cross + K_current), with a small floor
        // to keep all partners reachable even for very short, cold tails.
        *w = 1. / (1. + delta.min(1023_f64.ln()).exp());
        total += *w;
    }
    total
}

// Condition on the ordered anchor i and the length, chosen identically in
// reverse. Both endpoint slices are fixed by staging, so the transposed
// permutation already gives the complete reverse partner distribution.
pub(super) fn propose(
    m: Model,
    p: &mut Path,
    first: usize,
    i: usize,
    rng: &mut impl Rng,
) -> (usize, f64) {
    let mut w = vec![0.; m.particles];
    let total = weights(m, p, first, i, &mut w);
    let draw = rng.random::<f64>() * total;
    let mut cumulative = 0.;
    let j = w
        .iter()
        .position(|&mass| {
            cumulative += mass;
            cumulative > draw
        })
        .expect("positive partner mass for N >= 2");
    let forward = w[j] / total;
    p.permutation.swap(i, j);
    let reverse_total = weights(m, p, first, i, &mut w);
    let reverse = w[j] / reverse_total;
    (j, (reverse / forward).ln())
}
