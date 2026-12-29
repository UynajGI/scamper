use super::{Model, Path, Rng, RngExt};

// Uniform over cycles, then over origins within the chosen cycle. Both choices
// depend only on the unchanged permutation, so reversing the sign suffices.
fn cycle(permutation: &[usize], rng: &mut impl Rng) -> Vec<usize> {
    let mut seen = vec![false; permutation.len()];
    let mut roots = Vec::new();
    for start in 0..permutation.len() {
        if !seen[start] {
            roots.push(start);
            let mut i = start;
            while !seen[i] {
                seen[i] = true;
                i = permutation[i];
            }
        }
    }
    let root = roots[rng.random_range(0..roots.len())];
    let mut ring = vec![root];
    let mut i = permutation[root];
    while i != root {
        ring.push(i);
        i = permutation[i];
    }
    let origin = rng.random_range(0..ring.len());
    ring.rotate_left(origin);
    ring
}

pub(super) fn shift(m: Model, p: &mut Path, seam: &mut [i64], rng: &mut impl Rng) -> f64 {
    let ring = cycle(&p.permutation, rng);
    let axis = rng.random_range(0..m.dimensions);
    let sign = if rng.random() { 1 } else { -1 };
    let index = |i: usize| i * m.dimensions + axis;
    let w: i64 = ring.iter().map(|&i| seam[index(i)]).sum();
    let links = ring.len() * m.slices;
    let slope = sign as f64 * m.length / links as f64;
    for (j, &i) in ring.iter().enumerate() {
        for t in 0..m.slices {
            p.beads[index(t * m.particles + i)] += slope * (j * m.slices + t) as f64;
        }
    }
    // Keep lifted coordinates. Only the final link needs a new destination image.
    seam[index(ring[0])] += sign;
    // Each link gains the same slope and the old displacements sum to L*w.
    // Thus the kinetic log ratio uses this cycle's winding alone.
    -(1. + 2. * sign as f64 * w as f64) * m.length.powi(2)
        / (4. * m.lambda * m.beta * ring.len() as f64)
}
