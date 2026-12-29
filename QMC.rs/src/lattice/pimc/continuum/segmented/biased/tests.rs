use super::*;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

#[test]
fn inverse_across_exchange_seam() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(12);
    for (dimensions, slices, length) in [(2, 16, 4.), (3, 7, 3.), (1, 2, 5.)] {
        let m = Model {
            particles: 3,
            dimensions,
            slices,
            length,
            beta: 0.8,
            lambda: 0.7,
            spring: 2.,
            bias: 1.,
        };
        let s = Segmented::from_topology(m, vec![1, 0, 2], false, 1, &mut rng).unwrap();
        let orig = &s.worm.path;
        for idx in 0..3 * slices {
            let k = Kink {
                m,
                axis: dimensions - 1,
                sign: 1,
            };
            let back = Kink { sign: -1, ..k };
            let (p, seam, f) = k.translate(orig, &s.seam, idx, 2., &k.weights(orig, &s.seam));
            let (q, images, r) = back.translate(&p, &seam, idx, 2., &back.weights(&p, &seam));
            // Recompute the full axis action independently of the shift profile.
            let action = |path: &Path, s: &[i64]| {
                (0..3 * slices)
                    .map(|j| k.delta(path, s, j).powi(2))
                    .sum::<f64>()
                    * slices as f64
                    / (4. * m.lambda * m.beta)
            };
            let probability = |w: Vec<f64>| w[idx] / w.iter().sum::<f64>();
            let expected = action(orig, &s.seam) - action(&p, &seam)
                + 2. * (f64::from(rare(&p)) - f64::from(rare(orig)))
                + probability(back.weights(&p, &seam)).ln()
                - probability(k.weights(orig, &s.seam)).ln();
            assert!((f - expected).abs() < 1e-10);
            assert_eq!(images, s.seam);
            assert_eq!(orig.winding, q.winding);
            assert!((f + r).abs() < 1e-10);
            for (x, y) in orig.beads.iter().zip(q.beads) {
                assert!((x - y).abs() < 1e-12);
            }
        }
    }
}
