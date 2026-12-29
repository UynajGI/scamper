use nalgebra::Complex as C;
use qmc_rs::impurity::cluster::Dca;
use std::f64::consts::PI;

const BETA: f64 = 3.;
const U: f64 = 2.;
fn frequencies(n: usize) -> Vec<C<f64>> {
    (0..n)
        .map(|i| C::new(0., (2 * i + 1) as f64 * PI / BETA))
        .collect()
}

#[test]
fn isolated_annealed_dimer_vs_grand_canonical_spectrum() {
    // Uniform sectors have eigenenergies +/-U/2 +/-t. Staggered sectors
    // have +/-sqrt(t^2+U^2/4). Include the centered static energy.
    let v = U / 2.;
    let split = (1. + v * v).sqrt();
    let uniform = (BETA * v).cosh() + BETA.cosh();
    let staggered = 1. + (BETA * split).cosh();
    let p = uniform / (2. * (uniform + staggered));
    let mut last = f64::INFINITY;
    for n in [16, 32, 64, 128] {
        let z = frequencies(n);
        let dca = Dca {
            patches: &[vec![(-1., 1.)], vec![(1., 1.)]],
            z: &z,
            mixing: 1.,
            tolerance: 1e-11,
            max_steps: 5,
        };
        let r = dca
            .falicov_kimball(&vec![C::default(); 2 * n], BETA, U)
            .unwrap();
        assert!(r.cluster.converged);
        let err = (r.probabilities[0] - p).abs();
        eprintln!("N={n}, P00={}, exact={p}, err={err}", r.probabilities[0]);
        assert!(err < last / 7.);
        last = err;
        assert_eq!(r.probabilities[1], r.probabilities[2]);
        assert!((r.probabilities[3] - r.probabilities[0]).abs() < 1e-13);
        if n == 128 {
            let w = z[0];
            for (k, t) in [(0, 1.), (1, -1.)] {
                let g = p * ((w + t - v).inv() + (w + t + v).inv())
                    + (1. - 2. * p) * (w - t) / (w * w - split * split);
                assert!((r.cluster.coarse[k] - g).norm() < 1e-8);
            }
        }
    }
    assert!(last < 1e-8);
}

#[test]
fn finite_patch_feedback_and_split_restart() {
    let z = frequencies(48);
    let mut dca = Dca {
        patches: &[vec![(-1.4, 1.), (-0.6, 1.)], vec![(0.6, 1.), (1.4, 1.)]],
        z: &z,
        mixing: 0.65,
        tolerance: 1e-11,
        max_steps: 80,
    };
    let initial = vec![C::default(); 2 * z.len()];
    let full = dca.falicov_kimball(&initial, BETA, U).unwrap();
    assert!(full.cluster.converged);
    assert!(full.cluster.sigma.iter().all(|v| v.im < 0.));
    let free = dca.falicov_kimball(&initial, BETA, 0.).unwrap();
    assert_eq!(free.probabilities, [0.25; 4]);
    assert!(free.cluster.converged && free.cluster.residuals.len() == 1);
    dca.max_steps = 4;
    let first = dca.falicov_kimball(&initial, BETA, U).unwrap();
    assert!(!first.cluster.converged);
    assert!((first.probabilities[0] - full.probabilities[0]).abs() > 1e-6);
    dca.max_steps = 76;
    let resumed = dca
        .falicov_kimball(&first.cluster.next_sigma, BETA, U)
        .unwrap();
    assert_eq!(resumed.cluster.sigma, full.cluster.sigma);
    assert_eq!(resumed.cluster.residuals, full.cluster.residuals[4..]);
    assert_eq!(resumed.probabilities, full.probabilities);
    eprintln!(
        "steps={}, residual={:?}, weights={:?}, sigma0={:?}",
        full.cluster.residuals.len(),
        full.cluster.residuals.last(),
        full.probabilities,
        full.cluster.sigma[0]
    );
    assert!(dca.falicov_kimball(&initial, BETA * 2., U).is_err());
    assert!(dca.falicov_kimball(&initial, BETA, f64::NAN).is_err());
}
