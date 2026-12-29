//! Real-time checks against short-time moments and independent star ED.
use nalgebra::Complex;
use qmc_rs::steady::{
    inchworm::KeldyshGrid,
    resonant::{discretize_bath, quench},
    BathLevel,
};
type C = Complex<f64>;

#[test]
fn short_time_moments() {
    let bath = [BathLevel::new(0., 0.8)];
    let dt = 1e-4;
    let series = quench(KeldyshGrid::new(dt, 16).unwrap(), &bath, 0.3, 1., 0.2).unwrap();
    assert_eq!(series[0].retarded, C::new(0., -1.));
    assert_eq!(series[0].occupation, 0.2);
    let a = series[1];
    assert!((a.retarded.re / dt + 0.3).abs() < 1e-8);
    assert!((2. * (1. + a.retarded.im) / (dt * dt) - 0.73).abs() < 1e-7);
    assert!(((a.occupation - 0.2) / (dt * dt) - 0.64 * 0.3).abs() < 1e-7);
    assert!(discretize_bath(1., 8, |_| -1.).is_err());
    assert!(quench(KeldyshGrid::new(dt, 16).unwrap(), &bath, 0., 0., 0.).is_err());
}

#[test]
fn soft_band_quench_vs_star_ed() {
    let bath = discretize_bath(20., 512, |e| {
        1. / ((1. + (e - 1.5).exp()) * (1. + (-e - 1.5).exp()))
    })
    .unwrap();
    // (Re G^R, Im G^R, density), 1024 levels on [-24,24], r4c_reference.jl.
    for (eps, temp, ed) in [
        (
            0.,
            1.,
            [
                (0., -0.814052684684971, 0.16865911327866204),
                (0., -0.16639430421129822, 0.4861564677630674),
                (0., -0.022343275635084082, 0.499750389016983),
                (0., -0.00040286865238564504, 0.4999999188484589),
                (0., -1.309775163730578e-7, 0.5),
            ],
        ),
        (
            0.7,
            0.25,
            [
                (-0.5533695625354002, -0.6047173376136896, 0.1398165919164925),
                (0.1698530639574566, 0.11792281017624577, 0.16114746982331155),
                (
                    -0.03270423017038403,
                    0.01690286539602288,
                    0.15624538540204297,
                ),
                (
                    0.0010258767054942954,
                    0.0005561503509939394,
                    0.15609810490065323,
                ),
                (
                    -8.98870404539553e-7,
                    7.528319486765009e-7,
                    0.15609795997323694,
                ),
            ],
        ),
    ] {
        let mut previous = 1.;
        for steps in [50, 100, 200] {
            let grid = KeldyshGrid::new(1. / steps as f64, 40 * steps + 1).unwrap();
            let series = quench(grid, &bath, eps, temp, 0.).unwrap();
            let norm = series
                .iter()
                .map(|a| a.norm_defect.abs())
                .fold(0., f64::max);
            assert!(norm < 1e-10);
            let mut worst = 0.0_f64;
            for (t, (re, im, n)) in [1, 5, 10, 20, 40].into_iter().zip(ed) {
                let p = series[t * steps];
                let dg = (p.retarded - C::new(re, im)).norm();
                let dn = (p.occupation - n).abs();
                worst = worst.max(dg).max(dn);
                if t == 40 {
                    println!("eps={eps} dt={} G40={:?} n40={} dg={dg:e} dn={dn:e} worst={worst:e} norm={norm:e}",grid.dt(),p.retarded,p.occupation);
                    assert!(dg < 2e-9 && dn < 1e-9);
                }
            }
            assert!(worst < previous * 0.3);
            previous = worst;
        }
        assert!(previous < 5e-6);
    }
}
