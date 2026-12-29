//! Equilibrium AIM. ED is evaluated only after the contour iteration.
use nalgebra::Complex;
use qmc_rs::steady::{
    inchworm_keldysh::{InchwormKeldysh, InchwormKeldyshConfig},
    keldysh::{exact_reference, BathLevel, KeldyshContour, KeldyshModel, KeldyshProbe},
};
use std::time::Instant;

fn compare(u: f64, end: usize, resolution: usize, rungs: usize, oca: bool) -> f64 {
    let contour = KeldyshContour::new((end + 1) as f64, 5.0).unwrap();
    let model = KeldyshModel::new(
        -0.3,
        u,
        contour,
        &[BathLevel::new(-1., 0.8), BathLevel::new(1., 0.8)],
    )
    .unwrap();
    let times: Vec<_> = (0..=2 * end).map(|i| i as f64 / 2.).collect();
    let probe = KeldyshProbe::new(1., times.clone()).unwrap();
    let config = InchwormKeldyshConfig::new()
        .with_steps((2 * end + 7) * resolution)
        .with_rungs(rungs, oca)
        .with_iteration(60, 0.6, 1e-9);
    let solver = InchwormKeldysh::new(&model, config).unwrap();
    let dt = solver.grid().spacing();
    assert_eq!(dt, 1. / resolution as f64);
    let start = Instant::now();
    let s = solver.solve(&probe).unwrap();
    let elapsed = start.elapsed();
    let ed = exact_reference(&model, &times).unwrap();
    let dn = (s.occupation() - ed.occupation()).abs();
    let mut dl = 0_f64;
    let mut dr = 0_f64;
    let mut last = 0.;
    for i in 0..times.len() {
        let lesser = (s.lesser()[i] - ed.lesser()[i]).norm();
        last = (s.retarded()[i] - (ed.greater()[i] - ed.lesser()[i])).norm();
        assert!(lesser.is_finite() && last.is_finite());
        dl = dl.max(lesser);
        dr = dr.max(last);
    }
    println!("U={u} t={end} dt={dt} r={rungs} oca={oca} n={:.8}/{:.8} dn={dn:.3e} dl={dl:.3e} dr={dr:.3e} last={last:.3e} drift={:.3e} iter={} res={:.2e} {elapsed:?}",s.occupation(),ed.occupation(),s.max_density_drift(),s.sweeps(),s.residual());
    assert!((s.retarded()[0] - Complex::new(0., -1.)).norm() < 1e-12);
    let collision = s.max_collision_residual();
    println!("collision={collision:.3e}");
    assert!(s.residual() <= 1e-9 && dn < 0.015 && s.max_density_drift() < 0.015);
    assert!(collision.is_finite());
    if rungs == 1 {
        assert!(collision < 1e-7);
    }
    if u == 0.1 {
        assert!(dn < 0.004 && s.max_density_drift() < 0.0007);
    }
    dr.max(dl)
}

#[test]
fn atomic_curvature() {
    let u = 0.1;
    let model = KeldyshModel::new(
        -u / 2.,
        u,
        KeldyshContour::new(5., 5.).unwrap(),
        &[BathLevel::new(1., 0.)],
    )
    .unwrap();
    let solver = InchwormKeldysh::new(&model, InchwormKeldyshConfig::new().with_steps(60)).unwrap();
    let s = solver
        .solve(&KeldyshProbe::new(1., vec![0., 4.]).unwrap())
        .unwrap();
    let target = Complex::new(0., -(2. * u).cos());
    println!("atomic {:?} vs {target:?}", s.retarded()[1]);
    assert!((s.retarded()[1] - target).norm() < 0.005);
}

#[test]
fn off_grid_equal_time() {
    let model = KeldyshModel::new(
        -0.3,
        0.2,
        KeldyshContour::new(4., 5.).unwrap(),
        &[BathLevel::new(-1., 0.8), BathLevel::new(1., 0.8)],
    )
    .unwrap();
    let solver = InchwormKeldysh::new(&model, InchwormKeldyshConfig::new().with_steps(98)).unwrap();
    let s = solver
        .solve(&KeldyshProbe::new(0.5, vec![0., 1.]).unwrap())
        .unwrap();
    let ed = exact_reference(&model, &[0.]).unwrap();
    assert!((s.occupation() - ed.occupation()).abs() < 0.001);
    assert!((s.lesser()[0].im - s.occupation()).abs() < 1e-12);
}

#[test]
#[cfg_attr(debug_assertions, ignore = "dense grid scan, run in release")]
fn finite_u_grid_and_truncation() {
    let mut previous = 0.003;
    for k in [2, 4, 8] {
        let error = compare(0.1, 12, k, 1, false);
        assert!(error < 0.7 * previous);
        previous = error;
    }
    assert!(previous < 0.0006);
    assert!(compare(0.35, 12, 4, 1, false) < 0.01);
    assert!(compare(0.35, 12, 4, 2, false) < 0.015);
    assert!(compare(0.35, 12, 4, 2, true) < 0.01);
    // Negative control for the weak-coupling envelope.
    assert!((0.05..0.1).contains(&compare(0.8, 12, 4, 1, false)));
}

#[test]
#[ignore = "dense contour solve, run in release"]
fn long_contour() {
    let mut previous = 0.015;
    for k in [2, 4, 8] {
        let error = compare(0.1, 40, k, 1, false);
        assert!(error < previous);
        previous = error;
    }
    assert!(previous < 0.008);
}
