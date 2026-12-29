use nalgebra::Complex as C;
use qmc_rs::impurity::cluster::Dca;
use std::f64::consts::PI;

#[test]
fn embedded_staggered_binary_dimer() {
    // Two equally probable staggered fields +/-V couple K=0 and pi.
    // Their off-diagonal resolvents cancel. Each patch has width 2w.
    let (v, w) = (0.6, 0.4);
    let z = C::new(0., 1.);
    let dca = Dca {
        patches: &[
            vec![(-1. - w, 1.), (-1. + w, 1.)],
            vec![(1. - w, 1.), (1. + w, 1.)],
        ],
        z: &[z],
        mixing: 0.7,
        tolerance: 1e-12,
        max_steps: 64,
    };
    let r = dca
        .solve(&[C::default(); 2], |g| {
            let a = g[0].inv();
            let b = g[1].inv();
            let det = a * b - v * v;
            Ok(vec![b / det, a / det])
        })
        .unwrap();
    assert!(r.converged && r.residuals.len() > 2);
    for k in 0..2 {
        let other = if k == 0 { z - 1. } else { z + 1. };
        let exact = v * v / (other - w * w / (other - r.sigma[1 - k]));
        assert!((r.sigma[k] - exact).norm() < 1e-12);
        assert!(r.sigma[k].im < 0.);
    }
}

#[test]
fn dimer_dyson_and_unmixed_convergence() {
    let mut dca = Dca {
        patches: &[vec![(-1., 1.)], vec![(1., 1.)]],
        z: &[C::new(0., 1.), C::new(0., 3.)],
        mixing: 0.5,
        tolerance: 1e-11,
        max_steps: 50,
    };
    let initial = [C::new(0., -0.5); 4];
    let r = dca.solve(&initial, |g| Ok(g.to_vec())).unwrap();
    assert!(r.converged);
    assert!((r.residuals[1] - 0.25).abs() < 1e-12);
    for (i, g) in r.coarse.iter().enumerate() {
        let exact = C::new(
            if i % 2 == 0 { 1. } else { -1. },
            if i < 2 { 1. } else { 3. },
        )
        .inv();
        assert!((*g - exact).norm() < 1e-11);
    }
    dca.max_steps = 1;
    dca.mixing = 1e-15;
    assert!(!dca.solve(&initial, |g| Ok(g.to_vec())).unwrap().converged);
    assert!(dca.solve(&initial, |_| Ok(vec![])).is_err());
    assert!(dca.solve(&initial, |_| Ok(vec![C::default(); 4])).is_err());
    let bad = [vec![(0., 1.), (1., -1.)]];
    dca.patches = &bad;
    assert!(dca.solve(&initial[..2], |g| Ok(g.to_vec())).is_err());
}

// DCA++ input_singleband.json. Four triangles about each patch center,
// 3 subdivisions, interlaced periods=2, degree-three simplex quadrature.
fn chain_patch(k: f64) -> Vec<(f64, f64)> {
    let mut patch = Vec::new();
    for i in 0..8 {
        for j in 0..8 - i {
            for a in [1., -1.] {
                if i + j == 7 && a < 0. {
                    continue;
                }
                let b = i as f64 + (1. - a) / 2.;
                let c = j as f64 + (1. - a) / 2.;
                let center = (b + c + a * 2. / 3.) / 8.;
                let shift = if (4. * PI * center).sin() < 0. {
                    2.
                } else {
                    0.
                };
                for (u, v, w) in [
                    (1. / 3., 1. / 3., -27.),
                    (0.2, 0.2, 25.),
                    (0.6, 0.2, 25.),
                    (0.2, 0.6, 25.),
                ] {
                    for q in [
                        (b - c + a * (u - v)) / 8.,
                        (b + c + a * (u + v)) / 8. - shift,
                    ] {
                        for sign in [-1., 1.] {
                            patch.push((-2. * (k + sign * q * PI / 6.).cos(), w));
                        }
                    }
                }
            }
        }
    }
    patch
}

#[test]
fn dca_plus_plus_six_momenta() {
    let patches: Vec<_> = (0..6).map(|i| chain_patch(i as f64 * PI / 3.)).collect();
    let dca = Dca {
        patches: &patches,
        z: &[C::new(0., PI)],
        mixing: 1.,
        tolerance: 1e-12,
        max_steps: 2,
    };
    let sigma = C::new(0., -4. / PI);
    let r = dca
        .solve(&[C::default(); 6], |g| {
            Ok(g.iter().map(|v| (v.inv() - sigma).inv()).collect())
        })
        .unwrap();
    assert!(r.converged);
    let reference = [
        C::new(0., -0.20632488928950754),
        C::new(0.040630442643894, 0.),
        C::new(0., 0.006499484948868432),
        C::new(-0.0016753520216071518, 0.),
        C::new(0., 0.006499484948868395),
        C::new(0.04063044264389399, 0.),
    ];
    for (j, expected) in reference.iter().enumerate() {
        let value = r
            .coarse
            .iter()
            .enumerate()
            .map(|(k, g)| g * C::from_polar(1., (k * j) as f64 * PI / 3.))
            .sum::<C<f64>>()
            / 6.;
        eprintln!("r={j} G={value} error={}", (value - expected).norm());
        assert!((value - expected).norm() < 1e-12);
    }
}
