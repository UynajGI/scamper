//! Independent Wick counts, Gaussian integral and pinned upstream comparisons.
use nalgebra::Complex;
use qmc_rs::diagrammatic::{
    electron_gas::ElectronGas3d,
    skeleton::{gaussian_bold, integrate_box, ChordDiagram},
};
use std::f64::consts::{PI, TAU};
type C = Complex<f64>;

#[test]
fn wick_counts_and_routing() {
    for (n, (all, proper, bold)) in [
        (1, 1, 1),
        (3, 2, 1),
        (15, 10, 4),
        (105, 74, 27),
        (945, 706, 248),
        (10395, 8162, 2830),
    ]
    .into_iter()
    .enumerate()
    {
        let graphs = ChordDiagram::enumerate(n + 1).unwrap();
        assert_eq!(graphs.len(), all);
        assert_eq!(graphs.iter().filter(|g| g.is_irreducible()).count(), proper);
        assert_eq!(graphs.iter().filter(|g| g.is_skeleton()).count(), bold);
        assert!(graphs
            .iter()
            .all(|g| !g.is_skeleton() || g.is_irreducible()));
    }
    let graphs = ChordDiagram::enumerate(2).unwrap();
    let crossed = graphs.iter().find(|g| g.is_skeleton()).unwrap();
    assert_eq!(crossed.chords(), &[(0, 2), (1, 3)]);
    let sum: C = graphs
        .iter()
        .map(|g| g.weight(|i| [2., 3.][i].into(), |s, _| [5., 7., 11.][s].into()))
        .sum();
    assert_eq!(sum, C::new(6930., 0.));
    // Transfers x,y on the crossing give x(x+y)y on the backbone.
    let result = integrate_box(&[(0., 1., 256); 2], |x| {
        crossed.weight(
            |_| 1.0.into(),
            |_, active| active.iter().map(|&i| x[i]).sum::<f64>().into(),
        )
    })
    .unwrap();
    assert!((result.re - 1. / 3.).abs() < 2e-6);
    // MCIntegration.jl src/main.jl example.
    let square =
        integrate_box(&[(0., 1., 256); 2], |x| (x[0] * x[0] + x[1] * x[1]).into()).unwrap();
    assert!((square.re - 2. / 3.).abs() < 3e-6);
    // Published estimate and one standard error, src/vegas/montecarlo.jl:68-69.
    let vegas = (0.667203631824444, 0.0005046485925614018);
    assert!((square.re - vegas.0).abs() < 2. * vegas.1);
}

#[test]
fn bold_self_energy_matches_explicit_dressed_lines() {
    let variance = 0.04;
    let b = gaussian_bold(C::new(0.35, 1.), variance, 6, 1e-14, 100).unwrap();
    let explicit: C = (1..=6)
        .flat_map(|order| ChordDiagram::enumerate(order).unwrap())
        .filter(ChordDiagram::is_skeleton)
        .map(|g| g.weight(|_| variance.into(), |_, _| b.green))
        .sum();
    assert!((explicit - b.sigma).norm() < 1e-13);
}

#[test]
fn gaussian_resolvent_against_direct_average() {
    let z = C::new(0., 1.);
    for variance in [0.01, 0.04] {
        let exact = integrate_box(&[(-10., 10., 32768)], |x| {
            C::new((-0.5 * x[0] * x[0]).exp() / TAU.sqrt(), 0.) / (z - x[0] * f64::sqrt(variance))
        })
        .unwrap();
        let mut previous = 1.;
        for order in 1..=7 {
            let b = gaussian_bold(z, variance, order, 1e-14, 100).unwrap();
            let err = (b.green - exact).norm();
            println!(
                "variance={variance} n={order} G={:?} error={err:e} residual={:e}",
                b.green, b.residual
            );
            assert!(err < previous && b.residual <= 1e-14);
            assert!(((z - b.sigma) * b.green - 1.).norm() < 2e-14);
            previous = err;
        }
        assert!(previous < 2e-6);
    }
    assert_eq!(gaussian_bold(z, 0., 1, 1e-12, 1).unwrap().green, z.inv());
    assert!(gaussian_bold(z, 0.04, 2, 1e-12, 1).is_err());
    assert!(gaussian_bold(z, 2., 2, 1e-12, 100).is_err());
}

#[test]
fn gas_matches_electron_gas_jl() {
    let gas = ElectronGas3d::new(0.5, 1.).unwrap();
    // Regenerate with r4c_reference.jl. Columns q, n, Π(T=0), Π(β=2,8,32), exchange.
    let rows = [
        (
            0.5,
            0.,
            [-0.024795801900949804; 3],
            [
                -0.022686780096035922,
                -0.024604362627401625,
                -0.024784900366603708,
            ],
            -0.5805842506083355,
        ),
        (
            2.,
            0.,
            [-0.012665147955292222; 3],
            [
                -0.01406198920179686,
                -0.012748779883464298,
                -0.012670241437972072,
            ],
            -0.05603552175924584,
        ),
        (
            3.,
            0.,
            [-0.004171910752861168; 3],
            [
                -0.006448793995939655,
                -0.004305568191580304,
                -0.004180060124463136,
            ],
            -0.024129085980255236,
        ),
        (
            1.,
            1.,
            [
                -0.0026060676869108985,
                -0.011834593224787037,
                -0.01948949901659833,
            ],
            [
                -0.0030919885910657588,
                -0.01173893017869552,
                -0.019476588317496074,
            ],
            -1. / PI,
        ),
    ];
    let mut worst = 0.0_f64;
    for (q, n, cold, warm, fock) in rows {
        assert!((gas.exchange(q, 1.).unwrap() - fock).abs() < 1e-14);
        for (i, beta) in [2., 8., 32.].into_iter().enumerate() {
            for (t, reference) in [(0., cold[i]), (1. / beta, warm[i])] {
                let actual = gas.bubble(q, TAU * n / beta, t, 32768).unwrap();
                worst = worst.max((actual - reference).abs());
            }
        }
    }
    println!("max bubble error {worst:e}");
    assert!(worst < 1e-9);
    assert_eq!(gas.bubble(0., 1., 0., 16).unwrap(), 0.);
    assert!((gas.bubble(0., 0., 0., 16).unwrap() + 0.25 / PI.powi(2)).abs() < 1e-15);
    assert_eq!(gas.exchange(0., 1.).unwrap(), -2. / PI);
}

#[test]
fn bad_domains_are_observable() {
    assert!(ChordDiagram::enumerate(7).is_err());
    assert!(integrate_box(&[(0., 1., 0)], |_| 1.0.into()).is_err());
    assert!(integrate_box(&[(0., 1., 2)], |_| f64::NAN.into()).is_err());
    assert!(ElectronGas3d::new(0., 1.).is_err());
    assert!(ElectronGas3d::new(1., 1.)
        .unwrap()
        .bubble(1., 0., -1., 4)
        .is_err());
}
