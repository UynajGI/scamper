use super::*;
use rand::RngExt;

fn dimer() -> Integrals {
    Integrals::from_cholesky(
        [1, 1],
        0.25,
        DMatrix::from_row_slice(2, 2, &[0., -1., -1., 0.]),
        vec![
            DMatrix::from_row_slice(2, 2, &[2., 0., 0., 0.]),
            DMatrix::from_row_slice(2, 2, &[0., 0., 0., 2.]),
        ],
    )
    .unwrap()
}

#[test]
fn terminal_zero_preserves_branch_and_rng() {
    let f = dimer();
    let mut t = f.reference();
    t[0][(1, 0)] = Complex::new(0.4, 0.2);
    let p = Propagator::new(f, t.clone(), 0.01).unwrap();
    let left = p.terminal_projection(0., 0.125).unwrap();
    let mut a = Afqmc::new(p, vec![t; 7]).unwrap();
    let mut b = a.clone();
    let mut x = Xoshiro256PlusPlus::seed_from_u64(810);
    let mut y = x.clone();
    for _ in 0..4 {
        let old = a.step(&mut x).unwrap();
        let (stats, pair) = b.step_with_terminal(&mut y, &left).unwrap();
        assert_eq!(old.energy, stats.energy);
        close((pair.numerator - old.energy).norm(), 0., 1e-12);
        close((pair.denominator - 1.).norm(), 0., 1e-12);
        assert_eq!(a.walkers(), b.walkers());
    }
    assert_eq!(x.random::<u64>(), y.random::<u64>());
}

#[test]
fn terminal_exchange_and_complex_minors() {
    let l = DMatrix::from_row_slice(3, 3, &[1., 0.2, -0.3, 0.2, 0.5, 0.1, -0.3, 0.1, 0.7]);
    let f = Integrals::from_cholesky([2, 1], -0.3, DMatrix::identity(3, 3), vec![l]).unwrap();
    let mut t = f.occupied_reference([&[2, 0], &[1]]).unwrap();
    t[0][(1, 0)] = Complex::new(0.1, 0.4);
    let mut w = t.clone();
    w[0][(1, 1)] = Complex::new(0.3, -0.1);
    w[1][(2, 0)] = Complex::new(-0.2, 0.5);
    let p = Propagator::new(f, t, 0.01).unwrap();
    let pair = p.terminal_projection(0., 0.1).unwrap().measure(&w).unwrap();
    close((pair.numerator - p.mixed(&w).unwrap()).norm(), 0., 1e-12);
    w[0].swap_columns(0, 1);
    let left = p.terminal_projection(0.5, 0.1).unwrap();
    let swapped = left.measure(&w).unwrap();
    w[0].swap_columns(0, 1);
    let original = left.measure(&w).unwrap();
    close((original.numerator - swapped.numerator).norm(), 0., 1e-12);
    close(
        (original.denominator - swapped.denominator).norm(),
        0.,
        1e-12,
    );
    for i in 0..3 {
        w[0][(i, 1)] = w[0][(i, 0)];
    }
    assert!(left.measure(&w).is_err());
}

#[test]
fn terminal_hubbard_exact_and_invalid_inputs() {
    let f = dimer();
    let t = f.reference();
    let p = Propagator::new(f.clone(), t.clone(), 0.01).unwrap();
    // Independent ED in the even (ionic,covalent) block plus odd ionic state.
    let gap = 8_f64.sqrt();
    for s in [0., 0.37, 12.] {
        let left = p.terminal_projection(s, 0.125).unwrap();
        let pair = left.measure(&t).unwrap();
        let mut z = 0.;
        let mut e = 0.;
        for (energy, weight) in [
            (4., 0.5),
            (2. - gap, 0.25 * (1. - 2. / gap)),
            (2. + gap, 0.25 * (1. + 2. / gap)),
        ] {
            let w = weight * (-s * energy).exp();
            z += w;
            e += w * energy;
        }
        close(pair.denominator.re, 1., 1e-12);
        close(pair.numerator.re, 0.25 + e / z, 2e-12);
        assert!(left
            .measure(&f.occupied_reference([&[1], &[1]]).unwrap())
            .is_err());
    }
    for (s, dt) in [
        (-1., 0.1),
        (1., 0.),
        (f64::NAN, 1.),
        (1., f64::INFINITY),
        (1., 1e-20),
    ] {
        assert!(p.terminal_projection(s, dt).is_err());
    }
    let mut singular = t;
    singular[0].fill(Complex::new(0., 0.));
    assert!(Propagator::new(f, singular, 0.01).is_err());
    let big = Integrals::from_cholesky([4, 4], 0., DMatrix::identity(8, 8), vec![]).unwrap();
    assert!(Propagator::new(big.clone(), big.reference(), 0.01)
        .unwrap()
        .terminal_projection(1., 0.1)
        .is_err());
}
