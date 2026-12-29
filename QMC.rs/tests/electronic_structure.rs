use nalgebra::{Complex, DMatrix};
use qmc_rs::variational::{electronic_structure::*, GtoOrbital, Point, Positions};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::f64::consts::{PI, TAU};

#[path = "electronic_structure/convergence.rs"]
mod convergence;
#[path = "electronic_structure/replicas.rs"]
mod replicas;
#[path = "electronic_structure/terminal.rs"]
mod terminal;
#[path = "electronic_structure/terminal_mc.rs"]
mod terminal_mc;
#[path = "electronic_structure/upstream.rs"]
mod upstream;

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{a} != {b}, tolerance {tol}");
}
fn positions(x: &[Point]) -> Positions {
    Positions::from_flat(x.concat()).unwrap()
}
fn ion(center: Point, charge: f64) -> Ion {
    Ion {
        center,
        charge,
        ecp: None,
    }
}
fn sto(center: Point, exponent: f64) -> (f64, Primitive) {
    (1.0, Primitive::Slater1s { center, exponent })
}
fn product(orbital: Orbital, n: usize) -> Trial {
    Trial {
        spins: [1, n - 1],
        orbitals: vec![orbital],
        expansion: Expansion::Slater(vec![Configuration {
            coefficient: 1.0,
            occupied: [vec![0], vec![0; n - 1]],
        }]),
    }
}
fn atom(z: f64, alpha: f64, n: usize) -> Molecule {
    Molecule::new(
        product(vec![sto([0.0; 3], alpha)], n),
        vec![ion([0.0; 3], z)],
        None,
    )
    .unwrap()
}
fn distance(a: Point, b: Point) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[test]
fn hydrogen_helium_and_bonding_h2() {
    let a = [0.0; 3];
    let b = [1.4, 0.0, 0.0];
    let r = [0.31, -0.7, 0.29];
    let s = [1.1, 0.4, 0.8];
    let x = positions(&[r, s]);
    let h = atom(1.0, 1.0, 1);
    for p in [r, s, [0.1, 0.0, 0.0]] {
        close(h.local(&positions(&[p])).unwrap().energy(), -0.5, 1e-13);
    }
    assert!(h.local(&positions(&[a])).is_err());
    assert!(h.local(&x).is_err());
    let z = 27.0 / 16.0;
    let he = atom(2.0, z, 2);
    let exact =
        -z * z + (z - 2.0) * (1.0 / distance(r, a) + 1.0 / distance(s, a)) + 1.0 / distance(r, s);
    close(he.local(&x).unwrap().energy(), exact, 1e-13);
    let h2 = Molecule::new(
        product(vec![sto(a, 1.0), sto(b, 1.0)], 2),
        vec![ion(a, 1.0), ion(b, 1.0)],
        None,
    )
    .unwrap();
    // For a bonding orbital, H phi / phi is -1/2 plus the attraction
    // to the other center weighted by the atomic orbital on each site.
    let single = |p| {
        let u = distance(p, a);
        let v = distance(p, b);
        -0.5 - ((-u).exp() / v + (-v).exp() / u) / ((-u).exp() + (-v).exp())
    };
    close(
        h2.local(&x).unwrap().energy(),
        single(r) + single(s) + 1.0 / distance(r, s) + 1.0 / 1.4,
        1e-13,
    );
    eprintln!(
        "local H={} He={} H2={}",
        h.local(&positions(&[r])).unwrap().energy(),
        he.local(&x).unwrap().energy(),
        h2.local(&x).unwrap().energy()
    );
    assert!(he.local(&positions(&[r, r])).is_err());
}

#[test]
fn pair_states_ci_sign_and_laplacian() {
    let m = DMatrix::from_row_slice(
        4,
        4,
        &[
            0., 1., 2., 3., -1., 0., 4., 5., -2., -4., 0., 6., -3., -5., -6., 0.,
        ],
    );
    close(pfaffian(&m).unwrap(), 6. - 10. + 12., 1e-13);
    assert!(pfaffian(&DMatrix::identity(4, 4)).is_err());
    let orbitals = vec![
        vec![sto([0.; 3], 1.0)],
        vec![sto([1.; 3], 1.4)],
        vec![sto([-1.; 3], 0.7)],
    ];
    let build = |expansion| {
        Molecule::new(
            Trial {
                spins: [2, 2],
                orbitals: orbitals.clone(),
                expansion,
            },
            vec![],
            None,
        )
        .unwrap()
    };
    let d = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![1.0, -0.4, 0.2]));
    let mut p = DMatrix::zeros(6, 6);
    p.view_mut((0, 3), (3, 3)).copy_from(&d);
    p.view_mut((3, 0), (3, 3)).copy_from(&(-&d));
    let pf = build(Expansion::Pfaffian(p));
    let agp = build(Expansion::Agp(d));
    let ci = build(Expansion::Slater(
        [(0, 1, -0.4), (0, 2, 0.2), (1, 2, -0.08)]
            .into_iter()
            .map(|(i, j, coefficient)| Configuration {
                coefficient,
                occupied: [vec![i, j], vec![i, j]],
            })
            .collect(),
    ));
    let r = [
        [0.1, 0.3, -0.5],
        [1., 1.2, 0.8],
        [0.4, -0.3, 0.1],
        [0.7, 0.3, 0.9],
    ];
    let x = positions(&r);
    let swapped = positions(&[r[1], r[0], r[2], r[3]]);
    let v = ci.amplitude(&x).unwrap();
    assert!(v.abs() > 1e-4);
    let h = 0.0001;
    let mut lap = 0.0;
    for i in 0..12 {
        let mut y = x.clone();
        y.as_mut_slice()[i] += h;
        let plus = ci.amplitude(&y).unwrap();
        y.as_mut_slice()[i] -= 2. * h;
        let minus = ci.amplitude(&y).unwrap();
        lap += (plus + minus - 2. * v) / (h * h * v);
        close(
            pf.derivatives(&x).unwrap().drift[i / 3][i % 3],
            (plus - minus) / (2. * h * v),
            2e-7,
        );
    }
    for (model, sign) in [(&pf, -1.), (&agp, 1.), (&ci, 1.)] {
        close(model.amplitude(&x).unwrap(), sign * v, 1e-13);
        close(model.amplitude(&swapped).unwrap(), -sign * v, 1e-13);
        close(model.derivatives(&x).unwrap().laplacian_ratio, lap, 3e-6);
    }
}

#[test]
fn ewald_qmcpack_diamond_madelung_and_twist() {
    // QMCPACK test_EwaldRef.cpp, diamondC_2x1x1, uniform background.
    let vectors = [
        [6.7463223, 6.7463223, 0.],
        [0., 3.37316115, 3.37316115],
        [3.37316115, 0., 3.37316115],
    ];
    let charges = [
        ([0.; 3], 4.),
        ([1.68658058; 3], 4.),
        ([3.37316115, 3.37316115, 0.], 4.),
        ([5.05974173, 5.05974173, 1.68658058], 4.),
    ];
    let e = Cell::new(vectors, 0.7, 9, [0.; 3])
        .unwrap()
        .ewald(&charges)
        .unwrap();
    // QMCPACK EwaldRef.cpp ewaldEnergy, default tol=1e-10.
    let converged = Cell::new(vectors, 0.7, 11, [0.; 3])
        .unwrap()
        .ewald(&charges)
        .unwrap();
    eprintln!("diamond cutoff9={e} cutoff11={converged}");
    close(e, -25.55133445263035, 2e-10);
    close(converged, -25.55133445263035, 1e-11);
    // The rounded upstream regression uses Catch2 Approx, scale=1.
    close(
        e,
        -25.551326969,
        100. * f32::EPSILON as f64 * (1. + e.abs()),
    );
    let cube = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    for a in [1.6, 3.2] {
        let cell = Cell::new(cube, a, 7, [0.25, 0., 0.]).unwrap();
        close(
            cell.ewald(&[([0.; 3], 1.)]).unwrap(),
            -2.837297479480619 / 2.,
            1e-12,
        );
        // CsCl Madelung constant, nearest-neighbour distance sqrt(3)/2.
        close(
            cell.ewald(&[([0.; 3], 1.), ([0.5; 3], -1.)]).unwrap(),
            -1.76267477307099 * 2. / 3f64.sqrt(),
            2e-12,
        );
        let trial = product(
            vec![(
                1.,
                Primitive::Cosine {
                    index: [1, 0, 0],
                    phase: 0.,
                },
            )],
            1,
        );
        let model = Molecule::new(trial, vec![], Some(cell)).unwrap();
        let x = positions(&[[0.125, 0., 0.]]);
        let y = positions(&[[1.125, 0., 0.]]);
        let local = model.local(&x).unwrap();
        close(local.kinetic, 0.5 * (TAU * TAU + (PI / 2.).powi(2)), 1e-12);
        close(local.imaginary, PI * PI, 1e-12);
        close(
            model.phase(&y).unwrap() - model.phase(&x).unwrap(),
            PI / 2.,
            1e-12,
        );
        close(model.local(&y).unwrap().energy(), local.energy(), 1e-12);
    }
    assert!(Cell::new([[1.; 3]; 3], 1., 3, [0.; 3]).is_err());
}

fn pseudo(powers: [u8; 3]) -> Molecule {
    let orbital = GtoOrbital::new(0.5, vec![(1., powers)]).unwrap();
    let trial = product(
        vec![(
            1.,
            Primitive::Gaussian {
                center: [0.; 3],
                orbital,
            },
        )],
        1,
    );
    let ecp = Ecp {
        width: 1.,
        local: vec![(0.2, 1.)],
        channels: vec![vec![(-2., 1.)], vec![(3., 1.)], vec![(-4., 1.)]],
    };
    Molecule::new(
        trial,
        vec![Ion {
            center: [0.; 3],
            charge: 1.,
            ecp: Some(ecp),
        }],
        None,
    )
    .unwrap()
}
#[test]
fn angular_projectors_and_sign_split() {
    // Off-axis unit vector exercises both signs even for the xy harmonic.
    let x = positions(&[[0.36, 0.48, 0.8]]);
    for (powers, coefficient) in [([0, 0, 0], -2.), ([1, 0, 0], 3.), ([1, 1, 0], -4.)] {
        let local = pseudo(powers).local(&x).unwrap();
        close(
            local.potential,
            -0.8427007929497149 + 0.2 / 1f64.exp(),
            1e-13,
        );
        close(
            local.energy() - local.kinetic - local.potential,
            coefficient / 1f64.exp(),
            1e-13,
        );
        let positive = local
            .nonlocal
            .iter()
            .filter(|m| m.element > 0.)
            .map(|m| m.element)
            .sum::<f64>();
        let negative = local
            .nonlocal
            .iter()
            .filter(|m| m.element < 0.)
            .map(|m| -m.element)
            .sum::<f64>();
        assert!(positive > 0. && negative > 0.);
        close(local.t_diagonal() - negative, local.energy(), 1e-13);
        let dt = 0.2;
        let mut hits = 0;
        for i in 0..10000 {
            if let Some(m) = local.t_move(dt, (i as f64 + 0.5) / 10000.).unwrap() {
                assert!(m.element < 0.);
                hits += 1;
            }
        }
        close(
            hits as f64 / 10000.,
            dt * negative / (1. + dt * negative),
            1e-4,
        );
    }
    let mut pop = Population::new(pseudo([0; 3]), Method::Dmc { dt: 0.05 }, vec![x; 32]).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(138);
    assert!(
        (0..20)
            .map(|_| pop.step(&mut rng).unwrap().jumps)
            .sum::<u64>()
            > 0
    );
}

#[test]
fn displaced_gaussian_s_projection() {
    // Angular integral of exp(b cos(theta)) / exp(b cos(theta_0)).
    for b in [0.2_f64, 1., 2., 4., 8.] {
        check_displaced_projection(b);
    }
}

fn check_displaced_projection(b: f64) {
    let orbital = GtoOrbital::new(0.5, vec![(1., [0; 3])]).unwrap();
    let trial = product(
        vec![(
            1.,
            Primitive::Gaussian {
                center: [b, 0., 0.],
                orbital,
            },
        )],
        1,
    );
    let mut core = ion([0.; 3], 1.);
    core.ecp = Some(Ecp {
        width: 1.,
        local: vec![],
        channels: vec![vec![(-2., 1.)]],
    });
    let model = Molecule::new(trial.clone(), vec![core.clone()], None).unwrap();
    let x = positions(&[[0.36, 0.48, 0.8]]);
    let local = model.local(&x).unwrap();
    let actual = local.nonlocal.iter().map(|m| m.element).sum::<f64>();
    let exact = -2. * (-1. - 0.36 * b).exp() * b.sinh() / b;
    let relative = (actual / exact - 1.).abs();
    eprintln!("b={b} displaced s={actual} integral={exact} relative={relative:.6e}");
    if b == 0.2 {
        close(actual, exact, 3e-9);
    }
    // Two axial points, four perpendicular points and eight cube corners.
    let quadrature = -2.
        * (-1. - 0.36 * b).exp()
        * ((2. * b.cosh() + 4.) / 15. + 0.6 * (b / 3f64.sqrt()).cosh());
    close(actual, quadrature, 1e-11);
    assert!(local.t_move(0., 0.5).is_err());
    assert!(local.t_move(0.1, 1.).is_err());
    core.ecp.as_mut().unwrap().channels.resize(4, vec![]);
    assert!(Molecule::new(trial, vec![core], None).is_err());
}

#[test]
fn vmc_dmc_and_lattice_propagate() {
    let x = positions(&[[0.7, 0.2, 0.1]]);
    let h = atom(1., 1., 1);
    let moves = h.lattice_moves(&x, 0.25).unwrap();
    assert_eq!(moves.len(), 6);
    for m in moves {
        close(
            m.element,
            -8. * (distance(x.particle(0), [0.; 3]) - distance(m.target, [0.; 3])).exp(),
            1e-13,
        );
    }
    for method in [
        Method::Vmc { variance: 0.3 },
        Method::Dmc { dt: 0.02 },
        Method::Lrdmc {
            dt: 0.02,
            spacing: 0.25,
        },
    ] {
        let mut pop = Population::new(h.clone(), method, vec![x.clone(); 8]).unwrap();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(719);
        for _ in 0..25 {
            let stats = pop.step(&mut rng).unwrap();
            close(stats.energy, -0.5, 1e-12);
            close(stats.effective_population, 8., 1e-12);
        }
        assert_ne!(pop.walkers()[0], x);
    }
}

// Public Rimu.jl test/examples/h2.FCIDUMP, including the scalar core energy.
const H2: &str = "&FCI
 NORB=2,
 NELEC=2,
 MS2=0,
 ISYM=1,
 ORBSYM=1,1,
/
  6.756971779654384e-01   1   1   1   1
 -1.595945597898663e-16   2   1   1   1
  1.809125852904265e-01   2   1   2   1
  6.645713473057908e-01   2   2   1   1
 -5.967448757360216e-16   2   2   2   1
  6.985091692569315e-01   2   2   2   2
 -1.256335366583385e+00   1   1   0   0
  2.428612866367530e-16   2   1   0   0
 -4.719232923140859e-01   2   2   0   0
  7.199652872587109e-01   0   0   0   0";

#[test]
fn imported_integrals_ipie_mixed_and_bad_inputs() {
    let f = Integrals::fcidump(H2).unwrap();
    assert_eq!(f.rank(), 3);
    let t = f.reference();
    let mut w = t.clone();
    close(f.mixed(&t, &t).unwrap().re, -1.1170082679426208, 2e-13);
    w[0][(1, 0)] = Complex::new(0.3, 0.2);
    w[1][(1, 0)] = Complex::new(-0.4, 0.1);
    let e = f.mixed(&t, &w).unwrap();
    close(e.re, -1.14233602988328, 2e-13);
    close(e.im, -0.009045629264521307, 2e-13);
    w[0][(0, 0)] = Complex::new(1e-15, 0.);
    assert!(f.mixed(&t, &w).is_err());
    for bad in [
        H2.replace("MS2=0", "MS2=1"),
        H2.replace("NORB=2", "NORB=1"),
        H2.replace("ISYM=1", "IUHF=1"),
        H2.replace("6.756", "-6.756"),
        format!("{H2}\n 1 2 1 0 0"),
    ] {
        assert!(Integrals::fcidump(&bad).is_err());
    }
}

#[test]
fn projected_h2_and_independent_even_sector_ed() {
    let a = 2. * (-1.256335366583385) + 0.6756971779654384;
    let d = 2. * (-0.4719232923140859) + 0.6985091692569315;
    let b = 0.1809125852904265_f64;
    let ed = 0.7199652872587109 + 0.5 * (a + d - ((a - d) * (a - d) + 4. * b * b).sqrt());
    close(ed, -1.137312593210905, 1e-13);
    let f = Integrals::fcidump(H2).unwrap();
    let t = f.reference();
    let (n, warm, samples) = if cfg!(debug_assertions) {
        (12, 35, 50)
    } else {
        (96, 150, 500)
    };
    for (seed, dt) in [(212, 0.02), (213, 0.01)] {
        let p = Propagator::new(f.clone(), t.clone(), dt).unwrap();
        let mut pop = Afqmc::new(p, vec![t.clone(); n]).unwrap();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut energy = 0.;
        let mut min = 1.0_f64;
        let mut cosine = 0.;
        let mut killed = 0;
        for i in 0..warm + samples {
            let stats = pop.step(&mut rng).unwrap();
            min = min.min(stats.minimum_overlap);
            killed += stats.killed;
            if i >= warm {
                energy += stats.energy.re / samples as f64;
                cosine += stats.mean_cosine / samples as f64;
            }
        }
        eprintln!(
            "H2 dt={dt} AFQMC={energy} ED={ed} min_overlap={min} cosine={cosine} killed={killed}"
        );
        close(
            energy,
            ed,
            if cfg!(debug_assertions) { 0.025 } else { 0.008 },
        );
    }
}

#[test]
fn variational_he_expectation_and_node_rejection() {
    let z = 27. / 16.;
    let x = positions(&[[0.4, 0.5, 0.3], [-0.4, 0.2, 0.1]]);
    let mut pop = Population::new(
        atom(2., z, 2),
        Method::Vmc { variance: 0.25 },
        vec![x.clone(); 16],
    )
    .unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(120);
    let n = if cfg!(debug_assertions) { 200 } else { 4000 };
    let mut sum = 0.;
    let mut accepts = 0;
    for i in 0..n + 100 {
        let stats = pop.step(&mut rng).unwrap();
        if i >= 100 {
            sum += stats.energy;
            accepts += stats.accepts;
        }
    }
    eprintln!(
        "He VMC={} exact={} accepts={accepts}",
        sum / n as f64,
        -z * z
    );
    close(
        sum / n as f64,
        -z * z,
        if cfg!(debug_assertions) { 0.09 } else { 0.02 },
    );
    let mut trial = product(vec![sto([0.; 3], 1.)], 2);
    trial.spins = [2, 0];
    trial.orbitals.push(vec![sto([1., 0., 0.], 1.)]);
    trial.expansion = Expansion::Slater(vec![Configuration {
        coefficient: 1.,
        occupied: [vec![0, 1], vec![]],
    }]);
    let model = Molecule::new(trial, vec![ion([0.; 3], 1.)], None).unwrap();
    let sign = model.amplitude(&x).unwrap().signum();
    let mut pop = Population::new(model.clone(), Method::Dmc { dt: 0.35 }, vec![x; 24]).unwrap();
    let mut nodes = 0;
    for _ in 0..20 {
        nodes += pop.step(&mut rng).unwrap().nodes;
    }
    assert!(nodes > 0);
    assert!(pop
        .walkers()
        .iter()
        .all(|x| model.amplitude(x).unwrap().signum() == sign));
}

fn real_population() -> Population {
    Population::new(
        atom(1., 1., 1),
        Method::Dmc { dt: 0.02 },
        vec![positions(&[[0.6, 0.2, 0.1]]); 4],
    )
    .unwrap()
}
fn basis_population() -> Afqmc {
    let f = Integrals::fcidump(H2).unwrap();
    let t = f.reference();
    Afqmc::new(Propagator::new(f, t.clone(), 0.01).unwrap(), vec![t; 4]).unwrap()
}
fn run_config() -> carlo_rs::RunConfig {
    carlo_rs::RunConfig {
        base_seed: 214,
        thermalization_sweeps: 4,
        measurement_sweeps: 16,
        binsize: 2,
        ..Default::default()
    }
}
fn run<T>(solver: T) -> carlo_rs::Run<ElectronicRun<T>, Xoshiro256PlusPlus>
where
    ElectronicRun<T>: carlo_rs::MonteCarlo<Rng = Xoshiro256PlusPlus>,
{
    let c = run_config();
    let ctx = carlo_rs::Context::new_with_binsize(
        Xoshiro256PlusPlus::seed_from_u64(c.base_seed),
        c.thermalization_sweeps,
        c.binsize,
    );
    carlo_rs::Run::from_parts(
        ctx,
        ElectronicRun::new(solver),
        carlo_rs::TaskId::new(1),
        carlo_rs::RunId::new(0),
        c,
    )
}
#[test]
fn carlo_observations() {
    let mut real = run(real_population());
    let mut basis = run(basis_population());
    for _ in 0..20 {
        real.step();
        basis.step();
    }
    assert!(real.mc().failure().is_none() && basis.mc().failure().is_none());
    close(
        real.finalize(214).get("EnergyHa").unwrap().mean,
        -0.5,
        1e-13,
    );
    let out = basis.finalize(214);
    assert!(out.get("EnergyHa").unwrap().mean.is_finite());
    assert!(out.get("MinimumOverlap").unwrap().mean > 0.);
    assert_eq!(out.get("FailedSweep").unwrap().mean, 0.);
}

#[cfg(feature = "hdf5")]
#[test]
fn carlo_restart_and_mismatch() {
    use carlo_rs::{MonteCarlo, Run};
    let path = std::env::temp_dir().join(format!(
        "r3b-{}-{}.h5",
        std::process::id(),
        rand::random::<u64>()
    ));
    let mut real = run(real_population());
    let mut basis = run(basis_population());
    for _ in 0..9 {
        real.step();
        basis.step();
    }
    real.write_checkpoint(&path).unwrap();
    let mut a = Run::resume_from_parts(&path, ElectronicRun::new(real_population()), &run_config())
        .unwrap()
        .unwrap();
    let mut other = ElectronicRun::new(
        Population::new(
            atom(1., 0.9, 1),
            Method::Dmc { dt: 0.02 },
            real_population().walkers().to_vec(),
        )
        .unwrap(),
    );
    assert!(other
        .restore_checkpoint_bytes(&real.mc().checkpoint_bytes().unwrap())
        .is_err());
    assert!(other.restore_checkpoint_bytes(b"malformed").is_err());
    basis.write_checkpoint(&path).unwrap();
    let mut b =
        Run::resume_from_parts(&path, ElectronicRun::new(basis_population()), &run_config())
            .unwrap()
            .unwrap();
    std::fs::remove_file(&path).unwrap();
    for _ in 0..11 {
        real.step();
        basis.step();
        a.step();
        b.step();
    }
    assert_eq!(a.mc().solver().walkers(), real.mc().solver().walkers());
    assert_eq!(b.mc().solver().walkers(), basis.mc().solver().walkers());
    close(
        b.finalize(214).get("EnergyHa").unwrap().mean,
        basis.finalize(214).get("EnergyHa").unwrap().mean,
        1e-14,
    );
}

#[test]
fn scalar_hs_cancels_and_free_matrix_exponential() {
    let f = Integrals::fcidump(
        "&FCI NORB=1, NELEC=2, MS2=0 &END\n 0.8D0 1 1 1 1\n -1 1 1 0 0\n 0.3 0 0 0 0",
    )
    .unwrap();
    let t = f.reference();
    let p = Propagator::new(f, t.clone(), 0.05).unwrap();
    for x in [-2., 0., 1.7] {
        let a = p.propagate(&t, &[x]).unwrap();
        close(a.log_weight, 0.045, 1e-13);
        close(a.phase.cos(), 1., 1e-13);
    }
    let f = Integrals::fcidump("&FCI NORB=2, NELEC=1, MS2=1 /\n -1 1 2 0 0\n0 0 0 0 0").unwrap();
    let t = f.reference();
    let p = Propagator::new(f, t.clone(), 0.2).unwrap();
    let a = p.propagate(&t, &[]).unwrap();
    close(a.log_weight, 0.2f64.cosh().ln(), 1e-13);
    close(p.mixed(&a.walker).unwrap().re, -0.2f64.tanh(), 1e-13);
}
