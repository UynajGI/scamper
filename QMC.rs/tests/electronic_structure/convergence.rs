use super::*;

#[test]
fn orbital_eigenvalues_are_metadata() {
    let dump = "&FCI NORB=1,NELEC=2,MS2=0 /\n-2 1 1 0 0\n1 1 1 1 1\n-1 1 0 0 0\n0 0 0 0 0";
    let f = Integrals::fcidump(dump).unwrap();
    close(
        f.mixed(&f.reference(), &f.reference()).unwrap().re,
        -3.,
        1e-12,
    );
    assert!(Integrals::fcidump(&dump.replace("-1 1 0 0 0", "-1 0 1 0 0")).is_err());
    assert!(f.occupied_reference([&[1], &[0]]).is_err());
    assert!(f.occupied_reference([&[], &[0]]).is_err());
}

fn summarize(label: &str, runs: &[f64]) -> f64 {
    let n = runs.len() as f64;
    let mean = runs.iter().sum::<f64>() / n;
    let se = (runs.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt();
    eprintln!("{label} mean={mean:.8} se={se:.8} runs={runs:.6?}");
    assert!(mean.is_finite() && se.is_finite());
    mean
}

fn projection(
    p: &Propagator,
    t: &Determinant,
    n: usize,
    seed: u64,
    warm: usize,
    steps: usize,
) -> f64 {
    let mut pop = Afqmc::new(p.clone(), vec![t.clone(); n]).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sum = 0.;
    for i in 0..warm + steps {
        let s = pop.step(&mut rng).unwrap();
        if i >= warm {
            sum += s.energy.re;
        }
    }
    sum / steps as f64
}

#[test]
fn generated_dimer_windows() {
    // Two-site Hubbard dimer in the bonding/antibonding basis, t=U=1.
    // Even-parity integrals are U/2. The doubly occupied block has
    // diagonal -2+U/2, 2+U/2 and coupling U/2.
    let dump = "&FCI NORB=2,NELEC=2,MS2=0 /\n\
        0.5 1 1 1 1\n0.5 2 2 2 2\n0.5 2 2 1 1\n0.5 2 1 2 1\n\
        -1 1 1 0 0\n1 2 2 0 0\n0 0 0 0 0";
    let f = Integrals::fcidump(dump).unwrap();
    for (i, energy) in [-1.5, 2.5].into_iter().enumerate() {
        let t = f.occupied_reference([&[i], &[i]]).unwrap();
        close(f.mixed(&t, &t).unwrap().re, energy, 1e-12);
    }
    let exact = (1. - 17_f64.sqrt()) / 2.;
    let t = f.reference();
    for (n, dt) in [(8, 0.02), (32, 0.02), (32, 0.01)] {
        let p = Propagator::new(f.clone(), t.clone(), dt).unwrap();
        let data = std::array::from_fn(|k| {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(45000 + k as u64);
            let mut pop = Afqmc::new(p.clone(), vec![t.clone(); n]).unwrap();
            windows(
                (3. / dt).round() as usize,
                (6. / dt).round() as usize,
                || pop.step(&mut rng).unwrap().energy.re,
            )
        });
        report_windows(&format!("dimer W={n} dt={dt}"), data);
        for j in 0..2 {
            close(data.iter().map(|r| r[j]).sum::<f64>() / 6., exact, 0.02);
        }
    }
}

#[test]
#[ignore = "requires local HANDE and Rimu.jl checkouts"]
fn molecular_files() {
    let cases: [(&str, &[usize], f64); 4] = [
        (
            "HANDE/test_suite/dmqmc/np4/h6_sto3g/FCIDUMP",
            &[0, 1, 3],
            -2.949478174615849,
        ),
        (
            "HANDE/test_suite/dmqmc/np4/n2_sto3g/FCIDUMP",
            &[0, 2, 4, 6, 7],
            -106.75387309115123,
        ),
        (
            "HANDE/test_suite/dmqmc/np4/n2_sto3g/FCIDUMP",
            &[0, 1, 4, 6, 7],
            -107.48886884545027,
        ),
        (
            "Rimu.jl/test/examples/h2o.FCIDUMP",
            &[0, 1, 2, 3],
            -75.64576459331937,
        ),
    ];
    for (path, occ, reference) in cases {
        let root = std::env::var("QMC_REFERENCE_ROOT").expect("set QMC_REFERENCE_ROOT");
        let text = std::fs::read_to_string(format!("{root}/{path}")).unwrap();
        let f = Integrals::fcidump(&text).unwrap();
        let t = f.occupied_reference([occ, occ]).unwrap();
        let e = f.mixed(&t, &t).unwrap().re;
        eprintln!("{path} n={} rank={} E={e:.13}", f.size(), f.rank());
        close(e, reference, 1e-9);
        let large = f.size() > 8;
        let p = Propagator::new(f, t.clone(), 0.02).unwrap();
        for n in if large { vec![4] } else { vec![8, 32, 128] } {
            let runs: Vec<_> = (0..4)
                .map(|i| {
                    projection(
                        &p,
                        &t,
                        n,
                        8000 + 10 * n as u64 + i,
                        if large { 2 } else { 150 },
                        if large { 8 } else { 300 },
                    )
                })
                .collect();
            summarize(&format!("{path} {occ:?} W={n}"), &runs);
        }
    }
}

// Linear least-squares intercept at zero for abscissas 4x, 2x, x.
fn intercept([a, b, c]: [f64; 3]) -> f64 {
    (b - a) * 0.5 + c
}

#[test]
#[ignore = "release population and time-step sweep"]
fn joint_limit() {
    let f = Integrals::fcidump(H2).unwrap();
    let t = f.reference();
    let mut limits = [[0.; 8]; 3];
    for (i, dt) in [0.04, 0.02, 0.01].into_iter().enumerate() {
        let p = Propagator::new(f.clone(), t.clone(), dt).unwrap();
        let mut grid = [[0.; 8]; 3];
        for (j, n) in [32, 64, 128].into_iter().enumerate() {
            for (k, energy) in grid[j].iter_mut().enumerate() {
                *energy = projection(
                    &p,
                    &t,
                    n,
                    (1000 + 100 * i + 10 * j + k) as u64,
                    (4. / dt) as usize,
                    (12. / dt) as usize,
                );
            }
            summarize(&format!("H2 dt={dt} W={n}"), &grid[j]);
        }
        limits[i] = std::array::from_fn(|k| intercept(grid.map(|r| r[k])));
        summarize(&format!("H2 dt={dt} infinite"), &limits[i]);
    }
    let runs: [f64; 8] = std::array::from_fn(|k| intercept(limits.map(|r| r[k])));
    close(summarize("H2 joint", &runs), -1.1373125932109045, 0.006);
}

#[test]
fn common_log_weight_shift_preserves_resampling() {
    let build = |core| {
        let text = H2.replace("7.199652872587109e-01", core);
        let f = Integrals::fcidump(&text).unwrap();
        let t = f.reference();
        Afqmc::new(Propagator::new(f, t.clone(), 0.02).unwrap(), vec![t; 16]).unwrap()
    };
    // Raw exp(log_weight) would underflow after this shift.
    let mut a = build("0");
    let mut b = build("50000");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(43000);
    let mut shifted_rng = rng.clone();
    for _ in 0..32 {
        let x = a.step(&mut rng).unwrap();
        let y = b.step(&mut shifted_rng).unwrap();
        close(y.energy.re - x.energy.re, 50000., 1e-9);
        close(x.effective_population, y.effective_population, 1e-11);
        assert_eq!(a.walkers(), b.walkers());
    }
}

#[test]
fn mesh_link_through_ecp_center() {
    let m = pseudo([0; 3]);
    let x = positions(&[[0.2, 0., 0.]]);
    let links = m.lattice_moves(&x, 0.2).unwrap();
    let center = positions(&[links.iter().find(|l| l.target == [0.; 3]).unwrap().target]);
    let local = m.local(&center).unwrap();
    let expected = 1.5 - 1.8 - 2. / std::f64::consts::PI.sqrt();
    close(local.energy(), expected, 1e-13);
    assert!(local.nonlocal.is_empty());
    close(
        m.local(&positions(&[[1e-8, 0., 0.]])).unwrap().energy(),
        expected,
        1e-12,
    );
    let back = m.lattice_moves(&center, 0.2).unwrap();
    close(
        links[0].element * back[1].element,
        0.25 / 0.2_f64.powi(4),
        1e-12,
    );
}

// Compare adjacent, equal-duration windows within each independent chain.
fn windows(warm: usize, width: usize, mut step: impl FnMut() -> f64) -> [f64; 2] {
    for _ in 0..warm {
        step();
    }
    std::array::from_fn(|_| (0..width).map(|_| step()).sum::<f64>() / width as f64)
}

fn report_windows(label: &str, data: [[f64; 2]; 6]) {
    eprintln!("{label}");
    summarize("early", &data.map(|r| r[0]));
    summarize("late", &data.map(|r| r[1]));
    summarize("paired drift", &data.map(|[a, b]| b - a));
    summarize("full", &data.map(|[a, b]| (a + b) / 2.));
}

#[test]
#[ignore = "independent single-mesh window controls"]
fn repeat_mesh() {
    for (j, (n, spacing, dt)) in [
        (64, 0.2, 0.04),
        (256, 0.2, 0.04),
        (64, 0.4, 0.04),
        (64, 0.2, 0.02),
    ]
    .into_iter()
    .enumerate()
    {
        let data = std::array::from_fn(|k| {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(41000 + (10 * j + k) as u64);
            let mut pop = Population::new(
                radial_ecp(),
                Method::Lrdmc { dt, spacing },
                vec![positions(&[[1., 0., 0.]]); n],
            )
            .unwrap();
            windows(
                (4. / dt).round() as usize,
                (6. / dt).round() as usize,
                || pop.step(&mut rng).unwrap().energy,
            )
        });
        report_windows(&format!("mesh W={n} a={spacing} dt={dt}"), data);
    }
}

#[test]
#[ignore = "independent HANDE population and projection controls"]
fn repeat_molecules() {
    for (i, name, occ) in [(0, "h6", &[0, 1, 3][..]), (1, "n2", &[0, 1, 4, 6, 7][..])] {
        let root = std::env::var("QMC_REFERENCE_ROOT").expect("set QMC_REFERENCE_ROOT");
        let path = format!("{root}/HANDE/test_suite/dmqmc/np4/{name}_sto3g/FCIDUMP");
        let f = Integrals::fcidump(&std::fs::read_to_string(path).unwrap()).unwrap();
        let t = f.occupied_reference([occ, occ]).unwrap();
        for (j, (n, dt)) in [(32, 0.02), (32, 0.01), (8, 0.02), (128, 0.02)]
            .into_iter()
            .enumerate()
        {
            if i == 1 && n == 8 {
                continue;
            }
            let p = Propagator::new(f.clone(), t.clone(), dt).unwrap();
            let data = std::array::from_fn(|k| {
                let mut rng =
                    Xoshiro256PlusPlus::seed_from_u64(42000 + (100 * i + 10 * j + k) as u64);
                let mut pop = Afqmc::new(p.clone(), vec![t.clone(); n]).unwrap();
                windows(
                    (3. / dt).round() as usize,
                    (6. / dt).round() as usize,
                    || pop.step(&mut rng).unwrap().energy.re,
                )
            });
            report_windows(&format!("{name} W={n} dt={dt}"), data);
        }
    }
}

fn radial_ecp() -> Molecule {
    let mut core = ion([0.; 3], 1.);
    core.ecp = Some(Ecp {
        width: 1.,
        local: vec![(0.2, 1.)],
        channels: vec![vec![(-2., 1.)]],
    });
    let orbital = [(0.7, 0.65), (0.3, 0.14)]
        .into_iter()
        .map(|(c, a)| {
            (
                c,
                Primitive::Gaussian {
                    center: [0.; 3],
                    orbital: GtoOrbital::new(a, vec![(1., [0; 3])]).unwrap(),
                },
            )
        })
        .collect();
    Molecule::new(product(orbital, 1), vec![core], None).unwrap()
}

#[test]
#[ignore = "release nonlocal projection sweep"]
fn radial_limits() {
    radial_sweep(64, 2000);
}

#[test]
#[ignore = "larger independent nonlocal projection sweep"]
fn radial_large_population() {
    radial_sweep(256, 3000);
}

fn radial_sweep(n: usize, seed: usize) {
    for family in 0..3 {
        let mut grid = [[0.; 6]; 3];
        for (j, a) in [0.8, 0.4, 0.2].into_iter().enumerate() {
            let dt = if family == 0 { a / 10. } else { 0.04 };
            let method = match family {
                0 => Method::Dmc { dt },
                1 => Method::Lrdmc { dt, spacing: a },
                _ => Method::DualLrdmc {
                    dt,
                    mesh: DualMesh {
                        fine: a,
                        coarse: 1.75 * a,
                        mix: 2.,
                    },
                },
            };
            let warm = (4. / dt) as usize;
            let steps = (12. / dt) as usize;
            let mut jumps = 0;
            for (k, energy) in grid[j].iter_mut().enumerate() {
                let mut pop =
                    Population::new(radial_ecp(), method, vec![positions(&[[1., 0., 0.]]); n])
                        .unwrap();
                let mut rng =
                    Xoshiro256PlusPlus::seed_from_u64((seed + 100 * family + 10 * j + k) as u64);
                for i in 0..warm + steps {
                    let s = pop.step(&mut rng).unwrap();
                    if i >= warm {
                        *energy += s.energy / steps as f64;
                        jumps += s.jumps;
                    }
                }
            }
            assert!(jumps > 0);
            summarize(
                &format!(
                    "W={n} {method:?} jumps={:.6}",
                    jumps as f64 / (6 * n * steps) as f64
                ),
                &grid[j],
            );
        }
        let runs: [f64; 6] = std::array::from_fn(|k| {
            let y = grid.map(|r| r[k]);
            if family == 0 {
                intercept(y)
            } else {
                (4. * y[2] - y[1]) / 3.
            }
        });
        close(
            summarize(&format!("W={n} radial limit {family}"), &runs),
            -0.729783903,
            0.015,
        );
    }
}
