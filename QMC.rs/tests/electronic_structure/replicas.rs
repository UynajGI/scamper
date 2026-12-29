use super::*;

fn report(label: &str, runs: &[f64], target: f64, tolerance: f64) {
    let n = runs.len() as f64;
    let mean = runs.iter().sum::<f64>() / n;
    let se = (runs.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt();
    eprintln!("{label} mean={mean:.9} se={se:.9} runs={runs:.7?}");
    close(mean, target, tolerance);
}

#[test]
#[ignore = "release population benchmark"]
fn independent_projections() {
    // A diffuse guide has E_VMC=-0.455. Projection has to change its density.
    for method in [
        Method::Vmc { variance: 0.8 },
        Method::Dmc { dt: 0.04 },
        Method::Lrdmc {
            dt: 0.04,
            spacing: 0.4,
        },
        Method::DualLrdmc {
            dt: 0.04,
            mesh: DualMesh {
                fine: 0.3,
                coarse: 0.55,
                mix: 2.,
            },
        },
    ] {
        let mut runs = Vec::new();
        for seed in 300..306 {
            let r = if seed % 2 == 0 { 0.4 } else { 3. };
            let mut pop = Population::new(
                atom(1., 0.7, 1),
                method,
                vec![positions(&[[r, 0., 0.]]); 64],
            )
            .unwrap();
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            let mut sum = 0.;
            for i in 0..1200 {
                let s = pop.step(&mut rng).unwrap();
                if i >= 400 {
                    sum += s.energy;
                }
            }
            runs.push(sum / 800.);
        }
        report(
            &format!("H {method:?}"),
            &runs,
            if matches!(method, Method::Vmc { .. }) {
                -0.455
            } else {
                -0.5
            },
            0.015,
        );
    }
}

#[test]
#[ignore = "release population benchmark"]
fn independent_h2() {
    let f = Integrals::fcidump(H2).unwrap();
    let t = f.reference();
    for dt in [0.02, 0.01] {
        let mut runs = Vec::new();
        let p = Propagator::new(f.clone(), t.clone(), dt).unwrap();
        for seed in 400..406 {
            let mut w = t.clone();
            if seed % 2 == 1 {
                w[0][(1, 0)] = Complex::new(0.4, 0.);
                w[1][(1, 0)] = Complex::new(-0.4, 0.);
            }
            let mut pop = Afqmc::new(p.clone(), vec![w; 64]).unwrap();
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            let warm = (3. / dt) as usize;
            let steps = (8. / dt) as usize;
            let mut sum = 0.;
            for i in 0..warm + steps {
                let s = pop.step(&mut rng).unwrap();
                if i >= warm {
                    sum += s.energy.re;
                }
            }
            runs.push(sum / steps as f64);
        }
        report(&format!("H2 dt={dt}"), &runs, -1.1373125932109045, 0.005);
    }
}
