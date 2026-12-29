use super::*;
use carlo_rs::{Context, Run, RunConfig, RunId, TaskId};
use qmc_rs::variational::kernel::fock_extensions::mc::{Method, Trials, DENOMINATOR, NUMERATOR};

#[test]
fn carlo_independent_trajectories() {
    let s = Sector::new(
        &Hydrogen,
        [1, 2].map(|up| FockState { up, down: up }).to_vec(),
    )
    .unwrap();
    let reference = s.states()[0];
    let methods = [
        Method::Overlap {
            reference,
            initial: 128,
            options: options(128),
            rule: Rule::Occupied(3),
            warmup: 400,
        },
        Method::Thermal {
            population: 128,
            dbeta: 0.01,
            shift: -1.,
        },
        Method::Cluster {
            reference,
            initial: 128,
            rank: 2,
            dt: 0.01,
            samples: 4,
            warmup: 600,
        },
    ];
    for (id, method) in methods.into_iter().enumerate() {
        let (steps, count) = match id {
            0 => (1200, 128),
            1 => (50, 32),
            _ => (1000, 32),
        };
        let cfg = RunConfig {
            thermalization_sweeps: 0,
            measurement_sweeps: count,
            binsize: 1,
            base_seed: 9434,
            ..RunConfig::default()
        };
        let ctx = Context::new_with_binsize(Rng::seed_from_u64(9434), 0, 1);
        let make = |n| Trials::new(&s, method, n).unwrap();
        let mut run = Run::from_parts(ctx, make(steps), TaskId::new(2), RunId::new(3), cfg.clone());
        let mut bins = Vec::new();
        for _ in 0..7 {
            run.step();
            let e = run.mc().last().unwrap().unwrap();
            bins.push([e.numerator, 0., e.denominator, 0.]);
        }
        #[cfg(feature = "hdf5")]
        let mut resumed = {
            let path = std::env::temp_dir().join(format!("qmc-r4b-{}-{id}.h5", std::process::id()));
            assert!(!path.exists());
            run.write_checkpoint(&path).unwrap();
            let mismatch = Run::resume_from_parts(&path, make(steps + 1), &cfg);
            let restored = Run::resume_from_parts(&path, make(steps), &cfg);
            std::fs::remove_file(path).unwrap();
            assert!(mismatch.is_err());
            restored.unwrap().unwrap()
        };
        for _ in 7..count {
            run.step();
            let e = run.mc().last().unwrap().unwrap();
            bins.push([e.numerator, 0., e.denominator, 0.]);
            #[cfg(feature = "hdf5")]
            {
                resumed.step();
                assert_eq!(run.mc().last(), resumed.mc().last());
            }
        }
        #[cfg(feature = "hdf5")]
        let resumed = resumed.finalize(9434);
        let ratio = carlo_rs::evaluable::paired_ratio(&bins, 1e-12).unwrap();
        assert!(ratio.denominator[0] > 5. * ratio.denominator_error);
        assert_eq!(run.mc().status(), Ok(()));
        let results = run.finalize(9434);
        let json: serde_json::Value = serde_json::from_str(&results.to_json().unwrap()).unwrap();
        for key in [NUMERATOR, DENOMINATOR] {
            assert_eq!(results.get(key).unwrap().n_bins, count as usize);
            assert!(json["observables"][key]["mean"].is_number());
            #[cfg(feature = "hdf5")]
            assert_eq!(
                results.get(key).unwrap().mean,
                resumed.get(key).unwrap().mean
            );
        }
        let e = results.get(NUMERATOR).unwrap().mean / results.get(DENOMINATOR).unwrap().mean;
        let ground = -1.137312593210905;
        let excited = 0.4949321971557542;
        let weight = f64::exp(-0.5 * (excited - ground));
        let exact = if id == 1 {
            (ground + weight * excited) / (1. + weight)
        } else {
            ground
        };
        assert!((ratio.mean[0] - e).abs() < 1e-12);
        println!(
            "Carlo H2 method={id} E={e:.9} se={:.9} exact={exact:.9}",
            ratio.covariance[0][0].sqrt()
        );
        assert!((e - exact).abs() < [0.0005, 0.06, 0.01][id]);
    }
}

struct Crossing;
impl FockHamiltonian for Crossing {
    fn contains(&self, s: FockState) -> bool {
        s.down == 0 && matches!(s.up, 3 | 6 | 9 | 12)
    }
    fn diagonal(&self, _: FockState) -> f64 {
        0.
    }
    fn off_diagonal(&self, s: FockState, out: &mut Vec<(FockState, f64)>) {
        for (a, b) in [(0, 2), (2, 0), (1, 3), (3, 1)] {
            if let Some((t, phase)) = s.one_body(a, b) {
                out.push((t, -f64::from(phase)));
            }
        }
    }
}
#[test]
fn crossing_excitors_have_an_extra_minus_sign() {
    let s = Sector::new(
        &Crossing,
        [3, 6, 9, 12].map(|up| FockState { up, down: 0 }).to_vec(),
    )
    .unwrap();
    let mut rng = Rng::seed_from_u64(45);
    let mut cc = CoupledCluster::new(&s, s.states()[0], 1, 1000).unwrap();
    cc.step(0.1, 0., 10, &mut rng).unwrap();
    assert_eq!(cc.excitors(), &[1000, -100, 100, 0]);
    // det of the two independently transformed occupied orbitals.
    assert!((cc.sample_wave(10000, &mut rng).unwrap()[3] - 10.).abs() < 0.5);
    let mut dm = DensityMatrix::identity(&s, 4000, &mut rng).unwrap();
    let before = dm.entries().clone();
    assert!(dm.step(0.1, -20., &mut rng).is_err());
    assert_eq!(&before, dm.entries());
    assert_eq!(dm.beta(), 0.);
    dm.step(1., 0., &mut rng).unwrap();
    // Each end spawns exactly once. H_ij^2=1, Tr(H²)/dim=2.
    assert!(dm.entries()[&(0, 1)] < 0 && dm.entries()[&(0, 2)] > 0);
    let e = dm.energy();
    assert_eq!((e.numerator, e.denominator), (-8000., 4000.));
}

// Rimu.jl test/examples/h2.FCIDUMP, even-parity block, in Hartree.
struct Hydrogen;
impl FockHamiltonian for Hydrogen {
    fn contains(&self, s: FockState) -> bool {
        s.up == s.down && matches!(s.up, 1 | 2)
    }
    fn diagonal(&self, s: FockState) -> f64 {
        let (h, v) = if s.up == 1 {
            (-1.256335366583385, 0.6756971779654384)
        } else {
            (-0.4719232923140859, 0.6985091692569315)
        };
        2. * h + v + 0.7199652872587109
    }
    fn off_diagonal(&self, s: FockState, out: &mut Vec<(FockState, f64)>) {
        out.push((
            FockState {
                up: 3 - s.up,
                down: 3 - s.down,
            },
            0.1809125852904265,
        ));
    }
}
#[test]
fn rimu_hydrogen_signed_overlap() {
    let s = Sector::new(
        &Hydrogen,
        [1, 2].map(|up| FockState { up, down: up }).to_vec(),
    )
    .unwrap();
    let mut rows = Vec::new();
    for seed in 0..64 {
        let make = |stream| {
            Replica::new(
                &s,
                s.states()[0],
                128,
                options(128),
                Rule::Occupied(3),
                stream,
            )
            .unwrap()
        };
        let mut a = make(700 + 2 * seed);
        let mut b = make(701 + 2 * seed);
        let mut e = Sum::default();
        for k in 0..1200 {
            a.step().unwrap();
            b.step().unwrap();
            if k >= 400 {
                e.add(a.overlap_energy(&b).unwrap());
            }
        }
        rows.push(e);
    }
    let (e, se) = ratio(&rows);
    let exact = -1.137312593210905;
    println!("Rimu H2 E={e:.9} se={se:.9} upstream={exact}");
    assert!((e - exact).abs() < 0.0005);
}
