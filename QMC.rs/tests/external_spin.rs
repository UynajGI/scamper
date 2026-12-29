//! Independent thermal trace for the external alternating transverse field.
use carlo_rs::{Context, Results, Run, RunConfig, RunId, TaskId};
use nalgebra::DMatrix;
use qmc_rs::{
    algorithm::UpdateSchedule,
    graph::CsrGraph,
    lattice::{
        local_space::SpinSpace, observables::LatticeObservablePlan, CustomSpinModel, LatticeQmc,
        OperatorTerm, ScatteringPolicy, TermLocation, VertexKind,
    },
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

const FIELDS: [f64; 4] = [0.5, 0.8, 0.5, 0.8];
const BETA: f64 = 2.;

// Explicit Sz product basis, independent of the vertex catalog and shifts.
fn ed(fields: [f64; 4]) -> f64 {
    let mut h = DMatrix::<f64>::zeros(16, 16);
    for ket in 0..16 {
        for (i, field) in fields.iter().enumerate() {
            h[(ket ^ (1 << i), ket)] = -field / 2.;
        }
    }
    let e = h.symmetric_eigen().eigenvalues;
    let w = e.map(|x| (-BETA * x).exp());
    e.dot(&w) / w.sum()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Basis {
    Sz,
    Sx,
}

fn sample(
    basis: Basis,
    fields: [f64; 4],
    sweeps: u64,
    binsize: usize,
    seed: u64,
) -> Result<Results, Box<dyn std::error::Error>> {
    let mut terms = vec![];
    for (i, h) in fields.into_iter().enumerate() {
        let mut v = vec![];
        for s in 0..2u16 {
            let diagonal = match basis {
                Basis::Sz => 1.,
                Basis::Sx => 1. + h * (f64::from(s) - 0.5),
            };
            v.push(VertexKind::new(format!("d{i}-{s}"), vec![s, s], diagonal)?);
            if basis == Basis::Sz && h > 0. {
                v.push(VertexKind::new(
                    format!("x{i}-{s}"),
                    vec![s, 1 - s],
                    h / 2.,
                )?);
            }
        }
        terms.push(OperatorTerm::from_sparse(
            format!("h{i}"),
            TermLocation::Site(i),
            vec![i],
            vec![2],
            v,
            ScatteringPolicy::LowBounce,
            1.,
        )?);
    }
    let model = CustomSpinModel::builder(CsrGraph::chain(4, false)?, SpinSpace::uniform(4, 1)?)
        .terms(terms)
        .build()?;
    let cfg = RunConfig {
        base_seed: seed,
        thermalization_sweeps: 64,
        measurement_sweeps: sweeps,
        binsize,
        ..Default::default()
    };
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(cfg.base_seed);
    let mc =
        LatticeQmc::new(model, BETA, UpdateSchedule::new(8, 4, 64), &mut rng)?.with_observables(
            LatticeObservablePlan::from_names(&["Energy", "OffDiagonalOrder"])?,
        );
    let mut run = Run::from_parts(
        Context::new_with_binsize(rng, 64, binsize),
        mc,
        TaskId(0),
        RunId(0),
        cfg,
    );
    while !run.is_complete() {
        run.step();
        let mc = run.mc();
        mc.configuration().validate(mc.engine().model())?;
    }
    let results = run.finalize(seed);
    let e = results.get("Energy").unwrap();
    let flips = results.get("OffDiagonalOrder").unwrap();
    let exact = ed(fields);
    eprintln!(
        "{basis:?} {fields:?} seed={seed} n={sweeps} E={} +/- {} ED={exact} flips={} +/- {}",
        e.mean, e.stderr, flips.mean, flips.stderr
    );
    assert!(e.stderr > 0. && (e.mean - exact).abs() < 5. * e.stderr);
    // Differentiating ln Z with respect to a common field scale gives -beta E.
    if basis == Basis::Sz && exact < 0. {
        assert!(flips.mean > 0. && (flips.mean + BETA * exact).abs() < 5. * flips.stderr);
    } else {
        assert_eq!(flips.mean, 0.);
    }
    Ok(results)
}

#[test]
fn original_sz_schedule() {
    sample(Basis::Sz, FIELDS, 1024, 16, 20261226).unwrap();
}

#[test]
fn both_bases_match_dense_trace() {
    let analytic: f64 = FIELDS
        .iter()
        .map(|h| -0.5 * h * (BETA * h / 2.).tanh())
        .sum();
    assert!((ed(FIELDS) - analytic).abs() < 1e-12);
    for basis in [Basis::Sz, Basis::Sx] {
        let results = sample(basis, FIELDS, 32768, 256, 20261226).unwrap();
        let e = results.get("Energy").unwrap();
        assert!(e.stderr < 0.05);
        assert!((e.mean - ed(FIELDS.map(|h| 2. * h))).abs() > 10. * e.stderr);
    }
}

#[test]
fn zero_field_never_generates_flips() {
    sample(Basis::Sz, [0.; 4], 4096, 64, 20261226).unwrap();
}

#[test]
#[ignore = "long independent-chain check, run in release mode"]
fn independent_sz_chains() {
    let mut mean = 0.;
    let mut variance = 0.;
    for seed in 20261227..=20261230 {
        let results = sample(Basis::Sz, FIELDS, 262144, 1024, seed).unwrap();
        let e = results.get("Energy").unwrap();
        mean += e.mean / 4.;
        variance += e.stderr.powi(2) / 16.;
    }
    let stderr = variance.sqrt();
    eprintln!("four chains E={mean} +/- {stderr}");
    assert!((mean - ed(FIELDS)).abs() < 5. * stderr);
}
