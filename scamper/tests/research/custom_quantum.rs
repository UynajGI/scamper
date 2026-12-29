use crate::bond_measure::{self, BondContrast};
use crate::Fallible;
use scamper::carlo_rs::{Context, RngStreamKey, Run, RunConfig, RunId, TaskId};
use scamper::qmc_rs::graph::CsrGraph;
use scamper::qmc_rs::lattice::sse_bond_matrix::{
    BondMatrix, BondMatrixModel, SseBondMatrix, SseObservable, SseSettings,
};
use scamper::qmc_rs::lattice::{SpinSpace, TermLocation};

const BETA: f64 = 1.0;
type Model = BondMatrixModel<SpinSpace>;

fn xy(j: f64) -> Vec<f64> {
    // Row-major (out, in), source first: dd, du, ud, uu.
    let mut h = vec![0.; 16];
    h[6] = -j / 2.;
    h[9] = -j / 2.;
    h
}

fn chain(left: Vec<f64>, shift: f64, fixed_up: Option<usize>) -> Fallible<Model> {
    // Exchange preserves N_up, but the SSE trace samples all four sectors.
    if let Some(n) = fixed_up {
        return Err(format!("fixed N_up={n} unsupported by full-trace bond SSE").into());
    }
    let right = xy(2.);
    for h in [&left, &right] {
        if h.len() == 16 {
            for (i, &entry) in h.iter().enumerate() {
                if entry != 0. && (i / 4).count_ones() != (i % 4).count_ones() {
                    return Err(format!("H[{},{}] mixes N_up sectors", i / 4, i % 4).into());
                }
            }
        }
    }
    Ok(Model::new(
        "open XY J=(1,2)",
        "Sz=(-1/2,+1/2), source-major, N_up=0..3",
        CsrGraph::chain(3, false)?,
        SpinSpace::uniform(3, 1)?,
        vec![
            BondMatrix::new(TermLocation::Edge(0), left, shift),
            BondMatrix::new(TermLocation::Edge(1), right, 1.),
        ],
        vec![vec![-0.5, 0.5]; 3],
    )?)
}

fn check_rejections() -> Fallible<()> {
    let mut mixing = xy(1.);
    mixing[3] = -0.5;
    mixing[12] = -0.5;
    for (result, reason) in [
        (chain(vec![0.; 15], 1., None), "needs 4 rows and columns"),
        (chain(xy(1.), 1., Some(1)), "fixed N_up=1 unsupported"),
        (chain(mixing, 1., None), "mixes N_up sectors"),
        (chain(xy(-1.), 1., None), "K[2, 1] = -0.5"),
        (chain(xy(1.), 0., None), "K[0, 0] = 0"),
    ] {
        match result {
            Err(e) if e.to_string().contains(reason) => (),
            Err(e) => return Err(format!("expected {reason}, got {e}").into()),
            Ok(_) => return Err(format!("missing rejection for {reason}").into()),
        }
    }
    Ok(())
}

pub fn run() -> crate::Fallible<()> {
    check_rejections()?;
    let model = chain(xy(1.), 1., None)?;
    let exact = bond_measure::verify(&model, BETA)?;
    let config = RunConfig {
        base_seed: 1302,
        thermalization_sweeps: 8,
        measurement_sweeps: 32,
        binsize: 4,
        ..Default::default()
    };
    let seed = config.base_seed;
    let sweeps = config.thermalization_sweeps + config.measurement_sweeps;
    let rng = RngStreamKey::new(seed).seeded();
    let mut ctx = Context::new_with_binsize(rng, config.thermalization_sweeps, config.binsize);
    let mc = SseBondMatrix::new(model, BETA, SseSettings::new(32), &mut ctx.rng)?
        .with_observable(BondContrast)?;
    let mut run = Run::from_parts(ctx, mc, TaskId::new(0), RunId::new(0), config);
    run.run(sweeps);
    let results = run.finalize(seed);
    let sample = results
        .get(BondContrast.name())
        .ok_or("missing BondContrast")?;
    if sample.n_bins < 2 || !(-0.5..=0.5).contains(&sample.mean) {
        return Err("invalid BondContrast bins or mean".into());
    }
    println!(
        "custom_quantum XY J=1,2 N_up=0..3 matrix=8x8 rejected=5 BondContrast_ed={exact:.12} bins={} trace=full fixed_N_up=unsupported",
        sample.n_bins
    );
    Ok(())
}
