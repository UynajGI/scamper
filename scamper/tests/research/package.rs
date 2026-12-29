use scamper::carlo_rs::diagnostics::series::{diagnose, SeriesError};
use scamper::carlo_rs::job::resume::{inspect, Action, Session, Spec};
use scamper::carlo_rs::output::archive::{Observable, Stream};
use scamper::carlo_rs::{FromParams, Params, RngStreamKey};
use scamper::cmc_rs::{ClassicalMC, HeatBathCore, IsingModel};
use scamper::qmc_rs::lattice::sse::SseTfim;

type Chain = ClassicalMC<IsingModel, HeatBathCore>;

fn energy(mc: &Chain) -> f64 {
    mc.system.energy
}

pub fn run(root: &std::path::Path) -> crate::Fallible<()> {
    let mut params = Params::new();
    params.set("L", 4);
    params.set("pbc", true);
    params.set("J", 1.0);
    params.set("beta", 0.5);
    let mut quantum = params.clone();
    quantum.set("topology", "chain");
    quantum.set("h", 0.0);
    quantum.set("slices", 64);
    let mut rng = RngStreamKey::new(122902).seeded();
    let model = SseTfim::from_params(&quantum, &mut rng)?;
    assert_eq!(model.sampler().model().sites(), 4);
    assert_eq!(model.sampler().energy(), 4.0);

    params.set("lattice_type", "chain");
    params.set("initial_state", "cold");
    let spec = Spec {
        stream: Stream {
            task_id: 1,
            chain: 0,
            replica: 0,
            base_seed: 20261229,
        },
        params,
        schema: "ising-ring/heat-bath/v1".into(),
        thermalization: 8,
        target: 32,
        name: "Energy".into(),
        observable: Observable {
            unit: "J".into(),
            normalization: "total".into(),
        },
    };
    std::fs::create_dir_all(root)?;
    let path = root.join("chain");
    std::fs::create_dir(&path)?;
    let mut job = Session::open(&path, &spec, Action::Retry, energy)?;
    assert_eq!(energy(job.run().mc()), -4.0);
    let mut values = Vec::new();
    for _ in 0..24 {
        if let Some((_, value)) = job.step()? {
            values.push(value);
        }
    }
    let generation = job.commit()?;
    let file = generation.join("checkpoint.json");
    let saved = std::fs::read(&file)?;
    let mut changed = spec.clone();
    changed.schema = "ising-ring/heat-bath/v2".into();
    let Err(error) = Session::open(&path, &changed, Action::Resume, energy) else {
        return Err("accepted incompatible solver schema".into());
    };
    assert!(error.to_string().contains("incompatible checkpoint"));
    assert_eq!(inspect(&path, &spec)?.measurements, 16);
    let mut resumed = Session::open(&path, &spec, Action::Resume, energy)?;
    while !job.run().is_complete() {
        let next = resumed.step()?;
        assert_eq!(next, job.step()?);
        values.push(next.ok_or("missing measurement")?.1);
    }
    assert_eq!(job.run().context().rng, resumed.run().context().rng);
    assert_eq!(std::fs::read(file)?, saved);
    let stats = diagnose(&values, None)?;
    assert_eq!(stats.n, 32);
    assert!(stats.ess.is_finite() && stats.ess > 0.0);
    assert!(matches!(
        diagnose(&[0.0; 8], None),
        Err(SeriesError::Constant)
    ));
    println!(
        "package cmc=ok sse=ok samples=32 resume=equal schema=rejected ess={}",
        stats.ess
    );
    Ok(())
}
