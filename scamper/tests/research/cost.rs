//! Small external consumer. The benchmark reuses the same acquisition and archive path.
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use scamper::carlo_rs::diagnostics::series::{diagnose, SeriesDiagnostics};
use scamper::carlo_rs::output::archive::{self, Format, Observable, Retention, Segment, Stream};
use scamper::carlo_rs::{
    timing, Estimate, FromParams, Params, Results, RngStreamKey, Run, RunConfig, RunId, TaskId,
};
use scamper::cmc_rs::{ClassicalMC, HeatBathCore, IsingModel, MetropolisCore};

use crate::Fallible;

pub const BASE: u64 = 122903;
pub const WIDTH: usize = 16;

#[derive(Clone, Copy, Debug)]
pub enum Update {
    HeatBath,
    Metropolis,
}

#[derive(Clone, Copy, Debug)]
pub enum Level {
    Summary,
    Bins,
    Series,
}

pub struct Trace {
    pub values: Vec<f64>,
    pub warm_s: f64,
    pub sample_s: f64,
    pub measure_s: f64,
}

pub fn collect(update: Update, chain: usize, warm: u64, n: usize) -> Fallible<Trace> {
    match update {
        Update::HeatBath => sample::<ClassicalMC<IsingModel, HeatBathCore>>(chain, warm, n),
        Update::Metropolis => sample::<ClassicalMC<IsingModel, MetropolisCore>>(chain, warm, n),
    }
}

fn sample<M: FromParams>(chain: usize, warm: u64, n: usize) -> Fallible<Trace> {
    let mut p = Params::new();
    p.set("lattice_type", "chain");
    p.set("L", 4usize);
    p.set("pbc", true);
    p.set("J", 1.0);
    p.set("beta", 0.5);
    p.set("initial_state", "cold");
    let seed = RngStreamKey::new(BASE).with_chain(chain as u64).seed();
    let config = RunConfig {
        thermalization_sweeps: warm,
        measurement_sweeps: n as u64,
        binsize: 1,
        base_seed: seed,
        progress_interval: 0,
        checkpoint_interval: 0,
    };
    let mut run = Run::<M, M::Rng>::new(&p, TaskId::new(0), RunId::new(0), &config, seed)?;
    let start = Instant::now();
    run.try_run(warm)?;
    let warm_s = start.elapsed().as_secs_f64();
    run.try_run(n as u64)?;
    let read = |name: &str| -> Fallible<Vec<f64>> {
        let values = run
            .context()
            .measurements()
            .observables()
            .get(name)
            .ok_or_else(|| format!("missing {name}"))?
            .rebin_means();
        if values.len() != n || !values.iter().all(|x| x.is_finite()) {
            return Err(format!("invalid {name} chain={chain} seed={seed}").into());
        }
        Ok(values)
    };
    let values = read("Energy")?;
    if values.iter().any(|&x| ![-4.0, 0.0, 4.0].contains(&x)) {
        return Err("unexpected Ising ring energy".into());
    }
    Ok(Trace {
        values,
        warm_s,
        sample_s: read(timing::SWEEP_TIME)?.iter().sum(),
        measure_s: read(timing::MEASURE_TIME)?.iter().sum(),
    })
}

pub fn save(
    root: &Path,
    update: Update,
    level: Level,
    chain: usize,
    warm: u64,
    values: Vec<f64>,
    d: &SeriesDiagnostics,
) -> Fallible<()> {
    let stream = Stream {
        task_id: 0,
        chain: chain as u64,
        replica: 0,
        base_seed: BASE,
    };
    let mut results = Results::new();
    results.add(
        "Energy",
        Estimate {
            mean: values.iter().sum::<f64>() / d.n as f64,
            stderr: d.stderr,
            autocorr_time: d.g / 2.0,
            n_bins: d.n,
        },
    );
    let mut s = Segment::new(stream, warm..warm + d.n as u64, results);
    s.thermalization_end = Some(warm);
    s.parameters
        .insert("update".into(), format!("{update:?}").into());
    s.parameters.insert("beta".into(), 0.5.into());
    s.parameters.insert("J".into(), 1.0.into());
    s.parameters.insert("L".into(), 4.into());
    s.parameters.insert("pbc".into(), true.into());
    s.observables.insert(
        "Energy".into(),
        Observable {
            unit: "J".into(),
            normalization: "total".into(),
        },
    );
    match level {
        Level::Summary => {}
        Level::Bins => {
            let bins = values.chunks(WIDTH);
            s.retention = Retention::Bins {
                width: WIDTH as u64,
                counts: bins.clone().map(|b| b.len() as u64).collect(),
            };
            let means = bins.map(|b| b.iter().sum::<f64>() / b.len() as f64);
            s.samples.insert("Energy".into(), means.collect());
        }
        Level::Series => {
            s.retention = Retention::Series;
            s.samples.insert("Energy".into(), values);
        }
    }
    archive::append(root, Format::Json, &s)?;
    Ok(())
}

pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new() -> Fallible<Self> {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path =
            std::env::temp_dir().join(format!("scamper-cost-{}-{stamp}", std::process::id()));
        fs::create_dir(&path)?;
        Ok(Self(path))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// One tiny round trip per retention policy. No timing or accuracy assertions.
pub fn run() -> crate::Fallible<()> {
    for (update, level) in [
        (Update::HeatBath, Level::Summary),
        (Update::Metropolis, Level::Bins),
        (Update::HeatBath, Level::Series),
    ] {
        let root = Scratch::new()?;
        let start = Instant::now();
        let t = collect(update, 0, 64, 256)?;
        let d = diagnose(&t.values, None)?;
        save(&root.0, update, level, 0, 64, t.values.clone(), &d)?;
        let elapsed = start.elapsed().as_secs_f64();
        let saved = archive::read(&root.0)?;
        let [s] = saved.as_slice() else {
            return Err("expected one archived chain".into());
        };
        let ok = match (&s.retention, level) {
            (Retention::Summary, Level::Summary) => s.samples.is_empty(),
            (Retention::Bins { .. }, Level::Bins) => s.samples["Energy"].len() == d.n / WIDTH,
            (Retention::Series, Level::Series) => s.samples["Energy"] == t.values,
            _ => false,
        };
        if !ok || s.results.get("Energy").ok_or("missing Energy")?.n_bins != d.n || elapsed <= 0.0 {
            return Err("invalid cost round trip".into());
        }
        println!(
            "cost smoke update={update:?} level={level:?} n={} warm_s={} sample_s={} measure_s={} wall_s={elapsed} ess_s={} draws_s={} stderr={}",
            d.n, t.warm_s, t.sample_s, t.measure_s, d.ess / elapsed, d.n as f64 / elapsed, d.stderr
        );
    }
    Ok(())
}
