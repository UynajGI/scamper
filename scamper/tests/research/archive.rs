use std::path::Path;

use scamper::carlo_rs::job::grid::{GridTask, Value};
use scamper::carlo_rs::output::archive::{append, read, Format, Observable, Segment, Stream};
use scamper::carlo_rs::{Results, RngPhase, RngStreamKey};

use crate::Fallible;

pub fn energy(task: &GridTask, name: &str, source: Results) -> Fallible<Segment> {
    let seed = task.stream_key().seed();
    let estimate = source.get(name).ok_or_else(|| format!("missing {name}"))?;
    let budget = task.budget;
    if source.metadata().base_seed != seed
        || !estimate.mean.is_finite()
        || !estimate.stderr.is_finite()
        || estimate.stderr < 0.0
        || !estimate.autocorr_time.is_finite()
        || estimate.n_bins as u64 * budget.binsize != budget.sweeps
    {
        return Err(format!("invalid {name} for seed {seed}: {estimate:?}").into());
    }
    let mut results = Results::new();
    results.set_metadata(source.metadata().clone());
    results.add(name, estimate.clone());
    results.set_attribute(
        "rng",
        "RngStreamKey(task,chain,replica) -> Scheduler::try_run_one",
    );
    results.set_attribute("run_seed", seed);
    results.set_attribute(
        "initialization_seed",
        RngStreamKey::new(seed)
            .with_phase(RngPhase::Initialization)
            .seed(),
    );
    results.set_attribute("binsize", budget.binsize);
    results.set_attribute("stride", 1);
    results.set_attribute("target_arch", std::env::consts::ARCH);
    results.set_attribute("target_os", std::env::consts::OS);
    let stream = Stream {
        task_id: task.task_id,
        chain: task.chain,
        replica: task.replica,
        base_seed: task.base_seed,
    };
    let start = budget.thermalization;
    let mut s = Segment::new(stream, start..start + budget.sweeps, results);
    s.thermalization_end = Some(start);
    s.versions.insert(
        env!("CARGO_PKG_NAME").into(),
        env!("CARGO_PKG_VERSION").into(),
    );
    s.parameters
        .insert("solver".into(), task.solver.clone().into());
    for (key, p) in task.params.iter() {
        let value = match &p.value {
            Value::Int(x) => (*x).into(),
            Value::Float(x) => (*x).into(),
            Value::Bool(x) => (*x).into(),
            Value::Text(x) => x.clone().into(),
        };
        s.parameters.insert(key.clone(), value);
        if !p.unit.is_empty() {
            s.parameters
                .insert(format!("{key}.unit"), p.unit.clone().into());
        }
    }
    s.observables.insert(
        name.into(),
        Observable {
            unit: "K".into(),
            normalization: "total".into(),
        },
    );
    Ok(s)
}

// Independent runs have different timestamps. Compare every Estimate field exactly
// using Carlo's round-trip JSON representation, including the original raw key.
pub fn compare(expected: &[Segment], actual: &[Segment]) -> Fallible<()> {
    if expected.len() != actual.len() {
        return Err(format!("expected {} records, got {}", expected.len(), actual.len()).into());
    }
    for (a, b) in expected.iter().zip(actual) {
        let mut results = b.results.clone();
        let mut metadata = results.metadata().clone();
        metadata.timestamp = a.results.metadata().timestamp;
        results.set_metadata(metadata);
        if a.stream != b.stream
            || a.parameters != b.parameters
            || a.range != b.range
            || a.thermalization_end != b.thermalization_end
            || a.retention != b.retention
            || a.observables != b.observables
            || a.versions != b.versions
            || a.results.to_json()? != results.to_json()?
        {
            return Err(format!("scan mismatch {:?} vs {:?}", a.stream, b.stream).into());
        }
    }
    Ok(())
}

fn offline(root: &Path, expected: &[Segment]) -> Fallible<usize> {
    let mut loaded = read(root)?;
    loaded.sort_by_key(|s| (s.stream.task_id, s.stream.chain, s.stream.replica));
    compare(expected, &loaded)?;
    for (a, b) in expected.iter().zip(&loaded) {
        if a.results.metadata().timestamp != b.results.metadata().timestamp {
            return Err(format!("timestamp changed for {:?}", a.stream).into());
        }
    }
    Ok(loaded.len())
}

pub fn publish(root: &Path, records: &mut [Segment], start: usize) -> Fallible<()> {
    for record in &records[start..] {
        append(root, Format::Json, record)?;
    }
    records.sort_by_key(|s| (s.stream.task_id, s.stream.chain, s.stream.replica));
    offline(root, records)?;
    Ok(())
}

pub fn reject_conflict(root: &Path, records: &[Segment]) -> Fallible<usize> {
    let mut conflict = records[0].clone();
    match append(root, Format::Json, &conflict) {
        Err(e) if e.to_string().contains("overlaps") => {}
        Err(e) => return Err(e.into()),
        Ok(_) => return Err("duplicate range accepted".into()),
    }
    conflict.stream.base_seed ^= 1;
    match append(root, Format::Json, &conflict) {
        Err(e) if e.to_string().contains("conflicting") => offline(root, records),
        Err(e) => Err(e.into()),
        Ok(_) => Err("conflicting seed accepted".into()),
    }
}
