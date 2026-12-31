//! Independent logical chains. A model must checkpoint its mutable RNG along
//! with its state, and execute the implementations it selected in `plan`.
use super::{Fields, Outcome, Plan, Point, Registry, State, Step};
use crate::RngStreamKey;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

mod archive;
mod dispatch;
use archive::{Archive, Chain, Record, Sample};
use dispatch::Group;

/// `target` and `chains` are totals. Resume extends the measurement budget,
/// append increases the chain count at the same budget. Records selects by ID
/// only (empty selects all). Preview never opens model state or storage.
///
/// SCAMPER_CHAIN_MODE=serial|rayon (default)|mpi. MPI requires feature `mpi`
/// and collective invocation on world, with the same request on every rank.
/// For repeated collective calls the caller should hold the MPI Universe.
pub fn execute(
    registry: &Registry,
    command: &str,
    points: Vec<Point>,
    root: &Path,
) -> Outcome<Value> {
    if command == "records" {
        let archive = Archive::load(root)?;
        let ids = if points.is_empty() {
            archive.points.keys().copied().collect()
        } else {
            points.iter().map(|p| p.id).collect()
        };
        return archive.report(ids);
    }
    let mut counts = BTreeMap::new();
    for point in &points {
        *counts.entry(point.id).or_insert(0usize) += 1;
    }
    let planned = points.iter().cloned().map(|point| {
        let id = point.id;
        let result = if counts[&id] != 1 {
            Err("duplicate point id".into())
        } else {
            plan(registry, point)
        };
        (id, result)
    });
    if command == "preview" {
        let rows: Vec<_> = planned
            .map(|(id, result)| match result {
                Ok(plan) => json!({"id":id,"plan":plan,"error":null}),
                Err(error) => json!({"id":id,"plan":null,"error":error}),
            })
            .collect();
        return Ok(json!({"points":rows}));
    }
    if !matches!(command, "run" | "resume" | "append") {
        return Err(format!("unknown extension command {command}"));
    }
    let group = Group::new()?;
    let mut plans = Vec::new();
    let mut errors = Vec::new();
    for (id, result) in planned {
        match result {
            Ok(plan) => plans.push(plan),
            Err(error) => errors.push(format!("point {id}: {error}")),
        }
    }
    if plans.is_empty() && errors.is_empty() {
        errors.push("empty point selection".into());
    }
    group.agree(if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("\n"))
    })?;
    group.same_request(command, &plans)?;
    let mut archive = group.primary(|| Archive::load(root))?;
    let jobs = group.agree(prepare(registry, command, &plans, &archive, &group))?;
    let ids: Vec<_> = plans.iter().map(|p| p.point.id).collect();
    if command == "resume"
        && plans
            .iter()
            .all(|plan| archive.points[&plan.point.id].plan == *plan)
    {
        return archive.report(ids);
    }
    let mut changes = Vec::new();
    for ((plan, batch), request) in plans.iter().zip(jobs).zip(&points) {
        let id = plan.point.id;
        let local =
            sample_batch(plan, request, batch, &group).map_err(|e| format!("point {id}: {e}"));
        let mut chains = group.collect(local)?;
        chains.sort_by_key(|c| c.chain);
        let start = if command == "append" {
            archive.points[&id].chains.len()
        } else {
            0
        };
        if !chains.iter().map(|c| c.chain).eq(start..plan.point.chains) {
            return Err(format!("point {id}: missing or duplicate logical chain"));
        }
        changes.push(chains);
    }
    for (plan, mut chains) in plans.into_iter().zip(changes) {
        let id = plan.point.id;
        let mut record = archive.points.remove(&id).unwrap_or_else(|| Record {
            id,
            plan: plan.clone(),
            chains: Vec::new(),
        });
        if command != "append" {
            record.chains.clear();
        }
        record.chains.append(&mut chains);
        record.plan = plan;
        archive.points.insert(id, record);
    }
    archive.validate()?;
    group.primary(|| archive.commit(root))?;
    archive.report(ids)
}

fn plan(registry: &Registry, point: Point) -> Outcome<Plan> {
    let id = point.id;
    validate_schedule(&point)?;
    let plan = registry.plan(point)?;
    if plan.point.id != id {
        return Err("plan changed point id".into());
    }
    validate_schedule(&plan.point)?;
    Ok(plan)
}

fn validate_schedule(p: &Point) -> Outcome<()> {
    if p.chains == 0 || p.interval == 0 || p.target == 0 {
        return Err("chains, interval and target must be positive".into());
    }
    if p.observables.is_empty()
        || p.observables.iter().collect::<BTreeSet<_>>().len() != p.observables.len()
    {
        return Err("observables must be nonempty and unique".into());
    }
    end(p).map(|_| ())
}

fn end(p: &Point) -> Outcome<u64> {
    p.target
        .checked_mul(p.interval)
        .and_then(|n| n.checked_add(p.thermalization))
        .ok_or_else(|| "thermalization + target * interval overflows".into())
}

fn seed(p: &Point, chain: usize) -> u64 {
    RngStreamKey::new(p.seed)
        .with_task(p.id)
        .with_chain(chain as u64)
        .seed()
}

fn compatible(command: &str, old: &Plan, new: &Plan) -> Outcome<()> {
    let a = &old.point;
    let b = &new.point;
    macro_rules! unchanged {
        ($($field:ident),+) => {$(
            if a.$field != b.$field { return Err(concat!(stringify!($field), " conflict").into()); }
        )+};
    }
    unchanged!(
        model,
        update,
        parameters,
        definition,
        seed,
        thermalization,
        interval
    );
    if old.schema != new.schema {
        return Err("checkpoint schema conflict".into());
    }
    for (key, version) in &old.versions {
        if new.versions.get(key) != Some(version) {
            return Err(format!("versions.{key} conflict"));
        }
    }
    for name in &a.observables {
        if !b.observables.contains(name) || old.observables.get(name) != new.observables.get(name) {
            return Err(format!("observables.{name} conflict"));
        }
    }
    match command {
        "resume" if a.chains != b.chains || b.target < a.target => {
            Err("resume requires unchanged chains and nondecreasing target".into())
        }
        "append" if b.chains <= a.chains || b.target != a.target => {
            Err("append requires larger chains total and unchanged target".into())
        }
        _ => Ok(()),
    }
}

struct Job {
    state: Box<dyn State>,
    chain: Chain,
}

fn prepare(
    registry: &Registry,
    command: &str,
    plans: &[Plan],
    archive: &Archive,
    group: &Group,
) -> Outcome<Vec<Vec<Job>>> {
    let mut streams: BTreeSet<_> = archive
        .points
        .values()
        .flat_map(|r| r.chains.iter().map(|c| c.seed))
        .collect();
    for plan in plans {
        let id = plan.point.id;
        match (command, archive.points.get(&id)) {
            ("run", None) => (),
            ("run", Some(_)) => return Err(format!("point {id}: already exists")),
            (_, None) => return Err(format!("point {id}: missing checkpoint")),
            (_, Some(old)) => {
                compatible(command, &old.plan, plan).map_err(|e| format!("point {id}: {e}"))?
            }
        }
        let existing = archive.points.get(&id).map_or(0, |r| r.chains.len());
        for i in existing..plan.point.chains {
            if !streams.insert(seed(&plan.point, i)) {
                return Err(format!("point {id} chain {i}: duplicate RNG stream"));
            }
        }
    }
    plans
        .iter()
        .map(|plan| {
            let p = &plan.point;
            let old = archive.points.get(&p.id);
            let start = if command == "append" {
                archive.points[&p.id].chains.len()
            } else {
                0
            };
            (start..p.chains)
                .filter(|&i| group.owns(i - start))
                .map(|i| {
                    let previous = old.and_then(|r| r.chains.get(i));
                    let step = Step {
                        plan,
                        chain: i,
                        seed: seed(p, i),
                        sweep: previous.map_or(0, |c| c.sweep),
                    };
                    let state = registry
                        .open(&step, previous.map(|c| c.checkpoint.as_slice()))
                        .map_err(|e| format!("point {} chain {i} open: {e}", p.id))?;
                    let chain = previous
                        .cloned()
                        .unwrap_or_else(|| Chain::new(i, step.seed));
                    Ok(Job { state, chain })
                })
                .collect()
        })
        .collect()
}

fn sample_batch(
    plan: &Plan,
    request: &Point,
    jobs: Vec<Job>,
    group: &Group,
) -> Outcome<Vec<Chain>> {
    let active = AtomicUsize::new(0);
    let peak = AtomicUsize::new(0);
    let location = (group.mode, group.rank, group.size);
    let run = |job: Job| {
        peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
        let id = job.chain.chain;
        let result = sample(plan, request, job, location).map_err(|e| format!("chain {id}: {e}"));
        active.fetch_sub(1, Ordering::SeqCst);
        result
    };
    let mut chains: Vec<Chain> = if group.parallel() {
        jobs.into_par_iter().map(run).collect::<Outcome<_>>()?
    } else {
        jobs.into_iter().map(run).collect::<Outcome<_>>()?
    };
    for chain in &mut chains {
        if let Some(last) = chain.intervals.last_mut().filter(|i| i.local_peak == 0) {
            last.local_peak = peak.load(Ordering::SeqCst);
        }
    }
    Ok(chains)
}

fn sample(
    plan: &Plan,
    request: &Point,
    job: Job,
    (mode, rank, size): (&str, usize, usize),
) -> Outcome<Chain> {
    let Job {
        mut state,
        mut chain,
    } = job;
    let p = &plan.point;
    let stop = end(p)?;
    if chain.sweep == stop {
        return Ok(chain);
    }
    let first = chain.sweep + 1;
    let mut step = Step {
        plan,
        chain: chain.chain,
        seed: chain.seed,
        sweep: chain.sweep,
    };
    for sweep in first..=stop {
        step.sweep = sweep;
        step.seed = RngStreamKey::new(chain.seed)
            .with_phase(if sweep <= p.thermalization {
                crate::RngPhase::Thermalization
            } else {
                crate::RngPhase::Measurement
            })
            .with_substream(sweep)
            .seed();
        state
            .update(&step)
            .map_err(|e| format!("update sweep {sweep}: {e}"))?;
        if sweep > p.thermalization && (sweep - p.thermalization).is_multiple_of(p.interval) {
            let mut values = Fields::new();
            for name in &p.observables {
                let value = state
                    .measure(&step, name)
                    .map_err(|e| format!("measure {name} sweep {sweep}: {e}"))?;
                values.insert(name.clone(), value);
            }
            chain.samples.push(Sample { sweep, values });
        }
    }
    chain.checkpoint = state.checkpoint()?;
    chain.sweep = stop;
    chain.intervals.push(archive::Interval {
        first,
        last: stop,
        first_measurement: first.max(p.thermalization + 1) + (p.interval - 1),
        request: request.clone(),
        effective: p.clone(),
        metadata: plan.metadata.clone(),
        actual: plan.operations.clone(),
        reasons: plan.reasons.clone(),
        versions: plan.versions.clone(),
        observables: plan.observables.clone(),
        mode: mode.into(),
        rank,
        world_size: size,
        pid: std::process::id(),
        thread: format!("{:?}", std::thread::current().id()),
        local_peak: 0,
    });
    Ok(chain)
}
