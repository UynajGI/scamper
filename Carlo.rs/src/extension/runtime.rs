//! Independent logical chains with optional cooperative MPI updates.
//! Models must checkpoint mutable RNG state and execute the implementations
//! selected in `plan`.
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

/// Read stdin once and run the same CLI callback on every rank. The callback
/// must enter the same collective operations in the same order on all ranks.
/// Keep MPI alive through the callback, including repeated `execute` calls.
pub fn with_cli_input(f: impl FnOnce(&[u8]) -> Outcome<Value>) -> Outcome<Option<Value>> {
    use std::io::Read;
    let group = Group::new()?;
    let input = group.primary(|| {
        let mut bytes = Vec::new();
        std::io::stdin()
            .lock()
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        Ok(bytes)
    })?;
    let result = group.agree(f(&input));
    if group.rank == 0 {
        result.map(Some)
    } else {
        Ok(None)
    }
}

/// `target` and `chains` are totals. Resume extends the measurement budget,
/// append increases the chain count at the same budget. Records selects by ID
/// only (empty selects all). Preview never opens model state or storage.
///
/// SCAMPER_RANKS_PER_CHAIN defaults to 1. Larger values require MPI, must
/// divide world size and select collective updates within contiguous groups.
/// SCAMPER_CHAIN_MODE=serial|rayon (default)|mpi. MPI requires feature `mpi`
/// and collective invocation on world, with the same request on every rank.
/// For repeated collective calls the caller should hold the MPI Universe.
pub fn execute(
    registry: &Registry,
    command: &str,
    points: Vec<Point>,
    root: &Path,
) -> Outcome<Value> {
    let mut group = Group::new()?;
    group.same_request(command, &points)?;
    if command == "records" {
        let archive = group.primary(|| Archive::load(root))?;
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
    let remote = command == "preview_remote";
    let planned = points.iter().cloned().map(|point| {
        let id = point.id;
        let result = if counts[&id] != 1 {
            Err("duplicate point id".into())
        } else {
            plan_for_group(registry, point, remote, &group)
        };
        (id, result)
    });
    if remote || command == "preview" {
        return Ok(preview(&group, &points, planned, remote));
    }
    if !matches!(command, "run" | "resume" | "append") {
        return Err(format!("unknown extension command {command}"));
    }
    let plans = collect_plans(&group, planned)?;
    configure_group(&mut group, command, &plans)?;
    run_plans(registry, command, points, root, &group, plans)
}

fn plan_for_group(registry: &Registry, point: Point, remote: bool, group: &Group) -> Outcome<Plan> {
    let plan = plan(registry, point, remote)?;
    if group.width > 1
        && plan
            .metadata
            .get("intra_chain_parallel")
            .and_then(Value::as_bool)
            != Some(true)
    {
        return Err(format!(
            "point {} update {} does not declare cooperative MPI support; set SCAMPER_RANKS_PER_CHAIN=1",
            plan.point.id, plan.point.update
        ));
    }
    Ok(plan)
}

fn preview(
    group: &Group,
    points: &[Point],
    planned: impl Iterator<Item = (u64, Outcome<Plan>)>,
    remote: bool,
) -> Value {
    let mut rows = Vec::with_capacity(points.len());
    for ((id, result), request) in planned.zip(points) {
        let result = group.agree(result).and_then(|plan| {
            let ranks = group.rank_plans(&plan)?;
            Ok((plan, ranks))
        });
        let mut row = json!({"id": id, "request": request, "actual": null,
                "status": "not_executed", "plan": null, "error": null,
                "schedule": {"mode": group.mode, "world_size": group.size,
                    "ranks_per_chain": group.width, "chains": request.chains}});
        match result {
            Ok((plan, ranks)) => {
                row["resource_check"] = json!(if remote { "pending_launch" } else { "local" });
                row["plan"] = json!(plan);
                row["rank_plans"] = json!(ranks);
            }
            Err(error) => row["error"] = json!(error),
        }
        rows.push(row);
    }
    json!({"points":rows})
}

fn collect_plans(
    group: &Group,
    planned: impl Iterator<Item = (u64, Outcome<Plan>)>,
) -> Outcome<Vec<Plan>> {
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
    Ok(plans)
}

fn configure_group(group: &mut Group, command: &str, plans: &[Plan]) -> Outcome<()> {
    group.split()?;
    if group.size > 1 {
        let identities = plans
            .iter()
            .map(|p| json!([p.point, p.schema, p.versions, p.observables]))
            .collect::<Vec<_>>();
        group.same_request(command, &identities)?;
        if group.width > 1 {
            for plan in plans {
                group
                    .rank_plans(plan)
                    .map_err(|e| format!("point {}: {e}", plan.point.id))?;
            }
        }
    }
    Ok(())
}

fn run_plans(
    registry: &Registry,
    command: &str,
    points: Vec<Point>,
    root: &Path,
    group: &Group,
    plans: Vec<Plan>,
) -> Outcome<Value> {
    let mut archive = group.primary(|| Archive::load(root))?;
    let jobs = group.agree(prepare(registry, command, &plans, &archive, group))?;
    let ids: Vec<_> = plans.iter().map(|p| p.point.id).collect();
    if command == "resume"
        && group.primary(|| {
            Ok(plans
                .iter()
                .all(|plan| archive.points[&plan.point.id].plan == *plan))
        })?
    {
        return archive.report(ids);
    }
    let changes = sample_plans(group, command, &archive, &plans, jobs, &points)?;
    let plans = group.primary(|| Ok(plans))?;
    update_records(&mut archive, registry, command, plans, changes, points)?;
    archive.validate()?;
    group.primary(|| archive.commit(root))?;
    archive.report(ids)
}

fn sample_plans(
    group: &Group,
    command: &str,
    archive: &Archive,
    plans: &[Plan],
    jobs: Vec<Vec<Job>>,
    points: &[Point],
) -> Outcome<Vec<Vec<Chain>>> {
    let mut changes = Vec::new();
    for ((plan, batch), request) in plans.iter().zip(jobs).zip(points) {
        let id = plan.point.id;
        let local =
            sample_batch(plan, request, batch, group).map_err(|e| format!("point {id}: {e}"));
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
    Ok(changes)
}

fn update_records(
    archive: &mut Archive,
    registry: &Registry,
    command: &str,
    plans: Vec<Plan>,
    changes: Vec<Vec<Chain>>,
    points: Vec<Point>,
) -> Outcome<()> {
    for ((plan, mut chains), request) in plans.into_iter().zip(changes).zip(points) {
        let id = plan.point.id;
        let mut record = archive.points.remove(&id).unwrap_or_else(|| Record {
            id,
            plan: plan.clone(),
            request: None,
            declaration: None,
            chains: Vec::new(),
        });
        if command != "append" {
            record.chains.clear();
        }
        record.chains.append(&mut chains);
        record.declaration = Some(registry.model(&request.model)?.declaration());
        record.request = Some(request);
        record.plan = plan;
        archive.points.insert(id, record);
    }
    Ok(())
}

fn plan(registry: &Registry, point: Point, remote: bool) -> Outcome<Plan> {
    let id = point.id;
    validate_schedule(&point)?;
    let plan = if remote {
        registry.remote_plan(point)?
    } else {
        registry.plan(point)?
    };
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

fn compatible(registry: &Registry, command: &str, old: &Plan, new: &Plan) -> Outcome<()> {
    let a = &old.point;
    let b = &new.point;
    macro_rules! unchanged {
        ($($field:ident),+) => {$(
            if a.$field != b.$field { return Err(concat!(stringify!($field), " conflict").into()); }
        )+};
    }
    unchanged!(model, update, definition, seed, thermalization, interval);
    let model = registry.model(&b.model)?;
    for (key, value) in &a.parameters {
        if b.parameters.get(key) != Some(value) {
            return Err(format!("parameters.{key} conflict"));
        }
    }
    for key in b
        .parameters
        .keys()
        .filter(|k| !a.parameters.contains_key(*k))
    {
        if !b
            .observables
            .iter()
            .any(|name| !a.observables.contains(name) && model.measurement_parameter(b, name, key))
        {
            return Err(format!("parameters.{key} is not bound to a new observable"));
        }
    }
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
            (_, Some(old)) => compatible(registry, command, &old.plan, plan)
                .map_err(|e| format!("point {id}: {e}"))?,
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
                    group
                        .check_state(state.as_ref())
                        .map_err(|e| format!("point {} chain {i}: {e}", p.id))?;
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
    // Never capture a communicator in the Rayon closure.
    let run = |job: Job, team: Option<&Group>| {
        peak.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
        let id = job.chain.chain;
        let result =
            sample(plan, request, job, location, team).map_err(|e| format!("chain {id}: {e}"));
        active.fetch_sub(1, Ordering::SeqCst);
        result
    };
    let mut chains: Vec<Chain> = if group.parallel() {
        jobs.into_par_iter()
            .map(|job| run(job, None))
            .collect::<Outcome<_>>()?
    } else {
        let team = (group.width > 1).then_some(group);
        jobs.into_iter()
            .map(|job| run(job, team))
            .collect::<Outcome<_>>()?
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
    team: Option<&Group>,
) -> Outcome<Chain> {
    let leader = team.is_none_or(Group::leader);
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
        update_sweep(state.as_mut(), &step, team)?;
        if sweep > p.thermalization && (sweep - p.thermalization).is_multiple_of(p.interval) {
            on_leader(team, leader, || {
                chain.samples.push(measure_sweep(state.as_mut(), &step)?);
                Ok(())
            })?;
        }
    }
    on_leader(team, leader, || {
        chain.checkpoint = state.checkpoint()?;
        Ok(())
    })?;
    if !leader {
        // Only the leader's chain is gathered.
        return Ok(chain);
    }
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
        participation: (mode == "mpi").then(|| {
            let width = team.map_or(1, |g| g.width);
            archive::Participation {
                group: rank / width,
                ranks_per_chain: width,
                update_ranks: (rank..rank + width).collect(),
                measurement_rank: rank,
            }
        }),
        pid: std::process::id(),
        thread: format!("{:?}", std::thread::current().id()),
        local_peak: 0,
    });
    Ok(chain)
}

fn on_leader(
    team: Option<&Group>,
    leader: bool,
    action: impl FnOnce() -> Outcome<()>,
) -> Outcome<()> {
    let local = if leader { action() } else { Ok(()) };
    match team {
        Some(group) => group.sync(local),
        None => local,
    }
}

fn update_sweep(state: &mut dyn State, step: &Step<'_>, team: Option<&Group>) -> Outcome<()> {
    match team {
        #[cfg(feature = "mpi")]
        Some(group) => {
            let comm = group.team.as_ref().ok_or("missing chain communicator")?;
            group.sync(state.update_group(step, comm))
        }
        #[cfg(not(feature = "mpi"))]
        Some(_) => Err("MPI unavailable".into()),
        None => state.update(step),
    }
    .map_err(|e| format!("update sweep {}: {e}", step.sweep))
}

fn measure_sweep(state: &mut dyn State, step: &Step<'_>) -> Outcome<Sample> {
    let sweep = step.sweep;
    let mut values = Fields::new();
    for name in &step.plan.point.observables {
        let value = state
            .measure(step, name)
            .map_err(|e| format!("measure {name} sweep {sweep}: {e}"))?;
        values.insert(name.clone(), value);
    }
    Ok(Sample { sweep, values })
}
