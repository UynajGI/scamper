//! Expand JSON scans through Carlo's TaskGrid, then use the existing chain runner.
use super::{cluster, Config, Fallible, Options, Recovery, RecoveryPolicy, Spec};
use carlo_rs::job::grid::{Budget, Parameters, TaskGrid, Value as Scalar};
use carlo_rs::job::scan::{self, Lease, Scan};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

type Fields = BTreeMap<String, Value>;

#[derive(Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Layer {
    name: String,
    axes: BTreeMap<String, Vec<Value>>,
    points: Vec<Fields>,
    fixed: Fields,
    derived: BTreeMap<String, Expression>,
    constraints: Vec<Expression>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Expression {
    left: Value,
    op: String,
    right: Value,
}

impl Expression {
    fn operands(&self, params: &Parameters) -> Result<(f64, f64), String> {
        let number = |v: &Value| match v.as_str() {
            Some(name) => match params.get(name).map(|p| &p.value) {
                Some(Scalar::Int(n)) => Ok(*n as f64),
                Some(Scalar::Float(n)) => Ok(*n),
                _ => Err(format!("missing numeric parameter {name}")),
            },
            None => v
                .as_f64()
                .ok_or_else(|| "expected number or parameter name".to_owned()),
        };
        Ok((number(&self.left)?, number(&self.right)?))
    }

    fn dependencies(&self) -> impl Iterator<Item = &str> {
        [&self.left, &self.right]
            .into_iter()
            .filter_map(Value::as_str)
    }
}

fn scalar(name: &str, x: f64) -> Result<Scalar, String> {
    if !x.is_finite() {
        return Err(format!("nonfinite {name}"));
    }
    if super::native::PARAMETERS
        .get(name)
        .is_some_and(|p| p.kind == "integer")
    {
        if x.fract() != 0.0 || !(1.0..=9_007_199_254_740_991.0).contains(&x) {
            return Err(format!("invalid positive integer {name}"));
        }
        Ok(Scalar::Int(x as i64))
    } else {
        Ok(Scalar::Float(if x == 0.0 { 0.0 } else { x }))
    }
}

fn add_derived(
    grid: &mut TaskGrid,
    mut pending: BTreeMap<String, Expression>,
    units: &BTreeMap<String, String>,
    keys: &mut BTreeSet<String>,
) -> Fallible<()> {
    let unit = |key: &str| units.get(key).map_or("", String::as_str);
    while !pending.is_empty() {
        let name = pending
            .iter()
            .find(|(_, expr)| expr.dependencies().all(|k| keys.contains(k)))
            .map(|(key, _)| key.clone())
            .ok_or("missing or cyclic derived parameter")?;
        let expr = pending.remove(&name).unwrap();
        let field = name.clone();
        grid.derived(&name, unit(&name), move |params| {
            let (a, b) = expr.operands(params)?;
            let result = match expr.op.as_str() {
                "+" => a + b,
                "-" => a - b,
                "*" => a * b,
                "/" => a / b,
                "pow" => a.powf(b),
                _ => return Err("unknown derived operator".into()),
            };
            scalar(&field, result)
        })?;
        keys.insert(name);
    }
    Ok(())
}

fn add_constraints(
    grid: &mut TaskGrid,
    constraints: &[Expression],
    keys: &BTreeSet<String>,
) -> Fallible<()> {
    for expr in constraints.iter().cloned() {
        if !matches!(expr.op.as_str(), "<" | "<=" | "==" | "!=" | ">=" | ">")
            || ![&expr.left, &expr.right]
                .iter()
                .all(|v| v.is_number() || v.as_str().is_some_and(|k| keys.contains(k)))
        {
            return Err("invalid constraint".into());
        }
        grid.constrain(move |params| {
            let Ok((a, b)) = expr.operands(params) else {
                return false;
            };
            match expr.op.as_str() {
                "<" => a < b,
                "<=" => a <= b,
                "==" => a == b,
                "!=" => a != b,
                ">=" => a >= b,
                _ => a > b,
            }
        });
    }
    Ok(())
}

fn add_layer(
    scan: &mut Scan,
    solver: &str,
    config: &Config,
    units: &BTreeMap<String, String>,
    layer: Layer,
) -> Fallible<()> {
    let unit = |key: &str| units.get(key).map_or("", String::as_str);
    let rows = if layer.points.is_empty() {
        vec![Fields::new()]
    } else {
        layer.points
    };
    for row in rows {
        let mut grid = TaskGrid::new(
            solver,
            config.seed,
            1,
            1,
            Budget {
                sweeps: config.target,
                thermalization: config.thermalization,
                binsize: 1,
            },
        );
        let mut keys = BTreeSet::new();
        for (key, values) in &layer.axes {
            let mut seen = BTreeSet::new();
            let mut axis = Vec::new();
            for v in values {
                let x = v.as_f64().ok_or("expected numeric axis")?;
                let value = scalar(key, x)?;
                if seen.insert(if x == 0.0 { 0 } else { x.to_bits() }) {
                    axis.push(value);
                }
            }
            grid.axis(key, unit(key), axis)?;
            keys.insert(key.clone());
        }
        for (key, v) in layer.fixed.iter().chain(&row) {
            grid.fixed(
                key,
                unit(key),
                scalar(key, v.as_f64().ok_or("expected numeric parameter")?)?,
            )?;
            keys.insert(key.clone());
        }
        add_derived(&mut grid, layer.derived.clone(), units, &mut keys)?;
        add_constraints(&mut grid, &layer.constraints, &keys)?;
        scan.add_layer(&layer.name, &grid)?;
    }
    Ok(())
}

struct Point {
    id: String,
    config: Config,
    parameters: Value,
    units: Value,
    layers: Value,
    specs: Vec<Spec>,
    report: Value,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Override {
    target: Option<u64>,
    chains: Option<std::num::NonZeroUsize>,
}

fn take<T: serde::de::DeserializeOwned + Default>(input: &mut Value, key: &str) -> Fallible<T> {
    match input.as_object_mut().ok_or("expected object")?.remove(key) {
        Some(v) => Ok(serde_json::from_value(v)?),
        None => Ok(T::default()),
    }
}

fn build_scan(
    input: &Value,
    experiment: &str,
    units: &BTreeMap<String, String>,
    base: Layer,
    layers: Vec<Layer>,
) -> Fallible<Scan> {
    let config: Config = serde_json::from_value(input.clone())?;
    config.compute.unwrap_or_default().plan()?;
    let solver = json!(["scan/1", experiment, config.model]).to_string();
    let mut scan = Scan::default();
    if !base.axes.is_empty() || !base.points.is_empty() {
        add_layer(&mut scan, &solver, &config, units, base.clone())?;
    }
    for (i, mut layer) in layers.into_iter().enumerate() {
        if layer.name.is_empty() {
            layer.name = format!("layer-{i}");
        }
        let mut merged = base.clone();
        merged.name = layer.name;
        merged.axes.extend(layer.axes);
        if !layer.points.is_empty() {
            merged.points = layer.points;
        }
        merged.fixed.extend(layer.fixed);
        merged.derived.extend(layer.derived);
        merged.constraints.extend(layer.constraints);
        add_layer(&mut scan, &solver, &config, units, merged)?;
    }
    Ok(scan)
}

fn collect_points(
    scan: &Scan,
    input: &Value,
    units: &BTreeMap<String, String>,
    coordinates: &BTreeSet<String>,
    mut overrides: BTreeMap<String, Override>,
    options: &Options,
) -> Fallible<Vec<Point>> {
    let mut points = Vec::new();
    let mut used = BTreeSet::new();
    for task in scan.tasks() {
        let id = task.task_id.to_string();
        let mut parameters = json!({});
        let mut point_units = json!({});
        for (key, p) in task.params.iter() {
            parameters[key] = match p.value {
                Scalar::Int(n) => json!(n),
                Scalar::Float(n) => json!(n),
                _ => return Err("expected numeric scan".into()),
            };
            if let Some(u) = units.get(key) {
                point_units[key] = json!(u);
                used.insert(key.clone());
            }
        }
        let mut cfg: Config = serde_json::from_value(input.clone())?;
        let mut physical = parameters.clone();
        physical
            .as_object_mut()
            .unwrap()
            .retain(|name, _| is_model_input(name) || !coordinates.contains(name));
        cfg.parameters = Some(serde_json::from_value(physical)?);
        cfg.task_id = task.task_id;
        if let Some(change) = overrides.remove(&id) {
            cfg.target = change.target.unwrap_or(cfg.target);
            cfg.chains = change.chains.or(cfg.chains);
        }
        let specs = cfg.specs(options.chain)?;
        if options
            .append_from
            .is_some_and(|parent| parent >= cfg.chains.map_or(1, |v| v.get()) as u64)
        {
            return Err("parent outside configured chain range".into());
        }
        points.push(Point {
            id,
            config: cfg,
            parameters,
            units: point_units,
            layers: json!(scan.layers(task.task_id)),
            specs,
            report: Value::Null,
        });
    }
    if points.is_empty() {
        return Err("no accepted scan points".into());
    }
    if !overrides.is_empty() {
        return Err("override for unknown point_id".into());
    }
    if used.len() != units.len() {
        return Err("unit for unknown parameter".into());
    }
    Ok(points)
}

fn expand(mut input: Value, experiment: &str, options: &Options) -> Fallible<Vec<Point>> {
    let units: BTreeMap<String, String> = take(&mut input, "units")?;
    let overrides: BTreeMap<String, Override> = take(&mut input, "overrides")?;
    let layers: Vec<Layer> = take(&mut input, "layers")?;
    let mut coordinates: BTreeSet<String> = take(&mut input, "coordinates")?;
    let base = Layer {
        name: "base".into(),
        axes: take(&mut input, "axes")?,
        points: take(&mut input, "points")?,
        fixed: take(&mut input, "fixed")?,
        derived: take(&mut input, "derived")?,
        constraints: take(&mut input, "constraints")?,
    };
    // An auxiliary axis such as T may feed beta = 1/T. Keep it in the
    // coordinate and the record, but send only solver inputs to Config.
    for layer in std::iter::once(&base).chain(&layers) {
        for expr in layer.derived.values() {
            coordinates.extend(expr.dependencies().map(str::to_owned));
        }
    }
    if input.get("parameters").is_some() {
        return Err("use fixed for common scan parameters".into());
    }
    input["task_id"] = json!(0);
    let scan = build_scan(&input, experiment, &units, base, layers)?;
    collect_points(&scan, &input, &units, &coordinates, overrides, options)
}

#[derive(Serialize, Deserialize)]
struct Reservation {
    job_id: Option<String>,
    target: u64,
    chains: usize,
    indices: Vec<usize>,
}

#[derive(Default, Serialize, Deserialize)]
struct Ledger {
    identity: Value,
    units: BTreeMap<String, String>,
    points: BTreeMap<String, Value>,
    jobs: BTreeMap<String, Reservation>,
    decisions: BTreeMap<String, Value>,
}

impl Ledger {
    fn load(path: &Path, identity: Value) -> Fallible<Self> {
        if !path.try_exists()? {
            return Ok(Self {
                identity,
                ..Self::default()
            });
        }
        let data: Value = serde_json::from_slice(&fs::read(path)?)?;
        if data["checksum"] != scan::digest(&data["ledger"]) {
            return Err("corrupt experiment ledger".into());
        }
        let ledger: Self = serde_json::from_value(data["ledger"].clone())?;
        if ledger.identity != identity {
            return Err("experiment conflicts with solver, seed or thermalization".into());
        }
        Ok(ledger)
    }
    fn save(&self, path: &Path) -> Fallible<()> {
        let ledger = serde_json::to_value(self)?;
        scan::publish(
            path,
            &json!({"checksum":scan::digest(&ledger),"ledger":ledger}),
        )?;
        Ok(())
    }
}

impl Reservation {
    // Absence from squeue alone does not prove that an array has stopped.
    fn finished(&self) -> Fallible<bool> {
        let id = self
            .job_id
            .as_deref()
            .ok_or("submission outcome unknown; reconcile sbatch before retry")?;
        let status = cluster::scheduler_status(id)?;
        if status["source"] != "sacct" {
            return Ok(false);
        }
        let rows = status["scheduler"]
            .as_array()
            .ok_or("invalid scheduler response")?;
        let mut terminal = BTreeSet::new();
        for row in rows {
            let state = row["state"]
                .as_str()
                .unwrap_or_default()
                .split_whitespace()
                .next()
                .unwrap_or_default();
            if !matches!(
                state,
                "COMPLETED"
                    | "FAILED"
                    | "CANCELLED"
                    | "TIMEOUT"
                    | "OUT_OF_MEMORY"
                    | "NODE_FAIL"
                    | "PREEMPTED"
                    | "BOOT_FAIL"
                    | "DEADLINE"
                    | "REVOKED"
            ) {
                return Ok(false);
            }
            terminal.insert(row["job_id"].as_str().unwrap_or_default().to_owned());
        }
        Ok(self
            .indices
            .iter()
            .all(|i| terminal.contains(&format!("{id}_{i}"))))
    }
}

fn is_model_input(key: &str) -> bool {
    super::native::PARAMETERS.contains_key(key)
}

impl Point {
    fn snapshot(&self, experiment: &str) -> Value {
        let coordinates: Vec<_> = self
            .parameters
            .as_object()
            .unwrap()
            .keys()
            .filter(|key| !is_model_input(key))
            .collect();
        json!({"coordinates":coordinates,"experiment":experiment,"model":self.config.model,"seed":self.config.seed,
            "thermalization":self.config.thermalization,"target":self.config.target,
            "interval":self.config.interval,"chains":self.config.chains.map_or(1,|n|n.get()),
            "compute":self.config.compute.unwrap_or_default(),"points":[self.parameters],"units":self.units})
    }
}

struct Mode {
    submit: bool,
    cluster: bool,
    local: bool,
    writing: bool,
}

fn mode(command: &str, options: &Options) -> Fallible<Mode> {
    let submit = command == "slurm-submit";
    let cluster = submit || command == "slurm-preview";
    let local = matches!(command, "run" | "resume");
    let writing = submit || local;
    if !local && !cluster && !matches!(command, "validate" | "preview" | "status" | "results") {
        return Err("unsupported scan command".into());
    }
    if (options.slurm.is_some() && !cluster)
        || (options.chain.is_some() && command != "resume")
        || (options.pause_after_commit && !local)
        || ((options.strict || options.append_from.is_some())
            && !cluster
            && !matches!(command, "preview" | "resume"))
    {
        return Err("invalid scan command options".into());
    }
    Ok(Mode {
        submit,
        cluster,
        local,
        writing,
    })
}

fn validate_point(
    point: &Point,
    ledger: &mut Ledger,
    recovery: &[Recovery],
    writing: bool,
    count: usize,
) -> Fallible<(Value, u64)> {
    let id = &point.id;
    let cfg = &point.config;
    let key = json!({"parameters":point.parameters,"units":point.units});
    for name in point
        .parameters
        .as_object()
        .ok_or("invalid parameters")?
        .keys()
    {
        let unit = point.units[name].as_str().unwrap_or_default();
        let stored = ledger
            .units
            .entry(name.clone())
            .or_insert_with(|| unit.to_owned());
        if stored.as_str() != unit {
            return Err(format!("conflicting unit for {name}").into());
        }
    }
    let prior = ledger.points.get(id);
    if prior.is_some_and(|old| old["key"] != key)
        || (prior.is_none() && recovery.iter().any(|r| r.last.is_some()))
    {
        return Err(format!("missing or conflicting metadata for point {id}").into());
    }
    let previous = prior.and_then(|v| v["chains"].as_u64()).unwrap_or(0);
    if writing
        && (prior.is_some_and(|v| v["target"].as_u64().is_some_and(|n| n > cfg.target))
            || (count as u64) < previous)
    {
        return Err(format!("cannot shrink point {id}").into());
    }
    Ok((key, previous))
}

fn actions(recovery: &[Recovery], previous: u64) -> Vec<Value> {
    recovery
        .iter()
        .map(|r| {
            let kind = match r.action {
                Some(super::Action::Retry) if previous == 0 => "new_point",
                Some(super::Action::Retry) if r.stream.chain >= previous => "append_chain",
                Some(super::Action::Retry) => "retry",
                Some(super::Action::AppendChain { .. }) => "append_chain",
                Some(super::Action::Extend) => "extend",
                Some(super::Action::Resume) => "resume",
                None if r.blocked => "blocked",
                None => "complete",
            };
            json!({"chain":r.stream.chain,"kind":kind,"last":r.last,"reason":r.reason})
        })
        .collect()
}

#[derive(Default)]
struct Decisions {
    points: Vec<Value>,
    reserved: BTreeSet<String>,
    reserved_sweeps: u64,
}

struct ScanRun<'a> {
    mode: Mode,
    root: &'a Path,
    dir: &'a Path,
    ledger_path: &'a Path,
    options: &'a Options,
    experiment: &'a str,
    worker: Option<&'a str>,
    retry: bool,
}

impl ScanRun<'_> {
    fn is_reserved(
        &self,
        point: &Point,
        job: Option<&Reservation>,
        recovery: &[Recovery],
        pending: bool,
        count: usize,
    ) -> Fallible<bool> {
        let id = &point.id;
        let cfg = &point.config;

        if let Some(job) = job {
            if let Some(job_id) = self.worker {
                if job.job_id.as_deref() != Some(job_id)
                    || job.target != cfg.target
                    || job.chains != count
                    || !job.indices.contains(&self.options.chain.unwrap())
                {
                    return Err("stale Slurm worker".into());
                }
            } else if pending && (self.mode.writing || self.mode.cluster) {
                let done = job.indices.iter().all(|&i| {
                    recovery.iter().any(|r| {
                        r.stream.chain == i as u64
                            && r.last.is_some_and(|b| b.measurements >= job.target)
                    })
                });
                if !(done || self.retry && job.finished()?) {
                    if self.mode.local || job.target != cfg.target || job.chains != count {
                        return Err(format!("point {id} already reserved by Slurm").into());
                    }
                    return Ok(true);
                }
            }
        } else if self.worker.is_some() {
            return Err("unregistered Slurm worker".into());
        }
        Ok(false)
    }

    fn prepare(
        &self,
        points: &mut [Point],
        plan: &[Recovery],
        ledger: &mut Ledger,
    ) -> Fallible<Decisions> {
        let mut result = Decisions::default();
        let mut offset = 0;
        for point in points {
            let id = &point.id;
            let count = point.config.chains.map_or(1, |n| n.get());
            let end = offset + point.specs.len();
            let recovery = &plan[offset..end];
            offset = end;
            let (key, previous) =
                validate_point(point, ledger, recovery, self.mode.writing, count)?;
            let pending = recovery.iter().any(|r| r.action.is_some());
            if self.is_reserved(point, ledger.jobs.get(id), recovery, pending, count)? {
                result.reserved.insert(id.clone());
            }
            let reserved = result.reserved.contains(id);
            if self.mode.cluster {
                self.preview(
                    point,
                    recovery,
                    ledger,
                    reserved,
                    &mut result.reserved_sweeps,
                )?;
            }
            let id = &point.id;
            let cfg = &point.config;
            let actions = actions(recovery, previous);
            result.points.push(json!({"point_id":id,"target":cfg.target,"chains":count,"interval":cfg.interval,"compute":cfg.compute,"actions":actions,"reserved":reserved}));
            if self.mode.writing && self.worker.is_none() && !reserved {
                ledger.points.insert(
                    id.clone(),
                    json!({"key":key,"target":cfg.target,"chains":count}),
                );
                if pending {
                    ledger.jobs.remove(id);
                }
            }
        }
        Ok(result)
    }

    fn preview(
        &self,
        point: &mut Point,
        recovery: &[Recovery],
        ledger: &Ledger,
        reserved: bool,
        reserved_sweeps: &mut u64,
    ) -> Fallible<()> {
        point.report = cluster::chain_script(
            "slurm-preview",
            &point.config,
            self.root,
            self.options,
            &point.specs,
            recovery,
            point.snapshot(self.experiment),
        )?;
        if reserved {
            *reserved_sweeps = reserved_sweeps
                .checked_add(
                    point.report["remaining_sweeps"]
                        .as_u64()
                        .ok_or("invalid Slurm budget")?,
                )
                .ok_or("Slurm budget overflow")?;
            point.report["script"] = Value::Null;
            point.report["reserved"] = json!(true);
            point.report["job_id"] = json!(ledger.jobs[&point.id].job_id);
        }
        Ok(())
    }

    fn dispatch(
        &self,
        command: &str,
        points: Vec<Point>,
        ledger: &mut Ledger,
        reserved: &BTreeSet<String>,
        cost: &scan::Cost,
    ) -> Fallible<(Vec<Value>, Vec<Value>, bool)> {
        let local = self.mode.local;
        let mut archives = Vec::new();
        let mut complete = cost.pending == 0 && cost.blocked == 0;
        if local {
            complete = true;
        }
        let mut output = Vec::new();
        for mut point in points {
            if self.mode.submit && !reserved.contains(&point.id) {
                submit_point(&mut point, ledger, self.ledger_path)?;
            } else if !self.mode.cluster {
                let action = if local { "resume" } else { command };
                point.report = super::execute(
                    action,
                    serde_json::to_value(&point.config)?,
                    self.dir,
                    self.options,
                )?;
                if local {
                    complete &= point.report["complete"] == true;
                }
                if command == "results" {
                    scan::annotate(
                        &mut point.report,
                        self.experiment,
                        &point.id,
                        &point.parameters,
                        &point.units,
                    )?;
                    if let Some(paths) = point.report["archives"].as_array() {
                        archives.extend(paths.iter().cloned());
                    }
                }
            }
            output.push(json!({"point_id":point.id,"parameters":point.parameters,"units":point.units,"layers":point.layers,"report":point.report}));
        }
        Ok((output, archives, complete))
    }
}

fn submit_point(point: &mut Point, ledger: &mut Ledger, path: &Path) -> Fallible<()> {
    if let Some(script) = point.report["script"].as_str() {
        let reservation = Reservation {
            job_id: None,
            target: point.config.target,
            chains: point.config.chains.map_or(1, |n| n.get()),
            indices: serde_json::from_value(point.report["indices"].clone())?,
        };
        ledger.jobs.insert(point.id.clone(), reservation);
        ledger.save(path)?;
        let job_id = cluster::submit_reserved(script, || {
            ledger.jobs.remove(&point.id);
            ledger.save(path)
        })?;
        ledger.jobs.get_mut(&point.id).unwrap().job_id = Some(job_id.clone());
        ledger.save(path)?;
        point.report["job_id"] = json!(job_id);
    } else {
        point.report["job_id"] = Value::Null;
    }
    Ok(())
}

fn require_ready(
    plan: &[Recovery],
    cost: &scan::Cost,
    limit: Option<u64>,
    reserved_sweeps: u64,
) -> Fallible<()> {
    if let Some(r) = plan.iter().find(|r| r.blocked) {
        return Err(format!(
            "blocked point {} chain {}: {}",
            r.stream.task_id, r.stream.chain, r.reason
        )
        .into());
    }
    cost.require_ready(limit.map(|n| n.saturating_add(reserved_sweeps)))?;
    Ok(())
}

fn save_decision(
    ledger: &mut Ledger,
    path: &Path,
    prepared: &Decisions,
    worker: Option<&str>,
    digest: &str,
    decision: &Value,
) -> Fallible<()> {
    if worker.is_none()
        && prepared.points.iter().any(|d| {
            d["reserved"] == false
                && d["actions"]
                    .as_array()
                    .is_some_and(|rows| rows.iter().any(|a| a["kind"] != "complete"))
        })
    {
        ledger.decisions.insert(digest.to_owned(), decision.clone());
        ledger.save(path)?;
    }
    Ok(())
}

struct ScanInput {
    experiment: String,
    limit: Option<u64>,
    retry: bool,
    points: Vec<Point>,
    specs: Vec<Spec>,
}

fn parse_input(mut input: Value, options: &Options) -> Fallible<ScanInput> {
    let experiment: String = take(&mut input, "experiment")?;
    if experiment.trim().is_empty() || experiment.trim() != experiment {
        return Err("invalid experiment name".into());
    }
    let limit: Option<u64> = take(&mut input, "max_sweeps")?;
    let retry: bool = take(&mut input, "retry")?;
    let points = expand(input, &experiment, options)?;
    let specs: Vec<_> = points
        .iter()
        .flat_map(|p| p.specs.iter().cloned())
        .collect();
    if (options.pause_after_commit || options.chain.is_some()) && specs.len() != 1 {
        return Err("pause or --chain requires a single stream".into());
    }
    Ok(ScanInput {
        experiment,
        limit,
        retry,
        points,
        specs,
    })
}

pub(super) fn execute(
    command: &str,
    input: Value,
    root: &Path,
    options: &Options,
) -> Fallible<Value> {
    let mode = mode(command, options)?;
    let ScanInput {
        experiment,
        limit,
        retry,
        mut points,
        specs,
    } = parse_input(input, options)?;
    let dir = scan::directory(root, &experiment);
    let path = dir.join("experiment.json");
    let worker = options
        .chain
        .and_then(|_| std::env::var("SLURM_ARRAY_JOB_ID").ok());
    let _lease = if mode.writing {
        Some(Lease::acquire(&dir, worker.as_ref().map(|_| &specs[0]))?)
    } else {
        None
    };
    let first = &points[0].config;
    let identity = json!({"format":"scamper.scan/1","experiment":experiment,"model":first.model,"seed":first.seed,"thermalization":first.thermalization});
    let mut ledger = Ledger::load(&path, identity)?;
    let policy = if options.strict {
        RecoveryPolicy::RequireExisting
    } else {
        RecoveryPolicy::Automatic
    };
    let (plan, cost) = scan::preflight(&dir, &specs, policy, options.append_from)?;
    let run = ScanRun {
        mode,
        root,
        dir: &dir,
        ledger_path: &path,
        options,
        experiment: &experiment,
        worker: worker.as_deref(),
        retry,
    };
    let prepared = run.prepare(&mut points, &plan, &mut ledger)?;
    let reserved_sweeps = prepared.reserved_sweeps;
    let requested = cost
        .remaining_sweeps
        .checked_sub(reserved_sweeps)
        .ok_or("invalid reservation budget")?;
    let decision = json!({"command":command,"requested_sweeps":requested,"reserved_sweeps":reserved_sweeps,"identity":ledger.identity,"points":prepared.points,"budget":cost,"max_sweeps":limit,"append_from":options.append_from,"strict":options.strict});
    let digest = scan::digest(&decision);
    if run.mode.writing {
        require_ready(&plan, &cost, limit, reserved_sweeps)?;
        save_decision(
            &mut ledger,
            run.ledger_path,
            &prepared,
            run.worker,
            &digest,
            &decision,
        )?;
    }
    let (output, archives, complete) =
        run.dispatch(command, points, &mut ledger, &prepared.reserved, &cost)?;
    let local = run.mode.local;
    Ok(
        json!({"experiment":experiment,"points":output,"archives":archives,"complete":complete,"blocked":cost.blocked>0,"budget":cost,"decision":decision,"digest":digest,"remaining_sweeps":if local && complete {0}else{cost.remaining_sweeps},"pending":if local && complete {0}else{cost.pending},"requested_sweeps":requested,"reserved_sweeps":reserved_sweeps,"budget_exceeded":limit.is_some_and(|n|requested>n)}),
    )
}
