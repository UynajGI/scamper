//! Carlo adapter for positive operator strings and signed Hubbard determinants.
//! Correlations are ordered as written (rightmost acts first at equal time).
//! DQMC samples |det|. Divide each mean signed numerator by the paired mean sign.

use carlo_rs::extension::{Fields, Implementation, Model, Outcome, Plan, Point, State, Step};
use carlo_rs::topology::{Lattice, Topology};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus as Rng;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

mod determinant;
mod series;
pub use determinant::fixed_configuration;

const VERSION: &str = "1";
const SCHEMA: &str = "quantum/1";

/// Register under `quantum`. Sampling is CPU-only, with independent chains.
pub struct QuantumModel;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Definition {
    lattice: Lattice,
    hamiltonian: Hamiltonian,
    #[serde(default)]
    correlations: BTreeMap<String, Correlation>,
}

#[derive(Deserialize)]
#[serde(tag = "statistics", rename_all = "snake_case", deny_unknown_fields)]
enum Hamiltonian {
    Spin {
        basis: Vec<String>,
        operators: BTreeMap<String, Vec<series::Entry>>,
        terms: Vec<series::Term>,
    },
    Fermion {
        hopping: Scalar,
        interaction: Scalar,
        chemical_potential: Scalar,
    },
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Scalar {
    Literal(f64),
    Parameter(String),
}

struct Parameters<'a> {
    values: &'a Fields,
    used: BTreeSet<String>,
}

impl Parameters<'_> {
    fn resolve(&mut self, scalar: &Scalar) -> Outcome<f64> {
        match scalar {
            Scalar::Literal(x) => Ok(*x),
            Scalar::Parameter(key) => {
                if key.is_empty()
                    || key.trim() != key
                    || matches!(key.as_str(), "beta" | "cutoff" | "slices")
                {
                    return Err(format!("invalid coupling parameter {key:?}"));
                }
                self.used.insert(key.clone());
                self.values
                    .get(key)
                    .and_then(Value::as_f64)
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| format!("parameters.{key} must be numeric"))
            }
        }
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Correlation {
    operators: [String; 2],
    sites: [usize; 2],
    times: Vec<[f64; 2]>,
    ordering: String,
    normalization: String,
    unit: String,
}

impl Correlation {
    fn divisor(&self, n: usize) -> f64 {
        if self.normalization == "per_site" {
            n as f64
        } else {
            1.0
        }
    }
}

enum Solver {
    Series(Box<series::Catalog>),
    Determinant(Box<crate::fermion::HubbardModel>),
}

struct Prepared {
    solver: Solver,
    correlations: BTreeMap<String, Correlation>,
    metadata: Value,
    observables: BTreeMap<String, Value>,
}

fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

fn prepare(point: &Point) -> Outcome<Prepared> {
    if point.model != "quantum" {
        return Err("model must be quantum".into());
    }
    let Definition {
        lattice,
        hamiltonian,
        correlations,
    } = serde_json::from_value(point.definition.clone()).map_err(|e| format!("definition: {e}"))?;
    let topology = lattice.expand()?;
    let n = topology.sites.len();
    let (beta, key, count) = update_parameters(point)?;
    let (solver, details) = prepare_solver(point, &topology, hamiltonian, beta, key, count)?;
    let observables = prepare_observables(point, &topology, &solver, &correlations, beta)?;
    let metadata = json!({
        "mode": "full_sampling",
        "solver": point.update,
        "details": details,
        "topology": topology,
        "site_count": n,
        "edge_count": topology.edges.len(),
        "boundary": lattice.periodic,
        "parameters": point.parameters,
        "algorithm_parameter": key,
        "rng": "Xoshiro256PlusPlus(Step.seed)",
        "operator_order": "rightmost acts first; later imaginary time on left; ties preserve input order",
        "independent_chains": true,
        "intra_chain_parallel": false
    });
    Ok(Prepared {
        solver,
        correlations,
        metadata,
        observables,
    })
}

fn update_parameters(point: &Point) -> Outcome<(f64, &'static str, usize)> {
    let beta = point
        .parameters
        .get("beta")
        .and_then(Value::as_f64)
        .filter(|x| x.is_finite() && *x > 0.0)
        .ok_or("parameters.beta must be positive")?;
    let (key, minimum) = match point.update.as_str() {
        "sse" => ("cutoff", 1),
        "dqmc" => ("slices", 2),
        other => return Err(format!("update {other}: expected sse or dqmc")),
    };
    let count = point
        .parameters
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|x| usize::try_from(x).ok())
        .filter(|x| *x >= minimum)
        .ok_or_else(|| format!("parameters.{key} must be an integer >= {minimum}"))?;
    Ok((beta, key, count))
}

fn prepare_solver(
    point: &Point,
    topology: &Topology,
    hamiltonian: Hamiltonian,
    beta: f64,
    key: &str,
    count: usize,
) -> Outcome<(Solver, Value)> {
    let mut params = Parameters {
        values: &point.parameters,
        used: BTreeSet::from(["beta".into(), key.into()]),
    };
    let (solver, details) = match hamiltonian {
        Hamiltonian::Spin {
            basis,
            operators,
            terms,
        } if key == "cutoff" => {
            let catalog =
                series::compile(topology, basis, operators, terms, &mut params, beta, count)?;
            let details = catalog.metadata();
            (Solver::Series(Box::new(catalog)), details)
        }
        Hamiltonian::Fermion {
            hopping,
            interaction,
            chemical_potential,
        } if key == "slices" => {
            let t = params.resolve(&hopping)?;
            if topology.edges.is_empty() {
                // A shared parameter may still enter U or mu below.
                if let Scalar::Parameter(name) = &hopping {
                    params.used.remove(name);
                }
            }
            let model = determinant::compile(
                topology,
                t,
                params.resolve(&interaction)?,
                params.resolve(&chemical_potential)?,
                beta,
                count,
            )?;
            let details = json!({
                "statistics": "fermion",
                "basis": ["empty", "up", "down", "up_down"],
                "hopping": model.hopping(),
                "hopping_convention": "effective t per distinct undirected pair, including multiplicity",
                "interaction": model.interaction(),
                "chemical_potential": model.chemical_potential(),
                "hamiltonian": "-t sum_pairs,spin (c†_i c_j + h.c.) + U sum_i (n_up-1/2)(n_down-1/2) - mu N",
                "delta_tau": model.delta_tau(),
                "time_boundary": "antiperiodic",
                "correlation": "T A(t) B(u), minus on exchange, no overall Green minus",
                "weight": "absolute determinant",
                "estimator": "mean(signed numerator) / mean(sign), paired by chain and sweep for each observable",
                "phase": "real determinant sign",
                "restore": "seed replay and HS field comparison"
            });
            (Solver::Determinant(Box::new(model)), details)
        }
        _ => {
            return Err(format!(
                "definition.hamiltonian.statistics incompatible with {}",
                point.update
            ))
        }
    };
    for name in point.parameters.keys() {
        if !params.used.contains(name) {
            return Err(format!("unused parameters.{name}"));
        }
    }
    Ok((solver, details))
}

fn validate_correlations(
    correlations: &BTreeMap<String, Correlation>,
    solver: &Solver,
    n: usize,
    beta: f64,
) -> Outcome<()> {
    for (name, c) in correlations {
        let path = format!("definition.correlations.{name}");
        if name.trim().is_empty()
            || matches!(
                name.as_str(),
                "update" | "energy" | "sign" | "density" | "double_occupancy" | "order"
            )
        {
            return Err(format!("{path}: reserved or empty name"));
        }
        validate_correlation(c, solver, n, beta).map_err(|e| format!("{path}: {e}"))?;
    }
    Ok(())
}

fn validate_correlation(c: &Correlation, solver: &Solver, n: usize, beta: f64) -> Outcome<()> {
    if c.sites.iter().any(|i| *i >= n)
        || c.times.is_empty()
        || c.times
            .iter()
            .flatten()
            .any(|&t| !t.is_finite() || t < 0.0 || t >= beta)
    {
        return Err(format!("sites must be in 0..{n} and times in [0,beta)"));
    }
    if c.ordering != "time"
        || !matches!(c.normalization.as_str(), "raw" | "per_site")
        || c.unit.trim().is_empty()
    {
        return Err("require ordering=time, normalization=raw or per_site and unit".into());
    }
    match solver {
        Solver::Series(s) => s.validate(c),
        Solver::Determinant(m) => determinant::grid(m, c).map(|_| ()),
    }
}

fn prepare_observables(
    point: &Point,
    topology: &Topology,
    solver: &Solver,
    correlations: &BTreeMap<String, Correlation>,
    beta: f64,
) -> Outcome<BTreeMap<String, Value>> {
    let signed = matches!(solver, Solver::Determinant(_));
    let mut observables = BTreeMap::new();
    if point.observables.is_empty() || (signed && !point.observables.iter().any(|v| v == "sign")) {
        return Err("observables required, include sign for dqmc reweighting".into());
    }
    validate_correlations(correlations, solver, topology.sites.len(), beta)?;
    for name in &point.observables {
        let mut spec = match name.as_str() {
            "energy" => json!({"unit":"energy","normalization":"per_site"}),
            "sign" if signed => json!({"unit":"1","normalization":"raw"}),
            "density" | "double_occupancy" if signed => {
                json!({"unit":"1","normalization":"per_site"})
            }
            "order" if !signed => json!({"unit":"1","normalization":"raw"}),
            _ => {
                let c = correlations.get(name).ok_or_else(|| {
                    format!("observables.{name} unavailable for {}", point.update)
                })?;
                correlation_spec(point, topology, solver, c)?
            }
        };
        spec["signed_numerator"] = json!(signed && name != "sign");
        if observables.insert(name.clone(), spec).is_some() {
            return Err(format!("duplicate observable {name}"));
        }
    }
    Ok(observables)
}

fn correlation_spec(
    point: &Point,
    topology: &Topology,
    solver: &Solver,
    c: &Correlation,
) -> Outcome<Value> {
    let [i, j] = c.sites;
    let mut spec = serde_json::to_value(c).map_err(text)?;
    spec["coordinates"] = json!([topology.sites[i], topology.sites[j]]);
    spec["shape"] = json!([c.times.len()]);
    spec["time_unit"] = json!("inverse_energy");
    match solver {
        Solver::Determinant(model) => spec["slice_indices"] = json!(determinant::grid(model, c)?),
        Solver::Series(_) => {
            let ops = &point.definition["hamiltonian"]["operators"];
            spec["matrices"] = json!(c.operators.each_ref().map(|name| &ops[name.as_str()]));
        }
    }
    Ok(spec)
}

fn plan_for(mut point: Point, prepared: &Prepared) -> Outcome<Plan> {
    let mut operations = BTreeMap::new();
    let mut reasons = BTreeMap::new();
    let mut versions = BTreeMap::from([
        ("quantum".into(), VERSION.into()),
        ("qmc-rs".into(), env!("CARGO_PKG_VERSION").into()),
        (format!("update.{}", point.update), VERSION.into()),
    ]);
    if !matches!(point.device.as_str(), "cpu" | "gpu" | "auto") {
        return Err(format!("unknown device {}", point.device));
    }
    for op in std::iter::once("update").chain(point.observables.iter().map(String::as_str)) {
        let request = point.devices.get(op).unwrap_or(&point.device);
        let reason = match request.as_str() {
            "cpu" => "explicit cpu",
            "auto" => "only registered implementation is cpu",
            _ => {
                return Err(format!(
                    "{} devices.{op}={request}: only cpu available, select cpu or auto",
                    point.update
                ))
            }
        };
        if op != "update" {
            versions.insert(format!("observable.{op}"), VERSION.into());
        }
        operations.insert(
            op.into(),
            Implementation {
                name: format!("qmc_rs.{}.{op}", point.update),
                device: "cpu".into(),
                precision: "f64".into(),
                workers: 1,
            },
        );
        reasons.insert(op.into(), reason.into());
    }
    for key in point.devices.keys() {
        if !operations.contains_key(key) {
            return Err(format!("unknown operation devices.{key}"));
        }
    }
    // Carlo compares the effective definition before opening a chain. Keep
    // measurement-only inputs in the plan, outside that sampling identity.
    let mut metadata = prepared.metadata.clone();
    if let Some(correlations) = point
        .definition
        .as_object_mut()
        .and_then(|d| d.remove("correlations"))
    {
        metadata["correlations"] = correlations;
    }
    if let Solver::Series(catalog) = &prepared.solver {
        let operators = &mut point.definition["hamiltonian"]["operators"];
        let extra = catalog.take_measurement_operators(operators);
        if !extra.is_empty() {
            metadata["measurement_operators"] = Value::Object(extra);
        }
    }
    Ok(Plan {
        point,
        schema: SCHEMA.into(),
        versions,
        operations,
        reasons,
        metadata,
        observables: prepared.observables.clone(),
    })
}

impl Model for QuantumModel {
    fn declaration(&self) -> Value {
        json!({
            "id": "quantum", "version": VERSION, "schema": SCHEMA,
            "devices": ["cpu"], "independent_chains": true, "intra_chain_parallel": false,
            "parameters": {
                "beta": {"kind":"float", "unit":"inverse_energy", "role":"physical", "exclusive_minimum":0},
                "cutoff": {"kind":"integer", "minimum":1, "role":"algorithm", "unit":"slots"},
                "slices": {"kind":"integer", "minimum":2, "role":"algorithm", "unit":"slices"}
            },
            "couplings": {
                "source":"string references in hamiltonian", "kind":"float", "unit":"energy", "role":"physical"
            },
            "updates": {
                "sse": {
                    "version": VERSION, "statistics":"spin", "parameters":["beta","cutoff"],
                    "observables":["energy","order"], "correlations":"diagonal insertions or diagonal equal-time products",
                    "operators":"row-major [out,in], real or [real,imaginary] entries",
                    "factors":"ordered [endpoint,operator] pairs, 0=site/from and 1=to"
                },
                "dqmc": {
                    "version": VERSION, "statistics":"fermion", "parameters":["beta","slices"],
                    "required_observables":["sign"], "observables":["sign","energy","density","double_occupancy"],
                    "correlations":"same-spin creation and annihilation pairs",
                    "operators":["c_up","cdag_up","c_down","cdag_down"]
                }
            },
            "correlations": {"ordering":"time", "normalization":["raw","per_site"], "times":"pairs in [0,beta)"},
            "fixed_configuration":"separate evaluation only"
        })
    }

    fn plan(&self, point: Point) -> Outcome<Plan> {
        let id = point.id;
        prepare(&point)
            .and_then(|p| plan_for(point, &p))
            .map_err(|e| format!("point {id}: {e}"))
    }

    fn requested_definition(&self, plan: &Plan) -> Outcome<Value> {
        let mut definition = plan.point.definition.clone();
        if let Some(c) = plan.metadata.get("correlations") {
            definition
                .as_object_mut()
                .ok_or("missing quantum definition")?
                .insert("correlations".into(), c.clone());
        }
        if let Some(extra) = plan
            .metadata
            .get("measurement_operators")
            .and_then(Value::as_object)
        {
            definition
                .get_mut("hamiltonian")
                .and_then(|h| h.get_mut("operators"))
                .and_then(Value::as_object_mut)
                .ok_or("missing spin operators")?
                .extend(extra.clone());
        }
        Ok(definition)
    }

    fn open(&self, step: &Step<'_>, checkpoint: Option<&[u8]>) -> Outcome<Box<dyn State>> {
        let point = &step.plan.point;
        let mut request = point.clone();
        request.definition = self.requested_definition(step.plan)?;
        let prepared = prepare(&request)?;
        if &plan_for(request, &prepared)? != step.plan {
            return Err("quantum plan or version changed".into());
        }
        let identity = json!([
            SCHEMA,
            VERSION,
            env!("CARGO_PKG_VERSION"),
            point.id,
            point.seed,
            step.chain,
            point.update,
            point.parameters,
            point.definition["lattice"],
            point.definition["hamiltonian"]
        ]);
        let saved = checkpoint
            .map(serde_json::from_slice::<Snapshot>)
            .transpose()
            .map_err(text)?;
        if saved.as_ref().is_some_and(|s| s.identity != identity) {
            return Err(
                "incompatible quantum checkpoint: version, model, chain or random stream".into(),
            );
        }
        let mut history = BTreeMap::new();
        let data = saved.map(|s| {
            history = s.history;
            s.data
        });
        if let Some(name) = history
            .keys()
            .find(|name| !prepared.observables.contains_key(*name))
        {
            return Err(format!("checkpoint observable {name} removed"));
        }
        for (name, spec) in prepared.observables {
            if history.get(&name).is_some_and(|old| old != &spec) {
                return Err(format!("checkpoint observable {name} changed definition"));
            }
            history.insert(name, spec);
        }
        let engine = match prepared.solver {
            Solver::Series(c) => Engine::Series(Box::new(c.open(step.seed, data)?)),
            Solver::Determinant(m) => {
                Engine::Determinant(Box::new(determinant::Chain::open(*m, step, data)?))
            }
        };
        Ok(Box::new(Chain {
            engine,
            identity,
            history,
            correlations: prepared.correlations,
        }))
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    identity: Value,
    history: Fields,
    data: Value,
}

enum Engine {
    Series(Box<series::Chain>),
    Determinant(Box<determinant::Chain>),
}
struct Chain {
    engine: Engine,
    identity: Value,
    history: Fields,
    correlations: BTreeMap<String, Correlation>,
}

impl State for Chain {
    fn update(&mut self, step: &Step<'_>) -> Outcome<()> {
        match &mut self.engine {
            Engine::Series(s) => s.update(step.seed),
            Engine::Determinant(d) => d.update(step.seed)?,
        }
        Ok(())
    }
    fn measure(&mut self, step: &Step<'_>, name: &str) -> Outcome<Value> {
        if !step.plan.observables.contains_key(name) {
            return Err(format!("unplanned observable {name}"));
        }
        let c = self.correlations.get(name);
        let value = match &self.engine {
            Engine::Series(s) => s.measure(name, c)?,
            Engine::Determinant(d) => d.measure(name, c)?,
        };
        if value.is_null()
            || value
                .as_array()
                .is_some_and(|v| v.iter().any(Value::is_null))
        {
            return Err(format!("nonfinite {name}"));
        }
        Ok(value)
    }
    fn checkpoint(&self) -> Outcome<Vec<u8>> {
        let data = match &self.engine {
            Engine::Series(s) => s.snapshot(),
            Engine::Determinant(d) => d.snapshot(),
        };
        serde_json::to_vec(&Snapshot {
            identity: self.identity.clone(),
            history: self.history.clone(),
            data,
        })
        .map_err(text)
    }
}
