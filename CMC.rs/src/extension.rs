//! Finite-state classical systems for Carlo extension jobs. Each physical
//! bond contributes once. All observables are extensive unless declared otherwise.
mod device;
mod physics;
mod sampling;

use carlo_rs::compute::dense::DenseMatrix;
use carlo_rs::extension::{
    Component, Fields, Implementation, Model, Outcome, Parameter, Plan, Point, State, Step,
};
pub use physics::{Coefficient, Definition, Hamiltonian, Term};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const SCHEMA: &str = "classical.spin-indices.v1";

/// Built-in Carlo model, registered under `classical`.
pub struct ClassicalModel;

/// Stateless CPU sweep. Use `step.seed` for a fresh stream on each call.
/// All mutable physical state must live in the configuration.
pub struct Update {
    pub component: Component,
    pub validate: fn(&Hamiltonian, &Point) -> Outcome<()>,
    pub sweep: fn(&Hamiltonian, &mut [usize], &Step<'_>) -> Outcome<()>,
}

/// Scalar CPU measurement. The callback receives the same configuration as
/// all other measurements at this sweep.
pub struct Observable {
    pub component: Component,
    pub unit: String,
    pub normalization: String,
    pub validate: fn(&Hamiltonian, &Point) -> Outcome<()>,
    pub measure: fn(&Hamiltonian, &[usize], &Step<'_>) -> Outcome<f64>,
}

/// Register this in place of `ClassicalModel` to extend the built-in catalog.
#[derive(Default)]
pub struct ExtendedModel {
    updates: BTreeMap<String, Update>,
    observables: BTreeMap<String, Observable>,
}

fn parameter(
    kind: &str,
    role: &str,
    unit: &str,
    minimum: Option<f64>,
    default: Option<Value>,
) -> Parameter {
    Parameter {
        kind: kind.into(),
        role: role.into(),
        unit: unit.into(),
        minimum,
        maximum: None,
        default,
    }
}

fn group_supported(update: &str) -> bool {
    cfg!(feature = "mpi") && matches!(update, "metropolis" | "heat_bath")
}

fn builtin(id: &str) -> Component {
    let mut parameters = BTreeMap::new();
    if matches!(id, "metropolis" | "heat_bath") {
        parameters.insert(
            "passes".into(),
            parameter("integer", "algorithm", "1", Some(1.0), Some(json!(1))),
        );
    }
    Component {
        id: id.into(),
        version: VERSION.into(),
        parameters,
    }
}

impl Model for ClassicalModel {
    fn declaration(&self) -> Value {
        ExtendedModel::default().declaration()
    }
    fn plan(&self, point: Point) -> Outcome<Plan> {
        ExtendedModel::default().plan(point)
    }
    fn remote_plan(&self, point: Point) -> Outcome<Plan> {
        ExtendedModel::default().remote_plan(point)
    }
    fn open(&self, step: &Step<'_>, checkpoint: Option<&[u8]>) -> Outcome<Box<dyn State>> {
        ExtendedModel::default().open(step, checkpoint)
    }
}

struct BoundComponents {
    versions: BTreeMap<String, String>,
    observables: BTreeMap<String, Value>,
}

struct Prepared {
    plan: Plan,
    h: Hamiltonian,
    gpu: BTreeMap<String, DenseMatrix>,
}

impl ExtendedModel {
    fn check_component(&self, component: &Component) -> Outcome<()> {
        let id = component.id.as_str();
        if id.trim().is_empty()
            || component.version.trim().is_empty()
            || matches!(
                id,
                "model" | "update" | "energy" | "magnetization" | "metropolis" | "heat_bath"
            )
            || self.updates.contains_key(id)
            || self.observables.contains_key(id)
        {
            return Err(format!("invalid or duplicate component {id}"));
        }
        for (name, p) in &component.parameters {
            if name.trim().is_empty()
                || matches!(name.as_str(), "beta" | "passes")
                || !matches!(p.kind.as_str(), "integer" | "float")
                || p.minimum
                    .into_iter()
                    .chain(p.maximum)
                    .any(|x| !x.is_finite())
                || matches!((p.minimum,p.maximum), (Some(a),Some(b)) if a > b)
            {
                return Err(format!(
                    "{id}.parameters.{name}: invalid parameter specification"
                ));
            }
        }
        Ok(())
    }
    pub fn register_update(&mut self, update: Update) -> Outcome<()> {
        self.check_component(&update.component)?;
        self.updates.insert(update.component.id.clone(), update);
        Ok(())
    }
    pub fn register_observable(&mut self, observable: Observable) -> Outcome<()> {
        self.check_component(&observable.component)?;
        self.observables
            .insert(observable.component.id.clone(), observable);
        Ok(())
    }
    fn update_component(&self, name: &str) -> Outcome<Component> {
        match name {
            "metropolis" | "heat_bath" => Ok(builtin(name)),
            _ => self
                .updates
                .get(name)
                .map(|u| u.component.clone())
                .ok_or_else(|| format!("update: unknown {name}")),
        }
    }
    fn observable_component(&self, name: &str) -> Outcome<(Component, Value)> {
        let (component, unit, normalization) = match name {
            "energy" => (builtin(name), "energy", "total"),
            "magnetization" => (builtin(name), "spin", "total"),
            _ => {
                let o = self
                    .observables
                    .get(name)
                    .ok_or_else(|| format!("observables: unknown {name}"))?;
                (
                    o.component.clone(),
                    o.unit.as_str(),
                    o.normalization.as_str(),
                )
            }
        };
        let info = json!({"unit":unit,"normalization":normalization,"shape":[],"version":component.version});
        Ok((component, info))
    }

    fn validate_point(point: &Point) -> Outcome<()> {
        if point.model != "classical" {
            return Err(format!("model: expected classical, got {}", point.model));
        }
        if point.chains == 0
            || point.interval == 0
            || point.target == 0
            || point.observables.is_empty()
        {
            return Err("chains, interval, target and observable count must be positive".into());
        }
        device::check(&point.device)
    }

    fn bind_components(&self, point: &mut Point, h: &Hamiltonian) -> Outcome<BoundComponents> {
        let update = self.update_component(&point.update)?;
        let mut allowed = h.parameters.clone();
        allowed.insert("beta".into());
        if !matches!(point.parameters.get("beta").and_then(Value::as_f64), Some(x) if x.is_finite() && x >= 0.0)
        {
            return Err("parameters.beta: expected nonnegative number".into());
        }
        bind(&update, &mut point.parameters, &mut allowed)?;
        let mut versions = BTreeMap::from([
            ("classical".into(), VERSION.into()),
            ("cmc-rs".into(), VERSION.into()),
            (format!("update.{}", point.update), update.version),
        ]);
        let mut observables = BTreeMap::new();
        for name in &point.observables {
            let (component, info) = self.observable_component(name)?;
            if observables.insert(name.clone(), info).is_some() {
                return Err(format!("observables: duplicate {name}"));
            }
            bind(&component, &mut point.parameters, &mut allowed)?;
            versions.insert(format!("observable.{name}"), component.version);
        }
        Self::validate_bindings(point, &allowed, &observables)?;
        Ok(BoundComponents {
            versions,
            observables,
        })
    }

    fn validate_bindings(
        point: &Point,
        allowed: &BTreeSet<String>,
        observables: &BTreeMap<String, Value>,
    ) -> Outcome<()> {
        for key in point.parameters.keys() {
            if !allowed.contains(key) {
                return Err(format!("parameters.{key}: unknown or unused"));
            }
        }
        for key in point.devices.keys() {
            if key != "update" && !observables.contains_key(key) {
                return Err(format!("devices.{key}: operation not requested"));
            }
        }
        Ok(())
    }

    fn validate_components(&self, h: &Hamiltonian, point: &Point) -> Outcome<()> {
        if let Some(u) = self.updates.get(&point.update) {
            (u.validate)(h, point)?;
        }
        for name in &point.observables {
            if let Some(o) = self.observables.get(name) {
                (o.validate)(h, point)?;
            }
        }
        Ok(())
    }

    fn prepare(&self, mut point: Point, remote: bool) -> Outcome<Prepared> {
        Self::validate_point(&point)?;
        let def: Definition = serde_json::from_value(point.definition.clone())
            .map_err(|e| format!("definition: {e}"))?;
        let h = Hamiltonian::compile(&def, &point.parameters)?;
        let BoundComponents {
            versions,
            observables,
        } = self.bind_components(&mut point, &h)?;
        self.validate_components(&h, &point)?;

        let mut operations = BTreeMap::new();
        let mut reasons = BTreeMap::new();
        let mut gpu = BTreeMap::new();
        for op in std::iter::once("update").chain(point.observables.iter().map(String::as_str)) {
            let request = point.devices.get(op).unwrap_or(&point.device);
            let kernel = if op == "update" {
                point.update.as_str()
            } else {
                op
            };
            let (implementation, reason, matrix) = device::select(&h, op, kernel, request, remote)
                .map_err(|e| format!("devices.{op}: {e}"))?;
            operations.insert(op.into(), implementation);
            reasons.insert(op.into(), reason);
            if let Some(matrix) = matrix {
                gpu.insert(op.into(), matrix);
            }
        }
        let mut counts = BTreeMap::new();
        for bond in &def.lattice.bonds {
            counts.insert(&bond.kind, 0usize);
        }
        for edge in &h.topology().edges {
            *counts.entry(&edge.kind).or_default() += 1;
        }
        let metadata = json!({"site_count":h.topology().sites.len(),"edge_count":h.topology().edges.len(),"bonds":counts,"topology":h.topology(),
            "boundary":def.lattice.periodic,"parameters":point.parameters,"independent_chains":true,"intra_chain_parallel":group_supported(&point.update),
            "counting":"one per surviving cell/template, ordered from/to, including loops and parallel bonds",
            "coefficients":h.parameters,"rng":"Xoshiro256PlusPlus seeded by Step.seed"});
        let plan = Plan {
            point,
            schema: SCHEMA.into(),
            versions,
            operations,
            reasons,
            metadata,
            observables,
        };
        Ok(Prepared { plan, h, gpu })
    }
}

fn bind(component: &Component, fields: &mut Fields, allowed: &mut BTreeSet<String>) -> Outcome<()> {
    for (key, spec) in &component.parameters {
        if !allowed.insert(key.clone()) {
            return Err(format!("parameters.{key}: conflicting bindings"));
        }
        if let Some(default) = &spec.default {
            fields.entry(key.clone()).or_insert_with(|| default.clone());
        }
        let value = fields
            .get(key)
            .ok_or_else(|| format!("parameters.{key}: required by {}", component.id))?;
        let x = value
            .as_f64()
            .ok_or_else(|| format!("parameters.{key}: expected number"))?;
        if !x.is_finite()
            || (spec.kind == "integer" && !(value.is_i64() || value.is_u64()))
            || spec.minimum.is_some_and(|min| x < min)
            || spec.maximum.is_some_and(|max| x > max)
        {
            return Err(format!(
                "parameters.{key}: invalid {} or outside bounds",
                spec.kind
            ));
        }
    }
    Ok(())
}

impl Model for ExtendedModel {
    fn measurement_parameter(&self, _point: &Point, name: &str, key: &str) -> bool {
        self.observables
            .get(name)
            .is_some_and(|o| o.component.parameters.contains_key(key))
    }

    fn declaration(&self) -> Value {
        let mut updates = BTreeMap::new();
        for component in [builtin("metropolis"), builtin("heat_bath")]
            .into_iter()
            .chain(self.updates.values().map(|u| u.component.clone()))
        {
            updates.insert(component.id.clone(), component);
        }
        let mut observables = BTreeMap::new();
        for name in ["energy", "magnetization"]
            .into_iter()
            .chain(self.observables.keys().map(String::as_str))
        {
            if let Ok((component, mut spec)) = self.observable_component(name) {
                spec["parameters"] = json!(component.parameters);
                observables.insert(name, spec);
            }
        }
        let group_updates: Vec<_> = ["metropolis", "heat_bath"]
            .into_iter()
            .filter(|id| group_supported(id))
            .collect();
        json!({"id":"classical", "version":VERSION, "schema":SCHEMA,
            "devices":["cpu","gpu","auto"],"independent_chains":true,"intra_chain_parallel":cfg!(feature = "mpi"),
            "group_updates":group_updates,
            "parameters":{"beta":parameter("float", "physical", "inverse_energy", Some(0.0), None),"passes":builtin("metropolis").parameters["passes"]},
            "couplings":{"source":"string references in definition.terms[].coefficient","kind":"float","unit":"energy","role":"physical"},
            "updates":updates,"observables":observables,
            "definition":{
                "lattice":{"shape":"usize[]","vectors":"f64[][]","basis":"f64[][]","periodic":"bool[]",
                    "bonds":[{"from":"usize","to":"usize","offset":"i32[]","kind":"string","directed":"bool"}]},
                "spins":"distinct finite scalar states, default [-1,1]",
                "terms":"array of variants, one or more per bond kind, additive",
                "variants":[{"type":"exchange","kind":"string","coefficient":"c","formula":"-c*s_from*s_to"},
                    {"type":"pair","kind":"string","coefficient":"c","table":"q by q, symmetric for undirected"},
                    {"type":"field","sites":"optional indices, empty means all","coefficient":"c","formula":"-c*s"},
                    {"type":"local","sites":"optional indices, empty means all","coefficient":"c","table":"q values"}],
                "coefficient":"number or physical parameter name, tables multiplied by c in spins order",
                "coefficient_parameter":parameter("float", "physical", "energy", None, None)},
            "capabilities":{"cpu":"all","gpu":["energy","magnetization"],
                "gpu_kernels":["CudaNative","VulkanGpu"],"precision":"f64","workers":1}})
    }
    fn plan(&self, point: Point) -> Outcome<Plan> {
        let id = point.id;
        self.prepare(point, false)
            .map(|p| p.plan)
            .map_err(|e| format!("point {id}: {e}"))
    }
    fn remote_plan(&self, point: Point) -> Outcome<Plan> {
        self.prepare(point, true).map(|p| p.plan)
    }
    fn open(&self, step: &Step<'_>, checkpoint: Option<&[u8]>) -> Outcome<Box<dyn State>> {
        let prepared = self.prepare(step.plan.point.clone(), false)?;
        if &prepared.plan != step.plan {
            return Err("classical plan or hardware changed, replan before opening".into());
        }
        sampling::open(self, prepared, step, checkpoint)
    }
}
