use super::{Component, Implementation, Model, Outcome, Parameter, Plan, Point, State, Step};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

mod builder;
mod native;
pub use builder::ModelBuilder;
pub use native::{native_model, NativeState};

#[derive(Default)]
pub struct Registry {
    models: BTreeMap<String, Box<dyn Model>>,
}

impl Registry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, id: &str, model: impl Model + 'static) -> Outcome<()> {
        if id.trim().is_empty() || self.models.contains_key(id) {
            return Err(format!("empty or duplicate model id {id:?}"));
        }
        self.models.insert(id.to_owned(), Box::new(model));
        Ok(())
    }

    pub fn declaration(&self) -> Value {
        let models: BTreeMap<_, _> = self
            .models
            .iter()
            .map(|(id, model)| (id, model.declaration()))
            .collect();
        json!({"models": models})
    }

    pub(super) fn model(&self, id: &str) -> Outcome<&dyn Model> {
        self.models
            .get(id)
            .map(Box::as_ref)
            .ok_or_else(|| format!("unknown model {id:?}"))
    }

    pub fn plan(&self, point: Point) -> Outcome<Plan> {
        let context = format!(
            "point {} model {:?} update {:?}",
            point.id, point.model, point.update
        );
        self.prepare(point, false)
            .map_err(|e| format!("{context}: {e}"))
    }

    pub fn remote_plan(&self, point: Point) -> Outcome<Plan> {
        self.prepare(point, true)
    }

    fn prepare(&self, point: Point, remote: bool) -> Outcome<Plan> {
        validate_request(&point)?;
        let model = self.model(&point.model)?;
        let plan = if remote {
            model.remote_plan(point.clone())?
        } else {
            model.plan(point.clone())?
        };
        // Models may supply defaults, but cannot rewrite the request.
        if model.requested_definition(&plan)? != point.definition {
            return Err("model changed the requested definition".into());
        }
        let mut expected = point;
        expected.definition = plan.point.definition.clone();
        for (key, value) in &plan.point.parameters {
            expected
                .parameters
                .entry(key.clone())
                .or_insert_with(|| value.clone());
        }
        if plan.point != expected {
            return Err("model changed the requested point".into());
        }
        validate_labels(&plan.point)?;
        validate_operations(&plan)?;
        Ok(plan)
    }

    pub fn open(&self, step: &Step<'_>, checkpoint: Option<&[u8]>) -> Outcome<Box<dyn State>> {
        let point = &step.plan.point;
        validate_request(point)?;
        validate_step(step, checkpoint)?;
        validate_operations(step.plan)?;
        self.model(&point.model)?.open(step, checkpoint)
    }
}

fn validate_labels(point: &Point) -> Outcome<()> {
    for key in point.labels.keys() {
        if point.parameters.contains_key(key) {
            return Err(format!("labels.{key} conflicts with parameters.{key}"));
        }
    }
    Ok(())
}

fn schedule_end(point: &Point) -> Outcome<u64> {
    if point.interval == 0 || point.chains == 0 || point.target == 0 {
        return Err("interval, chains and target must be positive".into());
    }
    point
        .target
        .checked_mul(point.interval)
        .and_then(|n| n.checked_add(point.thermalization))
        .ok_or_else(|| "thermalization + target * interval overflows".into())
}

fn validate_step(step: &Step<'_>, checkpoint: Option<&[u8]>) -> Outcome<()> {
    let point = &step.plan.point;
    if step.chain >= point.chains || step.sweep > schedule_end(point)? {
        return Err("chain or sweep outside the planned schedule".into());
    }
    if step.sweep != 0 && checkpoint.is_none() {
        return Err("nonzero sweep requires a checkpoint".into());
    }
    Ok(())
}

fn validate_request(point: &Point) -> Outcome<()> {
    if point.update.trim().is_empty() {
        return Err("missing update".into());
    }
    schedule_end(point)?;
    validate_labels(point)?;
    if point.observables.is_empty() {
        return Err("observables must be nonempty".into());
    }
    let mut keys = BTreeSet::from(["update"]);
    for name in &point.observables {
        if name.trim().is_empty() || !keys.insert(name.as_str()) {
            return Err(format!("empty, reserved or duplicate observable {name:?}"));
        }
    }
    if !matches!(point.device.as_str(), "auto" | "cpu" | "gpu") {
        return Err(format!("unknown device {:?}", point.device));
    }
    for (key, device) in &point.devices {
        if !keys.contains(key.as_str()) || !matches!(device.as_str(), "auto" | "cpu" | "gpu") {
            return Err(format!(
                "invalid operation or device devices.{key}={device:?}"
            ));
        }
    }
    Ok(())
}

fn requested<'a>(point: &'a Point, key: &str) -> &'a str {
    point.devices.get(key).unwrap_or(&point.device)
}

fn validate_implementation(implementation: &Implementation) -> Outcome<()> {
    if !matches!(implementation.device.as_str(), "cpu" | "gpu")
        || implementation.name.trim().is_empty()
        || implementation.precision.trim().is_empty()
        || implementation.workers == 0
    {
        return Err(format!("invalid implementation {implementation:?}"));
    }
    Ok(())
}

fn validate_operations(plan: &Plan) -> Outcome<()> {
    let point = &plan.point;
    if plan.schema.trim().is_empty()
        || plan.versions.is_empty()
        || plan
            .versions
            .iter()
            .any(|(id, version)| id.trim().is_empty() || version.trim().is_empty())
    {
        return Err("missing state schema or component versions".into());
    }
    if plan.observables.len() != point.observables.len()
        || point
            .observables
            .iter()
            .any(|name| !plan.observables.contains_key(name))
    {
        return Err("observable definitions do not match the request".into());
    }
    for key in std::iter::once("update").chain(point.observables.iter().map(String::as_str)) {
        let implementation = plan
            .operations
            .get(key)
            .ok_or_else(|| format!("missing implementation for {key}"))?;
        validate_implementation(implementation).map_err(|e| format!("{key}: {e}"))?;
        let device = requested(point, key);
        if device != "auto" && device != implementation.device {
            return Err(format!(
                "devices.{key} requires {device}, got {}",
                implementation.device
            ));
        }
    }
    if plan.operations.len() != point.observables.len() + 1 {
        return Err("plan contains unrequested operations".into());
    }
    Ok(())
}

fn validate_value(spec: &Parameter, value: &Value) -> Outcome<()> {
    let valid = match spec.kind.as_str() {
        "number" => value.as_f64().is_some_and(f64::is_finite),
        "integer" => value.is_i64() || value.is_u64(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        _ => false,
    };
    if !valid {
        return Err(format!("expected {}, got {value}", spec.kind));
    }
    // Compare JSON integers exactly even above the consecutive integer range of f64.
    let outside = if let Some(n) = value
        .as_i64()
        .map(i128::from)
        .or_else(|| value.as_u64().map(i128::from))
    {
        spec.minimum.is_some_and(|min| n < min.ceil() as i128)
            || spec.maximum.is_some_and(|max| n > max.floor() as i128)
    } else if let Some(n) = value.as_f64() {
        spec.minimum.is_some_and(|min| n < min) || spec.maximum.is_some_and(|max| n > max)
    } else {
        false
    };
    if outside {
        return Err(format!(
            "{value} outside bounds {:?}..={:?}",
            spec.minimum, spec.maximum
        ));
    }
    Ok(())
}

fn validate_component(component: &Component) -> Outcome<()> {
    if component.id.trim().is_empty() || component.version.trim().is_empty() {
        return Err("component id and version must be nonempty".into());
    }
    for (name, spec) in &component.parameters {
        let numeric = matches!(spec.kind.as_str(), "number" | "integer");
        if name.trim().is_empty()
            || !matches!(spec.role.as_str(), "physical" | "algorithm")
            || !(numeric || matches!(spec.kind.as_str(), "string" | "boolean"))
            || [spec.minimum, spec.maximum]
                .into_iter()
                .flatten()
                .any(|v| !numeric || !v.is_finite())
            || matches!((spec.minimum, spec.maximum), (Some(a), Some(b)) if a > b)
        {
            return Err(format!(
                "{}.parameters.{name}: invalid declaration {spec:?}",
                component.id
            ));
        }
        if let Some(value) = &spec.default {
            validate_value(spec, value)
                .map_err(|e| format!("{}.parameters.{name}.default: {e}", component.id))?;
        }
    }
    Ok(())
}

/// Resolve only active components. Labels never supply or override parameter values.
/// No defaults are committed until the entire point has passed validation.
pub fn resolve_parameters(point: &mut Point, components: &[&Component]) -> Outcome<()> {
    let mut specs = BTreeMap::new();
    for component in components {
        validate_component(component)?;
        for (key, spec) in &component.parameters {
            if specs.insert(key, spec).is_some() {
                return Err(format!("point {}: duplicate parameter {key}", point.id));
            }
        }
    }
    for key in point.parameters.keys() {
        if !specs.contains_key(key) {
            return Err(format!("point {}: unknown axis parameters.{key}", point.id));
        }
    }
    let mut defaults = Vec::new();
    for (key, spec) in specs {
        if point.labels.contains_key(key) {
            return Err(format!(
                "point {}: labels.{key} conflicts with parameters.{key}",
                point.id
            ));
        }
        if let Some(value) = point.parameters.get(key) {
            validate_value(spec, value)
                .map_err(|e| format!("point {} parameters.{key}: {e}", point.id))?;
        } else if let Some(value) = &spec.default {
            defaults.push((key.clone(), value.clone()));
        } else {
            return Err(format!("point {}: missing parameters.{key}", point.id));
        }
    }
    point.parameters.extend(defaults);
    Ok(())
}
