use super::{Chain, SseTfim};
use carlo_rs::extension::{
    native_model, Component, Implementation, Outcome, Parameter, Point, Registry,
};
use carlo_rs::Params;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::LazyLock;

fn parameter(
    kind: &str,
    unit: &str,
    role: &str,
    minimum: Option<f64>,
    default: Value,
) -> Parameter {
    Parameter {
        kind: kind.into(),
        unit: unit.into(),
        role: role.into(),
        minimum,
        maximum: None,
        default: Some(default),
    }
}

pub(super) static PARAMETERS: LazyLock<BTreeMap<&str, Parameter>> = LazyLock::new(|| {
    BTreeMap::from([
        (
            "L",
            parameter("integer", "sites", "physical", Some(1.), json!(4)),
        ),
        (
            "J",
            parameter("number", "energy", "physical", None, json!(1.0)),
        ),
        (
            "beta",
            parameter("number", "inverse_energy", "physical", Some(0.), json!(0.5)),
        ),
        (
            "h",
            parameter("number", "energy", "physical", None, json!(0.0)),
        ),
        (
            "slices",
            parameter("integer", "slots", "algorithm", Some(1.), json!(64)),
        ),
    ])
});

fn component(id: &str, keys: &[&str]) -> Component {
    Component {
        id: id.into(),
        version: env!("CARGO_PKG_VERSION").into(),
        parameters: keys
            .iter()
            .map(|&k| (k.to_owned(), PARAMETERS[k].clone()))
            .collect(),
    }
}

fn params(point: &Point) -> Outcome<Params> {
    let mut native = Params::new();
    for (key, value) in &point.parameters {
        if PARAMETERS[key.as_str()].kind == "integer" {
            let value = value
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| format!("parameters.{key}: expected usize"))?;
            native.set(key, value);
        } else {
            let number = value
                .as_f64()
                .ok_or_else(|| format!("parameters.{key}: expected float"))?;
            native.set(key, number);
        }
    }
    native.set("pbc", true);
    if point.model == "cmc" {
        native.set("lattice_type", "chain");
        native.set("initial_state", "cold");
    } else {
        native.set("topology", "chain");
    }
    Ok(native)
}

fn cpu(name: &str, precision: &str) -> Implementation {
    Implementation {
        name: name.into(),
        device: "cpu".into(),
        precision: precision.into(),
        workers: 1,
    }
}

pub(crate) fn register(registry: &mut Registry) -> Outcome<()> {
    let energy = json!({"unit":"J","normalization":"total","shape":[]});
    let mut cmc = native_model::<Chain>(
        component("cmc", &["L", "J", "beta"]),
        component("heat_bath", &[]),
        "ising-ring/heat-bath/v1",
        params,
    )?;
    cmc.register_observable(
        component("energy", &[]),
        energy.clone(),
        cpu("ising.energy", "f64"),
        |_| Ok(()),
        |s, _| Ok(json!(s.model().system.energy)),
    )?;
    cmc.register_observable(
        component("magnetization", &[]),
        json!({"unit":"spin","normalization":"total","shape":[]}),
        cpu("ising.magnetization", "f64"),
        |_| Ok(()),
        |s, _| Ok(json!(s.model().system.spins.iter().sum::<f64>())),
    )?;
    registry.register("cmc", cmc)?;
    let mut sse = native_model::<SseTfim>(
        component("sse", &["L", "J", "beta", "h"]),
        component("sse", &["slices"]),
        "tfim-ring/sse/v1",
        params,
    )?;
    sse.register_observable(
        component("energy", &[]),
        energy,
        cpu("tfim.energy", "f64"),
        |_| Ok(()),
        |s, _| Ok(json!(s.model().sampler().energy())),
    )?;
    sse.register_observable(
        component("order", &[]),
        json!({"unit":"vertices","normalization":"total","shape":[]}),
        cpu("tfim.order", "usize"),
        |_| Ok(()),
        |s, _| Ok(json!(s.model().sampler().order())),
    )?;
    registry.register("sse", sse)
}
