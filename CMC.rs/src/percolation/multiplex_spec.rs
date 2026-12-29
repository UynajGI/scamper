//! Versioned, self-contained inputs for two-layer and ordered multilayer cascades.

use super::multilayer::{MultilayerComponent, MultilayerError, MultilayerNetwork};
use super::{multiplex_from_edges, MultiplexCascadeMC, MultiplexError, Probability};
use crate::{Bond, BondType, CsrLattice};
use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params, Results};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde_json::{json, Value};

const PARAM: &str = "multiplex_cascade";
const SCHEMA: &str = "cmc.percolation.multiplex-cascade";
const VERSION: u64 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CascadeObservable {
    MutualFraction,
    MutualVertices,
    InitialVertices,
    Iterations,
}

impl CascadeObservable {
    pub(crate) const ALL: [Self; 4] = [
        Self::MutualFraction,
        Self::MutualVertices,
        Self::InitialVertices,
        Self::Iterations,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::MutualFraction => "MultiplexMutualFraction",
            Self::MutualVertices => "MultiplexMutualVertices",
            Self::InitialVertices => "MultiplexInitialVertices",
            Self::Iterations => "MultiplexCascadeIterations",
        }
    }
}

/// Reusable cascade input. The `multiplex_cascade` parameter contains the same
/// JSON object as the `percolation` results attribute. Version 1 uses ordered
/// undirected edge pairs on a shared dense domain, a boolean `initial_activity`
/// array, Bernoulli `survival`, and an ordered subset of adapter output names.
/// Each sweep starts from the same activity mask and draws once per vertex.
/// The run configuration supplies the seed separately.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiplexCascadeSpec {
    layer_a: Vec<(usize, usize)>,
    layer_b: Vec<(usize, usize)>,
    initial_activity: Vec<bool>,
    survival: Probability,
    observables: Vec<CascadeObservable>,
}

fn invalid(reason: impl std::fmt::Display) -> CarloError {
    CarloError::InvalidConfig {
        field: PARAM.into(),
        reason: reason.to_string(),
    }
}

fn known_fields(value: &Value, path: &str, allowed: &[&str]) -> Result<(), String> {
    let object = value
        .as_object()
        .ok_or_else(|| format!("expected object at {path}"))?;
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("unknown field {path}.{key}"));
        }
    }
    Ok(())
}

fn layer(value: &Value, name: &str, vertices: usize) -> Result<Vec<(usize, usize)>, String> {
    known_fields(value, name, &["vertices", "edges"])?;
    if value["vertices"].as_u64() != Some(vertices as u64) {
        return Err(format!(
            "{name} vertex count must equal initial_activity length {vertices}"
        ));
    }
    let edges: Vec<(usize, usize)> = serde_json::from_value(value["edges"].clone())
        .map_err(|error| format!("{name} edges: {error}"))?;
    for &(source, target) in &edges {
        if source >= vertices || target >= vertices {
            return Err(format!(
                "{name} edge ({source}, {target}) outside 0..{vertices}"
            ));
        }
    }
    Ok(edges)
}

fn activity(value: &Value) -> Result<Vec<bool>, String> {
    let mask: Vec<bool> = serde_json::from_value(value["initial_activity"].clone())
        .map_err(|error| format!("initial_activity: {error}"))?;
    if mask.is_empty() {
        return Err("expected nonempty initial_activity".into());
    }
    Ok(mask)
}

fn survival(value: &Value) -> Result<Probability, String> {
    Probability::new(
        value["survival"]
            .as_f64()
            .ok_or("expected numeric survival")?,
    )
    .map_err(|error| error.to_string())
}

fn observables(
    value: &Value,
    output_name: fn(CascadeObservable) -> &'static str,
) -> Result<Vec<CascadeObservable>, String> {
    let names = value["observables"]
        .as_array()
        .filter(|names| !names.is_empty())
        .ok_or("expected nonempty observables array")?;
    let mut selected = Vec::new();
    for name in names {
        let observable = CascadeObservable::ALL
            .into_iter()
            .find(|&item| name.as_str() == Some(output_name(item)))
            .ok_or_else(|| format!("unknown observable {name}"))?;
        if selected.contains(&observable) {
            return Err(format!("duplicate observable {name}"));
        }
        selected.push(observable);
    }
    Ok(selected)
}

impl MultiplexCascadeSpec {
    /// Decode the complete versioned document, including both vertex counts.
    pub fn from_json(value: &Value) -> Result<Self, CarloError> {
        if value["schema"] != SCHEMA {
            return Err(invalid("unknown multiplex cascade schema"));
        }
        if value["version"].as_u64() != Some(VERSION) {
            return Err(invalid("unsupported multiplex cascade version"));
        }
        known_fields(
            value,
            PARAM,
            &[
                "schema",
                "version",
                "layer_a",
                "layer_b",
                "initial_activity",
                "survival",
                "observables",
            ],
        )
        .map_err(invalid)?;
        let initial_activity = activity(value).map_err(invalid)?;
        let vertices = initial_activity.len();
        let layer_a = layer(&value["layer_a"], "layer_a", vertices).map_err(invalid)?;
        let layer_b = layer(&value["layer_b"], "layer_b", vertices).map_err(invalid)?;
        let survival = survival(value).map_err(invalid)?;
        let observables = observables(value, CascadeObservable::name).map_err(invalid)?;
        Ok(Self {
            layer_a,
            layer_b,
            initial_activity,
            survival,
            observables,
        })
    }

    /// Resolve the versioned parameter without drawing random numbers.
    pub fn from_params(params: &Params) -> Result<Self, CarloError> {
        let document = params
            .get::<String>(PARAM)
            .ok_or_else(|| invalid("missing cascade configuration"))?;
        Self::from_json(&super::replay_json::parse(&document).map_err(invalid)?)
    }

    /// Encode all inputs needed to rebuild this adapter.
    pub fn to_params(&self) -> Params {
        let mut params = Params::new();
        params.set(PARAM, self.provenance());
        params
    }

    /// Produce the replayable result attribute, preserving edge order and multiplicity.
    pub fn provenance(&self) -> Value {
        let vertices = self.initial_activity.len();
        json!({
            "schema": SCHEMA, "version": VERSION,
            "layer_a": {"vertices": vertices, "edges": self.layer_a},
            "layer_b": {"vertices": vertices, "edges": self.layer_b},
            "initial_activity": self.initial_activity, "survival": self.survival.get(),
            "observables": self.observables.iter().map(|item| item.name()).collect::<Vec<_>>()
        })
    }

    /// Attach the input to finalized results under the static spec's attribute key.
    pub fn stamp(&self, results: &mut Results) {
        results.set_attribute("percolation", self.provenance());
    }

    /// Build a fresh adapter with independent sweep state.
    pub fn build(&self) -> Result<MultiplexCascadeMC, MultiplexError> {
        let network = multiplex_from_edges(
            self.initial_activity.len(),
            self.layer_a.iter().copied(),
            self.layer_b.iter().copied(),
        )?;
        MultiplexCascadeMC::configured(
            network,
            self.survival,
            Some(self.initial_activity.clone()),
            self.observables.clone().into(),
        )
    }
}

impl FromParams for MultiplexCascadeMC {
    fn validate_params(params: &Params) -> Result<(), CarloError> {
        MultiplexCascadeSpec::from_params(params).map(|_| ())
    }

    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        MultiplexCascadeSpec::from_params(params)?
            .build()
            .map_err(invalid)
    }
}

const MULTILAYER_PARAM: &str = "multilayer_cascade";
const MULTILAYER_SCHEMA: &str = "cmc.percolation.multilayer-cascade";
const MULTILAYER_VERSION: u64 = 1;
const TIE_BREAK: &str = "smallest_vertex";
const CONTRACTION: &str = "sequential_largest_component_until_stable";

fn multilayer_invalid(reason: impl std::fmt::Display) -> CarloError {
    CarloError::InvalidConfig {
        field: MULTILAYER_PARAM.into(),
        reason: reason.to_string(),
    }
}

impl CascadeObservable {
    fn multilayer_name(self) -> &'static str {
        match self {
            Self::MutualFraction => "MultilayerMutualFraction",
            Self::MutualVertices => "MultilayerMutualVertices",
            Self::InitialVertices => "MultilayerInitialVertices",
            Self::Iterations => "MultilayerCascadeIterations",
        }
    }
}

/// Replayable `multilayer_cascade` input. `cascade_order` is a zero-based
/// permutation of the supplied layers. Each contraction retains the largest
/// induced component (ties go to the smallest vertex), passing its survivors
/// to the next layer until a complete round makes no change.
#[derive(Clone, Debug, PartialEq)]
pub struct MultilayerCascadeSpec {
    layers: Vec<Vec<(usize, usize)>>,
    cascade_order: Vec<usize>,
    initial_activity: Vec<bool>,
    survival: Probability,
    observables: Vec<CascadeObservable>,
}

impl MultilayerCascadeSpec {
    /// Validate the entire document before building CSR layers or sampling.
    pub fn from_json(value: &Value) -> Result<Self, CarloError> {
        known_fields(
            value,
            MULTILAYER_PARAM,
            &[
                "schema",
                "version",
                "layers",
                "cascade_order",
                "tie_break",
                "contraction",
                "initial_activity",
                "survival",
                "observables",
            ],
        )
        .map_err(multilayer_invalid)?;
        if value["schema"] != MULTILAYER_SCHEMA {
            return Err(multilayer_invalid("unknown multilayer cascade schema"));
        }
        if value["version"].as_u64() != Some(MULTILAYER_VERSION) {
            return Err(multilayer_invalid("unsupported multilayer cascade version"));
        }
        if value["tie_break"] != TIE_BREAK {
            return Err(multilayer_invalid("unsupported tie_break"));
        }
        if value["contraction"] != CONTRACTION {
            return Err(multilayer_invalid("unsupported contraction"));
        }
        let initial_activity = activity(value).map_err(multilayer_invalid)?;
        let layers = value["layers"]
            .as_array()
            .filter(|layers| layers.len() >= 2)
            .ok_or_else(|| multilayer_invalid("expected at least two layers"))?;
        let cascade_order: Vec<usize> = serde_json::from_value(value["cascade_order"].clone())
            .map_err(|error| multilayer_invalid(format!("cascade_order: {error}")))?;
        let mut seen = vec![false; layers.len()];
        if cascade_order.len() != layers.len()
            || cascade_order
                .iter()
                .any(|&index| index >= layers.len() || std::mem::replace(&mut seen[index], true))
        {
            return Err(multilayer_invalid(
                "cascade_order must be a permutation of layer indices",
            ));
        }
        let layers = layers
            .iter()
            .enumerate()
            .map(|(i, value)| layer(value, &format!("layers[{i}]"), initial_activity.len()))
            .collect::<Result<_, _>>()
            .map_err(multilayer_invalid)?;
        Ok(Self {
            layers,
            cascade_order,
            initial_activity,
            survival: survival(value).map_err(multilayer_invalid)?,
            observables: observables(value, CascadeObservable::multilayer_name)
                .map_err(multilayer_invalid)?,
        })
    }

    /// Decode the same JSON document used for result provenance.
    pub fn from_params(params: &Params) -> Result<Self, CarloError> {
        let document = params
            .get::<String>(MULTILAYER_PARAM)
            .ok_or_else(|| multilayer_invalid("missing cascade configuration"))?;
        Self::from_json(&super::replay_json::parse(&document).map_err(multilayer_invalid)?)
    }

    /// Encode all model inputs. The run configuration supplies the seed.
    pub fn to_params(&self) -> Params {
        let mut params = Params::new();
        params.set(MULTILAYER_PARAM, self.provenance());
        params
    }

    /// Preserve input layer and edge order separately from execution order.
    pub fn provenance(&self) -> Value {
        let layers = self
            .layers
            .iter()
            .map(|edges| json!({"vertices": self.initial_activity.len(), "edges": edges}))
            .collect::<Vec<_>>();
        json!({
            "schema": MULTILAYER_SCHEMA, "version": MULTILAYER_VERSION,
            "layers": layers, "cascade_order": self.cascade_order,
            "tie_break": TIE_BREAK, "contraction": CONTRACTION,
            "initial_activity": self.initial_activity, "survival": self.survival.get(),
            "observables": self.observables.iter().map(|item| item.multilayer_name()).collect::<Vec<_>>()
        })
    }

    /// Attach the complete replay document to finalized results.
    pub fn stamp(&self, results: &mut Results) {
        results.set_attribute("percolation", self.provenance());
    }

    /// Build a fresh network in contraction order.
    pub fn build(&self) -> Result<MultilayerCascadeMC, MultilayerError> {
        let layers = self
            .cascade_order
            .iter()
            .map(|&index| {
                let bonds = self.layers[index]
                    .iter()
                    .map(|&(a, b)| Bond::new(a.min(b), a.max(b), BondType::Generic, 1.0))
                    .collect::<Vec<_>>();
                CsrLattice::try_from_edges(self.initial_activity.len(), bonds).map_err(|reason| {
                    MultilayerError::InvalidLayer {
                        layer: index,
                        reason,
                    }
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(MultilayerCascadeMC {
            network: MultilayerNetwork::new(layers)?,
            initial_activity: self.initial_activity.clone(),
            survival: self.survival,
            observables: self.observables.clone(),
            last: None,
        })
    }
}

/// Independent masked realizations of an ordered multilayer cascade.
#[derive(Debug)]
pub struct MultilayerCascadeMC {
    network: MultilayerNetwork,
    initial_activity: Vec<bool>,
    survival: Probability,
    observables: Vec<CascadeObservable>,
    last: Option<MultilayerComponent>,
}

impl MultilayerCascadeMC {
    /// Layers in execution order.
    pub fn network(&self) -> &MultilayerNetwork {
        &self.network
    }

    /// Last completed sweep, including the final membership mask.
    pub fn last_component(&self) -> Option<&MultilayerComponent> {
        self.last.as_ref()
    }
}

impl MonteCarlo for MultilayerCascadeMC {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.last = Some(
            self.network
                .realize_from(
                    &self.initial_activity,
                    self.survival.get(),
                    &mut ctx.rng,
                    |_| {},
                )
                .expect("spec validated the shared vertex domain and survival probability"),
        );
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let Some(component) = &self.last else {
            return;
        };
        for &observable in &self.observables {
            let value = match observable {
                CascadeObservable::MutualFraction => component.fraction(),
                CascadeObservable::MutualVertices => component.active_vertices() as f64,
                CascadeObservable::InitialVertices => component.initial_vertices() as f64,
                CascadeObservable::Iterations => component.iterations() as f64,
            };
            ctx.measure(observable.multilayer_name(), value);
        }
    }

    fn name(&self) -> &'static str {
        "MultilayerCascade"
    }
}

impl FromParams for MultilayerCascadeMC {
    fn validate_params(params: &Params) -> Result<(), CarloError> {
        MultilayerCascadeSpec::from_params(params).map(|_| ())
    }

    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        MultilayerCascadeSpec::from_params(params)?
            .build()
            .map_err(multilayer_invalid)
    }
}
