use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

mod application;
pub use application::{application, cli, request};
mod registry;
mod runtime;
#[cfg(feature = "mpi")]
pub use mpi::{self, topology::SimpleCommunicator, traits};
pub use registry::*;
pub use runtime::*;

pub type Outcome<T> = Result<T, String>;
pub type Fields = BTreeMap<String, Value>;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Parameter {
    pub kind: String,
    pub unit: String,
    pub role: String,
    pub minimum: Option<f64>,
    pub maximum: Option<f64>,
    pub default: Option<Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Component {
    pub id: String,
    pub version: String,
    pub parameters: BTreeMap<String, Parameter>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Point {
    pub id: u64,
    pub model: String,
    pub update: String,
    pub observables: Vec<String>,
    pub parameters: Fields,
    pub definition: Value,
    #[serde(default)]
    pub labels: Fields,
    pub seed: u64,
    pub thermalization: u64,
    pub target: u64,
    pub interval: u64,
    pub chains: usize,
    pub device: String,
    #[serde(default)]
    pub devices: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Implementation {
    pub name: String,
    pub device: String,
    pub precision: String,
    pub workers: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Plan {
    pub point: Point,
    pub schema: String,
    pub versions: BTreeMap<String, String>,
    pub operations: BTreeMap<String, Implementation>,
    pub reasons: BTreeMap<String, String>,
    pub metadata: Value,
    pub observables: BTreeMap<String, Value>,
}

pub struct Step<'a> {
    pub plan: &'a Plan,
    pub chain: usize,
    pub sweep: u64,
    pub seed: u64,
}

pub trait State: Send {
    fn update(&mut self, step: &Step<'_>) -> Outcome<()>;
    fn measure(&mut self, step: &Step<'_>, name: &str) -> Outcome<Value>;
    fn checkpoint(&self) -> Outcome<Vec<u8>>;

    /// Opt in only when this state implements cooperative MPI updates.
    fn supports_group(&self) -> bool {
        false
    }

    /// Collective on the chain communicator. All members must participate and
    /// finish matching internal collectives even on error. Rank zero alone
    /// measures and checkpoints, and its checkpoint must reopen on every rank.
    #[cfg(feature = "mpi")]
    fn update_group(&mut self, _step: &Step<'_>, _comm: &SimpleCommunicator) -> Outcome<()> {
        Err("cooperative MPI update is unsupported".into())
    }
}

pub trait Model: Send + Sync {
    fn declaration(&self) -> Value;
    fn plan(&self, point: Point) -> Outcome<Plan>;

    fn remote_plan(&self, point: Point) -> Outcome<Plan> {
        self.plan(point)
    }

    fn requested_definition(&self, plan: &Plan) -> Outcome<Value> {
        Ok(plan.point.definition.clone())
    }

    fn measurement_parameter(&self, _point: &Point, _name: &str, _key: &str) -> bool {
        false
    }

    fn open(&self, step: &Step<'_>, checkpoint: Option<&[u8]>) -> Outcome<Box<dyn State>>;
}
