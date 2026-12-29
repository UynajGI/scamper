//! Validated parameter scans with zero-based chain and replica coordinates.

use super::{TaskInfo, TaskMaker};
use crate::{CarloError, RngStreamKey};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Text(String),
}

impl Value {
    fn normalize(self, field: &str) -> Result<Self, CarloError> {
        match self {
            Self::Float(x) if !x.is_finite() => Err(invalid(field, "non-finite value")),
            Self::Float(0.0) => Ok(Self::Float(0.0)),
            other => Ok(other),
        }
    }

    fn encode(&self) -> (u8, String) {
        match self {
            Self::Int(x) => (0, x.to_string()),
            Self::Float(x) => (1, x.to_string()),
            Self::Bool(x) => (2, x.to_string()),
            Self::Text(x) => (3, x.clone()),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Parameter {
    pub value: Value,
    pub unit: String,
}

pub type Parameters = BTreeMap<String, Parameter>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub sweeps: u64,
    pub thermalization: u64,
    pub binsize: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GridTask {
    pub params: Arc<Parameters>,
    pub solver: String,
    pub task_id: u64,
    pub chain: u64,
    pub replica: u64,
    pub base_seed: u64,
    pub budget: Budget,
}

impl GridTask {
    pub fn stream_key(&self) -> RngStreamKey {
        RngStreamKey::new(self.base_seed)
            .with_task(self.task_id)
            .with_chain(self.chain)
            .with_replica(self.replica)
    }

    pub fn task_info(&self) -> Result<TaskInfo, CarloError> {
        let mut maker = TaskMaker::new();
        maker
            .set("sweeps", &self.budget.sweeps.to_string())
            .set("thermalization", &self.budget.thermalization.to_string())
            .set("binsize", &self.budget.binsize.to_string());
        for (key, param) in self.params.iter() {
            maker.set(key, &param.value.encode().1);
        }
        maker.task()?;
        let task = maker.make_tasks().remove(0);
        let name = format!(
            "task{:016x}_c{}_r{}",
            self.task_id, self.chain, self.replica
        );
        TaskInfo::new(&name, task.params().clone())
    }
}

fn invalid(field: &str, reason: &str) -> CarloError {
    CarloError::InvalidConfig {
        field: field.into(),
        reason: reason.into(),
    }
}

// FNV-1a v1 over length-prefixed fields in key order. Never include execution metadata.
fn identity(solver: &str, params: &Parameters) -> u64 {
    let mut hash = 0xcbf29ce484222325_u64;
    let mut field = |bytes: &[u8]| {
        for b in (bytes.len() as u64).to_le_bytes().iter().chain(bytes) {
            hash = (hash ^ u64::from(*b)).wrapping_mul(0x100000001b3);
        }
    };
    field(b"carlo.grid.v1");
    field(solver.as_bytes());
    for (name, param) in params {
        field(name.as_bytes());
        field(param.unit.as_bytes());
        let (tag, value) = param.value.encode();
        field(&[tag]);
        field(value.as_bytes());
    }
    hash
}

struct Axis {
    name: String,
    unit: String,
    values: Vec<Value>,
}

type Compute = Box<dyn Fn(&Parameters) -> Result<Value, String> + Send + Sync>;
type Constraint = Box<dyn Fn(&Parameters) -> bool + Send + Sync>;

pub struct TaskGrid {
    solver: String,
    base_seed: u64,
    chains: usize,
    replicas: usize,
    budget: Budget,
    axes: Vec<Axis>,
    derived: Vec<(String, String, Compute)>,
    constraints: Vec<Constraint>,
}

impl TaskGrid {
    pub fn new(
        solver: &str,
        base_seed: u64,
        chains: usize,
        replicas: usize,
        budget: Budget,
    ) -> Self {
        Self {
            solver: solver.into(),
            base_seed,
            chains,
            replicas,
            budget,
            axes: Vec::new(),
            derived: Vec::new(),
            constraints: Vec::new(),
        }
    }

    fn check_field(&self, name: &str, unit: &str) -> Result<(), CarloError> {
        if name.is_empty() || name.trim() != name || unit.trim() != unit {
            return Err(invalid(name, "invalid parameter name or unit"));
        }
        if matches!(
            name,
            "sweeps"
                | "thermalization"
                | "binsize"
                | "solver"
                | "task_id"
                | "chain"
                | "replica"
                | "base_seed"
        ) || self.axes.iter().any(|a| a.name == name)
            || self.derived.iter().any(|(key, _, _)| key == name)
        {
            return Err(invalid(name, "duplicate or reserved parameter"));
        }
        Ok(())
    }

    pub fn axis(
        &mut self,
        name: &str,
        unit: &str,
        values: impl IntoIterator<Item = Value>,
    ) -> Result<(), CarloError> {
        self.check_field(name, unit)?;
        let mut seen = HashSet::new();
        let mut axis = Vec::new();
        for value in values {
            let value = value.normalize(name)?;
            if let Some(first) = axis.first() {
                if std::mem::discriminant(first) != std::mem::discriminant(&value) {
                    return Err(invalid(name, "mixed axis types"));
                }
            }
            if !seen.insert(value.encode()) {
                return Err(invalid(name, "duplicate axis value"));
            }
            axis.push(value);
        }
        if axis.is_empty() {
            return Err(invalid(name, "empty axis"));
        }
        self.axes.push(Axis {
            name: name.into(),
            unit: unit.into(),
            values: axis,
        });
        Ok(())
    }

    pub fn fixed(&mut self, name: &str, unit: &str, value: Value) -> Result<(), CarloError> {
        self.axis(name, unit, [value])
    }

    /// Evaluated in declaration order after all axes. Return an error for missing dependencies.
    pub fn derived(
        &mut self,
        name: &str,
        unit: &str,
        compute: impl Fn(&Parameters) -> Result<Value, String> + Send + Sync + 'static,
    ) -> Result<(), CarloError> {
        self.check_field(name, unit)?;
        self.derived
            .push((name.into(), unit.into(), Box::new(compute)));
        Ok(())
    }

    pub fn constrain(&mut self, keep: impl Fn(&Parameters) -> bool + Send + Sync + 'static) {
        self.constraints.push(Box::new(keep));
    }

    fn parameters(&self, mut index: usize) -> Parameters {
        let mut params = Parameters::new();
        for axis in self.axes.iter().rev() {
            let n = axis.values.len();
            params.insert(
                axis.name.clone(),
                Parameter {
                    value: axis.values[index % n].clone(),
                    unit: axis.unit.clone(),
                },
            );
            index /= n;
        }
        params
    }

    /// Preflight all combinations before exposing any task. Only accepted coordinates,
    /// IDs and computed values are retained, independent of chain and replica counts.
    pub fn plan(&self) -> Result<TaskPlan<'_>, CarloError> {
        if self.solver.is_empty() || self.solver.trim() != self.solver {
            return Err(invalid("solver", "expected a nonempty solver ID"));
        }
        for (field, zero) in [
            ("chains", self.chains == 0),
            ("replicas", self.replicas == 0),
            ("sweeps", self.budget.sweeps == 0),
            ("binsize", self.budget.binsize == 0),
        ] {
            if zero {
                return Err(invalid(field, "must be positive"));
            }
        }
        self.budget
            .sweeps
            .checked_add(self.budget.thermalization)
            .ok_or_else(|| invalid("sweeps", "total sweeps overflow"))?;
        let overflow = || invalid("grid", "task count overflow");
        let copies = self
            .chains
            .checked_mul(self.replicas)
            .ok_or_else(overflow)?;
        let count = self
            .axes
            .iter()
            .try_fold(1usize, |n, a| n.checked_mul(a.values.len()))
            .ok_or_else(overflow)?;
        count.checked_mul(copies).ok_or_else(overflow)?;
        let mut plan = TaskPlan {
            grid: self,
            points: Vec::new(),
            computed: Vec::new(),
        };
        let mut ids = HashSet::new();
        let mut types = vec![None; self.derived.len()];
        for index in 0..count {
            let mut params = self.parameters(index);
            for ((name, unit, compute), kind) in self.derived.iter().zip(&mut types) {
                let path = format!("grid[{index}].{name}");
                let value = compute(&params)
                    .map_err(|e| invalid(&path, &e))?
                    .normalize(&path)?;
                let tag = std::mem::discriminant(&value);
                if *kind.get_or_insert(tag) != tag {
                    return Err(invalid(&path, "inconsistent derived type"));
                }
                params.insert(
                    name.clone(),
                    Parameter {
                        value,
                        unit: unit.clone(),
                    },
                );
            }
            if self.constraints.iter().all(|keep| keep(&params)) {
                let id = identity(&self.solver, &params);
                if !ids.insert(id) {
                    return Err(invalid(
                        &format!("grid[{index}].task_id"),
                        "duplicate task identity",
                    ));
                }
                plan.points.push((index, id));
                for (name, _, _) in &self.derived {
                    plan.computed.push(params[name].value.clone());
                }
            }
        }
        Ok(plan)
    }
}

pub struct TaskPlan<'a> {
    grid: &'a TaskGrid,
    points: Vec<(usize, u64)>,
    computed: Vec<Value>,
}

impl TaskPlan<'_> {
    pub fn len(&self) -> usize {
        self.points.len() * self.grid.chains * self.grid.replicas
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    pub fn preview(&self, limit: usize) -> Vec<GridTask> {
        self.iter().take(limit).collect()
    }

    pub fn iter(&self) -> impl Iterator<Item = GridTask> + '_ {
        let grid = self.grid;
        let computed = &self.computed;
        self.points
            .iter()
            .enumerate()
            .flat_map(move |(i, &(index, task_id))| {
                let mut params = grid.parameters(index);
                let start = i * grid.derived.len();
                for ((name, unit, _), value) in grid.derived.iter().zip(&computed[start..]) {
                    params.insert(
                        name.clone(),
                        Parameter {
                            value: value.clone(),
                            unit: unit.clone(),
                        },
                    );
                }
                let params = Arc::new(params);
                (0..grid.chains * grid.replicas).map(move |offset| GridTask {
                    params: Arc::clone(&params),
                    solver: grid.solver.clone(),
                    task_id,
                    chain: (offset / grid.replicas) as u64,
                    replica: (offset % grid.replicas) as u64,
                    base_seed: grid.base_seed,
                    budget: grid.budget,
                })
            })
    }
}
