//! Single-use CPU graphs. Submission order is a topological order; nodes at
//! the same dependency depth share one [`ComputeContext::map_indexed`] call.

use std::collections::HashSet;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Mutex;
use std::time::Instant;

use serde::Serialize;

use super::{ComputeContext, ComputeError, ExecutionPlan};

/// Zero-based submission index, local to one graph.
pub type NodeId = usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeStatus {
    Succeeded,
    Failed,
    /// First unsuccessful direct input in the declared dependency order.
    Blocked {
        dependency: NodeId,
    },
}

#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct NodeStats {
    pub id: NodeId,
    pub name: String,
    pub dependencies: Vec<NodeId>,
    pub status: NodeStatus,
    /// Elapsed time inside the callback, excluding scheduling and input lookup.
    /// Blocked callbacks are never invoked and have zero wall time.
    pub wall_ns: u128,
}

/// Serializable without any serialization bound on the node outputs.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct GraphStats {
    pub execution: ExecutionPlan,
    /// End-to-end elapsed time, including scheduling. Parallel node times
    /// overlap and should not be added to estimate this duration.
    pub total_wall_ns: u128,
    pub succeeded: usize,
    pub failed: usize,
    pub blocked: usize,
    pub nodes: Vec<NodeStats>,
}

/// `results[id]` and `stats.nodes[id]` describe the same submission. Errors
/// returned by callbacks are retained; blocked nodes get an execution error.
#[derive(Debug)]
pub struct GraphReport<T> {
    pub results: Vec<Result<T, ComputeError>>,
    pub stats: GraphStats,
}

type Operation<'a, T> = dyn FnOnce(&ComputeContext, &[&T]) -> Result<T, ComputeError> + Send + 'a;

struct Node<'a, T> {
    id: NodeId,
    name: String,
    dependencies: Vec<NodeId>,
    operation: Box<Operation<'a, T>>,
}

// map_indexed shares its callback across workers. Each index owns a separate
// slot so a worker can move out a Send-only FnOnce before running user code.
type Slot<'a, T> = Mutex<Option<Node<'a, T>>>;

/// A graph of operations with a common output type. Use an enum for mixed
/// output kinds. Captures may borrow caller data until the graph is consumed.
pub struct ComputeGraph<'a, T> {
    names: HashSet<String>,
    depths: Vec<usize>,
    levels: Vec<Vec<Slot<'a, T>>>,
}

impl<T> Default for ComputeGraph<'_, T> {
    fn default() -> Self {
        Self {
            names: HashSet::new(),
            depths: Vec::new(),
            levels: Vec::new(),
        }
    }
}

impl<'a, T> ComputeGraph<'a, T> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a unique, nonempty name with no surrounding whitespace. Inputs
    /// borrow earlier outputs in exactly the order listed in `dependencies`.
    /// Requiring earlier IDs rules out self-edges, forward edges and cycles.
    /// The callback can use `ctx.execute` or a captured prepared operator.
    pub fn add_node(
        &mut self,
        name: &str,
        dependencies: &[NodeId],
        operation: impl FnOnce(&ComputeContext, &[&T]) -> Result<T, ComputeError> + Send + 'a,
    ) -> Result<NodeId, ComputeError> {
        if name.is_empty() || name.trim() != name {
            return Err(ComputeError::InvalidInput("invalid graph node name"));
        }
        let mut seen = HashSet::new();
        let mut depth = 0;
        for &id in dependencies {
            let Some(&parent_depth) = self.depths.get(id) else {
                return Err(ComputeError::InvalidInput(
                    "graph dependency must reference an earlier node",
                ));
            };
            if !seen.insert(id) {
                return Err(ComputeError::InvalidInput("duplicate graph dependency"));
            }
            depth = depth.max(parent_depth + 1);
        }
        if !self.names.insert(name.to_owned()) {
            return Err(ComputeError::InvalidInput("duplicate graph node name"));
        }

        let id = self.depths.len();
        self.depths.push(depth);
        if depth == self.levels.len() {
            self.levels.push(Vec::new());
        }
        self.levels[depth].push(Mutex::new(Some(Node {
            id,
            name: name.to_owned(),
            dependencies: dependencies.to_vec(),
            operation: Box::new(operation),
        })));
        Ok(id)
    }
}

struct Completed<T> {
    stats: NodeStats,
    result: Result<T, ComputeError>,
}

impl<T> Node<'_, T> {
    fn run(self, ctx: &ComputeContext, prior: &[Option<Completed<T>>]) -> Completed<T> {
        let inputs: Result<Vec<_>, _> = self
            .dependencies
            .iter()
            .map(|&id| {
                let parent = prior[id].as_ref().expect("earlier level completed");
                parent.result.as_ref().map_err(|_| &parent.stats)
            })
            .collect();
        let (status, wall_ns, result) = match inputs {
            Ok(inputs) => {
                let start = Instant::now();
                let result = catch_unwind(AssertUnwindSafe(|| (self.operation)(ctx, &inputs)))
                    .unwrap_or_else(|_| Err(ComputeError::Execution("graph node panicked".into())));
                let wall_ns = start.elapsed().as_nanos();
                let status = if result.is_ok() {
                    NodeStatus::Succeeded
                } else {
                    NodeStatus::Failed
                };
                (status, wall_ns, result)
            }
            Err(parent) => {
                let status = NodeStatus::Blocked {
                    dependency: parent.id,
                };
                let error = ComputeError::Execution(format!(
                    "blocked by graph dependency {} ({})",
                    parent.id, parent.name
                ));
                (status, 0, Err(error))
            }
        };
        Completed {
            stats: NodeStats {
                id: self.id,
                name: self.name,
                dependencies: self.dependencies,
                status,
                wall_ns,
            },
            result,
        }
    }
}

impl<T: Send + Sync> ComputeGraph<'_, T> {
    /// Consume a nonempty graph, invoking each unblocked node exactly once.
    /// Operator errors and unwinding panics fail only the affected branch;
    /// inspect the report even when some results are errors.
    pub fn execute(self, ctx: &ComputeContext) -> Result<GraphReport<T>, ComputeError> {
        let start = Instant::now();
        let count = self.depths.len();
        if count == 0 {
            return Err(ComputeError::InvalidInput("empty compute graph"));
        }
        let mut completed = Vec::with_capacity(count);
        completed.resize_with(count, || None);
        for level in self.levels {
            let batch = ctx.map_indexed(level.len(), |i| {
                let node = level[i]
                    .lock()
                    .expect("graph slot accessed only once")
                    .take()
                    .expect("one node per graph slot");
                node.run(ctx, &completed)
            });
            for node in batch {
                let id = node.stats.id;
                completed[id] = Some(node);
            }
        }

        let mut stats = GraphStats {
            execution: ctx.plan(),
            total_wall_ns: 0,
            succeeded: 0,
            failed: 0,
            blocked: 0,
            nodes: Vec::with_capacity(count),
        };
        let mut results = Vec::with_capacity(count);
        for node in completed {
            let node = node.expect("every graph node belongs to one level");
            match node.stats.status {
                NodeStatus::Succeeded => stats.succeeded += 1,
                NodeStatus::Failed => stats.failed += 1,
                NodeStatus::Blocked { .. } => stats.blocked += 1,
            }
            stats.nodes.push(node.stats);
            results.push(node.result);
        }
        stats.total_wall_ns = start.elapsed().as_nanos();
        Ok(GraphReport { results, stats })
    }
}
