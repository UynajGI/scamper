//! Connectivity across two or more CSR layers.
//!
//! The ordered cascade (`mutual_component*`, `observe_from`, `realize*`)
//! visits layers in constructor order, immediately passing only the largest
//! induced component to the next layer. It stops after a full unchanged round.
//! Reordering layers can change the survivors and discard a global maximum.
//! [`MultilayerNetwork::largest_mutually_connected_from`] retains all blocks
//! until each is connected in every layer, giving an order-independent maximum.
//! Both operations break size ties by the smallest dense vertex ID.

use core::fmt;
use rand::{Rng, RngExt};

use crate::percolation::{Probability, ProbabilityError};
use crate::{
    analyze_with_labels, ComponentWorkspace, CsrLattice, EdgeActivity, EdgeId, GraphView,
    UndirectedGraphView, VertexActivity, VertexId,
};

/// Layers in contraction order, sharing a nonempty dense vertex domain.
#[derive(Debug)]
pub struct MultilayerNetwork {
    layers: Vec<CsrLattice>,
}

/// Borrowed state immediately after a contraction, including unchanged steps.
#[derive(Clone, Copy, Debug)]
pub struct LayerView<'a> {
    /// Zero-based round, including the final stable round.
    pub round: usize,
    /// Zero-based index in the supplied layer order.
    pub layer: usize,
    /// Components before selecting the giant on this layer.
    pub input: crate::SampleView<'a>,
    /// Survivors in dense vertex order, valid for this callback only.
    pub active: &'a [bool],
    /// Number of survivors after this layer.
    pub active_vertices: usize,
}

/// Fixed point and counts for a single realization.
#[derive(Debug, PartialEq, Eq)]
pub struct MultilayerComponent {
    active: Vec<bool>,
    initial_vertices: usize,
    active_vertices: usize,
    iterations: usize,
}

impl MultilayerComponent {
    /// Primary survivors before the first contraction.
    pub fn initial_vertices(&self) -> usize {
        self.initial_vertices
    }
    /// Membership in dense vertex order.
    pub fn active(&self) -> &[bool] {
        &self.active
    }
    /// Mutual component size.
    pub fn active_vertices(&self) -> usize {
        self.active_vertices
    }
    /// Mutual component size divided by the full vertex count.
    pub fn fraction(&self) -> f64 {
        self.active_vertices as f64 / self.active.len() as f64
    }
    /// Layer passes (contractions or partition refinements), including the
    /// final stable round. Refinement pass counts can depend on layer order.
    pub fn iterations(&self) -> usize {
        self.iterations
    }
}

/// Invalid topology or primary failure parameters.
#[derive(Debug, Clone, PartialEq)]
pub enum MultilayerError {
    LayerCount {
        actual: usize,
    },
    EmptyNetwork,
    /// Invalid CSR at a zero-based layer index.
    InvalidLayer {
        layer: usize,
        reason: String,
    },
    VertexCount {
        layer: usize,
        expected: usize,
        actual: usize,
    },
    ActivityDomain {
        expected: usize,
        actual: usize,
    },
    Probability(ProbabilityError),
}

impl fmt::Display for MultilayerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LayerCount { actual } => write!(f, "expected at least two layers, got {actual}"),
            Self::EmptyNetwork => f.write_str("multilayer network has no vertices"),
            Self::InvalidLayer { layer, reason } => {
                write!(f, "invalid CSR in layer {layer}: {reason}")
            }
            Self::VertexCount {
                layer,
                expected,
                actual,
            } => write!(
                f,
                "layer {layer} has {actual} vertices, expected {expected}"
            ),
            Self::ActivityDomain { expected, actual } => write!(
                f,
                "initial activity covers {actual} vertices, expected {expected}"
            ),
            Self::Probability(source) => write!(f, "invalid survival probability: {source}"),
        }
    }
}

impl std::error::Error for MultilayerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Probability(source) => Some(source),
            _ => None,
        }
    }
}

impl MultilayerNetwork {
    /// Take ownership of the layers without copying their adjacency lists.
    pub fn new(layers: Vec<CsrLattice>) -> Result<Self, MultilayerError> {
        if layers.len() < 2 {
            return Err(MultilayerError::LayerCount {
                actual: layers.len(),
            });
        }
        let expected = layers[0].vertex_count();
        if expected == 0 && layers.iter().all(|graph| graph.vertex_count() == 0) {
            return Err(MultilayerError::EmptyNetwork);
        }
        for (layer, graph) in layers.iter().enumerate() {
            graph
                .validate()
                .map_err(|reason| MultilayerError::InvalidLayer { layer, reason })?;
            let actual = graph.vertex_count();
            if actual != expected {
                return Err(MultilayerError::VertexCount {
                    layer,
                    expected,
                    actual,
                });
            }
        }
        Ok(Self { layers })
    }

    /// Shared vertex count.
    pub fn vertices(&self) -> usize {
        self.layers[0].vertex_count()
    }

    /// Borrow the topologies in contraction order.
    pub fn layers(&self) -> &[CsrLattice] {
        &self.layers
    }

    /// Find the largest set inducing a connected graph in every layer,
    /// starting with every vertex eligible.
    pub fn largest_mutually_connected(&self) -> Result<MultilayerComponent, MultilayerError> {
        self.largest_mutually_connected_from(&vec![true; self.vertices()])
    }

    /// Find the globally largest mutually connected subset of `initial`.
    /// Equal sizes favor the set containing the smallest vertex. An empty
    /// mask of eligible vertices yields no survivors.
    ///
    /// Every feasible set lies in a single block initially and cannot cross
    /// a connected-component split in any layer. At stability every block
    /// is itself feasible, so selecting the largest then is exact. Each
    /// changing round adds at least one block. Storage is linear in vertices.
    pub fn largest_mutually_connected_from(
        &self,
        initial: &[bool],
    ) -> Result<MultilayerComponent, MultilayerError> {
        self.validate_mask(initial)?;
        let initial_vertices = initial.iter().filter(|&&v| v).count();
        let mut blocks = usize::from(initial_vertices != 0);
        // A common label initially permits every edge between eligible vertices.
        let mut labels = vec![None; self.vertices()];
        let mut workspace = ComponentWorkspace::new();
        let mut iterations = 0;
        loop {
            let before = blocks;
            for (layer, graph) in self.layers.iter().enumerate() {
                let vertices = Induced {
                    active: initial,
                    edges: graph.edge_count(),
                };
                let edges = WithinBlocks {
                    graph,
                    labels: &labels,
                };
                let result = analyze_with_labels(graph, &vertices, &edges, &[], &mut workspace)
                    .expect("validated shared vertex and layer edge domains");
                iterations += 1;
                let summary = result.summary();
                blocks = summary.component_count;
                labels.copy_from_slice(result.labels().expect("labels requested"));
                // No merges are possible, so equal counts prove stability.
                if layer + 1 == self.layers.len() && blocks == before {
                    let largest = summary.largest_component;
                    let active = labels
                        .iter()
                        .map(|&label| largest.is_some() && label == largest)
                        .collect();
                    return Ok(MultilayerComponent {
                        active,
                        initial_vertices,
                        active_vertices: summary.largest_component_size,
                        iterations,
                    });
                }
            }
        }
    }

    /// Run the ordered cascade with every vertex active.
    pub fn mutual_component(&self) -> Result<MultilayerComponent, MultilayerError> {
        Ok(self.cascade(vec![true; self.vertices()], |_| {}))
    }

    /// Start from an explicit primary survival mask.
    pub fn mutual_component_from(
        &self,
        initial: &[bool],
    ) -> Result<MultilayerComponent, MultilayerError> {
        self.observe_from(initial, |_| {})
    }

    /// Observe each contraction without retaining a history of masks.
    pub fn observe_from(
        &self,
        initial: &[bool],
        observe: impl FnMut(LayerView<'_>),
    ) -> Result<MultilayerComponent, MultilayerError> {
        self.validate_mask(initial)?;
        Ok(self.cascade(initial.to_vec(), observe))
    }

    /// Independently sample primary survival for every vertex once.
    pub fn realize<R: Rng + ?Sized>(
        &self,
        survival: f64,
        rng: &mut R,
    ) -> Result<MultilayerComponent, MultilayerError> {
        let p = Probability::new(survival).map_err(MultilayerError::Probability)?;
        let active = (0..self.vertices())
            .map(|_| rng.random::<f64>() < p.get())
            .collect();
        Ok(self.cascade(active, |_| {}))
    }

    /// Sample and observe a masked cascade. Consume one draw per dense vertex
    /// in ascending order, including disabled vertices and probabilities 0 and 1.
    pub fn realize_from<R: Rng + ?Sized>(
        &self,
        initial: &[bool],
        survival: f64,
        rng: &mut R,
        observe: impl FnMut(LayerView<'_>),
    ) -> Result<MultilayerComponent, MultilayerError> {
        self.validate_mask(initial)?;
        let p = Probability::new(survival).map_err(MultilayerError::Probability)?;
        let active = initial
            .iter()
            .map(|&enabled| rng.random::<f64>() < p.get() && enabled)
            .collect();
        Ok(self.cascade(active, observe))
    }

    fn validate_mask(&self, initial: &[bool]) -> Result<(), MultilayerError> {
        if initial.len() != self.vertices() {
            return Err(MultilayerError::ActivityDomain {
                expected: self.vertices(),
                actual: initial.len(),
            });
        }
        Ok(())
    }

    fn cascade(
        &self,
        mut active: Vec<bool>,
        mut observe: impl FnMut(LayerView<'_>),
    ) -> MultilayerComponent {
        let mut workspace = ComponentWorkspace::new();
        let initial_vertices = active.iter().filter(|&&alive| alive).count();
        let mut active_vertices = initial_vertices;
        let mut round = 0;
        loop {
            let before = active_vertices;
            for (layer, graph) in self.layers.iter().enumerate() {
                let activity = Induced {
                    active: &active,
                    edges: graph.edge_count(),
                };
                let result = analyze_with_labels(graph, &activity, &activity, &[], &mut workspace)
                    .expect("validated shared vertex and layer edge domains");
                let remaining = result.summary().largest_component_size;
                if remaining < active_vertices {
                    active_vertices = remaining;
                    let giant = result.summary().largest_component;
                    for (alive, label) in active
                        .iter_mut()
                        .zip(result.labels().expect("labels requested"))
                    {
                        *alive = giant.is_some() && *label == giant;
                    }
                }
                observe(LayerView {
                    input: crate::SampleView::from_analysis(&result, self.vertices(), None)
                        .in_layer(round, layer),
                    round,
                    layer,
                    active: &active,
                    active_vertices,
                });
            }
            round += 1;
            // Each step selects a subset. Equal counts prove equal sets, and
            // every nonterminal round removes at least one vertex.
            if before == active_vertices {
                return MultilayerComponent {
                    active,
                    initial_vertices,
                    active_vertices,
                    iterations: round * self.layers.len(),
                };
            }
        }
    }
}

struct WithinBlocks<'a> {
    graph: &'a CsrLattice,
    labels: &'a [crate::ComponentLabel],
}

impl EdgeActivity for WithinBlocks<'_> {
    fn edge_count(&self) -> usize {
        self.graph.edge_count()
    }

    fn edge_active(&self, edge: EdgeId) -> bool {
        let [u, v] = self.graph.edge_endpoints(edge);
        self.labels[u.index()] == self.labels[v.index()]
    }
}

// The analyzer skips edges with inactive endpoints, so no edge mask is needed.
struct Induced<'a> {
    active: &'a [bool],
    edges: usize,
}

impl VertexActivity for Induced<'_> {
    fn vertex_count(&self) -> usize {
        self.active.len()
    }
    fn vertex_active(&self, vertex: VertexId) -> bool {
        self.active[vertex.index()]
    }
}

impl EdgeActivity for Induced<'_> {
    fn edge_count(&self) -> usize {
        self.edges
    }
    fn edge_active(&self, _edge: EdgeId) -> bool {
        true
    }
}
