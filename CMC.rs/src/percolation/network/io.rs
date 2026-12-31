//! Versioned network I/O (X1): weighted edge lists and multiplex documents.
//!
//! Exactly two formats are supported, both explicit about their version:
//!
//! - **Edge-list v1** (text): the first line must be
//!   `# cmc-edge-list v1`. Declare `# nodes N` once and `# layer NAME` once
//!   per layer in index order. Names are unique and contain no whitespace.
//!   Other `#` lines are comments. Rows are `source target weight [layers]`.
//!   The last column lists strictly increasing zero-based indices separated
//!   by commas without spaces. Only single-layer rows may omit it.
//!   The graph is undirected; a line order within a pair is irrelevant for
//!   topology conversion but preserved for round-tripping.
//! - **Network JSON v1**: a document with `format: "cmc.network"`,
//!   `version: 1`, a node count, named layers, and weighted edges with an
//!   explicit, strictly increasing layer-index list. Unknown fields and
//!   unknown versions are typed rejections.
//!
//! Nothing is coerced silently: floats are never truncated to integers,
//! weights must be finite and non-negative, layer indices must be in
//! range and strictly increasing, and `to_csr_layer` requires the caller's
//! [`EdgeListSpec`] vertex count to equal the document node count. Duplicate
//! and self-loop policies are applied only when building a CSR topology, so
//! a document can faithfully represent a multigraph.

use std::collections::HashSet;
use std::fmt::Write;

use serde::de::{self, value::MapAccessDeserializer, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use super::{DuplicateEdgePolicy, EdgeListSpec, NetworkInputError, SelfLoopPolicy};
use crate::{Bond, BondType, CsrLattice};

/// JSON `format` discriminator for [`NetworkDocument`].
pub const NETWORK_JSON_FORMAT: &str = "cmc.network";
/// JSON schema version understood by this crate.
pub const NETWORK_JSON_VERSION: u32 = 1;
/// Mandatory first line of the text edge-list format.
pub const EDGE_LIST_HEADER_V1: &str = "# cmc-edge-list v1";

/// One weighted, layer-tagged undirected edge.
///
/// `layers` is a strictly increasing list of indices into
/// [`NetworkDocument::layers`]; an edge belongs to every listed layer.
#[derive(Clone, Debug, PartialEq)]
pub struct NetworkEdge {
    pub source: usize,
    pub target: usize,
    pub weight: f64,
    pub layers: Vec<usize>,
}

impl NetworkEdge {
    /// Build an edge, validating weight and layer-list shape (not ranges).
    pub fn new(
        source: usize,
        target: usize,
        weight: f64,
        layers: impl Into<Vec<usize>>,
    ) -> Result<Self, NetworkIoError> {
        let edge = Self {
            source,
            target,
            weight,
            layers: layers.into(),
        };
        edge.validate_shape(0)?;
        Ok(edge)
    }

    fn validate_shape(&self, index: usize) -> Result<(), NetworkIoError> {
        if !self.weight.is_finite() || self.weight < 0.0 {
            return Err(NetworkIoError::EdgeWeight {
                edge: index,
                value: self.weight,
            });
        }
        if self.layers.is_empty() {
            return Err(NetworkIoError::EmptyEdgeLayers { edge: index });
        }
        if !self.layers.windows(2).all(|pair| pair[0] < pair[1]) {
            return Err(NetworkIoError::EdgeLayerOrder { edge: index });
        }
        Ok(())
    }
}

// Public fields may have changed since construction. In particular, JSON
// would otherwise silently turn a non-finite weight into null.
impl Serialize for NetworkEdge {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        self.validate_shape(0).map_err(serde::ser::Error::custom)?;
        let mut state = serializer.serialize_struct("NetworkEdge", 4)?;
        state.serialize_field("source", &self.source)?;
        state.serialize_field("target", &self.target)?;
        state.serialize_field("weight", &self.weight)?;
        state.serialize_field("layers", &self.layers)?;
        state.end()
    }
}

// Derived struct visitors also accept positional arrays. Forward only maps,
// keeping duplicate keys visible to serde's field checks.
struct Named<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Named<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor<T>(std::marker::PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjectVisitor<T> {
            type Value = Named<T>;

            fn expecting(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                formatter.write_str("an object with named fields")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                T::deserialize(MapAccessDeserializer::new(map)).map(Named)
            }
        }

        deserializer.deserialize_map(ObjectVisitor(std::marker::PhantomData))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawEdge {
    source: usize,
    target: usize,
    weight: f64,
    layers: Vec<usize>,
}

impl<'de> Deserialize<'de> for NetworkEdge {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let Named(edge) = Named::<RawEdge>::deserialize(deserializer)?;
        Self::new(edge.source, edge.target, edge.weight, edge.layers).map_err(de::Error::custom)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDocument {
    format: String,
    version: u32,
    nodes: usize,
    layers: Vec<String>,
    edges: Vec<Named<RawEdge>>,
}

impl RawDocument {
    // Defer semantic checks to preserve typed errors and document edge indices.
    fn validated(self) -> Result<NetworkDocument, NetworkIoError> {
        let document = NetworkDocument {
            format: self.format,
            version: self.version,
            nodes: self.nodes,
            layers: self.layers,
            edges: self
                .edges
                .into_iter()
                .map(|Named(edge)| NetworkEdge {
                    source: edge.source,
                    target: edge.target,
                    weight: edge.weight,
                    layers: edge.layers,
                })
                .collect(),
            edge_lines: Vec::new(),
        };
        document.validate()?;
        Ok(document)
    }
}

impl<'de> Deserialize<'de> for NetworkDocument {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let Named(raw) = Named::<RawDocument>::deserialize(deserializer)?;
        raw.validated().map_err(de::Error::custom)
    }
}

/// Validated multiplex network document (the in-memory form of both formats).
#[derive(Clone, Debug, Serialize)]
pub struct NetworkDocument {
    format: String,
    version: u32,
    nodes: usize,
    layers: Vec<String>,
    edges: Vec<NetworkEdge>,
    // Physical lines for the prefix read from text, excluding appended edges.
    #[serde(skip)]
    edge_lines: Vec<usize>,
}

impl PartialEq for NetworkDocument {
    fn eq(&self, other: &Self) -> bool {
        self.format == other.format
            && self.version == other.version
            && self.nodes == other.nodes
            && self.layers == other.layers
            && self.edges == other.edges
    }
}

impl NetworkDocument {
    /// A document with `nodes` dense vertex IDs and named layers.
    pub fn new(
        nodes: usize,
        layers: impl IntoIterator<Item = impl Into<String>>,
    ) -> Result<Self, NetworkIoError> {
        if !CsrLattice::valid_site_count(nodes) {
            return Err(NetworkIoError::NodeCount { nodes });
        }
        // Keep one copy of each name while validating the stream, then
        // restore declaration order for the layer indices.
        let mut names = std::collections::HashMap::new();
        for (index, layer) in layers.into_iter().enumerate() {
            let name: String = layer.into();
            if name.is_empty() {
                return Err(NetworkIoError::EmptyLayerName { layer: index });
            }
            use std::collections::hash_map::Entry;
            match names.entry(name) {
                Entry::Vacant(entry) => {
                    entry.insert(index);
                }
                Entry::Occupied(entry) => {
                    return Err(NetworkIoError::DuplicateLayerName {
                        name: entry.remove_entry().0,
                    })
                }
            }
        }
        if names.is_empty() {
            return Err(NetworkIoError::NoLayers);
        }
        let mut ordered = vec![String::new(); names.len()];
        for (name, index) in names {
            ordered[index] = name;
        }
        Ok(Self {
            format: NETWORK_JSON_FORMAT.to_owned(),
            version: NETWORK_JSON_VERSION,
            nodes,
            layers: ordered,
            edges: Vec::new(),
            edge_lines: Vec::new(),
        })
    }

    /// Append an edge after checking weight, layer-list shape, and all
    /// document-relative ranges.
    pub fn push_edge(&mut self, edge: NetworkEdge) -> Result<(), NetworkIoError> {
        let index = self.edges.len();
        self.check_edge(index, &edge)?;
        self.edges.push(edge);
        Ok(())
    }

    pub fn nodes(&self) -> usize {
        self.nodes
    }

    pub fn layers(&self) -> &[String] {
        &self.layers
    }

    pub fn edges(&self) -> &[NetworkEdge] {
        &self.edges
    }

    /// Re-check every invariant; [`Self::from_json`] and deserialization
    /// paths call this before returning a document.
    pub fn validate(&self) -> Result<(), NetworkIoError> {
        if self.format != NETWORK_JSON_FORMAT {
            return Err(NetworkIoError::Format {
                expected: NETWORK_JSON_FORMAT,
                actual: self.format.clone(),
            });
        }
        if self.version != NETWORK_JSON_VERSION {
            return Err(NetworkIoError::Version {
                supported: NETWORK_JSON_VERSION,
                actual: self.version,
            });
        }
        if !CsrLattice::valid_site_count(self.nodes) {
            return Err(NetworkIoError::NodeCount { nodes: self.nodes });
        }
        if self.layers.is_empty() {
            return Err(NetworkIoError::NoLayers);
        }
        let mut names = HashSet::with_capacity(self.layers.len());
        for (index, name) in self.layers.iter().enumerate() {
            if name.is_empty() {
                return Err(NetworkIoError::EmptyLayerName { layer: index });
            }
            if !names.insert(name.as_str()) {
                return Err(NetworkIoError::DuplicateLayerName { name: name.clone() });
            }
        }
        for (index, edge) in self.edges.iter().enumerate() {
            self.check_edge(self.edge_location(index), edge)?;
        }
        Ok(())
    }

    fn edge_location(&self, index: usize) -> usize {
        self.edge_lines.get(index).copied().unwrap_or(index)
    }

    fn check_edge(&self, index: usize, edge: &NetworkEdge) -> Result<(), NetworkIoError> {
        for &endpoint in &[edge.source, edge.target] {
            if endpoint >= self.nodes {
                return Err(NetworkIoError::EdgeEndpoint {
                    edge: index,
                    endpoint,
                    nodes: self.nodes,
                });
            }
        }
        edge.validate_shape(index)?;
        for &layer in &edge.layers {
            if layer >= self.layers.len() {
                return Err(NetworkIoError::EdgeLayer {
                    edge: index,
                    layer,
                    layers: self.layers.len(),
                });
            }
        }
        Ok(())
    }

    /// Canonical JSON for this document.
    pub fn to_json(&self) -> Result<String, NetworkIoError> {
        self.validate()?;
        serde_json::to_string_pretty(self)
            .map_err(|source| NetworkIoError::Json(source.to_string()))
    }

    /// Parse and fully validate a JSON document.
    pub fn from_json(text: &str) -> Result<Self, NetworkIoError> {
        let Named(raw) = serde_json::from_str::<Named<RawDocument>>(text)
            .map_err(|source| NetworkIoError::Json(source.to_string()))?;
        raw.validated()
    }

    /// Serialize edge-list v1 text, omitting the layer column for one layer.
    pub fn to_edge_list_v1(&self) -> Result<String, NetworkIoError> {
        self.validate()?;
        let mut text = format!("{EDGE_LIST_HEADER_V1}\n# nodes {}\n", self.nodes);
        for (index, name) in self.layers.iter().enumerate() {
            if name.contains(char::is_whitespace) {
                return Err(NetworkIoError::EdgeListLine {
                    line: index + 3,
                    reason: "edge-list v1 layer names cannot contain whitespace",
                });
            }
            writeln!(text, "# layer {name}").expect("writing to String cannot fail");
        }
        for edge in &self.edges {
            // Debug formatting is the shortest round-tripping `f64` form.
            write!(text, "{} {} {:?}", edge.source, edge.target, edge.weight)
                .expect("writing to String cannot fail");
            if self.layers.len() > 1 {
                for (index, layer) in edge.layers.iter().enumerate() {
                    text.push(if index == 0 { ' ' } else { ',' });
                    write!(text, "{layer}").expect("writing to String cannot fail");
                }
            }
            text.push('\n');
        }
        Ok(text)
    }

    /// Parse edge-list v1 text, assigning layer indices in declaration order.
    pub fn from_edge_list_v1(text: &str) -> Result<Self, NetworkIoError> {
        let mut lines = text.lines();
        let header = lines.next().ok_or(NetworkIoError::EdgeListHeader {
            line: 1,
            reason: "missing `# cmc-edge-list v1` header",
        })?;
        if header.trim() != EDGE_LIST_HEADER_V1 {
            return Err(NetworkIoError::EdgeListHeader {
                line: 1,
                reason: "first line must be `# cmc-edge-list v1`",
            });
        }
        let mut nodes = None;
        let mut layers = Vec::new();
        let mut layer_names = HashSet::new();
        let mut first_implicit_layer = None;
        let mut edges = Vec::new();
        let mut edge_lines = Vec::new();
        for (index, raw_line) in lines.enumerate() {
            let line = index + 2;
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(directive) = raw_line.trim_start().strip_prefix('#') {
                Self::parse_directive(directive, line, &mut nodes, &mut layers, &mut layer_names)?;
                continue;
            }
            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            let [source, target, weight, rest @ ..] = tokens.as_slice() else {
                return Err(NetworkIoError::EdgeListLine {
                    line,
                    reason: "expected `source target weight [layers]`",
                });
            };
            let parse_index = |token: &str| {
                token
                    .parse::<usize>()
                    .map_err(|_| NetworkIoError::EdgeListLine {
                        line,
                        reason: "endpoints must be non-negative decimal integers",
                    })
            };
            let weight = weight
                .parse::<f64>()
                .map_err(|_| NetworkIoError::EdgeListLine {
                    line,
                    reason: "weight must be a decimal number",
                })?;
            let edge_layers = match rest {
                [] => {
                    first_implicit_layer.get_or_insert(line);
                    vec![0]
                }
                [column] => column
                    .split(',')
                    .map(|token| {
                        token
                            .parse::<usize>()
                            .map_err(|_| NetworkIoError::EdgeListLine {
                                line,
                                reason: "expected comma-separated non-negative layer indices",
                            })
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                _ => {
                    return Err(NetworkIoError::EdgeListLine {
                        line,
                        reason: "expected at most one layer column",
                    })
                }
            };
            edge_lines.push(line);
            edges.push(NetworkEdge {
                source: parse_index(source)?,
                target: parse_index(target)?,
                weight,
                layers: edge_layers,
            });
        }
        let nodes = nodes.ok_or(NetworkIoError::MissingDirective { name: "nodes" })?;
        if layers.is_empty() {
            return Err(NetworkIoError::MissingDirective { name: "layer" });
        }
        // Directives may follow edges, so only now is the layer count known.
        if layers.len() > 1 {
            if let Some(line) = first_implicit_layer {
                return Err(NetworkIoError::EdgeListLine {
                    line,
                    reason: "multiplex edges require an explicit layer column",
                });
            }
        }
        let document = Self {
            format: NETWORK_JSON_FORMAT.to_owned(),
            version: NETWORK_JSON_VERSION,
            nodes,
            layers,
            edges,
            edge_lines,
        };
        document.validate()?;
        Ok(document)
    }

    fn parse_directive<'a>(
        directive: &'a str,
        line: usize,
        nodes: &mut Option<usize>,
        layers: &mut Vec<String>,
        layer_names: &mut HashSet<&'a str>,
    ) -> Result<(), NetworkIoError> {
        let tokens: Vec<&str> = directive.split_whitespace().collect();
        match tokens.as_slice() {
            ["nodes", ..] if tokens.len() != 2 => {
                return Err(NetworkIoError::EdgeListLine {
                    line,
                    reason: "`# nodes` expects exactly one integer",
                });
            }
            ["layer", ..] if tokens.len() != 2 => {
                return Err(NetworkIoError::EdgeListLine {
                    line,
                    reason: "`# layer` expects exactly one name",
                });
            }
            ["nodes", value] => {
                if nodes.is_some() {
                    return Err(NetworkIoError::DuplicateDirective {
                        line,
                        name: "nodes",
                    });
                }
                *nodes =
                    Some(
                        value
                            .parse::<usize>()
                            .map_err(|_| NetworkIoError::EdgeListLine {
                                line,
                                reason: "`# nodes` expects a non-negative integer",
                            })?,
                    );
            }
            ["layer", name] => {
                if !layer_names.insert(*name) {
                    return Err(NetworkIoError::DuplicateDirective {
                        line,
                        name: "layer",
                    });
                }
                // Only the first separator belongs to the directive.
                // Check the untrimmed suffix so a name cannot be silently shortened.
                if directive.trim_start().split_once(char::is_whitespace) != Some(("layer", *name))
                {
                    return Err(NetworkIoError::EdgeListLine {
                        line,
                        reason: "edge-list v1 layer names cannot contain whitespace",
                    });
                }
                layers.push((*name).to_owned());
            }
            _ => {
                // Plain comment line.
            }
        }
        Ok(())
    }

    /// Project one layer into an owned CSR topology.
    ///
    /// The spec's vertex count must equal [`Self::nodes`]; duplicate and
    /// self-loop policies apply exactly as in [`super::csr_from_edge_list`].
    /// Edge weights are carried into the [`CsrLattice::edges`] bonds.
    pub fn to_csr_layer(
        &self,
        layer: usize,
        spec: EdgeListSpec,
    ) -> Result<CsrLattice, NetworkIoError> {
        self.validate()?;
        if layer >= self.layers.len() {
            return Err(NetworkIoError::LayerIndex {
                layer,
                layers: self.layers.len(),
            });
        }
        if spec.vertex_count != self.nodes {
            return Err(NetworkIoError::NodeCountMismatch {
                document: self.nodes,
                spec: spec.vertex_count,
            });
        }
        let mut seen = HashSet::new();
        let mut bonds = Vec::new();
        for (index, edge) in self.edges.iter().enumerate() {
            if !edge.layers.contains(&layer) {
                continue;
            }
            let line = self.edge_location(index);
            if edge.source == edge.target && spec.self_loop_policy == SelfLoopPolicy::Reject {
                return Err(NetworkIoError::Csr(NetworkInputError::SelfLoop {
                    line,
                    vertex: edge.source,
                }));
            }
            let pair = (edge.source.min(edge.target), edge.source.max(edge.target));
            if spec.duplicate_policy == DuplicateEdgePolicy::Reject && !seen.insert(pair) {
                return Err(NetworkIoError::Csr(NetworkInputError::DuplicateEdge {
                    line,
                    left: pair.0,
                    right: pair.1,
                }));
            }
            bonds.push(Bond::new(pair.0, pair.1, BondType::Generic, edge.weight));
        }
        CsrLattice::try_from_edges(self.nodes, bonds)
            .map_err(|_| NetworkIoError::NodeCount { nodes: self.nodes })
    }
}

/// Typed network-I/O rejection; nothing is silently repaired.
/// For edge-list v1 input, semantic edge errors identify the one-based
/// physical line in `edge`. JSON and programmatic errors use zero-based indices.
#[derive(Clone, Debug, PartialEq)]
pub enum NetworkIoError {
    Format {
        expected: &'static str,
        actual: String,
    },
    Version {
        supported: u32,
        actual: u32,
    },
    NodeCount {
        nodes: usize,
    },
    NoLayers,
    EmptyLayerName {
        layer: usize,
    },
    DuplicateLayerName {
        name: String,
    },
    EdgeEndpoint {
        edge: usize,
        endpoint: usize,
        nodes: usize,
    },
    EdgeWeight {
        edge: usize,
        value: f64,
    },
    EmptyEdgeLayers {
        edge: usize,
    },
    EdgeLayerOrder {
        edge: usize,
    },
    EdgeLayer {
        edge: usize,
        layer: usize,
        layers: usize,
    },
    LayerIndex {
        layer: usize,
        layers: usize,
    },
    NodeCountMismatch {
        document: usize,
        spec: usize,
    },
    /// Retained for API compatibility. Edge-list v1 supports multiple layers.
    #[doc(hidden)]
    SingleLayerOnly {
        layers: usize,
    },
    MissingDirective {
        name: &'static str,
    },
    DuplicateDirective {
        line: usize,
        name: &'static str,
    },
    EdgeListHeader {
        line: usize,
        reason: &'static str,
    },
    EdgeListLine {
        line: usize,
        reason: &'static str,
    },
    Json(String),
    Csr(NetworkInputError),
}

impl NetworkIoError {
    fn fmt_node_count(nodes: usize, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match nodes {
            0 => {
                write!(formatter, "node count must be at least 1, got 0")
            }
            nodes if !CsrLattice::valid_site_count(nodes) => {
                write!(formatter, "node count {nodes} exceeds CSR offset capacity")
            }
            nodes => write!(formatter, "cannot allocate CSR for {nodes} nodes"),
        }
    }
}

impl core::fmt::Display for NetworkIoError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Format { expected, actual } => {
                write!(
                    formatter,
                    "unsupported network format {actual:?} (expected {expected:?})"
                )
            }
            Self::Version { supported, actual } => {
                write!(
                    formatter,
                    "unsupported network schema version {actual} (supported {supported})"
                )
            }
            Self::NodeCount { nodes } => Self::fmt_node_count(*nodes, formatter),
            Self::NoLayers => write!(formatter, "a network document needs at least one layer"),
            Self::EmptyLayerName { layer } => write!(formatter, "layer {layer} has an empty name"),
            Self::DuplicateLayerName { name } => write!(formatter, "duplicate layer name {name:?}"),
            Self::EdgeEndpoint {
                edge,
                endpoint,
                nodes,
            } => write!(
                formatter,
                "edge {edge}: endpoint {endpoint} outside 0..{nodes}"
            ),
            Self::EdgeWeight { edge, value } => {
                write!(
                    formatter,
                    "edge {edge}: weight {value} must be finite and non-negative"
                )
            }
            Self::EmptyEdgeLayers { edge } => write!(formatter, "edge {edge} belongs to no layer"),
            Self::EdgeLayerOrder { edge } => {
                write!(
                    formatter,
                    "edge {edge}: layer indices must be strictly increasing"
                )
            }
            Self::EdgeLayer {
                edge,
                layer,
                layers,
            } => write!(formatter, "edge {edge}: layer {layer} outside 0..{layers}"),
            Self::LayerIndex { layer, layers } => {
                write!(formatter, "layer index {layer} outside 0..{layers}")
            }
            Self::NodeCountMismatch { document, spec } => write!(
                formatter,
                "edge-list spec declares {spec} vertices but the document has {document}"
            ),
            Self::SingleLayerOnly { layers } => {
                write!(formatter, "legacy single-layer error for {layers} layers")
            }
            Self::MissingDirective { name } => {
                write!(
                    formatter,
                    "edge-list v1 is missing the `# {name}` directive"
                )
            }
            Self::DuplicateDirective { line, name } => {
                write!(formatter, "line {line}: duplicate `# {name}` directive")
            }
            Self::EdgeListHeader { line, reason } | Self::EdgeListLine { line, reason } => {
                write!(formatter, "line {line}: {reason}")
            }
            Self::Json(reason) => write!(formatter, "invalid network JSON: {reason}"),
            Self::Csr(source) => write!(formatter, "cannot build topology: {source}"),
        }
    }
}

impl std::error::Error for NetworkIoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Csr(source) => Some(source),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GraphView;

    fn document() -> NetworkDocument {
        let mut document = NetworkDocument::new(4, ["main", "aux"]).expect("document");
        document
            .push_edge(NetworkEdge::new(0, 1, 1.0, [0]).expect("edge"))
            .expect("edge");
        document
            .push_edge(NetworkEdge::new(1, 2, 2.5, [0, 1]).expect("edge"))
            .expect("edge");
        document
            .push_edge(NetworkEdge::new(2, 3, 0.0, [1]).expect("edge"))
            .expect("edge");
        document
    }

    #[test]
    fn json_round_trip_preserves_the_document() {
        let document = document();
        let text = document.to_json().expect("serialize");
        assert_eq!(NetworkDocument::from_json(&text).expect("parse"), document);
    }

    #[test]
    fn edge_list_round_trip_preserves_single_layer_documents() {
        let mut document = NetworkDocument::new(3, ["main"]).expect("document");
        for (source, target, weight) in [(0, 1, 0.1), (1, 2, 2.5), (0, 2, 0.0)] {
            document
                .push_edge(NetworkEdge::new(source, target, weight, [0]).expect("edge"))
                .expect("edge");
        }
        let text = document.to_edge_list_v1().expect("serialize");
        assert_eq!(
            NetworkDocument::from_edge_list_v1(&text).expect("parse"),
            document
        );
    }

    #[test]
    fn json_rejections_are_typed_and_versioned() {
        let wrong_format = r#"{"format":"other","version":1,"nodes":2,"layers":["a"],"edges":[]}"#;
        assert!(matches!(
            NetworkDocument::from_json(wrong_format),
            Err(NetworkIoError::Format { .. })
        ));
        let wrong_version =
            r#"{"format":"cmc.network","version":2,"nodes":2,"layers":["a"],"edges":[]}"#;
        assert!(matches!(
            NetworkDocument::from_json(wrong_version),
            Err(NetworkIoError::Version { actual: 2, .. })
        ));
        let unknown_field =
            r#"{"format":"cmc.network","version":1,"nodes":2,"layers":["a"],"edges":[],"extra":1}"#;
        assert!(matches!(
            NetworkDocument::from_json(unknown_field),
            Err(NetworkIoError::Json(_))
        ));
        let out_of_range = r#"{"format":"cmc.network","version":1,"nodes":2,"layers":["a"],"edges":[{"source":0,"target":2,"weight":1.0,"layers":[0]}]}"#;
        assert!(matches!(
            NetworkDocument::from_json(out_of_range),
            Err(NetworkIoError::EdgeEndpoint { endpoint: 2, .. })
        ));
        let unsorted = r#"{"format":"cmc.network","version":1,"nodes":2,"layers":["a","b"],"edges":[{"source":0,"target":1,"weight":1.0,"layers":[1,0]}]}"#;
        assert!(matches!(
            NetworkDocument::from_json(unsorted),
            Err(NetworkIoError::EdgeLayerOrder { .. })
        ));
    }

    #[test]
    fn edge_list_rejections_are_typed_and_line_local() {
        assert!(matches!(
            NetworkDocument::from_edge_list_v1("# cmc-edge-list v2\n# nodes 2\n# layer a\n"),
            Err(NetworkIoError::EdgeListHeader { line: 1, .. })
        ));
        assert!(matches!(
            NetworkDocument::from_edge_list_v1("# cmc-edge-list v1\n# layer a\n"),
            Err(NetworkIoError::MissingDirective { name: "nodes" })
        ));
        assert!(matches!(
            NetworkDocument::from_edge_list_v1("# cmc-edge-list v1\n# nodes 2\n# layer a\n0 1\n"),
            Err(NetworkIoError::EdgeListLine { line: 4, .. })
        ));
        assert!(matches!(
            NetworkDocument::from_edge_list_v1(
                "# cmc-edge-list v1\n# nodes 2\n# layer a\n0 1 -1.0\n"
            ),
            Err(NetworkIoError::EdgeWeight { .. })
        ));
        assert!(matches!(
            NetworkDocument::from_edge_list_v1(
                "# cmc-edge-list v1\n# nodes 2\n# nodes 3\n# layer a\n"
            ),
            Err(NetworkIoError::DuplicateDirective {
                line: 3,
                name: "nodes"
            })
        ));
    }

    #[test]
    fn layer_projection_carries_weights_and_applies_policies() {
        let document = document();
        let lattice = document
            .to_csr_layer(0, EdgeListSpec::simple(4))
            .expect("layer main");
        assert_eq!(lattice.vertex_count(), 4);
        assert_eq!(lattice.edges.len(), 2);
        assert_eq!(lattice.edges[0].weight, 1.0);
        assert_eq!(lattice.edges[1].weight, 2.5);
        // Edge 2-3 lives only in the aux layer.
        assert!(lattice
            .edges
            .iter()
            .all(|bond| !(bond.source == 2 && bond.target == 3)));

        assert!(matches!(
            document.to_csr_layer(0, EdgeListSpec::simple(3)),
            Err(NetworkIoError::NodeCountMismatch {
                document: 4,
                spec: 3
            })
        ));
        assert!(matches!(
            document.to_csr_layer(2, EdgeListSpec::simple(4)),
            Err(NetworkIoError::LayerIndex {
                layer: 2,
                layers: 2
            })
        ));

        let mut duplicate = NetworkDocument::new(2, ["main"]).expect("document");
        duplicate
            .push_edge(NetworkEdge::new(0, 1, 1.0, [0]).expect("edge"))
            .expect("edge");
        duplicate
            .push_edge(NetworkEdge::new(1, 0, 1.0, [0]).expect("edge"))
            .expect("edge");
        assert!(matches!(
            duplicate.to_csr_layer(0, EdgeListSpec::simple(2)),
            Err(NetworkIoError::Csr(NetworkInputError::DuplicateEdge { .. }))
        ));
        assert!(duplicate
            .to_csr_layer(0, EdgeListSpec::multigraph(2))
            .is_ok());
    }

    #[test]
    fn layer_projection_matches_the_reference_edge_list_graph() {
        let reference =
            super::super::csr_from_edge_list(EdgeListSpec::simple(4), "0 1\n1 2\n2 3\n0 3\n")
                .expect("reference graph");
        let document = NetworkDocument::from_edge_list_v1(
            "# cmc-edge-list v1\n# nodes 4\n# layer main\n0 1 1.0\n1 2 1.0\n2 3 1.0\n0 3 1.0\n",
        )
        .expect("document");
        let projected = document
            .to_csr_layer(0, EdgeListSpec::simple(4))
            .expect("projection");
        assert_eq!(projected.edges, reference.edges);
    }

    #[test]
    fn multi_layer_documents_preserve_shared_edges_in_text() {
        let doc = document();
        let text = doc.to_edge_list_v1().expect("serialize");
        assert_eq!(
            NetworkDocument::from_edge_list_v1(&text).expect("parse"),
            doc
        );
    }
}
