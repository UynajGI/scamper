//! X3: hypergraph percolation components.
//!
//! Definitional anchor (no literature value is claimed): a hypergraph has a
//! dense vertex set and a list of hyperedges (vertex sets). Under Bernoulli
//! site and hyperedge occupation, two active vertices are connected when
//! they share an active hyperedge or a chain of such incidences. Only
//! components containing active vertices count, and sizes count vertices.
//! With every vertex active, two-member edges give bond percolation.
//!
//! Canonical identity rule: every component is identified by its smallest
//! dense vertex ID (the same lowest-ID convention as [`crate::ComponentSummary`]);
//! equal-size largest components therefore resolve to the one containing the
//! lowest vertex. Hyperedges are sets: members must be strictly increasing
//! at construction, so repeated members are a typed rejection rather than a
//! silent de-duplication. Repeated hyperedges are allowed (a multi-hypergraph)
//! and each carries its own occupation bit.

use core::fmt;

/// A hypergraph over a dense vertex set.
///
/// ```
/// use cmc_rs::Hypergraph;
///
/// let graph = Hypergraph::new(4, [vec![0, 1, 2]]).expect("hypergraph");
/// let summary = graph
///     .analyze(&[true, true, true, false], &[true])
///     .expect("analysis");
/// assert_eq!(summary.largest_component_size, 3);
/// assert_eq!(summary.component_count, 1);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Hypergraph {
    vertices: usize,
    edges: Vec<Vec<usize>>,
}

impl Hypergraph {
    /// Build a hypergraph; every hyperedge must be a non-empty, strictly
    /// increasing list of vertex IDs below `vertices`.
    pub fn new(
        vertices: usize,
        edges: impl IntoIterator<Item = Vec<usize>>,
    ) -> Result<Self, HypergraphError> {
        if vertices == 0 {
            return Err(HypergraphError::NoVertices);
        }
        let mut validated = Vec::new();
        for (index, edge) in edges.into_iter().enumerate() {
            if edge.is_empty() {
                return Err(HypergraphError::EmptyHyperedge { edge: index });
            }
            for &member in &edge {
                if member >= vertices {
                    return Err(HypergraphError::Member {
                        edge: index,
                        member,
                        vertices,
                    });
                }
            }
            if !edge.windows(2).all(|pair| pair[0] < pair[1]) {
                return Err(HypergraphError::MemberOrder { edge: index });
            }
            validated.push(edge);
        }
        Ok(Self {
            vertices,
            edges: validated,
        })
    }

    pub const fn vertices(&self) -> usize {
        self.vertices
    }

    pub fn edges(&self) -> &[Vec<usize>] {
        &self.edges
    }

    /// Analyze one occupation realization.
    ///
    /// `vertices` and `edges` are dense activity arrays; both must match the
    /// hypergraph domains. The summary reports active counts, components,
    /// the largest component, its canonical lowest-ID root, and per-vertex
    /// labels (`None` for inactive vertices).
    pub fn analyze(
        &self,
        vertices: &[bool],
        edges: &[bool],
    ) -> Result<HypergraphSummary, HypergraphError> {
        if vertices.len() != self.vertices {
            return Err(HypergraphError::Activity {
                entity: "vertex",
                expected: self.vertices,
                actual: vertices.len(),
            });
        }
        if edges.len() != self.edges.len() {
            return Err(HypergraphError::Activity {
                entity: "hyperedge",
                expected: self.edges.len(),
                actual: edges.len(),
            });
        }
        let mut union = UnionFind::new(self.vertices);
        let mut active_vertex_count = 0;
        for (vertex, &active) in vertices.iter().enumerate() {
            if active {
                active_vertex_count += 1;
                union.enable(vertex);
            }
        }
        let mut active_edge_count = 0;
        for (members, &active) in self.edges.iter().zip(edges) {
            if !active {
                continue;
            }
            active_edge_count += 1;
            let mut first_active = None;
            for &member in members {
                if !vertices[member] {
                    continue;
                }
                match first_active {
                    Some(first) => union.union(first, member),
                    None => first_active = Some(member),
                }
            }
        }
        union.finish(vertices, active_vertex_count, active_edge_count)
    }
}

/// Component summary of one hypergraph realization.
#[derive(Clone, Debug, PartialEq)]
pub struct HypergraphSummary {
    pub active_vertex_count: usize,
    /// Counts all occupied hyperedges, including those with no active members.
    pub active_edge_count: usize,
    pub component_count: usize,
    pub largest_component_size: usize,
    /// Canonical lowest vertex ID of the largest component (ties: lowest ID).
    pub largest_component: Option<usize>,
    pub raw_second_moment: u128,
    /// Per-vertex canonical component ID (`None` when inactive).
    pub labels: Vec<Option<usize>>,
}

struct UnionFind {
    parent: Vec<usize>,
    size: Vec<usize>,
    active: Vec<bool>,
}

impl UnionFind {
    fn new(vertices: usize) -> Self {
        Self {
            parent: (0..vertices).collect(),
            size: vec![0; vertices],
            active: vec![false; vertices],
        }
    }

    fn enable(&mut self, vertex: usize) {
        self.active[vertex] = true;
        self.size[vertex] = 1;
    }

    fn root(&mut self, mut vertex: usize) -> usize {
        while self.parent[vertex] != vertex {
            self.parent[vertex] = self.parent[self.parent[vertex]];
            vertex = self.parent[vertex];
        }
        vertex
    }

    fn union(&mut self, left: usize, right: usize) {
        let mut left = self.root(left);
        let mut right = self.root(right);
        if left == right {
            return;
        }
        // Keep the smallest vertex ID as the root: canonical components.
        if left > right {
            core::mem::swap(&mut left, &mut right);
        }
        self.parent[right] = left;
        self.size[left] += self.size[right];
        self.size[right] = 0;
    }

    fn finish(
        mut self,
        active_vertices: &[bool],
        active_vertex_count: usize,
        active_edge_count: usize,
    ) -> Result<HypergraphSummary, HypergraphError> {
        let vertices = self.parent.len();
        let mut component_count = 0;
        let mut largest_component_size = 0;
        let mut largest_component = None;
        let mut raw_second_moment = 0_u128;
        for vertex in 0..vertices {
            if !self.active[vertex] {
                continue;
            }
            let root = self.root(vertex);
            if root == vertex {
                let size = self.size[vertex];
                component_count += 1;
                raw_second_moment += (size as u128) * (size as u128);
                if size > largest_component_size
                    || (size == largest_component_size
                        && largest_component.is_none_or(|current| vertex < current))
                {
                    largest_component_size = size;
                    largest_component = Some(vertex);
                }
            }
        }
        debug_assert_eq!(
            self.active.iter().filter(|&&active| active).count(),
            active_vertex_count
        );
        let labels = (0..vertices)
            .map(|vertex| {
                if active_vertices[vertex] {
                    Some(self.root(vertex))
                } else {
                    None
                }
            })
            .collect();
        Ok(HypergraphSummary {
            active_vertex_count,
            active_edge_count,
            component_count,
            largest_component_size,
            largest_component,
            raw_second_moment,
            labels,
        })
    }
}

/// Typed hypergraph rejection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HypergraphError {
    NoVertices,
    EmptyHyperedge {
        edge: usize,
    },
    Member {
        edge: usize,
        member: usize,
        vertices: usize,
    },
    MemberOrder {
        edge: usize,
    },
    Activity {
        entity: &'static str,
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for HypergraphError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoVertices => write!(formatter, "hypergraph needs at least one vertex"),
            Self::EmptyHyperedge { edge } => write!(formatter, "hyperedge {edge} has no members"),
            Self::Member {
                edge,
                member,
                vertices,
            } => write!(
                formatter,
                "hyperedge {edge}: member {member} outside 0..{vertices}"
            ),
            Self::MemberOrder { edge } => write!(
                formatter,
                "hyperedge {edge}: members must be strictly increasing vertex IDs"
            ),
            Self::Activity {
                entity,
                expected,
                actual,
            } => write!(
                formatter,
                "{entity} activity has length {actual}, expected {expected}"
            ),
        }
    }
}

impl std::error::Error for HypergraphError {}

/// Two layers of the downward closure of a finite simplicial complex.
///
/// A dimension `d` denotes `d + 1` vertices. Unlike [`Hypergraph`], each
/// simplex occurs once, even when several facets generate it. Face and
/// coface IDs independently follow lexicographic vertex order. An occupied
/// coface connects its active faces by containment, without requiring any
/// intermediate layer. For instance `(1, 2)` connects edges via triangles.
///
/// ```
/// use cmc_rs::SimplicialComplex;
/// let complex = SimplicialComplex::new(4, [vec![0, 1, 2], vec![0, 1, 3]], 1, 2).unwrap();
/// assert_eq!(complex.faces()[0], [0, 1]);
/// let result = complex.analyze(&[false, true, true, true, true], &[true; 2]).unwrap();
/// assert_eq!(result.component_count, 2);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct SimplicialComplex {
    faces: Vec<Vec<usize>>,
    cofaces: Vec<Vec<usize>>,
    incidence: Hypergraph,
}

/// Sizes, labels and the sum of squared component sizes count active faces only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimplicialSummary {
    pub active_face_count: usize,
    /// Includes occupied cofaces containing no active faces.
    pub active_coface_count: usize,
    pub component_count: usize,
    pub largest_component_size: usize,
    /// Lowest face ID in the largest component, breaking ties by lowest ID.
    pub largest_component: Option<usize>,
    pub raw_second_moment: u128,
    /// Minimum face ID in each component, or `None` for an inactive face.
    pub labels: Vec<Option<usize>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimplicialError {
    NoVertices,
    Dimensions {
        face: usize,
        coface: usize,
        vertices: usize,
    },
    InvalidFacet {
        index: usize,
    },
    /// An equal or larger input facet contains this one.
    NonMaximal {
        index: usize,
    },
    ResourceLimit,
    Activity {
        entity: &'static str,
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for SimplicialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoVertices => write!(f, "simplicial complex needs at least one vertex"),
            Self::Dimensions {
                face,
                coface,
                vertices,
            } => write!(
                f,
                "expected face {face} < coface {coface} < vertex count {vertices}"
            ),
            Self::InvalidFacet { index } => write!(
                f,
                "facet {index} must contain nonempty, strictly increasing, in-range vertex IDs"
            ),
            Self::NonMaximal { index } => {
                write!(f, "facet {index} is repeated or contained in another facet")
            }
            Self::ResourceLimit => write!(f, "simplicial construction exceeds its work budget"),
            Self::Activity {
                entity,
                expected,
                actual,
            } => write!(
                f,
                "{entity} activity has length {actual}, expected {expected}"
            ),
        }
    }
}

impl std::error::Error for SimplicialError {}

impl SimplicialComplex {
    /// Construct just `face < coface < vertices`. Unlisted vertices are
    /// isolated. Layers above the actual complex dimension may be empty.
    /// Facets must be nonempty, strictly increasing, in range and pairwise
    /// incomparable (including no duplicates). Input order is immaterial.
    ///
    /// Construction allows 4,000,000 work units for input members, candidate
    /// face/coface members (before deduplication), and face members visited
    /// to build incidences. Maximality checks separately allow 4,000,000
    /// candidate member lookups. Overflow also returns `ResourceLimit`.
    pub fn new(
        vertices: usize,
        facets: impl IntoIterator<Item = Vec<usize>>,
        face: usize,
        coface: usize,
    ) -> Result<Self, SimplicialError> {
        use std::collections::BTreeSet;
        const LIMIT: usize = 4_000_000;
        if vertices == 0 {
            return Err(SimplicialError::NoVertices);
        }
        if face >= coface || coface >= vertices {
            return Err(SimplicialError::Dimensions {
                face,
                coface,
                vertices,
            });
        }
        let k = face + 1;
        let m = coface + 1;
        let mut budget = LIMIT;
        if face == 0 {
            charge_layer(&mut budget, vertices, 1)?;
        }
        let mut input = Vec::new();
        for (index, facet) in facets.into_iter().enumerate() {
            Self::validate_facet(&facet, index, vertices)?;
            budget = budget
                .checked_sub(facet.len())
                .ok_or(SimplicialError::ResourceLimit)?;
            if face != 0 {
                charge_layer(&mut budget, facet.len(), k)?;
            }
            charge_layer(&mut budget, facet.len(), m)?;
            input.push((index, facet));
        }
        Self::check_maximal_facets(&mut input, LIMIT)?;
        let mut lower = BTreeSet::new();
        let mut upper = BTreeSet::new();
        for (_, facet) in input {
            if face != 0 {
                combinations(&facet, k, |f| {
                    lower.insert(f.to_vec());
                });
            }
            combinations(&facet, m, |c| {
                upper.insert(c.to_vec());
            });
        }
        let faces: Vec<_> = if face == 0 {
            (0..vertices).map(|v| vec![v]).collect()
        } else {
            lower.into_iter().collect()
        };
        let cofaces: Vec<_> = upper.into_iter().collect();
        if let Some(mut per_coface) = budget.checked_div(cofaces.len()) {
            charge_layer(&mut per_coface, m, k)?;
        }
        let mut edges = Vec::with_capacity(cofaces.len());
        for c in &cofaces {
            let mut members = Vec::new();
            combinations(c, k, |f| {
                members.push(
                    faces
                        .binary_search_by(|key| key.as_slice().cmp(f))
                        .expect("downward closure contains every incident face"),
                )
            });
            edges.push(members);
        }
        // Empty layers are valid here. The shared analysis handles zero nodes.
        let incidence = Hypergraph {
            vertices: faces.len(),
            edges,
        };
        Ok(Self {
            faces,
            cofaces,
            incidence,
        })
    }

    fn validate_facet(
        facet: &[usize],
        index: usize,
        vertices: usize,
    ) -> Result<(), SimplicialError> {
        if facet.is_empty()
            || facet.last().is_some_and(|&v| v >= vertices)
            || facet.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(SimplicialError::InvalidFacet { index });
        }
        Ok(())
    }

    fn check_maximal_facets(
        input: &mut [(usize, Vec<usize>)],
        mut checks: usize,
    ) -> Result<(), SimplicialError> {
        use std::collections::BTreeMap;
        // Only earlier facets can contain the current one. Check the shortest
        // posting list, avoiding an all-pairs scan on sparse complexes.
        input.sort_by(|(_, a), (_, b)| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        for pair in input.windows(2) {
            if pair[0].1 == pair[1].1 {
                return Err(SimplicialError::NonMaximal { index: pair[1].0 });
            }
        }
        let mut postings = BTreeMap::<usize, Vec<usize>>::new();
        let mut indexed = 0;
        for (index, facet) in input.iter() {
            while input[indexed].1.len() > facet.len() {
                for &v in &input[indexed].1 {
                    postings.entry(v).or_default().push(indexed);
                }
                indexed += 1;
            }
            if let Some(candidates) = facet
                .iter()
                .map(|v| postings.get(v).map_or(&[][..], Vec::as_slice))
                .min_by_key(|ids| ids.len())
            {
                for &j in candidates {
                    checks = checks
                        .checked_sub(facet.len())
                        .ok_or(SimplicialError::ResourceLimit)?;
                    if facet.iter().all(|v| input[j].1.binary_search(v).is_ok()) {
                        return Err(SimplicialError::NonMaximal { index: *index });
                    }
                }
            }
        }
        Ok(())
    }

    pub fn faces(&self) -> &[Vec<usize>] {
        &self.faces
    }
    pub fn cofaces(&self) -> &[Vec<usize>] {
        &self.cofaces
    }

    /// Independent masks in `faces()` and `cofaces()` order. An inactive
    /// face cannot bridge cofaces. Active faces with no occupied cofaces
    /// are singleton components. Masks need not form a downward closure.
    pub fn analyze(
        &self,
        faces: &[bool],
        cofaces: &[bool],
    ) -> Result<SimplicialSummary, SimplicialError> {
        for (entity, expected, actual) in [
            ("face", self.faces.len(), faces.len()),
            ("coface", self.cofaces.len(), cofaces.len()),
        ] {
            if actual != expected {
                return Err(SimplicialError::Activity {
                    entity,
                    expected,
                    actual,
                });
            }
        }
        let summary = self
            .incidence
            .analyze(faces, cofaces)
            .expect("both incidence domains checked above");
        Ok(SimplicialSummary {
            active_face_count: summary.active_vertex_count,
            active_coface_count: summary.active_edge_count,
            component_count: summary.component_count,
            largest_component_size: summary.largest_component_size,
            largest_component: summary.largest_component,
            raw_second_moment: summary.raw_second_moment,
            labels: summary.labels,
        })
    }
}

// Debit k * binomial(n, k) without factorials or dimension-sized storage.
fn charge_layer(budget: &mut usize, n: usize, k: usize) -> Result<(), SimplicialError> {
    if k > n {
        return Ok(());
    }
    let mut count = 1usize;
    for i in 1..=k.min(n - k) {
        count = count
            .checked_mul(n - i + 1)
            .ok_or(SimplicialError::ResourceLimit)?
            / i;
        if count > *budget / k {
            return Err(SimplicialError::ResourceLimit);
        }
    }
    let cost = count.checked_mul(k).ok_or(SimplicialError::ResourceLimit)?;
    *budget = budget
        .checked_sub(cost)
        .ok_or(SimplicialError::ResourceLimit)?;
    Ok(())
}

// Lexicographic successor, with no recursion or vertex-bitset width limit.
fn combinations(vertices: &[usize], k: usize, mut visit: impl FnMut(&[usize])) {
    if k > vertices.len() {
        return;
    }
    let mut indices: Vec<_> = (0..k).collect();
    let mut members = vertices[..k].to_vec();
    loop {
        visit(&members);
        let Some(pivot) = (0..k).rev().find(|&i| indices[i] < vertices.len() - k + i) else {
            break;
        };
        let next = indices[pivot] + 1;
        for i in pivot..k {
            indices[i] = next + (i - pivot);
            members[i] = vertices[indices[i]];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    #[test]
    fn one_hyperedges_joins_its_active_members() {
        let graph = Hypergraph::new(4, [vec![0, 1, 2]]).expect("hypergraph");
        let summary = graph
            .analyze(&[true, true, true, false], &[true])
            .expect("analysis");
        assert_eq!(summary.active_vertex_count, 3);
        assert_eq!(summary.active_edge_count, 1);
        assert_eq!(summary.component_count, 1);
        assert_eq!(summary.largest_component_size, 3);
        assert_eq!(summary.largest_component, Some(0));
        assert_eq!(summary.raw_second_moment, 9);
        assert_eq!(summary.labels, vec![Some(0), Some(0), Some(0), None]);
    }

    #[test]
    fn inactive_members_are_excluded_from_the_hyperedge() {
        let graph = Hypergraph::new(4, [vec![0, 1, 2]]).expect("hypergraph");
        let summary = graph
            .analyze(&[true, false, true, true], &[true])
            .expect("analysis");
        // 0 and 2 are joined; 3 is separate (vertex 1 is inactive).
        assert_eq!(summary.component_count, 2);
        assert_eq!(summary.largest_component_size, 2);
        assert_eq!(summary.labels, vec![Some(0), None, Some(0), Some(3)]);
    }

    #[test]
    fn shared_members_merge_hyperedges_and_ties_use_the_lowest_id() {
        let graph = Hypergraph::new(6, [vec![0, 1], vec![1, 2], vec![4, 5]]).expect("hypergraph");
        let summary = graph
            .analyze(&[true; 6], &[true, true, false])
            .expect("analysis");
        // Components {0,1,2} and isolated 3,4,5. Largest is unique.
        assert_eq!(summary.component_count, 4);
        assert_eq!(summary.largest_component_size, 3);
        assert_eq!(summary.largest_component, Some(0));

        let tie = Hypergraph::new(4, [vec![2, 3], vec![0, 1]])
            .expect("hypergraph")
            .analyze(&[true; 4], &[true, true])
            .expect("analysis");
        assert_eq!(tie.component_count, 2);
        assert_eq!(tie.largest_component_size, 2);
        assert_eq!(tie.largest_component, Some(0));
    }

    #[test]
    fn exact_small_enumeration_matches_an_independent_incidence_bfs() {
        fn reference(
            vertices: usize,
            edges: &[Vec<usize>],
            active_vertices: &[bool],
            active_edges: &[bool],
        ) -> (usize, usize, u128, Vec<Option<usize>>) {
            let mut adjacency = vec![Vec::new(); vertices];
            for (members, &active) in edges.iter().zip(active_edges) {
                if !active {
                    continue;
                }
                for &left in members {
                    for &right in members {
                        if left != right && active_vertices[left] && active_vertices[right] {
                            adjacency[left].push(right);
                        }
                    }
                }
            }
            let mut labels = vec![None; vertices];
            let mut component_count = 0;
            let mut largest = 0;
            let mut raw_second_moment = 0_u128;
            for start in 0..vertices {
                if !active_vertices[start] || labels[start].is_some() {
                    continue;
                }
                let mut queue = VecDeque::from([start]);
                labels[start] = Some(start);
                let mut size = 0usize;
                while let Some(vertex) = queue.pop_front() {
                    size += 1;
                    for &neighbor in &adjacency[vertex] {
                        if labels[neighbor].is_none() {
                            labels[neighbor] = Some(start);
                            queue.push_back(neighbor);
                        }
                    }
                }
                component_count += 1;
                largest = largest.max(size);
                raw_second_moment += (size as u128) * (size as u128);
            }
            (component_count, largest, raw_second_moment, labels)
        }

        let edges = vec![vec![0, 1, 2], vec![2, 3], vec![4, 5], vec![0, 5]];
        let graph = Hypergraph::new(6, edges.clone()).expect("hypergraph");
        for vertex_bits in 0..(1 << 6) {
            for edge_bits in 0..(1 << edges.len()) {
                let active_vertices: Vec<bool> = (0..6)
                    .map(|vertex| vertex_bits >> vertex & 1 == 1)
                    .collect();
                let active_edges: Vec<bool> = (0..edges.len())
                    .map(|edge| edge_bits >> edge & 1 == 1)
                    .collect();
                let summary = graph
                    .analyze(&active_vertices, &active_edges)
                    .expect("analysis");
                let (component_count, largest, raw_second_moment, labels) =
                    reference(6, &edges, &active_vertices, &active_edges);
                assert_eq!(summary.component_count, component_count);
                assert_eq!(summary.largest_component_size, largest);
                assert_eq!(summary.raw_second_moment, raw_second_moment);
                assert_eq!(summary.labels, labels);
            }
        }
    }

    #[test]
    fn rejections_are_typed() {
        assert!(matches!(
            Hypergraph::new(0, Vec::<Vec<usize>>::new()),
            Err(HypergraphError::NoVertices)
        ));
        assert!(matches!(
            Hypergraph::new(2, [vec![]]),
            Err(HypergraphError::EmptyHyperedge { edge: 0 })
        ));
        assert!(matches!(
            Hypergraph::new(2, [vec![0, 2]]),
            Err(HypergraphError::Member {
                edge: 0,
                member: 2,
                vertices: 2
            })
        ));
        assert!(matches!(
            Hypergraph::new(3, [vec![1, 1]]),
            Err(HypergraphError::MemberOrder { edge: 0 })
        ));
        let graph = Hypergraph::new(2, [vec![0, 1]]).expect("hypergraph");
        assert!(matches!(
            graph.analyze(&[true], &[true]),
            Err(HypergraphError::Activity {
                entity: "vertex",
                expected: 2,
                actual: 1
            })
        ));
    }
}
