//! Compile real local Hamiltonian matrices into positive SSE operators.

use rand::{Rng, RngExt};

use crate::graph::CsrGraph;
use crate::lattice::local_space::{BasisState, LocalHilbertSpace, ParticleStatistics};
use crate::lattice::model::{compile_terms, OperatorTerm, PositiveOperatorModel, TermLocation};
use crate::lattice::{LatticeQmcError, ScatteringPolicy, VertexKind};

/// One real symmetric local Hamiltonian and its constant energy shift.
///
/// The row-major entry `(out, in)` is `⟨out|H_t|in⟩`. For an edge, the
/// compound index is `state(source) * dim(target) + state(target)`. The
/// operator used in the expansion is `K_t = shift * I - H_t`.
#[derive(Debug, Clone)]
pub struct BondMatrix {
    location: TermLocation,
    matrix: Vec<f64>,
    shift: f64,
}

impl BondMatrix {
    /// Supply a matrix in the site's or edge's local basis. The model checks
    /// dimensions, symmetry, finiteness and positivity when compiling it.
    pub fn new(location: TermLocation, matrix: Vec<f64>, shift: f64) -> Self {
        Self {
            location,
            matrix,
            shift,
        }
    }

    fn compile(
        self,
        graph: &CsrGraph,
        space: &impl LocalHilbertSpace,
    ) -> Result<OperatorTerm, LatticeQmcError> {
        let sites = match self.location {
            TermLocation::Site(site) if site < graph.site_count() => vec![site],
            TermLocation::Edge(index) if index < graph.edge_count() => {
                let edge = graph.edge(index);
                vec![edge.source, edge.target]
            }
            location => {
                return Err(LatticeQmcError::InvalidModel(format!(
                    "matrix location {location:?} is outside the graph"
                )));
            }
        };
        let dimensions: Vec<_> = sites.iter().map(|&site| space.dimension(site)).collect();
        let dimension = dimensions.iter().product::<usize>();
        if dimension.checked_mul(dimension) != Some(self.matrix.len()) {
            return Err(LatticeQmcError::InvalidModel(format!(
                "matrix at {:?} needs {dimension} rows and columns",
                self.location
            )));
        }
        if !self.shift.is_finite() || self.matrix.iter().any(|entry| !entry.is_finite()) {
            return Err(LatticeQmcError::InvalidModel(format!(
                "matrix and shift at {:?} must be finite",
                self.location
            )));
        }

        let mut kinds = Vec::new();
        for input in 0..dimension {
            for output in 0..dimension {
                let entry = self.matrix[output * dimension + input];
                if entry != self.matrix[input * dimension + output] {
                    return Err(LatticeQmcError::InvalidModel(format!(
                        "matrix at {:?} is asymmetric at ({output}, {input})",
                        self.location
                    )));
                }
                let weight = if input == output {
                    self.shift - entry
                } else {
                    -entry
                };
                if weight < 0.0 || (input == output && weight == 0.0) {
                    return Err(LatticeQmcError::InvalidModel(format!(
                        "matrix at {:?} gives K[{output}, {input}] = {weight}; off-diagonal weights must be nonnegative and diagonal seeds strictly positive",
                        self.location
                    )));
                }
                if weight == 0.0 {
                    continue;
                }
                let legs = if let [_, target_dimension] = dimensions.as_slice() {
                    vec![
                        (input / target_dimension) as BasisState,
                        (output / target_dimension) as BasisState,
                        (input % target_dimension) as BasisState,
                        (output % target_dimension) as BasisState,
                    ]
                } else {
                    vec![input as BasisState, output as BasisState]
                };
                kinds.push(VertexKind::new(format!("{input}->{output}"), legs, weight)?);
            }
        }
        OperatorTerm::from_sparse(
            format!("{:?}", self.location),
            self.location,
            sites,
            dimensions,
            kinds,
            ScatteringPolicy::LowBounce,
            self.shift,
        )
    }
}

/// A sign-free Hamiltonian assembled from one- and two-site matrices.
///
/// `S` describes local state dimensions and statistics. `basis` names the
/// physical basis of those states, and the magnetization table supplies its
/// diagonal observable values. Other diagonal observables can be supplied to
/// the SSE measurement interface without modifying this catalog.
#[derive(Debug, Clone)]
pub struct BondMatrixModel<S> {
    name: String,
    basis: String,
    graph: CsrGraph,
    space: S,
    terms: Vec<OperatorTerm>,
    proposal_cdf: Vec<f64>,
    proposal_probabilities: Vec<f64>,
    constant_shift: f64,
    magnetization: Vec<Vec<f64>>,
}

impl<S: LocalHilbertSpace> BondMatrixModel<S> {
    /// Compile the matrices, preserving their order as operator-term indices.
    pub fn new(
        name: impl Into<String>,
        basis: impl Into<String>,
        graph: CsrGraph,
        space: S,
        matrices: Vec<BondMatrix>,
        magnetization: Vec<Vec<f64>>,
    ) -> Result<Self, LatticeQmcError> {
        let name = name.into();
        let basis = basis.into();
        if name.trim().is_empty() || basis.trim().is_empty() {
            return Err(LatticeQmcError::InvalidModel(
                "matrix model needs a model name and local basis label".into(),
            ));
        }
        validate_space(&graph, &space)?;
        if magnetization.len() != graph.site_count()
            || magnetization.iter().enumerate().any(|(site, values)| {
                values.len() != space.dimension(site) || values.iter().any(|x| !x.is_finite())
            })
        {
            return Err(LatticeQmcError::InvalidModel(
                "magnetization needs one finite value for each site and basis state".into(),
            ));
        }
        let terms = matrices
            .into_iter()
            .map(|matrix| matrix.compile(&graph, &space))
            .collect::<Result<Vec<_>, _>>()?;
        let compiled = compile_terms(&graph, &space, terms)?;
        if !compiled.constant_shift.is_finite() {
            return Err(LatticeQmcError::InvalidModel(
                "sum of matrix shifts must be finite".into(),
            ));
        }
        Ok(Self {
            name,
            basis,
            graph,
            space,
            terms: compiled.terms,
            proposal_cdf: compiled.proposal_cdf,
            proposal_probabilities: compiled.proposal_probabilities,
            constant_shift: compiled.constant_shift,
            magnetization,
        })
    }

    /// Label identifying the physical local basis of the input matrices.
    pub fn basis(&self) -> &str {
        &self.basis
    }
}

impl<S: LocalHilbertSpace> PositiveOperatorModel for BondMatrixModel<S> {
    type Space = S;

    fn name(&self) -> &str {
        &self.name
    }

    fn graph(&self) -> &CsrGraph {
        &self.graph
    }

    fn space(&self) -> &Self::Space {
        &self.space
    }

    fn terms(&self) -> &[OperatorTerm] {
        &self.terms
    }

    fn term(&self, term: usize) -> &OperatorTerm {
        &self.terms[term]
    }

    fn term_count(&self) -> usize {
        self.terms.len()
    }

    fn constant_shift(&self) -> f64 {
        self.constant_shift
    }

    fn term_probability(&self, term: usize) -> f64 {
        self.proposal_probabilities[term]
    }

    fn sample_term<R: Rng + ?Sized>(&self, rng: &mut R) -> Option<usize> {
        let u = rng.random::<f64>();
        let term = self.proposal_cdf.partition_point(|&value| value <= u);
        (term < self.terms.len()).then_some(term)
    }

    fn site_magnetization(&self, site: usize, state: BasisState) -> f64 {
        self.magnetization[site][usize::from(state)]
    }
}

pub(super) fn validate_space(
    graph: &CsrGraph,
    space: &impl LocalHilbertSpace,
) -> Result<(), LatticeQmcError> {
    if graph.site_count() == 0 || space.site_count() != graph.site_count() {
        return Err(LatticeQmcError::InvalidModel(
            "SSE needs one local space per graph site and at least one site".into(),
        ));
    }
    if space.statistics() == ParticleStatistics::Fermion {
        return Err(LatticeQmcError::InvalidModel(
            "positive bond-matrix SSE requires spin or bosonic local spaces".into(),
        ));
    }
    for site in 0..space.site_count() {
        let dimension = space.dimension(site);
        if !(2..=usize::from(BasisState::MAX) + 1).contains(&dimension) {
            return Err(LatticeQmcError::InvalidModel(format!(
                "site {site} has unsupported local dimension {dimension}"
            )));
        }
    }
    Ok(())
}
