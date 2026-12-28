//! Owned Carlo.rs adapter for independent static Bernoulli percolation.

use core::fmt;

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;

use super::recording::record_component_analysis;
use super::{
    analyze_winding, BondBernoulli, BoundaryQuery, ComponentWorkspace, MixedBernoulli,
    ObservablePlan, ObservablePlanError, OccupationLaw, Probability, ProbabilityField,
    SamplingError, SiteBernoulli, StaticConfiguration, StaticObservable, WindingWorkspace,
};
use crate::classical_mc::{build_lattice_from_params, parse_bool, parse_param};
use crate::{
    build_chain_with_embedding, build_hypercubic_with_embedding, build_square_with_embedding,
    build_triangular_with_embedding, CsrLattice, GraphView, LatticeEmbedding, PeriodicEmbedding,
    UndirectedGraphView,
};

/// Static Bernoulli occupation law used only at the owned runtime-adapter
/// boundary: one uniform probability per sampled domain, or one validated
/// [`Probability`] per vertex and/or per physical edge (N1).
///
/// The heterogeneous variants own their fields (`Vec<Probability>`), because
/// [`StaticPercolationMC`] owns its law with no lifetime; the constructors
/// accept owned vectors or borrowed slices through `impl Into<Vec<_>>`.
/// Field lengths are validated against the adapter topology in
/// [`StaticPercolationMC::new`], so the per-sweep domain checks inside the
/// F2 sampler can never fail for a constructed adapter. The values themselves
/// are validated by construction ([`Probability::new`]).
#[derive(Clone, Debug, PartialEq)]
pub enum StaticLaw {
    Site {
        probability: Probability,
    },
    Bond {
        probability: Probability,
    },
    Mixed {
        site_probability: Probability,
        bond_probability: Probability,
    },
    SiteHeterogeneous {
        probabilities: Vec<Probability>,
    },
    BondHeterogeneous {
        probabilities: Vec<Probability>,
    },
    MixedHeterogeneous {
        site_probabilities: Vec<Probability>,
        bond_probabilities: Vec<Probability>,
    },
}

impl StaticLaw {
    pub fn site(probability: f64) -> Result<Self, StaticPercolationError> {
        Ok(Self::Site {
            probability: Probability::new(probability)
                .map_err(|source| StaticPercolationError::Probability("p", source))?,
        })
    }

    pub fn bond(probability: f64) -> Result<Self, StaticPercolationError> {
        Ok(Self::Bond {
            probability: Probability::new(probability)
                .map_err(|source| StaticPercolationError::Probability("p", source))?,
        })
    }

    pub fn mixed(
        site_probability: f64,
        bond_probability: f64,
    ) -> Result<Self, StaticPercolationError> {
        Ok(Self::Mixed {
            site_probability: Probability::new(site_probability)
                .map_err(|source| StaticPercolationError::Probability("p_site", source))?,
            bond_probability: Probability::new(bond_probability)
                .map_err(|source| StaticPercolationError::Probability("p_bond", source))?,
        })
    }

    /// One independent occupation probability per vertex (N1 heterogeneous
    /// site percolation). Cannot fail: each value is already a validated
    /// [`Probability`]; the vertex count is checked against the adapter
    /// topology in [`StaticPercolationMC::new`].
    pub fn site_heterogeneous(probabilities: impl Into<Vec<Probability>>) -> Self {
        Self::SiteHeterogeneous {
            probabilities: probabilities.into(),
        }
    }

    /// One independent occupation probability per physical edge (N1
    /// heterogeneous bond percolation), indexed by dense edge ID.
    pub fn bond_heterogeneous(probabilities: impl Into<Vec<Probability>>) -> Self {
        Self::BondHeterogeneous {
            probabilities: probabilities.into(),
        }
    }

    /// One independent occupation probability per vertex and per physical
    /// edge (N1 heterogeneous mixed percolation); a bond connects only when
    /// it is open and both endpoint sites are open.
    pub fn mixed_heterogeneous(
        site_probabilities: impl Into<Vec<Probability>>,
        bond_probabilities: impl Into<Vec<Probability>>,
    ) -> Self {
        Self::MixedHeterogeneous {
            site_probabilities: site_probabilities.into(),
            bond_probabilities: bond_probabilities.into(),
        }
    }
}

impl<G: UndirectedGraphView> OccupationLaw<G> for StaticLaw {
    type Error = SamplingError;

    fn sample<R: Rng + ?Sized>(
        &mut self,
        graph: &G,
        configuration: &mut StaticConfiguration,
        rng: &mut R,
    ) -> Result<(), SamplingError> {
        match self {
            Self::Site { probability } => {
                SiteBernoulli::new((*probability).into()).sample(graph, configuration, rng)
            }
            Self::Bond { probability } => {
                BondBernoulli::new((*probability).into()).sample(graph, configuration, rng)
            }
            Self::Mixed {
                site_probability,
                bond_probability,
            } => MixedBernoulli::new((*site_probability).into(), (*bond_probability).into())
                .sample(graph, configuration, rng),
            Self::SiteHeterogeneous { probabilities } => SiteBernoulli::new(
                ProbabilityField::Borrowed(probabilities),
            )
            .sample(graph, configuration, rng),
            Self::BondHeterogeneous { probabilities } => BondBernoulli::new(
                ProbabilityField::Borrowed(probabilities),
            )
            .sample(graph, configuration, rng),
            Self::MixedHeterogeneous {
                site_probabilities,
                bond_probabilities,
            } => MixedBernoulli::new(
                ProbabilityField::Borrowed(site_probabilities),
                ProbabilityField::Borrowed(bond_probabilities),
            )
            .sample(graph, configuration, rng),
        }
    }

    /// Validate every heterogeneous field length against the adapter topology.
    /// The error reuses the F2 [`SamplingError`] vocabulary so adapter and
    /// law-level rejections report identical typed diagnostics.
    fn validate_domain(&self, vertices: usize, edges: usize) -> Result<(), SamplingError> {
        let check = |entity: &'static str, probabilities: &[Probability], expected: usize| {
            if probabilities.len() == expected {
                Ok(())
            } else {
                Err(SamplingError::ProbabilityFieldLength {
                    entity,
                    expected,
                    actual: probabilities.len(),
                })
            }
        };
        match self {
            Self::SiteHeterogeneous { probabilities } => check("vertex", probabilities, vertices),
            Self::BondHeterogeneous { probabilities } => check("edge", probabilities, edges),
            Self::MixedHeterogeneous {
                site_probabilities,
                bond_probabilities,
            } => check("vertex", site_probabilities, vertices)
                .and_then(|()| check("edge", bond_probabilities, edges)),
            Self::Site { .. } | Self::Bond { .. } | Self::Mixed { .. } => Ok(()),
        }
    }
}

/// Generic owned percolation adapter for independent occupation laws on a
/// [`CsrLattice`].
///
/// One `sweep()` asks the law for one complete realization and the following
/// `measure()` analyzes it and records the plan. Configure
/// `thermalization_sweeps = 0`; the adapter cannot see scheduler configuration
/// and therefore cannot enforce this runtime setting.
///
/// [`StaticLaw`] is the built-in preset ([`StaticPercolationMC`]). A custom
/// law implements [`OccupationLaw<CsrLattice>`] with `Error = SamplingError`,
/// the F2 law-error vocabulary: the adapter constructor surfaces
/// `validate_domain` rejections as [`StaticPercolationError::LawDomain`] and
/// `sweep` treats a post-validation sampling error as a contract violation
/// (a panic, exactly as the uniform preset did). [`Self::correlated`]
/// preserves the correlated preset's geometry checks and scheduler name.
pub struct PercolationAdapter<L = StaticLaw> {
    name: &'static str,
    lattice: CsrLattice,
    embedding: Option<LatticeEmbedding>,
    law: L,
    configuration: StaticConfiguration,
    workspace: ComponentWorkspace,
    winding_workspace: WindingWorkspace,
    plan: ObservablePlan,
}

/// Compatibility name for the uniform/heterogeneous Bernoulli preset.
pub type StaticPercolationMC<L = StaticLaw> = PercolationAdapter<L>;

impl<L> PercolationAdapter<L>
where
    L: OccupationLaw<CsrLattice, Error = SamplingError>,
{
    pub fn new(
        lattice: CsrLattice,
        law: L,
        plan: ObservablePlan,
    ) -> Result<Self, StaticPercolationError> {
        if plan.requests_winding() {
            return Err(StaticPercolationError::WindingWithoutEmbedding);
        }
        Self::from_parts(lattice, None, law, plan)
    }

    /// Constructs the adapter with a periodic embedding so the plan may
    /// request the W2 winding observables (`Wrapping`, `WindingRank`).
    ///
    /// The embedding must be the table for exactly this lattice: the edge
    /// count must match, every physical edge must expose a displacement from
    /// both endpoints, and the displacement magnitudes must pass a static
    /// overflow gate (`max |component| * (2V + 2) <= i32::MAX`, bounding every
    /// `i32` potential sum this adapter can produce), because the infallible
    /// `measure()` cannot surface the analyzer's typed overflow errors. The
    /// gate covers potential sums, not the checked basis-echelon combinations
    /// inside the analyzer: builder embeddings (unit displacements) cannot
    /// overflow either, while a crafted table that passes the gate could in
    /// principle overflow a basis combination and panic loudly instead of
    /// wrapping — use the core [`analyze_winding`] for adversarial tables.
    pub fn with_embedding(
        lattice: CsrLattice,
        embedding: LatticeEmbedding,
        law: L,
        plan: ObservablePlan,
    ) -> Result<Self, StaticPercolationError> {
        Self::from_parts(lattice, Some(embedding), law, plan)
    }

    fn from_parts(
        lattice: CsrLattice,
        embedding: Option<LatticeEmbedding>,
        law: L,
        plan: ObservablePlan,
    ) -> Result<Self, StaticPercolationError> {
        lattice
            .validate()
            .map_err(|error| StaticPercolationError::Topology(error.to_string()))?;
        OccupationLaw::<CsrLattice>::validate_domain(
            &law,
            lattice.vertex_count(),
            lattice.edge_count(),
        )
        .map_err(StaticPercolationError::LawDomain)?;
        Self::prepare(lattice, embedding, law, plan, "StaticPercolation")
    }
}

impl PercolationAdapter<super::CorrelatedSiteLaw> {
    /// Use the correlated preset's topology, field and plan contracts.
    /// Materialize the site mask before the first scheduler sweep.
    pub fn correlated(
        lattice: CsrLattice,
        law: super::CorrelatedSiteLaw,
        plan: ObservablePlan,
    ) -> Result<Self, super::CorrelatedError> {
        use super::CorrelatedError;
        if plan.requests_winding() {
            return Err(CorrelatedError::WindingUnsupported);
        }
        lattice
            .validate()
            .map_err(|error| CorrelatedError::Topology(error.to_string()))?;
        if lattice.vertex_count() != law.spec().vertices() {
            return Err(CorrelatedError::GeometryMismatch {
                expected: law.spec().vertices(),
                actual: lattice.vertex_count(),
            });
        }
        let mut adapter = Self::prepare(lattice, None, law, plan, "CorrelatedPercolation")
            .map_err(|error| match error {
                StaticPercolationError::Observable(source) => CorrelatedError::Observable(source),
                StaticPercolationError::QueryDomain {
                    query,
                    expected,
                    actual,
                } => CorrelatedError::QueryDomain {
                    query,
                    expected,
                    actual,
                },
                StaticPercolationError::Capacity => CorrelatedError::Capacity,
                _ => unreachable!(
                    "no embedding or law checks during correlated workspace preparation"
                ),
            })?;
        adapter.configuration.vertex_mask_mut().dense_mut();
        Ok(adapter)
    }
}

impl<L> PercolationAdapter<L> {
    fn prepare(
        lattice: CsrLattice,
        embedding: Option<LatticeEmbedding>,
        law: L,
        plan: ObservablePlan,
        name: &'static str,
    ) -> Result<Self, StaticPercolationError> {
        plan.validate(lattice.vertex_count())
            .map_err(StaticPercolationError::Observable)?;
        for (index, query) in plan.boundary_queries().iter().enumerate() {
            if query.vertex_count() != lattice.vertex_count() {
                return Err(StaticPercolationError::QueryDomain {
                    query: index,
                    expected: lattice.vertex_count(),
                    actual: query.vertex_count(),
                });
            }
        }
        let dimensions = embedding
            .as_ref()
            .map_or(0, |table| table.periodic_dimensions().max(1));
        if let Some(table) = &embedding {
            if table.edge_count() != lattice.edge_count() {
                return Err(StaticPercolationError::EmbeddingMismatch {
                    expected: lattice.edge_count(),
                    actual: table.edge_count(),
                });
            }
            let max_displacement = max_abs_displacement(&lattice, table)?;
            let bound = i64::from(max_displacement) * (2 * lattice.vertex_count() as i64 + 2);
            if max_displacement > 0 && bound > i64::from(i32::MAX) {
                return Err(StaticPercolationError::EmbeddingMagnitude {
                    max_displacement,
                    vertices: lattice.vertex_count(),
                });
            }
        }
        let configuration = StaticConfiguration::new(lattice.vertex_count(), lattice.edge_count());
        let mut workspace = ComponentWorkspace::new();
        workspace
            .prepare(lattice.vertex_count(), plan.boundary_queries().len(), false)
            .map_err(|_| StaticPercolationError::Capacity)?;
        let mut winding_workspace = WindingWorkspace::new();
        if embedding.is_some() {
            winding_workspace
                .prepare(lattice.vertex_count(), dimensions)
                .map_err(|_| StaticPercolationError::Capacity)?;
        }
        Ok(Self {
            name,
            lattice,
            embedding,
            law,
            configuration,
            workspace,
            winding_workspace,
            plan,
        })
    }

    pub const fn lattice(&self) -> &CsrLattice {
        &self.lattice
    }

    /// The periodic embedding this adapter analyzes winding against, when one
    /// was supplied ([`Self::with_embedding`] or `pbc = true` parameter-built
    /// topologies with winding observables).
    pub fn embedding(&self) -> Option<&LatticeEmbedding> {
        self.embedding.as_ref()
    }

    pub const fn law(&self) -> &L {
        &self.law
    }

    pub const fn configuration(&self) -> &StaticConfiguration {
        &self.configuration
    }

    pub const fn observable_plan(&self) -> &ObservablePlan {
        &self.plan
    }
}

/// Largest absolute displacement component over all edges and endpoints,
/// paired-endpoint checked along the way.
fn max_abs_displacement(
    lattice: &CsrLattice,
    embedding: &LatticeEmbedding,
) -> Result<i32, StaticPercolationError> {
    let mut max_component = 0i32;
    for edge_index in 0..lattice.edge_count() {
        let edge = lattice.edge_id(edge_index).expect("dense edge index");
        let [source, target] = lattice.edge_endpoints(edge);
        for endpoint in [source, target] {
            let displacement = embedding
                .edge_displacement(edge, endpoint)
                .ok_or(StaticPercolationError::EmbeddingEndpoints { edge: edge_index })?;
            for component in displacement.iter() {
                max_component = max_component.max(component.abs());
            }
        }
    }
    Ok(max_component)
}

impl<L> MonteCarlo for PercolationAdapter<L>
where
    L: OccupationLaw<CsrLattice>,
    L::Error: fmt::Debug,
{
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.law
            .sample(&self.lattice, &mut self.configuration, &mut ctx.rng)
            .expect("constructor validated static-law domains");
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        // The winding scan runs only when the plan requests a winding
        // observable: an embedding supplied without one costs nothing per
        // sweep (the plan would ignore the summary anyway).
        let winding = if self.plan.requests_winding() {
            Some(
                analyze_winding(
                    &self.lattice,
                    self.embedding
                        .as_ref()
                        .expect("winding plans pair with an embedding"),
                    &self.configuration,
                    &self.configuration,
                    &mut self.winding_workspace,
                )
                .expect(
                    "constructor validated embedding domains and potential-sum magnitudes; \
                     builder embeddings (unit displacements) cannot overflow",
                )
                .summary(),
            )
        } else {
            None
        };
        record_component_analysis(
            &self.lattice,
            &self.configuration,
            &self.configuration,
            &self.plan,
            &mut self.workspace,
            winding,
            ctx,
        );
    }

    fn name(&self) -> &'static str {
        self.name
    }
}

impl FromParams for PercolationAdapter<StaticLaw> {
    fn validate_params(params: &Params) -> Result<(), CarloError> {
        parse_law(params)?;
        let observables = parse_observables(params)?;
        parse_index_list(params, "spanning_from")?;
        parse_index_list(params, "spanning_to")?;
        // Validate the full parameter-built topology and boundary sets here
        // as well, so `validate_params` accepts exactly what `from_params`
        // accepts (mirroring the `ClassicalMC` adapters).
        let pbc = parse_bool(params, "pbc", false)?;
        let (lattice, embedding) = build_topology_from_params(params, pbc, &observables)?;
        let _ = embedding;
        resolve_spanning_sets(params, &lattice)?;
        Ok(())
    }

    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let law = parse_law(params)?;
        let pbc = parse_bool(params, "pbc", false)?;
        let observables = parse_observables(params)?;
        let (lattice, embedding) = build_topology_from_params(params, pbc, &observables)?;
        let (from, to) = resolve_spanning_sets(params, &lattice)?;
        let query = BoundaryQuery::new(&lattice, &from, &to)
            .map_err(|error| invalid("spanning_from", error))?;
        let plan = ObservablePlan::new(observables, vec![query]);
        let adapter = match embedding.filter(|_| plan.requests_winding()) {
            Some(embedding) => StaticPercolationMC::with_embedding(lattice, embedding, law, plan),
            None => StaticPercolationMC::new(lattice, law, plan),
        };
        adapter.map_err(|error| invalid("percolation", error))
    }
}

/// Positive lattice dimension parameter with `default` fallback.
fn positive_dimension(params: &Params, name: &str, default: usize) -> Result<usize, CarloError> {
    let value = parse_param::<usize>(params, name)?.unwrap_or(default);
    if value == 0 {
        Err(invalid(name, "dimension must be positive"))
    } else {
        Ok(value)
    }
}

/// Parameter-path topology with its periodic embedding where one exists.
///
/// Mirrors [`build_lattice_from_params`] branch for branch (the embedding
/// builders reproduce the plain builders' lattices bit-for-bit) and attaches
/// the W1 displacement table exactly when `pbc` builds one. When the
/// observables request winding but the topology has no embedding (open
/// boundaries, or honeycomb/kagome whose embeddings do not exist), the
/// request is rejected loudly.
fn build_topology_from_params(
    params: &Params,
    pbc: bool,
    observables: &[StaticObservable],
) -> Result<(CsrLattice, Option<LatticeEmbedding>), CarloError> {
    let needs_embedding = observables
        .iter()
        .any(|observable| observable.needs_embedding());
    if !pbc {
        return open_topology(build_lattice_from_params(params, false)?, needs_embedding);
    }
    let lattice_type = lattice_type_from_params(params);
    let embedded = match lattice_type.as_str() {
        "chain" => embedded_chain(params),
        "square" => embedded_square(params),
        "cubic" => embedded_cubic(params),
        "hypercubic" => embedded_hypercubic(params),
        "triangular" => embedded_triangular(params),
        _ => return open_topology(build_lattice_from_params(params, true)?, needs_embedding),
    }?;
    Ok((embedded.0, Some(embedded.1)))
}

fn open_topology(
    lattice: CsrLattice,
    needs_embedding: bool,
) -> Result<(CsrLattice, Option<LatticeEmbedding>), CarloError> {
    if needs_embedding {
        Err(invalid(
            "observables",
            "winding observables require an embedded periodic topology: \
             set pbc=true with lattice_type chain, square, cubic, hypercubic, or triangular \
             (honeycomb/kagome embeddings do not exist)",
        ))
    } else {
        Ok((lattice, None))
    }
}

fn lattice_type_from_params(params: &Params) -> String {
    let inferred = if params.contains("Lx") {
        "hypercubic"
    } else {
        "chain"
    };
    params
        .get::<String>("lattice_type")
        .unwrap_or_else(|| inferred.to_string())
        .to_ascii_lowercase()
}

fn embedding_param_error(error: crate::EmbeddingError) -> CarloError {
    invalid("pbc", error)
}

fn embedded_chain(params: &Params) -> Result<(CsrLattice, LatticeEmbedding), CarloError> {
    let length = if params.contains("L") {
        positive_dimension(params, "L", 10)?
    } else {
        positive_dimension(params, "Lx", 10)?
    };
    build_chain_with_embedding(length, true).map_err(embedding_param_error)
}

fn embedded_square(params: &Params) -> Result<(CsrLattice, LatticeEmbedding), CarloError> {
    let lx = positive_dimension(params, "Lx", 4)?;
    let ly = positive_dimension(params, "Ly", lx)?;
    build_square_with_embedding(lx, ly, true).map_err(embedding_param_error)
}

fn embedded_cubic(params: &Params) -> Result<(CsrLattice, LatticeEmbedding), CarloError> {
    let dimensions = cubic_dimensions(params)?;
    build_hypercubic_with_embedding(
        &dimensions,
        &[
            crate::BondType::CubicX,
            crate::BondType::CubicY,
            crate::BondType::CubicZ,
        ],
        true,
    )
    .map_err(embedding_param_error)
}

fn cubic_dimensions(params: &Params) -> Result<[usize; 3], CarloError> {
    let lx = positive_dimension(params, "Lx", 4)?;
    let ly = positive_dimension(params, "Ly", lx)?;
    let lz = positive_dimension(params, "Lz", lx)?;
    Ok([lx, ly, lz])
}

fn embedded_hypercubic(params: &Params) -> Result<(CsrLattice, LatticeEmbedding), CarloError> {
    if !params.contains("Lx") {
        return build_chain_with_embedding(positive_dimension(params, "L", 10)?, true)
            .map_err(embedding_param_error);
    }
    let lx = positive_dimension(params, "Lx", 4)?;
    let ly = positive_dimension(params, "Ly", lx)?;
    if params.contains("Lz") {
        let lz = positive_dimension(params, "Lz", lx)?;
        return build_hypercubic_with_embedding(
            &[lx, ly, lz],
            &[
                crate::BondType::CubicX,
                crate::BondType::CubicY,
                crate::BondType::CubicZ,
            ],
            true,
        )
        .map_err(embedding_param_error);
    }
    build_square_with_embedding(lx, ly, true).map_err(embedding_param_error)
}

fn embedded_triangular(params: &Params) -> Result<(CsrLattice, LatticeEmbedding), CarloError> {
    let lx = positive_dimension(params, "Lx", 4)?;
    let ly = positive_dimension(params, "Ly", lx)?;
    if lx < 2 || ly < 2 {
        return Err(invalid(
            "Lx/Ly",
            "triangular lattice requires both dimensions >= 2",
        ));
    }
    build_triangular_with_embedding(lx, ly).map_err(embedding_param_error)
}

pub(crate) fn parse_law(params: &Params) -> Result<StaticLaw, CarloError> {
    let mode = parse_param::<String>(params, "mode")?.unwrap_or_else(|| "site".to_string());
    let probability = |name: &str| -> Result<f64, CarloError> {
        parse_param::<f64>(params, name)?
            .ok_or_else(|| invalid(name, "missing required occupation probability"))
    };
    match mode.as_str() {
        "site" | "bond" => {
            if params.contains("p_site") || params.contains("p_bond") {
                return Err(invalid(
                    "p_site",
                    "pure modes accept only `p`, not `p_site` or `p_bond`",
                ));
            }
            let p = probability("p")?;
            if mode == "site" {
                StaticLaw::site(p)
            } else {
                StaticLaw::bond(p)
            }
            .map_err(|error| invalid("p", error))
        }
        "site-bond" => {
            if params.contains("p") {
                return Err(invalid(
                    "p",
                    "mixed mode accepts only `p_site` and `p_bond`",
                ));
            }
            StaticLaw::mixed(probability("p_site")?, probability("p_bond")?)
                .map_err(|error| invalid("p_site", error))
        }
        _ => Err(invalid("mode", "expected `site`, `bond`, or `site-bond`")),
    }
}

pub(crate) fn parse_observables(params: &Params) -> Result<Vec<StaticObservable>, CarloError> {
    let Some(raw) = parse_param::<String>(params, "observables")? else {
        return Ok(vec![
            StaticObservable::ActiveVertexCount,
            StaticObservable::ActiveEdgeCount,
            StaticObservable::ComponentCount,
            StaticObservable::LargestSize,
            StaticObservable::GiantFraction,
            StaticObservable::RawSecondMoment,
            StaticObservable::FiniteClusterSusceptibility,
        ]);
    };
    if raw.trim().is_empty() {
        return Err(invalid("observables", "selection must not be empty"));
    }
    raw.split(',')
        .map(|token| match token.trim() {
            "active-vertices" => Ok(StaticObservable::ActiveVertexCount),
            "active-edges" => Ok(StaticObservable::ActiveEdgeCount),
            "components" => Ok(StaticObservable::ComponentCount),
            "largest-size" => Ok(StaticObservable::LargestSize),
            "giant-fraction" => Ok(StaticObservable::GiantFraction),
            "raw-second-moment" => Ok(StaticObservable::RawSecondMoment),
            "finite-cluster-susceptibility" => Ok(StaticObservable::FiniteClusterSusceptibility),
            "wrapping" => Ok(StaticObservable::Wrapping),
            "winding-rank" => Ok(StaticObservable::WindingRank),
            token => Err(invalid(
                "observables",
                format!("unknown observable `{token}`"),
            )),
        })
        .collect()
}

pub(crate) fn resolve_spanning_sets(
    params: &Params,
    lattice: &CsrLattice,
) -> Result<(Vec<usize>, Vec<usize>), CarloError> {
    match (
        parse_index_list(params, "spanning_from")?,
        parse_index_list(params, "spanning_to")?,
    ) {
        (Some(from), Some(to)) => return Ok((from, to)),
        (Some(_), None) | (None, Some(_)) => {
            return Err(invalid(
                "spanning_to",
                "`spanning_from` and `spanning_to` must be given together",
            ));
        }
        (None, None) => {}
    }
    let inferred = if params.contains("Lx") {
        "hypercubic"
    } else {
        "chain"
    };
    let lattice_type = params
        .get::<String>("lattice_type")
        .unwrap_or_else(|| inferred.to_string())
        .to_ascii_lowercase();
    match lattice_type.as_str() {
        "chain" if lattice.vertex_count() > 0 => Ok((vec![0], vec![lattice.vertex_count() - 1])),
        "square" => square_columns(params, lattice.vertex_count()),
        "hypercubic" if params.contains("Lx") && !params.contains("Lz") => {
            square_columns(params, lattice.vertex_count())
        }
        _ => Err(invalid(
            "spanning_from",
            format!("lattice type `{lattice_type}` requires explicit boundary sets"),
        )),
    }
}

fn square_columns(
    params: &Params,
    vertices: usize,
) -> Result<(Vec<usize>, Vec<usize>), CarloError> {
    let lx = parse_param::<usize>(params, "Lx")?.unwrap_or(4);
    let ly = parse_param::<usize>(params, "Ly")?.unwrap_or(lx);
    if lx == 0 || ly == 0 || lx.checked_mul(ly) != Some(vertices) {
        return Err(invalid("Lx", "square dimensions do not match topology"));
    }
    Ok((
        (0..ly).map(|row| row * lx).collect(),
        (0..ly).map(|row| row * lx + lx - 1).collect(),
    ))
}

fn parse_index_list(params: &Params, name: &str) -> Result<Option<Vec<usize>>, CarloError> {
    let Some(raw) = parse_param::<String>(params, name)? else {
        return Ok(None);
    };
    if raw.trim().is_empty() {
        return Err(invalid(name, "site list must not be empty"));
    }
    raw.split(',')
        .map(|token| {
            let token = token.trim();
            if token.is_empty() {
                return Err(invalid(name, "site list contains an empty entry"));
            }
            token
                .parse::<usize>()
                .map_err(|_| invalid(name, format!("cannot parse site index `{token}`")))
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

fn invalid(field: impl Into<String>, reason: impl fmt::Display) -> CarloError {
    CarloError::InvalidConfig {
        field: field.into(),
        reason: reason.to_string(),
    }
}

#[derive(Debug)]
pub enum StaticPercolationError {
    Probability(&'static str, super::ProbabilityError),
    Topology(String),
    LawDomain(SamplingError),
    Observable(ObservablePlanError),
    QueryDomain {
        query: usize,
        expected: usize,
        actual: usize,
    },
    /// The plan requests winding observables but no periodic embedding was
    /// supplied: an open/non-embedded graph has no wrapping answer at all.
    WindingWithoutEmbedding,
    /// The embedding table was built for a different edge count.
    EmbeddingMismatch {
        expected: usize,
        actual: usize,
    },
    /// The embedding has no displacement for one endpoint of a physical edge:
    /// the table does not describe this lattice.
    EmbeddingEndpoints {
        edge: usize,
    },
    /// Displacement magnitudes cannot be guaranteed inside `i32` for this
    /// topology; the infallible per-sweep measure cannot surface the
    /// analyzer's typed overflow errors.
    EmbeddingMagnitude {
        max_displacement: i32,
        vertices: usize,
    },
    Capacity,
}

impl fmt::Display for StaticPercolationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Probability(name, source) => write!(formatter, "invalid `{name}`: {source}"),
            Self::Topology(reason) => write!(formatter, "invalid topology: {reason}"),
            Self::LawDomain(source) => {
                write!(formatter, "static-law domain mismatch: {source}")
            }
            Self::Observable(source) => write!(formatter, "invalid observable plan: {source}"),
            Self::QueryDomain {
                query,
                expected,
                actual,
            } => write!(
                formatter,
                "boundary query {query} has V={actual}; adapter topology has V={expected}"
            ),
            Self::WindingWithoutEmbedding => write!(
                formatter,
                "winding observables require a periodic embedding; construct with \
                 `StaticPercolationMC::with_embedding` or a pbc=true parameter topology"
            ),
            Self::EmbeddingMismatch { expected, actual } => write!(
                formatter,
                "embedding carries {actual} edges, adapter topology has {expected}"
            ),
            Self::EmbeddingEndpoints { edge } => write!(
                formatter,
                "embedding has no displacement for an endpoint of edge {edge}"
            ),
            Self::EmbeddingMagnitude {
                max_displacement,
                vertices,
            } => write!(
                formatter,
                "max displacement {max_displacement} with V={vertices} cannot guarantee \
                 i32 potential sums; use the core winding analyzer for typed overflow errors"
            ),
            Self::Capacity => formatter.write_str("could not reserve component workspace"),
        }
    }
}

impl std::error::Error for StaticPercolationError {}

#[cfg(test)]
mod tests {
    use super::*;
    use carlo_rs::{FromParams, RayonBackend, RunConfig, Scheduler};
    use rand::SeedableRng;

    fn rng() -> Xoshiro256PlusPlus {
        Xoshiro256PlusPlus::seed_from_u64(7)
    }

    fn square_params() -> Params {
        let mut params = Params::new();
        params.set("lattice_type", "square");
        params.set("Lx", 2);
        params.set("Ly", 2);
        params.set("p", 0.5);
        params
    }

    fn probability(value: f64) -> Probability {
        Probability::new(value).expect("test probability")
    }

    fn square_lattice() -> CsrLattice {
        crate::build_square(2, 2, false)
    }

    fn full_plan(lattice: &CsrLattice) -> ObservablePlan {
        let query = BoundaryQuery::new(lattice, &[0, 2], &[1, 3]).expect("test boundary query");
        ObservablePlan::all(vec![query])
    }

    #[test]
    fn heterogeneous_laws_construct_from_owned_and_borrowed_fields() {
        let lattice = square_lattice();
        let plan = full_plan(&lattice);
        let site_values = [0.1, 0.9, 0.4, 0.65].map(probability);
        let adapter = StaticPercolationMC::new(
            lattice.clone(),
            StaticLaw::site_heterogeneous(&site_values[..]),
            plan.clone(),
        )
        .expect("borrowed site field matches V=4");
        assert_eq!(
            adapter.law(),
            &StaticLaw::site_heterogeneous(site_values.to_vec())
        );

        let bond_values = [0.2, 0.75, 0.5, 0.35].map(probability);
        let adapter = StaticPercolationMC::new(
            lattice.clone(),
            StaticLaw::bond_heterogeneous(bond_values.to_vec()),
            plan.clone(),
        )
        .expect("owned bond field matches E=4");
        assert_eq!(
            adapter.law(),
            &StaticLaw::bond_heterogeneous(bond_values.to_vec())
        );

        let adapter = StaticPercolationMC::new(
            lattice,
            StaticLaw::mixed_heterogeneous(site_values.to_vec(), &bond_values[..]),
            plan,
        )
        .expect("mixed fields match V=4 and E=4");
        assert_eq!(
            adapter.law(),
            &StaticLaw::mixed_heterogeneous(site_values.to_vec(), bond_values.to_vec())
        );
    }

    #[test]
    fn heterogeneous_length_mismatches_are_typed_rejections() {
        let lattice = square_lattice();
        let plan = full_plan(&lattice);
        let wrong_site = StaticLaw::site_heterogeneous(vec![probability(0.5); 3]);
        assert!(matches!(
            StaticPercolationMC::new(lattice.clone(), wrong_site, plan.clone())
                .err()
                .expect("short site field is rejected"),
            StaticPercolationError::LawDomain(SamplingError::ProbabilityFieldLength {
                entity: "vertex",
                expected: 4,
                actual: 3,
            })
        ));
        let wrong_bond = StaticLaw::bond_heterogeneous(vec![probability(0.5); 5]);
        assert!(matches!(
            StaticPercolationMC::new(lattice.clone(), wrong_bond, plan.clone())
                .err()
                .expect("long bond field is rejected"),
            StaticPercolationError::LawDomain(SamplingError::ProbabilityFieldLength {
                entity: "edge",
                expected: 4,
                actual: 5,
            })
        ));
        // The vertex field is checked first; a wrong bond length alone is
        // still reported against the edge domain.
        let wrong_both = StaticLaw::mixed_heterogeneous(vec![probability(0.5); 4], vec![]);
        assert!(matches!(
            StaticPercolationMC::new(lattice.clone(), wrong_both, plan.clone())
                .err()
                .expect("empty mixed bond field is rejected"),
            StaticPercolationError::LawDomain(SamplingError::ProbabilityFieldLength {
                entity: "edge",
                expected: 4,
                actual: 0,
            })
        ));
        let empty_site = StaticLaw::site_heterogeneous(Vec::new());
        assert!(matches!(
            StaticPercolationMC::new(lattice, empty_site, plan)
                .err()
                .expect("empty site field is rejected"),
            StaticPercolationError::LawDomain(_)
        ));
    }

    #[test]
    fn invalid_probabilities_cannot_reach_the_heterogeneous_adapter() {
        // The heterogeneous constructors take pre-validated `Probability`
        // values, so the invalid-probability gate stays at `Probability::new`
        // (typed `ProbabilityError`); no unvalidated f64 path exists into the
        // adapter.
        for value in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            assert!(Probability::new(value).is_err(), "accepted {value}");
        }
    }

    #[test]
    fn winding_observables_require_and_validate_an_embedding() {
        let (lattice, embedding) =
            crate::build_square_with_embedding(3, 3, true).expect("torus embedding");
        let law = || StaticLaw::bond(1.0).expect("test law");
        let wrapping = || {
            ObservablePlan::new(
                [StaticObservable::Wrapping, StaticObservable::WindingRank],
                Vec::new(),
            )
        };

        // Plan requests winding, adapter has no embedding: typed rejection.
        assert!(matches!(
            StaticPercolationMC::new(lattice.clone(), law(), wrapping())
                .err()
                .expect("winding without embedding is rejected"),
            StaticPercolationError::WindingWithoutEmbedding
        ));

        // Correct pairing constructs and exposes the embedding.
        let adapter = StaticPercolationMC::with_embedding(
            lattice.clone(),
            embedding.clone(),
            law(),
            wrapping(),
        )
        .expect("validated embedding pairs with winding plan");
        assert!(adapter.embedding().is_some());

        // Embedding built for a different edge count: typed rejection.
        let (other, other_embedding) =
            crate::build_square_with_embedding(2, 2, true).expect("other torus");
        drop(other);
        assert!(matches!(
            StaticPercolationMC::with_embedding(
                lattice.clone(),
                other_embedding,
                law(),
                wrapping()
            )
            .err()
            .expect("edge-count mismatch is rejected"),
            StaticPercolationError::EmbeddingMismatch {
                expected: 18,
                actual: 8
            }
        ));

        // Adversarial magnitudes cannot be guaranteed inside i32: typed
        // rejection instead of a possible panic in the infallible measure().
        let big =
            crate::LatticeEmbedding::try_from_edge_displacements(&lattice, 2, &[1_000_000_000; 36])
                .expect("table shape is valid");
        assert!(matches!(
            StaticPercolationMC::with_embedding(lattice, big, law(), wrapping())
                .err()
                .expect("magnitude gate rejects"),
            StaticPercolationError::EmbeddingMagnitude { .. }
        ));
    }

    #[test]
    fn embedding_with_a_plain_plan_skips_the_winding_scan() {
        let (lattice, embedding) =
            crate::build_square_with_embedding(3, 3, true).expect("torus embedding");
        let plan = ObservablePlan::new([StaticObservable::ComponentCount], Vec::new());
        let mut adapter = StaticPercolationMC::with_embedding(
            lattice.clone(),
            embedding.clone(),
            StaticLaw::bond(1.0).expect("test law"),
            plan,
        )
        .expect("embedding with a plain plan is accepted");
        assert!(adapter.embedding().is_some());
        let mut ctx = carlo_rs::Context::new_with_binsize(rng(), 0, 4);
        adapter.sweep(&mut ctx);
        adapter.measure(&mut ctx);
        let values = ctx.finalize_measurements();
        // Saturated bonds: one component, and no winding rows are recorded.
        assert_eq!(values["ComponentCount"].mean, 1.0);
        assert!(
            !values.contains_key("Wrapping") && !values.contains_key("WindingRank"),
            "plain plans record no winding observables"
        );
    }

    #[test]
    fn from_params_winding_observables_wire_pbc_topologies() {
        let mut params = Params::new();
        params.set("lattice_type", "square");
        params.set("Lx", 3);
        params.set("Ly", 3);
        params.set("mode", "bond");
        params.set("p", 1.0);
        params.set("pbc", true);
        params.set("observables", "wrapping,winding-rank");
        let results = Scheduler::new(
            RayonBackend::new(1),
            RunConfig {
                thermalization_sweeps: 0,
                measurement_sweeps: 4,
                binsize: 1,
                ..Default::default()
            },
        )
        .run_one::<StaticPercolationMC>(&params);
        // p = 1 on a 3x3 torus: the single component winds both axes on
        // every sample.
        assert_eq!(
            results.get("Wrapping").expect("wrapping recorded").mean,
            1.0
        );
        assert_eq!(
            results
                .get("WindingRank")
                .expect("winding rank recorded")
                .mean,
            2.0
        );

        // Same request without periodicity is a loud parameter rejection.
        let mut obc = params.clone();
        obc.set("pbc", false);
        assert!(StaticPercolationMC::from_params(&obc, &mut rng()).is_err());
        assert!(StaticPercolationMC::validate_params(&obc).is_err());

        // Honeycomb is pbc-only but has no embedding capability (W1): also a
        // loud rejection, mentioning the embedding requirement.
        let mut honeycomb = Params::new();
        honeycomb.set("lattice_type", "honeycomb");
        honeycomb.set("Lx", 2);
        honeycomb.set("Ly", 2);
        honeycomb.set("p", 0.5);
        honeycomb.set("pbc", true);
        honeycomb.set("observables", "wrapping");
        let error = StaticPercolationMC::from_params(&honeycomb, &mut rng())
            .err()
            .expect("honeycomb winding is rejected");
        assert!(
            error.to_string().contains("embedded periodic topology"),
            "rejection must explain the embedding requirement: {error}"
        );

        // pbc without winding observables keeps the historical behavior: no
        // embedding is retained.
        let mut plain = params;
        plain.set("observables", "components");
        let adapter = StaticPercolationMC::from_params(&plain, &mut rng()).unwrap();
        assert!(adapter.embedding().is_none());
    }

    #[test]
    fn from_params_schema_and_structural_defaults() {
        let site = StaticPercolationMC::from_params(&square_params(), &mut rng()).unwrap();
        assert!(matches!(site.law(), StaticLaw::Site { .. }));
        assert_eq!(site.observable_plan().boundary_queries()[0].from().len(), 2);

        let mut bond = square_params();
        bond.set("mode", "bond");
        bond.set("spanning_from", "0,1");
        bond.set("spanning_to", "2,3");
        assert!(matches!(
            StaticPercolationMC::from_params(&bond, &mut rng())
                .unwrap()
                .law(),
            StaticLaw::Bond { .. }
        ));

        let mut mixed = square_params();
        mixed.set("mode", "site-bond");
        mixed.set("p_site", 0.7);
        mixed.set("p_bond", 0.4);
        assert!(mixed.get::<f64>("p").is_some());
        assert!(StaticPercolationMC::validate_params(&mixed).is_err());
        let mut mixed = Params::new();
        mixed.set("lattice_type", "square");
        mixed.set("Lx", 2);
        mixed.set("Ly", 2);
        mixed.set("mode", "site-bond");
        mixed.set("p_site", 0.7);
        mixed.set("p_bond", 0.4);
        assert!(matches!(
            StaticPercolationMC::from_params(&mixed, &mut rng())
                .unwrap()
                .law(),
            StaticLaw::Mixed { .. }
        ));
    }

    #[test]
    fn invalid_params_are_rejected_comprehensively() {
        let invalid = |mut params: Params, key: &str, value: &str| {
            params.set(key, value);
            assert!(StaticPercolationMC::from_params(&params, &mut rng()).is_err());
        };
        invalid(square_params(), "mode", "edge");
        invalid(square_params(), "p", "NaN");
        invalid(square_params(), "p", "1.1");
        invalid(square_params(), "p_site", "0.5");
        invalid(square_params(), "spanning_from", "0,");
        invalid(square_params(), "spanning_from", "0");
        let mut out_of_range = square_params();
        out_of_range.set("spanning_from", "0");
        out_of_range.set("spanning_to", "4");
        assert!(StaticPercolationMC::from_params(&out_of_range, &mut rng()).is_err());
        invalid(square_params(), "observables", "largest");

        let mut mixed_missing = Params::new();
        mixed_missing.set("mode", "site-bond");
        mixed_missing.set("p_site", 0.5);
        assert!(StaticPercolationMC::validate_params(&mixed_missing).is_err());

        let mut triangular = Params::new();
        triangular.set("lattice_type", "triangular");
        triangular.set("Lx", 2);
        triangular.set("Ly", 2);
        triangular.set("p", 0.5);
        assert!(StaticPercolationMC::from_params(&triangular, &mut rng()).is_err());
        // `validate_params` accepts exactly what `from_params` accepts, so the
        // topology and boundary defaults are checked there too (triangular has
        // no structural spanning default and no explicit sets were given).
        assert!(StaticPercolationMC::validate_params(&triangular).is_err());
        assert!(StaticPercolationMC::validate_params(&square_params()).is_ok());
    }

    #[test]
    fn scheduler_results_and_json_follow_final_schema() {
        let mut params = square_params();
        params.set(
            "observables",
            "active-vertices,largest-size,giant-fraction,finite-cluster-susceptibility",
        );
        let results = Scheduler::new(
            RayonBackend::new(1),
            RunConfig {
                thermalization_sweeps: 0,
                measurement_sweeps: 64,
                binsize: 1,
                base_seed: 9,
                ..Default::default()
            },
        )
        .run_one::<StaticPercolationMC>(&params);
        for name in [
            "ActiveVertexCount",
            "LargestSize",
            "GiantFraction",
            "FiniteClusterSusceptibility",
            "FiniteClusterSusceptibilityDefined",
            "BoundaryCrossing0",
        ] {
            assert!(results.get(name).is_some(), "missing {name}");
        }
        assert!(results.get("RawSecondMoment").is_none());
        assert_eq!(results.metadata().thermalization_sweeps, 0);
        assert_eq!(results.metadata().measurement_sweeps, 64);
        let json: serde_json::Value = serde_json::from_str(&results.to_json().unwrap()).unwrap();
        assert!(json["observables"]["LargestSize"].is_object());
        assert_eq!(json["metadata"]["measurement_sweeps"], 64);
    }

    #[test]
    fn undefined_susceptibility_records_indicator_for_every_sample_only() {
        let mut params = Params::new();
        params.set("lattice_type", "chain");
        params.set("L", 1);
        params.set("p", 1.0);
        params.set("observables", "finite-cluster-susceptibility");
        let results = Scheduler::new(
            RayonBackend::new(1),
            RunConfig {
                thermalization_sweeps: 0,
                measurement_sweeps: 7,
                binsize: 1,
                ..Default::default()
            },
        )
        .run_one::<StaticPercolationMC>(&params);
        assert!(results.get("FiniteClusterSusceptibility").is_none());
        let defined = results
            .get("FiniteClusterSusceptibilityDefined")
            .expect("defined indicator");
        assert_eq!(defined.mean, 0.0);
        assert_eq!(defined.n_bins, 7);
    }
}
