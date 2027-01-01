//! Site and bond percolation on arbitrary [`crate::CsrLattice`] graphs.
//!
//! Percolation is sampled as independent configurations rather than a Markov
//! chain: every sweep redraws occupancy (sites or bonds open independently
//! with probability `p`) and every measurement analyses the occupied subgraph
//! through union-find. Samples are i.i.d., so thermalization is meaningless —
//! set `thermalization_sweeps = 0` and read every sweep as one independent
//! sample.
//!
//! The scheduler-ready adapter is [`StaticPercolationMC`], composed from an
//! owned [`crate::CsrLattice`], a uniform or heterogeneous (per-vertex and
//! per-edge [`Probability`] fields) [`StaticLaw`], a
//! [`StaticConfiguration`], a reusable [`ComponentWorkspace`], and an explicit
//! [`ObservablePlan`]. [`analyze`] and [`ComponentSummary`] are public for
//! direct, RNG-free analysis of fixed configurations (exact-enumeration
//! validation builds on this); borrowed graphs and custom laws call them
//! directly, optionally through `carlo_rs::Run::from_parts`.
//!
//! Z1 adds a separate core parameter-scan layer: [`scan_site`]/[`scan_bond`]
//! activate one random permutation incrementally, [`reweight`] applies exact
//! binomial weights to the resulting curve, and [`ScanEstimator`] aggregates
//! independent scans. [`reweight_heterogeneous`] extends the same unchanged
//! curves to per-element probability fields (T2). This is not a scheduler
//! adapter and has no vector `Results` output until C0.

mod activity;
mod analyzer;
mod bonds;
mod boolean;
mod carlo;
mod chayes_machta;
mod checkpoint;
mod configuration;
mod continuum;
mod continuum_winding;
mod correlated;
mod correlated_thresholds;
mod directed;
mod edwards_sokal;
mod estimator;
mod first_passage;
mod first_passage_observables;
mod first_passage_shape;
mod fss;
#[cfg(feature = "hypergraph")]
mod hypergraph;
mod law;
mod long_range;
mod long_range_diameter;
mod long_range_distances;
mod multiplex_spec;
mod network;
mod observable;
mod potts_phase;
mod probability;
mod process;
mod query;
mod random_cluster;
mod recording;
mod replay_json;
mod scan;
mod series;
mod spec;
mod summary;
mod sweeny;
#[cfg(feature = "temporal")]
pub mod temporal;
mod weinrib_halperin;
mod workspace;

pub use activity::{EdgeActivity, VertexActivity};
pub use analyzer::{
    analyze, analyze_configurations_with_backend, analyze_winding, analyze_with_labels,
    AnalysisError, AnalysisResult, ComponentWinding, ConfigurationAnalysis, WindingError,
    WindingResult, WindingSummary,
};
pub use bonds::{
    analyze_bonds, analyze_bonds_with_labels, BondConfigurationError, BondSample,
    ExternalBondConfiguration,
};
pub use boolean::{
    overlap_pairs, overlap_pairs_from_configuration, BooleanError, BooleanPercolationMC,
    OverlapGraph, PointProcess, Radii,
};
pub use carlo::{PercolationAdapter, StaticLaw, StaticPercolationError, StaticPercolationMC};
pub use chayes_machta::{ChayesMachtaError, ChayesMachtaMC};
pub use checkpoint::CheckpointGrid;
pub use configuration::StaticConfiguration;
pub use continuum::{
    candidate_pairs_from_configuration, candidate_pairs_with_cell_list, CandidatePairGraph,
    ContinuumError, PairGraph,
};
pub use continuum_winding::{ContinuumEmbedding, ContinuumWindingError};
pub use correlated::{
    inverse_normal_cdf, CorrelatedError, CorrelatedFieldSpec, CorrelatedGaussianField,
    CorrelatedPercolationMC, CorrelatedSiteLaw,
};
pub use correlated_thresholds::{
    CorrelatedThresholdError, FractalDimensionEstimate, IntervalEstimate, LinearFit, NuEstimate,
    PcExtrapolation, PcShiftNuEstimate, PcShiftRung, RungObservables, RungSlope, ThresholdLadder,
    ThresholdLadderSpec, BOOTSTRAP_RESAMPLES, PEAK_FIT_RADIUS,
};
pub use directed::{
    analyze_strong_components, analyze_weak_components, reachable, DirectedAnalysisError,
    DpProcessError, DpSeedPolicy, LayeredDirectedPercolationMC, ReachabilityWorkspace,
    StrongComponentResult, StrongComponentSummary, StrongComponentWorkspace, WeakComponentResult,
    WeakComponentSummary, WeakComponentWorkspace,
};
pub use edwards_sokal::{AllActiveVertices, EdwardsSokalError, EdwardsSokalMC};
pub use estimator::Moments;
pub use first_passage::{
    first_passage_run, FirstPassageError, FirstPassageOutcome, FirstPassageWorkspace,
    GeodesicTracking, NO_PREDECESSOR,
};
pub use first_passage_observables::{
    EdgeWeightLaw, PassageEstimate, PassageEstimator, PassageGeometry, PassageObservablesError,
    PassageSampler, WeightLaw,
};
pub use first_passage_shape::{
    geodesic_aging, geodesic_count_run, geodesic_path, Direction, GeodesicAging,
    GeodesicCountOutcome, GeodesicCountWorkspace, GeodesicPathOutcome, ShapeError, ShapeEstimate,
    ShapeEstimator, ShapeGeometry, ShapeSampler, ShapeTarget, SHAPE_SIDE_CAP,
};
pub use fss::{
    bootstrap, collapse_residual, crossing, second_moment_correlation_length, BinderCumulant,
    BinderEstimator, BootstrapInterval, CollapsePoint, CollapseQuality, CorrelationPoint,
    CrossingEstimate, FssCurve, FssError, FssPoint, ScalingWindow,
};
#[cfg(feature = "hypergraph")]
pub use hypergraph::{
    Hypergraph, HypergraphError, HypergraphSummary, SimplicialComplex, SimplicialError,
    SimplicialSummary,
};
pub use law::{BondBernoulli, MixedBernoulli, OccupationLaw, SamplingError, SiteBernoulli};
pub use long_range::{
    long_range_run, LongRangeBox, LongRangeError, LongRangeOutcome, LongRangePercolationMC,
    LongRangeWorkspace,
};
pub use long_range_diameter::{
    measure_diameter_ladder, DiameterLadder, DiameterLadderError, DiameterRegime, DiameterRow,
};
pub use long_range_distances::{
    chemical_distance_run, ChemicalDistanceError, ChemicalDistanceEstimate,
    ChemicalDistanceEstimator, ChemicalDistanceOutcome, ChemicalDistanceSampler,
    ChemicalDistanceWorkspace, DiameterTracking, DIAMETER_VERTEX_CAP,
};
pub use multiplex_spec::{MultilayerCascadeMC, MultilayerCascadeSpec, MultiplexCascadeSpec};
pub use network::multilayer;
pub use network::{
    csr_from_edge_list, multiplex_from_edges, AttackGrid, AttackOrder, AttackOrderContext,
    AttackPolicy, DegreeAttackMC, DegreeScratch, DuplicateEdgePolicy, EdgeListSpec,
    MultiplexCascadeMC, MultiplexError, MultiplexNetwork, MutualComponent, NetworkError,
    NetworkInputError, NetworkPercolationError, NetworkProfile, RandomFailureMC, SelfLoopPolicy,
};
#[cfg(feature = "io")]
pub use network::{
    NetworkDocument, NetworkEdge, NetworkIoError, EDGE_LIST_HEADER_V1, NETWORK_JSON_FORMAT,
    NETWORK_JSON_VERSION,
};
pub use observable::{
    ObservablePlan, ObservablePlanError, ObservableSpec, SampleView, ScalarObservable,
    StaticObservable,
};
pub use potts_phase::{
    critical_probability, phase_scan, phase_scan_samples, two_mode_estimate, PottsPhaseError,
    PottsPhaseEstimate, PottsPhaseSamples, PottsPhaseSpec, TwoModeEstimate,
};
pub use probability::{Probability, ProbabilityError, ProbabilityField};
pub use process::{
    drive_firefighter, drive_firefighter_with_budget, invasion_run, invasion_run_with_priority,
    kcore_decompose, kcore_decompose_with_clock, AchlioptasError, AchlioptasGrid,
    AchlioptasProcessMC, AchlioptasRule, AchlioptasScore, AchlioptasStepRecord, AchlioptasTie,
    BootstrapDynamics, BootstrapError, BootstrapOutcome, BootstrapPercolationMC, BootstrapSeedRule,
    BootstrapSeeds, BootstrapThreshold, BootstrapThresholdRule, BootstrapWorkspace,
    CandidateSampling, CoreThresholdRule, CoreThresholds, EdgeUniverse, Firefighter,
    FirefighterError, FirefighterModel, FirefighterRound, FirefighterState, IncrementalError,
    IncrementalSummary, IncrementalUnionWorkspace, InvasionCandidate, InvasionError, InvasionMode,
    InvasionOutcome, InvasionPercolationMC, InvasionPriorityRule, InvasionStop, InvasionStopReason,
    InvasionStopRule, InvasionTrapping, InvasionTrappingRule, InvasionWorkspace, KCoreError,
    KCoreMC, KCoreSummary, KCoreWorkspace, NeighborCounters, ProcessError, ProcessQueue,
    ProcessTrajectory, StampFlags, TiePolicy, UpdateClock, UpdateClockError, UpdateStep,
};
pub use process::{
    FirefighterBudgetSource, FirefighterCheckpoint, FirefighterDriver, FirefighterFrame,
    FirefighterRecorder, FirefighterRecordingCheckpoint, FirefighterRecordingConfig,
    FirefighterStatistics, FirefighterStrategy,
};
pub use query::{BoundaryQuery, BoundaryQueryError};
pub use random_cluster::{ClusterQ, RandomClusterError, RandomClusterMC};
pub use scan::{
    reweight, reweight_heterogeneous, reweight_heterogeneous_with, reweight_with, scan_bond,
    scan_bond_with_backend, scan_site, scan_site_with_backend, HetReweightResult,
    HetReweightWorkspace, NewmanZiffWorkspace, ReweightError, ReweightWorkspace,
    ReweightedEstimate, ScanCurve, ScanError, ScanEstimator, ScanMode, ScanObservable,
    ScanObservableSpec, ScanPoint,
};
#[cfg(feature = "allocation-probe")]
#[doc(hidden)]
pub use scan::{HetReweightCapacityAudit, ReweightCapacityAudit, WorkspaceScanCapacityAudit};
pub use series::{FixedSeries, SeriesPad};
pub use spec::{
    BoundarySets, EstimatorSpec, LatticeKind, PercolationProvenance, PercolationSpec, ProcessSpec,
    SpecError, TopologySpec,
};
pub use summary::ComponentSummary;
pub use sweeny::{SweenyAcceptance, SweenyError, SweenyMC, SweenyProposal, SweenyRates};
#[cfg(feature = "temporal")]
pub use temporal::{
    contact_ensemble, contact_process_run, ContactEnsemble, ContactError, ContactPatch,
    ContactProcessModel, ContactRun, ContactState, TemporalError,
};
pub use weinrib_halperin::{
    bracket, flip_bracket, FlipBracket, HarrisBracket, WeinribHalperinError, WeinribHalperinMap,
};
#[cfg(feature = "allocation-probe")]
#[doc(hidden)]
pub use workspace::WorkspaceCapacityAudit;
#[cfg(feature = "allocation-probe")]
#[doc(hidden)]
pub use workspace::WorkspaceWindingCapacityAudit;
pub use workspace::{ComponentLabel, ComponentWorkspace, WindingWorkspace};

/// Analyze independent static configurations concurrently with ordered results.
///
/// The caller supplies pre-sampled configurations: random-number generation and
/// sample numbering remain entirely under the caller's control. Each index gets
/// a private analyzer workspace, while component summaries and boundary-query
/// outcomes are produced together and retain input order. Winding observables
/// are not included; they continue to use the existing embedding-aware path.
pub fn analyze_configurations_parallel(
    ctx: &carlo_rs::compute::ComputeContext,
    lattice: &crate::CsrLattice,
    configurations: &[StaticConfiguration],
    queries: &[BoundaryQuery],
) -> Vec<Result<(ComponentSummary, Vec<bool>), AnalysisError>> {
    ctx.map_indexed(configurations.len(), |index| {
        let mut workspace = ComponentWorkspace::default();
        analyze(
            lattice,
            &configurations[index],
            &configurations[index],
            queries,
            &mut workspace,
        )
        .map(|result| (result.summary(), result.query_outcomes().to_vec()))
    })
}
