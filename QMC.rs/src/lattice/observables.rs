//! Estimators and the observable plan for continuous-time spin-lattice
//! configurations.
//!
//! The default plan reproduces the historical 22-column output exactly.
//! Callers can select a subset by name or append their own
//! [`LatticeObservable`]. Built-ins dispatch through a `match`; only custom
//! observables use dynamic dispatch.

use std::collections::HashSet;

use super::configuration::{LatticeConfiguration, WorldlineIndex};
use super::error::LatticeQmcError;
use super::model::{PositiveOperatorModel, TermLocation};
use super::updates::LatticeUpdateStats;

/// Common production observables for a spin-lattice run.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LatticeObservables {
    /// Uniform time-averaged magnetization per site.
    pub magnetization_z: f64,
    /// Absolute uniform magnetization.
    pub abs_magnetization_z: f64,
    /// Squared uniform magnetization.
    pub magnetization_z_squared: f64,
    /// Fourth moment.
    pub magnetization_z_fourth: f64,
    /// Gauge-staggered magnetization per site.
    pub staggered_magnetization_z: f64,
    /// Squared gauge-staggered magnetization.
    pub staggered_magnetization_z_squared: f64,
    /// Raw static uniform susceptibility `beta*N*<m_bar^2>`.
    pub susceptibility_z_raw: f64,
    /// Raw static gauge-staggered susceptibility.
    pub staggered_susceptibility_z_raw: f64,
    /// Exact expansion-order energy estimator.
    pub energy_total: f64,
    /// Energy per site.
    pub energy_per_site: f64,
    /// Total expansion order.
    pub expansion_order: f64,
    /// Diagonal expansion order.
    pub diagonal_order: f64,
    /// Off-diagonal expansion order.
    pub offdiagonal_order: f64,
    /// Vertices per site and unit imaginary time.
    pub vertex_density: f64,
    /// Exact imaginary-time average of `Sz_i Sz_j` over graph edges.
    pub nearest_neighbor_sz_correlation: f64,
    /// Fraction of sampled vertices on graph edges.
    pub edge_vertex_fraction: f64,
    /// Configuration sign. Positive sparse-operator models have sign one.
    pub average_sign: f64,
}

/// One observable that can read a sampled lattice configuration.
pub trait LatticeObservable<M: PositiveOperatorModel>: Send + Sync {
    /// Stable column name.
    fn name(&self) -> &'static str;
    /// Compute the observable for one sample.
    fn measure(&mut self, view: &mut LatticeMeasureView<'_, M>) -> Result<f64, LatticeQmcError>;
}

/// Read-only view of one sample passed to observables.
///
/// The worldline index and site magnetizations are built at most once per
/// sample and shared by every observable in the plan.
pub struct LatticeMeasureView<'a, M: PositiveOperatorModel> {
    configuration: &'a LatticeConfiguration,
    model: &'a M,
    stats: &'a LatticeUpdateStats,
    worldline_index: Option<WorldlineIndex>,
    site_magnetizations: Option<Vec<f64>>,
    uniform_magnetization: Option<f64>,
    staggered_magnetization: Option<f64>,
}

impl<'a, M: PositiveOperatorModel> LatticeMeasureView<'a, M> {
    /// Construct a view over one sample.
    pub fn new(
        configuration: &'a LatticeConfiguration,
        model: &'a M,
        stats: &'a LatticeUpdateStats,
    ) -> Self {
        Self {
            configuration,
            model,
            stats,
            worldline_index: None,
            site_magnetizations: None,
            uniform_magnetization: None,
            staggered_magnetization: None,
        }
    }

    /// Sampled configuration.
    pub fn configuration(&self) -> &LatticeConfiguration {
        self.configuration
    }

    /// Model that produced the configuration.
    pub fn model(&self) -> &M {
        self.model
    }

    /// Accumulated update diagnostics.
    pub fn stats(&self) -> &LatticeUpdateStats {
        self.stats
    }

    /// Time-ordered worldline index, built once per sample.
    pub fn worldline_index(&mut self) -> Result<&WorldlineIndex, LatticeQmcError> {
        if self.worldline_index.is_none() {
            self.worldline_index = Some(WorldlineIndex::build(self.configuration, self.model)?);
        }
        Ok(self
            .worldline_index
            .as_ref()
            .expect("worldline index initialized"))
    }

    /// Exact imaginary-time average of the diagonal magnetization on every
    /// site, built once per sample.
    pub fn site_magnetizations(&mut self) -> Result<&[f64], LatticeQmcError> {
        if self.site_magnetizations.is_none() {
            self.worldline_index()?;
            let index = self
                .worldline_index
                .as_ref()
                .expect("worldline index initialized");
            self.site_magnetizations = Some(site_time_averaged_magnetizations(
                self.configuration,
                self.model,
                index,
            ));
        }
        Ok(self
            .site_magnetizations
            .as_deref()
            .expect("site magnetizations initialized"))
    }

    /// Uniform time-averaged magnetization per site.
    pub fn uniform_magnetization(&mut self) -> Result<f64, LatticeQmcError> {
        if self.uniform_magnetization.is_none() {
            self.site_magnetizations()?;
            let magnetizations = self
                .site_magnetizations
                .as_deref()
                .expect("site magnetizations initialized");
            let n_sites = self.model.graph().site_count() as f64;
            self.uniform_magnetization = Some(magnetizations.iter().sum::<f64>() / n_sites);
        }
        Ok(self
            .uniform_magnetization
            .expect("uniform magnetization initialized"))
    }

    /// Gauge-staggered time-averaged magnetization per site.
    pub fn staggered_magnetization(&mut self) -> Result<f64, LatticeQmcError> {
        if self.staggered_magnetization.is_none() {
            self.site_magnetizations()?;
            let magnetizations = self
                .site_magnetizations
                .as_deref()
                .expect("site magnetizations initialized");
            let n_sites = self.model.graph().site_count() as f64;
            let staggered = magnetizations
                .iter()
                .enumerate()
                .map(|(site, &magnetization)| magnetization * self.model.gauge_phase(site))
                .sum::<f64>()
                / n_sites;
            self.staggered_magnetization = Some(staggered);
        }
        Ok(self
            .staggered_magnetization
            .expect("staggered magnetization initialized"))
    }

    /// Exact imaginary-time average of `Sz_i Sz_j` over graph edges.
    pub fn edge_correlation(&mut self) -> Result<f64, LatticeQmcError> {
        self.worldline_index()?;
        let index = self
            .worldline_index
            .as_ref()
            .expect("worldline index initialized");
        Ok(average_edge_correlation(
            self.configuration,
            self.model,
            index,
        ))
    }
}

/// Built-in lattice observables. [`Self::ALL`] preserves the historical
/// emission order of `LatticeQmc::measure`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinObservable {
    /// Uniform magnetization per site.
    MagnetizationZ,
    /// Absolute uniform magnetization.
    AbsMagnetizationZ,
    /// Squared uniform magnetization.
    M2Z,
    /// Fourth moment of the uniform magnetization.
    M4Z,
    /// Gauge-staggered magnetization per site.
    StaggeredMagnetizationZ,
    /// Squared gauge-staggered magnetization.
    StaggeredM2Z,
    /// Raw uniform susceptibility.
    ChiZRaw,
    /// Raw staggered susceptibility.
    StaggeredChiZRaw,
    /// Expansion-order energy.
    Energy,
    /// Energy per site.
    EnergyPerSite,
    /// Total expansion order.
    ExpansionOrder,
    /// Diagonal expansion order.
    DiagonalOrder,
    /// Off-diagonal expansion order.
    OffDiagonalOrder,
    /// Vertex density.
    VertexDensity,
    /// Nearest-neighbor `Sz` correlation.
    NearestNeighborSzCorrelation,
    /// Fraction of vertices on graph edges.
    EdgeVertexFraction,
    /// Configuration sign.
    AverageSign,
    /// Diagonal update acceptance.
    DiagonalAcceptance,
    /// Mean directed-loop steps.
    MeanLoopSteps,
    /// Bounce fraction.
    BounceFraction,
    /// Spatial-exit fraction.
    SpatialExitFraction,
    /// Aborted loops.
    AbortedLoops,
}

impl BuiltinObservable {
    /// Every built-in, in the historical output order.
    pub const ALL: [Self; 22] = [
        Self::MagnetizationZ,
        Self::AbsMagnetizationZ,
        Self::M2Z,
        Self::M4Z,
        Self::StaggeredMagnetizationZ,
        Self::StaggeredM2Z,
        Self::ChiZRaw,
        Self::StaggeredChiZRaw,
        Self::Energy,
        Self::EnergyPerSite,
        Self::ExpansionOrder,
        Self::DiagonalOrder,
        Self::OffDiagonalOrder,
        Self::VertexDensity,
        Self::NearestNeighborSzCorrelation,
        Self::EdgeVertexFraction,
        Self::AverageSign,
        Self::DiagonalAcceptance,
        Self::MeanLoopSteps,
        Self::BounceFraction,
        Self::SpatialExitFraction,
        Self::AbortedLoops,
    ];

    /// Stable column name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::MagnetizationZ => "MagnetizationZ",
            Self::AbsMagnetizationZ => "AbsMagnetizationZ",
            Self::M2Z => "M2Z",
            Self::M4Z => "M4Z",
            Self::StaggeredMagnetizationZ => "StaggeredMagnetizationZ",
            Self::StaggeredM2Z => "StaggeredM2Z",
            Self::ChiZRaw => "ChiZRaw",
            Self::StaggeredChiZRaw => "StaggeredChiZRaw",
            Self::Energy => "Energy",
            Self::EnergyPerSite => "EnergyPerSite",
            Self::ExpansionOrder => "ExpansionOrder",
            Self::DiagonalOrder => "DiagonalOrder",
            Self::OffDiagonalOrder => "OffDiagonalOrder",
            Self::VertexDensity => "VertexDensity",
            Self::NearestNeighborSzCorrelation => "NearestNeighborSzCorrelation",
            Self::EdgeVertexFraction => "EdgeVertexFraction",
            Self::AverageSign => "AverageSign",
            Self::DiagonalAcceptance
            | Self::MeanLoopSteps
            | Self::BounceFraction
            | Self::SpatialExitFraction
            | Self::AbortedLoops => self.update_stat_name(),
        }
    }

    const fn update_stat_name(self) -> &'static str {
        match self {
            Self::DiagonalAcceptance => "DiagonalAcceptance",
            Self::MeanLoopSteps => "MeanLoopSteps",
            Self::BounceFraction => "BounceFraction",
            Self::SpatialExitFraction => "SpatialExitFraction",
            Self::AbortedLoops => "AbortedLoops",
            _ => unreachable!(),
        }
    }

    /// Resolve a column name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|builtin| builtin.name() == name)
    }

    /// Compute one built-in for a sample.
    pub fn evaluate<M: PositiveOperatorModel>(
        self,
        view: &mut LatticeMeasureView<'_, M>,
    ) -> Result<f64, LatticeQmcError> {
        match self {
            Self::MagnetizationZ
            | Self::AbsMagnetizationZ
            | Self::M2Z
            | Self::M4Z
            | Self::StaggeredMagnetizationZ
            | Self::StaggeredM2Z
            | Self::ChiZRaw
            | Self::StaggeredChiZRaw => self.evaluate_magnetic(view),
            Self::Energy => {
                let expansion_order = view.configuration().expansion_order() as f64;
                Ok(view.model().constant_shift() - expansion_order / view.configuration().beta())
            }
            Self::EnergyPerSite => {
                let expansion_order = view.configuration().expansion_order() as f64;
                let n_sites = view.model().graph().site_count() as f64;
                Ok(
                    (view.model().constant_shift() - expansion_order / view.configuration().beta())
                        / n_sites,
                )
            }
            Self::ExpansionOrder => Ok(view.configuration().expansion_order() as f64),
            Self::DiagonalOrder => Ok(view.configuration().diagonal_order(view.model()) as f64),
            Self::OffDiagonalOrder => {
                let expansion_order = view.configuration().expansion_order() as f64;
                Ok(expansion_order - view.configuration().diagonal_order(view.model()) as f64)
            }
            Self::VertexDensity => {
                let expansion_order = view.configuration().expansion_order() as f64;
                let n_sites = view.model().graph().site_count() as f64;
                Ok(expansion_order / (view.configuration().beta() * n_sites))
            }
            Self::NearestNeighborSzCorrelation => view.edge_correlation(),
            Self::EdgeVertexFraction => {
                let expansion_order = view.configuration().expansion_order() as f64;
                if expansion_order == 0.0 {
                    return Ok(0.0);
                }
                let edge_vertices = view
                    .configuration()
                    .vertices()
                    .iter()
                    .filter(|vertex| {
                        matches!(
                            view.model().term(vertex.term).location(),
                            TermLocation::Edge(_)
                        )
                    })
                    .count() as f64;
                Ok(edge_vertices / expansion_order)
            }
            Self::AverageSign => Ok(1.0),
            Self::DiagonalAcceptance => Ok(view.stats().diagonal_acceptance()),
            Self::MeanLoopSteps => Ok(view.stats().mean_loop_steps()),
            Self::BounceFraction => Ok(view.stats().bounce_fraction()),
            Self::SpatialExitFraction => Ok(view.stats().spatial_exit_fraction()),
            Self::AbortedLoops => Ok(view.stats().aborted_loops as f64),
        }
    }

    fn evaluate_magnetic<M: PositiveOperatorModel>(
        self,
        view: &mut LatticeMeasureView<'_, M>,
    ) -> Result<f64, LatticeQmcError> {
        match self {
            Self::MagnetizationZ => view.uniform_magnetization(),
            Self::AbsMagnetizationZ => Ok(view.uniform_magnetization()?.abs()),
            Self::M2Z => {
                let magnetization = view.uniform_magnetization()?;
                Ok(magnetization * magnetization)
            }
            Self::M4Z => {
                let magnetization = view.uniform_magnetization()?;
                let squared = magnetization * magnetization;
                Ok(squared * squared)
            }
            Self::StaggeredMagnetizationZ => view.staggered_magnetization(),
            Self::StaggeredM2Z => {
                let staggered = view.staggered_magnetization()?;
                Ok(staggered * staggered)
            }
            Self::ChiZRaw => {
                let magnetization = view.uniform_magnetization()?;
                let squared = magnetization * magnetization;
                let n_sites = view.model().graph().site_count() as f64;
                Ok(view.configuration().beta() * n_sites * squared)
            }
            Self::StaggeredChiZRaw => {
                let staggered = view.staggered_magnetization()?;
                let squared = staggered * staggered;
                let n_sites = view.model().graph().site_count() as f64;
                Ok(view.configuration().beta() * n_sites * squared)
            }
            _ => unreachable!(),
        }
    }
}

enum PlanEntry<M: PositiveOperatorModel> {
    Builtin(BuiltinObservable),
    Custom(Box<dyn LatticeObservable<M>>),
}

impl<M: PositiveOperatorModel> PlanEntry<M> {
    fn name(&self) -> &'static str {
        match self {
            Self::Builtin(builtin) => builtin.name(),
            Self::Custom(observable) => observable.name(),
        }
    }

    fn measure(&mut self, view: &mut LatticeMeasureView<'_, M>) -> Result<f64, LatticeQmcError> {
        match self {
            Self::Builtin(builtin) => builtin.evaluate(view),
            Self::Custom(observable) => observable.measure(view),
        }
    }
}

/// Ordered observable plan for a lattice run.
pub struct LatticeObservablePlan<M: PositiveOperatorModel + 'static> {
    entries: Vec<PlanEntry<M>>,
}

impl<M: PositiveOperatorModel + 'static> LatticeObservablePlan<M> {
    /// Historical 22-column output, in the original order.
    pub fn default_set() -> Self {
        Self {
            entries: BuiltinObservable::ALL
                .into_iter()
                .map(PlanEntry::Builtin)
                .collect(),
        }
    }

    /// Select built-ins by name, preserving the requested order.
    pub fn from_names(names: &[&str]) -> Result<Self, LatticeQmcError> {
        if names.is_empty() {
            return Err(LatticeQmcError::InvalidObservablePlan(
                "empty observable list; use `none` to disable measurement".into(),
            ));
        }
        let mut seen = HashSet::with_capacity(names.len());
        let mut entries = Vec::with_capacity(names.len());
        for name in names {
            let builtin = BuiltinObservable::from_name(name).ok_or_else(|| {
                LatticeQmcError::InvalidObservablePlan(format!(
                    "unknown observable `{name}`; available: {}",
                    available_names()
                ))
            })?;
            if !seen.insert(builtin.name()) {
                return Err(LatticeQmcError::InvalidObservablePlan(format!(
                    "duplicate observable `{name}`"
                )));
            }
            entries.push(PlanEntry::Builtin(builtin));
        }
        Ok(Self { entries })
    }

    /// An empty plan: run updates without measuring.
    pub fn none() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Append a custom observable.
    pub fn with_custom(
        mut self,
        observable: impl LatticeObservable<M> + 'static,
    ) -> Result<Self, LatticeQmcError> {
        let name = observable.name();
        if name.is_empty() {
            return Err(LatticeQmcError::InvalidObservablePlan(
                "custom observable name must not be empty".into(),
            ));
        }
        if name.starts_with("_ll_") {
            return Err(LatticeQmcError::InvalidObservablePlan(format!(
                "observable name `{name}` uses the reserved `_ll_` prefix"
            )));
        }
        if self.entries.iter().any(|entry| entry.name() == name) {
            return Err(LatticeQmcError::InvalidObservablePlan(format!(
                "duplicate observable `{name}`"
            )));
        }
        self.entries.push(PlanEntry::Custom(Box::new(observable)));
        Ok(self)
    }

    /// Column names in emission order.
    ///
    /// This order is the *emission* order: [`measure_all`](Self::measure_all)
    /// calls `emit` once per entry, in exactly this sequence. It is not the
    /// serialized order — `carlo_rs::Results` keeps scalar estimates in a
    /// `BTreeMap`, so JSON output lists them in name order (lexicographic).
    /// The two contracts are different; do not assume the JSON columns match
    /// this iterator.
    pub fn names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.entries.iter().map(PlanEntry::name)
    }

    /// Whether the plan emits nothing.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Measure every entry in order.
    pub fn measure_all(
        &mut self,
        view: &mut LatticeMeasureView<'_, M>,
        mut emit: impl FnMut(&'static str, f64),
    ) -> Result<(), LatticeQmcError> {
        for entry in &mut self.entries {
            let name = entry.name();
            let value = entry.measure(view)?;
            emit(name, value);
        }
        Ok(())
    }
}

fn available_names() -> String {
    BuiltinObservable::ALL
        .iter()
        .map(|builtin| builtin.name())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Measure the historical full bundle.
///
/// This is a convenience wrapper over the default plan; it is not a second
/// computation path. The bundle contains physics observables only.
pub fn measure_observables<M: PositiveOperatorModel>(
    configuration: &LatticeConfiguration,
    model: &M,
) -> Result<LatticeObservables, LatticeQmcError> {
    let stats = LatticeUpdateStats::default();
    let mut view = LatticeMeasureView::new(configuration, model, &stats);
    LatticeObservables::measure(&mut view)
}

impl LatticeObservables {
    fn measure<M: PositiveOperatorModel>(
        view: &mut LatticeMeasureView<'_, M>,
    ) -> Result<Self, LatticeQmcError> {
        Ok(Self {
            magnetization_z: BuiltinObservable::MagnetizationZ.evaluate(view)?,
            abs_magnetization_z: BuiltinObservable::AbsMagnetizationZ.evaluate(view)?,
            magnetization_z_squared: BuiltinObservable::M2Z.evaluate(view)?,
            magnetization_z_fourth: BuiltinObservable::M4Z.evaluate(view)?,
            staggered_magnetization_z: BuiltinObservable::StaggeredMagnetizationZ.evaluate(view)?,
            staggered_magnetization_z_squared: BuiltinObservable::StaggeredM2Z.evaluate(view)?,
            susceptibility_z_raw: BuiltinObservable::ChiZRaw.evaluate(view)?,
            staggered_susceptibility_z_raw: BuiltinObservable::StaggeredChiZRaw.evaluate(view)?,
            energy_total: BuiltinObservable::Energy.evaluate(view)?,
            energy_per_site: BuiltinObservable::EnergyPerSite.evaluate(view)?,
            expansion_order: BuiltinObservable::ExpansionOrder.evaluate(view)?,
            diagonal_order: BuiltinObservable::DiagonalOrder.evaluate(view)?,
            offdiagonal_order: BuiltinObservable::OffDiagonalOrder.evaluate(view)?,
            vertex_density: BuiltinObservable::VertexDensity.evaluate(view)?,
            nearest_neighbor_sz_correlation: BuiltinObservable::NearestNeighborSzCorrelation
                .evaluate(view)?,
            edge_vertex_fraction: BuiltinObservable::EdgeVertexFraction.evaluate(view)?,
            average_sign: BuiltinObservable::AverageSign.evaluate(view)?,
        })
    }
}

/// Exact imaginary-time average of `Sz` on every site.
pub fn site_time_averaged_magnetizations<M: PositiveOperatorModel>(
    configuration: &LatticeConfiguration,
    model: &M,
    index: &WorldlineIndex,
) -> Vec<f64> {
    (0..model.graph().site_count())
        .map(|site| {
            let events = index.events(site);
            let mut state = configuration.initial_states()[site];
            let mut previous_tau = 0.0;
            let mut integral = 0.0;
            for event in events {
                integral += (event.tau - previous_tau) * model.site_magnetization(site, state);
                state = index.state_on_leg(configuration, model, event.outgoing_leg);
                previous_tau = event.tau;
            }
            integral +=
                (configuration.beta() - previous_tau) * model.site_magnetization(site, state);
            integral / configuration.beta()
        })
        .collect()
}

fn average_edge_correlation<M: PositiveOperatorModel>(
    configuration: &LatticeConfiguration,
    model: &M,
    index: &WorldlineIndex,
) -> f64 {
    if model.graph().edge_count() == 0 {
        return 0.0;
    }
    model
        .graph()
        .edges()
        .iter()
        .map(|edge| pair_time_average(configuration, model, index, edge.source, edge.target))
        .sum::<f64>()
        / model.graph().edge_count() as f64
}

fn pair_time_average<M: PositiveOperatorModel>(
    configuration: &LatticeConfiguration,
    model: &M,
    index: &WorldlineIndex,
    site_i: usize,
    site_j: usize,
) -> f64 {
    let events_i = index.events(site_i);
    let events_j = index.events(site_j);
    let mut position_i = 0;
    let mut position_j = 0;
    let mut state_i = configuration.initial_states()[site_i];
    let mut state_j = configuration.initial_states()[site_j];
    let mut previous_tau = 0.0;
    let mut integral = 0.0;

    while position_i < events_i.len() || position_j < events_j.len() {
        let next_i = events_i
            .get(position_i)
            .map_or(f64::INFINITY, |event| event.tau);
        let next_j = events_j
            .get(position_j)
            .map_or(f64::INFINITY, |event| event.tau);
        let next_tau = next_i.min(next_j);
        integral += (next_tau - previous_tau)
            * model.site_magnetization(site_i, state_i)
            * model.site_magnetization(site_j, state_j);

        while position_i < events_i.len() && events_i[position_i].tau.total_cmp(&next_tau).is_eq() {
            state_i = index.state_on_leg(configuration, model, events_i[position_i].outgoing_leg);
            position_i += 1;
        }
        while position_j < events_j.len() && events_j[position_j].tau.total_cmp(&next_tau).is_eq() {
            state_j = index.state_on_leg(configuration, model, events_j[position_j].outgoing_leg);
            position_j += 1;
        }
        previous_tau = next_tau;
    }
    integral += (configuration.beta() - previous_tau)
        * model.site_magnetization(site_i, state_i)
        * model.site_magnetization(site_j, state_j);
    integral / configuration.beta()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::CsrGraph;
    use crate::lattice::configuration::LatticeConfiguration;
    use crate::lattice::model::SpinLatticeModel;

    #[test]
    fn empty_spin_half_product_state_has_exact_magnetization() {
        let graph = CsrGraph::chain(4, true).expect("graph");
        let model = SpinLatticeModel::heisenberg(graph, 1, -1.0).expect("model");
        let configuration =
            LatticeConfiguration::new(3.0, vec![1, 1, 1, 1], &model).expect("configuration");
        let observables = measure_observables(&configuration, &model).expect("observables");
        assert!((observables.magnetization_z - 0.5).abs() < 1.0e-12);
        assert_eq!(observables.expansion_order, 0.0);
    }

    #[test]
    fn builtin_names_are_unique_and_resolve() {
        let mut names = HashSet::new();
        for builtin in BuiltinObservable::ALL {
            assert!(names.insert(builtin.name()));
            assert_eq!(BuiltinObservable::from_name(builtin.name()), Some(builtin));
        }
        assert_eq!(BuiltinObservable::from_name("nope"), None);
    }

    #[test]
    fn builtin_names_are_literal_and_in_declaration_order() {
        // The literal names, in `BuiltinObservable::ALL` declaration order. A
        // rename or a reshuffle must show up here: `Results` serializes by
        // name, so both would silently change the published columns.
        const EXPECTED: [&str; 22] = [
            "MagnetizationZ",
            "AbsMagnetizationZ",
            "M2Z",
            "M4Z",
            "StaggeredMagnetizationZ",
            "StaggeredM2Z",
            "ChiZRaw",
            "StaggeredChiZRaw",
            "Energy",
            "EnergyPerSite",
            "ExpansionOrder",
            "DiagonalOrder",
            "OffDiagonalOrder",
            "VertexDensity",
            "NearestNeighborSzCorrelation",
            "EdgeVertexFraction",
            "AverageSign",
            "DiagonalAcceptance",
            "MeanLoopSteps",
            "BounceFraction",
            "SpatialExitFraction",
            "AbortedLoops",
        ];
        let actual: Vec<&str> = BuiltinObservable::ALL
            .iter()
            .map(|builtin| builtin.name())
            .collect();
        assert_eq!(
            actual, EXPECTED,
            "built-in observable names or their declaration order changed"
        );
        for name in actual {
            assert!(
                !name.is_empty(),
                "built-in observable name must not be empty"
            );
            assert!(
                !name.starts_with("_ll_"),
                "built-in observable `{name}` uses the reserved `_ll_` prefix"
            );
        }
    }
}
