//! Shared plan recording for scheduler adapters.
//!
//! Every owned adapter runs the same tail in `measure()`: analyze the
//! current realization (materializing labels only when the plan asks),
//! borrow the result into a [`SampleView`], and record the plan. The
//! samplers differ; this tail does not. Keeping it in one place means the
//! label branch and the `SampleView` construction cannot drift between
//! adapters.

use carlo_rs::Context;
use rand_xoshiro::Xoshiro256PlusPlus;

use super::{
    analyze, analyze_bonds, analyze_bonds_with_labels, analyze_with_labels, ComponentSummary,
    ComponentWorkspace, EdgeActivity, ObservablePlan, SampleView, VertexActivity, WindingSummary,
};
use crate::{CsrLattice, UndirectedGraphView};

/// Owned bond scheduler shared by the three FK dynamics. The public adapters
/// specialize this type with their own state and constructors.
pub struct BondMC<D> {
    pub(super) lattice: CsrLattice,
    pub(super) open: Vec<bool>,
    pub(super) state: D,
    pub(super) workspace: ComponentWorkspace,
    pub(super) plan: ObservablePlan,
}

impl<D> BondMC<D> {
    /// The fixed graph used by the dynamics and the analyzer.
    pub const fn lattice(&self) -> &CsrLattice {
        &self.lattice
    }

    /// The plan recorded at each measurement.
    pub const fn observable_plan(&self) -> &ObservablePlan {
        &self.plan
    }

    /// Current open bonds in dense physical edge order, borrowed without copying.
    #[inline]
    pub fn mask(&self) -> &[bool] {
        &self.open
    }

    /// Copy the current mask into an owned sample for external analysis.
    pub fn realization(&self) -> super::BondSample {
        super::BondSample::from_mask(&self.lattice, &self.open)
            .expect("mask length pinned to the topology at construction")
    }
}

pub(super) trait BondDynamics {
    const NAME: &'static str;
    fn advance(&mut self, rng: &mut Xoshiro256PlusPlus);
    fn check_summary(&self, _summary: ComponentSummary) {}
}

impl<D> carlo_rs::MonteCarlo for BondMC<D>
where
    Self: BondDynamics,
{
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.advance(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let summary = record_bond_analysis(
            &self.lattice,
            &self.open,
            &self.plan,
            &mut self.workspace,
            ctx,
        );
        self.check_summary(summary);
    }

    fn name(&self) -> &'static str {
        Self::NAME
    }
}

/// Analyze one vertex/edge activity pair and record the plan.
///
/// Returns the component summary so adapters that maintain incremental
/// invariants can cross-check the analyzer.
pub(crate) fn record_component_analysis<G, V, E>(
    graph: &G,
    vertices: &V,
    edges: &E,
    plan: &ObservablePlan,
    workspace: &mut ComponentWorkspace,
    winding: Option<WindingSummary>,
    ctx: &mut Context<Xoshiro256PlusPlus>,
) -> ComponentSummary
where
    G: UndirectedGraphView,
    V: VertexActivity,
    E: EdgeActivity,
{
    let result = if plan.requests_labels() {
        analyze_with_labels(graph, vertices, edges, plan.boundary_queries(), workspace)
    } else {
        analyze(graph, vertices, edges, plan.boundary_queries(), workspace)
    }
    .expect("constructor prepared matching analysis domains");
    let summary = result.summary();
    let sample = SampleView::from_analysis(&result, graph.vertex_count(), winding);
    plan.record(&sample, ctx);
    summary
}

/// Analyze one bond mask (every vertex active) and record the plan.
pub(crate) fn record_bond_analysis<G>(
    graph: &G,
    open_bonds: &[bool],
    plan: &ObservablePlan,
    workspace: &mut ComponentWorkspace,
    ctx: &mut Context<Xoshiro256PlusPlus>,
) -> ComponentSummary
where
    G: UndirectedGraphView,
{
    let result = if plan.requests_labels() {
        analyze_bonds_with_labels(graph, open_bonds, plan.boundary_queries(), workspace)
    } else {
        analyze_bonds(graph, open_bonds, plan.boundary_queries(), workspace)
    }
    .expect("constructor prepared matching analysis domains");
    let summary = result.summary();
    let sample = SampleView::from_analysis(&result, graph.vertex_count(), None);
    plan.record(&sample, ctx);
    summary
}
