//! External-style extension tests: custom Hamiltonians run end-to-end
//! through `LatticeQmc<M>` and `Run::from_parts` without editing the built-in
//! model catalog.
//!
//! Two paths are covered:
//! - implement `PositiveOperatorModel` directly (maximum control);
//! - assemble public `OperatorTerm`s with `CustomSpinModel` (low friction).

use carlo_rs::{Context, Run, RunConfig, RunId, TaskId};
use qmc_rs::algorithm::UpdateSchedule;
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::local_space::SpinSpace;
use qmc_rs::lattice::observables::{LatticeMeasureView, LatticeObservable, LatticeObservablePlan};
use qmc_rs::lattice::{
    CustomSpinModel, LatticeQmc, LatticeQmcError, LocalHilbertSpace, OperatorTerm,
    PositiveOperatorModel, ScatteringPolicy, TermLocation, VertexKind,
};
use rand::{Rng, RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

/// Build the positive catalog of `H = -h sum_i Sx_i`.
fn transverse_field_terms(graph: &CsrGraph, space: &SpinSpace, field: f64) -> Vec<OperatorTerm> {
    let shift_per_site = 1.0;
    (0..graph.site_count())
        .map(|site| {
            let mut kinds = Vec::new();
            for state in 0..2_u16 {
                kinds.push(
                    VertexKind::new(
                        format!("site-{site}-diag-{state}"),
                        vec![state, state],
                        shift_per_site,
                    )
                    .expect("diagonal vertex"),
                );
                // Sx = (S+ + S-)/2; spin-1/2 amplitudes are one.
                if state == 0 {
                    kinds.push(
                        VertexKind::new(
                            format!("site-{site}-raise-{state}"),
                            vec![state, state + 1],
                            0.5 * field,
                        )
                        .expect("raising vertex"),
                    );
                } else {
                    kinds.push(
                        VertexKind::new(
                            format!("site-{site}-lower-{state}"),
                            vec![state, state - 1],
                            0.5 * field,
                        )
                        .expect("lowering vertex"),
                    );
                }
            }
            OperatorTerm::from_sparse(
                format!("site-{site}"),
                TermLocation::Site(site),
                vec![site],
                vec![space.dimension(site)],
                kinds,
                ScatteringPolicy::LowBounce,
                shift_per_site,
            )
            .expect("operator term")
        })
        .collect()
}

/// Free spin-1/2 chain in a transverse field, implemented as a raw
/// `PositiveOperatorModel`.
struct TransverseFieldModel {
    graph: CsrGraph,
    space: SpinSpace,
    terms: Vec<OperatorTerm>,
    constant_shift: f64,
}

impl TransverseFieldModel {
    fn new(n_sites: usize, field: f64) -> Self {
        let graph = CsrGraph::chain(n_sites, false).expect("graph");
        let space = SpinSpace::uniform(n_sites, 1).expect("spin space");
        let terms = transverse_field_terms(&graph, &space, field);
        Self {
            constant_shift: terms.iter().map(OperatorTerm::shift).sum(),
            graph,
            space,
            terms,
        }
    }
}

impl PositiveOperatorModel for TransverseFieldModel {
    type Space = SpinSpace;

    fn name(&self) -> &str {
        "CustomTransverseField"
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

    fn term_probability(&self, _term: usize) -> f64 {
        1.0 / self.terms.len() as f64
    }

    fn sample_term<R: Rng + ?Sized>(&self, rng: &mut R) -> Option<usize> {
        if self.terms.is_empty() {
            None
        } else {
            Some(rng.random_range(0..self.terms.len()))
        }
    }

    fn site_magnetization(&self, site: usize, state: u16) -> f64 {
        self.space.m(site, state)
    }
}

struct ModelTag;

impl LatticeObservable<TransverseFieldModel> for ModelTag {
    fn name(&self) -> &'static str {
        "CustomModelNameLength"
    }

    fn measure(
        &mut self,
        view: &mut LatticeMeasureView<'_, TransverseFieldModel>,
    ) -> Result<f64, LatticeQmcError> {
        Ok(view.model().name().len() as f64)
    }
}

fn drive<M: PositiveOperatorModel + 'static>(
    model: M,
    plan: LatticeObservablePlan<M>,
    seed: u64,
) -> carlo_rs::Results {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let simulation = LatticeQmc::new(model, 2.0, UpdateSchedule::new(8, 4, 64), &mut rng)
        .expect("simulation")
        .with_observables(plan);
    let context = Context::new_with_binsize(rng, 5, 5);
    let config = RunConfig {
        thermalization_sweeps: 5,
        measurement_sweeps: 20,
        binsize: 5,
        base_seed: seed,
        ..Default::default()
    };
    let mut run = Run::from_parts(context, simulation, TaskId::new(0), RunId::new(0), config);
    run.run(25);
    run.finalize(seed)
}

#[test]
fn custom_model_runs_with_selected_and_custom_observables() {
    let plan = LatticeObservablePlan::from_names(&["Energy", "MagnetizationZ"])
        .expect("plan")
        .with_custom(ModelTag)
        .expect("custom observable");
    let results = drive(TransverseFieldModel::new(4, 0.7), plan, 0xC0FFEE);

    assert!(results.get("Energy").expect("Energy").mean.is_finite());
    assert!(results
        .get("MagnetizationZ")
        .expect("MagnetizationZ")
        .mean
        .is_finite());
    let tag = results
        .get("CustomModelNameLength")
        .expect("custom observable");
    assert_eq!(tag.mean, "CustomTransverseField".len() as f64);
    // Run adds wall-clock timing observables; the plan's three columns are
    // still exactly the ones requested.
    assert!(results.estimates().len() >= 3);
}

#[test]
fn custom_model_runs_with_the_default_observable_set() {
    let results = drive(
        TransverseFieldModel::new(3, 0.5),
        LatticeObservablePlan::default_set(),
        0x5EED,
    );
    for name in qmc_rs::lattice::BuiltinObservable::ALL {
        assert!(
            results.get(name.name()).is_some(),
            "default observable `{}` missing for custom model",
            name.name()
        );
    }
    assert!(results
        .get("EnergyPerSite")
        .expect("energy")
        .mean
        .is_finite());
    assert!(results
        .get("VertexDensity")
        .expect("vertex density")
        .mean
        .is_finite());
}

#[test]
fn builder_assembles_the_same_terms_and_runs() {
    let graph = CsrGraph::chain(4, false).expect("graph");
    let space = SpinSpace::uniform(4, 1).expect("space");
    let terms = transverse_field_terms(&graph, &space, 0.7);
    let model = CustomSpinModel::builder(graph, space)
        .name("BuilderTransverseField")
        .terms(terms)
        .build()
        .expect("compiled custom model");
    assert_eq!(model.name(), "BuilderTransverseField");
    assert_eq!(model.terms().len(), 4);

    let results = drive(
        model,
        LatticeObservablePlan::from_names(&["Energy", "MagnetizationZ"]).expect("plan"),
        0xB0A7,
    );
    assert!(results.get("Energy").expect("Energy").mean.is_finite());
    assert!(results
        .get("MagnetizationZ")
        .expect("magnetization")
        .mean
        .is_finite());
}

#[test]
fn builder_rejects_empty_and_inconsistent_models() {
    let graph = CsrGraph::chain(2, false).expect("graph");
    let space = SpinSpace::uniform(2, 1).expect("space");
    assert!(CustomSpinModel::builder(graph.clone(), space.clone())
        .build()
        .is_err());

    let term = OperatorTerm::from_sparse(
        "outside",
        TermLocation::Site(9),
        vec![9],
        vec![2],
        vec![VertexKind::new("diag", vec![0, 0], 1.0).expect("kind")],
        ScatteringPolicy::LowBounce,
        1.0,
    )
    .expect("term");
    assert!(CustomSpinModel::builder(graph, space)
        .term(term)
        .build()
        .is_err());
}
