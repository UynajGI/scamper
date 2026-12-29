//! An external inhomogeneous transverse-field Hamiltonian and a custom observable.
use carlo_rs::{Context, Run, RunConfig, RunId, TaskId};
use qmc_rs::lattice::{
    local_space::SpinSpace,
    observables::{LatticeMeasureView, LatticeObservable, LatticeObservablePlan},
    CustomSpinModel, LatticeQmc, LatticeQmcError, OperatorTerm, ScatteringPolicy, TermLocation,
    VertexKind,
};
use qmc_rs::{algorithm::UpdateSchedule, graph::CsrGraph};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use serde_json::json;

struct UniformM2;
impl LatticeObservable<CustomSpinModel> for UniformM2 {
    fn name(&self) -> &'static str {
        "UniformM2"
    }
    fn measure(
        &mut self,
        view: &mut LatticeMeasureView<'_, CustomSpinModel>,
    ) -> Result<f64, LatticeQmcError> {
        Ok(view.uniform_magnetization()?.powi(2))
    }
}
#[test]
fn independent_spin_trace_and_metadata() -> Result<(), Box<dyn std::error::Error>> {
    let results = simulate()?;
    let output: serde_json::Value = serde_json::from_str(&results.to_json()?)?;
    let metadata = &output["metadata"]["attributes"]["qmc"];
    assert_eq!(metadata["schema"], 1);
    assert_eq!(metadata["basis"], "spin-1/2 Sx");
    assert_eq!(metadata["fields"], json!([0.5, 0.8, 0.5, 0.8]));
    // Enumerate the 16 spin configurations independently of the operator catalog.
    let (mut z, mut energy, mut square) = (0., 0., 0.);
    for bits in 0..16 {
        let spin = |i: usize| if bits & (1 << i) == 0 { -0.5_f64 } else { 0.5 };
        let e = -0.5 * (spin(0) + spin(2)) - 0.8 * (spin(1) + spin(3));
        let w = (-2. * e).exp();
        z += w;
        energy += w * e;
        square += w * ((0..4).map(spin).sum::<f64>() / 4.).powi(2);
    }
    for (key, exact) in [("Energy", energy / z), ("UniformM2", square / z)] {
        let estimate = results.get(key).expect("registered output");
        assert_eq!(estimate.n_bins, 64);
        assert!(
            (estimate.mean - exact).abs() < 4. * estimate.stderr,
            "{key} expected {exact}"
        );
    }
    Ok(())
}

fn simulate() -> Result<carlo_rs::Results, Box<dyn std::error::Error>> {
    let fields = [0.5, 0.8, 0.5, 0.8];
    let mut terms = Vec::new();
    for (site, h) in fields.iter().enumerate() {
        // Rotate into the Sx eigenbasis. The local labels represent -1/2 and +1/2.
        let mut vertices = Vec::new();
        for s in 0..2u16 {
            vertices.push(VertexKind::new(
                format!("diag-{site}-{s}"),
                vec![s, s],
                1. + (f64::from(s) - 0.5) * h,
            )?);
        }
        terms.push(OperatorTerm::from_sparse(
            format!("field-{site}"),
            TermLocation::Site(site),
            vec![site],
            vec![2],
            vertices,
            ScatteringPolicy::LowBounce,
            1.,
        )?);
    }
    let model = CustomSpinModel::builder(
        CsrGraph::chain(fields.len(), false)?,
        SpinSpace::uniform(fields.len(), 1)?,
    )
    .name("AlternatingField")
    .terms(terms)
    .build()?;
    let cfg = RunConfig {
        base_seed: 20261226,
        thermalization_sweeps: 64,
        measurement_sweeps: 1024,
        binsize: 16,
        ..Default::default()
    };
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(cfg.base_seed);
    let plan = LatticeObservablePlan::from_names(&["Energy"])?.with_custom(UniformM2)?;
    let mc =
        LatticeQmc::new(model, 2., UpdateSchedule::new(8, 4, 64), &mut rng)?.with_observables(plan);
    let mut run = Run::from_parts(
        Context::new_with_binsize(rng, cfg.thermalization_sweeps, cfg.binsize),
        mc,
        TaskId(0),
        RunId(0),
        cfg.clone(),
    );
    while !run.is_complete() {
        run.step();
    }
    let mut results = run.finalize(cfg.base_seed);
    results.set_attribute(
        "qmc",
        json!({
            "schema": 1, "hamiltonian": "-sum_i h_i Sx_i", "fields": fields,
            "basis": "spin-1/2 Sx", "units": "hbar=kB=1", "boundary": "open",
            "ensemble": "thermal trace", "beta": 2.0, "time_step": null,
            "solver": "continuous lattice", "schedule": [8,4,64], "binsize": cfg.binsize,
            "task": 0, "run": 0, "rng": "Xoshiro256PlusPlus/seed_from_u64", "weight": "positive",
            "normalization": {"Energy": "total", "UniformM2": "(sum Sx / N)^2"}
        }),
    );
    Ok(results)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("{}", simulate()?.to_json()?);
    Ok(())
}
