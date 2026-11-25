//! Half-filled 4×4 Hubbard projection against periodic Lanczos and the open
//! geometry of Ibarra-García-Padilla et al. (2025), Fig. 6.
#![cfg(not(debug_assertions))]

use qmc_rs::fermion::afqmc::{AfqmcSampler, Constraint, PopulationControl};
use qmc_rs::fermion::hubbard::HubbardModel;
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

#[derive(Clone, Copy)]
struct HubbardCase {
    periodic: bool,
    interaction: f64,
    equilibration_sweeps: usize,
    back_propagation_depth: usize,
}

fn run(case: HubbardCase, seed: u64, control: PopulationControl) -> [f64; 5] {
    let graph = CsrGraph::square(4, 4, case.periodic).expect("4×4 square");
    let model = HubbardModel::new(graph, 1.0, case.interaction, 0.0, 0.1, 4)
        .expect("Hubbard model with delta tau 0.025");
    let mut walker = AfqmcSampler::with_constraint(model, 512, Constraint::Path)
        .expect("half-filled real path")
        .with_absorbing_path()
        .expect("absorbing overlap boundary")
        .with_population_control(control);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    for _ in 0..case.equilibration_sweeps {
        walker.sweep(&mut rng);
    }
    let mut sum = [0.0; 5];
    let blocks = 16;
    for _ in 0..blocks {
        let sample = walker
            .sample_back_propagated(&mut rng, case.back_propagation_depth, &[])
            .expect("stable walker ancestry");
        assert!((sample.back_propagated.density - 1.0).abs() < 1e-8);
        let values = [
            sample.mixed.energy / 16.0,
            sample.back_propagated.energy / 16.0,
            sample.mixed.double_occupancy,
            sample.back_propagated.double_occupancy,
            walker.path_acceptance(),
        ];
        for (total, value) in sum.iter_mut().zip(values) {
            assert!(value.is_finite());
            *total += value / f64::from(blocks);
        }
    }
    sum
}

fn ensemble(case: HubbardCase, control: PopulationControl) -> [(f64, f64); 5] {
    let samples: Vec<_> = std::thread::scope(|scope| {
        (0..8)
            .map(|seed| scope.spawn(move || run(case, 12001 + seed, control)))
            .collect::<Vec<_>>()
            .into_iter()
            .map(|thread| thread.join().expect("AFQMC replica"))
            .collect()
    });
    std::array::from_fn(|observable| {
        let count = samples.len() as f64;
        let mean = samples.iter().map(|values| values[observable]).sum::<f64>() / count;
        let error = (samples
            .iter()
            .map(|values| (values[observable] - mean).powi(2))
            .sum::<f64>()
            / (count * (count - 1.0)))
            .sqrt();
        (mean, error)
    })
}

#[test]
fn four_by_four_afqmc_literature_benchmark() {
    const PERIODIC_ENERGY: f64 = -1.626_098_232_762_519;
    const PERIODIC_DOUBLE_OCCUPANCY: f64 = 0.160_846_118_714_822;
    for (case, reference) in [
        (
            HubbardCase {
                periodic: true,
                interaction: 2.0,
                equilibration_sweeps: 240,
                back_propagation_depth: 24,
            },
            PERIODIC_ENERGY,
        ),
        (
            HubbardCase {
                periodic: true,
                interaction: 2.0,
                equilibration_sweeps: 960,
                back_propagation_depth: 96,
            },
            PERIODIC_ENERGY,
        ),
        // The paper's extrapolated RNN value is -4.4223(4)t/site for
        // U*n_up*n_down - U/2*n. The centered Hamiltonian adds U/4 per site.
        (
            HubbardCase {
                periodic: false,
                interaction: 8.0,
                equilibration_sweeps: 240,
                back_propagation_depth: 24,
            },
            -4.4223 + 8.0 / 4.0,
        ),
    ] {
        for control in [PopulationControl::Resample, PopulationControl::Comb] {
            let [mixed, pure, mixed_d, pure_d, acceptance] = ensemble(case, control);
            println!(
                "4x4 PBC={} U={} eq={} depth={} {control:?}: E_mixed={mixed:?} E_BP={pure:?} D_mixed={mixed_d:?} D_BP={pure_d:?} path_acceptance={acceptance:?}",
                case.periodic, case.interaction, case.equilibration_sweeps, case.back_propagation_depth
            );
            assert!(
                (pure.0 - reference).abs() < (mixed.0 - reference).abs(),
                "back propagation should reduce the energy discrepancy"
            );
            let source = if case.periodic {
                assert!(
                    (pure_d.0 - PERIODIC_DOUBLE_OCCUPANCY).abs()
                        < (mixed_d.0 - PERIODIC_DOUBLE_OCCUPANCY).abs(),
                    "back propagation should reduce the double-occupancy discrepancy"
                );
                "Lanczos ED"
            } else {
                "Fig. 6 RNN"
            };
            println!(
                "  {source} {reference:.9}, delta E_mixed={:+.6}, delta E_BP={:+.6}",
                mixed.0 - reference,
                pure.0 - reference
            );
        }
    }
}
