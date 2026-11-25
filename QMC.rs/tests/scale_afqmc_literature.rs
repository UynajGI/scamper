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
    side: usize,
    periodic: bool,
    walkers: usize,
    interaction: f64,
    equilibration_sweeps: usize,
    back_propagation_depth: usize,
}

fn run(
    case: HubbardCase,
    seed: u64,
    control: PopulationControl,
    staggered_field: Option<f64>,
) -> [f64; 5] {
    let graph = CsrGraph::square(case.side, case.side, case.periodic).expect("square graph");
    let sites = graph.site_count() as f64;
    let model = HubbardModel::new(graph, 1.0, case.interaction, 0.0, 0.1, 4)
        .expect("Hubbard model with delta tau 0.025");
    let mut walker = match staggered_field {
        Some(field) => AfqmcSampler::with_paired_staggered_trial(model, case.walkers, field),
        None => AfqmcSampler::with_constraint(model, case.walkers, Constraint::Path)
            .and_then(AfqmcSampler::with_absorbing_path),
    }
    .expect("half-filled absorbing path")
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
            sample.mixed.energy / sites,
            sample.back_propagated.energy / sites,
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

fn replicas(
    case: HubbardCase,
    control: PopulationControl,
    staggered_field: Option<f64>,
) -> Vec<[f64; 5]> {
    std::thread::scope(|scope| {
        (0..8)
            .map(|seed| scope.spawn(move || run(case, 12001 + seed, control, staggered_field)))
            .collect::<Vec<_>>()
            .into_iter()
            .map(|thread| thread.join().expect("AFQMC replica"))
            .collect()
    })
}

fn summarize(samples: &[[f64; 5]]) -> [(f64, f64); 5] {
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

const PERIODIC_ENERGY: f64 = -1.626_098_232_762_519;
const PERIODIC_DOUBLE_OCCUPANCY: f64 = 0.160_846_118_714_822;

#[test]
fn four_by_four_afqmc_literature_benchmark() {
    for (case, reference) in [
        (
            HubbardCase {
                side: 4,
                periodic: true,
                walkers: 512,
                interaction: 2.0,
                equilibration_sweeps: 240,
                back_propagation_depth: 24,
            },
            PERIODIC_ENERGY,
        ),
        (
            HubbardCase {
                side: 4,
                periodic: true,
                walkers: 512,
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
                side: 4,
                periodic: false,
                walkers: 512,
                interaction: 8.0,
                equilibration_sweeps: 240,
                back_propagation_depth: 24,
            },
            -4.4223 + 8.0 / 4.0,
        ),
    ] {
        for control in [PopulationControl::Resample, PopulationControl::Comb] {
            let [mixed, pure, mixed_d, pure_d, acceptance] =
                summarize(&replicas(case, control, None));
            println!(
                "4x4 PBC={} U={} eq={} depth={} {control:?}: E_mixed={mixed:?} E_BP={pure:?} D_mixed={mixed_d:?} D_BP={pure_d:?} path_acceptance={acceptance:?}",
                case.periodic,
                case.interaction,
                case.equilibration_sweeps,
                case.back_propagation_depth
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

#[test]
#[ignore = "four-site ED comparison at two walker populations"]
fn paired_staggered_trial_four_site_ed() {
    // The 2×2 open graph is the four-site ring, with one hop per bond.
    let mut case = HubbardCase {
        side: 2,
        periodic: false,
        walkers: 512,
        interaction: 2.0,
        equilibration_sweeps: 240,
        back_propagation_depth: 96,
    };
    // Exact diagonalization in the (N_up, N_down) = (2, 2) sector.
    const ENERGY: f64 = -1.207_106_781_186_548;
    const DOUBLE_OCCUPANCY: f64 = 0.113_270_459_830_493;
    for (walkers, field) in [(512, 0.2), (512, 0.5), (4096, 0.5)] {
        case.walkers = walkers;
        let [mixed, pure, mixed_d, pure_d, acceptance] =
            summarize(&replicas(case, PopulationControl::Resample, Some(field)));
        println!(
            "four-site ring walkers={walkers} Δ={field}: E_mixed={mixed:?} E_BP={pure:?} D_mixed={mixed_d:?} D_BP={pure_d:?} path_acceptance={acceptance:?}"
        );
        assert_eq!(acceptance.0, 1.0);
        println!(
            "  BP minus ED: E={:+.9} D={:+.9}",
            pure.0 - ENERGY,
            pure_d.0 - DOUBLE_OCCUPANCY
        );
    }
}

#[test]
#[ignore = "matched 4×4 trial comparison with eight replicas per trial"]
fn four_by_four_paired_staggered_trial_control() {
    let case = HubbardCase {
        side: 4,
        periodic: true,
        walkers: 512,
        interaction: 2.0,
        equilibration_sweeps: 960,
        back_propagation_depth: 96,
    };
    let control = PopulationControl::Resample;
    let (baseline, weak, strong) = std::thread::scope(|scope| {
        let baseline = scope.spawn(|| replicas(case, control, None));
        let weak = scope.spawn(|| replicas(case, control, Some(0.2)));
        let strong = scope.spawn(|| replicas(case, control, Some(0.5)));
        (
            baseline.join().expect("kinetic trial"),
            weak.join().expect("Δ = 0.2 trial"),
            strong.join().expect("Δ = 0.5 trial"),
        )
    });
    let [_, baseline_energy, _, baseline_double, _] = summarize(&baseline);
    for (field, samples) in [(None, &baseline), (Some(0.2), &weak), (Some(0.5), &strong)] {
        let [mixed, pure, mixed_d, pure_d, acceptance] = summarize(samples);
        println!(
            "4×4 PBC U=2 Δ={field:?}: E_mixed={mixed:?} E_BP={pure:?} D_mixed={mixed_d:?} D_BP={pure_d:?} path_acceptance={acceptance:?}"
        );
        println!(
            "  BP minus ED: E={:+.9} D={:+.9}",
            pure.0 - PERIODIC_ENERGY,
            pure_d.0 - PERIODIC_DOUBLE_OCCUPANCY,
        );
        if field.is_some() {
            assert_eq!(acceptance.0, 1.0);
            let differences: Vec<_> = samples
                .iter()
                .zip(&baseline)
                .map(|(trial, base)| std::array::from_fn(|i| trial[i] - base[i]))
                .collect();
            let [_, energy, _, double, _] = summarize(&differences);
            println!("  BP minus kinetic trial (matched seeds): E={energy:?} D={double:?}");
            assert!(energy.0 + 3.0 * energy.1 < 0.0);
            assert!(double.0 + 3.0 * double.1 < 0.0);
            assert!((pure.0 - PERIODIC_ENERGY).abs() < (baseline_energy.0 - PERIODIC_ENERGY).abs());
            assert!(
                (pure_d.0 - PERIODIC_DOUBLE_OCCUPANCY).abs()
                    < (baseline_double.0 - PERIODIC_DOUBLE_OCCUPANCY).abs()
            );
        }
    }
}
