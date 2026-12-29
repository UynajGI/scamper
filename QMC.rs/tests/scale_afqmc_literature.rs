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
    norm_guide: bool,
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
        Some(field) if case.norm_guide => {
            AfqmcSampler::with_paired_norm_guide(model, case.walkers, field)
        }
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
                norm_guide: false,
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
                norm_guide: false,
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
                norm_guide: false,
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
fn paired_staggered_trial_four_site_ed() {
    for (walkers, field) in ED_CASES {
        let (energy, double) = ring_errors(true, walkers, field, 240, 96);
        assert!(energy.abs() < 0.008, "energy per site error {energy}");
        assert!(double.abs() < 0.008, "double occupancy error {double}");
    }
}

const ED_CASES: [(usize, f64); 3] = [(512, 0.2), (512, 0.5), (4096, 0.5)];

// Independent of the discrete, finite-window reference. The open square
// has one hop per bond. ED is in the (2,2) sector with centered interaction.
fn ring_errors(
    norm_guide: bool,
    walkers: usize,
    field: f64,
    warm: usize,
    depth: usize,
) -> (f64, f64) {
    const ENERGY: f64 = -1.207_106_781_186_548;
    const DOUBLE_OCCUPANCY: f64 = 0.113_270_459_830_493;
    let case = HubbardCase {
        norm_guide,
        side: 2,
        periodic: false,
        walkers,
        interaction: 2.0,
        equilibration_sweeps: warm,
        back_propagation_depth: depth,
    };
    let start = std::time::Instant::now();
    let [_, pure, _, pure_d, acceptance] =
        summarize(&replicas(case, PopulationControl::Resample, Some(field)));
    assert_eq!(acceptance.0, 1.0);
    let errors = (pure.0 - ENERGY, pure_d.0 - DOUBLE_OCCUPANCY);
    println!("ring norm={norm_guide} Δ={field} N={walkers} warm={warm} depth={depth} E/site={pure:?} D={pure_d:?} minus ED={errors:?} cost={:?}",start.elapsed());
    errors
}

#[test]
#[ignore = "historical overlap-guided BP negative control"]
fn four_site_overlap_negative_control() {
    for (walkers, field) in ED_CASES {
        let (_, double) = ring_errors(false, walkers, field, 240, 96);
        assert!(double >= 0.008, "revisit historical failure: {double}");
    }
}

#[test]
#[ignore = "projection-time scan around the original 240/96 window"]
fn four_site_projection_scan() {
    for (warm, depth) in [(120, 48), (480, 192)] {
        let (energy, double) = ring_errors(true, 4096, 0.5, warm, depth);
        assert!(energy.abs() < 0.008, "energy per site error {energy}");
        assert!(double.abs() < 0.008, "double occupancy error {double}");
    }
}

#[test]
fn four_site_small_population_long_window_negative_control() {
    let (energy, double) = ring_errors(true, 512, 0.5, 120, 48);
    assert!(energy.abs() < 0.008 && double.abs() < 0.008);
    let (energy, double) = ring_errors(true, 512, 0.5, 480, 192);
    assert!(double.abs() < 0.008);
    assert!(energy >= 0.008, "revisit long-window failure: {energy}");
}

#[test]
#[ignore = "matched 4×4 trial comparison with eight replicas per trial"]
fn four_by_four_paired_staggered_trial_control() {
    let case = HubbardCase {
        norm_guide: false,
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

// The public Phase constructors use the unpaired kinetic trial, even at
// half filling. Record the terminal signal separately from the step cosine.
#[test]
#[ignore = "open-shell Phase diagnostic against four-site ED"]
fn four_site_phase_negative_control() {
    for mode in ["constrained", "released"] {
        let [energy, double, ..] = phase_ring(mode);
        assert!(energy.0 + 1.207_106_781_186_548 > 0.008);
        assert!(double.0 - 0.113_270_459_830_493 > 0.008);
    }
}

#[test]
fn four_site_phase_ed() {
    let [energy, double, ..] = phase_ring("norm");
    assert!((energy.0 + 1.207_106_781_186_548).abs() < 0.008);
    assert!((double.0 - 0.113_270_459_830_493).abs() < 0.008);
}

#[test]
#[ignore = "independent kinetic-trial finite projection at high population"]
fn four_site_phase_finite_window() {
    let [energy, double, ..] = phase_population("norm", 4096, 8);
    // Generated by four_site_ground_projection_curve for the kinetic trial.
    assert!((energy.0 + 1.207_093_766_162_191).abs() < 3.0 * energy.1);
    assert!((double.0 - 0.113_328_786_001_302).abs() < 3.0 * double.1);
}

fn phase_ring(mode: &str) -> [(f64, f64); 5] {
    phase_population(mode, 512, 8)
}

#[test]
#[ignore = "32 replicas of the high-population Phase ground-state test"]
fn phase_ground_extended() {
    let [energy, double, ..] = phase_population("norm", 4096, 32);
    assert!((energy.0 + 1.207_106_781_186_548).abs() < 0.008);
    assert!((double.0 - 0.113_270_459_830_493).abs() < 0.008);
}

#[test]
#[ignore = "32 replicas of the small-population long-window test"]
fn paired_ground_extended() {
    use rayon::prelude::*;
    let case = HubbardCase {
        norm_guide: true,
        side: 2,
        periodic: false,
        walkers: 512,
        interaction: 2.0,
        equilibration_sweeps: 480,
        back_propagation_depth: 192,
    };
    let runs: Vec<_> = (12001..12033u64)
        .into_par_iter()
        .map(|seed| run(case, seed, PopulationControl::Resample, Some(0.5)))
        .collect();
    let [_, energy, _, double, acceptance] = summarize(&runs);
    println!("long BP E/site={energy:?} D={double:?}");
    for (i, row) in runs.iter().enumerate() {
        println!("{} {:.9} {:.9}", 12001 + i, row[1], row[3]);
    }
    assert_eq!(acceptance.0, 1.0);
    assert!((energy.0 + 1.207_106_781_186_548).abs() < 0.008);
    assert!((double.0 - 0.113_270_459_830_493).abs() < 0.008);
}

fn phase_population(mode: &str, walkers: usize, count: u64) -> [(f64, f64); 5] {
    use rayon::prelude::*;
    let start = std::time::Instant::now();
    let runs: Vec<_> = (12001..12001 + count)
        .into_par_iter()
        .map(|seed| {
            let graph = CsrGraph::square(2, 2, false).unwrap();
            let model = HubbardModel::new(graph, 1.0, 2.0, 0.0, 0.1, 4).unwrap();
            let mut s = if mode == "norm" {
                AfqmcSampler::with_phase_norm_guide(model, walkers, 2, 2)
            } else if mode == "released" {
                AfqmcSampler::with_released_phase(model, walkers, 2, 2)
            } else {
                AfqmcSampler::with_filling(model, walkers, Constraint::Phase, 2, 2)
            }
            .unwrap()
            .with_population_control(PopulationControl::Resample);
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            for _ in 0..240 {
                s.sweep(&mut rng);
            }
            let mut row = [0.0; 5];
            for _ in 0..16 {
                let bp = s.sample_back_propagated(&mut rng, 96, &[]).unwrap();
                row[0] += bp.back_propagated.energy / 64.0;
                row[1] += bp.back_propagated.double_occupancy / 16.0;
                row[2] += bp.back_propagated.density / 16.0;
                row[3] += s.released_phase_signal().unwrap_or_default().abs() / 16.0;
            }
            row[4] = s.mean_cos_phase();
            println!("{seed} {:.9} {:.9}", row[0], row[1]);
            row
        })
        .collect();
    if count == 32 {
        let [e, d, ..] = summarize(&runs[..8]);
        println!("first eight E/site={e:?} D={d:?}");
        assert!((e.0 + 1.207_106_781_186_548).abs() >= 0.008);
    }
    let stats = summarize(&runs);
    println!(
        "Phase mode={mode} N={walkers} [E/site,D,n,|signal|,cos]={stats:?} cost={:?}",
        start.elapsed()
    );
    assert!(stats.iter().all(|(m, e)| m.is_finite() && e.is_finite()));
    assert!((stats[2].0 - 1.0).abs() < 1e-8);
    stats
}
