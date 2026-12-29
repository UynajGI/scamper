use qmc_rs::{fermion::afqmc::AfqmcSampler, fermion::hubbard::HubbardModel, graph::CsrGraph};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus as Stream;

#[path = "afqmc_windows/unguided_growth.rs"]
mod unguided_growth;

fn model(u: f64) -> HubbardModel {
    HubbardModel::new(CsrGraph::square(2, 2, false).unwrap(), 1., u, 0., 0.1, 4).unwrap()
}

#[test]
fn phase_projection_requires_norm_guidance_and_preserves_the_free_sector() {
    let mut rng = Stream::seed_from_u64(12003);
    let overlap = AfqmcSampler::with_released_phase(model(2.), 32, 2, 2).unwrap();
    assert!(overlap.independent_phase_projection(4, &mut rng).is_err());
    for (up, down, energy) in [(2, 2, -1.), (2, 1, -1.), (4, 4, 0.)] {
        let mut s = AfqmcSampler::with_phase_norm_guide(model(0.), 16, up, down).unwrap();
        for _ in 0..9 {
            s.sweep(&mut rng);
        }
        let result = s.independent_phase_projection(7, &mut rng).unwrap();
        assert!((result.energy - energy).abs() < 1e-12);
        assert!((result.density - (up + down) as f64 / 4.).abs() < 1e-12);
        assert!((result.phase_signal - 1.).abs() < 1e-12);
        if down == 1 || down == 4 {
            assert!((result.double_occupancy - (up * down) as f64 / 16.).abs() < 1e-12);
        }
    }
}

use carlo_rs::{Context, Run, RunConfig, RunId, TaskId};
use qmc_rs::fermion::afqmc::{AfqmcWindows, PhaseProjection};

#[test]
fn projection_diagnostics_distinguish_inputs_statistics_and_signals() {
    use qmc_rs::fermion::afqmc::PhaseProjectionError as Error;

    let row = PhaseProjection {
        energy: -1.,
        density: 1.,
        double_occupancy: 0.25,
        phase_signal: -1.,
        mean_overlap: -0.5,
    };
    let reject = |rows: &[PhaseProjection], error| {
        assert_eq!(
            PhaseProjection::try_resolved_replicas(rows).unwrap_err(),
            error
        );
        assert!(PhaseProjection::resolved_replicas(rows).is_none());
    };
    reject(&[], Error::TooFewReplicas { count: 0 });
    for (field, bad) in [
        (
            "mean_overlap",
            PhaseProjection {
                mean_overlap: f64::NAN,
                ..row
            },
        ),
        (
            "phase_signal",
            PhaseProjection {
                phase_signal: f64::INFINITY,
                ..row
            },
        ),
        (
            "energy",
            PhaseProjection {
                energy: f64::NEG_INFINITY,
                ..row
            },
        ),
        (
            "density",
            PhaseProjection {
                density: f64::NAN,
                ..row
            },
        ),
        (
            "double_occupancy",
            PhaseProjection {
                double_occupancy: f64::NAN,
                ..row
            },
        ),
    ] {
        reject(&[row, bad], Error::NonFiniteInput { index: 1, field });
    }
    reject(
        &[PhaseProjection {
            phase_signal: -1. - 2e-12,
            ..row
        }; 2],
        Error::InvalidPhaseSignal { index: 0 },
    );
    reject(
        &[
            row,
            PhaseProjection {
                energy: f64::MAX,
                ..row
            },
        ],
        Error::NonFiniteStatistics { field: "energy" },
    );
    reject(
        &[PhaseProjection {
            mean_overlap: 0.,
            ..row
        }; 2],
        Error::UnresolvedOverlap,
    );
    reject(
        &[PhaseProjection {
            phase_signal: 0.,
            ..row
        }; 2],
        Error::UnresolvedPhase,
    );
    reject(
        &[
            row,
            PhaseProjection {
                mean_overlap: -0.24,
                ..row
            },
        ],
        Error::UnresolvedOverlap,
    );
    reject(
        &[
            row,
            PhaseProjection {
                phase_signal: -0.49,
                ..row
            },
        ],
        Error::UnresolvedPhase,
    );

    let boundary = PhaseProjection {
        mean_overlap: -0.25,
        phase_signal: -0.5,
        ..row
    };
    let (mean, se) = PhaseProjection::try_resolved_replicas(&[row, boundary]).unwrap();
    assert_eq!((mean.mean_overlap, se.mean_overlap), (-0.375, 0.125));
    assert_eq!((mean.phase_signal, se.phase_signal), (-0.75, 0.25));
    let tiny = PhaseProjection {
        mean_overlap: f64::EPSILON / 2.,
        phase_signal: 1. + 1e-12,
        ..row
    };
    assert!(PhaseProjection::try_resolved_replicas(&[tiny; 2]).is_ok());
}

#[test]
fn independent_replicas_require_resolved_overlap_and_phase() {
    let row = PhaseProjection {
        energy: -1.,
        density: 1.,
        double_occupancy: 0.25,
        phase_signal: 0.8,
        mean_overlap: 0.04,
    };
    let combine = |other| PhaseProjection::resolved_replicas(&[row, other]);
    assert!(PhaseProjection::resolved_replicas(&[row]).is_none());
    assert!(combine(PhaseProjection {
        mean_overlap: -0.04,
        ..row
    })
    .is_none());
    assert!(combine(PhaseProjection {
        mean_overlap: 0.001,
        ..row
    })
    .is_none());
    assert!(combine(PhaseProjection {
        phase_signal: 0.02,
        ..row
    })
    .is_none());
    assert!(combine(PhaseProjection {
        density: f64::NAN,
        ..row
    })
    .is_none());
    let (avg, se) = combine(PhaseProjection {
        energy: -1.5,
        ..row
    })
    .unwrap();
    assert_eq!(avg.energy, -1.25);
    assert_eq!(se.energy, 0.25);
    assert_eq!(se.mean_overlap, 0.);
}

#[test]
#[ignore = "release: original eight, next 24, 32 controls and 32 held-out four-site replicas"]
fn kinetic_trial_independent_projections() {
    replica_gate(&[512, 4096], None);
}

#[test]
#[ignore = "release: kinetic selection at fixed four-site trial, including small population"]
fn kinetic_guided_independent_projections() {
    replica_gate(&[256, 512, 4096], Some(0.25));
}

#[test]
fn growth_weights_use_aligned_windows_and_whole_chain_deletions() {
    let base = PhaseProjection {
        energy: -1.,
        density: 1.,
        double_occupancy: 0.25,
        phase_signal: 1.,
        mean_overlap: 0.5,
    };
    let mut chains = vec![vec![(base, 800.), (base, -900.)]; 16];
    for chain in &mut chains[..8] {
        chain[0].0.energy = -2.;
        chain[1].0.energy = 0.;
        chain[0].1 += 2f64.ln();
        chain[1].0.mean_overlap *= 2.;
    }
    let report = PhaseProjection::growth_replicas(&chains).unwrap();
    assert!((report.mean[0] + 1.).abs() < 1e-12 && report.stderr[0] < 1e-12);
    assert!((report.min_effective_replicas - 14.4).abs() < 1e-12);
    assert!((report.max_share - 1. / 12.).abs() < 1e-12);
    for chain in &mut chains {
        chain[1].0.energy = -1.;
    }
    let value = PhaseProjection::growth_replicas(&chains).unwrap();
    let deleted = [-0.5 * (1. + 36. / 22.), -0.5 * (1. + 39. / 23.)];
    let exact = 16. * (-4. / 3.) - 15. * (deleted[0] + deleted[1]) / 2.;
    assert!((value.mean[0] - exact).abs() < 1e-12);
    assert!((value.stderr[0] - 15f64.sqrt() * (deleted[0] - deleted[1]) / 2.).abs() < 1e-12);
    for bad in [f64::NAN, f64::INFINITY, 2000.] {
        let mut invalid = chains.clone();
        invalid[0][0].1 = bad;
        assert!(PhaseProjection::growth_replicas(&invalid).is_none());
    }
    chains[0][0].0.mean_overlap = -0.5;
    assert!(PhaseProjection::growth_replicas(&chains).is_none());
    chains[0].clear();
    assert!(PhaseProjection::growth_replicas(&chains).is_none());
}

fn replica_gate(populations: &[usize], guide_time: Option<f64>) {
    use rayon::prelude::*;
    let mut failures = Vec::new();
    for &population in populations {
        let rows: Vec<_> = (12001..=12096u64)
            .into_par_iter()
            .map(|seed| {
                let adapter =
                    AfqmcWindows::independent_phase(model(2.), population, 2, 2, 96, Some(0.5))
                        .unwrap();
                let adapter = match guide_time {
                    None => adapter.with_unguided_growth_tracking().unwrap(),
                    Some(time) => adapter.with_kinetic_guide(time).unwrap(),
                };
                let config = RunConfig {
                    thermalization_sweeps: 240,
                    measurement_sweeps: 16,
                    binsize: 1,
                    ..Default::default()
                };
                let mut run = Run::from_parts(
                    Context::new_with_binsize(Stream::seed_from_u64(seed), 240, 1),
                    adapter,
                    TaskId(1),
                    RunId(1),
                    config,
                );
                while !run.is_complete() {
                    run.step();
                    run.mc().status().unwrap();
                }
                let data = run.context().finalize_measurements();
                assert_eq!(data["AfqmcWindowValid"].mean, 1.);
                assert_eq!(data["AfqmcIndependentEnergy"].n_bins, 16);
                assert!((data["AfqmcIndependentDensity"].mean - 1.).abs() < 1e-10);
                let signal = data["AfqmcIndependentPhaseSignal"].mean;
                let overlap = data["AfqmcIndependentOverlap"].mean;
                let row = PhaseProjection {
                    energy: data["AfqmcIndependentEnergy"].mean / 4.,
                    double_occupancy: data["AfqmcIndependentDoubleOccupancy"].mean,
                    density: data["AfqmcIndependentDensity"].mean,
                    phase_signal: signal,
                    mean_overlap: overlap,
                };
                println!(
                    "N={population} seed={seed} E={} D={} signal={signal} overlap={overlap}",
                    row.energy, row.double_occupancy
                );
                let mut windows = Vec::new();
                if guide_time.is_none() {
                    let obs = run.context().measurements().observables();
                    assert_eq!(data["AfqmcIndependentLogGrowth"].n_bins, 16);
                    for t in 0..16 {
                        let value = |key: &str| obs[key].bins()[t][0];
                        windows.push((
                            PhaseProjection {
                                energy: value("AfqmcIndependentEnergy") / 4.,
                                double_occupancy: value("AfqmcIndependentDoubleOccupancy"),
                                density: value("AfqmcIndependentDensity"),
                                phase_signal: value("AfqmcIndependentPhaseSignal"),
                                mean_overlap: value("AfqmcIndependentOverlap"),
                            },
                            value("AfqmcIndependentLogGrowth"),
                        ));
                    }
                }
                (row, windows)
            })
            .collect();
        for (seeds, sample) in [
            ("12001-12008", &rows[..8]),
            ("12009-12032", &rows[8..32]),
            ("12001-12032", &rows[..32]),
            ("12033-12064", &rows[32..64]),
            ("12065-12096", &rows[64..]),
        ] {
            println!("seeds={seeds}");
            let means: Vec<_> = sample.iter().map(|(row, _)| *row).collect();
            let growth = guide_time.is_none().then(|| {
                let chains: Vec<_> = sample
                    .iter()
                    .map(|(_, windows)| windows.as_slice())
                    .collect();
                PhaseProjection::growth_replicas(&chains).expect("unresolved growth weights")
            });
            check_replica_means(population, &means, growth, seeds, &mut failures);
        }
    }
    assert!(
        failures.is_empty(),
        "failed (population, replicas, column): {failures:?}"
    );
}

fn check_replica_means(
    population: usize,
    rows: &[PhaseProjection],
    growth: Option<qmc_rs::fermion::afqmc::GrowthEstimate>,
    seeds: &str,
    failures: &mut Vec<(usize, usize, usize)>,
) {
    let (mean, error) =
        PhaseProjection::resolved_replicas(rows).expect("unresolved phase or overlap");
    let n = rows.len();
    for (i, (window, ground)) in [
        (-1.207093766162191, -1.207106781186548),
        (0.113328786001302, 0.113270459830493),
    ]
    .into_iter()
    .enumerate()
    {
        let equal = [mean.energy, mean.double_occupancy][i];
        let equal_se = [error.energy, error.double_occupancy][i];
        let (avg, se) = if let Some(report) = growth {
            let z = (equal - window) / equal_se;
            println!("equal N={population} seeds={seeds} column={i} mean={equal} se={equal_se} window_z={z} ground_error={}", equal - ground);
            if population == 512 && seeds == "12065-12096" && i == 1 {
                assert!((z + 3.3181516).abs() < 1e-6, "equal-weight control z={z}");
            }
            let column = [0, 2][i];
            (report.mean[column], report.stderr[column])
        } else {
            (equal, equal_se)
        };
        println!(
            "N={population} replicas={n} column={i} mean={avg} se={se} window_z={} ground_error={}",
            (avg - window) / se,
            avg - ground
        );
        if !((avg - window).abs() < 3. * se && (avg - ground).abs() < 0.008) {
            failures.push((population, rows.len(), i));
        }
    }
}
