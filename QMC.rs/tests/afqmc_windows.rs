use carlo_rs::{Context, Run, RunConfig, RunId, TaskId};
use qmc_rs::fermion::{
    afqmc::{AfqmcWindows, Constraint},
    AfqmcSampler, HubbardModel,
};
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus as Stream;

#[path = "afqmc_windows/parity.rs"]
mod parity;
#[path = "afqmc_windows/spin_growth.rs"]
mod spin_growth;
#[path = "afqmc_windows/square.rs"]
mod square;

type Chain = Run<AfqmcWindows, Stream>;
fn model(mu: f64) -> HubbardModel {
    HubbardModel::new(CsrGraph::square(2, 2, false).unwrap(), 1.0, 2.0, mu, 0.1, 4).unwrap()
}
fn sampler(mode: &str) -> AfqmcSampler {
    match mode {
        "original" => AfqmcSampler::with_paired_staggered_trial(model(0.0), 32, 0.5),
        "norm" => AfqmcSampler::with_paired_norm_guide(model(0.0), 32, 0.5),
        "phase_norm" | "phase_independent" => {
            AfqmcSampler::with_phase_norm_guide(model(0.2), 32, 2, 1)
        }
        "released" => AfqmcSampler::with_released_phase(model(0.2), 32, 2, 1),
        "phase" => AfqmcSampler::with_filling(model(0.2), 32, Constraint::Phase, 2, 1),
        _ => unreachable!(),
    }
    .unwrap()
}
fn adapter(mode: &str) -> AfqmcWindows {
    if let Some(base) = mode.strip_prefix("growth_") {
        adapter(base).with_growth_tracking()
    } else if mode == "spin_growth" {
        AfqmcWindows::independent_with_growth(model(0.), 32, 0.5, 3)
    } else if mode == "spin_force" {
        adapter("spin_growth").with_spin_force_bias()
    } else if mode == "spin_rotated" {
        adapter("spin_force").with_pair_rotations(16)
    } else if mode == "staggered" {
        AfqmcWindows::independent_staggered_phase(model(0.), 32, 0.5, 3, Some(0.5))
            .unwrap()
            .with_kinetic_guide(0.25)
    } else if mode == "independent" {
        AfqmcWindows::independent(model(0.0), 32, 0.5, 3)
    } else if mode == "phase_independent" {
        AfqmcWindows::independent_phase(model(0.2), 32, 2, 1, 3, None)
    } else if matches!(mode, "guided" | "guided_adaptive" | "phase_adaptive") {
        let fraction = (mode != "guided").then_some(0.5);
        let base = AfqmcWindows::independent_phase(model(0.2), 32, 2, 1, 3, fraction).unwrap();
        if mode == "phase_adaptive" {
            Ok(base)
        } else {
            base.with_kinetic_guide(0.25)
        }
    } else {
        AfqmcWindows::replay(sampler(mode), 3)
    }
    .unwrap()
}
fn config() -> RunConfig {
    RunConfig {
        thermalization_sweeps: 5,
        measurement_sweeps: 8,
        binsize: 2,
        ..Default::default()
    }
}
fn chain(mode: &str) -> Chain {
    Chain::from_parts(
        Context::new_with_binsize(Stream::seed_from_u64(991), 5, 2),
        adapter(mode),
        TaskId(1),
        RunId(1),
        config(),
    )
}
fn names(mode: &str) -> [&'static str; 2] {
    if matches!(
        mode,
        "independent"
            | "spin_growth"
            | "spin_force"
            | "spin_rotated"
            | "phase_independent"
            | "phase_adaptive"
            | "guided"
            | "guided_adaptive"
            | "staggered"
    ) {
        ["AfqmcIndependentEnergy", "AfqmcIndependentDoubleOccupancy"]
    } else {
        ["AfqmcBpEnergy", "AfqmcBpDoubleOccupancy"]
    }
}
const MODES: [&str; 7] = [
    "phase_independent",
    "released",
    "original",
    "norm",
    "phase",
    "independent",
    "phase_norm",
];
#[test]
fn real_carlo_windows_match_public_calls() {
    for mode in MODES {
        let mut rng = Stream::seed_from_u64(991);
        let expected: Vec<_> = if mode == "independent" {
            AfqmcSampler::paired_projection(
                model(0.0),
                32,
                0.5,
                3,
                &[5, 8, 11, 14, 17, 20, 23, 26],
                &mut rng,
            )
            .unwrap()
            .iter()
            .map(|o| [4.0 * o.energy, o.double_occupancy])
            .collect()
        } else {
            let mut s = sampler(mode);
            let mut bra = rng.clone();
            bra.jump();
            for _ in 0..5 {
                s.sweep(&mut rng);
            }
            (0..8)
                .map(|_| {
                    if mode == "phase_independent" {
                        let obs = s.independent_phase_projection(3, &mut bra).unwrap();
                        for _ in 0..3 {
                            s.sweep(&mut rng);
                        }
                        return [4. * obs.energy, obs.double_occupancy];
                    }
                    let o = s
                        .sample_back_propagated(&mut rng, 3, &[])
                        .unwrap()
                        .back_propagated;
                    [o.energy, o.double_occupancy]
                })
                .collect()
        };
        let mut run = chain(mode);
        while !run.is_complete() {
            run.step();
            run.mc().status().unwrap();
        }
        let cos = run.mc().sampler().mean_cos_phase();
        if matches!(mode, "phase" | "released") {
            assert!(cos.is_finite());
        }
        let obs = run.context().finalize_measurements();
        assert_eq!(obs["AfqmcWindowValid"].mean, 1.0);
        for (i, key) in names(mode).into_iter().enumerate() {
            let mean = expected.iter().map(|o| o[i]).sum::<f64>() / 8.0;
            println!("{mode} {key}={mean:.10} cos={cos}");
            assert_eq!(obs[key].n_bins, 4);
            assert!((obs[key].mean - mean).abs() < 1e-13);
        }
    }
}
#[test]
fn compute_windows_preserve_bins_and_streams_across_pool_changes() {
    use carlo_rs::ComputeContext;
    let one = ComputeContext::cpu(1, 1 << 20).unwrap();
    let many = ComputeContext::cpu(3, 1 << 20).unwrap();
    for mode in ["norm", "phase", "released", "phase_norm", "guided_adaptive"] {
        let mut serial = chain(mode);
        let mut parallel = chain(mode);
        for ctx in [&one, &many].into_iter().cycle() {
            parallel.context_mut().set_compute_context(ctx.clone());
            assert_eq!(serial.try_step().unwrap(), parallel.try_step().unwrap());
            serial.mc().status().unwrap();
            parallel.mc().status().unwrap();
            assert_eq!(serial.context().rng, parallel.context().rng, "{mode}");
            assert_eq!(ctx.reserved_bytes(), 0);
            if serial.is_complete() {
                break;
            }
        }
        assert_eq!(
            parallel.context().finalize_measurements()["AfqmcWindowValid"].mean,
            1.
        );
        assert_same_bins(&serial, &parallel);
    }
    assert!(one.peak_reserved_bytes() > 0 && many.peak_reserved_bytes() > 0);
}

#[test]
fn adaptive_ket_preserves_the_auxiliary_field_stream() {
    for fraction in [f64::NAN, -0.1, 0., 1.1] {
        assert!(AfqmcWindows::independent_phase(model(0.2), 32, 2, 1, 3, Some(fraction)).is_err());
    }
    let mut fixed = chain("phase_independent");
    let mut adaptive = chain("phase_adaptive");
    let mut weighted = false;
    while !fixed.is_complete() {
        assert_eq!(fixed.try_step().unwrap(), adaptive.try_step().unwrap());
        assert_eq!(fixed.context().rng, adaptive.context().rng);
        let ess = adaptive.mc().sampler().effective_samples();
        assert!((16. - 1e-10..=32. + 1e-10).contains(&ess));
        weighted |= ess < 32. - 1e-10;
    }
    assert!(weighted);
}

#[test]
fn guided_selection_preserves_stream_and_rejects_invalid_parameters() {
    for time in [0., -1., f64::NAN, f64::INFINITY, f64::MAX] {
        assert!(adapter("phase_independent")
            .with_kinetic_guide(time)
            .is_err());
    }
    for mode in ["independent", "phase_norm", "guided"] {
        assert!(adapter(mode).with_kinetic_guide(0.25).is_err());
    }
    let mut fixed = chain("phase_independent");
    let mut guided = chain("guided");
    let mut weighted = false;
    while !fixed.is_complete() {
        assert_eq!(fixed.try_step().unwrap(), guided.try_step().unwrap());
        assert_eq!(fixed.context().rng, guided.context().rng);
        weighted |= guided.mc().sampler().effective_samples() < 32. - 1e-10;
    }
    assert!(weighted);
    #[cfg(feature = "hdf5")]
    {
        use carlo_rs::MonteCarlo;
        let mut other = adapter("phase_independent")
            .with_kinetic_guide(0.125)
            .unwrap();
        let before = other.checkpoint_bytes().unwrap();
        assert!(other
            .restore_checkpoint_bytes(&guided.mc().checkpoint_bytes().unwrap())
            .is_err());
        assert_eq!(before, other.checkpoint_bytes().unwrap());
    }
}

#[test]
fn staggered_phase_pairs_both_sides_at_half_filling() {
    let make =
        |mu, field| AfqmcWindows::independent_staggered_phase(model(mu), 32, field, 3, Some(0.5));
    assert!(make(0.2, 0.5).is_err());
    assert!(make(0., 0.).is_err());
    assert!(make(0., f64::NAN).is_err());
    let mut run = chain("growth_staggered");
    while !run.is_complete() {
        run.try_step().unwrap();
    }
    let data = run.context().finalize_measurements();
    assert!((data["AfqmcIndependentPhaseSignal"].mean - 1.).abs() < 1e-12);
    assert!(data["AfqmcIndependentOverlap"].mean > 0.);
    #[cfg(feature = "hdf5")]
    {
        use carlo_rs::MonteCarlo;
        let mut other = make(0., 0.25)
            .unwrap()
            .with_kinetic_guide(0.25)
            .unwrap()
            .with_growth_tracking()
            .unwrap();
        assert!(other
            .restore_checkpoint_bytes(&run.mc().checkpoint_bytes().unwrap())
            .is_err());
    }
}

const GROWTH: &str = "AfqmcIndependentLogGrowth";

fn assert_same_bins(a: &Chain, b: &Chain) {
    let other = b.context().measurements().observables();
    for (name, obs) in a.context().measurements().observables() {
        if !name.starts_with("Afqmc") {
            continue;
        }
        let bins = other[name].bins();
        assert_eq!(obs.bins().len(), bins.len(), "{name}");
        for (x, y) in obs.bins().iter().zip(bins) {
            assert_eq!(x[0].to_bits(), y[0].to_bits(), "{name}");
        }
    }
}

#[test]
fn growth_only_adds_one_scalar_to_fresh_guided_windows() {
    use carlo_rs::MonteCarlo;
    for mode in MODES.into_iter().chain(["phase_adaptive", "growth_guided"]) {
        assert!(adapter(mode).with_growth_tracking().is_err());
    }
    for mode in ["guided", "guided_adaptive"] {
        let mut started = adapter(mode);
        started.sweep(&mut Context::new_with_binsize(
            Stream::seed_from_u64(991),
            5,
            1,
        ));
        assert!(started.with_growth_tracking().is_err());
        let mut plain = chain(mode);
        let mut tracked = chain(&format!("growth_{mode}"));
        while !plain.is_complete() {
            assert_eq!(plain.try_step().unwrap(), tracked.try_step().unwrap());
            assert_eq!(plain.context().rng, tracked.context().rng);
        }
        assert_same_bins(&plain, &tracked);
        let old = plain.context().measurements().observables();
        let new = tracked.context().measurements().observables();
        assert!(!old.contains_key(GROWTH));
        assert_eq!(new.len(), old.len() + 1);
        let bins = new[GROWTH].bins();
        assert_eq!(bins.len(), 4);
        assert!(bins.iter().all(|x| x[0].is_finite()));
        assert_ne!(bins[0][0], bins[3][0]);
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn first_window_uses_warmup_growth_before_advancing_the_ket() {
    use carlo_rs::{MonteCarlo, RunPhase};
    for mode in ["growth_guided", "growth_guided_adaptive"] {
        let first = |warm: u64| {
            let mut mc = adapter(mode);
            let mut ctx = Context::new_with_binsize(Stream::seed_from_u64(991), warm, 1);
            ctx.enter_phase(RunPhase::Thermalization);
            for _ in 0..warm {
                mc.sweep(&mut ctx);
            }
            let state: serde_json::Value =
                serde_json::from_slice(&mc.checkpoint_bytes().unwrap()).unwrap();
            let ket = f64::from_bits(state[3][0].as_u64().unwrap());
            assert!(state[3][1].is_null());
            ctx.enter_phase(RunPhase::Measurement);
            mc.sweep(&mut ctx);
            mc.measure(&mut ctx);
            let output = ctx.measurements().observables()[GROWTH].bins()[0][0];
            (ket, output)
        };
        // The jumped bra stream is initialized before any ket propagation.
        let (initial, bra) = first(0);
        assert_eq!(initial, 0.);
        let (ket, output) = first(5);
        assert_ne!(ket, 0.);
        assert_eq!(output.to_bits(), (ket + bra).to_bits());
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn growth_checkpoint_rejects_incompatible_or_nonfinite_state_atomically() {
    use carlo_rs::MonteCarlo;
    for (mode, other) in [("growth_guided", "guided"), ("spin_force", "spin_growth")] {
        let mut run = chain(mode);
        run.run(7);
        let bytes = run.mc().checkpoint_bytes().unwrap();
        let mut plain = adapter(other);
        let legacy = plain.checkpoint_bytes().unwrap();
        assert!(plain.restore_checkpoint_bytes(&bytes).is_err());
        assert_eq!(plain.checkpoint_bytes().unwrap(), legacy);
        assert!(run.mc_mut().restore_checkpoint_bytes(&legacy).is_err());
        for (index, bad) in [(0, f64::NAN), (1, f64::INFINITY)] {
            let mut state: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            state[3][index] = bad.to_bits().into();
            assert!(run
                .mc_mut()
                .restore_checkpoint_bytes(&serde_json::to_vec(&state).unwrap())
                .is_err());
            assert_eq!(run.mc().checkpoint_bytes().unwrap(), bytes);
        }
    }
}

#[test]
fn invalid_windows_and_phase_are_not_paired() {
    assert!(AfqmcWindows::independent(model(0.2), 32, 0.5, 3).is_err());
    assert!(AfqmcSampler::with_paired_norm_guide(model(0.2), 32, 0.5).is_err());
    assert!(AfqmcWindows::replay(sampler("phase"), 0).is_err());
    assert!(sampler("norm").with_free_projection().is_err());
    let mut s = sampler("phase");
    let mut rng = Stream::seed_from_u64(1);
    for pairs in [&[(0, 0)], &[(1, 4)]] {
        assert!(s.sample_back_propagated(&mut rng, 2, pairs).is_err());
    }
    assert_eq!(s.phase_totals().1, 0);
    assert!(s.mean_cos_phase().is_nan());
}

#[cfg(feature = "hdf5")]
#[test]
fn hdf5_windows_resume_bitwise() {
    use carlo_rs::MonteCarlo;
    use qmc_rs::fermion::AfqmcHubbard;
    assert_eq!(AfqmcHubbard::checkpoint_schema(), None);
    assert!(!AfqmcHubbard::context_only_resume_safe());
    let path = std::env::temp_dir().join(format!(
        "afqmc-{}-{}.h5",
        std::process::id(),
        rand::random::<u64>()
    ));
    for mode in MODES.into_iter().chain([
        "phase_adaptive",
        "guided",
        "guided_adaptive",
        "growth_guided",
        "growth_guided_adaptive",
        "growth_staggered",
        "spin_growth",
        "spin_force",
        "spin_rotated",
    ]) {
        for split in [2, 5, 8] {
            let mut a = chain(mode);
            a.run(split);
            a.write_checkpoint(&path).unwrap();
            let mut b = Chain::resume_from_parts(&path, adapter(mode), &config())
                .unwrap()
                .unwrap();
            assert_eq!(a.context().rng, b.context().rng);
            let wrong = match mode {
                "spin_rotated" => "spin_force",
                "spin_force" => "spin_growth",
                "spin_growth" => "spin_force",
                "growth_guided" => "guided",
                "growth_guided_adaptive" => "guided_adaptive",
                "norm" => "original",
                "released" => "phase",
                "phase_independent" => "phase_norm",
                "phase_adaptive" => "phase_independent",
                "guided" => "phase_independent",
                "guided_adaptive" => "phase_adaptive",
                "phase" | "phase_norm" => "released",
                _ => "norm",
            };
            assert!(Chain::resume_from_parts(&path, adapter(wrong), &config()).is_err());
            let bytes = a.mc().checkpoint_bytes().unwrap();
            assert!(b
                .mc_mut()
                .restore_checkpoint_bytes(&bytes[..bytes.len() / 2])
                .is_err());
            assert_eq!(b.mc().checkpoint_bytes().unwrap(), bytes);
            while !a.is_complete() {
                assert_eq!(a.try_step().unwrap(), b.try_step().unwrap());
                assert_eq!(a.context().rng, b.context().rng);
                assert_eq!(
                    a.mc().checkpoint_bytes().unwrap(),
                    b.mc().checkpoint_bytes().unwrap()
                );
            }
            assert_same_bins(&a, &b);
            let x = a.context().finalize_measurements();
            let y = b.context().finalize_measurements();
            for key in names(mode.strip_prefix("growth_").unwrap_or(mode)) {
                assert_eq!((x[key].mean, x[key].stderr), (y[key].mean, y[key].stderr));
            }
        }
    }
    type Legacy = Run<AfqmcHubbard, Stream>;
    let old = || AfqmcHubbard::new(model(0.0), 32).unwrap();
    let mut run = Legacy::from_parts(
        Context::new_with_binsize(Stream::seed_from_u64(991), 5, 2),
        old(),
        TaskId(1),
        RunId(1),
        config(),
    );
    run.run(8);
    run.write_checkpoint(&path).unwrap();
    assert!(Legacy::resume_from_parts(&path, old(), &config()).is_err());
    std::fs::remove_file(path).unwrap();
}

#[test]
#[ignore = "literature populations and exact finite BP window via Carlo"]
fn carlo_paired_bp_reference() {
    use rayon::prelude::*;
    for population in [512, 4096] {
        let clock = std::time::Instant::now();
        let runs: Vec<_> = (12001..12009u64)
            .into_par_iter()
            .map(|seed| {
                let s = AfqmcSampler::with_paired_norm_guide(model(0.0), population, 0.5).unwrap();
                let cfg = RunConfig {
                    thermalization_sweeps: 240,
                    measurement_sweeps: 16,
                    binsize: 1,
                    ..Default::default()
                };
                let mut run = Chain::from_parts(
                    Context::new_with_binsize(Stream::seed_from_u64(seed), 240, 1),
                    AfqmcWindows::replay(s, 96).unwrap(),
                    TaskId(1),
                    RunId(1),
                    cfg,
                );
                while !run.is_complete() {
                    run.step();
                    run.mc().status().unwrap();
                }
                let obs = run.context().finalize_measurements();
                assert_eq!(obs["AfqmcWindowValid"].n_bins, 16);
                assert_eq!(run.mc().sampler().path_acceptance(), 1.0);
                [
                    obs["AfqmcBpEnergy"].mean / 4.0,
                    obs["AfqmcBpDoubleOccupancy"].mean,
                ]
            })
            .collect();
        println!("Carlo BP {population} {:?} {runs:?}", clock.elapsed());
        for (i, reference) in [-1.205_069_831_766_146, 0.114_730_954_621_934]
            .into_iter()
            .enumerate()
        {
            let mean = runs.iter().map(|r| r[i]).sum::<f64>() / 8.0;
            let se = (runs.iter().map(|r| (r[i] - mean).powi(2)).sum::<f64>() / 56.0).sqrt();
            println!(
                "{population} i={i} mean={mean:.10} se={se:.10} diff={:.10}",
                mean - reference
            );
            assert!((mean - reference).abs() < 3.0 * se);
        }
    }
}

// One electron per spin, so the sector is a 4 by 4 tensor product. Both
// trial orbitals are uniform. The extra terminal kinetic half-step on the
// trial only changes a scalar. The centered interaction constant vanishes.
fn dilute_reference(u: f64, dt: f64, warm: usize, depth: usize) -> [f64; 2] {
    use nalgebra::{DMatrix, DVector};
    let k = DMatrix::from_fn(4, 4, |i, j| {
        if i == j {
            -0.2_f64
        } else if (i ^ j).count_ones() == 1 {
            -1.0
        } else {
            0.0
        }
    });
    let id = DMatrix::identity(4, 4);
    let kinetic = k.kronecker(&id) + id.kronecker(&k);
    let pair = DMatrix::from_diagonal(&DVector::from_fn(16, |i, _| f64::from(i / 4 == i % 4)));
    let h = &kinetic + u * &pair;
    let half = (-0.5 * dt * kinetic).exp();
    let layer = &half * (-dt * u * &pair).exp() * &half;
    let advance = |mut v: DVector<f64>, n| {
        for _ in 0..n {
            v = (&layer * v).normalize();
        }
        v
    };
    let trial = DVector::from_element(16, 0.25);
    let left = advance(trial.clone(), depth);
    let mut right = advance(trial, warm);
    let mut expected = [0.0; 2];
    for _ in 0..8 {
        let z = left.dot(&right);
        expected[0] += left.dot(&(&h * &right)) / (8.0 * z);
        expected[1] += left.dot(&(&pair * &right)) / (32.0 * z);
        right = advance(right, depth);
    }
    expected
}

#[test]
#[ignore = "eight dilute constrained-phase replicas"]
fn phase_dilute_windows() {
    use rayon::prelude::*;
    for (u, walkers, dt, warm, depth) in [
        (0.0, 192, 0.025, 48, 16),
        (2.0, 192, 0.025, 48, 16),
        (2.0, 768, 0.025, 48, 16),
        (2.0, 768, 0.0125, 96, 32),
        (2.0, 768, 0.05, 24, 8),
        (2.0, 768, 0.025, 48, 32),
    ] {
        let reference = dilute_reference(u, dt, warm, depth);
        for released in [false, true] {
            let runs: Vec<_> = (62001..62009u64)
                .into_par_iter()
                .map(|seed| {
                    let m = HubbardModel::new(
                        CsrGraph::square(2, 2, false).unwrap(),
                        1.0,
                        u,
                        0.2,
                        4.0 * dt,
                        4,
                    )
                    .unwrap();
                    let s = if released {
                        AfqmcSampler::with_released_phase(m, walkers, 1, 1)
                    } else {
                        AfqmcSampler::with_filling(m, walkers, Constraint::Phase, 1, 1)
                    }
                    .unwrap();
                    let mut run = Chain::from_parts(
                        Context::new_with_binsize(Stream::seed_from_u64(seed), warm as u64, 2),
                        AfqmcWindows::replay(s, depth).unwrap(),
                        TaskId(1),
                        RunId(1),
                        RunConfig {
                            thermalization_sweeps: warm as u64,
                            ..config()
                        },
                    );
                    while !run.is_complete() {
                        run.step();
                        run.mc().status().unwrap();
                    }
                    let obs = run.context().finalize_measurements();
                    [
                        obs["AfqmcBpEnergy"].mean,
                        obs["AfqmcBpDoubleOccupancy"].mean,
                        run.mc()
                            .sampler()
                            .released_phase_signal()
                            .unwrap_or_else(|| run.mc().sampler().mean_cos_phase()),
                    ]
                })
                .collect();
            for i in 0..3 {
                let mean = runs.iter().map(|r| r[i]).sum::<f64>() / 8.0;
                let se = (runs.iter().map(|r| (r[i] - mean).powi(2)).sum::<f64>() / 56.0).sqrt();
                println!("Phase U={u} N={walkers} dt={dt} L={depth} released={released} i={i} mean={mean:.10} se={se:.10} exact={reference:?}");
                assert!(mean.is_finite() && se.is_finite());
                if u == 2.0 && released && i < 2 {
                    assert!((mean - reference[i]).abs() < 3.0 * se);
                }
                if u == 2.0 && !released && i == 1 {
                    assert!(mean - reference[i] > 3.0 * se);
                }
                if u == 0.0 && i < 2 {
                    assert!((mean - reference[i]).abs() < 1e-11);
                }
            }
        }
    }
}
