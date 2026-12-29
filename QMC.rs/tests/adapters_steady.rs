//! Adapter-level coverage for the steady-state Carlo.rs adapters.
//!
//! `QMC.rs/tests/steady/` covers the solvers themselves. This file covers the
//! [`FromParams`] surface and the observables published by
//! [`KeldyshRealTime`] and [`LindbladTrajectory`], driven through the
//! [`Scheduler`] the way production runs reach them.
//!
//! The Keldysh fixture is the same star-bath model as
//! `QMC.rs/tests/steady/keldysh.rs` (`eps_0 = -0.3`, `V = 0.8`,
//! `eps = {-1, +1}`, `beta = 5`, `T = 4`), so the adapter density can be
//! checked against the very same exact-diagonalisation reference.

use carlo_rs::{
    CarloError, Context, FromParams, MonteCarlo, Params, RayonBackend, RunConfig, Scheduler,
};
use nalgebra::{Complex, DMatrix};
use qmc_rs::steady::keldysh::{exact_reference, BathLevel, KeldyshContour, KeldyshModel};
use qmc_rs::steady::mc::{KeldyshRealTime, LindbladTrajectory};
use qmc_rs::steady::LindbladModel;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Number of probe offsets in the Keldysh fixture.
const KELDYSH_OFFSETS: usize = 5;

/// Star bath of `QMC.rs/tests/steady/keldysh.rs`: two levels, opposite energies.
fn keldysh_bath(coupling: f64) -> Vec<BathLevel> {
    vec![
        BathLevel::new(-1.0, coupling),
        BathLevel::new(1.0, coupling),
    ]
}

/// Flat parameter set matching the `U = 0` anchor of the solver test.
fn keldysh_params() -> Params {
    let mut params = Params::new();
    params.set("energy", -0.3);
    params.set("coupling", 0.8);
    params.set("U", 0.0);
    params.set("beta", 5.0);
    params.set("max_time", 4.0);
    params.set("offsets", "0.0,0.5,1.0,1.5,2.0");
    params
}

/// Typed model of the same fixture, for the exact reference.
fn keldysh_model(interaction: f64) -> KeldyshModel {
    let contour = KeldyshContour::new(4.0, 5.0).expect("contour");
    KeldyshModel::new(-0.3, interaction, contour, &keldysh_bath(0.8)).expect("model")
}

/// Deterministic adapter seed.
fn adapter_rng() -> Xoshiro256PlusPlus {
    Xoshiro256PlusPlus::seed_from_u64(0x5EED_0034)
}

/// Scheduler configuration used by the end-to-end runs below.
fn run_config() -> RunConfig {
    RunConfig {
        thermalization_sweeps: 1,
        measurement_sweeps: 5,
        binsize: 1,
        base_seed: 0x5EED_0034,
        ..RunConfig::default()
    }
}

/// Asserts that `error` is `InvalidConfig` naming `expected_field`.
fn expect_invalid_config(error: CarloError, expected_field: &str) {
    match error {
        CarloError::InvalidConfig { field, reason } => {
            assert_eq!(
                field, expected_field,
                "unexpected field named for `{reason}`"
            );
        }
        other => panic!("expected InvalidConfig(`{expected_field}`), got {other:?}"),
    }
}

// ── Keldysh adapter ──────────────────────────────────────────────────────

mod resummed {
    use super::*;
    use qmc_rs::steady::keldysh::{KeldyshConfig, KeldyshProbe, KeldyshSampler};
    use qmc_rs::steady::mc::ResummedRealTime;
    use rand::RngExt;

    fn probe() -> KeldyshProbe {
        KeldyshProbe::new(0.8, vec![0., 0.5]).unwrap()
    }

    fn budget() -> KeldyshConfig {
        KeldyshConfig {
            thermalization: 2,
            measurements: 64,
            bins: 4,
            max_order: 8,
        }
    }

    fn adapter() -> ResummedRealTime {
        ResummedRealTime::new(keldysh_model(0.2), probe(), budget()).unwrap()
    }

    #[test]
    fn rejects_invalid_jobs_before_sampling() {
        let bath = vec![BathLevel::new(0.2, 0.1); 3];
        let large = KeldyshModel::new(-0.3, 0.2, keldysh_model(0.2).contour(), &bath).unwrap();
        assert!(ResummedRealTime::new(large, probe(), budget()).is_err());
        assert!(ResummedRealTime::new(keldysh_model(8.), probe(), budget()).is_err());
        let late = KeldyshProbe::new(4., vec![0.1]).unwrap();
        assert!(ResummedRealTime::new(keldysh_model(0.2), late, budget()).is_err());
        for bad in [
            KeldyshConfig {
                bins: 1,
                ..budget()
            },
            KeldyshConfig {
                thermalization: usize::MAX,
                ..budget()
            },
        ] {
            assert!(ResummedRealTime::new(keldysh_model(0.2), probe(), bad).is_err());
        }
    }

    #[test]
    fn one_context_seed_and_one_publication_per_job() {
        let mut mc = adapter();
        let mut ctx = Context::new_with_binsize(adapter_rng(), 0, 1);
        let mut rng = adapter_rng();
        for _ in 0..2 {
            let expected = KeldyshSampler::new_centered(&keldysh_model(0.2), rng.random())
                .unwrap()
                .run_resummed(&budget(), &probe())
                .unwrap();
            mc.sweep(&mut ctx);
            mc.check_runtime().unwrap();
            assert_eq!(mc.result(), Some(&expected));
            assert_eq!(ctx.rng, rng);
            #[cfg(feature = "hdf5")]
            assert!(mc.checkpoint_bytes().is_err());
            mc.measure(&mut ctx);
            mc.check_runtime().unwrap();
        }
        mc.measure(&mut ctx);
        assert!(mc.check_runtime().is_err());
        #[cfg(feature = "hdf5")]
        assert!(mc.checkpoint_bytes().is_err());
    }

    #[test]
    fn publication_failure_stops_the_run() {
        let mut mc = adapter();
        let mut ctx = Context::new_with_binsize(adapter_rng(), 0, 1);
        ctx.register_observable_with_shape("KeldyshLesser", 1, &[3]);
        mc.sweep(&mut ctx);
        mc.measure(&mut ctx);
        let stopped = ctx.rng.clone();
        mc.sweep(&mut ctx);
        assert_eq!(ctx.rng, stopped);
        assert!(matches!(
            mc.check_runtime(),
            Err(CarloError::ShapeMismatch { .. })
        ));
    }

    #[cfg(feature = "hdf5")]
    #[test]
    fn resume_inside_outer_bin() {
        use carlo_rs::{Run, RunId, TaskId};
        type Chain = Run<ResummedRealTime, Xoshiro256PlusPlus>;
        let cfg = RunConfig {
            binsize: 2,
            measurement_sweeps: 6,
            ..run_config()
        };
        let start = || {
            Chain::from_parts(
                Context::new_with_binsize(adapter_rng(), cfg.thermalization_sweeps, cfg.binsize),
                adapter(),
                TaskId(0),
                RunId(0),
                cfg.clone(),
            )
        };
        let mut full = start();
        let mut split = start();
        split.try_run(4).unwrap();
        let path = std::env::temp_dir().join(format!("resummed-{}.h5", std::process::id()));
        split.write_checkpoint(&path).unwrap();
        let mut resumed = Chain::resume_from_parts(&path, adapter(), &cfg)
            .unwrap()
            .unwrap();
        let other = ResummedRealTime::new(keldysh_model(0.3), probe(), budget()).unwrap();
        let mismatch = Chain::resume_from_parts(&path, other, &cfg);
        std::fs::remove_file(path).unwrap();
        assert!(mismatch.is_err());
        assert_eq!(split.context().rng, resumed.context().rng);
        assert_eq!(split.mc().result(), resumed.mc().result());
        let bytes = split.mc().checkpoint_bytes().unwrap();
        for (p, b) in [
            (KeldyshProbe::new(0.9, vec![0., 0.5]).unwrap(), budget()),
            (KeldyshProbe::new(0.8, vec![0., 0.6]).unwrap(), budget()),
            (
                probe(),
                KeldyshConfig {
                    thermalization: 3,
                    ..budget()
                },
            ),
            (
                probe(),
                KeldyshConfig {
                    measurements: 128,
                    ..budget()
                },
            ),
            (
                probe(),
                KeldyshConfig {
                    bins: 8,
                    ..budget()
                },
            ),
            (
                probe(),
                KeldyshConfig {
                    max_order: 9,
                    ..budget()
                },
            ),
        ] {
            let mut other = ResummedRealTime::new(keldysh_model(0.2), p, b).unwrap();
            assert!(other.restore_checkpoint_bytes(&bytes).is_err());
        }
        assert!(resumed
            .mc_mut()
            .restore_checkpoint_bytes(&bytes[..bytes.len() - 1])
            .is_err());
        assert_eq!(resumed.mc().checkpoint_bytes().unwrap(), bytes);
        full.try_run(7).unwrap();
        resumed.try_run(3).unwrap();
        assert_eq!(full.context().rng, resumed.context().rng);
        let (a, b) = (
            full.finalize(cfg.base_seed),
            resumed.finalize(cfg.base_seed),
        );
        let stats = |e: &carlo_rs::Estimate| (e.mean, e.stderr, e.n_bins);
        for key in [
            "KeldyshDensity",
            "KeldyshAveragePhase",
            "KeldyshOrder",
            "KeldyshAcceptance",
        ] {
            assert_eq!(stats(a.get(key).unwrap()), stats(b.get(key).unwrap()));
        }
        for key in [
            "KeldyshLesser",
            "KeldyshLesserImag",
            "KeldyshGreater",
            "KeldyshGreaterImag",
            "KeldyshRetarded",
            "KeldyshRetardedImag",
        ] {
            let left = a.get_array(key).unwrap().elements();
            let right = b.get_array(key).unwrap().elements();
            assert_eq!(left.len(), 2);
            assert!(left.iter().map(stats).eq(right.iter().map(stats)));
        }
    }
}

#[test]
fn keldysh_params_build_from_flat_keys() {
    let params = keldysh_params();
    KeldyshRealTime::validate_params(&params).expect("valid parameter set");
    let mut rng = adapter_rng();
    let adapter = KeldyshRealTime::from_params(&params, &mut rng).expect("adapter");
    println!(
        "KeldyshRealTime: offsets = {}, origin = {}, budget = {:?}, name = {}",
        adapter.probe().offsets().len(),
        adapter.probe().origin(),
        adapter.config(),
        adapter.name()
    );
    assert_eq!(adapter.name(), "KeldyshRealTime");
    assert_eq!(adapter.probe().offsets().len(), KELDYSH_OFFSETS);
    assert!((adapter.probe().origin() - 0.8).abs() < 1e-12);
    assert_eq!(adapter.config().thermalization, 200);
    assert_eq!(adapter.config().measurements, 500);
    assert_eq!(adapter.config().bins, 10);
    assert_eq!(adapter.config().max_order, 64);
    assert!(
        adapter.result().is_none(),
        "nothing solved before the first sweep"
    );
}

#[test]
fn keldysh_u0_density_matches_exact_reference() {
    let params = keldysh_params();
    let results =
        Scheduler::new(RayonBackend::new(1), run_config()).run_one::<KeldyshRealTime>(&params);

    let density = results.get("KeldyshDensity").expect("KeldyshDensity");
    let phase = results
        .get("KeldyshAveragePhase")
        .expect("KeldyshAveragePhase");
    let order = results.get("KeldyshOrder").expect("KeldyshOrder");
    let lesser = results.get_array("KeldyshLesser").expect("KeldyshLesser");
    let lesser_imag = results
        .get_array("KeldyshLesserImag")
        .expect("KeldyshLesserImag");
    let reference =
        exact_reference(&keldysh_model(0.0), &[0.0, 0.5, 1.0, 1.5, 2.0]).expect("reference");

    println!(
        "Keldysh U=0: density = {:.9}, exact = {:.9}, phase = {:.9}, order = {:.3e}, stderr = {:.3e}",
        density.mean,
        reference.occupation(),
        phase.mean,
        order.mean,
        density.stderr
    );
    for (index, estimate) in lesser.elements().iter().enumerate() {
        let exact = reference.lesser()[index];
        println!(
            "  dt = {:.1}: G^< = ({:.9}, {:.9}), exact = ({:.9}, {:.9})",
            index as f64 * 0.5,
            estimate.mean,
            lesser_imag.elements()[index].mean,
            exact.re,
            exact.im
        );
    }

    assert!(
        (density.mean - reference.occupation()).abs() < 1e-6,
        "density {:.9} vs exact {:.9}",
        density.mean,
        reference.occupation()
    );
    assert!(
        phase.mean > 0.999_999,
        "U=0 phase must be ~1, got {}",
        phase.mean
    );
    assert!(order.mean < 1e-12, "U=0 must not generate vertices");
    // At U=0 every independent run stays in the empty configuration.
    assert!(
        density.stderr < 1e-12,
        "U=0 density is deterministic, got {:.3e}",
        density.stderr
    );
    assert_eq!(lesser.n_elements(), KELDYSH_OFFSETS);
    assert_eq!(lesser_imag.n_elements(), KELDYSH_OFFSETS);
    for (index, estimate) in lesser.elements().iter().enumerate() {
        let exact = reference.lesser()[index];
        let measured = Complex::new(estimate.mean, lesser_imag.elements()[index].mean);
        assert!(
            (measured - exact).norm() < 1e-6,
            "G^< at offset {index}: {measured:.9} vs exact {exact:.9}"
        );
    }
}

#[test]
fn keldysh_replicas_match_direct_runs() {
    use qmc_rs::steady::keldysh::KeldyshSampler;
    use rand::RngExt;

    let mut params = keldysh_params();
    params.set("U", 0.1);
    let mut errors = Vec::new();
    for repeats in [8, 64] {
        let mut adapter =
            KeldyshRealTime::from_params(&params, &mut adapter_rng()).expect("adapter");
        let mut direct = KeldyshSampler::new(&keldysh_model(0.1), adapter_rng().random());
        let mut context = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(7), 0, 1);
        let mut densities = Vec::new();
        let mut lesser = Vec::new();
        let mut ret_re = Vec::new();
        let mut ret_im = Vec::new();
        for _ in 0..repeats {
            let sample = direct
                .run(adapter.config(), adapter.probe())
                .expect("direct run");
            densities.push(sample.occupation().mean().re);
            lesser.push(sample.lesser()[2].mean().im);
            let ret = sample.greater()[2].mean() - sample.lesser()[2].mean();
            ret_re.push(ret.re);
            ret_im.push(ret.im);
            adapter.sweep(&mut context);
            adapter.measure(&mut context);
        }
        let (estimates, arrays) = context.finalize_measurements_split();
        let density = estimates.get("KeldyshDensity").expect("density");
        let green = &arrays.get("KeldyshLesserImag").expect("lesser").elements()[2];
        let real = arrays["KeldyshRetarded"].elements();
        let imag = arrays["KeldyshRetardedImag"].elements();
        assert!(real[0].mean.abs() < 1e-12 && (imag[0].mean + 1.).abs() < 1e-12);
        assert!(real[0].stderr < 1e-12 && imag[0].stderr < 1e-12);
        for (values, published) in [
            (&densities, density),
            (&lesser, green),
            (&ret_re, &real[2]),
            (&ret_im, &imag[2]),
        ] {
            let n = f64::from(repeats);
            let mean = values.iter().sum::<f64>() / n;
            let stderr =
                (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n * (n - 1.0))).sqrt();
            println!(
                "runs={repeats} direct={mean:.10} ± {stderr:.10} Carlo={:.10} ± {:.10}",
                published.mean, published.stderr
            );
            assert!(stderr > 0.0 && (published.stderr - stderr).abs() < 1e-12);
            assert!((published.mean - mean).abs() < 1e-12);
        }
        errors.push(density.stderr);
    }
    assert!(errors[1] < errors[0]);
}

#[test]
fn keldysh_scheduler_matches_independently_seeded_jobs() {
    use qmc_rs::steady::keldysh::KeldyshSampler;

    let mut params = keldysh_params();
    params.set("U", 0.1);
    let model = keldysh_model(0.1);
    let adapter = KeldyshRealTime::from_params(&params, &mut adapter_rng()).expect("adapter");
    let exact = exact_reference(&model, adapter.probe().offsets()).expect("ED");
    let config = RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: 64,
        ..run_config()
    };
    let mut direct = Context::new_with_binsize(adapter_rng(), 0, 1);
    for seed in 0..config.measurement_sweeps {
        let sample = KeldyshSampler::new(&model, seed)
            .run(adapter.config(), adapter.probe())
            .expect("direct");
        direct.measure("density", sample.occupation().mean().re);
        direct.measure("lesser", sample.lesser()[4].mean().re);
    }
    let reference = direct.finalize_measurements();
    let results = Scheduler::new(RayonBackend::new(1), config).run_one::<KeldyshRealTime>(&params);
    let density = results.get("KeldyshDensity").expect("density");
    let real = results.get_array("KeldyshLesser").expect("lesser");
    let imag = results.get_array("KeldyshLesserImag").expect("lesser imag");
    let greater = results.get_array("KeldyshGreater").expect("greater");
    let greater_imag = results
        .get_array("KeldyshGreaterImag")
        .expect("greater imag");
    assert!((imag.elements()[0].mean - density.mean).abs() < 1e-12);
    assert!((imag.elements()[0].stderr - density.stderr).abs() < 1e-12);
    assert!((real.elements()[0].mean - greater.elements()[0].mean).abs() < 1e-12);
    assert!((imag.elements()[0].mean - greater_imag.elements()[0].mean - 1.0).abs() < 1e-12);
    for (index, target) in exact.lesser().iter().enumerate() {
        let re = &real.elements()[index];
        let im = &imag.elements()[index];
        let delta = Complex::new(re.mean, im.mean) - target;
        assert!(delta.re.abs() < 4.0 * re.stderr && delta.im.abs() < 4.0 * im.stderr);
        println!(
            "lesser[{index}] delta={delta:.7} stderr=({:.7},{:.7})",
            re.stderr, im.stderr
        );
    }
    let lesser = &real.elements()[4];
    for (name, estimate, ed) in [
        ("density", density, exact.occupation()),
        ("lesser", lesser, exact.lesser()[4].re),
    ] {
        let other = &reference[name];
        println!(
            "{name} direct={:.8} ± {:.8} scheduler={:.8} ± {:.8} ED={ed:.8}",
            other.mean, other.stderr, estimate.mean, estimate.stderr
        );
        assert!(estimate.stderr > 0.0 && other.stderr > 0.0);
        assert!((estimate.mean - other.mean).abs() < 4.0 * estimate.stderr.hypot(other.stderr));
        assert!((0.5..2.0).contains(&(estimate.stderr / other.stderr)));
    }
    assert!((density.mean - exact.occupation()).abs() < 4.0 * density.stderr);
}

#[test]
fn keldysh_rejects_stale_and_cancelled_runs() {
    use qmc_rs::steady::keldysh::{KeldyshConfig, KeldyshProbe};

    // One vertex on opposite real branches gives opposite phases. Two
    // samples can therefore cancel exactly, even at finite positive U.
    let config = KeldyshConfig {
        thermalization: 0,
        measurements: 2,
        bins: 2,
        max_order: 1,
    };
    let probe = KeldyshProbe::new(0.8, vec![0.0]).expect("probe");
    let mut adapter = KeldyshRealTime::new(keldysh_model(0.3), probe, config, 7).expect("adapter");
    let mut context = Context::new_with_binsize(adapter_rng(), 0, 1);
    assert!(adapter.try_measure(&mut context).is_err());
    adapter.try_sweep().expect("first run");
    adapter.try_measure(&mut context).expect("first sample");
    assert!(adapter.try_measure(&mut context).is_err());
    for run in 2..=256 {
        if let Err(error) = adapter.try_sweep() {
            println!("run {run}: {error}");
            assert!(error.to_string().contains("phase"));
            assert!(adapter.result().is_none());
            assert!(adapter.try_measure(&mut context).is_err());
            return;
        }
    }
    panic!("expected a zero-phase run");
}

#[test]
fn keldysh_checked_run_propagates_sampling_and_publication_errors() {
    use carlo_rs::{Run, RunId, TaskId};
    let mut config = run_config();
    config.thermalization_sweeps = 0;
    config.measurement_sweeps = 256;
    let build = |params: &Params| {
        Run::<KeldyshRealTime, Xoshiro256PlusPlus>::new(
            params,
            TaskId::new(0),
            RunId::new(0),
            &config,
            7,
        )
        .expect("run")
    };
    let mut params = keldysh_params();
    let mut shape = build(&params);
    shape
        .context_mut()
        .register_observable_with_shape("KeldyshLesser", 1, &[2]);
    assert!(matches!(
        shape.try_step(),
        Err(CarloError::ShapeMismatch { .. })
    ));
    assert_eq!(shape.context().sweep_count(), 0);
    assert!(matches!(
        shape.try_run(1),
        Err(CarloError::ShapeMismatch { .. })
    ));

    params.set("U", 0.3);
    params.set("thermalization", 0_i64);
    params.set("measurements", 2_i64);
    for bins in [1_i64, 3] {
        params.set("bins", bins);
        expect_invalid_config(
            KeldyshRealTime::validate_params(&params).expect_err("invalid bin count"),
            "bins",
        );
    }
    params.set("bins", 2_i64);
    params.set("max_order", 1_i64);
    let mut run = build(&params);
    expect_invalid_config(run.try_run(256).expect_err("cancelled phases"), "phase");
    let completed = run.context().sweep_count();
    println!("CT-INT cancelled after {completed} successful steps");
    assert!(completed < 256 && run.mc().result().is_none());
    expect_invalid_config(run.try_step().expect_err("terminal error"), "phase");
    assert_eq!(run.context().sweep_count(), completed);
}

#[test]
fn keldysh_reports_incompatible_array_shape() {
    let mut adapter =
        KeldyshRealTime::from_params(&keldysh_params(), &mut adapter_rng()).expect("adapter");
    let mut context = Context::new_with_binsize(adapter_rng(), 0, 1);
    context.register_observable_with_shape("KeldyshLesser", 1, &[2]);
    adapter.try_sweep().expect("sample");
    assert!(matches!(
        adapter.try_measure(&mut context),
        Err(CarloError::ShapeMismatch { .. })
    ));
    assert!(!context
        .finalize_measurements()
        .contains_key("KeldyshDensity"));
    assert!(adapter.try_measure(&mut context).is_err());
}

#[test]
fn keldysh_rejects_negative_interaction() {
    let mut params = keldysh_params();
    params.set("U", -0.1);
    let error = KeldyshRealTime::validate_params(&params).expect_err("U < 0 must be rejected");
    expect_invalid_config(error, "U");
}

#[test]
fn keldysh_rejects_empty_contour() {
    let mut params = keldysh_params();
    params.set("max_time", 0.0);
    let error =
        KeldyshRealTime::validate_params(&params).expect_err("max_time = 0 must be rejected");
    expect_invalid_config(error, "max_time");
}

// ── Lindblad trajectory adapter ──────────────────────────────────────────

#[test]
fn lindblad_trajectory_builds_the_three_builtin_models() {
    for (model, dimension) in [("two_level", 2_usize), ("driven", 2), ("chain", 4)] {
        let mut params = Params::new();
        params.set("model", model);
        params.set("trajectories", 4);
        params.set("steps", 5);
        params.set("dt", 0.01);
        LindbladTrajectory::validate_params(&params)
            .unwrap_or_else(|error| panic!("{model}: {error:?}"));
        let mut rng = adapter_rng();
        let adapter = LindbladTrajectory::from_params(&params, &mut rng)
            .unwrap_or_else(|error| panic!("{model}: {error:?}"));
        println!(
            "{model}: dimension = {}, trajectories = {}, steps = {}",
            adapter.dimension(),
            adapter.trajectories(),
            adapter.steps()
        );
        assert_eq!(adapter.name(), "LindbladTrajectory");
        assert_eq!(adapter.dimension(), dimension, "{model}");
        assert_eq!(adapter.trajectories(), 4, "{model}");
        assert_eq!(adapter.steps(), 5, "{model}");
    }
}

#[test]
fn lindblad_typed_constructor_accepts_models_outside_the_builtins() {
    // `FromParams` covers three built-ins only; the typed constructor still
    // takes an arbitrary Lindblad model, here a decaying qutrit ladder.
    let mut hamiltonian = DMatrix::zeros(3, 3);
    for (index, energy) in [1.0_f64, -1.0, 0.5].iter().enumerate() {
        hamiltonian[(index, index)] = Complex::new(*energy, 0.0);
    }
    let mut jump = DMatrix::zeros(3, 3);
    jump[(0, 1)] = Complex::new(0.3, 0.0);
    jump[(1, 2)] = Complex::new(0.2, 0.0);
    let model = LindbladModel::new(hamiltonian, vec![jump], 0.01).expect("qutrit model");
    let adapter = LindbladTrajectory::new(model, 2, 3).expect("adapter");
    assert_eq!(adapter.dimension(), 3);
    assert_eq!(adapter.trajectories(), 2);
    assert_eq!(adapter.steps(), 3);
}

#[test]
fn trajectory_ensemble_entropy_reaches_ln2() {
    // Frozen model (omega = gamma = 0): no evolution, and the two stratified
    // initial states make the ensemble the maximally mixed state, S = ln 2.
    let mut params = Params::new();
    params.set("model", "two_level");
    params.set("omega", 0.0);
    params.set("gamma", 0.0);
    params.set("trajectories", 2);
    params.set("steps", 5);
    let results =
        Scheduler::new(RayonBackend::new(1), run_config()).run_one::<LindbladTrajectory>(&params);

    let entropy = results.get("TrajectoryEntropy").expect("TrajectoryEntropy");
    let norm = results.get("TrajectoryNorm").expect("TrajectoryNorm");
    let population0 = results
        .get("TrajectoryPopulation0")
        .expect("TrajectoryPopulation0");
    let population1 = results
        .get("TrajectoryPopulation1")
        .expect("TrajectoryPopulation1");
    let jumps = results
        .get("TrajectoryJumpRate")
        .expect("TrajectoryJumpRate");
    println!(
        "frozen ensemble: entropy = {:.12} (ln2 = {:.12}), norm = {:.12}, p0 = {:.12}, p1 = {:.12}, jumps = {:.3e}",
        entropy.mean,
        std::f64::consts::LN_2,
        norm.mean,
        population0.mean,
        population1.mean,
        jumps.mean
    );

    assert!(
        (entropy.mean - std::f64::consts::LN_2).abs() < 1e-6,
        "ensemble entropy {:.12} vs ln2",
        entropy.mean
    );
    assert!((norm.mean - 1.0).abs() < 1e-12, "norm {:.15}", norm.mean);
    assert!((population0.mean - 0.5).abs() < 1e-12);
    assert!((population1.mean - 0.5).abs() < 1e-12);
    assert!(
        jumps.mean.abs() < 1e-15,
        "no jumps expected, got {:.3e}",
        jumps.mean
    );
}

#[test]
fn trajectory_single_state_stays_normalized() {
    // A single trajectory is pure, so the ensemble entropy vanishes and the
    // norm stays one through coherent drive plus decay.
    let mut params = Params::new();
    params.set("model", "driven");
    params.set("omega", 1.0);
    params.set("drive", 0.5);
    params.set("gamma", 0.1);
    params.set("trajectories", 1);
    params.set("steps", 50);
    params.set("dt", 0.01);
    let results =
        Scheduler::new(RayonBackend::new(1), run_config()).run_one::<LindbladTrajectory>(&params);

    let norm = results.get("TrajectoryNorm").expect("TrajectoryNorm");
    let entropy = results.get("TrajectoryEntropy").expect("TrajectoryEntropy");
    println!(
        "single trajectory: norm = {:.15}, entropy = {:.3e}",
        norm.mean, entropy.mean
    );
    assert!((norm.mean - 1.0).abs() < 1e-12, "norm {:.15}", norm.mean);
    assert!(
        entropy.mean.abs() < 1e-9,
        "pure state entropy {:.3e}",
        entropy.mean
    );
}

#[test]
fn trajectory_rejects_oversized_step() {
    let mut params = Params::new();
    params.set("model", "two_level");
    params.set("dt", 100.0);
    let error =
        LindbladTrajectory::validate_params(&params).expect_err("dt * ||sum L^dag L|| > 0.5");
    expect_invalid_config(error, "dt");
}

#[test]
fn trajectory_rejects_unknown_model() {
    let mut params = Params::new();
    params.set("model", "ising");
    let error = LindbladTrajectory::validate_params(&params).expect_err("unknown model");
    expect_invalid_config(error, "model");
}
