use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

use carlo_rs::diagnostics::precision::{Config, Reason, State, Target};
use carlo_rs::{
    CarloError, Context, FromParams, MonteCarlo, Params, RayonBackend, RngStreamKey, RunConfig,
    Scheduler,
};
use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;

// Xoshiro256++ (rand_xoshiro 0.8.0), independent batch keys 2i and 2i+1.
const BASE: u64 = 122941;

// Direct Monte Carlo integration of E[1 + U] with U uniform on [0,1).
struct Integral(f64);

impl MonteCarlo for Integral {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.0 = 1.0 + ctx.rng.random::<f64>();
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.measure("value", self.0);
    }
}

impl FromParams for Integral {
    fn from_params(_: &Params, _: &mut Self::Rng) -> Result<Self, CarloError> {
        Ok(Self(0.0))
    }
}

fn config(seed: u64) -> Config {
    Config {
        parent: format!("integral-{seed}"),
        streams: vec![seed],
        warmup: 0,
        target: Target::Absolute(0.02),
        min_samples: 128,
        min_ess: Some(100.0),
        max_rhat: None,
        interval: 64,
        budget: 512,
    }
}

fn scheduler(base_seed: u64, thermalization_sweeps: u64) -> Scheduler<RayonBackend> {
    Scheduler::new(
        RayonBackend::new(1),
        RunConfig {
            base_seed,
            thermalization_sweeps,
            measurement_sweeps: 512,
            binsize: 1,
            ..RunConfig::default()
        },
    )
}

#[test]
fn repeated_checks_against_independent_fixed_budgets() {
    let mut histogram = BTreeMap::new();
    let mut fixed = 0.0;
    let mut adaptive = 0.0;
    let mut early = 0;
    let params = Params::new();
    for i in 0..32 {
        let key = RngStreamKey::new(BASE);
        let reference = scheduler(key.with_chain(2 * i).seed(), 8)
            .try_run_one::<Integral>(&params)
            .unwrap();
        assert_eq!(reference.metadata().measurement_sweeps, 512);
        fixed += reference.get("value").unwrap().mean;
        let seed = RngStreamKey::new(BASE).with_chain(2 * i + 1).seed();
        let mut cfg = config(seed);
        cfg.warmup = 8;
        let mut state = State::new(cfg).unwrap();
        let result = state
            .run(
                &scheduler(seed, 8),
                &params,
                &AtomicBool::new(false),
                |m: &Integral| vec![m.0],
            )
            .unwrap();
        let n = state.samples();
        assert_eq!(result.metadata().thermalization_sweeps, 8);
        assert_eq!(result.metadata().measurement_sweeps, n as u64);
        assert_eq!(state.checks().len(), n / 64);
        let last = state.checks().last().unwrap();
        let mean = result.get("value").unwrap().mean;
        assert!((last.mean - mean).abs() < 1e-12);
        adaptive += mean;
        match state.reason().unwrap() {
            Reason::Precision => {
                assert!(n >= 128 && last.ess.unwrap() >= 100.0 && last.stderr.unwrap() <= 0.02);
                early += usize::from(n < 512);
            }
            Reason::Budget => assert_eq!(n, 512),
            other => panic!("{other:?}"),
        }
        *histogram
            .entry((n, state.checks().len(), state.reason()))
            .or_insert(0) += 1;
    }
    eprintln!(
        "seed={BASE} fixed=32x512 adaptive(samples,checks,reason)={histogram:?} means={}/{}",
        fixed / 32.0,
        adaptive / 32.0
    );
    assert!(early > 0 && (fixed / 32.0 - 1.5).abs() < 0.03);
    assert!((adaptive / 32.0 - 1.5).abs() < 0.03);
}

#[test]
fn required_diagnostics_and_off_grid_budget() {
    for (ess, rhat) in [(Some(1e9), None), (None, Some(1.01))] {
        let mut cfg = config(BASE);
        cfg.target = Target::Absolute(10.0);
        cfg.budget = 259;
        cfg.min_ess = ess;
        cfg.max_rhat = rhat;
        let mut state = State::new(cfg).unwrap();
        state
            .run(
                &scheduler(BASE, 0),
                &Params::new(),
                &AtomicBool::new(false),
                |m: &Integral| vec![m.0],
            )
            .unwrap();
        assert_eq!(state.reason(), Some(Reason::Budget));
        assert_eq!(state.samples(), 259);
        assert_eq!(state.checks().len(), 5);
        let task = state.refinement("child").unwrap();
        assert_eq!(task.parent_config.parent, "integral-122941");
        assert_eq!(task.evidence.samples, 259);
        assert_eq!(task.evidence.rhat, None);
        assert!(state.refinement("integral-122941").is_err());
    }
}

#[test]
fn mixing_and_explicit_near_zero_rule() {
    for (shift, relative, fallback, expected) in [
        (2.0, 1.0, 1.0, Reason::Budget),
        (0.0, 1.0, 0.00001, Reason::Budget),
        (0.0, 0.00001, 0.1, Reason::Precision),
    ] {
        let mut cfg = config(BASE);
        cfg.streams = (0..4)
            .map(|i| RngStreamKey::new(BASE).with_chain(i).seed())
            .collect();
        let mut rngs: Vec<Xoshiro256PlusPlus> = (0..4)
            .map(|i| RngStreamKey::new(BASE).with_chain(i).seeded())
            .collect();
        cfg.max_rhat = Some(1.01);
        cfg.target = Target::Relative {
            fraction: relative,
            near_zero: 0.1,
            absolute: fallback,
        };
        cfg.budget = 4096;
        cfg.interval = 4096;
        let mut state = State::new(cfg).unwrap();
        for _ in 0..4096 {
            let mut draws: Vec<_> = rngs
                .iter_mut()
                .map(|rng| rng.random::<f64>() - 0.5)
                .collect();
            draws[0] += shift;
            state.push(&draws).unwrap();
        }
        let check = state.checks().last().unwrap();
        assert_eq!(check.rhat.unwrap() > 1.01, shift > 0.0);
        if shift == 0.0 {
            assert_eq!(check.limit, fallback);
        }
        assert_eq!(state.reason(), Some(expected));
    }
}

#[test]
fn restore_between_checks_and_reject_bad_draws() {
    let mut cfg = config(BASE);
    cfg.target = Target::Relative {
        fraction: 0.5,
        near_zero: 0.1,
        absolute: 1e-10,
    };
    cfg.min_ess = None;
    let mut state = State::new(cfg.clone()).unwrap();
    let mut rng: Xoshiro256PlusPlus = RngStreamKey::new(BASE).seeded();
    for _ in 0..93 {
        state.push(&[1.0 + rng.random::<f64>()]).unwrap();
    }
    assert_eq!(state.reason(), None);
    let bytes = state.save().unwrap();
    let mut restored = State::restore(&cfg, &bytes).unwrap();
    cfg.interval = 1;
    assert!(State::restore(&cfg, &bytes).is_err());
    assert!(State::restore(&cfg, &bytes[..12]).is_err());
    while state.reason().is_none() {
        let row = [1.0 + rng.random::<f64>()];
        state.push(&row).unwrap();
        restored.push(&row).unwrap();
    }
    assert_eq!(state.reason(), Some(Reason::Precision));
    assert_eq!(state.save().unwrap(), restored.save().unwrap());
    let mut bad = State::new(cfg).unwrap();
    assert!(bad.push(&[f64::NAN]).is_err());
    assert_eq!(bad.reason(), Some(Reason::Failed));
    assert!(bad.push(&[1.0]).is_err());
}

#[test]
fn invalid_observation_stops_real_scheduler_and_preserves_failure() {
    let cfg = config(BASE);
    let mut state = State::new(cfg.clone()).unwrap();
    let result = state.run(
        &scheduler(BASE, 0),
        &Params::new(),
        &AtomicBool::new(false),
        |m: &Integral| vec![m.0, m.0],
    );
    assert!(result.is_err());
    let state = State::restore(&cfg, &state.save().unwrap()).unwrap();
    assert_eq!(state.reason(), Some(Reason::Failed));
    assert!(state.failure().unwrap().contains("draw"));
    assert_eq!(state.samples(), 0);
}

#[test]
fn user_stop_between_checks_and_constant_data() {
    let stop = AtomicBool::new(false);
    let mut state = State::new(config(BASE)).unwrap();
    let mut count = 0;
    state
        .run(
            &scheduler(BASE, 0),
            &Params::new(),
            &stop,
            |m: &Integral| {
                count += 1;
                stop.store(count == 67, Ordering::Release);
                vec![m.0]
            },
        )
        .unwrap();
    assert_eq!(state.reason(), Some(Reason::User));
    assert_eq!(state.samples(), 67);
    assert_eq!(state.checks().len(), 1);
    let mut resumed = State::restore(&config(BASE), &state.save().unwrap()).unwrap();
    resumed.resume_user().unwrap();
    assert_eq!(resumed.reason(), None);
    assert_eq!(resumed.samples(), 67);
    assert!(resumed.resume_user().is_err());
    let mut constant = State::new(config(BASE)).unwrap();
    for _ in 0..512 {
        constant.push(&[1.0]).unwrap();
    }
    assert_eq!(constant.reason(), Some(Reason::Budget));
    assert!(constant.checks().iter().all(|c| c.stderr.is_none()));
}
