use super::{model, AfqmcWindows, Context, SeedableRng, Stream};
use carlo_rs::{MonteCarlo, RunPhase};

fn windows(u: f64, ess: Option<f64>) -> AfqmcWindows {
    AfqmcWindows::independent_phase(model(u), 16, 2, 2, 3, ess).unwrap()
}

#[test]
fn unguided_growth_requires_fresh_independent_phase() {
    let plain = || windows(2., None);
    assert!(plain().with_growth_tracking().is_err());
    assert!(plain()
        .with_kinetic_guide(0.25)
        .unwrap()
        .with_unguided_growth_tracking()
        .is_err());
    let tracked = || plain().with_unguided_growth_tracking().unwrap();
    assert!(tracked().with_kinetic_guide(0.25).is_err());
    assert!(tracked().with_unguided_growth_tracking().is_err());
    assert!(AfqmcWindows::independent(model(2.), 16, 0.5, 3)
        .unwrap()
        .with_unguided_growth_tracking()
        .is_err());
    let mut started = plain();
    started.sweep(&mut Context::new_with_binsize(
        Stream::seed_from_u64(12001),
        1,
        1,
    ));
    assert!(started.with_unguided_growth_tracking().is_err());
}

#[test]
fn unguided_growth_counts_each_slice_and_preserves_rng_and_windows() {
    for ess in [None, Some(1.), Some(0.5)] {
        for u in [0., 2.] {
            let mut plain = windows(u, ess);
            let mut tracked = windows(u, ess).with_unguided_growth_tracking().unwrap();
            let context = || Context::new_with_binsize(Stream::seed_from_u64(12003), 5, 1);
            let (mut old, mut ctx) = (context(), context());
            for (phase, count) in [(RunPhase::Thermalization, 5), (RunPhase::Measurement, 4)] {
                old.enter_phase(phase);
                ctx.enter_phase(phase);
                for _ in 0..count {
                    plain.sweep(&mut old);
                    tracked.sweep(&mut ctx);
                    plain.status().unwrap();
                    tracked.status().unwrap();
                    assert_eq!(old.rng, ctx.rng);
                    if phase == RunPhase::Measurement {
                        plain.measure(&mut old);
                        tracked.measure(&mut ctx);
                    }
                }
            }
            let data = ctx.measurements().observables();
            for (name, obs) in old.measurements().observables() {
                assert_eq!(data[name].bins(), obs.bins());
            }
            let logs = data["AfqmcIndependentLogGrowth"].bins();
            assert_eq!(logs.len(), 4);
            for (t, log) in logs.iter().enumerate() {
                assert!(log[0].is_finite());
                if u == 0. {
                    // Free trial energy is -4. Count warmup, completed ket windows and one fresh bra.
                    let expected = 4. * model(0.).delta_tau() * (5 + 3 * t + 3) as f64;
                    assert!((log[0] - expected).abs() < 1e-12);
                }
            }
        }
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn unguided_growth_restores_both_streams_and_rejects_other_modes() {
    let plain = || windows(2., Some(0.5));
    let tracked = || plain().with_unguided_growth_tracking().unwrap();
    let mut mc = tracked();
    let mut ctx = Context::new_with_binsize(Stream::seed_from_u64(12003), 1, 1);
    for phase in [RunPhase::Thermalization, RunPhase::Measurement] {
        ctx.enter_phase(phase);
        mc.sweep(&mut ctx);
        let bytes = mc.checkpoint_bytes().unwrap();
        for mut other in [
            plain(),
            plain()
                .with_kinetic_guide(0.25)
                .unwrap()
                .with_growth_tracking()
                .unwrap(),
            windows(2., None).with_unguided_growth_tracking().unwrap(),
        ] {
            let before = other.checkpoint_bytes().unwrap();
            assert!(other.restore_checkpoint_bytes(&bytes).is_err());
            assert!(mc.restore_checkpoint_bytes(&before).is_err());
            assert_eq!(other.checkpoint_bytes().unwrap(), before);
            assert_eq!(mc.checkpoint_bytes().unwrap(), bytes);
        }
        let mut resumed = tracked();
        resumed.restore_checkpoint_bytes(&bytes).unwrap();
        let mut resumed_ctx = Context::new_with_binsize(ctx.rng.clone(), 1, 1);
        resumed_ctx.enter_phase(RunPhase::Measurement);
        ctx.enter_phase(RunPhase::Measurement);
        resumed.sweep(&mut resumed_ctx);
        mc.sweep(&mut ctx);
        assert_eq!(resumed_ctx.rng, ctx.rng);
        assert_eq!(
            resumed.checkpoint_bytes().unwrap(),
            mc.checkpoint_bytes().unwrap()
        );
    }
}
