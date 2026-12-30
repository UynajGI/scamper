//! Replay the independent bra and continuing ket against unbounded serial execution.
use carlo_rs::{ComputeContext, Context, MonteCarlo, RunPhase};
use qmc_rs::{
    fermion::{afqmc::AfqmcWindows, HubbardModel},
    graph::CsrGraph,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn replay(make: impl Fn() -> AfqmcWindows, warmup: usize, threads: &[usize]) {
    let mut reference = make();
    let mut parallel = make();
    let seed = Xoshiro256PlusPlus::seed_from_u64(12001);
    let warm_threads = vec![3; warmup];
    let warmup = warmup as u64;
    let mut serial = Context::new_with_binsize(seed.clone(), warmup, 1);
    let mut ctx = Context::new_with_binsize(seed, warmup, 1);
    for (phase, counts) in [
        (RunPhase::Thermalization, warm_threads.as_slice()),
        (RunPhase::Measurement, threads),
    ] {
        serial.enter_phase(phase);
        ctx.enter_phase(phase);
        let mut rejected = make();
        let mut tiny = Context::new_with_compute(
            ctx.rng.clone(),
            warmup,
            1,
            ComputeContext::cpu(2, 1).unwrap(),
        );
        tiny.enter_phase(phase);
        rejected.sweep(&mut tiny);
        assert!(rejected.check_runtime().is_err());
        assert_eq!(tiny.rng, ctx.rng);
        assert_eq!(tiny.compute_context().reserved_bytes(), 0);
        let measuring = phase == RunPhase::Measurement;
        for &n in counts {
            ctx.set_compute_context(ComputeContext::cpu(n, 1 << 26).unwrap());
            reference.sweep(&mut serial);
            parallel.sweep(&mut ctx);
            reference.status().unwrap();
            parallel.status().unwrap();
            assert_eq!(serial.rng, ctx.rng);
            assert!(ctx.compute_context().peak_reserved_bytes() > 0);
            assert_eq!(ctx.compute_context().reserved_bytes(), 0);
            if measuring {
                reference.measure(&mut serial);
                parallel.measure(&mut ctx);
                let control = serial.measurements().observables();
                let actual = ctx.measurements().observables();
                assert!(actual.contains_key("AfqmcIndependentEnergy"));
                assert_eq!(control.len(), actual.len());
                for (name, obs) in control {
                    assert_eq!(obs.bins(), actual[name].bins(), "{name}");
                }
            }
            #[cfg(feature = "hdf5")]
            {
                let bytes = parallel.checkpoint_bytes().unwrap();
                assert_eq!(bytes, reference.checkpoint_bytes().unwrap());
                let mut resumed = make();
                resumed.restore_checkpoint_bytes(&bytes).unwrap();
                parallel = resumed;
            }
        }
    }
}

#[test]
fn cyclic_projection_preserves_plain_and_growth_windows() {
    let model =
        || HubbardModel::new(CsrGraph::square(2, 2, false).unwrap(), 1., 2., 0., 0.1, 4).unwrap();
    replay(
        || AfqmcWindows::independent(model(), 12, 0.5, 3).unwrap(),
        3,
        &[1, 4, 2],
    );
    replay(
        || {
            AfqmcWindows::independent_with_growth(model(), 12, 0.5, 3)
                .unwrap()
                .with_spin_force_bias()
                .unwrap()
                .with_pair_rotations(3)
                .unwrap()
        },
        3,
        &[4, 1, 3],
    );
}

#[test]
fn square_projection_keeps_all_symmetry_images_in_order() {
    replay(
        || {
            let model =
                HubbardModel::new(CsrGraph::square(4, 4, false).unwrap(), 1., 8., 0., 0.1, 4)
                    .unwrap();
            AfqmcWindows::independent_with_growth(model, 512, 0.5, 4)
                .unwrap()
                .with_square_symmetry()
                .unwrap()
        },
        4,
        &[4],
    );
}
