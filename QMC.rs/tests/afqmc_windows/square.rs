use super::{AfqmcSampler, AfqmcWindows, Context, CsrGraph, HubbardModel, SeedableRng, Stream};
use carlo_rs::{MonteCarlo, RunPhase};

fn model(periodic: bool) -> HubbardModel {
    HubbardModel::new(
        CsrGraph::square(4, 4, periodic).unwrap(),
        1.,
        8.,
        0.,
        0.1,
        4,
    )
    .unwrap()
}

fn windows() -> AfqmcWindows {
    AfqmcWindows::independent_with_growth(model(false), 512, 0.5, 4).unwrap()
}

#[test]
fn square_requires_aligned_open_windows_before_sampling() {
    let before = Stream::seed_from_u64(12001);
    for (periodic, n, depth, times) in [
        (true, 512, 4, vec![4]),
        (false, 256, 4, vec![4]),
        (false, 512, 3, vec![4]),
        (false, 512, 4, vec![4, 7]),
        (false, 512, 4, vec![4, 4]),
        (false, 512, 4, vec![]),
    ] {
        let mut rng = before.clone();
        assert!(AfqmcSampler::paired_projection_with_square_symmetry(
            model(periodic),
            n,
            0.5,
            depth,
            &times,
            &mut rng,
        )
        .is_err());
        assert_eq!(rng, before);
    }
    assert!(windows()
        .with_spin_force_bias()
        .unwrap()
        .with_square_symmetry()
        .is_err());
    assert!(windows()
        .with_square_symmetry()
        .unwrap()
        .with_spin_force_bias()
        .is_err());
    let mut mc = windows().with_square_symmetry().unwrap();
    let mut ctx = Context::new_with_binsize(before, 1, 1);
    ctx.enter_phase(RunPhase::Thermalization);
    mc.sweep(&mut ctx);
    mc.status().unwrap();
    ctx.enter_phase(RunPhase::Measurement);
    let before = ctx.rng.clone();
    mc.sweep(&mut ctx);
    assert!(mc.status().is_err());
    assert_eq!(ctx.rng, before);
}

#[test]
fn square_growth_matches_carlo_and_rng() {
    use rand::RngExt;
    let mut rng = Stream::seed_from_u64(12001);
    let mut ctx = Context::new_with_binsize(rng.clone(), 4, 1);
    let mut mc = windows().with_square_symmetry().unwrap();
    let rows = AfqmcSampler::paired_projection_with_square_symmetry(
        model(false),
        512,
        0.5,
        4,
        &[4, 8],
        &mut rng,
    )
    .unwrap();
    ctx.enter_phase(RunPhase::Thermalization);
    for _ in 0..4 {
        mc.sweep(&mut ctx);
    }
    ctx.enter_phase(RunPhase::Measurement);
    for (i, (x, [ket, bra])) in rows.into_iter().enumerate() {
        mc.sweep(&mut ctx);
        mc.status().unwrap();
        mc.measure(&mut ctx);
        let data = ctx.measurements().observables();
        assert_eq!(data["AfqmcIndependentEnergy"].bins()[i][0], 16. * x.energy);
        assert_eq!(
            data["AfqmcIndependentDoubleOccupancy"].bins()[i][0],
            x.double_occupancy
        );
        assert_eq!(data["AfqmcIndependentOverlap"].bins()[i][0], x.mean_overlap);
        assert_eq!(data["AfqmcIndependentLogGrowth"].bins()[i][0], ket + bra);
    }
    for _ in 0..4 * (16 * 512 + 1) {
        let _ = rng.random::<u64>();
    }
    assert_eq!(ctx.rng, rng);
}

#[cfg(feature = "hdf5")]
#[test]
fn square_restores_partial_weights_and_half_bins() {
    use super::{Chain, RunConfig, RunId, TaskId};
    let make = || windows().with_square_symmetry().unwrap();
    let config = RunConfig {
        thermalization_sweeps: 4,
        measurement_sweeps: 2,
        binsize: 2,
        ..Default::default()
    };
    let mut a = Chain::from_parts(
        Context::new_with_binsize(Stream::seed_from_u64(12001), 4, 2),
        make(),
        TaskId(1),
        RunId(1),
        config.clone(),
    );
    let path = std::env::temp_dir().join(format!(
        "square-{}-{}.h5",
        std::process::id(),
        rand::random::<u64>()
    ));
    let mut legacy = windows()
        .with_spin_force_bias()
        .unwrap()
        .with_pair_rotations(512)
        .unwrap();
    let old = legacy.checkpoint_bytes().unwrap();
    a.try_step().unwrap();
    let snapshot = a.mc().checkpoint_bytes().unwrap();
    let mut state: serde_json::Value = serde_json::from_slice(&snapshot).unwrap();
    assert!(state[0][2]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w[0] != 1_f64.to_bits()));
    assert!(legacy.restore_checkpoint_bytes(&snapshot).is_err());
    assert_eq!(old, legacy.checkpoint_bytes().unwrap());
    assert!(a.mc_mut().restore_checkpoint_bytes(&old).is_err());
    state[0][2][0][0] = 0.into();
    assert!(a
        .mc_mut()
        .restore_checkpoint_bytes(&serde_json::to_vec(&state).unwrap())
        .is_err());
    assert_eq!(snapshot, a.mc().checkpoint_bytes().unwrap());
    for steps in [4, 1] {
        a.write_checkpoint(&path).unwrap();
        let mut b = Chain::resume_from_parts(&path, make(), &config)
            .unwrap()
            .unwrap();
        assert!(Chain::resume_from_parts(&path, windows(), &config).is_err());
        for _ in 0..steps {
            assert_eq!(a.try_step().unwrap(), b.try_step().unwrap());
            assert_eq!(a.context().rng, b.context().rng);
            assert_eq!(
                a.mc().checkpoint_bytes().unwrap(),
                b.mc().checkpoint_bytes().unwrap()
            );
        }
        super::assert_same_bins(&a, &b);
    }
    assert!(a.is_complete());
    std::fs::remove_file(path).unwrap();
}
