use super::*;
use carlo_rs::MonteCarlo;
use rand::RngExt;

fn triangle() -> ProjectedChain {
    ProjectedChain::new(ProjectedModel::kondo(base(3, 4), J).unwrap(), vec![-1; 12]).unwrap()
}

#[test]
fn matches_ring_probe_step_by_step() {
    let model = ProjectedModel::kondo(base(3, 4), J).unwrap();
    let mut reference = triangle();
    let mut chain = triangle().with_kondo_segments().unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(248050);
    let mut expected = rng.clone();
    let mut cases = [false; 3];
    for _ in 0..1024 {
        let accepted = if expected.random_range(0..4) == 0 {
            let start = expected.random_range(0..12usize);
            let len = expected.random_range(1..=4usize);
            let mut trial = reference.fields().to_vec();
            for j in 0..len {
                trial[(start + 3 * j) % 12] *= -1;
            }
            let (t, s) = model.scaled_trace(&trial).unwrap();
            let delta = t.weight.abs().ln() + s - reference.log_abs_weight();
            let ok = expected.random::<f64>().ln() < delta;
            cases[0] |= trial == reference.fields();
            cases[1] |= !ok;
            cases[2] |= ok && start + 3 * (len - 1) >= 12 && trial != reference.fields();
            if ok {
                reference = ProjectedChain::new(model.clone(), trial).unwrap();
            }
            ok
        } else {
            reference.step(&mut expected).unwrap()
        };
        assert_eq!(chain.step(&mut rng).unwrap(), accepted);
        assert_eq!(rng, expected);
        assert_eq!(chain.fields(), reference.fields());
        assert_eq!(chain.log_abs_weight(), reference.log_abs_weight());
        assert_eq!(chain.trace().double, reference.trace().double);
    }
    assert_eq!(cases, [true; 3]);
}

#[test]
fn exclusive_selection() {
    let gauge = || ProjectedChain::new(model(4, &[1, 1]), vec![1; 4]).unwrap();
    assert!(gauge().with_kondo_segments().is_err());
    assert!(gauge()
        .with_gauge_mixing()
        .unwrap()
        .with_kondo_segments()
        .is_err());
    assert!(gauge()
        .with_link_heat_bath()
        .unwrap()
        .with_kondo_segments()
        .is_err());
    let atom = || {
        let band = HubbardModel::new(base(1, 2).graph().clone(), 1., 0., 0., 1., 2).unwrap();
        ProjectedChain::new(ProjectedModel::kondo(band, J).unwrap(), vec![0; 2]).unwrap()
    };
    let mixed = || atom().with_kondo_segments().unwrap();
    assert!(mixed().with_atomic_bridge().is_err());
    assert!(mixed().with_atomic_heat_bath().is_err());
    assert!(mixed().with_gauge_mixing().is_err());
    assert!(mixed().with_link_heat_bath().is_err());
    assert!(mixed().with_kondo_segments().is_err());
    assert!(atom()
        .with_atomic_bridge()
        .unwrap()
        .with_kondo_segments()
        .is_err());
    assert!(atom()
        .with_atomic_heat_bath()
        .unwrap()
        .with_kondo_segments()
        .is_err());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(248050);
    let before = rng.clone();
    assert!(mixed().atomic_heat_bath_step(&mut rng).is_err());
    assert_eq!(rng, before);
    let mut started = atom().with_binsize(4).unwrap();
    started.measure(&mut Context::new_with_binsize(rng, 0, 4));
    assert!(started.with_kondo_segments().is_err());
}

#[cfg(feature = "hdf5")]
#[test]
fn restart_preserves_rng_and_partial_bin() {
    let make = |mixed| {
        let chain = triangle().with_binsize(4).unwrap();
        if mixed {
            chain.with_kondo_segments().unwrap()
        } else {
            chain
        }
    };
    let cfg = RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: 128,
        binsize: 4,
        ..Default::default()
    };
    for mixed in [false, true] {
        let ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(248050), 0, 4);
        let mut run = Run::from_parts(ctx, make(mixed), TaskId(0), RunId(0), cfg.clone());
        run.run(7);
        let path =
            std::env::temp_dir().join(format!("qmc-segments-{}-{mixed}.h5", std::process::id()));
        assert!(!path.exists());
        run.write_checkpoint(&path).unwrap();
        assert!(Run::resume_from_parts(&path, make(!mixed), &cfg).is_err());
        let mut resumed = Run::resume_from_parts(&path, make(mixed), &cfg)
            .unwrap()
            .unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(run.context().rng, resumed.context().rng);
        run.run(121);
        resumed.run(121);
        assert_eq!(run.context().rng, resumed.context().rng);
        assert_eq!(run.mc().fields(), resumed.mc().fields());
        assert_eq!(run.mc().joint_bins().len(), 32);
        assert_eq!(run.mc().joint_bins(), resumed.mc().joint_bins());
    }
}
