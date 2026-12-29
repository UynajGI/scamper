use super::*;
use carlo_rs::MonteCarlo;
use rand::RngExt;

fn link() -> ProjectedChain {
    ProjectedChain::new(model(4, &[1, 1]), vec![1; 4]).unwrap()
}

#[test]
fn exclusive_gauge_selection() {
    let mixed = || link().with_gauge_mixing().unwrap();
    assert!(mixed().with_gauge_mixing().is_err());
    assert!(mixed().with_link_heat_bath().is_err());
    assert!(mixed().with_atomic_heat_bath().is_err());
    assert!(mixed().with_atomic_bridge().is_err());
    assert!(link()
        .with_link_heat_bath()
        .unwrap()
        .with_gauge_mixing()
        .is_err());
    let atom = || {
        let band = HubbardModel::new(base(1, 2).graph().clone(), 1., 0., 0., 1., 2).unwrap();
        ProjectedChain::new(ProjectedModel::kondo(band, J).unwrap(), vec![0; 2]).unwrap()
    };
    assert!(atom().with_gauge_mixing().is_err());
    assert!(atom()
        .with_atomic_bridge()
        .unwrap()
        .with_gauge_mixing()
        .is_err());
    assert!(atom()
        .with_atomic_heat_bath()
        .unwrap()
        .with_gauge_mixing()
        .is_err());
    let mut chain = link().with_binsize(4).unwrap();
    let mut ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(17), 0, 4);
    chain.measure(&mut ctx);
    assert!(chain.with_gauge_mixing().is_err());
}

#[test]
fn square_step_and_carlo_match_probe() {
    // Fixed CSR incidence for the square with k=0.4, independent of the implementation.
    let incident = [[0, 1], [0, 2], [2, 3], [1, 3]];
    let m = model(3, &[1; 4]);
    let mut seen = [false; 3];
    for (seed, first) in [(2254600, 1), (2254601, -1)] {
        let build = || ProjectedChain::new(m.clone(), [first, 1, 1, 1].repeat(3)).unwrap();
        let mut reference = build();
        let mut chain = build().with_gauge_mixing().unwrap();
        let mut carlo = build().with_gauge_mixing().unwrap();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut direct = rng.clone();
        let mut ctx = Context::new_with_binsize(rng.clone(), 0, 4);
        for _ in 0..128 {
            let kind = match rng.random_range(0..8) {
                0..=1 => 0,
                2..=6 => 1,
                _ => 2,
            };
            seen[kind] = true;
            let id = rng.random_range(0..[12usize, 36, 4][kind]);
            let mut y = reference.fields().to_vec();
            if kind == 2 {
                for slice in y.as_chunks_mut::<4>().0 {
                    for edge in incident[id] {
                        slice[edge] *= -1;
                    }
                }
            } else {
                for t in 0..=id / 12 {
                    y[(id + 4 * t) % 12] *= -1;
                }
            }
            let (q, scale) = m.scaled_trace(&y).unwrap();
            let delta = scale + q.weight.abs().ln() - reference.log_abs_weight();
            let accepted = rng.random::<f64>().ln() < delta.min(0.);
            if accepted {
                reference = ProjectedChain::new(m.clone(), y).unwrap();
            }
            assert_eq!(chain.step(&mut direct).unwrap(), accepted);
            carlo.sweep(&mut ctx);
            carlo.status().unwrap();
            assert_eq!(direct, rng);
            assert_eq!(ctx.rng, rng);
            for actual in [&chain, &carlo] {
                assert_eq!(actual.fields(), reference.fields());
                assert_eq!(actual.log_abs_weight(), reference.log_abs_weight());
                assert_eq!(actual.trace().double, reference.trace().double);
                assert_eq!(actual.trace().electric, reference.trace().electric);
            }
        }
    }
    assert!(seen.into_iter().all(|v| v));
}

#[cfg(feature = "hdf5")]
#[test]
fn checkpoint_is_exclusive_and_resumes_rng_and_partial_bin() {
    let mixed = || link().with_gauge_mixing().unwrap();
    let mut probe = mixed();
    let bytes = probe.checkpoint_bytes().unwrap();
    for mut other in [link(), link().with_link_heat_bath().unwrap()] {
        let old = other.checkpoint_bytes().unwrap();
        assert!(other.restore_checkpoint_bytes(&bytes).is_err());
        assert!(probe.restore_checkpoint_bytes(&old).is_err());
        assert_eq!(old, other.checkpoint_bytes().unwrap());
        assert_eq!(bytes, probe.checkpoint_bytes().unwrap());
    }
    let build = || mixed().with_binsize(4).unwrap();
    let cfg = RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: 32,
        binsize: 4,
        base_seed: 17,
        ..Default::default()
    };
    let ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(17), 0, 4);
    let mut run = Run::from_parts(ctx, build(), TaskId::new(0), RunId::new(17), cfg.clone());
    run.run(7);
    let path = std::env::temp_dir().join(format!("qmc-gauge-mixing-{}.h5", std::process::id()));
    assert!(!path.exists());
    run.write_checkpoint(&path).unwrap();
    let saved = Run::resume_from_parts(&path, build(), &cfg);
    std::fs::remove_file(path).unwrap();
    let mut resumed = saved.unwrap().unwrap();
    for _ in 7..32 {
        assert_eq!(run.context().rng, resumed.context().rng);
        run.step();
        resumed.step();
        assert_eq!(
            run.mc().checkpoint_bytes().unwrap(),
            resumed.mc().checkpoint_bytes().unwrap()
        );
    }
    assert_eq!(run.context().rng, resumed.context().rng);
    assert_eq!(resumed.mc().joint_bins().len(), 8);
}
