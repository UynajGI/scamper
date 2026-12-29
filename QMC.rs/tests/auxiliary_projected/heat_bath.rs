use super::*;
use carlo_rs::MonteCarlo;

fn atom(n: usize, beta: f64, l: usize, j: f64) -> ProjectedModel {
    let t = if n == 1 { 1. } else { 0. };
    let band = HubbardModel::new(base(n, l).graph().clone(), t, 0., 0., beta, l).unwrap();
    ProjectedModel::kondo(band, j).unwrap()
}

#[test]
fn bridge_rejects_target_measure_updates() {
    let build = || ProjectedChain::new(atom(1, 1., 2, J), vec![0; 2]).unwrap();
    let mut chain = build().with_atomic_bridge().unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(244002);
    let before = rng.clone();
    assert!(chain.step(&mut rng).is_err());
    assert!(chain.atomic_heat_bath_step(&mut rng).is_err());
    assert_eq!(before, rng);
    assert!(chain.with_binsize(4).is_err());
    assert!(build()
        .with_binsize(4)
        .unwrap()
        .with_atomic_bridge()
        .is_err());
    assert!(build()
        .with_atomic_heat_bath()
        .unwrap()
        .with_atomic_bridge()
        .is_err());
}

#[test]
fn atomic_bridge_ratio() {
    for (n, beta, l, j) in [(1, 1., 2, 0.), (2, 1., 2, J), (1, 800., 1600, J)] {
        let model = atom(n, beta, l, j);
        let mut mc = ProjectedChain::new(model, vec![0; l * n])
            .unwrap()
            .with_atomic_bridge()
            .unwrap();
        let mut ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(244002), 0, 32);
        for _ in 0..4096 {
            mc.sweep(&mut ctx);
            mc.measure(&mut ctx);
        }
        mc.status().unwrap();
        let obs = ctx.finalize_measurements();
        assert!(!obs.contains_key("ProjectedDoubleSigned") && !obs.contains_key("ProjectedSign"));
        let num = &obs["AtomicBridgeNumerator"];
        let den = &obs["AtomicBridgeDenominator"];
        assert_eq!(num.n_bins, 128);
        assert!(num.mean > 3. * num.stderr && den.mean > 3. * den.stderr);
        let h = j * beta / 4.;
        let expected = 2f64.ln() - 3. * h - (4. * (-3. * h).exp() + 3. * (-4. * h).exp()).ln_1p();
        close(
            mc.bridge_log_double(num.mean, den.mean).unwrap(),
            expected,
            0.1,
        );
        assert!(mc.bridge_log_double(0., den.mean).is_err());
        assert!(mc.bridge_log_double(num.mean, f64::NAN).is_err());
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn atomic_bridge_restart() {
    let make = || ProjectedChain::new(atom(1, 800., 1600, J), vec![0; 1600]).unwrap();
    let bridge = || make().with_atomic_bridge().unwrap();
    let cfg = RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: 32,
        binsize: 4,
        ..Default::default()
    };
    let ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(244008), 0, 4);
    let mut run = Run::from_parts(ctx, bridge(), TaskId(0), RunId(0), cfg.clone());
    run.run(7);
    let path = std::env::temp_dir().join(format!("qmc-atomic-bridge-{}.h5", std::process::id()));
    assert!(!path.exists());
    run.write_checkpoint(&path).unwrap();
    assert!(Run::resume_from_parts(&path, make().with_atomic_heat_bath().unwrap(), &cfg).is_err());
    let mut resumed = Run::resume_from_parts(&path, bridge(), &cfg)
        .unwrap()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    run.run(25);
    resumed.run(25);
    assert_eq!(run.context().rng, resumed.context().rng);
    assert_eq!(run.mc().fields(), resumed.mc().fields());
    for name in ["AtomicBridgeNumerator", "AtomicBridgeDenominator"] {
        assert_eq!(
            run.context().finalize_measurements()[name].mean,
            resumed.context().finalize_measurements()[name].mean
        );
    }
}

#[test]
fn atomic_heat_bath_path_law() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(244000);
    for j in [0., 1.3, J] {
        let m = atom(1, 1., 2, j);
        let mut chain = ProjectedChain::new(m.clone(), vec![0; 2]).unwrap();
        let mut counts = [0; 9];
        let draws = 32768;
        for _ in 0..draws {
            chain.atomic_heat_bath_step(&mut rng).unwrap();
            let x = chain.fields();
            counts[(3 * x[0] + x[1] + 4) as usize] += 1;
            close(
                chain.log_abs_weight(),
                m.trace(x).unwrap().weight.ln(),
                1e-12,
            );
        }
        let z = 4. + (0.75 * j).exp() + 3. * (-0.25 * j).exp();
        for (i, count) in counts.into_iter().enumerate() {
            let x = [i as i8 / 3 - 1, i as i8 % 3 - 1];
            let p = m.trace(&x).unwrap().weight / z;
            close(
                count as f64 / draws as f64,
                p,
                6. * (p * (1. - p) / draws as f64).sqrt(),
            );
        }
    }
}

#[test]
fn atomic_heat_bath_cold_mixing() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(244002);
    for n in [1, 2] {
        let mut chain = ProjectedChain::new(atom(n, 800., 1600, J), vec![1; n * 1600]).unwrap();
        let mut flips = 0;
        let mut opposite = 0;
        let mut previous = 1;
        for _ in 0..256 {
            chain.atomic_heat_bath_step(&mut rng).unwrap();
            let sum = |i| {
                chain
                    .fields()
                    .iter()
                    .skip(i)
                    .step_by(n)
                    .map(|&s| i32::from(s))
                    .sum::<i32>()
            };
            let s = sum(0);
            assert!(s.abs() > 800 && chain.log_abs_weight().is_finite());
            flips += i32::from(s * previous < 0);
            previous = s;
            if n == 2 {
                opposite += i32::from(s * sum(1) < 0);
            }
        }
        assert!((80..176).contains(&flips));
        assert!(n == 1 || (80..176).contains(&opposite));
    }
}

#[test]
fn atomic_heat_bath_rejects_nonatomic_models() {
    let band = HubbardModel::new(base(2, 2).graph().clone(), 1., 0., 0., 1., 2).unwrap();
    let free = HubbardModel::new(base(2, 2).graph().clone(), 0., 0., 0., 1., 2).unwrap();
    for m in [
        ProjectedModel::kondo(base(1, 2), J).unwrap(),
        ProjectedModel::kondo(band, J).unwrap(),
        ProjectedModel::z2(free, H, 0., &[], vec![1; 2]).unwrap(),
    ] {
        let x = vec![1; m.field_count()];
        let mut chain = ProjectedChain::new(m, x.clone()).unwrap();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        assert!(chain.atomic_heat_bath_step(&mut rng).is_err());
        assert_eq!(chain.fields(), x);
        assert!(chain.with_atomic_heat_bath().is_err());
    }
}

#[test]
fn atomic_heat_bath_carlo_dispatch() {
    let build = || ProjectedChain::new(atom(1, 800., 1600, J), vec![0; 1600]).unwrap();
    for heat in [false, true] {
        let mut manual = build();
        let mut mc = if heat {
            build().with_atomic_heat_bath().unwrap()
        } else {
            build()
        };
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(218);
        let mut ctx = Context::new_with_binsize(rng.clone(), 0, 2);
        for _ in 0..8 {
            if heat {
                manual.atomic_heat_bath_step(&mut rng).unwrap();
            } else {
                manual.step(&mut rng).unwrap();
            }
            mc.sweep(&mut ctx);
            mc.status().unwrap();
            assert_eq!(manual.fields(), mc.fields());
        }
    }
}

#[test]
fn atomic_heat_bath_underflow_is_not_a_measurement() {
    // Even with representable equilibrium D, a fully polarized path can underflow.
    let mut probe = ProjectedChain::new(atom(1, 300., 600, J), vec![1; 600])
        .unwrap()
        .with_atomic_heat_bath()
        .unwrap()
        .with_binsize(1)
        .unwrap();
    assert!(probe.atomic_log_double().unwrap().exp().is_normal());
    assert_eq!(probe.trace().double, 0.);
    let mut ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(218), 0, 1);
    probe.measure(&mut ctx);
    assert!(probe.joint_bins().is_empty());

    let chain = ProjectedChain::new(atom(1, 800., 1600, J), vec![1; 1600])
        .unwrap()
        .with_atomic_heat_bath()
        .unwrap()
        .with_binsize(2)
        .unwrap();
    close(chain.atomic_log_double().unwrap(), 2f64.ln() - 1200., 1e-12);
    let cfg = RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: 16,
        binsize: 2,
        ..Default::default()
    };
    let ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(218), 0, 2);
    let mut run = Run::from_parts(ctx, chain, TaskId::new(0), RunId::new(0), cfg);
    run.run(16);
    run.mc().status().unwrap();
    assert!(run.mc().joint_bins().is_empty());
    let output = run.finalize(218);
    assert!(output.get("ProjectedDoubleSigned").is_none());
    assert_eq!(output.get("ProjectedMeanField").unwrap().n_bins, 8);
}

#[cfg(feature = "hdf5")]
#[test]
fn atomic_heat_bath_resume() {
    let build = || {
        ProjectedChain::new(atom(1, 1., 2, J), vec![1; 2])
            .unwrap()
            .with_binsize(4)
            .unwrap()
    };
    let heat = || build().with_atomic_heat_bath().unwrap();
    let mut local = build();
    let legacy = format!(
        r#"["v1 1 [] {} 0 {} 2 kondo {} 4",[1,1],0,[0,0,0],[]]"#,
        1f64.to_bits(),
        1f64.to_bits(),
        0.25f64.to_bits()
    );
    local.restore_checkpoint_bytes(legacy.as_bytes()).unwrap();
    assert_eq!(local.checkpoint_bytes().unwrap(), legacy.as_bytes());
    assert!(heat().restore_checkpoint_bytes(legacy.as_bytes()).is_err());
    let cfg = RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: 24,
        binsize: 4,
        ..Default::default()
    };
    let ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(218), 0, 4);
    let mut run = Run::from_parts(ctx, heat(), TaskId::new(0), RunId::new(0), cfg.clone());
    run.run(7);
    let path = std::env::temp_dir().join(format!("qmc-atomic-{}.h5", std::process::id()));
    assert!(!path.exists());
    run.write_checkpoint(&path).unwrap();
    let wrong = Run::resume_from_parts(&path, local, &cfg);
    let saved = Run::resume_from_parts(&path, heat(), &cfg);
    std::fs::remove_file(path).unwrap();
    assert!(wrong.is_err());
    let mut resumed = saved.unwrap().unwrap();
    for _ in 7..24 {
        run.try_step().unwrap();
        resumed.try_step().unwrap();
        assert_eq!(
            run.mc().checkpoint_bytes().unwrap(),
            resumed.mc().checkpoint_bytes().unwrap()
        );
    }
    assert_eq!(resumed.mc().joint_bins().len(), 6);
}
