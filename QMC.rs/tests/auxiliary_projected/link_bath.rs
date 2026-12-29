use super::*;
use carlo_rs::MonteCarlo;

fn local() -> ProjectedChain {
    ProjectedChain::new(model(4, &[1, 1]), vec![1; 4])
        .unwrap()
        .with_binsize(4)
        .unwrap()
}

#[test]
fn rejects_other_sectors_and_reconfiguration() {
    for q in [&[-1, -1][..], &[1, -1], &[1; 4], &[]] {
        let m = model(2, q);
        let chain = ProjectedChain::new(m.clone(), vec![1; m.field_count()]).unwrap();
        assert!(chain.with_link_heat_bath().is_err());
    }
    assert!(local()
        .with_link_heat_bath()
        .unwrap()
        .with_link_heat_bath()
        .is_err());
    let mut chain = local();
    let mut ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(29), 0, 4);
    chain.measure(&mut ctx);
    assert!(chain.with_link_heat_bath().is_err());
}

#[test]
fn direct_step_stays_local() {
    let mut a = local();
    let mut b = local().with_link_heat_bath().unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(31);
    let mut other = rng.clone();
    for _ in 0..32 {
        assert_eq!(a.step(&mut rng).unwrap(), b.step(&mut other).unwrap());
        assert_eq!(a.fields(), b.fields());
    }
}

#[test]
fn carlo_matches_ed() {
    let (_, double, electric) = ed(&[1, 1], Some(4));
    let cfg = RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: 32768,
        binsize: 4,
        ..Default::default()
    };
    let ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(32), 0, 4);
    let chain = local().with_link_heat_bath().unwrap();
    let mut run = Run::from_parts(ctx, chain, TaskId::new(0), RunId::new(0), cfg);
    run.run(32768);
    run.mc().status().unwrap();
    let output = run.finalize(32);
    for (name, expected, tolerance) in [
        ("ProjectedDoubleSigned", double, 0.003),
        ("ProjectedElectricSigned", electric, 0.025),
        ("ProjectedMeanField", 0., 0.03),
        ("ProjectedSign", 1., 1e-14),
    ] {
        close(output.get(name).unwrap().mean, expected, tolerance);
    }
}

#[test]
fn independent_path_law() {
    for (l, t, mu) in [(3, 1.4, -1.2), (3, 0., MU), (3, 1., 0.), (2, 0., 0.)] {
        let band = HubbardModel::new(base(2, l).graph().clone(), t, 0., mu, 1., l).unwrap();
        let m = ProjectedModel::z2(band, H, 0., &[], vec![1; 2]).unwrap();
        let weights: Vec<_> = (0..1 << l)
            .map(|i| {
                let fields: Vec<_> = (0..l)
                    .map(|j| if i & (1 << j) == 0 { -1 } else { 1 })
                    .collect();
                m.trace(&fields).unwrap().weight
            })
            .collect();
        let total = weights.iter().sum::<f64>();
        let mut counts = vec![0; weights.len()];
        let mut chain = ProjectedChain::new(m, vec![1; l])
            .unwrap()
            .with_link_heat_bath()
            .unwrap();
        let mut ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(33), 0, 4);
        let mut correlation = 0.;
        for _ in 0..16384 {
            let last = chain.fields()[0];
            chain.sweep(&mut ctx);
            chain.status().unwrap();
            correlation += f64::from(last * chain.fields()[0]);
            let index = chain
                .fields()
                .iter()
                .rev()
                .fold(0, |i, &s| 2 * i + usize::from(s > 0));
            counts[index] += 1;
        }
        close(correlation / 16384., 0., 0.04);
        for (count, weight) in counts.into_iter().zip(weights) {
            let p = weight / total;
            close(
                f64::from(count) / 16384.,
                p,
                6. * (p * (1. - p) / 16384.).sqrt() + 1. / 16384.,
            );
        }
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn resume_partial_bin_and_reject_local_in_both_directions() {
    let heat = || local().with_link_heat_bath().unwrap();
    let mut chain = heat();
    let mut ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(34), 0, 4);
    for _ in 0..7 {
        chain.sweep(&mut ctx);
        chain.measure(&mut ctx);
    }
    let bytes = chain.checkpoint_bytes().unwrap();
    assert!(local().restore_checkpoint_bytes(&bytes).is_err());
    assert!(heat()
        .restore_checkpoint_bytes(&local().checkpoint_bytes().unwrap())
        .is_err());
    let mut resumed = heat();
    resumed.restore_checkpoint_bytes(&bytes).unwrap();
    let mut other = Context::new_with_binsize(ctx.rng.clone(), 0, 4);
    for _ in 7..24 {
        chain.sweep(&mut ctx);
        chain.measure(&mut ctx);
        resumed.sweep(&mut other);
        resumed.measure(&mut other);
        assert_eq!(
            chain.checkpoint_bytes().unwrap(),
            resumed.checkpoint_bytes().unwrap()
        );
    }
    assert_eq!(resumed.joint_bins().len(), 6);
}
