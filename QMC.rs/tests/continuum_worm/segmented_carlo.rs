use super::{params, FromParams, Params, RunConfig, Xoshiro256PlusPlus};
#[cfg(feature = "hdf5")]
use carlo_rs::MonteCarlo;
use carlo_rs::{Run, RunId, TaskId};
use qmc_rs::lattice::pimc::continuum::Segmented;

#[test]
#[ignore = "release R3a million-step winding regression"]
fn winding_strong_344() {
    use rand::SeedableRng;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(344);
    let mut m = super::gas();
    m.particles = 24;
    m.spring = 2.;
    let mut s = Segmented::from_topology(m, (0..24).collect(), false, 5000, &mut rng)
        .unwrap()
        .with_cycle_winding();
    for _ in 0..5000 {
        s.step(&mut rng);
    }
    let mut nonzero = 0;
    for _ in 0..1_000_000 {
        s.step(&mut rng);
        if let Some(w) = s.measurement().unwrap().path().winding() {
            nonzero += usize::from(w.iter().any(|&x| x != 0));
        }
    }
    eprintln!("{:?} nonzero={nonzero}", s.counts());
    assert!(nonzero > 0);
}

#[test]
fn free_winding_by_permutation() {
    use rand::SeedableRng;
    let m = super::gas();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(83132);
    let mut s = Segmented::from_topology(m, vec![1, 0], false, 5000, &mut rng)
        .unwrap()
        .with_cycle_winding();
    let mut totals = [[0.; 3]; 2];
    for _ in 0..205_000 {
        s.step(&mut rng);
        let Some(sample) = s.measurement() else {
            continue;
        };
        let Some(w) = sample.path().winding() else {
            continue;
        };
        let row = &mut totals[sample.path().permutation()[0]];
        for &x in w {
            row[0] += 1.;
            row[1] += x as f64;
            row[2] += (x as f64).powi(2);
        }
    }
    for (idx, [count, first, second]) in totals.into_iter().enumerate() {
        let k = (1 + idx) as f64;
        let images = (-8..=8).map(|i| {
            let sq = (i as f64).powi(2);
            let mass = (-sq * m.length.powi(2) / (4. * m.lambda * m.beta * k)).exp();
            (mass, mass * sq)
        });
        let (z, w2) = images.fold((0., 0.), |(z, w), (a, b)| (z + a, w + b));
        assert!(count > 20_000.);
        super::close(first / count, 0., 0.025);
        super::close(second / count, 2. / k * w2 / z, 0.025);
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn winding_checkpoint_isolates_the_kernel() {
    let (mut p, cfg, mut local) = setup();
    p.set("cycle_winding", 1);
    assert!(Segmented::validate_params(&p).is_err());
    p.set("cycle_winding", true);
    let mut cycle = Chain::new(&p, TaskId::new(0), RunId::new(0), &cfg, 218).unwrap();
    cycle.run(2500);
    local.run(2500);
    let original = local.mc().checkpoint_bytes().unwrap();
    let tagged = cycle.mc().checkpoint_bytes().unwrap();
    assert!(local.mc_mut().restore_checkpoint_bytes(&tagged).is_err());
    assert!(cycle.mc_mut().restore_checkpoint_bytes(&original).is_err());
    assert_eq!(local.mc().checkpoint_bytes().unwrap(), original);
    assert_eq!(cycle.mc().checkpoint_bytes().unwrap(), tagged);
    let file = std::env::temp_dir().join(format!("qmc-winding-{}.h5", std::process::id()));
    cycle.write_checkpoint(&file).unwrap();
    let mut resumed = Chain::read_checkpoint(&file, &p, &cfg, 218)
        .unwrap()
        .unwrap();
    std::fs::remove_file(file).unwrap();
    for _ in 0..256 {
        cycle.step();
        resumed.step();
        assert_eq!(cycle.context().rng, resumed.context().rng);
        assert_eq!(
            cycle.mc().checkpoint_bytes().unwrap(),
            resumed.mc().checkpoint_bytes().unwrap()
        );
    }
}

// Four particles give each anchor three competing partners. Sum over the
// cycle containing particle zero using canonical momentum-space traces.
#[test]
fn weighted_swap_free_cycles_and_winding() {
    use rand::SeedableRng;
    let mut m = super::gas();
    m.particles = 4;
    m.slices = 4;
    m.bias = 1.5;
    let mut z = [1.; 5];
    let mut response = [0.; 5];
    for n in 1..=4 {
        z[n] = 0.;
        for k in 1..=n {
            let (trace, energy) = super::trace(m, k as f64);
            let mass = trace * z[n - k] / n as f64;
            let fraction = 1. - 2. * m.beta * k as f64 * energy / m.dimensions as f64;
            z[n] += mass;
            response[n] += mass * (response[n - k] + k as f64 * fraction);
        }
        response[n] /= z[n];
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(83133);
    let mut chain = Segmented::from_topology(m, vec![1, 2, 3, 0], true, 5000, &mut rng)
        .unwrap()
        .with_weighted_swap();
    let mut cycles = [[0.; 4]; 2];
    let mut flow = 0.;
    for _ in 0..405_000 {
        chain.step(&mut rng);
        if let Some(sample) = chain.measurement() {
            let perm = sample.path().permutation();
            let mut last = 0;
            let mut j = perm[0];
            while j != 0 {
                last += 1;
                j = perm[j];
            }
            cycles[usize::from(chain.is_open())][last] += 1.;
            flow += sample.superfluid_fraction().unwrap_or_default();
        }
    }
    let closed = chain.counts().closed() as f64;
    assert!(closed > 100_000. && chain.counts().open() > 100_000);
    for k in 1..=4 {
        let factor = z[4 - k] / (4. * z[4]);
        let trace = super::trace(m, k as f64).0;
        super::close(cycles[0][k - 1] / closed, trace * factor, 0.035);
        super::close(cycles[1][k - 1] / closed, m.bias * factor, 0.045);
    }
    super::close(flow / closed, response[4] / 4., 0.06);
}

#[test]
fn weighted_swap_carlo_matches_direct_and_preserves_default() {
    use rand::SeedableRng;
    let mut p = params();
    p.set("particles", 4);
    p.set("burn_in", 2000);
    let mut m = super::gas();
    m.particles = 4;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(83134);
    let mut local_rng = rng.clone();
    let mut off_rng = rng.clone();
    let mut on_rng = rng.clone();
    let mut local = Segmented::from_params(&p, &mut local_rng).unwrap();
    p.set("weighted_swap", false);
    let mut off = Segmented::from_params(&p, &mut off_rng).unwrap();
    p.set("weighted_swap", true);
    let mut on = Segmented::from_params(&p, &mut on_rng).unwrap();
    let mut direct = Segmented::from_topology(m, (0..4).collect(), false, 2000, &mut rng)
        .unwrap()
        .with_weighted_swap();
    let mut diverged = false;
    for _ in 0..2500 {
        assert_eq!(local.step(&mut local_rng), off.step(&mut off_rng));
        assert_eq!(direct.step(&mut rng), on.step(&mut on_rng));
        assert_eq!(local_rng, off_rng);
        assert_eq!(rng, on_rng);
        diverged |= local_rng != on_rng;
    }
    assert!(diverged);
    #[cfg(feature = "hdf5")]
    {
        let bytes = local.checkpoint_bytes().unwrap();
        assert_eq!(bytes, off.checkpoint_bytes().unwrap());
        off.restore_checkpoint_bytes(&bytes).unwrap();
        assert_eq!(
            direct.checkpoint_bytes().unwrap(),
            on.checkpoint_bytes().unwrap()
        );
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn weighted_swap_checkpoint_modes() {
    let (mut p, cfg, _) = setup();
    p.set("particles", 4);
    p.set("weighted_swap", 1);
    assert!(Segmented::validate_params(&p).is_err());
    let mut states: Vec<(Chain, Vec<u8>)> = Vec::new();
    for cycle in [false, true] {
        p.set("cycle_winding", cycle);
        for weighted in [false, true] {
            p.set("weighted_swap", weighted);
            let mut chain = Chain::new(&p, TaskId::new(0), RunId::new(0), &cfg, 218).unwrap();
            chain.run(2500);
            let bytes = chain.mc().checkpoint_bytes().unwrap();
            for (other, previous) in &mut states {
                assert!(chain.mc_mut().restore_checkpoint_bytes(previous).is_err());
                assert!(other.mc_mut().restore_checkpoint_bytes(&bytes).is_err());
                assert_eq!(chain.mc().checkpoint_bytes().unwrap(), bytes);
                assert_eq!(other.mc().checkpoint_bytes().unwrap(), *previous);
            }
            states.push((chain, bytes));
        }
    }
    let (mut chain, _) = states.pop().unwrap();
    let file = std::env::temp_dir().join(format!("qmc-weighted-{}.h5", std::process::id()));
    chain.write_checkpoint(&file).unwrap();
    let mut resumed = Chain::read_checkpoint(&file, &p, &cfg, 218)
        .unwrap()
        .unwrap();
    std::fs::remove_file(file).unwrap();
    for _ in 0..256 {
        chain.step();
        resumed.step();
        assert_eq!(chain.context().rng, resumed.context().rng);
        assert_eq!(
            chain.mc().checkpoint_bytes().unwrap(),
            resumed.mc().checkpoint_bytes().unwrap()
        );
    }
}

type Chain = Run<Segmented, Xoshiro256PlusPlus>;

fn setup() -> (Params, RunConfig, Chain) {
    let mut p = params();
    p.set("burn_in", 2000);
    p.set("spring", 0.35);
    let cfg = RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: 10000,
        binsize: 1,
        base_seed: 218,
        ..Default::default()
    };
    let chain = Chain::new(&p, TaskId::new(0), RunId::new(0), &cfg, 218).unwrap();
    (p, cfg, chain)
}

#[test]
fn segmented_carlo_measurements() {
    let mut invalid = params();
    assert!(Segmented::validate_params(&invalid).is_err());
    invalid.set("burn_in", 0);
    assert!(Segmented::validate_params(&invalid).is_err());
    let (_, _, mut chain) = setup();
    chain.run(2000);
    assert!(!chain
        .context()
        .finalize_measurements()
        .contains_key("WormOpen"));
    chain.run(2000);
    let counts = chain.mc().counts();
    assert_eq!(counts.open() + counts.closed(), 2000);
    let results = chain.context().finalize_measurements();
    let mean = |name: &str| results[name].mean;
    assert!(mean("WormAccepted") > 0.);
    super::close(mean("WormOpen"), counts.open() as f64 / 2000., 1e-12);
    super::close(mean("WormClosed"), counts.closed() as f64 / 2000., 1e-12);
    super::close(
        (0..16)
            .map(|i| mean(&format!("WormG1Slab{i}")))
            .sum::<f64>()
            / 16.,
        mean("WormCondensateG"),
        1e-12,
    );
}

#[cfg(feature = "hdf5")]
#[test]
fn segmented_resume_warmup_open_and_closed() {
    use rand::RngExt;
    let (p, cfg, mut chain) = setup();
    assert_ne!(
        Segmented::checkpoint_schema(),
        super::Worm::checkpoint_schema()
    );
    let file = std::env::temp_dir().join(format!("qmc-segmented-{}.h5", std::process::id()));
    chain.run(1900);
    for sector in [None, Some(true), Some(false)] {
        if let Some(open) = sector {
            for _ in 0..2000 {
                if chain.mc().is_open() == open {
                    break;
                }
                chain.step();
            }
            assert_eq!(
                chain
                    .mc()
                    .measurement()
                    .unwrap()
                    .path()
                    .endpoints()
                    .is_some(),
                open
            );
        }
        chain.write_checkpoint(&file).unwrap();
        let mut resumed = Chain::read_checkpoint(&file, &p, &cfg, 218)
            .unwrap()
            .unwrap();
        std::fs::remove_file(&file).unwrap();
        for _ in 0..256 {
            assert_eq!(
                chain.mc().checkpoint_bytes().unwrap(),
                resumed.mc().checkpoint_bytes().unwrap()
            );
            assert_eq!(chain.mc().counts(), resumed.mc().counts());
            assert_eq!(
                chain.mc().measurement().map(super::Worm::path),
                resumed.mc().measurement().map(super::Worm::path)
            );
            assert_eq!(
                chain.context().rng.clone().random::<u64>(),
                resumed.context().rng.clone().random::<u64>()
            );
            chain.step();
            resumed.step();
        }
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn segmented_rejects_corruption_and_wrong_model_atomically() {
    let (mut p, _, mut chain) = setup();
    chain.run(2200);
    let before = chain.mc().checkpoint_bytes().unwrap();
    let mut rng = chain.context().rng.clone();
    let global = super::Worm::from_params(&p, &mut rng).unwrap();
    p.set("bias", 2.);
    let other = Segmented::from_params(&p, &mut rng).unwrap();
    p.set("bias", 1.);
    p.set("burn_in", 2001);
    let wrong_budget = Segmented::from_params(&p, &mut rng).unwrap();
    let mut broken = before.clone();
    broken[before.len() / 2] ^= 1;
    for bytes in [
        before[..before.len() - 1].to_vec(),
        broken,
        wrong_budget.checkpoint_bytes().unwrap(),
        global.checkpoint_bytes().unwrap(),
        other.checkpoint_bytes().unwrap(),
    ] {
        assert!(chain.mc_mut().restore_checkpoint_bytes(&bytes).is_err());
        assert_eq!(chain.mc().checkpoint_bytes().unwrap(), before);
    }
}
