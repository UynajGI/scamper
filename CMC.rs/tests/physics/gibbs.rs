//! Two-box equilibrium and transactional checks with real particle updates.
use cmc_rs::particle::{
    gibbs::{GibbsEnsemble, GibbsTempering},
    LennardJones, OrthorhombicCell, PairPotential, ParticleConfiguration, SimulationCell,
};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

#[derive(Clone, Copy, Debug)]
struct IdealGas;
impl PairPotential for IdealGas {
    fn cutoff_squared(&self) -> f64 {
        1.0
    }
    fn energy(&self, _: u16, _: u16, _: f64) -> f64 {
        0.0
    }
}

fn line(n: usize, length: f64) -> ParticleConfiguration<1> {
    ParticleConfiguration::new(
        (0..n).map(|i| [i as f64 * length / n as f64]).collect(),
        vec![0; n],
        OrthorhombicCell::new([length]).unwrap(),
    )
    .unwrap()
}

fn audit<const D: usize, P: PairPotential>(g: &GibbsEnsemble<D, P>, n: usize, v: f64) {
    let [a, b] = g.boxes();
    assert_eq!(a.len() + b.len(), n);
    let volume = a.configuration().cell().volume() + b.configuration().cell().volume();
    assert!((volume - v).abs() < 1e-12 * v);
    for system in g.boxes() {
        system.validate(g.potential()).unwrap();
    }
}

#[test]
fn ideal_gas_joint_distribution_with_minimum_image_bounds() {
    // N=4, V=10, cutoff=1: in one dimension each length must be >=2.
    // Integrate Binomial(4,x) against uniform x on [0.2,0.8]. Each row
    // gives P(N1=k) and the first two unnormalized truncated Beta moments.
    let mut reference = [[0.0; 3]; 5];
    for i in 0..10000 {
        let x = 0.2 + 0.6 * (i as f64 + 0.5) / 10000.0;
        for (k, row) in reference.iter_mut().enumerate() {
            let p = [1., 4., 6., 4., 1.][k] * x.powi(k as i32) * (1. - x).powi(4 - k as i32);
            for (m, moment) in row.iter_mut().enumerate() {
                *moment += p * x.powi(m as i32) / 10000.;
            }
        }
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(508);
    let mut g = GibbsEnsemble::new([line(0, 5.), line(4, 5.)], IdealGas, 1., 0.4, 1.6).unwrap();
    let mut observed = [[0.; 3]; 5];
    let mut bins = [[0.; 3]; 3];
    for step in 0..61000 {
        let result = g.sweep(&mut rng);
        assert_eq!(result.translations_accepted, 4);
        audit(&g, 4, 10.);
        if step < 1000 {
            continue;
        }
        let a = &g.boxes()[0];
        let x = a.configuration().cell().volume() / 10.;
        let k = a.len();
        let row = &mut observed[k];
        row[0] += 1.;
        row[1] += x;
        row[2] += x * x;
        // Conditional binomial residuals, accounting for variation within bins.
        let bin = &mut bins[if x < 0.4 {
            0
        } else if x < 0.6 {
            1
        } else {
            2
        }];
        let residual = k as f64 - 4. * x;
        bin[0] += 1.;
        bin[1] += residual;
        bin[2] += residual * residual - 4. * x * (1. - x);
    }
    for (k, (obs, expected)) in observed.iter().zip(reference).enumerate() {
        assert!(
            (obs[0] / 60000. - expected[0]).abs() < 0.016,
            "N1={k}: {obs:?} vs {expected:?}"
        );
        for m in 1..=2 {
            assert!(
                (obs[m] / obs[0] - expected[m] / expected[0]).abs() < 0.018,
                "N1={k}, moment {m}: {obs:?} vs {expected:?}"
            );
        }
    }
    for [count, first, second] in bins {
        assert!(count > 15000.);
        assert!((first / count).abs() < 0.065);
        assert!((second / count).abs() < 0.085);
    }
}

#[test]
fn rejected_trials_leave_both_boxes_untouched() {
    let mut g = GibbsEnsemble::new([line(0, 2.), line(1, 2.)], IdealGas, 1., 0.25, 1.).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(51);
    let mut moved = 0;
    for _ in 0..100 {
        let before = format!("{:?}", g.boxes());
        // Both cells are at their minimum admissible length.
        assert!(!g.attempt_volume_exchange(&mut rng));
        assert_eq!(before, format!("{:?}", g.boxes()));
        if g.attempt_transfer(&mut rng) {
            moved += 1;
        } else {
            assert_eq!(before, format!("{:?}", g.boxes()));
        }
        audit(&g, 1, 4.);
    }
    assert!((25..75).contains(&moved));
}

#[test]
fn unequal_volumes_give_the_expected_forward_and_reverse_rates() {
    // With one particle, the only possible move from the small box is
    // accepted whenever that donor is chosen. The reverse pays V_small/V_big.
    let mut g = GibbsEnsemble::new([line(1, 2.), line(0, 6.)], IdealGas, 1., 0.25, 1.).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(54);
    let before = g.boxes()[0].configuration().positions()[0];
    assert_eq!(g.translate(&mut rng), 1);
    assert_ne!(before, g.boxes()[0].configuration().positions()[0]);
    let mut trials = [0.; 2];
    let mut transitions = [0.; 2];
    for _ in 0..20000 {
        let k = g.boxes()[0].len();
        trials[k] += 1.;
        if g.attempt_transfer(&mut rng) {
            transitions[k] += 1.;
            assert_eq!(g.boxes()[0].len(), 1 - k);
        }
        audit(&g, 1, 8.);
    }
    assert!((transitions[1] / trials[1] - 0.5_f64).abs() < 0.035);
    assert!((transitions[0] / trials[0] - 1.0_f64 / 6.).abs() < 0.02);
}

#[test]
fn volume_exchange_balances_forward_and_reverse_log_ratio_windows() {
    // N1=1,N2=0: the density in y is proportional to x^2(1-x).
    // A symmetric log step from y=0 to y=-ln(2) gives a ratio of 16/27.
    // Average over a narrow window to count real transitions in both directions.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(56);
    for (start, target, expected) in [(6., -2_f64.ln(), 16. / 27.), (4., 0., 1.)] {
        let initial = GibbsEnsemble::new(
            [line(1, start), line(0, 12. - start)],
            IdealGas,
            1.,
            0.2,
            1.,
        )
        .unwrap();
        let mut hits = 0;
        for _ in 0..12000 {
            let mut g = initial.clone();
            if g.attempt_volume_exchange(&mut rng) {
                let [a, b] = g.boxes();
                let y =
                    (a.configuration().cell().volume() / b.configuration().cell().volume()).ln();
                if (y - target).abs() < 0.15 {
                    hits += 1;
                }
            }
        }
        // The proposal window occupies 0.3 / 2 of the uniform step range.
        let rate = hits as f64 / (12000. * 0.15);
        assert!((rate - expected).abs() < 0.11, "start={start}, rate={rate}");
    }
}

#[test]
fn repulsive_insertion_does_not_commit_the_deletion() {
    // At most one unit of minimum-image separation is possible. The
    // truncated LJ core with sigma=2 excludes the entire receiving cell.
    let potential =
        LennardJones::with_treatment(2., 1., 1., cmc_rs::particle::CutoffTreatment::Truncated)
            .unwrap();
    let mut g = GibbsEnsemble::new([line(1, 2.), line(1, 2.)], potential, 1., 0.25, 1.).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(55);
    let before = format!("{:?}", g.boxes());
    for _ in 0..32 {
        assert!(!g.attempt_transfer(&mut rng));
        assert_eq!(before, format!("{:?}", g.boxes()));
        audit(&g, 2, 4.);
    }
}

#[test]
fn construction_rejects_mixed_species_and_invalid_scales() {
    let other =
        ParticleConfiguration::new(vec![[0.]], vec![1], OrthorhombicCell::new([3.]).unwrap())
            .unwrap();
    assert!(GibbsEnsemble::new([line(1, 3.), other], IdealGas, 1., 0.2, 0.5).is_err());
    for (beta, dr, dy) in [
        (-1., 0.2, 0.5),
        (f64::NAN, 0.2, 0.5),
        (f64::INFINITY, 0.2, 0.5),
        (1., f64::MAX, 0.5),
        (1., 0.2, f64::MAX),
        (1., 0., 0.5),
        (1., 0.2, f64::NAN),
        (1., 0.2, -0.1),
    ] {
        assert!(GibbsEnsemble::new([line(1, 3.), line(1, 3.)], IdealGas, beta, dr, dy).is_err());
    }
}

#[test]
fn downhill_transfer_survives_large_inverse_temperature() {
    for count in [1, 4] {
        let pair = ParticleConfiguration::new(
            vec![[0.], [0.9]],
            vec![0; 2],
            OrthorhombicCell::new([6.]).unwrap(),
        )
        .unwrap();
        let mut g = GibbsEnsemble::new(
            [pair, line(0, 6.)],
            LennardJones::new(1., 1., 2.5).unwrap(),
            f64::MAX,
            0.2,
            0.4,
        )
        .unwrap();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42101);
        assert!((0..64)
            .any(|_| g
                .attempt_biased_transfer(std::num::NonZeroUsize::new(count).unwrap(), &mut rng)));
        assert_eq!(g.boxes()[0].len(), 1);
        audit(&g, 2, 12.);
    }
}

// Each box energy fits in f64 even when a difference or two-box sum does not.
#[derive(Clone)]
struct Spike(f64);
impl PairPotential for Spike {
    fn cutoff_squared(&self) -> f64 {
        1.
    }
    fn energy(&self, _: u16, _: u16, r2: f64) -> f64 {
        if r2 >= 1. {
            0.
        } else if r2 == 0.25 {
            f64::MAX
        } else {
            self.0
        }
    }
}

fn spike_pair() -> ParticleConfiguration<1> {
    ParticleConfiguration::new(
        vec![[0.], [0.5]],
        vec![0; 2],
        OrthorhombicCell::new([4.]).unwrap(),
    )
    .unwrap()
}

#[test]
fn translations_keep_the_finite_residual_after_a_large_drop() {
    for residual in [1., -f64::MAX] {
        let mut g =
            GibbsEnsemble::new([spike_pair(), line(0, 4.)], Spike(residual), 1., 0.1, 0.1).unwrap();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(50501);
        assert_eq!(g.translate(&mut rng), 2);
        assert_eq!(g.boxes()[0].energy, residual);
        audit(&g, 2, 8.);
    }
}

#[test]
fn deletion_keeps_the_unmoved_pair_energy() {
    let triple = ParticleConfiguration::new(
        vec![[0.], [0.5], [0.25]],
        vec![0; 3],
        OrthorhombicCell::new([4.]).unwrap(),
    )
    .unwrap();
    let initial = GibbsEnsemble::new([triple, line(0, 4.)], Spike(1.), 1., 0.1, 0.1).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(50504);
    let mut drops = 0;
    for _ in 0..128 {
        let mut g = initial.clone();
        if g.attempt_transfer(&mut rng) && g.boxes()[0].energy < f64::MAX {
            assert_eq!(g.boxes()[0].energy, 1.);
            audit(&g, 3, 8.);
            drops += 1;
        }
    }
    assert!(drops > 15);
}

#[test]
fn simultaneous_downhill_volume_changes_do_not_overflow_into_rejection() {
    let mut g = GibbsEnsemble::new(
        [spike_pair(), spike_pair()],
        Spike(0.),
        1. / f64::MAX,
        0.1,
        0.1,
    )
    .unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(50502);
    // The energy gain is 2 in log units, the Jacobian loss < 0.008.
    assert!(g.attempt_volume_exchange(&mut rng));
    assert!(g.boxes().iter().all(|b| b.energy == 0.));
    audit(&g, 4, 8.);
}

#[test]
fn transfer_between_opposite_finite_pair_energies_remains_possible() {
    for k in [1, 4] {
        let g = GibbsEnsemble::new(
            [spike_pair(), line(1, 4.)],
            Spike(-f64::MAX),
            1. / f64::MAX,
            0.1,
            0.1,
        )
        .unwrap();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(50503);
        let mut hits = 0;
        for _ in 0..512 {
            let mut trial = g.clone();
            if trial.attempt_biased_transfer(std::num::NonZeroUsize::new(k).unwrap(), &mut rng)
                && trial.boxes()[1].energy == -f64::MAX
            {
                hits += 1;
                audit(&trial, 3, 8.);
            }
        }
        assert!(hits > 80, "k={k}, hits={hits}");
        audit(&g, 3, 8.);
    }
}

#[derive(Clone, Copy)]
struct Barrier;
impl PairPotential for Barrier {
    fn cutoff_squared(&self) -> f64 {
        1.
    }
    fn energy(&self, _: u16, _: u16, r2: f64) -> f64 {
        if r2 < 1. {
            3_f64.ln()
        } else {
            0.
        }
    }
}
// IID rejection solver for beta=1. A cut and two labelled points on [0,8)
// already supply V1^k V2^(2-k) and the binomial multiplicity. No Gibbs
// proposals, particle geometry, potential or energy caches enter this sampler.
fn exact_barrier_draw(rng: &mut Xoshiro256PlusPlus) -> [f64; 4] {
    loop {
        let cut = rng.random_range(2.0_f64..6.0);
        let a = rng.random_range(0.0_f64..8.0);
        let b = rng.random_range(0.0_f64..8.0);
        let k = usize::from(a < cut) + usize::from(b < cut);
        let length = if k == 2 { cut } else { 8. - cut };
        let d = (a - b).abs();
        let close = k != 1 && d.min(length - d) < 1.;
        if close && rng.random_range(0..3) != 0 {
            continue;
        }
        let t = (cut - 4.) / 2.;
        return [
            usize::from(close) as f64,
            usize::from(k == 1) as f64,
            t * t,
            t * (k as f64 - 1.),
        ];
    }
}

#[test]
fn barrier_gibbs_matches_iid_and_integrals_from_each_sector() {
    // Fixed before sampling. Uniform cut gives constant Z=64-16*(2/3).
    // Close mass 16/3, mean split mass 88/3, t uniform on [-1,1],
    // E[N1-1 | t] = ((L^2-4L/3) - (R^2-4R/3))/Z = t/2.
    const EXACT: [f64; 4] = [0.1, 0.55, 1. / 3., 1. / 6.];
    const IID: usize = 200_000;
    const BURN: usize = 2_000;
    const KEEP: usize = 100_000;
    const LIMIT: [f64; 4] = [0.008, 0.012, 0.012, 0.012];
    let mut oracle = Xoshiro256PlusPlus::seed_from_u64(50510);
    let mut reference = [0.; 4];
    for _ in 0..IID {
        for (sum, value) in reference.iter_mut().zip(exact_barrier_draw(&mut oracle)) {
            *sum += value;
        }
    }
    for i in 0..4 {
        reference[i] /= IID as f64;
        assert!((reference[i] - EXACT[i]).abs() < 0.006, "iid={reference:?}");
    }
    for (seed, initial) in [
        (50511, [line(0, 5.5), line(2, 2.5)]),
        (50512, [line(1, 4.), line(1, 4.)]),
        (50513, [spike_pair(), line(0, 4.)]),
    ] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut g = GibbsEnsemble::new(initial, Barrier, 1., 1.5, 1.6).unwrap();
        let mut visits = [[0usize; 2]; 3];
        let mut sums = [0.; 4];
        for step in 0..BURN + KEEP {
            g.translate(&mut rng);
            g.attempt_biased_transfer(std::num::NonZeroUsize::new(4).unwrap(), &mut rng);
            g.attempt_volume_exchange(&mut rng);
            if step % 100 == 0 {
                audit(&g, 2, 8.);
            }
            if step < BURN {
                continue;
            }
            let [a, b] = g.boxes();
            let k = a.len();
            let t = (a.configuration().cell().volume() - 4.) / 2.;
            visits[k][usize::from(t > 0.)] += 1;
            sums[0] += (a.energy + b.energy) / 3_f64.ln();
            sums[1] += usize::from(k == 1) as f64;
            sums[2] += t * t;
            sums[3] += t * (k as f64 - 1.);
        }
        assert!(
            visits.iter().flatten().all(|&n| n > 1000),
            "seed={seed} {visits:?}"
        );
        for i in 0..4 {
            let mean = sums[i] / KEEP as f64;
            for target in [EXACT[i], reference[i]] {
                assert!(
                    (mean - target).abs() < LIMIT[i],
                    "seed={seed} obs={i} {mean} vs {target}"
                );
            }
        }
    }
}

#[test]
fn translations_alone_have_the_two_step_barrier_rates() {
    // Half-width L/2 refreshes separation uniformly. One proposal has
    // free->close probability 1/6, close->free 1/2. Each call makes two.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(50514);
    let mut g = GibbsEnsemble::new([line(2, 4.), line(0, 4.)], Barrier, 1., 2., 1.).unwrap();
    let mut visits = [0usize; 2];
    let mut flips = [0usize; 2];
    for _ in 0..100_000 {
        let old = g.boxes()[0].energy > 0.5;
        g.translate(&mut rng);
        visits[usize::from(old)] += 1;
        flips[usize::from(old)] += usize::from(old != (g.boxes()[0].energy > 0.5));
    }
    for (i, expected) in [2. / 9., 2. / 3.].into_iter().enumerate() {
        let rate = flips[i] as f64 / visits[i] as f64;
        assert!((rate - expected).abs() < 0.012, "sector={i}, rate={rate}");
    }
    audit(&g, 2, 8.);
}

#[test]
fn tempering_requires_a_strict_cold_to_hot_ladder() {
    let g = GibbsEnsemble::new([line(1, 4.), line(1, 4.)], IdealGas, 1., 0.2, 0.4).unwrap();
    for ladder in [
        &[][..],
        &[1.],
        &[0., 1.],
        &[2., 1., 1.],
        &[1., -0.1],
        &[f64::INFINITY, 0.],
        &[1., f64::NAN],
    ] {
        assert!(GibbsTempering::new(g.clone(), ladder).is_err());
    }
}

#[test]
fn ideal_tempering_tracks_physical_walkers_and_complete_round_trips() {
    let g = GibbsEnsemble::new([line(3, 4.), line(1, 6.)], IdealGas, 1., 0.2, 0.4).unwrap();
    let betas = [f64::MAX, 2., 1., 0.];
    let mut ladder = GibbsTempering::new(g.clone(), &betas).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(413);
    let mut control = rng.clone();
    let trials = std::num::NonZeroUsize::new(3).unwrap();
    let mut walkers = [g.clone(), g.clone(), g.clone(), g];
    assert_eq!(ladder.walker_ids(), &[0, 1, 2, 3]);
    for step in 1..=8 {
        for &id in ladder.walker_ids() {
            let walker = &mut walkers[id];
            walker.translate(&mut control);
            for _ in 0..2 {
                walker.attempt_biased_transfer(trials, &mut control);
            }
            walker.attempt_volume_exchange(&mut control);
        }
        ladder.sweep(2, trials, &mut rng);
        if step == 1 {
            assert_eq!(ladder.walker_ids(), &[1, 0, 3, 2]);
        }
        if step == 2 {
            assert_eq!(ladder.walker_ids(), &[1, 3, 0, 2]);
        }
        if step < 7 {
            assert_eq!(ladder.round_trips(), &[0; 4]);
        }
        for ((replica, &id), beta) in ladder.replicas().iter().zip(ladder.walker_ids()).zip(betas) {
            audit(replica, 4, 10.);
            for (a, b) in replica.boxes().iter().zip(walkers[id].boxes()) {
                assert_eq!(a.beta, beta);
                assert_eq!(a.configuration().positions(), b.configuration().positions());
                assert_eq!(a.configuration().cell(), b.configuration().cell());
            }
        }
    }
    assert_eq!(ladder.exchanges(), &[(4, 4); 3]);
    assert_eq!(ladder.round_trips(), &[1, 0, 0, 0]);
    ladder.sweep(0, trials, &mut rng);
    assert_eq!(ladder.round_trips(), &[1, 1, 0, 0]);
}

#[test]
fn tempered_barrier_matches_integrated_gibbs_weights_and_exchange_rate() {
    // Average over L uniform on [2,6]. The labelled configuration measure
    // is 8², close pairs occupy 2L + 2(8-L), and split pairs 2L(8-L).
    let g = GibbsEnsemble::new([line(1, 4.), line(1, 4.)], Barrier, 1., 1.5, 1.6).unwrap();
    let mut ladder = GibbsTempering::new(g, &[2., 0.]).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42102);
    let mut close = [0; 2];
    let mut split = [0; 2];
    let trials = std::num::NonZeroUsize::new(3).unwrap();
    const SAMPLES: u64 = 40_000;
    for step in 0..SAMPLES {
        ladder.sweep(2, trials, &mut rng);
        for (i, replica) in ladder.replicas().iter().enumerate() {
            if step % 100 == 0 {
                audit(replica, 2, 8.);
            }
            close[i] += usize::from(replica.boxes().iter().any(|s| s.energy > 0.5));
            split[i] += usize::from(replica.boxes()[0].len() == 1);
        }
    }
    let check = |count: u64, expected: f64| {
        let observed = count as f64 / SAMPLES as f64;
        assert!(
            (observed - expected).abs() < 0.012,
            "{observed} vs {expected}"
        );
    };
    for (i, weight) in [1. / 9., 1.].into_iter().enumerate() {
        let z = 48. + 16. * weight;
        check(close[i] as u64, 16. * weight / z);
        check(split[i] as u64, (88. / 3.) / z);
    }
    let (attempts, accepted) = ladder.exchanges()[0];
    assert_eq!(attempts, SAMPLES);
    // Only a cold free pair and hot close pair can reject, with probability 8/9.
    check(accepted, 1. - (27. / 28.) * 0.25 * (8. / 9.));
}

#[test]
fn biased_insertion_respects_two_particle_square_barrier_balance() {
    // Each box has length 4. Half of the pair separations cost ln(3).
    let mut g = GibbsEnsemble::new([line(1, 4.), line(1, 4.)], Barrier, 1., 0.2, 0.4).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42001);
    let mut visits = [0_usize; 2];
    let mut moves = [0_usize; 2];
    let mut close = 0;
    for _ in 0..100_000 {
        let together = usize::from(g.boxes()[0].len() != 1);
        visits[together] += 1;
        close += usize::from(g.boxes().iter().any(|s| s.energy > 0.5));
        moves[together] += usize::from(
            g.attempt_biased_transfer(std::num::NonZeroUsize::new(4).unwrap(), &mut rng),
        );
        audit(&g, 2, 8.);
    }
    for (measured, exact) in [
        (visits[1] as f64 / 100_000., 0.4),
        (close as f64 / visits[1] as f64, 0.25),
        (moves[0] as f64 / visits[0] as f64, 1. / 3.),
        (moves[1] as f64 / visits[1] as f64, 0.5),
    ] {
        assert!((measured - exact).abs() < 0.012, "{measured} vs {exact}");
    }
}

#[test]
fn randomized_box_observations_preserve_the_physical_trajectory() {
    let mut chain =
        GibbsEnsemble::new([line(3, 4.), line(1, 6.)], IdealGas, 1., 0.25, 0.3).unwrap();
    let mut physical = Xoshiro256PlusPlus::seed_from_u64(43);
    let mut reference = physical.clone();
    let mut labels = physical.clone();
    labels.jump();
    let mut control = chain.clone();
    let mut counts = [0usize; 2];
    for _ in 0..8192 {
        assert_eq!(chain.sweep(&mut physical), control.sweep(&mut reference));
        let [first, second] = chain.randomized_boxes(&mut labels);
        let i = usize::from(std::ptr::eq(first, &chain.boxes()[1]));
        assert!(std::ptr::eq(first, &chain.boxes()[i]));
        assert!(std::ptr::eq(second, &chain.boxes()[1 - i]));
        counts[i] += 1;
        for (a, b) in chain.boxes().iter().zip(control.boxes()) {
            assert_eq!(a.configuration().positions(), b.configuration().positions());
            assert_eq!(a.configuration().cell(), b.configuration().cell());
        }
    }
    assert!(counts[0].abs_diff(4096) < 230, "{counts:?}");
}

#[test]
fn lj_sweeps_are_replayable_and_preserve_caches() {
    let make = || {
        ParticleConfiguration::new(
            vec![[1., 1., 1.], [2.1, 1., 1.], [3.3, 1., 1.]],
            vec![0; 3],
            OrthorhombicCell::new([6.; 3]).unwrap(),
        )
        .unwrap()
    };
    let new = || {
        GibbsEnsemble::new(
            [make(), make()],
            LennardJones::new(1., 1., 2.5).unwrap(),
            1.,
            0.3,
            0.45,
        )
        .unwrap()
    };
    let (mut g, mut replay) = (new(), new());
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(53);
    let mut other = rng.clone();
    let mut successes = [0; 3];
    for _ in 0..256 {
        let r = g.sweep(&mut rng);
        assert_eq!(r, replay.sweep(&mut other));
        for (a, b) in g.boxes().iter().zip(replay.boxes()) {
            assert_eq!(a.configuration().positions(), b.configuration().positions());
            assert_eq!(a.configuration().cell(), b.configuration().cell());
            assert_eq!(a.energy, b.energy);
        }
        successes[0] += r.translations_accepted;
        successes[1] += usize::from(r.transfer_accepted);
        successes[2] += usize::from(r.volume_accepted);
        audit(&g, 6, 432.);
    }
    assert!(successes.iter().all(|&count| count > 0));
    assert!(successes[1] < 256 && successes[2] < 256);
}
