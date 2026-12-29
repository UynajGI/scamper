use super::{AfqmcSampler, AfqmcWindows, Context, HubbardModel, SeedableRng, Stream};
use carlo_rs::{MonteCarlo, RunPhase};
use qmc_rs::fermion::afqmc::PairedEstimate;

fn model() -> HubbardModel {
    super::model(0.)
}

#[test]
fn rotations_require_a_divisor_before_sampling() {
    let before = Stream::seed_from_u64(731004);
    for rotations in [0, 3, 9] {
        let mut rng = before.clone();
        assert!(AfqmcSampler::paired_projection_with_rotations(
            model(),
            8,
            0.5,
            2,
            &[3],
            rotations,
            &mut rng
        )
        .is_err());
        assert_eq!(rng, before);
    }
}

#[test]
fn rotations_require_fresh_spin_force_windows() {
    let make = || super::adapter("spin_force");
    for mode in ["spin_growth", "independent", "norm", "growth_guided"] {
        assert!(super::adapter(mode).with_pair_rotations(1).is_err());
    }
    for count in [0, 3, 33] {
        assert!(make().with_pair_rotations(count).is_err());
    }
    assert!(make().with_pair_rotations(32).is_ok());
    for count in [1, 2, 4] {
        assert!(make()
            .with_pair_rotations(2)
            .unwrap()
            .with_pair_rotations(count)
            .is_err());
    }
    for phase in [RunPhase::Thermalization, RunPhase::Measurement] {
        let mut ctx = Context::new_with_binsize(Stream::seed_from_u64(42), 1, 1);
        ctx.enter_phase(phase);
        let mut started = make();
        started.sweep(&mut ctx);
        started.status().unwrap();
        assert!(started.with_pair_rotations(2).is_err());
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn rotation_checkpoints_distinguish_counts_and_preserve_one() {
    let make = |count| {
        super::adapter("spin_force")
            .with_pair_rotations(count)
            .unwrap()
    };
    let legacy = super::adapter("spin_force").checkpoint_bytes().unwrap();
    assert_eq!(make(1).checkpoint_bytes().unwrap(), legacy);
    for count in [1, 2, 16] {
        let mut target = make(count);
        let before = target.checkpoint_bytes().unwrap();
        for other in [1, 2, 16] {
            if count != other {
                assert!(target
                    .restore_checkpoint_bytes(&make(other).checkpoint_bytes().unwrap())
                    .is_err());
                assert_eq!(target.checkpoint_bytes().unwrap(), before);
            }
        }
    }
}

#[test]
fn paired_growth_preserves_windows_and_rng() {
    let mut rng = Stream::seed_from_u64(731001);
    let mut old = rng.clone();
    let times = [0, 3, 8, 12];
    let plain = AfqmcSampler::paired_projection(model(), 32, 0.5, 3, &times, &mut old).unwrap();
    let tracked =
        AfqmcSampler::paired_projection_with_growth(model(), 32, 0.5, 3, &times, &mut rng).unwrap();
    assert_eq!(old, rng);
    assert_eq!(tracked.len(), times.len());
    assert_eq!(tracked[0].1[0], 0.);
    let bits = |x: PairedEstimate| {
        [
            x.energy,
            x.double_occupancy,
            x.mean_overlap,
            x.small_fraction,
            x.small_contribution,
        ]
        .map(f64::to_bits)
    };
    for (x, (y, logs)) in plain.into_iter().zip(tracked) {
        assert_eq!(bits(x), bits(y));
        assert!(logs.into_iter().all(f64::is_finite));
    }
}

#[test]
fn spin_force_one_slice_pays_uniform_over_proposal() {
    use rand::RngExt;
    // t=4, h=3 gives occupied vectors (1,2) and (2,1) divided by sqrt(5).
    let m = HubbardModel::new(
        super::CsrGraph::chain(2, false).unwrap(),
        4.,
        2.,
        0.,
        0.2,
        2,
    )
    .unwrap();
    let p = (1. - 0.6 * m.lambda().tanh()) / 2.;
    let mut seen = [false; 4];
    for seed in 0..64 {
        let mut rng = Stream::seed_from_u64(seed);
        let mut draws = rng.clone();
        let plus = [draws.random::<f64>() < p, draws.random::<f64>() < 1. - p];
        seen[2 * usize::from(plus[0]) + usize::from(plus[1])] = true;
        let fields = plus.map(|yes| if yes { 1 } else { -1 });
        let probability = (if plus[0] { p } else { 1. - p }) * (if plus[1] { 1. - p } else { p });
        let norm = |spin, a: f64, b: f64| {
            let s = m.slice_matrix(spin, 0, &fields);
            (s[(0, 0)] * a + s[(0, 1)] * b).hypot(s[(1, 0)] * a + s[(1, 1)] * b)
        };
        let expected = norm(1., 1., 2.) * norm(-1., 2., 1.) / 5. * 0.25 / probability;
        let row =
            AfqmcSampler::paired_projection_with_force_bias(m.clone(), 1, 3., 0, &[1], &mut rng)
                .unwrap()[0];
        assert!((row.1[0] - expected.ln()).abs() < 1e-12);
        assert_eq!(row.1[1], 0.);
    }
    assert!(seen.into_iter().all(|x| x));
}

#[test]
fn spin_force_requires_fresh_paired_growth_and_valid_probabilities() {
    let make = || AfqmcWindows::independent_with_growth(model(), 4, 0.5, 2).unwrap();
    for mode in ["independent", "norm", "growth_guided"] {
        assert!(super::adapter(mode).with_spin_force_bias().is_err());
    }
    assert!(make()
        .with_spin_force_bias()
        .unwrap()
        .with_spin_force_bias()
        .is_err());
    let mut ctx = Context::new_with_binsize(Stream::seed_from_u64(42), 1, 1);
    ctx.enter_phase(RunPhase::Thermalization);
    let mut started = make();
    started.sweep(&mut ctx);
    assert!(started.with_spin_force_bias().is_err());
    // Localized spins, with tanh(lambda) rounded to one or infinite lambda.
    for u in [100., 2000.] {
        let m =
            HubbardModel::new(super::CsrGraph::chain(2, false).unwrap(), 0., u, 0., 2., 2).unwrap();
        let before = ctx.rng.clone();
        assert!(AfqmcSampler::paired_projection_with_force_bias(
            m.clone(),
            1,
            1.,
            0,
            &[1],
            &mut ctx.rng
        )
        .is_err());
        let mut mc = AfqmcWindows::independent_with_growth(m, 1, 1., 1)
            .unwrap()
            .with_spin_force_bias()
            .unwrap();
        mc.sweep(&mut ctx);
        assert!(mc.status().is_err());
        assert_eq!(ctx.rng, before);
        #[cfg(feature = "hdf5")]
        assert!(mc.checkpoint_bytes().is_err());
    }
}

#[test]
fn spin_force_windows_match_both_growth_logs_and_stream() {
    for rotations in [1, 4, 16] {
        check_spin_windows(rotations);
    }
}

fn check_spin_windows(rotations: usize) {
    let mut rng = Stream::seed_from_u64(731001);
    let mut control = rng.clone();
    let mut ctx = Context::new_with_binsize(rng.clone(), 5, 1);
    let mut mc = AfqmcWindows::independent_with_growth(model(), 16, 0.5, 3)
        .unwrap()
        .with_spin_force_bias()
        .unwrap()
        .with_pair_rotations(rotations)
        .unwrap();
    let times = [5, 8, 11];
    let legacy =
        AfqmcSampler::paired_projection_with_force_bias(model(), 16, 0.5, 3, &times, &mut control)
            .unwrap();
    let rows = AfqmcSampler::paired_projection_with_rotations(
        model(),
        16,
        0.5,
        3,
        &times,
        rotations,
        &mut rng,
    )
    .unwrap();
    assert_eq!(control, rng);
    assert_eq!(rows.len(), times.len());
    let bits = |x: PairedEstimate| {
        [
            x.energy,
            x.double_occupancy,
            x.mean_overlap,
            x.small_fraction,
            x.small_contribution,
        ]
        .map(f64::to_bits)
    };
    for ((x, logs), (old, old_logs)) in rows.iter().zip(&legacy) {
        assert_eq!(logs.map(f64::to_bits), old_logs.map(f64::to_bits));
        if rotations == 1 {
            assert_eq!(bits(*x), bits(*old));
        }
    }
    if rotations > 1 {
        assert!(rows
            .iter()
            .zip(&legacy)
            .any(|(x, y)| x.0.mean_overlap != y.0.mean_overlap));
    }
    ctx.enter_phase(RunPhase::Thermalization);
    for _ in 0..5 {
        mc.sweep(&mut ctx);
    }
    ctx.enter_phase(RunPhase::Measurement);
    for (i, (x, [ket, bra])) in rows.into_iter().enumerate() {
        mc.sweep(&mut ctx);
        mc.status().unwrap();
        mc.measure(&mut ctx);
        let data = ctx.measurements().observables();
        assert_eq!(data["AfqmcIndependentEnergy"].bins()[i][0], 4. * x.energy);
        assert_eq!(
            data["AfqmcIndependentDoubleOccupancy"].bins()[i][0],
            x.double_occupancy
        );
        assert_eq!(data["AfqmcIndependentOverlap"].bins()[i][0], x.mean_overlap);
        assert_eq!(data["AfqmcIndependentLogGrowth"].bins()[i][0], ket + bra);
    }
    // Carlo has also advanced the ket to the next boundary.
    use rand::RngExt;
    for _ in 0..3 * (16 * 4 + 1) {
        let _ = rng.random::<f64>();
    }
    assert_eq!(ctx.rng, rng);
}

fn sample(energy: f64, overlap: f64) -> PairedEstimate {
    PairedEstimate {
        energy,
        double_occupancy: -energy,
        mean_overlap: overlap,
        small_fraction: 0.,
        small_contribution: 0.,
    }
}

#[test]
fn paired_growth_rejects_unresolved_window() {
    let mut chains = [[(sample(1., 1.), [0.; 2]); 2]; 24];
    chains[0][1].1[1] = 6.;
    let error = PairedEstimate::growth_replicas(&chains).unwrap_err();
    assert!(
        error.contains("denominator") && error.contains("window 2"),
        "{error}"
    );
    chains[0][1].1[1] = f64::NAN;
    assert!(PairedEstimate::growth_replicas(&chains).is_err());
    chains[0][1] = (sample(1., 0.), [0.; 2]);
    assert!(PairedEstimate::growth_replicas(&chains).is_err());
}

#[test]
fn paired_growth_normalizes_before_whole_chain_jackknife() {
    let log_two = 2_f64.ln();
    let chains = [
        [
            (sample(1., 0.5), [1000., log_two]),
            (sample(4., 1.), [-1000., 0.]),
        ],
        [
            (sample(3., 1.), [1000. + 1.5_f64.ln(), 0.]),
            (sample(2., 1.), [-1000., 0.]),
        ],
    ];
    let report = PairedEstimate::growth_replicas(&chains).unwrap();
    // Both leave-one-out means are 2.5. The full ratio is (11/5 + 3)/2.
    let expected = 2. * (11. / 5. + 3.) / 2. - 2.5;
    assert!((report.mean[0] - expected).abs() < 1e-12);
    assert!((report.mean[2] + expected).abs() < 1e-12);
    assert!(report.stderr[0] < 1e-12);
    assert!((report.min_effective_replicas - 25. / 13.).abs() < 1e-12);
    assert!((report.max_share - 0.6).abs() < 1e-12);
}

#[test]
fn paired_carlo_growth_matches_independent_projection() {
    let mut rng = Stream::seed_from_u64(731002);
    let mut ctx = Context::new_with_binsize(rng.clone(), 5, 1);
    let mut old_ctx = Context::new_with_binsize(rng.clone(), 5, 1);
    let mut mc = AfqmcWindows::independent_with_growth(model(), 32, 0.5, 3).unwrap();
    let mut old = AfqmcWindows::independent(model(), 32, 0.5, 3).unwrap();
    let rows =
        AfqmcSampler::paired_projection_with_growth(model(), 32, 0.5, 3, &[5, 8, 11], &mut rng)
            .unwrap();
    for (phase, count) in [(RunPhase::Thermalization, 5), (RunPhase::Measurement, 3)] {
        ctx.enter_phase(phase);
        old_ctx.enter_phase(phase);
        for _ in 0..count {
            mc.sweep(&mut ctx);
            old.sweep(&mut old_ctx);
            mc.status().unwrap();
            old.status().unwrap();
            assert_eq!(ctx.rng, old_ctx.rng);
            if phase == RunPhase::Measurement {
                mc.measure(&mut ctx);
                old.measure(&mut old_ctx);
            }
        }
    }
    let data = ctx.measurements().observables();
    for (name, obs) in old_ctx.measurements().observables() {
        assert_eq!(data[name].bins(), obs.bins());
    }
    for (i, (x, [ket, bra])) in rows.into_iter().enumerate() {
        assert_eq!(data["AfqmcIndependentEnergy"].bins()[i][0], 4. * x.energy);
        assert_eq!(
            data["AfqmcIndependentDoubleOccupancy"].bins()[i][0],
            x.double_occupancy
        );
        assert_eq!(data["AfqmcIndependentOverlap"].bins()[i][0], x.mean_overlap);
        assert_eq!(data["AfqmcIndependentLogGrowth"].bins()[i][0], ket + bra);
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn paired_growth_resume_is_exact_and_mode_specific() {
    let make = || AfqmcWindows::independent_with_growth(model(), 32, 0.5, 3).unwrap();
    let mut mc = make();
    let mut plain = AfqmcWindows::independent(model(), 32, 0.5, 3).unwrap();
    let mut ctx = Context::new_with_binsize(Stream::seed_from_u64(731003), 0, 1);
    ctx.enter_phase(RunPhase::Measurement);
    mc.sweep(&mut ctx);
    let bytes = mc.checkpoint_bytes().unwrap();
    assert!(plain.restore_checkpoint_bytes(&bytes).is_err());
    let mut restored = make();
    assert!(restored
        .restore_checkpoint_bytes(&plain.checkpoint_bytes().unwrap())
        .is_err());
    restored.restore_checkpoint_bytes(&bytes).unwrap();
    assert_eq!(restored.checkpoint_bytes().unwrap(), bytes);
    let mut next = Context::new_with_binsize(ctx.rng.clone(), 0, 1);
    next.enter_phase(RunPhase::Measurement);
    mc.sweep(&mut ctx);
    restored.sweep(&mut next);
    assert_eq!(ctx.rng, next.rng);
    assert_eq!(
        mc.checkpoint_bytes().unwrap(),
        restored.checkpoint_bytes().unwrap()
    );
}
