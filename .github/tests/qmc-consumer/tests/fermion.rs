use carlo_rs::{Context, Run, RunConfig, RunId, TaskId};
use qmc_rs::fermion::fft::{
    CoupledWorldlineSampler, FieldUpdate, FourierKernel, MomentumGrid, RingRun, C64,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn config() -> RunConfig {
    RunConfig {
        thermalization_sweeps: 4,
        measurement_sweeps: 16,
        binsize: 4,
        base_seed: 913,
        ..Default::default()
    }
}

fn ring(seed: u64, interaction: f64) -> RingRun {
    let kernel = FourierKernel::new(
        MomentumGrid::chain(6).unwrap(),
        1.0,
        0.0,
        interaction,
        0.25,
        8,
    )
    .unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler =
        CoupledWorldlineSampler::new(kernel, 3, FieldUpdate::Gibbs, &mut rng).unwrap();
    sampler.set_block_links(Some(4)).unwrap();
    RingRun::new(sampler).unwrap()
}

fn run(c: &RunConfig) -> Run<RingRun, Xoshiro256PlusPlus> {
    let rng = Xoshiro256PlusPlus::seed_from_u64(c.base_seed);
    Run::from_parts(
        Context::new_with_binsize(rng, c.thermalization_sweeps, c.binsize),
        ring(901, 1.0),
        TaskId::new(0),
        RunId::new(0),
        c.clone(),
    )
}

#[test]
fn signed_spin_structure_matches_measured_sweeps() {
    let c = config();
    let mut run = run(&c);
    run.try_run(c.thermalization_sweeps).unwrap();
    let mut sum = C64::default();
    for _ in 0..c.measurement_sweeps {
        run.try_step().unwrap();
        let sampler = run.mc().sampler();
        let phase = sampler.configuration_weight().signed_phase();
        sum += phase.scale(sampler.spin_structure_factor_z(3).unwrap());
    }
    let results = run.finalize(c.base_seed);
    let szz = results.get_complex("fft_signed_szz").unwrap();
    assert_eq!((szz.re.n_bins, szz.im.n_bins), (4, 4));
    let mean = C64::new(szz.re.mean, szz.im.mean);
    assert!((mean - sum.scale(1.0 / c.measurement_sweeps as f64)).abs() < 1e-13);
}

#[cfg(feature = "hdf5")]
#[test]
fn checkpoint_restores_partial_bin_and_rng() {
    let c = config();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ring.h5");
    let split = c.thermalization_sweeps + 7;
    let mut first = run(&c);
    first.try_run(split).unwrap();
    first.write_checkpoint(&path).unwrap();
    drop(first);
    assert!(Run::resume_from_parts(&path, ring(902, 2.0), &c).is_err());
    let mut resumed = Run::resume_from_parts(&path, ring(902, 1.0), &c)
        .unwrap()
        .unwrap();
    assert_eq!(resumed.sweep_count(), split);
    let mut full = run(&c);
    full.try_run(split).unwrap();
    for _ in split..c.thermalization_sweeps + c.measurement_sweeps {
        full.try_step().unwrap();
        resumed.try_step().unwrap();
        assert_eq!(
            full.mc().sampler().fields(),
            resumed.mc().sampler().fields()
        );
    }
    let expected = full.finalize(c.base_seed);
    let actual = resumed.finalize(c.base_seed);
    for key in ["fft_phase", "fft_signed_step", "fft_signed_szz"] {
        let a = actual.get_complex(key).unwrap();
        let b = expected.get_complex(key).unwrap();
        for (x, y) in [(&a.re, &b.re), (&a.im, &b.im)] {
            assert_eq!(x.n_bins, 4);
            assert_eq!(x.mean, y.mean);
            assert_eq!(x.stderr, y.stderr);
        }
    }
}
