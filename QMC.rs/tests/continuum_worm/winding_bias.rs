use super::{close, gas, params, FromParams, RunConfig, SeedableRng, Xoshiro256PlusPlus};
use carlo_rs::{Run, RunId, TaskId};
use qmc_rs::lattice::pimc::continuum::{WindingBiased, WindingSums};

#[test]
fn invalid_bias_and_empty_weights() {
    let mut p = params();
    p.set("burn_in", 1);
    assert!(WindingBiased::validate_params(&p).is_err());
    let mut r = Xoshiro256PlusPlus::seed_from_u64(344);
    let initial = r.clone();
    for b in [-1., f64::NAN, f64::INFINITY, 1000.] {
        assert!(WindingBiased::from_topology(gas(), vec![0, 1], false, 1, b, &mut r).is_err());
        assert_eq!(initial, r);
    }
    let mut s = WindingBiased::from_topology(gas(), vec![0, 1], false, 1, 0., &mut r).unwrap();
    for _ in 0..100 {
        s.step(&mut r);
        assert!(s.measurement().is_none());
    }
    assert_eq!(WindingSums::default().superfluid_fraction(), None);
}

#[test]
fn interacting_two_particle_response() {
    let mut r = Xoshiro256PlusPlus::seed_from_u64(344);
    let mut m = gas();
    m.spring = 2.;
    let mut s = WindingBiased::from_topology(m, vec![0, 1], false, 5000, 1., &mut r).unwrap();
    let mut totals = WindingSums::default();
    let mut visits = [0; 2];
    for i in 0..205000 {
        s.step(&mut r);
        if i < 5000 {
            assert!(s.measurement().is_none());
            continue;
        }
        let v = s.measurement().unwrap();
        assert_eq!(v.weight, v.closed + v.open);
        if v.closed > 0. {
            visits[v.permutation()[0]] += 1;
        }
        totals.record(&v);
    }
    assert!(visits.iter().all(|&n| n > 1000));
    close(totals.superfluid_fraction().unwrap(), 0.31317255, 0.04);
}

type Chain = Run<WindingBiased, Xoshiro256PlusPlus>;
fn setup() -> (super::Params, RunConfig, Chain) {
    let mut p = params();
    p.set("burn_in", 2000);
    p.set("winding_log_bias", 1.);
    p.set("spring", 2.);
    let cfg = RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: 10000,
        binsize: 1,
        base_seed: 218,
        ..Default::default()
    };
    let s = Chain::new(&p, TaskId::new(0), RunId::new(0), &cfg, 218).unwrap();
    (p, cfg, s)
}
#[test]
fn synchronized_carlo_ratios() {
    let (_, _, mut s) = setup();
    s.run(2000);
    assert!(s.mc().measurement().is_none());
    for key in s.context().finalize_measurements().keys() {
        assert!(
            matches!(key.as_str(), "_ll_sweep_time" | "_ll_measure_time"),
            "{key}"
        );
    }
    let mut sums = WindingSums::default();
    for _ in 0..3000 {
        s.step();
        sums.record(&s.mc().measurement().unwrap());
    }
    let a = s.context().finalize_measurements();
    assert!(!a.contains_key("WormClosed"));
    close(
        a["WBWeight"].mean,
        a["WBClosed"].mean + a["WBOpen"].mean,
        1e-12,
    );
    close(
        a["WBSuperfluidZ"].mean / a["WBClosed"].mean,
        sums.superfluid_fraction().unwrap(),
        1e-12,
    );
}
#[cfg(feature = "hdf5")]
#[test]
fn atomic_restore_and_rng() {
    use carlo_rs::MonteCarlo;
    use qmc_rs::lattice::pimc::continuum::Segmented;
    let (mut p, cfg, mut s) = setup();
    s.run(2500);
    let bytes = s.mc().checkpoint_bytes().unwrap();
    let mut bad = bytes.clone();
    bad[10] ^= 1;
    let mut r = Xoshiro256PlusPlus::seed_from_u64(1);
    let mut old = Segmented::from_params(&p, &mut r).unwrap();
    assert!(old.restore_checkpoint_bytes(&bytes).is_err());
    for payload in [bad, old.checkpoint_bytes().unwrap(), vec![]] {
        assert!(s.mc_mut().restore_checkpoint_bytes(&payload).is_err());
        assert_eq!(s.mc().checkpoint_bytes().unwrap(), bytes);
    }
    let file = std::env::temp_dir().join(format!("qmc-wb-{}.h5", std::process::id()));
    s.write_checkpoint(&file).unwrap();
    let mut t = Chain::read_checkpoint(&file, &p, &cfg, 218)
        .unwrap()
        .unwrap();
    std::fs::remove_file(file).unwrap();
    for _ in 0..256 {
        s.step();
        t.step();
        assert_eq!(s.context().rng, t.context().rng);
        assert_eq!(
            s.mc().checkpoint_bytes().unwrap(),
            t.mc().checkpoint_bytes().unwrap()
        );
    }
    p.set("winding_log_bias", 2.);
    let mut wrong = WindingBiased::from_params(&p, &mut r).unwrap();
    assert!(wrong.restore_checkpoint_bytes(&bytes).is_err());
}
