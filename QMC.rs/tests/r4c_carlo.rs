use carlo_rs::{FromParams, Params, RayonBackend, Results, RunConfig, Scheduler};
use qmc_rs::diagrammatic::{mc::SkeletonIntegral, skeleton::SkeletonSampler};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::time::Instant;

fn params(order: usize) -> Params {
    let mut p = Params::new();
    p.set("order", order);
    p
}

fn config(seed: u64) -> RunConfig {
    RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: 131072,
        binsize: 256,
        base_seed: seed,
        ..Default::default()
    }
}

#[test]
fn crossed_integral_output() {
    assert!(SkeletonIntegral::validate_params(&params(7)).is_err());
    for seed in [110, 210, 310, 410] {
        let start = Instant::now();
        let results = Scheduler::new(RayonBackend::new(1), config(seed))
            .run_one::<SkeletonIntegral>(&params(2));
        let elapsed = start.elapsed();
        let json = results.to_json().unwrap();
        let output = Results::from_json(&json).unwrap();
        assert_eq!(output.get("SkeletonOrder").unwrap().mean, 2.);
        let e = output.get("SkeletonIntegral").unwrap();
        let z = (e.mean - 1. / 3.) / e.stderr;
        println!(
            "seed={seed} mean={} se={} z={z:.3} {elapsed:?}",
            e.mean, e.stderr
        );
        assert!((0.0008..0.0015).contains(&e.stderr) && z.abs() < 4.);
    }
}

#[test]
fn joint_measure() {
    let sampler = SkeletonSampler::new(3).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026);
    // Four skeletons. The second moment of each uniform transfer is 1/3.
    let mut total = nalgebra::Complex::new(0., 0.);
    for _ in 0..65536 {
        total += sampler.draw(&mut rng, |_, x| {
            nalgebra::Complex::new(x[0] * x[0] + x[1] * x[1], x[2])
        });
    }
    assert!((total / 65536. - nalgebra::Complex::new(8. / 3., 2.)).norm() < 0.03);
}

#[cfg(feature = "hdf5")]
#[test]
fn checkpoint_inside_bin() {
    use carlo_rs::{MonteCarlo, Run, RunId, TaskId};
    type Chain = Run<SkeletonIntegral, Xoshiro256PlusPlus>;
    let seed = 110;
    let cfg = config(seed);
    let p = params(3);
    let path = std::env::temp_dir().join(format!("r4c-skeleton-{}.h5", std::process::id()));
    let mut a = Chain::new(&p, TaskId(0), RunId(0), &cfg, seed).unwrap();
    let mut uninterrupted = Chain::new(&p, TaskId(0), RunId(0), &cfg, seed).unwrap();
    a.run(4099);
    let start = Instant::now();
    a.write_checkpoint(&path).unwrap();
    let size = std::fs::metadata(&path).unwrap().len();
    let mut b = Chain::resume(&path, &p, &cfg, seed).unwrap().unwrap();
    println!("checkpoint {size} bytes, save+resume {:?}", start.elapsed());
    let mismatch = Chain::resume(&path, &params(2), &cfg, seed);
    std::fs::remove_file(path).unwrap();
    assert!(mismatch.is_err());
    assert_eq!(
        a.mc().checkpoint_bytes().unwrap(),
        b.mc().checkpoint_bytes().unwrap()
    );
    uninterrupted.run(cfg.measurement_sweeps);
    b.run(cfg.measurement_sweeps - 4099);
    assert!(uninterrupted.is_complete() && b.is_complete());
    assert_eq!(
        uninterrupted.mc().checkpoint_bytes().unwrap(),
        b.mc().checkpoint_bytes().unwrap()
    );
    let (full, resumed) = (uninterrupted.finalize(seed), b.finalize(seed));
    for key in ["SkeletonOrder", "SkeletonIntegral"] {
        let (x, y) = (full.get(key).unwrap(), resumed.get(key).unwrap());
        assert_eq!((x.mean, x.stderr), (y.mean, y.stderr));
    }
}
