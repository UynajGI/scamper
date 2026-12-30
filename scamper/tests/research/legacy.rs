use std::fs;
use std::io::Write;
use std::path::Path;

use scamper::carlo_rs::output::archive::{read_legacy, Format};
use scamper::carlo_rs::{Context, ContextCheckpoint, Results, RngStreamKey, RunPhase};

// Pre-array Results with no provenance attributes or complex observables.
const OLD: &str = r#"{
    "observables":{"Energy":{"mean":-2.5,"stderr":0.25,"autocorr_time":1.5,"n_bins":8}},
    "metadata":{"version":"0.1.0-dev1","timestamp":"2026-01-01T00:00:00Z",
                "base_seed":42,"thermalization_sweeps":4,"measurement_sweeps":32,"n_tasks":1}
}"#;

pub fn run(root: &Path) -> crate::Fallible<()> {
    fs::create_dir_all(root)?;
    let path = root.join("results-old.json");
    fs::File::create_new(&path)?.write_all(OLD.as_bytes())?;
    let raw = read_legacy(&path, Format::Json)?;
    assert!(raw["metadata"].get("attributes").is_none());
    assert!(raw.get("array_observables").is_none());
    let results = Results::from_json(&fs::read_to_string(&path)?)?;
    for r in [&results, &Results::from_json(&results.to_json()?)?] {
        let e = r.get("Energy").ok_or("missing legacy Energy")?;
        assert_eq!(
            (e.mean, e.stderr, e.autocorr_time, e.n_bins),
            (-2.5, 0.25, 1.5, 8)
        );
        assert!(r.array_estimates().is_empty() && r.complex_estimates().is_empty());
        assert!(r.metadata().attributes.is_empty());
        assert_eq!(r.metadata().version, "0.1.0-dev1");
        assert_eq!(r.metadata().base_seed, 42);
        assert_eq!(r.metadata().measurement_sweeps, 32);
    }
    let future = root.join("future.json");
    fs::File::create_new(&future)?.write_all(br#"{"major":99,"observables":{}}"#)?;
    assert!(read_legacy(&future, Format::Json).is_err());
    assert!(Results::from_json(&OLD.replace("-2.5", "null")).is_err());

    // Legacy counters after deserialization. The caller supplies RNG state separately.
    for (count, phase) in [
        (0, RunPhase::Initialization),
        (2, RunPhase::Thermalization),
        (4, RunPhase::Measurement),
        (9, RunPhase::Measurement),
    ] {
        let old = ContextCheckpoint {
            sweep_count: count,
            thermalization_sweeps: 4,
            thermalized: count > 4,
            phase: RunPhase::Initialization,
            attempted_updates: 0,
            accepted_moves: 0,
            event_time: 0.0,
        };
        type Rng = <scamper::qmc_rs::lattice::sse::SseTfim as scamper::carlo_rs::MonteCarlo>::Rng;
        let rng = RngStreamKey::new(42).seeded::<Rng>();
        let ctx = Context::restore_from_checkpoint(old, rng.clone(), 4);
        let state = ctx.checkpoint_state();
        assert_eq!(state.phase, phase);
        assert_eq!(state.sweep_count, count);
        assert_eq!(state.thermalized, count >= 4);
        assert_eq!(ctx.rng, rng);
    }
    assert_eq!(fs::read_to_string(path)?, OLD);
    println!("legacy results=scalar attributes=absent checkpoint=context phases=4 future=rejected");
    Ok(())
}
