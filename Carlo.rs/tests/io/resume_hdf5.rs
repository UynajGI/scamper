// ── Resume equivalence and checkpoint scope (axiomatic-design fixes R4/R5) ─
//
// The analysis flagged two things about checkpointing:
//   C3: `MonteCarloCheckpoint` has a blanket impl and no overrides, so model
//       state is never restored — but a checkpoint file said nothing about it.
//   R5: no test compared "run straight through" against "stop, checkpoint,
//       resume".
// These tests state what this build actually guarantees, so the guarantee
// cannot regress silently in either direction.

use carlo_rs::{
    CarloError, CheckpointScope, Context, FromParams, MonteCarlo, Params, Run, RunConfig, RunId,
    Scheduler, TaskId,
};
use rand_core::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Model whose entire state is the RNG stream, so a context checkpoint is
/// enough to resume it exactly.
struct StreamMC {
    draws: u64,
}

impl MonteCarlo for StreamMC {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.draws += 1;
        let raw = ctx.rng.next_u64();
        let value = (raw % 1000) as f64;
        if ctx.is_thermalized() {
            ctx.measure("Draw", value);
        }
    }
}

impl FromParams for StreamMC {
    fn from_params(_params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Ok(Self { draws: 0 })
    }
}

/// Model that accumulates state the context does not hold.
///
/// `cumulative` grows with every sweep; a context-only checkpoint cannot carry
/// it, so a resumed run restarts the accumulator. That is exactly the hazard
/// the scope stamp exists to expose.
struct StatefulMC {
    cumulative: f64,
}

impl MonteCarlo for StatefulMC {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.cumulative += 1.0;
        if ctx.is_thermalized() {
            ctx.measure("Cumulative", self.cumulative);
        }
    }
}

impl FromParams for StatefulMC {
    fn from_params(_params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Ok(Self { cumulative: 0.0 })
    }
}

fn config(sweeps: u64) -> RunConfig {
    RunConfig {
        thermalization_sweeps: 0,
        measurement_sweeps: sweeps,
        binsize: 1,
        base_seed: 2026,
        ..Default::default()
    }
}

fn temp_path(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join("carlo_resume_test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    let _ = std::fs::remove_file(&path);
    path
}

#[test]
fn restorable_scope_is_context_only_for_the_blanket_impl() {
    // Guards the reason the stamp exists: as long as the blanket impl stands,
    // no model state is restored, and the constant must say so.
    assert_eq!(
        Run::<StreamMC, Xoshiro256PlusPlus>::restorable_checkpoint_scope(),
        CheckpointScope::ContextOnly
    );
}

#[test]
fn checkpoint_stamps_the_scope_it_actually_wrote() {
    let path = temp_path("scope_stamp.h5");
    let params = Params::new();
    let mut run = Run::<StreamMC, Xoshiro256PlusPlus>::new(
        &params,
        TaskId::new(0),
        RunId::new(0),
        &config(8),
        11,
    )
    .unwrap();
    run.run(4);
    run.write_checkpoint(&path).unwrap();

    let scope = hdf5::File::open(&path)
        .unwrap()
        .group("metadata")
        .unwrap()
        .dataset("checkpoint_scope")
        .unwrap()
        .read_raw::<u8>()
        .unwrap();
    assert_eq!(
        String::from_utf8_lossy(&scope),
        "context_only",
        "the file must record what it actually carries"
    );
}

#[test]
fn context_only_checkpoint_resumes_a_stream_model_exactly() {
    // A model whose whole state is the RNG stream: checkpoint+resume must be
    // indistinguishable from an uninterrupted run with the same seed. Both
    // sides go through `Run::new` so the RNG seeding scheme is identical —
    // comparing against `Scheduler` would mix two different seed derivations
    // (RngStreamKey vs `seed_from_u64`) and prove nothing about resuming.
    let params = Params::new();
    let total = 12u64;
    let split = 5u64;

    let mut straight = Run::<StreamMC, Xoshiro256PlusPlus>::new(
        &params,
        TaskId::new(0),
        RunId::new(0),
        &config(total),
        2026,
    )
    .unwrap();
    straight.run(total);
    let straight_results = straight.finalize(2026);

    let path = temp_path("resume_stream.h5");
    let mut first = Run::<StreamMC, Xoshiro256PlusPlus>::new(
        &params,
        TaskId::new(0),
        RunId::new(0),
        &config(total),
        2026,
    )
    .unwrap();
    first.run(split);
    first.write_checkpoint(&path).unwrap();

    let mut resumed =
        Run::<StreamMC, Xoshiro256PlusPlus>::read_checkpoint(&path, &params, &config(total), 2026)
            .unwrap()
            .expect("checkpoint exists");
    assert_eq!(resumed.sweeps_done(), split);
    resumed.run(total - split);
    let resumed_results = resumed.finalize(2026);

    let straight_estimate = straight_results.get("Draw").unwrap();
    let resumed_estimate = resumed_results.get("Draw").unwrap();
    assert_eq!(
        straight_estimate.mean, resumed_estimate.mean,
        "context-only resume must reproduce the uninterrupted run bit for bit"
    );
    // Bin structure is part of the guarantee: a resume that flattened all
    // bins into one would keep the mean and destroy the error bar.
    assert_eq!(
        straight_estimate.n_bins, resumed_estimate.n_bins,
        "resuming must preserve the completed-bin count"
    );
    assert_eq!(
        straight_estimate.stderr, resumed_estimate.stderr,
        "resuming must preserve the error estimate"
    );
}

#[test]
fn context_only_checkpoint_does_not_restore_model_state() {
    // Pins the documented limitation rather than pretending it away: resuming
    // a stateful model restarts its accumulator, so the resumed mean differs
    // from the uninterrupted one. If someone later implements real model
    // checkpoints, this test fails and must be flipped.
    let params = Params::new();
    let total = 12u64;
    let split = 6u64;

    let straight = Scheduler::new(carlo_rs::RayonBackend::new(1), config(total))
        .run_one::<StatefulMC>(&params);

    let path = temp_path("resume_stateful.h5");
    let mut first = Run::<StatefulMC, Xoshiro256PlusPlus>::new(
        &params,
        TaskId::new(0),
        RunId::new(0),
        &config(total),
        2026,
    )
    .unwrap();
    first.run(split);
    first.write_checkpoint(&path).unwrap();

    assert!(
        Run::<StatefulMC, Xoshiro256PlusPlus>::resume(&path, &params, &config(total), 2026,)
            .is_err()
    );
    let resumed = Run::<StatefulMC, Xoshiro256PlusPlus>::read_checkpoint(
        &path,
        &params,
        &config(total),
        2026,
    )
    .unwrap()
    .expect("checkpoint exists");
    // The accumulator restarted at zero: sweeps_done is restored, model state
    // is not. That asymmetry is the whole point of the scope stamp.
    assert_eq!(resumed.sweeps_done(), split);
    assert_eq!(
        resumed.mc().cumulative,
        0.0,
        "context-only checkpoints do not carry model state"
    );
    assert!(
        straight.get("Cumulative").unwrap().mean > 0.0,
        "sanity: the uninterrupted run accumulates"
    );
}

#[test]
fn resume_rejects_a_file_that_claims_more_state_than_we_restore() {
    // A file written by a build with real model checkpoints must not be
    // resumed by this build, which would silently drop that state.
    let params = Params::new();
    let path = temp_path("resume_scope_mismatch.h5");

    let mut run = Run::<StreamMC, Xoshiro256PlusPlus>::new(
        &params,
        TaskId::new(0),
        RunId::new(0),
        &config(4),
        5,
    )
    .unwrap();
    run.run(2);
    run.write_checkpoint(&path).unwrap();

    // Rewrite the stamp to claim model state.
    {
        let file = hdf5::File::open_rw(&path).unwrap();
        let group = file.group("metadata").unwrap();
        group.unlink("checkpoint_scope").unwrap();
        group
            .new_dataset_builder()
            .with_data(b"model_state".as_slice())
            .create("checkpoint_scope")
            .unwrap();
    }

    let error =
        match Run::<StreamMC, Xoshiro256PlusPlus>::read_checkpoint(&path, &params, &config(4), 5) {
            Ok(_) => panic!("a richer checkpoint must be rejected"),
            Err(error) => error,
        };
    match error {
        CarloError::CheckpointCorrupted { detail } => {
            assert!(
                detail.contains("model_state") && detail.contains("context_only"),
                "detail must name both scopes, got {detail:?}"
            );
        }
        other => panic!("expected CheckpointCorrupted, got {other:?}"),
    }
}

#[test]
fn checkpoint_without_scope_dataset_is_treated_as_context_only() {
    // Files written before the stamp existed carry context only; reading them
    // must keep working.
    let params = Params::new();
    let path = temp_path("resume_legacy.h5");

    let mut run = Run::<StreamMC, Xoshiro256PlusPlus>::new(
        &params,
        TaskId::new(0),
        RunId::new(0),
        &config(4),
        5,
    )
    .unwrap();
    run.run(2);
    run.write_checkpoint(&path).unwrap();
    {
        let file = hdf5::File::open_rw(&path).unwrap();
        file.group("metadata")
            .unwrap()
            .unlink("checkpoint_scope")
            .unwrap();
    }

    let resumed =
        Run::<StreamMC, Xoshiro256PlusPlus>::read_checkpoint(&path, &params, &config(4), 5)
            .expect("legacy checkpoint must still load")
            .expect("checkpoint exists");
    assert_eq!(resumed.sweeps_done(), 2);
}

#[test]
fn unknown_scope_is_not_a_legacy_checkpoint() {
    let path = temp_path("unknown_scope.h5");
    let params = Params::new();
    type Chain = Run<StreamMC, Xoshiro256PlusPlus>;
    let mut run = Chain::new(&params, TaskId(0), RunId(0), &config(4), 5).unwrap();
    run.write_checkpoint(&path).unwrap();
    hdf5::File::open_rw(&path)
        .unwrap()
        .dataset("metadata/checkpoint_scope")
        .unwrap()
        .write_raw(b"context_lost")
        .unwrap();
    assert!(Chain::read_checkpoint(&path, &params, &config(4), 5).is_err());
}

#[test]
fn missing_checkpoint_reads_as_none() {
    let params = Params::new();
    let path = std::env::temp_dir()
        .join("carlo_resume_test")
        .join("does_not_exist.h5");
    let _ = std::fs::remove_file(&path);
    let result =
        Run::<StreamMC, Xoshiro256PlusPlus>::read_checkpoint(&path, &params, &config(4), 5)
            .expect("absent checkpoint is not an error");
    assert!(result.is_none());
}
