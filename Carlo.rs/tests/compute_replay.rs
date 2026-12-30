//! Logical event addressing and contiguous-prefix delivery across CPU restarts.
use std::ops::ControlFlow::{Break, Continue};

use carlo_rs::compute::batch::{Batch, ChainBoundaries};
use carlo_rs::compute::random::RngEvent;
use carlo_rs::compute::{ComputeContext, ComputeError};
use carlo_rs::{RngPhase, RngStreamKey};

fn event(sample: u64) -> RngEvent {
    RngEvent {
        key: RngStreamKey::new(971)
            .with_phase(RngPhase::Measurement)
            .with_chain(2),
        step: 15,
        sample,
        purpose: 4,
        draw: 3,
    }
}

#[test]
fn first_publication_never_replaces_another_writer() {
    use carlo_rs::compute::CheckpointMode::{Auto, New, Required};
    let directory = tempfile::tempdir().unwrap();
    let file = directory.path().join("state");
    let open = |mode| Batch::open_checkpoint::<u64>(&file, "orders", 0..11, 1, mode);
    assert!(open(Required).is_err());
    let (first, _) = open(New).unwrap();
    let (second, _) = open(Auto).unwrap();
    first.save_checkpoint(&file, 1, &42u64).unwrap();
    assert!(second.save_checkpoint(&file, 1, &31u64).is_err());
    assert!(open(New).is_err());
    assert_eq!(open(Required).unwrap().1, Some(42));
    assert_eq!(open(Auto).unwrap().1, Some(42));
    std::fs::write(&file, b"truncated").unwrap();
    assert!(open(Auto).is_err());
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
}

#[test]
fn checkpoint_binds_generation_cursor_and_state_across_replacement() {
    let directory = tempfile::tempdir().unwrap();
    let file = directory.path().join("batch.data");
    let mut batch = Batch::new("chain", 7..21).unwrap();
    batch.save_checkpoint(&file, 1, &[0u64]).unwrap();
    let mut values = vec![];
    batch
        .advance_chain(5, &ChainBoundaries::default(), |id| {
            values.push(event(id).u64());
            Ok(Continue(()))
        })
        .unwrap();
    batch.save_checkpoint(&file, 2, &values).unwrap();
    let load = |generation| Batch::load_checkpoint::<Vec<u64>>(&file, "chain", 7..21, generation);
    let (restored, state) = load(2).unwrap();
    assert_eq!(state, values);
    assert_eq!(restored.checkpoint().next, 12);
    assert!(load(1).is_err());
    assert!(Batch::load_checkpoint::<Vec<u64>>(&file, "other", 7..21, 2).is_err());
    assert!(Batch::load_checkpoint::<Vec<u64>>(&file, "chain", 7..22, 2).is_err());
    let mut raw = std::fs::read(&file).unwrap();
    let i = raw.iter().rposition(u8::is_ascii_digit).unwrap();
    raw[i] ^= 1;
    std::fs::write(&file, &raw).unwrap();
    assert!(load(2).is_err());
    std::fs::write(&file, &raw[..5]).unwrap();
    assert!(load(2).is_err());
    assert!(batch.save_checkpoint(directory.path(), 3, &values).is_err());
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
}

#[test]
fn event_streams_replay_when_worker_and_partition_change() {
    let cpu = ComputeContext::cpu(3, 4096).unwrap();
    let serial = ComputeContext::serial();
    let first = event(7);
    let mut whole = [0; 29];
    first
        .fill_samples(&serial, &mut whole, |e| Ok(e.u64()))
        .unwrap();
    let mut split = [0; 29];
    for (i, out) in split.chunks_mut(6).enumerate().rev() {
        let start = RngEvent {
            key: first.key.with_thread(i as u64),
            ..event(7 + 6 * i as u64)
        };
        start.fill_samples(&cpu, out, |e| Ok(e.u64())).unwrap();
    }
    assert_eq!(split, whole);
    for other in [
        event(8),
        RngEvent { step: 16, ..first },
        RngEvent { draw: 4, ..first },
        RngEvent {
            purpose: 5,
            ..first
        },
        RngEvent {
            key: first.key.with_phase(RngPhase::Exchange),
            ..first
        },
    ] {
        assert_ne!(first.u64(), other.u64());
    }
    assert_eq!(
        first.uniform(),
        (first.u64() >> 11) as f64 / (1u64 << 53) as f64
    );
    assert!(first.normal().is_finite());
    assert!(first.bernoulli(1.).unwrap());
    assert!(!first.bernoulli(0.).unwrap());
    assert!(first.bernoulli(f64::NAN).is_err());
    assert!(first.index(0).is_err());
    assert!(first.index(17).unwrap() < 17);
    assert_eq!(
        event(u64::MAX).fill_samples(&cpu, &mut split, |e| Ok(e.u64())),
        Err(ComputeError::ShapeOverflow)
    );
    assert_eq!(split, whole);
}

#[test]
fn failed_sample_preserves_the_untouched_suffix() {
    let cpu = ComputeContext::cpu(2, 1024).unwrap();
    let mut out = [0; 6];
    let error = event(2).fill_samples(&cpu, &mut out, |e| {
        e.index(if e.sample == 4 { 0 } else { 71 })
    });
    assert!(error.is_err());
    assert_eq!(
        out,
        [
            event(2).index(71).unwrap(),
            event(3).index(71).unwrap(),
            0,
            0,
            0,
            0
        ]
    );
    assert_eq!(cpu.reserved_bytes(), 0);
}

#[test]
fn retry_replays_only_the_uncommitted_suffix() {
    let cpu = ComputeContext::cpu(3, 4096).unwrap();
    let mut progress = Batch::new("trace", 5..22).unwrap();
    let mut trace = Vec::new();
    let err = progress.run_independent(
        &cpu,
        7,
        |i| event(i).index(if i == 9 { 0 } else { 97 }),
        |i, x| {
            trace.push((i, x));
            Ok(Continue(()))
        },
    );
    assert!(err.is_err());
    assert_eq!(progress.checkpoint().next, 9);
    assert_eq!(cpu.reserved_bytes(), 0);
    let bytes = serde_json::to_vec(progress.checkpoint()).unwrap();
    let mut resumed =
        Batch::resume("trace", 5..22, serde_json::from_slice(&bytes).unwrap()).unwrap();
    let draw = |i| event(i).index(97);
    // Stop accepts the current sample, unlike an unsuccessful commit.
    resumed
        .run_independent(&cpu, 8, draw, |i, x| {
            trace.push((i, x));
            Ok(if i == 12 { Break(()) } else { Continue(()) })
        })
        .unwrap();
    assert_eq!(resumed.checkpoint().next, 13);
    let full = ComputeContext::cpu(1, 1).unwrap();
    assert!(matches!(
        resumed.run_independent(&cpu, 4, draw, |_, _| {
            let _space = full.reserve::<u64>(1)?;
            Ok(Continue(()))
        }),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert_eq!(resumed.checkpoint().next, 13);
    resumed
        .run_independent(&ComputeContext::serial(), 2, draw, |i, x| {
            trace.push((i, x));
            Ok(Continue(()))
        })
        .unwrap();
    assert_eq!(resumed.checkpoint().next, 22);
    assert_eq!(
        trace,
        (5..22).map(|i| (i, draw(i).unwrap())).collect::<Vec<_>>()
    );
}

#[test]
fn checkpoint_requires_matching_job_range_versions_and_cursor() {
    let mut job = Batch::new("run", 2..10).unwrap();
    let cpu = ComputeContext::cpu(1, 1).unwrap();
    assert!(matches!(
        job.run_independent(&cpu, 1, Ok, |_, _| Ok(Continue(()))),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert_eq!(job.checkpoint().next, 2);
    let valid = job.checkpoint();
    assert!(Batch::resume("other", 2..10, valid.clone()).is_err());
    assert!(Batch::resume("run", 2..11, valid.clone()).is_err());
    for field in ["version", "rng_version", "next"] {
        let mut state = serde_json::to_value(valid).unwrap();
        state[field] = 100.into();
        assert!(Batch::resume("run", 2..10, serde_json::from_value(state).unwrap()).is_err());
    }
}

#[test]
fn chain_suspends_at_the_first_pending_control() {
    let mut job = Batch::new("chain", 8..23).unwrap();
    let mut bounds = ChainBoundaries {
        exchange: Some(13),
        measurement: Some(10),
        checkpoint: Some(10),
        ..Default::default()
    };
    let mut steps = Vec::new();
    let mut transition = |i| {
        steps.push(i);
        Ok(Continue(()))
    };
    assert_eq!(
        job.advance_chain(u64::MAX, &bounds, &mut transition)
            .unwrap(),
        8..10
    );
    bounds.measurement = None;
    assert_eq!(
        job.advance_chain(50, &bounds, &mut transition).unwrap(),
        10..10
    );
    bounds.checkpoint = None;
    assert_eq!(
        job.advance_chain(50, &bounds, &mut transition).unwrap(),
        10..13
    );
    bounds.exchange = Some(12);
    assert!(job.advance_chain(2, &bounds, &mut transition).is_err());
    assert_eq!(steps, [8, 9, 10, 11, 12]);
    assert_eq!(job.checkpoint().next, 13);
}
