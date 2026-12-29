use std::fs;

use carlo_rs::job::resume::{failures, inspect, Action, Session, Spec};
use carlo_rs::output::archive::{self, Observable, Stream};
use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;

// Symmetric random walk with a reflecting wall at the origin.
struct Walk(i64);

impl FromParams for Walk {
    fn from_params(params: &Params, _: &mut Self::Rng) -> Result<Self, CarloError> {
        Ok(Self(params.get("start").unwrap_or(0)))
    }
}

impl MonteCarlo for Walk {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.record_attempts(1);
        let dx = if ctx.rng.random::<bool>() { 1 } else { -1 };
        if self.0 + dx >= 0 {
            self.0 += dx;
            ctx.record_accepted_moves(1);
        }
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.measure("position", position(self));
    }
}

fn position(w: &Walk) -> f64 {
    w.0 as f64
}

fn spec() -> Spec {
    let mut params = Params::new();
    params.set("start", 2);
    Spec {
        stream: Stream {
            task_id: 13,
            chain: 0,
            replica: 0,
            base_seed: 173,
        },
        params,
        schema: "reflecting-walk/v1".into(),
        thermalization: 5,
        target: 17,
        name: "position".into(),
        observable: Observable {
            unit: "site".into(),
            normalization: "absolute".into(),
        },
    }
}

#[test]
fn replay_every_draw_and_count() -> Result<(), Box<dyn std::error::Error>> {
    for (cut, writing) in [(3, false), (11, false), (13, true)] {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let s = spec();
        let mut job = Session::open(root, &s, Action::Retry, position)?;
        let mut trace = vec![];
        let step = |j: &mut Session<Walk>| -> Result<_, CarloError> {
            let sample = j.step()?;
            let r = j.run();
            Ok((
                r.sweep_count(),
                r.sweeps_done(),
                sample,
                serde_json::to_vec(&r.context().rng)?,
                serde_json::to_vec(&r.context().checkpoint_state())?,
            ))
        };
        for _ in 0..cut {
            trace.push(step(&mut job)?);
        }
        job.commit()?;
        if writing {
            job.step()?;
            job.step()?;
            drop(job.prepare()?);
        }
        drop(job);
        assert_eq!(inspect(root, &s)?.sweeps, cut);
        assert_eq!(failures(root, std::slice::from_ref(&s)).len(), 1);
        let mut resumed = Session::open(root, &s, Action::Resume, position)?;
        assert_eq!(resumed.run().sweep_count(), cut);
        while !resumed.run().is_complete() {
            trace.push(step(&mut resumed)?);
        }
        resumed.commit()?;
        assert!(failures(root, std::slice::from_ref(&s)).is_empty());
        let baseline = tempfile::tempdir()?;
        let mut full = Session::open(baseline.path(), &s, Action::Retry, position)?;
        for actual in trace {
            assert_eq!(actual, step(&mut full)?);
        }
        assert_eq!(full.run().sweeps_done(), s.target);
        assert_eq!(
            full.run().context().checkpoint_state().attempted_updates,
            22
        );
    }
    Ok(())
}

#[test]
fn process_exit_before_publication() -> Result<(), Box<dyn std::error::Error>> {
    const CHILD: &str = "CARLO_E01_CHILD_ROOT";
    let s = spec();
    if let Some(root) = std::env::var_os(CHILD) {
        let mut job = Session::open(std::path::Path::new(&root), &s, Action::Retry, position)?;
        for _ in 0..9 {
            job.step()?;
        }
        job.controller = vec![1, 2, 3];
        job.commit()?;
        job.controller.push(4);
        job.step()?;
        let _pending = job.prepare()?;
        std::process::exit(73);
    }
    let dir = tempfile::tempdir()?;
    let status = std::process::Command::new(std::env::current_exe()?)
        .args(["--exact", "process_exit_before_publication"])
        .env(CHILD, dir.path())
        .status()?;
    assert_eq!(status.code(), Some(73));
    let mut resumed = Session::open(dir.path(), &s, Action::Resume, position)?;
    assert_eq!(resumed.controller, [1, 2, 3]);
    assert_eq!(resumed.run().sweeps_done(), 4);
    let reference = tempfile::tempdir()?;
    let mut full = Session::open(reference.path(), &s, Action::Retry, position)?;
    for _ in 0..9 {
        full.step()?;
    }
    while !full.run().is_complete() {
        assert_eq!(resumed.step()?, full.step()?);
        assert_eq!(resumed.run().context().rng, full.run().context().rng);
        assert_eq!(resumed.run().sweeps_done(), full.run().sweeps_done());
    }
    resumed.commit()?;
    Ok(())
}

#[test]
fn distinct_operations_and_stale_writer() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let mut s = spec();
    let open = |spec: &Spec, action| Session::open(root, spec, action, position);
    assert!(open(&s, Action::Resume).is_err());
    let mut job = open(&s, Action::Retry)?;
    let mut stale = open(&s, Action::Retry)?;
    while !job.run().is_complete() {
        job.step()?;
    }
    job.commit()?;
    stale.step()?;
    assert!(stale.commit().is_err());
    assert!(open(&s, Action::Retry).is_err());
    assert!(open(&s, Action::Resume).is_err());
    assert!(open(&s, Action::Extend).is_err());
    assert!(open(&s, Action::AppendChain { parent: 0 }).is_err());
    s.target += 1;
    assert!(open(&s, Action::Resume).is_err());
    let mut more = open(&s, Action::Extend)?;
    assert_eq!(more.step()?, Some((22, position(more.run().mc()))));
    more.commit()?;
    let mut child = s.clone();
    child.stream.chain = 1;
    let mut independent = open(&child, Action::AppendChain { parent: 0 })?;
    assert_ne!(s.seed(), child.seed());
    assert_eq!(independent.run().sweep_count(), 0);
    independent.step()?;
    independent.commit()?;
    assert!(open(&child, Action::AppendChain { parent: 0 }).is_err());
    child.params.set("start", 9);
    assert!(open(&child, Action::Resume).is_err());
    Ok(())
}

#[test]
fn refuse_corrupt_or_unpaired_tail() -> Result<(), Box<dyn std::error::Error>> {
    for fault in ["checkpoint", "missing", "duplicate", "segment", "legacy"] {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let s = spec();
        let mut job = Session::open(root, &s, Action::Retry, position)?;
        for _ in 0..8 {
            job.step()?;
        }
        let first = job.commit()?;
        let original = fs::read(first.join("checkpoint.json"))?;
        job.step()?;
        let last = job.commit()?;
        let manifest = last.join("0.manifest.json");
        match fault {
            "checkpoint" => fs::write(last.join("checkpoint.json"), &original)?,
            "missing" => fs::remove_file(manifest)?,
            "duplicate" => {
                fs::copy(manifest, last.join("1.manifest.json"))?;
            }
            "segment" => {
                let m: serde_json::Value = serde_json::from_slice(&fs::read(manifest)?)?;
                fs::write(
                    last.join(m["directory"].as_str().unwrap())
                        .join("segment.json"),
                    b"{",
                )?;
            }
            _ => fs::write(last.join("checkpoint.json"), b"{\"version\":0}")?,
        }
        let failed = failures(root, std::slice::from_ref(&s));
        assert_eq!(failed[0].last.unwrap().sweeps, 8);
        assert!(Session::open(root, &s, Action::Resume, position).is_err());
        job.step()?;
        assert!(job.commit().is_err());
        assert_eq!(fs::read(first.join("checkpoint.json"))?, original);
        assert_eq!(archive::read(&first)?[0].range, 5..8);
    }
    Ok(())
}
