use super::*;
use std::time::Instant;

#[test]
#[ignore = "requires QMC_REPLAY_FIXTURES with replay-v1 files from the original writer"]
fn legacy_samples() {
    let prefix = std::env::var("QMC_REPLAY_FIXTURES")
        .expect("set QMC_REPLAY_FIXTURES to the original writer's prefix");
    check_samples(Some(&prefix));
}

#[test]
fn generated_replay_v1() {
    check_samples(None);
}

// Test-only writer for the single uninterrupted RNG segment in this run.
// Use Carlo for the HDF5 envelope, and only public sampler observations for v1.
struct Legacy<M> {
    model: M,
    state: fn(&M) -> String,
    start: Rng,
    end: Option<Rng>,
    steps: u64,
    dqmc_rebuilds: Option<fn(&M) -> u64>,
}

impl<M: MonteCarlo<Rng = Rng>> MonteCarlo for Legacy<M> {
    type Rng = Rng;
    fn sweep(&mut self, ctx: &mut Context<Rng>) {
        self.model.sweep(ctx);
        self.end = Some(ctx.rng.clone());
        self.steps += 1;
    }
    fn measure(&mut self, ctx: &mut Context<Rng>) {
        self.model.measure(ctx);
    }
    fn on_phase_start(&mut self, phase: carlo_rs::RunPhase, ctx: &mut Context<Rng>) {
        self.model.on_phase_start(phase, ctx);
    }
    fn checkpoint_schema() -> Option<&'static str> {
        match M::checkpoint_schema()? {
            "qmc/WormHeisenberg/direct-v2" => Some("qmc/WormHeisenberg/replay-v1"),
            "qmc/CtiSiam/direct-v2" => Some("qmc/CtiSiam/replay-v1"),
            "qmc/DqmcHubbard/direct-v2" => Some("qmc/DqmcHubbard/replay-v1"),
            "qmc/SteadyTwoLevel/direct-v2" => Some("qmc/SteadyTwoLevel/replay-v1"),
            other => panic!("unexpected schema {other}"),
        }
    }
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, carlo_rs::CarloError> {
        let history = serde_json::to_vec(&(
            [(&self.start, self.steps)],
            &self.end,
            self.steps,
            (self.state)(&self.model),
        ))
        .unwrap();
        if let Some(rebuilds) = self.dqmc_rebuilds {
            // Cached DQMC saved the pre-initialization RNG and measurement reset.
            return Ok(serde_json::to_vec(&(
                Rng::seed_from_u64(SEED),
                3,
                rebuilds(&self.model),
                history,
            ))
            .unwrap());
        }
        Ok(history)
    }
}

fn check_samples(prefix: Option<&str>) {
    fn check<M: FromParams<Rng = Rng>>(
        p: &Params,
        prefix: Option<&str>,
        state: fn(&M) -> String,
        dqmc_rebuilds: Option<fn(&M) -> u64>,
    ) {
        let cfg = RunConfig {
            thermalization_sweeps: 3,
            measurement_sweeps: 18,
            ..config()
        };
        let mut run = Run::<M, Rng>::new(p, TaskId(3), RunId(7), &cfg, SEED).unwrap();
        run.run(7);
        let name = run.mc().name();
        let path = if let Some(prefix) = prefix {
            std::path::PathBuf::from(format!("{prefix}-{name}.h5"))
        } else {
            let path = std::env::temp_dir().join(format!("r0-v1-{}-{name}.h5", std::process::id()));
            let mut ctx = Context::new_with_binsize(Rng::seed_from_u64(SEED), 3, cfg.binsize);
            let old = Legacy {
                model: M::from_params(p, &mut ctx.rng).unwrap(),
                state,
                start: ctx.rng.clone(),
                end: None,
                steps: 0,
                dqmc_rebuilds,
            };
            let mut writer = Run::from_parts(ctx, old, TaskId(3), RunId(7), cfg.clone());
            writer.run(7);
            writer.write_checkpoint(&path).unwrap();
            path
        };
        if dqmc_rebuilds.is_some() {
            // A probe changes the saved identity without changing a single RNG draw.
            let mut mismatch = p.clone();
            mismatch.set("green_a", 0);
            mismatch.set("green_b", 1);
            assert!(matches!(
                Run::<M, Rng>::resume(&path, &mismatch, &cfg, SEED + 1),
                Err(carlo_rs::CarloError::CheckpointCorrupted { .. })
            ));
        }
        let restored = Run::<M, Rng>::resume(&path, p, &cfg, SEED + 1);
        if prefix.is_none() {
            std::fs::remove_file(&path).unwrap();
        }
        let mut restored = restored
            .unwrap()
            .unwrap_or_else(|| panic!("missing replay-v1 checkpoint {}", path.display()));
        assert_eq!(restored.sweep_count(), 7);
        loop {
            assert_eq!(run.context().rng, restored.context().rng);
            assert_eq!(
                run.mc().checkpoint_bytes().unwrap(),
                restored.mc().checkpoint_bytes().unwrap()
            );
            if run.is_complete() {
                break;
            }
            assert_eq!(run.step(), restored.step());
        }
        assert_eq!(
            columns(run.finalize(SEED)),
            columns(restored.finalize(SEED))
        );
    }
    let [chain, siam, mut hub, _] = inputs();
    hub.set("update_path", "cached");
    check::<WormHeisenberg>(
        &chain,
        prefix,
        |m| format!("{:?} (0, 1)", m.sampler()),
        None,
    );
    check::<CtiSiam>(&siam, prefix, |m| format!("{:?}", m.sampler()), None);
    check::<DqmcHubbard>(
        &hub,
        prefix,
        |m| {
            let s = m.sampler();
            format!(
                "{:?} None {:?} {} {} {:?} {:?} {:?} {:?}",
                s.model(),
                s.update_path(),
                s.anchor_interval(),
                s.is_stabilized(),
                s.fields(),
                s.counters(),
                s.acceptance(),
                s.measure()
            )
        },
        Some(|m| m.sampler().counters().anchor_rebuilds),
    );
    check::<SteadyTwoLevel>(
        &Params::new(),
        prefix,
        |m| format!("{:?}", m.sampler()),
        None,
    );
}

fn compare<M: FromParams<Rng = Rng>>(
    p: &Params,
    key: &str,
    value: &str,
    count: u64,
    splits: &[u64],
) {
    let cfg = RunConfig {
        thermalization_sweeps: 3,
        measurement_sweeps: count,
        ..config()
    };
    let start = || Run::<M, Rng>::new(p, TaskId(3), RunId(7), &cfg, SEED).unwrap();
    let mut reference = start();
    let mut run = start();
    let name = reference.mc().name();
    let mut different = p.clone();
    different.set(key, value);
    let mut step = 0;
    for &split in splits {
        while step < split {
            assert_eq!(reference.step(), run.step());
            step += 1;
        }
        let path = std::env::temp_dir().join(format!(
            "r0-{name}-{}-{count}-{split}.h5",
            std::process::id()
        ));
        run.write_checkpoint(&path).unwrap();
        drop(run);
        let t = Instant::now();
        run = Run::<M, Rng>::resume(&path, p, &cfg, SEED + 1)
            .unwrap()
            .unwrap();
        eprintln!(
            "{name} split={split} bytes={} resume={:?}",
            path.metadata().unwrap().len(),
            t.elapsed()
        );
        assert_eq!(run.sweep_count(), split);
        assert_eq!(run.context().phase(), reference.context().phase());
        if split == 7 && name != "CdetPolaron" {
            let mut model = M::from_params(p, &mut Rng::seed_from_u64(123)).unwrap();
            let before = model.checkpoint_bytes().unwrap();
            let bytes = run.mc().checkpoint_bytes().unwrap();
            assert!(bytes.starts_with(b"QMC\x02"));
            let body =
                12 + usize::try_from(u64::from_le_bytes(bytes[4..12].try_into().unwrap())).unwrap();
            for i in [
                3,
                12,
                body,
                (body + bytes.len()) / 2,
                bytes.len() - 9,
                bytes.len() - 1,
            ] {
                let mut corrupted = bytes.clone();
                corrupted[i] ^= 1;
                assert!(model.restore_checkpoint_bytes(&corrupted).is_err());
                assert_eq!(model.checkpoint_bytes().unwrap(), before);
            }
            // Exercise structural checks even with a recomputed trailer.
            let schema = M::checkpoint_schema().unwrap();
            assert!(M::accepts_checkpoint(schema.as_bytes(), &bytes));
            assert!(!M::accepts_checkpoint(schema.as_bytes(), b"[]"));
            assert!(!M::accepts_checkpoint(
                schema.replace("direct-v2", "replay-v1").as_bytes(),
                &bytes
            ));
            for case in 0..4 {
                let mut bad = bytes[..bytes.len() - 8].to_vec();
                match case {
                    0 => bad[body..body + 8].fill(255), // invalid length or NaN
                    1 => bad.push(0),
                    2 => bad.truncate(bad.len() - 1),
                    _ => {
                        let start = bad[..body].iter().rposition(|b| *b == b'[').unwrap();
                        assert_eq!(bad[start + 1], b'7');
                        bad[start + 1] = b'0';
                    }
                }
                let sum = bad.iter().fold(0xcbf29ce484222325u64, |h, b| {
                    (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
                });
                bad.extend(sum.to_le_bytes());
                assert!(
                    model.restore_checkpoint_bytes(&bad).is_err(),
                    "{name} case={case}"
                );
                assert_eq!(model.checkpoint_bytes().unwrap(), before);
            }
            let mut ctx = Context::restore_from_checkpoint(
                run.context().checkpoint_state(),
                run.context().rng.clone(),
                3,
            );
            let tag = run.mc().checkpoint_context_tag(&ctx).unwrap().unwrap();
            rand::Rng::next_u64(&mut ctx.rng);
            assert_ne!(run.mc().checkpoint_context_tag(&ctx).unwrap(), Some(tag));
        }
        assert_eq!(run.context().rng, reference.context().rng);
        assert_eq!(
            run.mc().checkpoint_bytes().unwrap(),
            reference.mc().checkpoint_bytes().unwrap()
        );
        if split == splits[0] {
            assert!(M::from_params(&different, &mut Rng::seed_from_u64(SEED)).is_ok());
            assert!(Run::<M, Rng>::resume(&path, &different, &cfg, SEED).is_err());
            let mut model = M::from_params(p, &mut Rng::seed_from_u64(SEED)).unwrap();
            let before = model.checkpoint_bytes().unwrap();
            let mut bad = run.mc().checkpoint_bytes().unwrap();
            bad.pop();
            assert!(model.restore_checkpoint_bytes(&bad).is_err());
            assert_eq!(model.checkpoint_bytes().unwrap(), before);
        }
        std::fs::remove_file(path).unwrap();
    }
    while !reference.is_complete() {
        assert_eq!(reference.step(), run.step());
        assert_eq!(reference.context().rng, run.context().rng);
        if count < 100 {
            assert_eq!(
                reference.mc().checkpoint_bytes().unwrap(),
                run.mc().checkpoint_bytes().unwrap()
            );
        }
    }
    assert_eq!(
        reference.mc().checkpoint_bytes().unwrap(),
        run.mc().checkpoint_bytes().unwrap()
    );
    let result = columns(run.finalize(SEED));
    assert!(!result.is_empty());
    assert_eq!(columns(reference.finalize(SEED)), result);
}

#[test]
fn default_adapters_resume_across_phase_and_partial_bin() {
    let [chain, siam, mut hub, mut ring] = inputs();
    let splits = &[0, 2, 3, 4, 7, 11, 21];
    compare::<WormHeisenberg>(&chain, "J", "1.5", 18, splits);
    compare::<CtiSiam>(&siam, "U", "1.5", 18, splits);
    compare::<DqmcHubbard>(&hub, "U", "1.5", 18, splits);
    hub.set("update_path", "cached");
    compare::<DqmcHubbard>(&hub, "U", "1.5", 18, splits);
    hub.set("anchor_interval", 2);
    hub.set("stabilize", true);
    hub.set("green_a", 0);
    hub.set("green_b", 1);
    compare::<DqmcHubbard>(&hub, "green_spin", "-1", 18, splits);
    compare::<SteadyTwoLevel>(&Params::new(), "drive", "1.5", 18, splits);
    compare::<CdetPolaron>(&ring, "U", "0.2", 18, splits);
    ring.set("channel", "local-green");
    ring.set("secondary_stride", 5);
    compare::<CdetPolaron>(&ring, "secondary_stride", "2", 18, splits);
}

#[test]
fn default_vmc_resume() {
    let cfg = RunConfig {
        thermalization_sweeps: 3,
        measurement_sweeps: 1023,
        ..config()
    };
    let model = |seed| {
        VmcKernel::new(
            GaussianTrap::new(0.5, [0.; 3]).unwrap(),
            ContinuumHamiltonian::trap_only(HarmonicTrap::new(1., [0.; 3]).unwrap()).unwrap(),
            64,
            8,
            1.5,
            0.5,
            &mut Rng::seed_from_u64(seed),
        )
        .unwrap()
    };
    let start = || {
        Run::from_parts(
            Context::new_with_binsize(Rng::seed_from_u64(SEED), 3, 3),
            model(42),
            TaskId(3),
            RunId(7),
            cfg.clone(),
        )
    };
    let mut reference = start();
    let mut run = start();
    for split in [2, 3, 7, 515] {
        while run.sweep_count() < split {
            assert_eq!(run.step(), reference.step());
        }
        let path =
            std::env::temp_dir().join(format!("r0-native-vmc-{}-{split}.h5", std::process::id()));
        run.write_checkpoint(&path).unwrap();
        drop(run);
        let t = Instant::now();
        run = Run::resume_from_parts(&path, model(999), &cfg)
            .unwrap()
            .unwrap();
        eprintln!(
            "VMC split={split} bytes={} resume={:?}",
            path.metadata().unwrap().len(),
            t.elapsed()
        );
        assert_eq!(run.mc().save_snapshot(), reference.mc().save_snapshot());
        assert_eq!(run.context().rng, reference.context().rng);
        std::fs::remove_file(path).unwrap();
    }
    while !reference.is_complete() {
        assert_eq!(run.step(), reference.step());
    }
    assert_eq!(run.mc().save_snapshot(), reference.mc().save_snapshot());
    assert_eq!(run.context().rng, reference.context().rng);
    assert_eq!(
        columns(run.finalize(SEED)),
        columns(reference.finalize(SEED))
    );
}

// Measure model reconstruction separately from HDF5 and growing bin arrays.
#[test]
#[ignore = "release timing probe for the four opaque samplers"]
fn replay_scaling() {
    fn probe<M: FromParams<Rng = Rng>>(params: &Params, unit: u64) {
        let cfg = RunConfig {
            measurement_sweeps: 16 * unit + 1,
            ..config()
        };
        let mut run = Run::<M, Rng>::new(params, TaskId(3), RunId(7), &cfg, SEED).unwrap();
        for steps in [unit, 4 * unit, 16 * unit] {
            run.run(steps - run.sweep_count());
            assert_eq!(run.sweep_count(), steps);
            let bytes = run.mc().checkpoint_bytes().unwrap();
            let mut times = [0; 3];
            let mut writes = [0; 3];
            for (time, write) in times.iter_mut().zip(&mut writes) {
                let start = Instant::now();
                let encoded = run.mc().checkpoint_bytes().unwrap();
                *write = start.elapsed().as_nanos();
                assert_eq!(encoded, bytes);
                let mut restored = M::from_params(params, &mut Rng::seed_from_u64(9)).unwrap();
                let start = Instant::now();
                restored.restore_checkpoint_bytes(&bytes).unwrap();
                *time = start.elapsed().as_nanos();
                assert_eq!(restored.checkpoint_bytes().unwrap(), bytes);
            }
            times.sort();
            writes.sort();
            eprintln!(
                "{} steps={steps} bytes={} restore_ns={} encode_ns={}",
                run.mc().name(),
                bytes.len(),
                times[1],
                writes[1]
            );
        }
    }
    let [mut chain, mut siam, mut hub, _] = inputs();
    chain.set("L", 16);
    chain.set("beta", 4.);
    siam.set("beta", 8.);
    hub.set("L", 6);
    hub.set("slices", 32);
    probe::<WormHeisenberg>(&chain, 1024);
    probe::<CtiSiam>(&siam, 1024);
    probe::<DqmcHubbard>(&hub, 64);
    probe::<SteadyTwoLevel>(&Params::new(), 65536);
}

#[test]
fn longer_chains() {
    let [mut chain, mut siam, mut hub, ring] = inputs();
    chain.set("L", 16);
    chain.set("beta", 4.);
    siam.set("beta", 8.);
    hub.set("L", 6);
    hub.set("slices", 32);
    compare::<WormHeisenberg>(&chain, "J", "1.5", 1023, &[515]);
    compare::<CtiSiam>(&siam, "U", "1.5", 1023, &[515]);
    compare::<DqmcHubbard>(&hub, "U", "1.5", 255, &[131]);
    compare::<SteadyTwoLevel>(&Params::new(), "drive", "1.5", 65535, &[32771]);
    compare::<CdetPolaron>(&ring, "U", "0.2", 255, &[131]);
}
