#![cfg(feature = "hdf5")]
use carlo_rs::{
    CarloError, Context, FromParams, MonteCarlo, Params, Run, RunConfig, RunId, RunPhase, TaskId,
};
use rand_core::Rng;
use rand_xoshiro::Xoshiro256PlusPlus as Stream;
struct Walk(u64);
impl FromParams for Walk {
    fn from_params(_: &Params, rng: &mut Stream) -> Result<Self, CarloError> {
        Ok(Self(rng.next_u64()))
    }
}
impl MonteCarlo for Walk {
    type Rng = Stream;
    fn on_phase_start(&mut self, _: RunPhase, ctx: &mut Context<Stream>) {
        self.0 ^= ctx.rng.next_u64();
    }
    fn sweep(&mut self, ctx: &mut Context<Stream>) {
        self.0 = self.0.wrapping_add(ctx.rng.next_u64());
        ctx.record_attempts(2);
    }
    fn measure(&mut self, ctx: &mut Context<Stream>) {
        let x = (self.0 % 991) as f64 / 17.;
        ctx.measure("x", x);
        ctx.measure_complex("z", x, -x);
        ctx.try_measure_array("pair", &[x, -x]).unwrap();
    }
    fn checkpoint_schema() -> Option<&'static str> {
        Some("walk/v1")
    }
    fn checkpoint_context_tag(&self, ctx: &Context<Stream>) -> Result<Option<u64>, CarloError> {
        let mut rng = ctx.rng.clone();
        Ok(Some(
            self.0 ^ rng.next_u64() ^ rng.next_u64().rotate_left(17),
        ))
    }
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        if self.0 == u64::MAX {
            return Err(CarloError::CheckpointCorrupted {
                detail: "injected model write failure".into(),
            });
        }
        Ok(self.0.to_le_bytes().to_vec())
    }
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        self.0 =
            u64::from_le_bytes(
                bytes
                    .try_into()
                    .map_err(|_| CarloError::CheckpointCorrupted {
                        detail: "walk length".into(),
                    })?,
            );
        Ok(())
    }
}
#[test]
fn tagged_runs_reject_parseable_corruption() {
    type Chain = Run<Walk, Stream>;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tagged.h5");
    let cfg = RunConfig {
        thermalization_sweeps: 3,
        measurement_sweeps: 16,
        binsize: 4,
        ..Default::default()
    };
    let params = Params::new();
    let mut run = Chain::new(&params, TaskId(1), RunId(2), &cfg, 8).unwrap();
    run.run(9);
    for key in [
        "rng",
        "observables/x/bins",
        "observables/pair/partial_bin_sum",
        "complex_observables/z/partial_sum",
        "tag",
    ] {
        run.write_checkpoint(&path).unwrap();
        Chain::resume(&path, &params, &cfg, 8).unwrap().unwrap();
        {
            let file = hdf5::File::open_rw(&path).unwrap();
            let rank = file.group("context/rank0000").unwrap();
            match key {
                "tag" => file.unlink("simulation/context_tag").unwrap(),
                "rng" => {
                    let ds = rank.dataset("rng/rng_state_json").unwrap();
                    let mut bytes = ds.read_raw::<u8>().unwrap();
                    let i = bytes.iter().position(u8::is_ascii_digit).unwrap();
                    let last = i + bytes[i..].iter().take_while(|b| b.is_ascii_digit()).count() - 1;
                    bytes[last] ^= 1;
                    serde_json::from_slice::<Stream>(&bytes).unwrap();
                    ds.write_raw(&bytes).unwrap();
                }
                _ => {
                    let ds = rank.dataset(&format!("measurements/{key}")).unwrap();
                    let mut values = ds.read_raw::<f64>().unwrap();
                    values[0] = f64::from_bits(values[0].to_bits() ^ 1);
                    ds.write_raw(&values).unwrap();
                }
            }
        }
        assert!(
            Chain::resume(&path, &params, &cfg, 8).is_err(),
            "accepted {key}"
        );
    }
}

#[test]
fn failed_writes_leave_only_the_last_good_generation() {
    use std::fs;
    type Chain = Run<Walk, Stream>;
    let dir = tempfile::tempdir().unwrap();
    let saved = dir.path().join("saved.h5");
    let missing = dir.path().join("missing.h5");
    let params = Params::new();
    let cfg = RunConfig {
        measurement_sweeps: 16,
        thermalization_sweeps: 0,
        binsize: 4,
        ..Default::default()
    };
    let mut run = Chain::new(&params, TaskId(1), RunId(2), &cfg, 8).unwrap();
    run.run(5);
    run.write_checkpoint(&saved).unwrap();
    let old = fs::read(&saved).unwrap();
    let state = run.mc().0;
    run.mc_mut().0 = u64::MAX;
    for _ in 0..2 {
        for path in [&saved, &missing] {
            assert!(matches!(
                run.write_checkpoint(path),
                Err(CarloError::CheckpointCorrupted { .. })
            ));
            assert!(fs::read(&saved).unwrap() == old);
            assert!(!missing.exists());
            assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
        }
    }
    run.mc_mut().0 = state;
    // Force the final rename to fail after successful serialization.
    fs::create_dir(&missing).unwrap();
    assert!(run.write_checkpoint(&missing).is_err());
    assert!(missing.is_dir());
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2);
    let mut resumed = Chain::resume(&saved, &params, &cfg, 8).unwrap().unwrap();
    assert_eq!(resumed.sweep_count(), 5);
    run.run(7);
    resumed.run(7);
    assert_eq!(run.mc().0, resumed.mc().0);
    assert_eq!(run.context().rng, resumed.context().rng);
    resumed.write_checkpoint(&saved).unwrap();
    assert_eq!(
        Chain::resume(&saved, &params, &cfg, 8)
            .unwrap()
            .unwrap()
            .sweep_count(),
        12
    );
}

#[test]
fn constructor_and_phase_hooks_do_not_advance_the_saved_stream() {
    type Chain = Run<Walk, Stream>;
    let cfg = RunConfig {
        thermalization_sweeps: 3,
        measurement_sweeps: 16,
        binsize: 4,
        ..Default::default()
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.h5");
    let params = Params::new();
    for split in [1, 3, 6, 7, 10] {
        let mut a = Chain::new(&params, TaskId(1), RunId(2), &cfg, 8).unwrap();
        a.run(split);
        a.write_checkpoint(&path).unwrap();
        let mut b = Chain::resume(&path, &params, &cfg, 8).unwrap().unwrap();
        assert_eq!(a.task_id(), b.task_id());
        assert_eq!(a.run_id(), b.run_id());
        assert_eq!(a.sweep_count(), b.sweep_count());
        assert_eq!(a.sweeps_done(), b.sweeps_done());
        assert_eq!(
            a.context().rng.clone().next_u64(),
            b.context().rng.clone().next_u64()
        );
        assert!(Chain::resume(
            &path,
            &params,
            &RunConfig {
                binsize: 2,
                ..cfg.clone()
            },
            8
        )
        .is_err());
        while !a.is_complete() {
            assert_eq!(a.mc().0, b.mc().0);
            assert_eq!(a.context().phase(), b.context().phase());
            assert_eq!(a.step(), b.step());
        }
        assert_eq!(
            a.context().attempted_updates(),
            b.context().attempted_updates()
        );
        for run in [&a, &b] {
            let z = run.context().finalize_complex_measurements();
            let x = run.context().finalize_measurements();
            assert_eq!(z["z"].re.n_bins, 4);
            assert_eq!(z["z"].im.mean, -x["x"].mean);
        }
        let a = a.finalize(8);
        let b = b.finalize(8);
        let x = a.get("x").unwrap();
        let y = b.get("x").unwrap();
        assert_eq!(x.n_bins, y.n_bins);
        assert_eq!(x.mean.to_bits(), y.mean.to_bits());
        assert_eq!(x.stderr.to_bits(), y.stderr.to_bits());
        assert_eq!(
            a.get_array("pair").unwrap().elements[0].mean,
            b.get_array("pair").unwrap().elements[0].mean
        );
        assert_eq!(
            a.get_complex("z").unwrap().im.stderr,
            b.get_complex("z").unwrap().im.stderr
        );
        {
            let file = hdf5::File::open_rw(&path).unwrap();
            match split {
                1 => file.unlink("simulation/state").unwrap(),
                3 => file.unlink("metadata/checkpoint_scope").unwrap(),
                6 => file
                    .unlink("context/rank0000/measurements/observables/x/partial_bin_filling")
                    .unwrap(),
                7 => {
                    let rank = file.group("context/rank0000").unwrap();
                    rank.unlink("attempted_updates").unwrap();
                    rank.new_dataset_builder()
                        .with_data(&[14u8])
                        .create("attempted_updates")
                        .unwrap();
                }
                _ => file
                    .dataset("simulation/schema")
                    .unwrap()
                    .write_raw(b"walk/v2")
                    .unwrap(),
            }
        }
        assert!(Chain::resume(&path, &params, &cfg, 8).is_err());
    }
}
