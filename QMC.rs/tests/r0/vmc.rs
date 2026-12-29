//! Independent consumer of the native walker snapshot and Carlo's HDF5 envelope.
use super::*;
use carlo_rs::{CarloError, CheckpointScope, MonteCarlo};
use qmc_rs::variational::VMC_CHECKPOINT_FORMAT;
use rand::Rng as _;

struct SavedTrap(VmcKernel<GaussianTrap>);
impl MonteCarlo for SavedTrap {
    type Rng = Rng;
    fn sweep(&mut self, ctx: &mut Context<Rng>) {
        self.0.sweep(ctx);
    }
    fn measure(&mut self, ctx: &mut Context<Rng>) {
        self.0.measure(ctx);
    }
    fn checkpoint_schema() -> Option<&'static str> {
        Some(VMC_CHECKPOINT_FORMAT)
    }
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        serde_json::to_vec(&self.0.save_snapshot()).map_err(corrupt)
    }
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        self.0
            .load_snapshot(&serde_json::from_slice(bytes).map_err(corrupt)?)
            .map_err(corrupt)
    }
}
fn corrupt(error: impl std::fmt::Display) -> CarloError {
    CarloError::CheckpointCorrupted {
        detail: error.to_string(),
    }
}

#[test]
fn vmc_resume_preserves_walkers_clocks_and_bins() {
    type Chain = Run<SavedTrap, Rng>;
    let config = RunConfig {
        thermalization_sweeps: 3,
        ..config()
    };
    let start = || {
        Chain::from_parts(
            Context::new_with_binsize(Rng::seed_from_u64(SEED), 3, 3),
            SavedTrap(trap(42)),
            TaskId(3),
            RunId(7),
            config.clone(),
        )
    };
    assert_eq!(
        Chain::restorable_checkpoint_scope(),
        CheckpointScope::ModelState
    );
    for split in [2, 3, 7, 9] {
        let mut straight = start();
        let mut first = start();
        straight.run(split);
        first.run(split);
        let path =
            std::env::temp_dir().join(format!("qmc-r0-vmc-{}-{split}.h5", std::process::id()));
        first.write_checkpoint(&path).unwrap();
        drop(first);
        let mut second = Chain::resume_from_parts(&path, SavedTrap(trap(999)), &config)
            .unwrap()
            .unwrap();
        assert!(Run::resume_from_parts(&path, trap(42), &config).is_err());
        std::fs::remove_file(path).unwrap();
        assert_eq!((second.task_id(), second.run_id()), (TaskId(3), RunId(7)));
        loop {
            assert_eq!(
                straight.mc().0.save_snapshot(),
                second.mc().0.save_snapshot()
            );
            assert_eq!(straight.context().phase(), second.context().phase());
            assert_eq!(straight.sweep_count(), second.sweep_count());
            if straight.is_complete() {
                break;
            }
            assert_eq!(straight.step(), second.step());
        }
        assert_eq!(
            straight.context_mut().rng.next_u64(),
            second.context_mut().rng.next_u64()
        );
        assert_eq!(
            columns(straight.finalize(SEED)),
            columns(second.finalize(SEED))
        );
    }
}
