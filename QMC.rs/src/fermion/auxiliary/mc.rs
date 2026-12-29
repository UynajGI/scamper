use super::{AuxiliaryModel, FieldSampler};
use carlo_rs::{Context, MonteCarlo};
use rand_xoshiro::Xoshiro256PlusPlus;

#[cfg(feature = "hdf5")]
fn corrupt(e: impl std::fmt::Display) -> carlo_rs::CarloError {
    carlo_rs::CarloError::CheckpointCorrupted {
        detail: e.to_string(),
    }
}

impl<M: AuxiliaryModel> MonteCarlo for FieldSampler<M> {
    type Rng = Xoshiro256PlusPlus;

    fn check_runtime(&self) -> Result<(), carlo_rs::CarloError> {
        self.status()
            .map_err(|error| carlo_rs::CarloError::InvalidConfig {
                field: "FieldSampler.runtime".into(),
                reason: error.to_string(),
            })
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some("qmc.fermion.auxiliary.v1")
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, carlo_rs::CarloError> {
        serde_json::to_vec(&self.checkpoint().map_err(corrupt)?).map_err(corrupt)
    }

    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), carlo_rs::CarloError> {
        self.restore(serde_json::from_slice(bytes).map_err(corrupt)?)
            .map_err(corrupt)
    }

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        for _ in 0..self.attempts {
            if let Err(e) = self.step(&mut ctx.rng) {
                self.error = Some(e);
                break;
            }
        }
    }
    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        if self.error.is_some() {
            return;
        }
        let (n, d) = self.config.spins.density_and_double_occupancy();
        let sign = self.config.sign;
        ctx.measure("AuxSign", sign);
        ctx.measure("AuxDensitySigned", sign * n);
        ctx.measure("AuxDoubleSigned", sign * d);
    }
}
