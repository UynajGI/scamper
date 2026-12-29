//! Carlo lifecycle and physical checkpoint adapter for integer FCIQMC.

use carlo_rs::{Context, MonteCarlo};
use rand_xoshiro::Xoshiro256PlusPlus;

use super::{
    FciqmcKernel, FockHamiltonian, POPULATION, PROJECTED_DENOMINATOR, PROJECTED_NUMERATOR, SHIFT,
};

impl<H: FockHamiltonian> MonteCarlo for FciqmcKernel<H> {
    type Rng = Xoshiro256PlusPlus;

    fn check_runtime(&self) -> Result<(), carlo_rs::CarloError> {
        self.status()
            .map_err(|error| carlo_rs::CarloError::InvalidConfig {
                field: "FCIQMC.runtime".into(),
                reason: error.to_string(),
            })
    }

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        if let Ok(stats) = self.step(&mut ctx.rng) {
            ctx.record_attempts(stats.spawn_attempts);
        }
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        if self.failure.is_none() {
            ctx.measure(PROJECTED_NUMERATOR, self.projected.numerator);
            ctx.measure(PROJECTED_DENOMINATOR, self.projected.denominator);
            ctx.measure(POPULATION, self.population as f64);
            ctx.measure(SHIFT, self.shift);
        }
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some(super::FCIQMC_CHECKPOINT_FORMAT)
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, carlo_rs::CarloError> {
        self.checkpoint(&self.hamiltonian.checkpoint_id())
            .map(|state| state.to_string().into_bytes())
            .map_err(checkpoint_error)
    }

    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), carlo_rs::CarloError> {
        let state = serde_json::from_slice(bytes).map_err(checkpoint_error)?;
        self.restore(&self.hamiltonian.checkpoint_id(), &state)
            .map_err(checkpoint_error)
    }

    fn name(&self) -> &'static str {
        "FCIQMC"
    }
}

#[cfg(feature = "hdf5")]
fn checkpoint_error(error: impl std::fmt::Display) -> carlo_rs::CarloError {
    carlo_rs::CarloError::CheckpointCorrupted {
        detail: error.to_string(),
    }
}
