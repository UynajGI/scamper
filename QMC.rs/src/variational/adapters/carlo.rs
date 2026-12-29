//! Carlo.rs `MonteCarlo` integration for [`VmcKernel`].
//!
//! Integration route: a direct `impl MonteCarlo for VmcKernel<W>` driven via
//! [`Run::from_parts`](carlo_rs::Run::from_parts), not `FromParams`. A
//! generic `W: WaveFunctionParams` cannot be constructed from a `Params`
//! map without an ansatz registry, and Carlo.rs provides `from_parts`
//! precisely for "models with closures, shared datasets or other
//! non-`Params` construction paths". The worm/lattice solvers keep
//! `FromParams` because their models are string-addressable; the
//! variational family is a typed API.
//!
//! Observable contract (weighted quantities follow the DESIGN.md
//! convention — accumulate `(x·w, w)` pairs as separate observables, form
//! ratios in postprocessing; L0 VMC weights are uniform, so plain means
//! suffice):
//!
//! - `LocalEnergy`, `LocalEnergySquared`, `EnergyPerParticle`,
//!   `LogGradSquared` — one sample per walker per measurement sweep;
//! - acceptance statistics flow through the context attempt clocks.

use carlo_rs::{Context, MonteCarlo, RngPhase, RunPhase};

use super::super::kernel::{GfmcKernel, VmcKernel};
use super::super::wavefunction::{Positions, WaveFunctionParams};

/// Carlo.rs-visible name of the variational Metropolis kernel.
pub const VARIATIONAL_METROPOLIS_NAME: &str = "VariationalMetropolis";

impl<W: WaveFunctionParams<Config = Positions>> MonteCarlo for VmcKernel<W> {
    type Rng = rand_xoshiro::Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        let phase = rng_phase(ctx.phase());
        self.sweep_with_phase(&mut ctx.rng, phase);
        let (attempts, accepts) = self.drain_move_counters();
        ctx.record_attempts(attempts);
        ctx.record_accepted_moves(accepts);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let n_particles = self.n_particles() as f64;
        self.measure_population(|sample| {
            ctx.measure("LocalEnergy", sample.value);
            ctx.measure("LocalEnergySquared", sample.value * sample.value);
            ctx.measure("EnergyPerParticle", sample.value / n_particles);
            ctx.measure("LogGradSquared", sample.log_grad_squared);
        });
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some("qmc/vmc/typed-v1")
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, carlo_rs::CarloError> {
        serde_json::to_vec(&(std::any::type_name::<W>(), self.save_snapshot()))
            .map_err(crate::adapters::carlo::corrupt)
    }

    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), carlo_rs::CarloError> {
        use crate::adapters::carlo::corrupt;
        let (kind, state): (String, serde_json::Value) =
            serde_json::from_slice(bytes).map_err(corrupt)?;
        if kind != std::any::type_name::<W>() {
            return Err(corrupt("VMC wave function type mismatch"));
        }
        self.load_snapshot(&state).map_err(corrupt)
    }

    fn name(&self) -> &'static str {
        VARIATIONAL_METROPOLIS_NAME
    }
}

/// Map the scheduler's run phase onto the RNG-stream domain phase.
fn rng_phase(phase: RunPhase) -> RngPhase {
    match phase {
        RunPhase::Initialization => RngPhase::Initialization,
        RunPhase::Thermalization => RngPhase::Thermalization,
        RunPhase::Measurement => RngPhase::Measurement,
        RunPhase::Finished => RngPhase::Finished,
    }
}

impl<W: WaveFunctionParams<Config = Positions>> MonteCarlo for GfmcKernel<W> {
    type Rng = rand_xoshiro::Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.inner_mut()
            .step(&mut ctx.rng)
            .unwrap_or_else(|error| panic!("GFMC projection step failed: {error}"));
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let stats = *self.stats();
        ctx.measure("GfmcMixedEnergy", stats.mixed_energy());
        if stats.n_pure_samples > 0 {
            ctx.measure("GfmcPureEnergy", stats.pure_energy());
        }
        ctx.measure("GfmcPopulation", self.population() as f64);
        let acceptance = if stats.attempted_moves == 0 {
            0.0
        } else {
            stats.accepted_moves as f64 / stats.attempted_moves as f64
        };
        ctx.measure("GfmcAcceptance", acceptance);
        ctx.measure("GfmcNodeRejections", self.inner().node_rejections() as f64);
        ctx.measure("GfmcBirths", stats.total_births as f64);
        ctx.measure("GfmcDeaths", stats.total_deaths as f64);
    }

    fn name(&self) -> &'static str {
        super::super::kernel::GFMC_NAME
    }
}
