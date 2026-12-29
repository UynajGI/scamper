#[cfg(feature = "hdf5")]
use super::super::{super::mc::bad, mc::checksum};
use super::{Segmented, WindingBiased};
use crate::adapters::carlo::required;
use crate::lattice::mc::to_carlo_error;
use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};

fn bias(p: &Params) -> Result<f64, CarloError> {
    let b = required(p, "winding_log_bias")?;
    WindingBiased::validate_bias(b).map_err(to_carlo_error)?;
    Ok(b)
}
impl FromParams for WindingBiased {
    fn from_params(p: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let b = bias(p)?;
        let chain = Segmented::from_params(p, rng)?;
        Ok(Self { chain, b })
    }
    fn validate_params(p: &Params) -> Result<(), CarloError> {
        bias(p)?;
        Segmented::validate_params(p)
    }
}
#[cfg(feature = "hdf5")]
const TAG: &[u8] = b"winding-biased-v1";
impl MonteCarlo for WindingBiased {
    type Rng = <Segmented as MonteCarlo>::Rng;
    fn name(&self) -> &'static str {
        "ContinuumWindingBiased"
    }
    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        let sampling = ctx.is_thermalized() || ctx.thermalization_sweeps() == 0;
        self.advance(&mut ctx.rng, sampling);
    }
    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let Some(v) = self.measurement() else {
            return;
        };
        ctx.measure("WBWeight", v.weight);
        ctx.measure("WBClosed", v.closed);
        ctx.measure("WBOpen", v.open);
        ctx.measure("WBKineticZ", v.kinetic_z);
        ctx.measure("WBPotentialZ", v.potential_z);
        ctx.measure("WBEnergyZ", v.energy_z());
        ctx.measure("WBSuperfluidZ", v.superfluid_z);
        ctx.measure("WBWindingSquaredZ", v.winding_squared_z);
        ctx.measure("WBCondensateG", v.g1_numerator(|_| true));
        let r = v.worm.displacement();
        for i in 0..16 {
            let hit = r.as_ref().is_some_and(|x| {
                ((x[0] / v.worm.model.length + 0.5).rem_euclid(1.) * 16.) as usize == i
            });
            ctx.measure(
                &format!("WBG1Slab{i}"),
                if hit { 16. / v.worm.model.bias } else { 0. },
            );
        }
    }
    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some("qmc.continuum.winding-biased.v1")
    }
    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        let mut bytes = TAG.to_vec();
        bytes.extend_from_slice(&self.b.to_le_bytes());
        bytes.extend(self.chain.checkpoint_bytes()?);
        bytes.extend_from_slice(&checksum(&bytes));
        Ok(bytes)
    }
    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        let (body, trailer) = bytes.split_at(bytes.len().checked_sub(8).ok_or_else(bad)?);
        if checksum(body) != trailer {
            return Err(bad());
        }
        let inner = body
            .strip_prefix(TAG)
            .and_then(|x| x.strip_prefix(&self.b.to_le_bytes()))
            .ok_or_else(bad)?;
        // Inner restore validates the model, flags, counters and images before commit.
        self.chain.restore_checkpoint_bytes(inner)
    }
}
