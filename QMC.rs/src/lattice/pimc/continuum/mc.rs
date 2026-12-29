use super::{Model, Worm};
use crate::adapters::carlo::required;
use crate::lattice::mc::to_carlo_error;
use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

impl Model {
    pub(super) fn params(p: &Params) -> Result<Self, CarloError> {
        Ok(Self {
            particles: required(p, "particles")?,
            slices: required(p, "slices")?,
            dimensions: required(p, "dimensions")?,
            length: required(p, "length")?,
            beta: required(p, "beta")?,
            lambda: required(p, "lambda")?,
            spring: required(p, "spring")?,
            bias: required(p, "bias")?,
        })
    }
    #[cfg(feature = "hdf5")]
    fn identity(&self) -> [u64; 8] {
        [
            self.particles as u64,
            self.slices as u64,
            self.dimensions as u64,
            self.length.to_bits(),
            self.beta.to_bits(),
            self.lambda.to_bits(),
            self.spring.to_bits(),
            self.bias.to_bits(),
        ]
    }
}
impl FromParams for Worm {
    fn from_params(p: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::new(Model::params(p)?, rng).map_err(to_carlo_error)
    }
    fn validate_params(p: &Params) -> Result<(), CarloError> {
        Model::params(p)?.validate().map_err(to_carlo_error)
    }
}

impl MonteCarlo for Worm {
    type Rng = Xoshiro256PlusPlus;
    fn name(&self) -> &'static str {
        "ContinuumWorm"
    }
    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.step(&mut ctx.rng);
    }
    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.measure("WormAccepted", f64::from(self.accepted));
        ctx.measure("WormClosed", f64::from(!self.path.open));
        ctx.measure("WormOpen", f64::from(self.path.open));
        ctx.measure("WormKineticZ", self.path.kinetic().unwrap_or_default());
        ctx.measure("WormPotentialZ", self.potential().unwrap_or_default());
        ctx.measure(
            "WormSuperfluidZ",
            self.superfluid_fraction().unwrap_or_default(),
        );
        ctx.measure("WormCondensateG", self.g1_numerator(|_| true));
        // Equal-volume slabs in signed x, integrated over transverse axes.
        let r = self.displacement();
        for i in 0..16 {
            let hit = r.as_ref().is_some_and(|x| {
                ((x[0] / self.model.length + 0.5).rem_euclid(1.) * 16.) as usize == i
            });
            ctx.measure(
                &format!("WormG1Slab{i}"),
                if hit { 16. / self.model.bias } else { 0. },
            );
        }
    }
    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some("qmc.continuum.worm.v1")
    }
    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        serde_json::to_vec(&self.record()).map_err(|e| CarloError::CheckpointCorrupted {
            detail: e.to_string(),
        })
    }
    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        let record = serde_json::from_slice(bytes).map_err(|_| bad())?;
        let (path, potential, accepted) = self.decode(record)?;
        self.path = path;
        self.potential = potential;
        self.accepted = accepted;
        Ok(())
    }
}

#[cfg(feature = "hdf5")]
pub(super) type Record = ([u64; 8], Vec<usize>, bool, Vec<i64>, Vec<u64>, u64, bool);

#[cfg(feature = "hdf5")]
pub(super) fn bad() -> CarloError {
    CarloError::CheckpointCorrupted {
        detail: "invalid continuum worm state or model mismatch".into(),
    }
}

#[cfg(feature = "hdf5")]
impl Worm {
    pub(super) fn record(&self) -> Record {
        let p = &self.path;
        // Encode bits so a round trip preserves even the MH decision boundary.
        let bits = p.beads.iter().chain(&p.end).map(|v| v.to_bits()).collect();
        (
            self.model.identity(),
            p.permutation.clone(),
            p.open,
            p.winding.clone(),
            bits,
            p.kinetic.to_bits(),
            self.accepted,
        )
    }

    pub(super) fn decode(&self, record: Record) -> Result<(super::Path, f64, bool), CarloError> {
        let (id, permutation, open, winding, bits, k, accepted) = record;
        let mut sorted = permutation.clone();
        sorted.sort_unstable();
        let n = self.path.beads.len();
        if id != self.model.identity()
            || sorted.into_iter().ne(0..self.model.particles)
            || winding.len() != self.model.dimensions
            || bits.len() != n + self.model.dimensions
            || !f64::from_bits(k).is_finite()
            || bits.iter().any(|&v| !f64::from_bits(v).is_finite())
        {
            return Err(bad());
        }
        let mut beads: Vec<_> = bits.into_iter().map(f64::from_bits).collect();
        let end = beads.split_off(n);
        let path = super::Path {
            beads,
            end,
            permutation,
            open,
            winding,
            kinetic: f64::from_bits(k),
        };
        let v = self.model.potential(&path);
        if !v.is_finite() {
            return Err(bad());
        }
        Ok((path, v, accepted))
    }
}
