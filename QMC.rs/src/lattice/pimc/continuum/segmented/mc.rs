#[cfg(feature = "hdf5")]
use super::super::mc::{bad, Record};
#[cfg(feature = "hdf5")]
use super::SectorCounts;
use super::{Model, Segmented, Worm};
use crate::adapters::carlo::required;
use crate::lattice::mc::to_carlo_error;
use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};

impl Segmented {
    #[cfg(feature = "hdf5")]
    fn validate_sector_counts(
        &self,
        warmup: SectorCounts,
        production: SectorCounts,
        remaining: usize,
        open: bool,
    ) -> Result<(), CarloError> {
        let budget = |counts: SectorCounts, left: usize| {
            u128::from(counts.closed) + u128::from(counts.open) + left as u128
        };
        let ready = remaining == 0 && warmup.switches >= 2;
        // After local burn-in, extra host thermalization or a failed round trip
        // can advance the path while both counters are frozen.
        let burn_in = budget(warmup, remaining);
        if burn_in != budget(self.warmup, self.remaining)
            || burn_in + budget(production, 0) > u128::from(u64::MAX)
            || (!ready && production != SectorCounts::default())
            || !production.can_end_in(open)
            || !(warmup.can_end_in(open) || (remaining == 0 && warmup.can_end_in(!open)))
        {
            return Err(bad());
        }
        Ok(())
    }

    fn params(p: &Params) -> Result<(Model, usize, bool, bool), CarloError> {
        let model = Model::params(p)?;
        model.validate().map_err(to_carlo_error)?;
        let burn_in: std::num::NonZeroUsize = required(p, "burn_in")?;
        let winding = p.contains("cycle_winding") && required::<bool>(p, "cycle_winding")?;
        let weighted = p.contains("weighted_swap") && required::<bool>(p, "weighted_swap")?;
        Ok((model, burn_in.get(), winding, weighted))
    }
}

impl FromParams for Segmented {
    fn from_params(p: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let (model, burn_in, winding, weighted) = Self::params(p)?;
        let chain = Self::from_topology(model, (0..model.particles).collect(), false, burn_in, rng)
            .map_err(to_carlo_error)?;
        Ok(Self {
            cycle_winding: winding,
            weighted_swap: weighted,
            ..chain
        })
    }

    fn validate_params(p: &Params) -> Result<(), CarloError> {
        Self::params(p).map(|_| ())
    }
}

#[cfg(feature = "hdf5")]
impl SectorCounts {
    fn record_fields(self) -> [u64; 3] {
        [self.closed, self.open, self.switches]
    }

    fn decode([closed, open, switches]: [u64; 3]) -> Result<Self, CarloError> {
        let steps = closed.checked_add(open).ok_or_else(bad)?;
        if steps == u64::MAX || switches > steps || switches / 2 > closed.min(open) {
            return Err(bad());
        }
        Ok(Self {
            closed,
            open,
            switches,
        })
    }

    // Switches alternate. With no switch every sample is in the final sector.
    fn can_end_in(self, open: bool) -> bool {
        let (last, other) = if open {
            (self.open, self.closed)
        } else {
            (self.closed, self.open)
        };
        if self.switches == 0 {
            other == 0
        } else {
            last >= self.switches.div_ceil(2)
        }
    }
}

// The original v1 JSON payload stays byte-compatible for local chains.
#[cfg(feature = "hdf5")]
const WINDING_TAG: &[u8] = b"cycle-winding-v1";
#[cfg(feature = "hdf5")]
const SWAP_TAG: &[u8] = b"weighted-swap-v1";

// FNV-1a trailer detects accidental changes even when the JSON still parses.
#[cfg(feature = "hdf5")]
pub(super) fn checksum(payload: &[u8]) -> [u8; 8] {
    payload
        .iter()
        .fold(0xcbf29ce484222325_u64, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
        })
        .to_le_bytes()
}

impl MonteCarlo for Segmented {
    type Rng = <Worm as MonteCarlo>::Rng;

    fn name(&self) -> &'static str {
        "ContinuumSegmented"
    }

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        let sampling = ctx.is_thermalized() || ctx.thermalization_sweeps() == 0;
        self.advance(&mut ctx.rng, sampling);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        if self.measurement().is_some() {
            self.worm.measure(ctx);
        }
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some("qmc.continuum.segmented.v1")
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        let mut bytes = serde_json::to_vec(&(
            self.worm.record(),
            &self.seam,
            self.remaining,
            self.warmup.record_fields(),
            self.production.record_fields(),
        ))
        .map_err(|e| CarloError::CheckpointCorrupted {
            detail: e.to_string(),
        })?;
        if self.cycle_winding {
            bytes.extend_from_slice(WINDING_TAG);
        }
        if self.weighted_swap {
            bytes.extend_from_slice(SWAP_TAG);
        }
        bytes.extend_from_slice(&checksum(&bytes));
        Ok(bytes)
    }

    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        let (bytes, trailer) = bytes.split_at(bytes.len().checked_sub(8).ok_or_else(bad)?);
        if checksum(bytes) != trailer {
            return Err(bad());
        }
        let weighted = bytes.strip_suffix(SWAP_TAG);
        if weighted.is_some() != self.weighted_swap {
            return Err(bad());
        }
        let bytes = weighted.unwrap_or(bytes);
        let tagged = bytes.strip_suffix(WINDING_TAG);
        if tagged.is_some() != self.cycle_winding {
            return Err(bad());
        }
        let bytes = tagged.unwrap_or(bytes);
        type State = (Record, Vec<i64>, usize, [u64; 3], [u64; 3]);
        let (record, seam, remaining, warmup, production): State =
            serde_json::from_slice(bytes).map_err(|_| bad())?;
        let (path, potential, accepted) = self.worm.decode(record)?;
        let warmup = SectorCounts::decode(warmup)?;
        let production = SectorCounts::decode(production)?;
        self.validate_sector_counts(warmup, production, remaining, path.open)?;
        let d = self.worm.model.dimensions;
        // Images must survive conversion to f64. With at most 1024 particles
        // this bound also keeps winding sums safe in any permutation order.
        const IMAGE_LIMIT: u64 = 1 << 53;
        if seam.len() != self.seam.len()
            || (path.open && seam[..d].iter().any(|&x| x != 0))
            || seam.iter().any(|x| x.unsigned_abs() >= IMAGE_LIMIT)
            || path
                .beads
                .iter()
                .any(|x| x.abs() / self.worm.model.length >= IMAGE_LIMIT as f64)
        {
            return Err(bad());
        }
        for (axis, &w) in path.winding.iter().enumerate() {
            let mut sum = 0_i64;
            for &image in seam[axis..].iter().step_by(d) {
                sum = sum.checked_add(image).ok_or_else(bad)?;
            }
            if !path.open && sum != w {
                return Err(bad());
            }
        }
        self.worm.path = path;
        self.worm.potential = potential;
        self.worm.accepted = accepted;
        self.seam = seam;
        self.remaining = remaining;
        self.warmup = warmup;
        self.production = production;
        Ok(())
    }
}
