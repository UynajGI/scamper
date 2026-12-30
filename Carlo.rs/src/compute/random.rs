//! Random access to logical draws, independent of worker assignment and retries.

use rand_core::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;

use super::{ComputeContext, ComputeError};
use crate::RngStreamKey;

/// One logical draw. Use distinct, stable `sample` IDs for descendant lineages
/// and application-defined `purpose` IDs for e.g. proposals and acceptance.
/// Changing a distribution or consuming more words within one event cannot
/// shift the next event: advance `draw` once per logical variate, not per word.
#[derive(Debug, Clone, Copy)]
pub struct RngEvent {
    pub key: RngStreamKey,
    pub step: u64,
    pub sample: u64,
    pub purpose: u64,
    pub draw: u64,
}

impl RngEvent {
    /// Versions both the event derivation and the distribution algorithms.
    /// Independent of the legacy continuous RNG checkpoint format.
    pub const VERSION: u32 = 1;

    /// Start this event at word zero. V1 folds the entire logical parent key
    /// (including its substream) before allocating coordinates in a fresh key.
    pub fn rng(self) -> Xoshiro256PlusPlus {
        let parent = self.key.with_thread(0).seed();
        let domain = 0x4556_4E54_0000_0000 | u64::from(Self::VERSION);
        RngStreamKey::new(parent ^ domain)
            .with_task(self.step)
            .with_run(self.sample)
            .with_chain(self.purpose)
            .with_replica(self.draw)
            .seeded()
    }

    /// First raw integer of the event.
    pub fn u64(self) -> u64 {
        self.rng().next_u64()
    }

    /// Uniform on [0, 1), using the high 53 bits of word zero.
    pub fn uniform(self) -> f64 {
        unit(self.u64())
    }

    /// Standard normal by Box-Muller. Always use words zero and one; never
    /// cache the second variate across logical draws.
    pub fn normal(self) -> f64 {
        let mut rng = self.rng();
        let radius = (-2.0 * (-unit(rng.next_u64())).ln_1p()).sqrt();
        let angle = std::f64::consts::TAU * unit(rng.next_u64());
        radius * angle.cos()
    }

    /// Bernoulli trial with success probability `p`.
    pub fn bernoulli(self, p: f64) -> Result<bool, ComputeError> {
        if !p.is_finite() {
            return Err(ComputeError::NonFinite("Bernoulli probability"));
        }
        if !(0.0..=1.0).contains(&p) {
            return Err(ComputeError::InvalidInput("probability outside [0, 1]"));
        }
        // Compare on the full 64-bit grid, including for rare outcomes.
        let threshold = (p * (1_u128 << 64) as f64) as u64;
        Ok(p == 1.0 || self.u64() < threshold)
    }

    /// Unbiased integer in 0..upper. Reject the first 2^64 mod upper values;
    /// rejection number k consumes word k, local to this event only.
    pub fn index(self, upper: u64) -> Result<u64, ComputeError> {
        if upper == 0 {
            return Err(ComputeError::InvalidInput("empty random index range"));
        }
        let threshold = upper.wrapping_neg() % upper;
        let mut rng = self.rng();
        loop {
            let word = rng.next_u64();
            if word >= threshold {
                return Ok(word % upper);
            }
        }
    }

    /// Fill one caller-sized window starting at this absolute sample ID.
    /// Only `sample` varies. The callback must be free of observable side
    /// effects; on error only the successful prefix is copied to `output`.
    pub fn fill_samples<T: Send>(
        self,
        ctx: &ComputeContext,
        output: &mut [T],
        sample: impl Fn(Self) -> Result<T, ComputeError> + Sync + Send,
    ) -> Result<(), ComputeError> {
        if output.is_empty() {
            return Ok(());
        }
        self.sample
            .checked_add((output.len() - 1) as u64)
            .ok_or(ComputeError::ShapeOverflow)?;
        let _reservation = ctx.reserve::<Result<T, ComputeError>>(output.len())?;
        let values = ctx.map_indexed(output.len(), |i| {
            sample(Self {
                sample: self.sample + i as u64,
                ..self
            })
        });
        for (slot, value) in output.iter_mut().zip(values) {
            *slot = value?;
        }
        Ok(())
    }
}

fn unit(word: u64) -> f64 {
    (word >> 11) as f64 * (1.0 / (1_u64 << 53) as f64)
}
