use super::{Arena, ComplexSlot, ComputeError, InvalidInput, ResidentSession, ShapeOverflow};
use crate::compute::{
    fft::{FftDirection, FftNormalization, FftPlan},
    Complex64,
};

struct FftDimensions {
    #[cfg(feature = "cuda")]
    volume: usize,
    elements: usize,
}

impl FftDimensions {
    fn new(shape: &[usize], batch: usize, slot_elements: usize) -> Result<Self, ComputeError> {
        if !(1..=3).contains(&shape.len()) || shape.contains(&0) || batch == 0 {
            return Err(InvalidInput("invalid resident FFT dimensions"));
        }
        let volume = shape
            .iter()
            .try_fold(1usize, |n, &axis| n.checked_mul(axis).ok_or(ShapeOverflow))?;
        let elements = volume.checked_mul(batch).ok_or(ShapeOverflow)?;
        if elements != slot_elements {
            return Err(InvalidInput("resident FFT length mismatch"));
        }
        Ok(Self {
            #[cfg(feature = "cuda")]
            volume,
            elements,
        })
    }
}

impl ResidentSession {
    /// In-place transforms of contiguous tensors. The batch dimension is never transformed.
    pub fn fft(
        &mut self,
        slot: ComplexSlot,
        shape: &[usize],
        batch: usize,
        direction: FftDirection,
        normalization: FftNormalization,
        workspace_limit_bytes: usize,
    ) -> Result<(), ComputeError> {
        let slot = slot.0;
        self.check(slot, true)?;
        let dimensions = FftDimensions::new(shape, batch, slot.len / 2)?;
        match &mut self.arena {
            Arena::Cpu(data) => {
                let plan = FftPlan::new(&self.context, shape, &[0, 1, 2][..shape.len()])?;
                let (line, temp) = plan.scratch_lengths();
                let count = dimensions
                    .elements
                    .checked_add(line)
                    .and_then(|n| n.checked_add(temp))
                    .ok_or(ShapeOverflow)?;
                let bytes = count
                    .checked_mul(size_of::<Complex64>())
                    .and_then(|n| n.checked_add(plan.storage_bytes()))
                    .ok_or(ShapeOverflow)?;
                if bytes > workspace_limit_bytes {
                    return Err(ComputeError::BudgetExceeded {
                        requested: bytes,
                        available: workspace_limit_bytes,
                    });
                }
                let _memory = self.context.reserve::<Complex64>(count)?;
                let mut work = Vec::new();
                work.try_reserve_exact(count)
                    .map_err(|e| ComputeError::Execution(e.to_string()))?;
                let pairs = data[slot.range()].as_chunks_mut::<2>().0;
                work.extend(pairs.iter().map(|&[re, im]| Complex64::new(re, im)));
                work.resize(count, Complex64::default());
                let (values, scratch) = work.split_at_mut(dimensions.elements);
                let (line, temp) = scratch.split_at_mut(line);
                plan.transform_blocks(values, direction, normalization, line, temp);
                for (pair, z) in pairs.iter_mut().zip(values) {
                    *pair = [z.re, z.im];
                }
            }
            #[cfg(feature = "cuda")]
            Arena::Cuda(device) => {
                let mut axes = [0; 3];
                axes[..shape.len()].copy_from_slice(shape);
                let held = self.fft_memory.as_ref().map_or(0, |m| m.bytes());
                let mut args = [
                    slot.offset as u64,
                    axes[0] as u64,
                    axes[1] as u64,
                    batch as u64,
                    axes[2] as u64,
                    (direction == FftDirection::Inverse) as u64,
                    normalization.scale(direction, dimensions.volume).to_bits(),
                    held.min(workspace_limit_bytes) as u64,
                ];
                // A short budget returns the required size before the slot is mutated.
                match device.resident_fft(args) {
                    Err(ComputeError::BudgetExceeded { requested, .. }) => {
                        if requested > workspace_limit_bytes {
                            return Err(ComputeError::BudgetExceeded {
                                requested,
                                available: workspace_limit_bytes,
                            });
                        }
                        let mut growth = self
                            .context
                            .reserve_bytes(requested.checked_sub(held).ok_or(ShapeOverflow)?)?;
                        if let Some(held) = &mut self.fft_memory {
                            held.bytes += growth.bytes;
                            growth.bytes = 0;
                        } else {
                            self.fft_memory = Some(growth);
                        }
                        args[7] = requested as u64;
                        device.resident_fft(args)?;
                    }
                    other => other?,
                }
            }
        }
        self.stats.operations = self.stats.operations.saturating_add(1);
        Ok(())
    }
}
