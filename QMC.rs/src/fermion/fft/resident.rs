use carlo_rs::compute::resident::{
    ComplexSlot, ResidentBackend, ResidentSession, ResidentStats, Slot,
};
use carlo_rs::compute::MemoryReservation;

use super::{
    Complex64, ComputeContext, ComputeError, FftDirection, FftNormalization, FftValue,
    FourierKernel, C64, SPINS,
};

/// Reusable storage for a fixed spatial shape and number of independent amplitudes.
/// The session owns the two complex buffers and both real diagonals.
#[derive(Debug)]
pub struct ResidentForwardBatch {
    session: ResidentSession,
    shape: Vec<usize>,
    batch: usize,
    workspace_limit_bytes: usize,
    buffers: [ComplexSlot; 2],
    kinetic: Slot,
    potential: Slot,
    factors: Vec<f64>,
    _staging: MemoryReservation,
}

impl ResidentForwardBatch {
    /// Cumulative session operations and explicit transfers, including previous calls.
    pub fn stats(&self) -> ResidentStats {
        self.session.stats()
    }

    fn upload_diagonal(&mut self, slot: Slot, diagonal: &[f64]) -> Result<(), ComputeError> {
        for block in self.factors.chunks_exact_mut(diagonal.len()) {
            block.copy_from_slice(diagonal);
        }
        self.session.upload(slot, &self.factors)
    }

    fn transform(
        &mut self,
        slot: ComplexSlot,
        direction: FftDirection,
    ) -> Result<(), ComputeError> {
        self.session.fft(
            slot,
            &self.shape,
            self.batch,
            direction,
            FftNormalization::Inverse,
            self.workspace_limit_bytes,
        )
    }
}

impl FourierKernel {
    /// Prepare an explicit CPU or single-device CUDA session without backend fallback.
    /// The FFT workspace limit is separate from the arena and host staging storage.
    pub fn prepare_resident_forward(
        &self,
        ctx: &ComputeContext,
        backend: ResidentBackend,
        batch: usize,
        workspace_limit_bytes: usize,
    ) -> Result<ResidentForwardBatch, ComputeError> {
        let dims = self.grid.dims();
        if !(1..=3).contains(&dims.len()) || batch == 0 {
            return Err(ComputeError::InvalidInput(
                "invalid worldline FFT dimensions",
            ));
        }
        let len = self
            .site_count()
            .checked_mul(batch)
            .ok_or(ComputeError::ShapeOverflow)?;
        // Per amplitude element: two complex slots and two real factors in the arena,
        // plus one real factor and either the upload or readback pair on the host.
        let capacity = len.checked_mul(6).ok_or(ComputeError::ShapeOverflow)?;
        let mut session = ctx.resident(backend, capacity)?;
        let staging = ctx.reserve::<[f64; 3]>(len)?;
        Ok(ResidentForwardBatch {
            buffers: [
                session.allocate_complex(len)?,
                session.allocate_complex(len)?,
            ],
            kinetic: session.allocate(len)?,
            potential: session.allocate(len)?,
            session,
            // MomentumGrid axis 0 is contiguous; Carlo's last axis is contiguous.
            shape: dims.iter().rev().copied().collect(),
            batch,
            workspace_limit_bytes,
            factors: vec![0.0; len],
            _staging: staging,
        })
    }

    /// Apply the complex transfer matrices in `slices` order to contiguous momentum
    /// vectors `amplitudes[lane * sites + k]`, all with the same spin and fields.
    /// Each index applies one transfer: for [`Self::forward_messages`] omit the
    /// terminal index. Only the final result is read back. Errors leave the input intact.
    pub fn forward_batch_resident(
        &self,
        plan: &mut ResidentForwardBatch,
        spin: usize,
        slices: &[usize],
        amplitudes: &mut [C64],
    ) -> Result<(), ComputeError> {
        if !plan.shape.iter().eq(self.grid.dims().iter().rev()) {
            return Err(ComputeError::InvalidInput(
                "FFT shape does not match momentum grid",
            ));
        }
        if amplitudes.len() != plan.factors.len() {
            return Err(ComputeError::InvalidInput(
                "worldline batch length mismatch",
            ));
        }
        if spin >= SPINS || slices.is_empty() || slices.iter().any(|&slice| slice >= self.slices) {
            return Err(ComputeError::InvalidInput(
                "invalid worldline spin or slices",
            ));
        }

        let [mut current, mut next] = plan.buffers;
        let input: Vec<_> = amplitudes
            .iter()
            .map(|z| Complex64::new(z.re, z.im))
            .collect();
        plan.session.upload_complex(current, &input)?;
        drop(input);
        plan.upload_diagonal(plan.kinetic, &self.half_kinetic)?;
        for &slice in slices {
            let start = self.slot(slice, spin);
            plan.upload_diagonal(
                plan.potential,
                &self.weight[start..start + self.site_count()],
            )?;
            // T = D F^{-1} W F D. The V in F(What) = V W cancels Eq. (15)'s
            // explicit 1/V, leaving just the inverse FFT normalization.
            plan.session.scale_complex(next, current, plan.kinetic)?;
            plan.transform(next, FftDirection::Forward)?;
            plan.session.scale_complex(current, next, plan.potential)?;
            plan.transform(current, FftDirection::Inverse)?;
            plan.session.scale_complex(next, current, plan.kinetic)?;
            std::mem::swap(&mut current, &mut next);
        }
        let output = plan.session.download_complex(current)?;
        for (dst, z) in amplitudes.iter_mut().zip(output) {
            *dst = C64::from_complex(z);
        }
        Ok(())
    }
}
