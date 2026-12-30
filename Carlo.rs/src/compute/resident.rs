//! Real and complex operations on reusable storage. Slots are local to one session.
mod complex;
mod components;
pub mod kernel;
mod sparse;
pub mod streams;
mod transform;
pub use complex::{ComplexProduct, ComplexSlot};
pub use sparse::ResidentCsr;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::{Deserialize, Serialize};

use super::array::{compensated, finite};
use super::dense::DenseShape;
use super::{ComputeContext, ComputeError, MemoryReservation, RngEvent};
use ComputeError::{InvalidInput, ShapeOverflow};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidentBackend {
    Cpu,
    CudaNative,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Slot {
    offset: usize,
    len: usize,
    generation: usize,
}

impl Slot {
    fn range(self) -> std::ops::Range<usize> {
        self.offset..self.offset + self.len
    }
}

/// Occupancy is in f64 elements; bytes count explicit logical payloads only.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct ResidentStats {
    pub capacity: usize,
    pub used: usize,
    pub peak: usize,
    pub upload_bytes: u64,
    pub readback_bytes: u64,
    pub operations: u64,
}

#[derive(Debug)]
struct Allocation {
    slot: Slot,
    initialized: bool,
}

#[derive(Debug)]
enum Arena {
    Cpu(Vec<f64>),
    #[cfg(feature = "cuda")]
    Cuda(Box<super::cuda_dense::CudaDense>),
}

#[derive(Debug)]
pub struct ResidentSession {
    context: ComputeContext,
    arena: Arena,
    live: BTreeMap<usize, Allocation>,
    stats: ResidentStats,
    #[cfg(feature = "cuda")]
    fft_memory: Option<MemoryReservation>,
    _memory: MemoryReservation,
}

impl ComputeContext {
    pub fn resident(
        &self,
        backend: ResidentBackend,
        capacity: usize,
    ) -> Result<ResidentSession, ComputeError> {
        if capacity == 0 {
            return Err(InvalidInput("empty resident arena"));
        }
        if capacity > i32::MAX as usize {
            return Err(ShapeOverflow);
        }
        let staging = match backend {
            ResidentBackend::Cpu => 0,
            #[cfg(feature = "cuda")]
            ResidentBackend::CudaNative => capacity.min(8192),
            #[cfg(not(feature = "cuda"))]
            ResidentBackend::CudaNative => {
                return Err(ComputeError::Unsupported("resident CUDA requires cuda"))
            }
        };
        let memory = self.reserve::<f64>(capacity + staging)?;
        let arena = match backend {
            ResidentBackend::Cpu => {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(capacity)
                    .map_err(|e| ComputeError::Execution(e.to_string()))?;
                values.resize(capacity, 0.0);
                Arena::Cpu(values)
            }
            #[cfg(feature = "cuda")]
            ResidentBackend::CudaNative => Arena::Cuda(Box::new(
                super::cuda_dense::CudaDense::resident(capacity, self.cuda_ordinal())?,
            )),
            #[cfg(not(feature = "cuda"))]
            ResidentBackend::CudaNative => unreachable!(),
        };
        Ok(ResidentSession {
            context: self.clone(),
            arena,
            live: BTreeMap::new(),
            stats: ResidentStats {
                capacity,
                ..ResidentStats::default()
            },
            #[cfg(feature = "cuda")]
            fft_memory: None,
            _memory: memory,
        })
    }
}

#[derive(Clone, Copy)]
enum Binary {
    Multiply,
    ScaleComplex,
    PowerSpectrum,
    Axpy(f64),
    Dot,
    Gemm(DenseShape, bool, bool),
    ColumnBatch(DenseShape, usize),
}

impl Binary {
    fn check(self, dst: Slot, a: Slot, b: Slot) -> Result<(), ComputeError> {
        if dst == a || dst == b {
            return Err(InvalidInput("resident destination aliases input"));
        }
        let valid = match self {
            Self::Gemm(s, _, _) | Self::ColumnBatch(s, _) => {
                let count = match self {
                    Self::ColumnBatch(_, batch) => batch,
                    _ => 1,
                };
                let product = |x: usize, y| {
                    x.checked_mul(y)
                        .and_then(|v| v.checked_mul(count))
                        .ok_or(ShapeOverflow)
                };
                (
                    product(s.rows, s.inner)?,
                    product(s.inner, s.cols)?,
                    product(s.rows, s.cols)?,
                ) == (a.len, b.len, dst.len)
            }
            Self::Dot => a.len == b.len && dst.len == 1,
            Self::ScaleComplex => a.len == dst.len && a.len / 2 == b.len,
            _ => a.len == b.len && dst.len == a.len,
        };
        if !valid {
            return Err(InvalidInput("resident operand shape mismatch"));
        }
        Ok(())
    }

    fn cpu(self, ctx: &ComputeContext, out: &mut [f64], a: &[f64], b: &[f64]) {
        match self {
            Self::Multiply => ctx.for_each_mut(out, |i, v| *v = a[i] * b[i]),
            Self::PowerSpectrum => ctx.for_each_mut(out, |i, v| {
                *v = if i.is_multiple_of(2) {
                    a[i].mul_add(a[i], a[i + 1] * a[i + 1])
                } else {
                    0.0
                };
            }),
            Self::ScaleComplex => ctx.for_each_mut(out, |i, v| *v = a[i] * b[i / 2]),
            Self::Axpy(alpha) => ctx.for_each_mut(out, |i, v| *v = alpha.mul_add(a[i], b[i])),
            Self::Dot => out[0] = compensated(a.iter().zip(b).map(|(x, y)| x * y)),
            Self::ColumnBatch(s, _) => ctx.for_each_mut(out, |i, v| {
                let row = i % s.rows;
                let col = (i / s.rows) % s.cols;
                let batch = i / (s.rows * s.cols);
                let left = batch * s.rows * s.inner + row;
                let right = (batch * s.cols + col) * s.inner;
                *v = compensated((0..s.inner).map(|k| a[left + k * s.rows] * b[right + k]));
            }),
            Self::Gemm(s, ta, tb) => ctx.for_each_mut(out, |i, v| {
                let row = i / s.cols;
                let col = i % s.cols;
                *v = compensated((0..s.inner).map(|k| {
                    let left = if ta {
                        k * s.rows + row
                    } else {
                        row * s.inner + k
                    };
                    let right = if tb {
                        col * s.inner + k
                    } else {
                        k * s.cols + col
                    };
                    a[left] * b[right]
                }));
            }),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda(
        self,
        device: &mut super::cuda_dense::CudaDense,
        dst: Slot,
        a: Slot,
        b: Slot,
    ) -> Result<(), ComputeError> {
        let mut args = [
            dst.offset as u64,
            a.offset as u64,
            b.offset as u64,
            a.len as u64,
            0,
            0,
            0,
            0,
        ];
        let tag = match self {
            Self::Multiply => b"MUL!",
            Self::ScaleComplex => b"ZSCM",
            Self::PowerSpectrum => {
                args[2] = 0;
                b"ZPWR"
            }
            Self::Axpy(alpha) => {
                args[6] = alpha.to_bits();
                b"AXPY"
            }
            Self::Dot => b"DOT!",
            Self::ColumnBatch(s, batch) => {
                args[3..].copy_from_slice(&[
                    s.rows as u64,
                    s.inner as u64,
                    s.cols as u64,
                    0,
                    batch as u64,
                ]);
                b"DGMB"
            }
            Self::Gemm(s, ta, tb) => {
                args[3..].copy_from_slice(&[
                    s.rows as u64,
                    s.inner as u64,
                    s.cols as u64,
                    ta as u64,
                    tb as u64,
                ]);
                b"GEMM"
            }
        };
        device.command(tag, args, &[])
    }
}

impl ResidentSession {
    pub fn name(&self) -> &str {
        match &self.arena {
            Arena::Cpu(_) => "carlo-cpu",
            #[cfg(feature = "cuda")]
            Arena::Cuda(device) => device.name(),
        }
    }

    pub fn stats(&self) -> ResidentStats {
        self.stats
    }

    /// First fit; a released range is immediately reusable in stream order.
    pub fn allocate(&mut self, len: usize) -> Result<Slot, ComputeError> {
        self.allocate_aligned(len, 1)
    }

    fn allocate_aligned(&mut self, len: usize, alignment: usize) -> Result<Slot, ComputeError> {
        static NEXT: AtomicUsize = AtomicUsize::new(1);
        if len == 0 {
            return Err(InvalidInput("empty resident slot"));
        }
        let mut offset = 0;
        let mut largest = 0;
        for entry in self.live.values() {
            let gap = entry.slot.offset.saturating_sub(offset);
            largest = largest.max(gap);
            if gap >= len {
                break;
            }
            offset = entry.slot.range().end.next_multiple_of(alignment);
        }
        let remaining = self.stats.capacity.saturating_sub(offset);
        if len > remaining {
            return Err(ComputeError::BudgetExceeded {
                requested: len.checked_mul(size_of::<f64>()).ok_or(ShapeOverflow)?,
                available: remaining.max(largest) * size_of::<f64>(),
            });
        }
        let generation = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| ShapeOverflow)?;
        let slot = Slot {
            offset,
            len,
            generation,
        };
        self.live.insert(
            offset,
            Allocation {
                slot,
                initialized: false,
            },
        );
        self.stats.used += len;
        self.stats.peak = self.stats.peak.max(self.stats.used);
        Ok(slot)
    }

    fn check(&self, slot: Slot, read: bool) -> Result<(), ComputeError> {
        let entry = self
            .live
            .get(&slot.offset)
            .filter(|e| e.slot == slot)
            .ok_or(InvalidInput("stale or foreign resident slot"))?;
        if read && !entry.initialized {
            return Err(InvalidInput("uninitialized resident slot"));
        }
        Ok(())
    }

    pub fn release(&mut self, slot: Slot) -> Result<(), ComputeError> {
        self.check(slot, false)?;
        self.live.remove(&slot.offset);
        self.stats.used -= slot.len;
        Ok(())
    }

    fn mark_written(&mut self, slot: Slot) {
        self.live
            .get_mut(&slot.offset)
            .expect("validated live slot")
            .initialized = true;
    }

    pub fn upload(&mut self, dst: Slot, values: &[f64]) -> Result<(), ComputeError> {
        self.check(dst, false)?;
        if values.len() != dst.len {
            return Err(InvalidInput("resident upload size mismatch"));
        }
        finite(values, "resident upload")?;
        match &mut self.arena {
            Arena::Cpu(data) => data[dst.range()].copy_from_slice(values),
            #[cfg(feature = "cuda")]
            Arena::Cuda(device) => device.command(
                b"PUT!",
                [dst.offset as u64, 0, 0, dst.len as u64, 0, 0, 0, 0],
                values,
            )?,
        }
        self.mark_written(dst);
        self.stats.upload_bytes = self
            .stats
            .upload_bytes
            .saturating_add(size_of_val(values) as u64);
        Ok(())
    }

    pub fn download(&mut self, src: Slot) -> Result<Vec<f64>, ComputeError> {
        self.check(src, true)?;
        let values = match &mut self.arena {
            Arena::Cpu(data) => data[src.range()].to_vec(),
            #[cfg(feature = "cuda")]
            Arena::Cuda(device) => device.download(src.offset, src.len)?,
        };
        self.stats.readback_bytes = self
            .stats
            .readback_bytes
            .saturating_add(size_of_val(values.as_slice()) as u64);
        finite(&values, "resident download")?;
        Ok(values)
    }

    pub fn uniform(&mut self, dst: Slot, event: RngEvent) -> Result<(), ComputeError> {
        self.check(dst, false)?;
        event
            .sample
            .checked_add((dst.len - 1) as u64)
            .ok_or(ShapeOverflow)?;
        match &mut self.arena {
            Arena::Cpu(data) => self.context.for_each_mut(&mut data[dst.range()], |i, x| {
                *x = RngEvent {
                    sample: event.sample + i as u64,
                    ..event
                }
                .uniform();
            }),
            #[cfg(feature = "cuda")]
            Arena::Cuda(device) => {
                const _: () = assert!(RngEvent::VERSION == 1);
                device.command(
                    b"RNG!",
                    [
                        dst.offset as u64,
                        event.key.with_thread(0).seed(),
                        event.step,
                        dst.len as u64,
                        event.sample,
                        event.purpose,
                        event.draw,
                        0,
                    ],
                    &[],
                )?;
            }
        }
        self.mark_written(dst);
        self.stats.operations = self.stats.operations.saturating_add(1);
        Ok(())
    }

    fn binary(&mut self, op: Binary, dst: Slot, a: Slot, b: Slot) -> Result<(), ComputeError> {
        self.check(dst, false)?;
        self.check(a, true)?;
        self.check(b, true)?;
        op.check(dst, a, b)?;
        match &mut self.arena {
            Arena::Cpu(data) => {
                let (before, tail) = data.split_at_mut(dst.offset);
                let (out, after) = tail.split_at_mut(dst.len);
                let read = |slot: Slot| -> &[f64] {
                    if slot.offset < dst.offset {
                        return &before[slot.range()];
                    }
                    let start = slot.offset - dst.range().end;
                    &after[start..start + slot.len]
                };
                op.cpu(&self.context, out, read(a), read(b));
            }
            #[cfg(feature = "cuda")]
            Arena::Cuda(device) => op.cuda(device, dst, a, b)?,
        }
        self.mark_written(dst);
        self.stats.operations = self.stats.operations.saturating_add(1);
        Ok(())
    }

    pub fn multiply(&mut self, dst: Slot, a: Slot, b: Slot) -> Result<(), ComputeError> {
        self.binary(Binary::Multiply, dst, a, b)
    }

    /// Multiply each complex element by one real factor, writing to a distinct slot.
    pub fn scale_complex(
        &mut self,
        dst: ComplexSlot,
        src: ComplexSlot,
        factors: Slot,
    ) -> Result<(), ComputeError> {
        self.binary(Binary::ScaleComplex, dst.0, src.0, factors)
    }

    /// Write |z|² + 0i to a distinct slot without transforming or normalizing the input.
    pub fn power_spectrum(
        &mut self,
        dst: ComplexSlot,
        src: ComplexSlot,
    ) -> Result<(), ComputeError> {
        self.binary(Binary::PowerSpectrum, dst.0, src.0, src.0)
    }

    pub fn axpy(&mut self, dst: Slot, a: Slot, b: Slot, alpha: f64) -> Result<(), ComputeError> {
        if !alpha.is_finite() {
            return Err(ComputeError::NonFinite("resident scale"));
        }
        self.binary(Binary::Axpy(alpha), dst, a, b)
    }

    pub fn dot(&mut self, dst: Slot, a: Slot, b: Slot) -> Result<(), ComputeError> {
        self.binary(Binary::Dot, dst, a, b)
    }

    /// Contiguous column-major matrices, matching the storage used by the QR plans.
    pub fn gemm_batch(
        &mut self,
        dst: Slot,
        a: Slot,
        b: Slot,
        shape: DenseShape,
        batch: usize,
    ) -> Result<(), ComputeError> {
        self.binary(Binary::ColumnBatch(shape, batch), dst, a, b)
    }

    /// One row-major product, with optional input transposes.
    pub fn gemm(
        &mut self,
        dst: Slot,
        a: Slot,
        b: Slot,
        shape: DenseShape,
        transpose_a: bool,
        transpose_b: bool,
    ) -> Result<(), ComputeError> {
        self.binary(Binary::Gemm(shape, transpose_a, transpose_b), dst, a, b)
    }
}
