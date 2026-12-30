use super::{Arena, ComputeError, DenseShape, InvalidInput, ResidentSession, ShapeOverflow, Slot};
use crate::compute::{linalg::MatrixOp, Complex64};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComplexSlot(pub(super) Slot);

/// Contiguous batches of row-major operands. Shape refers to the operated matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComplexProduct {
    pub shape: DenseShape,
    pub left: MatrixOp,
    pub right: MatrixOp,
    pub batch: usize,
}

impl ComplexProduct {
    fn validate(self, dst: Slot, a: Slot, b: Slot) -> Result<(), ComputeError> {
        if dst == a || dst == b {
            return Err(InvalidInput("resident destination aliases input"));
        }
        let DenseShape { rows, inner, cols } = self.shape;
        for (slot, x, y) in [(a, rows, inner), (b, inner, cols), (dst, rows, cols)] {
            let len = x
                .checked_mul(y)
                .and_then(|n| n.checked_mul(self.batch))
                .ok_or(ShapeOverflow)?;
            if slot.len / 2 != len {
                return Err(InvalidInput("complex product shape mismatch"));
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn fields(self, dst: Slot, a: Slot, b: Slot) -> [u64; 8] {
        let code = |op| match op {
            MatrixOp::Normal => 0u64,
            MatrixOp::Transpose => 1,
            MatrixOp::Adjoint => 2,
        };
        [
            dst.offset as u64,
            a.offset as u64,
            b.offset as u64,
            self.shape.rows as u64,
            self.shape.inner as u64,
            self.shape.cols as u64,
            code(self.left) | (code(self.right) << 2),
            self.batch as u64,
        ]
    }

    fn element(self, index: usize, a: &[[f64; 2]], b: &[[f64; 2]]) -> [f64; 2] {
        let DenseShape { rows, inner, cols } = self.shape;
        let batch = index / (rows * cols);
        let row = index / cols % rows;
        let col = index % cols;
        let a = &a[batch * rows * inner..];
        let b = &b[batch * inner * cols..];
        let mut sum = Complex64::default();
        let mut correction = Complex64::default();
        for k in 0..inner {
            let x = operand(a, self.left, row * inner + k, k * rows + row);
            let y = operand(b, self.right, k * cols + col, col * inner + k);
            let term = x * y - correction;
            let next = sum + term;
            correction = (next - sum) - term;
            sum = next;
        }
        [sum.re, sum.im]
    }
}

fn operand(data: &[[f64; 2]], op: MatrixOp, normal: usize, transposed: usize) -> Complex64 {
    let [re, im] = data[if op == MatrixOp::Normal {
        normal
    } else {
        transposed
    }];
    Complex64::new(re, if op == MatrixOp::Adjoint { -im } else { im })
}

fn finite(values: &[Complex64]) -> Result<(), ComputeError> {
    if values
        .iter()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(ComputeError::NonFinite("resident complex values"));
    }
    Ok(())
}

impl ResidentSession {
    /// Two aligned f64 words per complex element, including on CPU.
    pub fn allocate_complex(&mut self, len: usize) -> Result<ComplexSlot, ComputeError> {
        self.allocate_aligned(len.checked_mul(2).ok_or(ShapeOverflow)?, 2)
            .map(ComplexSlot)
    }

    pub fn release_complex(&mut self, slot: ComplexSlot) -> Result<(), ComputeError> {
        self.release(slot.0)
    }

    pub fn upload_complex(
        &mut self,
        ComplexSlot(dst): ComplexSlot,
        values: &[Complex64],
    ) -> Result<(), ComputeError> {
        self.check(dst, false)?;
        if values.len() != dst.len / 2 {
            return Err(InvalidInput("complex upload size mismatch"));
        }
        finite(values)?;
        match &mut self.arena {
            Arena::Cpu(data) => {
                for (pair, z) in data[dst.range()]
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(values)
                {
                    *pair = [z.re, z.im];
                }
            }
            #[cfg(feature = "cuda")]
            Arena::Cuda(device) => device.put_complex(dst.offset, values)?,
        }
        self.mark_written(dst);
        self.stats.upload_bytes = self
            .stats
            .upload_bytes
            .saturating_add(size_of_val(values) as u64);
        Ok(())
    }

    pub fn download_complex(
        &mut self,
        ComplexSlot(src): ComplexSlot,
    ) -> Result<Vec<Complex64>, ComputeError> {
        self.check(src, true)?;
        let values: Vec<Complex64> = match &mut self.arena {
            Arena::Cpu(data) => data[src.range()]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[re, im]| Complex64::new(re, im))
                .collect(),
            #[cfg(feature = "cuda")]
            Arena::Cuda(device) => device.get_complex(src.offset, src.len / 2)?,
        };
        self.stats.readback_bytes = self
            .stats
            .readback_bytes
            .saturating_add(size_of_val(values.as_slice()) as u64);
        finite(&values)?;
        Ok(values)
    }

    pub fn complex_gemm(
        &mut self,
        dst: ComplexSlot,
        a: ComplexSlot,
        b: ComplexSlot,
        shape: DenseShape,
        left: MatrixOp,
        right: MatrixOp,
    ) -> Result<(), ComputeError> {
        self.complex_gemm_batch(
            dst,
            a,
            b,
            ComplexProduct {
                shape,
                left,
                right,
                batch: 1,
            },
        )
    }

    pub fn complex_gemm_batch(
        &mut self,
        ComplexSlot(dst): ComplexSlot,
        ComplexSlot(a): ComplexSlot,
        ComplexSlot(b): ComplexSlot,
        plan: ComplexProduct,
    ) -> Result<(), ComputeError> {
        self.check(dst, false)?;
        self.check(a, true)?;
        self.check(b, true)?;
        plan.validate(dst, a, b)?;
        match &mut self.arena {
            Arena::Cpu(data) => {
                let (before, tail) = data.split_at_mut(dst.offset);
                let (out, after) = tail.split_at_mut(dst.len);
                let read = |slot: Slot| -> &[[f64; 2]] {
                    if slot.offset < dst.offset {
                        return before[slot.range()].as_chunks::<2>().0;
                    }
                    let start = slot.offset - dst.range().end;
                    after[start..start + slot.len].as_chunks::<2>().0
                };
                let (a, b) = (read(a), read(b));
                self.context
                    .for_each_mut(out.as_chunks_mut::<2>().0, |i, z| {
                        *z = plan.element(i, a, b)
                    });
            }
            #[cfg(feature = "cuda")]
            Arena::Cuda(device) => device.command(b"ZGMB", plan.fields(dst, a, b), &[])?,
        }
        self.mark_written(dst);
        self.stats.operations = self.stats.operations.saturating_add(1);
        Ok(())
    }
}
