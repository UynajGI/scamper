use super::{compensated, Arena, ComputeError, InvalidInput, ResidentSession, ShapeOverflow, Slot};
use crate::compute::{array::validate_offsets, sparse::CsrView};

/// A nonempty rectangular CSR layout. Index arrays are immutable after upload.
#[derive(Debug, Clone, Copy)]
pub struct ResidentCsr {
    storage: Slot,
    rows: usize,
    cols: usize,
    entries: usize,
    weighted: bool,
}

impl ResidentCsr {
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    pub fn nnz(&self) -> usize {
        self.entries
    }
}

impl ResidentSession {
    pub fn upload_csr(&mut self, matrix: &CsrView<'_>) -> Result<ResidentCsr, ComputeError> {
        let (offsets, indices, values) = matrix.parts();
        self.upload_rows(offsets, indices, matrix.cols(), Some(values))
    }

    pub fn upload_neighbors(
        &mut self,
        offsets: &[usize],
        neighbors: &[usize],
        cols: usize,
    ) -> Result<ResidentCsr, ComputeError> {
        validate_offsets(offsets, neighbors.len())?;
        if neighbors.iter().any(|&col| col >= cols) {
            return Err(InvalidInput("neighbor index out of range"));
        }
        self.upload_rows(offsets, neighbors, cols, None)
    }

    fn upload_rows(
        &mut self,
        offsets: &[usize],
        indices: &[usize],
        cols: usize,
        values: Option<&[f64]>,
    ) -> Result<ResidentCsr, ComputeError> {
        if offsets.len() < 2 || cols == 0 {
            return Err(InvalidInput("empty resident CSR dimensions"));
        }
        if cols > i32::MAX as usize {
            return Err(ShapeOverflow);
        }
        let len = offsets
            .len()
            .checked_add(indices.len())
            .and_then(|n| n.checked_add(values.map_or(0, <[f64]>::len)))
            .ok_or(ShapeOverflow)?;
        if len > self.stats.capacity {
            return Err(ComputeError::BudgetExceeded {
                requested: len.checked_mul(size_of::<f64>()).ok_or(ShapeOverflow)?,
                available: (self.stats.capacity - self.stats.used) * size_of::<f64>(),
            });
        }
        let _staging = self.context.reserve::<f64>(len)?;
        let mut packed = Vec::new();
        packed
            .try_reserve_exact(len)
            .map_err(|e| ComputeError::Execution(e.to_string()))?;
        packed.extend(offsets.iter().chain(indices).map(|&i| i as f64));
        if let Some(weights) = values {
            packed.extend_from_slice(weights);
        }
        let storage = self.allocate(len)?;
        if let Err(error) = self.upload(storage, &packed) {
            self.release(storage)?;
            return Err(error);
        }
        Ok(ResidentCsr {
            storage,
            rows: offsets.len() - 1,
            cols,
            entries: indices.len(),
            weighted: values.is_some(),
        })
    }

    pub fn release_csr(&mut self, matrix: ResidentCsr) -> Result<(), ComputeError> {
        self.release(matrix.storage)
    }

    /// Includes every stored entry once, preserving duplicate and unsorted neighbors.
    pub fn spmv(&mut self, dst: Slot, matrix: &ResidentCsr, x: Slot) -> Result<(), ComputeError> {
        let storage = matrix.storage;
        self.check(storage, true)?;
        self.check(x, true)?;
        self.check(dst, false)?;
        if dst == x || dst.len != matrix.rows || x.len != matrix.cols {
            return Err(InvalidInput("invalid resident SpMV operands"));
        }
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
                let (offsets, rest) = read(storage).split_at(matrix.rows + 1);
                let (indices, weights) = rest.split_at(matrix.entries);
                let vector = read(x);
                self.context.for_each_mut(out, |row, value| {
                    let range = offsets[row] as usize..offsets[row + 1] as usize;
                    *value = compensated(range.map(|i| {
                        let v = vector[indices[i] as usize];
                        if matrix.weighted {
                            weights[i] * v
                        } else {
                            v
                        }
                    }));
                });
            }
            #[cfg(feature = "cuda")]
            Arena::Cuda(device) => device.command(
                b"SPMV",
                [
                    dst.offset as u64,
                    storage.offset as u64,
                    x.offset as u64,
                    matrix.rows as u64,
                    matrix.cols as u64,
                    matrix.entries as u64,
                    matrix.weighted as u64,
                    0,
                ],
                &[],
            )?,
        }
        self.mark_written(dst);
        self.stats.operations = self.stats.operations.saturating_add(1);
        Ok(())
    }
}
