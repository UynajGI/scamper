use super::super::{ComputeContext, ComputeError, MemoryReservation};

/// Borrowed real operator `Xᵀ X + diag(d)`, with scratch reused across
/// applications. No dense Gram matrix or transposed copy is formed.
#[derive(Debug)]
pub struct ShiftedGram<'a> {
    context: &'a ComputeContext,
    rows: &'a [Vec<f64>],
    diagonal: &'a [f64],
    projections: Vec<f64>,
    _scratch: MemoryReservation,
}

impl ComputeContext {
    /// Prepare a matrix-free operator on equal-length rows. Only parallel
    /// execution needs a temporary scalar for each row.
    pub fn shifted_gram<'a>(
        &'a self,
        rows: &'a [Vec<f64>],
        diagonal: &'a [f64],
    ) -> Result<ShiftedGram<'a>, ComputeError> {
        if diagonal.is_empty() || rows.iter().any(|row| row.len() != diagonal.len()) {
            return Err(ComputeError::InvalidInput("shifted Gram dimensions"));
        }
        let len = if self.threads() == 1 { 0 } else { rows.len() };
        let scratch = self.reserve::<f64>(len)?;
        Ok(ShiftedGram {
            context: self,
            rows,
            diagonal,
            projections: vec![0.0; len],
            _scratch: scratch,
        })
    }
}

// Long inner products can exhaust the residual budget even at rank one.
fn projection(row: &[f64], x: &[f64]) -> f64 {
    let mut dot = 0.0;
    let mut compensation = 0.0;
    for (a, b) in row.iter().zip(x) {
        let term = a * b - compensation;
        let next = dot + term;
        compensation = (next - dot) - term;
        dot = next;
    }
    dot
}

impl ShiftedGram<'_> {
    /// Write `Xᵀ(X x) + d .* x`. The diagonal contribution comes first,
    /// then rows in input order, even when their projections run in parallel.
    /// IEEE non-finite values propagate to the caller's iterative diagnostics.
    pub fn apply(&mut self, x: &[f64], out: &mut [f64]) -> Result<(), ComputeError> {
        if x.len() != self.diagonal.len() || out.len() != x.len() {
            return Err(ComputeError::InvalidInput("shifted Gram vector dimensions"));
        }
        for ((y, d), value) in out.iter_mut().zip(self.diagonal).zip(x) {
            *y = d * value;
        }
        let mut accumulate = |row: &[f64], dot: f64| {
            for (y, a) in out.iter_mut().zip(row) {
                *y += dot * a;
            }
        };
        if self.context.threads() == 1 {
            for row in self.rows {
                accumulate(row, projection(row, x));
            }
        } else {
            self.context.for_each_mut(&mut self.projections, |i, dot| {
                *dot = projection(&self.rows[i], x);
            });
            for (row, &dot) in self.rows.iter().zip(&self.projections) {
                accumulate(row, dot);
            }
        }
        Ok(())
    }
}
