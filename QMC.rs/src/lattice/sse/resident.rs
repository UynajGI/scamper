use carlo_rs::compute::dense::DenseShape;
use carlo_rs::compute::resident::{ResidentBackend, ResidentSession};
use carlo_rs::compute::MemoryReservation;
use carlo_rs::{ComputeContext, ComputeError};

// Bound the packed panel independently of the operator string and request count.
pub(crate) fn tile_rows(rows: usize, width: usize) -> usize {
    rows.min(1024).min((65_536 / width).max(1))
}

pub(crate) struct SpinDots {
    session: ResidentSession,
    left: Vec<f64>,
    right: Vec<f64>,
    rows: usize,
    width: usize,
    _scratch: MemoryReservation,
}

impl SpinDots {
    pub(crate) fn new(
        ctx: &ComputeContext,
        backend: ResidentBackend,
        rows: usize,
        width: usize,
    ) -> Result<Self, ComputeError> {
        let width = width.min(4096);
        let rows = tile_rows(rows, width);
        let elements = rows * width;
        let capacity = 2 * elements + rows;
        let scratch = ctx.reserve::<f64>(capacity)?;
        Ok(Self {
            session: ctx.resident(backend, capacity)?,
            left: Vec::with_capacity(elements),
            right: Vec::with_capacity(elements),
            rows,
            width,
            _scratch: scratch,
        })
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    // Each row is an independent (1 x K) (K x 1) product. Only the
    // partial sums come back to the host, even when K spans many tiles.
    pub(crate) fn accumulate(
        &mut self,
        sums: &mut [f64],
        columns: usize,
        endpoints: impl Fn(usize, usize) -> (i8, i8),
    ) -> Result<(), ComputeError> {
        for start in (0..columns).step_by(self.width) {
            let inner = self.width.min(columns - start);
            self.left.clear();
            self.right.clear();
            for row in 0..sums.len() {
                for column in start..start + inner {
                    let (a, b) = endpoints(row, column);
                    self.left.push(f64::from(a));
                    self.right.push(f64::from(b));
                }
            }
            let session = &mut self.session;
            let a = session.allocate(self.left.len())?;
            let b = session.allocate(self.right.len())?;
            let out = session.allocate(sums.len())?;
            session.upload(a, &self.left)?;
            session.upload(b, &self.right)?;
            session.gemm_batch(
                out,
                a,
                b,
                DenseShape {
                    rows: 1,
                    inner,
                    cols: 1,
                },
                sums.len(),
            )?;
            for (sum, partial) in sums.iter_mut().zip(session.download(out)?) {
                *sum += partial;
            }
            session.release(out)?;
            session.release(b)?;
            session.release(a)?;
        }
        Ok(())
    }
}
