use std::mem::swap;

use carlo_rs::compute::{
    dense::DenseShape,
    resident::{ResidentBackend, ResidentSession, ResidentStats, Slot},
    ComputeContext, ComputeError,
};
use nalgebra::DVector;

use super::{
    compute_error, no_convergence, require_finite_positive, validate_solve, MatrixFreeSr,
    SrConvention, SrStep, VariationalError,
};

impl MatrixFreeSr {
    /// Run CG in one resident session. Each recurrence reads only pᵀAp and rᵀr.
    /// Download a candidate step for the same independent CPU certification as
    /// `solve_with_backend`. A rejected candidate costs one residual upload to
    /// restart; the centered Jacobian and shift are never retransmitted.
    /// For a nonzero RHS and no restarts, logical transfers in f64 elements
    /// are `M*P + 2*P` uploaded and `2*iterations + P` read back.
    pub fn solve_resident(
        &self,
        (ctx, backend): (&ComputeContext, ResidentBackend),
        convention: SrConvention,
        rate: f64,
        lambda: f64,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<(SrStep, ResidentStats), VariationalError> {
        validate_solve(rate, lambda, tolerance, max_iterations)?;
        let n = self.force.len();
        let _system = ctx.reserve::<[f64; 2]>(n).map_err(compute_error)?;
        let (shift, rhs) = self.system(convention, rate, lambda);
        let rr = rhs.norm_squared();
        let zero = rhs.iter().all(|&x| x == 0.);
        if !zero {
            require_finite_positive("squared force", rr)?;
        }
        // Preserve the CPU shortcut, but still prepare an explicitly requested device.
        if zero && backend == ResidentBackend::Cpu {
            return Ok((zero_step(rhs), ResidentStats::default()));
        }
        let cg = ResidentCg::new(ctx, backend, &self.rows, shift.as_slice(), rhs.as_slice())
            .map_err(compute_error)?;
        if zero {
            return Ok((zero_step(rhs), cg.session.stats()));
        }
        self.solve_nonzero(ctx, cg, (&shift, &rhs), rr, tolerance, max_iterations)
    }

    fn solve_nonzero(
        &self,
        ctx: &ComputeContext,
        mut cg: ResidentCg,
        (shift, rhs): (&DVector<f64>, &DVector<f64>),
        mut rr: f64,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<(SrStep, ResidentStats), VariationalError> {
        let n = self.force.len();
        let initial = rr.sqrt();
        let mut reference = ctx
            .shifted_gram(&self.rows, shift.as_slice())
            .map_err(compute_error)?;
        // The scalar downloads and CPU certificate never overlap. Reserve the
        // larger workspace before iterating, after matrix staging has ended.
        let _check = ctx.reserve::<[f64; 2]>(n).map_err(compute_error)?;
        let mut residual = DVector::zeros(n);
        for iterations in 1..=max_iterations {
            let next = cg.iterate(rr)?;
            if next.sqrt() <= tolerance * initial {
                let delta = cg.session.download(cg.x).map_err(compute_error)?;
                reference
                    .apply_reference(&delta, residual.as_mut_slice())
                    .map_err(compute_error)?;
                for (ax, b) in residual.iter_mut().zip(rhs.iter()) {
                    *ax = b - *ax;
                }
                rr = residual.norm_squared();
                let relative_residual = rr.sqrt() / initial;
                if relative_residual <= tolerance {
                    return Ok((
                        SrStep {
                            delta,
                            iterations,
                            relative_residual,
                        },
                        cg.session.stats(),
                    ));
                }
                if iterations < max_iterations {
                    cg.restart(residual.as_slice()).map_err(compute_error)?;
                }
            } else {
                if iterations < max_iterations {
                    cg.direction(next / rr).map_err(compute_error)?;
                }
                rr = next;
            }
        }
        Err(no_convergence(max_iterations, rr.sqrt() / initial))
    }
}

fn zero_step(mut rhs: DVector<f64>) -> SrStep {
    rhs.fill(0.);
    SrStep {
        delta: rhs.data.into(),
        iterations: 0,
        relative_residual: 0.,
    }
}

struct ResidentCg {
    session: ResidentSession,
    shape: DenseShape,
    matrix: Slot,
    diagonal: Slot,
    projection: Slot,
    x: Slot,
    r: Slot,
    p: Slot,
    ap: Slot,
    gram: Slot,
    scratch: Slot,
    scalar: Slot,
}

impl ResidentCg {
    fn new(
        ctx: &ComputeContext,
        backend: ResidentBackend,
        rows: &[Vec<f64>],
        shift: &[f64],
        rhs: &[f64],
    ) -> Result<Self, ComputeError> {
        let m = rows.len();
        let n = rhs.len();
        let len = m.checked_mul(n).ok_or(ComputeError::ShapeOverflow)?;
        // X, Xp, seven parameter vectors and one reduction result.
        let capacity = n
            .checked_mul(7)
            .and_then(|v| v.checked_add(len))
            .and_then(|v| v.checked_add(m))
            .and_then(|v| v.checked_add(1))
            .ok_or(ComputeError::ShapeOverflow)?;
        let mut session = ctx.resident(backend, capacity)?;
        let matrix = Self::upload_matrix(ctx, &mut session, rows, len)?;
        let diagonal = session.allocate(n)?;
        let x = session.allocate(n)?;
        let r = session.allocate(n)?;
        let p = session.allocate(n)?;
        session.upload(diagonal, shift)?;
        session.upload(r, rhs)?;
        session.axpy(x, r, r, -1.)?;
        session.axpy(p, r, r, 0.)?;
        Ok(Self {
            shape: DenseShape {
                rows: m,
                inner: n,
                cols: 1,
            },
            matrix,
            diagonal,
            projection: session.allocate(m)?,
            x,
            r,
            p,
            ap: session.allocate(n)?,
            gram: session.allocate(n)?,
            scratch: session.allocate(n)?,
            scalar: session.allocate(1)?,
            session,
        })
    }

    fn upload_matrix(
        ctx: &ComputeContext,
        session: &mut ResidentSession,
        rows: &[Vec<f64>],
        len: usize,
    ) -> Result<Slot, ComputeError> {
        let matrix = session.allocate(len)?;
        {
            let _staging = ctx.reserve::<f64>(len)?;
            let mut packed = Vec::new();
            packed
                .try_reserve_exact(len)
                .map_err(|e| ComputeError::Execution(e.to_string()))?;
            for row in rows {
                packed.extend_from_slice(row);
            }
            session.upload(matrix, &packed)?;
        }
        Ok(matrix)
    }

    fn restart(&mut self, residual: &[f64]) -> Result<(), ComputeError> {
        self.session.upload(self.r, residual)?;
        self.direction(0.)
    }

    fn iterate(&mut self, rr: f64) -> Result<f64, VariationalError> {
        let curvature = self.curvature().map_err(|error| match error {
            ComputeError::NonFinite(_) => {
                VariationalError::invalid("CG curvature", error.to_string())
            }
            _ => compute_error(error),
        })?;
        require_finite_positive("CG curvature", curvature)?;
        self.advance(rr / curvature).map_err(compute_error)
    }

    fn dot(&mut self, a: Slot, b: Slot) -> Result<f64, ComputeError> {
        self.session.dot(self.scalar, a, b)?;
        Ok(self.session.download(self.scalar)?[0])
    }

    fn curvature(&mut self) -> Result<f64, ComputeError> {
        let transpose = DenseShape {
            rows: self.shape.inner,
            inner: self.shape.rows,
            cols: 1,
        };
        self.session.gemm(
            self.projection,
            self.matrix,
            self.p,
            self.shape,
            false,
            false,
        )?;
        self.session.gemm(
            self.gram,
            self.matrix,
            self.projection,
            transpose,
            true,
            false,
        )?;
        self.session.multiply(self.scratch, self.diagonal, self.p)?;
        self.session.axpy(self.ap, self.gram, self.scratch, 1.)?;
        self.dot(self.p, self.ap)
    }

    // Resident operations require disjoint outputs. Rotate the dead shift
    // product through x, r and p rather than copying vectors between slots.
    fn advance(&mut self, alpha: f64) -> Result<f64, ComputeError> {
        self.session.axpy(self.scratch, self.p, self.x, alpha)?;
        swap(&mut self.x, &mut self.scratch);
        self.session.axpy(self.scratch, self.ap, self.r, -alpha)?;
        swap(&mut self.r, &mut self.scratch);
        self.dot(self.r, self.r)
    }

    fn direction(&mut self, beta: f64) -> Result<(), ComputeError> {
        self.session.axpy(self.scratch, self.p, self.r, beta)?;
        swap(&mut self.p, &mut self.scratch);
        Ok(())
    }
}
