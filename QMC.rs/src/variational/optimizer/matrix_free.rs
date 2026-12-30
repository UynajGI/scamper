//! Weighted real SR via conjugate gradients. Stores the centered sample
//! Jacobian (M × P), never a P × P metric or a `BlockStats`.
mod resident;

use super::{require_finite_positive, VariationalError};
use carlo_rs::compute::{dense::DenseBackend, ComputeContext, ComputeError};
use nalgebra::DVector;

fn compute_error(error: ComputeError) -> VariationalError {
    VariationalError::invalid("CG", error.to_string())
}

/// Regularization and force conventions for an additive parameter step.
#[derive(Clone, Copy, Debug)]
pub enum SrConvention {
    /// (G + λ diag G) δ = −η cov(O,E), as in `StochasticReconfiguration`.
    Relative,
    /// (G + λ I) δ = −2η cov(O,E), as in NetKet real SR.
    NetKet,
}

/// Successful solve, including the recomputed relative linear residual.
#[derive(Debug)]
pub struct SrStep {
    pub delta: Vec<f64>,
    pub iterations: usize,
    pub relative_residual: f64,
}

/// A single measurement block. Each row is (energy, log derivatives, weight).
#[derive(Debug)]
pub struct MatrixFreeSr {
    rows: Vec<Vec<f64>>,
    force: DVector<f64>,
    diagonal: DVector<f64>,
}

impl MatrixFreeSr {
    /// Center and scale each derivative row by the square root of its probability.
    pub fn new(
        samples: impl IntoIterator<Item = (f64, Vec<f64>, f64)>,
    ) -> Result<Self, VariationalError> {
        let mut data = Vec::new();
        let mut total = 0.;
        let mut energy = 0.;
        let mut mean = Vec::new();
        for (e, row, w) in samples {
            if row.is_empty()
                || (!mean.is_empty() && mean.len() != row.len())
                || !e.is_finite()
                || !w.is_finite()
                || w < 0.
                || row.iter().any(|x| !x.is_finite())
            {
                return Err(VariationalError::invalid("sample", "expected finite, equal-length derivatives, finite energy and nonnegative weight"));
            }
            mean.resize(row.len(), 0.);
            if w == 0. {
                continue;
            }
            total += w;
            let fraction = w / total;
            energy += fraction * (e - energy);
            for (m, x) in mean.iter_mut().zip(&row) {
                *m += fraction * (x - *m);
            }
            data.push((e, row, w));
        }
        require_finite_positive("weight total", total)?;
        let mut force = DVector::<f64>::zeros(mean.len());
        let mut diagonal = force.clone();
        let mut rows = Vec::with_capacity(data.len());
        for (e, mut row, w) in data {
            let scale = (w / total).sqrt();
            for (i, x) in row.iter_mut().enumerate() {
                *x = (*x - mean[i]) * scale;
                force[i] += *x * ((e - energy) * scale);
                diagonal[i] += *x * *x;
            }
            rows.push(row);
        }
        if force.iter().chain(diagonal.iter()).any(|v| !v.is_finite()) {
            return Err(VariationalError::invalid("moments", "overflow"));
        }
        Ok(Self {
            rows,
            force,
            diagonal,
        })
    }

    /// Solve serially to relative tolerance or report breakdown / exhausted budget.
    pub fn solve(
        &self,
        convention: SrConvention,
        rate: f64,
        lambda: f64,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<SrStep, VariationalError> {
        self.solve_with_context(
            &ComputeContext::serial(),
            convention,
            rate,
            lambda,
            tolerance,
            max_iterations,
        )
    }

    /// Solve with the supplied CPU budget. Parallelism is confined to
    /// independent sample projections; all reductions retain serial order.
    pub fn solve_with_context(
        &self,
        ctx: &ComputeContext,
        convention: SrConvention,
        rate: f64,
        lambda: f64,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<SrStep, VariationalError> {
        self.solve_with_backend(
            (ctx, DenseBackend::Cpu),
            convention,
            rate,
            lambda,
            tolerance,
            max_iterations,
        )
    }

    /// Project on the requested backend and certify convergence using the CPU reference.
    pub fn solve_with_backend(
        &self,
        (ctx, backend): (&ComputeContext, DenseBackend),
        convention: SrConvention,
        rate: f64,
        lambda: f64,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<SrStep, VariationalError> {
        validate_solve(rate, lambda, tolerance, max_iterations)?;
        let n = self.force.len();
        // Shift, RHS, x, r, p, Ap and the returned parameter step.
        let _vectors = ctx.reserve::<[f64; 7]>(n).map_err(compute_error)?;
        let (shift, rhs) = self.system(convention, rate, lambda);
        let mut x = DVector::zeros(n);
        let mut r = rhs.clone();
        let mut p = r.clone();
        let mut ap = x.clone();
        let mut rr = r.norm_squared();
        if rhs.iter().all(|&x| x == 0.) {
            // An exact zero step still has to honor an explicit device request.
            // Preserve the CPU shortcut without allocating projection scratch.
            if backend != DenseBackend::Cpu {
                ctx.shifted_gram_with_backend(backend, &self.rows, shift.as_slice())
                    .map_err(compute_error)?;
            }
            return Ok(SrStep {
                delta: vec![0.; n],
                iterations: 0,
                relative_residual: 0.,
            });
        }
        require_finite_positive("squared force", rr)?;
        let initial = rr.sqrt();
        let mut metric = ctx
            .shifted_gram_with_backend(backend, &self.rows, shift.as_slice())
            .map_err(compute_error)?;
        for iterations in 1..=max_iterations {
            metric
                .apply(p.as_slice(), ap.as_mut_slice())
                .map_err(compute_error)?;
            let curvature = p.dot(&ap);
            require_finite_positive("CG curvature", curvature)?;
            let alpha = rr / curvature;
            x.axpy(alpha, &p, 1.);
            r.axpy(-alpha, &ap, 1.);
            let next = r.norm_squared();
            if next.sqrt() <= tolerance * initial {
                metric
                    .apply_reference(x.as_slice(), ap.as_mut_slice())
                    .map_err(compute_error)?;
                r.copy_from(&rhs);
                r -= &ap;
                let relative_residual = r.norm() / initial;
                if relative_residual <= tolerance {
                    return Ok(SrStep {
                        delta: x.as_slice().to_vec(),
                        iterations,
                        relative_residual,
                    });
                }
                p.copy_from(&r);
                rr = r.norm_squared();
            } else {
                p.axpy(1., &r, next / rr);
                rr = next;
            }
        }
        Err(no_convergence(max_iterations, r.norm() / initial))
    }

    fn system(
        &self,
        convention: SrConvention,
        rate: f64,
        lambda: f64,
    ) -> (DVector<f64>, DVector<f64>) {
        let (shift, factor) = match convention {
            SrConvention::Relative => (self.diagonal.map(|d| lambda * d.max(1e-300)), -rate),
            SrConvention::NetKet => (DVector::from_element(self.force.len(), lambda), -2. * rate),
        };
        (shift, &self.force * factor)
    }
}

fn validate_solve(
    rate: f64,
    lambda: f64,
    tolerance: f64,
    max_iterations: usize,
) -> Result<(), VariationalError> {
    require_finite_positive("rate", rate)?;
    require_finite_positive("lambda", lambda)?;
    require_finite_positive("tolerance", tolerance)?;
    if tolerance >= 1. || max_iterations == 0 {
        return Err(VariationalError::invalid(
            "CG",
            "need tolerance < 1 and a positive iteration budget",
        ));
    }
    Ok(())
}

fn no_convergence(max_iterations: usize, relative_residual: f64) -> VariationalError {
    VariationalError::invalid(
        "CG",
        format!(
            "no convergence after {max_iterations} iterations, relative residual {relative_residual}"
        ),
    )
}
