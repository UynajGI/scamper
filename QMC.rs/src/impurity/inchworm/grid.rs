//! Fixed-skeleton-order diagnostics for the finite-bath Dyson solvers.
use super::{DiagonalImpurity, ImpurityError, MatrixImpurity, MatrixPropagation};
use nalgebra::{DMatrix, DVector};

/// Signed changes between two endpoint estimates.
#[derive(Debug)]
pub struct GridDifference {
    /// Difference of log(Z/Z_bath).
    pub log_partition: f64,
    /// Elementwise differences in the Fock basis. Use `density.amax()` for
    /// the largest absolute change after taking the difference.
    pub density: DMatrix<f64>,
}

/// Three uniform grids at one skeleton order. With an independent reference X,
/// the finest raw error splits into `grid_bias + (extrapolated - X)` elementwise.
/// The latter includes residual grid error as well as skeleton truncation.
/// Neither drift nor adjacent-order differences bound the truncation error.
#[derive(Debug)]
pub struct GridExtrapolation {
    /// Hybridization lines per irreducible kernel.
    pub order: usize,
    /// Interval counts N, 2N and 4N.
    pub steps: [usize; 3],
    /// Unmodified physical endpoints in increasing grid resolution.
    pub raw: [MatrixPropagation; 3],
    /// R(2N), where R(n) = (4 X(2n) - X(n)) / 3 assumes leading h² bias.
    pub extrapolated: MatrixPropagation,
    /// X(4N) - R(2N), the estimated signed bias on the finest grid.
    pub grid_bias: GridDifference,
    /// R(2N) - R(N), a sensitivity diagnostic for the h² assumption.
    pub drift: GridDifference,
    /// Observed log₂ absolute ratio of consecutive log-partition changes.
    /// Undefined if either change vanishes. Roundoff can dominate small changes.
    pub log_partition_order: Option<f64>,
}

impl DiagonalImpurity<'_> {
    /// Run `propagate` at N, 2N and 4N intervals for N in 1..=1024 and order
    /// 0..=3. Probabilities occupy the density diagonal. Only endpoints are kept.
    /// Third-order work grows as (4N)^5. Start small and inspect the drift.
    pub fn extrapolate(
        &self,
        steps: usize,
        order: usize,
    ) -> Result<GridExtrapolation, ImpurityError> {
        scan(steps, order, |n| {
            let result = self.propagate(n, order)?;
            Ok(MatrixPropagation {
                log_partition: result.log_partition,
                density: DMatrix::from_diagonal(&DVector::from_vec(result.probabilities)),
            })
        })
    }
}

impl MatrixImpurity<'_> {
    /// Run `propagate` at N, 2N and 4N intervals for N in 1..=1024 and order
    /// 0..=3. Third-order work grows as (4N)^5 times the allowed path count.
    /// Both Richardson estimates must pass the thermal positivity check.
    pub fn extrapolate(
        &self,
        steps: usize,
        order: usize,
    ) -> Result<GridExtrapolation, ImpurityError> {
        scan(steps, order, |n| self.propagate(n, order))
    }
}

fn difference(
    a: &MatrixPropagation,
    b: &MatrixPropagation,
) -> Result<GridDifference, ImpurityError> {
    let log_partition = a.log_partition - b.log_partition;
    let density = &a.density - &b.density;
    if !log_partition.is_finite() || density.iter().any(|x| !x.is_finite()) {
        return Err(ImpurityError::InvalidConfiguration(
            "nonfinite grid difference".into(),
        ));
    }
    Ok(GridDifference {
        log_partition,
        density,
    })
}

fn richardson(
    coarse: &MatrixPropagation,
    fine: &MatrixPropagation,
) -> Result<MatrixPropagation, ImpurityError> {
    let change = difference(fine, coarse)?;
    let log_partition = fine.log_partition + change.log_partition / 3.;
    let density = &fine.density + change.density / 3.;
    // Preserve signed corrections. Clipping would hide a failed extrapolation.
    if !log_partition.is_finite()
        || density.iter().any(|x| !x.is_finite())
        || (density.trace() - 1.).abs() > 1e-12
        || density.clone().symmetric_eigen().eigenvalues.min() < -1e-12
    {
        return Err(ImpurityError::InvalidConfiguration(
            "invalid extrapolated thermal state".into(),
        ));
    }
    Ok(MatrixPropagation {
        log_partition,
        density,
    })
}

fn scan(
    n: usize,
    order: usize,
    propagate: impl Fn(usize) -> Result<MatrixPropagation, ImpurityError>,
) -> Result<GridExtrapolation, ImpurityError> {
    if !(1..=4096 / 4).contains(&n) || order > 3 {
        return Err(ImpurityError::parameter(
            "grid extrapolation",
            "expected base steps 1..=1024 and order 0..=3",
        ));
    }
    let steps = [n, 2 * n, 4 * n];
    let raw = [propagate(n)?, propagate(2 * n)?, propagate(4 * n)?];
    let prior = richardson(&raw[0], &raw[1])?;
    let extrapolated = richardson(&raw[1], &raw[2])?;
    let grid_bias = difference(&raw[2], &extrapolated)?;
    let drift = difference(&extrapolated, &prior)?;
    let a = (raw[1].log_partition - raw[0].log_partition).abs();
    let b = (raw[2].log_partition - raw[1].log_partition).abs();
    let log_partition_order = (a > 0. && b > 0.).then(|| a.log2() - b.log2());
    Ok(GridExtrapolation {
        order,
        steps,
        raw,
        extrapolated,
        grid_bias,
        drift,
        log_partition_order,
    })
}
