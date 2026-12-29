use super::{validate_fit, AnalysisError, DeacSolution, MaxEntInput};
use nalgebra::{DMatrix, DVector};

/// Minimize the sum of squared standardized residuals over nonnegative densities
/// with `step * sum(spectral) = integral` on a uniform grid.
///
/// This deterministic active-set fit uses the same weighted kernel and errors as
/// [`super::deac`]. For correlated data apply [`super::whiten_covariance`] first.
/// There is no regularization. Rank-deficient problems may have multiple optima.
/// Fails if the simplex optimality conditions cannot be verified in 20 turns per
/// frequency, or if a restricted least-squares solve fails.
pub fn fixed_integral_nnls(
    input: &MaxEntInput,
    integral: f64,
) -> Result<DeacSolution, AnalysisError> {
    let step = validate_fit(input)?;
    let sum = integral / step;
    if !sum.is_finite() || sum <= 0. {
        return Err(AnalysisError::invalid(
            "integral",
            "expected a finite positive density sum",
        ));
    }
    let n = input.omega.len();
    // Column j is the residual at vertex j. Convex combinations of columns
    // therefore give residuals for spectra with the required integral.
    let mut b = DMatrix::from_fn(input.values.len(), n, |i, j| {
        (input.kernel[i * n + j] * sum - input.values[i]) / input.errors[i]
    });
    if !b.iter().all(|v| v.is_finite()) {
        return Err(AnalysisError::invalid(
            "data",
            "nonfinite standardized residual",
        ));
    }
    let scale = b.amax();
    if scale > 0. {
        // A nonzero column whose squared norm underflows could be mistaken
        // for an exact fit, making all reduced gradients appear to vanish.
        for column in b.column_iter() {
            let peak = column.amax();
            if peak > 0. && peak / scale < f64::MIN_POSITIVE.sqrt() {
                return Err(AnalysisError::invalid("data", "residual range too large"));
            }
        }
        b /= scale;
    }
    let weights = simplex(&b, 20 * n)?;
    let spectral: Vec<_> = weights.iter().map(|x| sum * x).collect();
    let mass = step * spectral.iter().sum::<f64>();
    if !mass.is_finite() || (mass - integral).abs() > 1e-12 * integral {
        return Err(AnalysisError::invalid(
            "integral",
            "unrepresentable spectral integral",
        ));
    }
    let chi_squared: f64 = input
        .kernel
        .chunks_exact(n)
        .zip(&input.values)
        .zip(&input.errors)
        .map(|((row, y), sigma)| {
            let model = row.iter().zip(&spectral).map(|(k, a)| k * a).sum::<f64>();
            ((model - y) / sigma).powi(2)
        })
        .sum();
    if !chi_squared.is_finite() {
        return Err(AnalysisError::invalid("fitness", "nonfinite chi-square"));
    }
    Ok(DeacSolution {
        spectral,
        chi_squared,
    })
}

fn simplex(b: &DMatrix<f64>, budget: usize) -> Result<DVector<f64>, AnalysisError> {
    let n = b.ncols();
    let norms = b.column_iter().map(|c| c.norm()).collect::<Vec<_>>();
    let start = (0..n)
        .min_by(|&i, &j| norms[i].total_cmp(&norms[j]))
        .unwrap();
    let mut x = DVector::zeros(n);
    x[start] = 1.;
    let mut active = vec![start];
    for iteration in 0..=budget {
        let r = b * &x;
        // KKT: moving to any vertex cannot decrease the objective, and
        // derivatives on the support must vanish. Allow for cancellation in Bx.
        let roundoff = 64. * f64::EPSILON * x.iter().zip(&norms).map(|(v, n)| v * n).sum::<f64>();
        let residual_norm = r.norm();
        let mut violation = 0.0_f64;
        let mut entering = None;
        for (j, col) in b.column_iter().enumerate() {
            let direction = col - &r;
            let derivative = direction.dot(&r);
            let tolerance = roundoff * (direction.norm() + residual_norm);
            if !derivative.is_finite() || !tolerance.is_finite() {
                return Err(AnalysisError::invalid(
                    "fitness",
                    "nonfinite reduced gradient",
                ));
            }
            if x[j] > 0. && derivative.abs() > tolerance {
                return Err(AnalysisError::NotConverged {
                    gradient: derivative.abs(),
                });
            }
            if derivative < -tolerance && -derivative > violation {
                violation = -derivative;
                entering = Some(j);
            }
        }
        let Some(j) = entering else { return Ok(x) };
        let stalled = || AnalysisError::NotConverged {
            gradient: violation,
        };
        if iteration == budget || active.contains(&j) {
            return Err(stalled());
        }
        active.push(j);
        loop {
            let z = face_minimum(b, &active, &x)?;
            // Walk only as far as the first blocking constraint. Each repeat
            // removes one column, so this inner loop is bounded by active.len().
            let hit = active
                .iter()
                .copied()
                .filter(|&i| z[i] < 0.)
                .map(|i| (i, x[i] / (x[i] - z[i])))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            let Some((leave, alpha)) = hit else {
                x = z;
                active.retain(|&i| x[i] > 0.);
                break;
            };
            if leave == j {
                return Err(stalled());
            }
            x = x * (1. - alpha) + z * alpha;
            x[leave] = 0.;
            active.retain(|&i| i != leave);
        }
    }
    unreachable!("last iteration only checks convergence")
}

fn face_minimum(
    b: &DMatrix<f64>,
    active: &[usize],
    x: &DVector<f64>,
) -> Result<DVector<f64>, AnalysisError> {
    let anchor = *active
        .iter()
        .max_by(|&&i, &&j| x[i].total_cmp(&x[j]))
        .unwrap();
    let free: Vec<_> = active.iter().copied().filter(|&i| i != anchor).collect();
    let mut z = DVector::zeros(b.ncols());
    if !free.is_empty() {
        // Eliminate the largest coordinate to impose the equality exactly.
        let a = DMatrix::from_fn(b.nrows(), free.len(), |i, j| {
            b[(i, free[j])] - b[(i, anchor)]
        });
        let dim = a.nrows().max(a.ncols());
        let failed = || AnalysisError::SingularSystem {
            field: "kernel",
            reason: "active-set SVD failed".into(),
        };
        let svd = a
            .try_svd(true, true, f64::EPSILON, 100 * dim)
            .ok_or_else(failed)?;
        let cutoff = dim as f64 * f64::EPSILON * svd.singular_values.max();
        let solution = svd
            .solve(&(-b.column(anchor)), cutoff)
            .map_err(|_| failed())?;
        for (&i, &value) in free.iter().zip(solution.iter()) {
            z[i] = value;
        }
        if !z.iter().all(|v| v.is_finite()) || !z.sum().is_finite() {
            return Err(failed());
        }
    }
    z[anchor] = 1. - z.sum();
    Ok(z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhausted_budget_is_not_success() {
        let b = DMatrix::identity(3, 3);
        assert!(matches!(
            simplex(&b, 1),
            Err(AnalysisError::NotConverged { .. })
        ));
        assert!(simplex(&b, 2).is_ok());
    }
}
