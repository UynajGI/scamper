//! Maximum Entropy analytic continuation.
//!
//! Given `G_i = sum_j K_ij A_j` with Gaussian errors `sigma_i`, recover the
//! non-negative `A` by maximizing
//!
//! `Q(A) = alpha S(A) - chi^2(A)/2`,
//!
//! `S = sum_j d_omega [A_j - m_j - A_j ln(A_j / m_j)]`, with a flat or
//! user-supplied default model `m`. The Newton iteration works in
//! `u = ln(A/m)`, so positivity is automatic. `alpha` is selected from the
//! supplied grid by the classical `chi^2 ~ N_tau` criterion.
//!
//! [`maximum_entropy`] searches the full frequency space. [`maximum_entropy_svd`]
//! is the Bryan variant: it rotates `u` onto the right singular vectors of the
//! whitened kernel and keeps only the significant singular values, which
//! removes the null-space directions that make the full Newton system
//! ill-conditioned at small `alpha`.

use nalgebra::{DMatrix, DVector, SymmetricEigen};

use super::AnalysisError;

/// Input for Maximum Entropy continuation.
#[derive(Debug, Clone, PartialEq)]
pub struct MaxEntInput {
    /// Frequency grid (uniform).
    pub omega: Vec<f64>,
    /// Row-major kernel, `values.len() x omega.len()`; include the
    /// frequency quadrature weight in the kernel.
    pub kernel: Vec<f64>,
    /// Imaginary-time (or otherwise transformed) data.
    pub values: Vec<f64>,
    /// Positive Gaussian errors, one per value.
    pub errors: Vec<f64>,
    /// Positive default model on the frequency grid.
    pub default: Vec<f64>,
    /// Regularization grid to scan.
    pub alphas: Vec<f64>,
}

/// Maximum Entropy solution.
#[derive(Debug, Clone, PartialEq)]
pub struct MaxEntSolution {
    /// Selected regularization strength.
    pub alpha: f64,
    /// Recovered non-negative spectral function.
    pub spectral: Vec<f64>,
    /// Chi-squared at the solution.
    pub chi_squared: f64,
    /// Entropy at the solution.
    pub entropy: f64,
    /// Newton iterations at the selected alpha.
    pub iterations: usize,
}

struct Prepared {
    kernel: DMatrix<f64>,
    data: DVector<f64>,
    errors: DVector<f64>,
    default: DVector<f64>,
    weighted_kernel: DMatrix<f64>,
    spacing: f64,
    n_values: usize,
}

/// Recover a non-negative spectrum by Maximum Entropy continuation.
pub fn maximum_entropy(input: &MaxEntInput) -> Result<MaxEntSolution, AnalysisError> {
    let prepared = prepare(input)?;
    let basis = DMatrix::<f64>::identity(prepared.default.len(), prepared.default.len());
    scan_alphas(input, &prepared, &basis)
}

/// Recover a non-negative spectrum with the Bryan SVD variant.
///
/// `rcond` keeps squared singular values above `rcond * sigma_max^2`; the default
/// full-space method is recovered in the limit of a full-rank basis.
pub fn maximum_entropy_svd(
    input: &MaxEntInput,
    rcond: f64,
) -> Result<MaxEntSolution, AnalysisError> {
    let (prepared, basis) = prepare_bryan(input, rcond)?;
    scan_alphas(input, &prepared, &basis)
}

/// Dimension used by `maximum_entropy_svd`, independent of alpha convergence.
pub(crate) fn bryan_rank(input: &MaxEntInput, rcond: f64) -> Result<usize, AnalysisError> {
    prepare_bryan(input, rcond).map(|(_, basis)| basis.ncols())
}

fn prepare_bryan(
    input: &MaxEntInput,
    rcond: f64,
) -> Result<(Prepared, DMatrix<f64>), AnalysisError> {
    if !rcond.is_finite() || !(0.0..1.0).contains(&rcond) {
        return Err(AnalysisError::invalid(
            "rcond",
            "must be finite and in [0, 1)",
        ));
    }
    let prepared = prepare(input)?;
    if !prepared.weighted_kernel.iter().all(|x| x.is_finite()) {
        return Err(AnalysisError::invalid(
            "kernel",
            "nonfinite weighted Gram matrix",
        ));
    }
    let basis = singular_basis(&prepared.weighted_kernel, rcond)?;
    Ok((prepared, basis))
}

fn prepare(input: &MaxEntInput) -> Result<Prepared, AnalysisError> {
    let n_omega = input.omega.len();
    let n_values = input.values.len();
    if n_omega == 0 || n_values == 0 {
        return Err(AnalysisError::invalid(
            "grid",
            "omega and values must be non-empty",
        ));
    }
    if input.kernel.len() != n_values * n_omega {
        return Err(AnalysisError::invalid(
            "kernel",
            "expected values.len() * omega.len() entries",
        ));
    }
    if input.errors.len() != n_values || input.default.len() != n_omega {
        return Err(AnalysisError::invalid(
            "errors/default",
            "dimension mismatch with values or omega",
        ));
    }
    if input.alphas.is_empty() {
        return Err(AnalysisError::invalid("alphas", "must be non-empty"));
    }
    if input
        .errors
        .iter()
        .any(|&error| !error.is_finite() || error <= 0.0)
    {
        return Err(AnalysisError::invalid(
            "errors",
            "must be finite and positive",
        ));
    }
    if input
        .default
        .iter()
        .any(|&value| !value.is_finite() || value <= 0.0)
    {
        return Err(AnalysisError::invalid(
            "default",
            "must be finite and positive",
        ));
    }
    if n_omega > 1 {
        let spacing = input.omega[1] - input.omega[0];
        if !spacing.is_finite() || spacing <= 0.0 {
            return Err(AnalysisError::invalid("omega", "must be increasing"));
        }
        for window in input.omega.windows(2) {
            if (window[1] - window[0] - spacing).abs() > 1e-10 * spacing.abs().max(1.0) {
                return Err(AnalysisError::invalid("omega", "must be uniform"));
            }
        }
    }
    let spacing = if n_omega > 1 {
        input.omega[1] - input.omega[0]
    } else {
        1.0
    };

    let kernel = DMatrix::from_row_slice(n_values, n_omega, &input.kernel);
    let data = DVector::from_column_slice(&input.values);
    let errors = DVector::from_column_slice(&input.errors);
    let default = DVector::from_column_slice(&input.default);
    let weighted_kernel = DMatrix::from_fn(n_omega, n_omega, |row, column| {
        (0..n_values)
            .map(|index| {
                kernel[(index, row)] * kernel[(index, column)] / (errors[index] * errors[index])
            })
            .sum::<f64>()
    });
    Ok(Prepared {
        kernel,
        data,
        errors,
        default,
        weighted_kernel,
        spacing,
        n_values,
    })
}

fn singular_basis(
    weighted_kernel: &DMatrix<f64>,
    rcond: f64,
) -> Result<DMatrix<f64>, AnalysisError> {
    let eigen = SymmetricEigen::new(weighted_kernel.clone());
    let mut order: Vec<usize> = (0..eigen.eigenvalues.len()).collect();
    order.sort_by(|&left, &right| eigen.eigenvalues[right].total_cmp(&eigen.eigenvalues[left]));
    let largest = eigen.eigenvalues[order[0]];
    if !largest.is_finite() || largest <= 0.0 {
        return Err(AnalysisError::invalid(
            "kernel",
            "the weighted kernel has no positive singular values",
        ));
    }
    let threshold = largest * rcond;
    let kept: Vec<usize> = order
        .into_iter()
        .filter(|&index| eigen.eigenvalues[index] > threshold)
        .collect();
    let mut basis = DMatrix::<f64>::zeros(weighted_kernel.nrows(), kept.len());
    for (column, &index) in kept.iter().enumerate() {
        for row in 0..weighted_kernel.nrows() {
            basis[(row, column)] = eigen.eigenvectors[(row, index)];
        }
    }
    Ok(basis)
}

fn scan_alphas(
    input: &MaxEntInput,
    prepared: &Prepared,
    basis: &DMatrix<f64>,
) -> Result<MaxEntSolution, AnalysisError> {
    let mut best: Option<(MaxEntSolution, f64)> = None;
    for &alpha in &input.alphas {
        if !alpha.is_finite() || alpha <= 0.0 {
            continue;
        }
        let Ok((spectral, chi_squared, entropy, iterations)) = solve_alpha(prepared, basis, alpha)
        else {
            continue;
        };
        let distance = (chi_squared - prepared.n_values as f64).abs();
        let solution = MaxEntSolution {
            alpha,
            spectral,
            chi_squared,
            entropy,
            iterations,
        };
        if best
            .as_ref()
            .map(|(_, best_distance)| distance < *best_distance)
            .unwrap_or(true)
        {
            best = Some((solution, distance));
        }
    }
    best.map(|(solution, _)| solution)
        .ok_or(AnalysisError::NotConverged { gradient: f64::NAN })
}

fn entropy_term(value: f64, prior: f64, spacing: f64) -> f64 {
    if value > 0.0 {
        spacing * (value - prior - value * (value / prior).ln())
    } else {
        -spacing * prior
    }
}

fn solve_alpha(
    prepared: &Prepared,
    basis: &DMatrix<f64>,
    alpha: f64,
) -> Result<(Vec<f64>, f64, f64, usize), AnalysisError> {
    let n_omega = prepared.default.len();
    let rank = basis.ncols();
    let mut coefficients = DVector::<f64>::zeros(rank);
    let mut spectral = prepared.default.clone();
    for iteration in 0..500 {
        let iterations = iteration + 1;
        let model = &prepared.kernel * &spectral;
        let residual = &prepared.data - model;
        let chi_squared: f64 = residual
            .iter()
            .zip(prepared.errors.iter())
            .map(|(value, error)| (value / error).powi(2))
            .sum();
        let entropy: f64 = (0..n_omega)
            .map(|index| entropy_term(spectral[index], prepared.default[index], prepared.spacing))
            .sum();
        let weighted_residual: DVector<f64> = DVector::from_iterator(
            n_omega,
            (0..n_omega).map(|column| {
                (0..prepared.data.len())
                    .map(|row| {
                        prepared.kernel[(row, column)] * residual[row]
                            / (prepared.errors[row] * prepared.errors[row])
                    })
                    .sum()
            }),
        );
        let gradient = basis.transpose() * &weighted_residual - alpha * &coefficients;
        let norm = gradient
            .iter()
            .fold(0.0_f64, |norm, &value| norm.max(value.abs()));
        if norm < 1e-6 {
            return Ok((
                spectral.iter().copied().collect(),
                chi_squared,
                entropy,
                iterations,
            ));
        }
        let projected_hessian = {
            let weighted = &prepared.weighted_kernel * DMatrix::from_diagonal(&spectral);
            basis.transpose() * (weighted * basis)
        };
        let hessian = -alpha * DMatrix::<f64>::identity(rank, rank) - projected_hessian;
        let mut step = hessian
            .lu()
            .solve(&(-gradient.clone()))
            .ok_or(AnalysisError::NotConverged { gradient: norm })?;
        for value in step.iter_mut() {
            *value = value.clamp(-2.0, 2.0);
        }
        let slope = gradient.dot(&step);
        let quality = |spectral: &DVector<f64>| -> f64 {
            let model = &prepared.kernel * spectral;
            let residual = &prepared.data - model;
            let chi_squared: f64 = residual
                .iter()
                .zip(prepared.errors.iter())
                .map(|(value, error)| (value / error).powi(2))
                .sum();
            let entropy: f64 = (0..n_omega)
                .map(|index| {
                    let value = spectral[index];
                    let prior = prepared.default[index];
                    prepared.spacing * (value - prior - value * (value / prior).ln())
                })
                .sum();
            alpha * entropy - 0.5 * chi_squared
        };
        let current = quality(&spectral);
        let mut step_size = 1.0;
        let mut accepted = false;
        while step_size > 1e-12 {
            let trial_coefficients = &coefficients + step_size * &step;
            let trial_u = basis * &trial_coefficients;
            let trial: DVector<f64> = DVector::from_iterator(
                n_omega,
                (0..n_omega).map(|index| prepared.default[index] * trial_u[index].exp()),
            );
            if trial.iter().all(|value| value.is_finite())
                && quality(&trial) >= current + 1e-4 * step_size * slope
            {
                coefficients = trial_coefficients;
                spectral = trial;
                accepted = true;
                break;
            }
            step_size *= 0.5;
        }
        if !accepted {
            return Err(AnalysisError::NotConverged { gradient: norm });
        }
    }
    Err(AnalysisError::NotConverged { gradient: f64::NAN })
}
