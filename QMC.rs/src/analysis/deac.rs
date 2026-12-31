//! Differential evolution analytic continuation on a uniform frequency grid.
//! The row-major kernel includes the quadrature weights, as in [`MaxEntInput`].
//! Use [`whiten_covariance`] once before comparing DEAC, MaxEnt and Bryan.

use super::{AnalysisError, MaxEntInput};
use nalgebra::{DMatrix, SymmetricEigen};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

mod nnls;
pub use nnls::fixed_integral_nnls;

/// Parameters for one reproducible, fixed-budget DEAC run.
#[derive(Clone, Copy, Debug)]
pub struct DeacOptions {
    /// At least four spectra (target and three distinct donors).
    pub population: usize,
    /// Number of synchronous selection steps.
    pub generations: usize,
    /// Initial crossover probability in (0, 1].
    pub crossover: f64,
    /// Initial differential weight in (0, 2].
    pub weight: f64,
    /// Independent probability of redrawing each control parameter per trial.
    pub adaptation: f64,
    /// Positive target integral of the spectral density.
    pub integral: f64,
    /// Xoshiro256++ seed.
    pub seed: u64,
}

impl Default for DeacOptions {
    fn default() -> Self {
        Self {
            population: 48,
            generations: 600,
            crossover: 0.9,
            weight: 0.8,
            adaptation: 0.1,
            integral: 1.0,
            seed: 218,
        }
    }
}

/// Best individual at the end of a DEAC run.
#[derive(Clone, Debug, PartialEq)]
pub struct DeacSolution {
    /// Nonnegative density in input frequency order.
    pub spectral: Vec<f64>,
    /// Sum of squared standardized residuals, without division by mode count.
    pub chi_squared: f64,
}

/// Full-sample fit and pointwise delete-one-bin jackknife standard errors.
#[derive(Clone, Debug, PartialEq)]
pub struct DeacJackknife {
    /// Fit to the mean of all bins, without a bias correction.
    pub solution: DeacSolution,
    /// Standard errors of the density in input frequency order.
    pub spectral_errors: Vec<f64>,
}

/// Refit DEAC after deleting each independent, equally weighted observation bin.
///
/// Each row of `bins` is a complete observation vector in kernel row order.
/// Only the grid and weighted kernel of `template` are used. Each fit estimates
/// the covariance of its own mean and applies [`whiten_covariance`] with `rcond`.
/// All B+1 fits reuse the same seed and integral. The errors are conditional on
/// the optimization budget and can be unstable if the retained rank changes.
/// At least three bins and nonzero covariance in every fit are required.
pub fn deac_jackknife(
    template: &MaxEntInput,
    bins: &[Vec<f64>],
    rcond: f64,
    options: DeacOptions,
) -> Result<DeacJackknife, AnalysisError> {
    let count = bins.len();
    let m = validate_bins(bins)?;
    let mut input = template.clone();
    input.values.resize(m, 0.);
    input.values.fill(0.);
    validate_data(&input)?;
    let mut covariance =
        vec![
            0.;
            m.checked_mul(m)
                .ok_or_else(|| AnalysisError::invalid("bins", "covariance too large"))?
        ];
    let mut fit = |omit: Option<usize>| {
        let n = (count - usize::from(omit.is_some())) as f64;
        let rows = || {
            bins.iter()
                .enumerate()
                .filter_map(|(i, row)| (Some(i) != omit).then_some(row))
        };
        // Center on a retained row so identical bins have exactly zero scatter.
        let origin = &bins[usize::from(omit == Some(0))];
        input.values.fill(0.);
        for row in rows() {
            for j in 0..m {
                input.values[j] += (row[j] - origin[j]) / n;
            }
        }
        covariance.fill(0.);
        for row in rows() {
            let delta = |j: usize| (row[j] - origin[j]) - input.values[j];
            for (i, line) in covariance.chunks_exact_mut(m).enumerate() {
                for (j, c) in line.iter_mut().enumerate() {
                    *c += delta(i) * delta(j) / (n * (n - 1.));
                }
            }
        }
        for (mean, base) in input.values.iter_mut().zip(origin) {
            *mean += base;
        }
        deac(&whiten_covariance(&input, &covariance, rcond)?, options)
    };
    let solution = fit(None)?;
    let mut mean = vec![0.; solution.spectral.len()];
    let mut spectral_errors = vec![0.; mean.len()];
    for i in 0..count {
        let sample = fit(Some(i))?;
        for (j, &x) in sample.spectral.iter().enumerate() {
            let delta = x - mean[j];
            mean[j] += delta / (i + 1) as f64;
            spectral_errors[j] += delta * (x - mean[j]);
        }
    }
    let factor = (count - 1) as f64 / count as f64;
    for error in &mut spectral_errors {
        *error = (factor * *error).sqrt();
        if !error.is_finite() {
            return Err(AnalysisError::invalid("bins", "nonfinite jackknife error"));
        }
    }
    Ok(DeacJackknife {
        solution,
        spectral_errors,
    })
}

fn validate_bins(bins: &[Vec<f64>]) -> Result<usize, AnalysisError> {
    let count = bins.len();
    let m = bins.first().map_or(0, Vec::len);
    if count < 3
        || m == 0
        || bins
            .iter()
            .any(|row| row.len() != m || row.iter().any(|x| !x.is_finite()))
    {
        return Err(AnalysisError::invalid(
            "bins",
            "expected at least three finite, equally sized nonempty bins",
        ));
    }
    Ok(m)
}

fn validate_data(input: &MaxEntInput) -> Result<(), AnalysisError> {
    let n = input.omega.len();
    if n == 0
        || input.values.is_empty()
        || n.checked_mul(input.values.len()) != Some(input.kernel.len())
        || !input
            .kernel
            .iter()
            .chain(&input.values)
            .chain(&input.omega)
            .all(|x| x.is_finite())
    {
        return Err(AnalysisError::invalid(
            "data",
            "expected finite nonempty data and a matching kernel",
        ));
    }
    Ok(())
}

/// Project the kernel and observations onto standardized covariance eigenmodes.
///
/// `covariance` is the row-major covariance of the mean. It replaces `errors`.
/// Keep eigenvalues strictly above `rcond * lambda_max`, where `0 <= rcond < 1`.
/// The returned unit errors let all three solvers use the same likelihood.
pub fn whiten_covariance(
    input: &MaxEntInput,
    covariance: &[f64],
    rcond: f64,
) -> Result<MaxEntInput, AnalysisError> {
    validate_data(input)?;
    let m = input.values.len();
    if !(0.0..1.0).contains(&rcond) {
        return Err(AnalysisError::invalid(
            "rcond",
            "expected a cutoff in [0, 1)",
        ));
    }
    if m.checked_mul(m) != Some(covariance.len()) || !covariance.iter().all(|x| x.is_finite()) {
        return Err(AnalysisError::invalid(
            "covariance",
            "expected a finite square matrix matching values",
        ));
    }
    let c = DMatrix::from_row_slice(m, m, covariance);
    let tol = 32.0 * f64::EPSILON * m as f64 * c.amax();
    if (0..m).any(|i| (0..i).any(|j| (c[(i, j)] - c[(j, i)]).abs() > tol)) {
        return Err(AnalysisError::invalid("covariance", "must be symmetric"));
    }
    let eig = SymmetricEigen::try_new(c, f64::EPSILON, 100 * m)
        .ok_or_else(|| AnalysisError::invalid("covariance", "eigendecomposition failed"))?;
    let largest = eig.eigenvalues.max();
    if largest <= 0.0 || eig.eigenvalues.iter().any(|&x| !x.is_finite() || x < -tol) {
        return Err(AnalysisError::invalid(
            "covariance",
            "expected a nonzero positive semidefinite matrix",
        ));
    }
    let n = input.omega.len();
    let mut kernel = Vec::new();
    let mut values = Vec::new();
    for (i, &lambda) in eig.eigenvalues.iter().enumerate() {
        if lambda <= largest * rcond {
            continue;
        }
        let scale = lambda.sqrt();
        let project = |data: &[f64], stride| {
            eig.eigenvectors
                .column(i)
                .iter()
                .zip(data.iter().step_by(stride))
                .map(|(u, x)| u * x)
                .sum::<f64>()
                / scale
        };
        values.push(project(&input.values, 1));
        kernel.extend((0..n).map(|j| project(&input.kernel[j..], n)));
    }
    let result = MaxEntInput {
        errors: vec![1.; values.len()],
        values,
        kernel,
        omega: input.omega.clone(),
        default: input.default.clone(),
        alphas: input.alphas.clone(),
    };
    validate_data(&result)?;
    Ok(result)
}

#[derive(Clone)]
struct Individual {
    spectrum: Vec<f64>,
    chi: f64,
    crossover: f64,
    weight: f64,
}

impl Individual {
    fn evaluate(&mut self, input: &MaxEntInput, sum: f64) {
        let scale = sum / self.spectrum.iter().sum::<f64>();
        for x in &mut self.spectrum {
            *x *= scale;
        }
        self.chi = input
            .kernel
            .chunks_exact(self.spectrum.len())
            .zip(&input.values)
            .zip(&input.errors)
            .map(|((row, y), sigma)| {
                let model = row
                    .iter()
                    .zip(&self.spectrum)
                    .map(|(k, a)| k * a)
                    .sum::<f64>();
                ((model - y) / sigma).powi(2)
            })
            .sum();
    }
}

fn validate_deac_options(options: &DeacOptions, sum: f64) -> Result<(), AnalysisError> {
    if options.population < 4
        || options.generations == 0
        || !(options.crossover > 0.0 && options.crossover <= 1.0)
        || !(options.weight > 0.0 && options.weight <= 2.0)
        || !(0.0..=1.0).contains(&options.adaptation)
        || !sum.is_finite()
        || sum <= 0.0
    {
        return Err(AnalysisError::invalid(
            "options",
            "invalid population, generation budget, control parameters or integral",
        ));
    }
    Ok(())
}

fn validate_fit(input: &MaxEntInput) -> Result<f64, AnalysisError> {
    validate_data(input)?;
    let n = input.omega.len();
    if n < 2 {
        return Err(AnalysisError::invalid(
            "omega",
            "need at least two frequencies",
        ));
    }
    let step = input.omega[1] - input.omega[0];
    if !step.is_finite()
        || step <= 0.0
        || input
            .omega
            .windows(2)
            .any(|w| (w[1] - w[0] - step).abs() > 1e-10 * step)
    {
        return Err(AnalysisError::invalid(
            "omega",
            "expected an increasing uniform grid",
        ));
    }
    if input.errors.len() != input.values.len()
        || input.errors.iter().any(|&x| !x.is_finite() || x <= 0.0)
    {
        return Err(AnalysisError::invalid(
            "errors",
            "expected one positive finite error per observation",
        ));
    }
    Ok(step)
}

/// Recover a spectrum using independent DE/rand/1 trials with reflection at zero.
///
/// Only `omega`, `kernel`, `values` and `errors` are used. No entropy prior or
/// MaxEnt solution enters the population. Inspect the final chi-square since
/// exhausting the generation budget does not imply convergence.
pub fn deac(input: &MaxEntInput, options: DeacOptions) -> Result<DeacSolution, AnalysisError> {
    let step = validate_fit(input)?;
    let n = input.omega.len();
    let sum = options.integral / step;
    validate_deac_options(&options, sum)?;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(options.seed);
    let mut population = Vec::new();
    population
        .try_reserve_exact(options.population)
        .map_err(|_| AnalysisError::invalid("population", "population too large"))?;
    for _ in 0..options.population {
        let mut member = Individual {
            spectrum: (0..n).map(|_| rng.random()).collect(),
            chi: 0.,
            crossover: options.crossover,
            weight: options.weight,
        };
        member.evaluate(input, sum);
        if !member.chi.is_finite() {
            return Err(AnalysisError::invalid(
                "fitness",
                "nonfinite initial chi-square",
            ));
        }
        population.push(member);
    }
    let mut next = population.clone();
    for _ in 0..options.generations {
        for (i, trial) in next.iter_mut().enumerate() {
            let parent = &population[i];
            trial.crossover = if rng.random_bool(options.adaptation) {
                rng.random()
            } else {
                parent.crossover
            };
            trial.weight = if rng.random_bool(options.adaptation) {
                2.0 * rng.random::<f64>()
            } else {
                parent.weight
            };
            let mut donors = [0; 3];
            for j in 0..3 {
                loop {
                    let index = rng.random_range(0..population.len());
                    if index != i && !donors[..j].contains(&index) {
                        donors[j] = index;
                        break;
                    }
                }
            }
            let [a, b, c] = donors.map(|index| &population[index].spectrum);
            for (j, x) in trial.spectrum.iter_mut().enumerate() {
                *x = if rng.random_bool(trial.crossover) {
                    (a[j] + trial.weight * (b[j] - c[j])).abs()
                } else {
                    parent.spectrum[j]
                };
            }
            trial.evaluate(input, sum);
            if !trial.chi.is_finite() || trial.chi > parent.chi {
                trial.spectrum.copy_from_slice(&parent.spectrum);
                trial.chi = parent.chi;
                trial.crossover = parent.crossover;
                trial.weight = parent.weight;
            }
        }
        std::mem::swap(&mut population, &mut next);
    }
    let best = population
        .into_iter()
        .min_by(|a, b| a.chi.total_cmp(&b.chi))
        .expect("at least four individuals");
    Ok(DeacSolution {
        spectral: best.spectrum,
        chi_squared: best.chi,
    })
}
