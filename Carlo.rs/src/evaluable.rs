//! Jackknife resampling for error propagation.
//!
//! Jackknife resampling allows computing errors on derived observables
//! (functions of primary observables) while properly propagating correlations.
//!
//! # Usage
//!
//! Use [`jackknife()`] to compute a derived observable with error propagation.
//!
//! # Theory
//!
//! Jackknife creates n resampled datasets by omitting one bin at a time,
//! computes the derived observable on each, and estimates error from
//! the variance of these jackknife estimates.

pub mod multistate;
mod ratio;
pub use ratio::{paired_ratio, paired_ratio_with_compute, PairedRatio};

use crate::merge::ResultObservable;
use crate::CarloError;
use ndarray::ArrayD;
use std::collections::HashMap;

/// Result type for jackknife resampling: (mean, error, covariance)
pub type JackknifeResult = (ArrayD<f64>, ArrayD<f64>, Option<ArrayD<f64>>);

/// Resample synchronized bins on the last axis. Scalar `bin_matrix` columns
/// `[n, 1]` also accept the original `[0, 0]` callback indexing.
pub fn jackknife<F, T>(
    func: F,
    sample_sets: &[ArrayD<T>],
    estimate_covariance: bool,
) -> Result<JackknifeResult, CarloError>
where
    F: Fn(&[ArrayD<T>]) -> ArrayD<T>,
    T: ndarray::LinalgScalar
        + std::fmt::Debug
        + num_traits::ToPrimitive
        + num_traits::FromPrimitive
        + ndarray::ScalarOperand,
{
    let (count, evaluate) = prepare_jackknife(&func, sample_sets)?;
    let full = evaluate(None)?;
    if count == 1 {
        return Ok(single_bin(full));
    }
    let pseudo = jackknife_pseudovalues(&full, count, (0..count).map(|k| evaluate(Some(k))))?;
    Ok(jackknife_statistics(&pseudo, estimate_covariance))
}

pub fn jackknife_with_compute<F, T>(
    context: &crate::compute::ComputeContext,
    func: F,
    sample_sets: &[ArrayD<T>],
    estimate_covariance: bool,
) -> Result<JackknifeResult, CarloError>
where
    F: Fn(&[ArrayD<T>]) -> ArrayD<T> + Sync,
    T: ndarray::LinalgScalar
        + std::fmt::Debug
        + num_traits::ToPrimitive
        + num_traits::FromPrimitive
        + ndarray::ScalarOperand
        + Sync
        + Send,
{
    let (count, evaluate) = prepare_jackknife(&func, sample_sets)?;
    let full = evaluate(None)?;
    if count == 1 {
        return Ok(single_bin(full));
    }
    let compute_error = |error: crate::compute::ComputeError| CarloError::InvalidConfig {
        field: "jackknife".into(),
        reason: error.to_string(),
    };
    let width = context.threads().min(count);
    let len = full.len();
    let reserve = |n: usize| {
        let size = len
            .checked_mul(n)
            .ok_or_else(|| compute_error(crate::compute::ComputeError::ShapeOverflow))?;
        context.reserve::<f64>(size).map_err(compute_error)
    };
    let _pseudo = reserve(count)?;
    let pseudo = {
        let _batch = reserve(width)?;
        let deletions = (0..count).step_by(width).flat_map(|start| {
            context.map_indexed(width.min(count - start), |i| evaluate(Some(start + i)))
        });
        jackknife_pseudovalues(&full, count, deletions)?
    };
    let (mean, error, _) = jackknife_statistics(&pseudo, false);
    let covariance = (estimate_covariance && mean.len() > 1)
        .then(|| crate::merge::cov_of_mean_with_compute(context, &pseudo))
        .transpose()
        .map_err(compute_error)?;
    Ok((mean, error, covariance))
}

fn single_bin(full: ArrayD<f64>) -> JackknifeResult {
    let error = ArrayD::from_elem(full.raw_dim(), f64::NAN);
    (full, error, None)
}

type PreparedJackknife<F> = Result<(usize, F), CarloError>;

fn prepare_jackknife<'a, F, T>(
    func: &'a F,
    sample_sets: &'a [ArrayD<T>],
) -> PreparedJackknife<impl Fn(Option<usize>) -> Result<ArrayD<f64>, CarloError> + 'a>
where
    F: Fn(&[ArrayD<T>]) -> ArrayD<T>,
    T: ndarray::LinalgScalar
        + num_traits::ToPrimitive
        + num_traits::FromPrimitive
        + ndarray::ScalarOperand,
{
    use ndarray::Axis;
    let invalid = |reason: &str| CarloError::InvalidConfig {
        field: "samples".into(),
        reason: reason.into(),
    };
    if sample_sets.is_empty() || sample_sets.iter().any(|s| s.is_empty() || s.ndim() == 0) {
        return Err(invalid("empty sample set or missing bin axis"));
    }
    let bin_axis = |s: &ArrayD<T>| match s.shape() {
        [_, 1] => Axis(0),
        _ => Axis(s.ndim() - 1),
    };
    let first = &sample_sets[0];
    let count = first.len_of(bin_axis(first));
    if sample_sets.iter().any(|s| s.len_of(bin_axis(s)) != count) {
        return Err(invalid("unaligned bin counts"));
    }
    let sums: Vec<_> = sample_sets
        .iter()
        .map(|s| s.sum_axis(bin_axis(s)))
        .collect();
    let evaluate = move |skip: Option<usize>| {
        let divisor = T::from_usize(count - usize::from(skip.is_some()))
            .ok_or_else(|| invalid("bin count out of range"))?;
        let args: Vec<_> = sample_sets
            .iter()
            .zip(&sums)
            .map(|(s, sum)| {
                let mean = match skip {
                    Some(k) => (sum - &s.index_axis(bin_axis(s), k)) / divisor,
                    None => sum / divisor,
                };
                if mean.ndim() == 0 || matches!(s.shape(), [_, 1]) {
                    mean.insert_axis(Axis(0))
                } else {
                    mean
                }
            })
            .collect();
        let output = func(&args).mapv(|v| v.to_f64().unwrap_or(f64::NAN));
        if output.iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite jackknife estimate"));
        }
        Ok(output)
    };
    Ok((count, evaluate))
}

fn jackknife_pseudovalues(
    full: &ArrayD<f64>,
    count: usize,
    mut deletions: impl Iterator<Item = Result<ArrayD<f64>, CarloError>>,
) -> Result<ArrayD<f64>, CarloError> {
    let mut shape = full.shape().to_vec();
    shape.push(count);
    let mut pseudo = ArrayD::zeros(shape);
    for mut column in pseudo.axis_iter_mut(ndarray::Axis(full.ndim())) {
        let deleted = deletions.next().ok_or_else(|| CarloError::InvalidConfig {
            field: "jackknife".into(),
            reason: "missing deleted estimate".into(),
        })??;
        if deleted.shape() != full.shape() {
            return Err(CarloError::InvalidConfig {
                field: "jackknife".into(),
                reason: "derived observable changed shape on deletion".into(),
            });
        }
        column.assign(&(full + &((full - &deleted) * (count - 1) as f64)));
    }
    if !pseudo.iter().all(|x| x.is_finite()) {
        return Err(CarloError::InvalidConfig {
            field: "jackknife".into(),
            reason: "nonfinite full or deleted estimate".into(),
        });
    }
    Ok(pseudo)
}

fn jackknife_statistics(pseudo: &ArrayD<f64>, covariance: bool) -> JackknifeResult {
    let axis = ndarray::Axis(pseudo.ndim() - 1);
    let n = pseudo.len_of(axis) as f64;
    let mean = pseudo.sum_axis(axis) / n;
    let error = pseudo
        .var_axis(axis, 1.)
        .mapv(|variance| (variance / n).sqrt());
    let covariance = (covariance && mean.len() > 1).then(|| crate::merge::cov_of_mean(pseudo));
    (mean, error, covariance)
}

/// Evaluator for defining derived observables.
///
/// Uses `f64` as the scalar type for computed values.
pub struct Evaluator {
    observables: HashMap<String, ResultObservable<f64>>,
    evaluables: HashMap<String, ArrayD<f64>>,
    derived: HashMap<String, ResultObservable<f64>>,
    estimate_covariance: bool,
}

impl Evaluator {
    pub fn new(
        observables: HashMap<String, ResultObservable<f64>>,
        estimate_covariance: bool,
    ) -> Self {
        Self {
            observables,
            evaluables: HashMap::new(),
            derived: HashMap::new(),
            estimate_covariance,
        }
    }

    pub fn observables(&self) -> &HashMap<String, ResultObservable<f64>> {
        &self.observables
    }

    pub fn evaluables(&self) -> &HashMap<String, ArrayD<f64>> {
        &self.evaluables
    }

    /// Define an evaluable (derived observable) using jackknife resampling.
    ///
    /// # Arguments
    /// - `name`: Name of the evaluable
    /// - `ingredients`: Names of the observables to use
    /// - `func`: Function that computes the derived observable from ingredient means
    ///
    /// # Example
    /// ```text
    /// evaluator.evaluate("susceptibility", &["magnetization", "magnetization_sq"], |args| {
    ///     &args[1] - &(&args[0] * &args[0])  // χ = <M²> - <M>²
    /// });
    /// ```
    pub fn evaluate<F>(
        &mut self,
        name: &str,
        ingredients: &[&str],
        func: F,
    ) -> Result<(), CarloError>
    where
        F: Fn(&[ArrayD<f64>]) -> ArrayD<f64>,
    {
        // Check that all ingredients exist
        let missing: Vec<&&str> = ingredients
            .iter()
            .filter(|i| !self.observables.contains_key(**i))
            .collect();

        if !missing.is_empty() {
            tracing::warn!(
                "Evaluable '{}': ingredients {:?} not found. Skipping...",
                name,
                missing
            );
            return Ok(());
        }

        let inputs: Vec<_> = ingredients.iter().map(|i| &self.observables[*i]).collect();
        let result = evaluate_bins(&inputs, func, self.estimate_covariance)?;
        self.evaluables.insert(name.to_owned(), result.mean.clone());
        self.derived.insert(name.to_owned(), result);
        Ok(())
    }

    pub fn into_results(mut self) -> HashMap<String, ResultObservable<f64>> {
        self.observables.extend(self.derived);
        self.observables
    }
}

fn evaluate_bins(
    inputs: &[&ResultObservable<f64>],
    func: impl Fn(&[ArrayD<f64>]) -> ArrayD<f64>,
    covariance: bool,
) -> Result<ResultObservable<f64>, CarloError> {
    use ndarray::Axis;
    let invalid = |reason: &str| CarloError::InvalidConfig {
        field: "jackknife".into(),
        reason: reason.into(),
    };
    let first = inputs
        .first()
        .ok_or_else(|| invalid("missing ingredients"))?;
    let count = first.rebin_means.shape().last().copied().unwrap_or(0);
    if count < 2
        || inputs.iter().any(|obs| {
            obs.internal_bin_length != first.internal_bin_length
                || obs.rebin_length != first.rebin_length
                || obs.rebin_means.shape().last() != Some(&count)
                || obs.rebin_means.is_empty()
        })
    {
        return Err(invalid("need at least two aligned bins of the same width"));
    }
    let n = count as f64;
    let sums: Vec<_> = inputs
        .iter()
        .map(|obs| {
            let bins = &obs.rebin_means;
            bins.sum_axis(Axis(bins.ndim() - 1))
        })
        .collect();
    let evaluate = |skip: Option<usize>| {
        let args: Vec<_> = inputs
            .iter()
            .zip(&sums)
            .map(|(obs, sum)| {
                let bins = &obs.rebin_means;
                let mean = match skip {
                    None => sum / n,
                    Some(k) => (sum - &bins.index_axis(Axis(bins.ndim() - 1), k)) / (n - 1.),
                };
                if mean.ndim() == 0 {
                    mean.insert_axis(Axis(0))
                } else {
                    mean
                }
            })
            .collect();
        func(&args)
    };
    let deletions = (0..count).map(|k| Ok(evaluate(Some(k))));
    let pseudo = jackknife_pseudovalues(&evaluate(None), count, deletions)?;
    let (mean, error, covariance) = jackknife_statistics(&pseudo, covariance);
    Ok(ResultObservable {
        internal_bin_length: first.internal_bin_length,
        rebin_length: first.rebin_length,
        autocorrelation_time: ArrayD::zeros(mean.raw_dim()),
        mean,
        error,
        covariance,
        rebin_means: pseudo,
    })
}

/// MultiplexEvaluator for parallel tempering chains.
///
/// Allows registering multiple evaluation functions (one per PT chain)
/// and stacking the results together.
///
/// # Usage
///
/// ```text
/// let mut multi_eval = MultiplexEvaluator::new(4); // 4 PT chains
///
/// // Register evaluator for each chain
/// for chain_idx in 0..4 {
///     multi_eval.evaluate("order_parameter", &["magnetization"], move |args| {
///         // Chain-specific computation
///         args[0] * temperature_factors[chain_idx]
///     });
/// }
///
/// // Run evaluations and stack results
/// multi_eval.run_evaluations(&mut evaluator);
/// ```
pub struct MultiplexEvaluator {
    /// Number of PT chains.
    entry_count: usize,
    /// Registered evaluables: name -> (ingredients, functions).
    evals: HashMap<String, EvaluableEntry>,
}

/// An evaluable entry: (ingredient names, evaluation functions per PT chain).
type EvaluableEntry = (
    Vec<String>,
    Vec<Box<dyn Fn(&[ArrayD<f64>]) -> ArrayD<f64> + Send + Sync>>,
);

impl MultiplexEvaluator {
    /// Create a new MultiplexEvaluator for the given number of chains.
    pub fn new(entry_count: usize) -> Self {
        Self {
            entry_count,
            evals: HashMap::new(),
        }
    }

    /// Register an evaluation function for a chain.
    ///
    /// The function will be called with the ingredient arrays and should return
    /// the computed value for that chain.
    pub fn evaluate<F>(&mut self, name: &str, ingredients: &[&str], func: F)
    where
        F: Fn(&[ArrayD<f64>]) -> ArrayD<f64> + Send + Sync + 'static,
    {
        let entry = self.evals.entry(name.to_string()).or_insert_with(|| {
            (
                ingredients.iter().map(|s| s.to_string()).collect(),
                Vec::new(),
            )
        });

        // Check ingredient consistency
        let existing_ingredients: Vec<&str> = entry.0.iter().map(|s| s.as_str()).collect();
        if existing_ingredients != ingredients {
            tracing::error!(
                "Evaluable '{}' has inconsistent ingredients: {:?} != {:?}",
                name,
                existing_ingredients,
                ingredients
            );
            return;
        }

        entry.1.push(Box::new(func));
    }

    /// Run all registered evaluations and populate the evaluator.
    ///
    /// Results from all chains are stacked along a new first dimension.
    pub fn run_evaluations(&self, evaluator: &mut Evaluator) -> Result<(), CarloError> {
        for (name, (ingredients, funcs)) in &self.evals {
            if funcs.len() != self.entry_count {
                return Err(CarloError::InvalidConfig {
                    field: "multiplex_evaluator".into(),
                    reason: format!(
                        "Evaluable '{}': expected {} functions, got {}",
                        name,
                        self.entry_count,
                        funcs.len()
                    ),
                });
            }

            let inputs: Vec<_> = ingredients.iter().map(String::as_str).collect();

            // Create stacked evaluation function
            let stacked_func = move |args: &[ArrayD<f64>]| -> ArrayD<f64> {
                use ndarray::{Array, IxDyn};

                // Compute result for each chain
                let results: Vec<ArrayD<f64>> = funcs.iter().map(|f| f(args)).collect();

                // Stack results along new first dimension
                if results.is_empty() {
                    return ArrayD::zeros(vec![0]);
                }

                // Get the shape of the result
                let result_shape = results[0].shape();
                let entry_count = results.len();

                // Build stacked array with shape (entry_count, ...result_shape)
                let mut stacked_shape = vec![entry_count];
                stacked_shape.extend(result_shape.iter().copied());

                let total_size: usize = stacked_shape.iter().product();
                let mut stacked_data = Vec::with_capacity(total_size);

                for result in &results {
                    stacked_data.extend(result.iter().copied());
                }

                Array::from_shape_vec(IxDyn(&stacked_shape), stacked_data)
                    .unwrap_or_else(|_| ArrayD::zeros(vec![0]))
            };

            evaluator.evaluate(name, &inputs, stacked_func)?;
            // Preserve the legacy per-bin view of scalar chain means.
            if let Some(result) = evaluator.derived.get(name) {
                if result.mean.shape() == [self.entry_count, 1] {
                    let count = crate::merge::rebin_count(result) as usize;
                    if let Some(view) = result.mean.broadcast(vec![self.entry_count, count]) {
                        evaluator.evaluables.insert(name.clone(), view.to_owned());
                    }
                }
            }
        }

        Ok(())
    }

    /// Get number of chains.
    pub fn entry_count(&self) -> usize {
        self.entry_count
    }

    /// Get number of registered evaluables.
    pub fn len(&self) -> usize {
        self.evals.len()
    }

    /// Check if no evaluables are registered.
    pub fn is_empty(&self) -> bool {
        self.evals.is_empty()
    }
}
