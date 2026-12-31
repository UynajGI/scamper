//! Measurement accumulation with binning.
//!
//! This module provides [`Measurements`] for accumulating observable samples
//! during Monte Carlo simulations, with automatic binning to reduce memory usage.
//!
//! # Scalar and Array Observables
//!
//! [`Accumulator`] supports both scalar (`f64`) and array (`ndarray::ArrayD<f64>`)
//! observables. Shape is determined by the first sample added.
//!
//! # Binning
//!
//! Samples are grouped into bins of configurable size. Each bin stores only
//! the mean of its samples, reducing memory for large simulations while
//! preserving statistical accuracy.
//!
//! # Usage
//!
//! ```text
//! // Scalar observable
//! ctx.measure("Energy", energy_value);
//!
//! // Array observable (e.g. correlation function)
//! let corr: Vec<f64> = compute_correlation();
//! ctx.measure_array("Correlation", &corr);
//! ```
//!
//! # Finalization
//!
//! After simulation completes, [`Measurements::finalize()`] returns estimates
//! for each observable with mean and error.

use crate::estimate::variance_ratio_autocorr;
use crate::estimate::ComplexEstimate;
use crate::{ArrayEstimate, ComputeContext, Estimate};
use ndarray::{Array1, ArrayD};
use std::collections::HashMap;

#[cfg(feature = "hdf5")]
use hdf5::Group;

#[cfg(feature = "hdf5")]
fn checkpoint_count(group: &Group, name: &str) -> Result<usize, crate::CarloError> {
    let values = group.dataset(name)?.read_1d::<u64>()?;
    match values.as_slice() {
        Some([value]) => Ok(*value as usize),
        _ => Err(crate::CarloError::CheckpointCorrupted {
            detail: format!("expected one {name}"),
        }),
    }
}

/// Complex number representation for observables.
/// Stored as separate real/imaginary parts matching Carlo.jl HDF5 format.
#[derive(Debug, Clone)]
pub struct ComplexValue {
    pub re: f64,
    pub im: f64,
}

impl ComplexValue {
    /// Create a complex observable sample from real and imaginary parts.
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
}

/// Single observable accumulator with binning.
///
/// Supports both scalar (shape `[]`) and array (shape `[N]`, `[N,M]`, ...) observables.
/// Shape is determined by the first sample added.
pub struct Accumulator {
    /// Completed bins (each bin is mean of bin_capacity samples).
    bins: Vec<Array1<f64>>,

    /// Current bin being filled (accumulating sum).
    current_bin: Array1<f64>,

    /// Number of samples per bin.
    bin_capacity: usize,

    /// Samples accumulated in current bin.
    current_filling: usize,

    /// Shape of the observable (empty = scalar).
    shape: Vec<usize>,

    /// Total sample count.
    total_count: usize,
}

impl Accumulator {
    /// Create a new scalar accumulator.
    pub fn new(bin_capacity: usize) -> Self {
        Self {
            bins: Vec::new(),
            current_bin: Array1::zeros(0),
            bin_capacity,
            current_filling: 0,
            shape: vec![],
            total_count: 0,
        }
    }

    /// Create an array accumulator with given shape.
    pub fn with_shape(bin_capacity: usize, shape: &[usize]) -> Self {
        let flat_size: usize = shape.iter().product();
        Self {
            bins: Vec::new(),
            current_bin: Array1::zeros(flat_size),
            bin_capacity,
            current_filling: 0,
            shape: shape.to_vec(),
            total_count: 0,
        }
    }

    /// Add a scalar sample.
    pub fn add(&mut self, value: f64) {
        // If this is the first sample and we're scalar-shaped, init
        if self.shape.is_empty() && self.current_bin.is_empty() {
            self.current_bin = Array1::zeros(1);
        }

        self.current_bin[0] += value;
        self.total_count += 1;
        self.current_filling += 1;

        if self.current_filling >= self.bin_capacity {
            let bin_mean = self.current_bin[0] / self.bin_capacity as f64;
            self.bins.push(Array1::from_vec(vec![bin_mean]));
            self.current_bin.fill(0.0);
            self.current_filling = 0;
        }
    }

    /// Add an array sample (flat slice, row-major).
    ///
    /// # Panics
    /// Panics on an inconsistent array length. Use [`Self::try_add_array`] to handle the error.
    pub fn add_array(&mut self, values: &[f64]) {
        self.try_add_array(values)
            .expect("inconsistent observable shape");
    }

    /// Add an array sample (flat slice, row-major).
    ///
    /// Shape is determined by the first call; later samples must carry the
    /// same element count. A mismatch is an explicit
    /// [`CarloError::ShapeMismatch`](crate::CarloError::ShapeMismatch) in
    /// every build profile — it is never silently truncated. Empty slices
    /// are no-ops.
    pub fn try_add_array(&mut self, values: &[f64]) -> Result<(), crate::CarloError> {
        if values.is_empty() {
            return Ok(());
        }

        if self.shape.is_empty() {
            // First sample: determine shape
            self.shape = vec![values.len()];
            self.current_bin = Array1::zeros(values.len());
        }

        if values.len() != self.current_bin.len() {
            return Err(crate::CarloError::ShapeMismatch {
                observable: "accumulator".into(),
                expected_len: self.current_bin.len(),
                got_len: values.len(),
            });
        }

        for (dst, &src) in self.current_bin.iter_mut().zip(values.iter()) {
            *dst += src;
        }
        self.total_count += 1;
        self.current_filling += 1;

        if self.current_filling >= self.bin_capacity {
            // Normalize completed bin
            let scale = 1.0 / self.bin_capacity as f64;
            self.bins.push(self.current_bin.clone() * scale);
            self.current_bin.fill(0.0);
            self.current_filling = 0;
        }
        Ok(())
    }

    /// Finalize into one estimate per element.
    ///
    /// Returns `None` for scalar-shaped accumulators. Every element gets an
    /// independent [`Estimate`] computed from its own bin column (completed
    /// bins plus the normalized partial bin for the mean and stderr), with
    /// the autocorrelation time estimated from the completed bins only —
    /// exactly the convention of [`Accumulator::finalize`] for scalars, so
    /// running one element through a scalar accumulator and through an array
    /// accumulator yields identical statistics. This is the
    /// element-preserving counterpart of `finalize`, which collapses array
    /// bins to one element-averaged scalar for legacy callers.
    pub fn finalize_array(&self) -> Option<ArrayEstimate> {
        if self.shape.is_empty() {
            return None;
        }
        let flat_size = self.shape.iter().product::<usize>();
        if flat_size == 0 {
            return None;
        }

        let mut column = Vec::with_capacity(self.bins.len());
        let elements = (0..flat_size)
            .map(|i| {
                column.clear();
                column.extend(self.bins.iter().map(|bin| bin[i]));
                self.estimate_column(&column, self.current_bin[i])
            })
            .collect();
        ArrayEstimate::new(self.shape.clone(), elements).ok()
    }

    fn estimate_column(&self, completed: &[f64], partial_sum: f64) -> Estimate {
        Estimate::from_bins_with_partial(
            completed,
            self.bin_capacity,
            partial_sum,
            self.current_filling,
            variance_ratio_autocorr(completed),
        )
    }

    /// Finalize and return estimate.
    pub fn finalize(&self) -> Estimate {
        let partial_sum = self.current_bin.sum() / self.current_bin.len().max(1) as f64;
        self.estimate_column(&self.rebin_means(), partial_sum)
    }

    /// Check if any complete bins exist.
    pub fn has_complete_bins(&self) -> bool {
        !self.bins.is_empty()
    }

    /// Get bin capacity.
    pub fn bin_capacity(&self) -> usize {
        self.bin_capacity
    }

    /// Get completed bins.
    pub fn bins(&self) -> &[Array1<f64>] {
        &self.bins
    }

    /// Get shape of observable (empty = scalar).
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Get total sample count.
    pub fn total_count(&self) -> usize {
        self.total_count
    }

    /// Get number of bins.
    pub fn num_bins(&self) -> usize {
        self.bins.len()
    }

    /// Get total samples including partial bin.
    pub fn total_samples(&self) -> usize {
        self.total_count
    }

    /// Get rebin means as flat array for autocorrelation analysis.
    pub fn rebin_means(&self) -> Vec<f64> {
        self.bins.iter().map(|b| b.sum() / b.len() as f64).collect()
    }

    /// Get all bin data as Array2 for covariance estimation.
    /// Shape: (n_bins, flat_size)
    pub fn bin_matrix(&self) -> ArrayD<f64> {
        if self.bins.is_empty() {
            return ArrayD::zeros(vec![0]);
        }

        let n_bins = self.bins.len();
        let flat_size = self.bins[0].len();

        let mut data = Vec::with_capacity(n_bins * flat_size);
        for bin in &self.bins {
            data.extend(bin.iter().copied());
        }

        ArrayD::from_shape_vec(vec![n_bins, flat_size], data)
            .unwrap_or_else(|_| ArrayD::zeros(vec![0]))
    }

    /// Compute autocorrelation time for scalar observables.
    ///
    /// Applies the variance-ratio estimator to the element-averaged bin
    /// means; array observables should use [`Accumulator::finalize_array`],
    /// which estimates one autocorrelation time per element.
    pub fn autocorr_time(&self) -> f64 {
        if self.bins.len() < 2 {
            return 1.0;
        }
        let means: Vec<f64> = self.bins.iter().map(|b| b.sum() / b.len() as f64).collect();
        variance_ratio_autocorr(&means)
    }

    /// Compute sample covariance of at least two completed array bin means.
    /// Returns None for scalar observables or if not enough bins.
    pub fn covariance(&self) -> Option<ArrayD<f64>> {
        if self.shape.is_empty() || self.bins.len() < 2 {
            return None;
        }

        let n_bins = self.bins.len();
        let flat_size = self.shape.iter().product::<usize>();

        if flat_size == 0 {
            return None;
        }

        // Compute mean
        let mut mean = Array1::zeros(flat_size);
        for bin in &self.bins {
            mean += bin;
        }
        mean /= n_bins as f64;

        // Compute covariance: Σ = 1/(N-1) * Σ_i (x_i - μ)(x_i - μ)^T
        let mut cov = ArrayD::zeros(vec![flat_size, flat_size]);

        for bin in &self.bins {
            let diff = bin - &mean;
            for i in 0..flat_size {
                for j in 0..flat_size {
                    cov[[i, j]] += diff[i] * diff[j];
                }
            }
        }

        let scale = 1.0 / (n_bins as f64 - 1.0);
        cov *= scale;

        Some(cov)
    }

    /// Compute autocorrelation time from stored bins using the variance ratio method.
    /// Uses 2-sample rebinning for a basic estimate.
    pub fn autocorr_time_from_bins(&self) -> f64 {
        let n = self.bins.len();
        if n < 4 {
            return 1.0;
        }

        let means: Vec<f64> = self.bins.iter().map(|b| b[0]).collect();
        let n_f64 = n as f64;
        let mu = means.iter().sum::<f64>() / n_f64;

        // Variance without rebinning
        let var_no_rebin = means.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (n_f64 - 1.0);

        // Rebin: pair consecutive samples
        let rebin_n = n / 2;
        if rebin_n < 2 {
            return 1.0;
        }

        let rebin_means: Vec<f64> = (0..rebin_n)
            .map(|i| (means[2 * i] + means[2 * i + 1]) / 2.0)
            .collect();
        let rebin_mu = rebin_means.iter().sum::<f64>() / rebin_n as f64;
        let var_rebin = rebin_means
            .iter()
            .map(|x| (x - rebin_mu).powi(2))
            .sum::<f64>()
            / (rebin_n as f64 - 1.0);

        let expected_var = var_no_rebin / 2.0;
        if expected_var <= 0.0 {
            return 0.0;
        }

        0.5 * (var_rebin / expected_var - 1.0).max(0.0)
    }
}

/// Complex observable accumulator with binning.
/// Stores real and imaginary parts as separate scalar accumulators,
/// matching Carlo.jl HDF5 format (re/im split).
pub struct ComplexAccumulator {
    /// Real part bins.
    re_bins: Vec<f64>,
    /// Imaginary part bins.
    im_bins: Vec<f64>,
    /// Sum of real parts in current bin.
    re_current: f64,
    /// Sum of imaginary parts in current bin.
    im_current: f64,
    /// Number of samples per bin.
    bin_capacity: usize,
    /// Samples in current bin.
    current_filling: usize,
    /// Total sample count.
    total_count: usize,
}

impl ComplexAccumulator {
    /// Create a new complex accumulator.
    pub fn new(bin_capacity: usize) -> Self {
        Self {
            re_bins: Vec::new(),
            im_bins: Vec::new(),
            re_current: 0.0,
            im_current: 0.0,
            bin_capacity,
            current_filling: 0,
            total_count: 0,
        }
    }

    /// Add a complex sample.
    pub fn add(&mut self, re: f64, im: f64) {
        self.re_current += re;
        self.im_current += im;
        self.total_count += 1;
        self.current_filling += 1;

        if self.current_filling >= self.bin_capacity {
            let scale = 1.0 / self.bin_capacity as f64;
            self.re_bins.push(self.re_current * scale);
            self.im_bins.push(self.im_current * scale);
            self.re_current = 0.0;
            self.im_current = 0.0;
            self.current_filling = 0;
        }
    }

    /// Finalize and return complex estimate.
    pub fn finalize(&self) -> crate::estimate::ComplexEstimate {
        let component = |bins: &[f64], sum| {
            Estimate::from_bins_with_partial(
                bins,
                self.bin_capacity,
                sum,
                self.current_filling,
                1.0,
            )
        };
        ComplexEstimate::new(
            component(&self.re_bins, self.re_current),
            component(&self.im_bins, self.im_current),
        )
    }

    /// Get number of completed bins.
    pub fn num_bins(&self) -> usize {
        self.re_bins.len()
    }

    /// Get total samples.
    pub fn total_count(&self) -> usize {
        self.total_count
    }

    /// Get rebin means for real and imaginary parts.
    pub fn rebin_means(&self) -> (Vec<f64>, Vec<f64>) {
        (self.re_bins.clone(), self.im_bins.clone())
    }
}

/// Measurement collector managing multiple observables.
pub struct Measurements {
    observables: HashMap<String, Accumulator>,
    complex_observables: HashMap<String, ComplexAccumulator>,
    default_binsize: usize,
}

impl Measurements {
    /// Create a collector with `default_binsize` for auto-registered observables.
    pub fn new(default_binsize: usize) -> Self {
        Self {
            observables: HashMap::new(),
            complex_observables: HashMap::new(),
            default_binsize,
        }
    }

    /// Add a scalar sample to an observable (auto-create if needed).
    pub fn add_sample(&mut self, name: &str, value: f64) {
        if !self.observables.contains_key(name) {
            self.observables
                .insert(name.to_string(), Accumulator::new(self.default_binsize));
        }
        self.observables
            .get_mut(name)
            .expect("observable just inserted")
            .add(value);
    }

    /// Add an array sample to an observable (auto-create if needed).
    ///
    /// # Panics
    /// Panics on an inconsistent array length. Use [`Self::try_add_sample_array`] to handle the error.
    pub fn add_sample_array(&mut self, name: &str, values: &[f64]) {
        self.try_add_sample_array(name, values)
            .expect("inconsistent observable shape");
    }

    /// Add an array sample to an observable (auto-create if needed).
    ///
    /// The first sample fixes the element count; later samples with a
    /// different length return [`CarloError::ShapeMismatch`](crate::CarloError::ShapeMismatch)
    /// naming this observable.
    pub fn try_add_sample_array(
        &mut self,
        name: &str,
        values: &[f64],
    ) -> Result<(), crate::CarloError> {
        if values.is_empty() {
            return Ok(());
        }
        if !self.observables.contains_key(name) {
            self.observables.insert(
                name.to_string(),
                Accumulator::with_shape(self.default_binsize, &[values.len()]),
            );
        }
        self.observables
            .get_mut(name)
            .expect("observable just inserted")
            .try_add_array(values)
            .map_err(|err| match err {
                crate::CarloError::ShapeMismatch {
                    expected_len,
                    got_len,
                    ..
                } => crate::CarloError::ShapeMismatch {
                    observable: name.to_string(),
                    expected_len,
                    got_len,
                },
                other => other,
            })
    }

    /// Register a scalar observable with custom binsize.
    pub fn register(&mut self, name: &str, binsize: usize) {
        self.observables
            .insert(name.to_string(), Accumulator::new(binsize));
    }

    /// Register an array observable with custom binsize and shape.
    pub fn register_array(&mut self, name: &str, binsize: usize, shape: &[usize]) {
        self.observables
            .insert(name.to_string(), Accumulator::with_shape(binsize, shape));
    }

    /// Add a complex sample to an observable.
    pub fn add_sample_complex(&mut self, name: &str, re: f64, im: f64) {
        if !self.complex_observables.contains_key(name) {
            self.complex_observables.insert(
                name.to_string(),
                ComplexAccumulator::new(self.default_binsize),
            );
        }
        self.complex_observables
            .get_mut(name)
            .expect("observable just inserted")
            .add(re, im);
    }

    /// Register a complex observable with custom binsize.
    pub fn register_complex(&mut self, name: &str, binsize: usize) {
        self.complex_observables
            .insert(name.to_string(), ComplexAccumulator::new(binsize));
    }

    /// Finalize all observables and return estimates.
    ///
    /// Array observables are collapsed to one element-averaged scalar here
    /// for legacy compatibility; use [`Measurements::finalize_split`] or
    /// [`Measurements::finalize_arrays`] to keep their per-element
    /// structure.
    pub fn finalize(&self) -> HashMap<String, Estimate> {
        self.observables
            .iter()
            .map(|(name, acc)| (name.clone(), acc.finalize()))
            .collect()
    }

    /// Finalize array observables into element-preserving estimates.
    ///
    /// Scalar observables are omitted; each returned [`ArrayEstimate`]
    /// carries one [`Estimate`] per element with independent mean, stderr,
    /// and autocorrelation time.
    pub fn finalize_arrays(&self) -> HashMap<String, ArrayEstimate> {
        self.observables
            .iter()
            .filter_map(|(name, acc)| acc.finalize_array().map(|est| (name.clone(), est)))
            .collect()
    }

    /// Finalize scalar and array observables in one pass.
    ///
    /// The scalar map contains only scalar observables (with the exact
    /// [`Measurements::finalize`] per-observable semantics); array
    /// observables appear only in the array map, element-preserving via
    /// [`Measurements::finalize_arrays`]. Nothing is reported twice.
    pub fn finalize_split(&self) -> (HashMap<String, Estimate>, HashMap<String, ArrayEstimate>) {
        let scalars = self
            .observables
            .iter()
            .filter(|(_, acc)| acc.shape().is_empty())
            .map(|(name, acc)| (name.clone(), acc.finalize()))
            .collect();
        (scalars, self.finalize_arrays())
    }

    /// Finalize complex observables and return estimates.
    pub fn finalize_complex(&self) -> HashMap<String, ComplexEstimate> {
        self.complex_observables
            .iter()
            .map(|(name, acc)| (name.clone(), acc.finalize()))
            .collect()
    }

    /// Finalize independent complex observables on `context`. Each worker keeps
    /// both components together, including the shared partial-bin filling.
    pub fn finalize_complex_with_compute(
        &self,
        context: &ComputeContext,
    ) -> HashMap<String, ComplexEstimate> {
        let count = self.complex_observables.len();
        if context.threads() == 1 || count < 2 {
            return self.finalize_complex();
        }

        // Budget the borrowed index and the ordered estimates, not copies of bins.
        type Slot<'a> = (&'a String, &'a ComplexAccumulator, ComplexEstimate);
        let available = context.memory_limit_bytes() - context.reserved_bytes();
        let width = count.min(available / size_of::<Slot<'_>>());
        if width < 2 {
            return self.finalize_complex();
        }
        let Ok(_scratch) = context.reserve::<Slot<'_>>(width) else {
            return self.finalize_complex();
        };

        let mut entries = self.complex_observables.iter();
        let mut batch = Vec::with_capacity(width);
        let mut results = HashMap::with_capacity(count);
        while entries.len() > 0 {
            batch.extend(entries.by_ref().take(width));
            let estimates = context.map_indexed(batch.len(), |i| batch[i].1.finalize());
            for ((name, _), estimate) in batch.drain(..).zip(estimates) {
                results.insert(name.clone(), estimate);
            }
        }
        results
    }

    pub(crate) fn uniform_bin_capacity(&self, sweeps: u64) -> Option<usize> {
        let mut layouts = self
            .observables
            .iter()
            .filter(|(name, _)| !name.starts_with("_ll_"))
            .map(|(_, a)| (a.bin_capacity, a.total_count))
            .chain(
                self.complex_observables
                    .values()
                    .map(|a| (a.bin_capacity, a.total_count)),
            );
        let first = layouts.next()?;
        (first.0 > 0 && first.1 as u64 == sweeps && layouts.all(|layout| layout == first))
            .then_some(first.0)
    }

    /// Get observables map (for iteration).
    pub fn observables(&self) -> &HashMap<String, Accumulator> {
        &self.observables
    }

    /// Get complex observables map.
    pub fn complex_observables(&self) -> &HashMap<String, ComplexAccumulator> {
        &self.complex_observables
    }
}

#[cfg(feature = "hdf5")]
impl Accumulator {
    /// Write accumulator bins to HDF5 group.
    pub fn write_hdf5(&self, group: &mut Group, name: &str) -> Result<(), crate::CarloError> {
        let obs_group = group
            .create_group(name)
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "hdf5".into(),
                reason: format!("Cannot create group {}: {}", name, e),
            })?;

        obs_group
            .new_dataset_builder()
            .with_data(&[self.bin_capacity as u64])
            .create("bin_length")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "hdf5".into(),
                reason: format!("Cannot write bin_length: {}", e),
            })?;

        // Write shape
        let shape_u64: Vec<u64> = self.shape.iter().map(|&x| x as u64).collect();
        obs_group
            .new_dataset_builder()
            .with_data(&shape_u64)
            .create("shape")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "hdf5".into(),
                reason: format!("Cannot write shape: {}", e),
            })?;

        // Keep samples rectangular, including a zero-length dataset for an unfinished run.
        if self.total_count > 0 {
            let flat_size = self.shape.iter().product::<usize>();
            let mut data: Vec<f64> = Vec::with_capacity(flat_size * self.bins.len());
            for bin in &self.bins {
                data.extend(bin.iter().copied());
            }

            obs_group
                .new_dataset_builder()
                .with_data(&data)
                .create("samples")
                .map_err(|e| crate::CarloError::InvalidConfig {
                    field: "hdf5".into(),
                    reason: format!("Cannot write samples: {}", e),
                })?;
        }

        self.write_partial(&obs_group)
    }

    /// Read completed samples and optional partial-bin data from a measurement file.
    pub fn read_hdf5(group: &Group) -> Result<Self, crate::CarloError> {
        let capacity = checkpoint_count(group, "bin_length")?;
        Self::read_bins(group, capacity, "samples", None)
    }

    /// Write accumulator checkpoint (includes partial bin).
    pub fn write_checkpoint_hdf5(
        &self,
        group: &mut Group,
        name: &str,
    ) -> Result<(), crate::CarloError> {
        let obs_group = group
            .create_group(name)
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot create group {}: {}", name, e),
            })?;

        // Write bin capacity
        obs_group
            .new_dataset_builder()
            .with_data(&[self.bin_capacity as u64])
            .create("bin_capacity")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot write bin_capacity: {}", e),
            })?;

        // Write shape
        let shape_u64: Vec<u64> = self.shape.iter().map(|&x| x as u64).collect();
        obs_group
            .new_dataset_builder()
            .with_data(&shape_u64)
            .create("shape")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot write shape: {}", e),
            })?;

        // Write completed bins
        if !self.bins.is_empty() {
            let flat_size = self.bins[0].len();
            let mut data: Vec<f64> = Vec::with_capacity(flat_size * self.bins.len());
            for bin in &self.bins {
                data.extend(bin.iter().copied());
            }

            obs_group
                .new_dataset_builder()
                .with_data(&data)
                .create("bins")
                .map_err(|e| crate::CarloError::InvalidConfig {
                    field: "checkpoint".into(),
                    reason: format!("Cannot write bins: {}", e),
                })?;
        }

        self.write_partial(&obs_group)?;

        // Write total count
        obs_group
            .new_dataset_builder()
            .with_data(&[self.total_count as u64])
            .create("total_count")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot write total_count: {}", e),
            })?;

        Ok(())
    }

    fn write_partial(&self, obs_group: &Group) -> Result<(), crate::CarloError> {
        // Write partial bin (current_bin, only up to current_filling)
        if self.current_filling > 0 && !self.current_bin.is_empty() {
            // Keep the legacy mean but avoid a lossy sum -> mean -> sum round trip.
            obs_group
                .new_dataset_builder()
                .with_data(&self.current_bin.to_vec())
                .create("partial_bin_sum")?;
            let scale = 1.0 / self.current_filling as f64;
            let partial_mean: Vec<f64> = self.current_bin.iter().map(|x| x * scale).collect();

            obs_group
                .new_dataset_builder()
                .with_data(&partial_mean)
                .create("partial_bin_mean")
                .map_err(|e| crate::CarloError::InvalidConfig {
                    field: "checkpoint".into(),
                    reason: format!("Cannot write partial_bin_mean: {}", e),
                })?;

            obs_group
                .new_dataset_builder()
                .with_data(&[self.current_filling as u64])
                .create("partial_bin_filling")
                .map_err(|e| crate::CarloError::InvalidConfig {
                    field: "checkpoint".into(),
                    reason: format!("Cannot write partial_bin_filling: {}", e),
                })?;
        }

        Ok(())
    }

    /// Read accumulator checkpoint (includes partial bin).
    pub fn read_checkpoint_hdf5(group: &Group) -> Result<Self, crate::CarloError> {
        let bin_capacity = checkpoint_count(group, "bin_capacity")?;
        let total = checkpoint_count(group, "total_count")?;
        Self::read_bins(group, bin_capacity, "bins", Some(total))
    }

    fn read_complete_bins(
        group: &Group,
        dataset: &str,
        shape: &[usize],
        flat_size: usize,
    ) -> Result<Vec<Array1<f64>>, crate::CarloError> {
        let bins: Vec<Array1<f64>> = if group.link_exists(dataset) {
            let ds = group.dataset(dataset)?;
            let data: Vec<f64> = ds
                .read_1d::<f64>()
                .map_err(|e| crate::CarloError::InvalidConfig {
                    field: "checkpoint".into(),
                    reason: format!("Cannot parse bins: {}", e),
                })?
                .to_vec();

            if shape.is_empty() {
                // Scalar observable: `write_checkpoint_hdf5` stores the bin
                // means back to back, so every element is one bin. Chunking by
                // `data.len()` here would collapse all bins into a single
                // many-element bin and silently destroy the bin structure the
                // error estimate depends on.
                data.iter()
                    .map(|value| Array1::from_vec(vec![*value]))
                    .collect()
            } else if flat_size == 0 {
                Vec::new()
            } else {
                data.chunks(flat_size)
                    .map(|chunk| Array1::from_vec(chunk.to_vec()))
                    .collect()
            }
        } else {
            Vec::new()
        };
        Ok(bins)
    }

    fn read_partial_bin(
        group: &Group,
        flat_size: usize,
    ) -> Result<(Array1<f64>, usize), crate::CarloError> {
        let (current_bin, current_filling) = if group.link_exists("partial_bin_mean") {
            let ds = group.dataset("partial_bin_mean")?;
            let partial_mean: Vec<f64> = ds
                .read_1d::<f64>()
                .map_err(|e| crate::CarloError::InvalidConfig {
                    field: "checkpoint".into(),
                    reason: format!("Cannot parse partial_bin_mean: {}", e),
                })?
                .to_vec();

            let filling = checkpoint_count(group, "partial_bin_filling")?;

            let sum = if group.link_exists("partial_bin_sum") {
                Array1::from_vec(group.dataset("partial_bin_sum")?.read_1d::<f64>()?.to_vec())
            } else {
                Array1::from_iter(partial_mean.iter().map(|x| x * filling as f64))
            };
            (sum, filling)
        } else {
            (Array1::zeros(flat_size), 0)
        };
        Ok((current_bin, current_filling))
    }

    fn read_bins(
        group: &Group,
        bin_capacity: usize,
        dataset: &str,
        expected_total: Option<usize>,
    ) -> Result<Self, crate::CarloError> {
        let shape: Vec<usize> = group
            .dataset("shape")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot read shape: {}", e),
            })?
            .read_1d::<u64>()
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot parse shape: {}", e),
            })?
            .iter()
            .map(|&x| x as usize)
            .collect();

        let width = shape
            .iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(dim))
            .filter(|&size| size > 0 && size <= isize::MAX as usize / size_of::<f64>())
            .ok_or_else(|| crate::CarloError::CheckpointCorrupted {
                detail: "invalid observable shape".into(),
            })?;
        let flat_size = if shape.is_empty() { 0 } else { width };

        let bins = Self::read_complete_bins(group, dataset, &shape, flat_size)?;
        let (current_bin, current_filling) = Self::read_partial_bin(group, flat_size)?;
        let total_count = bins
            .len()
            .checked_mul(bin_capacity)
            .and_then(|n| n.checked_add(current_filling))
            .ok_or_else(|| crate::CarloError::CheckpointCorrupted {
                detail: "sample count overflow".into(),
            })?;
        if bin_capacity == 0
            || group.link_exists("partial_bin_filling") != (current_filling > 0)
            || (group.link_exists("partial_bin_sum") && current_filling == 0)
            || current_filling >= bin_capacity
            || bins.iter().any(|bin| bin.len() != width)
            || (current_filling > 0 && current_bin.len() != width)
            || expected_total.is_some_and(|n| n != total_count)
        {
            return Err(crate::CarloError::CheckpointCorrupted {
                detail: "inconsistent accumulator bins".into(),
            });
        }

        Ok(Self {
            bins,
            current_bin,
            bin_capacity,
            current_filling,
            shape,
            total_count,
        })
    }
}

#[cfg(feature = "hdf5")]
impl Measurements {
    // Extend a model's integrity tag in deterministic name order, including
    // the exact partial sums that will contribute to the next completed bin.
    pub(crate) fn checkpoint_tag(&self, mut tag: u64) -> u64 {
        let mut add = |value: u64| {
            for byte in value.to_le_bytes() {
                tag = (tag ^ u64::from(byte)).wrapping_mul(0x100000001b3);
            }
        };
        add(self.default_binsize as u64);
        let mut real: Vec<_> = self.observables.iter().collect();
        real.sort_unstable_by_key(|(key, _)| *key);
        add(real.len() as u64);
        for (name, a) in real {
            add(name.len() as u64);
            name.bytes().map(u64::from).for_each(&mut add);
            add(a.bin_capacity as u64);
            add(a.total_count as u64);
            add(a.current_filling as u64);
            add(a.shape.len() as u64);
            for &size in &a.shape {
                add(size as u64);
            }
            for x in a.bins.iter().flatten() {
                add(x.to_bits());
            }
            if a.current_filling != 0 {
                for x in &a.current_bin {
                    add(x.to_bits());
                }
            }
        }
        let mut complex: Vec<_> = self.complex_observables.iter().collect();
        complex.sort_unstable_by_key(|(key, _)| *key);
        add(complex.len() as u64);
        for (name, a) in complex {
            add(name.len() as u64);
            name.bytes().map(u64::from).for_each(&mut add);
            add(a.bin_capacity as u64);
            add(a.total_count as u64);
            add(a.current_filling as u64);
            for x in a.re_bins.iter().chain(&a.im_bins) {
                add(x.to_bits());
            }
            add(a.re_current.to_bits());
            add(a.im_current.to_bits());
        }
        tag
    }

    /// Write all measurements to HDF5 file.
    pub fn write_hdf5(&self, file: &mut Group) -> Result<(), crate::CarloError> {
        let mut obs_group =
            file.create_group("observables")
                .map_err(|e| crate::CarloError::InvalidConfig {
                    field: "hdf5".into(),
                    reason: format!("Cannot create observables group: {}", e),
                })?;
        for (name, acc) in &self.observables {
            acc.write_hdf5(&mut obs_group, name)?;
        }
        for (name, acc) in &self.complex_observables {
            acc.write_hdf5(&mut obs_group, name)?;
        }
        Ok(())
    }

    /// Read measurements from HDF5 file.
    pub fn read_hdf5(file: &Group) -> Result<Self, crate::CarloError> {
        let mut measurements = Self::new(100); // default binsize
        let obs_group =
            file.group("observables")
                .map_err(|e| crate::CarloError::InvalidConfig {
                    field: "hdf5".into(),
                    reason: format!("Cannot open observables group: {}", e),
                })?;

        for name_result in
            obs_group
                .member_names()
                .map_err(|e| crate::CarloError::InvalidConfig {
                    field: "hdf5".into(),
                    reason: format!("Cannot list members: {}", e),
                })?
        {
            let name = name_result;
            if let Ok(obs) = obs_group.group(&name) {
                // Check if this is a complex observable
                let is_complex =
                    obs.link_exists("is_complex") && checkpoint_count(&obs, "is_complex")? == 1;

                if is_complex {
                    if let Ok(acc) = ComplexAccumulator::read_hdf5(&obs) {
                        measurements.complex_observables.insert(name, acc);
                    }
                } else if let Ok(acc) = Accumulator::read_hdf5(&obs) {
                    measurements.observables.insert(name, acc);
                }
            }
        }
        Ok(measurements)
    }

    /// Write measurements checkpoint (includes partial bins).
    pub fn write_checkpoint_hdf5(&self, group: &mut Group) -> Result<(), crate::CarloError> {
        // Write default binsize
        group
            .new_dataset_builder()
            .with_data(&[self.default_binsize as u64])
            .create("default_binsize")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot write default_binsize: {}", e),
            })?;

        // Write real observables with full state
        let mut obs_group =
            group
                .create_group("observables")
                .map_err(|e| crate::CarloError::InvalidConfig {
                    field: "checkpoint".into(),
                    reason: format!("Cannot create observables group: {}", e),
                })?;

        for (name, acc) in &self.observables {
            acc.write_checkpoint_hdf5(&mut obs_group, name)?;
        }

        // Write complex observables with full state
        let mut complex_group = group.create_group("complex_observables").map_err(|e| {
            crate::CarloError::InvalidConfig {
                field: "checkpoint".into(),
                reason: format!("Cannot create complex_observables group: {}", e),
            }
        })?;

        for (name, acc) in &self.complex_observables {
            acc.write_hdf5(&mut complex_group, name)?;
        }

        Ok(())
    }

    /// Read measurements checkpoint (includes partial bins).
    pub fn read_checkpoint_hdf5(group: &Group) -> Result<Self, crate::CarloError> {
        let default_binsize = checkpoint_count(group, "default_binsize")?;

        let mut measurements = Self::new(default_binsize);

        let obs_group =
            group
                .group("observables")
                .map_err(|e| crate::CarloError::InvalidConfig {
                    field: "checkpoint".into(),
                    reason: format!("Cannot open observables group: {}", e),
                })?;

        for name in obs_group.member_names()? {
            let acc = Accumulator::read_checkpoint_hdf5(&obs_group.group(&name)?)?;
            measurements.observables.insert(name, acc);
        }
        if group.link_exists("complex_observables") {
            let complex = group.group("complex_observables")?;
            for name in complex.member_names()? {
                let obs = complex.group(&name)?;
                let acc = ComplexAccumulator::read_hdf5(&obs)?;
                measurements.complex_observables.insert(name, acc);
            }
        }

        Ok(measurements)
    }
}

#[cfg(feature = "hdf5")]
impl ComplexAccumulator {
    /// Write complex accumulator to HDF5 group.
    /// Stores re/im parts separately matching Carlo.jl format.
    pub fn write_hdf5(&self, group: &mut Group, name: &str) -> Result<(), crate::CarloError> {
        let obs_group = group
            .create_group(name)
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "hdf5".into(),
                reason: format!("Cannot create group {}: {}", name, e),
            })?;

        obs_group
            .new_dataset_builder()
            .with_data(&[self.bin_capacity as u64])
            .create("bin_length")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "hdf5".into(),
                reason: format!("Cannot write bin_length: {}", e),
            })?;

        // Mark as complex observable
        obs_group
            .new_dataset_builder()
            .with_data(&[1u64])
            .create("is_complex")
            .map_err(|e| crate::CarloError::InvalidConfig {
                field: "hdf5".into(),
                reason: format!("Cannot write is_complex: {}", e),
            })?;

        // Write real part samples
        if !self.re_bins.is_empty() {
            obs_group
                .new_dataset_builder()
                .with_data(&self.re_bins)
                .create("samples_re")
                .map_err(|e| crate::CarloError::InvalidConfig {
                    field: "hdf5".into(),
                    reason: format!("Cannot write samples_re: {}", e),
                })?;
            obs_group
                .new_dataset_builder()
                .with_data(&self.im_bins)
                .create("samples_im")
                .map_err(|e| crate::CarloError::InvalidConfig {
                    field: "hdf5".into(),
                    reason: format!("Cannot write samples_im: {}", e),
                })?;
        }

        obs_group
            .new_dataset_builder()
            .with_data(&[self.re_current, self.im_current])
            .create("partial_sum")?;
        obs_group
            .new_dataset_builder()
            .with_data(&[self.total_count as u64])
            .create("total_count")?;
        Ok(())
    }

    /// Read complex accumulator from HDF5 group.
    pub fn read_hdf5(group: &Group) -> Result<Self, crate::CarloError> {
        let bin_length = checkpoint_count(group, "bin_length")?;
        let (re_bins, im_bins) =
            if group.link_exists("samples_re") || group.link_exists("samples_im") {
                (
                    group.dataset("samples_re")?.read_1d::<f64>()?.to_vec(),
                    group.dataset("samples_im")?.read_1d::<f64>()?.to_vec(),
                )
            } else {
                (Vec::new(), Vec::new())
            };

        let total_count = re_bins
            .len()
            .checked_mul(bin_length)
            .filter(|_| bin_length > 0 && re_bins.len() == im_bins.len())
            .ok_or_else(|| crate::CarloError::CheckpointCorrupted {
                detail: "invalid complex sample counts".into(),
            })?;

        let (re_current, im_current, total_count) =
            if group.link_exists("partial_sum") || group.link_exists("total_count") {
                let total = checkpoint_count(group, "total_count")?;
                let sum = group.dataset("partial_sum")?.read_1d::<f64>()?;
                if sum.len() != 2 || total / bin_length != re_bins.len() {
                    return Err(crate::CarloError::CheckpointCorrupted {
                        detail: "invalid complex partial bin".into(),
                    });
                }
                (sum[0], sum[1], total)
            } else {
                (0., 0., total_count)
            };
        Ok(Self {
            re_bins,
            im_bins,
            re_current,
            im_current,
            bin_capacity: bin_length,
            current_filling: total_count % bin_length,
            total_count,
        })
    }
}
