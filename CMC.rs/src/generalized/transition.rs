//! Relative densities of states from symmetric proposals or canonical histograms.
//! All estimators fix `ln g` at the first represented bin to zero. Absolute
//! partition functions require an independently known normalization.
//!
//! Exact checks cover a six-site Ising ring and three independent two-level
//! sites. Connected observed support identifies relative weights but cannot
//! establish equilibration or detect missing sectors. Weak overlap can slow
//! WHAM convergence and amplify errors beyond the stopping tolerance.
//! Bootstrap errors condition on the recorded runs and fixed block lengths.
//! They exclude uncertainty from binning and unobserved states.

use super::{
    canonical_reweight, CanonicalReweighting, GeneralizedError, Histogram, LogDensityOfStates,
    MacrostateAxis,
};
use rand::{Rng, RngExt};
use std::collections::{BTreeMap, BinaryHeap};

/// Sparse counts of attempted moves for an infinite-temperature transition matrix.
///
/// Proposals must be symmetric between microstates. Conditional on the current
/// bin, sampled microstates must be uniform (for example, an equilibrated walk
/// with a fixed energy-only bias and exact energy levels). The caller supplies
/// these conditions. Record each trial before the acceptance decision.
#[derive(Debug, Clone)]
pub struct TransitionMatrix {
    rows: Vec<BTreeMap<usize, u64>>,
    totals: Vec<u64>,
}

impl TransitionMatrix {
    /// Allocate one row per reachable bin, in energy-axis order.
    pub fn new(bins: usize) -> Result<Self, GeneralizedError> {
        if bins == 0 {
            return Err(GeneralizedError::new(
                "transition matrix requires at least one bin",
            ));
        }
        let mut rows = Vec::new();
        let mut totals = Vec::new();
        rows.try_reserve_exact(bins)
            .and_then(|_| totals.try_reserve_exact(bins))
            .map_err(|_| GeneralizedError::new("transition matrix allocation too large"))?;
        rows.resize_with(bins, BTreeMap::new);
        totals.resize(bins, 0);
        Ok(Self { rows, totals })
    }

    /// Include same-bin trials and the proposed destination of rejected trials.
    pub fn record_attempt(&mut self, from: usize, proposed: usize) -> Result<(), GeneralizedError> {
        if from >= self.rows.len() || proposed >= self.rows.len() {
            return Err(GeneralizedError::new("transition bin out of range"));
        }
        self.totals[from] = self.totals[from]
            .checked_add(1)
            .ok_or_else(|| GeneralizedError::new("transition row count overflow"))?;
        // Each entry is bounded by the checked row total.
        *self.rows[from].entry(proposed).or_default() += 1;
        Ok(())
    }

    /// Row-normalized proposal frequency `T(from,to)`, including the diagonal.
    pub fn probability(&self, from: usize, to: usize) -> Result<f64, GeneralizedError> {
        if from >= self.rows.len() || to >= self.rows.len() {
            return Err(GeneralizedError::new("transition bin out of range"));
        }
        if self.totals[from] == 0 {
            return Err(GeneralizedError::new("unsampled transition row"));
        }
        Ok(self.rows[from].get(&to).copied().unwrap_or_default() as f64 / self.totals[from] as f64)
    }

    /// Integrate `ln g(j) - ln g(i) = ln T(i,j) - ln T(j,i)` from bin zero.
    /// Every row must be sampled and reciprocal edges must connect all bins.
    /// For noisy cycles use a maximum spanning tree weighted by the smaller
    /// directional count. This favors well-sampled ratios and discards redundant
    /// cycle constraints. One-way counts still contribute to row normalization.
    pub fn estimate_dos(&self) -> Result<LogDensityOfStates, GeneralizedError> {
        if self.totals.contains(&0) {
            return Err(GeneralizedError::new("unsampled transition row"));
        }
        let mut values = vec![0.; self.rows.len()];
        let mut seen = vec![false; self.rows.len()];
        let mut edges = BinaryHeap::new();
        let mut i = 0;
        loop {
            seen[i] = true;
            for (&j, &forward) in &self.rows[i] {
                if !seen[j] {
                    if let Some(&reverse) = self.rows[j].get(&i) {
                        edges.push((forward.min(reverse), i, j));
                    }
                }
            }
            let Some((_, from, to)) =
                std::iter::from_fn(|| edges.pop()).find(|&(_, _, j)| !seen[j])
            else {
                break;
            };
            values[to] = values[from]
                + (self.probability(from, to)?.ln() - self.probability(to, from)?.ln());
            i = to;
        }
        if seen.contains(&false) {
            return Err(GeneralizedError::new(
                "DOS is unidentifiable across disconnected reciprocal transitions",
            ));
        }
        LogDensityOfStates::from_values(values, seen)
    }

    /// Fit `x = ln g` with `x[0] = 0` using every reciprocal pair once.
    /// Minimize `sum w_ij (x[j] - x[i] - ln(T(i,j)/T(j,i)))²`, where
    /// `w_ij = 1 / (1/C_ij + 1/C_ji)` approximates inverse log-ratio variance
    /// under independent Poisson counts. Diagonal and one-way trials contribute
    /// only to row totals. Sampled rows and connected reciprocal support are required.
    ///
    /// Solve the grounded graph Laplacian by diagonally preconditioned conjugate
    /// gradients in O(bins + reciprocal pairs) space. Require a positive finite
    /// relative L2 tolerance on the normal-equation residual and a positive
    /// iteration budget. An unconverged fit returns an error.
    pub fn estimate_dos_weighted(
        &self,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<LogDensityOfStates, GeneralizedError> {
        if !tolerance.is_finite() || tolerance <= 0. || max_iterations == 0 {
            return Err(GeneralizedError::new(
                "weighted DOS requires positive finite tolerance and an iteration budget",
            ));
        }
        if self.totals.contains(&0) {
            return Err(GeneralizedError::new("unsampled transition row"));
        }
        let n = self.rows.len();
        let mut seen = vec![false; n];
        seen[0] = true;
        let mut pending = vec![0_usize];
        let mut edges = Vec::new();
        let mut diagonal = vec![0.; n];
        let mut rhs = vec![0.; n];
        while let Some(i) = pending.pop() {
            for (&j, &forward) in &self.rows[i] {
                // Entries are inserted only by record_attempt, hence positive.
                let Some(&reverse) = self.rows[j].get(&i) else {
                    continue;
                };
                if !seen[j] {
                    seen[j] = true;
                    pending.push(j);
                }
                if i >= j {
                    continue;
                }
                let weight = 1. / (1. / forward as f64 + 1. / reverse as f64);
                let ratio = self.probability(i, j)?.ln() - self.probability(j, i)?.ln();
                edges.push((i, j, weight));
                diagonal[i] += weight;
                diagonal[j] += weight;
                rhs[i] -= weight * ratio;
                rhs[j] += weight * ratio;
            }
        }
        if seen.contains(&false) {
            return Err(GeneralizedError::new(
                "DOS is unidentifiable across disconnected reciprocal transitions",
            ));
        }
        // Keep coordinate zero fixed in every vector, including the residual.
        rhs[0] = 0.;
        diagonal[0] = 1.;
        Self::solve_weighted_dos(&edges, &diagonal, &rhs, seen, tolerance, max_iterations)
    }

    fn solve_weighted_dos(
        edges: &[(usize, usize, f64)],
        diagonal: &[f64],
        rhs: &[f64],
        seen: Vec<bool>,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<LogDensityOfStates, GeneralizedError> {
        let n = rhs.len();
        let apply = |x: &[f64], out: &mut [f64]| {
            out.fill(0.);
            for &(i, j, weight) in edges {
                let flow = weight * (x[i] - x[j]);
                out[i] += flow;
                out[j] -= flow;
            }
            out[0] = 0.;
        };
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let mut values = vec![0.; n];
        let norm = dot(rhs, rhs).sqrt();
        if norm == 0. {
            return LogDensityOfStates::from_values(values, seen);
        }
        let mut residual = rhs.to_vec();
        let mut direction = vec![0.; n];
        let mut work = vec![0.; n];
        let mut previous = 0.;
        for _ in 0..max_iterations {
            for i in 0..n {
                work[i] = residual[i] / diagonal[i];
            }
            let rho = dot(&residual, &work);
            let beta = if previous == 0. { 0. } else { rho / previous };
            for i in 0..n {
                direction[i] = work[i] + beta * direction[i];
            }
            apply(&direction, &mut work);
            let curvature = dot(&direction, &work);
            let alpha = rho / curvature;
            if !alpha.is_finite() || alpha <= 0. {
                break;
            }
            for i in 0..n {
                values[i] += alpha * direction[i];
                residual[i] -= alpha * work[i];
            }
            previous = rho;
            if dot(&residual, &residual).sqrt() / norm <= tolerance {
                // Roundoff can make the recursive residual too optimistic.
                // Restart from the measured residual if verification fails.
                apply(&values, &mut work);
                for i in 0..n {
                    residual[i] = rhs[i] - work[i];
                }
                if dot(&residual, &residual).sqrt() / norm <= tolerance {
                    return LogDensityOfStates::from_values(values, seen);
                }
                previous = 0.;
            }
        }
        Err(GeneralizedError::new("weighted DOS did not converge"))
    }
}

fn log_sum_exp(terms: impl Iterator<Item = f64> + Clone) -> Result<f64, GeneralizedError> {
    let max = terms.clone().fold(f64::NEG_INFINITY, f64::max);
    let value = max + terms.map(|x| (x - max).exp()).sum::<f64>().ln();
    if !value.is_finite() {
        return Err(GeneralizedError::new("non-finite WHAM normalization"));
    }
    Ok(value)
}

// Connect runs through shared occupied bins, allowing indirect overlap.
fn check_overlap(runs: &[(f64, &[u64])]) -> Result<(), GeneralizedError> {
    let mut reached = vec![false; runs.len()];
    reached[0] = true;
    let mut pending = vec![0];
    while let Some(i) = pending.pop() {
        for (j, (_, counts)) in runs.iter().enumerate() {
            if !reached[j] && runs[i].1.iter().zip(*counts).any(|(&x, &y)| x > 0 && y > 0) {
                reached[j] = true;
                pending.push(j);
            }
        }
    }
    if reached.contains(&false) {
        return Err(GeneralizedError::new(
            "insufficient histogram overlap to identify relative normalizations",
        ));
    }
    Ok(())
}

/// Fit a common log DOS by the weighted histogram analysis method (WHAM).
///
/// Each `(beta, counts)` describes an equilibrated, unbiased canonical run
/// on the same energy axis with finite nonnegative inverse temperature. Use
/// independent samples or thin to comparable statistical inefficiency. All
/// runs must have access to the full spectrum (no hard windows). Bin centers
/// approximate energies for finite-width bins. Never-observed bins stay unvisited.
///
/// With `N_k` the run totals, iterate `g_i = sum_k H_ki / sum_k (N_k exp(-beta_k E_i) / Z_k)`
/// and `Z_k = sum_i g_i exp(-beta_k E_i)` in log space. Stop when every log
/// partition function changes by at most `tolerance` in the fixed DOS gauge.
/// Failure to converge within `max_iterations` or a relative log DOS that
/// cannot reproduce the pooled counts at the requested precision returns an error.
pub fn multi_histogram<A: MacrostateAxis>(
    axis: &A,
    runs: &[(f64, &[u64])],
    tolerance: f64,
    max_iterations: usize,
) -> Result<LogDensityOfStates, GeneralizedError> {
    fit_wham(axis, runs, None, tolerance, max_iterations)
}

/// Fit a common log DOS from canonical runs restricted to hard energy windows.
///
/// Supply one axis-length mask per `(beta, counts)` run. `allowed[k][i]` is
/// true when run `k` can visit bin `i`, even if that run observed zero visits.
/// Forbidden bins must have zero counts. They contribute neither to the run's
/// partition sum nor to its term in the WHAM denominator. Bins with zero
/// pooled counts remain unvisited. Runs must be connected through shared
/// positive counts, possibly indirectly. All other settings and the DOS
/// gauge follow [`multi_histogram`].
pub fn windowed_multi_histogram<A: MacrostateAxis>(
    axis: &A,
    runs: &[(f64, &[u64])],
    allowed: &[&[bool]],
    tolerance: f64,
    max_iterations: usize,
) -> Result<LogDensityOfStates, GeneralizedError> {
    if allowed.len() != runs.len() || allowed.iter().any(|mask| mask.len() != axis.bins()) {
        return Err(GeneralizedError::new(
            "WHAM requires one axis-length window per run",
        ));
    }
    fit_wham(axis, runs, Some(allowed), tolerance, max_iterations)
}

struct WhamData {
    pooled: Vec<f64>,
    log_sizes: Vec<f64>,
    occupied: Vec<usize>,
    energy: Vec<f64>,
}

fn prepare_wham<A: MacrostateAxis>(
    axis: &A,
    runs: &[(f64, &[u64])],
    allows: impl Fn(usize, usize) -> bool,
    tolerance: f64,
    max_iterations: usize,
) -> Result<WhamData, GeneralizedError> {
    if runs.is_empty() || !tolerance.is_finite() || tolerance <= 0. || max_iterations == 0 {
        return Err(GeneralizedError::new(
            "WHAM requires runs, positive finite tolerance and an iteration budget",
        ));
    }
    if runs
        .iter()
        .any(|&(beta, counts)| !beta.is_finite() || beta < 0. || counts.len() != axis.bins())
    {
        return Err(GeneralizedError::new(
            "invalid WHAM beta or histogram length",
        ));
    }
    let mut pooled = vec![0.; axis.bins()];
    let mut log_sizes = Vec::with_capacity(runs.len());
    for (k, &(_, counts)) in runs.iter().enumerate() {
        let mut size = 0_f64;
        for (i, (total, &count)) in pooled.iter_mut().zip(counts).enumerate() {
            if count > 0 && !allows(k, i) {
                return Err(GeneralizedError::new(format!(
                    "WHAM run {k} has counts in forbidden bin {i}"
                )));
            }
            *total += count as f64;
            size += count as f64;
        }
        if size == 0. {
            return Err(GeneralizedError::new("empty WHAM histogram"));
        }
        log_sizes.push(size.ln());
    }
    check_overlap(runs)?;
    let occupied: Vec<_> = (0..axis.bins()).filter(|&i| pooled[i] > 0.).collect();
    let first = occupied[0]; // Every run has positive mass.
    let origin = axis.center(first);
    let mut energy = vec![0.; axis.bins()];
    for &i in &occupied {
        energy[i] = axis.center(i) - origin;
        pooled[i] = pooled[i].ln();
        if runs
            .iter()
            .enumerate()
            .any(|(k, &(beta, _))| allows(k, i) && !(beta * energy[i]).is_finite())
        {
            return Err(GeneralizedError::new("non-finite reduced energy in WHAM"));
        }
    }
    Ok(WhamData {
        pooled,
        log_sizes,
        occupied,
        energy,
    })
}

fn fit_wham<A: MacrostateAxis>(
    axis: &A,
    runs: &[(f64, &[u64])],
    windows: Option<&[&[bool]]>,
    tolerance: f64,
    max_iterations: usize,
) -> Result<LogDensityOfStates, GeneralizedError> {
    let allows = |k: usize, i: usize| windows.is_none_or(|masks| masks[k][i]);
    let WhamData {
        pooled,
        log_sizes,
        occupied,
        energy,
    } = prepare_wham(axis, runs, allows, tolerance, max_iterations)?;
    let first = occupied[0];
    let mut log_z = vec![0.; runs.len()];
    let mut values = vec![0.; axis.bins()];
    for _ in 0..max_iterations {
        for &i in &occupied {
            values[i] = pooled[i]
                - log_sum_exp(
                    runs.iter()
                        .enumerate()
                        .filter(|&(k, _)| allows(k, i))
                        .map(|(k, &(beta, _))| log_sizes[k] - beta * energy[i] - log_z[k]),
                )?;
        }
        let gauge = values[first];
        for &i in &occupied {
            values[i] -= gauge;
        }
        let mut residual = 0_f64;
        for (k, (z, &(beta, _))) in log_z.iter_mut().zip(runs).enumerate() {
            let next = log_sum_exp(
                occupied
                    .iter()
                    .filter(|&&i| allows(k, i))
                    .map(|&i| values[i] - beta * energy[i]),
            )?;
            residual = residual.max((next - *z).abs());
            *z = next;
        }
        if residual <= tolerance {
            // A stationary log Z can hide rounding of beta*E + log odds.
            // Reconstruct the pooled counts from the stored DOS, cancelling
            // the energy before adding log N. Normalize each window locally.
            let mut expected = vec![0.; axis.bins()];
            for (k, &(beta, _)) in runs.iter().enumerate() {
                let bins = occupied.iter().copied().filter(|&i| allows(k, i));
                let weight = |i: usize| values[i] - beta * energy[i];
                let peak = bins.clone().map(weight).fold(f64::NEG_INFINITY, f64::max);
                let norm = log_sum_exp(bins.clone().map(|i| weight(i) - peak))?;
                for i in bins {
                    expected[i] += (weight(i) - peak - norm + log_sizes[k]).exp();
                }
            }
            for &i in &occupied {
                // The gauge shift and log Z update each cost at most one
                // tolerance. Allow roundoff on log counts, never on beta*E.
                let roundoff = 64. * f64::EPSILON * (1. + pooled[i]);
                if !expected[i].is_finite()
                    || (expected[i].ln() - pooled[i]).abs() > 2. * tolerance + roundoff
                {
                    return Err(GeneralizedError::new(format!(
                        "WHAM relative log DOS cannot reproduce pooled count at bin {i} with f64 precision"
                    )));
                }
            }
            let mut visited = vec![false; axis.bins()];
            for i in occupied {
                visited[i] = true;
            }
            return LogDensityOfStates::from_values(values, visited);
        }
    }
    Err(GeneralizedError::new(
        "WHAM did not converge within the iteration budget",
    ))
}

/// Holdout prediction and block-bootstrap standard errors from WHAM.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiHistogramBootstrap {
    /// Canonical prediction fitted to all original observations.
    pub point: CanonicalReweighting,
    /// Sample standard deviation of the resampled mean energies.
    pub mean_energy_se: f64,
    /// Sample standard deviation of the resampled total heat capacities.
    pub heat_capacity_se: f64,
    /// Number of independent bootstrap fits, excluding the original fit.
    pub resamples: usize,
}

/// Selection evidence for one input trajectory, in recorded-sample units.
#[derive(Debug, Clone, PartialEq)]
pub struct WhamBlockDiagnostic {
    /// Input inverse temperature.
    pub beta: f64,
    /// Number of observations, including rejected moves.
    pub samples: usize,
    /// Integrated autocorrelation of bin-center energy.
    pub energy_tau: Option<f64>,
    /// Integrated autocorrelation of (E - mean E)², absent if constant.
    pub heat_capacity_tau: Option<f64>,
    /// Maximum integrated autocorrelation across visited-bin indicators.
    pub occupation_tau: Option<f64>,
    /// Bin attaining the occupation maximum.
    pub slowest_bin: Option<usize>,
    /// Minimum length implied by the slowest observable.
    pub minimum_len: Option<usize>,
    /// Exact divisor selected for resampling, absent on failure.
    pub block_len: Option<usize>,
    /// Number of complete usable blocks, zero when no partition qualifies.
    pub blocks: usize,
    /// Validation or selection failure for this trajectory.
    pub failure: Option<String>,
}

impl WhamBlockDiagnostic {
    fn select<A: MacrostateAxis>(&mut self, axis: &A, trace: &[usize]) -> Result<(), String> {
        use crate::statistics::{checked_integrated_time, scaled_fluctuations};
        const MIN_BLOCKS: usize = 16;
        if !self.beta.is_finite() || self.beta < 0. {
            return Err("invalid inverse temperature".into());
        }
        let mut energies = Vec::with_capacity(trace.len());
        let mut visited = std::collections::BTreeSet::new();
        for &bin in trace {
            if bin >= axis.bins() {
                return Err(format!("out-of-range bin {bin}"));
            }
            let energy = axis.center(bin);
            if !energy.is_finite() {
                return Err(format!("nonfinite energy at bin {bin}"));
            }
            energies.push(energy);
            visited.insert(bin);
        }
        if trace.len() < 8 * MIN_BLOCKS {
            return Err(format!(
                "short chain: need at least {} observations",
                8 * MIN_BLOCKS
            ));
        }
        self.energy_tau = checked_integrated_time(&energies);
        let energy_tau = self
            .energy_tau
            .ok_or("constant energy or undefined autocorrelation")?;
        let mut probe = scaled_fluctuations(&energies);
        for x in &mut probe {
            *x *= *x;
        }
        self.heat_capacity_tau = checked_integrated_time(&probe);
        for bin in visited {
            for (x, &observed) in probe.iter_mut().zip(trace) {
                *x = if observed == bin { 1. } else { 0. };
            }
            let tau =
                checked_integrated_time(&probe).ok_or("undefined occupation autocorrelation")?;
            if self.occupation_tau.is_none_or(|best| tau > best) {
                self.occupation_tau = Some(tau);
                self.slowest_bin = Some(bin);
            }
        }
        let slowest = energy_tau
            .max(self.heat_capacity_tau.unwrap_or(0.))
            .max(self.occupation_tau.unwrap_or(0.));
        let minimum = (16. * slowest).ceil() as usize;
        self.minimum_len = Some(minimum);
        let upper = trace.len() / MIN_BLOCKS;
        if minimum > upper {
            return Err(format!(
                "only {} full blocks at minimum length {minimum}, need {MIN_BLOCKS}",
                trace.len() / minimum
            ));
        }
        let len = (minimum..=upper)
            .find(|&len| trace.len().is_multiple_of(len))
            .ok_or_else(|| {
                format!("no exact divisor in {minimum}..={upper} without a remainder")
            })?;
        self.block_len = Some(len);
        self.blocks = trace.len() / len;
        Ok(())
    }
}

/// Diagnose each run independently, retaining input order even on failure.
/// For stationary reversible chains, estimate Geyer τ_int for energy, the
/// variance influence term (constant β² factors cancel), and every visited
/// bin indicator. The latter can reveal slow redistribution at fixed moments.
/// Use the smallest divisor ≥ ceil(16 max τ_int), i.e. eight estimated
/// statistical inefficiencies, to reduce cross-block dependence while keeping
/// at least 16 blocks for resampling. These are heuristics, not coverage bounds.
/// Unvisited modes are invisible. Intended for modest discrete histograms:
/// each visited bin requires a separate autocorrelation calculation.
pub fn wham_block_diagnostics<A: MacrostateAxis>(
    axis: &A,
    runs: &[(f64, &[usize])],
) -> Vec<WhamBlockDiagnostic> {
    runs.iter()
        .map(|&(beta, trace)| {
            let mut row = WhamBlockDiagnostic {
                beta,
                samples: trace.len(),
                energy_tau: None,
                heat_capacity_tau: None,
                occupation_tau: None,
                slowest_bin: None,
                minimum_len: None,
                block_len: None,
                blocks: 0,
                failure: None,
            };
            row.failure = row.select(axis, trace).err();
            row
        })
        .collect()
}

/// Automatic bootstrap failure, including diagnostics for all trajectories.
#[derive(Debug)]
pub struct WhamBootstrapError {
    /// Selection, fit or resampling error.
    pub error: GeneralizedError,
    /// Per-run evidence available before fitting.
    pub diagnostics: Vec<WhamBlockDiagnostic>,
}

impl std::fmt::Display for WhamBootstrapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.error)
    }
}

impl std::error::Error for WhamBootstrapError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

/// Like [`multi_histogram_bootstrap`], selecting a separate fixed partition
/// per independent equilibrated trajectory via [`wham_block_diagnostics`].
/// Selection uses the original samples once. No tail is discarded, and a
/// failed selection or fit aborts the experiment without retries.
pub fn multi_histogram_bootstrap_auto<A: MacrostateAxis, R: Rng + ?Sized>(
    axis: &A,
    runs: &[(f64, &[usize])],
    holdout_beta: f64,
    resamples: usize,
    tolerance: f64,
    max_iterations: usize,
    rng: &mut R,
) -> Result<(MultiHistogramBootstrap, Vec<WhamBlockDiagnostic>), WhamBootstrapError> {
    let diagnostics = wham_block_diagnostics(axis, runs);
    let lengths: Result<Vec<_>, _> = diagnostics
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.block_len.ok_or_else(|| {
                GeneralizedError::new(format!(
                    "WHAM run {i} beta {}: {}",
                    row.beta,
                    row.failure.as_deref().unwrap_or("missing block length")
                ))
            })
        })
        .collect();
    match lengths.and_then(|lengths| {
        bootstrap_with_lengths(
            axis,
            runs,
            holdout_beta,
            &lengths,
            resamples,
            tolerance,
            max_iterations,
            rng,
        )
    }) {
        Ok(fit) => Ok((fit, diagnostics)),
        Err(error) => Err(WhamBootstrapError { error, diagnostics }),
    }
}

/// Estimate uncertainty at `holdout_beta` from ordered `(beta, bin_indices)` runs.
///
/// Supply one equilibrated trajectory per temperature. Choose a positive `block_len`
/// longer than the correlation scale. Each run must contain at least two full,
/// non-overlapping blocks and no remainder. Run lengths may differ. Each replicate
/// draws the original number of blocks with replacement independently within each
/// run, in input order, then refits [`multi_histogram`] and reweights the new DOS.
/// At least two replicates are required. Any failed fit aborts without retries.
#[allow(clippy::too_many_arguments)]
pub fn multi_histogram_bootstrap<A: MacrostateAxis, R: Rng + ?Sized>(
    axis: &A,
    runs: &[(f64, &[usize])],
    holdout_beta: f64,
    block_len: usize,
    resamples: usize,
    tolerance: f64,
    max_iterations: usize,
    rng: &mut R,
) -> Result<MultiHistogramBootstrap, GeneralizedError> {
    if block_len == 0 {
        return Err(GeneralizedError::new(
            "WHAM bootstrap requires positive block length and at least two resamples",
        ));
    }
    bootstrap_with_lengths(
        axis,
        runs,
        holdout_beta,
        &vec![block_len; runs.len()],
        resamples,
        tolerance,
        max_iterations,
        rng,
    )
}

#[allow(clippy::too_many_arguments)]
fn bootstrap_with_lengths<A: MacrostateAxis, R: Rng + ?Sized>(
    axis: &A,
    runs: &[(f64, &[usize])],
    holdout_beta: f64,
    lengths: &[usize],
    resamples: usize,
    tolerance: f64,
    max_iterations: usize,
    rng: &mut R,
) -> Result<MultiHistogramBootstrap, GeneralizedError> {
    let mut histograms = bootstrap_histograms(axis, runs, lengths, resamples)?;
    let predict = |histograms: &[Histogram]| {
        let counts: Vec<_> = runs
            .iter()
            .zip(histograms)
            .map(|(&(beta, _), h)| (beta, h.counts()))
            .collect();
        let dos = multi_histogram(axis, &counts, tolerance, max_iterations)?;
        let estimate = canonical_reweight(axis, &dos, holdout_beta)?;
        if !estimate.mean_energy().is_finite()
            || !estimate.mean_energy_squared().is_finite()
            || !estimate.log_partition_function().is_finite()
            || !estimate.heat_capacity().is_finite()
        {
            return Err(GeneralizedError::new("non-finite WHAM holdout prediction"));
        }
        Ok(estimate)
    };
    let point = predict(&histograms)?;
    // Use one origin for every replicate, even if its lowest occupied bin
    // changes. Restoring a large offset before Welford can erase the spread.
    let origin = point.mean_energy();
    // Welford's recurrence for the two replicate distributions.
    let mut means = [0.; 2];
    let mut root_m2 = [0_f64; 2];
    for draw in 1..=resamples {
        for ((&(_, trace), histogram), &block_len) in runs.iter().zip(&mut histograms).zip(lengths)
        {
            histogram.clear();
            let blocks = trace.len() / block_len;
            for _ in 0..blocks {
                let start = rng.random_range(0..blocks) * block_len;
                for &bin in &trace[start..start + block_len] {
                    histogram.record(bin);
                }
            }
        }
        let estimate = predict(&histograms).map_err(|error| {
            GeneralizedError::new(format!("WHAM resample {draw} failed: {error}"))
        })?;
        let centered_mean = estimate
            .probabilities()
            .iter()
            .enumerate()
            .filter(|&(_, &p)| p > 0.)
            .map(|(bin, &p)| p * (axis.center(bin) - origin))
            .sum::<f64>();
        for (i, value) in [centered_mean, estimate.heat_capacity()]
            .into_iter()
            .enumerate()
        {
            let delta = value - means[i];
            means[i] += delta / draw as f64;
            // M2 grows by delta² (n-1)/n. Keep its square root so tiny
            // representable fluctuations survive even when delta² rounds to zero.
            let increment = delta * ((draw - 1) as f64 / draw as f64).sqrt();
            root_m2[i] = root_m2[i].hypot(increment);
        }
    }
    let [mean_energy_se, heat_capacity_se] =
        root_m2.map(|norm| norm / ((resamples - 1) as f64).sqrt());
    if !mean_energy_se.is_finite() || !heat_capacity_se.is_finite() {
        return Err(GeneralizedError::new(
            "non-finite WHAM bootstrap standard error",
        ));
    }
    Ok(MultiHistogramBootstrap {
        point,
        mean_energy_se,
        heat_capacity_se,
        resamples,
    })
}

fn bootstrap_histograms<A: MacrostateAxis>(
    axis: &A,
    runs: &[(f64, &[usize])],
    lengths: &[usize],
    resamples: usize,
) -> Result<Vec<Histogram>, GeneralizedError> {
    debug_assert_eq!(runs.len(), lengths.len());
    if lengths.contains(&0) || resamples < 2 {
        return Err(GeneralizedError::new(
            "WHAM bootstrap requires positive block length and at least two resamples",
        ));
    }
    std::alloc::Layout::array::<u64>(axis.bins())
        .map_err(|_| GeneralizedError::new("WHAM histogram capacity overflow"))?;
    let mut histograms = Vec::with_capacity(runs.len());
    for (&(beta, trace), &block_len) in runs.iter().zip(lengths) {
        if trace.len() / block_len < 2 || trace.len() % block_len != 0 {
            return Err(GeneralizedError::new(format!(
                "WHAM beta {beta} requires at least two complete blocks and no remainder"
            )));
        }
        let mut histogram = Histogram::new(axis.bins())?;
        for &bin in trace {
            if bin >= axis.bins() {
                return Err(GeneralizedError::new(format!(
                    "WHAM beta {beta} has out-of-range bin {bin}"
                )));
            }
            histogram.record(bin);
        }
        histograms.push(histogram);
    }
    Ok(histograms)
}
