//! Newton and natural-gradient minimization.
//!
//! The stochastic-reconfiguration (SR) update solves `G Δ = -S`, i.e. it
//! preconditions the covariant gradient `S_k = ⟨Ȯ_k E_L⟩` by the Fisher
//! metric `G_kl = ⟨Ȯ_k Ȯ_l⟩`. That is a natural-gradient step and only
//! approximates the true curvature of the variational energy. This module
//! adds the next order:
//!
//! * [`Newton`] is an [`Optimizer`] whose direction solves `H Δ = -2 S`
//!   with a stochastic Hessian built from the same block statistics.
//!   `H = 2 G` is the Fisher (Gauss-Newton) model, which is positive
//!   semi-definite and never needs a line search in the small-step regime.
//!   `H = 2 T` with `T_kl = ⟨Ȯ_k Ȯ_l E_L⟩` retains the energy weighting of
//!   the true Hessian `∂²E/∂p_k∂p_l`; it can be indefinite, so the solver
//!   adds a Levenberg diagonal shift until a Cholesky factorisation exists.
//! * [`newton_minimize`] drives the same idea on a deterministic energy:
//!   the Hessian is a central finite difference of an analytic gradient,
//!   and a backtracking (Armijo) line search globalises the step. The
//!   finite-difference formula is stated in the function docs.
//! * [`natural_gradient_minimize`] is the SR baseline used to compare step
//!   counts on the same deterministic objective.
//!
//! All three share one convention: `gradient = ∂E/∂p` (twice the covariant
//! `S` of [`BlockStats::force`]), so `Newton::propose` returns
//! `-2 H⁻¹ S` while the exact driver returns `-H⁻¹ g`.

use nalgebra::{DMatrix, DVector};

use super::{natural_force_norm, require_finite_positive, BlockStats, Optimizer, ParamUpdate};
use crate::variational::error::VariationalError;

/// Curvature model used by the stochastic [`Newton`] optimizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NewtonModel {
    /// Gauss-Newton/Fisher model `H = 2 G` (positive semi-definite).
    Fisher,
    /// Energy-weighted model `H = 2 T` (the exact second-order term of the
    /// variance expansion; may be indefinite).
    EnergyWeighted,
}

/// Natural-gradient/Newton optimizer on a block of Monte Carlo statistics.
#[derive(Clone, Debug)]
pub struct Newton {
    model: NewtonModel,
    damping: f64,
    damping_min: f64,
    damping_max: f64,
    force_tol: f64,
    patience: usize,
    consecutive_below: usize,
    converged: bool,
}

impl Newton {
    /// Build a Newton optimizer with an explicit Levenberg damping schedule.
    pub fn new(
        model: NewtonModel,
        damping: f64,
        force_tol: f64,
        patience: usize,
    ) -> Result<Self, VariationalError> {
        require_finite_positive("damping", damping)?;
        require_finite_positive("force_tol", force_tol)?;
        if patience == 0 {
            return Err(VariationalError::invalid(
                "patience",
                "must be at least 1 block",
            ));
        }
        Ok(Self {
            model,
            damping,
            damping_min: 1e-8,
            damping_max: 1e8,
            force_tol,
            patience,
            consecutive_below: 0,
            converged: false,
        })
    }

    /// The curvature model in use.
    pub const fn model(&self) -> NewtonModel {
        self.model
    }

    /// The current Levenberg damping (checkpointed driver state).
    pub const fn damping(&self) -> f64 {
        self.damping
    }
}

impl Optimizer for Newton {
    fn propose(&mut self, stats: &BlockStats) -> Result<ParamUpdate, VariationalError> {
        if stats.n_samples() == 0 {
            return Err(VariationalError::invalid(
                "block",
                "statistics contain no samples",
            ));
        }
        let norm = natural_force_norm(stats, self.damping);
        if norm < self.force_tol {
            self.consecutive_below += 1;
            if self.consecutive_below >= self.patience {
                self.converged = true;
            }
            return Ok(vec![0.0; stats.n_params()]);
        }
        self.consecutive_below = 0;

        // `stats.force()` is the covariant gradient S = (1/2) dE/dp, so the
        // Newton right-hand side is the full gradient 2 S.  With the
        // Hessian models below this gives `-2 (2G)^-1 S = -G^-1 S` (Fisher)
        // and `-T^-1 S` (energy weighted), as documented at the top of the
        // module.
        let force = DVector::from_vec(stats.force()) * 2.0;
        let hessian = match self.model {
            NewtonModel::Fisher => stats.metric() * 2.0,
            NewtonModel::EnergyWeighted => stats.metric_energy() * 2.0,
        };
        let direction = solve_shifted(&hessian, &force, self.damping).ok_or_else(|| {
            VariationalError::invalid(
                "hessian",
                "the stochastic Hessian stayed singular under the Levenberg shift",
            )
        })?;
        Ok(direction.iter().map(|value| -value).collect())
    }

    fn feedback(&mut self, accepted: bool) {
        if accepted {
            self.damping = (self.damping * 0.5).max(self.damping_min);
        } else {
            self.damping = (self.damping * 2.0).min(self.damping_max);
        }
    }

    fn converged(&self) -> bool {
        self.converged
    }
}

/// Solve `(H + λ diag_scale I) x = g` for the steepest accepted shift.
///
/// `diag_scale` is the largest absolute diagonal entry (at least one), which
/// makes `damping` dimensionless. The shift escalates by a factor of ten on
/// each failed Cholesky attempt, so an indefinite `H = 2 T` is regularised
/// into a descent direction instead of aborting the run.
fn solve_shifted(hessian: &DMatrix<f64>, rhs: &DVector<f64>, damping: f64) -> Option<DVector<f64>> {
    let n = rhs.len();
    if hessian.nrows() != n || hessian.ncols() != n {
        return None;
    }
    let mut scale: f64 = 1.0;
    for k in 0..n {
        scale = scale.max(hessian[(k, k)].abs());
    }
    let mut shift = damping * scale;
    for _ in 0..12 {
        let regularized = hessian + DMatrix::identity(n, n) * shift;
        if let Some(cholesky) = regularized.cholesky() {
            let solution = cholesky.solve(rhs);
            if solution.iter().all(|value| value.is_finite()) {
                return Some(solution);
            }
        }
        shift = (shift * 10.0).max(1e-12);
    }
    None
}

/// Options for [`newton_minimize`].
#[derive(Clone, Debug)]
pub struct NewtonOptions {
    /// Maximum number of accepted-or-attempted Newton iterations.
    pub max_steps: usize,
    /// Stop when `max_k |g_k|` falls below this value.
    pub gradient_tol: f64,
    /// Stop when the accepted step norm falls below `step_tol (1 + |x|)`.
    pub step_tol: f64,
    /// Initial Levenberg damping (relative to the largest Hessian diagonal).
    pub initial_damping: f64,
    /// Number of line-search halvings before the step is rejected.
    pub max_backtracks: usize,
    /// Relative finite-difference step: `h_j = fd_step (1 + |x_j|)`.
    pub fd_step: f64,
}

impl Default for NewtonOptions {
    fn default() -> Self {
        Self {
            max_steps: 100,
            gradient_tol: 1e-9,
            step_tol: 1e-12,
            initial_damping: 1e-8,
            max_backtracks: 40,
            fd_step: 1e-5,
        }
    }
}

impl NewtonOptions {
    fn validate(&self) -> Result<(), VariationalError> {
        require_finite_positive("gradient_tol", self.gradient_tol)?;
        require_finite_positive("step_tol", self.step_tol)?;
        require_finite_positive("initial_damping", self.initial_damping)?;
        require_finite_positive("fd_step", self.fd_step)?;
        if self.max_steps == 0 {
            return Err(VariationalError::invalid("max_steps", "must be at least 1"));
        }
        if self.max_backtracks == 0 {
            return Err(VariationalError::invalid(
                "max_backtracks",
                "must be at least 1",
            ));
        }
        Ok(())
    }
}

/// Final state of a deterministic minimisation.
#[derive(Clone, Debug)]
pub struct NewtonReport {
    /// Final parameters.
    pub params: Vec<f64>,
    /// Final energy.
    pub energy: f64,
    /// Final `max_k |g_k|`.
    pub gradient_norm: f64,
    /// Number of iterations performed.
    pub steps: usize,
    /// Number of objective evaluations (energy+gradient pairs).
    pub evaluations: usize,
    /// Whether a convergence criterion fired.
    pub converged: bool,
    /// Energy after every iteration (including the initial point).
    pub energy_history: Vec<f64>,
    /// Gradient norm after every iteration.
    pub gradient_history: Vec<f64>,
}

/// Minimise a deterministic objective with a finite-difference Newton method.
///
/// `evaluate(x)` returns `(E(x), ∇E(x))`; the gradient is analytic (or at
/// least exact), only the Hessian is differenced. With `h_j = fd_step
/// (1 + |x_j|)`, the central difference is
///
/// ```text
/// H_ij = (g_i(x + h_j e_j) - g_i(x - h_j e_j)) / (2 h_j)
/// ```
///
/// and costs `2 P` gradient evaluations per iteration. The linear solve uses
/// the same escalating Levenberg shift as [`Newton`], the step is globalised
/// by Armijo backtracking (`E(x+αd) ≤ E + 1e-4 α g·d`), and a rejected step
/// increases the damping before the next iteration. Newton's quadratic
/// convergence is therefore only expected once the iterates are inside the
/// basin where the full step is accepted.
pub fn newton_minimize<F>(
    start: &[f64],
    mut evaluate: F,
    options: &NewtonOptions,
) -> Result<NewtonReport, VariationalError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), VariationalError>,
{
    options.validate()?;
    let n = start.len();
    if n == 0 {
        return Err(VariationalError::invalid(
            "params",
            "need at least one parameter",
        ));
    }
    let mut x = start.to_vec();
    let (mut energy, mut gradient) = evaluate(&x)?;
    if gradient.len() != n {
        return Err(VariationalError::invalid(
            "gradient",
            format!("expected {n} components, got {}", gradient.len()),
        ));
    }
    let mut evaluations = 1usize;
    let mut damping = options.initial_damping;
    let mut energy_history = vec![energy];
    let mut gradient_history = vec![gradient.iter().fold(0.0_f64, |m, g| m.max(g.abs()))];
    let mut converged = gradient_history[0] <= options.gradient_tol;
    let mut steps = 0usize;
    while steps < options.max_steps && !converged {
        steps += 1;
        let hessian = finite_difference_hessian(&x, options.fd_step, &mut evaluate)?;
        evaluations += 2 * n;
        let rhs = -DVector::from_vec(gradient.clone());
        let direction = match solve_shifted(&hessian, &rhs, damping) {
            Some(direction) => direction,
            None => {
                damping = (damping * 10.0).min(1e8);
                continue;
            }
        };
        let slope: f64 = gradient
            .iter()
            .zip(direction.iter())
            .map(|(g, d)| g * d)
            .sum();
        if slope.is_nan() || slope >= 0.0 {
            damping = (damping * 10.0).min(1e8);
            continue;
        }
        let mut alpha = 1.0;
        let mut accepted = None;
        for _ in 0..options.max_backtracks {
            let candidate: Vec<f64> = x
                .iter()
                .zip(direction.iter())
                .map(|(value, step)| value + alpha * step)
                .collect();
            let (trial_energy, trial_gradient) = evaluate(&candidate)?;
            evaluations += 1;
            if trial_energy <= energy + 1e-4 * alpha * slope {
                accepted = Some((candidate, trial_energy, trial_gradient));
                break;
            }
            alpha *= 0.5;
        }
        let Some((candidate, trial_energy, trial_gradient)) = accepted else {
            damping = (damping * 10.0).min(1e8);
            energy_history.push(energy);
            gradient_history.push(gradient_history.last().copied().unwrap_or(0.0));
            continue;
        };
        let step_norm = direction.iter().fold(0.0_f64, |m, d| m.max(d.abs())) * alpha;
        let parameter_scale = 1.0 + x.iter().fold(0.0_f64, |m, value| m.max(value.abs()));
        x = candidate;
        energy = trial_energy;
        gradient = trial_gradient;
        let gradient_norm = gradient.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
        energy_history.push(energy);
        gradient_history.push(gradient_norm);
        damping = (damping * 0.5).max(1e-10);
        if gradient_norm <= options.gradient_tol || step_norm <= options.step_tol * parameter_scale
        {
            converged = true;
        }
    }
    let gradient_norm = gradient.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
    Ok(NewtonReport {
        params: x,
        energy,
        gradient_norm,
        steps,
        evaluations,
        converged,
        energy_history,
        gradient_history,
    })
}

/// Central-difference Hessian of an analytic gradient.
fn finite_difference_hessian<F>(
    x: &[f64],
    relative_step: f64,
    evaluate: &mut F,
) -> Result<DMatrix<f64>, VariationalError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), VariationalError>,
{
    let n = x.len();
    let mut hessian = DMatrix::zeros(n, n);
    let mut plus = x.to_vec();
    let mut minus = x.to_vec();
    for j in 0..n {
        let h = relative_step * (1.0 + x[j].abs());
        plus[j] = x[j] + h;
        minus[j] = x[j] - h;
        let (_, g_plus) = evaluate(&plus)?;
        let (_, g_minus) = evaluate(&minus)?;
        plus[j] = x[j];
        minus[j] = x[j];
        for i in 0..n {
            hessian[(i, j)] = (g_plus[i] - g_minus[i]) / (2.0 * h);
        }
    }
    // Symmetrise: the two off-diagonal finite differences differ by O(h²).
    let transpose = hessian.transpose();
    Ok((hessian + transpose) * 0.5)
}

/// Report from [`natural_gradient_minimize`].
#[derive(Clone, Debug)]
pub struct NaturalGradientReport {
    /// Final parameters.
    pub params: Vec<f64>,
    /// Final energy.
    pub energy: f64,
    /// Final `max_k |g_k|`.
    pub gradient_norm: f64,
    /// Number of iterations performed.
    pub steps: usize,
    /// Whether the gradient tolerance fired.
    pub converged: bool,
    /// Energy after every iteration (including the initial point).
    pub energy_history: Vec<f64>,
}

/// Minimise with the SR/natural-gradient update `Δ = -ε (G + λI)⁻¹ g`.
///
/// `evaluate(x)` returns `(E, g, G)` with the exact Fisher metric `G`.
/// This is the deterministic baseline against which [`newton_minimize`] is
/// compared: same objective, same analytic gradient, no sampling noise, and
/// the only difference is the curvature model (metric versus Hessian).
pub fn natural_gradient_minimize<F>(
    start: &[f64],
    mut evaluate: F,
    learning_rate: f64,
    max_steps: usize,
    gradient_tol: f64,
    regularizer: f64,
) -> Result<NaturalGradientReport, VariationalError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>, DMatrix<f64>), VariationalError>,
{
    require_finite_positive("learning_rate", learning_rate)?;
    require_finite_positive("gradient_tol", gradient_tol)?;
    require_finite_positive("regularizer", regularizer)?;
    if start.is_empty() {
        return Err(VariationalError::invalid(
            "params",
            "need at least one parameter",
        ));
    }
    let mut x = start.to_vec();
    let (mut energy, mut gradient, _) = evaluate(&x)?;
    let mut energy_history = vec![energy];
    let mut converged = gradient.iter().fold(0.0_f64, |m, g| m.max(g.abs())) <= gradient_tol;
    let mut steps = 0usize;
    while steps < max_steps && !converged {
        steps += 1;
        let (_, current_gradient, metric) = evaluate(&x)?;
        gradient = current_gradient;
        let n = gradient.len();
        if metric.nrows() != n || metric.ncols() != n {
            return Err(VariationalError::invalid(
                "metric",
                "metric dimension does not match the gradient",
            ));
        }
        let mut scale = 1.0_f64;
        for k in 0..n {
            scale = scale.max(metric[(k, k)].abs());
        }
        let regularized = metric + DMatrix::identity(n, n) * (regularizer * scale);
        let rhs = DVector::from_vec(gradient.iter().map(|g| -learning_rate * g).collect());
        let step = match regularized.clone().cholesky() {
            Some(cholesky) => cholesky.solve(&rhs),
            None => regularized.lu().solve(&rhs).ok_or_else(|| {
                VariationalError::invalid("metric", "the regularized metric is singular")
            })?,
        };
        for (value, delta) in x.iter_mut().zip(step.iter()) {
            *value += delta;
        }
        let (new_energy, new_gradient, _) = evaluate(&x)?;
        energy = new_energy;
        gradient = new_gradient;
        energy_history.push(energy);
        converged = gradient.iter().fold(0.0_f64, |m, g| m.max(g.abs())) <= gradient_tol;
    }
    let gradient_norm = gradient.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
    Ok(NaturalGradientReport {
        params: x,
        energy,
        gradient_norm,
        steps,
        converged,
        energy_history,
    })
}
