//! Stochastic reconfiguration / natural gradient (Sorella 1998).
//!
//! The natural-gradient idea is Sorella's; the concrete VMC update below --
//! the `S_kk'`/`F_k` covariance definitions, the regularised solve and the
//! `lambda(p) = max(lambda0 b^p, lambda_min)` schedule -- follows Eqs. (A3)-(A5)
//! and Appendix A of Carleo & Troyer (2017). Sorella's own paper in the corpus
//! (`docs/ref/md/vmc/sorella-1998-sr/`) is a reconfiguring-GFMC construction
//! whose `S alpha = f` system with the fixed reference ensemble is not
//! implemented here; see README for the clause-by-clause table.
//!
//! The covariant energy gradient is `∇_k E = 2 S_k` with
//! `S = ⟨(E_L − E)(O − ⟨O⟩)⟩` (integration by parts for a real trial
//! state sampled at `|ψ_T|²`); the SR metric `G = ⟨Ȯ Ȯᵀ⟩` is the
//! Fisher information of the parameterized family. The update solves
//!
//! ```text
//! (G + λ diag(G)) Δp = − ε S
//! ```
//!
//! with the Toulouse–Umrigar-style diagonal shift `λ` as the trust
//! region: a step that worsens the block energy escalates `λ` (shrinking
//! the step toward steepest descent in the G-norm) and is retried from
//! the old parameters; an accepted step relaxes `λ` toward the minimum,
//! restoring the full natural gradient. `ε` is the dimensionless learning
//! rate (≈ the fraction of the predicted energy gain to take).
//!
//! [`StochasticReconfiguration::with_decaying_shift`] switches to the
//! regularisation quoted in Appendix A of Carleo–Troyer,
//! `λ(p) = max(λ0 b^p, λ_min)`, and a singular metric falls back to the
//! Moore–Penrose pseudo-inverse there described instead of failing.

use nalgebra::{DMatrix, DVector};

use super::VariationalError;
use super::{require_finite_positive, BlockStats, Optimizer, ParamUpdate};

/// Diagonal regularisation that decays with the iteration index, as in
/// Appendix A of Carleo–Troyer:
///
/// ```text
/// S^reg_kk' = S_kk' + λ(p) δ_kk' S_kk,     λ(p) = max(λ0 b^p, λ_min),
/// ```
///
/// with the paper's `λ0 = 100`, `b = 0.9`, `λ_min = 10^-4` available through
/// [`DecayingShift::literature`]. Unlike the trust-region mode it does not
/// react to accepted or rejected steps: `λ` is a function of the step index
/// only, so a driver that uses it keeps the `feedback` hook a no-op.
#[derive(Clone, Copy, Debug)]
pub struct DecayingShift {
    lambda0: f64,
    decay: f64,
    lambda_min: f64,
}

impl DecayingShift {
    /// The schedule quoted in the paper: `λ0 = 100`, `b = 0.9`, `λ_min = 10^-4`.
    pub const fn literature() -> Self {
        Self {
            lambda0: 100.0,
            decay: 0.9,
            lambda_min: 1e-4,
        }
    }

    /// An explicit schedule.
    pub fn new(lambda0: f64, decay: f64, lambda_min: f64) -> Result<Self, VariationalError> {
        require_finite_positive("lambda0", lambda0)?;
        require_finite_positive("lambda_min", lambda_min)?;
        if !decay.is_finite() || !(0.0..=1.0).contains(&decay) {
            return Err(VariationalError::invalid(
                "decay",
                "must be finite and in [0, 1]",
            ));
        }
        Ok(Self {
            lambda0,
            decay,
            lambda_min,
        })
    }

    /// `λ(p) = max(λ0 b^p, λ_min)` for step index `p`.
    pub fn at(&self, step: usize) -> f64 {
        (self.lambda0 * self.decay.powf(step as f64)).max(self.lambda_min)
    }

    /// The initial value `λ(0) = λ0`.
    pub const fn lambda0(&self) -> f64 {
        self.lambda0
    }

    /// The decay factor `b`.
    pub const fn decay(&self) -> f64 {
        self.decay
    }

    /// The floor `λ_min`.
    pub const fn lambda_min(&self) -> f64 {
        self.lambda_min
    }
}

/// Moore–Penrose pseudo-inverse of a symmetric matrix, formed from its
/// eigen-decomposition while dropping eigenvalues below
/// `tolerance · max|λ|`. Used when `S + λ diag(S)` is not positive definite:
/// the appendix of Carleo–Troyer defines `S^{-1}` as the pseudo-inverse
/// because the covariance matrix can be singular.
fn symmetric_pseudo_inverse(
    matrix: &DMatrix<f64>,
    tolerance: f64,
) -> Result<DMatrix<f64>, VariationalError> {
    let n = matrix.nrows();
    let eigen = nalgebra::linalg::SymmetricEigen::new(matrix.clone());
    let largest = eigen
        .eigenvalues
        .iter()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    if !largest.is_finite() {
        return Err(VariationalError::invalid(
            "metric",
            "the SR metric contains non-finite eigenvalues",
        ));
    }
    let cutoff = tolerance * largest;
    let mut inverse = DMatrix::zeros(n, n);
    for index in 0..n {
        let value = eigen.eigenvalues[index];
        if !value.is_finite() {
            return Err(VariationalError::invalid(
                "metric",
                "the SR metric contains non-finite eigenvalues",
            ));
        }
        if value.abs() <= cutoff || value == 0.0 {
            continue;
        }
        let vector = eigen.eigenvectors.column(index);
        inverse += (vector * vector.transpose()) / value;
    }
    if inverse.iter().any(|entry| !entry.is_finite()) {
        return Err(VariationalError::invalid(
            "metric",
            "the SR pseudo-inverse is not finite",
        ));
    }
    Ok(inverse)
}

/// Trust-region stochastic reconfiguration.
#[derive(Debug, Clone)]
pub struct StochasticReconfiguration {
    learning_rate: f64,
    shift: f64,
    shift_min: f64,
    shift_max: f64,
    /// Convergence: natural force norm below `force_tol` for
    /// `patience` consecutive blocks.
    force_tol: f64,
    patience: usize,
    consecutive_below: usize,
    converged: bool,
    /// Opt-in literature schedule; when set it overrides `shift`/`feedback`.
    decay: Option<DecayingShift>,
    /// Step index `p` of the decay schedule.
    steps_taken: usize,
}

impl StochasticReconfiguration {
    /// Trust-region SR with explicit hyperparameters.
    pub fn new(
        learning_rate: f64,
        initial_shift: f64,
        force_tol: f64,
        patience: usize,
    ) -> Result<Self, VariationalError> {
        require_finite_positive("learning_rate", learning_rate)?;
        require_finite_positive("initial_shift", initial_shift)?;
        require_finite_positive("force_tol", force_tol)?;
        if patience == 0 {
            return Err(VariationalError::invalid(
                "patience",
                "must be at least 1 block",
            ));
        }
        Ok(Self {
            learning_rate,
            shift: initial_shift,
            shift_min: 1e-8,
            shift_max: 1e8,
            force_tol,
            patience,
            consecutive_below: 0,
            converged: false,
            decay: None,
            steps_taken: 0,
        })
    }

    /// Use the literature regularisation `λ(p) = max(λ0 b^p, λ_min)` instead
    /// of the trust-region shifts.
    #[must_use]
    pub fn with_decaying_shift(mut self, schedule: DecayingShift) -> Self {
        self.decay = Some(schedule);
        self
    }

    /// The active decay schedule, if any.
    pub fn decaying_shift(&self) -> Option<DecayingShift> {
        self.decay
    }

    /// Number of updates returned so far (the `p` of the decay schedule).
    pub const fn steps_taken(&self) -> usize {
        self.steps_taken
    }

    /// The current diagonal shift (checkpointed driver state): the scheduled
    /// `λ(p)` when [`StochasticReconfiguration::with_decaying_shift`] is
    /// active, the trust-region value otherwise.
    pub fn shift(&self) -> f64 {
        match self.decay {
            Some(schedule) => schedule.at(self.steps_taken),
            None => self.shift,
        }
    }
}

impl Optimizer for StochasticReconfiguration {
    fn propose(&mut self, stats: &BlockStats) -> Result<ParamUpdate, VariationalError> {
        if stats.n_samples() == 0 {
            return Err(VariationalError::invalid(
                "block",
                "statistics contain no samples",
            ));
        }
        let shift = self.shift();
        let norm = super::natural_force_norm(stats, shift);
        if norm < self.force_tol {
            self.consecutive_below += 1;
            if self.consecutive_below >= self.patience {
                self.converged = true;
            }
            return Ok(vec![0.0; stats.n_params()]);
        }
        self.consecutive_below = 0;

        let metric = stats.metric();
        let force = DVector::from_vec(stats.force());
        let regularized = &metric
            + DMatrix::from_diagonal(&DVector::from_fn(metric.nrows(), |k, _| {
                shift * metric[(k, k)].max(1e-300)
            }));
        let direction: DVector<f64> = match regularized.clone().cholesky() {
            Some(cholesky) => cholesky.solve(&force) * -self.learning_rate,
            // Eq. (A3) with S^{-1} the Moore–Penrose pseudo-inverse: the
            // paper allows the covariance matrix to be singular, and the
            // eigen-decomposition is the dense equivalent of that inverse.
            None => {
                let pseudo = symmetric_pseudo_inverse(&regularized, 1e-12)?;
                pseudo * &force * -self.learning_rate
            }
        };
        self.steps_taken += 1;
        Ok(direction.as_slice().to_vec())
    }

    fn feedback(&mut self, accepted: bool) {
        if self.decay.is_some() {
            // The scheduled λ is a function of the step index only.
            return;
        }
        if accepted {
            self.shift = (self.shift * 0.5).max(self.shift_min);
        } else {
            self.shift = (self.shift * 2.0).min(self.shift_max);
        }
    }

    fn converged(&self) -> bool {
        self.converged
    }
}
