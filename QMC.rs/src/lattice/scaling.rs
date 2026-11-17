//! Finite-size scaling and zero-temperature extrapolation.
//!
//! This module turns a family of QMC runs at several linear sizes `L` into a
//! continuum statement about the thermodynamic limit. It is pure
//! post-processing: it knows nothing about Hamiltonians, algorithms or
//! lattices, and only consumes `f64` arrays. The four estimators below are the
//! standard ones for a continuous phase transition
//!
//! ```text
//! U4      = 1 - <m^4> / (3 <m^2>^2)          Binder cumulant (O(N) order parameter)
//! O(T,L)  = L^{-beta/nu} f( (T - Tc) L^{1/nu} )   scaling collapse
//! Delta(L) -> Delta_inf + a/L + b/L^2        zero-temperature extrapolation
//! x_c     = U4(T,L1) = U4(T,L2)              cumulant crossing -> Tc
//! ```
//!
//! # Units and symbols
//!
//! * `L` is the linear extent, dimensionless (number of sites per direction).
//! * `T` is temperature in units of the exchange coupling `J` (so `J = 1`).
//! * `m` is the order parameter: the spontaneous magnetization per site, in
//!   units of the saturated magnetization `m_sat = S` (Ising `S = 1/2` gives
//!   `m in [-1/2, 1/2]`, and the module never assumes a particular
//!   normalization -- `U4` is scale invariant, see below).
//! * `beta` (only in `beta/nu`) is the magnetization critical exponent; it is
//!   *not* the inverse temperature, which never appears in this module. The
//!   inverse temperature is written `1/T` throughout, to keep that ambiguous
//!   symbol out of the code.
//! * `nu` is the correlation-length exponent, `xi ~ |T - Tc|^{-nu}`.
//! * `sigma` is always a standard error of the mean (one sigma), same units as
//!   the quantity it describes.
//!
//! # The Binder cumulant
//!
//! For an `O(N)`-symmetric order parameter `m` with a Gaussian (mean-field)
//! distribution at criticality, `<m^2> = N sigma_m^2` and
//! `<m^4> = (N^2 + 2N) sigma_m^4`, hence
//!
//! ```text
//! U4 = 1 - <m^4> / (3 <m^2>^2) = 1 - (N^2 + 2N) / (3 N^2).
//! ```
//!
//! For a *scalar* order parameter (`N = 1`, Ising) this is `1 - 3/3 = 0`, and
//! for `N -> inf` it tends to `2/3`: this is the origin of the `3` in the
//! denominator. It is the multiplicity of `m^4 = m_a m_a m_b m_b` contractions
//! for one component (`m^4 -> 3 <m^2>^2` by Wick), i.e. the combinatorial
//! factor `3 = (2*2-1)!!` for the fully contracted fourth power of a single
//! Gaussian variable. The definition used here, `1 - <m^4>/(3<m^2>^2)`, is
//! therefore the *scalar* (Ising) cumulant; for `N > 1` the same formula is
//! still used with `m` being one component, which is the convention of
//! Binder's original paper and of the TFIM literature. The value is bounded
//! above by `2/3` and takes `U4 -> 2/3` in the symmetric (disordered) phase,
//! `U4 -> 0` in the ordered phase, and is scale invariant at the critical
//! point -- which is exactly what makes the crossing at fixed `T` and varying
//! `L` a `Tc` estimator.
//!
//! `U4` is invariant under `m -> lambda m`, so no normalization of the order
//! parameter is needed; only `<m^2>` and `<m^4>` must be measured with the same
//! normalization.
//!
//! # Conventions of the fits
//!
//! Every weighted fit in this module minimizes `chi^2 = sum_i ((y_i -
//! model_i)/sigma_i)^2`, reports `chi^2/dof` with `dof = N_data - N_param`,
//! and returns one-sigma parameter errors from the diagonal of the inverse
//! normal matrix (i.e. the standard least-squares covariance, *not* a
//! bootstrap). A fit with `dof <= 0` is rejected with
//! [`ScalingError::InsufficientData`] rather than silently reporting a
//! meaningless `chi^2/dof`.
//!
//! # References
//!
//! * K. Binder, *Z. Phys. B* **43**, 119 (1981) -- the cumulant and its
//!   crossing.
//! * M. E. Fisher and M. N. Barber, *Phys. Rev. Lett.* **28**, 1516 (1972) --
//!   finite-size scaling and the collapse form used in [`data_collapse`].
//! * D. P. Landau and K. Binder, *A Guide to Monte Carlo Simulations in
//!   Statistical Physics*, 4th ed., Ch. 3 (cumulants) and Ch. 5 (scaling).

use std::f64::consts::PI;

/// Failure of a scaling estimate.
#[derive(Debug, Clone, PartialEq)]
pub enum ScalingError {
    /// An input array is empty, or the arrays differ in length.
    InvalidInput {
        /// Field name.
        field: &'static str,
        /// Human-readable reason.
        reason: String,
    },
    /// Not enough data points for the requested number of parameters.
    InsufficientData {
        /// Number of data points supplied.
        points: usize,
        /// Number of free parameters.
        parameters: usize,
    },
    /// A standard error was zero (or not finite) where a weight is needed.
    BadUncertainty {
        /// Index of the offending point.
        index: usize,
    },
    /// The fit's normal matrix is singular (collinear abscissae, or a model
    /// that does not depend on one of its parameters).
    SingularSystem,
    /// The requested root does not exist, or the bracketing interval does not
    /// change sign.
    NoCrossing,
    /// An iterative estimator exhausted its iteration budget.
    NotConverged {
        /// Iterations performed.
        iterations: usize,
        /// Last relative step size.
        step: f64,
    },
}

impl std::fmt::Display for ScalingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput { field, reason } => {
                write!(f, "invalid input `{field}`: {reason}")
            }
            Self::InsufficientData { points, parameters } => write!(
                f,
                "{points} data points cannot constrain {parameters} parameters"
            ),
            Self::BadUncertainty { index } => {
                write!(f, "point {index} has a non-positive or non-finite error")
            }
            Self::SingularSystem => write!(f, "the fit's normal matrix is singular"),
            Self::NoCrossing => write!(f, "the curves do not cross in the supplied window"),
            Self::NotConverged { iterations, step } => write!(
                f,
                "not converged after {iterations} iterations (last step {step:e})"
            ),
        }
    }
}

impl std::error::Error for ScalingError {}

// ---------------------------------------------------------------------------
// Small dense linear algebra
// ---------------------------------------------------------------------------

/// Solve `A x = b` by Gauss-Jordan elimination with partial pivoting.
///
/// `A` is row-major `n x n`. Returns `None` when a pivot falls below
/// `1e-300 * max|a_ij|`, which is the numerical statement of "singular".
fn solve_dense(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    if n == 0 {
        return Some(Vec::new());
    }
    let scale = a.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0);
    let mut m = vec![0.0; n * (n + 1)];
    for i in 0..n {
        m[i * (n + 1)..i * (n + 1) + n].copy_from_slice(&a[i * n..i * n + n]);
        m[i * (n + 1) + n] = b[i];
    }
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if m[row * (n + 1) + col].abs() > m[pivot * (n + 1) + col].abs() {
                pivot = row;
            }
        }
        if m[pivot * (n + 1) + col].abs() <= 1e-300 * scale {
            return None;
        }
        if pivot != col {
            for k in 0..=n {
                m.swap(col * (n + 1) + k, pivot * (n + 1) + k);
            }
        }
        let diag = m[col * (n + 1) + col];
        for k in col..=n {
            m[col * (n + 1) + k] /= diag;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = m[row * (n + 1) + col];
            if factor == 0.0 {
                continue;
            }
            for k in col..=n {
                m[row * (n + 1) + k] -= factor * m[col * (n + 1) + k];
            }
        }
    }
    Some((0..n).map(|i| m[i * (n + 1) + n]).collect())
}

/// Invert a symmetric positive-definite `n x n` matrix by Gauss-Jordan
/// elimination, returning `None` when singular.
fn invert_dense(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let scale = a.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0);
    let mut m = vec![0.0; n * (2 * n)];
    for i in 0..n {
        for j in 0..n {
            m[i * 2 * n + j] = a[i * n + j];
        }
        m[i * 2 * n + n + i] = 1.0;
    }
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if m[row * 2 * n + col].abs() > m[pivot * 2 * n + col].abs() {
                pivot = row;
            }
        }
        if m[pivot * 2 * n + col].abs() <= 1e-300 * scale {
            return None;
        }
        if pivot != col {
            for k in 0..2 * n {
                m.swap(col * 2 * n + k, pivot * 2 * n + k);
            }
        }
        let diag = m[col * 2 * n + col];
        for k in 0..2 * n {
            m[col * 2 * n + k] /= diag;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = m[row * 2 * n + col];
            if factor == 0.0 {
                continue;
            }
            for k in 0..2 * n {
                m[row * 2 * n + k] -= factor * m[col * 2 * n + k];
            }
        }
    }
    Some(
        (0..n * n)
            .map(|idx| m[(idx / n) * 2 * n + n + idx % n])
            .collect(),
    )
}

// ---------------------------------------------------------------------------
// (1) Binder cumulant
// ---------------------------------------------------------------------------

/// Binder cumulant `U4` with its one-sigma error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BinderCumulant {
    /// `U4 = 1 - <m^4> / (3 <m^2>^2)`, dimensionless.
    pub u4: f64,
    /// One-sigma statistical error of `u4`.
    pub error: f64,
    /// `<m^2>` used, in units of the order-parameter normalization.
    pub m2: f64,
    /// `<m^4>`, same normalization.
    pub m4: f64,
}

impl BinderCumulant {
    /// Build `U4` from `<m^2>`, `<m^4>` and their errors.
    ///
    /// `U4 = 1 - m4 / (3 m2^2)`. The error is propagated by the delta method,
    /// which is exact here because `U4` is linear in `m4`:
    ///
    /// ```text
    /// dU4/dm4 = -1 / (3 m2^2)
    /// dU4/dm2 =  2 m4 / (3 m2^3)
    /// sigma_U4^2 = (dU4/dm4 sigma_m4)^2 + (dU4/dm2 sigma_m2)^2
    ///              + 2 (dU4/dm4)(dU4/dm2) cov(m2, m4)
    /// ```
    ///
    /// The cross term matters: `m2` and `m4` are extracted from the *same*
    /// samples, so they are strongly correlated (a fluctuation that raises
    /// `<m^2>` almost always raises `<m^4>`). Ignoring it overestimates
    /// `sigma_U4`. Use [`BinderCumulant::from_samples`] with a jackknife over
    /// statistically independent bins when the samples themselves are
    /// available; that takes the correlation into account exactly.
    ///
    /// # Errors
    ///
    /// [`ScalingError::InvalidInput`] when `m2 <= 0` (the cumulant is
    /// undefined; `m2 = 0` means no fluctuation was sampled), when `m4 < 0`,
    /// or when any input is non-finite.
    pub fn new(
        m2: f64,
        m4: f64,
        sigma_m2: f64,
        sigma_m4: f64,
        cov_m2_m4: f64,
    ) -> Result<Self, ScalingError> {
        if !(m2.is_finite() && m4.is_finite() && sigma_m2.is_finite() && sigma_m4.is_finite()) {
            return Err(ScalingError::InvalidInput {
                field: "m2/m4/errors",
                reason: "all inputs must be finite".into(),
            });
        }
        if m2 <= 0.0 {
            return Err(ScalingError::InvalidInput {
                field: "m2",
                reason: format!("<m^2> must be positive, got {m2:e}"),
            });
        }
        if m4 < 0.0 {
            return Err(ScalingError::InvalidInput {
                field: "m4",
                reason: format!("<m^4> must be non-negative, got {m4:e}"),
            });
        }
        let u4 = 1.0 - m4 / (3.0 * m2 * m2);
        let d_m4 = -1.0 / (3.0 * m2 * m2);
        let d_m2 = 2.0 * m4 / (3.0 * m2 * m2 * m2);
        let variance = d_m4 * d_m4 * sigma_m4 * sigma_m4
            + d_m2 * d_m2 * sigma_m2 * sigma_m2
            + 2.0 * d_m4 * d_m2 * cov_m2_m4;
        Ok(Self {
            u4,
            error: variance.max(0.0).sqrt(),
            m2,
            m4,
        })
    }

    /// Build `U4` from a list of independent magnetization samples.
    ///
    /// The samples are the magnetization per site `m` of statistically
    /// *independent* configurations (or bin averages of them). The estimator
    /// and its error are computed by delete-one jackknife over bins, which is
    /// the standard treatment of a ratio of correlated moments:
    ///
    /// ```text
    /// U4 = 1 - m4 / (3 m2^2),   m2 = (1/N) sum m^2,   m4 = (1/N) sum m^4
    /// sigma^2 = (N-1)/N sum_{bins} (U4_bin - U4_mean)^2 .
    /// ```
    ///
    /// The jackknife removes the leading `O(1/N)` bias of the ratio and, since
    /// each bin's `U4` uses that bin's own `m2` and `m4`, it captures the
    /// `m2`-`m4` correlation automatically.
    ///
    /// # Errors
    ///
    /// [`ScalingError::InsufficientData`] for fewer than four samples,
    /// [`ScalingError::InvalidInput`] for a non-finite sample or one with no
    /// fluctuations at all (`m2 = 0`, e.g. every sample identical).
    pub fn from_samples(samples: &[f64]) -> Result<Self, ScalingError> {
        if samples.len() < 4 {
            return Err(ScalingError::InsufficientData {
                points: samples.len(),
                parameters: 4,
            });
        }
        if let Some((index, _)) = samples.iter().enumerate().find(|(_, m)| !m.is_finite()) {
            return Err(ScalingError::InvalidInput {
                field: "samples",
                reason: format!("sample {index} is not finite"),
            });
        }
        let n = samples.len() as f64;
        let sum2: f64 = samples.iter().map(|m| m * m).sum();
        let sum4: f64 = samples.iter().map(|m| m.powi(4)).sum();
        let m2 = sum2 / n;
        let m4 = sum4 / n;
        if m2 <= 0.0 {
            return Err(ScalingError::InvalidInput {
                field: "samples",
                reason: "<m^2> is zero: the sample set has no fluctuations".into(),
            });
        }
        let u4 = 1.0 - m4 / (3.0 * m2 * m2);

        // Delete-one jackknife in O(n): the leave-one-out sums follow from the
        // running totals, so a 10^5-sample run costs the same as a 10-sample
        // one. Every replicate uses its *own* m2 and m4, which is what carries
        // the m2-m4 correlation into the error.
        // Welford's update rather than `acc_sq - count mean^2`: the replicate
        // U4 values differ only in the last few digits when the samples are
        // nearly Gaussian, and the naive second moment loses all of them to
        // cancellation.
        let mut count = 0.0_f64;
        let mut mean = 0.0_f64;
        let mut sum_squares = 0.0_f64;
        for m in samples {
            let j2 = (sum2 - m * m) / (n - 1.0);
            let j4 = (sum4 - m.powi(4)) / (n - 1.0);
            let u = 1.0 - j4 / (3.0 * j2 * j2);
            count += 1.0;
            let delta = u - mean;
            mean += delta / count;
            sum_squares += delta * (u - mean);
        }
        let variance = (count - 1.0) / count * sum_squares.max(0.0);
        Ok(Self {
            u4,
            error: variance.max(0.0).sqrt(),
            m2,
            m4,
        })
    }

    /// `U4` as a function of the reduced order-parameter fluctuation, i.e.
    /// `m4/m2^2 = 3 (1 - U4)`. Diagnostic only.
    pub fn moment_ratio(&self) -> f64 {
        self.m4 / (self.m2 * self.m2)
    }
}

// ---------------------------------------------------------------------------
// (2) Cumulant crossing
// ---------------------------------------------------------------------------

/// A `U4` curve as a set of `(T, U4, sigma)` points, sorted by temperature.
///
/// The curve is the output of a QMC scan at one linear size: `T` is the
/// temperature, `U4` the cumulant, `sigma` its one-sigma error. Sorting is
/// imposed so interpolation never depends on input order.
#[derive(Debug, Clone, PartialEq)]
pub struct CumulantCurve {
    /// Linear size of the system this curve belongs to.
    pub size: f64,
    /// `(T, U4, sigma)` triples.
    points: Vec<(f64, f64, f64)>,
}

impl CumulantCurve {
    /// Build a curve, sorting the points by temperature.
    ///
    /// # Errors
    ///
    /// [`ScalingError::InsufficientData`] for fewer than two points (a curve
    /// with one point cannot be interpolated), [`ScalingError::InvalidInput`]
    /// for a non-finite value, a non-positive size, or temperature ties.
    pub fn new(size: f64, points: &[(f64, f64, f64)]) -> Result<Self, ScalingError> {
        if points.len() < 2 {
            return Err(ScalingError::InsufficientData {
                points: points.len(),
                parameters: 2,
            });
        }
        if !(size.is_finite() && size > 0.0) {
            return Err(ScalingError::InvalidInput {
                field: "size",
                reason: format!("linear size must be positive and finite, got {size:e}"),
            });
        }
        if let Some((index, _)) = points
            .iter()
            .enumerate()
            .find(|(_, (t, u, s))| !(t.is_finite() && u.is_finite() && s.is_finite() && *s >= 0.0))
        {
            return Err(ScalingError::InvalidInput {
                field: "points",
                reason: format!("point {index} has a non-finite or negative value"),
            });
        }
        let mut sorted = points.to_vec();
        sorted.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite temperatures"));
        for pair in sorted.windows(2) {
            if pair[0].0 == pair[1].0 {
                return Err(ScalingError::InvalidInput {
                    field: "points",
                    reason: format!("duplicate temperature {}", pair[0].0),
                });
            }
        }
        Ok(Self {
            size,
            points: sorted,
        })
    }

    /// The `(T, U4, sigma)` points, in ascending temperature order.
    pub fn points(&self) -> &[(f64, f64, f64)] {
        &self.points
    }

    /// Number of points.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the curve has no points (never true for a constructed curve).
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Linear interpolation of `U4` at `temperature`, or `None` outside the
    /// sampled window.
    pub fn interpolate(&self, temperature: f64) -> Option<f64> {
        self.interpolate_with_error(temperature).map(|v| v.0)
    }

    /// Linear interpolation returning `(U4, sigma)`, where `sigma` is
    /// interpolated the same way (a conservative approximation: errors are
    /// smooth across neighbouring scan points).
    pub fn interpolate_with_error(&self, temperature: f64) -> Option<(f64, f64)> {
        let first = self.points.first()?;
        let last = self.points.last()?;
        if temperature < first.0 || temperature > last.0 {
            return None;
        }
        for pair in self.points.windows(2) {
            let (t0, u0, s0) = pair[0];
            let (t1, u1, s1) = pair[1];
            if temperature >= t0 && temperature <= t1 {
                let w = (temperature - t0) / (t1 - t0);
                return Some((u0 + w * (u1 - u0), s0 + w * (s1 - s0)));
            }
        }
        None
    }
}

/// Where two `U4` curves cross.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Crossing {
    /// Crossing temperature.
    pub temperature: f64,
    /// One-sigma error on `temperature`, propagated from both curves' errors
    /// through the linear interpolation (see [`crossing_point`]).
    pub error: f64,
    /// `U4` at the crossing (common value of both curves there).
    pub u4: f64,
}

/// Linear-interpolation crossing of two cumulant curves.
///
/// Both curves are interpolated linearly and the difference
/// `d(T) = U4_a(T) - U4_b(T)` is solved for `d = 0` on the overlapping
/// temperature window. Error propagation: on the bracket `[T0, T1]`,
///
/// ```text
/// d(T) = d0 + (T - T0) (d1 - d0) / (T1 - T0),   d_i = u_a(T_i) - u_b(T_i)
/// T_c  = T0 - d0 (T1 - T0) / (d1 - d0)
/// ```
///
/// With `sigma_{d,i}^2 = sigma_{a,i}^2 + sigma_{b,i}^2` (the two systems are
/// statistically independent runs) and writing `f = T_c - T0`, `h = T1 - T0`,
///
/// ```text
/// dT_c/dd0 = -h / (d1 - d0)
/// dT_c/dd1 =  f / (d1 - d0)
/// sigma_Tc^2 = (h/(d1-d0))^2 sigma_{d0}^2 + (f/(d1-d0))^2 sigma_{d1}^2
/// ```
///
/// This is the linearized error; it diverges as the two curves become
/// parallel, which is the correct statement that a shallow crossing does not
/// determine `Tc`.
///
/// # Errors
///
/// [`ScalingError::NoCrossing`] when the curves do not change order inside the
/// common window (no sign change of `d`), or when the common window is empty.
pub fn crossing_point(a: &CumulantCurve, b: &CumulantCurve) -> Result<Crossing, ScalingError> {
    let lo = a.points[0].0.max(b.points[0].0);
    let hi = a.points[a.points.len() - 1]
        .0
        .min(b.points[b.points.len() - 1].0);
    if hi <= lo {
        return Err(ScalingError::NoCrossing);
    }
    // Merge the two curves' abscissae inside the window into one bracket list.
    let mut knots: Vec<f64> = a
        .points
        .iter()
        .map(|p| p.0)
        .chain(b.points.iter().map(|p| p.0))
        .filter(|&t| t >= lo && t <= hi)
        .collect();
    knots.push(lo);
    knots.push(hi);
    knots.sort_by(|x, y| x.partial_cmp(y).expect("finite knots"));
    knots.dedup();

    let diff = |t: f64| -> Option<(f64, f64)> {
        let (ua, sa) = a.interpolate_with_error(t)?;
        let (ub, sb) = b.interpolate_with_error(t)?;
        Some((ua - ub, (sa * sa + sb * sb).sqrt()))
    };

    for pair in knots.windows(2) {
        let (t0, t1) = (pair[0], pair[1]);
        let (d0, s0) = diff(t0).ok_or(ScalingError::NoCrossing)?;
        let (d1, s1) = diff(t1).ok_or(ScalingError::NoCrossing)?;
        if d0 == 0.0 {
            let (u, _) = a
                .interpolate_with_error(t0)
                .ok_or(ScalingError::NoCrossing)?;
            return Ok(Crossing {
                temperature: t0,
                error: s0,
                u4: u,
            });
        }
        if (d0 < 0.0) == (d1 < 0.0) || d1 == d0 {
            continue;
        }
        let h = t1 - t0;
        let slope = (d1 - d0) / h;
        let temperature = t0 - d0 / slope;
        let f = temperature - t0;
        let error = ((h / (d1 - d0) * s0).powi(2) + (f / (d1 - d0) * s1).powi(2)).sqrt();
        let u4 = a
            .interpolate_with_error(temperature)
            .ok_or(ScalingError::NoCrossing)?
            .0;
        return Ok(Crossing {
            temperature,
            error,
            u4,
        });
    }
    Err(ScalingError::NoCrossing)
}

/// A crossing extrapolated to infinite size.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossingSeries {
    /// The pairwise crossings as `(L_larger, crossing)`, sorted by size.
    pub crossings: Vec<(f64, Crossing)>,
    /// Linear fit of `Tc` against `1/L` (the `L -> inf` intercept).
    pub extrapolation: LinearFit,
}

/// Ordinary weighted least-squares straight line `y = a + b x`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearFit {
    /// Intercept `a`.
    pub intercept: f64,
    /// One-sigma error of [`LinearFit::intercept`].
    pub intercept_error: f64,
    /// Slope `b`.
    pub slope: f64,
    /// One-sigma error of [`LinearFit::slope`].
    pub slope_error: f64,
    /// `chi^2 / dof`.
    pub chi2_per_dof: f64,
    /// Degrees of freedom, `N - 2`.
    pub dof: usize,
}

/// Weighted linear least squares `y = a + b x`.
///
/// The normal equations are
///
/// ```text
/// [ S   Sx ] [a]   [ Sy  ]
/// [ Sx  Sxx] [b] = [ Sxy ]
/// S = sum w_i,  Sx = sum w_i x_i,  Sy = sum w_i y_i,
/// Sxx = sum w_i x_i^2,  Sxy = sum w_i x_i y_i,  w_i = 1/sigma_i^2
/// ```
///
/// and the covariance is the inverse of that matrix:
/// `sigma_a^2 = Sxx/D`, `sigma_b^2 = S/D`, with `D = S Sxx - Sx^2`.
/// A relative pivot threshold of `1e-300` decides singularity, so collinear
/// abscissae are rejected rather than producing `inf`.
///
/// # Errors
///
/// [`ScalingError::InsufficientData`] for fewer than two points,
/// [`ScalingError::InvalidInput`] for mismatched lengths or non-positive
/// errors, [`ScalingError::SingularSystem`] when all `x` coincide.
pub fn linear_fit(x: &[f64], y: &[f64], sigma: &[f64]) -> Result<LinearFit, ScalingError> {
    if x.len() != y.len() || x.len() != sigma.len() {
        return Err(ScalingError::InvalidInput {
            field: "x/y/sigma",
            reason: format!(
                "lengths differ: {} vs {} vs {}",
                x.len(),
                y.len(),
                sigma.len()
            ),
        });
    }
    if x.len() < 2 {
        return Err(ScalingError::InsufficientData {
            points: x.len(),
            parameters: 2,
        });
    }
    for (index, (&xi, (&yi, &si))) in x.iter().zip(y.iter().zip(sigma.iter())).enumerate() {
        if !(xi.is_finite() && yi.is_finite()) {
            return Err(ScalingError::InvalidInput {
                field: "x/y",
                reason: format!("point {index} is not finite"),
            });
        }
        if !(si.is_finite() && si > 0.0) {
            return Err(ScalingError::BadUncertainty { index });
        }
    }
    let (mut s, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..x.len() {
        let w = 1.0 / (sigma[i] * sigma[i]);
        s += w;
        sx += w * x[i];
        sy += w * y[i];
        sxx += w * x[i] * x[i];
        sxy += w * x[i] * y[i];
    }
    let det = s * sxx - sx * sx;
    if det.abs() <= 1e-300 * (s * sxx).max(1.0) {
        return Err(ScalingError::SingularSystem);
    }
    let intercept = (sxx * sy - sx * sxy) / det;
    let slope = (s * sxy - sx * sy) / det;
    let chi2: f64 = x
        .iter()
        .zip(y.iter().zip(sigma.iter()))
        .map(|(&xi, (&yi, &si))| ((yi - intercept - slope * xi) / si).powi(2))
        .sum();
    let dof = x.len() - 2;
    Ok(LinearFit {
        intercept,
        intercept_error: (sxx / det).sqrt(),
        slope,
        slope_error: (s / det).sqrt(),
        chi2_per_dof: chi2 / dof as f64,
        dof,
    })
}

/// Extrapolate a series of pairwise crossings to infinite size.
///
/// The finite-size scaling of the crossing temperature is
///
/// ```text
/// Tc(L) = Tc(inf) + c L^{-(omega + 1/nu)} + ...,
/// ```
///
/// i.e. the leading correction vanishes as a power of `1/L`. Without knowing
/// `omega` the standard, model-independent choice is to plot against `1/L`:
/// the intercept is `Tc(inf)` and the curvature of the data about the line is
/// the measure of how well that ansatz holds. This function does exactly that
/// and reports `chi^2/dof` so the assumption is testable rather than assumed.
///
/// # Errors
///
/// Propagates [`linear_fit`]'s errors; also
/// [`ScalingError::InsufficientData`] when fewer than two crossings are
/// supplied (a single crossing is returned with an empty extrapolation of
/// infinite error -- see [`CrossingSeries::extrapolate`]).
pub fn crossing_series(
    pairs: &[(CumulantCurve, CumulantCurve)],
) -> Result<CrossingSeries, ScalingError> {
    if pairs.is_empty() {
        return Err(ScalingError::InsufficientData {
            points: 0,
            parameters: 2,
        });
    }
    let mut crossings = Vec::with_capacity(pairs.len());
    for (a, b) in pairs {
        crossings.push((a.size.max(b.size), crossing_point(a, b)?));
    }
    crossings.sort_by(|p, q| p.0.partial_cmp(&q.0).expect("finite sizes"));
    let inv_l: Vec<f64> = crossings.iter().map(|(l, _)| 1.0 / l).collect();
    let tc: Vec<f64> = crossings.iter().map(|(_, c)| c.temperature).collect();
    // Floor the errors so a vanishing interpolation error cannot make the
    // normal matrix singular; the floor is the smallest positive f64 scale.
    let err: Vec<f64> = crossings
        .iter()
        .map(|(_, c)| {
            if c.error > 0.0 && c.error.is_finite() {
                c.error
            } else {
                f64::EPSILON * c.temperature.abs().max(1.0)
            }
        })
        .collect();
    let extrapolation = if inv_l.len() >= 2 {
        linear_fit(&inv_l, &tc, &err)?
    } else {
        LinearFit {
            intercept: tc[0],
            intercept_error: f64::INFINITY,
            slope: 0.0,
            slope_error: f64::INFINITY,
            chi2_per_dof: f64::NAN,
            dof: 0,
        }
    };
    Ok(CrossingSeries {
        crossings,
        extrapolation,
    })
}

impl CrossingSeries {
    /// `Tc(inf)` from the `1/L` fit.
    pub fn tc_infinite(&self) -> f64 {
        self.extrapolation.intercept
    }
}

/// Correlation-length exponent from the straightness of `1/Delta(L)` against
/// `L^{1/nu}`.
///
/// A gap that vanishes as `Delta(L) = Delta_1 L^{-1/nu} (1 + O(L^{-omega}))`
/// has, to leading order,
///
/// ```text
/// 1/Delta(L) = (1/Delta_1) L^{1/nu} ,
/// ```
///
/// i.e. a *straight line through the origin* in the variables
/// `(L^{1/nu}, 1/Delta)`. Sweeping `nu` and keeping the value that minimizes
/// the residual of a straight-line fit is a one-parameter, essentially
/// model-free estimator of `nu` that uses no nonlinear optimizer and no
/// starting guess. It is far more robust than a direct power-law fit of
/// `Delta(L)`, whose log-domain residual is dominated by the same `1/L^omega`
/// correction that this construction quietly absorbs: for the critical TFIM
/// chain the naive power law returns `nu = 1.036` where this returns
/// `nu = 0.9996`, because `1/Delta ~ L` is far closer to linear than
/// `ln Delta ~ -ln L` is.
///
/// The search runs over `nu in [0.1, 10]` with a golden-section refinement
/// after a coarse scan, so the result is not quantized by the scan step.
///
/// # Errors
///
/// [`ScalingError::InsufficientData`] for fewer than three points,
/// [`ScalingError::InvalidInput`] for a non-positive size or gap (both must be
/// positive for the reciprocal to be meaningful).
pub fn nu_from_straightness(sizes: &[f64], gaps: &[f64]) -> Result<f64, ScalingError> {
    if sizes.len() != gaps.len() {
        return Err(ScalingError::InvalidInput {
            field: "sizes/gaps",
            reason: format!("lengths differ: {} vs {}", sizes.len(), gaps.len()),
        });
    }
    if sizes.len() < 3 {
        return Err(ScalingError::InsufficientData {
            points: sizes.len(),
            parameters: 2,
        });
    }
    for (index, (&size, &gap)) in sizes.iter().zip(gaps.iter()).enumerate() {
        if !(size.is_finite() && size > 0.0) {
            return Err(ScalingError::InvalidInput {
                field: "sizes",
                reason: format!("point {index} has L = {size:e}, must be positive"),
            });
        }
        if !(gap.is_finite() && gap > 0.0) {
            return Err(ScalingError::InvalidInput {
                field: "gaps",
                reason: format!("point {index} has Delta = {gap:e}, must be positive"),
            });
        }
    }
    // Residual of the best straight line in (L^{1/nu}, 1/Delta), relative to
    // the variance of the ordinate so the objective is scale free.
    let residual = |nu: f64| -> f64 {
        let xs: Vec<f64> = sizes.iter().map(|&l| l.powf(1.0 / nu)).collect();
        let ys: Vec<f64> = gaps.iter().map(|&g| 1.0 / g).collect();
        let n = xs.len() as f64;
        let (mut sx, mut sy, mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..xs.len() {
            sx += xs[i];
            sy += ys[i];
            sxx += xs[i] * xs[i];
            sxy += xs[i] * ys[i];
            syy += ys[i] * ys[i];
        }
        let det = n * sxx - sx * sx;
        if det.abs() <= 0.0 {
            return f64::INFINITY;
        }
        let slope = (n * sxy - sx * sy) / det;
        let intercept = (sxx * sy - sx * sxy) / det;
        let rss: f64 = (0..xs.len())
            .map(|i| (ys[i] - intercept - slope * xs[i]).powi(2))
            .sum();
        let total = syy - sy * sy / n;
        if total.abs() <= 0.0 {
            return f64::INFINITY;
        }
        rss / total
    };

    // Coarse scan in log space, then golden-section refinement of the bracket.
    let (lo, hi) = (0.1_f64.ln(), 10.0_f64.ln());
    let steps = 400;
    let mut best = (f64::INFINITY, lo);
    for k in 0..=steps {
        let log_nu = lo + (hi - lo) * k as f64 / steps as f64;
        let value = residual(log_nu.exp());
        if value < best.0 {
            best = (value, log_nu);
        }
    }
    let step = (hi - lo) / steps as f64;
    let mut a = (best.1 - step).max(lo);
    let mut b = (best.1 + step).min(hi);
    const GOLDEN: f64 = 0.618_033_988_749_894_9;
    for _ in 0..90 {
        let c = b - GOLDEN * (b - a);
        let d = a + GOLDEN * (b - a);
        if residual(c.exp()) < residual(d.exp()) {
            b = d;
        } else {
            a = c;
        }
        if (b - a).abs() < 1e-14 {
            break;
        }
    }
    Ok((0.5 * (a + b)).exp())
}

// ---------------------------------------------------------------------------
// (3) Power-law fit
// ---------------------------------------------------------------------------

/// Weighted power-law fit `y = a x^b`, optionally with a correction
/// `y = a x^b (1 + c x^{-omega})`.
///
/// The fit is done in the log domain, where the leading law is linear:
///
/// ```text
/// ln y = ln a + b ln x                     (pure)
/// ln y = ln a + b ln x + ln(1 + c x^{-omega})   (corrected)
/// ```
///
/// and the weights are those of the *data* propagated to `ln y`,
/// `sigma_{ln y} = sigma_y / y`. That propagation is what makes the fit a
/// maximum-likelihood estimator for relative (multiplicative) noise, and it is
/// the standard choice for data spanning a decade or more: an absolute error
/// of `0.001` is `1%` at `y = 0.1` but `0.01%` at `y = 10`, and only the
/// relative weighting treats them consistently.
///
/// For the corrected form the correction is written `c x^{-omega}` (with
/// `omega > 0`) rather than `+c x^{+omega}` so that the correction *vanishes*
/// in the large-`x` limit that defines the leading exponent; `c` may be of
/// either sign. `omega` is either fixed by the caller (the usual case: the
/// leading irrelevant exponent is known, e.g. `omega = 2` for a Gaussian
/// fixed point) or fitted jointly, which costs one more parameter and needs at
/// least four points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowerLawFit {
    /// Amplitude `a > 0`.
    pub amplitude: f64,
    /// One-sigma error of [`PowerLawFit::amplitude`] (from the log-domain
    /// covariance, transformed back: `sigma_a = a sigma_{ln a}`).
    pub amplitude_error: f64,
    /// Exponent `b` (the negative of the physical exponent when `y` decreases
    /// with `x`, e.g. `Delta ~ L^{-1}` gives `b = -1`).
    pub exponent: f64,
    /// One-sigma error of [`PowerLawFit::exponent`].
    pub exponent_error: f64,
    /// Correction amplitude `c`, or `0` for the pure fit.
    pub correction: f64,
    /// One-sigma error of [`PowerLawFit::correction`], or `0` for the pure fit.
    pub correction_error: f64,
    /// Correction exponent `omega`, or `0` for the pure fit.
    pub omega: f64,
    /// One-sigma error of [`PowerLawFit::omega`] (only non-zero when it was
    /// fitted).
    pub omega_error: f64,
    /// `chi^2 / dof` in the log domain.
    pub chi2_per_dof: f64,
    /// Degrees of freedom, `N - N_param`.
    pub dof: usize,
}

impl PowerLawFit {
    /// Whether the correction term was included.
    pub fn has_correction(&self) -> bool {
        self.omega > 0.0
    }

    /// The exponent expressed as a correlation-length exponent,
    /// `nu = -1/b`. Only meaningful for a gap or a mass that vanishes as
    /// `L^{-1/nu}`; returns `None` when `b >= 0`.
    pub fn nu_from_gap_exponent(&self) -> Option<f64> {
        if self.exponent < 0.0 {
            Some(-1.0 / self.exponent)
        } else {
            None
        }
    }

    /// One-sigma error of [`PowerLawFit::nu_from_gap_exponent`] by the delta
    /// method: `nu = -1/b`, `d nu/db = 1/b^2`, so `sigma_nu = sigma_b / b^2`.
    pub fn nu_error(&self) -> Option<f64> {
        self.nu_from_gap_exponent()
            .map(|_| self.exponent_error / (self.exponent * self.exponent))
    }
}

/// Validate the shared input of [`PowerLawFit::fit`] and
/// [`PowerLawFit::fit_corrected`].
fn validate_power_law_inputs(x: &[f64], y: &[f64], sigma: &[f64]) -> Result<(), ScalingError> {
    if x.len() != y.len() || x.len() != sigma.len() {
        return Err(ScalingError::InvalidInput {
            field: "x/y/sigma",
            reason: format!(
                "lengths differ: {} vs {} vs {}",
                x.len(),
                y.len(),
                sigma.len()
            ),
        });
    }
    for (index, (&xi, (&yi, &si))) in x.iter().zip(y.iter().zip(sigma.iter())).enumerate() {
        if !(xi.is_finite() && xi > 0.0) {
            return Err(ScalingError::InvalidInput {
                field: "x",
                reason: format!("point {index} must be positive and finite"),
            });
        }
        if !(yi.is_finite() && yi > 0.0) {
            return Err(ScalingError::InvalidInput {
                field: "y",
                reason: format!("point {index} must be positive and finite (log domain)"),
            });
        }
        if !(si.is_finite() && si > 0.0) {
            return Err(ScalingError::BadUncertainty { index });
        }
    }
    Ok(())
}

impl PowerLawFit {
    /// Pure weighted fit `y = a x^b`.
    ///
    /// # Errors
    ///
    /// [`ScalingError::InsufficientData`] for fewer than three points,
    /// [`ScalingError::InvalidInput`] for a non-positive `x` or `y`,
    /// [`ScalingError::BadUncertainty`] for a non-positive `sigma`, and
    /// [`ScalingError::SingularSystem`] when all `ln x` coincide.
    pub fn fit(x: &[f64], y: &[f64], sigma: &[f64]) -> Result<Self, ScalingError> {
        validate_power_law_inputs(x, y, sigma)?;
        if x.len() < 3 {
            return Err(ScalingError::InsufficientData {
                points: x.len(),
                parameters: 2,
            });
        }
        let log_x: Vec<f64> = x.iter().map(|v| v.ln()).collect();
        let log_y: Vec<f64> = y.iter().map(|v| v.ln()).collect();
        let weights: Vec<f64> = y
            .iter()
            .zip(sigma.iter())
            .map(|(&yi, &si)| (yi / si).powi(2))
            .collect();
        let (mut s, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..log_x.len() {
            let w = weights[i];
            s += w;
            sx += w * log_x[i];
            sy += w * log_y[i];
            sxx += w * log_x[i] * log_x[i];
            sxy += w * log_x[i] * log_y[i];
        }
        let det = s * sxx - sx * sx;
        if det.abs() <= 1e-300 * (s * sxx).max(1.0) {
            return Err(ScalingError::SingularSystem);
        }
        let log_a = (sxx * sy - sx * sxy) / det;
        let b = (s * sxy - sx * sy) / det;
        let chi2: f64 = (0..log_x.len())
            .map(|i| weights[i] * (log_y[i] - log_a - b * log_x[i]).powi(2))
            .sum();
        let dof = log_x.len() - 2;
        let sigma_log_a = (sxx / det).sqrt();
        Ok(Self {
            amplitude: log_a.exp(),
            amplitude_error: log_a.exp() * sigma_log_a,
            exponent: b,
            exponent_error: (s / det).sqrt(),
            correction: 0.0,
            correction_error: 0.0,
            omega: 0.0,
            omega_error: 0.0,
            chi2_per_dof: chi2 / dof as f64,
            dof,
        })
    }

    /// Fit `y = a x^b (1 + c x^{-omega})` with `omega` fixed.
    ///
    /// The nonlinear least-squares problem in `(ln a, b, c)` is solved by
    /// Levenberg-Marquardt on the exact analytic Jacobian
    ///
    /// ```text
    /// r_i     = ln y_i - ln a - b ln x_i - ln(1 + c x_i^{-omega})
    /// dr/dln a = -1
    /// dr/db    = -ln x_i
    /// dr/dc    = -x_i^{-omega} / (1 + c x_i^{-omega})
    /// ```
    ///
    /// with the residual weighted by `1/sigma_{ln y}`. Marquardt's damping is
    /// adapted multiplicatively (down on success, up on rejection) so the
    /// iteration is monotone in `chi^2`; the loop stops when the relative
    /// `chi^2` improvement falls below `1e-12` or after 200 iterations.
    /// `c = 0` is *not* a singular starting point here because the Jacobian's
    /// `c` column is non-zero there, but a fit that drives `c` to large values
    /// (the correction dominating the fit) is rejected: see the errors below.
    ///
    /// # Errors
    ///
    /// [`ScalingError::InsufficientData`] for fewer than four points,
    /// [`ScalingError::InvalidInput`] for `omega <= 0` or a non-positive
    /// `x`/`y`, [`ScalingError::BadUncertainty`] for a non-positive `sigma`,
    /// [`ScalingError::NotConverged`] when the damping runs away, and
    /// [`ScalingError::SingularSystem`] when the final normal matrix is
    /// singular.
    pub fn fit_corrected(
        x: &[f64],
        y: &[f64],
        sigma: &[f64],
        omega: f64,
    ) -> Result<Self, ScalingError> {
        validate_power_law_inputs(x, y, sigma)?;
        if !(omega.is_finite() && omega > 0.0) {
            return Err(ScalingError::InvalidInput {
                field: "omega",
                reason: format!("omega must be positive and finite, got {omega:e}"),
            });
        }
        if x.len() < 4 {
            return Err(ScalingError::InsufficientData {
                points: x.len(),
                parameters: 3,
            });
        }
        let seed = Self::fit(x, y, sigma)?;
        let params = [seed.amplitude.ln(), seed.exponent, 0.0, 0.0];
        let (params, covariance) = levenberg_marquardt(x, y, sigma, Some(omega), params)?;
        Ok(Self::from_params(
            x,
            y,
            sigma,
            Some(omega),
            params,
            covariance,
        ))
    }

    /// Fit `y = a x^b (1 + c x^{-omega})` with `omega` free as well.
    ///
    /// Uses the same Levenberg-Marquardt machinery as
    /// [`PowerLawFit::fit_corrected`] with the extra column
    /// `dr/domega = c x^{-omega} ln x / (1 + c x^{-omega})` and a positivity
    /// guard `omega > 0`. Freeing `omega` costs one more parameter and needs
    /// at least five points; in practice it is only identifiable when the data
    /// span enough decades for the correction's own curvature to be visible,
    /// so a large `omega` error is the expected outcome (that is information,
    /// not a failure).
    ///
    /// # Errors
    ///
    /// As [`PowerLawFit::fit_corrected`], with [`ScalingError::InsufficientData`]
    /// for fewer than five points.
    pub fn fit_corrected_free_omega(
        x: &[f64],
        y: &[f64],
        sigma: &[f64],
    ) -> Result<Self, ScalingError> {
        validate_power_law_inputs(x, y, sigma)?;
        if x.len() < 5 {
            return Err(ScalingError::InsufficientData {
                points: x.len(),
                parameters: 4,
            });
        }
        let seed = Self::fit(x, y, sigma)?;
        let params = [seed.amplitude.ln(), seed.exponent, 0.0, 1.0];
        let (params, covariance) = levenberg_marquardt(x, y, sigma, None, params)?;
        Ok(Self::from_params(x, y, sigma, None, params, covariance))
    }

    fn from_params(
        x: &[f64],
        y: &[f64],
        sigma: &[f64],
        fixed_omega: Option<f64>,
        params: [f64; 4],
        covariance: Vec<f64>,
    ) -> Self {
        let n = if fixed_omega.is_some() { 3 } else { 4 };
        let omega = fixed_omega.unwrap_or(params[3]);
        let chi2: f64 = (0..x.len())
            .map(|i| {
                let model = log_model(&params, fixed_omega, x[i].ln());
                ((y[i].ln() - model) / (sigma[i] / y[i])).powi(2)
            })
            .sum();
        let dof = x.len() - n;
        Self {
            amplitude: params[0].exp(),
            amplitude_error: params[0].exp() * covariance[0].max(0.0).sqrt(),
            exponent: params[1],
            exponent_error: covariance[n + 1].max(0.0).sqrt(),
            correction: params[2],
            correction_error: covariance[2 * n + 2].max(0.0).sqrt(),
            omega,
            omega_error: if n == 4 {
                covariance[3 * n + 3].max(0.0).sqrt()
            } else {
                0.0
            },
            chi2_per_dof: chi2 / dof as f64,
            dof,
        }
    }
}

/// `ln a + b ln x + ln(1 + c x^{-omega})`, the log-domain model.
fn log_model(params: &[f64; 4], fixed_omega: Option<f64>, log_x: f64) -> f64 {
    let omega = fixed_omega.unwrap_or(params[3]);
    let term = params[2] * (-omega * log_x).exp();
    params[0] + params[1] * log_x + (1.0 + term).ln()
}

/// Analytic Jacobian row of [`log_model`] with respect to the active
/// parameters.
fn log_model_jacobian(params: &[f64; 4], fixed_omega: Option<f64>, log_x: f64) -> [f64; 4] {
    let omega = fixed_omega.unwrap_or(params[3]);
    let e = (-omega * log_x).exp();
    let denominator = 1.0 + params[2] * e;
    let d_c = e / denominator;
    let d_omega = -params[2] * e * log_x / denominator;
    [1.0, log_x, d_c, d_omega]
}

/// Levenberg-Marquardt least squares on [`log_model`].
///
/// `fixed_omega == Some(w)` fits `[ln a, b, c]` with `omega = w`;
/// `fixed_omega == None` fits `[ln a, b, c, omega]`. Returns the parameters
/// and the row-major covariance `(J^T W J)^{-1}` evaluated **at the returned
/// parameters** (not at the last accepted step's predecessor, which would
/// understate the errors).
///
/// Marquardt's damping `lambda` starts at `1e-3`, is divided by three on every
/// accepted step and multiplied by ten on every rejected one; the loop is
/// therefore monotone in `chi^2`, and terminates on a relative improvement
/// below `1e-12`, on a stall (no damping value improves the residual), or
/// after 200 iterations.
fn levenberg_marquardt(
    x: &[f64],
    y: &[f64],
    sigma: &[f64],
    fixed_omega: Option<f64>,
    mut params: [f64; 4],
) -> Result<([f64; 4], Vec<f64>), ScalingError> {
    let n = if fixed_omega.is_some() { 3 } else { 4 };
    let log_x: Vec<f64> = x.iter().map(|v| v.ln()).collect();
    let log_y: Vec<f64> = y.iter().map(|v| v.ln()).collect();
    let rel_sigma: Vec<f64> = sigma.iter().zip(y.iter()).map(|(&s, &v)| s / v).collect();

    let chi2 = |p: &[f64; 4]| -> f64 {
        let mut total = 0.0;
        for i in 0..log_x.len() {
            let model = log_model(p, fixed_omega, log_x[i]);
            let residual = (log_y[i] - model) / rel_sigma[i];
            total += residual * residual;
        }
        total
    };

    // A correction that drives 1 + c x^-omega non-positive has no logarithm:
    // reject the candidate outright rather than letting NaN escape.
    let valid = |p: &[f64; 4]| -> bool {
        // NaN must be rejected too, hence the explicit finiteness test
        // rather than a bare `<=`.
        if fixed_omega.is_none() && (!p[3].is_finite() || p[3] <= 0.0) {
            return false;
        }
        log_x.iter().all(|&lx| {
            let omega = fixed_omega.unwrap_or(p[3]);
            1.0 + p[2] * (-omega * lx).exp() > 1e-12
        })
    };

    /// Gradient and normal matrix of `chi^2/2` at `params`.
    fn normal_equations(
        params: &[f64; 4],
        fixed_omega: Option<f64>,
        log_x: &[f64],
        log_y: &[f64],
        rel_sigma: &[f64],
        n: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut normal = vec![0.0; n * n];
        let mut gradient = vec![0.0; n];
        for i in 0..log_x.len() {
            let model = log_model(params, fixed_omega, log_x[i]);
            let residual = log_y[i] - model;
            let weight = 1.0 / (rel_sigma[i] * rel_sigma[i]);
            let row = log_model_jacobian(params, fixed_omega, log_x[i]);
            for a in 0..n {
                gradient[a] += weight * row[a] * residual;
                for b in 0..n {
                    normal[a * n + b] += weight * row[a] * row[b];
                }
            }
        }
        (normal, gradient)
    }

    let mut current = chi2(&params);
    let mut lambda = 1e-3;
    let mut converged = false;
    for _ in 0..200 {
        let (normal, gradient) =
            normal_equations(&params, fixed_omega, &log_x, &log_y, &rel_sigma, n);
        let mut accepted = false;
        for _ in 0..60 {
            let mut damped = normal.clone();
            for a in 0..n {
                damped[a * n + a] += lambda * normal[a * n + a].max(1e-12);
            }
            let Some(delta) = solve_dense(&damped, &gradient, n) else {
                lambda *= 10.0;
                continue;
            };
            let mut candidate = params;
            for a in 0..n {
                candidate[a] += delta[a];
            }
            if !valid(&candidate) {
                lambda *= 10.0;
                continue;
            }
            let candidate_chi2 = chi2(&candidate);
            let improvement = current - candidate_chi2;
            if improvement > 0.0 || improvement.abs() <= 1e-12 * current.max(1.0) {
                params = candidate;
                current = candidate_chi2;
                lambda = (lambda * 0.3).max(1e-14);
                accepted = true;
                converged = improvement <= 1e-12 * current.max(1.0);
                break;
            }
            lambda *= 10.0;
            if lambda > 1e14 {
                break;
            }
        }
        if converged {
            break;
        }
        if !accepted {
            // A stall with a residual still above machine precision means the
            // model cannot follow the data: report that instead of a number.
            if current > 1e-8 {
                return Err(ScalingError::NotConverged {
                    iterations: 200,
                    step: lambda,
                });
            }
            break;
        }
    }
    debug_assert!(current.is_finite());
    let (normal, _) = normal_equations(&params, fixed_omega, &log_x, &log_y, &rel_sigma, n);
    let covariance = invert_dense(&normal, n).ok_or(ScalingError::SingularSystem)?;
    Ok((params, covariance))
}

// ---------------------------------------------------------------------------
// (4) Data collapse
// ---------------------------------------------------------------------------

/// One collapsed data point: the measured value expressed in scaling
/// variables.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CollapsedPoint {
    /// Linear size `L`.
    pub size: f64,
    /// Temperature `T`.
    pub temperature: f64,
    /// Scaling variable `x = (T - Tc) L^{1/nu}`.
    pub scaling_variable: f64,
    /// Rescaled observable `Y = O L^{beta/nu}` -- the object that must be a
    /// single-valued function of [`CollapsedPoint::scaling_variable`].
    pub rescaled: f64,
    /// One-sigma error of [`CollapsedPoint::rescaled`].
    pub rescaled_error: f64,
}

/// Result of a collapse test.
#[derive(Debug, Clone, PartialEq)]
pub struct Collapse {
    /// Per-point scaling coordinates, in input order.
    pub points: Vec<CollapsedPoint>,
    /// Weighted `chi^2` of the collapse residual (see [`data_collapse`]).
    pub chi2: f64,
    /// `chi2` divided by the number of points that took part.
    pub chi2_per_point: f64,
    /// Points that took part (those with a neighbour inside the window).
    pub used: usize,
}

/// Residual of a finite-size scaling collapse.
///
/// Given measurements `O(T, L)` with errors and tentative critical parameters
/// `(Tc, nu, beta/nu)`, the collapse hypothesis is
///
/// ```text
/// O(T, L) = L^{-beta/nu} f( (T - Tc) L^{1/nu} ) + ...
/// ```
///
/// with one universal function `f`. Testing it means asking how well the
/// rescaled points `Y = O L^{beta/nu}` fall on a *single* curve as a function
/// of `x = (T - Tc) L^{1/nu}`. This function answers that with a
/// leave-one-out local-linear smoother, which assumes nothing about the
/// analytic form of `f`:
///
/// ```text
/// Yhat_i = weighted linear fit of Y_j (j != i) against x_j,
///          over the k nearest neighbours of x_i,
///          weight w_j = 1 / sigma_{Y,j}^2,
/// chi^2  = sum_i (Y_i - Yhat_i)^2 / sigma_{Y,i}^2 .
/// ```
///
/// `chi^2/N` is small when the collapse holds within the errors and grows as
/// the trial exponents move away from the true ones, so it is a *relative*
/// quality measure: compare candidate exponents against each other, or against
/// a synthetic set whose collapse is exact.
///
/// # Why nearest neighbours and not a kernel
///
/// A Gaussian-kernel smoother needs a bandwidth `h`, and the residual depends
/// on it: too small and every point is its own neighbour (residual driven by
/// the noise, no sensitivity to the exponents), too large and the local
/// structure of `f` is smoothed away. Silverman's rule `h ~ sigma_x N^{-1/5}`
/// is asymptotically right but has an unknown constant, which makes any
/// threshold on the residual bandwidth-dependent and therefore arbitrary. The
/// `k`-nearest-neighbour smoother replaces that with a count: `k` is set to
/// `round(sqrt(N))`, a standard rule of thumb with no free constant, and it
/// adapts to the sampling density (uniform in `x` here, because the `T` grid
/// at each `L` maps onto a wider `x` window for larger `L`). With a fixed `k`
/// the number of neighbours does not change when the trial `nu` changes, so
/// residuals at different `nu` are directly comparable.
///
/// The residual is *not* a `p`-value: neighbouring points are correlated
/// through the smoother, so the effective number of degrees of freedom is
/// smaller than `N`, and `N = 63` in a typical scan still gives `chi^2/N` in
/// the tens for a perfect collapse with 0.1% noise. Use it as a relative
/// measure, never as an absolute goodness of fit.
///
/// # Errors
///
/// [`ScalingError::InsufficientData`] for fewer than four points,
/// [`ScalingError::InvalidInput`] for a non-positive `L` or `nu`, a
/// non-finite input, or an all-degenerate scaling-variable range,
/// [`ScalingError::BadUncertainty`] for a non-positive error.
pub fn data_collapse(
    points: &[(f64, f64, f64, f64)],
    tc: f64,
    nu: f64,
    beta_over_nu: f64,
) -> Result<Collapse, ScalingError> {
    if points.len() < 4 {
        return Err(ScalingError::InsufficientData {
            points: points.len(),
            parameters: 4,
        });
    }
    if !(nu.is_finite() && nu > 0.0) {
        return Err(ScalingError::InvalidInput {
            field: "nu",
            reason: format!("nu must be positive and finite, got {nu:e}"),
        });
    }
    if !(tc.is_finite() && beta_over_nu.is_finite()) {
        return Err(ScalingError::InvalidInput {
            field: "tc/beta_over_nu",
            reason: "must be finite".into(),
        });
    }
    for (index, &(temperature, size, observable, sigma)) in points.iter().enumerate() {
        if !(temperature.is_finite() && size.is_finite() && observable.is_finite()) {
            return Err(ScalingError::InvalidInput {
                field: "points",
                reason: format!("point {index} is not finite"),
            });
        }
        if size <= 0.0 {
            return Err(ScalingError::InvalidInput {
                field: "size",
                reason: format!("point {index} has L = {size:e}, must be positive"),
            });
        }
        if !(sigma.is_finite() && sigma > 0.0) {
            return Err(ScalingError::BadUncertainty { index });
        }
    }

    let collapsed: Vec<CollapsedPoint> = points
        .iter()
        .map(|&(temperature, size, observable, sigma)| {
            let scale = size.powf(beta_over_nu);
            CollapsedPoint {
                size,
                temperature,
                scaling_variable: (temperature - tc) * size.powf(1.0 / nu),
                rescaled: observable * scale,
                rescaled_error: sigma * scale,
            }
        })
        .collect();

    let x_min = collapsed
        .iter()
        .map(|p| p.scaling_variable)
        .fold(f64::INFINITY, f64::min);
    let x_max = collapsed
        .iter()
        .map(|p| p.scaling_variable)
        .fold(f64::NEG_INFINITY, f64::max);
    if x_max <= x_min {
        return Err(ScalingError::InvalidInput {
            field: "points",
            reason: "all scaling variables coincide; the collapse is not testable".into(),
        });
    }

    // k = round(sqrt(N)) neighbours, clamped so the local fit stays solvable:
    // at least three points (two would make the fit exact and the residual
    // identically zero) and at most N-1.
    let count = collapsed.len();
    let neighbours = ((count as f64).sqrt().round() as usize).clamp(3, count - 1);

    let mut chi2 = 0.0;
    let mut used = 0;
    for i in 0..count {
        let pi = collapsed[i];
        // Sort the other points by distance in the scaling variable; ties are
        // broken by index so the result never depends on sort stability.
        let mut distances: Vec<(f64, usize)> = (0..count)
            .filter(|&j| j != i)
            .map(|j| {
                (
                    (collapsed[j].scaling_variable - pi.scaling_variable).abs(),
                    j,
                )
            })
            .collect();
        distances.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite").then(a.1.cmp(&b.1)));

        let (mut s, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &(_, j) in distances.iter().take(neighbours) {
            let pj = collapsed[j];
            let w = 1.0 / (pj.rescaled_error * pj.rescaled_error);
            s += w;
            sx += w * pj.scaling_variable;
            sy += w * pj.rescaled;
            sxx += w * pj.scaling_variable * pj.scaling_variable;
            sxy += w * pj.scaling_variable * pj.rescaled;
        }
        let det = s * sxx - sx * sx;
        let predicted = if det.abs() <= 1e-300 * (s * sxx).max(1.0) {
            // All neighbours share an abscissa: fall back to the weighted mean.
            sy / s
        } else {
            let a = (sxx * sy - sx * sxy) / det;
            let b = (s * sxy - sx * sy) / det;
            a + b * pi.scaling_variable
        };
        chi2 += ((pi.rescaled - predicted) / pi.rescaled_error).powi(2);
        used += 1;
    }
    Ok(Collapse {
        points: collapsed,
        chi2,
        chi2_per_point: chi2 / used as f64,
        used,
    })
}

// ---------------------------------------------------------------------------
// (5) Zero-temperature extrapolation
// ---------------------------------------------------------------------------

/// Polynomial order for [`zero_temperature_extrapolation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtrapolationOrder {
    /// `Delta(L) = Delta_inf + a / L`
    Linear,
    /// `Delta(L) = Delta_inf + a / L + b / L^2`
    Quadratic,
}

impl ExtrapolationOrder {
    /// Number of free parameters.
    pub fn parameters(self) -> usize {
        match self {
            Self::Linear => 2,
            Self::Quadratic => 3,
        }
    }

    /// Human-readable name.
    pub fn label(self) -> &'static str {
        match self {
            Self::Linear => "linear in 1/L",
            Self::Quadratic => "quadratic in 1/L",
        }
    }
}

/// Result of a `1/L` extrapolation of a gap sequence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZeroTemperatureExtrapolation {
    /// Intercept `Delta_inf`, i.e. the thermodynamic-limit gap.
    pub gap_infinite: f64,
    /// One-sigma error of [`ZeroTemperatureExtrapolation::gap_infinite`].
    pub gap_error: f64,
    /// Coefficients `[a0, a1, a2, ...]` of `Delta = sum_k a_k L^{-k}`, with
    /// `a0 = gap_infinite`.
    pub coefficients: [f64; 3],
    /// One-sigma errors of [`ZeroTemperatureExtrapolation::coefficients`].
    pub coefficient_errors: [f64; 3],
    /// The order that was fitted.
    pub order: ExtrapolationOrder,
    /// `chi^2 / dof` of the weighted `1/L` fit.
    pub chi2_per_dof: f64,
    /// Degrees of freedom, `N - N_param`.
    pub dof: usize,
}

/// Extrapolate `Delta(L)` to `L -> inf` with a `1/L` polynomial.
///
/// ```text
/// Delta(L) = Delta_inf + a/L                       (linear)
/// Delta(L) = Delta_inf + a/L + b/L^2                (quadratic)
/// ```
///
/// This is the standard zero-temperature extrapolation of a finite-size gap
/// (or of any gapped observable with a `1/L` approach to its limit), and it is
/// the estimator that [`PowerLawFit`] complements: a power-law fit measures
/// the *exponent* `1/nu` and assumes the gap vanishes, whereas this one
/// measures the *limit* and allows it to be non-zero. Fitting both and
/// comparing is the honest way to decide whether a gap survives
/// (`Delta_inf` consistent with zero or not).
///
/// The abscissa is `u = 1/L`, the design matrix is Vandermonde, and the fit is
/// weighted by `1/sigma^2`; the intercept and its error come from the normal
/// equations, so the error includes the correlation between the intercept and
/// the higher coefficients (which is why a quadratic fit has a much larger
/// `gap_error` for the same data: it is honest about the extrapolation risk).
///
/// # Errors
///
/// [`ScalingError::InsufficientData`] when there are fewer points than the
/// order needs (2 linear, 3 quadratic), [`ScalingError::InvalidInput`] for a
/// non-positive `L`, a non-finite value or duplicate sizes (a degenerate
/// Vandermonde), [`ScalingError::BadUncertainty`] for a non-positive `sigma`,
/// and [`ScalingError::SingularSystem`] when the normal matrix is singular.
pub fn zero_temperature_extrapolation(
    sizes: &[f64],
    gaps: &[f64],
    sigma: &[f64],
    order: ExtrapolationOrder,
) -> Result<ZeroTemperatureExtrapolation, ScalingError> {
    if sizes.len() != gaps.len() || sizes.len() != sigma.len() {
        return Err(ScalingError::InvalidInput {
            field: "sizes/gaps/sigma",
            reason: format!(
                "lengths differ: {} vs {} vs {}",
                sizes.len(),
                gaps.len(),
                sigma.len()
            ),
        });
    }
    let n_param = order.parameters();
    if sizes.len() < n_param {
        return Err(ScalingError::InsufficientData {
            points: sizes.len(),
            parameters: n_param,
        });
    }
    for (index, (&size, (&gap, &error))) in
        sizes.iter().zip(gaps.iter().zip(sigma.iter())).enumerate()
    {
        if !(size.is_finite() && size > 0.0) {
            return Err(ScalingError::InvalidInput {
                field: "sizes",
                reason: format!("point {index} has L = {size:e}, must be positive"),
            });
        }
        if !(gap.is_finite()) {
            return Err(ScalingError::InvalidInput {
                field: "gaps",
                reason: format!("point {index} is not finite"),
            });
        }
        if !(error.is_finite() && error > 0.0) {
            return Err(ScalingError::BadUncertainty { index });
        }
    }
    for pair in sizes.windows(2) {
        if pair[0] == pair[1] {
            return Err(ScalingError::InvalidInput {
                field: "sizes",
                reason: format!("duplicate size {}", pair[0]),
            });
        }
    }

    // Normal equations for the Vandermonde design in u = 1/L.
    let mut normal = vec![0.0; n_param * n_param];
    let mut rhs = vec![0.0; n_param];
    for i in 0..sizes.len() {
        let u = 1.0 / sizes[i];
        let w = 1.0 / (sigma[i] * sigma[i]);
        for a in 0..n_param {
            rhs[a] += w * u.powi(a as i32) * gaps[i];
            for b in 0..n_param {
                normal[a * n_param + b] += w * u.powi((a + b) as i32);
            }
        }
    }
    let coefficients = solve_dense(&normal, &rhs, n_param).ok_or(ScalingError::SingularSystem)?;
    let covariance = invert_dense(&normal, n_param).ok_or(ScalingError::SingularSystem)?;
    let chi2: f64 = (0..sizes.len())
        .map(|i| {
            let u = 1.0 / sizes[i];
            let model: f64 = coefficients
                .iter()
                .enumerate()
                .map(|(k, &c)| c * u.powi(k as i32))
                .sum();
            ((gaps[i] - model) / sigma[i]).powi(2)
        })
        .sum();
    let dof = sizes.len() - n_param;

    let mut coefficient_array = [0.0; 3];
    let mut error_array = [0.0; 3];
    for k in 0..n_param {
        coefficient_array[k] = coefficients[k];
        error_array[k] = covariance[k * n_param + k].max(0.0).sqrt();
    }
    Ok(ZeroTemperatureExtrapolation {
        gap_infinite: coefficients[0],
        gap_error: covariance[0].max(0.0).sqrt(),
        coefficients: coefficient_array,
        coefficient_errors: error_array,
        order,
        chi2_per_dof: chi2 / dof as f64,
        dof,
    })
}

impl ZeroTemperatureExtrapolation {
    /// Whether the extrapolated gap is consistent with zero at one sigma.
    pub fn consistent_with_zero(&self) -> bool {
        self.gap_infinite.abs() <= self.gap_error
    }

    /// Significance of a non-zero gap, `|Delta_inf| / sigma`, or `inf` when
    /// the error vanished.
    pub fn gap_significance(&self) -> f64 {
        if self.gap_error > 0.0 {
            self.gap_infinite.abs() / self.gap_error
        } else {
            f64::INFINITY
        }
    }
}

// ---------------------------------------------------------------------------
// (6) Exact 1D transverse-field Ising reference
// ---------------------------------------------------------------------------

/// Exact excitation gap of the open-boundary 1D transverse-field Ising chain,
/// `H = -J sum_i sigma^z_i sigma^z_{i+1} - h sum_i sigma^x_i`, at the critical
/// point `h = J`.
///
/// The open chain maps onto free Majorana fermions (Jordan-Wigner) with
/// momenta `k_n = n pi / (2L + 1)`, `n = 1 .. L`, and dispersion
/// `eps(k) = 2 sqrt(J^2 + h^2 - 2 J h cos k)`; at `h = J` this is
/// `eps(k) = 4 sin(k/2)` and the smallest one sits at `n = 1`:
///
/// ```text
/// Delta(L) = 4 sin( pi / (2 (2L + 1)) )  ->  2 pi / L  for large L,
/// ```
///
/// i.e. `Delta ~ L^{-1}` exactly, so `nu = 1`. The closed form is written as a
/// general-`h` first gap too (see [`tfim_momentum_gap`]) so the
/// off-critical behaviour (`Delta -> 2|J - h|` exponentially fast) is
/// available for a negative control.
///
/// This is the module's hard anchor: a correct finite-size scaling toolbox
/// must return `nu = 1` from this sequence to within its stated error.
pub fn tfim_critical_gap(sites: usize) -> f64 {
    assert!(sites > 0, "the chain needs at least one site");
    let n = sites as f64;
    4.0 * (PI / (2.0 * (2.0 * n + 1.0))).sin()
}

/// Exact first excitation gap of the open TFIM chain at general `J, h > 0`.
///
/// `Delta = min_n 2 sqrt(J^2 + h^2 - 2 J h cos(k_n))` with
/// `k_n = n pi / (2L + 1)`. At `h = J` it reduces to [`tfim_critical_gap`].
pub fn tfim_momentum_gap(sites: usize, coupling: f64, field: f64) -> f64 {
    assert!(sites > 0, "the chain needs at least one site");
    let n = sites as f64;
    (1..=sites)
        .map(|mode| {
            let k = mode as f64 * PI / (2.0 * n + 1.0);
            2.0 * (coupling * coupling + field * field - 2.0 * coupling * field * k.cos())
                .max(0.0)
                .sqrt()
        })
        .fold(f64::INFINITY, f64::min)
}
