//! Series resummation: Pade, Borel-Pade and Shanks/Wynn acceleration.
//!
//! Diagrammatic QMC expansions are usually *asymptotic*: the truncated series
//! is the best available answer at weak coupling, and then it diverges. The
//! physically meaningful object is a resummation of the whole coefficient
//! sequence, not the partial sum. [`crate::diagrammatic::cdet`] hands out
//! exactly that object -- [`PolaronModel::series_partition`] returns the
//! coefficients `orders[n]` of `Z_1/(Z_c Z_d) = sum_n c_n` with `c_0 = 1` --
//! and this module supplies three classical accelerations on top of such a
//! sequence. Nothing here knows about QMC: the estimators take `&[f64]` and
//! know nothing about where the coefficients came from.
//!
//! [`PolaronModel::series_partition`]: crate::diagrammatic::cdet::PolaronModel::series_partition
//!
//! # Pade approximants
//!
//! Given `c_0 .. c_{n+m}`, the `[n/m]` Pade approximant is the rational
//! function `P(z)/Q(z)` with `deg P = n`, `deg Q = m`, `Q(0) = 1`, whose
//! Taylor expansion reproduces `c_0 .. c_{n+m}`:
//!
//! ```text
//! P(z) - Q(z) sum_{k=0..n+m} c_k z^k = O(z^{n+m+1}).
//! ```
//!
//! Vanishing of the coefficients of `z^{n+1} .. z^{n+m}` is a linear system
//! for the denominator. Writing `Q = 1 + sum_{j=1..m} q_j z^j`, it is
//!
//! ```text
//! sum_{j=1..m} q_j c_{n+k-j} = -c_{n+k},   k = 1 .. m,
//! ```
//!
//! (the same statement as the homogeneous `sum_{j=0..m} q_j c_{n+k-j} = 0`
//! with `q_0 = 1`), and then the numerator follows from a convolution,
//!
//! ```text
//! p_k = sum_{j=0..min(k,m)} q_j c_{k-j},   k = 0 .. n.
//! ```
//!
//! Pade summation is exact for functions that *are* rational of that order, so
//! a geometric series `1/(1-z)` is recovered exactly from four coefficients;
//! for a genuinely divergent asymptotic series it still beats the partial sum
//! by extrapolating the ratio of successive terms (Baker & Graves-Morris,
//! *Pade Approximants*, 2nd ed., 1996, Ch. 1 and Ch. 4). It is *not* a
//! panacea: the approximant can have spurious poles, and the pole it does
//! predict is the resummation's estimate of a genuine singularity -- which is
//! why evaluating at a zero of `Q` is an error here, not an infinity.
//!
//! # Borel-Pade summation
//!
//! For `sum_n a_n z^n` with `|a_n|` growing factorially, form the Borel
//! transform
//!
//! ```text
//! B(t) = sum_n a_n t^n / n! .
//! ```
//!
//! If `B` continues analytically off the positive axis and has no singularity
//! *on* it, the Borel sum is the Laplace transform along the positive axis,
//!
//! ```text
//! S(z) = int_0^inf e^{-t} B(z t) dt .
//! ```
//!
//! The factorial growth of `a_n` is exactly what makes `B` converge: `a_n/n!`
//! must be summable, i.e. `a_n` must not grow faster than factorially. The
//! second condition is the sharp one. A singularity of `B` at `t_0 > 0`
//! (a pole, or the tip of a cut) makes the integral ambiguous: the two
//! deformations around it differ by a term of order `e^{-t_0/z}`, which is
//! exponentially small in `z` but not zero. The textbook victim is
//! `sum_n n! z^n`, whose Borel transform is the geometric series
//! `B(t) = 1/(1 - z t)` with a pole at `t = 1/z > 0`: that series has *no*
//! Borel sum. Alternating asymptotic series -- such as the `U`-expansion of
//! `cdet` at `U > 0`, whose coefficients alternate in sign -- are the
//! typical success case, because the alternating signs rotate the Borel
//! singularities onto the negative axis.
//!
//! In practice `B` is only known through finitely many coefficients, so
//! [`BorelPade`] replaces it by its `[n/m]` Pade approximant, which continues
//! the small-`t` information far enough to carry out the integral, and then
//! does the Laplace integral with Gauss-Laguerre quadrature. The Laguerre
//! weight already contains `e^{-t}`, so with nodes `t_i` and weights `w_i`,
//!
//! ```text
//! int_0^inf e^{-t} B(z t) dt  ~=  sum_i w_i B(z t_i) .
//! ```
//!
//! Nodes and weights come from the Golub-Welsch construction (Golub & Welsch
//! 1969): the eigenvalues of the symmetric tridiagonal Jacobi matrix with
//! diagonal `2i+1` and off-diagonal `i+1` are the nodes, and the squared first
//! components of the eigenvectors are the weights. They are generated here
//! rather than tabulated, and [`gauss_laguerre`] is public so the quadrature
//! itself can be tested (`int t^k e^{-t} = k!`).
//!
//! # Shanks and Wynn's epsilon algorithm
//!
//! For a sequence of partial sums `A_n`, the Shanks transform is
//!
//! ```text
//! S_n = (A_{n+1} A_{n-1} - A_n^2) / (A_{n+1} - 2 A_n + A_{n-1}) ,
//! ```
//!
//! which is exact when `A_n` is a geometric sequence. Wynn's epsilon
//! algorithm computes all iterated Shanks transforms at once:
//!
//! ```text
//! eps_{-1}^{(n)} = 0,  eps_0^{(n)} = A_n,
//! eps_{k+1}^{(n)} = eps_{k-1}^{(n+1)} + 1 / (eps_k^{(n+1)} - eps_k^{(n)}) ,
//! ```
//!
//! and the even columns `eps_{2k}^{(n)}` are the Shanks entries (Shanks 1955;
//! Wynn 1956). It is the right tool when the sequence is "essentially
//! geometric plus a transient", which covers alternating and single-scale
//! monotone convergence -- `sum_n (-1)^n z^n` at `z = 0.9` is the standard
//! example, where a hundred terms are worse than one transform.
//!
//! It fails, and here it fails *loudly*, when (a) two or more exponential
//! scales compete -- the epsilon table then loses digits faster than it gains
//! them, (b) a denominator `eps_k^{(n+1)} - eps_k^{(n)}` vanishes -- that
//! entry is genuinely undefined, and (c) the sequence diverges faster than
//! geometrically. Every such case surfaces as
//! [`AnalysisError::SingularSystem`] instead of a silent `NaN`.
//!
//! # Wiring an expansion into these estimators
//!
//! ```text
//! let series = Series::from_diagrammatic_orders(&estimate.orders)?;
//! let pade   = series.pade_diagonal()?;                 // [2/2] on five terms
//! let borel  = series.borel_pade_diagonal(DEFAULT_QUADRATURE)?;
//! let value  = pade.evaluate(1.0)?;                     // U is already folded in
//! ```
//!
//! The `cdet` coefficients are the coefficients of the `U`-expansion with the
//! powers of `U` already multiplied in, so the resummation is evaluated at
//! `z = 1`; [`Series::from_diagrammatic_orders`] documents that convention.
//! The same holds for the self-energy series of
//! [`crate::diagrammatic`]: pass the real or imaginary part per Matsubara
//! frequency as an ordinary coefficient sequence.
//!
//! # Known limitations
//!
//! * Real coefficients and a real evaluation point only. The diagrammatic
//!   self-energy is complex; resum its real and imaginary parts separately
//!   (a complex Pade is a different, and less well conditioned, object).
//! * The Pade system is solved by Gaussian elimination with partial pivoting;
//!   a relative pivot below [`SINGULAR_PIVOT`](SINGULAR_PIVOT) is reported as
//!   singular rather than silently returning garbage. Near-singular systems
//!   *above* that threshold are still amplified, so cross-check the order
//!   (`[2/2]` vs `[3/1]`) before trusting a value.
//! * The Borel sum needs `a_n` to grow no faster than factorially and `B` to
//!   be singularity-free on `t > 0`. The check for that is numerical and
//!   local: a zero of the Pade denominator among the quadrature nodes, or a
//!   sign change between adjacent nodes, is reported as singular. A
//!   singularity *beyond* the largest node (up to `~4 * order` for
//!   Gauss-Laguerre) is not visible to that check, so compare two quadrature
//!   orders before trusting a value there.
//! * `n!` is accumulated in `f64`, so the Borel transform is limited to
//!   series of order [`MAX_FACTORIAL`](MAX_FACTORIAL) = 170. Diagrammatic
//!   series are far shorter in practice.
//! * There is no complex-plane (conformal mapping / Borel-with-cut) variant.
//! * No local copy of the Pade/Borel/Shanks literature exists in
//!   `docs/ref/md`; the formulas above are quoted from the standard
//!   references by name and are all re-derived in the module tests.

use super::AnalysisError;

/// Default Gauss-Laguerre order used by [`BorelPade`].
pub const DEFAULT_QUADRATURE: usize = 16;

/// Largest Gauss-Laguerre order [`gauss_laguerre`] is willing to build.
///
/// The Golub-Welsch construction stays accurate well past this; the cap only
/// keeps a caller from accidentally asking for a dense eigensolve of a huge
/// Jacobi matrix.
pub const MAX_QUADRATURE: usize = 64;

/// Largest series order for which `n!` still fits in an `f64`.
pub const MAX_FACTORIAL: usize = 170;

/// Relative pivot below which a Pade coefficient system counts as singular.
pub const SINGULAR_PIVOT: f64 = 1.0e-12;

/// Relative denominator magnitude below which `P(z)/Q(z)` counts as singular.
pub const SINGULAR_DENOMINATOR: f64 = 1.0e-12;

/// Common surface of every estimator in this module.
pub trait Resummation {
    /// Short name, for reports and diagnostics.
    fn name(&self) -> &'static str;

    /// Number of series coefficients the estimator consumed.
    fn input_terms(&self) -> usize;
}

/// A resummation that can be evaluated at a point of its power-series variable.
pub trait PowerSeriesResummation: Resummation {
    /// Resummed value at `z`.
    ///
    /// # Errors
    ///
    /// [`AnalysisError::SingularSystem`] when the estimator's denominator
    /// vanishes (or is numerically zero) at `z`; the value there is a pole of
    /// the approximant, not a number.
    fn evaluate(&self, z: f64) -> Result<f64, AnalysisError>;
}

// ---------------------------------------------------------------------------
// Coefficients
// ---------------------------------------------------------------------------

/// A truncated power series `sum_n c_n z^n`.
#[derive(Debug, Clone, PartialEq)]
pub struct Series {
    coeffs: Vec<f64>,
}

impl Series {
    /// Wrap an explicit coefficient sequence.
    ///
    /// # Errors
    ///
    /// [`AnalysisError::Invalid`] for an empty sequence or a non-finite
    /// coefficient.
    pub fn new(coeffs: impl Into<Vec<f64>>) -> Result<Self, AnalysisError> {
        let coeffs = coeffs.into();
        if coeffs.is_empty() {
            return Err(AnalysisError::invalid(
                "coeffs",
                "need at least one coefficient",
            ));
        }
        if let Some((index, value)) = coeffs
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(AnalysisError::invalid(
                "coeffs",
                format!("coefficient {index} is not finite ({value})"),
            ));
        }
        Ok(Self { coeffs })
    }

    /// Series from the `orders` vector of a diagrammatic expansion.
    ///
    /// [`crate::diagrammatic::cdet::SeriesEstimate::orders`] holds
    /// `c_n = [U^n] Z_1/(Z_c Z_d)`, i.e. the `U` powers are already folded
    /// into the coefficients. The resummation therefore describes the function
    /// of the expansion variable at `z = 1`, not at `z = U`: an estimate is
    /// the value of [`PowerSeriesResummation::evaluate`] at `1.0`.
    /// [`crate::diagrammatic::second_order_self_energy`] is a different shape
    /// (a value per Matsubara frequency, not per order) and has to be turned
    /// into an order series by the caller.
    ///
    /// # Errors
    ///
    /// As [`Series::new`].
    pub fn from_diagrammatic_orders(orders: &[f64]) -> Result<Self, AnalysisError> {
        Self::new(orders)
    }

    /// Coefficients, lowest order first.
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coeffs
    }

    /// Number of coefficients.
    #[must_use]
    pub fn terms(&self) -> usize {
        self.coeffs.len()
    }

    /// Highest retained order, `terms() - 1`.
    #[must_use]
    pub fn truncation_order(&self) -> usize {
        self.coeffs.len() - 1
    }

    /// Plain truncated sum `sum_n c_n`.
    #[must_use]
    pub fn partial_sum(&self) -> f64 {
        self.coeffs.iter().sum()
    }

    /// `[n/m]` Pade approximant of this series.
    ///
    /// # Errors
    ///
    /// As [`Pade::fit`].
    pub fn pade(&self, orders: (usize, usize)) -> Result<Pade, AnalysisError> {
        Pade::fit(&self.coeffs, orders)
    }

    /// Pade approximant with `n` and `m` as equal as the order allows.
    ///
    /// `n = floor(terms/2)`, `m = truncation_order - n`, so five coefficients
    /// give `[2/2]` and four give `[2/1]`. The numerator is never smaller than
    /// the denominator: `[n/m]` with `m > n` tends to produce spurious poles
    /// at small `n`.
    ///
    /// # Errors
    ///
    /// As [`Pade::fit`].
    pub fn pade_diagonal(&self) -> Result<Pade, AnalysisError> {
        let orders = self.diagonal_orders();
        self.pade(orders)
    }

    /// Borel-Pade approximant with the same order split as
    /// [`Self::pade_diagonal`].
    ///
    /// # Errors
    ///
    /// As [`BorelPade::new`].
    pub fn borel_pade_diagonal(&self, quadrature: usize) -> Result<BorelPade, AnalysisError> {
        let orders = self.diagonal_orders();
        BorelPade::new(&self.coeffs, orders, quadrature)
    }

    /// `(n, m)` used by the `_diagonal` helpers.
    fn diagonal_orders(&self) -> (usize, usize) {
        let n = self.coeffs.len() / 2;
        (n, self.truncation_order() - n)
    }
}

impl Resummation for Series {
    fn name(&self) -> &'static str {
        "series"
    }

    fn input_terms(&self) -> usize {
        self.coeffs.len()
    }
}

impl PowerSeriesResummation for Series {
    fn evaluate(&self, z: f64) -> Result<f64, AnalysisError> {
        if !z.is_finite() {
            return Err(AnalysisError::invalid(
                "z",
                format!("z must be finite, got {z}"),
            ));
        }
        if z == 0.0 {
            return Ok(self.coeffs[0]);
        }
        let mut total = 0.0;
        for coefficient in self.coeffs.iter().rev() {
            total = total * z + coefficient;
        }
        if !total.is_finite() {
            return Err(AnalysisError::invalid(
                "z",
                format!("the truncated series overflows at z = {z}"),
            ));
        }
        Ok(total)
    }
}

/// Residuals of the Pade fit, for diagnostics and tests.
#[derive(Debug, Clone, PartialEq)]
pub struct PadeFit {
    /// The approximant.
    pub approximant: Pade,
    /// `max |P(z) - Q(z) sum_k c_k z^k|` over the reconstruction window.
    pub residual: f64,
}

// ---------------------------------------------------------------------------
// Pade
// ---------------------------------------------------------------------------

/// `[n/m]` Pade approximant `P(z)/Q(z)` with `Q(0) = 1`.
#[derive(Debug, Clone, PartialEq)]
pub struct Pade {
    /// Numerator coefficients, lowest power first.
    numerator: Vec<f64>,
    /// Denominator coefficients, `[1.0, q_1, ..., q_m]`.
    denominator: Vec<f64>,
    orders: (usize, usize),
    terms: usize,
}

impl Pade {
    /// Fit a `[n/m]` Pade approximant to `coeffs`.
    ///
    /// Coefficients beyond `n + m` are ignored; fewer than `n + m + 1` is an
    /// error, because the system for `q` would be underdetermined. `m = 0`
    /// is allowed and gives the plain truncated series.
    ///
    /// # Errors
    ///
    /// * [`AnalysisError::Invalid`] for a short or non-finite input.
    /// * [`AnalysisError::SingularSystem`] when the `q` system is singular, or
    ///   numerically singular: the smallest pivot after partial pivoting is
    ///   below [`SINGULAR_PIVOT`] times the largest matrix entry. That is the
    ///   honest answer for, e.g., `[1/2]` on the geometric series, whose two
    ///   equations are identical.
    pub fn fit(coeffs: &[f64], orders: (usize, usize)) -> Result<Self, AnalysisError> {
        let (n, m) = orders;
        let needed = n + m + 1;
        if coeffs.len() < needed {
            return Err(AnalysisError::invalid(
                "coeffs",
                format!(
                    "a [{n}/{m}] approximant needs {needed} coefficients, got {}",
                    coeffs.len()
                ),
            ));
        }
        if let Some((index, value)) = coeffs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(AnalysisError::invalid(
                "coeffs",
                format!("coefficient {index} is not finite ({value})"),
            ));
        }
        let c = &coeffs[..needed];

        let denominator = if m == 0 {
            vec![1.0]
        } else {
            // sum_{j=1..m} q_j c_{n+k-j} = -c_{n+k},  k = 1..m
            let mut matrix = Vec::with_capacity(m * m);
            let mut rhs = Vec::with_capacity(m);
            for k in 1..=m {
                for j in 1..=m {
                    matrix.push(c[n + k - j]);
                }
                rhs.push(-c[n + k]);
            }
            let solved = solve_pivoted(&matrix, &rhs, m, "pade-denominator")?;
            let mut q = Vec::with_capacity(m + 1);
            q.push(1.0);
            q.extend_from_slice(&solved);
            q
        };

        // p_k = sum_{j=0..min(k,m)} q_j c_{k-j}
        let mut numerator = Vec::with_capacity(n + 1);
        for k in 0..=n {
            let upper = k.min(m);
            let mut value = 0.0;
            for j in 0..=upper {
                value += denominator[j] * c[k - j];
            }
            numerator.push(value);
        }
        if numerator.iter().any(|v| !v.is_finite()) {
            return Err(AnalysisError::SingularSystem {
                field: "pade-numerator",
                reason: "the convolution overflowed; the coefficient scale is too large"
                    .to_string(),
            });
        }

        Ok(Self {
            numerator,
            denominator,
            orders,
            terms: needed,
        })
    }

    /// Fit a `[n/m]` approximant and report how well it reconstructs its input.
    ///
    /// # Errors
    ///
    /// As [`Pade::fit`].
    pub fn fit_with_residual(
        coeffs: &[f64],
        orders: (usize, usize),
    ) -> Result<PadeFit, AnalysisError> {
        let approximant = Self::fit(coeffs, orders)?;
        // Only the window the approximant was fitted to: by construction the
        // residual vanishes there, so a nonzero value means the elimination
        // lost the system. Coefficients past the window contribute a term of
        // order `z^{n+m+1}` and are not part of the test.
        let fitted = &coeffs[..approximant.terms];
        let residual = approximant.reconstruction_residual(fitted);
        Ok(PadeFit {
            approximant,
            residual,
        })
    }

    /// Numerator coefficients, lowest power first.
    #[must_use]
    pub fn numerator(&self) -> &[f64] {
        &self.numerator
    }

    /// Denominator coefficients, `[1.0, q_1, ..., q_m]`.
    #[must_use]
    pub fn denominator(&self) -> &[f64] {
        &self.denominator
    }

    /// The `(n, m)` of `[n/m]`.
    #[must_use]
    pub fn orders(&self) -> (usize, usize) {
        self.orders
    }

    /// Value of `P(z)`.
    #[must_use]
    pub fn numerator_at(&self, z: f64) -> f64 {
        horner(&self.numerator, z)
    }

    /// Value of `Q(z)`.
    #[must_use]
    pub fn denominator_at(&self, z: f64) -> f64 {
        horner(&self.denominator, z)
    }

    /// `P/Q` at `z`, with the denominator tested against its own scale.
    ///
    /// # Errors
    ///
    /// [`AnalysisError::SingularSystem`] when `|Q(z)|` is at or below
    /// [`SINGULAR_DENOMINATOR`] times `sum_j |q_j| |z|^j`, i.e. at a pole of
    /// the approximant.
    pub fn evaluate(&self, z: f64) -> Result<f64, AnalysisError> {
        if !z.is_finite() {
            return Err(AnalysisError::invalid(
                "z",
                format!("z must be finite, got {z}"),
            ));
        }
        let denominator = self.denominator_at(z);
        let scale = self
            .denominator
            .iter()
            .enumerate()
            .map(|(j, q)| q.abs() * z.abs().powi(j as i32))
            .fold(0.0_f64, f64::max)
            .max(1.0);
        if !denominator.is_finite() || denominator.abs() <= SINGULAR_DENOMINATOR * scale {
            return Err(AnalysisError::SingularSystem {
                field: "pade-evaluate",
                reason: format!(
                    "the order-{} Pade denominator vanishes at z = {z} \
                     (|Q| = {denominator:.3e}, scale {scale:.3e})",
                    self.orders.1
                ),
            });
        }
        let value = self.numerator_at(z) / denominator;
        if !value.is_finite() {
            return Err(AnalysisError::SingularSystem {
                field: "pade-evaluate",
                reason: format!("the approximant is not finite at z = {z}"),
            });
        }
        Ok(value)
    }

    /// Largest violation of the coefficient identity
    /// `P = Q * (c_0 + ... + c_{n+m} z^{n+m})` over the fitted window.
    ///
    /// The Pade construction is exactly the statement that the first `n + m + 1`
    /// Taylor coefficients of `P` and of `Q * sum_k c_k z^k` agree, so this
    /// number is zero up to rounding. It is a check on the elimination, not a
    /// measure of approximation quality: an exact-zero residual says the fit is
    /// self-consistent, nothing about how well the approximant matches the
    /// function the series came from.
    #[must_use]
    pub fn reconstruction_residual(&self, coeffs: &[f64]) -> f64 {
        let (n, m) = self.orders;
        let window = (n + m).min(coeffs.len().saturating_sub(1));
        let mut worst: f64 = 0.0;
        for k in 0..=window {
            let mut convoluted = 0.0;
            for j in 0..=k.min(m) {
                convoluted += self.denominator[j] * coeffs[k - j];
            }
            let numerator = self.numerator.get(k).copied().unwrap_or(0.0);
            worst = worst.max((convoluted - numerator).abs());
        }
        worst
    }
}

impl Resummation for Pade {
    fn name(&self) -> &'static str {
        "pade"
    }

    fn input_terms(&self) -> usize {
        self.terms
    }
}

impl PowerSeriesResummation for Pade {
    fn evaluate(&self, z: f64) -> Result<f64, AnalysisError> {
        Pade::evaluate(self, z)
    }
}

// ---------------------------------------------------------------------------
// Borel-Pade
// ---------------------------------------------------------------------------

/// Borel-Pade resummation of an asymptotic series.
///
/// The Borel transform `B(t) = sum_n a_n t^n / n!` is fitted by a Pade
/// approximant and the Borel sum `int_0^inf e^{-t} B(z t) dt` is evaluated by
/// Gauss-Laguerre quadrature.
#[derive(Debug, Clone, PartialEq)]
pub struct BorelPade {
    /// Pade approximant of the Borel transform.
    pade: Pade,
    /// Gauss-Laguerre nodes, ascending.
    nodes: Vec<f64>,
    /// Gauss-Laguerre weights.
    weights: Vec<f64>,
    terms: usize,
}

impl BorelPade {
    /// Build the estimator from the coefficients `a_n` of `sum_n a_n z^n`.
    ///
    /// The coefficients must be those of the series *in the resummation
    /// variable `z`*: any physical coupling is factored out and supplied to
    /// [`BorelPade::evaluate`], not multiplied into `a_n`. For the alternating
    /// Euler series at `z = 0.1` the coefficients are `(-1)^n n!` and the call
    /// is `evaluate(0.1)`; passing `(-1)^n n! 0.1^n` and then evaluating at
    /// `0.1` would apply the coupling twice.
    ///
    /// `orders` is the Pade order applied to the *Borel transform*, so the
    /// coefficient count of the original series must be at least
    /// `n + m + 1`; `quadrature` is the Gauss-Laguerre order (see
    /// [`DEFAULT_QUADRATURE`] and [`MAX_QUADRATURE`]).
    ///
    /// # Errors
    ///
    /// * [`AnalysisError::Invalid`] for a bad `quadrature` order, a short or
    ///   non-finite input, or a series longer than [`MAX_FACTORIAL`] (where
    ///   `n!` overflows).
    /// * [`AnalysisError::SingularSystem`] when the Borel transform's Pade
    ///   system is singular.
    pub fn new(
        coeffs: &[f64],
        orders: (usize, usize),
        quadrature: usize,
    ) -> Result<Self, AnalysisError> {
        if !(1..=MAX_QUADRATURE).contains(&quadrature) {
            return Err(AnalysisError::invalid(
                "quadrature",
                format!("quadrature order must lie in 1..={MAX_QUADRATURE}, got {quadrature}"),
            ));
        }
        if coeffs.len() > MAX_FACTORIAL + 1 {
            return Err(AnalysisError::invalid(
                "coeffs",
                format!(
                    "the Borel transform overflows above order {MAX_FACTORIAL}; got {} terms",
                    coeffs.len()
                ),
            ));
        }
        let (n, m) = orders;
        let needed = n + m + 1;
        if coeffs.len() < needed {
            return Err(AnalysisError::invalid(
                "coeffs",
                format!(
                    "a [{n}/{m}] Borel-Pade approximant needs {needed} coefficients, got {}",
                    coeffs.len()
                ),
            ));
        }
        if let Some((index, value)) = coeffs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(AnalysisError::invalid(
                "coeffs",
                format!("coefficient {index} is not finite ({value})"),
            ));
        }
        let (nodes, weights) = gauss_laguerre(quadrature)?;
        let pade = Pade::fit(&borel_coefficients(coeffs, needed)?, orders)?;
        Ok(Self {
            pade,
            nodes,
            weights,
            terms: needed,
        })
    }

    /// Pade approximant of the Borel transform.
    #[must_use]
    pub fn borel_approximant(&self) -> &Pade {
        &self.pade
    }

    /// Gauss-Laguerre order in use.
    #[must_use]
    pub fn quadrature(&self) -> usize {
        self.nodes.len()
    }

    /// Largest quadrature node, i.e. the reach of the numerical integral.
    #[must_use]
    pub fn support(&self) -> f64 {
        self.nodes.last().copied().unwrap_or_default()
    }

    /// Borel sum at `z`, with the singularity test on the integration path.
    ///
    /// # Errors
    ///
    /// [`AnalysisError::SingularSystem`] when the Borel transform's Pade
    /// denominator vanishes at (or between) the quadrature nodes, i.e. when
    /// the Laplace integral does not exist. A pole of `B` at `t_0 > 0`
    /// produces exactly this, and `sum_n n! z^n` at `z > 0` is the canonical
    /// example.
    pub fn evaluate(&self, z: f64) -> Result<f64, AnalysisError> {
        if !z.is_finite() {
            return Err(AnalysisError::invalid(
                "z",
                format!("z must be finite, got {z}"),
            ));
        }
        let mut previous: Option<(f64, f64)> = None;
        let mut total = 0.0;
        for (&node, &weight) in self.nodes.iter().zip(self.weights.iter()) {
            let argument = z * node;
            let denominator = self.pade.denominator_at(argument);
            let scale = self
                .pade
                .denominator()
                .iter()
                .enumerate()
                .map(|(j, q)| q.abs() * argument.abs().powi(j as i32))
                .fold(0.0_f64, f64::max)
                .max(1.0);
            if !denominator.is_finite() || denominator.abs() <= SINGULAR_DENOMINATOR * scale {
                return Err(AnalysisError::SingularSystem {
                    field: "borel-integrand",
                    reason: format!(
                        "the Borel transform is singular at t = {node} (Borel argument \
                         {argument}): the Laplace integral does not exist"
                    ),
                });
            }
            if let Some((previous_argument, previous_value)) = previous {
                if previous_value.signum() != denominator.signum() {
                    return Err(AnalysisError::SingularSystem {
                        field: "borel-contour",
                        reason: format!(
                            "the Borel transform has a real singularity between t = \
                             {previous_argument} and t = {node}; the Borel sum is ambiguous"
                        ),
                    });
                }
            }
            previous = Some((node, denominator));
            total += weight * self.pade.numerator_at(argument) / denominator;
        }
        if !total.is_finite() {
            return Err(AnalysisError::SingularSystem {
                field: "borel-integrand",
                reason: format!("the Borel integral is not finite at z = {z}"),
            });
        }
        Ok(total)
    }
}

impl Resummation for BorelPade {
    fn name(&self) -> &'static str {
        "borel-pade"
    }

    fn input_terms(&self) -> usize {
        self.terms
    }
}

impl PowerSeriesResummation for BorelPade {
    fn evaluate(&self, z: f64) -> Result<f64, AnalysisError> {
        BorelPade::evaluate(self, z)
    }
}

/// `b_n = a_n / n!`, the coefficients of the Borel transform.
fn borel_coefficients(coeffs: &[f64], needed: usize) -> Result<Vec<f64>, AnalysisError> {
    let mut factorial = 1.0_f64;
    let mut transformed = Vec::with_capacity(needed);
    for (order, &coefficient) in coeffs.iter().enumerate().take(needed) {
        if order > 0 {
            factorial *= order as f64;
        }
        if !factorial.is_finite() {
            return Err(AnalysisError::invalid(
                "coeffs",
                format!("{order}! overflows f64; keep the series below order {MAX_FACTORIAL}"),
            ));
        }
        transformed.push(coefficient / factorial);
    }
    Ok(transformed)
}

// ---------------------------------------------------------------------------
// Gauss-Laguerre quadrature
// ---------------------------------------------------------------------------

/// Gauss-Laguerre nodes and weights for `int_0^inf e^{-t} f(t) dt`.
///
/// Golub-Welsch: eigenvalues of the Jacobi matrix with diagonal `2i+1` and
/// off-diagonal `i+1`, weights from the squared first eigenvector component.
/// Nodes come back ascending. The weights sum to `1` and reproduce
/// `int_0^inf t^k e^{-t} dt = k!` for `k < order`.
///
/// The eigenproblem is solved by the implicit QL iteration on the tridiagonal
/// form directly (Bowdler, Martin, Reinsch & Wilkinson 1968; the `imtql2`
/// routine of EISPACK, as presented in Press et al., *Numerical Recipes*,
/// 3rd ed., 2007, section 11.3). This is deliberate: the general symmetric
/// eigensolver that ships with a linear-algebra crate is cubic and, for the
/// Laguerre Jacobi matrix at some orders, produces eigenvectors that are not
/// converged to working accuracy (at order 32 the residual
/// `|J v - lambda v|` was measured at `1.9e-1` with `nalgebra`'s
/// `SymmetricEigen`), which shows up as a weight that does not sum to one.
/// The tridiagonal QL iteration is quadratic in cost and reaches `1e-13`.
///
/// # Errors
///
/// [`AnalysisError::Invalid`] when `order` is outside `1..=MAX_QUADRATURE`, and
/// [`AnalysisError::SingularSystem`] if the QL iteration fails to converge.
pub fn gauss_laguerre(order: usize) -> Result<(Vec<f64>, Vec<f64>), AnalysisError> {
    if !(1..=MAX_QUADRATURE).contains(&order) {
        return Err(AnalysisError::invalid(
            "order",
            format!("Gauss-Laguerre order must lie in 1..={MAX_QUADRATURE}, got {order}"),
        ));
    }
    // Jacobi matrix of the Laguerre recurrence: a_i = 2i + 1, b_i = i + 1.
    let mut diagonal: Vec<f64> = (0..order).map(|i| 2.0 * i as f64 + 1.0).collect();
    let mut off_diagonal: Vec<f64> = (0..order).map(|i| (i + 1) as f64).collect();
    off_diagonal[order - 1] = 0.0;
    // Eigenvectors accumulated column-major: `vectors[column * order + row]`.
    let mut vectors = vec![0.0_f64; order * order];
    for index in 0..order {
        vectors[index * order + index] = 1.0;
    }
    tridiagonal_ql(&mut diagonal, &mut off_diagonal, &mut vectors, order)?;

    let mut pairs: Vec<(f64, f64)> = (0..order)
        .map(|column| (diagonal[column], vectors[column * order].powi(2)))
        .collect();
    pairs.sort_by(|left, right| left.0.total_cmp(&right.0));
    let (nodes, weights) = pairs.into_iter().unzip();
    Ok((nodes, weights))
}

/// Implicit QL iteration with shifts on a symmetric tridiagonal matrix, with
/// eigenvector accumulation.
///
/// `diagonal` holds the diagonal, `off_diagonal[i]` couples `i` and `i + 1`
/// with `off_diagonal[n - 1] == 0`. On return `diagonal` holds the eigenvalues
/// and `vectors` the eigenvectors, column-major. A null off-diagonal is
/// detected by `|e_i| + (|d_i| + |d_{i+1}|) == |d_i| + |d_{i+1}|`, which is the
/// usual relative test and needs no absolute tolerance.
fn tridiagonal_ql(
    diagonal: &mut [f64],
    off_diagonal: &mut [f64],
    vectors: &mut [f64],
    order: usize,
) -> Result<(), AnalysisError> {
    const MAX_ITERATIONS: usize = 50;
    for lower in 0..order {
        let mut iterations = 0;
        loop {
            // Find the first index where the off-diagonal is negligible.
            let mut upper = lower;
            while upper + 1 < order {
                let scale = diagonal[upper].abs() + diagonal[upper + 1].abs();
                if off_diagonal[upper].abs() + scale == scale {
                    break;
                }
                upper += 1;
            }
            if upper == lower {
                break;
            }
            iterations += 1;
            if iterations > MAX_ITERATIONS {
                return Err(AnalysisError::SingularSystem {
                    field: "gauss-laguerre",
                    reason: format!(
                        "the QL iteration did not converge for the {order}x{order} Jacobi matrix"
                    ),
                });
            }
            let mut g = (diagonal[lower + 1] - diagonal[lower]) / (2.0 * off_diagonal[lower]);
            let mut r = g.hypot(1.0);
            g = diagonal[upper] - diagonal[lower]
                + off_diagonal[lower] / (g + if g >= 0.0 { r } else { -r });
            let mut sine = 1.0;
            let mut cosine = 1.0;
            let mut shift = 0.0;
            let mut deflated = false;
            let mut index = upper;
            while index > lower {
                index -= 1;
                let f = sine * off_diagonal[index];
                let b = cosine * off_diagonal[index];
                r = f.hypot(g);
                off_diagonal[index + 1] = r;
                if r == 0.0 {
                    diagonal[index + 1] -= shift;
                    off_diagonal[upper] = 0.0;
                    deflated = true;
                    break;
                }
                sine = f / r;
                cosine = g / r;
                g = diagonal[index + 1] - shift;
                r = (diagonal[index] - g) * sine + 2.0 * cosine * b;
                shift = sine * r;
                diagonal[index + 1] = g + shift;
                g = cosine * r - b;
                for row in 0..order {
                    let previous = vectors[(index + 1) * order + row];
                    let current = vectors[index * order + row];
                    vectors[(index + 1) * order + row] = sine * current + cosine * previous;
                    vectors[index * order + row] = cosine * current - sine * previous;
                }
            }
            if deflated {
                continue;
            }
            diagonal[lower] -= shift;
            off_diagonal[lower] = g;
            off_diagonal[upper] = 0.0;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Shanks / Wynn epsilon
// ---------------------------------------------------------------------------

/// Wynn's epsilon algorithm applied to the partial sums of a series.
///
/// The estimator is tied to the point `at` where the partial sums were formed,
/// because Shanks acceleration acts on the *sequence*, not on the coefficients.
#[derive(Debug, Clone, PartialEq)]
pub struct Shanks {
    at: f64,
    order: usize,
    table: Vec<Vec<f64>>,
}

impl Shanks {
    /// Build the epsilon table from the first `2 * order + 1` partial sums.
    ///
    /// # Errors
    ///
    /// [`AnalysisError::Invalid`] for a non-finite `at`, a short sequence, or
    /// an empty coefficient list.
    pub fn new(coeffs: &[f64], at: f64, order: usize) -> Result<Self, AnalysisError> {
        if !at.is_finite() {
            return Err(AnalysisError::invalid(
                "at",
                format!("at must be finite, got {at}"),
            ));
        }
        let needed = 2 * order + 1;
        if coeffs.is_empty() {
            return Err(AnalysisError::invalid(
                "coeffs",
                "need at least one coefficient",
            ));
        }
        if coeffs.len() < needed {
            return Err(AnalysisError::invalid(
                "coeffs",
                format!(
                    "epsilon order {order} needs {needed} coefficients, got {}",
                    coeffs.len()
                ),
            ));
        }
        // Partial sums A_0 .. A_{needed-1}, each truncated at that order so the
        // sequence is a genuine partial-sum sequence and not a rescaled one.
        let mut sums = Vec::with_capacity(needed);
        let mut running = 0.0;
        for &coefficient in coeffs.iter().take(needed) {
            running += coefficient * at.powi(sums.len() as i32);
            sums.push(running);
        }
        Ok(Self {
            at,
            order,
            table: epsilon_table(&sums, 2 * order),
        })
    }

    /// The point where the partial sums were formed.
    #[must_use]
    pub fn at(&self) -> f64 {
        self.at
    }

    /// Order of the transform.
    #[must_use]
    pub fn order(&self) -> usize {
        self.order
    }

    /// The accelerated value `eps_{2 * order}^{(0)}`.
    ///
    /// # Errors
    ///
    /// [`AnalysisError::SingularSystem`] when the entry is undefined: a
    /// denominator vanished somewhere on the path that produces it.
    pub fn value(&self) -> Result<f64, AnalysisError> {
        let entry = self.table[2 * self.order].first().copied();
        match entry {
            Some(value) if value.is_finite() => Ok(value),
            Some(value) => Err(AnalysisError::SingularSystem {
                field: "shanks",
                reason: format!(
                    "epsilon order {} is undefined ({value}): a denominator vanished",
                    self.order
                ),
            }),
            None => Err(AnalysisError::SingularSystem {
                field: "shanks",
                reason: "the epsilon table is too short for the requested order".to_string(),
            }),
        }
    }

    /// The epsilon table, `table[k][n] = eps_k^{(n)}`; non-finite entries are
    /// undefined.
    #[must_use]
    pub fn table(&self) -> &[Vec<f64>] {
        &self.table
    }

    /// First `2 * order + 1` partial sums, i.e. the `eps_0` row.
    #[must_use]
    pub fn partial_sums(&self) -> &[f64] {
        &self.table[0]
    }
}

impl Resummation for Shanks {
    fn name(&self) -> &'static str {
        "shanks"
    }

    fn input_terms(&self) -> usize {
        self.table[0].len()
    }
}

/// Wynn's epsilon table up to column `max_column`.
///
/// `eps_{-1} = 0` is handled implicitly by the `k == 1` branch, so the `eps_1`
/// row is `1 / (A_{n+1} - A_n)`. A zero or non-finite denominator poisons the
/// entry with `NaN`, which propagates into the entries that depend on it, so
/// [`Shanks::value`] can report it rather than return a quiet lie.
fn epsilon_table(sums: &[f64], max_column: usize) -> Vec<Vec<f64>> {
    let mut table: Vec<Vec<f64>> = Vec::with_capacity(max_column + 1);
    table.push(sums.to_vec());
    for column in 1..=max_column {
        let previous_row = &table[column - 1];
        let mut row = Vec::with_capacity(previous_row.len().saturating_sub(1));
        for index in 0..previous_row.len().saturating_sub(1) {
            let difference = previous_row[index + 1] - previous_row[index];
            let baseline = if column >= 2 {
                table[column - 2]
                    .get(index + 1)
                    .copied()
                    .unwrap_or(f64::NAN)
            } else {
                0.0
            };
            let value = if difference.is_finite() && difference != 0.0 && baseline.is_finite() {
                baseline + 1.0 / difference
            } else {
                f64::NAN
            };
            row.push(value);
        }
        if row.is_empty() {
            break;
        }
        table.push(row);
    }
    table
}

// ---------------------------------------------------------------------------
// Uniform dispatch
// ---------------------------------------------------------------------------

/// One of the estimators, for code that selects the method at run time.
#[derive(Debug, Clone, PartialEq)]
pub enum Estimator {
    /// The plain truncated series.
    Series(Series),
    /// A Pade approximant.
    Pade(Pade),
    /// A Borel-Pade resummation.
    BorelPade(BorelPade),
    /// A Wynn epsilon / Shanks acceleration.
    Shanks(Shanks),
}

impl Estimator {
    /// Short name of the wrapped estimator.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::Series(series) => series.name(),
            Self::Pade(pade) => pade.name(),
            Self::BorelPade(borel) => borel.name(),
            Self::Shanks(shanks) => shanks.name(),
        }
    }

    /// Number of series coefficients the estimator consumed.
    #[must_use]
    pub fn input_terms(&self) -> usize {
        match self {
            Self::Series(series) => series.input_terms(),
            Self::Pade(pade) => pade.input_terms(),
            Self::BorelPade(borel) => borel.input_terms(),
            Self::Shanks(shanks) => shanks.input_terms(),
        }
    }

    /// Value of the estimator at `z`.
    ///
    /// [`Estimator::Shanks`] does not take an evaluation point -- it
    /// accelerates a partial-sum sequence at the point it was built from -- so
    /// it answers only at [`Shanks::at`] and rejects every other `z`.
    ///
    /// # Errors
    ///
    /// The error of the wrapped estimator, or
    /// [`AnalysisError::Invalid`] for a `Shanks` estimator asked about a
    /// different point.
    pub fn evaluate(&self, z: f64) -> Result<f64, AnalysisError> {
        match self {
            Self::Series(series) => series.evaluate(z),
            Self::Pade(pade) => pade.evaluate(z),
            Self::BorelPade(borel) => borel.evaluate(z),
            Self::Shanks(shanks) => {
                if z != shanks.at() {
                    return Err(AnalysisError::invalid(
                        "z",
                        format!(
                            "a Shanks estimator is built at z = {}; accelerate the series \
                             there instead of evaluating at {z}",
                            shanks.at()
                        ),
                    ));
                }
                shanks.value()
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Linear algebra
// ---------------------------------------------------------------------------

/// Gaussian elimination with partial pivoting on a row-major `size x size`
/// system.
///
/// Returns the solution, or [`AnalysisError::SingularSystem`] when the
/// smallest pivot after elimination is at or below [`SINGULAR_PIVOT`] times the
/// largest original entry -- a scale-free test, so it does not care whether the
/// coefficients are of order `1` or `1e8`.
fn solve_pivoted(
    matrix: &[f64],
    rhs: &[f64],
    size: usize,
    field: &'static str,
) -> Result<Vec<f64>, AnalysisError> {
    debug_assert_eq!(matrix.len(), size * size);
    debug_assert_eq!(rhs.len(), size);
    let scale = matrix
        .iter()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));
    if !scale.is_finite() || scale == 0.0 {
        return Err(AnalysisError::SingularSystem {
            field,
            reason: "the coefficient matrix is identically zero".to_string(),
        });
    }
    let mut a = matrix.to_vec();
    let mut b = rhs.to_vec();
    let mut smallest_pivot = f64::INFINITY;
    for column in 0..size {
        let mut pivot = column;
        let mut best = a[column * size + column].abs();
        for row in (column + 1)..size {
            let candidate = a[row * size + column].abs();
            if candidate > best {
                best = candidate;
                pivot = row;
            }
        }
        let relative = best / scale;
        smallest_pivot = smallest_pivot.min(relative);
        if !relative.is_finite() || relative <= SINGULAR_PIVOT {
            return Err(AnalysisError::SingularSystem {
                field,
                reason: format!(
                    "the {size}x{size} system is singular: pivot {column} is {relative:.3e} \
                     of the largest entry (threshold {SINGULAR_PIVOT:.1e})"
                ),
            });
        }
        if pivot != column {
            for entry in 0..size {
                a.swap(column * size + entry, pivot * size + entry);
            }
            b.swap(column, pivot);
        }
        let diagonal = a[column * size + column];
        for row in (column + 1)..size {
            let factor = a[row * size + column] / diagonal;
            if factor == 0.0 {
                continue;
            }
            for entry in column..size {
                a[row * size + entry] -= factor * a[column * size + entry];
            }
            b[row] -= factor * b[column];
        }
    }
    let mut solution = vec![0.0; size];
    for row in (0..size).rev() {
        let mut value = b[row];
        for column in (row + 1)..size {
            value -= a[row * size + column] * solution[column];
        }
        solution[row] = value / a[row * size + row];
    }
    if solution.iter().any(|value| !value.is_finite()) {
        return Err(AnalysisError::SingularSystem {
            field,
            reason: "the solution is not finite; the system is numerically singular".to_string(),
        });
    }
    Ok(solution)
}

/// Horner evaluation of `sum_k coefficients[k] z^k`.
fn horner(coefficients: &[f64], z: f64) -> f64 {
    let mut total = 0.0;
    for coefficient in coefficients.iter().rev() {
        total = total * z + coefficient;
    }
    total
}
