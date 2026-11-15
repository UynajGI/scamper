//! Continuous-hybridization interface for the fermionic impurity solvers.
//!
//! The CT-INT, CT-AUX, and CT-HYB samplers in this family were written for a
//! *finite* [`SiamModel`] bath: a list of [`BathLevel`]s whose single-particle
//! matrix is small enough to diagonalize.  Dynamical mean-field theory instead
//! hands the impurity solver a hybridization function `Delta(i omega_n)`
//! (equivalently the bath contribution to `G0`), which is defined on a
//! Matsubara or imaginary-time grid and is not, in general, a finite set of
//! levels.
//!
//! [`Hybridization`] is the family-local seam for that case.  It exposes only
//! what CT-INT actually needs — the inverse temperature, the slice grid the
//! bath is described on, and the non-interacting impurity Green's function
//! `G0(tau)` — so the solver never has to know whether the bath came from a
//! level list, a closure, or a DMFT self-consistency loop.
//!
//! # Conventions
//!
//! `G0` is the non-interacting impurity Green's function of Gull et al.
//! (2011), Eq. (15)/(226),
//!
//! ```text
//! G0(tau) = -<T_tau d(tau) d^dag(0)>_0 ,
//! ```
//!
//! with the antiperiodic imaginary-time continuation
//! `G0(tau + beta) = -G0(tau)`.  At `tau = 0 (mod beta)` the *lesser* value
//! `G0(0^-) = <n_d>_0` is returned; that is the diagonal entry of the CT-INT
//! determinant matrix (Gull et al. 2011, Eq. 50).  This is exactly the
//! behaviour of [`SiamModel::green_function`], and
//! `SiamModel: Hybridization` delegates to it, so a discrete bath and a
//! user-supplied `G0` are interchangeable for the solver.
//!
//! The optional [`Hybridization::delta`] accessor returns the action
//! hybridization function of Gull et al. (2011), Eqs. (10) and (11),
//!
//! ```text
//! Delta(i omega_n) = sum_k V_k^2 / (i omega_n - eps_k),
//! G0(i omega_n)    = 1 / (i omega_n - eps_d - Delta(i omega_n)) ,
//! ```
//!
//! i.e. the sign that enters `G0^-1`.  For a finite bath that sign gives
//! `Delta(tau > 0) = sum_k V_k^2 exp(-eps_k tau) (n_k - 1)` and
//! `Delta(0^-) = sum_k V_k^2 n_k`.  The CT-HYB modules ([`super::cthyb`],
//! [`super::multiorbital`]) build their determinant from the *mirrored*
//! argument, `M(tau) = -Delta(-tau) = sum_k V_k^2 G_k(-tau)`, which on
//! `0 < tau < beta` reads `sum_k V_k^2 (1 - n_k) exp(-eps_k (beta - tau))`.
//! This is **not** the negative of `Delta(tau)`: the two differ by a branch of
//! the antiperiodic continuation (a mirror), not by an overall sign, and only
//! the mirror reproduces exact diagonalization for a finite bath away from
//! particle-hole symmetry (see `QMC.rs/tests/impurity_delta_audit.rs`).
//!
//! # DMFT hand-off
//!
//! A DMFT self-consistency loop owns `Delta(i omega_n)` and therefore owns the
//! Matsubara transform that produces `G0(tau)` on its slice grid; this module
//! deliberately does not implement that transform (it is the host
//! self-consistency layer, not the impurity solver).  The loop wraps its
//! tabulated `G0` in a [`ClosureBath`] and hands it to
//! [`super::ctint_general::CtiGeneral`].  The closure path is exact: the
//! solver evaluates `G0` at whatever real `tau` a determinant entry needs, so
//! no interpolation of the bath is introduced by the interface itself.

use crate::impurity::ImpurityError;

use super::siam::{fermi, BathLevel, SiamModel};

/// Number of imaginary-time slices reported by an analytically defined bath.
///
/// A finite [`SiamModel`] bath is known in closed form, so it has no intrinsic
/// discretization.  It reports this constant so that
/// [`Hybridization::slice_taus`] and
/// [`Hybridization::green_function_on_slices`] still produce a usable default
/// measurement grid; the value matches the resolution typically used for a
/// DMFT bath at these temperatures and has no physical meaning of its own.
pub const ANALYTIC_BATH_SLICES: usize = 1024;

/// Reduce an imaginary time to the fundamental domain of an antiperiodic
/// function.
///
/// Returns `(time, sign)` with `time` in `[0, beta)` and
/// `f(tau) = sign * f(time)` for any `f` obeying `f(tau + beta) = -f(tau)`.
/// The arithmetic mirrors [`SiamModel::green_function`] so that a discrete
/// bath and a closure bath reduce times identically.
pub fn reduce_time(tau: f64, beta: f64) -> (f64, f64) {
    let shifts = (tau / beta).floor() as i64;
    let time = tau.rem_euclid(beta);
    let sign = if shifts.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    (time, sign)
}

/// Exact action hybridization function of a finite bath.
///
/// `Delta(tau)` in the convention of Gull et al. (2011), Eqs. (10)-(11):
/// `Delta(i omega_n) = sum_k V_k^2 / (i omega_n - eps_k)` continued to
/// imaginary time, with the antiperiodic branch and
/// `Delta(0^-) = sum_k V_k^2 n_k`:
///
/// ```text
/// Delta(tau > 0) = sum_k V_k^2 exp(-eps_k tau) (n_k - 1)
/// Delta(0^-)     = sum_k V_k^2 n_k
/// ```
///
/// This is the exact difference between the isolated-impurity and the
/// dressed inverse Green's function: `Delta = g0^-1 - G0^-1` in frequency
/// space, so `G0 = 1/(i omega_n - eps_d - Delta)` holds identically for a
/// finite bath.
pub fn discrete_bath_delta(bath: &[BathLevel], beta: f64, tau: f64) -> f64 {
    let (time, sign) = reduce_time(tau, beta);
    if time.abs() < 1e-12 {
        let equal_time: f64 = bath
            .iter()
            .map(|level| level.coupling * level.coupling * fermi(level.energy, beta))
            .sum();
        return sign * equal_time;
    }
    let value: f64 = bath
        .iter()
        .map(|level| {
            level.coupling
                * level.coupling
                * (-level.energy * time).exp()
                * (fermi(level.energy, beta) - 1.0)
        })
        .sum();
    sign * value
}

/// A bath described by its non-interacting impurity Green's function
/// `G0(tau)`.
///
/// The trait is deliberately tiny and `dyn`-free: implementors are used as a
/// generic parameter of [`super::ctint_general::CtiGeneral`], so every
/// proposal dispatches statically.
///
/// # Contract
///
/// * [`green_function`](Hybridization::green_function) accepts *any* real
///   `tau` and applies the antiperiodic continuation
///   `G0(tau + beta) = -G0(tau)` itself; callers pass raw differences
///   `tau_i - tau_j` that may lie in `(-beta, beta)`.
/// * `G0(0) = G0(0^-) = <n_d>_0` (the CT-INT diagonal convention).
/// * `|G0(tau)| <= 1` for a single-orbital impurity, because the spectral
///   weights of the impurity orbital sum to one.
/// * The bath is immutable for the lifetime of a solver: `beta`, `slices`,
///   and `green_function` must not depend on the number of sweeps already
///   performed.
pub trait Hybridization {
    /// Inverse temperature `beta`.
    fn beta(&self) -> f64;

    /// Number of imaginary-time slices the bath is described on.
    ///
    /// CT-INT is continuous in `tau` and never discretizes the interval, so
    /// this is not a Monte Carlo parameter: it is the grid size of the
    /// caller's bath (the DMFT slice count) and the default measurement
    /// resolution used by [`Hybridization::slice_taus`] and
    /// [`Hybridization::green_function_on_slices`].  Must be at least one.
    fn slices(&self) -> usize;

    /// Non-interacting impurity Green's function `G0(tau)`.
    ///
    /// See the trait-level contract for the boundary and continuation
    /// conventions.
    fn green_function(&self, tau: f64) -> f64;

    /// `G0(0^-) = <n_d>_0`, the equal-time value used on the diagonal of the
    /// CT-INT determinant matrix.
    fn equal_time_less(&self) -> f64 {
        self.green_function(0.0)
    }

    /// Midpoint `tau` of one slice, `(slice + 1/2) * beta / slices`.
    ///
    /// Panics only if `slice >= slices()`; the caller owns the range.
    fn slice_tau(&self, slice: usize) -> f64 {
        (slice as f64 + 0.5) * self.beta() / self.slices() as f64
    }

    /// Midpoints of all slices, in increasing `tau` order.
    fn slice_taus(&self) -> Vec<f64> {
        (0..self.slices())
            .map(|slice| self.slice_tau(slice))
            .collect()
    }

    /// `G0` on the slice midpoint grid, in increasing `tau` order.
    fn green_function_on_slices(&self) -> Vec<f64> {
        (0..self.slices())
            .map(|slice| self.green_function(self.slice_tau(slice)))
            .collect()
    }

    /// Action hybridization function `Delta(tau)` (see
    /// [`discrete_bath_delta`]), or `None` when the bath is only known
    /// through `G0`.
    ///
    /// `Delta` is not needed by CT-INT, which works with `G0` directly; the
    /// accessor exists so that a DMFT loop can read back the object it
    /// supplied and so that the `G0` <-> `Delta` relation can be validated.
    /// Converting a bare `Delta` into `G0` requires the Matsubara transform
    /// and is left to the caller.
    fn delta(&self, _tau: f64) -> Option<f64> {
        None
    }
}

impl Hybridization for SiamModel {
    fn beta(&self) -> f64 {
        SiamModel::beta(self)
    }

    fn slices(&self) -> usize {
        ANALYTIC_BATH_SLICES
    }

    fn green_function(&self, tau: f64) -> f64 {
        SiamModel::green_function(self, tau)
    }

    fn equal_time_less(&self) -> f64 {
        SiamModel::equal_time_less(self)
    }

    fn delta(&self, tau: f64) -> Option<f64> {
        Some(discrete_bath_delta(self.bath(), SiamModel::beta(self), tau))
    }
}

/// A bath supplied as a user closure for `G0` on `[0, beta)`.
///
/// This is the DMFT hand-off: the self-consistency loop tabulates (or
/// otherwise evaluates) `G0(tau)` and passes it in.  The closure is evaluated
/// once per `G0` value the solver needs, so no interpolation, resampling, or
/// heap traffic is introduced by the wrapper; the antiperiodic continuation
/// `G0(tau + beta) = -G0(tau)` is applied here.
///
/// The closure is only ever called with arguments in `[0, beta)`, with `0.0`
/// the special point that must return `G0(0^-) = <n_d>_0`.
#[derive(Debug, Clone)]
pub struct ClosureBath<F> {
    beta: f64,
    slices: usize,
    green: F,
}

impl<F: Fn(f64) -> f64> ClosureBath<F> {
    /// Construct a validated closure bath.
    ///
    /// Rejects a non-positive `beta`, a zero slice count, and a closure that
    /// returns a non-finite value or an out-of-range value at the four
    /// sample points `tau = 0, beta/4, beta/2, 3 beta/4`.  The range check is
    /// `|G0| <= 1`, which holds for every single-orbital impurity; it catches
    /// the common mistake of passing the hybridization function `Delta`
    /// (whose spectral weight is `sum_k V_k^2`) instead of `G0`.
    pub fn new(beta: f64, slices: usize, green: F) -> Result<Self, ImpurityError> {
        if !beta.is_finite() || beta <= 0.0 {
            return Err(ImpurityError::parameter(
                "beta",
                format!("must be finite and positive, got {beta}"),
            ));
        }
        if slices == 0 {
            return Err(ImpurityError::parameter("slices", "must be at least 1"));
        }
        for fraction in [0.0, 0.25, 0.5, 0.75] {
            let tau = fraction * beta;
            let value = green(tau);
            if !value.is_finite() {
                return Err(ImpurityError::parameter(
                    "green",
                    format!("G0({tau}) is not finite ({value})"),
                ));
            }
            if value.abs() > 1.0 + 1e-9 {
                return Err(ImpurityError::parameter(
                    "green",
                    format!(
                        "|G0({tau})| = {} exceeds 1; a single-orbital G0 is bounded by 1 \
                         (passing Delta instead of G0 is the usual cause)",
                        value.abs()
                    ),
                ));
            }
        }
        Ok(Self {
            beta,
            slices,
            green,
        })
    }

    /// The supplied closure on the fundamental domain.
    pub fn green(&self) -> &F {
        &self.green
    }
}

impl<F: Fn(f64) -> f64> Hybridization for ClosureBath<F> {
    fn beta(&self) -> f64 {
        self.beta
    }

    fn slices(&self) -> usize {
        self.slices
    }

    fn green_function(&self, tau: f64) -> f64 {
        let (time, sign) = reduce_time(tau, self.beta);
        sign * (self.green)(time)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 16-point Gauss-Legendre nodes and weights on `[-1, 1]` (positive half).
    const GL_PAIRS: [(f64, f64); 8] = [
        (0.09501250983763744, 0.18945061045506847),
        (0.2816035507792589, 0.1826034150449236),
        (0.45801677765722737, 0.16915651939500256),
        (0.6178762444026438, 0.14959598881657682),
        (0.755404408355003, 0.12462897125553395),
        (0.8656312023878318, 0.0951585116824929),
        (0.9445750230732326, 0.06225352393864778),
        (0.9894009349916499, 0.02715245941175406),
    ];

    /// Composite Gauss-Legendre quadrature of a complex-valued integrand on
    /// `[0, beta]`.
    ///
    /// The integrands below are sums of a few exponentials, so eight
    /// subintervals with 16 nodes each are exact to roundoff; the rule is
    /// used instead of numerical differentiation or series truncation so the
    /// Matsubara check has no quadrature error of its own.
    fn integrate(integrand: impl Fn(f64) -> (f64, f64), beta: f64) -> (f64, f64) {
        const SUBINTERVALS: usize = 8;
        let mut total = (0.0, 0.0);
        for subinterval in 0..SUBINTERVALS {
            let left = subinterval as f64 * beta / SUBINTERVALS as f64;
            let right = (subinterval + 1) as f64 * beta / SUBINTERVALS as f64;
            let half = 0.5 * (right - left);
            let center = 0.5 * (right + left);
            let mut accumulate = |node: f64, weight: f64| {
                let (re, im) = integrand(center + half * node);
                total.0 += half * weight * re;
                total.1 += half * weight * im;
            };
            for (node, weight) in GL_PAIRS {
                accumulate(node, weight);
                accumulate(-node, weight);
            }
        }
        total
    }

    /// `exp(i omega_n tau)` split into real and imaginary parts.
    fn phase(omega: f64, tau: f64) -> (f64, f64) {
        (f64::cos(omega * tau), f64::sin(omega * tau))
    }

    /// `1 / (re + i im)` split into real and imaginary parts.
    fn reciprocal(re: f64, im: f64) -> (f64, f64) {
        let norm = re * re + im * im;
        (re / norm, -im / norm)
    }

    fn two_level_model() -> SiamModel {
        SiamModel::new(
            -0.4,
            1.2,
            2.0,
            vec![
                BathLevel::new(0.2, 0.4).expect("bath"),
                BathLevel::new(-0.6, 0.25).expect("bath"),
            ],
        )
        .expect("model")
    }

    #[test]
    fn trait_green_function_is_the_model_green_function() {
        let model = two_level_model();
        let taus = [
            -1.7, -1.0, -0.25, -1e-9, 0.0, 1e-9, 0.3, 0.9, 1.5, 1.999_999, 2.0, 2.4, 5.3,
        ];
        for tau in taus {
            let from_trait = Hybridization::green_function(&model, tau);
            let from_model = model.green_function(tau);
            assert_eq!(
                from_trait.to_bits(),
                from_model.to_bits(),
                "G0({tau}) diverged"
            );
        }
        assert_eq!(
            Hybridization::equal_time_less(&model).to_bits(),
            model.equal_time_less().to_bits()
        );
        assert!(
            (Hybridization::green_function(&model, 0.0) - model.equal_time_less()).abs() < 1e-15
        );
    }

    #[test]
    fn discrete_bath_delta_reconstructs_the_matsubara_green_function() {
        // Gull et al. (2011), Eqs. (10)-(11): Delta(i w) = sum_k V^2/(i w - eps)
        // and G0(i w) = 1/(i w - eps_d - Delta(i w)).  Both sides are computed
        // independently: the left from the tau representations
        // (`discrete_bath_delta` and `SiamModel::green_function`), the right
        // from the level list alone.
        let model = two_level_model();
        let beta = model.beta();
        // Delta(i omega) = sum_k V_k^2 / (i omega - eps_k).
        let level_delta = |omega: f64| {
            model.bath().iter().fold((0.0, 0.0), |accumulated, level| {
                let (re, im) = reciprocal(-level.energy, omega);
                let weight = level.coupling * level.coupling;
                (accumulated.0 + weight * re, accumulated.1 + weight * im)
            })
        };
        for index in 0..4 {
            let omega = (2 * index + 1) as f64 * std::f64::consts::PI / beta;
            let (delta_re, delta_im) = integrate(
                |tau| {
                    let (phase_re, phase_im) = phase(omega, tau);
                    let value = discrete_bath_delta(model.bath(), beta, tau);
                    (phase_re * value, phase_im * value)
                },
                beta,
            );
            let (exact_re, exact_im) = level_delta(omega);
            assert!(
                (delta_re - exact_re).abs() < 1e-10 && (delta_im - exact_im).abs() < 1e-10,
                "omega_{index}: Delta = ({delta_re}, {delta_im}) vs ({exact_re}, {exact_im})"
            );

            let (green_re, green_im) = integrate(
                |tau| {
                    let (phase_re, phase_im) = phase(omega, tau);
                    let value = Hybridization::green_function(&model, tau);
                    (phase_re * value, phase_im * value)
                },
                beta,
            );
            // 1 / (i w - eps_d - Delta) with Delta = exact_re + i exact_im.
            let expected = reciprocal(-model.impurity_energy() - exact_re, omega - exact_im);
            assert!(
                (green_re - expected.0).abs() < 1e-10 && (green_im - expected.1).abs() < 1e-10,
                "omega_{index}: G0 = ({green_re}, {green_im}) vs ({}, {})",
                expected.0,
                expected.1
            );
        }
    }

    #[test]
    fn delta_respects_the_boundary_and_continuation_conventions() {
        let model = two_level_model();
        let beta = model.beta();
        let delta = |tau: f64| discrete_bath_delta(model.bath(), beta, tau);
        let equal_time: f64 = model
            .bath()
            .iter()
            .map(|level| level.coupling * level.coupling * fermi(level.energy, beta))
            .sum();
        assert!((delta(0.0) - equal_time).abs() < 1e-15);
        assert!(delta(0.0) > 0.0, "Delta(0^-) = sum_k V^2 n_k > 0");
        for tau in [0.13, 0.55, 1.0, 1.77] {
            assert!((delta(tau + beta) + delta(tau)).abs() < 1e-12);
            assert!((delta(tau - beta) + delta(tau)).abs() < 1e-12);
            assert!(delta(tau) < 0.0, "Delta(tau > 0) < 0 for repulsive U");
        }
        // The positive-time branch is continuous into `tau -> 0^+` and equals
        // `sum_k V_k^2 (n_k - 1)` there.
        let positive_limit: f64 = model
            .bath()
            .iter()
            .map(|level| level.coupling * level.coupling * (fermi(level.energy, beta) - 1.0))
            .sum();
        assert!((delta(1e-9) - positive_limit).abs() < 1e-9);
        // The jump at tau = 0 is exactly the spectral weight sum_k V_k^2.
        let weight: f64 = model
            .bath()
            .iter()
            .map(|level| level.coupling * level.coupling)
            .sum();
        assert!((delta(0.0) - delta(1e-9) - weight).abs() < 1e-9);
    }

    #[test]
    fn closure_bath_reproduces_the_discrete_bath() {
        let model = two_level_model();
        let bath = ClosureBath::new(model.beta(), 64, |tau| model.green_function(tau))
            .expect("closure bath");
        assert_eq!(bath.beta(), model.beta());
        assert_eq!(bath.slices(), 64);
        for tau in [-1.3, -1e-9, 0.0, 1e-9, 0.37, 1.2, 2.0, 3.1] {
            let closure = bath.green_function(tau);
            let exact = model.green_function(tau);
            assert!(
                (closure - exact).abs() < 1e-14,
                "G0({tau}): closure {closure} vs model {exact}"
            );
        }
        let taus = bath.slice_taus();
        assert_eq!(taus.len(), 64);
        assert!((taus[0] - 0.5 * model.beta() / 64.0).abs() < 1e-15);
        assert!(taus.windows(2).all(|pair| pair[0] < pair[1]));
        assert!((taus[63] - (63.5) * model.beta() / 64.0).abs() < 1e-12);
        assert_eq!(bath.green_function_on_slices().len(), 64);
        assert!(bath.delta(0.5).is_none());
        assert!(model.delta(0.5).is_some());
    }

    #[test]
    fn closure_bath_rejects_invalid_input() {
        assert!(ClosureBath::new(0.0, 16, |_| 0.0).is_err());
        assert!(ClosureBath::new(-1.0, 16, |_| 0.0).is_err());
        assert!(ClosureBath::new(f64::NAN, 16, |_| 0.0).is_err());
        assert!(ClosureBath::new(1.0, 0, |_| 0.0).is_err());
        assert!(ClosureBath::new(1.0, 16, |_| f64::NAN).is_err());
        // Passing the hybridization function instead of G0 is the classic
        // unit error; its spectral weight exceeds one.
        assert!(ClosureBath::new(1.0, 16, |_| 2.5).is_err());
        assert!(ClosureBath::new(1.0, 16, |tau| -0.5 * tau).is_ok());
    }

    #[test]
    fn reduce_time_is_antiperiodic() {
        let beta = 2.5;
        for tau in [-7.3, -2.5, -0.4, 0.0, 0.4, 2.5, 5.1, 7.5] {
            let (time, sign) = reduce_time(tau, beta);
            assert!((0.0..beta).contains(&time), "tau {tau} -> {time}");
            let shifts = ((tau - time) / beta).round() as i64;
            assert!((tau - (time + shifts as f64 * beta)).abs() < 1e-12);
            let expected_sign = if shifts.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            assert_eq!(sign, expected_sign, "tau {tau}");
        }
        assert_eq!(reduce_time(0.0, beta), (0.0, 1.0));
        assert_eq!(reduce_time(beta, beta), (0.0, -1.0));
        assert_eq!(reduce_time(2.0 * beta, beta), (0.0, 1.0));
        assert_eq!(reduce_time(-beta, beta), (0.0, -1.0));
    }
}
