//! Steady-state inchworm (IQMC) prototype: single-orbital Anderson impurity.
//!
//! This module is a research prototype for the *direct steady-state*
//! inchworm Monte Carlo formulation of Erpenbeck, Gull, and Cohen,
//! "Quantum Monte Carlo Method in the Steady State", Phys. Rev. Lett. **130**,
//! 186301 (2023), Sec. "Inchworm Monte Carlo method in the steady state"
//! (local copy: `docs/ref/md/monte-carlo/Erpenbeck Gull Cohen - 2023 - Quantum
//! monte carlo method in the steady state.md`, lines 29-57).
//!
//! The paper's central object is the restricted propagator between two times
//! on opposite branches of the Keldysh contour,
//!
//! ```text
//! Phi_alpha^beta(t, t') = Tr_B { rho_B <alpha| e^{iHt} |beta><beta| e^{-iHt'} |alpha> }
//! ```
//!
//! (line 31), whose steady-state form depends only on `t - t'` and is a fixed
//! point of the inchworm map `F_inch` (Eq. (2), lines 43-49). We work directly
//! in that steady-state (time-difference) representation: every object in this
//! module is a function of `dt = t - t'` on a uniform contour time grid, and
//! every self-consistency is a fixed-point iteration in that representation.
//!
//! The retarded Green function and the spectral function follow the paper's
//! conventions (line 53): `G^r(dt) = -i theta(dt) <{d(dt), d^dag(0)}>` and
//! `A(eps) = -Im G^r(eps)`; here [`SteadyInchworm::spectral_function`] returns
//! `-Im G^r / pi`, so that `integral A d(omega) = 1` per spin. The paper's
//! figure uses the unnormalised `-Im G^r`.
//!
//! # Conventions
//!
//! * Hamiltonian `H = eps_0 n + U n_up n_down + sum_k eps_k a_k^dag a_k
//!   + sum_{k,sigma} (V_k a_k^dag d_sigma + h.c.)`, with the hybridisation
//!   strength `Gamma(eps) = 2 pi sum_k |V_k|^2 delta(eps - eps_k)` of line 55.
//! * Retarded hybridisation self-energy `Sigma^r(omega) = sum_k |V_k|^2 /
//!   (omega - eps_k + i0^+)`, so `-2 Im Sigma^r(omega) = Gamma(omega)`. Two
//!   bath shapes are available:
//!   - [`BathShape::WideBand`]: `Gamma(omega) = Gamma`, `Sigma^r = -i Gamma/2`;
//!   - [`BathShape::Lorentzian`]: `Gamma(omega) = Gamma D^2/(omega^2 + D^2)`,
//!     `Sigma^r(omega) = (Gamma D/2)/(omega + i D)`, i.e. a finite band with a
//!     closed-form Kramers-Kronig partner. `D -> infinity` is the wide-band
//!     limit, so the finite-band case is a controlled discretisation of the
//!     paper's Benchmark I.
//! * Lesser/greater components obey the fluctuation-dissipation relation of the
//!   equilibrium bath, `Sigma^<(omega) = i Gamma(omega) f(omega)`,
//!   `A^<(omega) = 2 pi i f(omega) rho(omega)` for a fermionic correlator with
//!   spectral density `rho = -Im G^r/pi`, and `f` the Fermi function at the
//!   bath temperature `T`. The single-bath, zero-bias steady state is an
//!   equilibrium state, so FDT holds for all correlators used here.
//!
//! # What is implemented, what is exact, what is missing
//!
//! [`SteadyInchworm`] is the deliverable of this prototype. It solves the
//! time-difference Keldysh Dyson equation
//! `G^r = G_free^r + G_free^r * Sigma^r * G^r` (and the Keldysh component
//! `G^< = G^r Sigma^< G^a`) by sequential convolution in `dt` on the contour
//! grid, with the self-consistency skeleton of Eq. (2) wrapped around it: the
//! map `G -> Dyson(Sigma[G])` is iterated with linear mixing and a tracked
//! fixed-point defect, and both the propagator and the density are independent
//! of the initial guess (test 3).
//!
//! The self-energy closure currently contains exactly two terms:
//!
//! * the **exact one-loop hybridisation self-energy** `Sigma^r_hyb(omega)`,
//!   inserted to all orders by the Dyson equation;
//! * the **static (first-order, Hartree) interaction vertex**
//!   `Sigma_U = U <n_(sigma)>`, which makes the fixed point non-trivial.
//!
//! Consequences:
//!
//! * `U = 0` is **exact** up to contour discretisation. The hybridisation
//!   expansion is resummed to all orders, which is the infinite-order limit of
//!   the inchworm map for a noninteracting impurity. This is the required
//!   benchmark milestone and it is validated below (tests 1, 2 and 4) against
//!   the analytic `G^r(omega) = 1/(omega - eps_0 + i Gamma/2)` (paper Fig. 1)
//!   and against the closed-form finite-band Dyson solution.
//! * `U > 0` retains only the static vertex. Finite-`U` checks below are the
//!   exact sum rules (`integral A = 1`, first spectral moment
//!   `eps_0 + U <n_(sigma)>`), never a comparison of spectral *shape*.
//! * The implemented closure preserves the fluctuation-dissipation relation
//!   exactly. The hybridisation part is the exact one-loop
//!   `Sigma^< = i Gamma f`; the Hartree part is a static, real potential, which
//!   carries no Keldysh weight (`Sigma^> - Sigma^< = Sigma^r - Sigma^a = 0`), so
//!   inserting it as a real energy in the free propagator is consistent. No
//!   unvalidated `(>,<)` decomposition enters the physical Green function.
//!
//! # What is *not* implemented (the blocked part of F6-W2)
//!
//! The paper's inchworm map `F_inch` operates on the Fock-space restricted
//! propagators `Phi_alpha^beta(dt)` of line 31. Implementing it needs three
//! ingredients, none of which this run could anchor in the local literature
//! corpus (`docs/ref/md` holds the Letter only; the Supplemental Material
//! [83], where the diagrammatic representation, the proper-diagram notion and
//! the normalisation are derived, is not part of the corpus):
//!
//! 1. the Keldysh decomposition of the proper hybridisation self-energy of a
//!    *restricted* (Fock-space) propagator, i.e. the `(>,<)` components of the
//!    pointwise product of two contour-ordered Green functions together with
//!    the fermion-loop signs. The naive component-wise rule
//!    `Sigma^</> = (V^2 g)^</> Phi^</>`, evaluated with both factors obeying the
//!    fermionic fluctuation-dissipation relation
//!    (`G^< = 2 pi i f rho`, `G^> = -2 pi i (1-f) rho`), gives
//!    `Sigma^>(omega)/Sigma^<(omega) = +e^{beta omega}`, whereas a fermionic
//!    self-energy satisfies `-e^{beta omega}`. The missing sign (or an
//!    equivalent convention in the diagrammatic rules) is exactly what the
//!    Supplemental Material [83] fixes, and without that anchor we could not
//!    decide which version is correct. Rather than ship an unvalidated KMS
//!    structure we left the layer out.
//! 2. the closing of that expansion into the physical `G` (the two-particle
//!    restricted propagator / vertex) and the pseudo-particle
//!    partition-function normalisation `Z` that fixes its absolute scale.
//! 3. the crossing (OCA) class and the inchworm-proper resummation, which the
//!    paper needs at order 15 (propagator) / 9 (Green function) for the Kondo
//!    benchmark `U = 8 Gamma`, `T = 1e-8 Gamma` (Fig. 2 caption).
//!
//! Consequently this module contains **no** NCA/OCA restricted-propagator
//! solver: the `F_inch` fixed point, the diagram-order truncation and the
//! Kondo regime are open. What remains is the validated noninteracting
//! steady-state Keldysh solver plus a self-energy closure point that a future
//! run can populate with anchored diagrams.
//!
//! # Further limitations
//!
//! * The static interaction vertex cannot produce Hubbard bands. At `U > 0`
//!   the spectrum is a single hybridisation-broadened resonance displaced by
//!   `U <n>`, so this is not a correlated-spectrum solver. In particular the
//!   `Gamma -> 0` atomic limit is *wrong* (one peak instead of weight
//!   `1 - <n>` at `eps_0` and `<n>` at `eps_0 + U`).
//! * No Kondo physics: the prototype has no beyond-Hartree interaction
//!   resummation, so nothing here reproduces the Friedel sum rule
//!   `Im G^r(0) = -1/Gamma` or the Abrikosov-Suhl resonance. The Kondo scale
//!   [`SteadyInchwormModel::kondo_temperature_estimate`] is exposed only to
//!   document the regime in which the missing diagrams would matter.
//! * Monte Carlo sampling is absent: this is the deterministic skeleton of the
//!   algorithm (representation, contour convolutions, fixed-point structure),
//!   not a sampled IQMC estimator. There is no dynamical sign problem to
//!   report and there are no stochastic error bars. The computational cost is
//!   `O(steps^2)` per Dyson solve from the direct convolution and transform
//!   sums.

use std::f64::consts::{PI, TAU};

use nalgebra::Complex;

use super::SteadyError;

/// Complex scalar used throughout this module.
type C = Complex<f64>;

/// Fermi-Dirac distribution, clipped far from the Fermi level so that the
/// exponential cannot overflow.
pub(super) fn fermi_dirac(omega: f64, temperature: f64) -> f64 {
    let x = omega / temperature;
    if x > 60.0 {
        0.0
    } else if x < -60.0 {
        1.0
    } else {
        1.0 / (1.0 + x.exp())
    }
}

/// Uniform grid of contour time differences and of the conjugate frequencies.
///
/// Times are `t_m = m dt` for `m = 0 .. steps-1`; frequencies are the discrete
/// Fourier lattice `omega_k = 2 pi k / (steps dt)`, wrapped to
/// `[-pi/dt, pi/dt)`. With the Fourier convention
/// `F(omega) = integral dt e^{+i omega t} F(t)` a retarded propagator
/// `F^r(t) = -i e^{-i e t - gamma t} theta(t)` transforms to
/// `1/(omega - e + i gamma)`, matching the paper's `G^r(omega)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeldyshGrid {
    dt: f64,
    steps: usize,
}

impl KeldyshGrid {
    /// Validate a grid. `dt` must be positive and finite; `steps` must lie in
    /// `16..=16384` (the transform is a direct `O(steps^2)` sum).
    pub fn new(dt: f64, steps: usize) -> Result<Self, SteadyError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(SteadyError::parameter("dt", "must be finite and positive"));
        }
        if !(16..=16384).contains(&steps) {
            return Err(SteadyError::parameter(
                "steps",
                "must lie between 16 and 16384",
            ));
        }
        Ok(Self { dt, steps })
    }

    /// Time step `dt`.
    pub const fn dt(&self) -> f64 {
        self.dt
    }

    /// Number of grid points.
    pub const fn steps(&self) -> usize {
        self.steps
    }

    /// Largest retained time difference, `(steps - 1) dt`.
    pub fn duration(&self) -> f64 {
        (self.steps - 1) as f64 * self.dt
    }

    /// Grid time `t_m`.
    pub fn time(&self, index: usize) -> f64 {
        index as f64 * self.dt
    }

    /// Frequency lattice spacing `2 pi / (steps dt)`.
    pub fn omega_spacing(&self) -> f64 {
        TAU / (self.steps as f64 * self.dt)
    }

    /// Frequency `omega_k`, wrapped to `[-pi/dt, pi/dt)`.
    pub fn frequency(&self, index: usize) -> f64 {
        let steps = self.steps as f64;
        let signed = if index <= self.steps / 2 {
            index as f64
        } else {
            index as f64 - steps
        };
        signed * TAU / (steps * self.dt)
    }

    /// The frequency lattice, in grid order.
    pub fn omega(&self) -> Vec<f64> {
        (0..self.steps).map(|index| self.frequency(index)).collect()
    }

    /// `e^{+i 2 pi j / steps}` lookup table for the direct transform.
    fn roots(&self) -> Vec<C> {
        let steps = self.steps as f64;
        (0..self.steps)
            .map(|j| C::from_polar(1.0, TAU * j as f64 / steps))
            .collect()
    }

    /// Causal transform `integral_0^{t_max} dt e^{+i omega t} f(t)` with the
    /// trapezoidal half weight at `t = 0`, appropriate for a function with the
    /// retarded jump `f(0^+) - f(0^-) = f(0^+)`.
    fn transform_causal(&self, values: &[C]) -> Vec<C> {
        debug_assert_eq!(values.len(), self.steps);
        let roots = self.roots();
        let mut out = vec![C::new(0.0, 0.0); self.steps];
        for (k, slot) in out.iter_mut().enumerate() {
            let mut sum = C::new(0.0, 0.0);
            if let Some((&first, rest)) = values.split_first() {
                sum += first * 0.5;
                for (m, &value) in rest.iter().enumerate() {
                    sum += value * roots[(k * (m + 1)) % self.steps];
                }
            }
            *slot = sum * self.dt;
        }
        out
    }
}

/// Shape of the bath hybridisation `Gamma(omega)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BathShape {
    /// Flat band in the wide-band limit: `Gamma(omega) = Gamma` and
    /// `Sigma^r(omega) = -i Gamma/2`. The retarded propagator then obeys a
    /// local-in-time Dyson equation and is exact on the grid.
    WideBand,
    /// Lorentzian band `Gamma(omega) = Gamma D^2/(omega^2 + D^2)` with
    /// half-width `bandwidth = D` and the closed-form Kramers-Kronig partner
    /// `Sigma^r(omega) = (Gamma D/2)/(omega + i D)`. The self-energy is
    /// nonlocal in time, `Sigma^r(t) = -i (Gamma D/2) e^{-D t} theta(t)`, so
    /// this shape exercises the convolution kernel of the Dyson solver.
    Lorentzian {
        /// Half-width `D` of the band.
        bandwidth: f64,
    },
}

/// Validated single-orbital Anderson / resonant-level model on a steady-state
/// Keldysh contour.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SteadyInchwormModel {
    epsilon_0: f64,
    interaction: f64,
    gamma: f64,
    temperature: f64,
    channels: usize,
    bath: BathShape,
    grid: KeldyshGrid,
}

impl SteadyInchwormModel {
    /// Build a spin-degenerate (two-channel), wide-band model.
    ///
    /// * `epsilon_0` - on-site energy;
    /// * `interaction` - Hubbard `U` (may be zero);
    /// * `gamma` - per-spin hybridisation strength `Gamma`;
    /// * `temperature` - bath temperature `T` (must be positive: the
    ///   steady-state FDT closes the Keldysh components);
    /// * `grid` - contour time grid.
    pub fn new(
        epsilon_0: f64,
        interaction: f64,
        gamma: f64,
        temperature: f64,
        grid: KeldyshGrid,
    ) -> Result<Self, SteadyError> {
        let model = Self {
            epsilon_0,
            interaction,
            gamma,
            temperature,
            channels: 2,
            bath: BathShape::WideBand,
            grid,
        };
        model.validate()?;
        Ok(model)
    }

    /// Spinless (single-channel) resonant level: one hybridisation channel, one
    /// electronic state, so `U` must vanish. The per-spin Green function is
    /// identical to the two-channel noninteracting one; the single channel is
    /// the case in which the non-crossing class of the hybridisation expansion
    /// would be complete, so it is the natural first target for the missing
    /// restricted-propagator layer.
    pub fn spinless(
        epsilon_0: f64,
        gamma: f64,
        temperature: f64,
        grid: KeldyshGrid,
    ) -> Result<Self, SteadyError> {
        let model = Self {
            epsilon_0,
            interaction: 0.0,
            gamma,
            temperature,
            channels: 1,
            bath: BathShape::WideBand,
            grid,
        };
        model.validate()?;
        Ok(model)
    }

    /// Replace the wide band by a Lorentzian band of half-width `bandwidth`.
    pub fn with_lorentzian_band(mut self, bandwidth: f64) -> Result<Self, SteadyError> {
        self.bath = BathShape::Lorentzian { bandwidth };
        self.validate()?;
        Ok(self)
    }

    /// Validate all parameters. Called by every constructor and builder.
    pub fn validate(&self) -> Result<(), SteadyError> {
        if !self.epsilon_0.is_finite() {
            return Err(SteadyError::parameter("epsilon_0", "must be finite"));
        }
        if !self.interaction.is_finite() || self.interaction < 0.0 {
            return Err(SteadyError::parameter(
                "interaction",
                "must be finite and non-negative",
            ));
        }
        if !self.gamma.is_finite() || self.gamma <= 0.0 {
            return Err(SteadyError::parameter(
                "gamma",
                "must be finite and positive (a steady state requires damping)",
            ));
        }
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return Err(SteadyError::parameter(
                "temperature",
                "must be finite and positive",
            ));
        }
        if !matches!(self.channels, 1 | 2) {
            return Err(SteadyError::parameter(
                "channels",
                "must be 1 (spinless) or 2 (spin degenerate)",
            ));
        }
        if self.channels == 1 && self.interaction != 0.0 {
            return Err(SteadyError::parameter(
                "interaction",
                "a single hybridisation channel cannot carry a Hubbard interaction",
            ));
        }
        if let BathShape::Lorentzian { bandwidth } = self.bath {
            if !bandwidth.is_finite() || bandwidth <= 0.0 {
                return Err(SteadyError::parameter(
                    "bandwidth",
                    "must be finite and positive",
                ));
            }
        }
        Ok(())
    }

    /// On-site energy `epsilon_0`.
    pub const fn epsilon_0(&self) -> f64 {
        self.epsilon_0
    }

    /// Hubbard interaction `U`.
    pub const fn interaction(&self) -> f64 {
        self.interaction
    }

    /// Per-spin hybridisation strength `Gamma`.
    pub const fn gamma(&self) -> f64 {
        self.gamma
    }

    /// Bath temperature `T`.
    pub const fn temperature(&self) -> f64 {
        self.temperature
    }

    /// Number of spin channels (1 or 2).
    pub const fn channels(&self) -> usize {
        self.channels
    }

    /// Bath shape.
    pub const fn bath(&self) -> BathShape {
        self.bath
    }

    /// Contour time grid.
    pub const fn grid(&self) -> KeldyshGrid {
        self.grid
    }

    /// Exact retarded hybridisation self-energy
    /// `Sigma^r(omega) = sum_k |V_k|^2/(omega - eps_k + i0^+)`.
    pub fn hybridisation_retarded(&self, omega: f64) -> C {
        match self.bath {
            BathShape::WideBand => C::new(0.0, -0.5 * self.gamma),
            BathShape::Lorentzian { bandwidth } => {
                C::new(0.5 * self.gamma * bandwidth, 0.0) / C::new(omega, bandwidth)
            }
        }
    }

    /// Hybridisation strength `Gamma(omega) = -2 Im Sigma^r(omega)` (line 55 of
    /// the paper).
    pub fn hybridisation_width(&self, omega: f64) -> f64 {
        match self.bath {
            BathShape::WideBand => self.gamma,
            BathShape::Lorentzian { bandwidth } => {
                self.gamma * bandwidth * bandwidth / (omega * omega + bandwidth * bandwidth)
            }
        }
    }

    /// Lesser hybridisation self-energy at equilibrium,
    /// `Sigma^<(omega) = i Gamma(omega) f(omega)`.
    pub fn hybridisation_lesser(&self, omega: f64) -> C {
        C::new(
            0.0,
            self.hybridisation_width(omega) * fermi_dirac(omega, self.temperature),
        )
    }

    /// Local-in-time part of the retarded self-energy,
    /// `-i Gamma_local/2`, absorbed analytically into the free propagator.
    fn local_width(&self) -> f64 {
        match self.bath {
            BathShape::WideBand => self.gamma,
            BathShape::Lorentzian { .. } => 0.0,
        }
    }

    /// Nonlocal retarded self-energy kernel `Sigma^r(t)`, zero for the wide
    /// band.
    fn memory_kernel(&self, t: f64) -> C {
        match self.bath {
            BathShape::WideBand => C::new(0.0, 0.0),
            BathShape::Lorentzian { bandwidth } => {
                C::new(0.0, -0.5 * self.gamma * bandwidth) * (-bandwidth * t).exp()
            }
        }
    }

    /// Exact retarded Green function of the noninteracting limit (`U = 0`),
    /// used as the analytic benchmark:
    /// `G^r(omega) = 1/(omega - epsilon_0 - Sigma^r_hyb(omega))`.
    pub fn noninteracting_retarded(&self, omega: f64) -> C {
        C::new(1.0, 0.0)
            / (C::new(omega - self.epsilon_0, 0.0) - self.hybridisation_retarded(omega))
    }

    /// Exact spectral function of the noninteracting limit,
    /// `A(omega) = -Im G^r(omega)/pi` with unit total weight.
    pub fn noninteracting_spectral(&self, omega: f64) -> f64 {
        -self.noninteracting_retarded(omega).im / PI
    }

    /// Haldane's estimate of the Kondo temperature,
    /// `k_B T_K = sqrt(Gamma U / 2) exp(-pi |eps_0| (eps_0 + U) / (Gamma U))`.
    ///
    /// Order-one accurate; used only to document when the NCA truncation of
    /// this prototype is expected to fail (`T` below a few `T_K`).
    pub fn kondo_temperature_estimate(&self) -> f64 {
        if self.interaction <= 0.0 {
            return 0.0;
        }
        let exponent = -PI * self.epsilon_0.abs() * (self.epsilon_0 + self.interaction)
            / (self.gamma * self.interaction);
        (0.5 * self.gamma * self.interaction).sqrt() * exponent.exp()
    }
}

/// Fixed-point iteration controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InchwormOptions {
    /// Linear mixing weight for the fixed-point update (`0 < mixing <= 1`).
    pub mixing: f64,
    /// Convergence tolerance on the fixed-point defect.
    pub tolerance: f64,
    /// Maximum number of fixed-point iterations.
    pub max_iterations: usize,
    /// Initial guess for the static interaction shift `U <n_sigma>`. The
    /// converged fixed point must not depend on it (see the convergence test).
    pub initial_shift: f64,
}

impl Default for InchwormOptions {
    fn default() -> Self {
        Self {
            mixing: 0.5,
            tolerance: 1e-10,
            max_iterations: 200,
            initial_shift: 0.0,
        }
    }
}

impl InchwormOptions {
    fn validate(&self) -> Result<(), SteadyError> {
        if !self.mixing.is_finite() || self.mixing <= 0.0 || self.mixing > 1.0 {
            return Err(SteadyError::parameter(
                "mixing",
                "must lie in (0, 1] for a convergent fixed-point map",
            ));
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(SteadyError::parameter(
                "tolerance",
                "must be finite and positive",
            ));
        }
        if self.max_iterations == 0 {
            return Err(SteadyError::parameter("max_iterations", "must be positive"));
        }
        if !self.initial_shift.is_finite() {
            return Err(SteadyError::parameter("initial_shift", "must be finite"));
        }
        Ok(())
    }
}

/// Steady-state impurity Green function from the time-difference Keldysh Dyson
/// equation.
#[derive(Debug, Clone)]
pub struct SteadyInchworm {
    model: SteadyInchwormModel,
    options: InchwormOptions,
    grid: KeldyshGrid,
    omega: Vec<f64>,
    retarded_time: Vec<C>,
    retarded_frequency: Vec<C>,
    lesser_frequency: Vec<C>,
    spectral: Vec<f64>,
    density: f64,
    hartree_shift: f64,
    residual: f64,
    residual_history: Vec<f64>,
    iterations: usize,
}

impl SteadyInchworm {
    /// Solve with the default [`InchwormOptions`].
    pub fn solve(model: SteadyInchwormModel) -> Result<Self, SteadyError> {
        Self::solve_with(model, InchwormOptions::default())
    }

    /// Solve the steady-state fixed point.
    ///
    /// The map is `G |-> Dyson(Sigma[G])` with
    /// `Sigma[G] = Sigma_hyb + U <n_sigma(G)>`; the density is the fixed-point
    /// variable, so the loop terminates when `U <n>` stops moving. Both the
    /// retarded propagator and the density are independent of the initial guess
    /// for a contractive map (see the convergence test below).
    pub fn solve_with(
        model: SteadyInchwormModel,
        options: InchwormOptions,
    ) -> Result<Self, SteadyError> {
        model.validate()?;
        options.validate()?;
        let grid = model.grid;
        let omega = grid.omega();

        // Fixed-point variable: the static interaction shift `Sigma_U = U <n>`.
        let mut hartree_shift = options.initial_shift;
        let mut iterations = 0;
        let mut residual_history: Vec<f64> = Vec::new();
        let mut retarded_time = solve_retarded(&model, hartree_shift);
        let mut spectral = spectral_from_retarded(&grid, &retarded_time);

        while iterations < options.max_iterations {
            iterations += 1;
            let density =
                integrate_spectral(&spectral, &omega, grid.omega_spacing(), model.temperature);
            let target = model.interaction * density;
            hartree_shift += options.mixing * (target - hartree_shift);
            // One Dyson solve per iteration: this is the inner (propagator)
            // level of the map; the outer level is the density fixed point.
            retarded_time = solve_retarded(&model, hartree_shift);
            spectral = spectral_from_retarded(&grid, &retarded_time);
            let defect = (hartree_shift
                - model.interaction
                    * integrate_spectral(
                        &spectral,
                        &omega,
                        grid.omega_spacing(),
                        model.temperature,
                    ))
            .abs();
            residual_history.push(defect);
            if defect <= options.tolerance {
                break;
            }
        }

        let density_final =
            integrate_spectral(&spectral, &omega, grid.omega_spacing(), model.temperature);
        let residual = residual_history.last().copied().unwrap_or(f64::NAN);
        let retarded_frequency = grid.transform_causal(&retarded_time);
        let lesser_frequency = retarded_frequency
            .iter()
            .zip(&omega)
            .map(|(&green, &energy)| {
                let sigma = model.hybridisation_lesser(energy);
                green * sigma * green.conj()
            })
            .collect();

        Ok(Self {
            model,
            options,
            grid,
            omega,
            retarded_time,
            retarded_frequency,
            lesser_frequency,
            spectral,
            density: density_final,
            hartree_shift,
            residual,
            residual_history,
            iterations,
        })
    }

    /// The model that was solved.
    pub const fn model(&self) -> &SteadyInchwormModel {
        &self.model
    }

    /// Options used for the solve.
    pub const fn options(&self) -> &InchwormOptions {
        &self.options
    }

    /// Contour grid.
    pub const fn grid(&self) -> KeldyshGrid {
        self.grid
    }

    /// Retarded Green function on the time grid, `G^r(t_m) = -i theta(t_m)
    /// <{d(t_m), d^dag(0)}>`, `m = 0..steps-1`.
    pub fn retarded_time_domain(&self) -> &[C] {
        &self.retarded_time
    }

    /// `G^r(t)` by linear interpolation; zero for `t < 0` and clamped to the
    /// last grid value beyond the grid.
    pub fn retarded_at(&self, t: f64) -> C {
        if t < 0.0 {
            return C::new(0.0, 0.0);
        }
        let position = t / self.grid.dt();
        let index = position.floor();
        let lower = index as usize;
        if lower + 1 >= self.grid.steps() {
            return self
                .retarded_time
                .last()
                .copied()
                .unwrap_or_else(|| C::new(0.0, 0.0));
        }
        let fraction = position - index;
        self.retarded_time[lower] * (1.0 - fraction) + self.retarded_time[lower + 1] * fraction
    }

    /// `G^r(omega)` on the frequency lattice (causal trapezoidal transform).
    pub fn retarded_frequency_domain(&self) -> &[C] {
        &self.retarded_frequency
    }

    /// `G^<(omega) = G^r(omega) Sigma^<(omega) G^a(omega)` on the frequency
    /// lattice.
    pub fn lesser_frequency_domain(&self) -> &[C] {
        &self.lesser_frequency
    }

    /// Frequency lattice, in grid order (wrapped to `[-pi/dt, pi/dt)`).
    pub fn omega(&self) -> &[f64] {
        &self.omega
    }

    /// Spectral function `A(omega) = -Im G^r(omega)/pi` on the frequency
    /// lattice, normalised to unit total weight per spin.
    pub fn spectral_function(&self) -> &[f64] {
        &self.spectral
    }

    /// Spectral function at an arbitrary frequency, by linear interpolation
    /// over the wrapped lattice. Returns a spectral density per unit frequency.
    pub fn spectral_function_at(&self, omega: f64) -> f64 {
        let spacing = self.grid.omega_spacing();
        let index = omega / spacing;
        let lower = index.floor();
        let lower = lower as isize;
        let fraction = index - lower as f64;
        let wrap = |k: isize| (k.rem_euclid(self.grid.steps() as isize)) as usize;
        let left = self.spectral[wrap(lower)];
        let right = self.spectral[wrap(lower + 1)];
        left * (1.0 - fraction) + right * fraction
    }

    /// Steady-state density `n_sigma = integral d(omega) A(omega) f(omega)`
    /// per spin.
    pub fn density(&self) -> f64 {
        self.density
    }

    /// Total density summed over spin channels, `channels * n_sigma`.
    pub fn total_density(&self) -> f64 {
        self.model.channels as f64 * self.density
    }

    /// Double occupancy implied by the static (Hartree) approximation,
    /// `n_up n_down = n_sigma^2`.
    pub fn double_occupancy(&self) -> f64 {
        self.density * self.density
    }

    /// Converged static interaction shift `Sigma_U = U <n_sigma>`.
    pub fn hartree_shift(&self) -> f64 {
        self.hartree_shift
    }

    /// Fixed-point defect `|Sigma_U - U <n_sigma>|` of the returned state.
    pub fn fixed_point_residual(&self) -> f64 {
        self.residual
    }

    /// Defect after each iteration of the fixed-point map. It must decrease
    /// monotonically for a contractive map (see the convergence test).
    pub fn residual_history(&self) -> &[f64] {
        &self.residual_history
    }

    /// Number of fixed-point iterations performed.
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// First spectral moment `integral d(omega) omega A(omega)`, which is
    /// exactly `epsilon_0 + U <n_(sigma)>` for the single-orbital Anderson
    /// model and is used as a finite-`U` anchor (see the convergence test).
    ///
    /// The `1/omega^2` tail of `A` makes the truncated moment converge only
    /// logarithmically, so on the default grid the value carries a
    /// `~10^-3`-level window error even when the propagator itself is exact.
    pub fn first_spectral_moment(&self) -> f64 {
        self.spectral
            .iter()
            .zip(&self.omega)
            .map(|(&weight, &energy)| weight * energy)
            .sum::<f64>()
            * self.grid.omega_spacing()
    }

    /// Total spectral weight on the grid, `integral d(omega) A(omega)`; exactly
    /// one per spin up to the finite frequency window.
    pub fn spectral_weight(&self) -> f64 {
        self.spectral.iter().sum::<f64>() * self.grid.omega_spacing()
    }
}

/// Retarded propagator of the local part of the self-energy,
/// `G^r(t) = -i e^{-i E t - width t/2} theta(t)`.
fn free_retarded(energy: f64, width: f64, t: f64) -> C {
    C::from_polar((-0.5 * width * t).exp(), -0.5 * PI - energy * t)
}

/// Solve `G^r = G_free^r + G_free^r * Sigma_mem^r * G^r` on the contour grid by
/// sequential trapezoidal convolution in the time difference.
///
/// The local piece `-i Gamma_local/2` of the hybridisation is absorbed exactly
/// into `G_free`, so the wide-band limit is reproduced without discretisation
/// error; only the nonlocal kernel `Sigma_mem^r(t)` is discretised (trapezoidal,
/// second order in `dt`).
fn solve_retarded(model: &SteadyInchwormModel, energy_shift: f64) -> Vec<C> {
    let grid = model.grid;
    let steps = grid.steps();
    let dt = grid.dt();
    let energy = model.epsilon_0 + energy_shift;
    let width = model.local_width();
    let kernel0 = model.memory_kernel(0.0);

    let kernel: Vec<C> = (0..steps)
        .map(|index| model.memory_kernel(grid.time(index)))
        .collect();
    let free: Vec<C> = (0..steps)
        .map(|index| free_retarded(energy, width, grid.time(index)))
        .collect();

    let mut green = vec![C::new(0.0, 0.0); steps];
    // Psi_m = (Sigma_mem * G)(t_m): the self-energy-dressed memory current.
    let mut current = vec![C::new(0.0, 0.0); steps];
    green[0] = free[0];

    for m in 1..steps {
        // Explicit trapezoidal part of Psi_m, including the half weight of the
        // left endpoint; the right endpoint (j = m) is handled implicitly.
        let mut psi = kernel[m] * green[0] * 0.5;
        for (j, &previous) in green.iter().enumerate().take(m).skip(1) {
            psi += kernel[m - j] * previous;
        }
        psi *= dt;

        // Explicit part of the outer convolution with G_free.
        let mut outer = free[m];
        for (j, &previous) in current.iter().enumerate().take(m).skip(1) {
            outer += free[m - j] * previous * dt;
        }

        // Implicit endpoint terms: Psi_m gains (dt/2) K(0) G_m, and the outer
        // convolution gains (dt/2) G_free(0) Psi_m with G_free(0) = -i.
        let numerator = outer - C::new(0.0, 0.5 * dt) * psi;
        let denominator = C::new(1.0, 0.0) + C::new(0.0, 0.25 * dt * dt) * kernel0;
        green[m] = numerator / denominator;
        current[m] = psi + kernel0 * green[m] * (0.5 * dt);
    }
    green
}

/// `A(omega) = -Im G^r(omega)/pi` from the causal transform of `G^r(t)`.
fn spectral_from_retarded(grid: &KeldyshGrid, retarded: &[C]) -> Vec<f64> {
    grid.transform_causal(retarded)
        .iter()
        .map(|green| -green.im / PI)
        .collect()
}

/// Trapezoidal density integral over the frequency lattice.
fn integrate_spectral(spectral: &[f64], omega: &[f64], spacing: f64, temperature: f64) -> f64 {
    spectral
        .iter()
        .zip(omega)
        .map(|(&weight, &energy)| weight * fermi_dirac(energy, temperature))
        .sum::<f64>()
        * spacing
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Wide-band, noninteracting resonant level: the paper's Benchmark I.
    fn benchmark_model(grid: KeldyshGrid) -> SteadyInchwormModel {
        SteadyInchwormModel::new(0.0, 0.0, 1.0, 1.0, grid).expect("valid benchmark model")
    }

    #[test]
    fn model_rejects_invalid_parameters() {
        let grid = KeldyshGrid::new(0.1, 256).expect("valid grid");
        assert!(KeldyshGrid::new(0.0, 256).is_err());
        assert!(KeldyshGrid::new(-0.1, 256).is_err());
        assert!(KeldyshGrid::new(0.1, 8).is_err());
        assert!(SteadyInchwormModel::new(0.0, 0.0, 0.0, 1.0, grid).is_err());
        assert!(SteadyInchwormModel::new(0.0, -1.0, 1.0, 1.0, grid).is_err());
        assert!(SteadyInchwormModel::new(0.0, 0.0, 1.0, 0.0, grid).is_err());
        assert!(SteadyInchwormModel::new(f64::NAN, 0.0, 1.0, 1.0, grid).is_err());
        assert!(SteadyInchwormModel::new(0.0, 0.0, 1.0, 1.0, grid)
            .and_then(|model| model.with_lorentzian_band(0.0))
            .is_err());
        // A single channel cannot carry a Hubbard interaction.
        assert!(SteadyInchwormModel::spinless(0.0, 1.0, 1.0, grid)
            .and_then(|model| {
                let mut broken = model;
                broken.interaction = 1.0;
                broken.validate()
            })
            .is_err());
        let options = InchwormOptions {
            mixing: 0.0,
            ..InchwormOptions::default()
        };
        assert!(options.validate().is_err());
    }

    /// Test 1: noninteracting resonant level, `U = eps_0 = 0`, wide band.
    ///
    /// The retarded Green function and the spectral function must reproduce the
    /// analytic Benchmark I result `G^r(omega) = 1/(omega + i Gamma/2)`,
    /// `A(omega) = (Gamma/2 pi)/(omega^2 + Gamma^2/4)` (paper Fig. 1 caption,
    /// wide-band limit of the flat band). The only error source is the contour
    /// discretisation: the local self-energy is exact on the grid, so what is
    /// tested is the causal Fourier transform and the Keldysh density integral.
    ///
    /// Measured with `dt = 0.05`, 2048 points, `Gamma = T = 1`:
    /// `max |A_grid - A_analytic| = 3.3e-5` for `|omega| <= 8`,
    /// `G^r(0) = -2.000104 i` against `-2 i`, spectral weight
    /// `0.9999999999999998`, density `0.4999969` against the exact `1/2`.
    #[test]
    fn noninteracting_resonant_level_matches_analytic() {
        let grid = KeldyshGrid::new(0.05, 2048).expect("valid grid");
        let model = benchmark_model(grid);
        let solver = SteadyInchworm::solve(model).expect("solve");

        // Time domain: exact free propagator, so the Dyson solver must be exact
        // to round-off for the wide band.
        for index in [0_usize, 1, 10, 100, 1000] {
            let t = grid.time(index);
            let analytic = C::from_polar((-0.5 * t).exp(), -0.5 * PI);
            let numeric = solver.retarded_at(t);
            assert!(
                (numeric - analytic).norm() < 1e-12,
                "G^r(t = {t}) = {numeric} but analytic value is {analytic}"
            );
        }

        // Spectral function: analytic Lorentzian at every grid point with
        // |omega| <= 8 Gamma (the frequency window is |omega| <= pi/dt = 62.8).
        let mut worst: f64 = 0.0;
        for (index, &energy) in solver.omega().iter().enumerate() {
            if energy.abs() > 8.0 {
                continue;
            }
            let analytic = 0.5 / (PI * (energy * energy + 0.25));
            worst = worst.max((solver.spectral_function()[index] - analytic).abs());
        }
        assert!(
            worst < 5.0e-4,
            "max |A_grid - A_analytic| = {worst} exceeds the contour tolerance"
        );

        // Keldysh side: the density at half filling is 1/2 at any temperature
        // by particle-hole symmetry.
        assert!(
            (solver.density() - 0.5).abs() < 2.0e-3,
            "density = {} is not half filling",
            solver.density()
        );

        // The spectral weight and the first moment are exact sum rules.
        assert!((solver.spectral_weight() - 1.0).abs() < 5.0e-3);
        let moment = solver.first_spectral_moment();
        assert!(
            moment.abs() < 5.0e-3,
            "first spectral moment {moment} should vanish at eps_0 = U = 0"
        );
        assert!(solver.fixed_point_residual() < 1e-12);
    }

    /// Test 2: `U = 0` with a finite `eps_0` and a finite (Lorentzian) band.
    ///
    /// The benchmark is the exact one-loop Dyson result of the noninteracting
    /// model, `G^r(omega) = 1/(omega - eps_0 - Sigma^r(omega))` with
    /// `Sigma^r(omega) = (Gamma D/2)/(omega + i D)`, which is analytic for this
    /// band shape. This exercises the nonlocal convolution kernel of the Dyson
    /// solver, unlike the wide-band case where the kernel is local in time.
    #[test]
    fn noninteracting_finite_level_matches_analytic() {
        let eps_0 = 0.5;
        let bandwidth = 8.0;
        let coarse = KeldyshGrid::new(0.05, 2048).expect("valid grid");
        let model = SteadyInchwormModel::new(eps_0, 0.0, 1.0, 1.0, coarse)
            .and_then(|model| model.with_lorentzian_band(bandwidth))
            .expect("valid model");
        let solver = SteadyInchworm::solve(model).expect("solve");

        let error = |solver: &SteadyInchworm| {
            let mut worst: f64 = 0.0;
            for (index, &energy) in solver.omega().iter().enumerate() {
                if energy.abs() > 6.0 {
                    continue;
                }
                worst = worst.max(
                    (solver.spectral_function()[index] - model.noninteracting_spectral(energy))
                        .abs(),
                );
            }
            worst
        };
        let coarse_error = error(&solver);

        // The spectral weight stays one: the Dyson solution has the exact
        // 1/omega high-frequency tail, so no weight is lost to the band.
        assert!((solver.spectral_weight() - 1.0).abs() < 5.0e-3);
        // The first moment is eps_0 = 0.5 for U = 0 (exact sum rule; the
        // missing tail beyond the frequency window is below 1e-3).
        let moment = solver.first_spectral_moment();
        assert!(
            (moment - eps_0).abs() < 5.0e-3,
            "first spectral moment {moment} should equal eps_0 = {eps_0}"
        );
        // Peak position: the interacting-free resonance sits at eps_0 up to the
        // real part of the hybridisation self-energy, Re Sigma^r(0.5) =
        // (Gamma D/2) 0.5/(0.25 + D^2) = 0.0621.
        let peak = solver
            .omega()
            .iter()
            .zip(solver.spectral_function())
            .filter(|(energy, _)| energy.abs() <= 6.0)
            .fold((0.0_f64, f64::MIN), |best, (&energy, &weight)| {
                if weight > best.1 {
                    (energy, weight)
                } else {
                    best
                }
            });
        let predicted = eps_0 + 0.5 * bandwidth / (0.25 + bandwidth * bandwidth);
        assert!(
            (peak.0 - predicted).abs() < 0.1,
            "peak at {} differs from the Dyson prediction {predicted}",
            peak.0
        );

        // Second-order convergence in dt at fixed total duration: halving dt
        // while doubling the number of points keeps the frequency lattice and
        // must reduce the error. Measured on this configuration: 6.87e-3 at
        // dt = 0.05 versus 1.74e-3 at dt = 0.025, a ratio of 3.95 close to the
        // trapezoidal value 4.
        let fine = KeldyshGrid::new(0.025, 4096).expect("valid grid");
        let fine_solver = SteadyInchworm::solve(
            SteadyInchwormModel::new(eps_0, 0.0, 1.0, 1.0, fine)
                .and_then(|model| model.with_lorentzian_band(bandwidth))
                .expect("valid model"),
        )
        .expect("solve");
        let fine_error = error(&fine_solver);
        assert!(
            fine_error < 0.35 * coarse_error.max(1e-6),
            "trapezoidal kernel should converge quadratically in dt: \
             coarse {coarse_error}, fine {fine_error}"
        );
        assert!(
            fine_error < 3.0e-3,
            "converged spectral error {fine_error} too large"
        );
    }

    /// Test 3: the density fixed point converges, its residual decreases, and
    /// the propagator is independent of the initial guess.
    ///
    /// Paramagnetic Hartree at `eps_0 = -U/2` is particle-hole symmetric, so the
    /// converged density is exactly `n_sigma = 1/2` and the shift is `U/2`,
    /// whichever guess the iteration starts from.
    #[test]
    fn hartree_fixed_point_converges_from_any_guess() {
        let grid = KeldyshGrid::new(0.05, 1024).expect("valid grid");
        let interaction = 0.8;
        let build = || SteadyInchwormModel::new(-0.5 * interaction, interaction, 1.0, 1.0, grid);
        let solver = SteadyInchworm::solve(build().expect("valid model")).expect("solve");
        assert!(
            solver.fixed_point_residual() < 1e-10,
            "residual {} did not converge",
            solver.fixed_point_residual()
        );
        assert!(
            (solver.density() - 0.5).abs() < 2.0e-3,
            "density {} at particle-hole symmetry",
            solver.density()
        );
        assert!((solver.hartree_shift() - 0.5 * interaction).abs() < 2.0e-3);

        // The fixed-point defect decreases monotonically.
        let history = solver.residual_history();
        assert!(
            history.len() > 2,
            "expected several iterations, got {history:?}"
        );
        for pair in history.windows(2) {
            assert!(
                pair[1] <= pair[0] + 1e-14,
                "fixed-point defect increased: {history:?}"
            );
        }

        // Independent of the initial guess: two deliberately wrong starting
        // shifts (and different mixing) must relax to the same fixed point.
        let cold = SteadyInchworm::solve_with(
            build().expect("valid model"),
            InchwormOptions {
                mixing: 0.2,
                tolerance: 1e-12,
                max_iterations: 500,
                initial_shift: 0.0,
            },
        )
        .expect("solve");
        let hot = SteadyInchworm::solve_with(
            build().expect("valid model"),
            InchwormOptions {
                mixing: 0.9,
                tolerance: 1e-12,
                max_iterations: 500,
                initial_shift: 1.6,
            },
        )
        .expect("solve");
        assert!(
            (cold.density() - hot.density()).abs() < 1e-10,
            "densities {} and {} disagree",
            cold.density(),
            hot.density()
        );
        let mut worst: f64 = 0.0;
        for (&left, &right) in cold
            .retarded_time_domain()
            .iter()
            .zip(hot.retarded_time_domain())
        {
            worst = worst.max((left - right).norm());
        }
        assert!(
            worst < 1e-10,
            "retarded propagators differ by {worst} between guesses"
        );
        // Exact first spectral moment at finite U: eps_0 + U <n_sigma>.
        let expected = -0.5 * interaction + interaction * solver.density();
        assert!(
            (solver.first_spectral_moment() - expected).abs() < 5.0e-3,
            "first moment {} should equal eps_0 + U<n> = {expected}",
            solver.first_spectral_moment()
        );
    }

    /// Test 4: the finite-band result reduces to the wide-band Benchmark I as
    /// the band half-width grows, and the `U = 0` density reproduces the
    /// analytic Keldysh integral at a finite `eps_0`.
    ///
    /// This is a cross-check of two independent code paths (the nonlocal
    /// convolution kernel versus the local wide-band kernel) against the exact
    /// one-loop Dyson solution, not a truncation study.
    #[test]
    fn finite_band_reduces_to_wide_band_and_density_is_analytic() {
        let grid = KeldyshGrid::new(0.05, 2048).expect("valid grid");
        let eps_0 = 0.3;
        let wide = SteadyInchworm::solve(
            SteadyInchwormModel::new(eps_0, 0.0, 1.0, 1.0, grid).expect("valid model"),
        )
        .expect("solve");

        // Density from the Keldysh (lesser) component against the analytic
        // integral of the exact noninteracting spectral function over the same
        // frequency window. The residual difference is the causal-transform
        // error (aliasing of the 1/omega^2 tail near the Nyquist edge plus the
        // trapezoidal weight), and it must shrink when the contour is refined.
        let density_error = |solver: &SteadyInchworm| {
            let model = solver.model();
            let spacing = solver.grid().omega_spacing();
            let analytic: f64 = solver
                .omega()
                .iter()
                .map(|&energy| {
                    model.noninteracting_spectral(energy) * fermi_dirac(energy, model.temperature())
                })
                .sum::<f64>()
                * spacing;
            (solver.density() - analytic).abs()
        };
        let coarse_error = density_error(&wide);
        assert!(
            coarse_error < 5.0e-3,
            "density error {coarse_error} exceeds the contour tolerance"
        );
        let fine = KeldyshGrid::new(0.025, 4096).expect("valid grid");
        let fine_wide = SteadyInchworm::solve(
            SteadyInchwormModel::new(eps_0, 0.0, 1.0, 1.0, fine).expect("valid model"),
        )
        .expect("solve");
        assert!(
            density_error(&fine_wide) < coarse_error,
            "refining dt should reduce the density error: {} vs {coarse_error}",
            density_error(&fine_wide)
        );

        // As D grows the Lorentzian band approaches the wide-band limit: the
        // spectral deviation from Benchmark I must fall like O(Gamma/D). Both
        // runs keep D dt <= 0.4 so the exponential kernel e^{-D t} stays
        // resolved on the fixed contour (an unresolved kernel is a discretisation
        // artefact, not a physical statement).
        let deviation = |bandwidth: f64| {
            let solver = SteadyInchworm::solve(
                SteadyInchwormModel::new(eps_0, 0.0, 1.0, 1.0, grid)
                    .and_then(|model| model.with_lorentzian_band(bandwidth))
                    .expect("valid model"),
            )
            .expect("solve");
            solver
                .spectral_function()
                .iter()
                .zip(wide.spectral_function())
                .map(|(&left, &right)| (left - right).abs())
                .fold(0.0_f64, f64::max)
        };
        let narrow_band = deviation(2.0);
        let wide_band = deviation(8.0);
        assert!(
            wide_band < narrow_band,
            "widening the band must approach the wide-band limit: \
             D = 8 deviation {wide_band} vs D = 2 deviation {narrow_band}"
        );
        assert!(
            wide_band < 0.06,
            "D = 8 spectrum deviates by {wide_band} from the wide band"
        );
    }

    /// A single hybridisation channel with `U = 0` is the case in which the
    /// non-crossing class of the hybridisation expansion is complete, so the
    /// per-spin Green function must be identical to the two-channel one (the
    /// other spin only enters through the interaction, which vanishes).
    #[test]
    fn spinless_channel_has_the_same_noninteracting_green_function() {
        let grid = KeldyshGrid::new(0.05, 512).expect("valid grid");
        let spinless =
            SteadyInchworm::solve(SteadyInchwormModel::spinless(0.25, 1.0, 1.0, grid).expect("ok"))
                .expect("solve");
        let degenerate =
            SteadyInchworm::solve(SteadyInchwormModel::new(0.25, 0.0, 1.0, 1.0, grid).expect("ok"))
                .expect("solve");
        let mut worst: f64 = 0.0;
        for (&left, &right) in spinless
            .retarded_time_domain()
            .iter()
            .zip(degenerate.retarded_time_domain())
        {
            worst = worst.max((left - right).norm());
        }
        assert!(worst < 1e-12, "spin channels differ by {worst}");
        assert_eq!(spinless.model().channels(), 1);
        assert!((spinless.total_density() - spinless.density()).abs() < 1e-12);
        assert!(
            (degenerate.total_density() - 2.0 * degenerate.density()).abs() < 1e-12,
            "total density must count both spin channels"
        );
    }
}
