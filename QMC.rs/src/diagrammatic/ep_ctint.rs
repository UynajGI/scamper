//! Electron-phonon CT-INT: retarded density-density expansion of the Holstein
//! model.
//!
//! # Model and units
//!
//! A lattice of `sites` sites with `flavors` fermion flavours per site
//! (`1` = spinless, `2` = spin-1/2, so `n = n_up + n_dn`). The built-in
//! constructor [`HolsteinLattice::new`] is a one-dimensional open chain:
//!
//! ```text
//! H = -t sum_<ij> sum_f (c^dag_{i f} c_{j f} + h.c.)
//!     + eps sum_{i f} n_{i f}
//!     + omega0 sum_i b^dag_i b_i
//!     + g sum_i (b^dag_i + b_i) n_i ,          n_i = sum_f n_{i f} .
//! ```
//!
//! The hopping term is the nearest-neighbour special case of a general
//! one-body Hamiltonian `h_ij`, which [`HolsteinLattice::from_matrix`] accepts
//! directly (see "Custom models" below); the phonons always stay local
//! Einstein modes of one frequency `omega0`.
//!
//! All parameters are taken in the caller's units and are never rescaled, so
//! every number this module returns is in those units. Imaginary times live on
//! `[0, beta)`. The open chain has the dispersion `eps_k = eps - 2 t cos(k)`
//! with `k = pi (m + 1)/(sites + 1)`, `m = 0 .. sites - 1`, while a general
//! one-body matrix has whatever spectrum it has. The density of the
//! non-interacting reference is fixed by the diagonal of that matrix alone (the
//! chemical potential is zero), so `eps = 0` is half filling for `flavors = 1`
//! and quarter filling per flavour (`n = 1/2` each) for `flavors = 2`.
//!
//! The single-particle Green's function uses the standard convention
//!
//! ```text
//! G(i, tau; j, tau') = -<T c_i(tau) c^dag_j(tau')> ,
//! G(tau -> 0^-) = <c^dag c> = n ,      G(0^+) = n - 1 ,
//! ```
//!
//! and every extensive observable is reported **per site**.
//!
//! # Integrating out the phonons
//!
//! The oscillators are local, Gaussian and couple only to `n_i`, so each
//! phonon trace is exact:
//!
//! ```text
//! <T exp(-g sum_i int dtau X_i(tau) n_i(tau))>_ph
//!   = exp( (g^2/2) sum_i int int dtau dtau' n_i(tau) D_X(tau - tau') n_i(tau') ) ,
//! X = b^dag + b ,
//! D_X(dtau) = <T X(dtau) X(0)> = (1 + n_B) e^{-omega0 dtau} + n_B e^{+omega0 dtau}
//!           = cosh[(dtau - beta/2) omega0] / sinh(beta omega0/2) ,
//! 0 < dtau < beta ,        n_B = 1/(e^{beta omega0} - 1) .
//! ```
//!
//! Multiplying by `g^2` gives the retarded kernel used here,
//!
//! ```text
//! D(dtau) = g^2 D_X(dtau) ,        D(beta - dtau) = D(dtau) > 0 ,
//! D(0^+) = g^2 coth(beta omega0/2) ,        int_0^beta D dtau = 2 g^2/omega0 .
//! ```
//!
//! This is the Einstein-mode (`W''(omega) = pi g^2 delta(omega - omega0)`)
//! special case of the spectral representation of a retarded interaction,
//! Gull, Millis, Lichtenstein and Troyer, *Rev. Mod. Phys.* **83**, 349
//! (2011), Eq. (131),
//!
//! ```text
//! W(tau) = int_0^inf domega/pi W''(omega) cosh[(tau - beta/2) omega]/
//!          sinh(beta omega/2) ,
//! ```
//!
//! and it is the kernel of the CT-INT extension of Assaad and Lang (2010)
//! described in Sec. XII.C of that review (their Eqs. (143)-(148)). The
//! symmetric form matters: writing the damped term as `n_B e^{omega0(tau-beta)}`
//! instead of `n_B e^{+omega0 tau}` breaks `D(beta - dtau) = D(dtau)` and the
//! sum rule `int D = 2 g^2/omega0 = g^2 D_ph(i nu = 0)`, which would spoil the
//! `O(g^2)` check by about 30% at `beta omega0 = 1`.
//!
//! # Diagram space, weight and symmetry factor
//!
//! Expanding the phonon exponential and using the Gaussian fermion trace gives
//!
//! ```text
//! Z/Z_0 = sum_{m>=0} (1/m!) prod_{a=1}^{m} [
//!             int_{0 < tau_a < tau'_a < beta} dtau_a dtau'_a
//!             sum_{i_a} sum_{s_a s'_a} D(tau'_a - tau_a) ]
//!         * det M_up * det M_dn ,
//! ```
//!
//! where each of the `m` "phonon lines" carries one site `i_a` and two
//! independently summed flavour labels `s_a, s'_a`, and `M_s` is the
//! `n_s x n_s` matrix of bare propagators over the `n_s` endpoints that carry
//! flavour `s` (`n_up + n_dn = 2 m`):
//!
//! ```text
//! (M_s)_{ab} = G_0(i_a, tau_a; i_b, tau_b) .
//! ```
//!
//! The `1/m!` is exact: restricting every pair to `tau_a < tau'_a` and using
//! `int_{tau<tau'} F = (1/2) int int F` for symmetric `F` absorbs the `1/2^m`
//! of the double integrals once the lines are treated as indistinguishable.
//! Within one flavour sector the two endpoints of a line are distinguishable
//! (one sits at `tau`, one at `tau'`), so no extra `1/2` appears when
//! `s_a = s'_a`; when `s_a != s'_a` the two endpoints land in different
//! determinants. Both cases are counted once by `sum_{s s'}`.
//!
//! The determinant is the ordinary interaction-expansion determinant of
//! Gull 2011 Eqs. (49)-(51), `(D_k)_ij = G_0(tau_i - tau_j)`, which is
//! invariant under a relabelling of the endpoints, so the row order of `M_s`
//! is irrelevant (this module keeps the insertion order).
//!
//! # Sign convention and the sign problem
//!
//! `D > 0` on `(0, beta)`, so the only sign in the weight is the product of
//! the two determinant signs:
//!
//! ```text
//! w(C) = prod_a D(tau'_a - tau_a) * det M_up * det M_dn ,
//! sgn(C) = sgn(det M_up) * sgn(det M_dn) .
//! ```
//!
//! The chain samples `|w|`; [`EpCtintRun::average_sign`] is `<sgn>` in that
//! ensemble and every physical average is the sign-reweighted ratio
//! `<O> = <sgn O>_{|w|} / <sgn>_{|w|}`. The phonon exchange is *attractive* in
//! the density channel (`V_eff = -g^2 D_X < 0`), which keeps the determinant
//! phases small; the measured `<sgn>` and the coupling/temperature region where
//! it degrades are reported by `tests/diagrammatic/ep_ctint.rs`.
//!
//! # Updates
//!
//! Five Metropolis moves, drawn uniformly, one proposal per draw:
//!
//! 1. **insert** a line: ordered pair `(tau, tau')` uniform on
//!    `0 < tau < tau' < beta` (density `2/beta^2`), site and both flavours
//!    uniform, acceptance `min(1, |w'|/|w| * beta^2 sites flavors^2 / (2 (m+1)))`;
//! 2. **delete** a uniformly chosen line, the inverse ratio;
//! 3. **shift** a uniformly chosen line, both times resampled from the same
//!    ordered-pair density (symmetric proposal, weight ratio only);
//! 4. **relocate** a uniformly chosen line to a uniformly chosen *other* site
//!    (symmetric, weight ratio only);
//! 5. **relabel** one endpoint of a uniformly chosen line with a uniformly
//!    chosen *other* flavour (symmetric, weight ratio only).
//!
//! Moves 4 and 5 are redundant for ergodicity (insert/delete already reach
//! every configuration) but cut the autocorrelation time of the site and
//! flavour labels. Every acceptance ratio is evaluated with the *full*
//! determinant of both flavour sectors, i.e. there is no fast rank-one update.
//!
//! # Observables
//!
//! All of them are measured with the "extra row and column" estimator: for a
//! probe time `tau` and a probe pair `(i, j)` the determinant ratio of the
//! configuration with two extra operators is
//!
//! ```text
//! rho_{ij}^{(s)}(tau) = G_0(i, tau; j, tau)
//!                     - sum_{ab} G_0(i, tau; a) (M_s^{-1})_{ab} G_0(b; j, tau) ,
//! ```
//!
//! where `a, b` run over the flavour-`s` endpoints. With it:
//!
//! - `density = (1/sites) sum_s sum_i rho_{ii}^{(s)}` (summed over flavours);
//! - `double_occupancy = (1/sites) sum_i rho_{ii}^{(up)} rho_{ii}^{(dn)}` for
//!   `flavors = 2`, zero for `flavors = 1` (the two flavour sectors are
//!   independent for a fixed phonon field, so the cross correlator vanishes);
//! - `kinetic_energy = -(t/sites) sum_<ij> sum_s (rho_{ij}^{(s)} + rho_{ji}^{(s)})`;
//! - `phonon_number = n_B - (1/(beta sites)) sum_a d ln D(tau'_a - tau_a)/d omega0`
//!   (from `d ln Z/d omega0 = -beta <N_ph>` with the explicit `omega0`
//!   dependence of the kernel);
//! - `electron_phonon_energy = -2 m/(beta sites)`, the exact identity
//!   `g d ln Z/d g = 2 <m> = -beta <H_eph>`;
//! - `energy = kinetic + eps * density + omega0 * phonon_number +
//!   electron_phonon_energy`, i.e. `<H>` per site.
//!
//! # Complexity
//!
//! A configuration of order `m` needs two `m_up x m_up` and `m_dn x m_dn`
//! matrices, so one weight evaluation is `O(m_up^3 + m_dn^3)`; a sweep of `P`
//! proposals is `O(P m^3)`. A measurement adds one matrix inverse per flavour
//! and `sites^2` quadratic forms of length `n_s`, i.e. `O(sites^2 m^2)` on top
//! of `O(m^3)`. Memory is `O(m^2)`. The average order grows like
//! `beta g^2 <n^2>/omega0`, so the method is cheap at weak coupling and gets
//! expensive (and eventually sign-limited) at strong coupling.
//!
//! # Custom models
//!
//! [`HolsteinLattice::from_matrix`] takes the fermion one-body Hamiltonian
//! directly, so the electronic part is not tied to the open chain:
//!
//! * `fermion_one_body` is the `M x M` real-symmetric `h_ij` in the site basis
//!   -- any hopping pattern, any on-site energies, and the chemical potential
//!   already on its diagonal. Its eigenvalues are the free levels `eps_k` and
//!   its eigenvectors give the amplitudes of the free Green's function, which
//!   is all the diagram weights need.
//! * `flavors`, `omega0`, `g` and `beta` stay scalar: the phonons are local
//!   Einstein modes of one frequency, and every flavour couples with the same
//!   `g`.
//!
//! The open chain of [`HolsteinLattice::new`] is the special case
//! `h_ij = eps delta_ij - t delta_<ij>`; it builds that matrix and delegates to
//! `from_matrix`, so both paths evaluate the same expansion.
//!
//! Supported by the matrix path: any finite, real-symmetric (to `1e-12`
//! relative) one-body matrix, any dimension, and `flavors` in `{1, 2}`. Not
//! supported: a site-dependent or multi-mode phonon spectrum (one `omega0` per
//! model, every site alike), a bond-charge or any other nonlocal
//! electron-phonon coupling (the coupling is `g n_i X_i`, pointwise on the
//! site), an additional Hubbard `U` (only the phonon-mediated interaction is
//! resummed), and finite-size extrapolation.
//!
//! # Limitations
//!
//! - No fast (rank-one) determinant update: every proposal rebuilds and
//!   refactorises both matrices. Fine for the weak-coupling orders this module
//!   is validated at, wasteful beyond `m ~ 50`.
//! - The expansion is in `g^2 D_X`, i.e. it is a weak-coupling expansion that
//!   is only asymptotically exact; at fixed `beta` it converges, but the
//!   average order and the variance grow with `g` and `beta`.
//! - `flavors` is restricted to `1` or `2`; the double-occupancy estimator and
//!   the closed-form single-site trace assume at most two flavours per site.
//! - Only the pure Holstein coupling is implemented: no Hubbard `U`, no
//!   longer-range or bond-charge coupling, and no `b^dag b` density sector.
//! - The kernel assumes a *single* Einstein mode per site; a general
//!   `W''(omega)` would only require replacing [`HolsteinLattice::kernel`].
//! - Sign: the `|w|` sampler is only useful where `<sgn>` is not
//!   exponentially small; there is no (and cannot be, in general) a
//!   sign-curing transformation here.

use nalgebra::DMatrix;
use rand::{Rng, RngExt};

use crate::capabilities::FreeFermionBasis;
use crate::diagrammatic::DiagrammaticError;

/// Number of Metropolis move kinds drawn uniformly per proposal.
const MOVE_KINDS: usize = 5;

/// Number of blocks used for the blocked error bars.
const ERROR_BLOCKS: usize = 32;

/// Wrap an imaginary-time difference into `(-beta, beta)`.
fn wrap_delta(delta: f64, beta: f64) -> f64 {
    let mut wrapped = delta % beta;
    if wrapped >= beta {
        wrapped -= beta;
    }
    if wrapped <= -beta {
        wrapped += beta;
    }
    wrapped
}

/// Fermi function `1/(e^{beta energy} + 1)` without overflow.
fn fermi(energy: f64, beta: f64) -> f64 {
    let exponent = beta * energy;
    if exponent >= 0.0 {
        1.0 / (1.0 + exponent.exp())
    } else {
        let boltzmann = exponent.exp();
        1.0 / (1.0 + boltzmann)
    }
}

/// `e^{-x d}/(1 + e^{x})` with `x = beta energy`, `d = delta/beta`, evaluated in
/// log space so that no intermediate factor overflows.
fn lesser_mode(energy: f64, delta: f64, beta: f64) -> f64 {
    let exponent = beta * energy;
    let scaled = delta / beta;
    (-exponent * scaled - exponent.max(0.0) - (-exponent.abs()).exp().ln_1p()).exp()
}

/// `e^{-x d} (1 - f)` with `x = beta energy`, `d = delta/beta`, in log space.
fn greater_mode(energy: f64, delta: f64, beta: f64) -> f64 {
    let exponent = beta * energy;
    let scaled = delta / beta;
    (-exponent * scaled + exponent.min(0.0) - (-exponent.abs()).exp().ln_1p()).exp()
}

/// Binomial coefficient as a floating-point number (`k = 0..=n`).
fn binomial(n: usize, k: usize) -> f64 {
    let mut value = 1.0;
    for step in 0..k {
        value *= (n - step) as f64 / (step + 1) as f64;
    }
    value
}

/// Metropolis acceptance test in log space.
fn accept(log_ratio: f64, rng: &mut impl Rng) -> bool {
    if !log_ratio.is_finite() {
        return false;
    }
    log_ratio >= 0.0 || rng.random::<f64>() < log_ratio.exp()
}

/// Closed-form single-site (`sites == 1`) polaronic trace.
///
/// With no hopping the Hamiltonian is block diagonal in `n = 0 ..= flavors`,
/// each block being a harmonic oscillator displaced by `g n / omega0`, so the
/// trace is a sum over `flavors + 1` terms and carries **no** Fock truncation
/// error. Used as the reference of the polaron validation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SingleSiteExact {
    /// `Z/Z_0` with the free-phonon and free-fermion factors divided out.
    pub partition_ratio: f64,
    /// `<n>` summed over flavours.
    pub density: f64,
    /// `<n_up n_dn>`, zero for `flavors == 1`.
    pub double_occupancy: f64,
    /// `<H>` per site.
    pub energy: f64,
    /// `<b^dag b>` per site.
    pub phonon_number: f64,
}

/// The Holstein model, its non-interacting reference and its retarded kernel.
#[derive(Debug, Clone)]
pub struct HolsteinLattice {
    sites: usize,
    flavors: usize,
    one_body: DMatrix<f64>,
    hopping: Option<f64>,
    epsilon: Option<f64>,
    omega: f64,
    coupling: f64,
    beta: f64,
    eigenvalues: Vec<f64>,
    eigenvectors: DMatrix<f64>,
    occupations: Vec<f64>,
    boson_occupation: f64,
}

impl HolsteinLattice {
    /// Build the open-chain model and validate every parameter.
    ///
    /// This is the open-chain special case of
    /// [`HolsteinLattice::from_matrix`]: the fermion one-body matrix is the
    /// tridiagonal `h = eps I - t (|i><i+1| + h.c.)`.
    ///
    /// `sites` must be at least one, `flavors` must be `1` or `2`,
    /// `hopping`, `epsilon` and `coupling` must be finite (`coupling >= 0`),
    /// `omega` must be finite and positive, and `beta` must be positive.
    pub fn new(
        sites: usize,
        flavors: usize,
        hopping: f64,
        epsilon: f64,
        omega: f64,
        coupling: f64,
        beta: f64,
    ) -> Result<Self, DiagrammaticError> {
        if sites == 0 {
            return Err(DiagrammaticError::parameter(
                "sites",
                "must be at least one site",
            ));
        }
        if !hopping.is_finite() {
            return Err(DiagrammaticError::parameter("hopping", "must be finite"));
        }
        if !epsilon.is_finite() {
            return Err(DiagrammaticError::parameter("epsilon", "must be finite"));
        }
        let mut one_body = DMatrix::<f64>::zeros(sites, sites);
        for site in 0..sites {
            one_body[(site, site)] = epsilon;
            if site + 1 < sites {
                one_body[(site, site + 1)] = -hopping;
                one_body[(site + 1, site)] = -hopping;
            }
        }
        let mut model = Self::from_matrix(one_body, flavors, omega, coupling, beta)?;
        model.hopping = Some(hopping);
        model.epsilon = Some(epsilon);
        Ok(model)
    }

    /// Build the model from an arbitrary fermion one-body Hamiltonian.
    ///
    /// * `fermion_one_body` -- `M x M` real-symmetric `h_ij`, chemical
    ///   potential included on the diagonal; any hopping pattern and any
    ///   on-site energies;
    /// * `flavors` -- `1` (spinless) or `2` (spin-1/2), all flavours sharing
    ///   the same `h`;
    /// * `omega` -- Einstein frequency `omega0 > 0`, the same on every site;
    /// * `coupling` -- `g >= 0`, the local `g n_i X_i` coupling;
    /// * `beta` -- inverse temperature, `> 0`.
    ///
    /// The matrix is symmetrised as `(h + h^T)/2` before diagonalization,
    /// which is a bitwise no-op for exactly symmetric input, and its levels are
    /// sorted ascending.
    ///
    /// # Errors
    ///
    /// Returns [`DiagrammaticError::InvalidParameter`] (`field` set to
    /// `"fermion_one_body"`) when the matrix is empty, not square, has a
    /// non-finite entry, or is not symmetric to a relative `1e-12`; and with
    /// the offending scalar's name when `flavors`, `omega`, `coupling` or
    /// `beta` is invalid.
    pub fn from_matrix(
        fermion_one_body: DMatrix<f64>,
        flavors: usize,
        omega: f64,
        coupling: f64,
        beta: f64,
    ) -> Result<Self, DiagrammaticError> {
        if flavors == 0 || flavors > 2 {
            return Err(DiagrammaticError::parameter(
                "flavors",
                "must be 1 (spinless) or 2 (spin-1/2)",
            ));
        }
        if !omega.is_finite() || omega <= 0.0 {
            return Err(DiagrammaticError::parameter(
                "omega",
                "must be finite and positive",
            ));
        }
        if !coupling.is_finite() || coupling < 0.0 {
            return Err(DiagrammaticError::parameter(
                "coupling",
                "must be finite and non-negative",
            ));
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(DiagrammaticError::parameter("beta", "must be positive"));
        }
        let basis = FreeFermionBasis::from_one_body(&fermion_one_body)
            .map_err(|error| DiagrammaticError::parameter("fermion_one_body", error.to_string()))?;
        let occupations = basis
            .energies()
            .iter()
            .map(|&energy| fermi(energy, beta))
            .collect();
        let boson_occupation = 1.0 / (beta * omega).exp_m1();
        Ok(Self {
            sites: basis.dimension(),
            flavors,
            one_body: basis.one_body().clone(),
            hopping: None,
            epsilon: None,
            omega,
            coupling,
            beta,
            eigenvalues: basis.energies().to_vec(),
            eigenvectors: basis.eigenvectors().clone(),
            occupations,
            boson_occupation,
        })
    }

    /// Number of lattice sites.
    pub fn sites(&self) -> usize {
        self.sites
    }

    /// Number of fermion flavours per site.
    pub fn flavors(&self) -> usize {
        self.flavors
    }

    /// Fermion one-body Hamiltonian `h` (chemical potential included).
    pub fn one_body(&self) -> &DMatrix<f64> {
        &self.one_body
    }

    /// Nearest-neighbour hopping `t`, or `None` for a matrix-built model.
    pub fn hopping(&self) -> Option<f64> {
        self.hopping
    }

    /// On-site energy `eps` (also the chemical potential, since `mu = 0`), or
    /// `None` for a matrix-built model (where it is `one_body()[i][i]`).
    pub fn epsilon(&self) -> Option<f64> {
        self.epsilon
    }

    /// Phonon frequency `omega0`.
    pub fn omega(&self) -> f64 {
        self.omega
    }

    /// Electron-phonon coupling `g`.
    pub fn coupling(&self) -> f64 {
        self.coupling
    }

    /// Inverse temperature `beta`.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Bose occupation `n_B = 1/(e^{beta omega0} - 1)`.
    pub fn boson_occupation(&self) -> f64 {
        self.boson_occupation
    }

    /// Non-interacting eigenvalues `eps_k`.
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// Non-interacting fermion density per site, summed over flavours.
    pub fn free_density(&self) -> f64 {
        let total: f64 = self.occupations.iter().sum();
        self.flavors as f64 * total / self.sites as f64
    }

    /// Non-interacting equal-time density matrix
    /// `rho_{ij} = <c^dag_i c_j>_0`.
    pub fn free_density_matrix(&self, site_a: usize, site_b: usize) -> f64 {
        let mut value = 0.0;
        for (mode, &occupation) in self.occupations.iter().enumerate() {
            value +=
                self.eigenvectors[(site_a, mode)] * self.eigenvectors[(site_b, mode)] * occupation;
        }
        value
    }

    /// Non-interacting Green's function `G_0(a, tau_a; b, tau_b)`.
    ///
    /// Equal times are interpreted as `tau_a - tau_b = 0^-`, i.e. the value
    /// `<c^dag_a c_b>`, which is the convention required by the density
    /// vertices of the expansion.
    pub fn free_green(&self, site_a: usize, tau_a: f64, site_b: usize, tau_b: f64) -> f64 {
        let delta = wrap_delta(tau_a - tau_b, self.beta);
        if delta == 0.0 {
            return self.free_density_matrix(site_a, site_b);
        }
        let mut value = 0.0;
        for (mode, &energy) in self.eigenvalues.iter().enumerate() {
            let amplitude = self.eigenvectors[(site_a, mode)] * self.eigenvectors[(site_b, mode)];
            if amplitude == 0.0 {
                continue;
            }
            value += if delta > 0.0 {
                -amplitude * greater_mode(energy, delta, self.beta)
            } else {
                amplitude * lesser_mode(energy, delta, self.beta)
            };
        }
        value
    }

    /// Retarded kernel `D(delta) = g^2 [(1+n_B) e^{-omega0 delta} + n_B e^{omega0 delta}]`.
    pub fn kernel(&self, delta: f64) -> f64 {
        let squared = self.coupling * self.coupling;
        let occupation = self.boson_occupation;
        let damping = (-self.omega * delta).exp();
        let growth = (self.omega * delta).exp();
        squared * ((1.0 + occupation) * damping + occupation * growth)
    }

    /// Logarithmic derivative `d ln D(delta) / d omega0`, used by the phonon
    /// number estimator.
    pub fn kernel_log_derivative(&self, delta: f64) -> f64 {
        let occupation = self.boson_occupation;
        let damping = (-self.omega * delta).exp();
        let growth = (self.omega * delta).exp();
        let weight = (1.0 + occupation) * damping + occupation * growth;
        // dn_B/domega0 = -beta n_B (1 + n_B).
        let slope = -self.beta * occupation * (1.0 + occupation);
        let derivative = delta * (occupation * growth - (1.0 + occupation) * damping)
            + slope * (damping + growth);
        derivative / weight
    }

    /// Closed-form trace for a single site, or `None` when `sites > 1`.
    pub fn exact_single_site(&self) -> Option<SingleSiteExact> {
        if self.sites != 1 {
            return None;
        }
        let epsilon = self.one_body[(0, 0)];
        let shift = self.coupling * self.coupling / self.omega;
        let mut free_weights = Vec::with_capacity(self.flavors + 1);
        let mut weights = Vec::with_capacity(self.flavors + 1);
        for particles in 0..=self.flavors {
            let degeneracy = binomial(self.flavors, particles);
            let squared = (particles * particles) as f64;
            free_weights.push(degeneracy * (-self.beta * particles as f64 * epsilon).exp());
            weights.push(
                degeneracy * (-self.beta * (particles as f64 * epsilon - squared * shift)).exp(),
            );
        }
        let free: f64 = free_weights.iter().sum();
        let partition: f64 = weights.iter().sum();
        let mut density = 0.0;
        let mut squared_mean = 0.0;
        for (particles, &weight) in weights.iter().enumerate() {
            density += weight * particles as f64;
            squared_mean += weight * (particles * particles) as f64;
        }
        let density = density / partition;
        let squared_mean = squared_mean / partition;
        let double_occupancy = if self.flavors == 2 {
            weights[2] / partition
        } else {
            0.0
        };
        Some(SingleSiteExact {
            partition_ratio: partition / free,
            density,
            double_occupancy,
            energy: epsilon * density + self.omega * self.boson_occupation - shift * squared_mean,
            phonon_number: self.boson_occupation + shift * squared_mean / self.omega,
        })
    }
}

/// One phonon-mediated interaction line: two density operators on one site.
///
/// The invariant kept by the sampler is `0 <= tau < tau_prime < beta`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhononLine {
    /// Earlier of the two times.
    pub tau: f64,
    /// Later of the two times.
    pub tau_prime: f64,
    /// Lattice site shared by both density operators.
    pub site: usize,
    /// Fermion flavour of the operator at [`PhononLine::tau`].
    pub flavor: usize,
    /// Fermion flavour of the operator at [`PhononLine::tau_prime`].
    pub flavor_prime: usize,
}

/// Report of one Metropolis sweep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpCtintSweepReport {
    /// Expansion order after the sweep.
    pub order: usize,
    /// Sign of the current configuration weight.
    pub sign: f64,
    /// Accepted proposals within the sweep.
    pub accepted: u64,
    /// Proposed moves within the sweep.
    pub proposed: u64,
}

/// One measurement of the sign-reweighted ensemble.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpCtintSample {
    /// Sign of the configuration weight.
    pub sign: f64,
    /// Expansion order `m`.
    pub order: usize,
    /// Fermion density per site, summed over flavours.
    pub density: f64,
    /// Double occupancy `(1/sites) sum_i <n_i_up n_i_dn>` (zero for one flavour).
    pub double_occupancy: f64,
    /// Kinetic energy per site, `(1/sites) sum_{i != j} h_ij <c^dag_j c_i>`.
    pub kinetic_energy: f64,
    /// Phonon number per site.
    pub phonon_number: f64,
    /// Electron-phonon energy per site.
    pub electron_phonon_energy: f64,
    /// Total energy per site `<H>`.
    pub energy: f64,
}

/// Averaged result of [`EpCtintSampler::run`].
///
/// Every value is sign-reweighted (`<sgn O>/<sgn>`) and every error is the
/// blocked standard error of the block ratios, so autocorrelation within a
/// block is included.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpCtintRun {
    /// Number of accepted measurements.
    pub samples: usize,
    /// Mean expansion order in the `|w|` ensemble.
    pub average_order: f64,
    /// `<sgn>` in the `|w|` ensemble.
    pub average_sign: f64,
    /// Fraction of accepted proposals.
    pub acceptance: f64,
    /// Fermion density per site.
    pub density: f64,
    /// Error of [`EpCtintRun::density`].
    pub density_error: f64,
    /// Double occupancy.
    pub double_occupancy: f64,
    /// Error of [`EpCtintRun::double_occupancy`].
    pub double_occupancy_error: f64,
    /// Kinetic energy per site, `(1/sites) sum_{i != j} h_ij <c^dag_j c_i>`.
    pub kinetic_energy: f64,
    /// Error of [`EpCtintRun::kinetic_energy`].
    pub kinetic_energy_error: f64,
    /// Phonon number per site.
    pub phonon_number: f64,
    /// Error of [`EpCtintRun::phonon_number`].
    pub phonon_number_error: f64,
    /// Electron-phonon energy per site.
    pub electron_phonon_energy: f64,
    /// Error of [`EpCtintRun::electron_phonon_energy`].
    pub electron_phonon_energy_error: f64,
    /// Total energy per site.
    pub energy: f64,
    /// Error of [`EpCtintRun::energy`].
    pub energy_error: f64,
}

/// Blocked ratio estimator `sum(sign*value)/sum(sign)` with its error.
fn ratio_statistic<F>(samples: &[EpCtintSample], value: F) -> (f64, f64)
where
    F: Fn(&EpCtintSample) -> f64,
{
    if samples.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let blocks = ERROR_BLOCKS.min(samples.len());
    let width = samples.len().div_ceil(blocks);
    let mut ratios = Vec::with_capacity(blocks);
    for chunk in samples.chunks(width) {
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for sample in chunk {
            numerator += sample.sign * value(sample);
            denominator += sample.sign;
        }
        if denominator != 0.0 {
            ratios.push(numerator / denominator);
        }
    }
    if ratios.len() < 2 {
        return (f64::NAN, f64::NAN);
    }
    let count = ratios.len() as f64;
    let mean = ratios.iter().sum::<f64>() / count;
    let variance = ratios
        .iter()
        .map(|ratio| (ratio - mean) * (ratio - mean))
        .sum::<f64>()
        / (count - 1.0);
    (mean, (variance / count).sqrt())
}

/// CT-INT sampler for the retarded density-density expansion of the Holstein
/// chain.
#[derive(Debug, Clone)]
pub struct EpCtintSampler {
    model: HolsteinLattice,
    lines: Vec<PhononLine>,
    proposals_per_sweep: usize,
    proposed: u64,
    accepted: u64,
    log_weight: f64,
    sign: f64,
}

impl EpCtintSampler {
    /// Construct an empty sampler (`m = 0`, weight one).
    pub fn new(
        model: HolsteinLattice,
        proposals_per_sweep: usize,
    ) -> Result<Self, DiagrammaticError> {
        if proposals_per_sweep == 0 {
            return Err(DiagrammaticError::parameter(
                "proposals_per_sweep",
                "must be at least one",
            ));
        }
        Ok(Self {
            model,
            lines: Vec::new(),
            proposals_per_sweep,
            proposed: 0,
            accepted: 0,
            log_weight: 0.0,
            sign: 1.0,
        })
    }

    /// The underlying model.
    pub fn model(&self) -> &HolsteinLattice {
        &self.model
    }

    /// Current expansion order `m`.
    pub fn order(&self) -> usize {
        self.lines.len()
    }

    /// Current configuration.
    pub fn lines(&self) -> &[PhononLine] {
        &self.lines
    }

    /// Sign of the current configuration weight.
    pub fn sign(&self) -> f64 {
        self.sign
    }

    /// Accepted and proposed move counts accumulated so far.
    pub fn acceptance(&self) -> f64 {
        if self.proposed == 0 {
            f64::NAN
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    /// Endpoints of one flavour sector, in insertion order.
    fn endpoints(&self, flavor: usize, lines: &[PhononLine]) -> Vec<(usize, f64)> {
        let mut endpoints = Vec::with_capacity(2 * lines.len());
        for line in lines {
            if line.flavor == flavor {
                endpoints.push((line.site, line.tau));
            }
            if line.flavor_prime == flavor {
                endpoints.push((line.site, line.tau_prime));
            }
        }
        endpoints
    }

    /// Bare-propagator matrix of one flavour sector.
    fn matrix(&self, flavor: usize, lines: &[PhononLine]) -> DMatrix<f64> {
        let endpoints = self.endpoints(flavor, lines);
        let size = endpoints.len();
        let mut matrix = DMatrix::<f64>::zeros(size, size);
        for (row, &(site_a, tau_a)) in endpoints.iter().enumerate() {
            for (column, &(site_b, tau_b)) in endpoints.iter().enumerate() {
                matrix[(row, column)] = self.model.free_green(site_a, tau_a, site_b, tau_b);
            }
        }
        matrix
    }

    /// `(ln |w|, sgn w)` of a trial configuration.
    fn log_weight_of(&self, lines: &[PhononLine]) -> (f64, f64) {
        let mut log_weight = 0.0;
        for line in lines {
            log_weight += self.model.kernel(line.tau_prime - line.tau).ln();
        }
        let mut sign = 1.0;
        for flavor in 0..self.model.flavors {
            let matrix = self.matrix(flavor, lines);
            let determinant = if matrix.nrows() == 0 {
                1.0
            } else {
                matrix.determinant()
            };
            log_weight += determinant.abs().ln();
            if determinant < 0.0 {
                sign = -sign;
            }
        }
        (log_weight, sign)
    }

    /// Recompute the cached weight; used after directly editing [`Self::lines`].
    pub fn refresh(&mut self) {
        let (log_weight, sign) = self.log_weight_of(&self.lines);
        self.log_weight = log_weight;
        self.sign = sign;
    }

    /// Available phase space of one new line: `beta^2/2 * sites * flavors^2`.
    fn insertion_space(&self) -> f64 {
        0.5 * self.model.beta
            * self.model.beta
            * self.model.sites as f64
            * (self.model.flavors * self.model.flavors) as f64
    }

    /// One symmetric Metropolis sweep of [`Self::proposals_per_sweep`] moves.
    pub fn sweep(&mut self, rng: &mut impl Rng) -> EpCtintSweepReport {
        let mut accepted = 0;
        let mut proposed = 0;
        for _ in 0..self.proposals_per_sweep {
            proposed += 1;
            let moved = match rng.random_range(0..MOVE_KINDS) {
                0 => self.try_insert(rng),
                1 => self.try_delete(rng),
                2 => self.try_shift(rng),
                3 => self.try_relocate(rng),
                _ => self.try_relabel(rng),
            };
            if moved {
                accepted += 1;
            }
        }
        self.proposed += proposed;
        self.accepted += accepted;
        EpCtintSweepReport {
            order: self.lines.len(),
            sign: self.sign,
            accepted,
            proposed,
        }
    }

    fn try_insert(&mut self, rng: &mut impl Rng) -> bool {
        let beta = self.model.beta;
        let mut tau = beta * rng.random::<f64>();
        let mut tau_prime = beta * rng.random::<f64>();
        if tau > tau_prime {
            std::mem::swap(&mut tau, &mut tau_prime);
        }
        let line = PhononLine {
            tau,
            tau_prime,
            site: rng.random_range(0..self.model.sites),
            flavor: rng.random_range(0..self.model.flavors),
            flavor_prime: rng.random_range(0..self.model.flavors),
        };
        let mut trial = self.lines.clone();
        trial.push(line);
        let (log_trial, sign_trial) = self.log_weight_of(&trial);
        if !log_trial.is_finite() {
            return false;
        }
        let log_ratio =
            log_trial - self.log_weight + self.insertion_space().ln() - (trial.len() as f64).ln();
        if accept(log_ratio, rng) {
            self.lines = trial;
            self.log_weight = log_trial;
            self.sign = sign_trial;
            true
        } else {
            false
        }
    }

    fn try_delete(&mut self, rng: &mut impl Rng) -> bool {
        if self.lines.is_empty() {
            return false;
        }
        let index = rng.random_range(0..self.lines.len());
        let mut trial = self.lines.clone();
        trial.swap_remove(index);
        let (log_trial, sign_trial) = self.log_weight_of(&trial);
        if !log_trial.is_finite() {
            return false;
        }
        let log_ratio = log_trial - self.log_weight - self.insertion_space().ln()
            + (self.lines.len() as f64).ln();
        if accept(log_ratio, rng) {
            self.lines = trial;
            self.log_weight = log_trial;
            self.sign = sign_trial;
            true
        } else {
            false
        }
    }

    fn try_shift(&mut self, rng: &mut impl Rng) -> bool {
        if self.lines.is_empty() {
            return false;
        }
        let index = rng.random_range(0..self.lines.len());
        let beta = self.model.beta;
        let mut tau = beta * rng.random::<f64>();
        let mut tau_prime = beta * rng.random::<f64>();
        if tau > tau_prime {
            std::mem::swap(&mut tau, &mut tau_prime);
        }
        let mut trial = self.lines.clone();
        trial[index].tau = tau;
        trial[index].tau_prime = tau_prime;
        self.commit(trial, rng)
    }

    fn try_relocate(&mut self, rng: &mut impl Rng) -> bool {
        if self.lines.is_empty() || self.model.sites < 2 {
            return false;
        }
        let index = rng.random_range(0..self.lines.len());
        let current = self.lines[index].site;
        let mut target = rng.random_range(0..self.model.sites - 1);
        if target >= current {
            target += 1;
        }
        let mut trial = self.lines.clone();
        trial[index].site = target;
        self.commit(trial, rng)
    }

    fn try_relabel(&mut self, rng: &mut impl Rng) -> bool {
        if self.lines.is_empty() || self.model.flavors < 2 {
            return false;
        }
        let index = rng.random_range(0..self.lines.len());
        let endpoint = rng.random_range(0..2);
        let current = if endpoint == 0 {
            self.lines[index].flavor
        } else {
            self.lines[index].flavor_prime
        };
        let mut target = rng.random_range(0..self.model.flavors - 1);
        if target >= current {
            target += 1;
        }
        let mut trial = self.lines.clone();
        if endpoint == 0 {
            trial[index].flavor = target;
        } else {
            trial[index].flavor_prime = target;
        }
        self.commit(trial, rng)
    }

    /// Symmetric proposal: accept with the bare weight ratio.
    fn commit(&mut self, trial: Vec<PhononLine>, rng: &mut impl Rng) -> bool {
        let (log_trial, sign_trial) = self.log_weight_of(&trial);
        if !log_trial.is_finite() {
            return false;
        }
        let log_ratio = log_trial - self.log_weight;
        if accept(log_ratio, rng) {
            self.lines = trial;
            self.log_weight = log_trial;
            self.sign = sign_trial;
            true
        } else {
            false
        }
    }

    /// Measure one sample at a random probe time.
    ///
    /// Returns `None` only if a determinant is numerically singular, which the
    /// Metropolis chain makes a measure-zero event.
    pub fn measure(&self, rng: &mut impl Rng) -> Option<EpCtintSample> {
        let sites = self.model.sites;
        let probe = self.model.beta * rng.random::<f64>();
        let mut density_matrices = Vec::with_capacity(self.model.flavors);
        for flavor in 0..self.model.flavors {
            let density = self.flavor_density_matrix(flavor, probe)?;
            density_matrices.push(density);
        }
        let mut density = 0.0;
        for matrix in &density_matrices {
            for site in 0..sites {
                density += matrix[(site, site)];
            }
        }
        density /= sites as f64;
        let one_body = self.model.one_body();
        let mut kinetic = 0.0;
        let mut potential = 0.0;
        for row in 0..sites {
            let mut onsite = 0.0;
            for matrix in &density_matrices {
                onsite += matrix[(row, row)];
            }
            potential += one_body[(row, row)] * onsite;
            for column in row + 1..sites {
                let amplitude = one_body[(row, column)];
                if amplitude == 0.0 {
                    continue;
                }
                for matrix in &density_matrices {
                    kinetic += amplitude * (matrix[(row, column)] + matrix[(column, row)]);
                }
            }
        }
        kinetic /= sites as f64;
        potential /= sites as f64;
        let double_occupancy = if self.model.flavors == 2 {
            let mut total = 0.0;
            for site in 0..sites {
                total += density_matrices[0][(site, site)] * density_matrices[1][(site, site)];
            }
            total / sites as f64
        } else {
            0.0
        };
        let mut derivative = 0.0;
        for line in &self.lines {
            derivative += self.model.kernel_log_derivative(line.tau_prime - line.tau);
        }
        let phonon_number =
            self.model.boson_occupation() - derivative / (self.model.beta * sites as f64);
        let order = self.lines.len();
        // `g dlnZ/dg = -beta <H_eph>` and `Z` depends on `g` only through `g^2`,
        // so `<H_eph> = -2 <m> / beta` independently of the coupling.
        let electron_phonon_energy = if self.model.coupling() > 0.0 {
            -2.0 * order as f64 / (self.model.beta * sites as f64)
        } else {
            0.0
        };
        let energy =
            kinetic + potential + self.model.omega() * phonon_number + electron_phonon_energy;
        Some(EpCtintSample {
            sign: self.sign,
            order,
            density,
            double_occupancy,
            kinetic_energy: kinetic,
            phonon_number,
            electron_phonon_energy,
            energy,
        })
    }

    fn flavor_density_matrix(&self, flavor: usize, probe: f64) -> Option<DMatrix<f64>> {
        let sites = self.model.sites;
        let matrix = self.matrix(flavor, &self.lines);
        let endpoints = self.endpoints(flavor, &self.lines);
        let size = matrix.nrows();
        let inverse = if size == 0 {
            None
        } else {
            matrix.try_inverse()
        };
        if size > 0 && inverse.is_none() {
            return None;
        }
        let mut density = DMatrix::<f64>::zeros(sites, sites);
        for row in 0..sites {
            for column in 0..sites {
                let mut value = self.model.free_density_matrix(row, column);
                if let Some(ref inverse) = inverse {
                    for (a, &(site_a, tau_a)) in endpoints.iter().enumerate() {
                        let probe_row = self.model.free_green(row, probe, site_a, tau_a);
                        if probe_row == 0.0 {
                            continue;
                        }
                        let mut contraction = 0.0;
                        for (b, &(site_b, tau_b)) in endpoints.iter().enumerate() {
                            contraction += inverse[(a, b)]
                                * self.model.free_green(site_b, tau_b, column, probe);
                        }
                        value -= probe_row * contraction;
                    }
                }
                density[(row, column)] = value;
            }
        }
        Some(density)
    }

    /// Equilibrate for `warmup` sweeps, then average `sweeps` measurements.
    ///
    /// The acceptance counters are reset, so [`EpCtintRun::acceptance`] refers
    /// to the measured part of this call only.
    pub fn run(&mut self, warmup: usize, sweeps: usize, rng: &mut impl Rng) -> EpCtintRun {
        for _ in 0..warmup {
            self.sweep(rng);
        }
        self.proposed = 0;
        self.accepted = 0;
        let mut samples = Vec::with_capacity(sweeps);
        for _ in 0..sweeps {
            self.sweep(rng);
            if let Some(sample) = self.measure(rng) {
                samples.push(sample);
            }
        }
        let count = samples.len();
        let scale = if count == 0 { 1.0 } else { count as f64 };
        let average_sign = samples.iter().map(|sample| sample.sign).sum::<f64>() / scale;
        let average_order = samples
            .iter()
            .map(|sample| sample.order as f64)
            .sum::<f64>()
            / scale;
        let (density, density_error) = ratio_statistic(&samples, |sample| sample.density);
        let (double_occupancy, double_occupancy_error) =
            ratio_statistic(&samples, |sample| sample.double_occupancy);
        let (kinetic_energy, kinetic_energy_error) =
            ratio_statistic(&samples, |sample| sample.kinetic_energy);
        let (phonon_number, phonon_number_error) =
            ratio_statistic(&samples, |sample| sample.phonon_number);
        let (electron_phonon_energy, electron_phonon_energy_error) =
            ratio_statistic(&samples, |sample| sample.electron_phonon_energy);
        let (energy, energy_error) = ratio_statistic(&samples, |sample| sample.energy);
        EpCtintRun {
            samples: count,
            average_order,
            average_sign,
            acceptance: self.acceptance(),
            density,
            density_error,
            double_occupancy,
            double_occupancy_error,
            kinetic_energy,
            kinetic_energy_error,
            phonon_number,
            phonon_number_error,
            electron_phonon_energy,
            electron_phonon_energy_error,
            energy,
            energy_error,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn single_site(coupling: f64) -> HolsteinLattice {
        HolsteinLattice::new(1, 2, 0.0, 0.0, 1.0, coupling, 4.0).expect("model")
    }

    #[test]
    fn kernel_obeys_sum_rule_and_symmetry() {
        let model = single_site(0.3);
        let beta = model.beta();
        let steps = 20_000;
        let step = beta / steps as f64;
        let mut integral = 0.0;
        for index in 0..steps {
            let delta = (index as f64 + 0.5) * step;
            integral += model.kernel(delta) * step;
            assert!((model.kernel(delta) - model.kernel(beta - delta)).abs() < 1.0e-12);
        }
        let expected = 2.0 * 0.09 / model.omega();
        assert!(
            (integral - expected).abs() < 1.0e-8,
            "integral {integral} vs {expected}"
        );
    }

    #[test]
    fn free_green_matches_single_particle_sum() {
        let model = HolsteinLattice::new(4, 2, 1.0, -0.4, 1.0, 0.0, 3.0).expect("model");
        let tau = 0.7;
        let mut value = 0.0;
        for (mode, &energy) in model.eigenvalues().iter().enumerate() {
            let amplitude = model.eigenvectors[(0, mode)];
            value += amplitude * amplitude * (-energy * tau).exp() * (1.0 - fermi(energy, 3.0));
        }
        let green = model.free_green(0, tau, 0, 0.0);
        assert!((green + value).abs() < 1.0e-12);
    }

    #[test]
    fn antidiagonal_density_is_exact_for_g_zero() {
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(7);
        let model = HolsteinLattice::new(3, 2, 1.0, -0.7, 1.0, 0.0, 5.0).expect("model");
        let exact = model.free_density();
        let mut sampler = EpCtintSampler::new(model, 8).expect("sampler");
        let run = sampler.run(10, 200, &mut rng);
        assert_eq!(sampler.order(), 0);
        assert!((run.density - exact).abs() < 1.0e-12);
        assert!((run.average_sign - 1.0).abs() < 1.0e-15);
    }

    #[test]
    fn cached_weight_tracks_configuration() {
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(19);
        let model = HolsteinLattice::new(2, 2, 1.0, 0.0, 1.0, 0.6, 4.0).expect("model");
        let mut sampler = EpCtintSampler::new(model, 12).expect("sampler");
        for _ in 0..200 {
            sampler.sweep(&mut rng);
            let (log_weight, sign) = sampler.log_weight_of(&sampler.lines);
            assert!((sampler.log_weight - log_weight).abs() < 1.0e-10);
            assert_eq!(sampler.sign, sign);
        }
    }

    #[test]
    fn single_site_trace_reproduces_second_order_shift() {
        let model = single_site(0.0);
        let exact = model.exact_single_site().expect("single site");
        // `density` is summed over flavours: half filling of two flavours.
        assert!((exact.density - 1.0).abs() < 1.0e-14);
        assert!((exact.double_occupancy - 0.25).abs() < 1.0e-14);
        let coupling = 0.05;
        let shifted = single_site(coupling)
            .exact_single_site()
            .expect("single site");
        let predicted = exact.density + coupling * coupling * model.beta() / model.omega();
        assert!(
            (shifted.density - predicted).abs() < 1.0e-4,
            "{} vs {}",
            shifted.density,
            predicted
        );
    }

    /// The retarded kernel is the imaginary-time representation of the
    /// bosonic propagator: `int_0^beta e^{i nu_n tau} D_X(tau) dtau
    /// = 2 omega / (nu_n^2 + omega^2)`, so `g^2 D_X` transforms to
    /// `-I(i nu_n)` of the spin-boson literature (Otsuki 2013, Eq. (3)).
    #[test]
    fn kernel_fourier_transform_is_bosonic_propagator() {
        let model = HolsteinLattice::new(1, 2, 0.0, 0.0, 1.3, 0.4, 3.1).expect("model");
        let beta = model.beta();
        let steps = 4096usize;
        let step = beta / steps as f64;
        let squared = model.coupling() * model.coupling();
        for order in 0..4usize {
            let frequency = 2.0 * std::f64::consts::PI * order as f64 / beta;
            let mut real = 0.0;
            let mut imaginary = 0.0;
            for index in 0..=steps {
                let delta = index as f64 * step;
                let value = model.kernel(delta);
                let phase = frequency * delta;
                let weight = if index == 0 || index == steps {
                    0.5
                } else {
                    1.0
                };
                real += weight * value * phase.cos() * step;
                imaginary += weight * value * phase.sin() * step;
            }
            let expected = squared * 2.0 * model.omega()
                / (frequency * frequency + model.omega() * model.omega());
            // Trapezoid on the smooth periodic kernel: O(h^2) quadrature
            // error is far below any physics tolerance.
            assert!(
                (real - expected).abs() < 1.0e-7,
                "order {order}: {real} vs {expected}"
            );
            assert!(
                imaginary.abs() < 1.0e-7,
                "order {order}: imaginary {imaginary}"
            );
        }
    }

    /// One flavour, one site, `epsilon = 0`: the CT-INT expansion is the
    /// Poisson series `p_0 = 2/(1+e^x)`, `p_m = x^m/(m! (1+e^x))` with
    /// `x = beta g^2 / omega`.  This pins the `1/m!` symmetry factor and
    /// the sign-reweighted measure of the sampler without any ED.
    #[test]
    fn one_flavor_order_distribution_matches_exact_trace() {
        for &(beta, coupling) in &[(1.0f64, 1.0f64), (4.0, 0.5), (4.0, 1.0)] {
            let model = HolsteinLattice::new(1, 1, 0.0, 0.0, 1.0, coupling, beta).expect("model");
            let x = beta * coupling * coupling;
            let partition = 1.0 + x.exp();
            let expected_order = x * x.exp() / partition;
            let expected_empty = 2.0 / partition;
            let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(11);
            let mut sampler = EpCtintSampler::new(model, 20).expect("sampler");
            for _ in 0..1_000 {
                sampler.sweep(&mut rng);
            }
            let samples = 4_000usize;
            let mut sum = 0.0;
            let mut sum_squares = 0.0;
            let mut empty = 0usize;
            for _ in 0..samples {
                sampler.sweep(&mut rng);
                let order = sampler.order() as f64;
                if order == 0.0 {
                    empty += 1;
                }
                sum += order;
                sum_squares += order * order;
            }
            let mean = sum / samples as f64;
            let variance = (sum_squares / samples as f64 - mean * mean).max(0.0);
            let error = (variance / samples as f64).sqrt();
            assert!(
                (mean - expected_order).abs() < 4.0 * error + 0.02,
                "beta={beta} g={coupling}: order {mean} vs {expected_order} (error {error})"
            );
            let empty_fraction = empty as f64 / samples as f64;
            let empty_error = (expected_empty * (1.0 - expected_empty) / samples as f64).sqrt();
            assert!(
                (empty_fraction - expected_empty).abs() < 4.0 * empty_error + 0.01,
                "beta={beta} g={coupling}: p0 {empty_fraction} vs {expected_empty} (error {empty_error})"
            );
        }
    }
}
