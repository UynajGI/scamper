//! CDet: the determinant (fermionic-bubble) expansion for a Fermi polaron.
//!
//! This module implements the determinant diagrammatic Monte Carlo family
//! ("CDet", after Prokof'ev & Svistunov) for a single mobile impurity in a
//! bath of identical fermions, and a deterministic truncated-series evaluator
//! that makes the expansion checkable against exact diagonalization on small
//! lattices.
//!
//! # Model and units
//!
//! A single spin-up impurity hops on a ring of `M = sites` sites; a bath of
//! spinless fermions (grand canonical, chemical potential `mu`) hops on the
//! same ring; the two species interact through a contact density-density
//! term. The Hamiltonian is
//!
//! ```text
//! H = -t_c sum_<ij> c^dag_i c_j - mu sum_i n^c_i
//!     -t_d sum_<ij> d^dag_i d_j + eps_d sum_i n^d_i
//!     + U  sum_i n^d_i n^c_i ,
//! ```
//!
//! with `n^c_i = c^dag_i c_i`, `n^d_i = d^dag_i d_i`, and `sum_<ij>` running
//! over the `M` nearest-neighbour bonds of the ring. Energies are measured in
//! units of `t_c` in the tests (`t_c = 1`); `beta = 1/T` is the inverse
//! temperature and `tau` is imaginary time in `[0, beta)`. Times live on a
//! circle of circumference `beta`, so `g(tau)` for `tau < 0` means
//! `g(tau + beta)`.
//!
//! The impurity number is conserved, `[H, N_d] = 0`, and the expansion is
//! written in the one-impurity sector: the impurity trace is the trace over
//! the `M`-dimensional one-particle space. The full problem is therefore
//! `(1 + M) 2^M`-dimensional (`80` states for `M = 4`), which is what the
//! exact-diagonalization cross-check in the test suite exploits.
//!
//! The one-body Hamiltonians are diagonalized in the one-particle sector,
//! `h_c = -t_c A - mu` for the built-in ring (`A` the ring adjacency), giving
//! eigenvalues `xi_k = eps_k - mu` and real modes `phi_k(i)`. The ring values
//! used by [`PolaronModel::new`] are the exact `2 pi k / M` momenta, not a fit;
//! [`PolaronModel::from_matrices`] diagonalizes whatever one-body matrices the
//! caller supplies (see "Custom models" below).
//!
//! # Diagrams
//!
//! Expand the interaction exponential,
//!
//! ```text
//! Z = Z_c Tr_d T_tau exp(-int_0^beta dtau U sum_i n^d_i n^c_i) ,
//! ```
//!
//! in powers of `U`. At order `n` a configuration is a set of `n` vertices
//! `x_a = (i_a, tau_a)` -- a site and an imaginary time on the circle -- and
//! its weight is
//!
//! ```text
//! w(x_1 .. x_n) = (-U)^n [impurity world line] det[ g^c(x_a, x_b) ] .
//! ```
//!
//! *Impurity line.* Because a single impurity is present, the impurity
//! contributes either a closed world line (partition function) or an open one
//! (the Green's function). The open line runs from the entry at time `0` to
//! the exit at time `tau` through the vertex sites,
//!
//! ```text
//! (1/M) sum_s K_d(s,tau;i_n,tau_n) K_d(i_n,tau_n;i_{n-1},tau_{n-1}) ...
//!                                                       K_d(i_1,tau_1;s,0) ,
//! ```
//!
//! and is *not* a matrix product: the vertex sites are fixed, so only the
//! entries between consecutive vertices enter. The closed loop is the same
//! object with `tau = beta` and without the `1/M`; for the empty
//! configuration it equals `tr K_d(beta) = Z_d`, which is the reference
//! weight of the whole expansion.
//!
//! *Bath determinant.* The `n x n` matrix `M` collects the bare bath
//! "hole" propagators
//! `g^c(i_a,tau_a; i_b,tau_b) = <T c^dag_{i_a}(tau_a) c_{i_b}(tau_b)>_0`
//! and the bath factor is `det M`. This is the whole point of CDet: a single
//! `n x n` determinant sums every exchange ("bubble") topology of the `n`
//! interaction vertices at once -- connected, disconnected and
//! self-contracted -- so the cost grows as `n^3` instead of factorially in
//! the number of topologies. In the topological (diagram-by-diagram)
//! expansion the same object is the sum of all `n`-vertex diagrams with
//! their combinatorial multiplicities and signs.
//!
//! The free bath propagator is computed in the spectral representation
//!
//! ```text
//! g^c(i,tau; j,tau') = sum_k phi_k(i) phi_k(j) exp(xi_k (tau - tau'))
//!                      * ( f(xi_k)         if tau >= tau'
//!                          -(1 - f(xi_k))  if tau <  tau' ) ,
//! ```
//!
//! with `xi_k = eps_k - mu`, `f(xi) = 1/(1 + exp(beta xi))` and the sign
//! structure of the time-ordered product. On the diagonal `tau = tau'` the
//! particle branch is used, `g^c(i,tau;i,tau) = <n^c_i>`, as required by
//! the normal ordering of the density vertex.
//!
//! # Normalization, sampling and sign
//!
//! The expansion is normalized by the free bath partition function
//! `Z_c = prod_k (1 + exp(-beta xi_k))`, which cancels between numerator and
//! denominator, so both the partition function ratio and the Green's function
//! are expressed through the same weights:
//!
//! ```text
//! Z_1/(Z_c Z_d) = 1 + sum_{n>=1} int dx_1..dx_n W(x)/Z_d ,
//! G(s,tau;s')   = K_d(s,tau;s',0)
//!                 + sum_{n>=1} int_{0<tau_a<tau} dx_1..dx_n w(x) ,
//! ```
//!
//! with `W = (-U)^n det M` times the closed loop and
//! `w = (-U)^n det M` times the open line. Note that the Green's function is
//! *not* divided by `Z_1`: the impurity is created and annihilated, so the
//! trace runs over the bath ensemble only (`Z_c`).
//!
//! Both are estimated with a Metropolis sampler on the extended configuration
//! space that contains the empty configuration (zero vertices) with weight
//! `c = |reference|`, where the reference is `Z_d = tr K_d(beta)` for the
//! partition function and `K_d(i,tau;i,0)` (site averaged) for the local
//! Green's function. Writing `pi_vac` for the fraction of sweeps spent in the
//! empty configuration and `sgn` for the average sign of the weights of the
//! non-empty configurations,
//!
//! ```text
//! Z_1/(Z_c Z_d) = <sgn> / pi_vac ,
//! G_loc(tau)    = |K_loc(tau)| <sgn> / pi_vac ,
//! ```
//!
//! The vacuum weight is restored analytically rather than sampled: `pi_vac`
//! measures how much of the `|weight|` measure sits in the empty
//! configuration and `sgn` is the mean sign of everything else, so
//! `|reference| <sgn> / pi_vac` is the signed sum of the expansion (in the
//! partition ratio the reference cancels against the normalisation `Z_d`).
//! This is the same "vacuum reference" device used by the topological module
//! [`super::diagmc`].
//!
//! *Sign.* The sign of a configuration is the sign of `(-U)^n det M` times
//! the sign of the impurity line (`K_d` entries are not sign definite in
//! general, so both factors matter). The sign problem is not removed by
//! CDet -- it is the usual fermionic sign problem of the expansion -- and the
//! `average sign` reported by [`CdetRun`] measures how severe it is for the
//! chosen parameters. The deterministic series, in contrast, is exact apart
//! from truncation and quadrature and is used as the arbiter.
//!
//! # Deterministic truncated series
//!
//! [`PolaronModel::series_partition`] and [`PolaronModel::series_green`]
//! evaluate the ordered simplices `0 < tau_1 < ... < tau_n < beta` (resp.
//! `< tau`) by brute force on a slab grid. The cells of the ordered simplex
//! are the non-decreasing multisets of `slices` slab labels: `c_j` vertices
//! may share slab `j`, they sit at the centroid of the ordered `c_j`-simplex
//! inside the slab, and the cell carries its exact ordered volume
//! `h^n / prod_j c_j!`. The `1/n!` of the ordered integral is absorbed by the
//! ordering, so the coefficients printed are the coefficients of the
//! `U`-expansion itself. The centroid rule (rather than the slab midpoint)
//! matters: at coincident times two rows of `M` coincide and `det M`
//! vanishes, which biases the midpoint rule at `O(h)`; the centroid keeps the
//! quadrature exact for a constant integrand and second order for smooth
//! ones. The cost is `C(slices + n - 1, n) M^n` configurations at order `n`;
//! the routine refuses to start above [`MAX_CONFIGURATIONS`] instead of
//! hanging.
//!
//! # Custom models
//!
//! [`PolaronModel::from_matrices`] takes the two one-body Hamiltonians
//! directly, so the model is not tied to the ring:
//!
//! * `bath_one_body` is the `M x M` real-symmetric bath Hamiltonian `h^c_ij`
//!   in the level basis -- any hopping pattern, any on-site energies, and the
//!   chemical potential `-mu` already on its diagonal. Its eigenvalues are the
//!   bath levels `xi_k`, and its eigenvectors give the site amplitudes
//!   `phi_k(i)`; that is all the expansion needs.
//! * `impurity_one_body` is the same object for the impurity band, and it must
//!   have the same dimension: the impurity and the bath live on the *same*
//!   level set, and the interaction `U n^d_i n^c_i` couples them pointwise on
//!   that set.
//! * `interaction` (`U`, either sign) and `beta` stay scalar.
//!
//! The legacy constructor [`PolaronModel::new`] is the ring special case: it
//! builds `-t_c A - mu` for the bath and `-t_d A + eps_d` for the impurity on
//! the ring adjacency `A`, then delegates to `from_matrices`, so both paths
//! evaluate the same expansion.
//!
//! Supported by the matrix path: any finite, real-symmetric (to `1e-12`
//! relative) one-body matrices, any dimension `M >= 1`, and either sign of
//! `U`. Not supported: more than one impurity; an interacting bath (`det`
//! needs a genuine one-body propagator); a coupling that is not pointwise on
//! the level set (a finite-range `V_ij n^d_i n^c_j` needs a different
//! expansion); and thermal (Matsubara) quantities only.
//!
//! # Known limitations
//!
//! * One impurity only; the closed impurity loop is a constant, so no
//!   impurity self-energy insertions are sampled. The bath is grand canonical
//!   and finite (`M` levels); there is no thermodynamic limit here.
//! * The bath must be non-interacting: `det` requires an honest one-body
//!   propagator. An interacting bath would need a full CT-AUX/CT-INT
//!   auxiliary-field determinant instead.
//! * The contact interaction is instantaneous and local. Retardation, a
//!   finite-range potential, or a different impurity-bath dispersion are not
//!   supported.
//! * `U`-expansion: the series is asymptotic. The deterministic evaluator
//!   truncates at [`MAX_SERIES_ORDER`]; the sampler's order is capped by
//!   `max_order` and by the sign problem, which grows with `U beta`.
//! * The ring constructor needs `sites >= 3` for a genuine two-directional
//!   hopping; `sites <= 2` is treated as an isolated set of levels (no bonds).
//!   [`PolaronModel::from_matrices`] has no such restriction.
//! * Thermal (Matsubara) quantities only: no real-frequency continuation
//!   (see [`crate::analysis`] for that step in other families).

use nalgebra::DMatrix;
use rand::{Rng, RngExt};

use crate::capabilities::FreeFermionBasis;

use super::DiagrammaticError;

/// Largest order supported by the deterministic truncated series.
pub const MAX_SERIES_ORDER: usize = 8;

/// Largest number of time slices supported by the deterministic series.
pub const MAX_SERIES_SLICES: usize = 64;

/// Refuse deterministic series larger than this many configurations.
pub const MAX_CONFIGURATIONS: f64 = 4.0e7;

/// One interaction vertex `n^d_i n^c_i` at imaginary time `tau`.
///
/// For the closed-loop sector the vertices are an unordered set; for the open
/// line they are kept sorted by ascending `tau` (the kernel chain is a time
/// ordered product).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vertex {
    /// Lattice site of the vertex.
    pub site: usize,
    /// Imaginary time of the vertex, in `[0, beta)` (or `[0, tau)` for open lines).
    pub tau: f64,
}

impl Vertex {
    /// Build a vertex.
    #[must_use]
    pub fn new(site: usize, tau: f64) -> Self {
        Self { site, tau }
    }
}

/// A single-impurity Fermi polaron on a finite set of levels.
///
/// The bath and the impurity are free fermions with arbitrary real-symmetric
/// one-body Hamiltonians over the same level set, coupled pointwise by the
/// contact interaction `U`. The ring is the built-in special case.
///
/// See the [module documentation](self) for the Hamiltonian, the diagrammatic
/// definition, the normalization, and the "Custom models" section.
#[derive(Debug, Clone)]
pub struct PolaronModel {
    sites: usize,
    beta: f64,
    interaction: f64,
    bath_one_body: DMatrix<f64>,
    impurity_one_body: DMatrix<f64>,
    bath_hopping: Option<f64>,
    impurity_hopping: Option<f64>,
    impurity_offset: Option<f64>,
    chemical_potential: Option<f64>,
    bath_energies: Vec<f64>,
    bath_modes: Vec<Vec<f64>>,
    impurity_energies: Vec<f64>,
    impurity_modes: Vec<Vec<f64>>,
    bath_density: Vec<f64>,
    bath_number: f64,
    bath_partition: f64,
    impurity_partition: f64,
}

impl PolaronModel {
    /// Build the ring model from its parameterization.
    ///
    /// This is the ring special case of [`PolaronModel::from_matrices`]: the
    /// bath one-body matrix is `-t_c A - mu` and the impurity one-body matrix
    /// is `-t_d A + eps_d`, with `A` the ring adjacency (`sites` bonds for
    /// `sites >= 3`, none below).
    ///
    /// * `sites` -- number of levels (ring sites), `>= 1`;
    /// * `bath_hopping` -- `t_c >= 0`, nearest-neighbour bath hopping;
    /// * `chemical_potential` -- `mu`, grand-canonical bath;
    /// * `impurity_hopping` -- `t_d >= 0`, nearest-neighbour impurity hopping;
    /// * `impurity_offset` -- `eps_d`, onsite impurity energy;
    /// * `interaction` -- `U`, contact density-density coupling (either sign);
    /// * `beta` -- inverse temperature, `> 0`.
    ///
    /// # Errors
    ///
    /// Returns [`DiagrammaticError`] if a parameter is non-finite, `beta <= 0`,
    /// `sites == 0`, or a hopping is negative.
    pub fn new(
        sites: usize,
        bath_hopping: f64,
        chemical_potential: f64,
        impurity_hopping: f64,
        impurity_offset: f64,
        interaction: f64,
        beta: f64,
    ) -> Result<Self, DiagrammaticError> {
        if sites == 0 {
            return Err(DiagrammaticError::parameter(
                "sites",
                "the ring must have at least one site".to_string(),
            ));
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(DiagrammaticError::parameter(
                "beta",
                format!("beta must be finite and positive, got {beta}"),
            ));
        }
        for (field, value) in [
            ("bath_hopping", bath_hopping),
            ("chemical_potential", chemical_potential),
            ("impurity_hopping", impurity_hopping),
            ("impurity_offset", impurity_offset),
            ("interaction", interaction),
        ] {
            if !value.is_finite() {
                return Err(DiagrammaticError::parameter(
                    field,
                    format!("{field} must be finite, got {value}"),
                ));
            }
        }
        if bath_hopping < 0.0 || impurity_hopping < 0.0 {
            return Err(DiagrammaticError::parameter(
                "hopping",
                "hopping amplitudes are magnitudes; use mu or eps_d for signs".to_string(),
            ));
        }
        let bath_one_body = ring_one_body(sites, bath_hopping, -chemical_potential);
        let impurity_one_body = ring_one_body(sites, impurity_hopping, impurity_offset);
        let mut model = Self::from_matrices(bath_one_body, impurity_one_body, interaction, beta)?;
        model.bath_hopping = Some(bath_hopping);
        model.impurity_hopping = Some(impurity_hopping);
        model.impurity_offset = Some(impurity_offset);
        model.chemical_potential = Some(chemical_potential);
        Ok(model)
    }

    /// Build the model from the two one-body Hamiltonian matrices.
    ///
    /// * `bath_one_body` -- `M x M` real-symmetric `h^c`, chemical potential
    ///   included: its eigenvalues are the bath levels `xi_k = eps_k - mu`
    ///   (the ring path folds `-mu` onto the diagonal);
    /// * `impurity_one_body` -- `M x M` real-symmetric `h^d` on the same level
    ///   set, with the impurity on-site energy already on its diagonal;
    /// * `interaction` -- `U`, the pointwise contact coupling (either sign);
    /// * `beta` -- inverse temperature, `> 0`.
    ///
    /// Both matrices are symmetrised as `(h + h^T)/2` before diagonalization,
    /// which is a bitwise no-op for exactly symmetric input, and their levels
    /// are sorted ascending.
    ///
    /// # Errors
    ///
    /// Returns [`DiagrammaticError::InvalidParameter`] (`field` set to
    /// `"bath_one_body"` or `"impurity_one_body"`) when a matrix is empty, not
    /// square, has a non-finite entry, or is not symmetric to a relative
    /// `1e-12`; when the two dimensions disagree; when `interaction` is not
    /// finite; or when `beta` is not finite and positive.
    pub fn from_matrices(
        bath_one_body: DMatrix<f64>,
        impurity_one_body: DMatrix<f64>,
        interaction: f64,
        beta: f64,
    ) -> Result<Self, DiagrammaticError> {
        if !beta.is_finite() || beta <= 0.0 {
            return Err(DiagrammaticError::parameter(
                "beta",
                format!("beta must be finite and positive, got {beta}"),
            ));
        }
        if !interaction.is_finite() {
            return Err(DiagrammaticError::parameter(
                "interaction",
                format!("interaction must be finite, got {interaction}"),
            ));
        }
        let bath = FreeFermionBasis::from_one_body(&bath_one_body)
            .map_err(|error| DiagrammaticError::parameter("bath_one_body", error.to_string()))?;
        let impurity = FreeFermionBasis::from_one_body(&impurity_one_body).map_err(|error| {
            DiagrammaticError::parameter("impurity_one_body", error.to_string())
        })?;
        if bath.dimension() != impurity.dimension() {
            return Err(DiagrammaticError::parameter(
                "impurity_one_body",
                format!(
                    "the impurity and bath matrices must have the same dimension, got {} and {}",
                    impurity.dimension(),
                    bath.dimension()
                ),
            ));
        }
        let sites = bath.dimension();
        let bath_energies: Vec<f64> = bath.energies().to_vec();
        let bath_modes = bath.modes();
        let impurity_energies: Vec<f64> = impurity.energies().to_vec();
        let impurity_modes = impurity.modes();
        let mut bath_density = vec![0.0; sites];
        let mut bath_partition = 1.0;
        for mode in 0..sites {
            let xi = bath_energies[mode];
            let occupation = fermi_dirac(beta * xi);
            bath_partition *= 1.0 + (-xi * beta).exp();
            for site in 0..sites {
                bath_density[site] += bath_modes[mode][site] * bath_modes[mode][site] * occupation;
            }
        }
        let bath_number = bath_density.iter().sum();
        let impurity_partition: f64 = impurity_energies
            .iter()
            .map(|energy| (-energy * beta).exp())
            .sum();
        Ok(Self {
            sites,
            beta,
            interaction,
            bath_one_body: bath.one_body().clone(),
            impurity_one_body: impurity.one_body().clone(),
            bath_hopping: None,
            impurity_hopping: None,
            impurity_offset: None,
            chemical_potential: None,
            bath_energies,
            bath_modes,
            impurity_energies,
            impurity_modes,
            bath_density,
            bath_number,
            bath_partition,
            impurity_partition,
        })
    }

    /// Number of levels (ring sites).
    #[must_use]
    pub fn sites(&self) -> usize {
        self.sites
    }

    /// Inverse temperature.
    #[must_use]
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Contact coupling `U`.
    #[must_use]
    pub fn interaction(&self) -> f64 {
        self.interaction
    }

    /// Bath one-body Hamiltonian `h^c` (chemical potential included).
    #[must_use]
    pub fn bath_one_body(&self) -> &DMatrix<f64> {
        &self.bath_one_body
    }

    /// Impurity one-body Hamiltonian `h^d` (onsite energy included).
    #[must_use]
    pub fn impurity_one_body(&self) -> &DMatrix<f64> {
        &self.impurity_one_body
    }

    /// Chemical potential `mu`, or `None` for a matrix-built model (where `mu`
    /// is already inside [`PolaronModel::bath_one_body`]).
    #[must_use]
    pub fn chemical_potential(&self) -> Option<f64> {
        self.chemical_potential
    }

    /// Bath hopping `t_c`, or `None` for a matrix-built model.
    #[must_use]
    pub fn bath_hopping(&self) -> Option<f64> {
        self.bath_hopping
    }

    /// Impurity hopping `t_d`, or `None` for a matrix-built model.
    #[must_use]
    pub fn impurity_hopping(&self) -> Option<f64> {
        self.impurity_hopping
    }

    /// Impurity onsite energy `eps_d`, or `None` for a matrix-built model
    /// (where it is already on the diagonal of
    /// [`PolaronModel::impurity_one_body`]).
    #[must_use]
    pub fn impurity_offset(&self) -> Option<f64> {
        self.impurity_offset
    }

    /// One-particle bath energies, the eigenvalues of
    /// [`PolaronModel::bath_one_body`] (in the ring shortcut `xi_k = eps_k - mu`),
    /// ascending.
    #[must_use]
    pub fn bath_energies(&self) -> &[f64] {
        &self.bath_energies
    }

    /// One-particle impurity energies, the eigenvalues of
    /// [`PolaronModel::impurity_one_body`] (in the ring shortcut `eps_k + eps_d`),
    /// ascending.
    #[must_use]
    pub fn impurity_energies(&self) -> &[f64] {
        &self.impurity_energies
    }

    /// Real-space bath mode amplitudes, `[k][site]`.
    #[must_use]
    pub fn bath_modes(&self) -> &[Vec<f64>] {
        &self.bath_modes
    }

    /// Real-space impurity mode amplitudes, `[k][site]`.
    #[must_use]
    pub fn impurity_modes(&self) -> &[Vec<f64>] {
        &self.impurity_modes
    }

    /// Site occupations ` <n^c_i> ` of the free bath.
    #[must_use]
    pub fn bath_density(&self) -> &[f64] {
        &self.bath_density
    }

    /// Total free-bath occupation ` <N_c> `.
    #[must_use]
    pub fn bath_number(&self) -> f64 {
        self.bath_number
    }

    /// Free-bath grand partition function `Z_c`.
    #[must_use]
    pub fn bath_partition(&self) -> f64 {
        self.bath_partition
    }

    /// Impurity one-particle partition function `tr K_d(beta)`.
    ///
    /// This is the weight of the empty closed-loop diagram; it is the
    /// reference (`Z_d`) that normalizes the partition series and the
    /// Monte Carlo vacuum.
    #[must_use]
    pub fn impurity_partition(&self) -> f64 {
        self.impurity_partition
    }

    /// Bare bath hole propagator `g^c(i,tau; j,tau')`.
    #[must_use]
    pub fn bath_propagator(
        &self,
        first: usize,
        tau_first: f64,
        second: usize,
        tau_second: f64,
    ) -> f64 {
        debug_assert!(first < self.sites && second < self.sites);
        let delta = tau_first - tau_second;
        let mut value = 0.0;
        for mode in 0..self.sites {
            let xi = self.bath_energies[mode];
            let occupation = self.fermi(xi);
            let statistical = if delta >= 0.0 {
                occupation
            } else {
                -(1.0 - occupation)
            };
            value += self.bath_modes[mode][first]
                * self.bath_modes[mode][second]
                * statistical
                * (xi * delta).exp();
        }
        value
    }

    /// Bare impurity kernel `K_d(i,tau; j,tau')` for `tau >= tau'`.
    ///
    /// Returns zero for `tau < tau'` (the causal ordering used by the world
    /// line); the kernel is a semigroup, `K(t1+t2) = K(t1) K(t2)`.
    #[must_use]
    pub fn impurity_kernel(
        &self,
        first: usize,
        tau_first: f64,
        second: usize,
        tau_second: f64,
    ) -> f64 {
        debug_assert!(first < self.sites && second < self.sites);
        if tau_first < tau_second {
            return 0.0;
        }
        let delta = tau_first - tau_second;
        let mut value = 0.0;
        for mode in 0..self.sites {
            value += self.impurity_modes[mode][first]
                * self.impurity_modes[mode][second]
                * (-self.impurity_energies[mode] * delta).exp();
        }
        value
    }

    /// Fermi function of a one-particle energy.
    fn fermi(&self, energy: f64) -> f64 {
        fermi_dirac(self.beta * energy)
    }

    /// Determinant of the `n x n` bare bath propagator matrix of `vertices`.
    ///
    /// `vertices` must be sorted by ascending time: at finite temperature the
    /// bare propagator is not antisymmetric in the time difference, so the
    /// determinant depends on the ordering.
    #[must_use]
    pub fn bath_determinant(&self, vertices: &[Vertex]) -> f64 {
        let order = vertices.len();
        if order == 0 {
            return 1.0;
        }
        let mut matrix = vec![0.0; order * order];
        for row in 0..order {
            for column in 0..order {
                let left = vertices[row];
                let right = vertices[column];
                matrix[row * order + column] =
                    self.bath_propagator(left.site, left.tau, right.site, right.tau);
            }
        }
        determinant_in_place(&mut matrix, order)
    }

    /// Impurity loop closed through the vertices:
    /// `sum_s K_d(s,beta;i_n,tau_n) ... K_d(i_1,tau_1;s,0)`.
    ///
    /// This is the impurity factor of a closed-loop (partition function)
    /// diagram. It is the free loop `tr K_d(beta)` for the empty
    /// configuration only: once vertices are present they pin the impurity
    /// sites, and the semigroup property collapses the sums to
    /// `K_d(i_n,beta;i_1,0)`.
    ///
    /// # Panics
    ///
    /// The vertex list must be sorted by ascending time.
    #[must_use]
    pub fn impurity_loop(&self, vertices: &[Vertex]) -> f64 {
        if vertices.is_empty() {
            return self.impurity_partition;
        }
        let (left, middle, right) = self.impurity_line_factors(self.beta, vertices);
        let mut trace = 0.0;
        for site in 0..self.sites {
            trace += left[site] * right[site];
        }
        middle * trace
    }

    /// Signed weight density of a closed-loop configuration:
    /// `(-U)^n det M` times [`Self::impurity_loop`].
    #[must_use]
    pub fn closed_weight(&self, vertices: &[Vertex]) -> f64 {
        let order = vertices.len();
        (-self.interaction).powi(order as i32)
            * self.bath_determinant(vertices)
            * self.impurity_loop(vertices)
    }

    /// Impurity matrix `K_d(t)` with entries `K_d(i,t; j,0)` (`M x M`, row major).
    #[must_use]
    pub fn impurity_matrix(&self, delta: f64) -> Vec<f64> {
        let sites = self.sites;
        let mut matrix = vec![0.0; sites * sites];
        for row in 0..sites {
            for column in 0..sites {
                matrix[row * sites + column] = self.impurity_kernel(row, delta, column, 0.0);
            }
        }
        matrix
    }

    /// Trace-averaged impurity line of an open world line.
    ///
    /// For vertices sorted by ascending time inside `[0, tau]` this is
    ///
    /// ```text
    /// (1/M) sum_s K_d(s,tau; i_n,tau_n) K_d(i_n,tau_n; i_{n-1},tau_{n-1})
    ///                                           ... K_d(i_1,tau_1; s,0) ,
    /// ```
    ///
    /// the impurity factor of the `tau`-ordered Green's-function integrand.
    /// The line is *not* a matrix product: the vertex sites are fixed, so only
    /// the entries between consecutive vertices enter.
    ///
    /// # Panics
    ///
    /// Panics in debug builds if the vertices are not sorted inside `[0, tau]`.
    #[must_use]
    pub fn impurity_line(&self, tau: f64, vertices: &[Vertex]) -> f64 {
        if vertices.is_empty() {
            return self.free_local_green(tau);
        }
        let (left, middle, right) = self.impurity_line_factors(tau, vertices);
        let mut trace = 0.0;
        for site in 0..self.sites {
            trace += left[site] * right[site];
        }
        middle * trace / self.sites as f64
    }

    /// Open line split into its rank-one factors `(left, middle, right)`.
    ///
    /// `left[s] = K_d(s,tau; i_n,tau_n)`, `right[s] = K_d(i_1,tau_1; s,0)`
    /// and `middle` is the product of the kernel entries between consecutive
    /// vertices; the full `M x M` open-line matrix is `middle * left (x) right`.
    ///
    /// # Panics
    ///
    /// The vertex list must be non-empty and sorted inside `[0, tau]`.
    #[must_use]
    pub fn impurity_line_factors(
        &self,
        tau: f64,
        vertices: &[Vertex],
    ) -> (Vec<f64>, f64, Vec<f64>) {
        let sites = self.sites;
        assert!(!vertices.is_empty(), "empty open lines use the free kernel");
        debug_assert!(vertices.windows(2).all(|pair| pair[0].tau <= pair[1].tau));
        debug_assert!(vertices.last().is_some_and(|last| last.tau <= tau));
        let order = vertices.len();
        let mut middle = 1.0;
        for index in 1..order {
            middle *= self.impurity_kernel(
                vertices[index].site,
                vertices[index].tau,
                vertices[index - 1].site,
                vertices[index - 1].tau,
            );
        }
        let last = vertices[order - 1];
        let first = vertices[0];
        let left = (0..sites)
            .map(|site| self.impurity_kernel(site, tau, last.site, last.tau))
            .collect();
        let right = (0..sites)
            .map(|site| self.impurity_kernel(first.site, first.tau, site, 0.0))
            .collect();
        (left, middle, right)
    }

    /// Signed weight density of an open line: `(-U)^n det M` times the
    /// trace-averaged impurity line.
    ///
    /// This is the `tau`-ordered Green's-function integrand divided by
    /// `Z_c`; the vertices must be sorted inside `[0, tau]`.
    #[must_use]
    pub fn open_weight(&self, tau: f64, vertices: &[Vertex]) -> f64 {
        let order = vertices.len();
        (-self.interaction).powi(order as i32)
            * self.bath_determinant(vertices)
            * self.impurity_line(tau, vertices)
    }

    /// Local (site-averaged) free impurity Green's function `(1/M) tr K_d(tau)`.
    #[must_use]
    pub fn free_local_green(&self, tau: f64) -> f64 {
        let sites = self.sites;
        let matrix = self.impurity_matrix(tau);
        let mut trace = 0.0;
        for site in 0..sites {
            trace += matrix[site * sites + site];
        }
        trace / sites as f64
    }
}

/// Ring one-body matrix `-t A + diagonal`, with the hopping on the ring bonds
/// and the chemical potential (or onsite energy) on the diagonal.
///
/// Rings with fewer than three sites have no genuine two-directional hopping
/// and are returned as a diagonal matrix, matching the historical parameter
/// path.
fn ring_one_body(sites: usize, hopping: f64, diagonal: f64) -> DMatrix<f64> {
    let mut matrix = DMatrix::<f64>::zeros(sites, sites);
    for site in 0..sites {
        // Adding +0.0 normalises a `-0.0` diagonal to `+0.0` and leaves every
        // other value untouched, so a ring built from `mu = 0` reproduces the
        // matrix that starts from zeros.
        matrix[(site, site)] = diagonal + 0.0;
    }
    if sites >= 3 {
        for site in 0..sites {
            let neighbour = (site + 1) % sites;
            matrix[(site, neighbour)] -= hopping;
            matrix[(neighbour, site)] -= hopping;
        }
    }
    matrix
}

/// Fermi function `1/(1 + exp(x))`, overflow safe at large `|x|`.
fn fermi_dirac(argument: f64) -> f64 {
    if argument > 40.0 {
        0.0
    } else if argument < -40.0 {
        1.0
    } else {
        1.0 / (1.0 + argument.exp())
    }
}

/// Determinant of a row-major `n x n` matrix by Gaussian elimination.
///
/// Overwrites `matrix` with its LU factors; partial pivoting keeps the
/// evaluation stable for the (small, possibly near-singular) propagator
/// matrices of the expansion.
fn determinant_in_place(matrix: &mut [f64], order: usize) -> f64 {
    debug_assert_eq!(matrix.len(), order * order);
    let mut value = 1.0;
    for column in 0..order {
        let mut pivot = column;
        let mut best = matrix[column * order + column].abs();
        for row in (column + 1)..order {
            let candidate = matrix[row * order + column].abs();
            if candidate > best {
                best = candidate;
                pivot = row;
            }
        }
        if best == 0.0 {
            return 0.0;
        }
        if pivot != column {
            for entry in 0..order {
                matrix.swap(column * order + entry, pivot * order + entry);
            }
            value = -value;
        }
        let diagonal = matrix[column * order + column];
        value *= diagonal;
        for row in (column + 1)..order {
            let factor = matrix[row * order + column] / diagonal;
            if factor != 0.0 {
                for entry in column..order {
                    matrix[row * order + entry] -= factor * matrix[column * order + entry];
                }
            }
        }
    }
    value
}

/// Truncated `U`-series of `Z_1/(Z_c Z_d)`.
#[derive(Debug, Clone, PartialEq)]
pub struct SeriesEstimate {
    /// Truncation order.
    pub max_order: usize,
    /// Time slices used per integration dimension.
    pub slices: usize,
    /// Coefficients `c_n` of `Z_1/(Z_c Z_d) = sum_n c_n`, with `c_0 = 1`.
    pub orders: Vec<f64>,
    /// Partial sum of the retained coefficients.
    pub total: f64,
}

/// Truncated `U`-series of the impurity Green's function.
#[derive(Debug, Clone, PartialEq)]
pub struct GreenSeries {
    /// Truncation order.
    pub max_order: usize,
    /// Time slices used per integration dimension.
    pub slices: usize,
    /// Imaginary time at which the Green's function is evaluated.
    pub tau: f64,
    /// Order-`n` numerator matrices `G_n(tau)`, with `orders[0] = K_d(tau)`.
    pub orders: Vec<DMatrix<f64>>,
    /// `G(tau) = sum_n orders[n]`, an `M x M` matrix. The bath is traced out
    /// and only `Z_c` is divided out, so no further normalization is applied.
    pub green: DMatrix<f64>,
}

impl GreenSeries {
    /// Site-averaged (local) Green's function `(1/M) tr G(tau)`.
    #[must_use]
    pub fn local(&self) -> f64 {
        let sites = self.green.nrows();
        let mut trace = 0.0;
        for site in 0..sites {
            trace += self.green[(site, site)];
        }
        trace / sites as f64
    }
}

/// Polaron excitation energy from the long-time decay of the Green's function.
///
/// At large `tau` the local Green's function behaves as
/// `G(tau) ~ A exp(-Delta E tau)`, so
/// `Delta E = -ln[G(tau_2)/G(tau_1)] / (tau_2 - tau_1)`. Returns
/// [`f64::NAN`] if either value is non-positive or the times are not
/// increasing.
#[must_use]
pub fn decay_energy(tau_first: f64, green_first: f64, tau_second: f64, green_second: f64) -> f64 {
    if green_first <= 0.0 || green_second <= 0.0 || tau_second <= tau_first {
        return f64::NAN;
    }
    -(green_second / green_first).ln() / (tau_second - tau_first)
}

impl PolaronModel {
    /// Truncated `U`-series of `Z/Z_c` by deterministic cubature.
    ///
    /// The ordered simplex `0 < tau_1 < ... < tau_n < beta` is meshed with
    /// `slices` equal slabs. A cell is a multiset of slab labels: `c_j`
    /// vertices may share slab `j`, in which case their times sit at the
    /// centroid of the ordered `c_j`-simplex inside that slab,
    /// `tau = (j-1) h + h (k+1)/(c_j+1)`, and the cell carries its exact
    /// ordered volume `h^n / prod_j c_j!`. The centroid matters: at a
    /// coincident-time centroid two rows of the determinant coincide, the
    /// weight collapses to zero and the quadrature is biased at `O(h)`.
    /// Summing over multisets reproduces the full simplex volume
    /// `beta^n/n!` exactly, and the centroid rule is exact for a constant
    /// integrand, so the quadrature is second order in `h`.
    ///
    /// # Errors
    ///
    /// Returns [`DiagrammaticError`] for `max_order > MAX_SERIES_ORDER`,
    /// `slices` outside `2..=MAX_SERIES_SLICES`, `max_order > slices`, or a
    /// configuration count above [`MAX_CONFIGURATIONS`].
    pub fn series_partition(
        &self,
        max_order: usize,
        slices: usize,
    ) -> Result<SeriesEstimate, DiagrammaticError> {
        self.validate_series(max_order, slices)?;
        let sites = self.sites;
        let spacing = self.beta / slices as f64;
        let mut orders = vec![0.0; max_order + 1];
        orders[0] = 1.0;
        let mut vertices: Vec<Vertex> = Vec::with_capacity(max_order);
        for (order, slot) in orders.iter_mut().enumerate().skip(1) {
            let mut sum = 0.0;
            for_each_multiset(order, slices, &mut |times| {
                let taus = cell_times(times, spacing);
                let volume = cell_volume(order, times, spacing);
                let mut subtotal = 0.0;
                for_each_radix(order, sites, &mut |vertex_sites| {
                    vertices.clear();
                    for index in 0..order {
                        vertices.push(Vertex::new(vertex_sites[index], taus[index]));
                    }
                    subtotal += self.closed_weight(&vertices);
                });
                sum += volume * subtotal;
            });
            *slot = sum / self.impurity_partition;
        }
        let total = orders.iter().sum();
        Ok(SeriesEstimate {
            max_order,
            slices,
            orders,
            total,
        })
    }

    /// Truncated `U`-series of the impurity Green's function.
    ///
    /// Vertices are integrated over `0 < tau_1 < ... < tau_n < tau` on the
    /// same centroid rule as [`Self::series_partition`]; the open impurity
    /// line contributes the ordered kernel product between consecutive
    /// vertices. Only `Z_c` is divided out: the impurity is created and
    /// annihilated, so this is a bare amplitude rather than a thermal average
    /// of the impurity.
    ///
    /// # Errors
    ///
    /// Returns [`DiagrammaticError`] for `tau` outside `(0, beta]` and for the
    /// same series-size restrictions as [`Self::series_partition`].
    pub fn series_green(
        &self,
        tau: f64,
        max_order: usize,
        slices: usize,
    ) -> Result<GreenSeries, DiagrammaticError> {
        if !tau.is_finite() || tau <= 0.0 || tau > self.beta {
            return Err(DiagrammaticError::parameter(
                "tau",
                format!(
                    "tau must lie in (0, beta], got {tau} with beta {}",
                    self.beta
                ),
            ));
        }
        self.validate_series(max_order, slices)?;
        let sites = self.sites;
        let spacing = tau / slices as f64;
        let block = sites * sites;
        let mut orders = vec![DMatrix::zeros(sites, sites); max_order + 1];
        orders[0] = DMatrix::from_row_slice(sites, sites, &self.impurity_matrix(tau));
        let mut vertices: Vec<Vertex> = Vec::with_capacity(max_order);
        for (order, slot) in orders.iter_mut().enumerate().skip(1) {
            let mut accumulated = vec![0.0; block];
            for_each_multiset(order, slices, &mut |times| {
                let taus = cell_times(times, spacing);
                let volume = cell_volume(order, times, spacing);
                let mut partial = vec![0.0; block];
                for_each_radix(order, sites, &mut |vertex_sites| {
                    vertices.clear();
                    for index in 0..order {
                        vertices.push(Vertex::new(vertex_sites[index], taus[index]));
                    }
                    let determinant = self.bath_determinant(&vertices);
                    if determinant != 0.0 {
                        let (left, middle, right) = self.impurity_line_factors(tau, &vertices);
                        let scale = determinant * middle;
                        for out_site in 0..sites {
                            for in_site in 0..sites {
                                partial[out_site * sites + in_site] +=
                                    scale * left[out_site] * right[in_site];
                            }
                        }
                    }
                });
                for entry in 0..block {
                    accumulated[entry] += volume * partial[entry];
                }
            });
            let coefficient = (-self.interaction).powi(order as i32);
            *slot = DMatrix::from_row_slice(sites, sites, &accumulated) * coefficient;
        }
        let mut green = DMatrix::zeros(sites, sites);
        for order in &orders {
            green += order;
        }
        Ok(GreenSeries {
            max_order,
            slices,
            tau,
            orders,
            green,
        })
    }

    /// Reject series that are outside the supported size.
    fn validate_series(&self, max_order: usize, slices: usize) -> Result<(), DiagrammaticError> {
        if max_order > MAX_SERIES_ORDER {
            return Err(DiagrammaticError::parameter(
                "max_order",
                format!("deterministic series supports at most order {MAX_SERIES_ORDER}"),
            ));
        }
        if !(2..=MAX_SERIES_SLICES).contains(&slices) {
            return Err(DiagrammaticError::parameter(
                "slices",
                format!("slices must lie in 2..={MAX_SERIES_SLICES}, got {slices}"),
            ));
        }
        if max_order > slices {
            return Err(DiagrammaticError::parameter(
                "max_order",
                format!("order {max_order} needs at least that many slices, got {slices}"),
            ));
        }
        // multiset count C(slices + n - 1, n) times the M^n site assignments
        let mut log_configurations = max_order as f64 * (self.sites as f64).ln();
        for step in 0..max_order {
            log_configurations +=
                ((slices + max_order - 1 - step) as f64).ln() - ((step + 1) as f64).ln();
        }
        if log_configurations > MAX_CONFIGURATIONS.ln() {
            return Err(DiagrammaticError::parameter(
                "max_order",
                format!(
                    "estimated {:.3e} configurations exceeds the {:.1e} cap; reduce max_order or slices",
                    log_configurations.exp(),
                    MAX_CONFIGURATIONS
                ),
            ));
        }
        Ok(())
    }
}

/// Times of the vertices inside their slabs, at the centroid of the ordered
/// sub-simplex of the points sharing a slab.
///
/// `times` holds non-decreasing 1-based slab labels; the returned times are
/// strictly increasing and lie inside their own slabs.
fn cell_times(times: &[usize], spacing: f64) -> Vec<f64> {
    let mut result = Vec::with_capacity(times.len());
    let mut start = 0;
    while start < times.len() {
        let mut end = start;
        while end + 1 < times.len() && times[end + 1] == times[start] {
            end += 1;
        }
        let count = end - start + 1;
        let base = (times[start] - 1) as f64 * spacing;
        for offset in 0..count {
            let fraction = (offset + 1) as f64 / (count + 1) as f64;
            result.push(base + spacing * fraction);
        }
        start = end + 1;
    }
    result
}

/// Volume of the ordered-simplex cell whose vertices fall in the slabs
/// `times` (non-decreasing 1-based labels).
///
/// A cell in which `c_j` vertices share slab `j` has volume
/// `spacing^n / prod_j c_j!`: the vertices are ordered, so equal slab labels
/// keep only `1/prod c_j!` of the cube. Summing over all multisets reproduces
/// the full simplex volume `beta^n / n!` exactly, which makes the quadrature
/// exact for a constant integrand.
fn cell_volume(order: usize, times: &[usize], spacing: f64) -> f64 {
    let mut volume = spacing.powi(order as i32);
    let mut start = 0;
    while start < times.len() {
        let mut end = start;
        while end < times.len() && times[end] == times[start] {
            end += 1;
        }
        volume /= factorial(end - start);
        start = end;
    }
    volume
}

/// `n!` as a float.
fn factorial(order: usize) -> f64 {
    (2..=order).fold(1.0, |accumulated, step| accumulated * step as f64)
}

/// Visit every non-decreasing `order`-tuple of slab indices from `1..=slices`.
///
/// Non-decreasing tuples enumerate the cells of the ordered simplex: several
/// vertices may share a slab, and hence a coincident centroid time.
fn for_each_multiset<Visit: FnMut(&[usize])>(order: usize, slices: usize, visit: &mut Visit) {
    if order == 0 {
        visit(&[]);
        return;
    }
    if slices == 0 {
        return;
    }
    let mut indices = vec![1usize; order];
    loop {
        visit(&indices);
        let mut cursor = order;
        loop {
            if cursor == 0 {
                return;
            }
            cursor -= 1;
            if indices[cursor] < slices {
                let value = indices[cursor] + 1;
                for entry in indices.iter_mut().skip(cursor) {
                    *entry = value;
                }
                break;
            }
        }
    }
}

/// Visit every `digits`-tuple of indices in `0..base` in odometer order.
fn for_each_radix<Visit: FnMut(&[usize])>(digits: usize, base: usize, visit: &mut Visit) {
    if digits == 0 {
        visit(&[]);
        return;
    }
    if base == 0 {
        return;
    }
    let mut values = vec![0usize; digits];
    loop {
        visit(&values);
        let mut cursor = digits;
        loop {
            if cursor == 0 {
                return;
            }
            cursor -= 1;
            values[cursor] += 1;
            if values[cursor] < base {
                break;
            }
            values[cursor] = 0;
        }
    }
}

/// Observable measured by a [`CdetSampler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CdetChannel {
    /// Closed impurity loop: the partition function ratio `Z/Z_c`.
    Partition,
    /// Open impurity line: the site-averaged Green's function `G_loc(tau)`.
    LocalGreen,
}

impl CdetChannel {
    /// Short label used in reports.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Partition => "Z/Z_c",
            Self::LocalGreen => "G_loc",
        }
    }
}

/// One Metropolis run of the determinant sampler.
#[derive(Debug, Clone, PartialEq)]
pub struct CdetRun {
    /// Observable that was measured.
    pub channel: CdetChannel,
    /// Integration window: `beta` for the partition function, `tau` for the
    /// Green's function.
    pub window: f64,
    /// Measurement sweeps.
    pub sweeps: usize,
    /// Number of bins used for the error estimate.
    pub bins: usize,
    /// Fraction of measurements in the empty configuration.
    pub vacuum_fraction: f64,
    /// Average sign over all measurements (the empty configuration counts
    /// as `+1`); this is the `<sgn>` entering the estimator.
    pub average_sign: f64,
    /// Bin standard error of [`Self::average_sign`].
    pub average_sign_error: f64,
    /// Average sign restricted to non-empty configurations: the severity of
    /// the fermionic sign problem itself.
    pub nonvacuum_sign: f64,
    /// Mean diagram order of the sampled configurations.
    pub average_order: f64,
    /// `Z/Z_c` or `G_loc(tau)`.
    pub estimate: f64,
    /// Bin standard error of [`Self::estimate`].
    pub estimate_error: f64,
}

/// Metropolis sampler for the determinant expansion.
///
/// The extended configuration space contains the empty configuration with
/// weight `|reference|` (`Z_d` for the partition function, `K_loc(tau)` for
/// the Green's function) and every vertex set with weight `|w|`. One sweep
/// attempts an insertion `(site, tau)`, a deletion and a displacement; the
/// ratios follow the uniform proposal densities and cancel the `1/n!`.
#[derive(Debug, Clone)]
pub struct CdetSampler<'a> {
    model: &'a PolaronModel,
    channel: CdetChannel,
    window: f64,
    max_order: usize,
    reference: f64,
}

impl<'a> CdetSampler<'a> {
    /// Build a sampler.
    ///
    /// * `channel` -- partition function or local Green's function;
    /// * `max_order` -- largest diagram order the sampler may visit, in
    ///   `1..=MAX_SAMPLING_ORDER`;
    /// * `window` -- integration window: use `beta` for the partition
    ///   function and the `tau` of the Green's function otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`DiagrammaticError`] for an out-of-range order or window, or
    /// if the vacuum reference weight vanishes (a vanishing reference makes
    /// the estimator ill-conditioned).
    pub fn new(
        model: &'a PolaronModel,
        channel: CdetChannel,
        window: f64,
        max_order: usize,
    ) -> Result<Self, DiagrammaticError> {
        if max_order == 0 || max_order > MAX_SAMPLING_ORDER {
            return Err(DiagrammaticError::parameter(
                "max_order",
                format!("sampler order must lie in 1..={MAX_SAMPLING_ORDER}, got {max_order}"),
            ));
        }
        if !window.is_finite() || window <= 0.0 || window > model.beta() {
            return Err(DiagrammaticError::parameter(
                "window",
                format!(
                    "window must lie in (0, beta] = (0, {}], got {window}",
                    model.beta()
                ),
            ));
        }
        if channel == CdetChannel::Partition && (window - model.beta()).abs() > 1.0e-9 {
            return Err(DiagrammaticError::parameter(
                "window",
                "the partition-function channel integrates over the full beta".to_string(),
            ));
        }
        let reference = match channel {
            CdetChannel::Partition => model.impurity_partition(),
            CdetChannel::LocalGreen => model.free_local_green(window),
        };
        if !reference.is_finite() || reference == 0.0 {
            return Err(DiagrammaticError::parameter(
                "reference",
                format!("the vacuum reference weight is {reference}; renormalize eps_d or tau"),
            ));
        }
        Ok(Self {
            model,
            channel,
            window,
            max_order,
            reference,
        })
    }

    /// Vacuum reference weight (signed): `Z_d` or `K_loc(window)`.
    #[must_use]
    pub fn reference(&self) -> f64 {
        self.reference
    }

    /// Signed weight density of a configuration, `(-U)^n det M` times the
    /// impurity line factor.
    #[must_use]
    pub fn signed_weight(&self, vertices: &[Vertex]) -> f64 {
        match self.channel {
            CdetChannel::Partition => self.model.closed_weight(vertices),
            CdetChannel::LocalGreen => self.model.open_weight(self.window, vertices),
        }
    }

    /// Target density of the extended configuration space: `|w|`, with the
    /// empty configuration weighted by `|reference|`.
    #[must_use]
    pub fn density(&self, vertices: &[Vertex]) -> f64 {
        if vertices.is_empty() {
            self.reference.abs()
        } else {
            self.signed_weight(vertices).abs()
        }
    }

    /// Run `thermalization` sweeps discarded, then `sweeps` measurement
    /// sweeps grouped in `bins` bins.
    ///
    /// # Panics
    ///
    /// Panics if `sweeps == 0` or `bins == 0`.
    #[must_use]
    pub fn run(
        &self,
        rng: &mut impl Rng,
        thermalization: usize,
        sweeps: usize,
        bins: usize,
    ) -> CdetRun {
        assert!(sweeps > 0, "sweeps must be positive");
        assert!(bins > 0, "bins must be positive");
        let bins = bins.min(sweeps);
        let per_bin = sweeps / bins;
        let mut vertices: Vec<Vertex> = Vec::new();
        let mut current = self.density(&vertices);
        for _ in 0..thermalization {
            self.sweep(&mut vertices, &mut current, rng);
        }
        let mut estimates = Vec::with_capacity(bins);
        let mut sign_means = Vec::with_capacity(bins);
        let mut vacuum_total = 0usize;
        let mut nonvacuum_sign_sum = 0.0;
        let mut nonvacuum_count = 0usize;
        let mut order_total = 0.0;
        let mut measurements = 0usize;
        for _ in 0..bins {
            let mut vacuum = 0usize;
            let mut sign_sum = 0.0;
            for _ in 0..per_bin {
                self.sweep(&mut vertices, &mut current, rng);
                measurements += 1;
                order_total += vertices.len() as f64;
                if vertices.is_empty() {
                    vacuum += 1;
                    vacuum_total += 1;
                    sign_sum += 1.0;
                } else {
                    let sign = self.signed_weight(&vertices).signum();
                    sign_sum += sign;
                    nonvacuum_sign_sum += sign;
                    nonvacuum_count += 1;
                }
            }
            let vacuum_fraction = vacuum as f64 / per_bin as f64;
            let sign_mean = sign_sum / per_bin as f64;
            estimates.push(self.estimator(vacuum_fraction, sign_mean));
            sign_means.push(sign_mean);
        }
        let estimate = mean(&estimates);
        let estimate_error = standard_error(&estimates);
        let average_sign = mean(&sign_means);
        let average_sign_error = standard_error(&sign_means);
        let nonvacuum_sign = if nonvacuum_count == 0 {
            f64::NAN
        } else {
            nonvacuum_sign_sum / nonvacuum_count as f64
        };
        CdetRun {
            channel: self.channel,
            window: self.window,
            sweeps,
            bins,
            vacuum_fraction: vacuum_total as f64 / measurements as f64,
            average_sign,
            average_sign_error,
            nonvacuum_sign,
            average_order: order_total / measurements as f64,
            estimate,
            estimate_error,
        }
    }

    /// Estimator combining the vacuum fraction and the average sign.
    ///
    /// `pi_vac` is floored at half a measurement so that a run that never
    /// visits the vacuum reports a large error instead of dividing by zero.
    fn estimator(&self, vacuum_fraction: f64, average_sign: f64) -> f64 {
        let pi_vac = vacuum_fraction.max(1.0e-12);
        let series = self.reference.abs() * average_sign / pi_vac;
        match self.channel {
            CdetChannel::Partition => series / self.reference,
            CdetChannel::LocalGreen => series,
        }
    }

    /// One Metropolis move per sweep: an insertion, a deletion or a
    /// displacement, each with probability `1/3`.
    ///
    /// Insertion and deletion are proposed with the same probability, so their
    /// statistics cancel in the balance ratio. With a uniform `(site, tau)`
    /// insertion density the remaining factors are the standard variable-length
    /// ones: `volume / (n+1)` for an insertion into an `n`-vertex
    /// configuration and `n / volume` for a deletion from one. Attempting an
    /// insertion and a deletion in *every* sweep instead would make the vacuum
    /// absorbing, because the deletion that mirrors an accepted insertion is
    /// then always accepted.
    fn sweep(&self, vertices: &mut Vec<Vertex>, current: &mut f64, rng: &mut impl Rng) {
        let sites = self.model.sites();
        let volume = self.window * sites as f64;
        let choice = rng.random::<f64>();
        if choice < 1.0 / 3.0 {
            if vertices.len() >= self.max_order {
                return;
            }
            let site = rng.random_range(0..sites);
            let tau = rng.random::<f64>() * self.window;
            let candidate = insert_sorted(vertices, Vertex::new(site, tau));
            let weight = self.density(&candidate);
            let ratio = weight * volume / (*current * (vertices.len() + 1) as f64);
            if ratio >= 1.0 || rng.random::<f64>() < ratio {
                *vertices = candidate;
                *current = weight;
            }
        } else if choice < 2.0 / 3.0 {
            if vertices.is_empty() {
                return;
            }
            let index = rng.random_range(0..vertices.len());
            let mut candidate = vertices.clone();
            candidate.remove(index);
            let weight = self.density(&candidate);
            let ratio = weight * vertices.len() as f64 / (*current * volume);
            if ratio >= 1.0 || rng.random::<f64>() < ratio {
                *vertices = candidate;
                *current = weight;
            }
        } else {
            if vertices.is_empty() {
                return;
            }
            let index = rng.random_range(0..vertices.len());
            let site = rng.random_range(0..sites);
            let tau = rng.random::<f64>() * self.window;
            let mut candidate = vertices.clone();
            candidate.remove(index);
            let candidate = insert_sorted(&candidate, Vertex::new(site, tau));
            let weight = self.density(&candidate);
            let ratio = weight / *current;
            if ratio >= 1.0 || rng.random::<f64>() < ratio {
                *vertices = candidate;
                *current = weight;
            }
        }
    }
}

/// Largest order the Metropolis sampler may visit.
pub const MAX_SAMPLING_ORDER: usize = 64;

/// Insert a vertex into a time-sorted list.
fn insert_sorted(vertices: &[Vertex], vertex: Vertex) -> Vec<Vertex> {
    let position = vertices.partition_point(|existing| existing.tau <= vertex.tau);
    let mut result = vertices.to_vec();
    result.insert(position, vertex);
    result
}

/// Arithmetic mean; the empty slice yields `NAN`.
fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

/// Standard error of the mean from bin values; `NAN` for a single bin.
fn standard_error(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return f64::NAN;
    }
    let average = mean(values);
    let variance = values
        .iter()
        .map(|value| (value - average) * (value - average))
        .sum::<f64>()
        / (values.len() - 1) as f64;
    (variance / values.len() as f64).sqrt()
}
