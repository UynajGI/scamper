//! Finite-temperature Hubbard model for determinant QMC.
//!
//! `H = -t sum_<ij>,s (c^dag c + h.c.) - mu sum n + U sum (n_up-1/2)(n_down-1/2)`.
//!
//! The Hirsch-Hubbard-Stratonovich decomposition
//!
//! `exp(-dt U (n_up-1/2)(n_down-1/2))`
//! `  = 1/2 exp(-dt U/4) sum_{s=+-1} exp(lambda s (n_up - n_down))`,
//! `cosh(lambda) = exp(dt U/2)`,
//!
//! turns the interacting problem into two free-fermion determinants coupled
//! to an Ising field on the `slices x sites` space-time lattice.

use nalgebra::DMatrix;

use crate::capabilities::determinant::{DenseMatrix, InverseMatrix, MatrixError};
use crate::graph::CsrGraph;

const FERMI_CLIP: f64 = 40.0;

/// Validated Hubbard parameters and cached single-particle propagator.
#[derive(Debug, Clone)]
pub struct HubbardModel {
    kernel: HubbardKernel,
    slices: usize,
    delta_tau: f64,
    lambda: f64,
    half_hop: DenseMatrix,
}

#[derive(Debug, Clone)]
pub struct HubbardKernel {
    graph: CsrGraph,
    hopping: f64,
    interaction: f64,
    chemical_potential: f64,
    beta: f64,
    eigenvalues: Vec<f64>,
    eigenvectors: DenseMatrix,
}

// The original replay-v1 writer persisted Debug output before HubbardKernel was split out.
#[cfg(feature = "hdf5")]
pub(super) struct ReplayV1Model<'a>(pub(super) &'a HubbardModel);

#[cfg(feature = "hdf5")]
impl std::fmt::Debug for ReplayV1Model<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let m = self.0;
        f.debug_struct("HubbardModel")
            .field("graph", &m.graph)
            .field("hopping", &m.hopping)
            .field("interaction", &m.interaction)
            .field("chemical_potential", &m.chemical_potential)
            .field("beta", &m.beta)
            .field("slices", &m.slices)
            .field("delta_tau", &m.delta_tau)
            .field("lambda", &m.lambda)
            .field("half_hop", &m.half_hop)
            .field("eigenvalues", &m.eigenvalues)
            .field("eigenvectors", &m.eigenvectors)
            .finish()
    }
}

impl HubbardKernel {
    pub fn new(
        graph: CsrGraph,
        hopping: f64,
        interaction: f64,
        chemical_potential: f64,
        beta: f64,
    ) -> Result<Self, String> {
        if !hopping.is_finite() {
            return Err("hopping must be finite".into());
        }
        if !interaction.is_finite() || interaction < 0.0 {
            return Err("interaction must be finite and non-negative".into());
        }
        if !chemical_potential.is_finite() {
            return Err("chemical potential must be finite".into());
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err("beta must be finite and positive".into());
        }
        if graph.site_count() == 0 {
            return Err("Hubbard model requires at least one site".into());
        }
        let sites = graph.site_count();
        // Single-particle K = -t adjacency - mu I.
        let mut hopping_matrix = DenseMatrix::zeros(sites, sites);
        for edge in graph.edges() {
            hopping_matrix[(edge.source, edge.target)] = -hopping;
            hopping_matrix[(edge.target, edge.source)] = -hopping;
        }
        for site in 0..sites {
            hopping_matrix[(site, site)] = -chemical_potential;
        }
        let nalgebra_h = DMatrix::from_row_slice(sites, sites, hopping_matrix.data());
        let eigen = crate::capabilities::free_fermion::one_body_eigen(&nalgebra_h)
            .map_err(|error| error.to_string())?;
        let eigenvalues = eigen.eigenvalues.iter().copied().collect::<Vec<_>>();
        let mut eigenvector_data = Vec::with_capacity(sites * sites);
        for row in 0..sites {
            for column in 0..sites {
                eigenvector_data.push(eigen.eigenvectors[(row, column)]);
            }
        }
        let eigenvectors = DenseMatrix::from_row_major(sites, sites, eigenvector_data)
            .map_err(|error| error.to_string())?;
        Ok(Self {
            graph,
            hopping,
            interaction,
            chemical_potential,
            beta,
            eigenvalues,
            eigenvectors,
        })
    }

    /// Topology.
    pub fn graph(&self) -> &CsrGraph {
        &self.graph
    }

    /// Hopping amplitude.
    pub fn hopping(&self) -> f64 {
        self.hopping
    }

    /// Hubbard interaction.
    pub fn interaction(&self) -> f64 {
        self.interaction
    }

    /// Chemical potential.
    pub fn chemical_potential(&self) -> f64 {
        self.chemical_potential
    }

    /// Inverse temperature.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Number of spatial sites.
    pub fn site_count(&self) -> usize {
        self.graph.site_count()
    }

    /// Finite-temperature non-interacting lattice Green's function
    /// `G0(i, tau; j, 0)` with the antiperiodic convention.
    ///
    /// `G(i, 0; j, 0)` returns the equal-time `G(0^-) = <c_j^dag c_i>`.
    pub fn lattice_green_function(&self, site_i: usize, site_j: usize, tau: f64) -> f64 {
        let shifts = (tau / self.beta).floor() as i64;
        let time = tau.rem_euclid(self.beta);
        let sign = if shifts.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let sites = self.site_count();
        if time.abs() < 1e-12 {
            let value = (0..sites)
                .map(|level| {
                    self.eigenvectors[(site_i, level)]
                        * self.eigenvectors[(site_j, level)]
                        * fermi(self.eigenvalues[level], self.beta)
                })
                .sum::<f64>();
            return sign * value;
        }
        let value = -(0..sites)
            .map(|level| {
                self.eigenvectors[(site_i, level)]
                    * self.eigenvectors[(site_j, level)]
                    * (-time * self.eigenvalues[level]).exp()
                    * (1.0 - fermi(self.eigenvalues[level], self.beta))
            })
            .sum::<f64>();
        sign * value
    }
}

impl std::ops::Deref for HubbardModel {
    type Target = HubbardKernel;
    fn deref(&self) -> &Self::Target {
        &self.kernel
    }
}

impl HubbardModel {
    // Require exact agreement of the reconstructed one-body caches as well
    // as the Hamiltonian. A different eigensolver may change their low bits.
    #[cfg(feature = "hdf5")]
    pub(super) fn checkpoint_identity(&self, out: &mut Vec<u8>) {
        use crate::capabilities::snapshot::{graph_identity, State};
        graph_identity(&self.graph, out);
        [
            self.hopping,
            self.interaction,
            self.chemical_potential,
            self.beta,
            self.delta_tau,
            self.lambda,
        ]
        .put(out);
        self.slices.put(out);
        self.half_hop.put(out);
        self.eigenvalues.put(out);
        self.eigenvectors.put(out);
    }

    /// Construct a model on an arbitrary CSR graph.
    pub fn new(
        graph: CsrGraph,
        hopping: f64,
        interaction: f64,
        chemical_potential: f64,
        beta: f64,
        slices: usize,
    ) -> Result<Self, String> {
        if slices < 2 {
            return Err("Trotter slices must be at least 2".into());
        }
        let kernel = HubbardKernel::new(graph, hopping, interaction, chemical_potential, beta)?;
        let sites = kernel.site_count();
        let delta_tau = beta / slices as f64;
        let lambda = if interaction == 0.0 {
            0.0
        } else {
            (0.5 * delta_tau * interaction).exp().acosh()
        };
        let mut half_hop = DMatrix::<f64>::zeros(sites, sites);
        for row in 0..sites {
            for column in 0..sites {
                let mut sum = 0.0;
                for level in 0..sites {
                    sum += kernel.eigenvectors[(row, level)]
                        * (-0.5 * delta_tau * kernel.eigenvalues[level]).exp()
                        * kernel.eigenvectors[(column, level)];
                }
                half_hop[(row, column)] = sum;
            }
        }
        let half_hop =
            DenseMatrix::from_row_major(sites, sites, half_hop.iter().copied().collect())
                .map_err(|error| error.to_string())?;
        Ok(Self {
            kernel,
            slices,
            delta_tau,
            lambda,
            half_hop,
        })
    }

    /// Topology.
    pub fn graph(&self) -> &CsrGraph {
        self.kernel.graph()
    }

    /// Hopping amplitude.
    pub fn hopping(&self) -> f64 {
        self.kernel.hopping()
    }

    /// Hubbard interaction.
    pub fn interaction(&self) -> f64 {
        self.kernel.interaction()
    }

    /// Chemical potential.
    pub fn chemical_potential(&self) -> f64 {
        self.kernel.chemical_potential()
    }

    /// Inverse temperature.
    pub fn beta(&self) -> f64 {
        self.kernel.beta()
    }

    /// Number of spatial sites.
    pub fn site_count(&self) -> usize {
        self.kernel.site_count()
    }

    /// Finite-temperature non-interacting lattice Green's function
    /// `G0(i, tau; j, 0)` with the antiperiodic convention.
    ///
    /// `G(i, 0; j, 0)` returns the equal-time `G(0^-) = <c_j^dag c_i>`.
    pub fn lattice_green_function(&self, site_i: usize, site_j: usize, tau: f64) -> f64 {
        self.kernel.lattice_green_function(site_i, site_j, tau)
    }

    /// Number of Trotter slices.
    pub fn slices(&self) -> usize {
        self.slices
    }

    /// Trotter step.
    pub fn delta_tau(&self) -> f64 {
        self.delta_tau
    }

    /// HS coupling.
    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Number of HS fields.
    pub fn field_count(&self) -> usize {
        self.slices * self.site_count()
    }

    pub(super) fn half_hop(&self) -> &DenseMatrix {
        &self.half_hop
    }

    /// Column `site` of the half-hop matrix `e^{-dt K/2}`.
    pub fn half_hop_column(&self, site: usize) -> Vec<f64> {
        (0..self.site_count())
            .map(|row| self.half_hop[(row, site)])
            .collect()
    }

    /// One slice propagator `B_l = e^{-dt K/2} e^{sigma lambda s_l} e^{-dt K/2}`.
    pub fn slice_matrix(&self, spin: f64, slice: usize, fields: &[i8]) -> DenseMatrix {
        let sites = self.site_count();
        let mut diagonal = DenseMatrix::identity(sites);
        for site in 0..sites {
            let field = f64::from(fields[slice * sites + site]);
            diagonal[(site, site)] = (spin * self.lambda * field).exp();
        }
        self.half_hop
            .multiply(&diagonal)
            .expect("square slice factor")
            .multiply(&self.half_hop)
            .expect("square half-hop")
    }

    /// Full propagator `B_{L-1} ... B_0`.
    pub fn propagator(&self, spin: f64, fields: &[i8]) -> DenseMatrix {
        let sites = self.site_count();
        let mut product = DenseMatrix::identity(sites);
        for slice in 0..self.slices {
            product = self
                .slice_matrix(spin, slice, fields)
                .multiply(&product)
                .expect("square propagators");
        }
        product
    }

    /// `(I + B_sigma)^-1` for one spin.
    pub fn green_function(&self, spin: f64, fields: &[i8]) -> Result<InverseMatrix, MatrixError> {
        let mut matrix = self.propagator(spin, fields);
        for site in 0..self.site_count() {
            matrix[(site, site)] += 1.0;
        }
        InverseMatrix::new(&matrix)
    }

    /// Absolute determinant weight and sign for a field configuration.
    pub fn weight_and_sign(&self, fields: &[i8]) -> Result<(f64, f64), MatrixError> {
        let up = self.green_function(1.0, fields)?;
        let down = self.green_function(-1.0, fields)?;
        let weight = (up.log_abs_det() + down.log_abs_det()).exp();
        Ok((weight, up.sign() * down.sign()))
    }

    /// Observables for one field configuration.
    ///
    /// The HS field decouples the spins, so the double occupancy is the
    /// product of the two spin densities at the same site.
    pub fn observables(&self, fields: &[i8]) -> Result<DqmcObservables, MatrixError> {
        let up = self.green_function(1.0, fields)?;
        let down = self.green_function(-1.0, fields)?;
        Ok(self.observables_from_greens(&up, &down))
    }

    /// Observables from cached equal-time Green's functions.
    ///
    /// The energy is the Hirsch estimator: the kinetic trace
    /// `Tr K - Tr(K G_sigma)` for each spin plus the decoupled interaction
    /// `U (n_up n_down - (n_up + n_down)/2 + 1/4)` summed over sites.
    pub fn observables_from_greens(
        &self,
        up: &InverseMatrix,
        down: &InverseMatrix,
    ) -> DqmcObservables {
        let up_green = up.inverse();
        let down_green = down.inverse();
        let sites = self.site_count();
        let mut density = 0.0;
        let mut double_occupancy = 0.0;
        let mut interaction = 0.0;
        for site in 0..sites {
            let up_density = 1.0 - up_green[(site, site)];
            let down_density = 1.0 - down_green[(site, site)];
            density += up_density + down_density;
            double_occupancy += up_density * down_density;
            interaction += self.interaction
                * (up_density * down_density - 0.5 * (up_density + down_density) + 0.25);
        }
        let kinetic = self.kinetic_energy(up_green) + self.kinetic_energy(down_green);
        let weight = (up.log_abs_det() + down.log_abs_det()).exp();
        DqmcObservables {
            density: density / sites as f64,
            double_occupancy: double_occupancy / sites as f64,
            energy: (kinetic + interaction) / sites as f64,
            sign: up.sign() * down.sign(),
            weight,
        }
    }

    /// `Tr K - Tr(K G)` for one spin, with `K = -t A - mu I`.
    pub(super) fn kinetic_energy(&self, green: &DenseMatrix) -> f64 {
        let sites = self.site_count();
        let mut energy = -self.chemical_potential * sites as f64;
        for site in 0..sites {
            energy += self.chemical_potential * green[(site, site)];
        }
        for edge in self.graph.edges() {
            energy += self.hopping
                * (green[(edge.target, edge.source)] + green[(edge.source, edge.target)]);
        }
        energy
    }
}

/// Configuration-resolved estimators.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DqmcObservables {
    /// Total density per site (both spins).
    pub density: f64,
    /// Double occupancy per site.
    pub double_occupancy: f64,
    /// Total energy per site (kinetic plus interaction).
    pub energy: f64,
    /// Determinant sign.
    pub sign: f64,
    /// Absolute determinant weight.
    pub weight: f64,
}

fn fermi(energy: f64, beta: f64) -> f64 {
    let x = beta * energy;
    if x > FERMI_CLIP {
        0.0
    } else if x < -FERMI_CLIP {
        1.0
    } else {
        1.0 / (1.0 + x.exp())
    }
}

/// Extended Hubbard model: [`HubbardModel`] plus a density-density coupling on
/// every graph edge.
///
/// `H_V = sum_b V_b (n_i - 1)(n_j - 1)` with `n_i = n_{i up} + n_{i down}`,
/// which is the half-filled convention matching the on-site
/// `U (n_up - 1/2)(n_down - 1/2)`: both terms vanish on the average-density
/// configuration `n = 1`. The couplings are stored per edge in
/// [`CsrGraph::edges`] order, so an arbitrary graph carries an arbitrary set of
/// bond couplings — the fermionic counterpart of the per-bond `J_b` that the
/// lattice family's Heisenberg sampler takes.
///
/// # What is different from the lattice (bosonic) long-range case
///
/// Two things, and both are fermionic:
///
/// * The bond correlation is not a spin-spin correlator but a *density*
///   correlator, and for a Slater determinant it obeys
///   `<n_i n_j> = <n_i><n_j> - sum_s |<c^dag_{is} c_{js}>|^2`. The minus sign
///   is the Pauli hole: it is what makes the free six-site ring's bond
///   correlation `7/9` instead of `1`. [`Self::bond_correlation`] implements
///   exactly this, so it is only valid on a determinant (equal-time DQMC)
///   Green's function, not on a mixed AFQMC estimator.
/// * The Trotter factor of one bond, `exp(-a n_i n_j)` with `n in {0,1,2}`,
///   has no single-field Hubbard-Stratonovich transform. Any one-field
///   decoupling produces a bond matrix `M[n,n'] = D[n] G[n,n'] D[n']` with
///   `G[n,n'] = exp(c (n +- n')^2 / 2)`, and every such matrix satisfies
///   `M[0,1]^2 = M[0,0] M[1,1]`. The true matrix is `[[1,1],[1,exp(-a)]]`,
///   whose `1 != exp(-a)` violates the identity, so a rank-two (two-field or
///   two-term) decomposition is the minimum. A sampler built on it therefore
///   has a genuine sign problem in the bond channel — the honest diagnostic is
///   an average sign, exactly the quantity [`crate::fermion::AfqmcSampler::average_sign`]
///   reports for the constrained-path mode.
#[derive(Debug, Clone)]
pub struct ExtendedHubbardModel {
    hubbard: HubbardModel,
    bond_couplings: Vec<f64>,
}

impl ExtendedHubbardModel {
    /// Validate the parameters and cache the free propagator.
    ///
    /// `bond_couplings` must have one entry per graph edge; `V_b` may be of
    /// either sign (repulsive or attractive).
    pub fn new(
        graph: CsrGraph,
        hopping: f64,
        interaction: f64,
        bond_couplings: Vec<f64>,
        chemical_potential: f64,
        beta: f64,
        slices: usize,
    ) -> Result<Self, String> {
        let edges = graph.edges().len();
        if bond_couplings.len() != edges {
            return Err(format!(
                "the extended Hubbard model needs one bond coupling per edge: {} given for {edges} edges",
                bond_couplings.len()
            ));
        }
        if bond_couplings.iter().any(|value| !value.is_finite()) {
            return Err("bond couplings must be finite".into());
        }
        Ok(Self {
            hubbard: HubbardModel::new(
                graph,
                hopping,
                interaction,
                chemical_potential,
                beta,
                slices,
            )?,
            bond_couplings,
        })
    }

    /// The underlying on-site Hubbard model.
    pub const fn hubbard(&self) -> &HubbardModel {
        &self.hubbard
    }

    /// Bond couplings, in [`CsrGraph::edges`] order.
    pub fn bond_couplings(&self) -> &[f64] {
        &self.bond_couplings
    }

    /// Number of coupled bonds.
    pub fn bond_count(&self) -> usize {
        self.bond_couplings.len()
    }

    /// `<n_i n_j>` for one edge, from equal-time determinant Green's functions.
    ///
    /// `green_up` / `green_down` are the matrices returned by
    /// [`HubbardModel::green_function`]`.inverse()`, whose diagonal is
    /// `<c c^dag> = 1 - <n>`. The Pauli term uses the particle-hole
    /// combination `P = I - G`, i.e. `P_ij = <c^dag_i c_j>`.
    pub fn bond_correlation(
        &self,
        green_up: &DenseMatrix,
        green_down: &DenseMatrix,
        edge: usize,
    ) -> f64 {
        let source = self.hubbard.graph().edges()[edge];
        let (left, right) = (source.source, source.target);
        let particle = |green: &DenseMatrix, row: usize, column: usize| {
            if row == column {
                1.0 - green[(row, column)]
            } else {
                -green[(row, column)]
            }
        };
        let mut density = 0.0;
        let mut exchange = 0.0;
        for green in [green_up, green_down] {
            density += particle(green, left, left) + particle(green, right, right);
            exchange += particle(green, left, right) * particle(green, right, left);
        }
        let density = density / 2.0;
        density * density - exchange
    }

    /// `sum_b V_b (<n_i n_j> - <n_i> - <n_j> + 1)` per site.
    ///
    /// This is the bond part of the energy; [`HubbardModel::observables_from_greens`]
    /// supplies the kinetic and on-site parts.
    pub fn bond_energy(&self, green_up: &DenseMatrix, green_down: &DenseMatrix) -> f64 {
        let sites = self.hubbard.site_count();
        let mut total = 0.0;
        for (edge, &coupling) in self.bond_couplings.iter().enumerate() {
            let bond = self.hubbard.graph().edges()[edge];
            let density_left =
                2.0 - green_up[(bond.source, bond.source)] - green_down[(bond.source, bond.source)];
            let density_right =
                2.0 - green_up[(bond.target, bond.target)] - green_down[(bond.target, bond.target)];
            total += coupling
                * (self.bond_correlation(green_up, green_down, edge)
                    - density_left
                    - density_right
                    + 1.0);
        }
        total / sites as f64
    }
}
