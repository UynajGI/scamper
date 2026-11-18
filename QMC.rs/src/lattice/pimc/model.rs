//! Trotterized transverse-field Ising model for path-integral QMC.
//!
//! Following the Hamiltonian limit of Blöte and Deng [PRE 66, 066110 (2002)],
//! `H = -sum_b J_b sz_i sz_j - h sum_i sx_i`, with one coupling `J_b >= 0` per
//! bond `b` of the [`CsrGraph`], is Trotterized in one step as
//! `exp(Delta_tau sum_b J_b sz sz) exp(Delta_tau h sum sx)`, which is a
//! classical Ising model on the space-time lattice:
//!
//! - spatial coupling `K_s,b = Delta_tau * J_b` on bond `b` inside a time slice
//!   (Blote-Deng Eq. (2) read bond by bond: the cluster rule is applied per
//!   bond, with the bond's own `K_mn` in `p_mn = 1 - exp(-2 K_mn)`);
//! - temporal coupling `K_t = -1/2 ln(tanh(Delta_tau * h))`, i.e. the exact
//!   relation `exp(-2 K_t) = tanh(Delta_tau h)` of the two-dimensional Ising
//!   representation of the transfer matrix (Blote-Deng Eq. (3) with Eq. (6)).
//!
//! # Where the per-bond couplings come from
//!
//! [`PimcTfimModel::new`] keeps its scalar signature and reads each bond
//! strength from the graph, `J_b = J * w_b`, where `w_b` is the `weight` field
//! of [`CsrGraph::edges`] - the crate-wide "multiplicative coupling scale"
//! convention already used by the Bose-Hubbard path-integral solver. A
//! unit-weight graph therefore gives `J_b = J` and reproduces the scalar model
//! bit for bit, while a pure-power bond table `w_b = |i - j|^-alpha` (the
//! long-range TFIM of Koziol et al. 2021, Eq. (1), with Eq. (18) for periodic
//! images) reaches every bond instead of being silently collapsed onto one
//! scalar.
//!
//! [`PimcTfimModel::with_couplings`] bypasses the scalar and takes the `J_b`
//! table directly, for couplings that are not a common scale times a weight.
//! A negative or non-finite weight/coupling is rejected with a `topology`
//! (`couplings`) parameter error, never dropped: the expansion
//! `v_b = tanh(K_s,b)` that the path-integral measure is built from is
//! positive only for `J_b >= 0`, and this Trotterized kernel has no gauge
//! colouring, so an antiferromagnetic `J_b < 0` cannot be signed away here.
//! It is rejected explicitly instead of being sampled with a wrong measure
//! (a bipartite `J < 0` is representable, but that is a different kernel).
//!
//! Note that [`CsrGraph::chain`] folds a periodic two-site ring into one bond
//! of weight two (`hypercubic` does the same for a periodic dimension of size
//! two). Through `J_b = J * w_b` that is exactly the two parallel bonds it
//! stands for, and the same is true of any other doubled bond a topology
//! builder produces.
//!
//! The leading bias of equal-time correlations is `O(Delta_tau^2)`: for the
//! four-site ring at `J = h = 1, beta = 2` the measured deviation from dense
//! diagonalisation is 8.4e-2, 2.4e-2, 6.3e-3 and 1.6e-3 at
//! `Delta_tau = 0.5, 0.25, 0.125, 0.0625`.
//!
//! With `J_b >= 0` and `h >= 0` the model is ferromagnetic, so a Wolff cluster
//! update is sign-free and ergodic.

use crate::graph::CsrGraph;
use crate::lattice::error::LatticeQmcError;

/// Validated PIMC model parameters.
#[derive(Debug, Clone)]
pub struct PimcTfimModel {
    graph: CsrGraph,
    /// The common bond coupling, `None` when the bonds carry different
    /// couplings (including the empty bond table).
    uniform_coupling: Option<f64>,
    /// Per-bond couplings `J_b`, aligned with [`CsrGraph::edges`].
    couplings: Vec<f64>,
    field: f64,
    beta: f64,
    slices: usize,
    delta_tau: f64,
    /// Spatial coupling `Delta_tau * J` of a uniform bond table, `NaN`
    /// otherwise.
    space_coupling: f64,
    /// Per-bond spatial couplings `K_s,b = Delta_tau * J_b`.
    space_couplings: Vec<f64>,
    time_coupling: f64,
}

impl PimcTfimModel {
    /// Construct and validate a model from a scalar coupling and the graph.
    ///
    /// The coupling of bond `b` is `J_b = coupling * weight_b`, so a graph with
    /// unit weights reproduces the scalar model bit for bit and any other
    /// weight table is honoured bond by bond. A non-finite or negative weight
    /// is rejected (see the module documentation).
    pub fn new(
        graph: CsrGraph,
        coupling: f64,
        field: f64,
        beta: f64,
        slices: usize,
    ) -> Result<Self, LatticeQmcError> {
        Self::validate_parameters(coupling, field, beta, slices)?;
        if graph.site_count() == 0 {
            return Err(LatticeQmcError::InvalidModel(
                "PIMC model requires at least one site".into(),
            ));
        }
        let mut couplings = Vec::with_capacity(graph.edge_count());
        for (bond, edge) in graph.edges().iter().enumerate() {
            if !edge.weight.is_finite() || edge.weight < 0.0 {
                return Err(LatticeQmcError::parameter(
                    "topology",
                    format!(
                        "bond {bond} has edge weight {}: the path-integral measure needs finite \
                         non-negative weights (the weight scales the bond coupling J)",
                        edge.weight
                    ),
                ));
            }
            couplings.push(coupling * edge.weight);
        }
        Ok(Self::from_bond_couplings(
            graph, couplings, field, beta, slices,
        ))
    }

    /// Construct and validate a model from an explicit per-bond coupling table.
    ///
    /// `couplings[b]` is the Ising coupling `J_b` of bond `b` of
    /// [`CsrGraph::edges`], so the Hamiltonian is
    /// `H = -sum_b couplings[b] sz_i sz_j - h sum_i sx_i`. This is the
    /// constructor for bond tables that are not one common scale times a
    /// graph weight; [`PimcTfimModel::new`] is the weighted-graph front end.
    ///
    /// Every coupling must be finite and non-negative (see the module
    /// documentation); a mismatched length is rejected rather than zipped
    /// short.
    pub fn with_couplings(
        graph: CsrGraph,
        couplings: Vec<f64>,
        field: f64,
        beta: f64,
        slices: usize,
    ) -> Result<Self, LatticeQmcError> {
        Self::validate_beta(beta)?;
        Self::validate_field_and_slices(field, slices)?;
        if graph.site_count() == 0 {
            return Err(LatticeQmcError::InvalidModel(
                "PIMC model requires at least one site".into(),
            ));
        }
        if couplings.len() != graph.edge_count() {
            return Err(LatticeQmcError::parameter(
                "couplings",
                format!(
                    "must have one entry per bond: expected {}, got {}",
                    graph.edge_count(),
                    couplings.len()
                ),
            ));
        }
        for (bond, &coupling) in couplings.iter().enumerate() {
            if !coupling.is_finite() || coupling < 0.0 {
                return Err(LatticeQmcError::parameter(
                    "couplings",
                    format!(
                        "bond {bond} has coupling {coupling}: the path-integral measure needs \
                         finite non-negative couplings (an antiferromagnetic J < 0 cannot be \
                         signed away in this Trotterized kernel)"
                    ),
                ));
            }
        }
        Ok(Self::from_bond_couplings(
            graph, couplings, field, beta, slices,
        ))
    }

    /// Validate scalar parameters without building a graph.
    pub fn validate_parameters(
        coupling: f64,
        field: f64,
        beta: f64,
        slices: usize,
    ) -> Result<(), LatticeQmcError> {
        Self::validate_beta(beta)?;
        if !coupling.is_finite() || coupling < 0.0 {
            return Err(LatticeQmcError::parameter(
                "J",
                format!("must be finite and non-negative, got {coupling}"),
            ));
        }
        Self::validate_field_and_slices(field, slices)
    }

    fn validate_beta(beta: f64) -> Result<(), LatticeQmcError> {
        if !beta.is_finite() || beta <= 0.0 {
            return Err(LatticeQmcError::parameter(
                "beta",
                format!("must be finite and positive, got {beta}"),
            ));
        }
        Ok(())
    }

    fn validate_field_and_slices(field: f64, slices: usize) -> Result<(), LatticeQmcError> {
        if !field.is_finite() || field < 0.0 {
            return Err(LatticeQmcError::parameter(
                "h",
                format!("must be finite and non-negative, got {field}"),
            ));
        }
        if slices < 2 {
            return Err(LatticeQmcError::parameter(
                "slices",
                format!("Trotter slices must be at least 2, got {slices}"),
            ));
        }
        Ok(())
    }

    /// Assemble a model whose bond table is already validated.
    fn from_bond_couplings(
        graph: CsrGraph,
        couplings: Vec<f64>,
        field: f64,
        beta: f64,
        slices: usize,
    ) -> Self {
        let delta_tau = beta / slices as f64;
        let uniform_coupling = if couplings.windows(2).all(|pair| pair[0] == pair[1]) {
            couplings.first().copied()
        } else {
            None
        };
        let space_couplings: Vec<f64> = couplings.iter().map(|c| delta_tau * c).collect();
        let space_coupling = uniform_coupling.map_or(f64::NAN, |c| delta_tau * c);
        let time_coupling = if field == 0.0 {
            f64::INFINITY
        } else {
            -0.5 * (delta_tau * field).tanh().ln()
        };
        Self {
            graph,
            uniform_coupling,
            couplings,
            field,
            beta,
            slices,
            delta_tau,
            space_coupling,
            space_couplings,
            time_coupling,
        }
    }

    /// Topology.
    pub fn graph(&self) -> &CsrGraph {
        &self.graph
    }

    /// The common bond coupling `J`, or `NaN` when the bonds carry different
    /// couplings (use [`Self::couplings`]).
    ///
    /// With [`Self::new`] every bond has `J_b = J * weight_b`, so this is the
    /// scalar passed in only for a uniform weight table.
    pub fn coupling(&self) -> f64 {
        self.uniform_coupling.unwrap_or(f64::NAN)
    }

    /// Per-bond couplings `J_b`, aligned with [`CsrGraph::edges`].
    pub fn couplings(&self) -> &[f64] {
        &self.couplings
    }

    /// Coupling `J_b` of one bond.
    pub fn coupling_for(&self, bond: usize) -> f64 {
        self.couplings[bond]
    }

    /// Transverse field `h`.
    pub fn field(&self) -> f64 {
        self.field
    }

    /// Inverse temperature.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Number of Trotter slices.
    pub fn slices(&self) -> usize {
        self.slices
    }

    /// Trotter step `beta / slices`.
    pub fn delta_tau(&self) -> f64 {
        self.delta_tau
    }

    /// Number of spatial sites.
    pub fn site_count(&self) -> usize {
        self.graph.site_count()
    }

    /// Uniform spatial Ising coupling `Delta_tau * J`, or `NaN` when the bonds
    /// carry different couplings (use [`Self::space_couplings`]).
    pub fn space_coupling(&self) -> f64 {
        self.space_coupling
    }

    /// Per-bond spatial couplings `K_s,b = Delta_tau * J_b`, aligned with
    /// [`CsrGraph::edges`].
    pub fn space_couplings(&self) -> &[f64] {
        &self.space_couplings
    }

    /// Temporal Ising coupling; infinite when `h = 0`.
    pub fn time_coupling(&self) -> f64 {
        self.time_coupling
    }

    /// Wolff bond activation probability of one spatial bond,
    /// `p_b = 1 - exp(-2 K_s,b)` (Blote-Deng, the cluster rule for a bond of
    /// strength `K_mn`, applied per bond).
    pub fn space_probability_for(&self, bond: usize) -> f64 {
        bond_probability(self.space_couplings[bond])
    }

    /// Wolff activation probability of a uniform spatial bond, or `NaN` when
    /// the bonds carry different couplings (use [`Self::space_probability_for`]).
    pub fn space_probability(&self) -> f64 {
        bond_probability(self.space_coupling)
    }

    /// Wolff bond activation probability for a temporal bond.
    pub fn time_probability(&self) -> f64 {
        bond_probability(self.time_coupling)
    }
}

fn bond_probability(coupling: f64) -> f64 {
    if coupling.is_infinite() {
        1.0
    } else {
        1.0 - (-2.0 * coupling).exp()
    }
}
