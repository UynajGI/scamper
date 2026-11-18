//! Continuous-time worldline QMC for the ferromagnetic TFIM.
//!
//! `H = -sum_b J_b sigma_z sigma_z - h sum_i sigma_x`, with one coupling
//! `J_b` per bond. Expanding the transverse field gives worldlines with
//! continuous flip times: a configuration is the initial spin plus an even
//! set of field flips per site, and its weight is
//! `h^n exp(int sum_b J_b s_b dtau)`. Updates are pair insertion/removal/move
//! of field flips and single-site initial-spin flips (the even flip count
//! keeps the trace). There is no Trotter discretization.
//!
//! # Per-bond couplings
//!
//! [`CsrGraph`]'s [`Edge::weight`](crate::graph::Edge) is a *multiplicative
//! coupling scale*: [`CtTfimSampler::new`] builds `J_b = J * w_b`, so a
//! unit-weight graph is reproduced bit for bit, and
//! [`CtTfimSampler::with_couplings`] accepts an arbitrary bond table aligned
//! with [`CsrGraph::edges`]. Long-range models enter through that table:
//! Koziol et al. write the interaction as `J_ij = J |i-j|^(-(d+sigma))`
//! (Eq. (1)) and keep it inside the bond operator
//! `H_{a,b} = |J_{Gamma(a),Gamma(b)}| - J_{Gamma(a),Gamma(b)} sigma^z
//! sigma^z` (Eq. (15)), so the bond, not the site, carries the coupling;
//! their periodic images are folded into that one coefficient (Eqs. (18) and
//! (20)), which is exactly the `weight` field. A zero `J_b` removes a bond
//! without changing the topology.
//!
//! Blote and Deng derive the same model as the anisotropic limit
//! `epsilon -> 0` of the `(d+1)`-dimensional Ising model, with
//! `K_x = epsilon / t` and `exp(-2 K_y) = epsilon` (Eq. (3)),
//! `tanh K_z^(n) = (tanh K_z)^(1/n)` (Eq. (12)) and
//! `exp[-2 K_z^(infinity)] = epsilon` (Eq. (13)); the strong-coupling
//! direction of that limit is the imaginary time used here. The Trotterized
//! relation `exp(-2 K_t) = tanh(Delta_tau h)` is the *finite*-`Delta_tau`
//! counterpart of Eq. (13) and does not appear in this module: the worldline
//! weight is already the exact `epsilon -> 0` limit, so there is no Trotter
//! error and no `K_t` to define.
//!
//! Bond couplings must be finite and non-negative; anything else is rejected
//! with [`LatticeQmcError::parameter`] naming the bond and the value, never
//! silently taken as an absolute value. [`CtTfimSampler::coupling`] returns
//! `NaN` when the table is non-uniform, so callers must use
//! [`CtTfimSampler::couplings`] or [`CtTfimSampler::coupling_for`]; the
//! aggregate estimators [`CtTfimSampler::nearest_neighbor_z`] and
//! [`CtTfimSampler::energy`] are `J_b`-weighted, and
//! [`CtTfimSampler::bond_correlation`] gives one bond at a time.

use rand::{Rng, RngExt};

use crate::graph::CsrGraph;
use crate::lattice::error::LatticeQmcError;

/// Continuous-time worldline sampler.
#[derive(Debug, Clone)]
pub struct CtTfimSampler {
    graph: CsrGraph,
    /// Per-bond coupling `J_b`, aligned with [`CsrGraph::edges`].
    couplings: Vec<f64>,
    /// The common `J_b` when every bond carries the same coupling (the
    /// [`Self::new`] path), `None` for a genuinely per-bond table.
    uniform_coupling: Option<f64>,
    /// `sum_b J_b`.
    total_coupling: f64,
    field: f64,
    beta: f64,
    initial: Vec<i8>,
    /// Sorted field-flip times per site; each list has even length.
    flips: Vec<Vec<f64>>,
    proposed: u64,
    accepted: u64,
}

impl CtTfimSampler {
    /// Build a sampler with a random initial spin and no flips.
    ///
    /// The bond table is `J_b = J * w_b`, with `w_b` the graph's
    /// [`Edge`](crate::graph::Edge) weight. On a unit-weight graph this is the
    /// previous uniform sampler bit for bit (same draws, same arithmetic), so
    /// earlier results are reproduced unchanged.
    ///
    /// Fails when `J`, `h` or `beta` is out of range, and - naming the bond
    /// and the value - when a bond's `J * w_b` is negative or non-finite,
    /// which a negative `w_b` produces.
    pub fn new(
        graph: CsrGraph,
        coupling: f64,
        field: f64,
        beta: f64,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        if !coupling.is_finite() || coupling < 0.0 {
            return Err(LatticeQmcError::parameter(
                "J",
                "must be finite and non-negative",
            ));
        }
        let mut couplings = Vec::with_capacity(graph.edge_count());
        for (bond, edge) in graph.edges().iter().enumerate() {
            let value = coupling * edge.weight;
            if !value.is_finite() || value < 0.0 {
                return Err(LatticeQmcError::parameter(
                    "J",
                    format!(
                        "bond {bond} ({}--{}) has weight {} so J*w = {coupling} * {} = {value}: \
                         the worldline expansion needs finite non-negative bond couplings (a \
                         negative weight is rejected, not taken in absolute value)",
                        edge.source, edge.target, edge.weight, edge.weight
                    ),
                ));
            }
            couplings.push(value);
        }
        Self::build(graph, couplings, Some(coupling), field, beta, rng)
    }

    /// Build a sampler with one coupling `J_b >= 0` per bond.
    ///
    /// `couplings` is aligned with [`CsrGraph::edges`], whose order is sorted
    /// by `(source, target, kind)`; a power-law table is therefore
    /// `graph.edges().iter().map(|edge| J * weight_for(edge)).collect()`.
    /// A zero entry removes that bond from the model without changing the
    /// topology.
    ///
    /// Negative or non-finite entries are rejected with an error naming the
    /// bond and the value; a ferromagnetic `J_b < 0` is never taken in
    /// absolute value. That is the module's ferromagnetic contract: the
    /// aggregate estimators and [`Self::bond_correlation`] report *signed*
    /// bond correlations, and a sign-changing table would need its own
    /// staggered reference. On a bipartite graph an antiferromagnetic table
    /// is an exact gauge transform of a ferromagnetic one (`sigma_z` on one
    /// sublattice), so nothing physical is lost by the restriction; a
    /// frustrated table is out of scope rather than silently resampled.
    pub fn with_couplings(
        graph: CsrGraph,
        couplings: Vec<f64>,
        field: f64,
        beta: f64,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        Self::build(graph, couplings, None, field, beta, rng)
    }

    /// `empty_table_uniform` is what [`Self::coupling`] reports for a graph
    /// with no bonds, where there is no table to average; [`Self::new`] passes
    /// its scalar so that an edgeless graph keeps the value the caller gave,
    /// while [`Self::with_couplings`] passes `None` (nothing to report).
    fn build(
        graph: CsrGraph,
        couplings: Vec<f64>,
        empty_table_uniform: Option<f64>,
        field: f64,
        beta: f64,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        if !field.is_finite() || field < 0.0 {
            return Err(LatticeQmcError::parameter(
                "h",
                "must be finite and non-negative",
            ));
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(LatticeQmcError::parameter("beta", "must be positive"));
        }
        if graph.site_count() == 0 {
            return Err(LatticeQmcError::parameter("topology", "no sites"));
        }
        let bonds = graph.edge_count();
        if couplings.len() != bonds {
            return Err(LatticeQmcError::parameter(
                "couplings",
                format!(
                    "must have one entry per bond: expected {bonds}, got {}",
                    couplings.len()
                ),
            ));
        }
        let mut total_coupling = 0.0;
        for (bond, &coupling) in couplings.iter().enumerate() {
            if !coupling.is_finite() || coupling < 0.0 {
                return Err(LatticeQmcError::parameter(
                    "couplings",
                    format!(
                        "bond {bond} has coupling {coupling}: the worldline expansion needs \
                         finite non-negative bond couplings (a ferromagnetic J_b < 0 is \
                         rejected, not taken in absolute value)"
                    ),
                ));
            }
            total_coupling += coupling;
        }
        if total_coupling == 0.0 && field == 0.0 {
            return Err(LatticeQmcError::parameter(
                "J/h",
                "at least one of J and h must be positive",
            ));
        }
        let uniform_coupling = match couplings.first() {
            Some(&first) if couplings.iter().all(|&value| value == first) => Some(first),
            Some(_) => None,
            None => empty_table_uniform,
        };
        let initial = (0..graph.site_count())
            .map(|_| if rng.random::<bool>() { 1 } else { -1 })
            .collect();
        Ok(Self {
            flips: vec![Vec::new(); graph.site_count()],
            graph,
            couplings,
            uniform_coupling,
            total_coupling,
            field,
            beta,
            initial,
            proposed: 0,
            accepted: 0,
        })
    }

    /// Lattice graph.
    pub const fn graph(&self) -> &CsrGraph {
        &self.graph
    }

    /// Uniform bond coupling `J_b` when every bond carries the same value (the
    /// [`Self::new`] path on a unit-weight graph), `NaN` for a genuinely
    /// per-bond table.
    ///
    /// A single-bond graph is trivially uniform. Use [`Self::couplings`] or
    /// [`Self::coupling_for`] whenever the table may be non-uniform.
    pub fn coupling(&self) -> f64 {
        self.uniform_coupling.unwrap_or(f64::NAN)
    }

    /// Per-bond couplings `J_b`, aligned with [`CsrGraph::edges`].
    pub fn couplings(&self) -> &[f64] {
        &self.couplings
    }

    /// Coupling of one bond.
    ///
    /// # Panics
    ///
    /// Panics when `bond >= self.graph().edge_count()`.
    pub fn coupling_for(&self, bond: usize) -> f64 {
        self.couplings[bond]
    }

    /// `sum_b J_b`.
    pub const fn total_coupling(&self) -> f64 {
        self.total_coupling
    }

    /// Transverse field `h`.
    pub const fn field(&self) -> f64 {
        self.field
    }

    /// Inverse temperature.
    pub const fn beta(&self) -> f64 {
        self.beta
    }

    /// Total number of field flips.
    pub fn order(&self) -> usize {
        self.flips.iter().map(Vec::len).sum()
    }

    /// Acceptance rate.
    pub fn acceptance(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    /// One sweep: insert/remove/move flip pairs and flip an initial spin.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        for _ in 0..6 {
            self.proposed += 1;
            let accepted = match rng.random_range(0..4) {
                0 => self.insert_pair(rng),
                1 => self.remove_pair(rng),
                2 => self.move_pair(rng),
                _ => self.flip_initial(rng),
            };
            if accepted {
                self.accepted += 1;
            }
        }
    }

    /// Energy `-(int sum_b J_b s_b dtau + n)/beta`.
    pub fn energy(&self) -> f64 {
        -(self.interaction_integral() + self.order() as f64) / self.beta
    }

    /// `J_b`-weighted bond average of `<sigma_z sigma_z>`:
    /// `int sum_b J_b s_b dtau / (beta sum_b J_b)`.
    ///
    /// For a uniform table this is the plain bond average and reproduces the
    /// previous scalar formula. For a per-bond table the weight is the same
    /// `J_b` that carries the energy, so the result stays finite when the bonds
    /// differ by orders of magnitude; the unweighted per-bond values are
    /// [`Self::bond_correlation`]. Returns `0` for a graph without bonds or an
    /// all-zero table.
    pub fn nearest_neighbor_z(&self) -> f64 {
        let bonds = self.graph.edge_count();
        let denominator = match self.uniform_coupling {
            Some(coupling) => coupling * self.beta * bonds as f64,
            None => self.beta * self.total_coupling,
        };
        if bonds == 0 || denominator == 0.0 {
            0.0
        } else {
            self.interaction_integral() / denominator
        }
    }

    /// `<sigma_z sigma_z>` on one bond: `(1/beta) int s_b dtau`.
    ///
    /// # Panics
    ///
    /// Panics when `bond >= self.graph().edge_count()`.
    pub fn bond_correlation(&self, bond: usize) -> f64 {
        let edge = self.graph.edge(bond);
        let mut total = 0.0;
        self.for_each_window(|dt, spins| {
            total += (spins[edge.source] * spins[edge.target]) as f64 * dt;
        });
        total / self.beta
    }

    /// Absolute magnetization at the trace time.
    pub fn abs_magnetization_z(&self) -> f64 {
        let total: i32 = self.initial.iter().map(|&spin| spin as i32).sum();
        (total as f64 / self.initial.len() as f64).abs()
    }

    fn insert_pair(&mut self, rng: &mut impl Rng) -> bool {
        if self.field <= 0.0 {
            return false;
        }
        let site = rng.random_range(0..self.initial.len());
        let mut first = rng.random::<f64>() * self.beta;
        let mut second = rng.random::<f64>() * self.beta;
        if first > second {
            std::mem::swap(&mut first, &mut second);
        }
        if second - first < 1e-12 {
            return false;
        }
        let old = self.interaction_integral();
        self.flips[site].push(first);
        self.flips[site].push(second);
        self.flips[site].sort_by(|a, b| a.partial_cmp(b).expect("finite times"));
        let new = self.interaction_integral();
        let count = self.flips[site].len();
        let pairs = pair_count(count);
        let log_alpha = 2.0 * self.field.ln()
            + (new - old)
            + (self.beta * self.beta / (2.0 * pairs as f64)).ln();
        if self.accept(log_alpha, rng) {
            true
        } else {
            self.remove_time(site, second);
            self.remove_time(site, first);
            false
        }
    }

    fn remove_pair(&mut self, rng: &mut impl Rng) -> bool {
        let site = rng.random_range(0..self.initial.len());
        let count = self.flips[site].len();
        if count < 2 {
            return false;
        }
        let pairs = pair_count(count);
        let first_index = rng.random_range(0..count);
        let mut second_index = rng.random_range(0..count - 1);
        if second_index >= first_index {
            second_index += 1;
        }
        let first_time = self.flips[site][first_index];
        let second_time = self.flips[site][second_index];
        let old = self.interaction_integral();
        self.remove_time(site, first_time);
        self.remove_time(site, second_time);
        let new = self.interaction_integral();
        let log_alpha = -2.0 * self.field.ln()
            + (new - old)
            + (2.0 * pairs as f64 / (self.beta * self.beta)).ln();
        if self.accept(log_alpha, rng) {
            true
        } else {
            self.flips[site].push(first_time);
            self.flips[site].push(second_time);
            self.flips[site].sort_by(|a, b| a.partial_cmp(b).expect("finite times"));
            false
        }
    }

    fn move_pair(&mut self, rng: &mut impl Rng) -> bool {
        let site = rng.random_range(0..self.initial.len());
        let count = self.flips[site].len();
        if count < 2 {
            return false;
        }
        let first_index = rng.random_range(0..count);
        let mut second_index = rng.random_range(0..count - 1);
        if second_index >= first_index {
            second_index += 1;
        }
        let first_time = self.flips[site][first_index];
        let second_time = self.flips[site][second_index];
        let old = self.interaction_integral();
        self.remove_time(site, first_time);
        self.remove_time(site, second_time);
        let mut new_first = rng.random::<f64>() * self.beta;
        let mut new_second = rng.random::<f64>() * self.beta;
        if new_first > new_second {
            std::mem::swap(&mut new_first, &mut new_second);
        }
        self.flips[site].push(new_first);
        self.flips[site].push(new_second);
        self.flips[site].sort_by(|a, b| a.partial_cmp(b).expect("finite times"));
        let new = self.interaction_integral();
        if self.accept(new - old, rng) {
            true
        } else {
            self.remove_time(site, new_first);
            self.remove_time(site, new_second);
            self.flips[site].push(first_time);
            self.flips[site].push(second_time);
            self.flips[site].sort_by(|a, b| a.partial_cmp(b).expect("finite times"));
            false
        }
    }

    fn flip_initial(&mut self, rng: &mut impl Rng) -> bool {
        let site = rng.random_range(0..self.initial.len());
        let old = self.interaction_integral();
        self.initial[site] = -self.initial[site];
        let new = self.interaction_integral();
        if self.accept(new - old, rng) {
            true
        } else {
            self.initial[site] = -self.initial[site];
            false
        }
    }

    fn accept(&self, log_alpha: f64, rng: &mut impl Rng) -> bool {
        log_alpha >= 0.0 || rng.random::<f64>() < log_alpha.exp()
    }

    fn remove_time(&mut self, site: usize, time: f64) {
        if let Some(index) = self.flips[site]
            .iter()
            .position(|&value| (value - time).abs() < 1e-15)
        {
            self.flips[site].remove(index);
        }
    }

    /// Visit every maximal interval on which the spin configuration is
    /// constant, with its length and the configuration itself.
    fn for_each_window(&self, mut visit: impl FnMut(f64, &[i8])) {
        let beta = self.beta;
        let mut times = Vec::with_capacity(self.order() + 2);
        times.push(0.0);
        times.push(beta);
        for list in &self.flips {
            times.extend_from_slice(list);
        }
        times.sort_by(|a, b| a.partial_cmp(b).expect("finite times"));
        times.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
        let mut spins = vec![0i8; self.initial.len()];
        for window in times.windows(2) {
            let start = window[0];
            let end = window[1];
            if end <= start {
                continue;
            }
            let middle = 0.5 * (start + end);
            for ((slot, &initial), list) in spins.iter_mut().zip(&self.initial).zip(&self.flips) {
                let flips = list.iter().filter(|&&time| time < middle).count();
                *slot = if flips % 2 == 0 { initial } else { -initial };
            }
            visit(end - start, &spins);
        }
    }

    fn interaction_integral(&self) -> f64 {
        let mut total = 0.0;
        self.for_each_window(|dt, spins| {
            for (edge, &coupling) in self.graph.edges().iter().zip(&self.couplings) {
                total += coupling * (spins[edge.source] * spins[edge.target]) as f64 * dt;
            }
        });
        total
    }
}

fn pair_count(count: usize) -> usize {
    count * (count.saturating_sub(1)) / 2
}
