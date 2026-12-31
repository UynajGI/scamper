//! Monte-Carlo power method: excited states of spin-1/2 Heisenberg graphs by
//! projection with orthogonalisation.
//!
//! The module has three layers, all sharing the fixed-`S^z` basis
//! [`SpinSector`] and the exact Heisenberg action in that basis:
//!
//! * [`PowerProjector`] applies the shifted Hamiltonian `Λ − H` `k` times to
//!   a real vector, deflating against a list of previously computed states
//!   with a two-pass (re-orthogonalised) Gram-Schmidt. This is the
//!   deterministic limit of the power method: it reproduces the exact
//!   eigenpairs of the sparse matrix and supplies the orthogonality
//!   reference `⟨ψ1|ψ0⟩ = 0` that the stochastic layers are checked against.
//! * [`PowerSampler`] samples `|⟨s|ψ⟩|²` by Metropolis pair flips (the moves
//!   are the graph bonds, which keep `S^z` fixed and are ergodic inside the
//!   sector for a connected graph) and estimates the energy with the
//!   weighted average `Σ w E_L / Σ w` plus a replica error bar.
//! * [`WalkerProjector`] is the Monte-Carlo power method proper: a population
//!   of weighted walkers applies `1 − τ(H − E_ref)` with short-time Green's
//!   functions and population control, i.e. it is the "power method" of
//!   Trivedi and Ceperley in the `S^z` basis.
//!
//! # Method
//!
//! For a graph with bonds `b = (i, j)` and coupling `J`, the Hamiltonian
//! `H = Σ_b J S_i·S_j` acts on `|s⟩` (a `±1` spin assignment) as
//!
//! ```text
//! ⟨s|H|s⟩  = Σ_b J s_i s_j / 4
//! ⟨s|H|s^b⟩ = J / 2      (only when the pair (i, j) is antiparallel),
//! ```
//!
//! where `s^b` flips both spins of bond `b`. Since every bond flip preserves
//! the number of up spins, `H` is block diagonal in `S^z` and a sector is
//! closed under the projection.
//!
//! A power step is `φ ← (Λ − H) φ` with `Λ > ‖H‖`, so the spectrum of
//! `(Λ − H)` is contained in `(0, Λ + ‖H‖)`: the ground state is the largest
//! eigenvalue and every step suppresses excited components by
//! `(Λ − E_n) / (Λ − E_0) < 1`. Convergence is therefore geometric in `k`
//! with a rate set by the gap and by `Λ`: a larger shift is safer (never
//! negative weights) but slower, which is the `Λ`/`k` sensitivity the tests
//! tabulate. The Gershgorin bound [`PowerProjector::spectral_bound`] gives a
//! safe `Λ` without any diagonalisation.
//!
//! The excited state is obtained by subtracting the (already converged)
//! lower states after every step:
//!
//! ```text
//! φ ← (Λ − H) φ,   then   φ ← φ − Σ_{m<1} |ψ_m⟩⟨ψ_m|φ   (two passes),
//! ```
//!
//! which is the orthogonalisation used for excited states in projection
//! Monte Carlo (Ceperley and Bernu). Because both the projector and the
//! deflation are applied to the same vector, `⟨ψ1|ψ0⟩` is zero up to
//! rounding (measured in the tests, `< 1e-12` for the two-site model).
//!
//! # Sign problem
//!
//! In the `S^z` basis the off-diagonal elements of `H` are positive, so a
//! positive trial vector is not an approximate ground state (the ground state
//! alternates in sign on a bipartite lattice). Marshall's sign rule fixes
//! this: `sign(⟨s|ψ_0⟩) = (−1)^{n_A(s)}` on a bipartite graph, where `n_A` is
//! the number of up spins on one sublattice. The walkers therefore guide on
//! `g = |ψ_T|` and use the flip rate `τ |⟨s^b|H|s⟩| |ψ_T(s^b)| / |ψ_T(s)|`,
//! which is positive; the physical signs cancel between the trial and the
//! propagator. This makes [`WalkerProjector`] a sign-problem-free method on
//! bipartite graphs with a sign-consistent trial — and it is exactly why the
//! trial is checked with [`WalkerProjector::marshall_residual`] instead of
//! being silently trusted. On a frustrated graph (no two-colouring) no
//! Marshall gauge exists and the constructor refuses the run.
//!
//! # References
//!
//! * W. Marshall, *Proc. R. Soc. A* **232**, 48 (1955): sign rule for the
//!   antiferromagnetic ground state on a bipartite lattice.
//! * N. Trivedi and D. M. Ceperley, *Phys. Rev. B* **41**, 4552 (1990):
//!   projector ("power") method for the spin-1/2 Heisenberg model in the
//!   `S^z` basis with short-time Green's functions.
//! * D. M. Ceperley and B. Bernu, *J. Chem. Phys.* **89**, 6316 (1988):
//!   excited states of projection Monte Carlo by orthogonalisation.
//! * W. M. C. Foulkes, L. Mitas, R. J. Needs and G. Rajagopal,
//!   *Rev. Mod. Phys.* **73**, 33 (2001): projector Monte Carlo, mixed
//!   estimators and the fixed-node approximation.
//!
//! # What is exact and what is not
//!
//! [`PowerProjector`] is a sparse linear-algebra kernel: its energies are the
//! exact eigenvalues up to floating-point rounding and the convergence rate
//! is the only approximation. [`PowerSampler`] and [`WalkerProjector`] are
//! stochastic: their energies carry a statistical error (reported as
//! `stderr`, from the spread of independent replicas) and the walker method
//! has the usual `O(τ)` short-time bias, so `τ → 0` extrapolation is the
//! honest reading of its numbers.

use nalgebra::{DMatrix, SymmetricEigen};
use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;

use carlo_rs::{RngPhase, RngStreamKey};

use crate::variational::error::VariationalError;
use crate::variational::wavefunction::{HeisenbergGraph, RvbWavefunction, SpinConfig};

/// Largest site count a [`SpinSector`] will enumerate.
///
/// The lookup table is `2^n_sites` entries of `u32`, so `16` sites cost
/// 256 KiB; the largest sector dimension is `C(16, 8) = 12870` vectors.
pub const MAX_SECTOR_SITES: usize = 16;

/// Basis of one fixed-`S^z` sector of a spin-1/2 lattice.
///
/// A configuration is a `u64` bit mask (`1` = up) plus a row index into the
/// sector vector. Membership is `O(1)` through the `2^n_sites` row table,
/// which makes the sparse projector and the walkers independent of any
/// hashing.
#[derive(Clone, Debug)]
pub struct SpinSector {
    n_sites: usize,
    up_count: usize,
    basis: Vec<u64>,
    row: Vec<u32>,
}

impl SpinSector {
    /// Enumerate every configuration with exactly `up_count` up spins.
    ///
    /// Errors for `n_sites` outside `2..=MAX_SECTOR_SITES` and for
    /// `up_count > n_sites` (input-validation criterion G).
    pub fn with_up_count(n_sites: usize, up_count: usize) -> Result<Self, VariationalError> {
        if !(2..=MAX_SECTOR_SITES).contains(&n_sites) {
            return Err(VariationalError::invalid(
                "n_sites",
                format!("must lie in 2..={MAX_SECTOR_SITES}, got {n_sites}"),
            ));
        }
        if up_count > n_sites {
            return Err(VariationalError::invalid(
                "up_count",
                format!("must not exceed n_sites = {n_sites}, got {up_count}"),
            ));
        }
        let size = 1usize << n_sites;
        let mut row = vec![u32::MAX; size];
        let mut basis = Vec::new();
        for (bits, slot) in row.iter_mut().enumerate() {
            if bits.count_ones() as usize == up_count {
                *slot = u32::try_from(basis.len()).expect("sector dimension fits in u32");
                basis.push(bits as u64);
            }
        }
        Ok(Self {
            n_sites,
            up_count,
            basis,
            row,
        })
    }

    /// The magnetisation-balanced sector `S^z = 0` (requires even `n_sites`).
    pub fn balanced(n_sites: usize) -> Result<Self, VariationalError> {
        if !n_sites.is_multiple_of(2) {
            return Err(VariationalError::invalid(
                "n_sites",
                format!("an S^z = 0 sector needs an even site count, got {n_sites}"),
            ));
        }
        Self::with_up_count(n_sites, n_sites / 2)
    }

    /// The sector of `config` (its own up-spin count).
    pub fn of_config(config: &SpinConfig) -> Result<Self, VariationalError> {
        Self::with_up_count(config.n_sites(), config.up_count())
    }

    /// Number of sites.
    pub fn n_sites(&self) -> usize {
        self.n_sites
    }

    /// Number of up spins (`S^z = up_count − n_sites/2`).
    pub fn up_count(&self) -> usize {
        self.up_count
    }

    /// Sector dimension.
    pub fn dim(&self) -> usize {
        self.basis.len()
    }

    /// Bit masks of the basis, in row order (`1` = up).
    pub fn basis(&self) -> &[u64] {
        &self.basis
    }

    /// The bit mask of `row`.
    pub fn bits(&self, row: usize) -> Option<u64> {
        self.basis.get(row).copied()
    }

    /// Row index of a bit mask, `None` when its magnetisation differs.
    pub fn row_of(&self, bits: u64) -> Option<usize> {
        let slot = self.row.get(usize::try_from(bits).ok()?)?;
        if *slot == u32::MAX {
            return None;
        }
        Some(*slot as usize)
    }

    /// Row index of a spin configuration, `None` outside the sector.
    pub fn index_of(&self, config: &SpinConfig) -> Option<usize> {
        if config.n_sites() != self.n_sites {
            return None;
        }
        self.row_of(bits_from_spins(config.spins())?)
    }

    /// The spin configuration of `row`.
    pub fn config(&self, row: usize) -> Option<SpinConfig> {
        let bits = self.bits(row)?;
        Some(SpinConfig::from_up_downs(&up_downs(bits, self.n_sites)))
    }
}

/// Pack `±1` spins into a bit mask (`+1` = `1`); `None` for any other value.
pub(crate) fn bits_from_spins(spins: &[f64]) -> Option<u64> {
    if spins.len() > u64::BITS as usize {
        return None;
    }
    let mut bits = 0u64;
    for (site, &spin) in spins.iter().enumerate() {
        if spin == 1.0 {
            bits |= 1u64 << site;
        } else if spin != -1.0 {
            return None;
        }
    }
    Some(bits)
}

/// `+1`/`−1` of `site` in the packed configuration `bits`.
pub(crate) fn spin_of(bits: u64, site: usize) -> f64 {
    if ((bits >> site) & 1) == 1 {
        1.0
    } else {
        -1.0
    }
}

/// Up/down flags of `bits` (`true` = up).
pub(crate) fn up_downs(bits: u64, n_sites: usize) -> Vec<bool> {
    (0..n_sites).map(|site| ((bits >> site) & 1) == 1).collect()
}

/// `⟨s|H|s⟩ = Σ_b J s_i s_j / 4` for the packed configuration `bits`.
pub(crate) fn diagonal_element(graph: &HeisenbergGraph, bits: u64) -> f64 {
    let mut total = 0.0;
    for &(left, right) in graph.bonds() {
        total += 0.25 * graph.coupling() * spin_of(bits, left) * spin_of(bits, right);
    }
    total
}

/// Collect `(bond_index, flipped_bits)` for every antiparallel bond of `bits`.
///
/// The scratch vector is reused by the callers so that the projector and the
/// walkers allocate nothing per configuration.
pub(crate) fn antiparallel_partners(
    graph: &HeisenbergGraph,
    bits: u64,
    out: &mut Vec<(usize, u64)>,
) {
    out.clear();
    for (bond, &(left, right)) in graph.bonds().iter().enumerate() {
        let left_up = spin_of(bits, left) > 0.0;
        let right_up = spin_of(bits, right) > 0.0;
        if left_up != right_up {
            out.push((bond, bits ^ (1u64 << left) ^ (1u64 << right)));
        }
    }
}

/// Exact sparse projector `Λ − H` on one [`SpinSector`].
///
/// `Λ` must exceed the spectral radius of `H`, which the constructor checks
/// against the Gershgorin bound [`Self::spectral_bound`]; then `Λ − H` has a
/// strictly positive spectrum and its largest eigenvalue is the ground state
/// of `H`.
pub struct PowerProjector<'a> {
    graph: &'a HeisenbergGraph,
    sector: &'a SpinSector,
    lambda: f64,
}

impl<'a> PowerProjector<'a> {
    /// Bind a graph, a sector and a shift.
    ///
    /// Errors when the graph and the sector disagree on the site count, when
    /// `lambda` is not finite, or when `lambda` does not exceed
    /// [`Self::spectral_bound`] (a shift that does not separate the spectrum
    /// makes the power iteration converge to the wrong vector, so it is
    /// rejected instead of silently accepted).
    pub fn new(
        graph: &'a HeisenbergGraph,
        sector: &'a SpinSector,
        lambda: f64,
    ) -> Result<Self, VariationalError> {
        if graph.n_sites() != sector.n_sites() {
            return Err(VariationalError::invalid(
                "sector",
                format!(
                    "sector has {} sites but the graph has {}",
                    sector.n_sites(),
                    graph.n_sites()
                ),
            ));
        }
        if !lambda.is_finite() {
            return Err(VariationalError::invalid(
                "lambda",
                format!("must be finite, got {lambda}"),
            ));
        }
        let bound = Self::spectral_bound(graph);
        if lambda <= bound {
            return Err(VariationalError::invalid(
                "lambda",
                format!("must exceed the spectral bound {bound}, got {lambda}"),
            ));
        }
        Ok(Self {
            graph,
            sector,
            lambda,
        })
    }

    /// Gershgorin bound `‖H‖ ≤ (3/4) |J| n_bonds` on the spectral radius.
    ///
    /// Every row has `|Σ_b J s_i s_j / 4| ≤ n_bonds |J| / 4` on the diagonal
    /// and one `|J| / 2` off-diagonal entry per antiparallel bond.
    pub fn spectral_bound(graph: &HeisenbergGraph) -> f64 {
        0.75 * graph.coupling().abs() * graph.bonds().len() as f64
    }

    /// A shift `spectral_bound + margin`, for callers that do not want to
    /// compute one themselves.
    pub fn safe_lambda(graph: &HeisenbergGraph, margin: f64) -> Result<f64, VariationalError> {
        if !margin.is_finite() || margin <= 0.0 {
            return Err(VariationalError::invalid(
                "margin",
                format!("must be finite and strictly positive, got {margin}"),
            ));
        }
        Ok(Self::spectral_bound(graph) + margin)
    }

    /// The graph being projected.
    pub fn graph(&self) -> &'a HeisenbergGraph {
        self.graph
    }

    /// The sector being projected.
    pub fn sector(&self) -> &'a SpinSector {
        self.sector
    }

    /// The spectral shift `Λ`.
    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Sector dimension.
    pub fn dim(&self) -> usize {
        self.sector.dim()
    }

    /// `H v`, written into `out`.
    pub fn hamiltonian(&self, input: &[f64], out: &mut [f64]) -> Result<(), VariationalError> {
        self.check_pair(input, out)?;
        let half_coupling = 0.5 * self.graph.coupling();
        let mut scratch = Vec::with_capacity(self.graph.bonds().len());
        for (row, &bits) in self.sector.basis().iter().enumerate() {
            let mut total = diagonal_element(self.graph, bits) * input[row];
            antiparallel_partners(self.graph, bits, &mut scratch);
            for &(_, flipped) in scratch.iter() {
                total += half_coupling * input[self.partner_row(flipped)?];
            }
            out[row] = total;
        }
        Ok(())
    }

    /// `(Λ − H) v`, written into `out`.
    pub fn apply(&self, input: &[f64], out: &mut [f64]) -> Result<(), VariationalError> {
        self.check_pair(input, out)?;
        self.hamiltonian(input, out)?;
        for (row, value) in out.iter_mut().enumerate() {
            *value = self.lambda * input[row] - *value;
        }
        Ok(())
    }

    /// Rayleigh quotient `⟨φ|H|φ⟩ / ⟨φ|φ⟩`.
    pub fn rayleigh(&self, vector: &[f64]) -> Result<f64, VariationalError> {
        let normalisation = self.norm_squared(vector)?;
        if normalisation == 0.0 {
            return Err(VariationalError::invalid("vector", "must not be zero"));
        }
        let mut hv = vec![0.0; self.dim()];
        self.hamiltonian(vector, &mut hv)?;
        Ok(dot(vector, &hv) / normalisation)
    }

    /// Local-energy variance `Σ_s φ(s)² (E_L(s) − E)² / Σ_s φ(s)²`.
    ///
    /// Zero at an exact eigenvector, so it doubles as a convergence
    /// diagnostic; rows with `φ(s) = 0` carry no weight and are skipped.
    pub fn variance(&self, vector: &[f64]) -> Result<f64, VariationalError> {
        let energy = self.rayleigh(vector)?;
        let normalisation = self.norm_squared(vector)?;
        let mut hv = vec![0.0; self.dim()];
        self.hamiltonian(vector, &mut hv)?;
        let mut total = 0.0;
        for (amplitude, h) in vector.iter().zip(hv.iter()) {
            if *amplitude == 0.0 {
                continue;
            }
            let deviation = h / amplitude - energy;
            total += amplitude * amplitude * deviation * deviation;
        }
        Ok(total / normalisation)
    }

    /// Residual `‖H φ − E φ‖ / ‖φ‖`.
    pub fn residual(&self, vector: &[f64], energy: f64) -> Result<f64, VariationalError> {
        let length = self.norm(vector)?;
        if length == 0.0 {
            return Err(VariationalError::invalid("vector", "must not be zero"));
        }
        let mut hv = vec![0.0; self.dim()];
        self.hamiltonian(vector, &mut hv)?;
        let mut total = 0.0;
        for (h, amplitude) in hv.iter().zip(vector.iter()) {
            let difference = h - energy * amplitude;
            total += difference * difference;
        }
        Ok(total.sqrt() / length)
    }

    /// Local energy `E_L(s)` of `row`, `None` at an amplitude node.
    pub fn local_energy(
        &self,
        vector: &[f64],
        row: usize,
    ) -> Result<Option<f64>, VariationalError> {
        if vector.len() != self.dim() {
            return Err(VariationalError::invalid(
                "vector",
                format!(
                    "length {} does not match the sector dimension {}",
                    vector.len(),
                    self.dim()
                ),
            ));
        }
        let bits = self.sector.bits(row).ok_or_else(|| {
            VariationalError::invalid("row", format!("{row} is outside the sector"))
        })?;
        let amplitude = vector[row];
        if amplitude == 0.0 {
            return Ok(None);
        }
        let half_coupling = 0.5 * self.graph.coupling();
        let mut total = diagonal_element(self.graph, bits);
        let mut scratch = Vec::with_capacity(self.graph.bonds().len());
        antiparallel_partners(self.graph, bits, &mut scratch);
        for &(_, flipped) in scratch.iter() {
            total += half_coupling * vector[self.partner_row(flipped)?] / amplitude;
        }
        Ok(Some(total))
    }

    /// Apply `(Λ − H)` `steps` times, deflating against `orthogonal`.
    ///
    /// The deflation vectors are orthonormalised once (two-pass modified
    /// Gram-Schmidt) and then subtracted after every projection step, which
    /// is Gram-Schmidt orthogonalisation against a fixed set of lower states.
    /// Convergence is geometric with the ratio `(Λ − E_n)/(Λ − E_0)`, so an
    /// excited state requires more steps as the gap to the retained levels
    /// closes and as `Λ` grows.
    pub fn project(
        &self,
        start: &[f64],
        steps: usize,
        orthogonal: &[Vec<f64>],
    ) -> Result<PowerState, VariationalError> {
        if steps == 0 {
            return Err(VariationalError::invalid("steps", "must be at least 1"));
        }
        let dim = self.dim();
        let deflation = self.orthonormal_basis(orthogonal)?;
        let mut current = self.normalised_copy(start)?;
        let mut next = vec![0.0; dim];
        let mut energy_history = Vec::with_capacity(steps);
        let mut residual_history = Vec::with_capacity(steps);
        let mut overlap_history = Vec::with_capacity(steps);
        for step in 0..steps {
            self.apply(&current, &mut next)?;
            deflate(&mut next, &deflation);
            let length = norm(&next);
            if !length.is_finite() || length <= 0.0 {
                return Err(VariationalError::invalid(
                    "start",
                    format!(
                        "the projected state collapsed at step {step}: the start vector has no \
                         component in the retained eigenspaces"
                    ),
                ));
            }
            for value in next.iter_mut() {
                *value /= length;
            }
            current.copy_from_slice(&next);
            let energy = self.rayleigh(&current)?;
            energy_history.push(energy);
            residual_history.push(self.residual(&current, energy)?);
            overlap_history.push(max_abs_overlap(&current, &deflation));
        }
        let energy = *energy_history
            .last()
            .expect("history is filled by at least one step");
        let variance = self.variance(&current)?;
        Ok(PowerState {
            energy,
            variance,
            residual: *residual_history.last().expect("history is filled"),
            max_overlap: *overlap_history.last().expect("history is filled"),
            energy_history,
            residual_history,
            overlap_history,
            amplitudes: current,
        })
    }

    /// Project a block of `k` orthonormal starting vectors onto the lowest
    /// `k` eigenpairs simultaneously (block power with Gram-Schmidt and a
    /// final Rayleigh-Ritz rotation).
    ///
    /// Every step applies `(Lambda - H)` to each vector of the current block
    /// and re-orthonormalises the block with two-pass modified Gram-Schmidt.
    /// The block therefore converges to the span of the `k` lowest
    /// eigenvectors instead of deflating them one at a time; a final
    /// Rayleigh-Ritz diagonalisation inside that span resolves the individual
    /// states and handles degenerate eigenvalues (a degenerate multiplet is
    /// returned as an arbitrary orthonormal basis of its eigenspace, with
    /// equal energies).
    ///
    /// `starts` must be linearly independent (they are orthonormalised here)
    /// and `1 <= starts.len() <= dim`. Convergence of the block is geometric
    /// with the ratio `(Lambda - E_k)/(Lambda - E_0)`: the smallest gap to the
    /// retained levels sets the number of steps, not the number of states.
    pub fn project_subspace(
        &self,
        starts: &[Vec<f64>],
        steps: usize,
    ) -> Result<PowerSubspace, VariationalError> {
        if steps == 0 {
            return Err(VariationalError::invalid("steps", "must be at least 1"));
        }
        if starts.is_empty() {
            return Err(VariationalError::invalid(
                "starts",
                "need at least one starting vector",
            ));
        }
        if starts.len() > self.dim() {
            return Err(VariationalError::invalid(
                "starts",
                format!(
                    "{} starting vectors exceed the sector dimension {}",
                    starts.len(),
                    self.dim()
                ),
            ));
        }
        let dim = self.dim();
        let mut block = self.orthonormal_basis(starts)?;
        let mut applied: Vec<Vec<f64>> = Vec::with_capacity(block.len());
        for _ in 0..steps {
            applied.clear();
            for vector in &block {
                let mut projected = vec![0.0; dim];
                self.apply(vector, &mut projected)?;
                applied.push(projected);
            }
            block = self.orthonormal_basis(&applied)?;
        }
        self.rayleigh_ritz(&block, dim)
    }

    fn rayleigh_ritz(
        &self,
        block: &[Vec<f64>],
        dim: usize,
    ) -> Result<PowerSubspace, VariationalError> {
        let k = block.len();
        let mut hamiltonian = DMatrix::zeros(k, k);
        for (i, vector) in block.iter().enumerate() {
            let mut hv = vec![0.0; dim];
            self.hamiltonian(vector, &mut hv)?;
            for (j, other) in block.iter().enumerate().skip(i) {
                let element = dot(other, &hv);
                hamiltonian[(i, j)] = element;
                hamiltonian[(j, i)] = element;
            }
        }
        let eigen = SymmetricEigen::new(hamiltonian);
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by(|&a, &b| {
            eigen.eigenvalues[a]
                .partial_cmp(&eigen.eigenvalues[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut energies = Vec::with_capacity(k);
        let mut residuals = Vec::with_capacity(k);
        let mut variances = Vec::with_capacity(k);
        let mut vectors = Vec::with_capacity(k);
        for &column in &order {
            let energy = eigen.eigenvalues[column];
            let mut vector = vec![0.0; dim];
            for (j, basis_vector) in block.iter().enumerate() {
                let coefficient = eigen.eigenvectors[(j, column)];
                for (value, basis_value) in vector.iter_mut().zip(basis_vector.iter()) {
                    *value += coefficient * basis_value;
                }
            }
            let length = norm(&vector);
            if !length.is_finite() || length <= 0.0 {
                return Err(VariationalError::invalid(
                    "starts",
                    "the Rayleigh-Ritz rotation produced a zero vector",
                ));
            }
            for value in vector.iter_mut() {
                *value /= length;
            }
            energies.push(energy);
            residuals.push(self.residual(&vector, energy)?);
            variances.push(self.variance(&vector)?);
            vectors.push(vector);
        }
        let mut orthogonality: f64 = 0.0;
        for (i, first) in vectors.iter().enumerate() {
            for second in vectors.iter().skip(i + 1) {
                orthogonality = orthogonality.max(dot(first, second).abs());
            }
        }
        Ok(PowerSubspace {
            energies,
            residuals,
            variances,
            vectors,
            orthogonality,
        })
    }

    /// Row of the bit mask `bits` (`InvalidConfig` if it left the sector).
    fn partner_row(&self, bits: u64) -> Result<usize, VariationalError> {
        self.sector.row_of(bits).ok_or_else(|| {
            VariationalError::invalid(
                "sector",
                "a bond flip produced a configuration outside the sector",
            )
        })
    }

    /// Validate that `input` and `out` both have the sector dimension.
    fn check_pair(&self, input: &[f64], out: &[f64]) -> Result<(), VariationalError> {
        if input.len() != self.dim() || out.len() != self.dim() {
            return Err(VariationalError::invalid(
                "vector",
                format!(
                    "expected two vectors of length {} (the sector dimension), got {} and {}",
                    self.dim(),
                    input.len(),
                    out.len()
                ),
            ));
        }
        Ok(())
    }

    /// Euclidean norm, with the sector dimension validated.
    fn norm(&self, vector: &[f64]) -> Result<f64, VariationalError> {
        Ok(self.norm_squared(vector)?.sqrt())
    }

    /// Squared Euclidean norm, with the sector dimension validated.
    fn norm_squared(&self, vector: &[f64]) -> Result<f64, VariationalError> {
        if vector.len() != self.dim() {
            return Err(VariationalError::invalid(
                "vector",
                format!(
                    "length {} does not match the sector dimension {}",
                    vector.len(),
                    self.dim()
                ),
            ));
        }
        Ok(dot(vector, vector))
    }

    /// A unit copy of `start`.
    fn normalised_copy(&self, start: &[f64]) -> Result<Vec<f64>, VariationalError> {
        let length = self.norm(start)?;
        if !length.is_finite() || length <= 0.0 {
            return Err(VariationalError::invalid("start", "must not be zero"));
        }
        Ok(start.iter().map(|value| value / length).collect())
    }

    /// Orthonormalise the deflation vectors (re-orthogonalised Gram-Schmidt).
    fn orthonormal_basis(&self, vectors: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, VariationalError> {
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(vectors.len());
        for vector in vectors {
            if vector.len() != self.dim() {
                return Err(VariationalError::invalid(
                    "orthogonal",
                    format!(
                        "deflation vector of length {} does not match the sector dimension {}",
                        vector.len(),
                        self.dim()
                    ),
                ));
            }
            let mut work = vector.clone();
            for _ in 0..2 {
                for reference in &basis {
                    subtract_projection(&mut work, reference);
                }
            }
            let length = norm(&work);
            if !length.is_finite() || length <= 1e-12 {
                return Err(VariationalError::invalid(
                    "orthogonal",
                    "the deflation vectors are linearly dependent",
                ));
            }
            for value in work.iter_mut() {
                *value /= length;
            }
            basis.push(work);
        }
        Ok(basis)
    }
}

/// Result of one [`PowerProjector::project`] run.
#[derive(Clone, Debug)]
pub struct PowerState {
    /// Final unit vector, in [`SpinSector`] row order.
    pub amplitudes: Vec<f64>,
    /// Rayleigh quotient `⟨φ|H|φ⟩` of the final vector.
    pub energy: f64,
    /// Local-energy variance of the final vector (`0` at an eigenvector).
    pub variance: f64,
    /// Residual `‖Hφ − Eφ‖` of the final vector.
    pub residual: f64,
    /// Largest `|⟨φ|ψ_m⟩|` against the deflated states.
    pub max_overlap: f64,
    /// Rayleigh quotient after every step.
    pub energy_history: Vec<f64>,
    /// Residual after every step.
    pub residual_history: Vec<f64>,
    /// Largest deflated overlap after every step.
    pub overlap_history: Vec<f64>,
}

impl PowerState {
    /// Signed error of the final energy against a reference value.
    pub fn error(&self, reference: f64) -> f64 {
        self.energy - reference
    }

    /// Amplitude of `row`.
    pub fn amplitude(&self, row: usize) -> Option<f64> {
        self.amplitudes.get(row).copied()
    }

    /// Row with the largest `|amplitude|`.
    pub fn leading_row(&self) -> Option<usize> {
        let mut best: Option<(usize, f64)> = None;
        for (row, amplitude) in self.amplitudes.iter().enumerate() {
            let magnitude = amplitude.abs();
            if best.is_none_or(|(_, current)| magnitude > current) {
                best = Some((row, magnitude));
            }
        }
        best.map(|(row, _)| row)
    }

    /// Number of projection steps performed.
    pub fn steps(&self) -> usize {
        self.energy_history.len()
    }
}

/// Result of one [`PowerProjector::project_subspace`] run: the lowest `k`
/// eigenpairs reached from a block of starting vectors.
#[derive(Clone, Debug)]
pub struct PowerSubspace {
    /// Eigenvalues in ascending order (Rayleigh-Ritz after the block power).
    pub energies: Vec<f64>,
    /// Residual `||H phi_i - E_i phi_i||` of each returned vector.
    pub residuals: Vec<f64>,
    /// Local-energy variance of each returned vector.
    pub variances: Vec<f64>,
    /// Orthonormal eigenvectors, in the same order as `energies`.
    pub vectors: Vec<Vec<f64>>,
    /// Largest off-diagonal `|<phi_i|phi_j>|` among the returned vectors.
    pub orthogonality: f64,
}

impl PowerSubspace {
    /// Number of states in the subspace.
    pub fn len(&self) -> usize {
        self.energies.len()
    }

    /// `true` when the subspace carries no state (the projector refuses that
    /// request, so this only documents the empty case).
    pub fn is_empty(&self) -> bool {
        self.energies.is_empty()
    }

    /// Signed error of state `index` against a reference energy.
    pub fn error(&self, index: usize, reference: f64) -> Option<f64> {
        self.energies.get(index).map(|energy| energy - reference)
    }

    /// Gap `E_index - E_0` (`None` when `index` is out of range).
    pub fn gap(&self, index: usize) -> Option<f64> {
        let ground = *self.energies.first()?;
        self.energies.get(index).map(|energy| energy - ground)
    }

    /// Amplitude of configuration `row` in state `index`.
    pub fn amplitude(&self, index: usize, row: usize) -> Option<f64> {
        self.vectors
            .get(index)
            .and_then(|vector| vector.get(row).copied())
    }
}

/// Euclidean norm of `vector`.
pub fn norm(vector: &[f64]) -> f64 {
    dot(vector, vector).sqrt()
}

/// Normalised overlap `⟨a|b⟩ / (‖a‖ ‖b‖)`.
///
/// Errors on a dimension mismatch or a zero vector, so that an accidental
/// zero state is not reported as orthogonal.
pub fn normalised_overlap(left: &[f64], right: &[f64]) -> Result<f64, VariationalError> {
    if left.len() != right.len() {
        return Err(VariationalError::invalid(
            "overlap",
            format!(
                "vectors of length {} and {} cannot be compared",
                left.len(),
                right.len()
            ),
        ));
    }
    let (left_norm, right_norm) = (norm(left), norm(right));
    if !left_norm.is_finite() || left_norm <= 0.0 || !right_norm.is_finite() || right_norm <= 0.0 {
        return Err(VariationalError::invalid(
            "overlap",
            "both vectors must have a non-zero norm",
        ));
    }
    Ok(dot(left, right) / (left_norm * right_norm))
}

/// Inner product `Σ a_i b_i` (the shorter vector bounds the sum).
fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| a * b)
        .sum::<f64>()
}

/// `vector -= ⟨vector|reference⟩ reference` for a unit `reference`.
fn subtract_projection(vector: &mut [f64], reference: &[f64]) {
    let coefficient = dot(vector, reference);
    for (value, component) in vector.iter_mut().zip(reference.iter()) {
        *value -= coefficient * component;
    }
}

/// Subtract the projection on every vector of an orthonormal `basis`, twice.
fn deflate(vector: &mut [f64], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for reference in basis {
            subtract_projection(vector, reference);
        }
    }
}

/// Largest `|⟨vector|reference⟩|` over an orthonormal `basis`.
fn max_abs_overlap(vector: &[f64], basis: &[Vec<f64>]) -> f64 {
    let mut largest: f64 = 0.0;
    for reference in basis {
        let overlap = dot(vector, reference).abs();
        if overlap > largest {
            largest = overlap;
        }
    }
    largest
}

/// A real-amplitude spin state on a Heisenberg graph.
///
/// Implemented for [`VectorState`] (explicit amplitudes on a [`SpinSector`])
/// and for [`RvbWavefunction`], so the existing valence-bond ansatz can be
/// sampled, deflated and used as a walker guide without duplicating its
/// amplitude or local-energy code.
pub trait PowerTrial {
    /// Number of sites.
    fn n_sites(&self) -> usize;

    /// Signed amplitude `⟨s|ψ⟩`; `0` outside the support of the state.
    fn amplitude(&self, config: &SpinConfig) -> f64;

    /// Local energy `E_L(s)`, `None` at an amplitude node.
    fn local_energy(&self, config: &SpinConfig, graph: &HeisenbergGraph) -> Option<f64>;
}

impl PowerTrial for RvbWavefunction {
    fn n_sites(&self) -> usize {
        RvbWavefunction::n_sites(self)
    }

    fn amplitude(&self, config: &SpinConfig) -> f64 {
        RvbWavefunction::amplitude(self, config).unwrap_or(0.0)
    }

    fn local_energy(&self, config: &SpinConfig, graph: &HeisenbergGraph) -> Option<f64> {
        RvbWavefunction::local_energy(self, config, graph).ok()
    }
}

/// A state given by its amplitudes on one [`SpinSector`].
///
/// This is the representation the projector produces and consumes; it is also
/// a [`PowerTrial`], so a projected state can be sampled directly.
#[derive(Clone, Debug)]
pub struct VectorState {
    sector: SpinSector,
    amplitudes: Vec<f64>,
}

impl VectorState {
    /// Bind amplitudes to a sector (the dimension is checked).
    pub fn new(sector: SpinSector, amplitudes: Vec<f64>) -> Result<Self, VariationalError> {
        if amplitudes.len() != sector.dim() {
            return Err(VariationalError::invalid(
                "amplitudes",
                format!(
                    "expected {} amplitudes for the sector, got {}",
                    sector.dim(),
                    amplitudes.len()
                ),
            ));
        }
        Ok(Self { sector, amplitudes })
    }

    /// Evaluate `trial` on every row of `sector`.
    pub fn from_trial(
        sector: SpinSector,
        trial: &dyn PowerTrial,
    ) -> Result<Self, VariationalError> {
        if trial.n_sites() != sector.n_sites() {
            return Err(VariationalError::invalid(
                "trial",
                format!(
                    "trial has {} sites but the sector has {}",
                    trial.n_sites(),
                    sector.n_sites()
                ),
            ));
        }
        let mut amplitudes = Vec::with_capacity(sector.dim());
        for row in 0..sector.dim() {
            let config = sector.config(row).ok_or_else(|| {
                VariationalError::invalid("sector", format!("row {row} is outside the sector"))
            })?;
            amplitudes.push(trial.amplitude(&config));
        }
        Ok(Self { sector, amplitudes })
    }

    /// Build a state from the amplitudes of a [`PowerState`].
    pub fn from_power_state(
        sector: SpinSector,
        state: &PowerState,
    ) -> Result<Self, VariationalError> {
        Self::new(sector, state.amplitudes.clone())
    }

    /// The sector the amplitudes live on.
    pub fn sector(&self) -> &SpinSector {
        &self.sector
    }

    /// Amplitudes in sector row order.
    pub fn amplitudes(&self) -> &[f64] {
        &self.amplitudes
    }

    /// Consume into `(sector, amplitudes)`.
    pub fn into_parts(self) -> (SpinSector, Vec<f64>) {
        (self.sector, self.amplitudes)
    }

    /// A unit-normalised copy.
    pub fn normalised(&self) -> Result<Self, VariationalError> {
        let length = norm(&self.amplitudes);
        if !length.is_finite() || length <= 0.0 {
            return Err(VariationalError::invalid(
                "amplitudes",
                "must not be all zero",
            ));
        }
        let amplitudes = self.amplitudes.iter().map(|value| value / length).collect();
        Ok(Self {
            sector: self.sector.clone(),
            amplitudes,
        })
    }

    /// `Σ_s |ψ(s)|² E_L(s) / Σ_s |ψ(s)|²` from the local energies.
    ///
    /// This goes through [`PowerTrial::local_energy`] rather than through
    /// `⟨ψ|H|ψ⟩`, which makes it an independent check of the projector's
    /// matrix action (the tests compare the two).
    pub fn energy_from_local(&self, graph: &HeisenbergGraph) -> Result<f64, VariationalError> {
        let mut weighted = 0.0;
        let mut total = 0.0;
        for (row, amplitude) in self.amplitudes.iter().enumerate() {
            if *amplitude == 0.0 {
                continue;
            }
            let config = self.sector.config(row).ok_or_else(|| {
                VariationalError::invalid("sector", format!("row {row} is outside the sector"))
            })?;
            let local = self.local_energy(&config, graph).ok_or_else(|| {
                VariationalError::invalid(
                    "amplitudes",
                    format!("local energy undefined at row {row}"),
                )
            })?;
            weighted += amplitude * amplitude * local;
            total += amplitude * amplitude;
        }
        if !total.is_finite() || total <= 0.0 {
            return Err(VariationalError::invalid(
                "amplitudes",
                "must not be all zero",
            ));
        }
        Ok(weighted / total)
    }
}

impl PowerTrial for VectorState {
    fn n_sites(&self) -> usize {
        self.sector.n_sites()
    }

    fn amplitude(&self, config: &SpinConfig) -> f64 {
        self.sector
            .index_of(config)
            .map_or(0.0, |row| self.amplitudes[row])
    }

    fn local_energy(&self, config: &SpinConfig, graph: &HeisenbergGraph) -> Option<f64> {
        let bits = bits_from_spins(config.spins())?;
        let row = self.sector.row_of(bits)?;
        let amplitude = self.amplitudes[row];
        if amplitude == 0.0 {
            return None;
        }
        let half_coupling = 0.5 * graph.coupling();
        let mut total = diagonal_element(graph, bits);
        for &(left, right) in graph.bonds() {
            let left_up = spin_of(bits, left) > 0.0;
            let right_up = spin_of(bits, right) > 0.0;
            if left_up != right_up {
                let partner = self
                    .sector
                    .row_of(bits ^ (1u64 << left) ^ (1u64 << right))?;
                total += half_coupling * self.amplitudes[partner] / amplitude;
            }
        }
        Some(total)
    }
}

/// One Metropolis walker of a [`PowerSampler`].
#[derive(Clone, Debug)]
struct SampleWalker {
    config: SpinConfig,
    log_abs: f64,
}

/// Metropolis sampler of `|⟨s|ψ⟩|²` for a [`PowerTrial`].
///
/// The proposals are the graph bonds: flipping an antiparallel pair keeps the
/// up-spin count (and therefore the sector) fixed, and on a connected graph
/// the bond flips generate the whole permutation group, so the chain is
/// ergodic inside the sector. Parallel pairs are skipped because `H` has no
/// matrix element between them.
pub struct PowerSampler<'a, T: PowerTrial> {
    trial: &'a T,
    graph: &'a HeisenbergGraph,
    sector: &'a SpinSector,
    walkers: Vec<SampleWalker>,
    seed: u64,
    sweeps: u64,
    attempted: u64,
    accepted: u64,
}

impl<'a, T: PowerTrial> PowerSampler<'a, T> {
    /// Start `n_walkers` walkers at the sector configuration of largest
    /// `|ψ|`.
    ///
    /// A deterministic start keeps runs reproducible (no hidden dependence on
    /// the seeding order); the thermalisation sweeps then decorrelate the
    /// population.
    pub fn new(
        trial: &'a T,
        sector: &'a SpinSector,
        graph: &'a HeisenbergGraph,
        n_walkers: usize,
        seed: u64,
    ) -> Result<Self, VariationalError> {
        if n_walkers < 2 {
            return Err(VariationalError::invalid(
                "n_walkers",
                format!("need at least 2 walkers, got {n_walkers}"),
            ));
        }
        if trial.n_sites() != sector.n_sites() || graph.n_sites() != sector.n_sites() {
            return Err(VariationalError::invalid(
                "sector",
                format!(
                    "trial ({} sites), graph ({} sites) and sector ({} sites) must agree",
                    trial.n_sites(),
                    graph.n_sites(),
                    sector.n_sites()
                ),
            ));
        }
        let mut best: Option<(SpinConfig, f64)> = None;
        for row in 0..sector.dim() {
            let Some(config) = sector.config(row) else {
                continue;
            };
            let magnitude = trial.amplitude(&config).abs();
            if best
                .as_ref()
                .is_none_or(|(_, current)| magnitude > *current)
            {
                best = Some((config, magnitude));
            }
        }
        let (start, magnitude) =
            best.ok_or_else(|| VariationalError::invalid("sector", "the sector does not exist"))?;
        if !magnitude.is_finite() || magnitude <= 0.0 {
            return Err(VariationalError::invalid(
                "trial",
                "every amplitude in the sector vanishes, nothing to sample",
            ));
        }
        let log_abs = magnitude.ln();
        let walkers = (0..n_walkers)
            .map(|_| SampleWalker {
                config: start.clone(),
                log_abs,
            })
            .collect();
        Ok(Self {
            trial,
            graph,
            sector,
            walkers,
            seed,
            sweeps: 0,
            attempted: 0,
            accepted: 0,
        })
    }

    /// Number of walkers.
    pub fn n_walkers(&self) -> usize {
        self.walkers.len()
    }

    /// Number of sweeps performed so far.
    pub fn sweeps(&self) -> u64 {
        self.sweeps
    }

    /// Number of pair-flip proposals made so far.
    pub fn attempted(&self) -> u64 {
        self.attempted
    }

    /// Number of accepted proposals so far.
    pub fn accepted(&self) -> u64 {
        self.accepted
    }

    /// Fraction of accepted proposals (`0` before the first sweep).
    pub fn acceptance_ratio(&self) -> f64 {
        if self.attempted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.attempted as f64
        }
    }

    /// One sweep: one proposal per bond for every walker.
    pub fn sweep(&mut self, phase: RngPhase) {
        let Self {
            trial,
            graph,
            walkers,
            seed,
            sweeps,
            attempted,
            accepted,
            ..
        } = self;
        let mut master: Xoshiro256PlusPlus = RngStreamKey::new(*seed)
            .with_substream(*sweeps)
            .with_phase(phase)
            .seeded();
        for (index, walker) in walkers.iter_mut().enumerate() {
            let salt = master.random::<u64>();
            let mut stream: Xoshiro256PlusPlus = RngStreamKey::new(salt)
                .with_replica(index as u64)
                .with_phase(phase)
                .seeded();
            for &(left, right) in graph.bonds() {
                *attempted += 1;
                if walker.config.is_up(left) == walker.config.is_up(right) {
                    continue;
                }
                let mut proposal = walker.config.clone();
                proposal.flip_pair(left, right);
                let flipped = trial.amplitude(&proposal);
                if flipped == 0.0 {
                    continue;
                }
                let log_ratio = 2.0 * (flipped.abs().ln() - walker.log_abs);
                if stream.random::<f64>().ln() < log_ratio {
                    walker.config = proposal;
                    walker.log_abs = flipped.abs().ln();
                    *accepted += 1;
                }
            }
        }
        *sweeps += 1;
    }

    /// `sweeps` thermalisation sweeps on the [`RngPhase::Thermalization`]
    /// stream.
    pub fn thermalize(&mut self, sweeps: usize) {
        for _ in 0..sweeps {
            self.sweep(RngPhase::Thermalization);
        }
    }

    /// One sweep on the [`RngPhase::Measurement`] stream.
    pub fn measurement_sweep(&mut self) {
        self.sweep(RngPhase::Measurement);
    }

    /// Local energies of the current walkers (`None` at a node).
    pub fn local_energies(&self) -> Vec<Option<f64>> {
        self.walkers
            .iter()
            .map(|walker| self.trial.local_energy(&walker.config, self.graph))
            .collect()
    }

    /// Mean local energy `Σ_s E_L(s) / W` of the current population.
    pub fn mean_local_energy(&self) -> Option<f64> {
        let mut total = 0.0;
        let mut count = 0usize;
        for energy in self.local_energies().into_iter().flatten() {
            total += energy;
            count += 1;
        }
        if count == 0 {
            None
        } else {
            Some(total / count as f64)
        }
    }

    /// Configurations of the current walkers (for diagnostics in tests).
    pub fn configurations(&self) -> impl Iterator<Item = &SpinConfig> {
        self.walkers.iter().map(|walker| &walker.config)
    }

    /// The sector being sampled.
    pub fn sector(&self) -> &'a SpinSector {
        self.sector
    }
}

/// Options for [`sample_energy`].
#[derive(Clone, Debug)]
pub struct SampleOptions {
    /// Walkers per replica (at least 2).
    pub walkers: usize,
    /// Thermalisation sweeps per replica.
    pub thermalization: usize,
    /// Measurement rounds per replica, one sweep apart.
    pub measurements: usize,
    /// Independent replicas; their spread gives the error bar.
    pub replicas: usize,
    /// Base seed.
    pub seed: u64,
}

impl Default for SampleOptions {
    fn default() -> Self {
        Self {
            walkers: 16,
            thermalization: 100,
            measurements: 200,
            replicas: 4,
            seed: 0x5EED_9001,
        }
    }
}

/// Energy estimate `Σ w E_L / Σ w` of a [`PowerTrial`], with replica error
/// bars.
///
/// Every walker carries unit weight (the chain already samples `|ψ|²`), so
/// the estimator is the plain average of the walkers' local energies. The
/// error bar is the standard deviation of the independent replica means
/// divided by `√replicas`, which also absorbs the autocorrelation inside a
/// replica.
#[derive(Clone, Debug)]
pub struct SampledEnergy {
    /// Estimated energy.
    pub energy: f64,
    /// Variance of the individual local-energy samples (diagnostic).
    pub variance: f64,
    /// Standard error of `energy` from the replica spread.
    pub stderr: f64,
    /// Number of individual local-energy samples.
    pub samples: usize,
    /// Number of independent replicas.
    pub replicas: usize,
    /// Mean energy of every replica.
    pub replica_energies: Vec<f64>,
    /// Fraction of accepted pair flips.
    pub acceptance: f64,
}

impl SampledEnergy {
    /// Deviation from a reference value in standard errors.
    pub fn z_score(&self, reference: f64) -> f64 {
        if self.stderr > 0.0 {
            (self.energy - reference) / self.stderr
        } else if self.energy == reference {
            0.0
        } else {
            f64::INFINITY
        }
    }

    /// Signed error against a reference value.
    pub fn error(&self, reference: f64) -> f64 {
        self.energy - reference
    }
}

/// Sample `|⟨s|ψ⟩|²` with `options.replicas` independent populations and
/// estimate the energy of `trial`.
pub fn sample_energy<T: PowerTrial>(
    trial: &T,
    sector: &SpinSector,
    graph: &HeisenbergGraph,
    options: &SampleOptions,
) -> Result<SampledEnergy, VariationalError> {
    if options.replicas < 2 {
        return Err(VariationalError::invalid(
            "replicas",
            format!(
                "need at least 2 replicas for an error bar, got {}",
                options.replicas
            ),
        ));
    }
    if options.measurements == 0 {
        return Err(VariationalError::invalid(
            "measurements",
            "must be at least 1",
        ));
    }
    let mut replica_energies = Vec::with_capacity(options.replicas);
    let mut samples = Vec::new();
    let mut attempted = 0u64;
    let mut accepted = 0u64;
    for replica in 0..options.replicas {
        let seed = RngStreamKey::new(options.seed)
            .with_replica(replica as u64)
            .seed();
        let mut sampler = PowerSampler::new(trial, sector, graph, options.walkers, seed)?;
        sampler.thermalize(options.thermalization);
        let mut series = Vec::with_capacity(options.measurements);
        for _ in 0..options.measurements {
            sampler.measurement_sweep();
            if let Some(energy) = sampler.mean_local_energy() {
                series.push(energy);
            }
        }
        attempted += sampler.attempted();
        accepted += sampler.accepted();
        if series.is_empty() {
            return Err(VariationalError::invalid(
                "measurements",
                "every walker sat on an amplitude node, no sample was produced",
            ));
        }
        replica_energies.push(mean(&series));
        samples.extend_from_slice(&series);
    }
    let energy = mean(&replica_energies);
    let variance = population_variance(&samples, energy);
    let stderr = standard_error(&replica_energies);
    Ok(SampledEnergy {
        energy,
        variance,
        stderr,
        samples: samples.len(),
        replicas: options.replicas,
        replica_energies,
        acceptance: if attempted == 0 {
            0.0
        } else {
            accepted as f64 / attempted as f64
        },
    })
}

/// Arithmetic mean of a non-empty slice.
fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Population variance `Σ (x − mean)² / n`.
fn population_variance(values: &[f64], mean: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values
        .iter()
        .map(|value| {
            let deviation = value - mean;
            deviation * deviation
        })
        .sum::<f64>()
        / values.len() as f64
}

/// Standard error of the mean from independent replica means.
fn standard_error(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let centre = mean(values);
    let variance = values
        .iter()
        .map(|value| {
            let deviation = value - centre;
            deviation * deviation
        })
        .sum::<f64>()
        / (values.len() - 1) as f64;
    (variance / values.len() as f64).sqrt()
}

/// Two-colouring `±1` of a bipartite graph, `None` when it has an odd cycle.
///
/// The colouring is a breadth-first bipartition from the lowest unvisited
/// site, so on a ring it coincides with the even/odd parity split used by
/// [`RvbWavefunction`]'s sign convention.
pub fn bipartition(graph: &HeisenbergGraph) -> Option<Vec<i8>> {
    let n_sites = graph.n_sites();
    let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); n_sites];
    for &(left, right) in graph.bonds() {
        neighbours[left].push(right);
        neighbours[right].push(left);
    }
    let mut colour = vec![0i8; n_sites];
    for start in 0..n_sites {
        if colour[start] != 0 {
            continue;
        }
        colour[start] = 1;
        let mut stack = vec![start];
        while let Some(site) = stack.pop() {
            for &other in &neighbours[site] {
                if colour[other] == 0 {
                    colour[other] = -colour[site];
                    stack.push(other);
                } else if colour[other] == colour[site] {
                    return None;
                }
            }
        }
    }
    Some(colour)
}

/// Marshall phase `(−1)^{n_A(s)}` of the packed configuration `bits`.
fn marshall_phase(bits: u64, colour: &[i8]) -> f64 {
    let mut ups = 0usize;
    for (site, &tint) in colour.iter().enumerate() {
        if tint > 0 && ((bits >> site) & 1) == 1 {
            ups += 1;
        }
    }
    if ups.is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

/// Options for [`WalkerProjector`].
#[derive(Clone, Debug)]
pub struct WalkerOptions {
    /// Short-time step `τ` of the Green's function.
    pub time_step: f64,
    /// Walkers per replica (at least 2).
    pub walkers: usize,
    /// Projection steps discarded before measurement.
    pub thermalization: usize,
    /// Measured projection steps.
    pub measurements: usize,
    /// Independent replicas (their spread gives the error bar).
    pub replicas: usize,
    /// Base seed.
    pub seed: u64,
    /// Resample when the effective population size drops below this fraction
    /// of `walkers` (in `(0, 1]`).
    pub resample_threshold: f64,
}

impl Default for WalkerOptions {
    fn default() -> Self {
        Self {
            time_step: 0.01,
            walkers: 32,
            thermalization: 100,
            measurements: 200,
            replicas: 4,
            seed: 0x5EED_9001,
            resample_threshold: 0.6,
        }
    }
}

impl WalkerOptions {
    /// Reject unusable options (criterion G: never run a silently degenerate
    /// simulation).
    pub fn validate(&self) -> Result<(), VariationalError> {
        VariationalError::require_positive("time_step", self.time_step)?;
        if self.walkers < 2 {
            return Err(VariationalError::invalid(
                "walkers",
                format!("need at least 2 walkers, got {}", self.walkers),
            ));
        }
        if self.replicas < 2 {
            return Err(VariationalError::invalid(
                "replicas",
                format!(
                    "need at least 2 replicas for an error bar, got {}",
                    self.replicas
                ),
            ));
        }
        if self.measurements == 0 {
            return Err(VariationalError::invalid(
                "measurements",
                "must be at least 1",
            ));
        }
        if !self.resample_threshold.is_finite()
            || self.resample_threshold <= 0.0
            || self.resample_threshold > 1.0
        {
            return Err(VariationalError::invalid(
                "resample_threshold",
                format!("must lie in (0, 1], got {}", self.resample_threshold),
            ));
        }
        Ok(())
    }
}

/// One weighted walker of a [`WalkerProjector`].
#[derive(Clone, Debug)]
struct ProjectionWalker {
    config: SpinConfig,
    bits: u64,
    magnitude: f64,
    weight: f64,
}

/// Counters of one propagation sweep.
#[derive(Clone, Copy, Debug, Default)]
struct StepStats {
    attempts: usize,
    flips: usize,
}

/// Weighted-walker projector: the Monte-Carlo power method.
///
/// Every step applies `1 − τ(H − E_ref)` stochastically. A walker at `s`
/// multiplies its weight by
///
/// ```text
/// z = 1 − τ(H_ss − E_ref) + Σ_{b antiparallel} τ (|J|/2) |ψ_T(s^b)| / |ψ_T(s)|
/// ```
///
/// and then stays with probability `(1 − τ(H_ss − E_ref))/z` or flips one
/// antiparallel bond `b` with probability `τ (|J|/2) |ψ_T(s^b)|/|ψ_T(s)| / z`.
/// This is a row of the short-time Green's function of the
/// Marshall-transformed Hamiltonian, whose off-diagonals are all negative, so
/// every rate and every weight stays positive: the walker population has no
/// sign problem on a bipartite graph with a sign-consistent trial.
///
/// After every step the weights are rescaled to `walkers` (population
/// control); when the effective sample size falls below
/// [`WalkerOptions::resample_threshold`] the population is systematically
/// resampled. `E_ref` is the running mixed energy; shifting it only rescales
/// all weights by a common factor, so it changes the variance, never the
/// estimate.
///
/// # Scope
///
/// The projection converges to the **lowest** state of its sign sector, that
/// is to the ground state. Excited states need deflation *inside* the walk
/// (signed walkers and a cancellation scheme), which this module does not
/// implement; [`PowerProjector`] plus [`sample_energy`] is the supported way
/// to obtain them. A trial that is not in the Marshall gauge (a node, or a
/// relative sign flip with respect to `(−1)^{n_A}`) is rejected at
/// construction instead of silently biasing the run.
pub struct WalkerProjector<'a> {
    trial: &'a dyn PowerTrial,
    graph: &'a HeisenbergGraph,
    sector: &'a SpinSector,
    options: WalkerOptions,
    colour: Vec<i8>,
    start: ProjectionWalker,
    start_energy: f64,
    max_parallel_diagonal: f64,
}

impl<'a> WalkerProjector<'a> {
    /// Prepare a projection of `trial` in `sector`.
    ///
    /// Errors when the site counts disagree, when the graph is not bipartite
    /// (no Marshall gauge), when the sector has no non-zero amplitude, when
    /// `time_step` would make the first diagonal weight negative, and when the
    /// trial is not sign-consistent (see [`Self::marshall_residual`]).
    pub fn new(
        trial: &'a dyn PowerTrial,
        graph: &'a HeisenbergGraph,
        sector: &'a SpinSector,
        options: WalkerOptions,
    ) -> Result<Self, VariationalError> {
        options.validate()?;
        if trial.n_sites() != graph.n_sites() || sector.n_sites() != graph.n_sites() {
            return Err(VariationalError::invalid(
                "sector",
                format!(
                    "trial ({} sites), graph ({} sites) and sector ({} sites) must agree",
                    trial.n_sites(),
                    graph.n_sites(),
                    sector.n_sites()
                ),
            ));
        }
        let colour = bipartition(graph).ok_or_else(|| {
            VariationalError::invalid(
                "graph",
                "the graph is not bipartite, so no Marshall gauge exists and the walker \
                 projector would have a sign problem",
            )
        })?;
        let (start, max_parallel_diagonal) = Self::select_start(trial, graph, sector)?;
        let start_energy = trial.local_energy(&start.config, graph).ok_or_else(|| {
            VariationalError::invalid("trial", "the start configuration is an amplitude node")
        })?;
        let diagonal_weight = 1.0 - options.time_step * (max_parallel_diagonal - start_energy);
        if diagonal_weight < 0.0 {
            return Err(VariationalError::invalid(
                "time_step",
                format!(
                    "τ = {} makes the diagonal weight negative ({diagonal_weight:.3e}); the \
                     largest diagonal element is {max_parallel_diagonal} and the start energy is \
                     {start_energy}",
                    options.time_step
                ),
            ));
        }
        let projector = Self {
            trial,
            graph,
            sector,
            options,
            colour,
            start,
            start_energy,
            max_parallel_diagonal,
        };
        let violations = projector.marshall_residual()?;
        if violations > 0 {
            return Err(VariationalError::invalid(
                "trial",
                format!(
                    "{violations} configuration(s) of the sector are outside the Marshall gauge \
                     (nodes or relative sign flips); the walker projector needs a sign-consistent \
                     nodeless trial"
                ),
            ));
        }
        Ok(projector)
    }

    fn select_start(
        trial: &dyn PowerTrial,
        graph: &HeisenbergGraph,
        sector: &SpinSector,
    ) -> Result<(ProjectionWalker, f64), VariationalError> {
        let mut best: Option<(SpinConfig, u64, f64)> = None;
        let mut max_parallel_diagonal = f64::NEG_INFINITY;
        for row in 0..sector.dim() {
            let bits = sector.bits(row).ok_or_else(|| {
                VariationalError::invalid("sector", format!("row {row} is outside the sector"))
            })?;
            let config = sector.config(row).ok_or_else(|| {
                VariationalError::invalid("sector", format!("row {row} is outside the sector"))
            })?;
            max_parallel_diagonal = max_parallel_diagonal.max(diagonal_element(graph, bits));
            let magnitude = trial.amplitude(&config).abs();
            if best
                .as_ref()
                .is_none_or(|(_, _, current)| magnitude > *current)
            {
                best = Some((config, bits, magnitude));
            }
        }
        let (config, bits, magnitude) =
            best.ok_or_else(|| VariationalError::invalid("sector", "the sector does not exist"))?;
        if !magnitude.is_finite() || magnitude <= 0.0 {
            return Err(VariationalError::invalid(
                "trial",
                "every amplitude in the sector vanishes, nothing to project",
            ));
        }
        Ok((
            ProjectionWalker {
                config,
                bits,
                magnitude,
                weight: 1.0,
            },
            max_parallel_diagonal,
        ))
    }

    /// Options the projector was built with.
    pub fn options(&self) -> &WalkerOptions {
        &self.options
    }

    /// Number of configurations whose sign does not follow the Marshall gauge
    /// `(−1)^{n_A(s)}`, counting amplitude nodes as violations.
    ///
    /// Zero is the precondition for a sign-problem-free walker run: it means
    /// `sign(ψ_T(s))·(−1)^{n_A(s)}` is the same constant for every
    /// configuration of the sector.
    pub fn marshall_residual(&self) -> Result<usize, VariationalError> {
        let mut reference: Option<f64> = None;
        let mut violations = 0usize;
        for row in 0..self.sector.dim() {
            let bits = self.sector.bits(row).ok_or_else(|| {
                VariationalError::invalid("sector", format!("row {row} is outside the sector"))
            })?;
            let config = self.sector.config(row).ok_or_else(|| {
                VariationalError::invalid("sector", format!("row {row} is outside the sector"))
            })?;
            let amplitude = self.trial.amplitude(&config);
            if amplitude == 0.0 {
                violations += 1;
                continue;
            }
            let product = amplitude.signum() * marshall_phase(bits, &self.colour);
            match reference {
                None => reference = Some(product),
                Some(value) => {
                    if (product - value).abs() > 0.5 {
                        violations += 1;
                    }
                }
            }
        }
        Ok(violations)
    }

    /// Largest diagonal element over the sector (the binding term of the
    /// positivity condition on `τ`).
    pub fn max_parallel_diagonal(&self) -> f64 {
        self.max_parallel_diagonal
    }

    /// Local energy of the start configuration, the initial `E_ref`.
    pub fn start_energy(&self) -> f64 {
        self.start_energy
    }

    /// Run every replica and return the mixed-estimator energy.
    pub fn run(&self) -> Result<WalkerRun, VariationalError> {
        let mut replica_energies = Vec::with_capacity(self.options.replicas);
        let mut history = Vec::new();
        let mut attempts = 0usize;
        let mut flips = 0usize;
        let mut resamples = 0usize;
        let mut ess_total = 0.0;
        let mut ess_count = 0usize;
        let total_steps = self.options.thermalization + self.options.measurements;
        for replica in 0..self.options.replicas {
            let mut walkers: Vec<ProjectionWalker> = (0..self.options.walkers)
                .map(|_| self.start.clone())
                .collect();
            let mut series = Vec::with_capacity(self.options.measurements);
            let mut e_ref = self.start_energy;
            for step in 0..total_steps {
                let measured = step >= self.options.thermalization;
                let phase = if measured {
                    RngPhase::Measurement
                } else {
                    RngPhase::Thermalization
                };
                let mut stream: Xoshiro256PlusPlus = RngStreamKey::new(self.options.seed)
                    .with_replica(replica as u64)
                    .with_phase(phase)
                    .with_substream(step as u64)
                    .seeded();
                let stats = self.propagate(&mut walkers, e_ref, &mut stream)?;
                attempts += stats.attempts;
                flips += stats.flips;
                let ess_fraction = normalise_weights(&mut walkers)?;
                if ess_fraction < self.options.resample_threshold {
                    systematic_resample(&mut walkers, &mut stream);
                    resamples += 1;
                }
                let energy = self.mixed_energy(&walkers).ok_or_else(|| {
                    VariationalError::invalid(
                        "population",
                        "the whole population sits on amplitude nodes",
                    )
                })?;
                e_ref = energy;
                if measured {
                    series.push(energy);
                    ess_total += ess_fraction;
                    ess_count += 1;
                }
            }
            if series.is_empty() {
                return Err(VariationalError::invalid(
                    "measurements",
                    "no measurement step was taken",
                ));
            }
            if replica == 0 {
                history = series.clone();
            }
            replica_energies.push(mean(&series));
        }
        let energy = mean(&replica_energies);
        Ok(WalkerRun {
            energy,
            stderr: standard_error(&replica_energies),
            replica_energies,
            energy_history: history,
            acceptance: if attempts == 0 {
                0.0
            } else {
                flips as f64 / attempts as f64
            },
            resamples,
            ess_fraction: if ess_count == 0 {
                0.0
            } else {
                ess_total / ess_count as f64
            },
            steps: total_steps,
        })
    }

    /// One propagation step over the whole population.
    fn propagate(
        &self,
        walkers: &mut [ProjectionWalker],
        e_ref: f64,
        stream: &mut Xoshiro256PlusPlus,
    ) -> Result<StepStats, VariationalError> {
        let tau = self.options.time_step;
        let half_coupling = 0.5 * self.graph.coupling().abs();
        let mut stats = StepStats::default();
        let mut partners: Vec<(usize, usize, f64, f64)> =
            Vec::with_capacity(self.graph.bonds().len());
        for walker in walkers.iter_mut() {
            stats.attempts += 1;
            let diagonal = diagonal_element(self.graph, walker.bits);
            let stay = 1.0 - tau * (diagonal - e_ref);
            if stay < 0.0 {
                return Err(VariationalError::invalid(
                    "time_step",
                    format!(
                        "τ = {tau} gives a negative diagonal weight ({stay:.3e}) at a \
                         configuration with diagonal element {diagonal}"
                    ),
                ));
            }
            partners.clear();
            let mut total = stay;
            let mut probe = walker.config.clone();
            for &(left, right) in self.graph.bonds() {
                let left_up = spin_of(walker.bits, left) > 0.0;
                let right_up = spin_of(walker.bits, right) > 0.0;
                if left_up == right_up {
                    continue;
                }
                probe.flip_pair(left, right);
                let flipped = self.trial.amplitude(&probe).abs();
                probe.flip_pair(left, right);
                if flipped == 0.0 {
                    continue;
                }
                let rate = tau * half_coupling * flipped / walker.magnitude;
                partners.push((left, right, rate, flipped));
                total += rate;
            }
            if !total.is_finite() || total <= 0.0 {
                return Err(VariationalError::invalid(
                    "population",
                    "a walker reached a configuration with no positive weight",
                ));
            }
            walker.weight *= total;
            let mut choice = stream.random::<f64>() * total;
            let mut flip: Option<(usize, usize, f64)> = None;
            if choice >= stay {
                choice -= stay;
                for &(left, right, rate, flipped) in partners.iter() {
                    if choice < rate {
                        flip = Some((left, right, flipped));
                        break;
                    }
                    choice -= rate;
                }
                if flip.is_none() {
                    flip = partners.last().map(|&(l, r, _, f)| (l, r, f));
                }
            }
            if let Some((left, right, flipped)) = flip {
                walker.config.flip_pair(left, right);
                walker.bits ^= (1u64 << left) ^ (1u64 << right);
                walker.magnitude = flipped;
                stats.flips += 1;
            }
        }
        Ok(stats)
    }

    /// Mixed estimator `Σ w E_L / Σ w` of the current population.
    fn mixed_energy(&self, walkers: &[ProjectionWalker]) -> Option<f64> {
        let mut weighted = 0.0;
        let mut total = 0.0;
        for walker in walkers {
            if walker.weight == 0.0 {
                continue;
            }
            let local = self.trial.local_energy(&walker.config, self.graph)?;
            weighted += walker.weight * local;
            total += walker.weight;
        }
        if total > 0.0 {
            Some(weighted / total)
        } else {
            None
        }
    }
}

/// Result of one [`WalkerProjector::run`].
#[derive(Clone, Debug)]
pub struct WalkerRun {
    /// Mixed-estimator energy, averaged over replicas.
    pub energy: f64,
    /// Standard error of `energy` from the replica spread.
    pub stderr: f64,
    /// Mean energy of every replica.
    pub replica_energies: Vec<f64>,
    /// Energy after every measured step of the first replica.
    pub energy_history: Vec<f64>,
    /// Fraction of steps that flipped a bond instead of staying.
    pub acceptance: f64,
    /// Number of resampling events over all replicas.
    pub resamples: usize,
    /// Mean effective population size (fraction of `walkers`).
    pub ess_fraction: f64,
    /// Projection steps taken per replica.
    pub steps: usize,
}

impl WalkerRun {
    /// Deviation from a reference value in standard errors.
    pub fn z_score(&self, reference: f64) -> f64 {
        if self.stderr > 0.0 {
            (self.energy - reference) / self.stderr
        } else if self.energy == reference {
            0.0
        } else {
            f64::INFINITY
        }
    }

    /// Signed error against a reference value.
    pub fn error(&self, reference: f64) -> f64 {
        self.energy - reference
    }
}

/// Rescale the population to unit total weight and return the effective
/// sample size as a fraction of the population.
fn normalise_weights(walkers: &mut [ProjectionWalker]) -> Result<f64, VariationalError> {
    if walkers.is_empty() {
        return Err(VariationalError::invalid(
            "walkers",
            "the population is empty",
        ));
    }
    let total: f64 = walkers.iter().map(|walker| walker.weight).sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(VariationalError::invalid(
            "population",
            "every walker weight vanished",
        ));
    }
    let count = walkers.len() as f64;
    let scale = count / total;
    let mut squares = 0.0;
    for walker in walkers.iter_mut() {
        walker.weight *= scale;
        squares += walker.weight * walker.weight;
    }
    Ok(count / squares)
}

/// Systematic resampling of a normalised population (`Σ w = W`).
///
/// One random offset is drawn; the `W` evenly spaced targets select the
/// survivors, so the result has unit weights and the minimum possible
/// resampling noise for a multinomial draw.
fn systematic_resample(walkers: &mut [ProjectionWalker], stream: &mut Xoshiro256PlusPlus) {
    let count = walkers.len();
    if count == 0 {
        return;
    }
    let mut cumulative = Vec::with_capacity(count);
    let mut running = 0.0;
    for walker in walkers.iter() {
        running += walker.weight;
        cumulative.push(running);
    }
    let step = running / count as f64;
    let offset = stream.random::<f64>() * step;
    let mut source = 0usize;
    let mut fresh = Vec::with_capacity(count);
    for index in 0..count {
        let target = offset + index as f64 * step;
        while source + 1 < count && cumulative[source] < target {
            source += 1;
        }
        let mut copy = walkers[source].clone();
        copy.weight = 1.0;
        fresh.push(copy);
    }
    walkers.clone_from_slice(&fresh);
}
