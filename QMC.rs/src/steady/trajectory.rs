//! Quantum trajectories (quantum-jump unravelling) and entanglement entropy.
//!
//! # Master equation
//!
//! The module integrates the Markovian Lindblad master equation
//!
//! ```text
//! dρ/dt = -i [H, ρ] + Σ_k ( L_k ρ L_k† - ½ {L_k† L_k, ρ} ),
//! ```
//!
//! for a finite-dimensional system: `H` is a Hermitian `n × n` Hamiltonian and
//! `L_k`, `k = 0, …, K-1`, are the `n × n` jump operators. This deterministic
//! equation is the reference the trajectory ensemble is validated against.
//!
//! # Unravelling into pure-state trajectories
//!
//! A trajectory is a normalized pure state `|ψ(t)⟩ ∈ C^n`. Between jumps the
//! state follows the non-Hermitian effective Hamiltonian
//!
//! ```text
//! H_eff = H - (i/2) Σ_k L_k† L_k,
//! ```
//!
//! so the no-jump branch over one step is
//! `|ψ⟩ → exp(-i H_eff dt)|ψ⟩` with survival probability
//! `s = ‖exp(-i H_eff dt)|ψ⟩‖²`. With probability `1 - s` a jump occurs and the
//! state is projected onto
//!
//! ```text
//! |ψ⟩ → L_k |ψ⟩ / ‖L_k|ψ⟩‖,    probability ∝ ‖L_k|ψ⟩‖²,
//! ```
//!
//! where the channel weights are evaluated on the state at the jump point.
//! Both branches are renormalized, so `‖ψ‖ = 1` holds to machine precision
//! after every step. For a normalized state the per-step jump probability is
//! `dt Σ_k ⟨L_k†L_k⟩ + O(dt²)`; [`LindbladModel::new`] validates
//! `dt ‖Σ_k L_k†L_k‖ ≤ 0.5`, which keeps the survival probability bounded
//! away from zero and means that at most one jump per step ever has to be
//! resolved.
//!
//! # Time-step schemes and bias order
//!
//! [`JumpScheme::EndOfStep`] evolves the full step with
//! `exp(-i H_eff dt)`, performs the survival test and applies the jump
//! operator to the end-of-step state. [`JumpScheme::Midpoint`] (the default)
//! evolves half a step, then either continues with the second half step or
//! applies the jump operator at the midpoint followed by the remaining half
//! step.
//!
//! The `Midpoint` no-jump branch is exact for the step: the two half steps
//! compose to `exp(-i H_eff dt)`, so the survival test uses the exact
//! full-step norm loss, and the state is renormalized into the exact
//! conditional state. Its residual error is the jump being time-stamped at
//! the midpoint instead of at its actual time `s` inside the step, a state
//! error `O(s - dt/2) = O(dt)` on a branch that is taken with probability
//! `O(dt)`. The same argument applies to `EndOfStep`, where the jump is
//! stamped one full step away from `s`. Both schemes are therefore *locally*
//! second order: their one-step map differs from the exact Lindblad map by
//! `O(dt²)`.
//!
//! Integrating `T/dt` steps turns a locally second-order map into a *global*
//! `O(dt)` bias, which is the order this module claims and the one the
//! integration test `time_step_scaling_reports_the_declared_order` measures
//! (shrinking `dt` by four reduces the trajectory-averaged `⟨σ_z⟩` bias by a
//! factor of about four; `Midpoint` keeps the smaller error constant, about
//! eight times smaller than `EndOfStep` at the same `dt`). A global second
//! order would need a per-step map accurate to `O(dt³)`, e.g. by sampling the
//! jump time from the exact survival function inside the step; this module
//! deliberately does not, so `dt` must be chosen such that the `O(dt)` bias
//! stays below the statistical error of the ensemble.
//!
//! Two exactness statements do survive the discretization. With `L = 0` the
//! propagation is exactly unitary (the trajectory stays pure and the norm is
//! preserved to machine precision), and for a single decay channel whose jump
//! maps the state onto a fixed state the survival test alone reproduces the
//! exact population decay, because the survival probability is the exact norm
//! loss. Both statements are checked by integration tests.
//!
//! # Entanglement entropy
//!
//! [`bipartite_entropy`] interprets the amplitudes of a pure state as a tensor
//! of shape `(2^{n_A}, 2^{n_B})` with site 0 the most significant bit. The von
//! Neumann entropy of the reduced state of subsystem A is obtained from the
//! Schmidt coefficients (singular values of the coefficient matrix),
//!
//! ```text
//! S = -Σ_i s_i² ln s_i²,
//! ```
//!
//! which for a pure trajectory is the entanglement entropy of the
//! bipartition: `S = 0` for a product state and `S = ln 2` for a Bell pair.
//! [`von_neumann_entropy`] applies the same spectral definition to a mixed
//! density matrix (`-tr ρ ln ρ`).
//!
//! # Complexity
//!
//! Setup builds the effective generator and one dense propagator: `O(n³)`
//! (plus one `O(n³)` SVD for the jump-rate bound). One step costs two dense
//! matrix-vector products (`O(n²)`), plus `O(K n²)` only on the rare jump
//! branch; storage is `O(n²)` per propagator plus `O(n)` for the state.
//! Trajectories are independent, so an ensemble is embarrassingly parallel
//! over independent random-number streams.
//!
//! # References
//!
//! - The quantum-jump unravelling follows the standard quantum-optics
//!   convention; the two-level validation reuses the operator conventions of
//!   [`super::two_level`] (ground state first, `σ_z = diag(1, -1)`,
//!   `σ_- = |g⟩⟨e|`, and a time step validated against the dissipative rates).
//! - The steady-state reference of this family is the Keldysh inchworm method
//!   of Erpenbeck, Gull, and Cohen (2023), *Quantum Monte Carlo method in the
//!   steady state* (notes in
//!   `docs/ref/md/monte-carlo/Erpenbeck Gull Cohen - 2023 - Quantum monte carlo method in the steady state.md`),
//!   the deterministic imaginary-time counterpart. No steady-state estimator
//!   is claimed here.
//!
//! # Limitations
//!
//! - Dense, small systems only: the state is a full `n`-component vector and
//!   the propagators are dense, so nothing here is a many-body
//!   representation.
//! - There is no fermionic-sign machinery. The module is representation
//!   agnostic; the fermionic tests use a spinless-fermion chain in the
//!   occupation basis, where the Jordan-Wigner signs enter the Hamiltonian
//!   and the single-particle jump operators but never a jump of an
//!   interacting state. Interacting models with non-diagonal jump operators
//!   would need an explicit sign convention at the jump.
//! - No steady-state limit is claimed. A trajectory ensemble converges to the
//!   solution of the master equation for the chosen initial state; a
//!   time average over one trajectory is not used or validated here as a
//!   steady-state estimator (contrast the time-average estimator in
//!   [`super::two_level`]). The steady-state reference of this family is the
//!   Keldysh inchworm method of Erpenbeck, Gull, and Cohen (2023), a
//!   deterministic imaginary-time object.
//! - A single trajectory is pure, so its own total entropy vanishes; the
//!   trajectory-averaged bipartite entropy is the average of pure-state
//!   entropies `E[S(ψ)]`, not the entropy of the averaged state
//!   `S(E[|ψ⟩⟨ψ|])`. Concavity only gives `S(E[ρ]) ≤ E[S(ψ)]`, which the
//!   tests check as an inequality.
//!
//! [`super::two_level`]: crate::steady::two_level

use nalgebra::{DMatrix, DVector};
use rand::{Rng, RngExt};

use super::SteadyError;

type C = nalgebra::Complex<f64>;

/// Largest permitted per-step jump probability `dt ‖Σ_k L_k†L_k‖`.
const MAX_JUMP_PROBABILITY: f64 = 0.5;

/// Relative tolerance of the Hermiticity check on the Hamiltonian.
const HERMITICITY_TOLERANCE: f64 = 1e-10;

/// Underflow guard below which a branch norm is treated as zero.
const NORM_FLOOR: f64 = 1e-300;

/// Placement of the stochastic jump inside one time step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JumpScheme {
    /// Jump applied to the end-of-step state: locally second order, global
    /// `O(dt)` bias with the larger error constant.
    EndOfStep,
    /// Half step, jump at the midpoint, second half step: locally second
    /// order with an exact no-jump branch and a smaller error constant,
    /// global `O(dt)` bias. This is the default.
    Midpoint,
}

/// Validated Lindblad model.
///
/// The model owns the Hamiltonian and the jump operators, the validated time
/// step and the jump scheme. It is cheap to clone: a batch of independent
/// trajectories can share one model by cloning it per worker and calling
/// [`TrajectorySampler::set_initial_state`] between runs.
#[derive(Debug, Clone)]
pub struct LindbladModel {
    hamiltonian: DMatrix<C>,
    jumps: Vec<DMatrix<C>>,
    dissipator: DMatrix<C>,
    jump_rate_bound: f64,
    time_step: f64,
    scheme: JumpScheme,
}

impl LindbladModel {
    /// Validate a model.
    ///
    /// `time_step` must be finite and positive, and
    /// `time_step * ‖Σ_k L_k†L_k‖ ≤ 0.5`.
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] when the Hamiltonian is not a
    /// finite Hermitian square matrix, a jump operator has the wrong shape or
    /// non-finite entries, the time step is not positive and finite, or the
    /// per-step jump probability exceeds the validated bound.
    pub fn new(
        hamiltonian: DMatrix<C>,
        jump_operators: Vec<DMatrix<C>>,
        time_step: f64,
    ) -> Result<Self, SteadyError> {
        let dimension = square_dimension(&hamiltonian, "hamiltonian")?;
        check_finite(&hamiltonian, "hamiltonian")?;
        check_hermitian(&hamiltonian)?;
        let mut dissipator = DMatrix::zeros(dimension, dimension);
        for (channel, operator) in jump_operators.iter().enumerate() {
            if square_dimension(operator, "jump_operator")? != dimension {
                return Err(SteadyError::parameter(
                    "jump_operator",
                    format!("channel {channel} has the wrong dimension"),
                ));
            }
            check_finite(operator, "jump_operator")?;
            let adjoint = operator.adjoint();
            dissipator += &adjoint * operator;
        }
        if !time_step.is_finite() || time_step <= 0.0 {
            return Err(SteadyError::parameter(
                "time_step",
                "must be finite and positive",
            ));
        }
        let jump_rate_bound = spectral_norm(&dissipator);
        if time_step * jump_rate_bound > MAX_JUMP_PROBABILITY {
            return Err(SteadyError::parameter(
                "time_step",
                format!(
                    "time_step * ||sum_k L_k^dag L_k|| = {} exceeds {MAX_JUMP_PROBABILITY}",
                    time_step * jump_rate_bound
                ),
            ));
        }
        Ok(Self {
            hamiltonian,
            jumps: jump_operators,
            dissipator,
            jump_rate_bound,
            time_step,
            scheme: JumpScheme::Midpoint,
        })
    }

    /// Override the jump-placement scheme.
    #[must_use]
    pub fn with_scheme(mut self, scheme: JumpScheme) -> Self {
        self.scheme = scheme;
        self
    }

    /// Hilbert-space dimension `n`.
    pub fn dimension(&self) -> usize {
        self.hamiltonian.nrows()
    }

    /// Time step `dt`.
    pub fn time_step(&self) -> f64 {
        self.time_step
    }

    /// Jump-placement scheme.
    pub fn scheme(&self) -> JumpScheme {
        self.scheme
    }

    /// Hamiltonian `H`.
    pub fn hamiltonian(&self) -> &DMatrix<C> {
        &self.hamiltonian
    }

    /// Jump operators `L_k`.
    pub fn jump_operators(&self) -> &[DMatrix<C>] {
        &self.jumps
    }

    /// Upper bound `‖Σ_k L_k†L_k‖` used by the time-step validation.
    pub fn jump_rate_bound(&self) -> f64 {
        self.jump_rate_bound
    }
}

/// Quantum-jump trajectory sampler.
#[derive(Debug, Clone)]
pub struct TrajectorySampler {
    model: LindbladModel,
    state: DVector<C>,
    dimension: usize,
    time_step: f64,
    scheme: JumpScheme,
    /// `exp(-i H_eff dt)` (end-of-step scheme only), column-major.
    full_step: Vec<C>,
    /// `exp(-i H_eff dt/2)` (midpoint scheme only), column-major.
    half_step: Vec<C>,
    scratch_a: Vec<C>,
    scratch_b: Vec<C>,
    channel_weights: Vec<f64>,
    steps: u64,
    jump_count: u64,
    channel_counts: Vec<u64>,
}

impl TrajectorySampler {
    /// Start from the first basis state `|0⟩`.
    ///
    /// Use [`Self::with_initial_state`] for any other starting state.
    ///
    /// # Errors
    ///
    /// Propagates the model validation and the initial-state checks.
    pub fn new(model: LindbladModel) -> Result<Self, SteadyError> {
        let mut state = DVector::zeros(model.dimension());
        state[0] = C::new(1.0, 0.0);
        Self::with_initial_state(model, &state)
    }

    /// Build a sampler from an arbitrary (nonzero) pure state.
    ///
    /// The state is normalized before use; it must have one amplitude per
    /// basis state and finite entries.
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] when the state length does
    /// not match the model dimension, an amplitude is not finite, or the norm
    /// vanishes.
    pub fn with_initial_state(
        model: LindbladModel,
        initial_state: &DVector<C>,
    ) -> Result<Self, SteadyError> {
        let dimension = model.dimension();
        if initial_state.len() != dimension {
            return Err(SteadyError::parameter(
                "initial_state",
                format!(
                    "expected {dimension} amplitudes, got {}",
                    initial_state.len()
                ),
            ));
        }
        check_state(initial_state)?;
        let scheme = model.scheme;
        let mut generator = model.hamiltonian.clone();
        generator *= C::new(0.0, -1.0);
        let mut dissipative = model.dissipator.clone();
        dissipative *= C::new(-0.5, 0.0);
        generator += dissipative;
        let (full_step, half_step) = match scheme {
            JumpScheme::EndOfStep => {
                let mut scaled = generator;
                scaled *= C::new(model.time_step, 0.0);
                (scaled.exp().as_slice().to_vec(), Vec::new())
            }
            JumpScheme::Midpoint => {
                let mut scaled = generator;
                scaled *= C::new(0.5 * model.time_step, 0.0);
                (Vec::new(), scaled.exp().as_slice().to_vec())
            }
        };
        let mut state = DVector::zeros(dimension);
        state
            .as_mut_slice()
            .copy_from_slice(initial_state.as_slice());
        let inverse = 1.0 / squared_norm(initial_state.as_slice()).sqrt();
        state *= C::new(inverse, 0.0);
        let time_step = model.time_step;
        Ok(Self {
            channel_weights: vec![0.0; model.jumps.len()],
            channel_counts: vec![0; model.jumps.len()],
            scratch_a: vec![C::new(0.0, 0.0); dimension],
            scratch_b: vec![C::new(0.0, 0.0); dimension],
            model,
            state,
            dimension,
            time_step,
            scheme,
            full_step,
            half_step,
            steps: 0,
            jump_count: 0,
        })
    }

    /// Reset the state (normalized) and all counters.
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] when the state length does
    /// not match the model dimension, an amplitude is not finite, or the norm
    /// vanishes.
    pub fn set_initial_state(&mut self, state: &DVector<C>) -> Result<(), SteadyError> {
        if state.len() != self.dimension {
            return Err(SteadyError::parameter(
                "initial_state",
                format!(
                    "expected {} amplitudes, got {}",
                    self.dimension,
                    state.len()
                ),
            ));
        }
        check_state(state)?;
        self.state.as_mut_slice().copy_from_slice(state.as_slice());
        let inverse = 1.0 / squared_norm(state.as_slice()).sqrt();
        self.state *= C::new(inverse, 0.0);
        self.steps = 0;
        self.jump_count = 0;
        self.channel_counts.fill(0);
        Ok(())
    }

    /// Model parameters.
    pub fn model(&self) -> &LindbladModel {
        &self.model
    }

    /// Current normalized state.
    pub fn state(&self) -> &DVector<C> {
        &self.state
    }

    /// Hilbert-space dimension.
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Time step `dt`.
    pub fn time_step(&self) -> f64 {
        self.time_step
    }

    /// Jump placement scheme.
    pub fn scheme(&self) -> JumpScheme {
        self.scheme
    }

    /// Current state norm (1 up to roundoff).
    pub fn norm(&self) -> f64 {
        squared_norm(self.state.as_slice()).sqrt()
    }

    /// Elapsed trajectory time `steps * dt`.
    pub fn time(&self) -> f64 {
        self.steps as f64 * self.time_step
    }

    /// Total steps taken since the last reset.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Jumps applied since the last reset.
    pub fn jumps(&self) -> u64 {
        self.jump_count
    }

    /// Per-channel jump counts since the last reset.
    pub fn channel_counts(&self) -> &[u64] {
        &self.channel_counts
    }

    /// Advance one stochastic time step.
    pub fn step(&mut self, rng: &mut impl Rng) {
        match self.scheme {
            JumpScheme::EndOfStep => self.end_of_step(rng),
            JumpScheme::Midpoint => self.midpoint_step(rng),
        }
        self.steps += 1;
    }

    /// Advance `steps` stochastic time steps.
    pub fn evolve(&mut self, steps: usize, rng: &mut impl Rng) {
        for _ in 0..steps {
            self.step(rng);
        }
    }

    /// Apply the deterministic no-jump propagator `exp(-i H_eff dt)` `steps`
    /// times, renormalizing after every application.
    ///
    /// This is the deterministic part of the unravelling. It is the exact
    /// unitary evolution when no jump channel is active (`K = 0`); with
    /// dissipative channels it is the conditional "no jump at all" branch and
    /// is not trace preserving without the renormalization, which is applied
    /// here.
    pub fn free_evolution(&mut self, steps: usize) {
        for _ in 0..steps {
            match self.scheme {
                JumpScheme::EndOfStep => {
                    multiply_into(
                        &self.full_step,
                        self.state.as_slice(),
                        self.dimension,
                        &mut self.scratch_a,
                    );
                    renormalize_into(&self.scratch_a, self.state.as_mut_slice());
                }
                JumpScheme::Midpoint => {
                    multiply_into(
                        &self.half_step,
                        self.state.as_slice(),
                        self.dimension,
                        &mut self.scratch_a,
                    );
                    multiply_into(
                        &self.half_step,
                        &self.scratch_a,
                        self.dimension,
                        &mut self.scratch_b,
                    );
                    renormalize_into(&self.scratch_b, self.state.as_mut_slice());
                }
            }
            self.steps += 1;
        }
    }

    /// `⟨ψ|O|ψ⟩` for a Hermitian operator `O` (its real part is returned).
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] when `operator` does not have
    /// the model dimension.
    pub fn expectation(&self, operator: &DMatrix<C>) -> Result<f64, SteadyError> {
        if operator.nrows() != self.dimension || operator.ncols() != self.dimension {
            return Err(SteadyError::parameter(
                "operator",
                format!(
                    "expected a {} x {} operator, got {} x {}",
                    self.dimension,
                    self.dimension,
                    operator.nrows(),
                    operator.ncols()
                ),
            ));
        }
        let mut value = C::new(0.0, 0.0);
        for (row, amplitude) in self.state.iter().enumerate() {
            if amplitude.norm_sqr() == 0.0 {
                continue;
            }
            for (column, other) in self.state.iter().enumerate() {
                value += amplitude.conj() * operator[(row, column)] * other;
            }
        }
        Ok(value.re)
    }

    /// `⟨ψ|O|ψ⟩` for an operator diagonal in the computational basis.
    ///
    /// `diagonal[i]` is the eigenvalue on basis state `i`. This is the cheap
    /// path for density-type observables such as `n_i` and `n_i n_j`, which
    /// are diagonal for the fermionic chain of the integration tests.
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] when `diagonal` does not have
    /// the model dimension.
    pub fn diagonal_expectation(&self, diagonal: &[f64]) -> Result<f64, SteadyError> {
        if diagonal.len() != self.dimension {
            return Err(SteadyError::parameter(
                "diagonal",
                format!(
                    "expected {} entries, got {}",
                    self.dimension,
                    diagonal.len()
                ),
            ));
        }
        Ok(self
            .state
            .iter()
            .zip(diagonal)
            .map(|(amplitude, &value)| value * amplitude.norm_sqr())
            .sum())
    }

    /// Trajectory density matrix `|ψ⟩⟨ψ|`.
    pub fn density_matrix(&self) -> DMatrix<C> {
        self.state.clone() * self.state.adjoint()
    }

    /// Entanglement entropy across the bipartition `n_A | n_B` (site 0 is the
    /// most significant bit, `dimension = 2^{n_A + n_B}`).
    ///
    /// See [`bipartite_entropy`].
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] when the dimension is not a
    /// power of two or `sites_a` exceeds the number of sites.
    pub fn bipartite_entropy(&self, sites_a: u32) -> Result<f64, SteadyError> {
        bipartite_entropy(&self.state, sites_a)
    }

    fn end_of_step(&mut self, rng: &mut impl Rng) {
        multiply_into(
            &self.full_step,
            self.state.as_slice(),
            self.dimension,
            &mut self.scratch_a,
        );
        let survival = squared_norm(&self.scratch_a);
        if rng.random::<f64>() < survival {
            normalize_into(&self.scratch_a, self.state.as_mut_slice());
        } else {
            self.jump_at_end(rng);
        }
    }

    fn midpoint_step(&mut self, rng: &mut impl Rng) {
        multiply_into(
            &self.half_step,
            self.state.as_slice(),
            self.dimension,
            &mut self.scratch_a,
        );
        multiply_into(
            &self.half_step,
            &self.scratch_a,
            self.dimension,
            &mut self.scratch_b,
        );
        let survival = squared_norm(&self.scratch_b);
        if rng.random::<f64>() < survival {
            normalize_into(&self.scratch_b, self.state.as_mut_slice());
        } else {
            self.jump_at_midpoint(rng);
        }
    }

    /// Jump branch of [`JumpScheme::EndOfStep`]: the carrier is the
    /// end-of-step state in `scratch_a`.
    fn jump_at_end(&mut self, rng: &mut impl Rng) {
        let dimension = self.dimension;
        let mut total = 0.0;
        for (channel, operator) in self.model.jumps.iter().enumerate() {
            multiply_into(
                operator.as_slice(),
                &self.scratch_a,
                dimension,
                &mut self.scratch_b,
            );
            let weight = squared_norm(&self.scratch_b);
            self.channel_weights[channel] = weight;
            total += weight;
        }
        if total <= 0.0 {
            renormalize_into(&self.scratch_a, self.state.as_mut_slice());
            return;
        }
        let channel = select_channel(&self.channel_weights, rng.random::<f64>() * total);
        multiply_into(
            self.model.jumps[channel].as_slice(),
            &self.scratch_a,
            dimension,
            &mut self.scratch_b,
        );
        renormalize_into(&self.scratch_b, self.state.as_mut_slice());
        self.channel_counts[channel] += 1;
        self.jump_count += 1;
    }

    /// Jump branch of [`JumpScheme::Midpoint`]: the carrier is the midpoint
    /// state in `scratch_a`; the remaining half step is applied after the
    /// jump.
    fn jump_at_midpoint(&mut self, rng: &mut impl Rng) {
        let dimension = self.dimension;
        let mut total = 0.0;
        for (channel, operator) in self.model.jumps.iter().enumerate() {
            multiply_into(
                operator.as_slice(),
                &self.scratch_a,
                dimension,
                &mut self.scratch_b,
            );
            let weight = squared_norm(&self.scratch_b);
            self.channel_weights[channel] = weight;
            total += weight;
        }
        if total <= 0.0 {
            multiply_into(
                &self.half_step,
                &self.scratch_a,
                dimension,
                &mut self.scratch_b,
            );
            renormalize_into(&self.scratch_b, self.state.as_mut_slice());
            return;
        }
        let channel = select_channel(&self.channel_weights, rng.random::<f64>() * total);
        multiply_into(
            self.model.jumps[channel].as_slice(),
            &self.scratch_a,
            dimension,
            &mut self.scratch_b,
        );
        multiply_into(
            &self.half_step,
            &self.scratch_b,
            dimension,
            &mut self.scratch_a,
        );
        if squared_norm(&self.scratch_a) > NORM_FLOOR {
            normalize_into(&self.scratch_a, self.state.as_mut_slice());
        } else {
            renormalize_into(&self.scratch_b, self.state.as_mut_slice());
        }
        self.channel_counts[channel] += 1;
        self.jump_count += 1;
    }
}

/// Von Neumann entropy `-tr ρ ln ρ` (natural log) of a density matrix.
///
/// The entropy is computed from the singular values of `ρ` (the eigenvalues
/// for a Hermitian positive semi-definite matrix) and normalized by their
/// sum, so a small trace drift does not bias the result. Returns `0` for an
/// empty or zero matrix.
pub fn von_neumann_entropy(density_matrix: &DMatrix<C>) -> f64 {
    if density_matrix.is_empty() {
        return 0.0;
    }
    let singular_values = density_matrix.clone().svd(false, false).singular_values;
    entropy_from_singular_values(singular_values.as_slice())
}

/// Purity `tr ρ²` of a density matrix (real part).
pub fn purity(density_matrix: &DMatrix<C>) -> f64 {
    if density_matrix.is_empty() {
        return 0.0;
    }
    (density_matrix * density_matrix).trace().re
}

/// Entanglement entropy of a pure state across the bipartition
/// `n_A | n_B`.
///
/// The state amplitudes are read as a tensor of shape
/// `(2^{sites_a}, 2^{sites_b})` with site 0 the most significant bit, i.e.
/// `dimension` must equal `2^{sites_a + sites_b}`. The entropy is the von
/// Neumann entropy of subsystem A, `S = -Σ_i s_i² ln s_i²`, where `s_i` are
/// the Schmidt coefficients (singular values of the coefficient matrix).
///
/// # Errors
///
/// Returns [`SteadyError::InvalidParameter`] when the state dimension is not a
/// power of two, when `sites_a` is larger than the number of sites, or when
/// the state is empty.
pub fn bipartite_entropy(state: &DVector<C>, sites_a: u32) -> Result<f64, SteadyError> {
    let dimension = state.len();
    if dimension == 0 || !dimension.is_power_of_two() {
        return Err(SteadyError::parameter(
            "state",
            format!("dimension {dimension} is not a power of two"),
        ));
    }
    let total_sites = dimension.trailing_zeros();
    if sites_a > total_sites {
        return Err(SteadyError::parameter(
            "sites_a",
            format!("sites_a = {sites_a} exceeds the {total_sites} sites"),
        ));
    }
    let dimension_a = 1usize << sites_a;
    let dimension_b = dimension / dimension_a;
    let mut coefficients = DMatrix::zeros(dimension_a, dimension_b);
    for (mut row, block) in coefficients
        .row_iter_mut()
        .zip(state.as_slice().chunks_exact(dimension_b))
    {
        for (entry, &amplitude) in row.iter_mut().zip(block) {
            *entry = amplitude;
        }
    }
    let singular_values = coefficients.svd(false, false).singular_values;
    Ok(entropy_from_singular_values(singular_values.as_slice()))
}

/// Apply a dense column-major `dimension × dimension` matrix to a vector.
fn multiply_into(matrix: &[C], vector: &[C], dimension: usize, output: &mut [C]) {
    for entry in output.iter_mut() {
        *entry = C::new(0.0, 0.0);
    }
    for (column, &amplitude) in vector.iter().enumerate() {
        if amplitude.norm_sqr() == 0.0 {
            continue;
        }
        let start = column * dimension;
        let entries = &matrix[start..start + dimension];
        for (entry, &matrix_entry) in output.iter_mut().zip(entries) {
            *entry += matrix_entry * amplitude;
        }
    }
}

fn squared_norm(vector: &[C]) -> f64 {
    vector.iter().map(|value| value.norm_sqr()).sum()
}

fn normalize_into(source: &[C], target: &mut [C]) {
    renormalize_into(source, target);
}

fn renormalize_into(source: &[C], target: &mut [C]) {
    let norm_squared = squared_norm(source);
    if norm_squared > NORM_FLOOR {
        let inverse = 1.0 / norm_squared.sqrt();
        for (target, &value) in target.iter_mut().zip(source) {
            *target = value * C::new(inverse, 0.0);
        }
    }
}

fn entropy_from_singular_values(singular_values: &[f64]) -> f64 {
    let total: f64 = singular_values.iter().map(|value| value * value).sum();
    if !total.is_finite() || total <= 0.0 {
        return 0.0;
    }
    let mut entropy = 0.0;
    for value in singular_values {
        let probability = value * value / total;
        if probability > 0.0 {
            entropy -= probability * probability.ln();
        }
    }
    entropy
}

fn select_channel(weights: &[f64], mut threshold: f64) -> usize {
    let mut fallback = 0;
    for (channel, &weight) in weights.iter().enumerate() {
        if weight > 0.0 {
            fallback = channel;
        }
        if threshold < weight {
            return channel;
        }
        threshold -= weight;
    }
    fallback
}

fn square_dimension(matrix: &DMatrix<C>, field: &'static str) -> Result<usize, SteadyError> {
    if matrix.nrows() != matrix.ncols() {
        return Err(SteadyError::parameter(
            field,
            format!(
                "must be square, got {} x {}",
                matrix.nrows(),
                matrix.ncols()
            ),
        ));
    }
    if matrix.nrows() == 0 {
        return Err(SteadyError::parameter(field, "must not be empty"));
    }
    Ok(matrix.nrows())
}

fn check_finite(matrix: &DMatrix<C>, field: &'static str) -> Result<(), SteadyError> {
    if matrix
        .iter()
        .any(|value| !value.re.is_finite() || !value.im.is_finite())
    {
        return Err(SteadyError::parameter(field, "entries must be finite"));
    }
    Ok(())
}

fn check_hermitian(matrix: &DMatrix<C>) -> Result<(), SteadyError> {
    let mut deviation: f64 = 0.0;
    let mut scale: f64 = 1.0;
    for row in 0..matrix.nrows() {
        for column in 0..matrix.ncols() {
            deviation =
                deviation.max((matrix[(row, column)] - matrix[(column, row)].conj()).norm());
            scale += matrix[(row, column)].norm_sqr();
        }
    }
    if deviation > HERMITICITY_TOLERANCE * scale.sqrt() {
        return Err(SteadyError::parameter(
            "hamiltonian",
            format!("must be Hermitian; maximum deviation {deviation}"),
        ));
    }
    Ok(())
}

fn check_state(state: &DVector<C>) -> Result<(), SteadyError> {
    if state
        .iter()
        .any(|value| !value.re.is_finite() || !value.im.is_finite())
    {
        return Err(SteadyError::parameter(
            "initial_state",
            "amplitudes must be finite",
        ));
    }
    let norm = squared_norm(state.as_slice());
    if !norm.is_finite() || norm <= 0.0 {
        return Err(SteadyError::parameter(
            "initial_state",
            "must have a nonzero norm",
        ));
    }
    Ok(())
}

fn spectral_norm(matrix: &DMatrix<C>) -> f64 {
    matrix
        .clone()
        .svd(false, false)
        .singular_values
        .iter()
        .copied()
        .fold(0.0, f64::max)
}
