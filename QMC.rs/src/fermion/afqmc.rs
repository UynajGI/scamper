//! Auxiliary-field QMC for the Hubbard model: constrained path and CPMC.
//!
//! Walkers are Slater determinants propagated by Hubbard-Stratonovich (HS)
//! slice matrices of [`HubbardModel`]. A walker carries a weight, the overlap
//! with a non-interacting trial determinant drives the projection, and a
//! population-control step branches the walkers. Mixed estimators use
//! the mixed one-body density matrix `G = O (T^dag O)^-1 T^dag`; two-body
//! operators are factorized with Wick's theorem on `G`.
//!
//! # Population control
//!
//! Every sweep ends with a population-control step. [`PopulationControl::Resample`],
//! the default and the frozen one, is fixed-`N` systematic resampling: each
//! survivor carries unit weight and the measurements are the weighted average
//! `sum w A / sum w` of Kim 2018, Sec. 6.1 (Eq. 21), which is the mixed
//! estimator the tests pin. [`PopulationControl::Comb`] instead draws
//! `M_i = INT(N p_i + xi_i)` integer copies per walker with renormalised
//! weights, so the multiplicity is the measure and the population fluctuates.
//! Kim 2018 warns that either scheme can introduce a population-control bias
//! for small populations, which is what the `population_control_*` tests check
//! at fixed seed: the two schemes must agree on the mixed estimator within
//! their statistical error, and their residual shifts are reported rather than
//! hidden.
//!
//! [`Constraint`] selects the HS channel and therefore the constraint.
//!
//! # Constrained path ([`Constraint::Path`])
//!
//! The Hirsch spin-channel decomposition with a real field per site,
//!
//! ```text
//! exp(-dt U (n_up-1/2)(n_down-1/2))
//!   = 1/2 exp(-dt U/4) sum_{s=+-1} exp(lambda s (n_up-n_down)),
//! cosh(lambda) = exp(dt U/2),
//! ```
//!
//! gives real slice matrices and a sign problem. A move that flips the sign of
//! `O = <psi_T|phi>` is rejected, so every weight stays positive. This variant
//! is frozen: the arithmetic, the random-number consumption, and the resampling
//! are the pre-CPMC ones, and `tests/fermion/afqmc.rs` pins the resulting bits.
//! [`AfqmcSampler::with_absorbing_path`] selects the zero-weight trial-overlap
//! boundary described by Zhang, Carlson and Gubernatis (1997) and in
//! Gubernatis, Kawashima and Werner (2016), §11.3. It uses QR for the Slater
//! orbitals during forward and backward propagation.
//!
//! # Constrained phase ([`Constraint::Phase`], CPMC / phaseless)
//!
//! The charge-channel decomposition uses a complex field per site. Because
//! `n in {0,1,2}` gives `U (n_up-1/2)(n_down-1/2) = (U/2)(n-1)^2 - U/4`,
//!
//! ```text
//! exp(-dt (U/2)(n_j-1)^2)
//!   = 1/sqrt(2 pi) int dphi_j exp(-phi_j^2/2) exp(i gamma phi_j (n_j-1)),
//! gamma = sqrt(dt U),
//! ```
//!
//! which is the Gaussian characteristic function with `t = sqrt(dt U) (n_j-1)`.
//! The `-1` contributes the c-number `exp(-i gamma sum_j phi_j)`: a modulus-one
//! factor on the whole configuration weight. The default constraint takes
//! the cosine of the determinant ratio alone. This is a gauge-dependent
//! approximation. For [`AfqmcSampler::with_released_phase`] the site average
//! of the field integrates out at fixed particle number. Its scalar factor
//! cancels in normalized estimates and all relative phases are retained.
//!
//! Both spin sectors then see the same diagonal phase between the half-hops
//! `H = exp(-dt K/2)`, so one slice is
//!
//! ```text
//! B(phi) = H diag(exp(i gamma phi_j)) H,
//! O(phi) = det(T^dag B(phi) Phi),
//! ```
//!
//! which is complex: this is the phase problem of the charge channel. The
//! configuration weight is `exp(-|phi|^2/2) O(phi)`, and CPMC replaces the
//! complex ratio by a positive one,
//!
//! ```text
//! R = prior(phi)/proposal(phi) * O_new/O_old,
//! w <- w max(0, Re R),      dtheta = arg R,
//! ```
//!
//! The field proposal is a Gaussian approximation to the prior times the
//! overlap modulus. The actual step multiplies the new/old determinant ratio
//! by the normalized prior density divided by the proposal density. With
//! `A = T^dag H`, `Psi = H Phi`, `M = A Psi` and `X = Psi M^-1 A`, the
//! derivatives for each spin at `phi = 0` are
//!
//! ```text
//! d ln O / d phi_j      = i gamma X_jj,
//! d^2 ln O / d phi_k d phi_j = gamma^2 X_jk X_kj - delta_jk gamma^2 X_jj,
//! ```
//!
//! and are exposed as `log_overlap_gradient` / `log_overlap_curvature`, with a
//! finite-difference test. The proposal floors the eigenvalues of
//! `P = I - Re Hess` at 1/4 and uses covariance `P^-1` and mean
//! `P^-1 Re grad`. At the `phi = 0` fixed point of a real trial determinant with the
//! scalar gauge of the phase fixing, `X` is *real*, so the gradient vanishes
//! there; away from it a slice multiplies each site by its own phase, the
//! walker is no longer a real matrix times a scalar, and the gradient is
//! generically non-zero.
//!
//! After every accepted step the walker is gauge-fixed,
//!
//! ```text
//! Phi <- exp(-i arg O(phi) / (N_up + N_down)) Phi,
//! ```
//!
//! which re-phases both spin determinants by the same scalar. Every mixed
//! estimator of that walker is a ratio of overlaps, so it is invariant, while
//! the walker's own overlap becomes real and positive. Without this the
//! accumulated phase would random-walk and `dtheta` would be meaningless.
//!
//! # Determinant scale
//!
//! Both channels propagate a bare Slater determinant whose entries grow like
//! `exp(-tau E_kin)`, so `det(T^dag Phi)` reaches `f64` overflow after a
//! projection length of order `ln(f64::MAX) / (N |E|)`. Past that point the
//! overlap ratio is `inf / inf`, i.e. the move looks like a sign flip and gets
//! rejected: a silent, mode-dependent cap on `tau` that has nothing to do with
//! physics. Multi-orbital Phase walkers use thin QR after weighting and on
//! the replayed bra to prevent loss of rank. Scalar rescaling alone cannot
//! preserve subdominant directions. Legacy Path walkers use a power of two (so the
//! division is exact) whenever the largest entry leaves `1e-30..1e30`. Every
//! mixed estimator and the weight ratio `O_new / O_old` are scale invariant,
//! and the rescaling happens *after* the ratio is formed, so this changes
//! rounding only. In the range where the bare determinant is representable the
//! [`Constraint::Path`] bit pattern is untouched, which the regression test
//! pins.
//!
//! # Falsifiable diagnostics
//!
//! [`AfqmcSampler::mean_cos_phase`] is `<cos dtheta>` per importance-sampled
//! step and [`AfqmcSampler::mean_effective_samples`] is `(sum w)^2 / sum w^2`
//! measured just before resampling. Both can be high in the presence of a
//! large constraint bias. In released mode the step cosine omits the uniform
//! field. Check [`AfqmcSampler::released_phase_signal`] across replicas for
//! cancellation of the cumulative phase in the measurement denominator.
//!
//! # Relation to `fermion/projector.rs`
//!
//! [`crate::fermion::ProjectorQmc`] sums the same auxiliary-field space exactly,
//! which is a deterministic reference but limited to a small system and a short
//! projection time. This module samples that space with walkers and is the only
//! one of the two that scales; the price is the constraint, whose bias is
//! exactly what the diagnostics above quantify.

use std::sync::Arc;

use carlo_rs::compute::{ComputeContext, ComputeError};
use nalgebra::{Complex, DMatrix, SymmetricEigen};
use rand::{Rng, RngExt};

use crate::fermion::hubbard::HubbardModel;

mod compute;
mod growth;
mod mc;
mod paired;
#[cfg(test)]
mod phase_checks;
mod phase_projection;
pub use growth::GrowthEstimate;
pub use mc::AfqmcWindows;
pub use paired::PairedEstimate;
pub use phase_projection::{PhaseProjection, PhaseProjectionError};

/// Complex scalar of the phase-mode walkers.
type C = Complex<f64>;

pub use crate::analysis::weights::Constraint;

/// Population-control scheme applied at the end of every sweep.
///
/// [`PopulationControl::Resample`] is the frozen scheme: a fixed number of
/// walkers, systematic resampling proportional to the importance weight, and
/// unit weight carried into the next sweep. [`PopulationControl::Comb`] is the
/// integer-weight branching rule of Kim 2018, Sec. 6.1 (`M_i = INT(w_i + xi_i)`,
/// "The weights of these `M_i` walkers are renormalized"); it keeps the
/// population near its nominal size in expectation while letting it fluctuate.
/// Kim 2018 warns that either scheme can carry a population-control bias that
/// has to be checked for small populations, so the comb scheme is opt-in and
/// the tests compare the two at fixed seed and parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PopulationControl {
    /// Fixed population systematic resampling (frozen default).
    #[default]
    Resample,
    /// Integer-weight comb resampling with a fluctuating population.
    Comb,
}

/// Weighted mixed estimators of one sampler state.
#[derive(Debug, Clone, PartialEq)]
pub struct AfqmcObservables {
    /// Mixed ground-state energy (total, not per site).
    pub energy: f64,
    /// Total density per site.
    pub density: f64,
    /// Double occupancy per site.
    pub double_occupancy: f64,
    /// `<n_left n_right>` for each requested pair, in the requested order.
    pub correlations: Vec<f64>,
    /// `<cos dtheta>` over the steps accumulated so far (`NaN` for
    /// [`Constraint::Path`]).
    pub cos_phase: f64,
    /// Instantaneous `(sum w)^2 / sum w^2`.
    pub effective_samples: f64,
}

/// Paired mixed and back-propagated estimates of one walker population.
///
/// Both are evaluated on the same walkers and weights, so the difference is
/// purely the estimator: `mixed` contracts the trial determinant against each
/// final walker, `back_propagated` first carries the trial bra through the
/// recorded fields back to the ancestor the block started from.
#[derive(Debug, Clone, PartialEq)]
pub struct AfqmcBackPropagated {
    /// Mixed estimator of the final walkers.
    pub mixed: AfqmcObservables,
    /// Back-propagated (pure) estimator of the same walkers.
    pub back_propagated: AfqmcObservables,
}

/// A block starts with one right determinant per walker. Branching shares
/// that determinant and the recorded fields with every surviving child.
#[derive(Debug, Clone)]
struct BackPath<T, F> {
    right: Arc<(DMatrix<T>, DMatrix<T>)>,
    fields: Vec<Arc<[F]>>,
    log_norm: f64,
}

impl<T: nalgebra::Scalar, F> BackPath<T, F> {
    fn start(up: &DMatrix<T>, down: &DMatrix<T>) -> Self {
        Self {
            right: Arc::new((up.clone(), down.clone())),
            fields: Vec::new(),
            log_norm: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
struct Walker {
    up: DMatrix<f64>,
    down: DMatrix<f64>,
    weight: f64,
    back_path: Option<BackPath<f64, i8>>,
}

/// Shared read-only inputs to an ordinary real path step.
struct PathStep<'a> {
    model: &'a HubbardModel,
    trial_up: &'a DMatrix<f64>,
    trial_down: &'a DMatrix<f64>,
    absorbing_path: bool,
    free_projection: bool,
}

impl PathStep<'_> {
    /// Return whether the move was accepted. No RNG or population operations here.
    fn advance(&self, walker: &mut Walker, fields: &[i8]) -> bool {
        let up_slice = slice_matrix(self.model, 1.0, fields);
        let down_slice = slice_matrix(self.model, -1.0, fields);
        let new_up = &up_slice * &walker.up;
        let new_down = &down_slice * &walker.down;
        let ratio = self.accepted_ratio(walker, &new_up, &new_down);
        let (up, down) = if self.absorbing_path && ratio.is_some() {
            // nalgebra uses a nonnegative diagonal in R. The determinant
            // factor is already in the overlap ratio, and Q keeps its sign.
            (new_up.qr().q(), new_down.qr().q())
        } else {
            (new_up, new_down)
        };
        self.commit(walker, fields, ratio, up, down)
    }

    fn accepted_ratio(
        &self,
        walker: &Walker,
        new_up: &DMatrix<f64>,
        new_down: &DMatrix<f64>,
    ) -> Option<f64> {
        let old_overlap =
            overlap(self.trial_up, &walker.up) * overlap(self.trial_down, &walker.down);
        let new_overlap = overlap(self.trial_up, new_up) * overlap(self.trial_down, new_down);
        let ratio = new_overlap / old_overlap;
        let rejected = if self.absorbing_path {
            !ratio.is_finite() || ratio == 0.0 || (!self.free_projection && ratio < 0.0)
        } else if self.free_projection {
            !new_overlap.is_finite() || new_overlap == 0.0 || old_overlap == 0.0
        } else {
            let product = new_overlap * old_overlap;
            !product.is_finite() || product <= 0.0
        };
        (!rejected).then_some(ratio)
    }

    fn commit(
        &self,
        walker: &mut Walker,
        fields: &[i8],
        ratio: Option<f64>,
        up: DMatrix<f64>,
        down: DMatrix<f64>,
    ) -> bool {
        let Some(ratio) = ratio else {
            if self.absorbing_path {
                walker.weight = 0.0;
            }
            return false;
        };
        walker.weight *= ratio;
        if let Some(path) = &mut walker.back_path {
            path.fields.push(fields.into());
        }
        walker.up = up;
        walker.down = down;
        if !self.absorbing_path {
            renormalise(&mut walker.up, &mut walker.down);
        }
        true
    }
}

fn sample_path_fields(rng: &mut impl Rng, count: usize) -> Vec<i8> {
    (0..count)
        .map(|_| if rng.random::<bool>() { 1 } else { -1 })
        .collect()
}

#[derive(Debug, Clone)]
struct PhaseWalker {
    up: DMatrix<C>,
    down: DMatrix<C>,
    weight: f64,
    phase: C,
    back_path: Option<BackPath<C, f64>>,
}

enum PhaseUpdate {
    Reject(Option<f64>),
    Advance {
        up: DMatrix<C>,
        down: DMatrix<C>,
        weight: f64,
        phase: C,
        fields: Vec<f64>,
        cosine: Option<f64>,
    },
}

fn norm_fields(sites: usize, rng: &mut impl Rng) -> Vec<f64> {
    let mut fields: Vec<_> = (0..sites).map(|_| gaussian(rng)).collect();
    let mean = fields.iter().sum::<f64>() / sites as f64;
    for value in &mut fields {
        *value -= mean;
    }
    fields
}

/// Auxiliary-field QMC sampler for the Hubbard model.
#[derive(Debug, Clone)]
pub struct AfqmcSampler {
    model: HubbardModel,
    staggered_field: Option<f64>,
    trial_up: DMatrix<f64>,
    trial_down: DMatrix<f64>,
    kinetic: DMatrix<f64>,
    constraint: Constraint,
    population_control: PopulationControl,
    /// Nominal walker count: the target of the comb scheme's branching.
    population_target: usize,
    /// `true` when the sign constraint is switched off: every finite move is
    /// accepted and the sign it carries stays in the walker weight.
    free_projection: bool,
    absorbing_path: bool,
    norm_guided: bool,
    walkers: Vec<Walker>,
    phase_walkers: Vec<PhaseWalker>,
    released_phase: bool,
    /// `exp(-dt K/2)` in complex arithmetic, for the charge-channel slice.
    half_hop: DMatrix<C>,
    /// `T^dag exp(-dt K/2)` per spin, `occupied x sites`, constant in time.
    adjoint_up: DMatrix<C>,
    adjoint_down: DMatrix<C>,
    occupied_up: usize,
    occupied_down: usize,
    /// Charge-channel coupling `sqrt(dt U)`.
    gamma: f64,
    cos_phase_sum: f64,
    cos_phase_steps: u64,
    effective_sum: f64,
    effective_count: u64,
    path_attempts: u64,
    path_rejections: u64,
}

impl AfqmcSampler {
    /// Build a constrained-path sampler with `walkers` copies of the
    /// non-interacting half-filled trial determinant.
    ///
    /// Only the model's `delta_tau` is used for projection.
    pub fn new(model: HubbardModel, walkers: usize) -> Result<Self, String> {
        let occupied = model.site_count() / 2;
        Self::with_filling(model, walkers, Constraint::Path, occupied, occupied)
    }

    /// Build a sampler with an explicit constraint at half filling.
    pub fn with_constraint(
        model: HubbardModel,
        walkers: usize,
        constraint: Constraint,
    ) -> Result<Self, String> {
        let occupied = model.site_count() / 2;
        Self::with_filling(model, walkers, constraint, occupied, occupied)
    }

    /// Build a sampler with an explicit constraint and spin-resolved filling.
    ///
    /// `occupied_up` / `occupied_down` count the occupied trial orbitals per
    /// spin. They select the particle number of the trial determinant and the
    /// divisor of the phase gauge fixing.
    pub fn with_filling(
        model: HubbardModel,
        walkers: usize,
        constraint: Constraint,
        occupied_up: usize,
        occupied_down: usize,
    ) -> Result<Self, String> {
        Self::build(model, walkers, constraint, occupied_up, occupied_down, None)
    }

    /// Build a half-filled absorbing Hirsch sampler with a particle–hole-paired trial.
    ///
    /// `staggered_field` is a positive finite energy. The occupied spin orbitals
    /// are the lowest half of `K + staggered_field * S` and
    /// `K - staggered_field * S`, where `S` is the diagonal sublattice sign.
    /// The field affects only the trial determinant and initial walkers.
    /// On a bipartite graph at zero chemical potential the combined trial
    /// overlap along a real Hirsch path is nonnegative in exact arithmetic.
    ///
    /// # Errors
    ///
    /// Returns an error for a non-bipartite graph, nonzero chemical potential,
    /// an invalid field or population, or an unresolved half-filling trial gap.
    pub fn with_paired_staggered_trial(
        model: HubbardModel,
        walkers: usize,
        staggered_field: f64,
    ) -> Result<Self, String> {
        let occupied = model.site_count() / 2;
        Self::build(
            model,
            walkers,
            Constraint::Path,
            occupied,
            occupied,
            Some(staggered_field),
        )?
        .with_absorbing_path()
    }

    fn build(
        model: HubbardModel,
        walkers: usize,
        constraint: Constraint,
        occupied_up: usize,
        occupied_down: usize,
        staggered_field: Option<f64>,
    ) -> Result<Self, String> {
        let sites = model.site_count();
        if sites < 2 || !sites.is_multiple_of(2) {
            return Err("auxiliary-field QMC needs an even number of sites".into());
        }
        if walkers == 0 {
            return Err("the walker population must be positive".into());
        }
        if occupied_up == 0 || occupied_up > sites {
            return Err("the up-spin trial occupation must be in 1..=sites".into());
        }
        if occupied_down == 0 || occupied_down > sites {
            return Err("the down-spin trial occupation must be in 1..=sites".into());
        }
        let mut kinetic = DMatrix::<f64>::zeros(sites, sites);
        for edge in model.graph().edges() {
            kinetic[(edge.source, edge.target)] = -model.hopping();
            kinetic[(edge.target, edge.source)] = -model.hopping();
        }
        for site in 0..sites {
            kinetic[(site, site)] = -model.chemical_potential();
        }
        let (trial_up, trial_down) = if let Some(field) = staggered_field {
            paired_staggered_orbitals(&model, &kinetic, field)?
        } else {
            let basis = crate::capabilities::FreeFermionBasis::from_one_body(&kinetic)
                .map_err(|error| error.to_string())?;
            let orbital = |site: usize, column: usize| basis.amplitude(column, site);
            (
                DMatrix::from_fn(sites, occupied_up, orbital),
                DMatrix::from_fn(sites, occupied_down, orbital),
            )
        };
        let mut half_hop = DMatrix::<f64>::zeros(sites, sites);
        for row in 0..sites {
            for (column, value) in model.half_hop_column(row).into_iter().enumerate() {
                half_hop[(row, column)] = value;
            }
        }
        let as_complex = |matrix: &DMatrix<f64>| matrix.map(|value| C::new(value, 0.0));
        let half_hop = as_complex(&half_hop);
        let adjoint_up = as_complex(&trial_up).adjoint() * &half_hop;
        let adjoint_down = as_complex(&trial_down).adjoint() * &half_hop;
        let template = Walker {
            up: trial_up.clone(),
            down: trial_down.clone(),
            weight: 1.0,
            back_path: None,
        };
        let phase_template = PhaseWalker {
            phase: C::new(1.0, 0.0),
            up: as_complex(&trial_up),
            down: as_complex(&trial_down),
            weight: 1.0,
            back_path: None,
        };
        let population_target = walkers;
        let (walkers, phase_walkers) = match constraint {
            Constraint::Path => (vec![template; walkers], Vec::new()),
            Constraint::Phase => (Vec::new(), vec![phase_template; walkers]),
        };
        Ok(Self {
            gamma: (model.delta_tau() * model.interaction()).sqrt(),
            model,
            staggered_field,
            trial_up,
            trial_down,
            kinetic,
            constraint,
            population_control: PopulationControl::Resample,
            population_target,
            free_projection: false,
            absorbing_path: false,
            norm_guided: false,
            walkers,
            phase_walkers,
            released_phase: false,
            half_hop,
            adjoint_up,
            adjoint_down,
            occupied_up,
            occupied_down,
            cos_phase_sum: 0.0,
            cos_phase_steps: 0,
            effective_sum: 0.0,
            effective_count: 0,
            path_attempts: 0,
            path_rejections: 0,
        })
    }

    /// Model parameters.
    pub const fn model(&self) -> &HubbardModel {
        &self.model
    }

    /// Active constraint.
    pub const fn constraint(&self) -> Constraint {
        self.constraint
    }

    /// Start a charge-channel projection without the cosine constraint.
    /// Resample by modulus and carry each ancestor's cumulative phase. For a
    /// real Hamiltonian and trial, pairing conjugate paths gives the ratio
    /// of real sums. Use only while the phase signal is resolved.
    ///
    /// # Errors
    /// Returns the same initialization errors as [Self::with_filling].
    pub fn with_released_phase(
        model: HubbardModel,
        walkers: usize,
        up: usize,
        down: usize,
    ) -> Result<Self, String> {
        let mut s = Self::with_filling(model, walkers, Constraint::Phase, up, down)?;
        s.released_phase = true;
        Ok(s)
    }

    /// Released charge projection with QR norms for population control.
    /// Draw bare Gaussian fields and defer the kinetic trial overlap to
    /// measurement. This avoids selecting ancestors by a near-zero overlap,
    /// but does not cure phase cancellation or small terminal overlaps.
    ///
    /// # Errors
    /// Returns the same initialization errors as [Self::with_released_phase].
    pub fn with_phase_norm_guide(
        model: HubbardModel,
        walkers: usize,
        up: usize,
        down: usize,
    ) -> Result<Self, String> {
        let mut s = Self::with_released_phase(model, walkers, up, down)?;
        s.norm_guided = true;
        Ok(s)
    }

    fn phase_measure_weight(&self, w: &PhaseWalker) -> f64 {
        if self.norm_guided {
            w.weight * self.phase_overlap(&w.up, &w.down).norm()
        } else {
            w.weight
        }
    }

    /// Mean real phase weighted by the terminal overlap for norm guidance.
    pub fn released_phase_signal(&self) -> Option<f64> {
        (self.released_phase && !self.phase_walkers.is_empty()).then(|| {
            let mut total = 0.0;
            let mut signal = 0.0;
            for w in &self.phase_walkers {
                let weight = self.phase_measure_weight(w);
                total += weight;
                signal += weight * w.phase.re;
            }
            signal / total
        })
    }

    /// Switch the sign constraint off: accept every finite move and keep the
    /// sign of the overlap ratio in the walker weight.
    ///
    /// This turns the constrained-path sampler into an exact (unconstrained)
    /// projector. The population is resampled proportionally to `|w|` and the
    /// sign travels with the survivor, so `sum(w O) / sum(w)` is the
    /// sign-reweighted estimate and [`Self::average_sign`] reports how much
    /// weight is left. It exists to *measure* the constraint bias: once the
    /// average sign decays to zero the estimator is noise, which is the
    /// fermionic sign problem itself and not a defect of the sampler.
    ///
    /// Only [`Constraint::Path`] is supported; the phase branch already
    /// carries its own importance weight.
    pub fn with_free_projection(mut self) -> Result<Self, String> {
        if self.constraint != Constraint::Path {
            return Err("free projection is only defined for the path constraint".into());
        }
        if self.norm_guided {
            return Err("norm guidance requires a paired positive path".into());
        }
        self.free_projection = true;
        Ok(self)
    }

    /// Select the absorbing overlap boundary for the real Hirsch path.
    ///
    /// A proposal crossing the trial-overlap node loses its weight. The
    /// legacy path leaves that walker in place with its old weight. QR keeps
    /// the occupied orbitals well conditioned after each accepted step and
    /// throughout back propagation. The same QR applies when the boundary is
    /// disabled with [`Self::with_free_projection`] for a paired control.
    ///
    /// If the population dies out, it stays empty and estimators report
    /// unavailable values. Start a new sampler to restart the projection.
    ///
    /// # Errors
    ///
    /// The absorbing path requires [`Constraint::Path`].
    pub fn with_absorbing_path(mut self) -> Result<Self, String> {
        if self.constraint != Constraint::Path {
            return Err("the absorbing boundary requires the real path constraint".into());
        }
        self.absorbing_path = true;
        Ok(self)
    }

    /// Choose the population-control scheme applied after every sweep.
    ///
    /// The default, [`PopulationControl::Resample`], is bit-frozen for the
    /// constrained-path branch, and [`PopulationControl::Comb`] consumes a
    /// different random-number stream, so switching schemes is opt-in.
    /// [`Self::mean_effective_samples`] is still the pre-resampling diagnostic
    /// in both schemes.
    pub fn with_population_control(mut self, control: PopulationControl) -> Self {
        self.population_control = control;
        self
    }

    /// Active population-control scheme.
    pub const fn population_control(&self) -> PopulationControl {
        self.population_control
    }

    /// Whether the sign constraint is switched off.
    pub const fn free_projection(&self) -> bool {
        self.free_projection
    }

    /// `sum(w) / sum(|w|)` over the current population.
    ///
    /// One for a constrained-path run, where every weight is positive. For a
    /// free projection it is the average sign, which decays with the
    /// projection length; it is the diagnostic that says how far the run can
    /// be trusted.
    pub fn average_sign(&self) -> f64 {
        match self.constraint {
            Constraint::Path => {
                let mut sum = 0.0;
                let mut absolute = 0.0;
                for walker in &self.walkers {
                    sum += walker.weight;
                    absolute += walker.weight.abs();
                }
                if absolute > 0.0 {
                    sum / absolute
                } else {
                    f64::NAN
                }
            }
            Constraint::Phase => f64::NAN,
        }
    }

    /// Number of walkers.
    pub fn population(&self) -> usize {
        match self.constraint {
            Constraint::Path => self.walkers.len(),
            Constraint::Phase => self.phase_walkers.len(),
        }
    }

    /// Mean `cos(dtheta)` over the importance-sampled steps taken so far.
    ///
    /// `NaN` for [`Constraint::Path`], where no phase exists.
    pub fn mean_cos_phase(&self) -> f64 {
        self.phase_totals().0
    }

    /// `(mean cos(dtheta), steps)` accumulated by the phase constraint.
    pub fn phase_totals(&self) -> (f64, u64) {
        if self.cos_phase_steps == 0 {
            (f64::NAN, 0)
        } else {
            (
                self.cos_phase_sum / self.cos_phase_steps as f64,
                self.cos_phase_steps,
            )
        }
    }

    /// Instantaneous `(sum w)^2 / sum w^2` of the current population.
    pub fn effective_samples(&self) -> f64 {
        match self.constraint {
            Constraint::Path => effective_samples(self.walkers.iter().map(|walker| walker.weight)),
            Constraint::Phase => {
                effective_samples(self.phase_walkers.iter().map(|walker| walker.weight))
            }
        }
    }

    /// Mean effective samples over every sweep, measured *before* resampling.
    ///
    /// Resampling resets each weight to one, so the instantaneous value on a
    /// freshly resampled population is always the nominal one and carries no
    /// information; this average does.
    pub fn mean_effective_samples(&self) -> f64 {
        if self.effective_count == 0 {
            f64::NAN
        } else {
            self.effective_sum / self.effective_count as f64
        }
    }

    /// Fraction of constrained-path moves that survived the sign constraint.
    ///
    /// `NaN` when no constrained-path step has run.
    pub fn path_acceptance(&self) -> f64 {
        if self.path_attempts == 0 {
            f64::NAN
        } else {
            1.0 - self.path_rejections as f64 / self.path_attempts as f64
        }
    }

    /// `ln|O(phi)|` for phase walker `index` at the charge-channel fields
    /// `fields`, i.e. `ln|det(T^dag H diag(e^{i gamma phi_j}) H Phi)|`.
    ///
    /// Exposed so the closed-form derivatives the Laplace sampler relies on can
    /// be checked against finite differences instead of being taken on faith.
    /// `NaN` when the walker has no phase-mode state.
    pub fn log_overlap(&self, index: usize, fields: &[f64]) -> f64 {
        let Some(walker) = self.phase_walkers.get(index) else {
            return f64::NAN;
        };
        if fields.len() != self.model.site_count() {
            return f64::NAN;
        }
        let slice = self.phase_slice(fields);
        let up = &slice * &walker.up;
        let down = &slice * &walker.down;
        self.phase_overlap(&up, &down).norm().ln()
    }

    /// Analytic `d ln|O| / dphi_j` at `phi = 0`, i.e. `-gamma Im X_jj`.
    ///
    /// Empty for a path-mode sampler. It vanishes at the `phi = 0` fixed point
    /// of a real trial determinant and is generically non-zero afterwards, so
    /// the proposal keeps both the linear and the curvature term.
    pub fn log_overlap_gradient(&self, index: usize) -> Vec<f64> {
        let Some(walker) = self.phase_walkers.get(index) else {
            return Vec::new();
        };
        let sites = self.model.site_count();
        let mut gradient = vec![0.0; sites];
        for (adjoint, state) in [
            (&self.adjoint_up, &walker.up),
            (&self.adjoint_down, &walker.down),
        ] {
            let Some((x, _)) = phase_derivatives(&self.half_hop, adjoint, state) else {
                return vec![f64::NAN; sites];
            };
            for site in 0..sites {
                gradient[site] += -self.gamma * x[(site, site)].im;
            }
        }
        gradient
    }

    /// Analytic `d^2 ln|O| / dphi_k dphi_j` at `phi = 0`, i.e.
    /// `gamma^2 Re(X_jk X_kj) - delta_jk gamma^2 Re X_jj`, summed over both
    /// spin sectors.
    ///
    /// Empty for a path-mode sampler.
    pub fn log_overlap_curvature(&self, index: usize) -> Vec<Vec<f64>> {
        let Some(walker) = self.phase_walkers.get(index) else {
            return Vec::new();
        };
        let sites = self.model.site_count();
        let mut curvature = vec![vec![0.0; sites]; sites];
        for (adjoint, state) in [
            (&self.adjoint_up, &walker.up),
            (&self.adjoint_down, &walker.down),
        ] {
            let Some((x, _)) = phase_derivatives(&self.half_hop, adjoint, state) else {
                return vec![vec![f64::NAN; sites]; sites];
            };
            for row in 0..sites {
                for column in 0..sites {
                    curvature[row][column] +=
                        self.gamma * self.gamma * (x[(row, column)] * x[(column, row)]).re;
                }
                curvature[row][row] -= self.gamma * self.gamma * x[(row, row)].re;
            }
        }
        curvature
    }

    /// Advance `depth` sweeps and report both estimators of the same population.
    ///
    /// Every walker keeps the fields it accepted and the ancestor ket those
    /// fields started from. Replaying the fields from the last one back to the
    /// first carries the trial bra to that ancestor. `back_propagated` is the
    /// normalized contraction `<T_bp|O|Phi_ancestor>/<T_bp|Phi_ancestor>` while
    /// `mixed` is `<T|O|Phi_final>/<T|Phi_final>`. At finite depth or with a
    /// trial constraint, the back-propagated value can retain bias. Legacy
    /// path rejections replay as identity steps. Absorbed walkers have no
    /// descendants and contribute nothing.
    ///
    /// Returns an error for zero depth, invalid pairs, or a singular
    /// contraction. In the last case the sampler has already advanced by
    /// `depth` sweeps.
    ///
    /// QMCPACK/Kent 2020, Sec. V: "QMCPACK also permits the evaluation of
    /// expectation values of operators that do not commute with the Hamiltonian
    /// using the back propagation method." That is the estimator computed here:
    /// the bra is the trial state carried back to the ancestor, not the trial
    /// state at the final time.
    pub fn sample_back_propagated(
        &mut self,
        rng: &mut impl Rng,
        depth: usize,
        pairs: &[(usize, usize)],
    ) -> Result<AfqmcBackPropagated, String> {
        self.back_propagation_window(depth, pairs, |sampler| {
            sampler.sweep(rng);
            Ok(())
        })
    }

    /// Parallelize the forward walkers, retaining the same ordered bra replay.
    /// A failed step discards the temporary paths, not earlier completed sweeps.
    pub fn sample_back_propagated_with_context(
        &mut self,
        ctx: &ComputeContext,
        rng: &mut impl Rng,
        depth: usize,
        pairs: &[(usize, usize)],
    ) -> Result<AfqmcBackPropagated, String> {
        self.back_propagation_window(depth, pairs, |sampler| {
            sampler
                .sweep_with_context(ctx, rng)
                .map_err(|e| e.to_string())
        })
    }

    fn back_propagation_window(
        &mut self,
        depth: usize,
        pairs: &[(usize, usize)],
        mut advance: impl FnMut(&mut Self) -> Result<(), String>,
    ) -> Result<AfqmcBackPropagated, String> {
        let sites = self.model.site_count();
        if depth == 0 {
            return Err("back-propagation depth must be positive".into());
        }
        if pairs
            .iter()
            .any(|&(left, right)| left == right || left >= sites || right >= sites)
        {
            return Err("back-propagation requires distinct, in-range site pairs".into());
        }
        for walker in &mut self.walkers {
            walker.back_path = Some(BackPath::start(&walker.up, &walker.down));
        }
        for walker in &mut self.phase_walkers {
            walker.back_path = Some(BackPath::start(&walker.up, &walker.down));
        }
        let result = (0..depth).try_for_each(|_| advance(self)).and_then(|()| {
            let mixed = self.current_observables(pairs);
            let back_propagated = self.back_propagated_observables(pairs)?;
            Ok(AfqmcBackPropagated {
                mixed,
                back_propagated,
            })
        });
        for walker in &mut self.walkers {
            walker.back_path = None;
        }
        for walker in &mut self.phase_walkers {
            walker.back_path = None;
        }
        result
    }

    /// Back-propagated (pure) estimators for the current population.
    ///
    /// The bra absorbs the recorded slices from the last to the first, which is
    /// the transpose of the product the ket applied: with
    /// `Phi_final = B_n ... B_1 Phi_ancestor`, the bra that carries the same
    /// projection is `T_bp = B_1^T ... B_n^T T`, so `B_n^T` multiplies `T`
    /// first. In the absorbing path QR keeps each occupied subspace well
    /// conditioned. A nonsingular change of basis cancels from the normalized
    /// Green function. The legacy paths use scalar rescaling.
    fn back_propagated_observables(
        &self,
        pairs: &[(usize, usize)],
    ) -> Result<AfqmcObservables, String> {
        if self.norm_guided && self.constraint == Constraint::Path {
            return self.paired_observables(pairs, true);
        }
        let sites = self.model.site_count();
        let mut total = AfqmcObservables {
            energy: 0.0,
            density: 0.0,
            double_occupancy: 0.0,
            correlations: vec![0.0; pairs.len()],
            cos_phase: self.mean_cos_phase(),
            effective_samples: self.effective_samples(),
        };
        let mut norm = 0.0;
        let mut dropped = 0usize;
        // Near a paired node the local double occupancy can scale as 1/weight.
        // Only a zero path weight can be skipped on weight alone.
        for walker in &self.walkers {
            let weight = if self.free_projection {
                walker.weight
            } else {
                walker.weight.max(0.0)
            };
            if weight == 0.0 {
                continue;
            }
            let path = walker
                .back_path
                .as_ref()
                .ok_or("missing back-propagation ancestry")?;
            let mut up = self.trial_up.clone();
            let mut down = self.trial_down.clone();
            for fields in path.fields.iter().rev() {
                let slice = slice_matrix(&self.model, 1.0, fields);
                up = slice.transpose() * up;
                let slice = slice_matrix(&self.model, -1.0, fields);
                down = slice.transpose() * down;
                if self.absorbing_path {
                    up = up.qr().q();
                    down = down.qr().q();
                } else {
                    rescale_bra(&mut up);
                    rescale_bra(&mut down);
                }
            }
            let (Some(up), Some(down)) = (
                mixed_green(&up, &path.right.0),
                mixed_green(&down, &path.right.1),
            ) else {
                dropped += 1;
                continue;
            };
            norm += weight;
            total.energy += weight * self.mixed_energy(&up, &down);
            total.density += weight * total_density(&up, &down, sites);
            total.double_occupancy += weight * double_occupancy(&up, &down, sites);
            for (slot, &(left, right)) in total.correlations.iter_mut().zip(pairs) {
                *slot += weight * real_correlation(&up, &down, left, right);
            }
        }
        for walker in &self.phase_walkers {
            let weight = self.phase_measure_weight(walker);
            if weight == 0.0 {
                continue;
            }
            let path = walker
                .back_path
                .as_ref()
                .ok_or("missing back-propagation ancestry")?;
            let mut up = self.adjoint_up.clone();
            let mut down = self.adjoint_down.clone();
            for fields in path.fields.iter().rev() {
                let slice = self.phase_slice(fields);
                up = &up * &slice;
                rescale_bra_complex(&mut up);
                down = &down * &slice;
                rescale_bra_complex(&mut down);
            }
            let (Some(up), Some(down)) = (
                mixed_green_phase(&up, &path.right.0),
                mixed_green_phase(&down, &path.right.1),
            ) else {
                dropped += 1;
                continue;
            };
            let project = |v: C| weight * (walker.phase * v).re;
            norm += weight * walker.phase.re;
            total.energy += project(self.mixed_energy_phase(&up, &down));
            total.density += project(total_density_phase(&up, &down, sites));
            total.double_occupancy += project(double_occupancy_phase(&up, &down, sites));
            for (slot, &(left, right)) in total.correlations.iter_mut().zip(pairs) {
                *slot += project(correlation(&up, &down, left, right));
            }
        }
        self.normalize_back_propagated(total, norm, dropped)
    }

    fn normalize_back_propagated(
        &self,
        mut total: AfqmcObservables,
        norm: f64,
        dropped: usize,
    ) -> Result<AfqmcObservables, String> {
        // A walker whose back-propagated contraction is exactly singular carries
        // no usable pure estimator. The mixed estimator skips those walkers too,
        // so the two stay comparable, but an estimate dominated by dropouts is
        // refused instead of being silently biased.
        if dropped * 2 > self.walkers.len() + self.phase_walkers.len() {
            return Err(format!(
                "{dropped} of {} walkers have a singular back-propagated contraction",
                self.walkers.len() + self.phase_walkers.len()
            ));
        }
        let normalizable = if self.free_projection || self.released_phase {
            norm != 0.0 && norm.is_finite()
        } else {
            norm > 0.0
        };
        if !normalizable {
            return Err("no walker carries weight in the back-propagated estimate".into());
        }
        total.energy /= norm;
        total.density /= norm;
        total.double_occupancy /= norm;
        for slot in &mut total.correlations {
            *slot /= norm;
        }
        if [total.energy, total.density, total.double_occupancy]
            .iter()
            .chain(&total.correlations)
            .all(|value| value.is_finite())
        {
            Ok(total)
        } else {
            Err("non-finite back-propagated estimate".into())
        }
    }

    /// Weighted mixed estimators, computed with one Green's function per walker.
    ///
    /// `pairs` is the list of site pairs whose `<n_left n_right>` is wanted;
    /// `left == right` is rejected because that is the double occupancy, where
    /// the factorization used here would silently drop single-particle terms.
    ///
    /// QMCPACK/Kim 2018, Eq. 21: the weighted average of a walker observable is
    /// `sum_i w_i A_i / sum_i w_i`, which is exactly the normalisation applied
    /// at the end of this method (`w_i = max(0, weight_i)` for the constrained
    /// path, where a rejected move carries no weight).
    pub fn current_observables(&self, pairs: &[(usize, usize)]) -> AfqmcObservables {
        let sites = self.model.site_count();
        for &(left, right) in pairs {
            assert!(
                left != right,
                "current_observables: n_left n_right with equal sites is the \
                 double occupancy, use current_double_occupancy"
            );
        }
        let mut total = AfqmcObservables {
            energy: 0.0,
            density: 0.0,
            double_occupancy: 0.0,
            correlations: vec![0.0; pairs.len()],
            cos_phase: self.mean_cos_phase(),
            effective_samples: self.effective_samples(),
        };
        let mut norm = 0.0;
        if self.norm_guided && self.constraint == Constraint::Path {
            return self.paired_observables(pairs, false).unwrap_or_else(|_| {
                total.energy = f64::NAN;
                total.density = f64::NAN;
                total.double_occupancy = f64::NAN;
                total.correlations.fill(f64::NAN);
                total
            });
        }
        match self.constraint {
            Constraint::Path => {
                for walker in &self.walkers {
                    let weight = if self.free_projection {
                        walker.weight
                    } else {
                        walker.weight.max(0.0)
                    };
                    if weight == 0.0 {
                        continue;
                    }
                    let Some(up) = mixed_green(&self.trial_up, &walker.up) else {
                        continue;
                    };
                    let Some(down) = mixed_green(&self.trial_down, &walker.down) else {
                        continue;
                    };
                    norm += weight;
                    total.energy += weight * self.mixed_energy(&up, &down);
                    total.density += weight * total_density(&up, &down, sites);
                    total.double_occupancy += weight * double_occupancy(&up, &down, sites);
                    for (slot, &(left, right)) in total.correlations.iter_mut().zip(pairs) {
                        *slot += weight * real_correlation(&up, &down, left, right);
                    }
                }
            }
            Constraint::Phase => {
                for walker in &self.phase_walkers {
                    let weight = self.phase_measure_weight(walker);
                    if weight == 0.0 {
                        continue;
                    }
                    let Some(up) = mixed_green_phase(&self.adjoint_up, &walker.up) else {
                        continue;
                    };
                    let Some(down) = mixed_green_phase(&self.adjoint_down, &walker.down) else {
                        continue;
                    };
                    let project = |v: C| weight * (walker.phase * v).re;
                    norm += weight * walker.phase.re;
                    total.energy += project(self.mixed_energy_phase(&up, &down));
                    total.density += project(total_density_phase(&up, &down, sites));
                    total.double_occupancy += project(double_occupancy_phase(&up, &down, sites));
                    for (slot, &(left, right)) in total.correlations.iter_mut().zip(pairs) {
                        *slot += project(correlation(&up, &down, left, right));
                    }
                }
            }
        }
        let normalizable = if self.free_projection || self.released_phase {
            norm != 0.0 && norm.is_finite()
        } else {
            norm > 0.0
        };
        if normalizable {
            total.energy /= norm;
            total.density /= norm;
            total.double_occupancy /= norm;
            for slot in &mut total.correlations {
                *slot /= norm;
            }
        } else {
            total.energy = f64::NAN;
            total.density = f64::NAN;
            total.double_occupancy = f64::NAN;
            total.correlations.fill(f64::NAN);
        }
        total
    }

    /// Current weighted mixed ground energy.
    pub fn current_energy(&self) -> f64 {
        self.current_observables(&[]).energy
    }

    /// Current weighted mixed total density per site.
    pub fn current_density(&self) -> f64 {
        self.current_observables(&[]).density
    }

    /// Current weighted mixed double occupancy per site.
    pub fn current_double_occupancy(&self) -> f64 {
        self.current_observables(&[]).double_occupancy
    }

    /// Current weighted mixed `<n_left n_right>` for `left != right`.
    pub fn current_correlation(&self, left: usize, right: usize) -> f64 {
        self.current_observables(&[(left, right)]).correlations[0]
    }

    /// One projection step: sample HS fields, constrain, and resample.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        match self.constraint {
            Constraint::Path => self.sweep_path(rng),
            Constraint::Phase => self.sweep_phase(rng),
        }
    }

    /// Advance independent walkers, then perform population control in walker
    /// order. Workspace errors precede the first random draw and state change.
    pub fn sweep_with_context(
        &mut self,
        ctx: &ComputeContext,
        rng: &mut impl Rng,
    ) -> Result<(), ComputeError> {
        if self.constraint == Constraint::Phase {
            self.propagate_phase_with_context(ctx, rng)?;
            self.control_population_phase(rng);
            return Ok(());
        }
        if self.norm_guided {
            return self.sweep_norm_with_context(ctx, rng);
        }
        let sites = self.model.site_count();
        let count = self.walkers.len();
        let field_count = count
            .checked_mul(sites)
            .ok_or(ComputeError::ShapeOverflow)?;
        let active_sites = count
            .min(ctx.threads())
            .checked_mul(sites)
            .and_then(|n| n.checked_mul(sites))
            .ok_or(ComputeError::ShapeOverflow)?;
        // Per active walker: two slices, two propagated determinants and
        // room for slice construction, overlap LU or QR scratch. Population
        // control uses weights and a CDF; the next population is sampler state.
        let _matrices = ctx.reserve::<[f64; 8]>(active_sites)?;
        let _weights = ctx.reserve::<[f64; 2]>(count)?;
        let _fields = ctx.reserve::<i8>(field_count)?;
        let _flags = ctx.reserve::<bool>(count)?;

        let fields = sample_path_fields(rng, field_count);
        let mut rejected = vec![false; count];
        let (step, walkers) = self.path_step();
        ctx.for_each_pair_mut(walkers, &mut rejected, |i, walker, flag| {
            let start = i * sites;
            *flag = !step.advance(walker, &fields[start..start + sites]);
        })?;
        let rejections = rejected.into_iter().filter(|&flag| flag).count();
        self.finish_path(rejections, rng);
        Ok(())
    }

    fn path_step(&mut self) -> (PathStep<'_>, &mut [Walker]) {
        let step = PathStep {
            model: &self.model,
            trial_up: &self.trial_up,
            trial_down: &self.trial_down,
            absorbing_path: self.absorbing_path,
            free_projection: self.free_projection,
        };
        (step, &mut self.walkers)
    }

    fn sweep_path(&mut self, rng: &mut impl Rng) {
        if self.norm_guided {
            if self.advance_by_norm(1, rng).is_err() {
                self.walkers.clear();
            }
            return;
        }
        let sites = self.model.site_count();
        let (step, walkers) = self.path_step();
        let mut rejections = 0;
        for walker in walkers {
            let fields = sample_path_fields(rng, sites);
            if !step.advance(walker, &fields) {
                rejections += 1;
            }
        }
        self.finish_path(rejections, rng);
    }

    fn finish_path(&mut self, rejections: usize, rng: &mut impl Rng) {
        self.path_attempts += self.walkers.len() as u64;
        self.path_rejections += rejections as u64;
        self.record_effective(self.effective_samples());
        self.control_population(rng);
    }

    fn sweep_phase(&mut self, rng: &mut impl Rng) {
        self.propagate_phase(rng);
        self.control_population_phase(rng);
    }

    fn propagate_phase(&mut self, rng: &mut impl Rng) -> f64 {
        let sites = self.model.site_count();
        for index in 0..self.phase_walkers.len() {
            if self.phase_walkers[index].weight <= 0.0 {
                continue;
            }
            if self.norm_guided {
                self.phase_norm_step(index, sites, rng);
            } else {
                self.phase_step(index, sites, rng);
            }
        }
        let ess = self.effective_samples();
        self.record_effective(ess);
        ess
    }

    fn propagate_phase_with_context(
        &mut self,
        ctx: &ComputeContext,
        rng: &mut impl Rng,
    ) -> Result<f64, ComputeError> {
        let sites = self.model.site_count();
        let count = self.phase_walkers.len();
        let _weights = ctx.reserve::<[f64; 2]>(count)?;
        // Keep only one window of derivatives, eigensystems and proposed
        // determinants live. Back-propagation history belongs to the sampler.
        let square = sites
            .checked_mul(sites)
            .ok_or(ComputeError::ShapeOverflow)?;
        let bytes = square
            .checked_mul(std::mem::size_of::<[C; 12]>())
            .and_then(|n| {
                n.checked_add(std::mem::size_of::<(
                    Option<PhaseMoments>,
                    Option<PhaseSample>,
                    Option<PhaseUpdate>,
                )>())
            })
            .ok_or(ComputeError::ShapeOverflow)?;
        let available = ctx.memory_limit_bytes() - ctx.reserved_bytes();
        let width = count.min(ctx.threads()).min(available / bytes).max(1);
        let _scratch = ctx.reserve_bytes(
            bytes
                .checked_mul(width.min(count))
                .ok_or(ComputeError::ShapeOverflow)?,
        )?;
        for start in (0..count).step_by(width) {
            let len = width.min(count - start);
            let updates = if self.norm_guided {
                let mut draws: Vec<_> = self.phase_walkers[start..start + len]
                    .iter()
                    .map(|walker| {
                        if walker.weight <= 0.0 {
                            None
                        } else {
                            Some(norm_fields(sites, rng))
                        }
                    })
                    .collect();
                ctx.map_indexed_mut(&mut draws, |i, draw| {
                    draw.take()
                        .map(|fields| self.norm_update(start + i, fields))
                })
            } else {
                let moments = ctx.map_indexed(len, |i| {
                    let index = start + i;
                    if self.phase_walkers[index].weight <= 0.0 {
                        None
                    } else {
                        self.phase_moments(index)
                    }
                });
                // A singular overlap consumes no Gaussian draws. Finish the
                // moment calculation before assigning random fields in order.
                let mut samples: Vec<_> = moments
                    .into_iter()
                    .map(|m| m.map(|m| self.phase_sample(&m, rng, sites)))
                    .collect();
                ctx.map_indexed_mut(&mut samples, |i, sample| {
                    let index = start + i;
                    if self.phase_walkers[index].weight <= 0.0 {
                        return None;
                    }
                    Some(match sample.take() {
                        Some(sample) => self.phase_update(index, sample),
                        None => PhaseUpdate::Reject(None),
                    })
                })
            };
            for (i, update) in updates.into_iter().enumerate() {
                if let Some(update) = update {
                    self.commit_phase(start + i, update);
                }
            }
        }
        let ess = self.effective_samples();
        self.record_effective(ess);
        Ok(ess)
    }

    fn phase_norm_step(&mut self, index: usize, sites: usize, rng: &mut impl Rng) {
        let update = self.norm_update(index, norm_fields(sites, rng));
        self.commit_phase(index, update);
    }

    fn norm_update(&self, index: usize, fields: Vec<f64>) -> PhaseUpdate {
        let slice = self.phase_slice(&fields);
        let w = &self.phase_walkers[index];
        self.norm_update_from_orbitals(index, fields, &slice * &w.up, &slice * &w.down)
    }

    fn norm_update_from_orbitals(
        &self,
        index: usize,
        fields: Vec<f64>,
        up: DMatrix<C>,
        down: DMatrix<C>,
    ) -> PhaseUpdate {
        // The positive det R is the norm increment. Q retains the relative
        // phase even through a trial node.
        let factor = |orbitals: DMatrix<C>| {
            let (next, r) = orbitals.qr().unpack();
            (next, r.diagonal().iter().map(|x| x.re).product::<f64>())
        };
        let w = &self.phase_walkers[index];
        let (up, a) = factor(up);
        let (down, b) = factor(down);
        let overlap = self.phase_overlap(&up, &down);
        let (phase, cosine) = if overlap.norm() > 0.0 {
            let phase = overlap / overlap.norm();
            (phase, Some((phase * w.phase.conj()).re.clamp(-1.0, 1.0)))
        } else {
            (w.phase, None)
        };
        PhaseUpdate::Advance {
            up,
            down,
            weight: w.weight * (a * b),
            phase,
            fields,
            cosine,
        }
    }

    fn commit_phase(&mut self, index: usize, update: PhaseUpdate) {
        let walker = &mut self.phase_walkers[index];
        let cosine = match update {
            PhaseUpdate::Reject(cosine) => {
                walker.weight = 0.0;
                cosine
            }
            PhaseUpdate::Advance {
                up,
                down,
                weight,
                phase,
                fields,
                cosine,
            } => {
                walker.up = up;
                walker.down = down;
                walker.weight = weight;
                walker.phase = phase;
                if let Some(path) = &mut walker.back_path {
                    path.fields.push(fields.into());
                }
                cosine
            }
        };
        if let Some(cosine) = cosine {
            self.cos_phase_sum += cosine;
            self.cos_phase_steps += 1;
        }
    }

    fn phase_step(&mut self, index: usize, sites: usize, rng: &mut impl Rng) {
        let Some(moments) = self.phase_moments(index) else {
            self.phase_walkers[index].weight = 0.0;
            return;
        };
        let sample = self.phase_sample(&moments, rng, sites);
        self.phase_apply(index, sample);
    }

    /// Gaussian moment matching of `exp(-|phi|^2/2) |O(phi)|` at `phi = 0`.
    ///
    /// Expanding `ln|O|` to second order turns the integrand into a Gaussian
    /// with precision `P = 1 - Re Hess` and mean `P^-1 g`. The precision is
    /// floored at `1/4` so a direction where the quadratic model is untrust-
    /// worthy (or concave) cannot blow the draw up: a proposal whose precision
    /// vanishes draws fields of size `1/sqrt(P)` and kills the walker, which
    /// silently truncates the projection. The floor only costs efficiency, not
    /// correctness, because the exact overlap ratio is still what weights the
    /// walker.
    fn phase_moments(&self, index: usize) -> Option<PhaseMoments> {
        let sites = self.model.site_count();
        let walker = &self.phase_walkers[index];
        let mut gradient = vec![0.0; sites];
        let mut curvature = DMatrix::<f64>::zeros(sites, sites);
        let mut valid = false;
        for (adjoint, state) in [
            (&self.adjoint_up, &walker.up),
            (&self.adjoint_down, &walker.down),
        ] {
            let Some((x, _)) = phase_derivatives(&self.half_hop, adjoint, state) else {
                continue;
            };
            valid = true;
            for site in 0..sites {
                gradient[site] += -self.gamma * x[(site, site)].im;
            }
            for row in 0..sites {
                for column in 0..sites {
                    curvature[(row, column)] +=
                        self.gamma * self.gamma * (x[(row, column)] * x[(column, row)]).re;
                }
                curvature[(row, row)] -= self.gamma * self.gamma * x[(row, row)].re;
            }
        }
        if !valid {
            return None;
        }
        let curvature = symmetrized(&curvature);
        let eigen = SymmetricEigen::new(curvature);
        let mut widths = Vec::with_capacity(sites);
        let mut log_det = 0.0;
        for value in eigen.eigenvalues.iter() {
            let precision = (1.0 - value).max(0.25);
            widths.push(1.0 / precision);
            log_det += precision.ln();
        }
        let mut mean = vec![0.0; sites];
        for (level, width) in widths.iter().enumerate() {
            let projection = gradient
                .iter()
                .enumerate()
                .map(|(site, value)| eigen.eigenvectors[(site, level)] * value)
                .sum::<f64>();
            for (site, slot) in mean.iter_mut().enumerate() {
                *slot += eigen.eigenvectors[(site, level)] * projection * width;
            }
        }
        Some(PhaseMoments {
            mean,
            basis: eigen.eigenvectors,
            widths,
            log_det,
        })
    }

    /// Draw `phi ~ N(mean, P^-1)` and evaluate the Gaussian factor of the
    /// importance ratio.
    fn phase_sample(
        &self,
        moments: &PhaseMoments,
        rng: &mut impl Rng,
        sites: usize,
    ) -> PhaseSample {
        let mut normal = Vec::with_capacity(sites);
        for _ in 0..sites {
            normal.push(gaussian(rng));
        }
        let mut fields = moments.mean.clone();
        for ((level, draw), width) in normal.iter().enumerate().zip(moments.widths.iter()) {
            let scale = draw * width.sqrt();
            for (site, slot) in fields.iter_mut().enumerate() {
                *slot += moments.basis[(site, level)] * scale;
            }
        }
        let shift: Vec<f64> = fields
            .iter()
            .zip(moments.mean.iter())
            .map(|(field, mean)| field - mean)
            .collect();
        let mut quadratic = 0.0;
        for (level, width) in moments.widths.iter().enumerate() {
            let projection = (0..sites)
                .map(|site| moments.basis[(site, level)] * shift[site])
                .sum::<f64>();
            // `width` is a covariance eigenvalue. The exponent of the
            // proposal density uses its reciprocal (precision).
            quadratic += projection * projection / width;
        }
        let norm: f64 = fields.iter().map(|field| field * field).sum();
        let log_gaussian = -0.5 * norm + 0.5 * quadratic - 0.5 * moments.log_det;
        PhaseSample {
            fields,
            log_gaussian,
        }
    }

    /// One phaseless (constrained-phase) step, QMCPACK/Kim 2018, Sec. 6.1:
    /// "QMCPACK implements the constrained-path algorithm of Zhang and Krakauer
    /// with the phaseless approximation". The importance ratio `R` of the move
    /// enters as `|R| max(0, cos dtheta)`: the modulus multiplies the weight,
    /// the cosine is the phaseless constraint, and `dtheta` is the phase of
    /// `R` (after the gauge fixing below, that phase is the only one left).
    fn phase_apply(&mut self, index: usize, sample: PhaseSample) {
        let update = self.phase_update(index, sample);
        self.commit_phase(index, update);
    }

    fn phase_update(&self, index: usize, sample: PhaseSample) -> PhaseUpdate {
        let walker = &self.phase_walkers[index];
        let slice = self.phase_slice(&sample.fields);
        self.phase_update_from_orbitals(index, sample, &slice * &walker.up, &slice * &walker.down)
    }

    fn phase_update_from_orbitals(
        &self,
        index: usize,
        sample: PhaseSample,
        new_up: DMatrix<C>,
        new_down: DMatrix<C>,
    ) -> PhaseUpdate {
        let walker = &self.phase_walkers[index];
        let old_overlap = self.phase_overlap(&walker.up, &walker.down);
        let new_overlap = self.phase_overlap(&new_up, &new_down);
        if !new_overlap.norm().is_finite() || new_overlap.norm() == 0.0 {
            return PhaseUpdate::Reject(None);
        }
        let ratio = new_overlap / old_overlap;
        let norm = ratio.norm();
        if !norm.is_finite() || norm == 0.0 {
            return PhaseUpdate::Reject(None);
        }
        // In a fixed-N sector the uniform field m contributes only
        // exp(i gamma (N-L) m), independent of the L-1 relative fields.
        // Its Gaussian integral is a common positive scalar. Remove the
        // determinant's uniform phase before accumulating the relative one.
        let rotation = if self.released_phase {
            let mean = sample.fields.iter().sum::<f64>() / sample.fields.len() as f64;
            C::from_polar(
                1.0,
                ratio.arg() - self.gamma * (self.occupied_up + self.occupied_down) as f64 * mean,
            )
        } else {
            ratio / norm
        };
        let cosine = rotation.re.clamp(-1.0, 1.0);
        let scaled = norm * sample.log_gaussian.exp();
        if (!self.released_phase && cosine <= 0.0) || !scaled.is_finite() {
            return PhaseUpdate::Reject(Some(cosine));
        }
        // Phase fixing: re-phase both spin determinants so this walker's own
        // overlap becomes real and positive, then keep the cosine-weighted
        // modulus of the importance ratio.
        let particles = (self.occupied_up + self.occupied_down) as f64;
        let angle = -new_overlap.arg() / particles;
        let gauge = C::new(angle.cos(), angle.sin());
        let mut up = new_up * gauge;
        let mut down = new_down * gauge;
        let (phase, weight) = if self.released_phase {
            (walker.phase * rotation, walker.weight * scaled)
        } else {
            (walker.phase, walker.weight * (scaled * cosine))
        };
        renormalise_complex(&mut up, &mut down);
        PhaseUpdate::Advance {
            up,
            down,
            weight,
            phase,
            fields: sample.fields,
            cosine: Some(cosine),
        }
    }

    fn phase_overlap(&self, up: &DMatrix<C>, down: &DMatrix<C>) -> C {
        (&self.adjoint_up * up).determinant() * (&self.adjoint_down * down).determinant()
    }

    fn phase_factor(&self, field: f64) -> C {
        let angle = self.gamma * field;
        C::new(angle.cos(), angle.sin())
    }

    fn phase_slice(&self, fields: &[f64]) -> DMatrix<C> {
        let sites = self.model.site_count();
        let mut diagonal = DMatrix::<C>::zeros(sites, sites);
        for (site, &value) in fields.iter().enumerate() {
            diagonal[(site, site)] = self.phase_factor(value);
        }
        &self.half_hop * diagonal * &self.half_hop
    }

    /// Run equilibration and measurement; return the mean mixed ground energy.
    pub fn run(&mut self, rng: &mut impl Rng, equilibration: usize, measurements: usize) -> f64 {
        for _ in 0..equilibration {
            self.sweep(rng);
        }
        let mut sum = 0.0;
        let mut count = 0;
        for _ in 0..measurements {
            self.sweep(rng);
            let energy = self.current_energy();
            if energy.is_finite() {
                sum += energy;
                count += 1;
            }
        }
        if count == 0 {
            f64::NAN
        } else {
            sum / count as f64
        }
    }

    /// Local energy of the trial state at this walker, `E_T = Psi_T^{-1} H
    /// Psi_T` in the QMCPACK/Kim 2018 sense (Eq. 5): the kinetic trace plus the
    /// on-site `U (n_up n_down - (n_up + n_down)/2 + 1/4)` terms, evaluated with
    /// the mixed Green's function of the walker. It is the same estimator for
    /// every walker, so its weighted average is the mixed energy.
    fn mixed_energy(&self, up: &DMatrix<f64>, down: &DMatrix<f64>) -> f64 {
        let sites = self.model.site_count();
        let mut energy = 0.0;
        for row in 0..sites {
            for column in 0..sites {
                energy += self.kinetic[(row, column)] * (up[(column, row)] + down[(column, row)]);
            }
        }
        let interaction = self.model.interaction();
        for site in 0..sites {
            let density_up = up[(site, site)];
            let density_down = down[(site, site)];
            energy += interaction
                * (density_up * density_down - 0.5 * (density_up + density_down) + 0.25);
        }
        energy
    }

    fn mixed_energy_phase(&self, up: &DMatrix<C>, down: &DMatrix<C>) -> C {
        let sites = self.model.site_count();
        let mut energy = C::new(0.0, 0.0);
        for row in 0..sites {
            for column in 0..sites {
                let coefficient = C::new(self.kinetic[(row, column)], 0.0);
                energy += coefficient * (up[(column, row)] + down[(column, row)]);
            }
        }
        let interaction = self.model.interaction();
        for site in 0..sites {
            let density_up = up[(site, site)];
            let density_down = down[(site, site)];
            energy += C::new(interaction, 0.0) * (density_up * density_down)
                - C::new(0.5 * interaction, 0.0) * (density_up + density_down)
                + C::new(0.25 * interaction, 0.0);
        }
        energy
    }

    fn record_effective(&mut self, effective: f64) {
        if effective.is_finite() {
            self.effective_sum += effective;
            self.effective_count += 1;
        }
    }

    /// Apply the configured population-control scheme.
    fn control_population(&mut self, rng: &mut impl Rng) {
        match self.population_control {
            PopulationControl::Resample => self.resample(rng),
            PopulationControl::Comb => self.comb(rng),
        }
    }

    fn control_population_phase(&mut self, rng: &mut impl Rng) {
        match self.population_control {
            PopulationControl::Resample => self.resample_phase(rng),
            PopulationControl::Comb => self.comb_phase(rng),
        }
    }

    /// Comb (integer-weight) population control for the constrained path.
    ///
    /// Kim 2018, Sec. 6.1: a walker with weight `w_i` is replaced by
    /// `M_i = INT(N p_i + xi_i)` copies, `p_i = w_i / sum w` and `xi_i`
    /// uniform in `[0, 1)`, and "the weights of these `M_i` walkers are
    /// renormalized" -- here to unit weight. The multiplicity is itself the
    /// measurement measure, so no unit-weight approximation enters it, and the
    /// population is allowed to fluctuate: the same section warns that a
    /// fixed population can bias the estimate, which is why this scheme is
    /// compared against [`Self::resample`] rather than replacing it.
    fn comb(&mut self, rng: &mut impl Rng) {
        let target = self.population_target;
        let weights: Vec<f64> = self
            .walkers
            .iter()
            .map(|walker| {
                if self.free_projection {
                    walker.weight.abs()
                } else {
                    walker.weight.max(0.0)
                }
            })
            .collect();
        let total: f64 = weights.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            if self.absorbing_path {
                self.walkers.clear();
                return;
            }
            let template = Walker {
                up: self.trial_up.clone(),
                down: self.trial_down.clone(),
                weight: 1.0,
                back_path: None,
            };
            self.walkers = vec![template; target];
            return;
        }
        let mut next = Vec::with_capacity(target);
        for (walker, weight) in self.walkers.iter().zip(&weights) {
            let expected = target as f64 * weight / total;
            let copies = (expected + rng.random::<f64>()).floor() as usize;
            let sign = if self.free_projection {
                let sign = walker.weight.signum();
                if sign == 0.0 {
                    1.0
                } else {
                    sign
                }
            } else {
                1.0
            };
            for _ in 0..copies {
                let mut clone = walker.clone();
                clone.weight = sign;
                next.push(clone);
            }
        }
        if next.is_empty() && !self.absorbing_path {
            // Every expectation value fell below one: keep the heaviest walker
            // instead of collapsing the population to nothing.
            let heaviest = weights
                .iter()
                .enumerate()
                .max_by(|left, right| left.1.total_cmp(right.1))
                .map(|(index, _)| index)
                .unwrap_or(0);
            let mut clone = self.walkers[heaviest].clone();
            clone.weight = 1.0;
            next.push(clone);
        }
        self.walkers = next;
    }

    /// Keep extinction visible to the caller, including during thermalization.
    fn comb_phase(&mut self, rng: &mut impl Rng) {
        let target = self.population_target;
        let weights: Vec<f64> = self
            .phase_walkers
            .iter()
            .map(|walker| walker.weight.max(0.0))
            .collect();
        let total: f64 = weights.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            self.phase_walkers.clear();
            return;
        }
        let mut next = Vec::with_capacity(target);
        for (walker, weight) in self.phase_walkers.iter().zip(&weights) {
            let expected = target as f64 * weight / total;
            let copies = (expected + rng.random::<f64>()).floor() as usize;
            for _ in 0..copies {
                let mut clone = walker.clone();
                clone.weight = 1.0;
                next.push(clone);
            }
        }
        if next.is_empty() {
            let heaviest = weights
                .iter()
                .enumerate()
                .max_by(|left, right| left.1.total_cmp(right.1))
                .map(|(index, _)| index)
                .unwrap_or(0);
            let mut clone = self.phase_walkers[heaviest].clone();
            clone.weight = 1.0;
            next.push(clone);
        }
        self.phase_walkers = next;
    }

    /// Fixed-population systematic resampling (the frozen default).
    ///
    /// `count` pointers are placed on the cumulative weight axis at
    /// `shift + k/count`; a walker whose interval holds `m` pointers is copied
    /// `m` times and carries unit weight, so `sum m = count` and
    /// `E[m_i] = count p_i`: the multiplicities are integers distributed like
    /// the importance weight, which is the comb measure of QMCPACK/Kim 2018,
    /// Eq. 21, with the population held fixed instead of fluctuating.
    fn resample(&mut self, rng: &mut impl Rng) {
        let count = self.walkers.len();
        let weights: Vec<f64> = self
            .walkers
            .iter()
            .map(|walker| {
                if self.free_projection {
                    walker.weight.abs()
                } else {
                    walker.weight.max(0.0)
                }
            })
            .collect();
        let total: f64 = weights.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            if self.absorbing_path {
                self.walkers.clear();
                return;
            }
            let template = Walker {
                up: self.trial_up.clone(),
                down: self.trial_down.clone(),
                weight: 1.0,
                back_path: None,
            };
            self.walkers = vec![template; count];
            return;
        }
        let cumulative = cumulative_weights(&weights, total);
        let shift = rng.random::<f64>() / count as f64;
        let mut next = Vec::with_capacity(count);
        let mut index = 0;
        let last_parent = if self.absorbing_path {
            weights.iter().rposition(|&weight| weight > 0.0).unwrap()
        } else {
            count - 1
        };
        for position in 0..count {
            let target = shift + position as f64 / count as f64;
            index = locate(&cumulative, index, target).min(last_parent);
            if self.absorbing_path {
                // A target on a flat part of the cumulative distribution
                // cannot select a walker without weight.
                while weights[index] == 0.0 && index < last_parent {
                    index += 1;
                }
            }
            let mut clone = self.walkers[index].clone();
            // The sign of the accumulated weight has to survive resampling:
            // `|w|` is what decides the parent, `sign(w)` is what the child
            // carries into the next sweep.
            clone.weight = if self.free_projection {
                let sign = self.walkers[index].weight.signum();
                if sign == 0.0 {
                    1.0
                } else {
                    sign
                }
            } else {
                1.0
            };
            next.push(clone);
        }
        self.walkers = next;
    }

    fn resample_phase(&mut self, rng: &mut impl Rng) {
        let count = self.phase_walkers.len();
        let weights: Vec<f64> = self
            .phase_walkers
            .iter()
            .map(|walker| walker.weight.max(0.0))
            .collect();
        let total: f64 = weights.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            self.phase_walkers.clear();
            return;
        }
        let cumulative = cumulative_weights(&weights, total);
        let shift = rng.random::<f64>() / count as f64;
        let mut next = Vec::with_capacity(count);
        let mut index = 0;
        for position in 0..count {
            let target = shift + position as f64 / count as f64;
            index = locate(&cumulative, index, target);
            let mut clone = self.phase_walkers[index].clone();
            clone.weight = 1.0;
            next.push(clone);
        }
        self.phase_walkers = next;
    }
}

/// Gaussian moments of `exp(-|phi|^2/2) |O(phi)|` at `phi = 0`.
#[derive(Debug, Clone)]
struct PhaseMoments {
    mean: Vec<f64>,
    basis: DMatrix<f64>,
    /// `1 / P` per eigenvector, the sampling variance.
    widths: Vec<f64>,
    /// `sum ln P`, i.e. `ln det P`.
    log_det: f64,
}

/// One drawn field configuration with its importance ratio's Gaussian part.
#[derive(Debug, Clone)]
struct PhaseSample {
    fields: Vec<f64>,
    /// `-|phi|^2/2 + (phi-mu)^T P (phi-mu)/2 - ln det P / 2`.
    log_gaussian: f64,
}

/// Rescale a back-propagated bra to unit largest entry.
///
/// This guards the legacy bra product against overflow. Both scalar rescaling
/// and QR preserve the normalized contraction when the basis change is invertible.
fn rescale_bra(bra: &mut DMatrix<f64>) {
    let scale = bra.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
    if scale > 0.0 && scale.is_finite() {
        bra.apply(|value| *value /= scale);
    }
}

/// Replacing a full-rank bra by an invertible row transformation leaves
/// the normalized Green function unchanged. QR acts on columns.
fn rescale_bra_complex(bra: &mut DMatrix<C>) {
    if bra.nrows() > 1 {
        *bra = bra.adjoint().qr().q().adjoint();
        return;
    }
    let scale = bra.iter().fold(0.0_f64, |acc, value| acc.max(value.norm()));
    if scale > 0.0 && scale.is_finite() {
        bra.apply(|value| *value /= scale);
    }
}

/// Rescale a spin pair by an exact power of two when the largest entry leaves
/// `1e-30..1e30`, so the overlap determinant cannot overflow.
///
/// The scale cancels in every estimator and in `O_new / O_old`, and the caller
/// forms that ratio before calling this, so only rounding changes.
fn renormalise(up: &mut DMatrix<f64>, down: &mut DMatrix<f64>) {
    let scale = largest_entry(up, down).map(f64::abs);
    let Some(scale) = scale else { return };
    let exponent = scale.log2().floor();
    if exponent.abs() < 100.0 {
        return;
    }
    let factor = 2.0_f64.powi(exponent as i32);
    *up /= factor;
    *down /= factor;
}

fn renormalise_complex(up: &mut DMatrix<C>, down: &mut DMatrix<C>) {
    if up.ncols() > 1 || down.ncols() > 1 {
        // The overlap ratio already contains det R. nalgebra makes the
        // diagonal of R real and positive, preserving the overlap gauge.
        *up = up.clone().qr().q();
        *down = down.clone().qr().q();
        return;
    }
    let scale = largest_entry_complex(up, down);
    let Some(scale) = scale else { return };
    let exponent = scale.log2().floor();
    if exponent.abs() < 100.0 {
        return;
    }
    let factor = C::new(2.0_f64.powi(exponent as i32), 0.0);
    *up /= factor;
    *down /= factor;
}

fn largest_entry(up: &DMatrix<f64>, down: &DMatrix<f64>) -> Option<f64> {
    let mut largest: f64 = 0.0;
    for value in up.iter().chain(down.iter()) {
        largest = largest.max(value.abs());
    }
    (largest > 0.0).then_some(largest)
}

fn largest_entry_complex(up: &DMatrix<C>, down: &DMatrix<C>) -> Option<f64> {
    let mut largest: f64 = 0.0;
    for value in up.iter().chain(down.iter()) {
        largest = largest.max(value.norm());
    }
    (largest > 0.0).then_some(largest)
}

fn symmetrized(matrix: &DMatrix<f64>) -> DMatrix<f64> {
    let sites = matrix.nrows();
    DMatrix::from_fn(sites, sites, |row, column| {
        0.5 * (matrix[(row, column)] + matrix[(column, row)])
    })
}

fn cumulative_weights(weights: &[f64], total: f64) -> Vec<f64> {
    let mut cumulative = Vec::with_capacity(weights.len());
    let mut running = 0.0;
    for weight in weights {
        running += weight / total;
        cumulative.push(running);
    }
    cumulative
}

fn locate(cumulative: &[f64], mut index: usize, target: f64) -> usize {
    while index + 1 < cumulative.len() && cumulative[index] < target {
        index += 1;
    }
    index
}

fn effective_samples(weights: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut square = 0.0;
    for weight in weights {
        let weight = weight.abs();
        sum += weight;
        square += weight * weight;
    }
    if square > 0.0 {
        sum * sum / square
    } else {
        0.0
    }
}

fn paired_staggered_orbitals(
    model: &HubbardModel,
    kinetic: &DMatrix<f64>,
    field: f64,
) -> Result<(DMatrix<f64>, DMatrix<f64>), String> {
    if !field.is_finite() || field <= 0.0 {
        return Err("the staggered trial field must be finite and positive".into());
    }
    if model.chemical_potential() != 0.0 {
        return Err("the paired staggered trial requires zero chemical potential".into());
    }
    let sites = model.site_count();
    let occupied = sites / 2;
    let mut sublattice = vec![0.0; sites];
    let mut stack = Vec::new();
    for root in 0..sites {
        if sublattice[root] != 0.0 {
            continue;
        }
        sublattice[root] = 1.0;
        stack.push(root);
        while let Some(site) = stack.pop() {
            let opposite = -sublattice[site];
            for neighbor in model.graph().neighbors(site) {
                if sublattice[neighbor.site] == 0.0 {
                    sublattice[neighbor.site] = opposite;
                    stack.push(neighbor.site);
                } else if sublattice[neighbor.site] != opposite {
                    return Err("the paired staggered trial requires a bipartite graph".into());
                }
            }
        }
    }
    let mut spin_up = kinetic.clone();
    for (site, sign) in sublattice.iter().enumerate() {
        spin_up[(site, site)] += field * sign;
    }
    let eigen = crate::capabilities::free_fermion::one_body_eigen(&spin_up)
        .map_err(|error| error.to_string())?;
    let mut order: Vec<usize> = (0..sites).collect();
    order.sort_by(|&left, &right| eigen.eigenvalues[left].total_cmp(&eigen.eigenvalues[right]));
    let gap = eigen.eigenvalues[order[occupied]] - eigen.eigenvalues[order[occupied - 1]];
    let scale = eigen.eigenvalues.amax();
    if !scale.is_finite() || !gap.is_finite() || gap <= sites as f64 * f64::EPSILON * scale {
        return Err("the paired staggered trial requires a resolved half-filling gap".into());
    }
    // K - field*S = -S*(K + field*S)*S. The occupied down-spin space is
    // S times the unoccupied up-spin space, including when levels within a
    // band are degenerate. For an up-spin path M, the down-spin path is
    // S*M^{-T}*S. Jacobi's complementary-minor identity then gives the
    // combined trial overlap det(T_up^T*M*T_up)^2 / det(M) >= 0.
    let up = DMatrix::from_fn(sites, occupied, |site, column| {
        eigen.eigenvectors[(site, order[column])]
    });
    let down = DMatrix::from_fn(sites, occupied, |site, column| {
        sublattice[site] * eigen.eigenvectors[(site, order[sites - 1 - column])]
    });
    Ok((up, down))
}

fn slice_matrix(model: &HubbardModel, spin: f64, fields: &[i8]) -> DMatrix<f64> {
    let sites = model.site_count();
    let slice = model.slice_matrix(spin, 0, fields);
    DMatrix::from_row_slice(sites, sites, slice.data())
}

fn overlap(trial: &DMatrix<f64>, walker: &DMatrix<f64>) -> f64 {
    (trial.transpose() * walker).determinant()
}

fn mixed_green(trial: &DMatrix<f64>, walker: &DMatrix<f64>) -> Option<DMatrix<f64>> {
    let inverse = (trial.transpose() * walker).try_inverse()?;
    Some(walker * inverse * trial.transpose())
}

fn mixed_green_phase(adjoint: &DMatrix<C>, walker: &DMatrix<C>) -> Option<DMatrix<C>> {
    let overlap = adjoint * walker;
    let inverse = overlap.try_inverse()?;
    Some(walker * inverse * adjoint)
}

/// `X = Psi M^-1 A` and `M` for `A = T^dag H`, `Psi = H Phi`.
///
/// `d ln O / d phi_j = i gamma X_jj` and
/// `d^2 ln O / d phi_k d phi_j = gamma^2 X_jk X_kj - delta_jk gamma^2 X_jj`.
fn phase_derivatives(
    half_hop: &DMatrix<C>,
    adjoint: &DMatrix<C>,
    state: &DMatrix<C>,
) -> Option<(DMatrix<C>, DMatrix<C>)> {
    let psi = half_hop * state;
    let m = adjoint * &psi;
    let inverse = m.clone().try_inverse()?;
    let x = &psi * &inverse * adjoint;
    Some((x, m))
}

fn total_density(up: &DMatrix<f64>, down: &DMatrix<f64>, sites: usize) -> f64 {
    let mut density = 0.0;
    for site in 0..sites {
        density += up[(site, site)] + down[(site, site)];
    }
    density / sites as f64
}

fn double_occupancy(up: &DMatrix<f64>, down: &DMatrix<f64>, sites: usize) -> f64 {
    let mut double = 0.0;
    for site in 0..sites {
        double += up[(site, site)] * down[(site, site)];
    }
    double / sites as f64
}

fn total_density_phase(up: &DMatrix<C>, down: &DMatrix<C>, sites: usize) -> C {
    let mut density = C::new(0.0, 0.0);
    for site in 0..sites {
        density += up[(site, site)] + down[(site, site)];
    }
    density / C::new(sites as f64, 0.0)
}

fn double_occupancy_phase(up: &DMatrix<C>, down: &DMatrix<C>, sites: usize) -> C {
    let mut double = C::new(0.0, 0.0);
    for site in 0..sites {
        double += up[(site, site)] * down[(site, site)];
    }
    double / C::new(sites as f64, 0.0)
}

/// Wick factorization of `<n_left n_right>`, `left != right`.
fn correlation(up: &DMatrix<C>, down: &DMatrix<C>, left: usize, right: usize) -> C {
    let same_up = up[(left, left)] * up[(right, right)] - up[(left, right)] * up[(right, left)];
    let same_down =
        down[(left, left)] * down[(right, right)] - down[(left, right)] * down[(right, left)];
    let cross = up[(left, left)] * down[(right, right)] + down[(left, left)] * up[(right, right)];
    same_up + same_down + cross
}

fn real_correlation(up: &DMatrix<f64>, down: &DMatrix<f64>, left: usize, right: usize) -> f64 {
    let same_up = up[(left, left)] * up[(right, right)] - up[(left, right)] * up[(right, left)];
    let same_down =
        down[(left, left)] * down[(right, right)] - down[(left, right)] * down[(right, left)];
    let cross = up[(left, left)] * down[(right, right)] + down[(left, left)] * up[(right, right)];
    same_up + same_down + cross
}

fn gaussian(rng: &mut impl Rng) -> f64 {
    let first = 1.0 - rng.random::<f64>();
    let second = rng.random::<f64>();
    (-2.0 * first.ln()).sqrt() * (std::f64::consts::TAU * second).cos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::CsrGraph;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    #[test]
    fn phase_extinction_cannot_restart_projection() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(19);
        for control in [PopulationControl::Comb, PopulationControl::Resample] {
            let model = HubbardModel::new(
                CsrGraph::square(2, 2, false).unwrap(),
                1.0,
                2.0,
                0.2,
                0.1,
                4,
            )
            .unwrap();
            let mut s = AfqmcSampler::with_filling(model, 1, Constraint::Phase, 1, 1)
                .unwrap()
                .with_population_control(control);
            s.phase_walkers[0].weight = 0.0;
            s.sweep(&mut rng);
            assert_eq!(s.population(), 0);
            assert!(s.sample_back_propagated(&mut rng, 1, &[]).is_err());
        }
    }

    #[test]
    fn phase_importance_ratio_uses_proposal_precision() {
        let model = HubbardModel::new(
            CsrGraph::square(2, 2, false).unwrap(),
            1.0,
            2.0,
            0.2,
            0.1,
            4,
        )
        .unwrap();
        let sampler = AfqmcSampler::with_filling(model, 1, Constraint::Phase, 1, 1).unwrap();
        let moments = PhaseMoments {
            mean: vec![0.3, -0.4, 0.2, 0.1],
            basis: DMatrix::identity(4, 4),
            widths: vec![0.25, 2.0, 1.0, 1.0],
            log_det: 2.0_f64.ln(),
        };
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(722);
        let sample = sampler.phase_sample(&moments, &mut rng, 4);
        let normal = |x: f64, variance: f64| (-0.5 * x * x / variance).exp() / variance.sqrt();
        let expected = (0..4)
            .map(|i| {
                normal(sample.fields[i], 1.0)
                    / normal(sample.fields[i] - moments.mean[i], moments.widths[i])
            })
            .product::<f64>();
        assert!(
            (sample.log_gaussian - expected.ln()).abs() < 1e-12,
            "{} vs {}",
            sample.log_gaussian,
            expected.ln()
        );
    }

    #[test]
    fn staggered_trial_pairs_the_low_bands_and_hirsch_overlaps() {
        let side = 4;
        let sites = side * side;
        let occupied = sites / 2;
        let field = 0.2;
        let graph = CsrGraph::square(side, side, true).unwrap();
        let model = HubbardModel::new(graph, 1.0, 2.0, 0.0, 0.1, 4).unwrap();
        let sampler = AfqmcSampler::with_paired_staggered_trial(model, 1, field).unwrap();
        let signs = DMatrix::from_diagonal(&nalgebra::DVector::from_fn(sites, |site, _| {
            if (site / side + site % side) % 2 == 0 {
                1.0
            } else {
                -1.0
            }
        }));
        let identity = DMatrix::identity(sites, sites);
        let up_projector = &sampler.trial_up * sampler.trial_up.transpose();
        let down_projector = &sampler.trial_down * sampler.trial_down.transpose();
        assert!((&up_projector + &signs * &down_projector * &signs - &identity).norm() < 1e-12);

        for (trial, spin) in [(&sampler.trial_up, 1.0), (&sampler.trial_down, -1.0)] {
            let trial_kinetic = &sampler.kinetic + spin * field * &signs;
            let low_band = SymmetricEigen::new(trial_kinetic.clone());
            let mut order: Vec<usize> = (0..sites).collect();
            order.sort_by(|&a, &b| low_band.eigenvalues[a].total_cmp(&low_band.eigenvalues[b]));
            assert!((low_band.eigenvalues[order[occupied]] - field).abs() < 1e-12);
            assert!((low_band.eigenvalues[order[occupied - 1]] + field).abs() < 1e-12);
            let lowest = DMatrix::from_fn(sites, occupied, |site, column| {
                low_band.eigenvectors[(site, order[column])]
            });
            let projector = trial * trial.transpose();
            // Separate diagonalizations of these degenerate bands introduce
            // more rounding than taking the particle–hole complement.
            assert!((&projector - &lowest * lowest.transpose()).norm() < 1e-8);
            assert!((&trial_kinetic * &projector - &projector * &trial_kinetic).norm() < 1e-12);
        }

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(12001);
        let mut up_path = identity.clone();
        let mut down_path = identity;
        for _ in 0..8 {
            let fields: Vec<i8> = (0..sites)
                .map(|_| if rng.random::<bool>() { 1 } else { -1 })
                .collect();
            up_path = slice_matrix(&sampler.model, 1.0, &fields) * up_path;
            down_path = slice_matrix(&sampler.model, -1.0, &fields) * down_path;
            let up = overlap(&sampler.trial_up, &(&up_path * &sampler.trial_up));
            let down = overlap(&sampler.trial_down, &(&down_path * &sampler.trial_down));
            let expected = up.powi(2) / up_path.determinant();
            assert!(up * down > 0.0);
            assert!((up * down / expected - 1.0).abs() < 1e-11);
        }
    }

    #[test]
    fn staggered_trial_requires_a_resolved_bipartite_half_filled_model() {
        let square = CsrGraph::square(4, 4, true).unwrap();
        let model = HubbardModel::new(square.clone(), 1.0, 2.0, 0.0, 0.1, 4).unwrap();
        for field in [0.0, -0.2, f64::NAN, 1e-18] {
            assert!(AfqmcSampler::with_paired_staggered_trial(model.clone(), 1, field).is_err());
        }
        let nonzero_mu = HubbardModel::new(square, 1.0, 2.0, 0.1, 0.1, 4).unwrap();
        assert!(AfqmcSampler::with_paired_staggered_trial(nonzero_mu, 1, 0.2).is_err());
        let odd_cycle = CsrGraph::square(3, 2, true).unwrap();
        let model = HubbardModel::new(odd_cycle, 1.0, 2.0, 0.0, 0.1, 4).unwrap();
        assert!(AfqmcSampler::with_paired_staggered_trial(model, 1, 0.2).is_err());
    }

    #[test]
    fn replay_keeps_small_weights_with_finite_numerator() {
        let graph = CsrGraph::square(2, 1, false).unwrap();
        let model = HubbardModel::new(graph, 1.0, 2.0, 0.0, 0.1, 4).unwrap();
        let mut sampler = AfqmcSampler::new(model, 2).unwrap();
        let trial = DMatrix::from_column_slice(2, 1, &[1.0, 1.0]).normalize();
        sampler.trial_up = trial.clone();
        sampler.trial_down = trial.clone();
        sampler.walkers[0].back_path = Some(BackPath::start(&trial, &trial));
        let up = DMatrix::from_column_slice(2, 1, &[1.0, -1.0 + 2e-7]).normalize();
        let down = DMatrix::from_column_slice(2, 1, &[up[1], up[0]]);
        sampler.walkers[1].back_path = Some(BackPath::start(&up, &down));
        sampler.walkers[1].weight = overlap(&trial, &up) * overlap(&trial, &down);
        // The two unnormalized contributions approach +1/4 and -1/4.
        let d = sampler
            .back_propagated_observables(&[])
            .unwrap()
            .double_occupancy;
        assert!(d.abs() < 1e-12, "D={d}");
    }

    #[test]
    fn paired_double_occupancy_amplifies_small_overlaps() {
        // A two-site paired Slater ket approaching the trial overlap node.
        let trial_up = DMatrix::from_column_slice(2, 1, &[1.0, 1.0]).normalize();
        let trial_down = trial_up.clone();
        for distance in [0.01_f64, 0.001, 0.0001] {
            let right_up = DMatrix::from_column_slice(2, 1, &[1.0, -1.0 + distance]).normalize();
            let right_down = DMatrix::from_column_slice(2, 1, &[right_up[1], right_up[0]]);
            let weight = overlap(&trial_up, &right_up) * overlap(&trial_down, &right_down);
            let up = mixed_green(&trial_up, &right_up).unwrap();
            let down = mixed_green(&trial_down, &right_down).unwrap();
            let double = double_occupancy(&up, &down, 2);
            assert!((weight / distance.powi(2) - 0.25).abs() < 0.003);
            assert!((weight * double + 0.25).abs() < 2e-5);
            assert!(weight * double.powi(2) > 0.2 / distance.powi(2));
        }
    }

    /// Diagnostic variation of the sign-free four-site walk. If both spin
    /// determinants are orthonormal, the guide is their trial overlap plus
    /// `floor`. Between normalized determinants, det(R_up) det(R_down)
    /// carries the discarded Slater norm. Endpoint O/(O + floor) reweighting
    /// telescopes the guide away and keeps the Trotter reference unchanged.
    /// This explicit guide is only used in the comparison below.
    fn norm_guided_sweep(sampler: &mut AfqmcSampler, rng: &mut impl Rng, floor: f64) {
        let sites = sampler.model.site_count();
        for walker in &mut sampler.walkers {
            let fields: Vec<i8> = (0..sites)
                .map(|_| if rng.random::<bool>() { 1 } else { -1 })
                .collect();
            let (up, r_up) = (slice_matrix(&sampler.model, 1.0, &fields) * &walker.up)
                .qr()
                .unpack();
            let (down, r_down) = (slice_matrix(&sampler.model, -1.0, &fields) * &walker.down)
                .qr()
                .unpack();
            let old_overlap = paired_trial_overlap(&sampler.trial_up, &walker.up);
            let new_overlap = paired_trial_overlap(&sampler.trial_up, &up);
            walker.weight *=
                r_up.diagonal().product() * r_down.diagonal().product() * (new_overlap + floor)
                    / (old_overlap + floor);
            walker.up = up;
            walker.down = down;
            if let Some(path) = &mut walker.back_path {
                path.fields.push(fields.into());
            }
        }
        sampler.control_population(rng);
    }

    // Normalization makes the paired product the square of the up overlap.
    fn paired_trial_overlap(trial_up: &DMatrix<f64>, up: &DMatrix<f64>) -> f64 {
        overlap(trial_up, up).powi(2)
    }

    struct ReplayProbe {
        double: f64,
        energy: f64,
        ancestors: f64,
        overlaps_below_one_percent: usize,
        double_below_minus_one: usize,
        minimum_double: f64,
        join_tail: f64,
        ancestor_tail: f64,
    }

    fn probe_paired_trial(seed: u64, control: PopulationControl, floor: f64) -> ReplayProbe {
        use std::collections::HashSet;

        const WALKERS: usize = 768;
        const DEPTH: usize = 96;
        const BLOCKS: usize = 16;
        let graph = CsrGraph::square(2, 2, false).unwrap();
        let model = HubbardModel::new(graph, 1.0, 2.0, 0.0, 0.1, 4).unwrap();
        let mut sampler = AfqmcSampler::with_paired_staggered_trial(model, WALKERS, 0.5)
            .unwrap()
            .with_population_control(control);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut advance = |sampler: &mut AfqmcSampler, sweeps: usize| {
            for _ in 0..sweeps {
                if floor == 0.0 {
                    sampler.sweep(&mut rng);
                } else {
                    norm_guided_sweep(sampler, &mut rng, floor);
                }
            }
        };
        advance(&mut sampler, 240);
        let mut result = ReplayProbe {
            double: 0.0,
            energy: 0.0,
            ancestors: 0.0,
            overlaps_below_one_percent: 0,
            double_below_minus_one: 0,
            minimum_double: f64::INFINITY,
            join_tail: 0.0,
            ancestor_tail: 0.0,
        };
        for _ in 0..BLOCKS {
            let initial_count = sampler.walkers.len();
            for walker in &mut sampler.walkers {
                walker.back_path = Some(BackPath::start(&walker.up, &walker.down));
            }
            advance(&mut sampler, DEPTH);
            let mut ancestors = HashSet::new();
            let (mut norm, mut energy_sum, mut double_sum) = (0.0, 0.0, 0.0);
            let (mut join_tail, mut ancestor_tail) = (0.0, 0.0);
            for walker in &sampler.walkers {
                let path = walker.back_path.as_ref().unwrap();
                assert_eq!(path.fields.len(), DEPTH);
                ancestors.insert(Arc::as_ptr(&path.right));
                let mut up = sampler.trial_up.clone();
                let mut down = sampler.trial_down.clone();
                for fields in path.fields.iter().rev() {
                    up = (slice_matrix(&sampler.model, 1.0, fields).transpose() * up)
                        .qr()
                        .q();
                    down = (slice_matrix(&sampler.model, -1.0, fields).transpose() * down)
                        .qr()
                        .q();
                }
                let join = paired_trial_overlap(&up, &path.right.0);
                let ancestor = paired_trial_overlap(&sampler.trial_up, &path.right.0);
                let up = mixed_green(&up, &path.right.0).expect("finite replay overlap");
                let down = mixed_green(&down, &path.right.1).expect("finite replay overlap");
                let double = double_occupancy(&up, &down, 4);
                let endpoint = paired_trial_overlap(&sampler.trial_up, &walker.up);
                let weight = walker.weight * endpoint / (endpoint + floor);
                norm += weight;
                double_sum += weight * double;
                if join < 0.01 {
                    join_tail += weight * double;
                }
                if ancestor < 0.01 {
                    ancestor_tail += weight * double;
                }
                energy_sum += weight * sampler.mixed_energy(&up, &down) / 4.0;
                result.overlaps_below_one_percent += usize::from(endpoint < 0.01);
                result.double_below_minus_one += usize::from(double < -1.0);
                result.minimum_double = result.minimum_double.min(double);
            }
            let (double, energy) = (double_sum / norm, energy_sum / norm);
            if floor == 0.0 {
                let production = sampler.back_propagated_observables(&[]).unwrap();
                assert!((double - production.double_occupancy).abs() < 1e-12);
                assert!((energy - production.energy / 4.0).abs() < 1e-12);
            }
            result.join_tail += join_tail / norm / BLOCKS as f64;
            result.ancestor_tail += ancestor_tail / norm / BLOCKS as f64;
            result.double += double / BLOCKS as f64;
            result.energy += energy / BLOCKS as f64;
            result.ancestors += ancestors.len() as f64 / initial_count as f64 / BLOCKS as f64;
        }
        result
    }

    // Shares the exact four-site replay window in the fermion integration test:
    // ancestor times 6 + 2.4 k, k = 0..15, and bra projection time 2.4.
    // Tail counts include shared descendants. Errors use independent replica means.
    #[test]
    #[ignore = "release diagnostic averaging 16 replay blocks over eight replicas"]
    fn paired_trial_four_site_replay_tail_diagnostic() {
        const EXACT_DOUBLE: f64 = 0.114_730_954_621_934;
        let compare = |control, floor| {
            let replicas = std::thread::scope(|scope| {
                (12001..12009)
                    .map(|seed| scope.spawn(move || probe_paired_trial(seed, control, floor)))
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|replica| replica.join().unwrap())
                    .collect::<Vec<_>>()
            });
            let summary = |metric: fn(&ReplayProbe) -> f64| {
                let n = replicas.len() as f64;
                let mean = replicas.iter().map(metric).sum::<f64>() / n;
                let variance = replicas
                    .iter()
                    .map(|r| (metric(r) - mean).powi(2))
                    .sum::<f64>();
                (mean, (variance / (n * (n - 1.0))).sqrt())
            };
            let (double, error) = summary(|r| r.double);
            println!(
                "D contributions at O<.01: join={:?}, trial vs ancestor={:?}",
                summary(|r| r.join_tail),
                summary(|r| r.ancestor_tail)
            );
            let ancestors = summary(|r| r.ancestors);
            let energy = summary(|r| r.energy);
            let small = replicas
                .iter()
                .map(|r| r.overlaps_below_one_percent)
                .sum::<usize>();
            let tail = replicas
                .iter()
                .map(|r| r.double_below_minus_one)
                .sum::<usize>();
            let minimum = replicas
                .iter()
                .map(|r| r.minimum_double)
                .reduce(f64::min)
                .unwrap();
            println!(
                "{control:?} floor={floor}: D={double:.9} ± {error:.9}, D−exact={:+.9}, \
                 E={energy:?}, ancestor fraction={ancestors:?}, O<.01={small}, D<−1={tail}, min D={minimum:.6}",
                double - EXACT_DOUBLE,
            );
            assert!(double.is_finite() && error.is_finite());
            assert!(energy.0.is_finite() && energy.1.is_finite());
        };
        compare(PopulationControl::Resample, 0.0);
        compare(PopulationControl::Comb, 0.0);
        compare(PopulationControl::Resample, 0.01);
        compare(PopulationControl::Resample, 1.0);
    }

    #[test]
    fn absorbing_path_drops_node_crossings_and_free_projection_keeps_them() {
        let graph = CsrGraph::chain(2, false).unwrap();
        let model = HubbardModel::new(graph, 1.0, 4.0, 0.0, 0.25, 2).unwrap();
        let mut legacy = AfqmcSampler::with_constraint(model, 1, Constraint::Path).unwrap();
        legacy.walkers[0].up = DMatrix::from_column_slice(2, 1, &[1.0, -0.99]);
        let crossing_seed = (0..32)
            .find(|&seed| {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
                let mut sampler = legacy.clone();
                sampler.sweep(&mut rng);
                sampler.path_acceptance() == 0.0
            })
            .expect("a Hirsch field crosses the overlap node");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(crossing_seed);
        legacy.sweep(&mut rng);
        assert_eq!(legacy.walkers.len(), 1);
        assert!(legacy.current_energy().is_finite());

        for control in [PopulationControl::Resample, PopulationControl::Comb] {
            let absorbing = legacy
                .clone()
                .with_absorbing_path()
                .unwrap()
                .with_population_control(control);
            let mut constrained = absorbing.clone();
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(crossing_seed);
            constrained.sweep(&mut rng);
            assert!(constrained.walkers.is_empty());
            assert!(constrained.current_energy().is_nan());
            assert!(constrained
                .sample_back_propagated(&mut rng, 1, &[])
                .is_err());

            let mut free = absorbing.with_free_projection().unwrap();
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(crossing_seed);
            free.sweep(&mut rng);
            assert_eq!(free.walkers.len(), 1);
            assert_eq!(free.walkers[0].weight, -1.0);
            assert!(free.current_energy().is_finite());
        }
    }
}
