//! Carlo.rs adapter for finite-temperature Hubbard DQMC.
//!
//! # Parameters
//!
//! DQMC shares the Hubbard model parameters (`beta`, `U`, `t`, `mu`, `slices`,
//! `topology`, ...) with the other fermion adapters and adds three:
//!
//! - `stabilize` (bool, default `false`): QR re-orthogonalize the propagator
//!   products, which low temperatures need once `B_{L-1}..B_0` becomes
//!   ill-conditioned.
//! - `update_path` (`reference` / `recompute` / `cached`, default `reference`):
//!   which propagator-product schedule the sampler maintains. The reference
//!   path rebuilds both prefix and suffix chains after every accepted flip; the
//!   cached path keeps the slice matrices plus interval suffix checkpoints and
//!   applies the product update once per slice block (see [`DqmcSampler`] and
//!   `tests/fermion/dqmc.rs`).
//! - `anchor_interval` (`usize`, default [`DEFAULT_ANCHOR_INTERVAL`]): checkpoint
//!   spacing of the cached suffix products. It is rejected unless
//!   `update_path = cached`, because silently ignoring a tuning knob is a
//!   configuration bug rather than a default.
//!
//! The reference path stays the default: omitting both parameters leaves the
//! trajectories, the observable set, and the characterization hashes
//! unchanged. With `stabilize = false` the cached path performs the same
//! floating-point operations in the same order, so it reproduces the reference
//! trajectory bitwise and switching is purely a performance choice; with
//! `stabilize = true` it is a distinct (but ED-anchored) arithmetic path.
//!
//! # Observables
//!
//! `DqmcAverageSign`, `DqmcDensitySigned`, `DqmcDoubleOccupancySigned`,
//! `DqmcEnergySigned`, and `DqmcAcceptance` are always recorded, plus
//! `DqmcGreenCorrelationSigned` when `green_a`/`green_b` are given. The cached
//! path adds three diagnostics and never renames an existing column:
//!
//! - `DqmcCacheAnchorInterval`: active checkpoint spacing (`anchor_interval`);
//! - `DqmcCacheAnchorRebuilds`: suffix-checkpoint rebuilds since the previous
//!   measurement. One sweep refreshes the up and the down checkpoints, so the
//!   steady value is 2; singular rank-one recoveries add extra rebuilds. The
//!   counters are reset when the measurement phase starts, so thermalization
//!   never inflates the first sample;
//! - `DqmcCacheGreenDrift`: `max |G_cached - G_fresh|` at the most recent
//!   equal-time Green's function re-factorization, i.e. the accumulated
//!   Sherman-Morrison rounding error.
//!
//! # Sign treatment
//!
//! The sampled weight is `|det|`; every physical observable is multiplied by
//! the sign of `det_up * det_down` and reported with the `DqmcAverageSign`
//! denominator, as before.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params, RunPhase};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::adapters::carlo::{reject_unknown_keys, required};
use crate::capabilities::determinant::{DeterminantPath, MatrixError};
use crate::graph::{CsrGraph, EdgeSpec};

use super::afqmc::AfqmcSampler;
use super::ctaux::LatticeAuxSampler;
use super::ctint::CtintLatticeSampler;
use super::dqmc::{DqmcSampler, DEFAULT_ANCHOR_INTERVAL};
use super::hubbard::HubbardModel;

/// Adapter-side bookkeeping of the opt-in cached product path.
///
/// Present only when the sampler actually runs the cached path, so the
/// diagnostics are emitted only for the configuration that produces them.
struct CacheDiagnostics {
    anchor_interval: usize,
    /// Checkpoint rebuilds already reported, so each measurement records the
    /// rebuilds of its own interval instead of a monotonically growing count.
    anchor_rebuilds: u64,
}

/// Runnable Hubbard DQMC.
pub struct DqmcHubbard {
    sampler: DqmcSampler,
    #[cfg(feature = "hdf5")]
    initial: Xoshiro256PlusPlus,
    #[cfg(feature = "hdf5")]
    steps: u64,
    #[cfg(feature = "hdf5")]
    reset_at: Option<u64>,
    green_probe: Option<(f64, usize, usize)>,
    cache_diagnostics: Option<CacheDiagnostics>,
}

impl DqmcHubbard {
    /// Construct from a validated model and a seeded RNG.
    ///
    /// The reference product path is used; select the cached path with
    /// [`DqmcHubbard::with_update_path`] or `update_path = cached`.
    pub fn new(model: HubbardModel, rng: &mut Xoshiro256PlusPlus) -> Result<Self, MatrixError> {
        Self::with_update_path(
            model,
            rng,
            DeterminantPath::Recompute,
            DEFAULT_ANCHOR_INTERVAL,
            false,
        )
    }

    /// Construct with an explicit product-cache strategy.
    ///
    /// `anchor_interval` is the checkpoint spacing of the cached suffix
    /// products (at least one) and is ignored by the reference path.
    /// `stabilize` re-orthogonalizes the products with QR.
    pub fn with_update_path(
        model: HubbardModel,
        rng: &mut Xoshiro256PlusPlus,
        path: DeterminantPath,
        anchor_interval: usize,
        stabilize: bool,
    ) -> Result<Self, MatrixError> {
        #[cfg(feature = "hdf5")]
        let initial = rng.clone();
        let sampler = DqmcSampler::with_update_path(model, rng, path, anchor_interval, stabilize)?;
        let cache_diagnostics = match sampler.update_path() {
            DeterminantPath::Cached => Some(CacheDiagnostics {
                anchor_interval: sampler.anchor_interval(),
                anchor_rebuilds: sampler.counters().anchor_rebuilds,
            }),
            DeterminantPath::Recompute => None,
        };
        Ok(Self {
            sampler,
            #[cfg(feature = "hdf5")]
            initial,
            #[cfg(feature = "hdf5")]
            steps: 0,
            #[cfg(feature = "hdf5")]
            reset_at: None,
            green_probe: None,
            cache_diagnostics,
        })
    }

    /// Current sampler state.
    pub fn sampler(&self) -> &DqmcSampler {
        &self.sampler
    }
}

#[cfg(feature = "hdf5")]
impl DqmcHubbard {
    fn identity(&self) -> Vec<u8> {
        use crate::capabilities::snapshot::State;
        let mut out = b"DqmcHubbard".to_vec();
        self.sampler.model().checkpoint_identity(&mut out);
        self.sampler.update_path().is_cached().put(&mut out);
        self.sampler.anchor_interval().put(&mut out);
        self.sampler.is_stabilized().put(&mut out);
        self.green_probe.is_some().put(&mut out);
        if let Some((spin, i, j)) = self.green_probe {
            spin.put(&mut out);
            [i, j].put(&mut out);
        }
        out
    }
    fn verify_legacy_layouts(
        &self,
        legacy: &crate::adapters::carlo::Replay,
        bytes: &[u8],
    ) -> Result<(), CarloError> {
        use crate::adapters::carlo::verify_state;

        let model = self.sampler.model();
        let original = super::hubbard::ReplayV1Model(model);
        if self.legacy_bytes(legacy, &original)? != bytes {
            verify_state(self.legacy_bytes(legacy, model)?, bytes)?;
        }
        Ok(())
    }

    fn legacy_bytes(
        &self,
        history: &crate::adapters::carlo::Replay,
        model: &impl std::fmt::Debug,
    ) -> Result<Vec<u8>, CarloError> {
        let s = &self.sampler;
        let state = format!(
            "{:?} {:?} {:?} {} {} {:?} {:?} {:?} {:?}",
            model,
            self.green_probe,
            s.update_path(),
            s.anchor_interval(),
            s.is_stabilized(),
            s.fields(),
            s.counters(),
            s.acceptance(),
            s.measure()
        );
        let reported = self.cache_diagnostics.as_ref().map(|d| d.anchor_rebuilds);
        serde_json::to_vec(&(&self.initial, self.reset_at, reported, history.save(state)?))
            .map_err(crate::adapters::carlo::corrupt)
    }
}
impl MonteCarlo for DqmcHubbard {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
        #[cfg(feature = "hdf5")]
        {
            self.steps += 1;
        }
    }

    #[cfg(feature = "hdf5")]
    crate::adapters::carlo::direct_checkpoint!("DqmcHubbard");

    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        crate::adapters::carlo::Clock {
            steps: self.steps,
            reset: self.reset_at,
            reported: self.cache_diagnostics.as_ref().map(|d| d.anchor_rebuilds),
        }
        .encode(&self.identity(), &self.sampler)
    }

    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        use crate::adapters::carlo::{corrupt, Replay};
        if !bytes.starts_with(b"[") {
            let s = &self.sampler;
            let mut candidate = Self::with_update_path(
                s.model().clone(),
                &mut self.initial.clone(),
                s.update_path(),
                s.anchor_interval(),
                s.is_stabilized(),
            )
            .map_err(corrupt)?;
            candidate.green_probe = self.green_probe;

            let clock = crate::adapters::carlo::Clock::decode(
                bytes,
                &self.identity(),
                &mut candidate.sampler,
            )?;
            candidate.steps = clock.steps;
            if !candidate.sampler.valid_clock(clock.steps) {
                return Err(corrupt("inconsistent DqmcHubbard state or clock"));
            }
            candidate.reset_at = clock.reset;
            match (&mut candidate.cache_diagnostics, clock.reported) {
                (Some(diag), Some(n)) if n <= candidate.sampler.counters().anchor_rebuilds => {
                    diag.anchor_rebuilds = n
                }
                (None, None) => {}
                _ => return Err(corrupt("invalid DQMC diagnostic state")),
            }
            *self = candidate;
            return Ok(());
        }
        let (mut initial, reset, reported, history): (
            Xoshiro256PlusPlus,
            Option<u64>,
            Option<u64>,
            Vec<u8>,
        ) = serde_json::from_slice(bytes).map_err(corrupt)?;
        let s = &self.sampler;
        let mut candidate = Self::with_update_path(
            s.model().clone(),
            &mut initial,
            s.update_path(),
            s.anchor_interval(),
            s.is_stabilized(),
        )
        .map_err(corrupt)?;
        candidate.green_probe = self.green_probe;
        candidate.reset_at = reset;
        let legacy = Replay::load(&history, |step, rng| {
            if reset == Some(step) {
                candidate.sampler.reset_counters();
            }
            candidate.sampler.sweep(rng);
        })?;
        if reset == Some(legacy.steps) {
            candidate.sampler.reset_counters();
        }
        if reset.is_some_and(|step| step > legacy.steps || reported.is_none()) {
            return Err(corrupt("invalid DQMC reset point"));
        }
        if let (Some(d), Some(n)) = (&mut candidate.cache_diagnostics, reported) {
            if n > candidate.sampler.counters().anchor_rebuilds {
                return Err(corrupt("invalid DQMC rebuild count"));
            }
            d.anchor_rebuilds = n;
        }
        candidate.steps = legacy.steps;
        candidate.verify_legacy_layouts(&legacy, bytes)?;
        *self = candidate;
        Ok(())
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let observables = self.sampler.measure();
        let sign = observables.sign;
        ctx.measure("DqmcAverageSign", sign);
        ctx.measure("DqmcDensitySigned", sign * observables.density);
        ctx.measure(
            "DqmcDoubleOccupancySigned",
            sign * observables.double_occupancy,
        );
        ctx.measure("DqmcEnergySigned", sign * observables.energy);
        if let Some((spin, site_a, site_b)) = self.green_probe {
            let green = self.sampler.green_element(spin, site_a, site_b);
            ctx.measure("DqmcGreenCorrelationSigned", sign * green);
        }
        ctx.measure("DqmcAcceptance", self.sampler.acceptance());
        if let Some(diagnostics) = self.cache_diagnostics.as_mut() {
            let counters = self.sampler.counters();
            ctx.measure(
                "DqmcCacheAnchorInterval",
                diagnostics.anchor_interval as f64,
            );
            ctx.measure(
                "DqmcCacheAnchorRebuilds",
                counters
                    .anchor_rebuilds
                    .saturating_sub(diagnostics.anchor_rebuilds) as f64,
            );
            diagnostics.anchor_rebuilds = counters.anchor_rebuilds;
            ctx.measure("DqmcCacheGreenDrift", counters.last_green_drift);
        }
    }

    /// Restart the cached-path diagnostics at the production boundary, so the
    /// first measured rebuild count covers one measurement sweep instead of the
    /// whole thermalization phase.
    fn on_phase_start(&mut self, phase: RunPhase, _ctx: &mut Context<Self::Rng>) {
        if phase != RunPhase::Measurement {
            return;
        }
        if let Some(diagnostics) = self.cache_diagnostics.as_mut() {
            #[cfg(feature = "hdf5")]
            {
                self.reset_at = Some(self.steps);
            }
            self.sampler.reset_counters();
            diagnostics.anchor_rebuilds = 0;
        }
    }

    fn name(&self) -> &'static str {
        "DqmcHubbard"
    }
}

/// Every parameter key the adapters in this module read.
///
/// The entry points here share one parameter grammar, so a key that is
/// valid for a sibling adapter is not a typo. Anything outside this list
/// would be silently ignored by the shared helpers, which is exactly the
/// failure mode [`reject_unknown_keys`] exists to close.
const FERMION_KNOWN_KEYS: &[&str] = &[
    "K",
    "L",
    "Lx",
    "Ly",
    "U",
    "adjacency",
    "anchor_interval",
    "beta",
    "delta_tau",
    "edges",
    "green_a",
    "green_b",
    "green_spin",
    "mu",
    "n_sites",
    "pbc",
    "proposals_per_sweep",
    "slices",
    "stabilize",
    "t",
    "topology",
    "update_path",
    "walkers",
];

impl FromParams for DqmcHubbard {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let model = hubbard_from_params(params)?;
        let green_probe = green_probe(params, &model)?;
        let path = dqmc_update_path(params)?;
        let anchor_interval = dqmc_anchor_interval(params, path)?;
        let stabilize = params.get::<bool>("stabilize").unwrap_or(false);
        let mut solver = Self::with_update_path(model, rng, path, anchor_interval, stabilize)
            .map_err(matrix_error)?;
        solver.green_probe = green_probe;
        Ok(solver)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        reject_unknown_keys(params, FERMION_KNOWN_KEYS)?;
        hubbard_validate(params)?;
        let path = dqmc_update_path(params)?;
        dqmc_anchor_interval(params, path)?;
        Ok(())
    }
}

/// Product-cache path selected by `update_path`, or the reference path when the
/// parameter is absent.
fn dqmc_update_path(params: &Params) -> Result<DeterminantPath, CarloError> {
    let Some(raw) = params.get::<String>("update_path") else {
        return Ok(DeterminantPath::Recompute);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "reference" | "recompute" => Ok(DeterminantPath::Recompute),
        "cached" => Ok(DeterminantPath::Cached),
        "" => Err(CarloError::InvalidConfig {
            field: "update_path".into(),
            reason: "expected `reference` or `cached`; the parameter is empty".into(),
        }),
        other => Err(CarloError::InvalidConfig {
            field: "update_path".into(),
            reason: format!("expected `reference` or `cached`, got `{other}`"),
        }),
    }
}

/// Checkpoint spacing of the cached suffix products.
///
/// Absent means [`DEFAULT_ANCHOR_INTERVAL`]. Zero, unparsable values, and any
/// value supplied together with the reference path are rejected: the sampler
/// would clamp or ignore them, and a silently ignored tuning parameter hides
/// configuration mistakes.
fn dqmc_anchor_interval(params: &Params, path: DeterminantPath) -> Result<usize, CarloError> {
    let Some(raw) = params.get::<String>("anchor_interval") else {
        return Ok(DEFAULT_ANCHOR_INTERVAL);
    };
    let anchor_interval = raw
        .trim()
        .parse::<usize>()
        .map_err(|_| CarloError::InvalidConfig {
            field: "anchor_interval".into(),
            reason: format!("expected a positive integer, got `{raw}`"),
        })?;
    if anchor_interval == 0 {
        return Err(CarloError::InvalidConfig {
            field: "anchor_interval".into(),
            reason: "must be at least 1".into(),
        });
    }
    if path != DeterminantPath::Cached {
        return Err(CarloError::InvalidConfig {
            field: "anchor_interval".into(),
            reason: format!(
                "only meaningful with update_path = cached, got update_path = reference \
                 (drop anchor_interval or set update_path = cached; {anchor_interval} was ignored)"
            ),
        });
    }
    Ok(anchor_interval)
}

/// Runnable lattice CT-INT for the Hubbard model.
///
/// Observables (all per measurement, sign weighted where the series is signed):
///
/// - `CtintAverageSign` - `(-1)^order`, whose mean is `Z(U, mu) / Z(-U, mu)`;
/// - `CtintExpansionOrder` - the expansion order `k`;
/// - `CtintDoubleOccupancySigned` - `-sign * k / (beta U sites)`, i.e. the
///   double occupancy per site after dividing by `CtintAverageSign`;
/// - `CtintParticleNumberSigned`, `CtintKineticEnergySigned`,
///   `CtintEnergySigned` - `sign * <N>`, `sign * <K>`, `sign * <E>` from the
///   equal-time Green function, again physical after dividing by the mean sign;
/// - `CtintAcceptance` - accepted / proposed moves.
pub struct CtintHubbard {
    sampler: CtintLatticeSampler,
}

impl CtintHubbard {
    /// Construct from a validated model.
    pub fn new(model: HubbardModel, proposals_per_sweep: usize) -> Result<Self, String> {
        Ok(Self {
            sampler: CtintLatticeSampler::new(model, proposals_per_sweep)?,
        })
    }

    /// Current sampler state.
    pub fn sampler(&self) -> &CtintLatticeSampler {
        &self.sampler
    }
}

impl MonteCarlo for CtintHubbard {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let order = self.sampler.order() as f64;
        let sign = self.sampler.sign();
        ctx.measure("CtintAverageSign", sign);
        ctx.measure("CtintExpansionOrder", order);
        ctx.measure(
            "CtintDoubleOccupancySigned",
            -sign * self.sampler.double_occupancy(),
        );
        // The Dyson inversion fails only for a numerically singular vertex
        // matrix, which has zero weight and is therefore never accepted; skip
        // the derived columns instead of recording a fabricated value.
        if let Some(observables) = self.sampler.observables() {
            ctx.measure(
                "CtintParticleNumberSigned",
                sign * observables.particle_number,
            );
            ctx.measure(
                "CtintKineticEnergySigned",
                sign * observables.kinetic_energy,
            );
            ctx.measure("CtintEnergySigned", sign * observables.energy);
        }
        ctx.measure("CtintAcceptance", self.sampler.acceptance());
    }

    fn name(&self) -> &'static str {
        "CtintHubbard"
    }
}

impl FromParams for CtintHubbard {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let model = hubbard_from_params(params)?;
        let proposals = params.get::<usize>("proposals_per_sweep").unwrap_or(16);
        Self::new(model, proposals).map_err(ctint_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        reject_unknown_keys(params, FERMION_KNOWN_KEYS)?;
        hubbard_validate(params)?;
        let interaction = params.get::<f64>("U").unwrap_or(1.0);
        if !interaction.is_finite() || interaction <= 0.0 {
            return Err(CarloError::InvalidConfig {
                field: "U".into(),
                reason: format!("CT-INT requires U > 0, got {interaction}"),
            });
        }
        if params.get::<usize>("proposals_per_sweep").unwrap_or(16) == 0 {
            return Err(CarloError::InvalidConfig {
                field: "proposals_per_sweep".into(),
                reason: "must be at least 1".into(),
            });
        }
        Ok(())
    }
}

/// Runnable lattice CT-AUX for the Hubbard model.
pub struct CtauxHubbard {
    sampler: LatticeAuxSampler,
}

impl CtauxHubbard {
    /// Use the model's mu directly for U (n_up - 1/2)(n_down - 1/2).
    /// CtauxInteractionEnergySigned retains the order estimator without U/4.
    pub fn new(
        model: HubbardModel,
        k_parameter: f64,
        proposals_per_sweep: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            sampler: LatticeAuxSampler::new(model, k_parameter, proposals_per_sweep)?,
        })
    }

    /// Current sampler state.
    pub fn sampler(&self) -> &LatticeAuxSampler {
        &self.sampler
    }
}

impl MonteCarlo for CtauxHubbard {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let order = self.sampler.order() as f64;
        let sign = self.sampler.sign();
        ctx.measure("CtauxAverageSign", sign);
        ctx.measure("CtauxExpansionOrder", order);
        ctx.measure(
            "CtauxInteractionEnergySigned",
            sign * self.sampler.interaction_energy(),
        );
        ctx.measure("CtauxAcceptance", self.sampler.acceptance());
    }

    fn name(&self) -> &'static str {
        "CtauxHubbard"
    }
}

impl FromParams for CtauxHubbard {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let beta = required::<f64>(params, "beta")?;
        let interaction = params.get::<f64>("U").unwrap_or(1.0);
        let hopping = params.get::<f64>("t").unwrap_or(1.0);
        let chemical_potential = params.get::<f64>("mu").unwrap_or(0.0);
        let slices = params.get::<usize>("slices").unwrap_or(2);
        let graph = graph_from_params(params)?;
        let sites = graph.site_count() as f64;
        let k_parameter = params
            .get::<f64>("K")
            .unwrap_or(0.5 * interaction * beta * sites);
        let model = HubbardModel::new(
            graph,
            hopping,
            interaction,
            chemical_potential,
            beta,
            slices,
        )
        .map_err(model_error)?;
        let proposals = params.get::<usize>("proposals_per_sweep").unwrap_or(16);
        Self::new(model, k_parameter, proposals).map_err(ctaux_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        reject_unknown_keys(params, FERMION_KNOWN_KEYS)?;
        hubbard_validate(params)?;
        let interaction = params.get::<f64>("U").unwrap_or(1.0);
        if !interaction.is_finite() || interaction <= 0.0 {
            return Err(CarloError::InvalidConfig {
                field: "U".into(),
                reason: format!("CT-AUX requires U > 0, got {interaction}"),
            });
        }
        if let Some(k_parameter) = params.get::<f64>("K") {
            if !k_parameter.is_finite() || k_parameter <= 0.0 {
                return Err(CarloError::InvalidConfig {
                    field: "K".into(),
                    reason: format!("must be finite and positive, got {k_parameter}"),
                });
            }
        }
        if params.get::<usize>("proposals_per_sweep").unwrap_or(16) == 0 {
            return Err(CarloError::InvalidConfig {
                field: "proposals_per_sweep".into(),
                reason: "must be at least 1".into(),
            });
        }
        Ok(())
    }
}

/// Runnable constrained-path AFQMC for the Hubbard model.
pub struct AfqmcHubbard {
    sampler: AfqmcSampler,
}

impl AfqmcHubbard {
    /// Construct from a validated model and walker population.
    pub fn new(model: HubbardModel, walkers: usize) -> Result<Self, String> {
        Ok(Self {
            sampler: AfqmcSampler::new(model, walkers)?,
        })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &AfqmcSampler {
        &self.sampler
    }
}

impl MonteCarlo for AfqmcHubbard {
    type Rng = Xoshiro256PlusPlus;

    /// One imaginary-time projection step.
    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.measure("AfqmcEnergy", self.sampler.current_energy());
        ctx.measure("AfqmcDensity", self.sampler.current_density());
        ctx.measure(
            "AfqmcDoubleOccupancy",
            self.sampler.current_double_occupancy(),
        );
        ctx.measure("AfqmcPopulation", self.sampler.population() as f64);
    }

    fn name(&self) -> &'static str {
        "AfqmcHubbard"
    }
}

impl FromParams for AfqmcHubbard {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let (model, walkers) = afqmc_from_params(params)?;
        Self::new(model, walkers).map_err(afqmc_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        reject_unknown_keys(params, FERMION_KNOWN_KEYS)?;
        afqmc_from_params(params).map(|_| ())
    }
}

fn afqmc_from_params(params: &Params) -> Result<(HubbardModel, usize), CarloError> {
    let delta_tau = params.get::<f64>("delta_tau").unwrap_or(0.025);
    if !delta_tau.is_finite() || delta_tau <= 0.0 {
        return Err(CarloError::InvalidConfig {
            field: "delta_tau".into(),
            reason: "must be finite and positive".into(),
        });
    }
    let walkers = params.get::<usize>("walkers").unwrap_or(200);
    if walkers == 0 {
        return Err(CarloError::InvalidConfig {
            field: "walkers".into(),
            reason: "must be at least 1".into(),
        });
    }
    let interaction = params.get::<f64>("U").unwrap_or(1.0);
    if !interaction.is_finite() || interaction < 0.0 {
        return Err(CarloError::InvalidConfig {
            field: "U".into(),
            reason: "must be finite and non-negative".into(),
        });
    }
    let hopping = params.get::<f64>("t").unwrap_or(1.0);
    let chemical_potential = params.get::<f64>("mu").unwrap_or(0.0);
    let graph = graph_from_params(params)?;
    // The AFQMC only reads `delta_tau`; beta/slices are placeholders.
    let model = HubbardModel::new(
        graph,
        hopping,
        interaction,
        chemical_potential,
        2.0 * delta_tau,
        2,
    )
    .map_err(model_error)?;
    Ok((model, walkers))
}

fn afqmc_error(error: String) -> CarloError {
    CarloError::InvalidConfig {
        field: "afqmc_hubbard".into(),
        reason: error,
    }
}

fn ctaux_error(error: String) -> CarloError {
    CarloError::InvalidConfig {
        field: "ctaux_hubbard".into(),
        reason: error,
    }
}

fn hubbard_from_params(params: &Params) -> Result<HubbardModel, CarloError> {
    let beta = required::<f64>(params, "beta")?;
    let interaction = params.get::<f64>("U").unwrap_or(1.0);
    let hopping = params.get::<f64>("t").unwrap_or(1.0);
    let chemical_potential = params.get::<f64>("mu").unwrap_or(0.0);
    let slices = params.get::<usize>("slices").unwrap_or(16);
    let graph = graph_from_params(params)?;
    HubbardModel::new(
        graph,
        hopping,
        interaction,
        chemical_potential,
        beta,
        slices,
    )
    .map_err(model_error)
}

fn green_probe(
    params: &Params,
    model: &HubbardModel,
) -> Result<Option<(f64, usize, usize)>, CarloError> {
    let (Some(site_a), Some(site_b)) = (
        params.get::<usize>("green_a"),
        params.get::<usize>("green_b"),
    ) else {
        if params.get::<usize>("green_a").is_some() || params.get::<usize>("green_b").is_some() {
            return Err(CarloError::InvalidConfig {
                field: "green_a/green_b".into(),
                reason: "both green_a and green_b are required".into(),
            });
        }
        return Ok(None);
    };
    let spin = params.get::<f64>("green_spin").unwrap_or(1.0);
    if spin != 1.0 && spin != -1.0 {
        return Err(CarloError::InvalidConfig {
            field: "green_spin".into(),
            reason: format!("must be +1 or -1, got {spin}"),
        });
    }
    if site_a >= model.site_count() || site_b >= model.site_count() {
        return Err(CarloError::InvalidConfig {
            field: "green_a/green_b".into(),
            reason: format!(
                "sites must be below {}, got {site_a} and {site_b}",
                model.site_count()
            ),
        });
    }
    Ok(Some((spin, site_a, site_b)))
}

fn hubbard_validate(params: &Params) -> Result<(), CarloError> {
    let beta = required::<f64>(params, "beta")?;
    if !beta.is_finite() || beta <= 0.0 {
        return Err(CarloError::InvalidConfig {
            field: "beta".into(),
            reason: format!("must be finite and positive, got {beta}"),
        });
    }
    let interaction = params.get::<f64>("U").unwrap_or(1.0);
    if !interaction.is_finite() || interaction < 0.0 {
        return Err(CarloError::InvalidConfig {
            field: "U".into(),
            reason: format!("must be finite and non-negative, got {interaction}"),
        });
    }
    let slices = params.get::<usize>("slices").unwrap_or(16);
    if slices < 2 {
        return Err(CarloError::InvalidConfig {
            field: "slices".into(),
            reason: "Trotter slices must be at least 2".into(),
        });
    }
    Ok(())
}

fn ctint_error(error: String) -> CarloError {
    CarloError::InvalidConfig {
        field: "ctint_hubbard".into(),
        reason: error,
    }
}

fn model_error(error: String) -> CarloError {
    CarloError::InvalidConfig {
        field: "hubbard".into(),
        reason: error,
    }
}

fn matrix_error(error: MatrixError) -> CarloError {
    CarloError::InvalidConfig {
        field: "dqmc".into(),
        reason: error.to_string(),
    }
}

fn graph_from_params(params: &Params) -> Result<CsrGraph, CarloError> {
    let topology = params
        .get::<String>("topology")
        .unwrap_or_else(|| "chain".into())
        .to_ascii_lowercase();
    let periodic = params.get::<bool>("pbc").unwrap_or(true);
    let graph = match topology.as_str() {
        "chain" => CsrGraph::chain(params.get::<usize>("L").unwrap_or(8), periodic),
        "square" => {
            let width = params
                .get::<usize>("Lx")
                .or_else(|| params.get::<usize>("L"))
                .unwrap_or(8);
            let height = params
                .get::<usize>("Ly")
                .or_else(|| params.get::<usize>("L"))
                .unwrap_or(width);
            CsrGraph::square(width, height, periodic)
        }
        "edges" => {
            let n_sites = required::<usize>(params, "n_sites")?;
            let raw = params
                .get::<String>("edges")
                .ok_or_else(|| CarloError::InvalidConfig {
                    field: "edges".into(),
                    reason: "missing edge list".into(),
                })?;
            CsrGraph::from_edges(n_sites, parse_edges(&raw)?)
        }
        "adjacency" => {
            let raw =
                params
                    .get::<String>("adjacency")
                    .ok_or_else(|| CarloError::InvalidConfig {
                        field: "adjacency".into(),
                        reason: "missing adjacency rows".into(),
                    })?;
            CsrGraph::from_adjacency(&parse_adjacency(&raw)?)
        }
        other => {
            return Err(CarloError::InvalidConfig {
                field: "topology".into(),
                reason: format!("unsupported topology `{other}`"),
            })
        }
    };
    graph.map_err(|error| CarloError::InvalidConfig {
        field: "geometry".into(),
        reason: error.to_string(),
    })
}

fn parse_edges(raw: &str) -> Result<Vec<EdgeSpec>, CarloError> {
    raw.split(',')
        .filter(|token| !token.trim().is_empty())
        .map(|token| {
            let (source, target) =
                token
                    .trim()
                    .split_once('-')
                    .ok_or_else(|| CarloError::InvalidConfig {
                        field: "edges".into(),
                        reason: format!("expected `source-target`, got `{token}`"),
                    })?;
            let source = source
                .trim()
                .parse::<usize>()
                .map_err(|_| CarloError::InvalidConfig {
                    field: "edges".into(),
                    reason: format!("cannot parse source `{source}`"),
                })?;
            let target = target
                .trim()
                .parse::<usize>()
                .map_err(|_| CarloError::InvalidConfig {
                    field: "edges".into(),
                    reason: format!("cannot parse target `{target}`"),
                })?;
            Ok(EdgeSpec::new(source, target))
        })
        .collect()
}

fn parse_adjacency(raw: &str) -> Result<Vec<Vec<usize>>, CarloError> {
    raw.split(';')
        .filter(|row| !row.trim().is_empty())
        .map(|row| {
            row.split(',')
                .filter(|token| !token.trim().is_empty())
                .map(|token| {
                    token
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| CarloError::InvalidConfig {
                            field: "adjacency".into(),
                            reason: format!("cannot parse neighbor `{token}`"),
                        })
                })
                .collect()
        })
        .collect()
}
