//! Carlo.rs adapters for the steady-state solvers.
//!
//! Three solvers share this module, one per validated steady-state algorithm:
//!
//! | adapter | algorithm | physics module |
//! | --- | --- | --- |
//! | [`SteadyTwoLevel`] | quantum-jump trajectories, built-in two-level model | [`super::two_level`] |
//! | [`KeldyshRealTime`] | real-time CT-INT on the closed Keldysh contour | [`super::keldysh`] |
//! | [`LindbladTrajectory`] | dense Lindblad quantum-jump trajectories | [`super::trajectory`] |
//!
//! # Solve-once semantics of [`KeldyshRealTime`]
//!
//! One [`KeldyshSampler::run`] call *is* a whole Monte Carlo job: it thermalises
//! the expansion order and then accumulates the reweighted Green-function ratios
//! over `measurements` sweeps. Repeating that per [`MonteCarlo::sweep`] would
//! multiply the cost by the number of scheduled sweeps without adding
//! statistics, so [`KeldyshRealTime`] **solves once and publishes a cache**:
//!
//! * the first [`MonteCarlo::sweep`] runs the full job;
//! * every later sweep is a no-op;
//! * [`MonteCarlo::measure`] republishes the cached [`KeldyshResult`], so every
//!   scheduled measurement is an identical sample of the *same* internal run.
//!
//! The variance therefore belongs to that single internal job, not to
//! independent repeats: `stderr` collapses to zero and the outer
//! [`carlo_rs::RunConfig`] thermalisation sweeps only delay the one solve. Drive
//! the accuracy through the internal budget (`thermalization`, `measurements`,
//! `bins`, `max_order`) and schedule the outer run with `measurement_sweeps = 1`.
//! The typed API ([`KeldyshRealTime::new`]) can also be given a pre-built
//! [`KeldyshModel`] and [`KeldyshProbe`] instead of going through [`Params`].
//!
//! # `Params` coverage of [`LindbladTrajectory`]
//!
//! [`FromParams`] covers exactly the three models selected by `model=two_level`,
//! `model=driven` and `model=chain` (operator content in the table below), which
//! keeps the parameter surface small and each build reproducible from a flat key
//! set. It is *not* a limit of the adapter: [`LindbladTrajectory::new`] accepts
//! any [`LindbladModel`] — any dimension, any Hermitian Hamiltonian, any list of
//! jump operators, including 16x16 complex matrices — so a caller that needs a
//! different generator builds it with the typed API and skips [`Params`]
//! entirely.
//!
//! # `KeldyshRealTime` parameters
//!
//! | key | type | default | meaning |
//! | --- | --- | --- | --- |
//! | `energy` | `f64` | `-0.3` | impurity level `epsilon_0` |
//! | `coupling` | `f64` | `0.8` | hybridisation `V` of every default bath level |
//! | `U` | `f64` | `0.0` | Hubbard interaction; `U = 0` is the exactly solvable anchor |
//! | `beta` | `f64` | `5.0` | inverse temperature |
//! | `max_time` | `f64` | `4.0` | contour length of each branch |
//! | `bath` | `eps:lambda,...` | `-1.0:coupling,1.0:coupling` | star-shaped bath levels |
//! | `origin` | `f64` | `0.8` | contour time `s0` at which `G^<(0)` is probed |
//! | `offsets` | `f64,...` | `0.0,0.5,1.0,1.5,2.0` | non-negative time differences probed for `G^<`/`G^>` |
//! | `thermalization` | `usize` | `200` | internal thermalisation sweeps |
//! | `measurements` | `usize` | `500` | internal measurement sweeps |
//! | `bins` | `usize` | `10` | internal bins of the error estimate |
//! | `max_order` | `usize` | `64` | internal maximum expansion order |
//!
//! The defaults above reproduce the validated `U = 0` anchor of
//! `tests/steady/keldysh.rs`. Published observables:
//!
//! | name | shape | value |
//! | --- | --- | --- |
//! | `KeldyshDensity` | scalar | `Re n`, the impurity occupation per spin |
//! | `KeldyshAveragePhase` | scalar | mean phase, `1` means no sign problem |
//! | `KeldyshOrder` | scalar | mean expansion order |
//! | `KeldyshAcceptance` | scalar | Metropolis acceptance rate |
//! | `KeldyshLesser` | array, one per offset | `Re G^<(dt)` |
//! | `KeldyshLesserImag` | array, one per offset | `Im G^<(dt)` |
//! | `KeldyshGreater` | array, one per offset | `Re G^>(dt)` |
//! | `KeldyshGreaterImag` | array, one per offset | `Im G^>(dt)` |
//!
//! [`carlo_rs`] accumulators are real, so each Green function is published as
//! a `Re`/`Im` pair of arrays; the complex estimates with their error bars stay
//! available through [`KeldyshRealTime::result`].
//!
//! # `LindbladTrajectory` parameters
//!
//! | key | type | default | meaning |
//! | --- | --- | --- | --- |
//! | `model` | enum | `two_level` | `two_level`, `driven` or `chain` |
//! | `dt` | `f64` | `0.01` | integration step, `dt * ||sum L^dag L||_2 <= 0.5` |
//! | `trajectories` | `usize` | `1` | trajectories per sweep, started in consecutive basis states |
//! | `steps` | `usize` | `10` | steps per trajectory and per sweep |
//! | `gamma` | `f64` | `0.1` | jump strength of the selected model |
//!
//! Model-specific keys:
//!
//! | `model` | keys | Hamiltonian | jump operators |
//! | --- | --- | --- | --- |
//! | `two_level` | `omega` (`1.0`) | `(omega/2) sigma_z` | `sqrt(gamma) sigma_-` |
//! | `driven` | `omega` (`1.0`), `drive` (`1.0`) | `(omega/2) sigma_z + (drive/2) sigma_x` | `sqrt(gamma) sigma_-` |
//! | `chain` | `sites` (`2`, `1..=8`), `hopping` (`1.0`) | open chain `-hopping sum_i (c^dag_i c_{i+1} + h.c.)` | `sqrt(gamma) c_i` per site |
//!
//! The two-level pair follows the module conventions of
//! [`super::trajectory`]: `sigma_z = diag(1, -1)`, `|g> = (1, 0)` and
//! `sigma_- = |g><e|`. The chain uses the Jordan-Wigner mapping of
//! `tests/steady/trajectory.rs` (site 0 is the most significant bit, open
//! boundary). A zero `gamma` drops the jump list instead of adding zero
//! operators, so a purely Hamiltonian run is expressible.
//!
//! Published observables:
//!
//! | name | shape | value |
//! | --- | --- | --- |
//! | `TrajectoryPopulation0` | scalar | population of the all-empty basis state |
//! | `TrajectoryPopulation1` | scalar | population of the one-particle sector (`index.count_ones() == 1`) |
//! | `TrajectoryEntropy` | scalar | von Neumann entropy, in nats, of the trajectory-averaged state |
//! | `TrajectoryJumpRate` | scalar | jumps per unit time during the last sweep |
//! | `TrajectoryNorm` | scalar | mean state norm, `1` means no norm loss |
//!
//! Single trajectories are pure, so `TrajectoryEntropy` measures the *mixedness
//! of the ensemble*: it is `0` for `trajectories = 1` and grows towards
//! `ln(dimension)` as the trajectories spread over the Hilbert space.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params, RunPhase};

use crate::adapters::carlo::reject_unknown_keys;
use nalgebra::{Complex, DMatrix, DVector};
use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;

use super::keldysh::{
    BathLevel, KeldyshConfig, KeldyshContour, KeldyshModel, KeldyshProbe, KeldyshResult,
    KeldyshSampler,
};
use super::trajectory::{von_neumann_entropy, LindbladModel, TrajectorySampler};
use super::{QuantumJumpSampler, SteadyError, TwoLevelModel};

/// Complex scalar of the dense Lindblad algebra.
type C = Complex<f64>;

/// Runnable steady-state two-level solver.
pub struct SteadyTwoLevel {
    sampler: QuantumJumpSampler,
}

impl SteadyTwoLevel {
    /// Construct from a validated model.
    pub fn new(model: TwoLevelModel) -> Result<Self, SteadyError> {
        Ok(Self {
            sampler: QuantumJumpSampler::new(model)?,
        })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &QuantumJumpSampler {
        &self.sampler
    }
}

impl MonteCarlo for SteadyTwoLevel {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.step(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.measure("SteadySigmaZ", self.sampler.sigma_z());
        ctx.measure("SteadySigmaX", self.sampler.sigma_x());
        ctx.measure("SteadyJumpRate", self.sampler.jump_rate());
        ctx.measure("SteadyNorm", self.sampler.norm());
    }

    fn name(&self) -> &'static str {
        "SteadyTwoLevel"
    }
}

/// Every parameter key the adapters in this module read.
///
/// The entry points here share one parameter grammar, so a key that is
/// valid for a sibling adapter is not a typo. Anything outside this list
/// would be silently ignored by the shared helpers, which is exactly the
/// failure mode [`reject_unknown_keys`] exists to close.
const STEADY_KNOWN_KEYS: &[&str] = &[
    "U",
    "bath",
    "beta",
    "bins",
    "coupling",
    "decay",
    "dephasing",
    "detuning",
    "drive",
    "dt",
    "energy",
    "gamma",
    "hopping",
    "max_order",
    "max_time",
    "measurements",
    "model",
    "offsets",
    "omega",
    "origin",
    "sites",
    "steps",
    "thermalization",
    "time_step",
    "trajectories",
];

impl FromParams for SteadyTwoLevel {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let model = TwoLevelModel::new(
            params.get::<f64>("drive").unwrap_or(1.0),
            params.get::<f64>("detuning").unwrap_or(0.0),
            params.get::<f64>("decay").unwrap_or(0.1),
            params.get::<f64>("dephasing").unwrap_or(0.0),
            params.get::<f64>("time_step").unwrap_or(0.01),
        )
        .map_err(to_carlo_error)?;
        Self::new(model).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        reject_unknown_keys(params, STEADY_KNOWN_KEYS)?;
        TwoLevelModel::new(
            params.get::<f64>("drive").unwrap_or(1.0),
            params.get::<f64>("detuning").unwrap_or(0.0),
            params.get::<f64>("decay").unwrap_or(0.1),
            params.get::<f64>("dephasing").unwrap_or(0.0),
            params.get::<f64>("time_step").unwrap_or(0.01),
        )
        .map(|_| ())
        .map_err(to_carlo_error)
    }
}

// ── Shared parameter helpers ─────────────────────────────────────────────

/// Reads a finite `f64`, distinguishing "absent" (default) from "unparsable".
fn real_param(params: &Params, field: &'static str, default: f64) -> Result<f64, SteadyError> {
    match params.get::<f64>(field) {
        Some(value) if value.is_finite() => Ok(value),
        Some(_) => Err(SteadyError::parameter(field, "must be finite")),
        None if params.contains(field) => {
            Err(SteadyError::parameter(field, "must be a finite number"))
        }
        None => Ok(default),
    }
}

/// Reads a `usize`, distinguishing "absent" (default) from "unparsable".
fn count_param(params: &Params, field: &'static str, default: usize) -> Result<usize, SteadyError> {
    match params.get::<usize>(field) {
        Some(value) => Ok(value),
        None if params.contains(field) => Err(SteadyError::parameter(
            field,
            "must be a non-negative integer",
        )),
        None => Ok(default),
    }
}

/// Reads a comma-separated list of non-negative finite numbers.
fn list_param(
    params: &Params,
    field: &'static str,
    default: &[f64],
) -> Result<Vec<f64>, SteadyError> {
    let Some(raw) = params.get::<String>(field) else {
        return Ok(default.to_vec());
    };
    let mut values = Vec::new();
    for entry in raw
        .split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
    {
        let value = entry.parse::<f64>().map_err(|_| {
            SteadyError::parameter(field, format!("entry `{entry}` is not a number"))
        })?;
        if !value.is_finite() || value < 0.0 {
            return Err(SteadyError::parameter(
                field,
                format!("entry `{entry}` must be finite and non-negative"),
            ));
        }
        values.push(value);
    }
    if values.is_empty() {
        return Err(SteadyError::parameter(
            field,
            "at least one comma-separated number is required",
        ));
    }
    Ok(values)
}

// ── Keldysh real-time CT-INT ─────────────────────────────────────────────

/// Default impurity level `epsilon_0` (the validated `U = 0` anchor).
const KELDYSH_ENERGY: f64 = -0.3;
/// Default impurity-bath hybridisation `V`.
const KELDYSH_COUPLING: f64 = 0.8;
/// Default inverse temperature.
const KELDYSH_BETA: f64 = 5.0;
/// Default contour length.
const KELDYSH_MAX_TIME: f64 = 4.0;
/// Default probe origin, i.e. the contour time holding `G^<(0)`.
const KELDYSH_ORIGIN: f64 = 0.8;
/// Default probe offset grid.
const KELDYSH_OFFSETS: [f64; 5] = [0.0, 0.5, 1.0, 1.5, 2.0];
/// Default internal thermalisation sweeps.
const KELDYSH_THERMALIZATION: usize = 200;
/// Default internal measurement sweeps.
const KELDYSH_MEASUREMENTS: usize = 500;
/// Default internal number of bins.
const KELDYSH_BINS: usize = 10;
/// Default internal maximum expansion order.
const KELDYSH_MAX_ORDER: usize = 64;

/// Parsed [`KeldyshRealTime`] configuration.
struct KeldyshSpec {
    model: KeldyshModel,
    probe: KeldyshProbe,
    config: KeldyshConfig,
}

impl KeldyshSpec {
    /// Builds and validates the model, probe and budget of one run.
    fn from_params(params: &Params) -> Result<Self, SteadyError> {
        let energy = real_param(params, "energy", KELDYSH_ENERGY)?;
        let coupling = real_param(params, "coupling", KELDYSH_COUPLING)?;
        let interaction = real_param(params, "U", 0.0)?;
        if interaction < 0.0 {
            return Err(SteadyError::parameter(
                "U",
                "the Hubbard interaction must be non-negative",
            ));
        }
        let beta = real_param(params, "beta", KELDYSH_BETA)?;
        if beta <= 0.0 {
            return Err(SteadyError::parameter("beta", "must be positive"));
        }
        let max_time = real_param(params, "max_time", KELDYSH_MAX_TIME)?;
        if max_time <= 0.0 {
            return Err(SteadyError::parameter("max_time", "must be positive"));
        }
        let origin = real_param(params, "origin", KELDYSH_ORIGIN)?;
        let offsets = list_param(params, "offsets", &KELDYSH_OFFSETS)?;
        let bath = bath_param(params, coupling)?;
        let config = KeldyshConfig {
            thermalization: count_param(params, "thermalization", KELDYSH_THERMALIZATION)?,
            measurements: count_param(params, "measurements", KELDYSH_MEASUREMENTS)?,
            bins: count_param(params, "bins", KELDYSH_BINS)?,
            max_order: count_param(params, "max_order", KELDYSH_MAX_ORDER)?,
        };
        validate_budget(&config)?;
        let contour = KeldyshContour::new(max_time, beta)?;
        let model = KeldyshModel::new(energy, interaction, contour, &bath)?;
        let probe = KeldyshProbe::new(origin, offsets)?;
        validate_probe(&probe, model.contour().max_time())?;
        Ok(Self {
            model,
            probe,
            config,
        })
    }
}

/// Parses `bath = "eps:lambda,eps:lambda,..."`, defaulting to a two-level
/// symmetric bath built from the impurity hybridisation.
fn bath_param(params: &Params, coupling: f64) -> Result<Vec<BathLevel>, SteadyError> {
    let Some(raw) = params.get::<String>("bath") else {
        return Ok(vec![
            BathLevel::new(-1.0, coupling),
            BathLevel::new(1.0, coupling),
        ]);
    };
    let mut levels = Vec::new();
    for entry in raw
        .split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
    {
        let (energy, hybridisation) = entry.split_once(':').ok_or_else(|| {
            SteadyError::parameter("bath", format!("entry `{entry}` must be `energy:lambda`"))
        })?;
        let energy = energy.trim().parse::<f64>().map_err(|_| {
            SteadyError::parameter("bath", format!("entry `{entry}` has a non-numeric energy"))
        })?;
        let hybridisation = hybridisation.trim().parse::<f64>().map_err(|_| {
            SteadyError::parameter(
                "bath",
                format!("entry `{entry}` has a non-numeric coupling"),
            )
        })?;
        levels.push(BathLevel::new(energy, hybridisation));
    }
    if levels.is_empty() {
        return Err(SteadyError::parameter(
            "bath",
            "at least one `energy:lambda` entry is required",
        ));
    }
    Ok(levels)
}

/// Rejects a probe whose longest time difference falls off the contour.
fn validate_probe(probe: &KeldyshProbe, max_time: f64) -> Result<(), SteadyError> {
    let longest = probe
        .offsets()
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if probe.origin() + longest > max_time {
        return Err(SteadyError::parameter(
            "offsets",
            format!(
                "origin {} plus the longest offset {longest} must not exceed max_time {max_time}",
                probe.origin()
            ),
        ));
    }
    Ok(())
}

/// Rejects an empty internal budget.
fn validate_budget(config: &KeldyshConfig) -> Result<(), SteadyError> {
    if config.measurements == 0 {
        return Err(SteadyError::parameter(
            "measurements",
            "at least one measurement sweep is required",
        ));
    }
    if config.bins == 0 {
        return Err(SteadyError::parameter(
            "bins",
            "at least one bin is required",
        ));
    }
    if config.max_order == 0 {
        return Err(SteadyError::parameter(
            "max_order",
            "at least one expansion order is required",
        ));
    }
    Ok(())
}

/// Runnable real-time CT-INT impurity solver.
///
/// The solver is *solve-once*: the first [`MonteCarlo::sweep`] runs the whole
/// CT-INT job described by [`KeldyshConfig`] and every later sweep is a no-op
/// that leaves the cached [`KeldyshResult`] untouched. See the module
/// documentation for what that implies for error bars.
pub struct KeldyshRealTime {
    sampler: KeldyshSampler,
    probe: KeldyshProbe,
    config: KeldyshConfig,
    result: Option<KeldyshResult>,
    attempted: bool,
}

impl KeldyshRealTime {
    /// Arms the solver from a validated model, probe and internal budget.
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] when the probe does not fit on
    /// the contour or the internal budget is empty.
    pub fn new(
        model: KeldyshModel,
        probe: KeldyshProbe,
        config: KeldyshConfig,
        seed: u64,
    ) -> Result<Self, SteadyError> {
        validate_probe(&probe, model.contour().max_time())?;
        validate_budget(&config)?;
        Ok(Self {
            sampler: KeldyshSampler::new(&model, seed),
            probe,
            config,
            result: None,
            attempted: false,
        })
    }

    /// Sampler that produced the cached result.
    pub const fn sampler(&self) -> &KeldyshSampler {
        &self.sampler
    }

    /// Probe handed to the sampler.
    pub const fn probe(&self) -> &KeldyshProbe {
        &self.probe
    }

    /// Internal sampling budget.
    pub const fn config(&self) -> &KeldyshConfig {
        &self.config
    }

    /// Cached result, `None` before the first sweep.
    pub fn result(&self) -> Option<&KeldyshResult> {
        self.result.as_ref()
    }
}

impl MonteCarlo for KeldyshRealTime {
    type Rng = Xoshiro256PlusPlus;

    /// Runs the whole CT-INT job on the first sweep; later sweeps are no-ops.
    fn sweep(&mut self, _ctx: &mut Context<Self::Rng>) {
        if self.attempted {
            return;
        }
        self.attempted = true;
        // `new` validates every precondition `KeldyshSampler::run` checks, so a
        // failure here would mean the contour moved under us; keep the cache
        // empty instead of panicking.
        self.result = self.sampler.run(&self.config, &self.probe).ok();
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let Some(result) = self.result.as_ref() else {
            return;
        };
        ctx.measure("KeldyshDensity", result.occupation().mean().re);
        ctx.measure("KeldyshAveragePhase", result.mean_phase());
        ctx.measure("KeldyshOrder", result.mean_order());
        ctx.measure("KeldyshAcceptance", result.acceptance());
        let lesser: Vec<f64> = result.lesser().iter().map(|est| est.mean().re).collect();
        let lesser_imag: Vec<f64> = result.lesser().iter().map(|est| est.mean().im).collect();
        let greater: Vec<f64> = result.greater().iter().map(|est| est.mean().re).collect();
        let greater_imag: Vec<f64> = result.greater().iter().map(|est| est.mean().im).collect();
        // The probe fixes the offset grid, so the array shape never changes
        // between sweeps and `measure_array` cannot fail here. Both parts of
        // each Green function are published: `G^<(0)` is purely imaginary by
        // construction, so a real-only channel would hide the signal at `dt=0`.
        let _ = ctx.measure_array("KeldyshLesser", &lesser);
        let _ = ctx.measure_array("KeldyshLesserImag", &lesser_imag);
        let _ = ctx.measure_array("KeldyshGreater", &greater);
        let _ = ctx.measure_array("KeldyshGreaterImag", &greater_imag);
    }

    fn name(&self) -> &'static str {
        "KeldyshRealTime"
    }
}

impl FromParams for KeldyshRealTime {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let spec = KeldyshSpec::from_params(params).map_err(to_carlo_error)?;
        Self::new(spec.model, spec.probe, spec.config, rng.random::<u64>()).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        reject_unknown_keys(params, STEADY_KNOWN_KEYS)?;
        KeldyshSpec::from_params(params)
            .map(|_| ())
            .map_err(to_carlo_error)
    }
}

// ── Lindblad trajectories ────────────────────────────────────────────────

/// Default integration step.
const TRAJECTORY_DT: f64 = 0.01;
/// Default number of trajectories per sweep.
const TRAJECTORY_COUNT: usize = 1;
/// Default number of steps per trajectory and sweep.
const TRAJECTORY_STEPS: usize = 10;
/// Default two-level splitting of the built-in models.
const TRAJECTORY_OMEGA: f64 = 1.0;
/// Default drive amplitude of the `driven` model.
const TRAJECTORY_DRIVE: f64 = 1.0;
/// Default jump strength of the built-in models.
const TRAJECTORY_GAMMA: f64 = 0.1;
/// Default hopping of the `chain` model.
const TRAJECTORY_HOPPING: f64 = 1.0;
/// Default number of sites of the `chain` model.
const TRAJECTORY_SITES: usize = 2;
/// Largest `chain` size whose dense operators stay small.
const CHAIN_MAX_SITES: usize = 8;

/// The three built-in Lindblad models reachable from [`Params`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LindbladKind {
    /// `model=two_level`: one decaying two-level system.
    TwoLevel,
    /// `model=driven`: one two-level system with a coherent drive.
    Driven,
    /// `model=chain`: an open hopping chain with local loss.
    Chain,
}

/// Parsed [`LindbladTrajectory`] configuration.
struct LindbladSpec {
    model: LindbladModel,
    trajectories: usize,
    steps: usize,
}

impl LindbladSpec {
    /// Builds and validates the model, ensemble size and step count.
    fn from_params(params: &Params) -> Result<Self, SteadyError> {
        let kind = match params.get::<String>("model") {
            Some(raw) => match raw.trim() {
                "two_level" => LindbladKind::TwoLevel,
                "driven" => LindbladKind::Driven,
                "chain" => LindbladKind::Chain,
                other => {
                    return Err(SteadyError::parameter(
                        "model",
                        format!(
                            "unknown model `{other}`; expected `two_level`, `driven` or `chain`"
                        ),
                    ))
                }
            },
            None => LindbladKind::TwoLevel,
        };
        let dt = real_param(params, "dt", TRAJECTORY_DT)?;
        if dt <= 0.0 {
            return Err(SteadyError::parameter("dt", "must be positive"));
        }
        let trajectories = count_param(params, "trajectories", TRAJECTORY_COUNT)?;
        if trajectories == 0 {
            return Err(SteadyError::parameter(
                "trajectories",
                "at least one trajectory is required",
            ));
        }
        let steps = count_param(params, "steps", TRAJECTORY_STEPS)?;
        if steps == 0 {
            return Err(SteadyError::parameter(
                "steps",
                "at least one step per sweep is required",
            ));
        }
        let gamma = real_param(params, "gamma", TRAJECTORY_GAMMA)?;
        if gamma < 0.0 {
            return Err(SteadyError::parameter("gamma", "must be non-negative"));
        }
        let model = match kind {
            LindbladKind::TwoLevel => {
                let omega = real_param(params, "omega", TRAJECTORY_OMEGA)?;
                two_level_model(omega, gamma, dt)?
            }
            LindbladKind::Driven => {
                let omega = real_param(params, "omega", TRAJECTORY_OMEGA)?;
                let drive = real_param(params, "drive", TRAJECTORY_DRIVE)?;
                driven_model(omega, drive, gamma, dt)?
            }
            LindbladKind::Chain => {
                let sites = count_param(params, "sites", TRAJECTORY_SITES)?;
                if sites == 0 || sites > CHAIN_MAX_SITES {
                    return Err(SteadyError::parameter(
                        "sites",
                        format!("must be between 1 and {CHAIN_MAX_SITES}"),
                    ));
                }
                let hopping = real_param(params, "hopping", TRAJECTORY_HOPPING)?;
                chain_model(sites, hopping, gamma, dt)?
            }
        };
        Ok(Self {
            model,
            trajectories,
            steps,
        })
    }
}

/// Renames the library's internal field name onto the public `dt` key.
fn to_public_field(error: SteadyError) -> SteadyError {
    match error {
        SteadyError::InvalidParameter {
            field: "time_step",
            reason,
        } => SteadyError::parameter("dt", reason),
        other => other,
    }
}

/// `H = (omega/2) sigma_z`, `L = sqrt(gamma) sigma_-`.
fn two_level_model(omega: f64, gamma: f64, dt: f64) -> Result<LindbladModel, SteadyError> {
    let half = C::new(0.5 * omega, 0.0);
    let zero = C::new(0.0, 0.0);
    let hamiltonian = DMatrix::from_row_slice(2, 2, &[half, zero, zero, -half]);
    LindbladModel::new(hamiltonian, dissipation(&[&lowering()], gamma), dt).map_err(to_public_field)
}

/// `H = (omega/2) sigma_z + (drive/2) sigma_x`, `L = sqrt(gamma) sigma_-`.
fn driven_model(omega: f64, drive: f64, gamma: f64, dt: f64) -> Result<LindbladModel, SteadyError> {
    let half_omega = C::new(0.5 * omega, 0.0);
    let half_drive = C::new(0.5 * drive, 0.0);
    let hamiltonian =
        DMatrix::from_row_slice(2, 2, &[half_omega, half_drive, half_drive, -half_omega]);
    LindbladModel::new(hamiltonian, dissipation(&[&lowering()], gamma), dt).map_err(to_public_field)
}

/// Open hopping chain with local loss: `H = -J sum_i (c^dag_i c_{i+1} + h.c.)`,
/// `L_i = sqrt(gamma) c_i`.
fn chain_model(
    sites: usize,
    hopping: f64,
    gamma: f64,
    dt: f64,
) -> Result<LindbladModel, SteadyError> {
    let dimension = 1_usize << sites;
    let destroys: Vec<DMatrix<C>> = (0..sites).map(|site| annihilation(sites, site)).collect();
    let mut hamiltonian = DMatrix::zeros(dimension, dimension);
    let factor = C::new(-hopping, 0.0);
    for site in 0..sites.saturating_sub(1) {
        let forward = destroys[site].adjoint() * destroys[site + 1].clone();
        hamiltonian += (forward.clone() + forward.adjoint()) * factor;
    }
    let jump_sources: Vec<&DMatrix<C>> = destroys.iter().collect();
    LindbladModel::new(hamiltonian, dissipation(&jump_sources, gamma), dt).map_err(to_public_field)
}

/// Builds the jump list `sqrt(gamma) * source`, dropping it when `gamma = 0`.
fn dissipation(sources: &[&DMatrix<C>], gamma: f64) -> Vec<DMatrix<C>> {
    if gamma == 0.0 {
        return Vec::new();
    }
    let amplitude = gamma.sqrt();
    sources
        .iter()
        .map(|source| *source * C::new(amplitude, 0.0))
        .collect()
}

/// `sigma_- = |g><e|` in the `sigma_z = diag(1, -1)` basis.
fn lowering() -> DMatrix<C> {
    let zero = C::new(0.0, 0.0);
    let one = C::new(1.0, 0.0);
    DMatrix::from_row_slice(2, 2, &[zero, one, zero, zero])
}

/// Jordan-Wigner annihilation operator of `site` on an open chain.
///
/// Site `0` is the most significant bit, matching `tests/steady/trajectory.rs`
/// and [`super::trajectory::bipartite_entropy`].
fn annihilation(sites: usize, site: usize) -> DMatrix<C> {
    let dimension = 1_usize << sites;
    let mut operator = DMatrix::zeros(dimension, dimension);
    let bit = sites - 1 - site;
    for state in 0..dimension {
        if (state >> bit) & 1 == 1 {
            let occupied_before = (state >> (bit + 1)).count_ones();
            let sign = if occupied_before.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            operator[(state & !(1 << bit), state)] = C::new(sign, 0.0);
        }
    }
    operator
}

/// Unit vector on basis state `index`.
fn basis_state(dimension: usize, index: usize) -> DVector<C> {
    let mut state = DVector::zeros(dimension);
    state[index] = C::new(1.0, 0.0);
    state
}

/// Runnable dense Lindblad quantum-jump solver.
///
/// Each sweep advances every trajectory by `steps` steps; the observables are
/// averages over the ensemble. The trajectories are started in consecutive
/// basis states, so an ensemble of at least `dimension` trajectories starts as
/// the uniform basis mixture.
pub struct LindbladTrajectory {
    samplers: Vec<TrajectorySampler>,
    steps: usize,
    dt: f64,
    dimension: usize,
    population0: Vec<f64>,
    population1: Vec<f64>,
    last_jumps: u64,
}

impl LindbladTrajectory {
    /// Builds `trajectories` copies of `model` from consecutive basis states.
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] for an empty ensemble or step
    /// count, and propagates [`LindbladModel`]'s own validation (including the
    /// `dt * ||sum L^dag L||_2 <= 0.5` stability bound).
    pub fn new(
        model: LindbladModel,
        trajectories: usize,
        steps: usize,
    ) -> Result<Self, SteadyError> {
        if trajectories == 0 {
            return Err(SteadyError::parameter(
                "trajectories",
                "at least one trajectory is required",
            ));
        }
        if steps == 0 {
            return Err(SteadyError::parameter(
                "steps",
                "at least one step per sweep is required",
            ));
        }
        let dimension = model.dimension();
        let dt = model.time_step();
        let mut population0 = vec![0.0; dimension];
        population0[0] = 1.0;
        let mut population1 = vec![0.0; dimension];
        for (index, weight) in population1.iter_mut().enumerate() {
            if index.count_ones() == 1 {
                *weight = 1.0;
            }
        }
        let mut template =
            TrajectorySampler::with_initial_state(model, &basis_state(dimension, 0))?;
        let mut samplers = Vec::with_capacity(trajectories);
        for index in 0..trajectories {
            template.set_initial_state(&basis_state(dimension, index % dimension))?;
            samplers.push(template.clone());
        }
        Ok(Self {
            samplers,
            steps,
            dt,
            dimension,
            population0,
            population1,
            last_jumps: 0,
        })
    }

    /// Trajectory ensemble.
    pub fn samplers(&self) -> &[TrajectorySampler] {
        &self.samplers
    }

    /// Number of trajectories per sweep.
    pub fn trajectories(&self) -> usize {
        self.samplers.len()
    }

    /// Steps advanced per trajectory and per sweep.
    pub const fn steps(&self) -> usize {
        self.steps
    }

    /// Hilbert-space dimension.
    pub const fn dimension(&self) -> usize {
        self.dimension
    }
}

impl MonteCarlo for LindbladTrajectory {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        for sampler in &mut self.samplers {
            sampler.evolve(self.steps, &mut ctx.rng);
        }
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let count = self.samplers.len() as f64;
        let mut ensemble = DMatrix::zeros(self.dimension, self.dimension);
        let mut norm_sum = 0.0;
        let mut jump_sum = 0_u64;
        let mut population0 = 0.0;
        let mut population1 = 0.0;
        for sampler in &self.samplers {
            ensemble += sampler.density_matrix();
            norm_sum += sampler.norm();
            jump_sum += sampler.jumps();
            // Both diagonals match the model dimension by construction.
            population0 += sampler
                .diagonal_expectation(&self.population0)
                .unwrap_or_default();
            population1 += sampler
                .diagonal_expectation(&self.population1)
                .unwrap_or_default();
        }
        ensemble *= C::new(1.0 / count, 0.0);
        ctx.measure("TrajectoryPopulation0", population0 / count);
        ctx.measure("TrajectoryPopulation1", population1 / count);
        ctx.measure("TrajectoryEntropy", von_neumann_entropy(&ensemble));
        ctx.measure("TrajectoryNorm", norm_sum / count);
        let jumps = jump_sum.saturating_sub(self.last_jumps);
        self.last_jumps = jump_sum;
        let elapsed = count * self.steps as f64 * self.dt;
        ctx.measure("TrajectoryJumpRate", jumps as f64 / elapsed);
    }

    fn on_phase_start(&mut self, phase: RunPhase, _ctx: &mut Context<Self::Rng>) {
        if phase == RunPhase::Measurement {
            // Jumps accumulated during thermalisation are not part of the first
            // production interval.
            self.last_jumps = self.samplers.iter().map(TrajectorySampler::jumps).sum();
        }
    }

    fn name(&self) -> &'static str {
        "LindbladTrajectory"
    }
}

impl FromParams for LindbladTrajectory {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let spec = LindbladSpec::from_params(params).map_err(to_carlo_error)?;
        Self::new(spec.model, spec.trajectories, spec.steps).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        reject_unknown_keys(params, STEADY_KNOWN_KEYS)?;
        LindbladSpec::from_params(params)
            .map(|_| ())
            .map_err(to_carlo_error)
    }
}

fn to_carlo_error(error: SteadyError) -> CarloError {
    match error {
        SteadyError::InvalidParameter { field, reason } => CarloError::InvalidConfig {
            field: field.into(),
            reason,
        },
    }
}
