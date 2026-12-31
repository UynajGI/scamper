//! Carlo.rs adapters for the steady-state solvers.
//!
//! | adapter | algorithm | physics module |
//! | --- | --- | --- |
//! | [`SteadyTwoLevel`] | quantum-jump trajectories, built-in two-level model | [`super::two_level`] |
//! | [`KeldyshRealTime`] | real-time CT-INT on the closed Keldysh contour | [`super::keldysh`] |
//! | [`ResummedRealTime`] | centered thermal sampling with resummed real branches | [`super::keldysh`] |
//! | [`LindbladTrajectory`] | dense Lindblad quantum-jump trajectories | [`super::trajectory`] |
//!
//! # Independent CT-INT runs
//!
//! Each outer sweep runs a full thermalization and measurement budget on a
//! fresh configuration, continuing the sampler's random stream. Only one
//! measurement per sweep is allowed. Carlo estimates the spread across runs.
//! Use zero outer warmup to avoid discarding complete jobs and at least two
//! complete outer bins for an error estimate. For a single job inspect the
//! internal bin errors through [`KeldyshRealTime::result`].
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
//! | `KeldyshRetarded` | array, one per offset | `Re (G^> - G^<)` |
//! | `KeldyshRetardedImag` | array, one per offset | `Im (G^> - G^<)` |
//!
//! Each job contributes one ratio with equal weight. Outer errors use the
//! scatter of these ratios. Publishing the difference per job preserves
//! the covariance of the two channels across runs.
//!
//! [`carlo_rs`] accumulators are real, so each Green function is published as
//! a `Re`/`Im` pair of arrays; the complex estimates with their error bars stay
//! available through [`KeldyshRealTime::result`]. Both channels use the
//! sampler's phase-reweighted estimates, including the equal-time jump.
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

#[path = "keldysh/mc.rs"]
mod resummed;
pub use resummed::ResummedRealTime;

/// Complex scalar of the dense Lindblad algebra.
type C = Complex<f64>;

/// Runnable steady-state two-level solver.
pub struct SteadyTwoLevel {
    sampler: QuantumJumpSampler,
    #[cfg(feature = "hdf5")]
    steps: u64,
}

impl SteadyTwoLevel {
    /// Construct from a validated model.
    pub fn new(model: TwoLevelModel) -> Result<Self, SteadyError> {
        Ok(Self {
            #[cfg(feature = "hdf5")]
            steps: 0,
            sampler: QuantumJumpSampler::new(model)?,
        })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &QuantumJumpSampler {
        &self.sampler
    }
}

#[cfg(feature = "hdf5")]
impl SteadyTwoLevel {
    fn identity(&self) -> Vec<u8> {
        use crate::capabilities::snapshot::State;
        let mut out = b"SteadyTwoLevel".to_vec();
        let m = self.sampler.model();
        [
            m.drive(),
            m.detuning(),
            m.decay(),
            m.dephasing(),
            m.time_step(),
        ]
        .put(&mut out);
        out
    }
    fn legacy_bytes(
        &self,
        history: &crate::adapters::carlo::Replay,
    ) -> Result<Vec<u8>, CarloError> {
        history.save(format!("{:?}", self.sampler))
    }
}
impl MonteCarlo for SteadyTwoLevel {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.step(&mut ctx.rng);
        #[cfg(feature = "hdf5")]
        {
            self.steps += 1;
        }
    }

    #[cfg(feature = "hdf5")]
    crate::adapters::carlo::direct_checkpoint!("SteadyTwoLevel");

    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        crate::adapters::carlo::Clock {
            steps: self.steps,
            ..Default::default()
        }
        .encode(&self.identity(), &self.sampler)
    }

    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        use crate::adapters::carlo::{corrupt, verify_state, Replay};
        if !bytes.starts_with(b"[") {
            let mut candidate = Self::new(*self.sampler.model()).map_err(corrupt)?;

            let clock = crate::adapters::carlo::Clock::decode(
                bytes,
                &self.identity(),
                &mut candidate.sampler,
            )?;
            candidate.steps = clock.steps;
            if !candidate.sampler.valid_clock(clock.steps) {
                return Err(corrupt("inconsistent SteadyTwoLevel state or clock"));
            }
            if clock.reported.is_some() {
                return Err(corrupt("unexpected diagnostics"));
            }
            *self = candidate;
            return Ok(());
        }
        let mut candidate = Self::new(*self.sampler.model()).map_err(corrupt)?;

        let legacy = Replay::load(bytes, |_, rng| {
            candidate.sampler.step(rng);
        })?;
        candidate.steps = legacy.steps;
        verify_state(candidate.legacy_bytes(&legacy)?, bytes)?;
        *self = candidate;
        Ok(())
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
    fn budget(params: &Params) -> Result<KeldyshConfig, SteadyError> {
        let config = KeldyshConfig {
            thermalization: count_param(params, "thermalization", KELDYSH_THERMALIZATION)?,
            measurements: count_param(params, "measurements", KELDYSH_MEASUREMENTS)?,
            bins: count_param(params, "bins", KELDYSH_BINS)?,
            max_order: count_param(params, "max_order", KELDYSH_MAX_ORDER)?,
        };
        config.validate_budget()?;
        Ok(config)
    }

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
        let config = Self::budget(params)?;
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

/// Runnable real-time CT-INT impurity solver.
///
/// Each sweep produces one new estimate. Carlo checks terminal errors
/// through `check_runtime` before committing a sweep.
pub struct KeldyshRealTime {
    sampler: KeldyshSampler,
    probe: KeldyshProbe,
    config: KeldyshConfig,
    result: Option<KeldyshResult>,
    pending: bool,
    failure: Option<CarloError>,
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
        config.validate_budget()?;
        Ok(Self {
            sampler: KeldyshSampler::new(&model, seed),
            probe,
            config,
            result: None,
            pending: false,
            failure: None,
        })
    }

    /// Sampler used for successive runs.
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

    /// Last successful estimate, absent before sampling or after a failed run.
    pub fn result(&self) -> Option<&KeldyshResult> {
        self.result.as_ref()
    }

    /// Reset the chain and sample one complete job without rewinding its RNG.
    ///
    /// # Errors
    /// Returns the sampler error or rejects unusable reweighted estimates.
    pub fn try_sweep(&mut self) -> Result<(), SteadyError> {
        self.pending = false;
        self.result = None;
        let result = self.sampler.run(&self.config, &self.probe)?;
        validate_keldysh_result(&result)?;
        self.result = Some(result);
        self.pending = true;
        Ok(())
    }

    /// Publish the latest run once. Discard the context on array shape errors.
    ///
    /// # Errors
    /// Returns an error for a missing fresh run or an incompatible array shape.
    pub fn try_measure(&mut self, ctx: &mut Context<Xoshiro256PlusPlus>) -> Result<(), CarloError> {
        publish_keldysh(
            self.result.as_ref(),
            &mut self.pending,
            "KeldyshRealTime",
            ctx,
        )
    }
}

fn validate_keldysh_result(result: &KeldyshResult) -> Result<(), SteadyError> {
    if result.mean_phase() <= 0.0 || !result.mean_phase().is_finite() {
        return Err(SteadyError::parameter(
            "phase",
            "zero or non-finite CT-INT phase",
        ));
    }
    for estimate in std::iter::once(result.occupation())
        .chain(result.lesser().iter().copied())
        .chain(result.greater().iter().copied())
    {
        if estimate.bins() == 0 || !estimate.mean().is_finite() || !estimate.error().is_finite() {
            return Err(SteadyError::parameter(
                "measurements",
                "invalid CT-INT estimate",
            ));
        }
    }
    Ok(())
}

fn publish_keldysh(
    result: Option<&KeldyshResult>,
    pending: &mut bool,
    name: &'static str,
    ctx: &mut Context<Xoshiro256PlusPlus>,
) -> Result<(), CarloError> {
    let result = result
        .filter(|_| *pending)
        .ok_or_else(|| CarloError::InvalidConfig {
            field: name.into(),
            reason: "measurement requires a fresh successful CT-INT sweep".into(),
        })?;
    *pending = false;
    let (lesser, lesser_imag): (Vec<_>, Vec<_>) = result
        .lesser()
        .iter()
        .map(|est| (est.mean().re, est.mean().im))
        .unzip();
    let greater: Vec<f64> = result.greater().iter().map(|est| est.mean().re).collect();
    let greater_imag: Vec<f64> = result.greater().iter().map(|est| est.mean().im).collect();
    ctx.try_measure_array("KeldyshLesser", &lesser)?;
    ctx.try_measure_array("KeldyshLesserImag", &lesser_imag)?;
    ctx.try_measure_array("KeldyshGreater", &greater)?;
    ctx.try_measure_array("KeldyshGreaterImag", &greater_imag)?;
    let (retarded, retarded_imag): (Vec<_>, Vec<_>) = result
        .retarded()
        .iter()
        .map(|est| (est.mean().re, est.mean().im))
        .unzip();
    ctx.try_measure_array("KeldyshRetarded", &retarded)?;
    ctx.try_measure_array("KeldyshRetardedImag", &retarded_imag)?;
    ctx.measure("KeldyshDensity", result.occupation().mean().re);
    ctx.measure("KeldyshAveragePhase", result.mean_phase());
    ctx.measure("KeldyshOrder", result.mean_order());
    ctx.measure("KeldyshAcceptance", result.acceptance());
    Ok(())
}

impl MonteCarlo for KeldyshRealTime {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, _ctx: &mut Context<Self::Rng>) {
        if self.failure.is_none() {
            self.failure = self.try_sweep().err().map(to_carlo_error);
        }
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        if self.failure.is_none() {
            self.failure = self.try_measure(ctx).err();
        }
    }

    fn check_runtime(&self) -> Result<(), CarloError> {
        check_keldysh_runtime(&self.failure, self.name())
    }

    fn name(&self) -> &'static str {
        "KeldyshRealTime"
    }
}

fn check_keldysh_runtime(failure: &Option<CarloError>, name: &str) -> Result<(), CarloError> {
    match failure {
        None => Ok(()),
        Some(CarloError::ShapeMismatch {
            observable,
            expected_len,
            got_len,
        }) => Err(CarloError::ShapeMismatch {
            observable: observable.clone(),
            expected_len: *expected_len,
            got_len: *got_len,
        }),
        Some(CarloError::InvalidConfig { field, reason }) => Err(CarloError::InvalidConfig {
            field: field.clone(),
            reason: reason.clone(),
        }),
        Some(error) => Err(CarloError::InvalidConfig {
            field: name.into(),
            reason: error.to_string(),
        }),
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
    fn build_model(
        params: &Params,
        kind: LindbladKind,
        dt: f64,
    ) -> Result<LindbladModel, SteadyError> {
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
        Ok(model)
    }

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
        let model = Self::build_model(params, kind, dt)?;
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
