//! Carlo.rs adapters for the diagrammatic solvers.
//!
//! [`CdetPolaron`] and [`EpCtintHolstein`] put the determinant ("CDet")
//! polaron expansion of [`super::cdet`] and the retarded-interaction CT-INT
//! expansion of [`super::ep_ctint`] behind the [`carlo_rs::MonteCarlo`] /
//! [`carlo_rs::FromParams`] contract, so [`carlo_rs::Scheduler`] can
//! thermalize, measure, bin, and seed them like every other solver here.
//!
//! # CDet: one sweep is one independent chunk
//!
//! [`super::cdet::CdetSampler`] borrows the [`PolaronModel`] it samples
//! (`CdetSampler<'a>`) and keeps its Metropolis configuration inside
//! [`super::cdet::CdetSampler::run`], so the public API offers neither a
//! model-free sampler nor a single-step update. Storing the sampler next to its
//! own model would need a self-referential struct, and leaking the model to
//! obtain `CdetSampler<'static>` would trade a borrow-checker problem for a
//! permanent allocation. The adapter takes the third route: it owns the model,
//! rebuilds the sampler on demand (cheap -- construction validates the
//! arguments and evaluates the vacuum reference), and treats one
//! [`MonteCarlo::sweep`] as one *chunk*, i.e. an independent chain restarted
//! from the vacuum: `warmup_per_measure` discarded sweeps, then
//! `sweeps_per_measure` measured sweeps, reported as
//! [`CdetSampler::run`](super::cdet::CdetSampler::run) with a single bin.
//!
//! Each chunk therefore contributes one ratio estimate, and the context
//! averages independent chunks, so its bin error bars need no autocorrelation
//! correction. Restarting is what makes that independence true; the in-chunk
//! warm-up removes the vacuum-start bias of the short chain. One consequence
//! is that `RunConfig::thermalization_sweeps` is redundant here: keep the
//! warm-up inside the chunk (`warmup_per_measure`) and run the scheduler with
//! zero thermalization.
//!
//! The default chunk ([`DEFAULT_CDET_WARMUP`] discarded sweeps followed by
//! [`DEFAULT_CDET_SWEEPS`] measured ones) is long enough that the vacuum start
//! no longer moves the `M = 4` partition-ratio anchor appreciably: it lands
//! within 0.5 % of the exact-diagonalization value, while a 20-sweep warm-up is
//! still 1.8 % low. Lengthen the chunk when the order grows or the acceptance
//! drops.
//!
//! # Parameters and observables -- CDet
//!
//! | Key | Meaning | Default |
//! | --- | --- | --- |
//! | `sites` | ring sites `M` | required |
//! | `t_c` | bath hopping `t_c >= 0` | `0.0` |
//! | `t_d` | impurity hopping `t_d >= 0` | `0.0` |
//! | `eps_d` | impurity onsite energy | `0.0` |
//! | `mu` | bath chemical potential | `0.0` |
//! | `U` | contact interaction | required |
//! | `beta` | inverse temperature | required |
//! | `max_order` | largest diagram order | [`DEFAULT_CDET_MAX_ORDER`] |
//! | `channel` | `partition` or `local-green` | `partition` |
//! | `window` | integration window of the primary channel | `beta` |
//! | `green_tau` | `tau` of the secondary Green's measurement | `beta / 2` |
//! | `warmup_per_measure` | discarded sweeps per chunk | [`DEFAULT_CDET_WARMUP`] |
//! | `sweeps_per_measure` | measured sweeps per chunk | [`DEFAULT_CDET_SWEEPS`] |
//! | `secondary_stride` | sweeps between secondary-channel chunks (`0` disables) | [`DEFAULT_CDET_SECONDARY_STRIDE`] |
//!
//! `window` must be `beta` for the partition channel and lies in `(0, beta]`
//! for the local-green channel, where it *is* the measured time. `green_tau` is
//! used while the partition channel is primary; with `channel = local-green`
//! the window plays that role and `green_tau` is ignored. Both channels are
//! always sampled -- the primary one on every sweep, the secondary one every
//! `secondary_stride` sweeps -- so all four observables below are available in
//! either mode.
//!
//! | Observable | Meaning |
//! | --- | --- |
//! | `CdetPartitionRatio` | `Z/Z_c` from the closed-impurity channel |
//! | `CdetGreenAtTau` | site-averaged `G_loc(tau)` from the open channel |
//! | `CdetAverageSign` | `<sgn>` of the chunk entering the ratio |
//! | `CdetBathNumber` | free-bath particle number (model constant) |
//!
//! The two ratio observables are already sign-corrected and normalized by the
//! vacuum reference, matching [`super::cdet::CdetRun::estimate`]; they are not
//! multipliers that need an additional `CdetAverageSign` division.
//!
//! # Parameters and observables -- CT-INT
//!
//! [`EpCtintHolstein`] owns an [`EpCtintSampler`], so one [`MonteCarlo::sweep`]
//! is exactly one call of [`EpCtintSampler::sweep`] (`sweep_proposals` moves).
//!
//! | Key | Meaning | Default |
//! | --- | --- | --- |
//! | `sites` | chain sites | required |
//! | `flavors` | `1` or `2` | required |
//! | `t` | nearest-neighbour hopping | required |
//! | `eps` | onsite energy | required |
//! | `omega` | Einstein frequency `omega0 > 0` | required |
//! | `g` | local coupling `g >= 0` | required |
//! | `beta` | inverse temperature | required |
//! | `sweep_proposals` | moves per sweep | [`DEFAULT_EP_SWEEP_PROPOSALS`] |
//! | `measure_block` | sweeps averaged per ratio block | [`DEFAULT_EP_MEASURE_BLOCK`] |
//!
//! The sampled weight is sign-weighted, so the physical observables are the
//! sign-corrected ratios `<sgn X>/<sgn>` (exactly the estimator
//! [`EpCtintSampler::run`] uses, with `measure_block` replacing its error
//! blocks). The adapter accumulates every measurement into a block of
//! `measure_block` sweeps, reports the block ratio, and flushes the trailing
//! partial block when the measurement phase ends. A block whose sign sum
//! vanishes leaves the ratio undefined, so only the sign is reported for it.
//!
//! | Observable | Meaning |
//! | --- | --- |
//! | `EpCtintEnergy` | total energy per site |
//! | `EpCtintDensity` | density per site |
//! | `EpCtintBosonOccupation` | phonon number per site |
//! | `EpCtintAverageSign` | mean sign of the block |

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params, RunPhase};

use crate::adapters::carlo::{reject_unknown_keys, required};
use rand_xoshiro::Xoshiro256PlusPlus;

use super::cdet::{CdetChannel, CdetRun, CdetSampler, PolaronModel};
use super::ep_ctint::{EpCtintSampler, HolsteinLattice};
use super::DiagrammaticError;

/// Default largest diagram order visited by [`CdetPolaron`].
pub const DEFAULT_CDET_MAX_ORDER: usize = 6;

/// Default number of discarded sweeps in one CDet chunk.
///
/// Tuned on the `M = 4` anchor: 200 sweeps leave the partition ratio 0.5 % from
/// the exact value, while 20 sweeps leave it 1.8 % low.
pub const DEFAULT_CDET_WARMUP: usize = 200;

/// Default number of measured sweeps in one CDet chunk.
pub const DEFAULT_CDET_SWEEPS: usize = 400;

/// Default distance, in sweeps, between secondary-channel CDet chunks.
pub const DEFAULT_CDET_SECONDARY_STRIDE: u64 = 8;

/// Default number of CT-INT moves per [`EpCtintHolstein`] sweep.
pub const DEFAULT_EP_SWEEP_PROPOSALS: usize = 16;

/// Default number of CT-INT sweeps averaged into one ratio block.
pub const DEFAULT_EP_MEASURE_BLOCK: usize = 10;

/// Translate a diagrammatic validation failure into a Carlo configuration
/// error, keeping the offending field name.
fn to_carlo_error(error: DiagrammaticError) -> CarloError {
    let DiagrammaticError::InvalidParameter { field, reason } = error;
    CarloError::InvalidConfig {
        field: field.to_string(),
        reason,
    }
}

/// IID skeleton benchmark. `order` selects 1..=6. Unit interactions and
/// line momentum sums give x(x+y)y for the crossed second-order diagram.
/// Each sweep emits one sample of the topology sum as `SkeletonIntegral`.
#[derive(Debug, Clone)]
pub struct SkeletonIntegral {
    sampler: super::skeleton::SkeletonSampler,
    order: usize,
    sample: f64,
}

impl FromParams for SkeletonIntegral {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let order = required(params, "order")?;
        let sampler = super::skeleton::SkeletonSampler::new(order).map_err(to_carlo_error)?;
        Ok(Self {
            sampler,
            order,
            sample: 0.,
        })
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        reject_unknown_keys(params, &["order"])?;
        let order: usize = required(params, "order")?;
        if !(1..=6).contains(&order) {
            return Err(to_carlo_error(DiagrammaticError::parameter(
                "order",
                "expected 1..=6",
            )));
        }
        Ok(())
    }
}

impl MonteCarlo for SkeletonIntegral {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sample = self
            .sampler
            .draw(&mut ctx.rng, |diagram, x| {
                diagram.weight(
                    |_| 1.0.into(),
                    |_, active| active.iter().map(|&i| x[i]).sum::<f64>().into(),
                )
            })
            .re;
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.measure("SkeletonIntegral", self.sample);
        ctx.measure("SkeletonOrder", self.order as f64);
    }

    fn name(&self) -> &'static str {
        "SkeletonIntegral"
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some("diagrammatic/skeleton-integral/v1")
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        let mut bytes = vec![self.order as u8];
        bytes.extend(self.sample.to_le_bytes());
        Ok(bytes)
    }

    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        let invalid = || CarloError::CheckpointCorrupted {
            detail: "invalid skeleton integral state or order".into(),
        };
        let (&order, value) = bytes.split_first().ok_or_else(invalid)?;
        let sample = f64::from_le_bytes(value.try_into().map_err(|_| invalid())?);
        if usize::from(order) != self.order || !sample.is_finite() || sample < 0. {
            return Err(invalid());
        }
        self.sample = sample;
        Ok(())
    }
}

/// Parse the `channel` parameter.
fn channel_from_params(params: &Params) -> Result<CdetChannel, CarloError> {
    let name = params
        .get::<String>("channel")
        .unwrap_or_else(|| "partition".to_string());
    match name.to_ascii_lowercase().as_str() {
        "partition" => Ok(CdetChannel::Partition),
        "local-green" | "local_green" | "green" => Ok(CdetChannel::LocalGreen),
        other => Err(CarloError::InvalidConfig {
            field: "channel".to_string(),
            reason: format!("unsupported CDet channel `{other}`; use `partition` or `local-green`"),
        }),
    }
}

/// Runnable CDet polaron: independent short chains, one per sweep.
///
/// See the [module documentation](self) for the chunking contract, the
/// parameter table, and the observable table.
pub struct CdetPolaron {
    model: PolaronModel,
    channel: CdetChannel,
    window: f64,
    max_order: usize,
    green_tau: f64,
    warmup: usize,
    sweeps: usize,
    secondary_stride: u64,
    sweeps_done: u64,
    partition: Option<CdetRun>,
    green: Option<CdetRun>,
}

impl CdetPolaron {
    /// Build the adapter for a primary `channel` and `window`.
    ///
    /// The primary channel is validated here, so a later
    /// [`MonteCarlo::sweep`] cannot fail for a user-configuration reason; the
    /// secondary channel is validated lazily and skipped when it is not
    /// samplable. Chunk knobs start at [`DEFAULT_CDET_WARMUP`],
    /// [`DEFAULT_CDET_SWEEPS`], [`DEFAULT_CDET_SECONDARY_STRIDE`], and
    /// `green_tau` at `beta / 2`.
    pub fn new(
        model: PolaronModel,
        channel: CdetChannel,
        window: f64,
        max_order: usize,
    ) -> Result<Self, DiagrammaticError> {
        CdetSampler::new(&model, channel, window, max_order)?;
        Ok(Self {
            green_tau: 0.5 * model.beta(),
            model,
            channel,
            window,
            max_order,
            warmup: DEFAULT_CDET_WARMUP,
            sweeps: DEFAULT_CDET_SWEEPS,
            secondary_stride: DEFAULT_CDET_SECONDARY_STRIDE,
            sweeps_done: 0,
            partition: None,
            green: None,
        })
    }

    /// Set the time of the secondary Green's-function channel, validating that
    /// the channel is samplable there.
    pub fn with_green_tau(mut self, tau: f64) -> Result<Self, DiagrammaticError> {
        CdetSampler::new(&self.model, CdetChannel::LocalGreen, tau, self.max_order)?;
        self.green_tau = tau;
        Ok(self)
    }

    /// Set the chunk geometry: discarded sweeps, measured sweeps, and the
    /// secondary-channel stride (`0` disables the secondary channel).
    ///
    /// A zero-length chunk is rejected because
    /// [`CdetSampler::run`](super::cdet::CdetSampler::run) requires at least
    /// one measurement sweep.
    pub fn with_chunks(
        mut self,
        warmup: usize,
        sweeps: usize,
        secondary_stride: u64,
    ) -> Result<Self, DiagrammaticError> {
        if sweeps == 0 {
            return Err(DiagrammaticError::parameter(
                "sweeps_per_measure",
                "must be at least one",
            ));
        }
        self.warmup = warmup;
        self.sweeps = sweeps;
        self.secondary_stride = secondary_stride;
        Ok(self)
    }

    /// The sampled model.
    pub fn model(&self) -> &PolaronModel {
        &self.model
    }

    /// Primary channel.
    pub fn channel(&self) -> CdetChannel {
        self.channel
    }

    /// Integration window of the primary channel.
    pub fn window(&self) -> f64 {
        self.window
    }

    /// Largest diagram order the sampler may visit.
    pub fn max_order(&self) -> usize {
        self.max_order
    }

    /// Time of the secondary Green's-function channel.
    pub fn green_tau(&self) -> f64 {
        self.green_tau
    }

    /// Measured sweeps per chunk.
    pub fn sweeps_per_measure(&self) -> usize {
        self.sweeps
    }

    /// Discarded sweeps per chunk.
    pub fn warmup_per_measure(&self) -> usize {
        self.warmup
    }

    /// Sweeps between secondary-channel chunks.
    pub fn secondary_stride(&self) -> u64 {
        self.secondary_stride
    }

    /// The most recent closed-impurity chunk, if it has run.
    pub fn partition_run(&self) -> Option<&CdetRun> {
        self.partition.as_ref()
    }

    /// The most recent open-impurity chunk, if it has run.
    pub fn green_run(&self) -> Option<&CdetRun> {
        self.green.as_ref()
    }

    /// One chunk of an independent chain for `channel` and `window`.
    ///
    /// Returns `None` when the channel cannot be sampled on this model, which
    /// happens for a vanishing vacuum reference. The primary channel is
    /// validated in [`Self::new`]; the secondary channel can legitimately fail
    /// and is then skipped.
    fn chunk(
        &self,
        channel: CdetChannel,
        window: f64,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Option<CdetRun> {
        let sampler = CdetSampler::new(&self.model, channel, window, self.max_order).ok()?;
        Some(sampler.run(rng, self.warmup, self.sweeps, 1))
    }
}

// Each sweep starts from vacuum. Only the chunk clock and the last result
// of each channel survive, including a secondary result reused across sweeps.
#[cfg(feature = "hdf5")]
type ChunkBits = [u64; 7];

#[cfg(feature = "hdf5")]
fn chunk_bits(run: &CdetRun) -> ChunkBits {
    [
        run.vacuum_fraction,
        run.average_sign,
        run.average_sign_error,
        run.nonvacuum_sign,
        run.average_order,
        run.estimate,
        run.estimate_error,
    ]
    .map(f64::to_bits)
}

#[cfg(feature = "hdf5")]
impl CdetPolaron {
    fn checkpoint_identity(&self) -> String {
        format!(
            "{:?}",
            (
                &self.model,
                self.channel,
                self.window,
                self.max_order,
                self.green_tau,
                self.warmup,
                self.sweeps,
                self.secondary_stride,
            )
        )
    }

    fn restore_chunk(
        &self,
        done: u64,
        channel: CdetChannel,
        bits: Option<ChunkBits>,
    ) -> Result<Option<CdetRun>, CarloError> {
        use crate::adapters::carlo::corrupt;
        let primary = channel == self.channel;
        let window = if primary {
            self.window
        } else if channel == CdetChannel::Partition {
            self.model.beta()
        } else {
            self.green_tau
        };
        let due = if primary {
            done != 0
        } else {
            self.secondary_stride > 0 && done >= self.secondary_stride
        };
        let expected =
            due && CdetSampler::new(&self.model, channel, window, self.max_order).is_ok();
        if bits.is_some() != expected {
            return Err(corrupt("inconsistent CDet channel clock"));
        }
        let Some(bits) = bits else { return Ok(None) };
        let [vacuum_fraction, average_sign, average_sign_error, nonvacuum_sign, average_order, estimate, estimate_error] =
            bits.map(f64::from_bits);
        if !(0.0..=1.0).contains(&vacuum_fraction)
            || !(-1.0..=1.0).contains(&average_sign)
            || !(0.0..=self.max_order as f64).contains(&average_order)
            || !estimate.is_finite()
            || !average_sign_error.is_nan()
            || !estimate_error.is_nan()
            || !(nonvacuum_sign.is_nan() || (-1.0..=1.0).contains(&nonvacuum_sign))
        {
            return Err(corrupt("invalid CDet chunk"));
        }
        Ok(Some(CdetRun {
            channel,
            window,
            sweeps: self.sweeps,
            bins: 1,
            vacuum_fraction,
            average_sign,
            average_sign_error,
            nonvacuum_sign,
            average_order,
            estimate,
            estimate_error,
        }))
    }
}

impl MonteCarlo for CdetPolaron {
    type Rng = Xoshiro256PlusPlus;

    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some("qmc/cdet-polaron/v1")
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        serde_json::to_vec(&(
            self.checkpoint_identity(),
            self.sweeps_done,
            self.partition.as_ref().map(chunk_bits),
            self.green.as_ref().map(chunk_bits),
        ))
        .map_err(crate::adapters::carlo::corrupt)
    }

    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        use crate::adapters::carlo::corrupt;
        let (id, done, partition, green): (String, u64, Option<ChunkBits>, Option<ChunkBits>) =
            serde_json::from_slice(bytes).map_err(corrupt)?;
        if id != self.checkpoint_identity() || done == u64::MAX {
            return Err(corrupt("CDet model, schedule or clock mismatch"));
        }
        let partition = self.restore_chunk(done, CdetChannel::Partition, partition)?;
        let green = self.restore_chunk(done, CdetChannel::LocalGreen, green)?;
        self.sweeps_done = done;
        self.partition = partition;
        self.green = green;
        Ok(())
    }

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sweeps_done += 1;
        let secondary_due =
            self.secondary_stride > 0 && self.sweeps_done.is_multiple_of(self.secondary_stride);
        let beta = self.model.beta();
        match self.channel {
            CdetChannel::Partition => {
                let primary = self.chunk(CdetChannel::Partition, self.window, &mut ctx.rng);
                self.partition = primary;
                if secondary_due {
                    let secondary =
                        self.chunk(CdetChannel::LocalGreen, self.green_tau, &mut ctx.rng);
                    self.green = secondary;
                }
            }
            CdetChannel::LocalGreen => {
                let primary = self.chunk(CdetChannel::LocalGreen, self.window, &mut ctx.rng);
                self.green = primary;
                if secondary_due {
                    let secondary = self.chunk(CdetChannel::Partition, beta, &mut ctx.rng);
                    self.partition = secondary;
                }
            }
        }
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        if let Some(run) = &self.partition {
            ctx.measure("CdetPartitionRatio", run.estimate);
            ctx.measure("CdetAverageSign", run.average_sign);
        }
        if let Some(run) = &self.green {
            ctx.measure("CdetGreenAtTau", run.estimate);
        }
        ctx.measure("CdetBathNumber", self.model.bath_number());
    }

    fn name(&self) -> &'static str {
        "CdetPolaron"
    }
}

/// Every parameter key the adapters in this module read.
///
/// The entry points here share one parameter grammar, so a key that is
/// valid for a sibling adapter is not a typo. Anything outside this list
/// would be silently ignored by the shared helpers, which is exactly the
/// failure mode [`reject_unknown_keys`] exists to close.
const DIAGRAMMATIC_KNOWN_KEYS: &[&str] = &[
    "beta",
    "channel",
    "eps",
    "eps_d",
    "flavors",
    "g",
    "green_tau",
    "max_order",
    "measure_block",
    "mu",
    "omega",
    "secondary_stride",
    "sites",
    "sweep_proposals",
    "sweeps_per_measure",
    "t",
    "t_c",
    "t_d",
    "U",
    "warmup_per_measure",
    "window",
];

impl FromParams for CdetPolaron {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let model = polar_model_from_params(params)?;
        let channel = channel_from_params(params)?;
        let beta = model.beta();
        let window = params.get::<f64>("window").unwrap_or(beta);
        let max_order = params
            .get::<usize>("max_order")
            .unwrap_or(DEFAULT_CDET_MAX_ORDER);
        let mut adapter = Self::new(model, channel, window, max_order).map_err(to_carlo_error)?;
        if let Some(green_tau) = params.get::<f64>("green_tau") {
            adapter = adapter.with_green_tau(green_tau).map_err(to_carlo_error)?;
        }
        let warmup = params
            .get::<usize>("warmup_per_measure")
            .unwrap_or(DEFAULT_CDET_WARMUP);
        let sweeps = params
            .get::<usize>("sweeps_per_measure")
            .unwrap_or(DEFAULT_CDET_SWEEPS);
        let stride = params
            .get::<u64>("secondary_stride")
            .unwrap_or(DEFAULT_CDET_SECONDARY_STRIDE);
        adapter
            .with_chunks(warmup, sweeps, stride)
            .map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        reject_unknown_keys(params, DIAGRAMMATIC_KNOWN_KEYS)?;
        let model = polar_model_from_params(params)?;
        let channel = channel_from_params(params)?;
        let window = params.get::<f64>("window").unwrap_or(model.beta());
        let max_order = params
            .get::<usize>("max_order")
            .unwrap_or(DEFAULT_CDET_MAX_ORDER);
        CdetSampler::new(&model, channel, window, max_order).map_err(to_carlo_error)?;
        if let Some(green_tau) = params.get::<f64>("green_tau") {
            CdetSampler::new(&model, CdetChannel::LocalGreen, green_tau, max_order)
                .map_err(to_carlo_error)?;
        }
        if params.get::<usize>("sweeps_per_measure") == Some(0) {
            return Err(CarloError::InvalidConfig {
                field: "sweeps_per_measure".to_string(),
                reason: "must be at least one".to_string(),
            });
        }
        Ok(())
    }
}

/// Build the ring polaron model from its parameter block.
fn polar_model_from_params(params: &Params) -> Result<PolaronModel, CarloError> {
    let sites = required::<usize>(params, "sites")?;
    let beta = required::<f64>(params, "beta")?;
    let interaction = required::<f64>(params, "U")?;
    let bath_hopping = params.get::<f64>("t_c").unwrap_or(0.0);
    let impurity_hopping = params.get::<f64>("t_d").unwrap_or(0.0);
    let impurity_offset = params.get::<f64>("eps_d").unwrap_or(0.0);
    let chemical_potential = params.get::<f64>("mu").unwrap_or(0.0);
    PolaronModel::new(
        sites,
        bath_hopping,
        chemical_potential,
        impurity_hopping,
        impurity_offset,
        interaction,
        beta,
    )
    .map_err(to_carlo_error)
}

/// Runnable retarded-interaction CT-INT Holstein chain.
///
/// See the [module documentation](self) for the parameter and observable
/// tables and for the sign convention of the ratio blocks.
pub struct EpCtintHolstein {
    sampler: EpCtintSampler,
    sweep_proposals: usize,
    measure_block: usize,
    block: EpCtintBlock,
}

/// Signed sums accumulated between two reported ratio blocks.
#[derive(Debug, Clone, Copy, Default)]
struct EpCtintBlock {
    sweeps: usize,
    sign: f64,
    energy: f64,
    density: f64,
    phonon_number: f64,
}

impl EpCtintHolstein {
    /// Wrap an already validated lattice model.
    ///
    /// `sweep_proposals` is the number of CT-INT moves per
    /// [`MonteCarlo::sweep`]; `measure_block` is the number of sweeps averaged
    /// into one sign-corrected ratio block.
    pub fn new(
        model: HolsteinLattice,
        sweep_proposals: usize,
        measure_block: usize,
    ) -> Result<Self, DiagrammaticError> {
        if measure_block == 0 {
            return Err(DiagrammaticError::parameter(
                "measure_block",
                "must be at least one",
            ));
        }
        Ok(Self {
            sampler: EpCtintSampler::new(model, sweep_proposals)?,
            sweep_proposals,
            measure_block,
            block: EpCtintBlock::default(),
        })
    }

    /// The sampler driving the chain.
    pub fn sampler(&self) -> &EpCtintSampler {
        &self.sampler
    }

    /// The sampled model.
    pub fn model(&self) -> &HolsteinLattice {
        self.sampler.model()
    }

    /// Moves per sweep.
    pub fn sweep_proposals(&self) -> usize {
        self.sweep_proposals
    }

    /// Sweeps averaged into one ratio block.
    pub fn measure_block(&self) -> usize {
        self.measure_block
    }

    /// Report the accumulated block and start a new one.
    fn flush_block(&mut self, ctx: &mut Context<Xoshiro256PlusPlus>) {
        let block = std::mem::take(&mut self.block);
        if block.sweeps == 0 {
            return;
        }
        let count = block.sweeps as f64;
        ctx.measure("EpCtintAverageSign", block.sign / count);
        if block.sign == 0.0 {
            // The sign-corrected ratio is undefined for a sign-summed block
            // that cancels exactly; report only the sign and move on.
            return;
        }
        ctx.measure("EpCtintEnergy", block.energy / block.sign);
        ctx.measure("EpCtintDensity", block.density / block.sign);
        ctx.measure("EpCtintBosonOccupation", block.phonon_number / block.sign);
    }
}

impl MonteCarlo for EpCtintHolstein {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let Some(sample) = self.sampler.measure(&mut ctx.rng) else {
            return;
        };
        self.block.sweeps += 1;
        self.block.sign += sample.sign;
        self.block.energy += sample.sign * sample.energy;
        self.block.density += sample.sign * sample.density;
        self.block.phonon_number += sample.sign * sample.phonon_number;
        if self.block.sweeps >= self.measure_block {
            self.flush_block(ctx);
        }
    }

    fn on_phase_end(&mut self, phase: RunPhase, ctx: &mut Context<Self::Rng>) {
        if phase == RunPhase::Measurement {
            self.flush_block(ctx);
        }
    }

    fn name(&self) -> &'static str {
        "EpCtintHolstein"
    }
}

impl FromParams for EpCtintHolstein {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let model = holstein_model_from_params(params)?;
        let sweep_proposals = params
            .get::<usize>("sweep_proposals")
            .unwrap_or(DEFAULT_EP_SWEEP_PROPOSALS);
        let measure_block = params
            .get::<usize>("measure_block")
            .unwrap_or(DEFAULT_EP_MEASURE_BLOCK);
        Self::new(model, sweep_proposals, measure_block).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        reject_unknown_keys(params, DIAGRAMMATIC_KNOWN_KEYS)?;
        holstein_model_from_params(params)?;
        let sweep_proposals = params
            .get::<usize>("sweep_proposals")
            .unwrap_or(DEFAULT_EP_SWEEP_PROPOSALS);
        if sweep_proposals == 0 {
            return Err(CarloError::InvalidConfig {
                field: "sweep_proposals".to_string(),
                reason: "must be at least one".to_string(),
            });
        }
        if params.get::<usize>("measure_block") == Some(0) {
            return Err(CarloError::InvalidConfig {
                field: "measure_block".to_string(),
                reason: "must be at least one".to_string(),
            });
        }
        Ok(())
    }
}

/// Build the open-chain Holstein model from its parameter block.
fn holstein_model_from_params(params: &Params) -> Result<HolsteinLattice, CarloError> {
    let sites = required::<usize>(params, "sites")?;
    let flavors = required::<usize>(params, "flavors")?;
    let hopping = required::<f64>(params, "t")?;
    let epsilon = required::<f64>(params, "eps")?;
    let omega = required::<f64>(params, "omega")?;
    let coupling = required::<f64>(params, "g")?;
    let beta = required::<f64>(params, "beta")?;
    HolsteinLattice::new(sites, flavors, hopping, epsilon, omega, coupling, beta)
        .map_err(to_carlo_error)
}
