//! Carlo.rs adapters for the fermionic impurity solvers.
//!
//! The finite-bath samplers ([`CtiSiam`], [`CauxSiam`], [`CthybSiam`]) are
//! sweep-driven: one `sweep` is one Monte Carlo sweep and the scheduler's sweep
//! counts are the statistics knob.
//!
//! # Solve-once adapters
//!
//! [`InchwormSiam`] and [`DmftBethe`] instead wrap a *deterministic* solver
//! whose unit of work is a complete solution, not an update:
//!
//! ```text
//! first sweep  -> run the solver once, cache its scalars
//! later sweeps -> no-op (the cached solution is republished)
//! measure      -> density, double occupancy, self-energy, ...
//! ```
//!
//! Both therefore have **solve-once semantics**: the scheduler's
//! `measurement_sweeps` produce repeated *identical* samples, so the reported
//! statistical error of every observable is zero by construction and more
//! sweeps buy nothing. `DmftBethe` in particular cannot map one sweep onto one
//! DMFT outer iteration, because `dmft::solve` is the only public loop driver
//! and it owns the whole iteration (its initial hybridization, previous-image
//! and residual state are private); a step-wise adapter would have to
//! duplicate the loop body instead of calling it.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use nalgebra::Complex;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::adapters::carlo::{csv_f64 as parse_csv_f64, invalid, reject_unknown_keys, required};
use crate::impurity::ImpurityError;

use super::ctaux::CauxSampler;
use super::cthyb::CthybSampler;
use super::ctint::CtiSampler;
use super::dmft::{
    solve, BetheLattice, CtiDmftSolver, DmftConfig, DmftReport, HubbardAtomSolver, ImpuritySolver,
    MatsubaraGrid, SecondOrderSolver,
};
use super::inchworm::{InchwormConfig, InchwormSolution, InchwormSolver};
use super::siam::{BathLevel, SiamModel};

/// Runnable CT-INT impurity solver.
pub struct CtiSiam {
    sampler: CtiSampler,
    #[cfg(feature = "hdf5")]
    steps: u64,
    #[cfg(feature = "hdf5")]
    proposals_per_sweep: usize,
}

impl CtiSiam {
    /// Construct from a validated model.
    pub fn new(model: SiamModel, proposals_per_sweep: usize) -> Result<Self, ImpurityError> {
        Ok(Self {
            #[cfg(feature = "hdf5")]
            steps: 0,
            #[cfg(feature = "hdf5")]
            proposals_per_sweep,
            sampler: CtiSampler::new(model, proposals_per_sweep)?,
        })
    }

    /// Current sampler state.
    pub fn sampler(&self) -> &CtiSampler {
        &self.sampler
    }
}

#[cfg(feature = "hdf5")]
impl CtiSiam {
    fn identity(&self) -> Vec<u8> {
        use crate::capabilities::snapshot::State;
        let mut out = b"CtiSiam".to_vec();
        self.sampler.model().checkpoint_identity(&mut out);
        self.proposals_per_sweep.put(&mut out);
        self.sampler.stabilization_interval().put(&mut out);
        out
    }
    fn legacy_bytes(
        &self,
        history: &crate::adapters::carlo::Replay,
    ) -> Result<Vec<u8>, CarloError> {
        history.save(format!("{:?}", self.sampler))
    }
}
impl MonteCarlo for CtiSiam {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
        #[cfg(feature = "hdf5")]
        {
            self.steps += 1;
        }
    }

    #[cfg(feature = "hdf5")]
    crate::adapters::carlo::direct_checkpoint!("CtiSiam");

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
            let mut candidate = Self::new(self.sampler.model().clone(), self.proposals_per_sweep)
                .map_err(corrupt)?;

            let clock = crate::adapters::carlo::Clock::decode(
                bytes,
                &self.identity(),
                &mut candidate.sampler,
            )?;
            candidate.steps = clock.steps;
            if !candidate.sampler.valid_clock(clock.steps) {
                return Err(corrupt("inconsistent CtiSiam state or clock"));
            }
            if clock.reported.is_some() {
                return Err(corrupt("unexpected diagnostics"));
            }
            *self = candidate;
            return Ok(());
        }
        let mut candidate =
            Self::new(self.sampler.model().clone(), self.proposals_per_sweep).map_err(corrupt)?;

        let legacy = Replay::load(bytes, |_, rng| {
            candidate.sampler.sweep(rng);
        })?;
        candidate.steps = legacy.steps;
        verify_state(candidate.legacy_bytes(&legacy)?, bytes)?;
        *self = candidate;
        Ok(())
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let order = self.sampler.order() as f64;
        let sign = self.sampler.sign();
        // The CT-INT order is the derivative `-U d ln Z / dU`; the
        // sign-weighted series therefore carries the opposite sign. Store the
        // sign-corrected numerator so `signed / average_sign` is physical.
        let signed_order = -sign * order;
        ctx.measure("CtiAverageSign", sign);
        ctx.measure("CtiExpansionOrder", order);
        ctx.measure("CtiSignedExpansionOrder", signed_order);
        ctx.measure(
            "CtiDoubleOccupancySigned",
            -sign * self.sampler.double_occupancy(),
        );
        ctx.measure("CtiAcceptance", self.sampler.acceptance());
        // Impurity Green's function on a uniform midpoint grid; the array is
        // sign-weighted, so the physical G(tau) is elementwise / average sign.
        const GREEN_POINTS: usize = 8;
        let beta = self.sampler.model().beta();
        let taus: Vec<f64> = (0..GREEN_POINTS)
            .map(|index| (index as f64 + 0.5) * beta / GREEN_POINTS as f64)
            .collect();
        let green = self
            .sampler
            .green_function_grid(&taus)
            .unwrap_or_else(|error| panic!("CT-INT Green's function failed: {error}"));
        let signed_green: Vec<f64> = green.iter().map(|value| sign * value).collect();
        ctx.try_measure_array("CtiGreen", &signed_green)
            .expect("CtiGreen length changed mid-run");
    }

    fn name(&self) -> &'static str {
        "CtiSiam"
    }
}

/// Every parameter key these adapters read.
///
/// Anything outside this list used to be dropped on the floor: the shared
/// helpers fall back to a default, so a typo looked like a working run.
const FERMIONIC_IMPURITY_KNOWN_KEYS: &[&str] = &[
    "K",
    "U",
    "bath",
    "bath_couplings",
    "bath_energies",
    "beta",
    "eps_d",
    "epsilon_d",
    "half_bandwidth",
    "infinite_u",
    "max_iter",
    "max_rungs",
    "mixing",
    "oca",
    "proposals_per_sweep",
    "slices",
    "solver",
    "tol",
];

impl FromParams for CtiSiam {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let model = siam_from_params(params)?;
        let proposals = params.get::<usize>("proposals_per_sweep").unwrap_or(16);
        Self::new(model, proposals).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        reject_unknown_keys(params, FERMIONIC_IMPURITY_KNOWN_KEYS)?;
        siam_validate(params)
    }
}

/// Runnable CT-AUX impurity solver.
pub struct CauxSiam {
    sampler: CauxSampler,
}

impl CauxSiam {
    /// Construct from a validated model and auxiliary-field parameter `K`.
    pub fn new(
        model: SiamModel,
        k_parameter: f64,
        proposals_per_sweep: usize,
    ) -> Result<Self, ImpurityError> {
        Ok(Self {
            sampler: CauxSampler::new(&model, k_parameter, proposals_per_sweep)?,
        })
    }

    /// Current sampler state.
    pub fn sampler(&self) -> &CauxSampler {
        &self.sampler
    }
}

impl MonteCarlo for CauxSiam {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let order = self.sampler.order() as f64;
        let sign = self.sampler.sign();
        ctx.measure("CauxAverageSign", sign);
        ctx.measure("CauxExpansionOrder", order);
        ctx.measure(
            "CauxInteractionEnergySigned",
            sign * self.sampler.interaction_energy(),
        );
        ctx.measure("CauxAcceptance", self.sampler.acceptance());
        // Paper-convention Green's function on a uniform midpoint grid.
        const GREEN_POINTS: usize = 8;
        let beta = self.sampler.model().beta();
        let taus: Vec<f64> = (0..GREEN_POINTS)
            .map(|index| (index as f64 + 0.5) * beta / GREEN_POINTS as f64)
            .collect();
        let green = self
            .sampler
            .green_function_grid(&taus)
            .unwrap_or_else(|error| panic!("CT-AUX Green's function failed: {error}"));
        let signed_green: Vec<f64> = green.iter().map(|value| sign * value).collect();
        ctx.try_measure_array("CauxGreen", &signed_green)
            .expect("CauxGreen length changed mid-run");
    }

    fn name(&self) -> &'static str {
        "CauxSiam"
    }
}

impl FromParams for CauxSiam {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let model = siam_from_params(params)?;
        let k_parameter = params
            .get::<f64>("K")
            .unwrap_or(0.5 * model.interaction() * model.beta());
        let proposals = params.get::<usize>("proposals_per_sweep").unwrap_or(16);
        Self::new(model, k_parameter, proposals).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        reject_unknown_keys(params, FERMIONIC_IMPURITY_KNOWN_KEYS)?;
        siam_validate(params)?;
        let beta = required::<f64>(params, "beta")?;
        let interaction = required::<f64>(params, "U")?;
        let k_parameter = params.get::<f64>("K").unwrap_or(0.5 * interaction * beta);
        if !k_parameter.is_finite() || k_parameter <= 0.0 {
            return Err(CarloError::InvalidConfig {
                field: "K".into(),
                reason: format!("must be finite and positive, got {k_parameter}"),
            });
        }
        Ok(())
    }
}

/// Runnable CT-HYB impurity solver.
pub struct CthybSiam {
    sampler: CthybSampler,
}

impl CthybSiam {
    /// Construct from a validated model.
    pub fn new(model: SiamModel, proposals_per_sweep: usize) -> Result<Self, ImpurityError> {
        Self::with_infinite_u(model, proposals_per_sweep, false)
    }

    /// Construct from a validated model, optionally forbidding double
    /// occupancy (the `U -> infinity` limit).
    pub fn with_infinite_u(
        model: SiamModel,
        proposals_per_sweep: usize,
        infinite_u: bool,
    ) -> Result<Self, ImpurityError> {
        Ok(Self {
            sampler: CthybSampler::with_infinite_u(model, proposals_per_sweep, infinite_u)?,
        })
    }

    /// Current sampler state.
    pub fn sampler(&self) -> &CthybSampler {
        &self.sampler
    }
}

impl MonteCarlo for CthybSiam {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let sign = self.sampler.sign();
        let density = self.sampler.density(0) + self.sampler.density(1);
        // Segment weights are positive; the sign is measured anyway so a
        // future sign-problem model is reported honestly.
        ctx.measure("CthybAverageSign", sign);
        ctx.measure("CthybExpansionOrder", self.sampler.order() as f64);
        ctx.measure("CthybDensitySigned", sign * density);
        ctx.measure(
            "CthybDoubleOccupancySigned",
            sign * self.sampler.double_occupancy(),
        );
        ctx.measure("CthybAcceptance", self.sampler.acceptance());
        // Impurity Green's function on a uniform midpoint grid, sign-weighted;
        // the physical G(tau) = -<T d(tau) d^dag(0)> is the array divided by
        // the average sign.
        const GREEN_POINTS: usize = 8;
        let beta = self.sampler.model().beta();
        let taus: Vec<f64> = (0..GREEN_POINTS)
            .map(|index| (index as f64 + 0.5) * beta / GREEN_POINTS as f64)
            .collect();
        let green = self
            .sampler
            .green_function_grid(&taus)
            .unwrap_or_else(|error| panic!("CT-HYB Green's function failed: {error}"));
        let signed_green: Vec<f64> = green.iter().map(|value| sign * value).collect();
        ctx.try_measure_array("CthybGreen", &signed_green)
            .expect("CthybGreen length changed mid-run");
    }

    fn name(&self) -> &'static str {
        "CthybSiam"
    }
}

impl FromParams for CthybSiam {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let model = siam_from_params(params)?;
        let proposals = params.get::<usize>("proposals_per_sweep").unwrap_or(16);
        let infinite_u = params.get::<bool>("infinite_u").unwrap_or(false);
        Self::with_infinite_u(model, proposals, infinite_u).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        reject_unknown_keys(params, FERMIONIC_IMPURITY_KNOWN_KEYS)?;
        siam_validate(params)
    }
}

// ---------------------------------------------------------------------------
// Deterministic solvers behind the same contract
// ---------------------------------------------------------------------------

/// Default bath of [`InchwormSiam`]: two symmetric levels at `eps = -+0.5` with
/// coupling `0.6`.
const DEFAULT_INCHWORM_BATH: &str = "-0.5:0.6,0.5:0.6";

/// Imaginary-time intervals of the deterministic DMFT sub-solvers.
const DMFT_N_TAU: usize = 1024;

/// CT-INT settings of the `ctint` sub-solver (see [`DmftBethe`]).
const DMFT_CTINT_N_TAU: usize = 256;
const DMFT_CTINT_PROPOSALS: usize = 16;
const DMFT_CTINT_THERMALIZATION: usize = 200;
const DMFT_CTINT_MEASUREMENTS: usize = 2000;
const DMFT_CTINT_SEED: u64 = 0;

/// Runnable deterministic inchworm solver for a finite [`SiamModel`] bath.
///
/// The adapter is **solve-once**: the first [`MonteCarlo::sweep`] runs
/// [`InchwormSolver::solve`] and caches the result, every later sweep is a
/// no-op, and [`MonteCarlo::measure`] republishes the cached scalars. The
/// scheduler's `measurement_sweeps` therefore collect identical samples: the
/// reported `stderr` of every observable is exactly zero and a larger sweep
/// count only repeats the same solution.
///
/// # Parameters
///
/// | key | default | meaning |
/// | --- | --- | --- |
/// | `beta` | required | inverse temperature |
/// | `U` | required | interaction, `>= 0` |
/// | `eps_d` | `-U/2` | impurity energy |
/// | `bath` | `-0.5:0.6,0.5:0.6` | comma-separated `energy:coupling` levels |
/// | `slices` | `256` | midpoint grid of the solver |
/// | `max_rungs` | `1` | ladder depth of the interaction self-energy |
/// | `oca` | `false` | add the crossed (OCA) channel |
///
/// An empty `bath` is the atomic limit. The unicode minus `U+2212` is
/// accepted in the `bath` string so the documented default can be pasted
/// verbatim.
///
/// # Observable names
///
/// * `InchwormDensity` — `<n>` per spin from the equal-time extrapolation.
/// * `InchwormDoubleOccupancy` — `<n_up n_down>` from the local sum rule.
/// * `InchwormHartreeShift` — the Hartree shift `hartree_fraction * U * <n>`
///   the final closure pass used (`U <n>` with the default
///   `hartree_fraction = 1`).
/// * `InchwormDeterminedFraction` — fraction of the imaginary-time circle the
///   advance march determined; `1` when it covers the whole circle.
///
/// # `U = 0`
///
/// The inchworm ladder is exact at `U = 0`, but [`SiamModel`] rejects a zero
/// interaction because the CT samplers of this family expand in `U`. The bath
/// propagator does not depend on `U`, so the model is built with a `1e-12`
/// placeholder interaction while the solver receives the requested `U = 0` --
/// the same construction the inchworm integration tests use. The density is
/// then the exact non-interacting one up to the `O(delta^3)` equal-time
/// extrapolation: `3.9e-8` from `0.5` at `beta = 2`, `256` slices.
pub struct InchwormSiam {
    solver: InchwormSolver<SiamModel>,
    interaction: f64,
    solution: Option<InchwormSolution>,
}

impl InchwormSiam {
    /// Construct from a bath model, the interaction the diagram sum uses, and
    /// a solver configuration.
    ///
    /// `model` supplies the non-interacting propagator `G0` only; the
    /// interaction that enters the diagrams is `interaction`, which may be
    /// zero even though [`SiamModel`] requires a positive value for its own
    /// CT samplers.
    pub fn new(
        model: SiamModel,
        interaction: f64,
        config: InchwormConfig,
    ) -> Result<Self, ImpurityError> {
        Ok(Self {
            solver: InchwormSolver::new(model, interaction, config)?,
            interaction,
            solution: None,
        })
    }

    /// The wrapped inchworm solver.
    pub fn solver(&self) -> &InchwormSolver<SiamModel> {
        &self.solver
    }

    /// The interaction the diagram sum uses (`0` in the non-interacting case).
    pub fn interaction(&self) -> f64 {
        self.interaction
    }

    /// Cached solution; `None` before the first sweep.
    pub fn solution(&self) -> Option<&InchwormSolution> {
        self.solution.as_ref()
    }

    fn ensure_solved(&mut self) {
        if self.solution.is_none() {
            self.solution = Some(
                self.solver
                    .solve()
                    .unwrap_or_else(|error| panic!("InchwormSiam solve failed: {error}")),
            );
        }
    }
}

impl MonteCarlo for InchwormSiam {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, _ctx: &mut Context<Self::Rng>) {
        self.ensure_solved();
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        self.ensure_solved();
        let solution = self.solution.as_ref().expect("solved above");
        let slices = self.solver.config().slices;
        let determined = solution
            .advance()
            .last()
            .map_or(0.0, |window| window.determined_fraction(slices));
        ctx.measure("InchwormDensity", solution.density());
        ctx.measure("InchwormDoubleOccupancy", solution.double_occupancy());
        ctx.measure("InchwormHartreeShift", solution.hartree_shift());
        ctx.measure("InchwormDeterminedFraction", determined);
    }

    fn name(&self) -> &'static str {
        "InchwormSiam"
    }
}

impl FromParams for InchwormSiam {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let request = inchworm_request(params)?;
        Self::new(request.model, request.interaction, request.config)
            .map_err(|error| solver_error("inchworm", error))
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        reject_unknown_keys(params, FERMIONIC_IMPURITY_KNOWN_KEYS)?;
        let request = inchworm_request(params)?;
        InchwormSolver::new(request.model, request.interaction, request.config)
            .map(|_| ())
            .map_err(|error| solver_error("inchworm", error))
    }
}

/// Impurity solver [`DmftBethe`] drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmftSolverKind {
    /// Deterministic self-consistent second order ([`SecondOrderSolver`]).
    SecondOrder,
    /// Exact Hubbard atom ([`HubbardAtomSolver`]), the `t -> 0` limit.
    HubbardAtom,
    /// CT-INT on the Matsubara grid ([`CtiDmftSolver`]).
    Ctint,
}

impl DmftSolverKind {
    /// The `solver=` string of this kind.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SecondOrder => "second_order",
            Self::HubbardAtom => "hubbard_atom",
            Self::Ctint => "ctint",
        }
    }

    fn parse(params: &Params) -> Result<Self, CarloError> {
        let raw = params
            .get::<String>("solver")
            .unwrap_or_else(|| Self::SecondOrder.as_str().to_string());
        match raw.trim() {
            "second_order" => Ok(Self::SecondOrder),
            "hubbard_atom" => Ok(Self::HubbardAtom),
            "ctint" => Ok(Self::Ctint),
            other => Err(invalid(
                "solver",
                format!(
                    "unknown solver `{other}`, expected `second_order`, `hubbard_atom` or `ctint`"
                ),
            )),
        }
    }
}

/// The three sub-solvers of [`DmftBethe`] behind one type.
enum BetheSolver {
    SecondOrder(SecondOrderSolver),
    HubbardAtom(HubbardAtomSolver),
    Ctint(CtiDmftSolver),
}

impl ImpuritySolver for BetheSolver {
    fn self_energy(
        &mut self,
        grid: &MatsubaraGrid,
        interaction: f64,
        chemical_potential: f64,
        bath_green: &[Complex<f64>],
    ) -> Result<Vec<Complex<f64>>, ImpurityError> {
        match self {
            Self::SecondOrder(solver) => {
                solver.self_energy(grid, interaction, chemical_potential, bath_green)
            }
            Self::HubbardAtom(solver) => {
                solver.self_energy(grid, interaction, chemical_potential, bath_green)
            }
            Self::Ctint(solver) => {
                solver.self_energy(grid, interaction, chemical_potential, bath_green)
            }
        }
    }

    fn double_occupancy(&self) -> Option<f64> {
        match self {
            Self::SecondOrder(solver) => solver.double_occupancy(),
            Self::HubbardAtom(solver) => solver.double_occupancy(),
            Self::Ctint(solver) => solver.double_occupancy(),
        }
    }
}

/// Runnable DMFT self-consistency on the Bethe lattice.
///
/// Wraps [`DmftConfig`] and the [`solve`] loop around one of
/// [`SecondOrderSolver`], [`HubbardAtomSolver`] or [`CtiDmftSolver`].
///
/// # Driving semantics: solve-once, not one sweep per outer iteration
///
/// [`solve`] is the only public loop driver: it owns the iteration
/// (`initial_hybridization`, the previous local Green's function and the
/// residual history are private) and exposes no step API. A step-wise adapter
/// would have to duplicate the loop body and that private convergence state
/// instead of calling it, so this adapter runs the tested `solve` **once** --
/// on the first [`MonteCarlo::sweep`] -- and republishes the report's scalars
/// in every [`MonteCarlo::measure`]. `measurement_sweeps` is therefore not an
/// iteration count: every sample is the same number and the reported `stderr`
/// is zero. The DMFT loop's own pass count is published as `DmftIterations`.
///
/// # Parameters
///
/// | key | default | meaning |
/// | --- | --- | --- |
/// | `beta` | required | inverse temperature |
/// | `U` | required | interaction, `>= 0` |
/// | `half_bandwidth` | `1.0` | Bethe half bandwidth `t` |
/// | `solver` | `second_order` | `second_order`, `hubbard_atom` or `ctint` |
/// | `max_iter` | `100` | maximum DMFT iterations |
/// | `tol` | `1e-10` | stopping threshold on the largest change of the local Green's function |
/// | `mixing` | `0.5` | linear mixing of the self-energy, in `(0, 1]` |
///
/// The chemical potential is fixed at half filling (`mu = U / 2`): the
/// particle-hole-symmetric point, where the `U = 0` Bethe solution has
/// `n = 0.5` exactly. `solver = ctint` requires `U > 0`, because CT-INT
/// expands in the interaction.
///
/// The deterministic sub-solvers integrate on [`DMFT_N_TAU`] imaginary-time
/// intervals. `solver = ctint` runs its sub-solver with seed `0`, `256` time
/// slices, `16` proposals per sweep, `200` thermalization and `2000`
/// measurement sweeps, so a run is reproducible from the parameters alone.
///
/// # Observable names
///
/// | name | content |
/// | --- | --- |
/// | `DmftDensity` | converged occupancy `<n>` per spin |
/// | `DmftResidual` | last loop residual (the stopping measure; `INFINITY` when `max_iter = 1`, which records none) |
/// | `DmftIterations` | number of loop passes performed |
/// | `DmftSigmaIw0` | `Re Sigma(i omega_0)` |
pub struct DmftBethe {
    config: DmftConfig<BetheLattice>,
    kind: DmftSolverKind,
    report: Option<DmftReport<BetheLattice>>,
}

impl DmftBethe {
    /// Construct from a validated DMFT configuration and a solver choice.
    pub fn new(config: DmftConfig<BetheLattice>, kind: DmftSolverKind) -> Self {
        Self {
            config,
            kind,
            report: None,
        }
    }

    /// The DMFT configuration the loop runs with.
    pub fn config(&self) -> &DmftConfig<BetheLattice> {
        &self.config
    }

    /// The selected impurity solver.
    pub fn solver_kind(&self) -> DmftSolverKind {
        self.kind
    }

    /// Cached DMFT report; `None` before the first sweep.
    pub fn report(&self) -> Option<&DmftReport<BetheLattice>> {
        self.report.as_ref()
    }

    fn build_solver(&self) -> Result<BetheSolver, ImpurityError> {
        match self.kind {
            DmftSolverKind::SecondOrder => Ok(BetheSolver::SecondOrder(SecondOrderSolver::new(
                DMFT_N_TAU,
            )?)),
            DmftSolverKind::HubbardAtom => Ok(BetheSolver::HubbardAtom(HubbardAtomSolver::new())),
            DmftSolverKind::Ctint => Ok(BetheSolver::Ctint(CtiDmftSolver::new(
                DMFT_CTINT_SEED,
                DMFT_CTINT_N_TAU,
                DMFT_CTINT_PROPOSALS,
                DMFT_CTINT_THERMALIZATION,
                DMFT_CTINT_MEASUREMENTS,
            )?)),
        }
    }

    fn ensure_solved(&mut self) {
        if self.report.is_some() {
            return;
        }
        let mut solver = self
            .build_solver()
            .unwrap_or_else(|error| panic!("DmftBethe sub-solver construction failed: {error}"));
        let report = solve(&self.config, &mut solver)
            .unwrap_or_else(|error| panic!("DmftBethe solve failed: {error}"));
        self.report = Some(report);
    }
}

impl MonteCarlo for DmftBethe {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, _ctx: &mut Context<Self::Rng>) {
        self.ensure_solved();
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        self.ensure_solved();
        let report = self.report.as_ref().expect("solved above");
        ctx.measure("DmftDensity", report.occupancy);
        ctx.measure("DmftResidual", report.final_residual());
        ctx.measure("DmftIterations", report.iterations() as f64);
        ctx.measure("DmftSigmaIw0", report.self_energy[0].re);
    }

    fn name(&self) -> &'static str {
        "DmftBethe"
    }
}

impl FromParams for DmftBethe {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let request = dmft_request(params)?;
        Ok(Self::new(request.config, request.kind))
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        reject_unknown_keys(params, FERMIONIC_IMPURITY_KNOWN_KEYS)?;
        dmft_request(params).map(|_| ())
    }
}

fn siam_from_params(params: &Params) -> Result<SiamModel, CarloError> {
    let beta = required::<f64>(params, "beta")?;
    let interaction = required::<f64>(params, "U")?;
    let impurity_energy = params.get::<f64>("epsilon_d").unwrap_or(-0.5 * interaction);
    let energies = csv_f64(params, "bath_energies")?;
    let couplings = csv_f64(params, "bath_couplings")?;
    if energies.len() != couplings.len() {
        return Err(CarloError::InvalidConfig {
            field: "bath".into(),
            reason: format!(
                "bath_energies has {} entries but bath_couplings has {}",
                energies.len(),
                couplings.len()
            ),
        });
    }
    let bath = energies
        .iter()
        .zip(&couplings)
        .map(|(&energy, &coupling)| BathLevel::new(energy, coupling))
        .collect::<Result<Vec<_>, _>>()
        .map_err(to_carlo_error)?;
    SiamModel::new(impurity_energy, interaction, beta, bath).map_err(to_carlo_error)
}

fn siam_validate(params: &Params) -> Result<(), CarloError> {
    let beta = required::<f64>(params, "beta")?;
    let interaction = required::<f64>(params, "U")?;
    let impurity_energy = params.get::<f64>("epsilon_d").unwrap_or(-0.5 * interaction);
    SiamModel::validate_parameters(impurity_energy, interaction, beta).map_err(to_carlo_error)?;
    let energies = csv_f64(params, "bath_energies")?;
    let couplings = csv_f64(params, "bath_couplings")?;
    if energies.len() != couplings.len() {
        return Err(CarloError::InvalidConfig {
            field: "bath".into(),
            reason: format!(
                "bath_energies has {} entries but bath_couplings has {}",
                energies.len(),
                couplings.len()
            ),
        });
    }
    for (energy, coupling) in energies.iter().zip(&couplings) {
        BathLevel::new(*energy, *coupling).map_err(to_carlo_error)?;
    }
    Ok(())
}

fn csv_f64(params: &Params, field: &str) -> Result<Vec<f64>, CarloError> {
    let Some(raw) = params.get::<String>(field) else {
        return Ok(Vec::new());
    };
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }
    parse_csv_f64(&raw).map_err(|reason| invalid(field, reason))
}

fn to_carlo_error(error: ImpurityError) -> CarloError {
    invalid("ctint", error.to_string())
}

/// Convert a solver error into a configuration error tagged with its adapter.
fn solver_error(adapter: &str, error: ImpurityError) -> CarloError {
    invalid(&format!("impurity.{adapter}"), error.to_string())
}

/// Smallest slice count the inchworm grid accepts: three midpoints feed the
/// equal-time extrapolation. [`InchwormConfig`] enforces the same bound.
const MINIMUM_INCHWORM_SLICES: usize = 4;

/// Parsed and range-checked parameters of [`InchwormSiam`].
struct InchwormRequest {
    model: SiamModel,
    interaction: f64,
    config: InchwormConfig,
}

fn inchworm_request(params: &Params) -> Result<InchwormRequest, CarloError> {
    let beta = required::<f64>(params, "beta")?;
    if !beta.is_finite() || beta <= 0.0 {
        return Err(invalid(
            "beta",
            format!("must be finite and positive, got {beta}"),
        ));
    }
    let interaction = required::<f64>(params, "U")?;
    if !interaction.is_finite() || interaction < 0.0 {
        return Err(invalid(
            "U",
            format!("must be finite and non-negative, got {interaction}"),
        ));
    }
    let impurity_energy = params.get::<f64>("eps_d").unwrap_or(-0.5 * interaction);
    if !impurity_energy.is_finite() {
        return Err(invalid(
            "eps_d",
            format!("must be finite, got {impurity_energy}"),
        ));
    }
    let bath = parse_bath(params)?;
    let slices = params.get::<usize>("slices").unwrap_or(256);
    if slices < MINIMUM_INCHWORM_SLICES {
        return Err(invalid(
            "slices",
            format!("must be at least {MINIMUM_INCHWORM_SLICES}, got {slices}"),
        ));
    }
    let max_rungs = params.get::<usize>("max_rungs").unwrap_or(1);
    if max_rungs == 0 {
        return Err(invalid(
            "max_rungs",
            "must be at least 1 (a pure second Born self-energy)",
        ));
    }
    let oca = params.get::<bool>("oca").unwrap_or(false);
    let config = InchwormConfig::default()
        .with_slices(slices)
        .with_max_rungs(max_rungs)
        .with_oca(oca);
    // `SiamModel` rejects `U <= 0` for its own CT samplers, but the bath
    // propagator it tabulates does not depend on the interaction. Carry the
    // bath with a placeholder and hand the requested value to the diagram sum,
    // which is `0.0` in the non-interacting case.
    let model_interaction = if interaction > 0.0 {
        interaction
    } else {
        1e-12
    };
    let model = SiamModel::new(impurity_energy, model_interaction, beta, bath)
        .map_err(|error| solver_error("inchworm", error))?;
    Ok(InchwormRequest {
        model,
        interaction,
        config,
    })
}

/// Parse `bath = "energy:coupling,..."` into validated levels.
///
/// An empty string is the atomic limit (no bath levels).
fn parse_bath(params: &Params) -> Result<Vec<BathLevel>, CarloError> {
    let raw = params
        .get::<String>("bath")
        .unwrap_or_else(|| DEFAULT_INCHWORM_BATH.to_string());
    // Accept the typographic minus so the documented default can be pasted.
    let normalized = raw.replace('\u{2212}', "-");
    let mut bath = Vec::new();
    for token in normalized.split(',') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        let Some((energy, coupling)) = token.split_once(':') else {
            return Err(invalid(
                "bath",
                format!("expected `energy:coupling`, got `{token}`"),
            ));
        };
        let parse = |part: &str| {
            part.trim().parse::<f64>().map_err(|_| {
                invalid(
                    "bath",
                    format!("cannot parse `{token}` as `energy:coupling`"),
                )
            })
        };
        let energy = parse(energy)?;
        let coupling = parse(coupling)?;
        let level =
            BathLevel::new(energy, coupling).map_err(|error| invalid("bath", error.to_string()))?;
        bath.push(level);
    }
    Ok(bath)
}

/// Parsed and range-checked parameters of [`DmftBethe`].
struct DmftRequest {
    config: DmftConfig<BetheLattice>,
    kind: DmftSolverKind,
}

fn dmft_iteration_controls(params: &Params) -> Result<(usize, f64, f64), CarloError> {
    let max_iter = params.get::<usize>("max_iter").unwrap_or(100);
    if max_iter == 0 {
        return Err(invalid("max_iter", "must be at least 1".to_string()));
    }
    let tolerance = params.get::<f64>("tol").unwrap_or(1e-10);
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(invalid(
            "tol",
            format!("must be finite and positive, got {tolerance}"),
        ));
    }
    let mixing = params.get::<f64>("mixing").unwrap_or(0.5);
    if !mixing.is_finite() || mixing <= 0.0 || mixing > 1.0 {
        return Err(invalid(
            "mixing",
            format!("must be in (0, 1], got {mixing}"),
        ));
    }
    Ok((max_iter, tolerance, mixing))
}

fn dmft_request(params: &Params) -> Result<DmftRequest, CarloError> {
    let beta = required::<f64>(params, "beta")?;
    if !beta.is_finite() || beta <= 0.0 {
        return Err(invalid(
            "beta",
            format!("must be finite and positive, got {beta}"),
        ));
    }
    let interaction = required::<f64>(params, "U")?;
    if !interaction.is_finite() || interaction < 0.0 {
        return Err(invalid(
            "U",
            format!("must be finite and non-negative, got {interaction}"),
        ));
    }
    let half_bandwidth = params.get::<f64>("half_bandwidth").unwrap_or(1.0);
    if !half_bandwidth.is_finite() || half_bandwidth <= 0.0 {
        return Err(invalid(
            "half_bandwidth",
            format!("must be finite and positive, got {half_bandwidth}"),
        ));
    }
    let kind = DmftSolverKind::parse(params)?;
    if kind == DmftSolverKind::Ctint && interaction <= 0.0 {
        return Err(invalid(
            "solver",
            "`ctint` requires U > 0 (CT-INT expands in the interaction)",
        ));
    }
    let (max_iter, tolerance, mixing) = dmft_iteration_controls(params)?;
    // Half filling: `mu = U / 2` is the particle-hole-symmetric point, where
    // the `U = 0` Bethe solution has `n = 0.5` exactly.
    let config = DmftConfig::new(beta, half_bandwidth, interaction, 0.5 * interaction)
        .map_err(|error| solver_error("dmft", error))?
        .with_max_iterations(max_iter)
        .with_tolerance(tolerance)
        .map_err(|error| solver_error("dmft", error))?
        .with_mixing(mixing)
        .map_err(|error| solver_error("dmft", error))?;
    Ok(DmftRequest { config, kind })
}
