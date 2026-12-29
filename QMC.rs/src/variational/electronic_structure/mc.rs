use super::*;
use carlo_rs::{Context, MonteCarlo};
use rand_xoshiro::Xoshiro256PlusPlus;

/// Carlo `Run::from_parts` adapter for either electronic population. On a
/// failed sweep measurements stop and `failure()` remains set. Check it before
/// using results. Checkpoints are for completed sweeps within the same build.
pub struct ElectronicRun<T> {
    solver: T,
    failure: Option<Error>,
    observations: Vec<(&'static str, f64)>,
}
impl<T> ElectronicRun<T> {
    pub fn new(solver: T) -> Self {
        Self {
            solver,
            failure: None,
            observations: Vec::new(),
        }
    }
    pub fn solver(&self) -> &T {
        &self.solver
    }
    pub fn failure(&self) -> Option<&Error> {
        self.failure.as_ref()
    }
}

type Stream = Context<Xoshiro256PlusPlus>;
type Observations = Vec<(&'static str, f64)>;
trait ElectronicSolver: Sized {
    const NAME: &'static str;
    #[cfg(feature = "hdf5")]
    const SCHEMA: &'static str = "qmc-electronic-v1";
    fn measure_extra(&self, _ctx: &mut Stream) {}
    fn advance(&mut self, ctx: &mut Stream, out: &mut Observations) -> Result<()>;
    #[cfg(feature = "hdf5")]
    fn descriptor(&self) -> String;
    #[cfg(feature = "hdf5")]
    fn state(&self) -> Vec<u64>;
    #[cfg(feature = "hdf5")]
    fn restore(&self, state: &[u64]) -> Result<Self>;
}
impl ElectronicSolver for Population {
    const NAME: &'static str = "ElectronicRealSpace";
    fn advance(&mut self, ctx: &mut Stream, out: &mut Observations) -> Result<()> {
        let s = self.step(&mut ctx.rng)?;
        ctx.record_attempts(s.attempts);
        ctx.record_accepted_moves(s.accepts);
        out.extend([
            ("EnergyHa", s.energy),
            ("ImaginaryEnergyHa", s.imaginary),
            ("EffectivePopulation", s.effective_population),
            ("NodeRejections", s.nodes as f64),
            ("Jumps", s.jumps as f64),
        ]);
        Ok(())
    }
    #[cfg(feature = "hdf5")]
    fn descriptor(&self) -> String {
        format!(
            "{:?}/{:?}/{}",
            self.model,
            self.method,
            self.walkers().len()
        )
    }
    #[cfg(feature = "hdf5")]
    fn state(&self) -> Vec<u64> {
        self.walkers()
            .iter()
            .flat_map(|w| w.as_slice().iter().map(|x| x.to_bits()))
            .collect()
    }
    #[cfg(feature = "hdf5")]
    fn restore(&self, state: &[u64]) -> Result<Self> {
        let width = self.walkers()[0].as_slice().len();
        check(
            state.len() == width * self.walkers().len(),
            "wrong real-space state length",
        )?;
        let x = state
            .chunks_exact(width)
            .map(|s| Positions::from_flat(s.iter().map(|&v| f64::from_bits(v)).collect()))
            .collect::<Result<Vec<_>>>()?;
        Self::new(self.model.clone(), self.method, x)
    }
}
fn basis_observations(out: &mut Observations, s: BasisStatistics) {
    out.extend([
        ("EnergyHa", s.energy.re),
        ("ImaginaryEnergyHa", s.energy.im),
        ("EffectivePopulation", s.effective_population),
        ("KilledWalkers", s.killed as f64),
        ("MinimumOverlap", s.minimum_overlap),
        ("PhaseCosine", s.mean_cosine),
    ]);
}

/// AFQMC for [`ElectronicRun`] with two additional complex observables,
/// `TerminalNumeratorHa` and `TerminalDenominator`. Take the ratio of their
/// means, retaining paired bins for uncertainty estimation.
pub struct TerminalAfqmc {
    basis: Afqmc,
    left: std::sync::Arc<TerminalProjection>,
    #[cfg(feature = "hdf5")]
    parameters: [u64; 2],
    pair: Option<TerminalEstimate>,
}

impl TerminalAfqmc {
    /// Build the fixed left state once. `step` bounds the projection substep
    /// independently of the AFQMC propagation time step.
    pub fn new(basis: Afqmc, time: f64, step: f64) -> Result<Self> {
        let left = basis.propagator.terminal_projection(time, step)?;
        Ok(Self {
            basis,
            left: std::sync::Arc::new(left),
            #[cfg(feature = "hdf5")]
            parameters: [time.to_bits(), step.to_bits()],
            pair: None,
        })
    }

    pub fn walkers(&self) -> &[Determinant] {
        self.basis.walkers()
    }
}

impl ElectronicSolver for TerminalAfqmc {
    const NAME: &'static str = "ElectronicTerminalAfqmc";
    #[cfg(feature = "hdf5")]
    const SCHEMA: &'static str = "qmc-electronic-terminal-v1";

    fn advance(&mut self, ctx: &mut Stream, out: &mut Observations) -> Result<()> {
        let (s, pair) = self.basis.step_with_terminal(&mut ctx.rng, &self.left)?;
        basis_observations(out, s);
        self.pair = Some(pair);
        Ok(())
    }

    fn measure_extra(&self, ctx: &mut Stream) {
        if let Some(pair) = self.pair {
            ctx.measure_complex("TerminalNumeratorHa", pair.numerator.re, pair.numerator.im);
            ctx.measure_complex(
                "TerminalDenominator",
                pair.denominator.re,
                pair.denominator.im,
            );
        }
    }

    #[cfg(feature = "hdf5")]
    fn descriptor(&self) -> String {
        format!("{}/{:?}", self.basis.descriptor(), self.parameters)
    }
    #[cfg(feature = "hdf5")]
    fn state(&self) -> Vec<u64> {
        self.basis.state()
    }
    #[cfg(feature = "hdf5")]
    fn restore(&self, state: &[u64]) -> Result<Self> {
        Ok(Self {
            basis: self.basis.restore(state)?,
            left: std::sync::Arc::clone(&self.left),
            parameters: self.parameters,
            pair: None,
        })
    }
}

impl ElectronicSolver for Afqmc {
    const NAME: &'static str = "ElectronicAfqmc";
    fn advance(&mut self, ctx: &mut Stream, out: &mut Observations) -> Result<()> {
        basis_observations(out, self.step(&mut ctx.rng)?);
        Ok(())
    }
    #[cfg(feature = "hdf5")]
    fn descriptor(&self) -> String {
        format!("{:?}/{}", self.propagator, self.walkers().len())
    }
    #[cfg(feature = "hdf5")]
    fn state(&self) -> Vec<u64> {
        self.walkers()
            .iter()
            .flatten()
            .flat_map(|m| m.iter().flat_map(|z| [z.re.to_bits(), z.im.to_bits()]))
            .collect()
    }
    #[cfg(feature = "hdf5")]
    fn restore(&self, state: &[u64]) -> Result<Self> {
        let mut w = self.walkers().to_vec();
        let width: usize = w[0].iter().map(|m| 2 * m.len()).sum();
        check(state.len() == width * w.len(), "wrong orbital state length")?;
        for (z, s) in w
            .iter_mut()
            .flatten()
            .flat_map(|m| m.iter_mut())
            .zip(state.as_chunks::<2>().0)
        {
            z.re = f64::from_bits(s[0]);
            z.im = f64::from_bits(s[1]);
        }
        Self::new(self.propagator.clone(), w)
    }
}
impl<T: ElectronicSolver> MonteCarlo for ElectronicRun<T> {
    type Rng = Xoshiro256PlusPlus;

    fn check_runtime(&self) -> std::result::Result<(), carlo_rs::CarloError> {
        if let Some(error) = self.failure() {
            return Err(carlo_rs::CarloError::InvalidConfig {
                field: "ElectronicRun.runtime".into(),
                reason: error.to_string(),
            });
        }
        Ok(())
    }

    fn name(&self) -> &'static str {
        T::NAME
    }
    fn sweep(&mut self, ctx: &mut Stream) {
        self.observations.clear();
        if self.failure.is_none() {
            self.failure = self.solver.advance(ctx, &mut self.observations).err();
        }
    }
    fn measure(&mut self, ctx: &mut Stream) {
        ctx.measure(
            "FailedSweep",
            if self.failure.is_some() { 1.0 } else { 0.0 },
        );
        if self.failure.is_none() {
            for &(name, value) in &self.observations {
                ctx.measure(name, value);
            }
            self.solver.measure_extra(ctx);
        }
    }
    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some(T::SCHEMA)
    }
    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> std::result::Result<Vec<u8>, carlo_rs::CarloError> {
        if let Some(e) = &self.failure {
            return Err(corrupt(e));
        }
        serde_json::to_vec(&(T::NAME, self.solver.descriptor(), self.solver.state()))
            .map_err(corrupt)
    }
    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(
        &mut self,
        bytes: &[u8],
    ) -> std::result::Result<(), carlo_rs::CarloError> {
        let (name, model, state): (String, String, Vec<u64>) =
            serde_json::from_slice(bytes).map_err(corrupt)?;
        if name != T::NAME || model != self.solver.descriptor() {
            return Err(corrupt("incompatible electronic model"));
        }
        *self = Self::new(self.solver.restore(&state).map_err(corrupt)?);
        Ok(())
    }
}
#[cfg(feature = "hdf5")]
fn corrupt(e: impl std::fmt::Display) -> carlo_rs::CarloError {
    carlo_rs::CarloError::CheckpointCorrupted {
        detail: e.to_string(),
    }
}
