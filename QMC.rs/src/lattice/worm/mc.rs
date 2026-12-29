//! Carlo.rs adapters for the worm solvers.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::adapters::carlo::required;
use crate::graph::CsrGraph;
use crate::lattice::error::LatticeQmcError;
use crate::lattice::mc::{graph_from_params, to_carlo_error};
use crate::lattice::pimc::PimcTfimModel;

use super::heisenberg::WormHeisenbergSampler;
use super::sampler::WormTfimSampler;

/// Runnable worm sampler for the Trotterized TFIM.
pub struct WormTfim {
    sampler: WormTfimSampler,
}

impl WormTfim {
    /// Construct from a validated model and a fixed tail vertex.
    pub fn new(
        model: PimcTfimModel,
        tail_slice: usize,
        tail_site: usize,
    ) -> Result<Self, LatticeQmcError> {
        Ok(Self {
            sampler: WormTfimSampler::new(model, tail_slice, tail_site)?,
        })
    }

    /// Current sampler state.
    pub fn sampler(&self) -> &WormTfimSampler {
        &self.sampler
    }
}

impl MonteCarlo for WormTfim {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.measure("WormTfimAverageGreen", self.sampler.average_green());
        ctx.measure("WormTfimClosedFraction", self.sampler.closed_fraction());
        ctx.measure("WormTfimBondDensity", self.sampler.bond_density());
        ctx.measure("WormTfimAcceptance", self.sampler.acceptance());
    }

    fn name(&self) -> &'static str {
        "WormTfim"
    }
}

impl FromParams for WormTfim {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let beta = required::<f64>(params, "beta")?;
        let coupling = params.get::<f64>("J").unwrap_or(1.0);
        let field = params.get::<f64>("h").unwrap_or(1.0);
        let slices = params.get::<usize>("slices").unwrap_or(32);
        let graph = graph_from_params(params).map_err(to_carlo_error)?;
        let model =
            PimcTfimModel::new(graph, coupling, field, beta, slices).map_err(to_carlo_error)?;
        let tail_slice = params.get::<usize>("worm_tail_slice").unwrap_or(0);
        let tail_site = params.get::<usize>("worm_tail_site").unwrap_or(0);
        Self::new(model, tail_slice, tail_site).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        let beta = required::<f64>(params, "beta")?;
        let coupling = params.get::<f64>("J").unwrap_or(1.0);
        let field = params.get::<f64>("h").unwrap_or(1.0);
        let slices = params.get::<usize>("slices").unwrap_or(32);
        PimcTfimModel::validate_parameters(coupling, field, beta, slices).map_err(to_carlo_error)
    }
}

/// Runnable worm sampler for the spin-1/2 Heisenberg antiferromagnet.
///
/// Wraps [`WormHeisenbergSampler`] in the [`MonteCarlo`] protocol. The
/// equal-time correlation is published for the site pair given by the
/// `correlation` parameter (default `0,1`), and `HeisenbergWormMeanOrder` is
/// the mean expansion order `<n>` accumulated by the sampler itself (one
/// sample per closed-sector configuration, the same sample as the diagonal
/// estimator).
pub struct WormHeisenberg {
    sampler: WormHeisenbergSampler,
    #[cfg(feature = "hdf5")]
    steps: u64,
    correlation: (usize, usize),
}

impl WormHeisenberg {
    /// Construct from a bipartite graph, `J > 0` and `beta > 0`.
    pub fn new(graph: CsrGraph, coupling: f64, beta: f64) -> Result<Self, LatticeQmcError> {
        Ok(Self {
            #[cfg(feature = "hdf5")]
            steps: 0,
            sampler: WormHeisenbergSampler::new(graph, coupling, beta)?,
            correlation: (0, 1),
        })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &WormHeisenbergSampler {
        &self.sampler
    }

    /// Site pair of the published `HeisenbergWormCorrelation`.
    pub const fn correlation_pair(&self) -> (usize, usize) {
        self.correlation
    }
}

#[cfg(feature = "hdf5")]
impl WormHeisenberg {
    fn identity(&self) -> Vec<u8> {
        use crate::capabilities::snapshot::{graph_identity, State};
        let mut out = b"WormHeisenberg".to_vec();
        graph_identity(self.sampler.graph(), &mut out);
        self.sampler.couplings().put(&mut out);
        self.sampler.beta().put(&mut out);
        [self.correlation.0, self.correlation.1].put(&mut out);
        out
    }
    fn legacy_bytes(
        &self,
        history: &crate::adapters::carlo::Replay,
    ) -> Result<Vec<u8>, CarloError> {
        history.save(format!("{:?} {:?}", self.sampler, self.correlation))
    }
}
impl MonteCarlo for WormHeisenberg {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
        #[cfg(feature = "hdf5")]
        {
            self.steps += 1;
        }
    }

    #[cfg(feature = "hdf5")]
    crate::adapters::carlo::direct_checkpoint!("WormHeisenberg");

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
            let mut candidate = Self::new(
                self.sampler.graph().clone(),
                self.sampler.coupling(),
                self.sampler.beta(),
            )
            .map_err(corrupt)?;
            candidate.correlation = self.correlation;

            let clock = crate::adapters::carlo::Clock::decode(
                bytes,
                &self.identity(),
                &mut candidate.sampler,
            )?;
            candidate.steps = clock.steps;
            if !candidate.sampler.valid_clock(clock.steps, &self.sampler) {
                return Err(corrupt("inconsistent WormHeisenberg state or clock"));
            }
            if clock.reported.is_some() {
                return Err(corrupt("unexpected diagnostics"));
            }
            *self = candidate;
            return Ok(());
        }
        let mut candidate = Self::new(
            self.sampler.graph().clone(),
            self.sampler.coupling(),
            self.sampler.beta(),
        )
        .map_err(corrupt)?;
        candidate.correlation = self.correlation;
        let legacy = Replay::load(bytes, |_, rng| {
            candidate.sampler.sweep(rng);
        })?;
        candidate.steps = legacy.steps;
        let current = candidate.legacy_bytes(&legacy)?;
        if current != bytes {
            // Older v1 writers fingerprinted dense loop buffers. Verify those
            // independently, keeping the compact state for direct-v2 resumes.
            let mut dense = WormHeisenbergSampler::new(
                self.sampler.graph().clone(),
                self.sampler.coupling(),
                self.sampler.beta(),
            )
            .map_err(corrupt)?;
            let history = Replay::load(bytes, |_, rng| dense.replay_dense_sweep(rng))?;
            let state = format!("{} {:?}", dense.dense_replay_debug(), candidate.correlation);
            verify_state(history.save(state)?, bytes)?;
        }
        *self = candidate;
        Ok(())
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let (site_a, site_b) = self.correlation;
        ctx.measure("HeisenbergWormEnergy", self.sampler.energy());
        ctx.measure(
            "HeisenbergWormCorrelation",
            self.sampler.correlation(site_a, site_b),
        );
        ctx.measure(
            "HeisenbergWormInsertionAcceptance",
            self.sampler.insertion_acceptance(),
        );
        ctx.measure("HeisenbergWormMeanOrder", self.sampler.mean_order());
    }

    fn name(&self) -> &'static str {
        "WormHeisenberg"
    }
}

impl FromParams for WormHeisenberg {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let beta = required::<f64>(params, "beta")?;
        let coupling = params.get::<f64>("J").unwrap_or(1.0);
        let graph = graph_from_params(params).map_err(to_carlo_error)?;
        let mut solver = Self::new(graph, coupling, beta).map_err(to_carlo_error)?;
        let pair = match params.get::<String>("correlation") {
            Some(encoded) => parse_site_pair(&encoded, "correlation")?,
            None => (0, 1),
        };
        let sites = solver.sampler.sites();
        if pair.0 >= sites || pair.1 >= sites {
            return Err(CarloError::InvalidConfig {
                field: "correlation".into(),
                reason: format!(
                    "sites ({}, {}) are outside the {sites}-site lattice",
                    pair.0, pair.1
                ),
            });
        }
        solver.correlation = pair;
        Ok(solver)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        let beta = required::<f64>(params, "beta")?;
        if !beta.is_finite() || beta <= 0.0 {
            return Err(CarloError::InvalidConfig {
                field: "beta".into(),
                reason: format!("must be finite and positive, got {beta}"),
            });
        }
        let coupling = params.get::<f64>("J").unwrap_or(1.0);
        if !coupling.is_finite() {
            return Err(CarloError::InvalidConfig {
                field: "J".into(),
                reason: format!("must be finite, got {coupling}"),
            });
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "hdf5"))]
#[test]
fn dense_replay_rejects_corrupt_workspace_atomically() {
    use rand::SeedableRng;

    let mut params = Params::new();
    params.set("topology", "chain");
    params.set("L", 4);
    params.set("pbc", false);
    params.set("beta", 2.0);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut model = WormHeisenberg::from_params(&params, &mut rng).unwrap();
    let before = model.checkpoint_bytes().unwrap();
    let mut dense = model.sampler.clone();
    let start = rng.clone();
    for _ in 0..32 {
        dense.replay_dense_sweep(&mut rng);
    }
    let state = format!("{} (0, 1)", dense.dense_replay_debug());
    let encode = |s: &str| serde_json::to_vec(&([(&start, 32)], Some(&rng), 32, s)).unwrap();
    let index = state.find("loop_parent: [").unwrap() + "loop_parent: [".len();
    let digit = state.as_bytes()[index];
    assert!(digit.is_ascii_digit());
    let mut damaged = state.clone();
    damaged.replace_range(index..=index, if digit == b'0' { "1" } else { "0" });
    assert!(matches!(
        model.restore_checkpoint_bytes(&encode(&damaged)),
        Err(CarloError::CheckpointCorrupted { .. })
    ));
    assert_eq!(model.checkpoint_bytes().unwrap(), before);
    model.restore_checkpoint_bytes(&encode(&state)).unwrap();
    assert_eq!(model.steps, 32);
}

/// Parse a two-site pair such as `0,1` or `0-1`.
fn parse_site_pair(encoded: &str, field: &str) -> Result<(usize, usize), CarloError> {
    let values: Vec<&str> = encoded
        .split([',', '-', ':', ';'])
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .collect();
    if values.len() != 2 {
        return Err(CarloError::InvalidConfig {
            field: field.into(),
            reason: format!("expected two site indices like `0,1`, got `{encoded}`"),
        });
    }
    let mut indices = [0usize; 2];
    for (slot, token) in indices.iter_mut().zip(&values) {
        *slot = token
            .parse::<usize>()
            .map_err(|_| CarloError::InvalidConfig {
                field: field.into(),
                reason: format!("cannot parse `{token}` as a site index"),
            })?;
    }
    Ok((indices[0], indices[1]))
}
