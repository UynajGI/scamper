//! Carlo.rs adapters for the Heisenberg stochastic-series-expansion solvers.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::adapters::carlo::required;
use crate::lattice::error::LatticeQmcError;
use crate::lattice::mc::{graph_from_params, to_carlo_error};

use super::model::SseHeisenbergModel;
use super::post_measurement::BondOperator;
use super::rotated_measurement::RotatedPostMeasurementHeisenberg;
use super::sampler::SseHeisenbergSampler;

/// Runnable Heisenberg SSE solver.
pub struct SseHeisenberg {
    sampler: SseHeisenbergSampler,
    structure_factor_q: f64,
}

impl SseHeisenberg {
    /// Construct from a validated model.
    pub fn new(
        model: SseHeisenbergModel,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<Self, LatticeQmcError> {
        Ok(Self {
            sampler: SseHeisenbergSampler::new(model, rng)?,
            structure_factor_q: std::f64::consts::PI,
        })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &SseHeisenbergSampler {
        &self.sampler
    }
}

impl MonteCarlo for SseHeisenberg {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        ctx.measure("SseHeisenbergEnergy", self.sampler.energy());
        ctx.measure("SseHeisenbergOrder", self.sampler.order() as f64);
        ctx.measure("SseHeisenbergAcceptance", self.sampler.acceptance());
        ctx.measure(
            "SseHeisenbergLoopAcceptance",
            self.sampler.loop_acceptance(),
        );
        ctx.measure(
            "SseHeisenbergNearestNeighborZ",
            self.sampler.nearest_neighbor_z(),
        );
        ctx.measure(
            "SseHeisenbergAbsMagnetizationZ",
            self.sampler.abs_magnetization_z(),
        );
        let structure_factor = self
            .sampler
            .static_structure_factor_z_with_context(ctx.compute_context(), self.structure_factor_q);
        ctx.measure("SseHeisenbergStructureFactorZ", structure_factor);
        let order = self.sampler.order() as f64;
        ctx.measure("SseHeisenbergOrderSquared", order * order);
        let model = self.sampler.model();
        ctx.measure(
            "SseHeisenbergSusceptibilityZ",
            model.beta() * self.sampler.magnetization_squared_z() / model.sites() as f64,
        );
    }

    fn name(&self) -> &'static str {
        "SseHeisenberg"
    }
}

impl FromParams for SseHeisenberg {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let (model, structure_factor_q) = heisenberg_inputs(params)?;
        let mut solver = Self::new(model, rng).map_err(to_carlo_error)?;
        solver.structure_factor_q = structure_factor_q;
        Ok(solver)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        heisenberg_inputs(params).map(|_| ())
    }
}

fn heisenberg_inputs(params: &Params) -> Result<(SseHeisenbergModel, f64), CarloError> {
    let model = model_from_params(params)?;
    let q = if params.contains("structure_factor_q") {
        required::<f64>(params, "structure_factor_q")?
    } else {
        std::f64::consts::PI
    };
    if !q.is_finite() {
        return Err(CarloError::InvalidConfig {
            field: "structure_factor_q".into(),
            reason: "must be finite".into(),
        });
    }
    Ok((model, q))
}

fn model_from_params(params: &Params) -> Result<SseHeisenbergModel, CarloError> {
    let graph = graph_from_params(params).map_err(to_carlo_error)?;
    let beta = required::<f64>(params, "beta")?;
    let coupling = required::<f64>(params, "J")?;
    let slices = if params.contains("slices") {
        required::<usize>(params, "slices")?
    } else {
        64
    };
    SseHeisenbergModel::new(graph, coupling, beta, slices).map_err(to_carlo_error)
}

/// Runnable rotated-measurement solver.
///
/// Wraps [`RotatedPostMeasurementHeisenberg`], which samples the
/// post-measurement density matrix `rho^s ∝ P^s e^{-beta H} P^s`. The operator
/// list `P^s` is the product of the bonds named by the `measured` parameter,
/// with one [`BondOperator`] per bond taken from `bond_operator`. Because
/// [`SseHeisenbergModel`] exposes no public bond index, `measured` lists site
/// pairs (`0-1,2-3`) resolved in the order written: they need not be graph
/// bonds, and no bond-number translation is applied.
///
/// `RotatedMeasurementSliceCorrelation` is the `S^z_a S^z_b` of the trace
/// (measurement) state for the pair named by `correlation`.
/// One measured bond: a site pair plus the bond operators attached to it.
type MeasuredBond = ((usize, usize), Vec<BondOperator>);

/// A parsed measured-bond list, in the order the user wrote it.
type MeasuredBonds = Vec<MeasuredBond>;

/// Everything [`RotatedMeasurement::from_params`] resolves from the parameters.
type RotatedInputs = (SseHeisenbergModel, MeasuredBonds, (usize, usize));

pub struct RotatedMeasurement {
    sampler: RotatedPostMeasurementHeisenberg,
    correlation: (usize, usize),
}

impl RotatedMeasurement {
    /// Construct from a validated model, the measured bond list and the
    /// equal-time correlation pair.
    pub fn new(
        model: SseHeisenbergModel,
        measured: MeasuredBonds,
        correlation: (usize, usize),
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<Self, LatticeQmcError> {
        let sites = model.sites();
        if correlation.0 >= sites || correlation.1 >= sites {
            return Err(LatticeQmcError::parameter(
                "correlation",
                format!(
                    "sites ({}, {}) are outside the {sites}-site lattice",
                    correlation.0, correlation.1
                ),
            ));
        }
        Ok(Self {
            sampler: RotatedPostMeasurementHeisenberg::new(model, measured, rng)?,
            correlation,
        })
    }

    /// Current sampler state.
    pub const fn sampler(&self) -> &RotatedPostMeasurementHeisenberg {
        &self.sampler
    }

    /// Site pair of the published `RotatedMeasurementSliceCorrelation`.
    pub const fn correlation_pair(&self) -> (usize, usize) {
        self.correlation
    }
}

impl MonteCarlo for RotatedMeasurement {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let (site_a, site_b) = self.correlation;
        ctx.measure("RotatedMeasurementEnergy", self.sampler.energy());
        ctx.measure("RotatedMeasurementSign", self.sampler.configuration_sign());
        ctx.measure("RotatedMeasurementWeight", self.sampler.weight());
        ctx.measure(
            "RotatedMeasurementSliceCorrelation",
            self.sampler.measurement_slice_correlation(site_a, site_b),
        );
    }

    fn name(&self) -> &'static str {
        "RotatedMeasurement"
    }
}

impl FromParams for RotatedMeasurement {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let (model, measured, correlation) = rotated_inputs(params)?;
        Self::new(model, measured, correlation, rng).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        rotated_inputs(params).map(|_| ())
    }
}

/// Resolve `measured`, `bond_operator` and `correlation` against the model.
fn rotated_inputs(params: &Params) -> Result<RotatedInputs, CarloError> {
    let model = model_from_params(params)?;
    let sites = model.sites();
    let encoded = params
        .get::<String>("measured")
        .ok_or_else(|| CarloError::InvalidConfig {
            field: "measured".into(),
            reason: "required: list the measured site pairs, e.g. `0-1,2-3`".into(),
        })?;
    let spec = params
        .get::<String>("bond_operator")
        .unwrap_or_else(|| "singlet".into());
    let operator = parse_bond_operator(&spec)?;
    let pairs = parse_measured_pairs(&encoded, sites)?;
    let correlation = match params.get::<String>("correlation") {
        Some(pair) => parse_site_pair(&pair, "correlation")?,
        None => (0, 1),
    };
    if correlation.0 >= sites || correlation.1 >= sites {
        return Err(CarloError::InvalidConfig {
            field: "correlation".into(),
            reason: format!(
                "sites ({}, {}) are outside the {sites}-site lattice",
                correlation.0, correlation.1
            ),
        });
    }
    let measured = pairs
        .into_iter()
        .map(|pair| (pair, vec![operator]))
        .collect();
    Ok((model, measured, correlation))
}

/// Parse a `measured` list such as `0-1,2-3` into disjoint site pairs.
fn parse_measured_pairs(encoded: &str, sites: usize) -> Result<Vec<(usize, usize)>, CarloError> {
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for token in encoded
        .split([',', ';', ' '])
        .filter(|part| !part.trim().is_empty())
    {
        let pair = parse_site_pair(token, "measured")?;
        if pair.0 == pair.1 {
            return Err(CarloError::InvalidConfig {
                field: "measured".into(),
                reason: format!("pair ({}, {}) joins a site to itself", pair.0, pair.1),
            });
        }
        if pair.0 >= sites || pair.1 >= sites {
            return Err(CarloError::InvalidConfig {
                field: "measured".into(),
                reason: format!(
                    "sites ({}, {}) are outside the {sites}-site lattice",
                    pair.0, pair.1
                ),
            });
        }
        if pairs.iter().any(|other| {
            other == &pair
                || (other.0, other.1) == (pair.1, pair.0)
                || other.0 == pair.0
                || other.0 == pair.1
                || other.1 == pair.0
                || other.1 == pair.1
        }) {
            return Err(CarloError::InvalidConfig {
                field: "measured".into(),
                reason: format!(
                    "pair ({}, {}) repeats or overlaps an earlier measured bond",
                    pair.0, pair.1
                ),
            });
        }
        pairs.push(pair);
    }
    if pairs.is_empty() {
        return Err(CarloError::InvalidConfig {
            field: "measured".into(),
            reason: "must contain at least one measured bond".into(),
        });
    }
    Ok(pairs)
}

/// Parse a two-site pair such as `0,1` or `0-1`.
fn parse_site_pair(encoded: &str, field: &str) -> Result<(usize, usize), CarloError> {
    let values: Vec<&str> = encoded
        .split([',', '-', ':', ';', ' '])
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

/// Parse `singlet`, `triplet` or `diag:d0,d1,d2,d3,e`.
fn parse_bond_operator(encoded: &str) -> Result<BondOperator, CarloError> {
    let spec = encoded.trim();
    match spec {
        "singlet" => Ok(BondOperator::singlet()),
        "triplet" => Ok(BondOperator::triplet()),
        _ => {
            let Some(entries) = spec.strip_prefix("diag:") else {
                return Err(CarloError::InvalidConfig {
                    field: "bond_operator".into(),
                    reason: format!(
                        "expected `singlet`, `triplet` or `diag:d0,d1,d2,d3,e`, got `{encoded}`"
                    ),
                });
            };
            let values: Vec<&str> = entries.split(',').map(str::trim).collect();
            if values.len() != 5 {
                return Err(CarloError::InvalidConfig {
                    field: "bond_operator".into(),
                    reason: format!(
                        "`diag:` needs four diagonal entries and one exchange, got {} value(s)",
                        values.len()
                    ),
                });
            }
            let mut parsed = [0.0f64; 5];
            for (slot, token) in parsed.iter_mut().zip(&values) {
                *slot = token
                    .parse::<f64>()
                    .map_err(|_| CarloError::InvalidConfig {
                        field: "bond_operator".into(),
                        reason: format!("cannot parse `{token}` as a number"),
                    })?;
            }
            BondOperator::new([parsed[0], parsed[1], parsed[2], parsed[3]], parsed[4]).map_err(
                |error| CarloError::InvalidConfig {
                    field: "bond_operator".into(),
                    reason: error.to_string(),
                },
            )
        }
    }
}
