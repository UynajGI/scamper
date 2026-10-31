//! Carlo.rs adapter for finite-temperature Hubbard DQMC.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::capabilities::determinant::MatrixError;
use crate::graph::{CsrGraph, EdgeSpec};

use super::afqmc::AfqmcSampler;
use super::ctaux::LatticeAuxSampler;
use super::ctint::CtintLatticeSampler;
use super::dqmc::DqmcSampler;
use super::hubbard::HubbardModel;

/// Runnable Hubbard DQMC.
pub struct DqmcHubbard {
    sampler: DqmcSampler,
    green_probe: Option<(f64, usize, usize)>,
}

impl DqmcHubbard {
    /// Construct from a validated model and a seeded RNG.
    pub fn new(model: HubbardModel, rng: &mut Xoshiro256PlusPlus) -> Result<Self, MatrixError> {
        Ok(Self {
            sampler: DqmcSampler::new(model, rng)?,
            green_probe: None,
        })
    }

    /// Current sampler state.
    pub fn sampler(&self) -> &DqmcSampler {
        &self.sampler
    }
}

impl MonteCarlo for DqmcHubbard {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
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
    }

    fn name(&self) -> &'static str {
        "DqmcHubbard"
    }
}

impl FromParams for DqmcHubbard {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let model = hubbard_from_params(params)?;
        let green_probe = green_probe(params, &model)?;
        let stabilize = params.get::<bool>("stabilize").unwrap_or(false);
        DqmcSampler::with_stabilization(model, rng, stabilize)
            .map(|sampler| Self {
                sampler,
                green_probe,
            })
            .map_err(matrix_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        hubbard_validate(params)
    }
}

/// Runnable lattice CT-INT for the Hubbard model.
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
    /// Construct from the shifted non-interacting model.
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
        let shifted = HubbardModel::new(
            graph,
            hopping,
            interaction,
            chemical_potential + 0.5 * interaction,
            beta,
            slices,
        )
        .map_err(model_error)?;
        let proposals = params.get::<usize>("proposals_per_sweep").unwrap_or(16);
        Self::new(shifted, k_parameter, proposals).map_err(ctaux_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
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

fn required<T: std::str::FromStr>(params: &Params, field: &str) -> Result<T, CarloError> {
    params
        .get::<T>(field)
        .ok_or_else(|| CarloError::InvalidConfig {
            field: field.into(),
            reason: "missing or unparsable".into(),
        })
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
