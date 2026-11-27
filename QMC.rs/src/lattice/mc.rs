//! Carlo.rs adapter for continuous-time spin-lattice QMC.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};

use crate::adapters::carlo::{reject_unknown_keys, required};
use crate::algorithm::{QmcKernel, UpdateSchedule};
use crate::graph::{CsrGraph, EdgeSpec};
use crate::lattice::local_space::SpinSpace;

use super::configuration::LatticeConfiguration;
use super::error::LatticeQmcError;
use super::model::{
    EdgeCoupling, GaugePolicy, PositiveOperatorModel, SiteCoupling, SpinLatticeModel,
    SpinModelBuilder,
};
use super::observables::{LatticeMeasureView, LatticeObservablePlan};
use super::scattering::ScatteringPolicy;
use super::updates::ContinuousLatticeEngine;

/// Runnable continuous-time lattice simulation.
///
/// The default model is [`SpinLatticeModel`]; custom models implement
/// [`PositiveOperatorModel`] and use [`crate::carlo_rs::Run::from_parts`].
pub struct LatticeQmc<M: PositiveOperatorModel + 'static = SpinLatticeModel> {
    configuration: LatticeConfiguration,
    engine: ContinuousLatticeEngine<M>,
    observables: LatticeObservablePlan<M>,
    adaptive_schedule: bool,
    adaptation_interval: usize,
    adaptation_samples: usize,
    adaptation_order_sum: usize,
}

impl<M: PositiveOperatorModel + 'static> LatticeQmc<M> {
    /// Construct from a compiled model.
    pub fn new(
        model: M,
        beta: f64,
        schedule: UpdateSchedule,
        rng: &mut rand_xoshiro::Xoshiro256PlusPlus,
    ) -> Result<Self, LatticeQmcError> {
        let configuration = LatticeConfiguration::random(beta, &model, rng)?;
        Ok(Self {
            configuration,
            engine: ContinuousLatticeEngine::new(model, schedule),
            observables: LatticeObservablePlan::default_set(),
            adaptive_schedule: false,
            adaptation_interval: 100,
            adaptation_samples: 0,
            adaptation_order_sum: 0,
        })
    }

    /// Current sampled configuration.
    pub fn configuration(&self) -> &LatticeConfiguration {
        &self.configuration
    }

    /// Update engine and compiled model.
    pub fn engine(&self) -> &ContinuousLatticeEngine<M> {
        &self.engine
    }

    /// Current observable plan.
    pub fn observables(&self) -> &LatticeObservablePlan<M> {
        &self.observables
    }

    /// Replace the observable plan.
    pub fn set_observables(&mut self, observables: LatticeObservablePlan<M>) {
        self.observables = observables;
    }

    /// Replace the observable plan, consuming the simulation.
    pub fn with_observables(mut self, observables: LatticeObservablePlan<M>) -> Self {
        self.observables = observables;
        self
    }

    /// Enable warmup-only schedule adaptation.
    pub fn set_adaptive_schedule(&mut self, enabled: bool, interval: usize) {
        self.adaptive_schedule = enabled;
        self.adaptation_interval = interval.max(1);
    }

    fn adapt_during_warmup(&mut self, thermalized: bool) {
        if !self.adaptive_schedule || thermalized {
            return;
        }
        self.adaptation_samples += 1;
        self.adaptation_order_sum += self.configuration.expansion_order();
        if self.adaptation_samples < self.adaptation_interval {
            return;
        }
        let mean_order = self.adaptation_order_sum as f64 / self.adaptation_samples as f64;
        let previous = self.engine.schedule();
        self.engine.set_schedule(UpdateSchedule::new(
            mean_order.ceil().max(1.0) as usize,
            mean_order.sqrt().ceil().max(1.0) as usize,
            previous.max_loop_steps_factor,
        ));
        self.adaptation_samples = 0;
        self.adaptation_order_sum = 0;
    }
}

impl<M: PositiveOperatorModel + 'static> MonteCarlo for LatticeQmc<M> {
    type Rng = rand_xoshiro::Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.engine
            .sweep(&mut self.configuration, &mut ctx.rng)
            .unwrap_or_else(|error| panic!("continuous-time lattice sweep failed: {error}"));
        self.adapt_during_warmup(ctx.is_thermalized());
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let Self {
            configuration,
            engine,
            observables,
            ..
        } = self;
        let mut view = LatticeMeasureView::new(configuration, engine.model(), engine.stats());
        observables
            .measure_all(&mut view, |name, value| ctx.measure(name, value))
            .unwrap_or_else(|error| panic!("lattice measurement failed: {error}"));
    }

    fn name(&self) -> &'static str {
        "LatticeQmc"
    }
}

/// Every parameter key the adapters in this module read.
///
/// The entry points here share one parameter grammar, so a key that is
/// valid for a sibling adapter is not a typo. Anything outside this list
/// would be silently ignored by the shared helpers, which is exactly the
/// failure mode [`reject_unknown_keys`] exists to close.
const LATTICE_KNOWN_KEYS: &[&str] = &[
    "adaptation_interval",
    "adaptive_schedule",
    "adjacency",
    "beta",
    "bond_shift",
    "D",
    "diagonal_proposals",
    "dims",
    "directed_loops",
    "edges",
    "gauge",
    "h_x",
    "h_z",
    "J",
    "J_x",
    "J_xy",
    "J_y",
    "J_z",
    "L",
    "Lx",
    "Ly",
    "max_loop_steps_factor",
    "model",
    "n_sites",
    "observables",
    "pbc",
    "scattering",
    "shift_margin",
    "site_shift",
    "spin",
    "spins_by_site",
    "strict_loop_limits",
    "topology",
    "two_s",
    "two_s_by_site",
    "validate_each_sweep",
];

impl FromParams for LatticeQmc<SpinLatticeModel> {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let graph = graph_from_params(params).map_err(to_carlo_error)?;
        let space = spin_space_from_params(params, graph.site_count()).map_err(to_carlo_error)?;
        let model_name = params
            .get::<String>("model")
            .unwrap_or_else(|| "heisenberg".into())
            .to_ascii_lowercase();
        let edge = edge_coupling_from_params(params, &model_name)?;
        let site = SiteCoupling {
            h_x: params.get::<f64>("h_x").unwrap_or(0.0),
            h_z: params.get::<f64>("h_z").unwrap_or(0.0),
            single_ion: params.get::<f64>("D").unwrap_or(0.0),
            shift: params.get::<f64>("site_shift"),
        };
        let gauge_policy = match params
            .get::<String>("gauge")
            .unwrap_or_else(|| "auto".into())
            .to_ascii_lowercase()
            .as_str()
        {
            "auto" | "marshall" => GaugePolicy::Auto,
            "identity" | "none" => GaugePolicy::Identity,
            other => {
                return Err(CarloError::InvalidConfig {
                    field: "gauge".into(),
                    reason: format!("unsupported gauge policy `{other}`"),
                })
            }
        };
        let scattering_policy = scattering_policy_from_params(params)?;
        let mut builder = SpinModelBuilder::new(graph, space)
            .name(model_name)
            .uniform_edge(edge)
            .uniform_site(site)
            .gauge_policy(gauge_policy)
            .scattering_policy(scattering_policy);
        if let Some(margin) = params.get::<f64>("shift_margin") {
            builder = builder.shift_margin(margin);
        }
        let model = builder.build().map_err(to_carlo_error)?;
        let schedule = schedule_from_params(params);
        let beta = required::<f64>(params, "beta")?;
        let observables = observable_plan_from_params(params)?;
        let mut simulation = Self::new(model, beta, schedule, rng).map_err(to_carlo_error)?;
        simulation.observables = observables;
        simulation
            .engine
            .set_validate_each_sweep(params.get::<bool>("validate_each_sweep").unwrap_or(false));
        simulation
            .engine
            .set_strict_loop_limits(params.get::<bool>("strict_loop_limits").unwrap_or(false));
        simulation.set_adaptive_schedule(
            params.get::<bool>("adaptive_schedule").unwrap_or(true),
            params.get::<usize>("adaptation_interval").unwrap_or(100),
        );
        Ok(simulation)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        reject_unknown_keys(params, LATTICE_KNOWN_KEYS)?;
        let beta = required::<f64>(params, "beta")?;
        if !beta.is_finite() || beta <= 0.0 {
            return Err(CarloError::InvalidConfig {
                field: "beta".into(),
                reason: format!("must be finite and positive, got {beta}"),
            });
        }
        // Reject unknown model names up front so a typo can never silently
        // build a zero-coupling (free-spin) model.
        let model_name = params
            .get::<String>("model")
            .unwrap_or_else(|| "heisenberg".into())
            .to_ascii_lowercase();
        edge_coupling_from_params(params, &model_name)?;
        observable_plan_from_params(params)?;
        Ok(())
    }
}

fn observable_plan_from_params(
    params: &Params,
) -> Result<LatticeObservablePlan<SpinLatticeModel>, CarloError> {
    let Some(raw) = params.get::<String>("observables") else {
        return Ok(LatticeObservablePlan::default_set());
    };
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "" => Err(CarloError::InvalidConfig {
            field: "observables".into(),
            reason: "empty value; use `default`, `none`, or a comma-separated list".into(),
        }),
        "default" | "all" => Ok(LatticeObservablePlan::default_set()),
        "none" => Ok(LatticeObservablePlan::none()),
        _ => {
            let names: Vec<&str> = trimmed
                .split(',')
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .collect();
            LatticeObservablePlan::from_names(&names).map_err(|error| CarloError::InvalidConfig {
                field: "observables".into(),
                reason: error.to_string(),
            })
        }
    }
}

pub(crate) fn scattering_policy_from_params(
    params: &Params,
) -> Result<ScatteringPolicy, CarloError> {
    match params
        .get::<String>("scattering")
        .unwrap_or_else(|| "low_bounce".into())
        .to_ascii_lowercase()
        .as_str()
    {
        "low_bounce" | "low-bounce" => Ok(ScatteringPolicy::LowBounce),
        "metropolis" => Ok(ScatteringPolicy::Metropolis),
        other => Err(CarloError::InvalidConfig {
            field: "scattering".into(),
            reason: format!("unsupported scattering policy `{other}`"),
        }),
    }
}

pub(crate) fn schedule_from_params(params: &Params) -> UpdateSchedule {
    UpdateSchedule::new(
        params.get::<usize>("diagonal_proposals").unwrap_or(1),
        params.get::<usize>("directed_loops").unwrap_or(1),
        params.get::<usize>("max_loop_steps_factor").unwrap_or(32),
    )
}

pub(crate) fn graph_from_params(params: &Params) -> Result<CsrGraph, LatticeQmcError> {
    let topology = params
        .get::<String>("topology")
        .unwrap_or_else(|| "chain".into())
        .to_ascii_lowercase();
    let periodic = params.get::<bool>("pbc").unwrap_or(true);
    match topology.as_str() {
        "chain" => {
            CsrGraph::chain(params.get::<usize>("L").unwrap_or(16), periodic).map_err(Into::into)
        }
        "square" => {
            let width = params
                .get::<usize>("Lx")
                .or_else(|| params.get::<usize>("L"))
                .unwrap_or(8);
            let height = params
                .get::<usize>("Ly")
                .or_else(|| params.get::<usize>("L"))
                .unwrap_or(width);
            CsrGraph::square(width, height, periodic).map_err(Into::into)
        }
        "hypercubic" => {
            let dimensions = parse_usize_csv(params, "dims")?;
            CsrGraph::hypercubic(&dimensions, periodic).map_err(Into::into)
        }
        "edges" | "edge_list" | "edge-list" => {
            let n_sites = required_lattice::<usize>(params, "n_sites")?;
            let encoded = params
                .get::<String>("edges")
                .ok_or_else(|| LatticeQmcError::parameter("edges", "missing edge list"))?;
            let specs = parse_edge_list(&encoded)?;
            if specs.is_empty() {
                // An explicitly empty edge list would silently compile a
                // coupling-free model; require at least one edge here.
                return Err(LatticeQmcError::parameter(
                    "edges",
                    "the edge list is empty; an explicit edge-list topology needs at \
                     least one edge",
                ));
            }
            CsrGraph::from_edges(n_sites, specs).map_err(Into::into)
        }
        "adjacency" => {
            let encoded = params
                .get::<String>("adjacency")
                .ok_or_else(|| LatticeQmcError::parameter("adjacency", "missing adjacency rows"))?;
            CsrGraph::from_adjacency(&parse_adjacency(&encoded)?).map_err(Into::into)
        }
        other => Err(LatticeQmcError::parameter(
            "topology",
            format!("unsupported topology `{other}`"),
        )),
    }
}

fn edge_coupling_from_params(params: &Params, model: &str) -> Result<EdgeCoupling, CarloError> {
    let mut coupling = match model {
        "heisenberg" => EdgeCoupling::heisenberg(params.get::<f64>("J").unwrap_or(1.0)),
        "xy" => EdgeCoupling::xxz(
            params
                .get::<f64>("J_xy")
                .or_else(|| params.get::<f64>("J"))
                .unwrap_or(1.0),
            0.0,
        ),
        "xxz" => EdgeCoupling::xxz(
            params
                .get::<f64>("J_xy")
                .or_else(|| params.get::<f64>("J"))
                .unwrap_or(1.0),
            params
                .get::<f64>("J_z")
                .or_else(|| params.get::<f64>("J"))
                .unwrap_or(1.0),
        ),
        "xyz" => EdgeCoupling::xyz(
            params.get::<f64>("J_x").unwrap_or(1.0),
            params.get::<f64>("J_y").unwrap_or(1.0),
            params.get::<f64>("J_z").unwrap_or(1.0),
        ),
        "tfim" | "transverse_field_ising" | "transverse-field-ising" => {
            EdgeCoupling::xxz(0.0, params.get::<f64>("J_z").unwrap_or(1.0))
        }
        // An unknown model name must never fall through to zero couplings:
        // that would silently simulate free spins instead of the requested
        // physics (input-validation audit, criterion G).
        other => {
            return Err(CarloError::InvalidConfig {
                field: "model".into(),
                reason: format!(
                    "unsupported lattice model `{other}` (expected one of \
                                 heisenberg, xy, xxz, xyz, tfim)"
                ),
            })
        }
    };
    coupling.shift = params.get::<f64>("bond_shift");
    Ok(coupling)
}

fn spin_space_from_params(
    params: &Params,
    site_count: usize,
) -> Result<SpinSpace, LatticeQmcError> {
    if let Some(encoded) = params.get::<String>("two_s_by_site") {
        let values = parse_u16_values(&encoded, "two_s_by_site")?;
        if values.len() != site_count {
            return Err(LatticeQmcError::parameter(
                "two_s_by_site",
                format!("expected {site_count} entries, got {}", values.len()),
            ));
        }
        return SpinSpace::site_resolved(values).map_err(Into::into);
    }
    if let Some(encoded) = params.get::<String>("spins_by_site") {
        let values = encoded
            .split(',')
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(|value| {
                value.parse::<f64>().map_err(|_| {
                    LatticeQmcError::parameter(
                        "spins_by_site",
                        format!("cannot parse `{value}` as a spin"),
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if values.len() != site_count {
            return Err(LatticeQmcError::parameter(
                "spins_by_site",
                format!("expected {site_count} entries, got {}", values.len()),
            ));
        }
        let two_s = values
            .into_iter()
            .map(|spin| spin_to_two_s(spin, "spins_by_site"))
            .collect::<Result<Vec<_>, _>>()?;
        return SpinSpace::site_resolved(two_s).map_err(Into::into);
    }
    let two_s = if let Some(two_s) = params.get::<u16>("two_s") {
        if two_s == 0 {
            return Err(LatticeQmcError::parameter("two_s", "must be positive"));
        }
        two_s
    } else {
        spin_to_two_s(params.get::<f64>("spin").unwrap_or(0.5), "spin")?
    };
    SpinSpace::uniform(site_count, two_s).map_err(Into::into)
}

fn spin_to_two_s(spin: f64, field: &str) -> Result<u16, LatticeQmcError> {
    let two_s = 2.0 * spin;
    let rounded = two_s.round();
    if !spin.is_finite()
        || spin <= 0.0
        || (two_s - rounded).abs() > 1.0e-10
        || rounded > f64::from(u16::MAX)
    {
        return Err(LatticeQmcError::parameter(
            field,
            "must contain positive integer or half-integer spins",
        ));
    }
    Ok(rounded as u16)
}

fn parse_u16_values(encoded: &str, field: &str) -> Result<Vec<u16>, LatticeQmcError> {
    encoded
        .split(',')
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| {
            value.parse::<u16>().map_err(|_| {
                LatticeQmcError::parameter(field, format!("cannot parse `{value}` as u16"))
            })
        })
        .collect()
}

fn parse_usize_csv(params: &Params, field: &str) -> Result<Vec<usize>, LatticeQmcError> {
    let encoded = params
        .get::<String>(field)
        .ok_or_else(|| LatticeQmcError::parameter(field, "missing comma-separated values"))?;
    encoded
        .split(',')
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| {
            value.parse::<usize>().map_err(|_| {
                LatticeQmcError::parameter(field, format!("cannot parse `{value}` as usize"))
            })
        })
        .collect()
}

fn parse_edge_list(encoded: &str) -> Result<Vec<EdgeSpec>, LatticeQmcError> {
    encoded
        .split([',', ';'])
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .map(|token| {
            let normalized = token.replace('-', ":");
            let fields: Vec<_> = normalized.split(':').collect();
            if !(2..=4).contains(&fields.len()) {
                return Err(LatticeQmcError::parameter(
                    "edges",
                    format!("edge `{token}` must be u:v[:kind[:weight]]"),
                ));
            }
            let source = fields[0].parse::<usize>().map_err(|_| {
                LatticeQmcError::parameter("edges", format!("invalid source in `{token}`"))
            })?;
            let target = fields[1].parse::<usize>().map_err(|_| {
                LatticeQmcError::parameter("edges", format!("invalid target in `{token}`"))
            })?;
            let kind = fields
                .get(2)
                .map_or(Ok(0), |value| value.parse::<u16>())
                .map_err(|_| {
                    LatticeQmcError::parameter("edges", format!("invalid kind in `{token}`"))
                })?;
            let weight = fields
                .get(3)
                .map_or(Ok(1.0), |value| value.parse::<f64>())
                .map_err(|_| {
                    LatticeQmcError::parameter("edges", format!("invalid weight in `{token}`"))
                })?;
            Ok(EdgeSpec::typed(source, target, kind, weight))
        })
        .collect()
}

fn parse_adjacency(encoded: &str) -> Result<Vec<Vec<usize>>, LatticeQmcError> {
    encoded
        .split(';')
        .map(|row| {
            row.split(',')
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(|value| {
                    value.parse::<usize>().map_err(|_| {
                        LatticeQmcError::parameter(
                            "adjacency",
                            format!("cannot parse neighbor `{value}`"),
                        )
                    })
                })
                .collect()
        })
        .collect()
}

fn required_lattice<T: std::str::FromStr>(
    params: &Params,
    field: &str,
) -> Result<T, LatticeQmcError> {
    params
        .get::<T>(field)
        .ok_or_else(|| LatticeQmcError::parameter(field, "missing or unparsable"))
}

pub(crate) fn to_carlo_error(error: LatticeQmcError) -> CarloError {
    CarloError::InvalidConfig {
        field: "lattice_qmc".into(),
        reason: error.to_string(),
    }
}
