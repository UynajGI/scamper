//! Carlo.rs adapter for the longitudinal spin-boson continuous-time cluster
//! solver.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand::RngExt;

use crate::adapters::carlo::{csv_f64, invalid, reject_unknown_keys, required_named as required};
use crate::impurity::spin_boson::bath::{Bath, PowerLawBath, SingleModeBath, TabulatedBath};
use crate::impurity::spin_boson::cluster::cluster_builder::ContinuousTimeClusterEngine;
use crate::impurity::spin_boson::cluster::retarded_bonds::LongitudinalSpinBosonModel;
use crate::impurity::spin_boson::cluster::segments::LongitudinalWorldline;
use crate::impurity::ImpurityError;

/// Scalar measurements of a longitudinal continuous-time worldline.
#[derive(Debug, Clone, PartialEq)]
pub struct LongitudinalClusterObservables {
    pub magnetization_sigma_z: f64,
    pub magnetization_s_z: f64,
    pub magnetization_sigma_z_squared: f64,
    pub magnetization_sigma_z_fourth: f64,
    pub correlation_sigma_z: Vec<f64>,
    pub correlation_s_z: Vec<f64>,
    pub kink_count: f64,
    /// Exact expansion-order estimator for `-(Delta/2) sigma_x`.
    pub transverse_field_energy: f64,
    /// Configuration estimator of `(epsilon/2) sigma_z`.
    pub longitudinal_field_energy: f64,
}

/// Measure exact diagonal observables of a piecewise-constant worldline.
pub fn measure_cluster_observables(
    worldline: &LongitudinalWorldline,
    model: &LongitudinalSpinBosonModel,
    correlation_bins: usize,
) -> LongitudinalClusterObservables {
    let bins = correlation_bins.max(1);
    let magnetization_sigma_z = worldline.integrated_sigma_z();
    let correlation_sigma_z = (0..bins)
        .map(|index| {
            let delta = worldline.beta() * index as f64 / bins as f64;
            worldline.correlation_sigma_z(delta)
        })
        .collect::<Vec<_>>();
    let correlation_s_z = correlation_sigma_z
        .iter()
        .map(|value| 0.25 * value)
        .collect::<Vec<_>>();
    let kink_count = worldline.kink_count() as f64;
    LongitudinalClusterObservables {
        magnetization_sigma_z,
        magnetization_s_z: 0.5 * magnetization_sigma_z,
        magnetization_sigma_z_squared: magnetization_sigma_z * magnetization_sigma_z,
        magnetization_sigma_z_fourth: magnetization_sigma_z.powi(4),
        correlation_sigma_z,
        correlation_s_z,
        kink_count,
        transverse_field_energy: -kink_count / worldline.beta(),
        longitudinal_field_energy: 0.5 * model.bias() * magnetization_sigma_z,
    }
}

/// Runnable longitudinal spin-boson continuous-time cluster simulation.
pub struct LongitudinalSpinBosonClusterQmc {
    worldline: LongitudinalWorldline,
    engine: ContinuousTimeClusterEngine,
    correlation_bins: usize,
}

impl LongitudinalSpinBosonClusterQmc {
    /// Construct from an already-built longitudinal model.
    pub fn new(
        model: LongitudinalSpinBosonModel,
        beta: f64,
        initial_spin: i8,
        correlation_bins: usize,
    ) -> Result<Self, ImpurityError> {
        Ok(Self {
            worldline: LongitudinalWorldline::new(beta, initial_spin)?,
            engine: ContinuousTimeClusterEngine::new(model),
            correlation_bins: correlation_bins.max(1),
        })
    }

    /// Current worldline.
    #[inline]
    pub const fn worldline(&self) -> &LongitudinalWorldline {
        &self.worldline
    }

    /// Cluster update engine.
    #[inline]
    pub const fn engine(&self) -> &ContinuousTimeClusterEngine {
        &self.engine
    }

    /// Mutable cluster update engine for diagnostics and validation settings.
    #[inline]
    pub fn engine_mut(&mut self) -> &mut ContinuousTimeClusterEngine {
        &mut self.engine
    }
}

impl MonteCarlo for LongitudinalSpinBosonClusterQmc {
    type Rng = rand_xoshiro::Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.engine
            .update(&mut self.worldline, &mut ctx.rng)
            .unwrap_or_else(|error| {
                panic!("longitudinal spin-boson cluster sweep failed: {error}")
            });
        ctx.record_attempts(1);
        ctx.record_accepted_moves(1);
        // Per-sweep reports are stored and measured in `measure`; recording
        // them here would mix thermalization into production observables.
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let observables = measure_cluster_observables(
            &self.worldline,
            self.engine.model(),
            self.correlation_bins,
        );
        let report = self.engine.last_report();
        let beta = self.worldline.beta();

        ctx.measure(
            "ClusterMagnetizationSigmaZ",
            observables.magnetization_sigma_z,
        );
        ctx.measure("ClusterMagnetizationSz", observables.magnetization_s_z);
        ctx.measure("ClusterM2SigmaZ", observables.magnetization_sigma_z_squared);
        ctx.measure(
            "ClusterM2Sz",
            observables.magnetization_s_z * observables.magnetization_s_z,
        );
        ctx.measure("ClusterM4SigmaZ", observables.magnetization_sigma_z_fourth);
        ctx.measure(
            "ClusterChiSigmaZRaw",
            beta * observables.magnetization_sigma_z_squared,
        );
        ctx.measure(
            "ClusterChiSzRaw",
            beta * observables.magnetization_s_z * observables.magnetization_s_z,
        );
        ctx.try_measure_array("ClusterCorrelationSigmaZ", &observables.correlation_sigma_z)
            .expect("ClusterCorrelationSigmaZ length changed mid-run");
        ctx.try_measure_array("ClusterCorrelationSz", &observables.correlation_s_z)
            .expect("ClusterCorrelationSz length changed mid-run");
        ctx.measure("ClusterKinkCount", observables.kink_count);
        ctx.measure(
            "ClusterTransverseFieldEnergy",
            observables.transverse_field_energy,
        );
        ctx.measure(
            "ClusterLongitudinalFieldEnergy",
            observables.longitudinal_field_energy,
        );

        ctx.measure("ClusterInsertedCuts", report.inserted_cuts as f64);
        ctx.measure("ClusterSegments", report.segments as f64);
        ctx.measure("ClusterSameSpinPairs", report.same_spin_pairs as f64);
        ctx.measure("ClusterRetardedBonds", report.retarded_bonds as f64);
        ctx.measure("ClusterCount", report.clusters as f64);
        ctx.measure("ClusterFinalKinks", report.final_kinks as f64);
        ctx.measure(
            "ClusterImprovedMagnetizationSigmaZ",
            report.improved_magnetization_sigma_z,
        );
        ctx.measure("ClusterImprovedM2SigmaZ", report.improved_m2_sigma_z);
        ctx.measure(
            "ClusterImprovedMagnetizationSz",
            0.5 * report.improved_magnetization_sigma_z,
        );
        ctx.measure("ClusterImprovedM2Sz", 0.25 * report.improved_m2_sigma_z);
        ctx.measure(
            "ClusterImprovedChiSigmaZRaw",
            beta * report.improved_m2_sigma_z,
        );
        ctx.measure(
            "ClusterImprovedChiSzRaw",
            0.25 * beta * report.improved_m2_sigma_z,
        );
    }

    fn name(&self) -> &'static str {
        "LongitudinalSpinBosonClusterQmc"
    }
}

/// Every parameter key these adapters read.
///
/// Anything outside this list used to be dropped on the floor: the shared
/// helpers fall back to a default, so a typo looked like a working run.
const CLUSTER_KNOWN_KEYS: &[&str] = &[
    "alpha",
    "bath",
    "bath_omegas",
    "bath_weights",
    "beta",
    "bias",
    "correlation_bins",
    "delta",
    "epsilon",
    "g",
    "g_s",
    "g_sigma",
    "kernel_quadrature",
    "lambda",
    "max_auxiliary_cuts",
    "omega0",
    "omega_c",
    "s",
    "tunnelling",
    "validate_each_sweep",
];

impl FromParams for LongitudinalSpinBosonClusterQmc {
    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let ClusterFields {
            beta,
            tunnelling,
            bias,
            bath,
            lambda,
        } = cluster_fields(params)?;
        let model = LongitudinalSpinBosonModel::new(
            bath,
            lambda,
            tunnelling,
            bias,
            params.get::<usize>("kernel_quadrature").unwrap_or(64),
        )
        .map_err(to_carlo_error)?;
        let initial_spin = if rng.random::<bool>() { 1 } else { -1 };
        let mut simulation = Self::new(
            model,
            beta,
            initial_spin,
            params.get::<usize>("correlation_bins").unwrap_or(64),
        )
        .map_err(to_carlo_error)?;
        simulation
            .engine
            .set_validate_each_sweep(params.get::<bool>("validate_each_sweep").unwrap_or(false));
        simulation.engine.set_max_auxiliary_cuts(
            params
                .get::<usize>("max_auxiliary_cuts")
                .unwrap_or(1_000_000),
        );
        Ok(simulation)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
        cluster_fields(params).map(|_| ())
    }
}

struct ClusterFields {
    beta: f64,
    tunnelling: f64,
    bias: f64,
    bath: Bath,
    lambda: f64,
}

fn cluster_fields(params: &Params) -> Result<ClusterFields, CarloError> {
    reject_unknown_keys(params, CLUSTER_KNOWN_KEYS)?;
    let beta = required::<f64>(params, "beta")?;
    if !beta.is_finite() || beta <= 0.0 {
        return Err(invalid(
            "beta",
            format!("must be finite and positive, got {beta}"),
        ));
    }
    let tunnelling = aliased_field(params, "tunnelling", "delta")?;
    let bias = aliased_field(params, "epsilon", "bias")?;
    let (bath, lambda) = bath_and_coupling(params)?;
    Ok(ClusterFields {
        beta,
        tunnelling,
        bias,
        bath,
        lambda,
    })
}

fn optional_field(params: &Params, key: &str) -> Result<Option<f64>, CarloError> {
    params
        .get::<String>(key)
        .map(|raw| {
            raw.parse::<f64>()
                .ok()
                .filter(|value| value.is_finite())
                .ok_or_else(|| invalid(key, format!("got `{raw}`, supply a finite number")))
        })
        .transpose()
}

fn conflict(params: &Params, field: &str, other: &str, advice: &str) -> CarloError {
    let value = params.get::<String>(field).unwrap_or_default();
    let second = params.get::<String>(other).unwrap_or_default();
    invalid(
        field,
        format!("`{field}={value}` conflicts with `{other}={second}`. {advice}"),
    )
}

fn aliased_field(params: &Params, field: &str, alias: &str) -> Result<f64, CarloError> {
    // An explicit zero participates in comparison just like any other value.
    match (
        optional_field(params, field)?,
        optional_field(params, alias)?,
    ) {
        (Some(a), Some(b)) if a != b => Err(conflict(
            params,
            field,
            alias,
            "Supply only one key or set both to the same value.",
        )),
        (Some(value), _) | (None, Some(value)) => Ok(value),
        (None, None) => Ok(0.0),
    }
}

fn validate_coupling_keys(params: &Params) -> Result<(), CarloError> {
    // Check presence before converting couplings, including explicitly supplied zeros.
    for (field, alternatives) in [
        ("lambda", &["alpha", "g", "g_sigma", "g_s"][..]),
        ("g_s", &["g", "g_sigma"][..]),
    ] {
        if !params.contains(field) {
            continue;
        }
        if let Some(&other) = alternatives.iter().find(|key| params.contains(key)) {
            return Err(conflict(params, field, other, "Supply only one coupling."));
        }
    }
    Ok(())
}

fn single_mode_coupling(params: &Params, lambda: Option<f64>) -> Result<(Bath, f64), CarloError> {
    let g = aliased_field(params, "g_sigma", "g")?;
    let g_s = optional_field(params, "g_s")?;
    let omega = params.get::<f64>("omega0").unwrap_or(1.0);
    let mode = SingleModeBath::new(omega).map_err(to_carlo_error)?;
    let coupling = if let Some(value) = lambda {
        value
    } else if let Some(g_s) = g_s {
        // `g_s S_z (b+b^dagger)` equals `(g_s/2) sigma_z (b+b^dagger)`.
        0.25 * g_s * g_s / mode.omega()
    } else {
        g * g / mode.omega()
    };
    Ok((Bath::SingleMode(mode), coupling))
}

fn power_law_coupling(params: &Params, lambda: Option<f64>) -> Result<(Bath, f64), CarloError> {
    let exponent = params.get::<f64>("s").unwrap_or(0.8);
    let cutoff = params.get::<f64>("omega_c").unwrap_or(1.0);
    let power = PowerLawBath::new(exponent, cutoff).map_err(to_carlo_error)?;
    let coupling = if let Some(value) = lambda {
        value
    } else {
        let alpha = optional_field(params, "alpha")?.unwrap_or(0.0);
        2.0 * alpha * power.cutoff() / power.exponent()
    };
    Ok((Bath::PowerLaw(power), coupling))
}

fn tabulated_coupling(
    params: &Params,
    lambda: Option<f64>,
    bath: &str,
) -> Result<(Bath, f64), CarloError> {
    let coupling = lambda.ok_or_else(|| {
        invalid(
            "lambda",
            format!("`bath={bath}` requires explicit `lambda`"),
        )
    })?;
    let frequencies = parse_csv(params, "bath_omegas").map_err(to_carlo_error)?;
    let weights = parse_csv(params, "bath_weights").map_err(to_carlo_error)?;
    let table = TabulatedBath::new(frequencies, weights).map_err(to_carlo_error)?;
    Ok((Bath::Tabulated(table), coupling))
}

fn bath_and_coupling(params: &Params) -> Result<(Bath, f64), CarloError> {
    let bath = params
        .get::<String>("bath")
        .unwrap_or_else(|| "powerlaw".into());
    validate_coupling_keys(params)?;
    let reject = |keys: &[&str], advice: &str| {
        if let Some(&key) = keys.iter().find(|key| params.contains(key)) {
            let value = params.get::<String>(key).unwrap_or_default();
            return Err(invalid(
                key,
                format!("`{key}={value}` is incompatible with `bath={bath}`. {advice}"),
            ));
        }
        Ok(())
    };
    let lambda = optional_field(params, "lambda")?;
    match bath.to_ascii_lowercase().as_str() {
        "single" | "single_mode" | "single-mode" => {
            reject(&["alpha"], "Use g, g_sigma, g_s or lambda.")?;
            single_mode_coupling(params, lambda)
        }
        "powerlaw" | "power_law" | "power-law" => {
            reject(&["g", "g_sigma", "g_s"], "Use alpha or lambda.")?;
            power_law_coupling(params, lambda)
        }
        "tabulated" | "discrete" => {
            reject(&["alpha", "g", "g_sigma", "g_s"], "Use explicit lambda.")?;
            tabulated_coupling(params, lambda, &bath)
        }
        _ => Err(invalid(
            "bath",
            format!("unsupported bath `{bath}`. Use single, powerlaw or tabulated."),
        )),
    }
}

fn parse_csv(params: &Params, key: &str) -> Result<Vec<f64>, ImpurityError> {
    let raw = params
        .get::<String>(key)
        .ok_or_else(|| ImpurityError::parameter(key, "comma-separated values are required"))?;
    csv_f64(&raw).map_err(|reason| ImpurityError::parameter(key, reason))
}

fn to_carlo_error(error: ImpurityError) -> CarloError {
    CarloError::InvalidConfig {
        field: "impurity.cluster".into(),
        reason: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use crate::impurity::spin_boson::bath::{Bath, SingleModeBath};

    use super::*;

    #[test]
    fn constant_worldline_observables_are_exact() {
        let model = LongitudinalSpinBosonModel::with_default_quadrature(
            Bath::SingleMode(SingleModeBath::new(1.0).expect("mode")),
            0.0,
            0.0,
            0.4,
        )
        .expect("model");
        let worldline = LongitudinalWorldline::new(5.0, -1).expect("worldline");
        let observables = measure_cluster_observables(&worldline, &model, 8);
        assert_eq!(observables.magnetization_sigma_z, -1.0);
        assert!(observables
            .correlation_sigma_z
            .iter()
            .all(|value| (*value - 1.0).abs() < f64::EPSILON));
        assert!((observables.longitudinal_field_energy + 0.2).abs() < 1e-14);
    }

    #[test]
    fn params_construct_single_mode_cluster_solver() {
        let mut params = Params::new();
        params.set("beta", 4.0);
        params.set("bath", "single");
        params.set("omega0", 1.2);
        params.set("g", 0.3);
        params.set("tunnelling", 0.8);
        params.set("epsilon", 0.1);
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(3);
        let simulation =
            LongitudinalSpinBosonClusterQmc::from_params(&params, &mut rng).expect("simulation");
        assert!((simulation.worldline().beta() - 4.0).abs() < f64::EPSILON);
        assert!((simulation.engine().model().tunnelling() - 0.8).abs() < f64::EPSILON);
        let expected_lambda = 0.3 * 0.3 / 1.2;
        assert!((simulation.engine().model().lambda() - expected_lambda).abs() < 1e-14);
    }
}
