//! Carlo.rs adapters for Lennard-Jones NVT, NPT and μVT simulations.

use crate::algorithms::SimulationPhase;
use crate::audit::{audit_particle_cache, should_audit_cache};
use crate::particle::{
    CanonicalParticleKernel, CutoffTreatment, InsertDeleteParticle, LennardJones, LogVolumeScale,
    OrthorhombicCell, ParticleAlgorithm, ParticleConfiguration, ParticleError,
    ParticleGrandCanonicalCore, ParticleMetropolisCore, ParticleNptMetropolisCore, ParticleSystem,
    SimulationCell, TranslateParticle,
};
use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, ParallelTemperingCompatible, Params};
use std::{fmt::Display, str::FromStr};

/// Generic continuous-particle Monte Carlo chain.
pub struct ParticleMC<const D: usize, P, A>
where
    P: crate::particle::PairPotential,
    A: ParticleAlgorithm<D, P>,
{
    /// Accepted particle state.
    pub system: ParticleSystem<D>,
    /// Pair-potential model.
    pub potential: P,
    /// Transition kernel.
    pub algorithm: A,
}

impl<const D: usize, P, A> ParticleMC<D, P, A>
where
    P: crate::particle::PairPotential,
    A: ParticleAlgorithm<D, P>,
{
    /// Compose an accepted state, potential and particle kernel.
    pub const fn new(system: ParticleSystem<D>, potential: P, algorithm: A) -> Self {
        Self {
            system,
            potential,
            algorithm,
        }
    }
}

impl<const D: usize, P, A> MonteCarlo for ParticleMC<D, P, A>
where
    P: crate::particle::PairPotential,
    A: ParticleAlgorithm<D, P>,
{
    type Rng = rand_xoshiro::Xoshiro256PlusPlus;

    fn sweep(&mut self, context: &mut Context<Self::Rng>) {
        let phase = SimulationPhase::from_run_phase(context.phase());
        self.algorithm
            .sweep_with_phase(&mut self.system, &self.potential, &mut context.rng, phase);
        let completed_sweeps = context.sweep_count().saturating_add(1);
        if should_audit_cache(completed_sweeps, 0) {
            audit_particle_cache(&self.system, &self.potential)
                .expect("automatic particle cache audit failed");
        }
    }

    fn measure(&mut self, context: &mut Context<Self::Rng>) {
        let particles = self.system.len() as f64;
        let volume = self.system.configuration().cell().volume();
        context.measure("Energy", self.system.energy);
        context.measure("ParticleNumber", particles);
        context.measure("Volume", volume);
        context.measure(
            "EnergyPerParticle",
            if particles == 0.0 {
                0.0
            } else {
                self.system.energy / particles
            },
        );
        context.measure("Density", particles / volume);
    }

    fn name(&self) -> &'static str {
        self.algorithm.name()
    }
}

impl<const D: usize, P, A> ParallelTemperingCompatible for ParticleMC<D, P, A>
where
    P: crate::particle::PairPotential,
    A: ParticleAlgorithm<D, P> + CanonicalParticleKernel,
{
    fn log_weight_ratio(&self, parameter: &str, new_value: f64) -> f64 {
        match parameter {
            "beta" => (self.system.beta - new_value) * self.system.energy,
            _ => panic!("unsupported particle PT parameter: {parameter}"),
        }
    }

    fn change_parameter(&mut self, parameter: &str, new_value: f64) {
        match parameter {
            "beta" => self
                .system
                .set_beta(new_value)
                .expect("parallel-tempering beta must be finite and non-negative"),
            _ => panic!("unsupported particle PT parameter: {parameter}"),
        }
    }
}

/// Ready-to-schedule monatomic Lennard-Jones NVT simulation.
pub type LennardJonesNvt<const D: usize> = ParticleMC<D, LennardJones, ParticleMetropolisCore<D>>;

/// Ready-to-schedule monatomic Lennard-Jones NPT simulation.
pub type LennardJonesNpt<const D: usize> =
    ParticleMC<D, LennardJones, ParticleNptMetropolisCore<D>>;

/// Ready-to-schedule monatomic Lennard-Jones grand-canonical simulation.
pub type LennardJonesMuVt<const D: usize> =
    ParticleMC<D, LennardJones, ParticleGrandCanonicalCore<D>>;

impl<const D: usize> FromParams for LennardJonesNvt<D> {
    fn validate_params(params: &Params) -> Result<(), CarloError> {
        parse_lj_params::<D>(params).map(|_| ())
    }

    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let parsed = parse_lj_params::<D>(params)?;
        let (system, potential) = build_lj_system(&parsed)?;
        let translation = build_translation(&parsed);
        let algorithm = ParticleMetropolisCore::new(parsed.max_displacement)
            .with_translation(translation)
            .with_energy_check_interval(parsed.energy_check_interval);
        Ok(Self::new(system, potential, algorithm))
    }
}

impl<const D: usize> FromParams for LennardJonesNpt<D> {
    fn validate_params(params: &Params) -> Result<(), CarloError> {
        let parsed = parse_lj_params::<D>(params)?;
        parse_npt_params(params, &parsed).map(|_| ())
    }

    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let parsed = parse_lj_params::<D>(params)?;
        let npt = parse_npt_params(params, &parsed)?;
        let (system, potential) = build_lj_system(&parsed)?;
        let volume = LogVolumeScale::new(npt.max_log_volume_change).with_adaptation(
            npt.target_acceptance,
            npt.adaptation_interval,
            npt.adaptation_gain,
            npt.minimum_log_volume_change,
            npt.maximum_log_volume_change,
        );
        let algorithm = ParticleNptMetropolisCore::new(
            parsed.max_displacement,
            npt.max_log_volume_change,
            npt.pressure,
        )
        .with_translation(build_translation(&parsed))
        .with_volume_proposal(volume)
        .with_volume_attempts(npt.volume_attempts)
        .with_energy_check_interval(parsed.energy_check_interval);
        Ok(Self::new(system, potential, algorithm))
    }
}

impl<const D: usize> FromParams for LennardJonesMuVt<D> {
    fn validate_params(params: &Params) -> Result<(), CarloError> {
        let parsed = parse_lj_params_allow_empty::<D>(params)?;
        let grand = parse_grand_canonical_params::<D>(params, &parsed)?;
        let (system, _) = build_lj_system(&parsed)?;
        grand
            .exchange
            .validate_state(&system)
            .map_err(particle_config_error)
    }

    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let parsed = parse_lj_params_allow_empty::<D>(params)?;
        let grand = parse_grand_canonical_params::<D>(params, &parsed)?;
        let (system, potential) = build_lj_system(&parsed)?;
        grand
            .exchange
            .validate_state(&system)
            .map_err(particle_config_error)?;
        let algorithm = ParticleGrandCanonicalCore::new(
            parsed.max_displacement,
            grand.exchange,
            grand.log_activity,
        )
        .with_translation(build_translation(&parsed))
        .with_exchange_attempts(grand.exchange_attempts)
        .with_energy_check_interval(parsed.energy_check_interval);
        Ok(Self::new(system, potential, algorithm))
    }
}

#[derive(Debug, Clone, Copy)]
struct ParsedNpt {
    pressure: f64,
    max_log_volume_change: f64,
    volume_attempts: u64,
    target_acceptance: f64,
    adaptation_interval: u64,
    adaptation_gain: f64,
    minimum_log_volume_change: f64,
    maximum_log_volume_change: f64,
}

#[derive(Debug, Clone)]
struct ParsedGrandCanonical {
    log_activity: f64,
    exchange_attempts: u64,
    exchange: InsertDeleteParticle,
}

#[derive(Debug, Clone, Copy)]
struct ParsedLennardJones<const D: usize> {
    n_particles: usize,
    lengths: [f64; D],
    beta: f64,
    sigma: f64,
    epsilon: f64,
    cutoff: f64,
    treatment: CutoffTreatment,
    max_displacement: f64,
    target_acceptance: f64,
    adaptation_interval: u64,
    adaptation_gain: f64,
    minimum_displacement: f64,
    maximum_displacement: f64,
    energy_check_interval: u64,
}

fn parse_lj_params<const D: usize>(params: &Params) -> Result<ParsedLennardJones<D>, CarloError> {
    parse_lj_params_impl(params, false)
}

fn parse_lj_params_allow_empty<const D: usize>(
    params: &Params,
) -> Result<ParsedLennardJones<D>, CarloError> {
    parse_lj_params_impl(params, true)
}

fn parse_lj_params_impl<const D: usize>(
    params: &Params,
    allow_empty: bool,
) -> Result<ParsedLennardJones<D>, CarloError> {
    let n_particles = parse_lj_particle_count::<D>(params, allow_empty)?;
    let beta = finite_non_negative(params, "beta", 1.0)?;
    let sigma = finite_positive(params, "sigma", 1.0)?;
    let epsilon = finite_non_negative(params, "epsilon", 1.0)?;
    let density = finite_positive(params, "density", 0.7)?;
    let lengths = parse_lj_lengths::<D>(params, n_particles, density)?;
    let cutoff = finite_positive(params, "cutoff", 2.5 * sigma)?;
    let treatment = parse_cutoff_treatment(params)?;
    let max_displacement = finite_positive(params, "max_displacement", 0.1 * sigma)?;
    let target_acceptance = finite_open_unit(params, "target_acceptance", 0.5)?;
    let adaptation_interval = required_positive(params, "adaptation_interval", 20u64)?;
    let adaptation_gain = finite_positive(params, "adaptation_gain", 0.5)?;
    let (minimum_displacement, maximum_displacement) =
        parse_lj_displacement_bounds(params, max_displacement)?;
    let energy_check_interval = parse_param(params, "energy_check_interval")?.unwrap_or(0u64);

    let potential = LennardJones::with_treatment(sigma, epsilon, cutoff, treatment)
        .map_err(particle_config_error)?;
    validate_lj_cell::<D>(lengths, &potential)?;

    Ok(ParsedLennardJones {
        n_particles,
        lengths,
        beta,
        sigma,
        epsilon,
        cutoff,
        treatment,
        max_displacement,
        target_acceptance,
        adaptation_interval,
        adaptation_gain,
        minimum_displacement,
        maximum_displacement,
        energy_check_interval,
    })
}

fn default_lj_particles<const D: usize>() -> usize {
    if D >= 3 {
        108
    } else {
        64
    }
}

fn parse_lj_particle_count<const D: usize>(
    params: &Params,
    allow_empty: bool,
) -> Result<usize, CarloError> {
    if D == 0 {
        return Err(invalid("dimension", "must be positive"));
    }
    let n_particles = parse_param(params, "n_particles")?.unwrap_or(default_lj_particles::<D>());
    if !allow_empty && n_particles == 0 {
        return Err(invalid("n_particles", "must be positive"));
    }
    Ok(n_particles)
}

fn parse_lj_lengths<const D: usize>(
    params: &Params,
    n_particles: usize,
    density: f64,
) -> Result<[f64; D], CarloError> {
    let reference_particles = n_particles.max(default_lj_particles::<D>());
    let inferred_length = (reference_particles as f64 / density).powf(1.0 / D as f64);
    let mut lengths = [0.0; D];
    for (axis, length) in lengths.iter_mut().enumerate() {
        *length = parse_lj_axis_length(params, axis, inferred_length)?;
    }
    Ok(lengths)
}

fn parse_lj_axis_length(
    params: &Params,
    axis: usize,
    inferred_length: f64,
) -> Result<f64, CarloError> {
    let key = axis_key(axis);
    if params.contains(key) {
        finite_positive(params, key, inferred_length)
    } else if params.contains("box_length") {
        finite_positive(params, "box_length", inferred_length)
    } else {
        Ok(inferred_length)
    }
}

fn parse_cutoff_treatment(params: &Params) -> Result<CutoffTreatment, CarloError> {
    let value = params
        .get::<String>("cutoff_treatment")
        .unwrap_or_else(|| "shifted_potential".to_string())
        .to_ascii_lowercase();
    match value.as_str() {
        "truncated" => Ok(CutoffTreatment::Truncated),
        "shifted" | "shifted_potential" => Ok(CutoffTreatment::ShiftedPotential),
        "shifted_force" => Ok(CutoffTreatment::ShiftedForce),
        _ => Err(invalid(
            "cutoff_treatment",
            "expected truncated, shifted_potential, or shifted_force",
        )),
    }
}

fn parse_lj_displacement_bounds(
    params: &Params,
    max_displacement: f64,
) -> Result<(f64, f64), CarloError> {
    let minimum = finite_positive(params, "minimum_displacement", max_displacement * 1e-6)?;
    let maximum = finite_positive(params, "maximum_displacement", max_displacement * 1e6)?;
    if maximum < minimum {
        return Err(invalid(
            "maximum_displacement",
            "must be greater than or equal to minimum_displacement",
        ));
    }
    Ok((minimum, maximum))
}

fn validate_lj_cell<const D: usize>(
    lengths: [f64; D],
    potential: &LennardJones,
) -> Result<(), CarloError> {
    let cell = OrthorhombicCell::new(lengths).map_err(particle_config_error)?;
    crate::particle::CellList::new(
        &ParticleConfiguration::new(Vec::new(), Vec::new(), cell).map_err(particle_config_error)?,
        <LennardJones as crate::particle::PairPotential>::cutoff_squared(potential),
    )
    .map_err(particle_config_error)?;
    Ok(())
}

fn build_lj_system<const D: usize>(
    parsed: &ParsedLennardJones<D>,
) -> Result<(ParticleSystem<D>, LennardJones), CarloError> {
    let cell = OrthorhombicCell::new(parsed.lengths).map_err(particle_config_error)?;
    let positions = regular_grid_positions(parsed.n_particles, &cell);
    let configuration = ParticleConfiguration::new(positions, vec![0; parsed.n_particles], cell)
        .map_err(particle_config_error)?;
    let potential = LennardJones::with_treatment(
        parsed.sigma,
        parsed.epsilon,
        parsed.cutoff,
        parsed.treatment,
    )
    .map_err(particle_config_error)?;
    let system = ParticleSystem::new(configuration, &potential, parsed.beta)
        .map_err(particle_config_error)?;
    Ok((system, potential))
}

fn build_translation<const D: usize>(parsed: &ParsedLennardJones<D>) -> TranslateParticle<D> {
    TranslateParticle::new(parsed.max_displacement).with_adaptation(
        parsed.target_acceptance,
        parsed.adaptation_interval,
        parsed.adaptation_gain,
        parsed.minimum_displacement,
        parsed.maximum_displacement,
    )
}

fn parse_npt_params<const D: usize>(
    params: &Params,
    _parsed: &ParsedLennardJones<D>,
) -> Result<ParsedNpt, CarloError> {
    let pressure = finite(params, "pressure", 1.0)?;
    let max_log_volume_change = finite_positive(params, "max_log_volume_change", 0.01)?;
    let volume_attempts = parse_param(params, "volume_attempts")?.unwrap_or(1u64);
    let target_acceptance = finite_open_unit(params, "volume_target_acceptance", 0.3)?;
    let adaptation_interval = required_positive(params, "volume_adaptation_interval", 20u64)?;
    let adaptation_gain = finite_positive(params, "volume_adaptation_gain", 0.5)?;
    let minimum_log_volume_change = finite_positive(
        params,
        "minimum_log_volume_change",
        max_log_volume_change * 1e-6,
    )?;
    let maximum_log_volume_change = finite_positive(
        params,
        "maximum_log_volume_change",
        (max_log_volume_change * 1e6).min(100.0),
    )?;
    if maximum_log_volume_change < minimum_log_volume_change {
        return Err(invalid(
            "maximum_log_volume_change",
            "must be greater than or equal to minimum_log_volume_change",
        ));
    }
    Ok(ParsedNpt {
        pressure,
        max_log_volume_change,
        volume_attempts,
        target_acceptance,
        adaptation_interval,
        adaptation_gain,
        minimum_log_volume_change,
        maximum_log_volume_change,
    })
}

fn parse_grand_canonical_params<const D: usize>(
    params: &Params,
    parsed: &ParsedLennardJones<D>,
) -> Result<ParsedGrandCanonical, CarloError> {
    let log_activity = if params.contains("log_activity") {
        finite(params, "log_activity", 0.0)?
    } else {
        let chemical_potential = finite(params, "chemical_potential", 0.0)?;
        let thermal_wavelength = finite_positive(params, "thermal_wavelength", 1.0)?;
        parsed.beta * chemical_potential - D as f64 * thermal_wavelength.ln()
    };
    let exchange_attempts = parse_param(params, "exchange_attempts")?.unwrap_or(1u64);
    let insertion_probability = finite_open_unit(params, "insertion_probability", 0.5)?;
    let minimum_particles = parse_param(params, "minimum_particles")?.unwrap_or(0usize);
    let maximum_particles = parse_param(params, "maximum_particles")?;
    let exchange = InsertDeleteParticle::new(0)
        .with_insertion_probability(insertion_probability)
        .with_particle_bounds(minimum_particles, maximum_particles)
        .map_err(particle_config_error)?;
    Ok(ParsedGrandCanonical {
        log_activity,
        exchange_attempts,
        exchange,
    })
}

fn regular_grid_positions<const D: usize>(
    n_particles: usize,
    cell: &OrthorhombicCell<D>,
) -> Vec<[f64; D]> {
    let points_per_axis = (n_particles as f64).powf(1.0 / D as f64).ceil() as usize;
    let points_per_axis = points_per_axis.max(1);
    let mut positions = Vec::with_capacity(n_particles);
    for linear in 0..n_particles {
        let mut index = linear;
        let mut position = [0.0; D];
        for (axis, value) in position.iter_mut().enumerate() {
            let coordinate = index % points_per_axis;
            index /= points_per_axis;
            *value = (coordinate as f64 + 0.5) * cell.lengths()[axis] / points_per_axis as f64;
        }
        positions.push(position);
    }
    positions
}

fn axis_key(axis: usize) -> &'static str {
    const KEYS: [&str; 6] = ["Lx", "Ly", "Lz", "Lw", "Lv", "Lu"];
    KEYS.get(axis).copied().unwrap_or("box_length")
}

fn parse_param<T>(params: &Params, key: &str) -> Result<Option<T>, CarloError>
where
    T: FromStr,
    T::Err: Display,
{
    if !params.contains(key) {
        return Ok(None);
    }
    params
        .get::<T>(key)
        .map(Some)
        .ok_or_else(|| invalid(key, "could not parse value"))
}

fn required_positive<T>(params: &Params, key: &str, default: T) -> Result<T, CarloError>
where
    T: FromStr + Copy + PartialOrd + From<u8>,
    T::Err: Display,
{
    let value = parse_param(params, key)?.unwrap_or(default);
    if value > T::from(0) {
        Ok(value)
    } else {
        Err(invalid(key, "must be positive"))
    }
}

fn finite(params: &Params, key: &str, default: f64) -> Result<f64, CarloError> {
    let value = parse_param(params, key)?.unwrap_or(default);
    if value.is_finite() {
        Ok(value)
    } else {
        Err(invalid(key, "must be finite"))
    }
}

fn finite_positive(params: &Params, key: &str, default: f64) -> Result<f64, CarloError> {
    let value = parse_param(params, key)?.unwrap_or(default);
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(invalid(key, "must be finite and positive"))
    }
}

fn finite_non_negative(params: &Params, key: &str, default: f64) -> Result<f64, CarloError> {
    let value = parse_param(params, key)?.unwrap_or(default);
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(invalid(key, "must be finite and non-negative"))
    }
}

fn finite_open_unit(params: &Params, key: &str, default: f64) -> Result<f64, CarloError> {
    let value = parse_param(params, key)?.unwrap_or(default);
    if value.is_finite() && (0.0..1.0).contains(&value) {
        Ok(value)
    } else {
        Err(invalid(key, "must lie strictly between zero and one"))
    }
}

fn invalid(field: impl Into<String>, reason: impl Into<String>) -> CarloError {
    CarloError::InvalidConfig {
        field: field.into(),
        reason: reason.into(),
    }
}

fn particle_config_error(error: ParticleError) -> CarloError {
    invalid("particle_system", error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use carlo_rs::{RayonBackend, RunConfig, Scheduler};

    #[test]
    fn scheduler_runs_two_dimensional_lj_nvt() {
        let mut params = Params::new();
        params.set("n_particles", 25usize);
        params.set("density", 0.5);
        params.set("cutoff", 2.0);
        params.set("beta", 0.8);
        params.set("max_displacement", 0.15);
        let results = Scheduler::new(
            RayonBackend::new(1),
            RunConfig {
                thermalization_sweeps: 20,
                measurement_sweeps: 40,
                binsize: 10,
                base_seed: 71,
                ..Default::default()
            },
        )
        .run_one::<LennardJonesNvt<2>>(&params);
        assert!(results.get("Energy").is_some());
        assert!(results.get("EnergyPerParticle").is_some());
        assert!(results.get("Density").is_some());
    }

    #[test]
    fn invalid_minimum_image_cutoff_is_rejected() {
        let mut params = Params::new();
        params.set("n_particles", 8usize);
        params.set("box_length", 4.0);
        params.set("cutoff", 2.1);
        assert!(LennardJonesNvt::<3>::validate_params(&params).is_err());
    }

    #[test]
    fn scheduler_runs_two_dimensional_lj_npt() {
        let mut params = Params::new();
        params.set("n_particles", 16usize);
        params.set("density", 0.2);
        params.set("cutoff", 1.5);
        params.set("pressure", 0.1);
        params.set("max_log_volume_change", 0.002);
        let results = Scheduler::new(
            RayonBackend::new(1),
            RunConfig {
                thermalization_sweeps: 10,
                measurement_sweeps: 20,
                binsize: 5,
                base_seed: 73,
                ..Default::default()
            },
        )
        .run_one::<LennardJonesNpt<2>>(&params);
        assert!(results.get("Volume").is_some());
        assert!(results.get("Density").is_some());
    }

    #[test]
    fn scheduler_runs_two_dimensional_lj_grand_canonical() {
        let mut params = Params::new();
        params.set("n_particles", 0usize);
        params.set("box_length", 8.0);
        params.set("cutoff", 1.0);
        params.set("beta", 0.5);
        params.set("log_activity", -2.0);
        params.set("maximum_particles", 12usize);
        params.set("exchange_attempts", 2u64);
        let results = Scheduler::new(
            RayonBackend::new(1),
            RunConfig {
                thermalization_sweeps: 10,
                measurement_sweeps: 20,
                binsize: 5,
                base_seed: 79,
                ..Default::default()
            },
        )
        .run_one::<LennardJonesMuVt<2>>(&params);
        assert!(results.get("ParticleNumber").is_some());
        assert!(results.get("Density").is_some());
    }

    #[test]
    fn chemical_potential_activity_uses_dimension_and_thermal_wavelength() {
        let mut params = Params::new();
        params.set("n_particles", 4usize);
        params.set("box_length", 10.0);
        params.set("cutoff", 1.0);
        params.set("beta", 2.0);
        params.set("chemical_potential", -1.5);
        params.set("thermal_wavelength", 2.0);
        let parsed = parse_lj_params::<3>(&params).unwrap();
        let grand = parse_grand_canonical_params::<3>(&params, &parsed).unwrap();
        let expected = -3.0 - 3.0 * 2.0f64.ln();
        assert!((grand.log_activity - expected).abs() < 1e-12);
    }
}
