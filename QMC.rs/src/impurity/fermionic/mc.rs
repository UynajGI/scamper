//! Carlo.rs adapters for the fermionic impurity solvers.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::impurity::ImpurityError;

use super::ctaux::CauxSampler;
use super::cthyb::CthybSampler;
use super::ctint::CtiSampler;
use super::siam::{BathLevel, SiamModel};

/// Runnable CT-INT impurity solver.
pub struct CtiSiam {
    sampler: CtiSampler,
}

impl CtiSiam {
    /// Construct from a validated model.
    pub fn new(model: SiamModel, proposals_per_sweep: usize) -> Result<Self, ImpurityError> {
        Ok(Self {
            sampler: CtiSampler::new(model, proposals_per_sweep)?,
        })
    }

    /// Current sampler state.
    pub fn sampler(&self) -> &CtiSampler {
        &self.sampler
    }
}

impl MonteCarlo for CtiSiam {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        self.sampler.sweep(&mut ctx.rng);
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
        ctx.measure_array("CtiGreen", &signed_green)
            .expect("CtiGreen length changed mid-run");
    }

    fn name(&self) -> &'static str {
        "CtiSiam"
    }
}

impl FromParams for CtiSiam {
    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        let model = siam_from_params(params)?;
        let proposals = params.get::<usize>("proposals_per_sweep").unwrap_or(16);
        Self::new(model, proposals).map_err(to_carlo_error)
    }

    fn validate_params(params: &Params) -> Result<(), CarloError> {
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
        ctx.measure_array("CauxGreen", &signed_green)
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
        ctx.measure_array("CthybGreen", &signed_green)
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
        siam_validate(params)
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

fn required<T: std::str::FromStr>(params: &Params, field: &str) -> Result<T, CarloError> {
    params
        .get::<T>(field)
        .ok_or_else(|| CarloError::InvalidConfig {
            field: field.into(),
            reason: "missing or unparsable".into(),
        })
}

fn csv_f64(params: &Params, field: &str) -> Result<Vec<f64>, CarloError> {
    let Some(raw) = params.get::<String>(field) else {
        return Ok(Vec::new());
    };
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }
    raw.split(',')
        .map(|token| {
            token
                .trim()
                .parse::<f64>()
                .map_err(|_| CarloError::InvalidConfig {
                    field: field.into(),
                    reason: format!("cannot parse `{}` as f64", token.trim()),
                })
        })
        .collect()
}

fn to_carlo_error(error: ImpurityError) -> CarloError {
    CarloError::InvalidConfig {
        field: "ctint".into(),
        reason: error.to_string(),
    }
}
