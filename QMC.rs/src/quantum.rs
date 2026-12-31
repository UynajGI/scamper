mod archive;
mod chain;
mod equilibrium;
mod finite;
mod path;

pub use chain::*;
pub use equilibrium::*;
pub use finite::*;
pub use path::*;

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Identity {
    pub name: String,
    pub version: String,
    pub parameters: BTreeMap<String, f64>,
}

impl Identity {
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            version: version.into(),
            parameters: BTreeMap::new(),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() || self.version.trim().is_empty() {
            return Err("callback name and version must be nonempty".into());
        }
        for (key, value) in &self.parameters {
            if key.trim().is_empty() || !value.is_finite() {
                return Err(format!(
                    "invalid physical parameter {key:?} in {}",
                    self.name
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Boundary {
    Open,
    HardWall { lower: f64, upper: f64 },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Axis {
    pub id: String,
    pub unit: String,
    pub mass: f64,
    pub boundary: Boundary,
}

impl Axis {
    pub fn new(
        id: impl Into<String>,
        unit: impl Into<String>,
        mass: f64,
        boundary: Boundary,
    ) -> Self {
        Self {
            id: id.into(),
            unit: unit.into(),
            mass,
            boundary,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.id.trim().is_empty() || self.unit.trim().is_empty() {
            return Err("axis identifier and unit must be nonempty".into());
        }
        if !self.mass.is_finite() || self.mass <= 0.0 {
            return Err(format!("axis {} requires positive finite mass", self.id));
        }
        if let Boundary::HardWall { lower, upper } = self.boundary {
            if !lower.is_finite() || !upper.is_finite() || lower >= upper {
                return Err(format!("invalid hard walls for {}", self.id));
            }
        }
        Ok(())
    }

    pub fn contains(&self, x: f64) -> bool {
        x.is_finite()
            && match self.boundary {
                Boundary::Open => true,
                Boundary::HardWall { lower, upper } => (lower..=upper).contains(&x),
            }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PimcConfig {
    pub beta: f64,
    pub beads: usize,
    pub local_step: f64,
    pub global_step: f64,
    pub warmup: usize,
    pub stride: usize,
    pub seed: u64,
    pub chain: u64,
}

impl PimcConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.beads == 0 || self.stride == 0 {
            return Err("bead count and measurement stride must be positive".into());
        }
        for (field, value) in [
            ("beta", self.beta),
            ("imaginary time step", self.beta / self.beads as f64),
            ("local step", self.local_step),
            ("global step", self.global_step),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(format!("{field} must be positive and finite"));
            }
        }
        Ok(())
    }
}
