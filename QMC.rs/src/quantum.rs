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
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Parameter {
    Bool(bool),
    Integer(i64),
    Unsigned(u64),
    Text(String),
    Vector(Vec<f64>),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Identity {
    pub name: String,
    pub version: String,
    pub parameters: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub typed_parameters: BTreeMap<String, Parameter>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub data_sha256: BTreeMap<String, String>,
}

impl Identity {
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            version: version.into(),
            parameters: BTreeMap::new(),
            typed_parameters: BTreeMap::new(),
            data_sha256: BTreeMap::new(),
        }
    }

    pub fn with_data(mut self, name: impl Into<String>, bytes: &[u8]) -> Result<Self, String> {
        let key = name.into();
        if key.trim().is_empty() || self.data_sha256.contains_key(&key) {
            return Err(format!("empty or duplicate data identifier {key:?}"));
        }
        self.data_sha256
            .insert(key, format!("{:x}", Sha256::digest(bytes)));
        self.validate()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() || self.version.trim().is_empty() {
            return Err("callback name and version must be nonempty".into());
        }
        for (key, value) in &self.typed_parameters {
            if key.trim().is_empty() || self.parameters.contains_key(key) {
                return Err(format!(
                    "empty or duplicate parameter {key:?} in {}",
                    self.name
                ));
            }
            if let Parameter::Vector(values) = value {
                if values.iter().any(|x| !x.is_finite()) {
                    return Err(format!("non-finite vector {key:?} in {}", self.name));
                }
            }
        }
        for (key, hash) in &self.data_sha256 {
            if key.trim().is_empty()
                || hash.len() != 64
                || !hash
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            {
                return Err(format!("invalid SHA-256 for {key:?} in {}", self.name));
            }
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
