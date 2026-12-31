use super::{archive, Model, ThermalResult};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::Path;

const KIND: &str = "finite-equilibrium";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermalScan {
    metadata: Value,
    limit: usize,
    results: Vec<ThermalResult>,
}

fn provenance(model: &Model, limit: usize) -> Result<Value, String> {
    let issues = model.thermal_rejections(1.0, limit);
    if !issues.is_empty() {
        return Err(issues.join("; "));
    }
    Ok(json!({
        "model":model.metadata()?,
        "algorithm":"nalgebra complex Hermitian eigendecomposition/v1",
        "ensemble":"canonical trace over the declared tensor basis",
        "dimension_limit":limit,
    }))
}

impl ThermalScan {
    pub fn new(model: &Model, limit: usize) -> Result<Self, String> {
        Ok(Self {
            metadata: provenance(model, limit)?,
            limit,
            results: Vec::new(),
        })
    }

    pub fn metadata(&self) -> &Value {
        &self.metadata
    }
    pub fn results(&self) -> &[ThermalResult] {
        &self.results
    }

    pub fn append(&mut self, model: &Model, betas: &[f64]) -> Result<(), String> {
        if self.metadata != provenance(model, self.limit)? {
            return Err("thermal scan model changed".into());
        }
        let results = betas
            .iter()
            .map(|&beta| model.thermal(beta, self.limit))
            .collect::<Result<Vec<_>, _>>()?;
        self.results.extend(results);
        Ok(())
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        archive::store(path.as_ref(), KIND, self, |old| {
            old.metadata == self.metadata
                && old.limit == self.limit
                && self.results.starts_with(&old.results)
        })
    }

    pub fn restore(model: &Model, limit: usize, path: impl AsRef<Path>) -> Result<Self, String> {
        let scan: Self = archive::load(path.as_ref(), KIND)?;
        if scan.limit != limit || scan.metadata != provenance(model, limit)? {
            return Err("thermal archive model, truncation or solver changed".into());
        }
        Ok(scan)
    }
}
