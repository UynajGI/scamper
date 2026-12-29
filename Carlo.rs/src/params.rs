//! Typed key-value parameter store for simulation configuration.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::CarloError;

/// Generic parameter container with string keys.
///
/// Values are stored as strings internally and parsed on retrieval via
/// [`get::<T>()`](Params::get). This keeps the container serializable
/// while allowing callers to read typed values without downstream crates
/// needing to agree on a schema.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Params {
    values: HashMap<String, String>,
}

impl Params {
    /// Create an empty parameter set.
    pub fn new() -> Self {
        Self {
            values: HashMap::new(),
        }
    }

    /// Set a parameter (converts to string).
    pub fn set<T: ToString>(&mut self, key: &str, value: T) {
        self.values.insert(key.to_string(), value.to_string());
    }

    /// Get a parameter (parses from string).
    pub fn get<T: std::str::FromStr>(&self, key: &str) -> Option<T> {
        self.values.get(key).and_then(|v| v.parse::<T>().ok())
    }

    /// Check if a parameter exists.
    pub fn contains(&self, key: &str) -> bool {
        self.values.contains_key(key)
    }

    /// Iterate over the keys this set carries, in sorted order.
    ///
    /// Sorted so diagnostics are reproducible regardless of insertion order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        let mut keys: Vec<&str> = self.values.keys().map(String::as_str).collect();
        keys.sort_unstable();
        keys.into_iter()
    }

    /// Number of parameters in the set.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the set carries no parameters.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Reject keys the consumer does not understand.
    ///
    /// [`Params`] deliberately has no schema: `get()` returns `None` for an
    /// unknown key and every consumer silently falls back to a default. That
    /// turns `betta=2.0` (a typo) into a run with the default coupling, which
    /// looks like a successful simulation. A consumer that knows its own key
    /// set calls this first and fails loudly instead.
    ///
    /// Returns [`CarloError::InvalidConfig`] naming the first unknown key in
    /// sorted order, with the accepted keys listed in the reason so the caller
    /// can fix the parameter file without reading the source.
    ///
    /// # Errors
    ///
    /// [`CarloError::InvalidConfig`] when `params` carries a key outside
    /// `known`.
    pub fn assert_known(&self, known: &[&str]) -> Result<(), CarloError> {
        let Some(unknown) = self
            .keys()
            .find(|key| !known.iter().any(|allowed| allowed == key))
        else {
            return Ok(());
        };
        Err(CarloError::InvalidConfig {
            field: unknown.to_string(),
            reason: format!("unknown parameter; accepted keys are: {}", known.join(", ")),
        })
    }

    /// Merge another Params, overwriting duplicates.
    pub fn merge(&mut self, other: &Params) {
        for (k, v) in &other.values {
            self.values.insert(k.clone(), v.clone());
        }
    }
}

impl Default for Params {
    fn default() -> Self {
        Self::new()
    }
}
