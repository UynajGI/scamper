use super::{invalid, BTreeMap, CarloError, Observable, Segment, Spec};

pub struct Measurements<M> {
    primary: fn(&M) -> f64,
    definitions: BTreeMap<String, Observable>,
    callbacks: BTreeMap<String, fn(&M) -> f64>,
}

impl<M> Measurements<M> {
    pub fn new(primary: fn(&M) -> f64) -> Self {
        Self {
            primary,
            definitions: BTreeMap::new(),
            callbacks: BTreeMap::new(),
        }
    }

    pub fn register(
        &mut self,
        name: &str,
        definition: Observable,
        measure: fn(&M) -> f64,
    ) -> Result<(), CarloError> {
        if name.trim().is_empty()
            || definition.unit.trim().is_empty()
            || definition.normalization.trim().is_empty()
            || self.callbacks.contains_key(name)
        {
            return Err(invalid(format!("invalid or duplicate observable {name:?}")));
        }
        self.definitions.insert(name.into(), definition);
        self.callbacks.insert(name.into(), measure);
        Ok(())
    }

    pub(super) fn bind(&mut self, spec: &Spec) -> Result<(), CarloError> {
        self.register(&spec.name, spec.observable.clone(), self.primary)
    }

    pub(super) fn definitions(&self) -> &BTreeMap<String, Observable> {
        &self.definitions
    }

    pub(super) fn verify(&self, stored: &BTreeMap<String, Observable>) -> Result<(), CarloError> {
        for (name, definition) in stored {
            if self.definitions.get(name) != Some(definition) {
                return Err(invalid(format!("missing or changed observable {name:?}")));
            }
        }
        Ok(())
    }

    pub(super) fn record(
        &self,
        model: &M,
        samples: &mut BTreeMap<String, Vec<f64>>,
        historical: Option<&Segment>,
    ) -> Result<(), CarloError> {
        for (name, observe) in &self.callbacks {
            if historical.is_some_and(|s| !s.observables.contains_key(name)) {
                continue;
            }
            let value = observe(model);
            if !value.is_finite() {
                return Err(invalid(format!("non-finite observation {name:?}")));
            }
            samples.entry(name.clone()).or_default().push(value);
        }
        Ok(())
    }
}

pub(super) fn matches_samples(
    segment: Option<&Segment>,
    samples: &BTreeMap<String, Vec<f64>>,
) -> bool {
    match segment {
        Some(segment) => segment.samples == *samples,
        None => samples.is_empty(),
    }
}
