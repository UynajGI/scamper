use scamper::carlo_rs::{CarloError, Params};

pub(super) struct Capabilities {
    pub model: &'static str,
    pub update: &'static str,
    pub measurements: [&'static str; 2],
    pub checkpoint_schema: Option<&'static str>,
}

pub(super) const CAPS: Capabilities = Capabilities {
    model: "two-level",
    update: "metropolis-flip",
    measurements: ["Occupation", "Spin"],
    checkpoint_schema: None,
};

impl Capabilities {
    pub fn request(&self) -> Params {
        let mut p = Params::new();
        p.set("model", self.model);
        p.set("update", self.update);
        p.set("measurements", self.measurements.join(","));
        p.set("resume", false);
        p
    }

    pub fn validate(&self, p: &Params) -> Result<(), CarloError> {
        p.assert_known(&["model", "update", "measurements", "resume"])?;
        for (key, expected) in [("model", self.model), ("update", self.update)] {
            if p.get::<String>(key).as_deref() != Some(expected) {
                return Err(CarloError::InvalidConfig {
                    field: key.into(),
                    reason: format!("expected {expected}"),
                });
            }
        }
        // The estimator emits a paired record on every production sweep.
        let requested = p.get::<String>("measurements").unwrap_or_default();
        let pair = self.measurements.join(",");
        if requested != pair {
            return Err(CarloError::InvalidConfig {
                field: "measurements".into(),
                reason: format!("unsupported measurements {requested:?}, expected pair {pair}"),
            });
        }
        match p.get::<bool>("resume") {
            Some(false) => Ok(()),
            Some(true) => Err(CarloError::InvalidConfig {
                field: "resume".into(),
                reason: format!(
                    "cannot resume with checkpoint schema {:?}",
                    self.checkpoint_schema
                ),
            }),
            None => Err(CarloError::InvalidConfig {
                field: "resume".into(),
                reason: "expected a boolean".into(),
            }),
        }
    }
}
