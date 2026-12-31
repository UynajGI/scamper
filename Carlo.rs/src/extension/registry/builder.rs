use super::*;
use std::sync::Arc;

type Factory<S> = dyn Fn(&Step<'_>) -> Outcome<S> + Send + Sync;
type Restore<S> = dyn Fn(&Step<'_>, &[u8]) -> Outcome<S> + Send + Sync;
type Save<S> = dyn Fn(&S) -> Outcome<Vec<u8>> + Send + Sync;
type Callback<S, T> = dyn Fn(&mut S, &Step<'_>) -> Outcome<T> + Send + Sync;
#[cfg(feature = "mpi")]
type Collective<S> =
    dyn Fn(&mut S, &Step<'_>, &crate::extension::SimpleCommunicator) -> Outcome<()> + Send + Sync;
type Probe = dyn Fn(&Point) -> Outcome<()> + Send + Sync;
type Preview = dyn Fn(&Point) -> Outcome<Value> + Send + Sync;

struct Kernel<S, T> {
    implementation: Implementation,
    probe: Box<Probe>,
    run: Arc<Callback<S, T>>,
}

struct Operation<S, T> {
    component: Component,
    definition: Value,
    kernels: BTreeMap<String, Kernel<S, T>>,
}

type Operations<S, T> = BTreeMap<String, Operation<S, T>>;

impl<S, T> Operation<S, T> {
    fn register(
        operations: &mut Operations<S, T>,
        component: Component,
        definition: Value,
        kernel: Kernel<S, T>,
    ) -> Outcome<()> {
        validate_component(&component)?;
        validate_implementation(&kernel.implementation)?;
        let id = component.id.clone();
        let device = kernel.implementation.device.clone();
        if let Some(existing) = operations.get_mut(&id) {
            if existing.component != component || existing.definition != definition {
                return Err(format!("conflicting declarations for {id}"));
            }
            if existing.kernels.contains_key(&device) {
                return Err(format!("duplicate implementation for {id} on {device}"));
            }
            existing.kernels.insert(device, kernel);
        } else {
            operations.insert(
                id,
                Self {
                    component,
                    definition,
                    kernels: BTreeMap::from([(device, kernel)]),
                },
            );
        }
        Ok(())
    }

    fn declaration(&self) -> Value {
        let implementations: Vec<_> = self.kernels.values().map(|k| &k.implementation).collect();
        json!({
            "id": self.component.id,
            "version": self.component.version,
            "parameters": self.component.parameters,
            "definition": self.definition,
            "implementations": implementations,
        })
    }

    fn select(&self, plan: &mut Plan, key: &str, remote: bool) -> Outcome<()> {
        let request = requested(&plan.point, key);
        let candidates: &[&str] = match request {
            "auto" => &["gpu", "cpu"],
            "gpu" => &["gpu"],
            "cpu" => &["cpu"],
            _ => return Err(format!("invalid devices.{key}={request}")),
        };
        let mut rejected = Vec::new();
        for &device in candidates {
            let Some(kernel) = self.kernels.get(device) else {
                rejected.push(format!("{device} not registered"));
                continue;
            };
            if remote {
                plan.reasons.insert(
                    key.to_owned(),
                    format!("{device} availability pending launch"),
                );
                plan.operations
                    .insert(key.to_owned(), kernel.implementation.clone());
                return Ok(());
            }
            if let Err(error) = (kernel.probe)(&plan.point) {
                rejected.push(format!("{device}: {error}"));
                continue;
            }
            let mut reason = if request == "auto" {
                format!("auto selected {device} (GPU preferred)")
            } else {
                format!("explicit {device} request")
            };
            if !rejected.is_empty() {
                reason.push_str(&format!("; {}", rejected.join(", ")));
            }
            plan.reasons.insert(key.to_owned(), reason);
            plan.operations
                .insert(key.to_owned(), kernel.implementation.clone());
            return Ok(());
        }
        Err(format!(
            "devices.{key}={request} unavailable for {}: {}; registered devices: {:?}",
            self.component.id,
            rejected.join(", "),
            self.kernels.keys()
        ))
    }

    fn bind(&self, plan: &Plan, key: &str) -> Outcome<Arc<Callback<S, T>>> {
        let selected = plan
            .operations
            .get(key)
            .ok_or_else(|| format!("missing operation {key}"))?;
        let kernel = self
            .kernels
            .get(&selected.device)
            .filter(|k| k.implementation == *selected)
            .ok_or_else(|| format!("unregistered implementation for {key}: {selected:?}"))?;
        Ok(Arc::clone(&kernel.run))
    }
}

/// A statically composed model with a single concrete state type per chain.
/// Register the builder itself as a `Model`. Factories and restore callbacks own
/// initialization of the chain's random stream and its checkpoint representation.
pub struct ModelBuilder<S> {
    component: Component,
    schema: String,
    factory: Box<Factory<S>>,
    restore: Box<Restore<S>>,
    save: Arc<Save<S>>,
    updates_locked: bool,
    #[cfg(feature = "mpi")]
    collective: BTreeMap<(String, String), Arc<Collective<S>>>,
    preview: Box<Preview>,
    updates: Operations<S, ()>,
    observables: Operations<S, Value>,
}

impl<S: Send + 'static> ModelBuilder<S> {
    pub fn new(
        component: Component,
        schema: impl Into<String>,
        factory: impl Fn(&Step<'_>) -> Outcome<S> + Send + Sync + 'static,
        restore: impl Fn(&Step<'_>, &[u8]) -> Outcome<S> + Send + Sync + 'static,
        checkpoint: impl Fn(&S) -> Outcome<Vec<u8>> + Send + Sync + 'static,
    ) -> Outcome<Self> {
        validate_component(&component)?;
        let schema = schema.into();
        if schema.trim().is_empty() {
            return Err("missing state schema".into());
        }
        Ok(Self {
            component,
            schema,
            factory: Box::new(factory),
            restore: Box::new(restore),
            save: Arc::new(checkpoint),
            updates_locked: false,
            #[cfg(feature = "mpi")]
            collective: BTreeMap::new(),
            preview: Box::new(|_| Ok(json!({}))),
            updates: BTreeMap::new(),
            observables: BTreeMap::new(),
        })
    }

    // Replay must use the same update path as live execution.
    pub(super) fn lock_updates(&mut self) {
        self.updates_locked = true;
    }

    /// Validate the resolved combination and return plan metadata. This callback
    /// and all device probes must be side-effect free and consume no sampling RNG.
    pub fn set_preflight(
        &mut self,
        preview: impl Fn(&Point) -> Outcome<Value> + Send + Sync + 'static,
    ) {
        self.preview = Box::new(preview);
    }

    /// Repeat with the same component for a second device. Supply `|_| Ok(())`
    /// for an implementation that is always available.
    pub fn register_update(
        &mut self,
        component: Component,
        implementation: Implementation,
        probe: impl Fn(&Point) -> Outcome<()> + Send + Sync + 'static,
        run: impl Fn(&mut S, &Step<'_>) -> Outcome<()> + Send + Sync + 'static,
    ) -> Outcome<()> {
        if self.updates_locked {
            return Err("replay adapter has a fixed update".into());
        }
        Operation::register(
            &mut self.updates,
            component,
            Value::Null,
            Kernel {
                implementation,
                probe: Box::new(probe),
                run: Arc::new(run),
            },
        )
    }

    #[cfg(feature = "mpi")]
    pub fn register_group_update(
        &mut self,
        update: &str,
        device: &str,
        run: impl Fn(&mut S, &Step<'_>, &crate::extension::SimpleCommunicator) -> Outcome<()>
            + Send
            + Sync
            + 'static,
    ) -> Outcome<()> {
        if self.updates_locked
            || !self
                .updates
                .get(update)
                .is_some_and(|op| op.kernels.contains_key(device))
        {
            return Err(format!("no extensible update {update} on {device}"));
        }
        let key = (update.to_owned(), device.to_owned());
        if self.collective.contains_key(&key) {
            return Err(format!("duplicate cooperative update {update} on {device}"));
        }
        self.collective.insert(key, Arc::new(run));
        Ok(())
    }

    fn group_updates(&self) -> Vec<(&str, &str)> {
        #[cfg(feature = "mpi")]
        {
            self.collective
                .keys()
                .map(|(id, device)| (id.as_str(), device.as_str()))
                .collect()
        }
        #[cfg(not(feature = "mpi"))]
        {
            Vec::new()
        }
    }

    /// `definition` is the archived measurement description (units, axes,
    /// normalization, etc.) and must agree across implementations.
    pub fn register_observable(
        &mut self,
        component: Component,
        definition: Value,
        implementation: Implementation,
        probe: impl Fn(&Point) -> Outcome<()> + Send + Sync + 'static,
        run: impl Fn(&mut S, &Step<'_>) -> Outcome<Value> + Send + Sync + 'static,
    ) -> Outcome<()> {
        if component.id == "update" {
            return Err("observable name 'update' is reserved".into());
        }
        Operation::register(
            &mut self.observables,
            component,
            definition,
            Kernel {
                implementation,
                probe: Box::new(probe),
                run: Arc::new(run),
            },
        )
    }

    fn check_point(&self, point: &Point) -> Outcome<()> {
        validate_request(point)?;
        if point.model != self.component.id {
            return Err(format!(
                "expected model {}, got {}",
                self.component.id, point.model
            ));
        }
        if !self.updates.contains_key(&point.update) {
            return Err(format!("unknown update {:?}", point.update));
        }
        for name in &point.observables {
            if !self.observables.contains_key(name) {
                return Err(format!("unknown observable {name:?}"));
            }
        }
        Ok(())
    }

    fn select_plan(&self, point: Point, remote: bool) -> Outcome<Plan> {
        let mut plan = self.describe_point(point)?;
        self.updates[&plan.point.update].select(&mut plan, "update", remote)?;
        let cooperative = self.group_updates().contains(&(
            plan.point.update.as_str(),
            plan.operations["update"].device.as_str(),
        ));
        if let Some(metadata) = plan.metadata.as_object_mut() {
            metadata.insert("independent_chains".into(), json!(true));
            metadata.insert("intra_chain_parallel".into(), json!(cooperative));
        } else if cooperative {
            return Err("cooperative updates require an object for preflight metadata".into());
        }
        for name in plan.point.observables.clone() {
            self.observables[&name].select(&mut plan, &name, remote)?;
        }
        Ok(plan)
    }

    fn describe_point(&self, mut point: Point) -> Outcome<Plan> {
        self.check_point(&point)?;
        let update = &self.updates[&point.update];
        let mut components = vec![&self.component, &update.component];
        let mut versions = BTreeMap::from([
            ("model".to_owned(), self.component.version.clone()),
            ("update".to_owned(), update.component.version.clone()),
        ]);
        let mut observables = BTreeMap::new();
        for name in &point.observables {
            let operation = &self.observables[name];
            components.push(&operation.component);
            versions.insert(
                format!("observable.{name}"),
                operation.component.version.clone(),
            );
            observables.insert(name.clone(), operation.definition.clone());
        }
        resolve_parameters(&mut point, &components)?;
        let metadata = (self.preview)(&point)?;
        Ok(Plan {
            point,
            schema: self.schema.clone(),
            versions,
            operations: BTreeMap::new(),
            reasons: BTreeMap::new(),
            metadata,
            observables,
        })
    }
}

impl<S: Send + 'static> Model for ModelBuilder<S> {
    fn declaration(&self) -> Value {
        let updates: BTreeMap<_, _> = self
            .updates
            .iter()
            .map(|(k, v)| (k, v.declaration()))
            .collect();
        let observables: BTreeMap<_, _> = self
            .observables
            .iter()
            .map(|(k, v)| (k, v.declaration()))
            .collect();
        json!({
            "id": self.component.id,
            "version": self.component.version,
            "parameters": self.component.parameters,
            "schema": self.schema,
            "independent_chains": true,
            "intra_chain_parallel": !self.group_updates().is_empty(),
            "group_updates": self.group_updates(),
            "updates": updates,
            "observables": observables,
        })
    }

    fn measurement_parameter(&self, point: &Point, name: &str, key: &str) -> bool {
        !self.component.parameters.contains_key(key)
            && self
                .updates
                .get(&point.update)
                .is_some_and(|op| !op.component.parameters.contains_key(key))
            && self
                .observables
                .get(name)
                .is_some_and(|op| op.component.parameters.contains_key(key))
    }

    fn plan(&self, point: Point) -> Outcome<Plan> {
        self.select_plan(point, false)
    }

    fn remote_plan(&self, point: Point) -> Outcome<Plan> {
        self.select_plan(point, true)
    }

    fn open(&self, step: &Step<'_>, checkpoint: Option<&[u8]>) -> Outcome<Box<dyn State>> {
        validate_step(step, checkpoint)?;
        let plan = step.plan;
        // Re-run selection, including probes, before binding any callbacks.
        let current = self.plan(plan.point.clone())?;
        if current.operations != plan.operations || current.reasons != plan.reasons {
            return Err("operation selection changed, replan before opening".into());
        }
        if plan.schema != self.schema {
            return Err(format!(
                "expected state schema {}, got {}",
                self.schema, plan.schema
            ));
        }
        if current.versions != plan.versions {
            return Err(format!(
                "component versions changed: {:?} -> {:?}",
                plan.versions, current.versions
            ));
        }
        if current.metadata != plan.metadata {
            return Err("preflight metadata changed".into());
        }
        if current.observables != plan.observables
            || current.point.parameters != plan.point.parameters
        {
            return Err("observable definitions or resolved parameters changed".into());
        }
        let update = self.updates[&plan.point.update].bind(plan, "update")?;
        let mut measurements = BTreeMap::new();
        for name in &plan.point.observables {
            measurements.insert(name.clone(), self.observables[name].bind(plan, name)?);
        }
        let state = match checkpoint {
            Some(bytes) => (self.restore)(step, bytes)?,
            None => (self.factory)(step)?,
        };
        Ok(Box::new(Chain {
            state,
            update,
            measurements,
            save: Arc::clone(&self.save),
            #[cfg(feature = "mpi")]
            collective: self
                .collective
                .get(&(
                    plan.point.update.clone(),
                    plan.operations["update"].device.clone(),
                ))
                .cloned(),
        }))
    }
}

struct Chain<S> {
    state: S,
    update: Arc<Callback<S, ()>>,
    #[cfg(feature = "mpi")]
    collective: Option<Arc<Collective<S>>>,
    measurements: BTreeMap<String, Arc<Callback<S, Value>>>,
    save: Arc<Save<S>>,
}

impl<S: Send> State for Chain<S> {
    fn update(&mut self, step: &Step<'_>) -> Outcome<()> {
        (self.update)(&mut self.state, step)
    }

    #[cfg(feature = "mpi")]
    fn supports_group(&self) -> bool {
        self.collective.is_some()
    }

    #[cfg(feature = "mpi")]
    fn update_group(
        &mut self,
        step: &Step<'_>,
        comm: &crate::extension::SimpleCommunicator,
    ) -> Outcome<()> {
        let run = self
            .collective
            .as_ref()
            .ok_or("no cooperative update registered")?;
        run(&mut self.state, step, comm)
    }

    fn measure(&mut self, step: &Step<'_>, name: &str) -> Outcome<Value> {
        let measure = self
            .measurements
            .get(name)
            .ok_or_else(|| format!("unplanned observable {name:?}"))?;
        measure(&mut self.state, step)
    }

    fn checkpoint(&self) -> Outcome<Vec<u8>> {
        (self.save)(&self.state)
    }
}
