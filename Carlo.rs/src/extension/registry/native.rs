use super::{schedule_end, Component, Implementation, ModelBuilder, Outcome, Point, Step};
use crate::{FromParams, Params, Run, RunConfig, RunId, TaskId};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

/// A native chain. Registered observables should only read `model()` and must
/// not change the trajectory: replay runs native steps, not extension callbacks.
pub struct NativeState<M: FromParams<Rng = Xoshiro256PlusPlus>> {
    run: Run<M, Xoshiro256PlusPlus>,
    replay: Replay,
    end: u64,
}

// Budget and chain count can grow. Preserve existing observable contracts while
// allowing new read-only observables to start at the resume boundary.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Replay {
    identity: String,
    versions: BTreeMap<String, String>,
    observables: BTreeMap<String, String>,
    chain: usize,
    seed: u64,
    sweep: u64,
}

impl Replay {
    fn new(step: &Step<'_>, params: &Params, inputs: &super::super::Fields) -> Outcome<Self> {
        let plan = step.plan;
        let p = &plan.point;
        // Keep exact JSON number spellings across checkpoint decoding and order
        // the native Params hash map before serializing it.
        let native: BTreeMap<_, _> = params
            .keys()
            .map(|k| (k, params.get::<String>(k)))
            .collect();
        let identity = serde_json::to_string(&(
            &plan.schema,
            p.id,
            &p.model,
            &p.update,
            inputs,
            native,
            p.seed,
            p.thermalization,
            p.interval,
            &plan.operations["update"],
        ))
        .map_err(|e| e.to_string())?;
        Ok(Self {
            identity,
            versions: plan.versions.clone(),
            observables: plan
                .observables
                .iter()
                .map(|(name, value)| (name.clone(), value.to_string()))
                .collect(),
            chain: step.chain,
            seed: step.seed,
            sweep: step.sweep,
        })
    }

    fn verify(&self, bytes: &[u8]) -> Outcome<()> {
        let old: Self =
            serde_json::from_slice(bytes).map_err(|e| format!("native checkpoint: {e}"))?;
        if old.identity != self.identity {
            return Err(
                "native checkpoint model, update, schema, parameters or schedule changed".into(),
            );
        }
        if old.chain != self.chain || old.seed != self.seed || old.sweep != self.sweep {
            return Err("native checkpoint chain, seed or sweep mismatch".into());
        }
        if old.observables.is_empty()
            || !old.versions.contains_key("model")
            || !old.versions.contains_key("update")
        {
            return Err("incomplete native checkpoint".into());
        }
        for (name, definition) in &old.observables {
            if self.observables.get(name) != Some(definition)
                || !old.versions.contains_key(&format!("observable.{name}"))
            {
                return Err(format!("native checkpoint observable {name} changed"));
            }
        }
        for (key, version) in old.versions {
            if self.versions.get(&key) != Some(&version) {
                return Err(format!("native checkpoint versions.{key} changed"));
            }
        }
        Ok(())
    }
}

impl<M: FromParams<Rng = Xoshiro256PlusPlus>> NativeState<M> {
    /// Read the current model after the native sweep and phase hooks.
    pub fn model(&self) -> &M {
        self.run.mc()
    }

    fn open(
        step: &Step<'_>,
        (params, inputs): (Params, super::super::Fields),
        checkpoint: Option<&[u8]>,
    ) -> Outcome<Self> {
        let p = &step.plan.point;
        let replay = Replay::new(step, &params, &inputs)?;
        if let Some(bytes) = checkpoint {
            replay.verify(bytes)?;
        }
        let end = schedule_end(p)?;
        let config = RunConfig {
            thermalization_sweeps: p.thermalization,
            measurement_sweeps: end - p.thermalization,
            base_seed: p.seed,
            binsize: 1,
            ..RunConfig::default()
        };
        let task = usize::try_from(p.id).map_err(|e| e.to_string())?;
        let mut run = Run::<M, Xoshiro256PlusPlus>::new(
            &params,
            TaskId::new(task),
            RunId::new(step.chain as u64),
            &config,
            step.seed,
        )
        .map_err(|e| e.to_string())?;
        for sweep in 1..=step.sweep {
            run.try_step()
                .map_err(|e| format!("native replay sweep {sweep}: {e}"))?;
        }
        Ok(Self { run, replay, end })
    }

    fn advance(&mut self, step: &Step<'_>) -> Outcome<()> {
        if step.chain != self.replay.chain
            || step.sweep > self.end
            || self.run.sweep_count().checked_add(1) != Some(step.sweep)
        {
            return Err("native update requires the next sweep of the same chain".into());
        }
        // The runtime supplies a per-sweep seed here. Native Run retains the RNG
        // initialized from the chain seed at open, including draws in measure.
        self.run.try_step().map_err(|e| e.to_string())?;
        self.replay.sweep = self.run.sweep_count();
        Ok(())
    }
}

/// Adapt a deterministic native model with one serial CPU update. Add each
/// read-only observable with `register_observable`. Parameter conversion and
/// `M::validate_params` must be deterministic and consume no sampling RNG.
/// Restoring costs one `Run::try_step` per completed sweep.
pub fn native_model<M>(
    component: Component,
    update: Component,
    schema: &str,
    params: impl Fn(&Point) -> Outcome<crate::Params> + Send + Sync + 'static,
) -> Outcome<ModelBuilder<NativeState<M>>>
where
    M: FromParams<Rng = Xoshiro256PlusPlus> + Send + 'static,
{
    let inputs: std::collections::BTreeSet<_> = component
        .parameters
        .keys()
        .chain(update.parameters.keys())
        .cloned()
        .collect();
    let prepare = Arc::new(move |point: &Point| {
        if !point.definition.is_null()
            && !point.definition.as_object().is_some_and(|v| v.is_empty())
        {
            return Err("native model does not declare a definition".to_owned());
        }
        if usize::try_from(point.id).is_err() {
            return Err("invalid native task id".to_owned());
        }
        let mut sampling = point.clone();
        sampling.parameters.retain(|key, _| inputs.contains(key));
        let values = params(&sampling)?;
        M::validate_params(&values).map_err(|e| format!("native parameters: {e}"))?;
        Ok((values, sampling.parameters))
    });
    let create = Arc::clone(&prepare);
    let restore = Arc::clone(&prepare);
    let mut builder = ModelBuilder::new(
        component,
        schema,
        move |step| NativeState::<M>::open(step, create(&step.plan.point)?, None),
        move |step, bytes| NativeState::<M>::open(step, restore(&step.plan.point)?, Some(bytes)),
        |state| serde_json::to_vec(&state.replay).map_err(|e| e.to_string()),
    )?;
    builder.register_update(
        update,
        Implementation {
            name: "carlo.Run.try_step".into(),
            device: "cpu".into(),
            precision: "native".into(),
            workers: 1,
        },
        move |point| prepare(point).map(|_| ()),
        NativeState::<M>::advance,
    )?;
    builder.lock_updates();
    Ok(builder)
}
