//! Finite-temperature paths of distinguishable coordinates, with hbar = 1.
//! Paths are bead-major, with no duplicate endpoint. Callbacks must be pure and
//! identify all captured physical parameters, including external data revisions.
use super::{Axis, Boundary, Identity, Model, PimcConfig};
use rand::{Rng, RngExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weight {
    Real,
    Signed,
    Complex,
    Matrix,
}

pub trait JointPotential {
    fn value(&self, x: &[f64]) -> f64;
    fn identity(&self) -> Identity;
    fn weight(&self) -> Weight {
        Weight::Real
    }
}

/// Dimensionless action on the closed path. The last bead links to the first.
pub trait Action {
    fn value(&self, path: &[f64], axes: &[Axis], config: &PimcConfig) -> f64;
    fn identity(&self) -> Identity;
    fn weight(&self) -> Weight {
        Weight::Real
    }
}

pub trait Observable {
    fn value(&self, x: &[f64]) -> f64;
    fn identity(&self) -> Identity;
}

pub trait PathObservable {
    fn value(&self, path: &[f64], axes: &[Axis], config: &PimcConfig) -> Result<f64, String>;
    fn identity(&self) -> Identity;
}

enum Target {
    Ordered(Model, usize),
    Primitive(Box<dyn JointPotential>),
    Full(Box<dyn Action>),
}

enum Measurement {
    Path(Box<dyn PathObservable>),
    Mean(Box<dyn Observable>),
    Correlation(Box<dyn Observable>, Box<dyn Observable>, usize),
}

pub struct System {
    axes: Vec<Axis>,
    target: Target,
    additions: Vec<Box<dyn Action>>,
    measurements: Vec<(String, Measurement)>,
}

fn identity(id: Identity, weight: Weight) -> Result<Value, String> {
    id.validate()?;
    if weight != Weight::Real {
        return Err(format!(
            "{}: unsupported {weight:?} weight, PIMC requires a real scalar action",
            id.name
        ));
    }
    serde_json::to_value(id).map_err(|e| e.to_string())
}

impl System {
    pub fn new(axes: Vec<Axis>, potential: impl JointPotential + 'static) -> Self {
        Self {
            axes,
            target: Target::Primitive(Box::new(potential)),
            additions: vec![],
            measurements: vec![],
        }
    }

    /// The model supplies V(x) including all discrete terms. The path supplies kinetic links.
    pub fn from_matrix(model: Model, limit: usize) -> Result<Self, String> {
        let errors = model.path_rejections(limit);
        if !errors.is_empty() {
            return Err(errors.join("; "));
        }
        Ok(Self {
            axes: model.axes.clone(),
            target: Target::Ordered(model, limit),
            additions: vec![],
            measurements: vec![],
        })
    }

    pub fn with_path_observable(
        mut self,
        name: impl Into<String>,
        observable: impl PathObservable + 'static,
    ) -> Self {
        self.measurements
            .push((name.into(), Measurement::Path(Box::new(observable))));
        self
    }

    /// Replace the entire action, including kinetic links. No potential estimator is inferred.
    pub fn from_action(axes: Vec<Axis>, action: impl Action + 'static) -> Self {
        Self {
            axes,
            target: Target::Full(Box::new(action)),
            additions: vec![],
            measurements: vec![],
        }
    }

    /// Add a dimensionless term once per closed path.
    pub fn with_action(mut self, action: impl Action + 'static) -> Self {
        self.additions.push(Box::new(action));
        self
    }

    pub fn with_observable(
        mut self,
        name: impl Into<String>,
        observable: impl Observable + 'static,
    ) -> Self {
        self.measurements
            .push((name.into(), Measurement::Mean(Box::new(observable))));
        self
    }

    /// Average A(t) B((t + lag) mod beads) over all time origins. Lag is in beads.
    pub fn with_correlation(
        mut self,
        name: impl Into<String>,
        a: impl Observable + 'static,
        b: impl Observable + 'static,
        lag: usize,
    ) -> Self {
        self.measurements.push((
            name.into(),
            Measurement::Correlation(Box::new(a), Box::new(b), lag),
        ));
        self
    }

    pub fn names(&self) -> Vec<String> {
        let mut names = vec![];
        for axis in &self.axes {
            names.push(format!("x:{}", axis.id));
            names.push(format!("x2:{}", axis.id));
        }
        if matches!(self.target, Target::Primitive(_)) {
            names.push("potential".into());
        }
        names.extend(self.measurements.iter().map(|(name, _)| name.clone()));
        if let Target::Ordered(model, _) = &self.target {
            for (name, _) in &model.observables {
                names.extend([format!("re:{name}"), format!("im:{name}")]);
            }
        }
        names
    }

    pub fn metadata(&self, config: &PimcConfig) -> Result<Value, String> {
        self.identities(config).map(|(archive, _)| archive)
    }

    pub(super) fn identities(&self, config: &PimcConfig) -> Result<(Value, Value), String> {
        self.layout(config)?;
        let axes = self.axis_identities()?;
        let (target, insertions) = self.target_identity()?;
        let additions = self
            .additions
            .iter()
            .map(|a| identity(a.identity(), a.weight()))
            .collect::<Result<Vec<_>, _>>()?;
        let (names, measurements) = self.measurement_identities()?;
        let sampling = json!({"axes":axes,"target":target,"additive_actions":additions,"weight":"real_scalar",
            "statistics":"distinguishable","hbar":1,"time":"closed",
            "algorithm":"metropolis-local-translation-v1","bridge":if self.bridge_enabled(config) {"dyadic-and-full-free-v1"} else {"off"},
            "beta":config.beta,"beads":config.beads,"local_step":config.local_step,"global_step":config.global_step,
            "warmup":config.warmup,"stride":config.stride,"seed":config.seed,"chain":config.chain});
        let mut archive = sampling.clone();
        archive["columns"] = json!(names);
        archive["defaults"] = json!("bead means of x, x^2 per axis and primitive V when present");
        archive["measurements"] = Value::Array(measurements);
        if let Some(definitions) = insertions {
            archive["target"]["ordered_trace"]["observables"] = definitions;
            archive["target"]["estimator"] = json!("insertion at bead zero");
        }
        Ok((archive, sampling))
    }

    fn axis_identities(&self) -> Result<Vec<Value>, String> {
        let mut ids = HashSet::new();
        let mut axes = vec![];
        for axis in &self.axes {
            axis.validate()?;
            if !ids.insert(&axis.id) {
                return Err(format!("duplicate axis {}", axis.id));
            }
            let boundary = match &axis.boundary {
                Boundary::Open => json!("open"),
                Boundary::HardWall { lower, upper } => json!({"hard_wall":[lower,upper]}),
            };
            axes.push(json!({"id":axis.id,"unit":axis.unit,"mass":axis.mass,"boundary":boundary}));
        }
        Ok(axes)
    }

    fn target_identity(&self) -> Result<(Value, Option<Value>), String> {
        let mut insertions = None;
        let target = match &self.target {
            Target::Primitive(p) => {
                json!({"primitive_potential":identity(p.identity(),p.weight())?})
            }
            Target::Ordered(model, limit) => {
                let mut finite = model.metadata()?;
                insertions = Some(
                    finite
                        .as_object_mut()
                        .and_then(|m| m.remove("observables"))
                        .ok_or("missing matrix observable definitions")?,
                );
                json!({"ordered_trace":finite,"dimension_limit":limit,"order":"latest-left","kinetic":"free links","phase_tolerance":Model::PHASE_TOLERANCE,"algorithm":"diagonal log sums and scaled Hermitian propagators with compensated trace/v3"})
            }
            Target::Full(a) => json!({"full_action":identity(a.identity(),a.weight())?}),
        };
        Ok((target, insertions))
    }

    fn measurement_identities(&self) -> Result<(Vec<String>, Vec<Value>), String> {
        let names = self.names();
        let mut seen = HashSet::new();
        if names.iter().any(|n| n.trim().is_empty() || !seen.insert(n)) {
            return Err("empty or duplicate measurement name".into());
        }
        let mut measurements = vec![];
        for (name, m) in &self.measurements {
            measurements.push(match m {
                Measurement::Path(o) => json!({"name":name,"path":identity(o.identity(),Weight::Real)?}),
                Measurement::Mean(o) => json!({"name":name,"bead_mean":identity(o.identity(),Weight::Real)?}),
                Measurement::Correlation(a,b,lag) => json!({"name":name,"periodic_product":[identity(a.identity(),Weight::Real)?,identity(b.identity(),Weight::Real)?],"lag_beads":lag}),
            });
        }
        Ok((names, measurements))
    }

    fn bridge_enabled(&self, c: &PimcConfig) -> bool {
        c.beads > 1 && !matches!(self.target, Target::Full(_))
    }

    fn layout(&self, c: &PimcConfig) -> Result<usize, String> {
        c.validate()?;
        let n = c
            .beads
            .checked_mul(self.axes.len())
            .filter(|&n| n > 0 && n <= isize::MAX as usize / std::mem::size_of::<f64>())
            .ok_or("invalid path dimensions")?;
        if !matches!(self.target, Target::Full(_)) {
            let dt = c.beta / c.beads as f64;
            for axis in &self.axes {
                let variance = dt / axis.mass;
                if !variance.is_finite() || variance <= 0.0 {
                    return Err(format!("invalid free variance for {}", axis.id));
                }
            }
        }
        Ok(n)
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Acceptance {
    pub attempted: u64,
    pub accepted: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Sampler {
    path: Vec<f64>,
    pub local: Acceptance,
    pub global: Acceptance,
    pub bridge: Acceptance,
}

fn finite(x: f64, what: &str) -> Result<f64, String> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(format!("non-finite {what}"))
    }
}

fn bead(path: &[f64], d: usize, t: usize) -> &[f64] {
    &path[t * d..(t + 1) * d]
}

enum Proposal {
    Local(usize, usize),
    Translation,
    Bridge { start: usize, span: usize },
}

struct Extra {
    action: f64,
    zero: bool,
    trace: Option<(f64, f64, f64)>,
}

impl Extra {
    fn checked(&self, value: f64, what: &str) -> Result<f64, String> {
        finite(value, what).map_err(|e| match self.trace {
            Some(_) => Model::trace_error(&e, self.trace),
            None => e,
        })
    }

    fn current(&self) -> Result<f64, String> {
        if self.zero {
            return Err(Model::trace_error(
                "zero ordered trace on current path",
                self.trace,
            ));
        }
        Ok(self.action)
    }
}

impl System {
    fn before_trace(&self, reason: String) -> String {
        if matches!(self.target, Target::Ordered(..)) {
            Model::trace_error(&reason, None)
        } else {
            reason
        }
    }

    fn extra(&self, path: &[f64], c: &PimcConfig) -> Result<Extra, String> {
        let mut extra = Extra {
            action: 0.0,
            zero: false,
            trace: None,
        };
        match &self.target {
            Target::Full(a) => extra.action = finite(a.value(path, &self.axes, c), "full action")?,
            Target::Ordered(model, limit) => {
                let (log_weight, trace) = model.path_log_weight(path, c.beta, *limit)?;
                extra.trace = Some(trace);
                extra.zero = log_weight.is_none();
                extra.action = -log_weight.unwrap_or_default();
            }
            Target::Primitive(_) => {}
        }
        // Even a zero trace must not hide a non-finite additive action.
        for a in &self.additions {
            extra.action = extra.checked(
                extra.action + a.value(path, &self.axes, c),
                "additive action",
            )?;
        }
        Ok(extra)
    }

    // Only two links change in a single-coordinate proposal, including both
    // oriented links for P=2. For P=1 the self-link is identically zero.
    fn delta(
        &self,
        c: &PimcConfig,
        old: &[f64],
        new: &[f64],
        proposal: Proposal,
    ) -> Result<Option<f64>, String> {
        let current = self
            .extra(old, c)
            .and_then(|w| w.current())
            .map_err(|e| format!("current path: {e}"))?;
        let trial = self.extra(new, c).map_err(|e| format!("trial path: {e}"))?;
        let mut ds = if trial.zero {
            0.0
        } else {
            trial.action - current
        };
        if !matches!(self.target, Target::Full(_)) {
            let d = self.axes.len();
            let dt = c.beta / c.beads as f64;
            let range = match proposal {
                Proposal::Local(t, j) => {
                    if c.beads > 1 {
                        let sigma = (dt / self.axes[j].mass).sqrt();
                        let i = t * d + j;
                        for neighbor in [(t + c.beads - 1) % c.beads, (t + 1) % c.beads] {
                            let y = old[neighbor * d + j];
                            let a = (new[i] - y) / sigma;
                            let b = (old[i] - y) / sigma;
                            ds += 0.5 * (a - b) * (a + b);
                        }
                    }
                    t..t + 1
                }
                Proposal::Translation => 0..c.beads,
                Proposal::Bridge { start, span } => start + 1..start + span,
            };
            // Translation preserves the links. For a free bridge their ratio
            // cancels the reverse/forward proposal density exactly.
            let Target::Primitive(p) = &self.target else {
                trial.checked(ds, "ordered action difference")?;
                return Ok((!trial.zero).then_some(ds));
            };
            for time in range {
                let t = time % c.beads;
                let v = finite(p.value(bead(new, d, t)), "proposed potential")?;
                let u = finite(p.value(bead(old, d, t)), "current potential")?;
                ds += dt * (v - u);
            }
        }
        finite(ds, "action difference").map(Some)
    }
}

impl Acceptance {
    fn decide(&mut self, delta: Option<f64>, rng: &mut impl Rng) -> Result<bool, String> {
        self.attempted = self
            .attempted
            .checked_add(1)
            .ok_or("attempt count overflow")?;
        if delta.is_some_and(|ds| ds <= 0.0 || rng.sample::<f64, _>(rand::distr::Open01).ln() < -ds)
        {
            self.accepted = self
                .accepted
                .checked_add(1)
                .ok_or("acceptance count overflow")?;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

impl Sampler {
    /// Repeat one initial configuration across all imaginary times, or accept
    /// an explicit bead-major path of length beads * axes.len().
    pub fn new(system: &System, config: &PimcConfig, initial: &[f64]) -> Result<Self, String> {
        Self::initialize(system, config, initial)
            .map_err(|e| format!("chain={} initialization: {e}", config.chain))
    }

    fn initialize(system: &System, config: &PimcConfig, initial: &[f64]) -> Result<Self, String> {
        system
            .metadata(config)
            .map_err(|e| system.before_trace(e))?;
        let n = system.layout(config)?;
        if initial.len() != system.axes.len() && initial.len() != n {
            return Err("invalid initial coordinate count".into());
        }
        let mut path = Vec::new();
        path.try_reserve_exact(n)
            .map_err(|_| "path allocation failed")?;
        for _ in 0..n / initial.len() {
            path.extend_from_slice(initial);
        }
        let sampler = Self {
            path,
            local: Acceptance::default(),
            global: Acceptance::default(),
            bridge: Acceptance::default(),
        };
        sampler.check(system, config)?;
        Ok(sampler)
    }

    pub fn path(&self) -> &[f64] {
        &self.path
    }

    pub fn validate(&self, system: &System, config: &PimcConfig) -> Result<(), String> {
        system
            .metadata(config)
            .map_err(|e| system.before_trace(e))
            .and_then(|_| self.check(system, config))
            .map_err(|e| format!("chain={} restore validation: {e}", config.chain))
    }

    fn check(&self, s: &System, c: &PimcConfig) -> Result<(), String> {
        if self.path.len() != s.layout(c).map_err(|e| s.before_trace(e))? {
            return Err(s.before_trace("path length mismatch".into()));
        }
        let weight = match &s.target {
            Target::Ordered(..) => Weight::Real,
            Target::Primitive(p) => p.weight(),
            Target::Full(a) => a.weight(),
        };
        if weight != Weight::Real || s.additions.iter().any(|a| a.weight() != Weight::Real) {
            return Err("PIMC requires a real scalar action".into());
        }
        for count in [self.local, self.global, self.bridge] {
            if count.accepted > count.attempted {
                return Err("invalid acceptance counters".into());
            }
        }
        let d = s.axes.len();
        let dt = c.beta / c.beads as f64;
        let mut total = 0.0;
        for (t, x) in self.path.chunks_exact(d).enumerate() {
            for (j, axis) in s.axes.iter().enumerate() {
                if !x[j].is_finite() {
                    return Err(s.before_trace(format!(
                        "non-finite coordinate {}={} at bead {t}",
                        axis.id, x[j]
                    )));
                }
                if !axis.contains(x[j]) {
                    return Err(
                        s.before_trace(format!("invalid coordinate {} at bead {t}", axis.id))
                    );
                }
                if !matches!(s.target, Target::Full(_)) {
                    let z =
                        (x[j] - self.path[((t + 1) % c.beads) * d + j]) / (dt / axis.mass).sqrt();
                    total += 0.5 * z * z;
                }
            }
            if let Target::Primitive(p) = &s.target {
                total += dt * finite(p.value(x), "potential")?;
            }
        }
        let extra = s.extra(&self.path, c)?;
        extra.checked(total + extra.current()?, "path action")?;
        Ok(())
    }

    pub fn measure(&self, system: &System, config: &PimcConfig) -> Result<Vec<f64>, String> {
        self.check(system, config)
            .map_err(|e| format!("chain={} measurement: {e}", config.chain))?;
        let d = system.axes.len();
        let n = config.beads;
        let mut values = vec![
            0.0;
            2 * d
                + usize::from(matches!(system.target, Target::Primitive(_)))
                + system.measurements.len()
        ];
        for (t, x) in self.path.chunks_exact(d).enumerate() {
            for (j, &v) in x.iter().enumerate() {
                values[2 * j] += v / n as f64;
                values[2 * j + 1] += (v / n as f64) * v;
            }
            let mut k = 2 * d;
            if let Target::Primitive(p) = &system.target {
                values[k] += p.value(x) / n as f64;
                k += 1;
            }
            for (out, (_, m)) in values[k..].iter_mut().zip(&system.measurements) {
                let v = match m {
                    Measurement::Path(_) => continue,
                    Measurement::Mean(o) => o.value(x),
                    Measurement::Correlation(a, b, lag) => {
                        a.value(x) * b.value(bead(&self.path, d, (t + lag % n) % n))
                    }
                };
                *out += v / n as f64;
            }
        }
        let start = values.len() - system.measurements.len();
        for (out, (_, measurement)) in values[start..].iter_mut().zip(&system.measurements) {
            if let Measurement::Path(o) = measurement {
                *out = o.value(&self.path, &system.axes, config)?;
            }
        }
        if let Target::Ordered(model, limit) = &system.target {
            model
                .insertions(&self.path, config.beta, *limit, &mut values)
                .map_err(|e| format!("chain={} measurement insertion: {e}", config.chain))?;
        }
        for &v in &values {
            finite(v, "measurement")?;
        }
        Ok(values)
    }

    /// One pass over bead coordinates, one translation per axis, then free
    /// conditional draws on random arcs. No RNG or scheduling state is retained.
    pub fn sweep(
        &mut self,
        system: &System,
        config: &PimcConfig,
        rng: &mut impl Rng,
    ) -> Result<(), String> {
        self.check(system, config)
            .map_err(|e| format!("chain={} current path before sweep: {e}", config.chain))?;
        let mut next = self.clone();
        next.update(system, config, rng)
            .map_err(|e| format!("chain={} {e}", config.chain))?;
        next.check(system, config)
            .map_err(|e| format!("chain={} after sweep: {e}", config.chain))?;
        *self = next;
        Ok(())
    }

    fn update(&mut self, s: &System, c: &PimcConfig, rng: &mut impl Rng) -> Result<(), String> {
        let mut trial = self.path.clone();
        self.update_local(s, c, &mut trial, rng)?;
        for j in 0..s.axes.len() {
            self.translate_axis(s, c, j, &mut trial, rng)?;
            if s.bridge_enabled(c) {
                self.update_bridges(s, c, j, &mut trial, rng)?;
            }
        }
        Ok(())
    }

    fn update_local(
        &mut self,
        s: &System,
        c: &PimcConfig,
        trial: &mut [f64],
        rng: &mut impl Rng,
    ) -> Result<(), String> {
        let d = s.axes.len();
        for t in 0..c.beads {
            for (j, axis) in s.axes.iter().enumerate() {
                let i = t * d + j;
                trial[i] += displacement(c.local_step, rng);
                let context = |e: String| format!("local proposal axis={} bead={t}: {e}", axis.id);
                if !trial[i].is_finite() {
                    return Err(context(
                        s.before_trace(format!("non-finite trial coordinate {}", trial[i])),
                    ));
                }
                let delta = if axis.contains(trial[i]) {
                    s.delta(c, &self.path, trial, Proposal::Local(t, j))
                        .map_err(context)?
                } else {
                    None
                };
                if self.local.decide(delta, rng).map_err(context)? {
                    self.path[i] = trial[i];
                } else {
                    trial[i] = self.path[i];
                }
            }
        }
        Ok(())
    }

    fn translate_axis(
        &mut self,
        s: &System,
        c: &PimcConfig,
        j: usize,
        trial: &mut [f64],
        rng: &mut impl Rng,
    ) -> Result<(), String> {
        let d = s.axes.len();
        let axis = &s.axes[j];
        let shift = displacement(c.global_step, rng);
        let mut valid = true;
        let context = |e: String| format!("global translation proposal axis={}: {e}", axis.id);
        for (t, x) in trial[j..].iter_mut().step_by(d).enumerate() {
            *x += shift;
            if !x.is_finite() {
                return Err(context(s.before_trace(format!(
                    "non-finite trial coordinate {x} at bead {t}"
                ))));
            }
            valid &= axis.contains(*x);
        }
        let delta = if valid {
            s.delta(c, &self.path, trial, Proposal::Translation)
                .map_err(context)?
        } else {
            None
        };
        if self.global.decide(delta, rng).map_err(context)? {
            self.path.copy_from_slice(trial);
        } else {
            trial.copy_from_slice(&self.path);
        }
        Ok(())
    }

    fn update_bridges(
        &mut self,
        s: &System,
        c: &PimcConfig,
        j: usize,
        trial: &mut [f64],
        rng: &mut impl Rng,
    ) -> Result<(), String> {
        let d = s.axes.len();
        let n = c.beads;
        let axis = &s.axes[j];
        let sigma = (c.beta / n as f64 / axis.mass).sqrt();
        let mut span = 2;
        loop {
            let start = rng.random_range(0..n);
            let context = |e: String| {
                format!(
                    "bridge proposal axis={} start={start} span={span}: {e}",
                    axis.id
                )
            };
            let end = self.path[((start + span) % n) * d + j];
            let mut prev = self.path[start * d + j];
            let mut valid = true;
            for k in 1..span {
                // Conditional Gaussian with r links left including this one.
                let r = (span - k + 1) as f64;
                let mean = prev + (end - prev) / r;
                let x = mean + sigma * (1.0 - 1.0 / r).sqrt() * normal(rng);
                if !x.is_finite() {
                    return Err(context(s.before_trace(format!(
                        "non-finite trial coordinate {x} at bead {}",
                        (start + k) % n
                    ))));
                }
                if !axis.contains(x) {
                    valid = false;
                    break;
                }
                trial[((start + k) % n) * d + j] = x;
                prev = x;
            }
            let delta = if valid {
                s.delta(c, &self.path, trial, Proposal::Bridge { start, span })
                    .map_err(context)?
            } else {
                None
            };
            let accept = self.bridge.decide(delta, rng).map_err(context)?;
            for k in 1..span {
                let i = ((start + k) % n) * d + j;
                if accept {
                    self.path[i] = trial[i];
                } else {
                    trial[i] = self.path[i];
                }
            }
            if span == n {
                break;
            }
            span = (2 * span).min(n);
        }
        Ok(())
    }
}

fn displacement(step: f64, rng: &mut impl Rng) -> f64 {
    step * (2.0 * rng.sample::<f64, _>(rand::distr::Open01) - 1.0)
}

fn normal(rng: &mut impl Rng) -> f64 {
    let u: f64 = rng.sample(rand::distr::Open01);
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * rng.random::<f64>()).cos()
}
