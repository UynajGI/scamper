//! Direct continuous-time contact dynamics on successive graph snapshots.
//!
//! Finite-horizon, undirected SIS dynamics with constant rates per snapshot.
//! Parallel edges transmit independently. Self-loops never transmit. The empty
//! mask is absorbing, so different initial masks need not mix. The small-system
//! uniformization comparison covers transient statistics, not critical scaling
//! or a stationary active phase. Each proposed event scans the full catalog.
//! Rates, segment clocks and boundaries use `f64`. A nonfinite total rate or
//! a sampled event that cannot advance the local clock fails the trajectory.

use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params, Results};
use rand::{Rng, RngExt};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde_json::json;
use serde_json::Value;

use super::{ContactError, ContactPatch, ContactProcessModel, ContactRun, ContactState};
use crate::dynamics::{DynamicsError, RejectionFreeModel};
use crate::{Bond, BondType, CsrLattice, GraphView};

/// One snapshot, starting at zero or the previous snapshot's absolute end.
/// Dense vertex IDs must denote the same individuals throughout the schedule.
#[derive(Clone, Debug)]
pub struct ContactSegment {
    end: f64,
    model: ContactProcessModel,
    infection_rate: f64,
    recovery_rate: f64,
}

impl ContactSegment {
    /// Both rates must be finite and nonnegative. Zero disables a channel
    /// for this segment only. The topology is validated by the static model.
    pub fn new(
        end: f64,
        graph: CsrLattice,
        infection_rate: f64,
        recovery_rate: f64,
    ) -> Result<Self, ContactError> {
        if !end.is_finite() || end <= 0.0 {
            return Err(ContactError::Duration { value: end });
        }
        // The static model requires positive rates. Use unit rates as
        // eligibility indicators and apply the actual rates below.
        let model = ContactProcessModel::new(graph, 1.0, 1.0)?;
        for (name, value) in [("infection", infection_rate), ("recovery", recovery_rate)] {
            if !value.is_finite() || value < 0.0 {
                return Err(ContactError::Rate { name, value });
            }
        }
        Ok(Self {
            end,
            model,
            infection_rate,
            recovery_rate,
        })
    }

    /// Exclusive end time, measured from the start of the entire run.
    pub const fn end(&self) -> f64 {
        self.end
    }

    fn fill_rates(&self, state: &ContactState, rates: &mut Vec<f64>) -> Result<f64, DynamicsError> {
        rates.clear();
        let mut total = 0.0;
        for event in 0..self.model.event_count(state) {
            let scale = if event < self.model.graph().vertex_count() {
                self.recovery_rate
            } else {
                self.infection_rate
            };
            let rate = self.model.event_rate(state, event)? * scale;
            rates.push(rate);
            total += rate;
        }
        if !total.is_finite() {
            return Err(DynamicsError::new("total contact rate overflowed"));
        }
        Ok(total)
    }
}

/// Final mask and finite-time statistics, including all accepted events.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledContactRun {
    pub state: ContactState,
    pub summary: ContactRun,
}

/// Run a nonempty sequence of contiguous `[start, end)` segments.
/// All ends must strictly increase and all graphs must match `initial` in size.
/// Validation precedes sampling. The caller's initial mask is never mutated.
///
/// At a tie the boundary wins, including the final horizon. Discard the
/// pending event and resample on the new graph by exponential memorylessness.
/// Zero total rate advances to the boundary without drawing randomness.
/// Even an initially extinct process reports the full observation horizon.
pub fn scheduled_contact_run(
    segments: &[ContactSegment],
    initial: &ContactState,
    rng: &mut impl Rng,
) -> Result<ScheduledContactRun, ContactError> {
    validate_schedule(segments, initial)?;
    run_validated(segments, initial, rng)
}

fn validate_schedule(
    segments: &[ContactSegment],
    initial: &ContactState,
) -> Result<(), ContactError> {
    let mut horizon = 0.0;
    if segments.is_empty() {
        return Err(ContactError::Duration { value: 0.0 });
    }
    for segment in segments {
        if segment.end <= horizon {
            return Err(ContactError::Duration {
                value: segment.end - horizon,
            });
        }
        segment
            .model
            .validate_state(initial)
            .map_err(ContactError::Dynamics)?;
        horizon = segment.end;
    }

    Ok(())
}

fn run_validated(
    segments: &[ContactSegment],
    initial: &ContactState,
    rng: &mut impl Rng,
) -> Result<ScheduledContactRun, ContactError> {
    let mut state = initial.clone();
    let mut events = 0_u64;
    let mut rates = Vec::new();
    let mut start = 0.0;
    for segment in segments {
        let duration = segment.end - start;
        let mut elapsed = 0.0;
        loop {
            let total = segment
                .fill_rates(&state, &mut rates)
                .map_err(ContactError::Dynamics)?;
            if total == 0.0 {
                break;
            }
            // Match the static kernel's draw order. Its advance_by accepts
            // endpoint ties, so decide admission here before committing.
            let mut threshold = rng.random::<f64>() * total;
            let uniform = rng.random::<f64>().max(f64::MIN_POSITIVE);
            let wait = -uniform.ln() / total;
            let next = elapsed + wait;
            if wait >= duration - elapsed || next >= duration {
                break;
            }
            if next <= elapsed {
                return Err(ContactError::Dynamics(DynamicsError::new(
                    "contact event time failed to advance",
                )));
            }
            let mut selected = None;
            for (event, &rate) in rates.iter().enumerate() {
                if rate > 0.0 {
                    // Last positive rate also handles upper-end rounding.
                    selected = Some(event);
                    if threshold < rate {
                        break;
                    }
                    threshold -= rate;
                }
            }
            let event = selected.ok_or_else(|| {
                ContactError::Dynamics(DynamicsError::new("empty contact event catalog"))
            })?;
            let mut patch = ContactPatch::default();
            segment
                .model
                .prepare_event(&state, event, &mut patch)
                .map_err(ContactError::Dynamics)?;
            segment.model.commit_event(&mut state, event, &patch);
            events = events.saturating_add(1);
            elapsed = next;
        }
        start = segment.end;
    }
    let final_active = state.active_count();
    let summary = ContactRun {
        survived: final_active > 0,
        final_active,
        final_density: final_active as f64 / state.vertices() as f64,
        events,
        time: start,
    };
    Ok(ScheduledContactRun { state, summary })
}

const PARAM: &str = "contact_schedule";

fn invalid(reason: impl std::fmt::Display) -> CarloError {
    CarloError::InvalidConfig {
        field: PARAM.into(),
        reason: reason.to_string(),
    }
}

const SCHEMA: &str = "cmc.percolation.contact-schedule";
const VERSION: u64 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContactObservable {
    Survived,
    FinalActive,
    FinalDensity,
    Events,
    Time,
}

impl ContactObservable {
    const ALL: [Self; 5] = [
        Self::Survived,
        Self::FinalActive,
        Self::FinalDensity,
        Self::Events,
        Self::Time,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Survived => "ContactSurvived",
            Self::FinalActive => "ContactFinalActive",
            Self::FinalDensity => "ContactFinalDensity",
            Self::Events => "ContactEvents",
            Self::Time => "ContactTime",
        }
    }

    fn value(self, summary: &ContactRun) -> f64 {
        match self {
            Self::Survived => f64::from(u8::from(summary.survived)),
            Self::FinalActive => summary.final_active as f64,
            Self::FinalDensity => summary.final_density,
            Self::Events => summary.events as f64,
            Self::Time => summary.time,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct SnapshotSpec {
    end: f64,
    edges: Vec<(usize, usize)>,
    infection_rate: f64,
    recovery_rate: f64,
}

/// Replayable input for [`ScheduledContactMC`]. Version 1 of
/// `cmc.percolation.contact-schedule` records a boolean `initial_activity` mask,
/// nonempty `segments` and an ordered, nonempty subset of distinct `observables`.
/// Each segment declares `vertices` (including isolates), ordered undirected
/// `edges`, exclusive absolute `end`, `infection_rate` and `recovery_rate`.
/// The first segment starts at zero and each subsequent one at the preceding
/// end. The scheduler supplies the seed separately. For `end` and both rates,
/// JSON values stored as unsigned integers must convert exactly to `f64`.
/// Floating-point inputs use the value already rounded by the JSON parser.
#[derive(Clone, Debug, PartialEq)]
pub struct ContactScheduleSpec {
    initial_activity: Vec<bool>,
    segments: Vec<SnapshotSpec>,
    observables: Vec<ContactObservable>,
}

// Call only on syntactically valid JSON. serde_json promotes integers beyond
// u64 to floats, so Value alone cannot distinguish them from decimal inputs.
fn check_integer_literals(text: &str) -> Result<(), CarloError> {
    let mut bytes = text.bytes().enumerate().peekable();
    while let Some((start, byte)) = bytes.next() {
        match byte {
            b'"' => {
                while let Some((_, ch)) = bytes.next() {
                    match ch {
                        b'\\' => {
                            bytes.next();
                        }
                        b'"' => break,
                        _ => {}
                    }
                }
            }
            b'0'..=b'9' => {
                while matches!(
                    bytes.peek(),
                    Some((_, b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-'))
                ) {
                    bytes.next();
                }
                let end = bytes.peek().map_or(text.len(), |&(i, _)| i);
                let token = &text[start..end];
                if token.len() >= 20
                    && !token.contains(['.', 'e', 'E'])
                    && token.parse::<u64>().is_err()
                {
                    return Err(invalid("contact schedule integer exceeds u64 range"));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

#[test]
fn integer_check_skips_strings_and_float_literals() {
    assert!(check_integer_literals(
        r#"["\"18446744073709551617\\",18446744073709551617.0,18446744073709551617E-20]"#
    )
    .is_ok());
}

impl ContactScheduleSpec {
    /// Decode a complete versioned schedule without drawing randomness.
    pub fn from_json(value: &Value) -> Result<Self, CarloError> {
        if value["schema"] != SCHEMA {
            return Err(invalid("unknown contact schedule schema"));
        }
        if value["version"].as_u64() != Some(VERSION) {
            return Err(invalid("unsupported contact schedule version"));
        }
        let names = value["observables"]
            .as_array()
            .filter(|names| !names.is_empty())
            .ok_or_else(|| invalid("expected nonempty observables array"))?;
        let mut observables = Vec::new();
        for name in names {
            let observable = ContactObservable::ALL
                .into_iter()
                .find(|item| name.as_str() == Some(item.name()))
                .ok_or_else(|| invalid(format!("unknown observable {name}")))?;
            if observables.contains(&observable) {
                return Err(invalid(format!("duplicate observable {name}")));
            }
            observables.push(observable);
        }
        Self::decode(value, Some(observables))
    }

    /// Accept the original mask-and-segments parameter as well as version 1.
    /// Reject integer literals above `u64::MAX` even if parsed as floats.
    pub fn from_params(params: &Params) -> Result<Self, CarloError> {
        let document = params
            .get::<String>(PARAM)
            .ok_or_else(|| invalid("missing contact_schedule JSON"))?;
        let config = super::super::replay_json::parse(&document).map_err(invalid)?;
        check_integer_literals(&document)?;
        if config.as_object().is_some_and(|fields| {
            fields
                .keys()
                .all(|key| matches!(key.as_str(), "initial_activity" | "segments"))
        }) {
            Self::decode(&config, None)
        } else {
            Self::from_json(&config)
        }
    }

    /// Encode the complete versioned schedule, including upgraded legacy inputs.
    pub fn to_params(&self) -> Params {
        let mut params = Params::new();
        params.set(PARAM, self.provenance());
        params
    }

    /// Preserve edge order and multiplicity for direct-method replay.
    pub fn provenance(&self) -> Value {
        let segments: Vec<_> = self
            .segments
            .iter()
            .map(|s| {
                json!({
                    "vertices": self.initial_activity.len(), "edges": s.edges, "end": s.end,
                    "infection_rate": s.infection_rate, "recovery_rate": s.recovery_rate
                })
            })
            .collect();
        json!({
            "schema": SCHEMA, "version": VERSION,
            "initial_activity": self.initial_activity, "segments": segments,
            "observables": self.observables.iter().map(|item| item.name()).collect::<Vec<_>>()
        })
    }

    /// Attach the replayable input to finalized results.
    pub fn stamp(&self, results: &mut Results) {
        results.set_attribute("percolation", self.provenance());
    }

    /// Build a fresh adapter with independent trajectory state.
    pub fn build(&self) -> Result<ScheduledContactMC, ContactError> {
        let mut segments = Vec::with_capacity(self.segments.len());
        for snapshot in &self.segments {
            let bonds = snapshot
                .edges
                .iter()
                .map(|&(a, b)| Bond::new(a, b, BondType::Generic, 1.0))
                .collect();
            let graph = CsrLattice::try_from_edges(self.initial_activity.len(), bonds)
                .map_err(ContactError::Topology)?;
            segments.push(ContactSegment::new(
                snapshot.end,
                graph,
                snapshot.infection_rate,
                snapshot.recovery_rate,
            )?);
        }
        ScheduledContactMC::configured(
            segments,
            ContactState::from_mask(&self.initial_activity),
            self.observables.clone(),
        )
    }
}

/// One independent finite-time trajectory per Carlo sweep. Use zero warmup.
/// Each sweep restores the initial mask and continues the context RNG stream.
/// `ContactSurvived` is a 0/1 indicator. `ContactFinalActive` and
/// `ContactFinalDensity` count active vertices and their fraction at the
/// horizon. `ContactEvents` counts accepted events across all segments and
/// `ContactTime` is the absolute horizon, including for extinct trajectories.
///
/// [`FromParams`] accepts a versioned [`ContactScheduleSpec`] or the legacy
/// `contact_schedule` object below, which enables all five observables.
/// ```json
/// {"initial_activity":[true,false],"segments":[
///   {"end":1.0,"edges":[[0,1]],"infection_rate":2.0,"recovery_rate":0.5},
///   {"end":2.0,"edges":[],"infection_rate":0.0,"recovery_rate":1.0}
/// ]}
/// ```
/// The mask length defines the shared vertex count, including isolates.
/// Edge pairs are undirected, zero-based and supplied in event catalog order.
#[derive(Debug)]
pub struct ScheduledContactMC {
    segments: Vec<ContactSegment>,
    initial: ContactState,
    observables: Vec<ContactObservable>,
    last: Option<Result<ScheduledContactRun, ContactError>>,
}

impl ScheduledContactMC {
    /// Validate all segment boundaries and vertex domains before sampling.
    pub fn new(segments: Vec<ContactSegment>, initial: ContactState) -> Result<Self, ContactError> {
        Self::configured(segments, initial, ContactObservable::ALL.to_vec())
    }

    fn configured(
        segments: Vec<ContactSegment>,
        initial: ContactState,
        observables: Vec<ContactObservable>,
    ) -> Result<Self, ContactError> {
        validate_schedule(&segments, &initial)?;
        Ok(Self {
            observables,
            segments,
            initial,
            last: None,
        })
    }

    /// The most recent trajectory, absent before the first sweep or on failure.
    pub fn last_run(&self) -> Option<&ScheduledContactRun> {
        self.last.as_ref()?.as_ref().ok()
    }
}

impl ContactScheduleSpec {
    fn decode(
        config: &Value,
        observables: Option<Vec<ContactObservable>>,
    ) -> Result<Self, CarloError> {
        let versioned = observables.is_some();
        if versioned && config.as_object().is_some_and(|fields| fields.len() != 5) {
            return Err(invalid(
                "expected exactly schema, version, initial_activity, segments and observables",
            ));
        }
        let initial_activity: Vec<bool> =
            serde_json::from_value(config["initial_activity"].clone())
                .map_err(|error| invalid(format!("initial_activity: {error}")))?;
        let vertices = initial_activity.len();
        if vertices == 0 {
            return Err(invalid(ContactError::EmptyGraph));
        }
        let snapshots = config["segments"]
            .as_array()
            .filter(|items| !items.is_empty())
            .ok_or_else(|| invalid("expected nonempty segments array"))?;
        let mut segments = Vec::with_capacity(snapshots.len());
        let mut start = 0.0;
        for (index, snapshot) in snapshots.iter().enumerate() {
            if versioned && snapshot["vertices"].as_u64() != Some(vertices as u64) {
                return Err(invalid(format!(
                    "segments[{index}].vertices must equal initial_activity length {vertices}"
                )));
            }
            if !snapshot
                .as_object()
                .is_some_and(|fields| fields.len() == 4 + usize::from(versioned))
            {
                return Err(invalid(format!(
                    "segments[{index}]: missing or unexpected fields"
                )));
            }
            let number = |field: &str| {
                let raw = &snapshot[field];
                // A cast back to u64 would saturate at u64::MAX and hide
                // rounding up to 2^64. Preserve exact integer inputs on replay.
                if let Some(n) = raw.as_u64() {
                    if n as f64 as u128 != u128::from(n) {
                        return Err(invalid(format!(
                            "segments[{index}].{field} integer is not exactly representable as f64"
                        )));
                    }
                }
                raw.as_f64()
                    .filter(|x| x.is_finite() && *x >= 0.0)
                    .ok_or_else(|| {
                        invalid(format!(
                            "segments[{index}].{field} must be finite and nonnegative"
                        ))
                    })
            };
            let end = number("end")?;
            if end <= start {
                return Err(invalid(format!(
                    "segments[{index}].end must exceed {start}"
                )));
            }
            let edges: Vec<(usize, usize)> = serde_json::from_value(snapshot["edges"].clone())
                .map_err(|error| invalid(format!("segments[{index}].edges: {error}")))?;
            if edges.iter().any(|&(a, b)| a >= vertices || b >= vertices) {
                return Err(invalid(format!(
                    "segments[{index}].edges: endpoint outside 0..{vertices}"
                )));
            }
            segments.push(SnapshotSpec {
                end,
                edges,
                infection_rate: number("infection_rate")?,
                recovery_rate: number("recovery_rate")?,
            });
            start = end;
        }
        Ok(Self {
            initial_activity,
            segments,
            observables: observables.unwrap_or_else(|| ContactObservable::ALL.to_vec()),
        })
    }
}

impl FromParams for ScheduledContactMC {
    fn validate_params(params: &Params) -> Result<(), CarloError> {
        ContactScheduleSpec::from_params(params).map(|_| ())
    }

    fn from_params(params: &Params, _rng: &mut Self::Rng) -> Result<Self, CarloError> {
        ContactScheduleSpec::from_params(params)?
            .build()
            .map_err(invalid)
    }
}

impl MonteCarlo for ScheduledContactMC {
    type Rng = Xoshiro256PlusPlus;

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        if !matches!(self.last, Some(Err(_))) {
            self.last = Some(run_validated(&self.segments, &self.initial, &mut ctx.rng));
        }
    }

    fn check_runtime(&self) -> Result<(), CarloError> {
        match &self.last {
            Some(Err(error)) => Err(invalid(error)),
            _ => Ok(()),
        }
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        if let Some(run) = self.last_run() {
            for observable in &self.observables {
                ctx.measure(observable.name(), observable.value(&run.summary));
            }
        }
    }

    fn name(&self) -> &'static str {
        "ScheduledContact"
    }
}
