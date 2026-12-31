//! Measurement checkpoints contain immutable observations and an ordered event log.
//! No derived sample, count or total is trusted on restore.
use super::{Chain, Record, Report, Sampling};
use carlo_rs::job::record::{Record as IndexRecord, SampleIndex, Sampling as Design};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReplayState {
    pub components: Vec<String>,
    pub sampling: Sampling,
    pub originals: Vec<Original>,
    #[serde(default)]
    pub events: Vec<Recompute>,
    #[serde(default)]
    pub live: bool,
    /// A failed sampler trajectory cannot be repaired by editing a measurement.
    pub failure: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Original {
    pub chain: String,
    pub measurement_id: usize,
    /// Unsigned O, including raw nonfinite strings from a live measurement.
    pub values: Vec<Value>,
    pub sign: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Recompute {
    pub chain: String,
    pub event_id: String,
    /// Keep missing fields distinguishable from zero and false for diagnostics.
    pub original_measurement_id: Option<usize>,
    pub replaced: Option<bool>,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Effective {
    pub chain: String,
    pub measurement_id: usize,
    pub event_id: Option<String>,
    pub values: Vec<f64>,
    pub sign: f64,
}

impl ReplayState {
    /// Import raw live records, ignoring their cached final values. Older live
    /// archives had at most one retry per measurement and no named event.
    pub fn from_records(components: Vec<String>, records: &[Record]) -> Result<Self, String> {
        let mut state = Self {
            components,
            sampling: Sampling::IndependentChain,
            originals: Vec::new(),
            events: Vec::new(),
            live: true,
            failure: None,
        };
        for r in records {
            if let Some(reason) = &r.failure {
                state.failure.get_or_insert_with(|| {
                    format!(
                        "incomplete live run, chain {} [{},{}): {reason}; inference withheld",
                        r.chain, r.start, r.end
                    )
                });
                continue;
            }
            let Some(id) = r.measurement_id else { continue };
            let missing = || {
                format!(
                    "chain {} measurement {id}: missing original or sign",
                    r.chain
                )
            };
            state.originals.push(Original {
                chain: r.chain.clone(),
                measurement_id: id,
                values: r.original.clone().ok_or_else(missing)?,
                sign: r.sign.ok_or_else(missing)?,
            });
            if let Some(values) = &r.replacement {
                state.events.push(Recompute {
                    chain: r.chain.clone(),
                    event_id: r.event_id.clone().unwrap_or_else(|| format!("live:{id}")),
                    original_measurement_id: r.original_measurement_id,
                    replaced: r.replaced,
                    values: values
                        .iter()
                        .map(|v| v.as_f64().ok_or("nonfinite live retry"))
                        .collect::<Result<_, _>>()?,
                });
            } else if r.replaced == Some(true) || r.recomputations.is_some_and(|n| n > 0) {
                return Err(format!(
                    "chain {} measurement {id}: missing retry values",
                    r.chain
                ));
            }
        }
        Ok(state)
    }
}

struct Slot<'a> {
    original: &'a Original,
    revision: Option<&'a Recompute>,
}

type Slots<'a> = BTreeMap<(&'a str, usize), Slot<'a>>;

fn apply<'a>(
    event: &'a Recompute,
    slots: &mut Slots<'a>,
    seen: &mut HashMap<(&'a str, &'a str), &'a Recompute>,
) -> Result<bool, String> {
    let key = (event.chain.as_str(), event.event_id.as_str());
    if event.event_id.trim().is_empty() {
        return Err("empty event_id".into());
    }
    if let Some(prior) = seen.get(&key) {
        return if *prior == event {
            Ok(false)
        } else {
            Err("conflicting payload for existing event_id".into())
        };
    }
    let id = event
        .original_measurement_id
        .ok_or("missing original_measurement_id")?;
    let replace = event.replaced.ok_or("missing explicit replaced flag")?;
    let slot = slots
        .get_mut(&(key.0, id))
        .ok_or_else(|| format!("unknown original_measurement_id {id} in this chain"))?;
    if event.values.len() != slot.original.values.len()
        || event.values.iter().any(|v| !v.is_finite())
    {
        return Err("expected a finite recomputation vector matching the original width".into());
    }
    // A later distinct replacement wins. Repeating an older event never rolls it back.
    if replace {
        slot.revision = Some(event);
    }
    seen.insert(key, event);
    Ok(true)
}

fn original_slots(originals: &[Original], width: usize) -> Result<Slots<'_>, String> {
    let mut slots = Slots::new();
    for row in originals {
        if row.chain.trim().is_empty()
            || row.values.len() != width
            || !row.sign.is_finite()
            || row.sign.abs() > 1.0
            || row
                .values
                .iter()
                .any(|v| !v.is_number() && !matches!(v.as_str(), Some("NaN" | "inf" | "-inf")))
        {
            return Err(format!(
                "chain {} measurement {}: invalid original values or sign",
                row.chain, row.measurement_id
            ));
        }
        let slot = slots
            .entry((&row.chain, row.measurement_id))
            .or_insert(Slot {
                original: row,
                revision: None,
            });
        if slot.original != row {
            return Err(format!(
                "chain {} measurement {}: conflicting originals",
                row.chain, row.measurement_id
            ));
        }
    }
    Ok(slots)
}

pub(super) fn resolve(
    mut state: ReplayState,
    events: &[Recompute],
    report: &mut Report,
) -> Result<(Sampling, Vec<Chain>), String> {
    let sampling = state.sampling;
    if matches!(sampling, Sampling::FixedBatch | Sampling::Summary)
        || (state.live && sampling != Sampling::IndependentChain)
    {
        return Err("replay requires indexed draws with the original chain design".into());
    }
    let width = state.components.len();
    let mut slots = original_slots(&state.originals, width)?;
    let prior = std::mem::take(&mut state.events);
    let mut seen = HashMap::new();
    let mut diagnostics = Vec::new();
    if let Some(reason) = &state.failure {
        diagnostics.push(reason.clone());
    }
    for event in prior.iter().chain(events) {
        match apply(event, &mut slots, &mut seen) {
            Ok(true) => state.events.push(event.clone()),
            Ok(false) => (),
            Err(e) => diagnostics.push(format!(
                "chain {} event {}: {e}",
                event.chain, event.event_id
            )),
        }
    }
    let mut effective = Vec::with_capacity(slots.len());
    let mut sums = vec![0.; width];
    for ((chain, id), slot) in slots {
        let values = if let Some(revision) = slot.revision {
            revision.values.clone()
        } else if let Some(values) = slot
            .original
            .values
            .iter()
            .map(Value::as_f64)
            .collect::<Option<Vec<_>>>()
        {
            values
        } else {
            diagnostics.push(format!(
                "chain {chain} measurement {id}: nonfinite original without replacement"
            ));
            continue;
        };
        for (sum, value) in sums.iter_mut().zip(&values) {
            *sum += value;
        }
        effective.push(Effective {
            chain: chain.into(),
            measurement_id: id,
            event_id: slot.revision.map(|r| r.event_id.clone()),
            values,
            sign: slot.original.sign,
        });
    }
    if sums.iter().all(|v| v.is_finite()) {
        report.effective_sum = Some(sums);
    } else {
        diagnostics.push("effective sum overflow".into());
    }
    report.event_count = Some(state.events.len());
    report.effective_count = Some(effective.len());
    report.state = Some(state);
    let chains = if diagnostics.is_empty() {
        match index_rows(&effective, sampling, &report.components) {
            Ok(chains) => chains,
            Err(reason) => {
                diagnostics.push(reason);
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };
    if !diagnostics.is_empty() {
        report.failure = Some(diagnostics.join("; "));
    }
    report.effective = Some(effective);
    report.diagnostics = Some(diagnostics);
    Ok((sampling, chains))
}

/// Index only resolved rows. Keep gaps as separate fragments and use the exact
/// chain string as the series namespace, including for nonnumeric chain ids.
fn index_rows(
    rows: &[Effective],
    sampling: Sampling,
    components: &[String],
) -> Result<Vec<Chain>, String> {
    let design = if sampling == Sampling::IndependentChain {
        Design::IndependentChain
    } else {
        Design::Correlated
    };
    let mut index = SampleIndex::default();
    let mut chains = Vec::new();
    for run in rows.chunk_by(|a, b| {
        a.chain == b.chain && a.measurement_id.checked_add(1) == Some(b.measurement_id)
    }) {
        let first = &run[0];
        let start = first.measurement_id as u64;
        let end = start
            .checked_add(run.len() as u64)
            .ok_or("measurement interval overflow")?;
        let mut values: Vec<_> = run
            .iter()
            .map(|_| Vec::with_capacity(components.len() + 1))
            .collect();
        for (j, name) in components
            .iter()
            .map(|s| format!("s*{s}"))
            .chain(std::iter::once("sign".into()))
            .enumerate()
        {
            let column: Vec<_> = run
                .iter()
                .map(|r| r.values.get(j).map_or(r.sign, |v| v * r.sign))
                .collect();
            let record = IndexRecord::from_generation(
                &json!({
                    "experiment":first.chain,"stream":{"task_id":0,"chain":0,"replica":0},
                    "name":name,"measurements":end,"samples":column,"stride":1
                }),
                design,
            )
            .map_err(|e| e.to_string())?;
            index.insert(&record, &column).map_err(|e| e.to_string())?;
            let indexed = record
                .id
                .as_ref()
                .and_then(|id| index.samples(id))
                .ok_or("missing indexed series")?;
            for (row, (_, value)) in values.iter_mut().zip(indexed.range(start..end)) {
                row.push(*value);
            }
        }
        chains.push(Chain {
            id: first.chain.clone(),
            start,
            stride: 1,
            values,
            weights: None,
        });
    }
    Ok(chains)
}
