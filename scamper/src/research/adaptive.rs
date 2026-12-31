use super::{scan, Fallible, Options};
use carlo_rs::job::allocation::{Allocation, Evidence, Phase, Policy, Request};
use carlo_rs::job::record::input_digest as fingerprint;
use carlo_rs::job::record::{Record, SampleIndex, Sampling, SeriesId};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Proposal {
    scan: Value,
    policy: Policy,
    #[serde(default)]
    requests: BTreeMap<String, Request>,
    #[serde(default)]
    refinement: Vec<Value>,
    #[serde(default)]
    exploration: Option<Value>,
}

fn index_chain(
    chain: &Value,
    id: &str,
    observable: &mut Option<String>,
    sources: &mut Vec<Value>,
) -> Fallible<(SeriesId, SampleIndex)> {
    let mut index = SampleIndex::default();
    let mut current = None;
    for row in chain["generations"]
        .as_array()
        .ok_or("missing generations")?
    {
        let record: Record = serde_json::from_value(row["record"].clone())?;
        if record.format != carlo_rs::job::record::FORMAT
            || record.sampling != Sampling::IndependentChain
            || record.stride != Some(1)
        {
            return Err("adaptive sampling requires independent chain streams".into());
        }
        let key = record.id.clone().ok_or("unknown chain")?;
        if key.point != id
            || current.as_ref().is_some_and(|k| k != &key)
            || observable
                .as_ref()
                .is_some_and(|name| name != &key.observable)
        {
            return Err("inconsistent series identity".into());
        }
        *observable = Some(key.observable.clone());
        current = Some(key);
        let samples = row["samples"].as_array().ok_or("missing raw samples")?;
        if samples.is_empty() && record.start == Some(0) && record.end == Some(0) {
            continue;
        }
        let values = samples
            .iter()
            .map(|x| x.as_f64().ok_or("expected real scalar"))
            .collect::<Result<Vec<_>, _>>()?;
        index.insert(&record, &values)?;
        sources.push(json!({"record":row["record"],"digest":fingerprint(&row["samples"])?}));
    }
    let key = current.ok_or("missing chain identity")?;
    Ok((key, index))
}

fn evidence(point: &Value) -> Fallible<Evidence> {
    let id = point["point_id"].as_str().ok_or("missing point_id")?;
    let state = &point["report"];
    if state["complete"] != true {
        return Err("resume unfinished scan before allocating".into());
    }
    let chains = state["chains"]
        .as_array()
        .map_or(std::slice::from_ref(state), Vec::as_slice);
    let mut streams = BTreeSet::new();
    let mut draws = Vec::new();
    let mut sources = Vec::new();
    let mut observable = None;
    for chain in chains {
        let (key, index) = index_chain(chain, id, &mut observable, &mut sources)?;
        let values = index.samples(&key).ok_or("no retained measurements")?;
        if let Some((expected, actual)) =
            (0_u64..).zip(values.keys().copied()).find(|(e, a)| e != a)
        {
            return Err(format!("missing measurements for {key:?} [{expected},{actual})").into());
        }
        if chain["measurements"].as_u64() != Some(values.len() as u64) {
            return Err(format!("measurement boundary mismatch for {key:?}").into());
        }
        if !streams.insert(key) {
            return Err("duplicate chain".into());
        }
        draws.push(values.values().copied().collect());
    }
    Ok(Evidence::measure(
        id.to_owned(),
        observable.ok_or("missing observable")?,
        &draws,
        Value::Array(sources),
    )?)
}

fn allocation_for(
    request: &Proposal,
    next: &Value,
    root: &Path,
    options: &Options,
) -> Fallible<Allocation> {
    if request.policy.phase == Phase::Confirmation {
        let previous = request
            .exploration
            .as_ref()
            .ok_or("confirmation requires the exploratory scan")?;
        if previous["experiment"].as_str().is_none()
            || previous["seed"].as_u64().is_none()
            || previous["experiment"] == next["experiment"]
            || previous["seed"] == next["seed"]
        {
            return Err("use a distinct experiment and seed for confirmation".into());
        }
    }
    let results = scan::execute("results", next.clone(), root, options)?;
    let points = results["points"]
        .as_array()
        .ok_or("expected scan results")?;
    let rows = points.iter().map(evidence).collect::<Fallible<Vec<_>>>()?;
    let custom = matches!(
        request.policy.goal,
        carlo_rs::job::allocation::Goal::Custom { .. }
    );
    if (custom
        && (rows.len() != request.requests.len()
            || rows
                .iter()
                .any(|e| !request.requests.contains_key(&e.point_id))))
        || (!custom && !request.requests.is_empty())
    {
        return Err("custom strategies require one named action per point".into());
    }
    let allocation = request
        .policy
        .allocate(rows, |e, _| request.requests[&e.point_id])?;
    Ok(allocation)
}

fn refine(
    request: &Proposal,
    allocation: &Allocation,
    next: &mut Value,
    root: &Path,
    options: &Options,
) -> Fallible<u64> {
    let mut added = 0_u64;
    if !request.refinement.is_empty() {
        if request.policy.phase != Phase::Exploration {
            return Err("refinement is exploratory".into());
        }
        let existing = next["points"]
            .as_array_mut()
            .ok_or("refinement requires explicit points")?;
        existing.extend(request.refinement.iter().cloned());
        let preview = scan::execute("preview", next.clone(), root, options)?;
        let ids: BTreeSet<_> = allocation
            .decisions
            .iter()
            .map(|d| d.evidence.point_id.as_str())
            .collect();
        let mut retained = BTreeSet::new();
        for point in preview["points"]
            .as_array()
            .ok_or("missing refined points")?
        {
            let id = point["point_id"].as_str().ok_or("missing point id")?;
            if ids.contains(id) {
                retained.insert(id);
                continue;
            }
            let target = next["target"].as_u64().ok_or("missing target")?;
            let chains = next["chains"].as_u64().unwrap_or(1);
            if chains > request.policy.max_chains {
                return Err("refinement exceeds chain limit".into());
            }
            added = target
                .checked_mul(chains)
                .and_then(|v| v.checked_add(added))
                .ok_or("refinement overflow")?;
        }
        if retained != ids || added > allocation.remaining {
            return Err("invalid refinement or insufficient remaining budget".into());
        }
    }
    Ok(added)
}

fn plan(request: &Proposal, root: &Path) -> Fallible<Value> {
    request.policy.validate()?;
    let mut next = request.scan.clone();
    let options = Options::default();
    let allocation = allocation_for(request, &next, root, &options)?;
    next["overrides"] = serde_json::to_value(allocation.replay()?)?;
    let added = refine(request, &allocation, &mut next, root, &options)?;
    let preview = scan::execute("preview", next.clone(), root, &options)?;
    if preview["blocked"] == true || preview["budget_exceeded"] == true {
        return Err("allocation exceeds sweep limit or conflicts with checkpoint".into());
    }
    Ok(
        json!({"request":request,"allocation":allocation,"next":next,"refinement_cost":added,"remaining":allocation.remaining-added,"sweeps":preview["requested_sweeps"]}),
    )
}

fn publish(directory: &Path, key: &str, value: &Value) -> Fallible<Value> {
    fs::create_dir_all(directory)?;
    let path = directory.join(format!("{key}.json"));
    let tmp = directory.join(format!(
        ".{key}.{}.{}.tmp",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    let mut file = File::options().create_new(true).write(true).open(&tmp)?;
    let result = (|| -> Fallible<Value> {
        serde_json::to_writer(&mut file, value)?;
        file.flush()?;
        file.sync_all()?;
        match fs::hard_link(&tmp, &path) {
            Ok(()) => {
                File::open(directory)?.sync_all()?;
                Ok(value.clone())
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                Ok(serde_json::from_reader(File::open(&path)?)?)
            }
            Err(e) => Err(e.into()),
        }
    })();
    fs::remove_file(tmp)?;
    result
}

fn saved_decision(input: &Value, root: &Path, directory: &Path) -> Fallible<Value> {
    let digest = input["decision_id"]
        .as_str()
        .ok_or("expected preview with decision_id")?;
    let supplied = &input["decision"];
    if fingerprint(supplied)? != digest {
        return Err("invalid decision digest".into());
    }
    let allocation: Allocation = serde_json::from_value(supplied["allocation"].clone())?;
    if serde_json::to_value(allocation.replay()?)? != supplied["next"]["overrides"] {
        return Err("inconsistent allocation".into());
    }
    let revision: Vec<_> = allocation
        .decisions
        .iter()
        .map(|d| {
            (
                &d.evidence.point_id,
                d.evidence.samples_per_chain,
                d.evidence.chains,
            )
        })
        .collect();
    let key = fingerprint(&json!([
        supplied["request"]["scan"]["experiment"],
        revision
    ]))?;
    let path = directory.join(format!("{key}.json"));
    let saved: Value = if path.try_exists()? {
        serde_json::from_reader(File::open(&path)?)?
    } else {
        let current = plan(&serde_json::from_value(supplied["request"].clone())?, root)?;
        if current != *supplied {
            return Err("stale or altered allocation".into());
        }
        scan::execute(
            "preview",
            current["next"].clone(),
            root,
            &Options::default(),
        )?;
        publish(directory, &key, &current)?
    };
    if saved != *supplied {
        return Err("conflicting allocation for this scan revision".into());
    }
    Ok(saved)
}

pub(super) fn execute(command: &str, input: Value, root: &Path) -> Fallible<Value> {
    let start = Instant::now();
    let directory = root.join(".scamper-allocations");
    let record = if command == "allocate-preview" {
        plan(&serde_json::from_value(input)?, root)?
    } else {
        saved_decision(&input, root, &directory)?
    };
    let elapsed = start.elapsed().as_secs_f64();
    let mut response =
        json!({"decision_id":fingerprint(&record)?,"decision":record,"scheduling_seconds":elapsed});
    if command == "allocate-apply" {
        let result = scan::execute("resume", record["next"].clone(), root, &Options::default())?;
        response["result"] = result;
    }
    response["peak_rss_kib"] = json!(peak_rss_kib());
    Ok(response)
}

fn peak_rss_kib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|l| {
        l.strip_prefix("VmHWM:")?
            .split_whitespace()
            .next()?
            .parse()
            .ok()
    })
}
