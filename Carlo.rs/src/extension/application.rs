use super::{execute, Outcome, Point, Registry};
use serde::Deserialize;
use serde_json::{json, Value};
use std::ffi::OsString;
use std::path::Path;
use std::process::ExitCode;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    points: Vec<Value>,
}

fn decode(index: usize, raw: &Value) -> Outcome<Point> {
    serde_json::from_value(raw.clone())
        .map_err(|error| format!("points[{index}] id={}: {error}", raw["id"]))
}

fn preview(registry: &Registry, command: &str, raw: &[Value], root: &Path) -> Outcome<Value> {
    let mut valid = Vec::new();
    let mut slots = Vec::new();
    let mut rows = Vec::new();
    let mut counts = std::collections::BTreeMap::new();
    for id in raw.iter().filter_map(|row| row["id"].as_u64()) {
        *counts.entry(id).or_insert(0usize) += 1;
    }
    for (index, request) in raw.iter().enumerate() {
        let mut row = json!({"id":request["id"],"request":request,"plan":null,
            "error":null,"actual":null,"status":"not_executed"});
        match decode(index, request) {
            Ok(point) if counts.get(&point.id) == Some(&1) => {
                slots.push(index);
                valid.push(point);
            }
            Ok(_) => row["error"] = json!("duplicate point id"),
            Err(error) => row["error"] = json!(error),
        }
        rows.push(row);
    }
    if !valid.is_empty() {
        let report = execute(registry, command, valid, root)?;
        let planned = report["points"]
            .as_array()
            .filter(|p| p.len() == slots.len())
            .ok_or("invalid preview result count")?;
        for (index, item) in slots.into_iter().zip(planned) {
            rows[index] = item.clone();
            rows[index]["request"] = raw[index].clone();
        }
    }
    Ok(json!({"points":rows}))
}

pub fn request(registry: &Registry, command: &str, root: &Path, input: &[u8]) -> Outcome<Value> {
    if command == "describe" {
        return Ok(registry.declaration());
    }
    let data: Request = serde_json::from_slice(input).map_err(|e| format!("request: {e}"))?;
    if matches!(command, "preview" | "preview_remote") {
        return preview(registry, command, &data.points, root);
    }
    let points = data
        .points
        .iter()
        .enumerate()
        .map(|(i, p)| decode(i, p))
        .collect::<Outcome<Vec<_>>>()?;
    execute(registry, command, points, root)
}

fn invoke(registry: &Registry, args: &[OsString]) -> Outcome<Option<Value>> {
    let [prefix, command, root] = args else {
        return Err(
            "usage: extensions <describe|preview|preview_remote|run|resume|append|records> <root>"
                .into(),
        );
    };
    if prefix != "extensions" {
        return Err("expected extensions command".into());
    }
    let command = command.to_str().ok_or("invalid command encoding")?;
    if command == "describe" && std::env::var("SCAMPER_CHAIN_MODE").as_deref() != Ok("mpi") {
        return Ok(Some(registry.declaration()));
    }
    super::with_cli_input(|input| request(registry, command, Path::new(root), input))
}

pub fn cli(registry: &Registry, args: &[OsString]) -> ExitCode {
    match invoke(registry, args) {
        Ok(Some(value)) => {
            println!("{value}");
            ExitCode::SUCCESS
        }
        Ok(None) => ExitCode::SUCCESS,
        Err(error) => {
            println!("{}", json!({"error":error}));
            ExitCode::from(2)
        }
    }
}

pub fn application(registry: &Registry) -> ExitCode {
    cli(registry, &std::env::args_os().skip(1).collect::<Vec<_>>())
}
