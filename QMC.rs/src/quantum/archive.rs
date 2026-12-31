use carlo_rs::job::scan::{digest, publish, Lease};
use serde::{de::DeserializeOwned, Serialize};
use serde_json::{json, Value};
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

pub(super) fn compare(saved: &Value, current: &Value, path: &str) -> Result<(), String> {
    match (saved, current) {
        (Value::Object(a), Value::Object(b)) => {
            for (key, old) in a {
                let field = format!("{path}.{key}");
                let new = b.get(key).ok_or_else(|| format!("removed {field}"))?;
                compare(old, new, &field)?;
            }
            if let Some(key) = b.keys().find(|k| !a.contains_key(*k)) {
                return Err(format!("added {path}.{key}"));
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return Err(format!("changed {path} length"));
            }
            for (i, (old, new)) in a.iter().zip(b).enumerate() {
                compare(old, new, &format!("{path}[{i}]"))?;
            }
        }
        _ if saved != current => return Err(format!("changed {path}")),
        _ => {}
    }
    Ok(())
}

fn schema(kind: &str) -> String {
    format!("qmc-rs/{}/{kind}/1", env!("CARGO_PKG_VERSION"))
}

pub(super) fn load<T: DeserializeOwned>(path: &Path, kind: &str) -> Result<T, String> {
    let file = File::open(path).map_err(text)?;
    let mut record: Value = serde_json::from_reader(BufReader::new(file)).map_err(text)?;
    if record["schema"] != schema(kind) || record["digest"] != digest(&record["data"]) {
        return Err("incompatible archive version, solver or damaged contents".into());
    }
    serde_json::from_value(record["data"].take()).map_err(text)
}

pub(super) fn store<T: Serialize + DeserializeOwned>(
    path: &Path,
    kind: &str,
    value: &T,
    extends: impl FnOnce(&T) -> bool,
) -> Result<(), String> {
    let path = if path.parent() == Some(Path::new("")) {
        Path::new(".").join(path)
    } else {
        path.to_owned()
    };
    let dir = path.parent().ok_or("missing archive directory")?;
    let _lease = Lease::acquire(dir, None).map_err(text)?;
    if path.try_exists().map_err(text)? && !extends(&load(&path, kind)?) {
        return Err("archive belongs to another calculation or has divergent history".into());
    }
    let data = serde_json::to_value(value).map_err(text)?;
    let mut record = json!({"schema":schema(kind), "digest":digest(&data)});
    record["data"] = data;
    publish(&path, &record).map_err(text)
}
