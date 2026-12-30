//! Each numbered JSON manifest references one immutable JSON or HDF5 segment.
//! Readers preserve manifest order, chain boundaries and gaps. Publishing a
//! manifest requires hard links on the same filesystem.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{CarloError, Estimate, Results};

const MAJOR: u32 = 1;
const SUFFIX: &str = ".manifest.json";

/// Storage for one segment. Manifests are always JSON.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Format {
    Json,
    #[cfg(feature = "hdf5")]
    Hdf5,
}

impl Format {
    fn filename(self) -> &'static str {
        match self {
            Self::Json => "segment.json",
            #[cfg(feature = "hdf5")]
            Self::Hdf5 => "segment.h5",
        }
    }
}

/// Logical coordinates, independent of worker and submission order.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stream {
    pub task_id: u64,
    pub chain: u64,
    pub replica: u64,
    pub base_seed: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Observable {
    pub unit: String,
    pub normalization: String,
}

/// Bins are consecutive from `range.start`. Keep a short final bin explicitly.
/// Each bin starts immediately after the preceding bin's last sample.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Retention {
    Summary,
    Bins { width: u64, counts: Vec<u64> },
    Series,
}

/// Square row-major covariance matrix over named paired scalar estimates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Covariance {
    pub axes: Vec<String>,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Segment {
    pub stream: Stream,
    /// Half-open sample indices in the stream's original coordinate system.
    pub range: Range<u64>,
    pub thermalization_end: Option<u64>,
    pub parameters: BTreeMap<String, Value>,
    pub versions: BTreeMap<String, String>,
    pub observables: BTreeMap<String, Observable>,
    pub results: Results,
    pub retention: Retention,
    /// Sample-major, arrays in row-major order, complex pairs as [re, im].
    pub samples: BTreeMap<String, Vec<f64>>,
    pub covariance: Option<Covariance>,
}

impl Segment {
    /// Supply units and normalization for every result before appending.
    pub fn new(stream: Stream, range: Range<u64>, results: Results) -> Self {
        Self {
            stream,
            range,
            thermalization_end: None,
            parameters: BTreeMap::new(),
            versions: BTreeMap::from([("carlo-rs".into(), env!("CARGO_PKG_VERSION").into())]),
            observables: BTreeMap::new(),
            results,
            retention: Retention::Summary,
            samples: BTreeMap::new(),
            covariance: None,
        }
    }

    fn validate(&self) -> Result<(), String> {
        if self.range.is_empty()
            || self
                .thermalization_end
                .is_some_and(|t| t > self.range.start)
        {
            return Err("range must be nonempty and follow thermalization_end".into());
        }
        if self.versions.is_empty() || self.versions.values().any(|v| v.trim().is_empty()) {
            return Err("missing versions".into());
        }
        let rows = self.sample_rows()?;
        self.validate_observables(rows)?;
        self.validate_covariance()
    }

    fn sample_rows(&self) -> Result<usize, String> {
        let len = self.range.end - self.range.start;
        let rows = match &self.retention {
            Retention::Summary => 0,
            Retention::Series => usize::try_from(len).map_err(|_| "range overflow")?,
            Retention::Bins { width, counts } => {
                let mut remaining = len;
                for &count in counts {
                    if count == 0 || count != remaining.min(*width) {
                        return Err("bins.counts inconsistent with width or range".into());
                    }
                    remaining -= count;
                }
                if remaining != 0 {
                    return Err("bins.counts do not cover range".into());
                }
                counts.len()
            }
        };
        Ok(rows)
    }

    fn validate_observables(&self, rows: usize) -> Result<(), String> {
        let mut widths = BTreeMap::new();
        let results = &self.results;
        for (name, e) in results.estimates() {
            check_estimate(name, e)?;
            widths.insert(name, 1);
        }
        for (name, a) in results.array_estimates() {
            check_shape(name, &a.shape, a.elements.len())?;
            for e in &a.elements {
                check_estimate(name, e)?;
            }
            if widths.insert(name, a.elements.len()).is_some() {
                return Err(format!("duplicate observable {name}"));
            }
        }
        for (name, z) in results.complex_estimates() {
            check_estimate(&format!("{name}.re"), &z.re)?;
            check_estimate(&format!("{name}.im"), &z.im)?;
            if widths.insert(name, 2).is_some() {
                return Err(format!("duplicate observable {name}"));
            }
        }
        for (name, width) in widths.iter() {
            self.validate_description(name)?;
            if rows > 0 {
                self.validate_samples(name, rows, *width)?;
            }
        }
        if widths.is_empty() || widths.len() != self.observables.len() {
            return Err("observables do not match results".into());
        }
        if self.samples.len() != if rows == 0 { 0 } else { widths.len() } {
            return Err("unexpected samples for retention".into());
        }
        Ok(())
    }

    fn validate_description(&self, name: &str) -> Result<(), String> {
        let desc = self
            .observables
            .get(name)
            .ok_or_else(|| format!("missing observables.{name}"))?;
        if name.trim().is_empty()
            || desc.unit.trim().is_empty()
            || desc.normalization.trim().is_empty()
        {
            return Err(format!(
                "observables.{name} requires unit and normalization"
            ));
        }
        Ok(())
    }

    fn validate_samples(&self, name: &str, rows: usize, width: usize) -> Result<(), String> {
        let data = self
            .samples
            .get(name)
            .ok_or_else(|| format!("missing samples.{name}"))?;
        if rows.checked_mul(width) != Some(data.len()) || data.iter().any(|x| !x.is_finite()) {
            return Err(format!(
                "samples.{name} expected finite shape [{rows}, {width}]"
            ));
        }
        Ok(())
    }

    fn validate_covariance(&self) -> Result<(), String> {
        if let Some(c) = &self.covariance {
            let results = &self.results;
            let n = c.axes.len();
            if n == 0
                || n.checked_mul(n) != Some(c.values.len())
                || c.axes.iter().collect::<BTreeSet<_>>().len() != n
                || c.axes.iter().any(|a| results.get(a).is_none())
            {
                return Err("covariance axes or shape mismatch".into());
            }
            for (i, &x) in c.values.iter().enumerate() {
                let (r, col) = (i / n, i % n);
                if !x.is_finite() || (r == col && x < 0.) || x != c.values[col * n + r] {
                    return Err(format!("invalid covariance[{r},{col}]"));
                }
            }
        }
        Ok(())
    }
}

fn check_shape(name: &str, shape: &[usize], len: usize) -> Result<(), String> {
    if shape.is_empty()
        || len == 0
        || shape.iter().copied().try_fold(1usize, usize::checked_mul) != Some(len)
    {
        return Err(format!(
            "{name}.shape {shape:?} incompatible with {len} elements"
        ));
    }
    Ok(())
}

fn check_estimate(name: &str, e: &Estimate) -> Result<(), String> {
    for (field, x) in [
        ("mean", e.mean),
        ("stderr", e.stderr),
        ("autocorr_time", e.autocorr_time),
    ] {
        if !x.is_finite() || (field != "mean" && x < 0.) {
            return Err(format!("invalid {name}.{field}: {x}"));
        }
    }
    Ok(())
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Manifest {
    major: u32,
    minor: u32,
    index: usize,
    directory: String,
    format: Format,
    stream: Stream,
    range: Range<u64>,
    thermalization_end: Option<u64>,
    retention: Retention,
    parameters: BTreeMap<String, Value>,
    versions: BTreeMap<String, String>,
    observables: BTreeMap<String, Observable>,
    attributes: BTreeMap<String, Value>,
    checksum_fnv1a64: u64,
}

impl Manifest {
    fn new(index: usize, directory: String, format: Format, s: &Segment, checksum: u64) -> Self {
        Self {
            major: MAJOR,
            minor: 0,
            index,
            directory,
            format,
            stream: s.stream,
            range: s.range.clone(),
            thermalization_end: s.thermalization_end,
            retention: s.retention.clone(),
            parameters: s.parameters.clone(),
            versions: s.versions.clone(),
            observables: s.observables.clone(),
            attributes: s.results.metadata().attributes.clone(),
            checksum_fnv1a64: checksum,
        }
    }
}

fn compatible(previous: &[Segment], s: &Segment) -> Result<(), String> {
    for old in previous
        .iter()
        .filter(|p| p.stream.task_id == s.stream.task_id)
    {
        if old.parameters != s.parameters
            || old.observables != s.observables
            || old.stream.base_seed != s.stream.base_seed
        {
            return Err("conflicting parameters, observables or base_seed".into());
        }
        for name in s.observables.keys() {
            if old.results.get_array(name).map(|a| &a.shape)
                != s.results.get_array(name).map(|a| &a.shape)
                || old.results.get_complex(name).is_some() != s.results.get_complex(name).is_some()
            {
                return Err(format!("conflicting {name}.shape or type"));
            }
        }
        if old.stream == s.stream {
            if old.range.start < s.range.end && s.range.start < old.range.end {
                return Err(format!("range overlaps {:?}", old.range));
            }
            if old.thermalization_end != s.thermalization_end || old.versions != s.versions {
                return Err("conflicting thermalization_end or versions".into());
            }
        }
    }
    Ok(())
}

fn error(path: &Path, stream: Option<Stream>, reason: impl ToString) -> CarloError {
    CarloError::InvalidConfig {
        field: format!("archive {} {stream:?}", path.display()),
        reason: reason.to_string(),
    }
}

// Accidental corruption detection only, not authentication.
fn checksum(path: &Path) -> std::io::Result<u64> {
    let mut file = fs::File::open(path)?;
    let mut buf = [0; 65536];
    let mut hash = 0xcbf29ce484222325u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            return Ok(hash);
        }
        for &byte in &buf[..n] {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
    }
}

fn load(path: &Path, format: Format) -> Result<Segment, CarloError> {
    match format {
        Format::Json => Ok(serde_json::from_slice(
            &fs::read(path).map_err(|e| error(path, None, e))?,
        )?),
        #[cfg(feature = "hdf5")]
        Format::Hdf5 => h5::load(path),
    }
}

/// Read all committed segments, checking the index, files and stream definitions.
pub fn read(root: &Path) -> Result<Vec<Segment>, CarloError> {
    let io = |e| error(root, None, e);
    let mut indices = Vec::new();
    for entry in fs::read_dir(root).map_err(io)? {
        let name = entry.map_err(io)?.file_name();
        if let Some(id) = name.to_string_lossy().strip_suffix(SUFFIX) {
            indices.push(id.parse::<usize>().map_err(|e| error(root, None, e))?);
        }
    }
    indices.sort_unstable();
    let mut segments = Vec::new();
    for (index, id) in indices.into_iter().enumerate() {
        let manifest = root.join(format!("{id}{SUFFIX}"));
        let m: Manifest = serde_json::from_slice(&fs::read(&manifest).map_err(io)?)
            .map_err(|e| error(&manifest, None, e))?;
        let stream = Some(m.stream);
        if m.major != MAJOR {
            return Err(error(
                &manifest,
                stream,
                format!("unsupported major {}", m.major),
            ));
        }
        if id != index
            || m.index != index
            || !m.directory.starts_with("data-")
            || !m
                .directory
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return Err(error(
                &manifest,
                stream,
                "missing index or invalid directory",
            ));
        }
        let path = root.join(&m.directory).join(m.format.filename());
        let hash = checksum(&path).map_err(|e| error(&path, stream, e))?;
        if hash != m.checksum_fnv1a64 {
            return Err(error(&path, stream, "checksum mismatch"));
        }
        let s = load(&path, m.format).map_err(|e| error(&path, stream, e))?;
        s.validate()
            .and_then(|_| compatible(&segments, &s))
            .map_err(|e| error(&path, stream, e))?;
        let mut expected = Manifest::new(index, m.directory.clone(), m.format, &s, hash);
        expected.minor = m.minor;
        if m != expected {
            return Err(error(&manifest, stream, "manifest disagrees with segment"));
        }
        segments.push(s);
    }
    Ok(segments)
}

fn write_new(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

fn create_segment_dir(root: &Path, stream: Stream) -> Result<(String, PathBuf), CarloError> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let name = format!("data-{}-{id}", std::process::id());
        let dir = root.join(&name);
        match fs::create_dir(&dir) {
            Ok(()) => return Ok((name, dir)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(error(&dir, Some(stream), e)),
        }
    }
}

/// Validate, write, verify and publish without replacing any existing entry.
/// Returns the immutable data file path. Use a dedicated archive directory.
pub fn append(root: &Path, format: Format, s: &Segment) -> Result<PathBuf, CarloError> {
    let stream = Some(s.stream);
    s.validate().map_err(|e| error(root, stream, e))?;
    fs::create_dir_all(root).map_err(|e| error(root, stream, e))?;
    let previous = read(root)?;
    compatible(&previous, s).map_err(|e| error(root, stream, e))?;
    let index = previous.len();
    drop(previous);
    let (directory, dir) = create_segment_dir(root, s.stream)?;
    let path = dir.join(format.filename());
    let pending = dir.join("pending");
    let commit = root.join(format!("{index}{SUFFIX}"));
    let publish = || -> Result<(), CarloError> {
        match format {
            Format::Json => {
                write_new(&path, &serde_json::to_vec(s)?).map_err(|e| error(&path, stream, e))?
            }
            #[cfg(feature = "hdf5")]
            Format::Hdf5 => h5::save(&path, s)?,
        }
        let loaded = load(&path, format)?;
        loaded.validate().map_err(|e| error(&path, stream, e))?;
        if serde_json::to_vec(&loaded)? != serde_json::to_vec(s)? {
            return Err(error(&path, stream, "read-back mismatch"));
        }
        let hash = checksum(&path).map_err(|e| error(&path, stream, e))?;
        let entry = Manifest::new(index, directory, format, s, hash);
        write_new(&pending, &serde_json::to_vec(&entry)?)
            .map_err(|e| error(&pending, stream, e))?;
        fs::hard_link(&pending, &commit).map_err(|e| error(&commit, stream, e))
    };
    let result = publish();
    let _ = fs::remove_file(&pending);
    if let Err(e) = result {
        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
        return Err(error(&path, stream, e));
    }
    Ok(path)
}

/// Read the old public output layout without inventing absent metadata.
/// The returned object uses `observables`, `array_observables` and
/// `complex_observables` as in `Results::to_json`.
pub fn read_legacy(path: &Path, format: Format) -> Result<Value, CarloError> {
    let value: Value = match format {
        Format::Json => serde_json::from_slice(&fs::read(path).map_err(|e| error(path, None, e))?)
            .map_err(|e| error(path, None, e))?,
        #[cfg(feature = "hdf5")]
        Format::Hdf5 => h5::legacy(path).map_err(|e| error(path, None, e))?,
    };
    if !value["observables"].is_object() || value.get("major").is_some() {
        return Err(error(path, None, "expected legacy observables"));
    }
    validate_legacy_estimates(path, &value)?;
    Ok(value)
}

fn validate_legacy_estimates(path: &Path, value: &Value) -> Result<(), CarloError> {
    // Decode only the known estimates. Deserializing a full Results here would
    // default a missing Metadata to the current clock and build.
    for key in ["observables", "array_observables", "complex_observables"] {
        let Some(map) = value.get(key) else {
            continue;
        };
        for (name, raw) in map.as_object().ok_or_else(|| error(path, None, key))? {
            let invalid = |e: serde_json::Error| error(path, None, format!("{key}.{name}: {e}"));
            let check = |e: &Estimate| check_estimate(name, e).map_err(|e| error(path, None, e));
            match key {
                "array_observables" => {
                    let a: crate::ArrayEstimate =
                        serde_json::from_value(raw.clone()).map_err(invalid)?;
                    check_shape(name, &a.shape, a.elements.len())
                        .map_err(|e| error(path, None, e))?;
                    for e in &a.elements {
                        check(e)?;
                    }
                }
                "complex_observables" => {
                    let z: crate::ComplexResult =
                        serde_json::from_value(raw.clone()).map_err(invalid)?;
                    check(&z.re)?;
                    check(&z.im)?;
                }
                _ => check(&serde_json::from_value(raw.clone()).map_err(invalid)?)?,
            }
        }
    }
    Ok(())
}

#[cfg(feature = "hdf5")]
mod h5 {
    use super::*;
    use hdf5::{File, Group};
    use serde_json::json;

    // Use numeric dataset indices so arbitrary original names (including slashes)
    // never become HDF5 paths. The header keeps the ordered column names.
    pub(super) fn save(path: &Path, s: &Segment) -> Result<(), CarloError> {
        let file = File::create_excl(path)?;
        let mut header = Segment::new(s.stream, s.range.clone(), s.results.clone());
        header.parameters.clone_from(&s.parameters);
        header.versions.clone_from(&s.versions);
        header.thermalization_end = s.thermalization_end;
        header.observables.clone_from(&s.observables);
        header.retention.clone_from(&s.retention);
        for (i, (name, values)) in s.samples.iter().enumerate() {
            header.samples.insert(name.clone(), Vec::new());
            let key = format!("samples_{i}");
            file.new_dataset::<f64>()
                .shape(values.len())
                .chunk(values.len().min(8192))
                .create(key.as_str())?
                .write_raw(values)?;
        }
        if let Some(c) = &s.covariance {
            header.covariance = Some(Covariance {
                axes: c.axes.clone(),
                values: Vec::new(),
            });
            let n = c.axes.len();
            file.new_dataset::<f64>()
                .shape([n, n])
                .chunk([n.min(64), n.min(64)])
                .create("covariance")?
                .write_raw(&c.values)?;
        }
        let bytes = serde_json::to_vec(&header)?;
        file.new_dataset_builder()
            .with_data(bytes.as_slice())
            .create("header")?;
        file.close()?;
        Ok(())
    }

    pub(super) fn load(path: &Path) -> Result<Segment, CarloError> {
        let file = File::open(path)?;
        let mut s: Segment = serde_json::from_slice(&file.dataset("header")?.read_raw::<u8>()?)?;
        for (i, (name, values)) in s.samples.iter_mut().enumerate() {
            let ds = file.dataset(&format!("samples_{i}"))?;
            if ds.shape().len() != 1 {
                return Err(error(path, Some(s.stream), format!("samples.{name}.shape")));
            }
            *values = ds.read_raw()?;
        }
        if let Some(c) = &mut s.covariance {
            let ds = file.dataset("covariance")?;
            if ds.shape() != [c.axes.len(), c.axes.len()] {
                return Err(error(path, Some(s.stream), "covariance.shape"));
            }
            c.values = ds.read_raw()?;
        }
        Ok(s)
    }

    fn estimates(path: &Path, group: &Group, array: bool) -> Result<Value, CarloError> {
        let mean = group.dataset("mean")?;
        let shape = mean.shape();
        let column = |name: &str| -> Result<_, CarloError> {
            let ds = group.dataset(name)?;
            if ds.shape() != shape {
                return Err(error(path, None, format!("{}.shape mismatch", ds.name())));
            }
            Ok(ds)
        };
        let means = mean.read_raw::<f64>()?;
        if array {
            check_shape(&group.name(), &shape, means.len()).map_err(|e| error(path, None, e))?;
        } else if !shape.is_empty() {
            return Err(error(
                path,
                None,
                format!("{} expected scalar", group.name()),
            ));
        }
        let errors = column("stderr")?.read_raw::<f64>()?;
        let times = column("autocorr_time")?.read_raw::<f64>()?;
        let bins = column("n_bins")?.read_raw::<i64>()?;
        let mut elements = Vec::with_capacity(means.len());
        for (i, mean) in means.into_iter().enumerate() {
            let estimate = Estimate {
                mean,
                stderr: errors[i],
                autocorr_time: times[i],
                n_bins: usize::try_from(bins[i])
                    .map_err(|_| error(path, None, "invalid n_bins"))?,
            };
            check_estimate(&group.name(), &estimate).map_err(|e| error(path, None, e))?;
            elements.push(estimate);
        }
        if array {
            Ok(json!({"shape": shape, "elements": elements}))
        } else {
            Ok(json!(elements[0]))
        }
    }

    pub(super) fn legacy(path: &Path) -> Result<Value, CarloError> {
        let file = File::open(path)?;
        let mut out = json!({});
        for key in ["observables", "array_observables", "complex_observables"] {
            if !file.link_exists(key) {
                continue;
            }
            let group = file.group(key)?;
            out[key] = json!({});
            for name in group.member_names()? {
                let obs = group.group(&name)?;
                out[key][&name] = if key == "complex_observables" {
                    json!({
                        "re": estimates(path, &obs.group("re")?, false)?,
                        "im": estimates(path, &obs.group("im")?, false)?,
                    })
                } else {
                    estimates(path, &obs, key == "array_observables")?
                };
            }
        }
        if file.link_exists("metadata") {
            out["metadata"] = legacy_metadata(path, &file.group("metadata")?)?;
        }
        Ok(out)
    }

    fn legacy_metadata(path: &Path, meta: &Group) -> Result<Value, CarloError> {
        let mut out = json!({});
        for key in ["version", "timestamp"] {
            if meta.link_exists(key) {
                let bytes = meta.dataset(key)?.read_raw::<u8>()?;
                out[key] = String::from_utf8(bytes)
                    .map_err(|e| error(path, None, e))?
                    .into();
            }
        }
        for key in ["base_seed", "thermalization_sweeps", "measurement_sweeps"] {
            if meta.link_exists(key) {
                // The legacy writer cast u64 to i64, preserving the bit pattern.
                out[key] = (meta.dataset(key)?.read_scalar::<i64>()? as u64).into();
            }
        }
        Ok(out)
    }
}
