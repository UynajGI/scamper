use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::{de::DeserializeOwned, Serialize};

use crate::compute::ComputeError;

const MAX_BYTES: usize = 1024 * 1024;
const TOO_LARGE: &str = "calibration JSON exceeds 1 MiB";

struct JsonBuffer(Vec<u8>);

impl Write for JsonBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_BYTES - self.0.len() {
            return Err(io::Error::other(TOO_LARGE));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn error(path: &Path, cause: impl std::fmt::Display) -> ComputeError {
    ComputeError::Execution(format!("calibration {}: {cause}", path.display()))
}

pub(super) fn save<T: Serialize>(path: &Path, value: &T) -> Result<(), ComputeError> {
    let mut json = JsonBuffer(Vec::new());
    serde_json::to_writer(&mut json, value).map_err(|e| error(path, e))?;
    write_atomic(path, &json.0, false).map_err(|e| error(path, e))
}

pub(in crate::compute) fn write_atomic(
    path: &Path,
    bytes: &[u8],
    create_new: bool,
) -> io::Result<()> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let parent = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let (temp, mut file) = loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let temp = parent.join(format!(".carlo-{}-{id}.tmp", std::process::id()));
        if temp.file_name() == path.file_name() {
            continue;
        }
        match File::create_new(&temp) {
            Ok(file) => break (temp, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let result = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    if create_new {
        // Link the fully synced inode without ever replacing another writer's entry.
        let published = result.and_then(|()| fs::hard_link(&temp, path));
        let cleanup = fs::remove_file(&temp);
        published?;
        cleanup?;
    } else if let Err(e) = result.and_then(|()| fs::rename(&temp, path)) {
        let _ = fs::remove_file(&temp);
        return Err(e);
    }
    #[cfg(unix)]
    File::open(parent)?.sync_all()?;
    Ok(())
}

pub(super) fn load<T: DeserializeOwned>(path: &Path) -> Result<Option<T>, ComputeError> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(error(path, e)),
    };
    // A dangling link is an error, not a missing calibration table.
    let metadata = if metadata.is_symlink() {
        fs::metadata(path).map_err(|e| error(path, e))?
    } else {
        metadata
    };
    if !metadata.is_file() {
        return Err(error(path, "expected a regular file"));
    }
    if metadata.len() > MAX_BYTES as u64 {
        return Err(error(path, TOO_LARGE));
    }
    let file = File::open(path).map_err(|e| error(path, e))?;
    let mut bytes = Vec::new();
    file.take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| error(path, e))?;
    if bytes.len() > MAX_BYTES {
        return Err(error(path, TOO_LARGE));
    }
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|e| error(path, e))
}
