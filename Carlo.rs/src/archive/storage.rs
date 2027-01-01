//! Fixed-width statistics blocks and an optional variable-length trajectory.
//! The checkpoint seals their ordered digest chains. CURRENT is the only commit
//! point; PREVIOUS and staging files never participate in recovery.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::{corrupt, invalid, CarloError, Checkpoint, Result};

const LOG: &str = "blocks.bin";
const HEAD: &str = "CURRENT";
const PREVIOUS: &str = "PREVIOUS";
const DIGEST: usize = 32;
const HEADER: usize = 3 * 8; // index, generation, completed batches (little endian)
pub(super) const OVERHEAD: usize = HEADER + DIGEST;

type Hash = [u8; DIGEST];

fn chain(previous: Hash, digest: Hash) -> Hash {
    Sha256::new()
        .chain_update(previous)
        .chain_update(digest)
        .finalize()
        .into()
}

pub(super) fn io_error(path: &Path) -> impl FnOnce(io::Error) -> CarloError + '_ {
    |source| CarloError::IoError {
        path: path.to_owned(),
        source,
    }
}

fn sync_dir(root: &Path) -> Result<()> {
    // std does not support opening directories for sync on Windows.
    #[cfg(unix)]
    File::open(root)
        .and_then(|dir| dir.sync_all())
        .map_err(io_error(root))?;
    #[cfg(not(unix))]
    let _ = root;
    Ok(())
}

fn offset(blocks: u64, size: usize) -> Result<u64> {
    blocks
        .checked_mul((size * 8 + OVERHEAD) as u64)
        .ok_or_else(|| corrupt("block offset overflow"))
}

fn location(index: u64, rows: u64) -> String {
    let start = index * rows;
    format!("block {index} (samples {start}..{})", start + rows)
}

fn truncated(cp: &Checkpoint, len: u64, expected: u64) -> CarloError {
    // Called only for a nonempty prefix. A cut on a record boundary loses
    // the next block, not the last complete one.
    let index = len / (expected / cp.blocks);
    corrupt(format!(
        "truncated block file at {}: expected {expected} bytes, found {len}",
        location(index, cp.block_size as u64)
    ))
}

fn encode(cp: &Checkpoint) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec(cp)?;
    let digest = Sha256::digest(&bytes);
    bytes.extend_from_slice(&digest);
    Ok(bytes)
}

fn decode(bytes: &[u8]) -> Result<Checkpoint> {
    let len = bytes
        .len()
        .checked_sub(DIGEST)
        .ok_or_else(|| corrupt("truncated CURRENT"))?;
    let (body, digest) = bytes.split_at(len);
    if &Sha256::digest(body)[..] != digest {
        return Err(corrupt("CURRENT checksum mismatch"));
    }
    serde_json::from_slice(body).map_err(corrupt)
}

/// Never unlink a live checkpoint before replacing it. Both renames are local
/// to the archive directory. A failed or interrupted stage is never a head.
fn replace(root: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    let tmp = root.join(format!("{name}.tmp"));
    let dest = root.join(name);
    let mut file = File::create_new(&tmp).map_err(io_error(&tmp))?;
    file.write_all(bytes)
        .and_then(|_| file.sync_all())
        .map_err(io_error(&tmp))?;
    drop(file);
    fs::rename(&tmp, &dest).map_err(io_error(&dest))?;
    sync_dir(root)
}

pub(super) struct Frame {
    pub generation: u64,
    pub batches: u64,
    pub values: Vec<f64>,
    digest: Hash,
}

pub(super) struct Storage {
    pub(super) root: PathBuf,
    pub(super) trajectory: super::trajectory::Log,
    pub(super) isolated_bytes: u64,
    _lock: File,
    head: Hash,
    end: u64,
}

impl Storage {
    fn lock(root: &Path, create: bool) -> Result<Self> {
        let root = root.canonicalize().map_err(io_error(root))?;
        let path = root.join("archive.lock");
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(create)
            .open(&path)
            .map_err(io_error(&path))?;
        lock.try_lock().map_err(|err| io_error(&path)(err.into()))?;
        Ok(Self {
            root,
            trajectory: Default::default(),
            isolated_bytes: 0,
            _lock: lock,
            head: [0; DIGEST],
            end: 0,
        })
    }

    pub fn create(root: &Path, cp: &Checkpoint) -> Result<Self> {
        fs::create_dir_all(root).map_err(io_error(root))?;
        if fs::read_dir(root).map_err(io_error(root))?.next().is_some() {
            return Err(invalid("archive directory must be empty"));
        }
        let mut store = Self::lock(root, true)?;
        if cp.retain_blocks {
            let path = store.root.join(LOG);
            File::create_new(&path)
                .and_then(|log| log.sync_all())
                .map_err(io_error(&path))?;
        }
        let bytes = encode(cp)?;
        replace(&store.root, HEAD, &bytes)?;
        if let Some(parent) = store.root.parent() {
            sync_dir(parent)?;
        }
        store.head = Sha256::digest(&bytes).into();
        Ok(store)
    }

    pub fn open(root: &Path) -> Result<(Self, Checkpoint)> {
        let mut store = Self::lock(root, false)?;
        let path = store.root.join(HEAD);
        let bytes = fs::read(&path).map_err(io_error(&path))?;
        let cp = decode(&bytes)?;
        store.head = Sha256::digest(&bytes).into();
        Ok((store, cp))
    }

    pub fn recover(&mut self, cp: &Checkpoint, size: usize) -> Result<()> {
        let blocks = if cp.retain_blocks {
            Some(self.recover_log(cp, size)?)
        } else {
            if cp.chain != [0; DIGEST] {
                return Err(corrupt("unexpected online block chain"));
            }
            None
        };
        // Verify both published prefixes before mutating either file.
        self.recover_trajectory(&cp.trajectory)?;
        if let Some((file, len)) = blocks {
            self.isolate_tail(LOG, file, len, self.end)?;
        }
        for name in [HEAD, PREVIOUS] {
            let tmp = self.root.join(format!("{name}.tmp"));
            if tmp.try_exists().map_err(io_error(&tmp))? {
                let mut orphan = self.orphan_file(name)?;
                let mut file = File::open(&tmp).map_err(io_error(&tmp))?;
                let copied = io::copy(&mut file, &mut orphan).map_err(io_error(&tmp))?;
                orphan.sync_all().map_err(io_error(&self.root))?;
                sync_dir(&self.root)?;
                drop(file);
                fs::remove_file(&tmp).map_err(io_error(&tmp))?;
                self.isolated_bytes = self.isolated_bytes.saturating_add(copied);
                tracing::warn!(path = %tmp.display(), isolated_bytes = copied,
                    "isolated {copied} bytes of uncommitted archive staging data");
            }
        }
        Ok(())
    }

    fn recover_log(&mut self, cp: &Checkpoint, size: usize) -> Result<(File, u64)> {
        let path = self.root.join(LOG);
        self.end = offset(cp.blocks, size)?;
        let mut log = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|e| {
                if e.kind() == io::ErrorKind::NotFound && self.end > 0 {
                    truncated(cp, 0, self.end)
                } else {
                    io_error(&path)(e)
                }
            })?;
        let len = log.metadata().map_err(io_error(&path))?.len();
        if len < self.end {
            return Err(truncated(cp, len, self.end));
        }
        let rows = cp.block_size as u64;
        let mut hash = [0; DIGEST];
        let mut generation = 1;
        let mut batches = 0;
        for index in 0..cp.blocks {
            let frame = Self::read_frame(&mut log, &path, index, size, rows)?;
            if !(generation..=cp.generation).contains(&frame.generation)
                || !(batches..=cp.batches).contains(&frame.batches)
            {
                return Err(corrupt(format!(
                    "invalid block sequence at {}",
                    location(index, rows)
                )));
            }
            generation = frame.generation;
            batches = frame.batches;
            hash = chain(hash, frame.digest);
        }
        if hash != cp.chain {
            return Err(corrupt(format!(
                "committed block chain mismatch: blocks 0..{}, samples 0..{}",
                cp.blocks,
                cp.blocks * rows
            )));
        }
        Ok((log, len))
    }

    // Never inspect or adopt orphan data, even if it contains valid frames.
    // Keep the source untouched until its quarantine copy is durable.
    pub(super) fn isolate_tail(
        &mut self,
        name: &str,
        mut log: File,
        len: u64,
        end: u64,
    ) -> Result<()> {
        if len > end {
            let path = self.root.join(name);
            log.seek(SeekFrom::Start(end)).map_err(io_error(&path))?;
            let mut orphan = self.orphan_file(name)?;
            let copied = io::copy(&mut log, &mut orphan).map_err(io_error(&path))?;
            if copied != len - end {
                return Err(corrupt("log changed during recovery"));
            }
            orphan.sync_all().map_err(io_error(&self.root))?;
            sync_dir(&self.root)?;
            log.set_len(end)
                .and_then(|_| log.sync_all())
                .map_err(io_error(&path))?;
            self.isolated_bytes = self.isolated_bytes.saturating_add(copied);
            tracing::warn!(path = %path.display(), isolated_bytes = copied, committed_bytes = end,
                "isolated {copied} uncommitted bytes from {name} at offset {end}");
        }
        Ok(())
    }

    fn orphan_file(&self, name: &str) -> Result<File> {
        for suffix in 0..=u64::MAX {
            let path = self.root.join(format!("orphan-{name}-{suffix}"));
            match File::create_new(&path) {
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                result => return result.map_err(io_error(&path)),
            }
        }
        Err(invalid("orphan suffix overflow"))
    }

    pub fn append(&mut self, cp: &Checkpoint) -> Result<Hash> {
        let generation = cp
            .generation
            .checked_add(1)
            .ok_or_else(|| invalid("generation overflow"))?;
        let mut bytes = Vec::with_capacity(cp.partial.len() * 8 + OVERHEAD);
        for word in [cp.blocks, generation, cp.batches] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        for x in &cp.partial {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        let digest: Hash = Sha256::digest(&bytes).into();
        bytes.extend_from_slice(&digest);
        let path = self.root.join(LOG);
        let end = offset(cp.blocks + 1, cp.partial.len())?;
        let mut log = OpenOptions::new()
            .write(true)
            .open(&path)
            .map_err(io_error(&path))?;
        let len = log.seek(SeekFrom::End(0)).map_err(io_error(&path))?;
        self.check_block_length(cp, len)?;
        log.write_all(&bytes)
            .and_then(|_| log.sync_all())
            .map_err(io_error(&path))?;
        self.end = end;
        Ok(chain(cp.chain, digest))
    }

    fn check_block_length(&self, cp: &Checkpoint, len: u64) -> Result<()> {
        if len < self.end {
            return Err(truncated(cp, len, self.end));
        }
        if len > self.end {
            return Err(corrupt(format!(
                "block file grew unexpectedly: expected {} bytes, found {len}",
                self.end
            )));
        }
        Ok(())
    }

    pub fn read(&self, index: u64, size: usize, rows: u64) -> Result<Frame> {
        let path = self.root.join(LOG);
        let mut log = File::open(&path).map_err(io_error(&path))?;
        log.seek(SeekFrom::Start(offset(index, size)?))
            .map_err(io_error(&path))?;
        Self::read_frame(&mut log, &path, index, size, rows)
    }

    fn read_frame(
        log: &mut File,
        path: &Path,
        index: u64,
        size: usize,
        rows: u64,
    ) -> Result<Frame> {
        let mut bytes = vec![0; HEADER + size * 8];
        let mut digest = [0; DIGEST];
        log.read_exact(&mut bytes)
            .and_then(|_| log.read_exact(&mut digest))
            .map_err(|e| {
                if e.kind() == io::ErrorKind::UnexpectedEof {
                    corrupt(format!("truncated {}", location(index, rows)))
                } else {
                    io_error(path)(e)
                }
            })?;
        let word = |chunk: &[u8]| {
            let mut buf = [0; 8];
            buf.copy_from_slice(chunk);
            u64::from_le_bytes(buf)
        };
        if Sha256::digest(&bytes)[..] != digest || word(&bytes[..8]) != index {
            return Err(corrupt(format!(
                "checksum or index mismatch in {}",
                location(index, rows)
            )));
        }
        let (chunks, _) = bytes[HEADER..].as_chunks::<8>();
        let values: Vec<_> = chunks.iter().copied().map(f64::from_le_bytes).collect();
        if !values.iter().all(|x| x.is_finite()) {
            return Err(corrupt(format!(
                "nonfinite data in {}",
                location(index, rows)
            )));
        }
        Ok(Frame {
            generation: word(&bytes[8..16]),
            batches: word(&bytes[16..HEADER]),
            values,
            digest,
        })
    }

    pub fn publish(&mut self, cp: &Checkpoint) -> Result<()> {
        let path = self.root.join(HEAD);
        let previous = fs::read(&path).map_err(io_error(&path))?;
        if Sha256::digest(&previous)[..] != self.head {
            return Err(corrupt("CURRENT changed since opening"));
        }
        if cp.retain_blocks {
            let log = self.root.join(LOG);
            self.check_block_length(cp, fs::metadata(&log).map_err(io_error(&log))?.len())?;
        }
        self.sync_trajectory(&cp.trajectory)?;
        let bytes = encode(cp)?;
        replace(&self.root, PREVIOUS, &previous)?;
        replace(&self.root, HEAD, &bytes)?;
        self.head = Sha256::digest(&bytes).into();
        Ok(())
    }
}
